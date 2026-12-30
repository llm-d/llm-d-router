/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package steps

import (
	"net/http/httptest"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// expandedMediaFixture holds a vLLM Loopback generation callback: token_ids
// with the image placeholders expanded and one MediaItem.expanded per image,
// with no uuid. prompt is what an encoder returns for it in PromptInfo, and
// prepared is the callback prompt with those metadata-only items. mixed is the
// callback prompt with the first image metadata-only and the second expanded,
// what an EC consumer receives when only the first has a descriptor (partial).
type expandedMediaFixture struct {
	callback, prepared, mixed  *vllmpb.GenerateRequest
	prompt                     *vllmpb.PromptInfo
	full, partial, partialSent *structpb.Struct
	blocks, noBlocks           *structpb.Struct
}

func newExpandedMediaFixture(t *testing.T) expandedMediaFixture {
	t.Helper()
	const hashA, hashB = "content:aaaa", "content:bbbb"
	expanded := func(raw string, offset, length uint64, hash string) *vllmpb.MediaItem {
		return &vllmpb.MediaItem{Modality: vllmpb.Modality_MODALITY_IMAGE, Source: &vllmpb.MediaItem_Expanded{Expanded: &vllmpb.ExpandedMedia{
			Source: &vllmpb.ExpandedMedia_RawBytes{RawBytes: []byte(raw)}, Offset: offset, Length: length, MmHash: proto.String(hash),
		}}}
	}
	features := func(offset, length uint64, hash string) *vllmpb.MediaItem {
		return &vllmpb.MediaItem{Modality: vllmpb.Modality_MODALITY_IMAGE, Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
			Identifier: hash, MmHash: proto.String(hash), Offset: offset, Length: length, Kwargs: []byte{0x80},
		}}}
	}
	newStruct := func(m map[string]any) *structpb.Struct {
		s, err := structpb.NewStruct(m)
		require.NoError(t, err)
		return s
	}
	ids := &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 32000, 32000, 32000, 2}}}
	prepared := []*vllmpb.MediaItem{features(1, 2, hashA), features(3, 1, hashB)}
	callback := []*vllmpb.MediaItem{expanded("png-bytes-a", 1, 2, hashA), expanded("png-bytes-b", 3, 1, hashB)}
	desc := map[string]any{"remote_host": "10.9.0.1", "remote_port": 5555}
	return expandedMediaFixture{
		callback: &vllmpb.GenerateRequest{
			Prompt:   ids,
			Media:    callback,
			Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 50},
		},
		prompt:   &vllmpb.PromptInfo{TokenIds: ids.TokenIds.Ids, Media: prepared},
		prepared: &vllmpb.GenerateRequest{Prompt: ids, Media: prepared},
		mixed:    &vllmpb.GenerateRequest{Prompt: ids, Media: []*vllmpb.MediaItem{prepared[0], callback[1]}},
		full:     newStruct(map[string]any{hashA: desc, hashB: desc}),
		// vLLM ECCPUConnector marks an encoding it cannot serve unavailable.
		partial: newStruct(map[string]any{hashA: desc, hashB: map[string]any{
			"modality": "image", "item_indices": []any{1}, "metadata": map[string]any{}, "unavailable": true,
		}}),
		partialSent: newStruct(map[string]any{hashA: desc}),
		blocks:      newStruct(map[string]any{"remote_block_ids": []any{[]any{1}}}),
		noBlocks:    newStruct(map[string]any{"remote_host": "10.0.0.2"}),
	}
}

// Encode receives the callback's expanded images unchanged. The EC consumer
// receives metadata-only media for the images that have a descriptor and the
// expanded image for the others; with no descriptor at all, or without a
// prepared prompt, it receives every expanded image. After prefill, decode
// receives metadata-only media only when kv-nixl blocks cover the prompt.
func TestVLLMGRPC_ExpandedMediaEncodePrefillDecode(t *testing.T) {
	f := newExpandedMediaFixture(t)
	tests := []struct {
		name                    string
		ecName, kvName          string
		prompt                  *vllmpb.PromptInfo
		ecOut, kvOut            *structpb.Struct
		wantPrefill, wantDecode *vllmpb.GenerateRequest
		wantEC                  *structpb.Struct
	}{
		{name: "nixl_full_ec", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.prompt, ecOut: f.full, kvOut: f.blocks,
			wantPrefill: f.prepared, wantDecode: f.prepared, wantEC: f.full},
		{name: "ec_shared_storage", ecName: ec.SharedStorage, kvName: kv.NIXL, prompt: f.prompt, kvOut: f.blocks,
			wantPrefill: f.prepared, wantDecode: f.prepared},
		{name: "nixl_partial_ec", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.prompt, ecOut: f.partial, kvOut: f.blocks,
			wantPrefill: f.mixed, wantDecode: f.prepared, wantEC: f.partialSent},
		{name: "nixl_no_ec", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.prompt, kvOut: f.blocks,
			wantPrefill: f.callback, wantDecode: f.prepared},
		{name: "encoder_without_prompt_media", ecName: ec.NIXL, kvName: kv.NIXL, prompt: &vllmpb.PromptInfo{TokenIds: f.prompt.TokenIds}, ecOut: f.full, kvOut: f.blocks,
			wantPrefill: f.callback, wantDecode: f.callback, wantEC: f.full},
		{name: "kv_nixl_without_blocks", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.prompt, ecOut: f.full, kvOut: f.noBlocks,
			wantPrefill: f.prepared, wantDecode: f.callback, wantEC: f.full},
		{name: "kv_shared_storage", ecName: ec.NIXL, kvName: kv.SharedStorage, prompt: f.prompt, ecOut: f.full, kvOut: f.blocks,
			wantPrefill: f.prepared, wantDecode: f.callback, wantEC: f.full},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gwClient, gw := newPreparedPromptGateway(t, tc.kvName, tc.prompt, tc.ecOut, tc.kvOut)
			params := map[string]any{ParamECConnector: tc.ecName, ParamKVConnector: tc.kvName}
			encode, err := NewEncodeStep(gwClient, map[string]any{ParamECConnector: tc.ecName})
			require.NoError(t, err)
			prefill, err := NewPrefillStep(gwClient, params)
			require.NoError(t, err)
			decode, err := NewDecodeStep(gwClient, params)
			require.NoError(t, err)
			reqCtx := &pipeline.RequestContext{
				GRPC:           &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, f.callback)},
				ResponseWriter: httptest.NewRecorder(),
			}
			require.NoError(t, encode.Execute(t.Context(), reqCtx))
			require.NoError(t, prefill.Execute(t.Context(), reqCtx))
			require.NoError(t, decode.Execute(t.Context(), reqCtx))

			requireEncodeLeg(t, f.callback, reqCtx, gw)
			prefills := gw.requests(gateway.PhasePrefill)
			require.Len(t, prefills, 1)
			requireVLLMPrompt(t, tc.wantPrefill, prefills[0])
			require.Empty(t, cmp.Diff(tc.wantEC, prefills[0].GetKv().GetEcTransferParams(), protocmp.Transform()))
			requireDecodeLeg(t, f.callback, tc.wantDecode, gw)
		})
	}
}

// E/PD: decode is the EC consumer.
func TestVLLMGRPC_ExpandedMediaEncodeDecode(t *testing.T) {
	f := newExpandedMediaFixture(t)
	tests := []struct {
		name       string
		ecName     string
		ecOut      *structpb.Struct
		wantDecode *vllmpb.GenerateRequest
		wantEC     *structpb.Struct
	}{
		{name: "nixl_full_ec", ecName: ec.NIXL, ecOut: f.full, wantDecode: f.prepared, wantEC: f.full},
		{name: "ec_shared_storage", ecName: ec.SharedStorage, wantDecode: f.prepared},
		{name: "nixl_partial_ec", ecName: ec.NIXL, ecOut: f.partial, wantDecode: f.mixed, wantEC: f.partialSent},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gwClient, gw := newPreparedPromptGateway(t, "", f.prompt, tc.ecOut, nil)
			params := map[string]any{ParamECConnector: tc.ecName}
			encode, err := NewEncodeStep(gwClient, params)
			require.NoError(t, err)
			decode, err := NewDecodeStep(gwClient, params)
			require.NoError(t, err)
			reqCtx := &pipeline.RequestContext{
				GRPC:           &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, f.callback)},
				ResponseWriter: httptest.NewRecorder(),
			}
			require.NoError(t, encode.Execute(t.Context(), reqCtx))
			require.NoError(t, decode.Execute(t.Context(), reqCtx))

			requireEncodeLeg(t, f.callback, reqCtx, gw)
			dec := requireDecodeLeg(t, f.callback, tc.wantDecode, gw)
			require.Empty(t, cmp.Diff(tc.wantEC, dec.GetKv().GetEcTransferParams(), protocmp.Transform()))
		})
	}
}

// preparedPromptOf returns the vllmwire form of an encoder's PromptInfo.
func preparedPromptOf(t *testing.T, info *vllmpb.PromptInfo) *vllmwire.PreparedPrompt {
	t.Helper()
	var p vllmwire.PreparedPrompt
	for _, id := range info.GetTokenIds() {
		p.TokenIDsPacked = protowire.AppendVarint(p.TokenIDsPacked, uint64(id))
	}
	for _, item := range info.GetMedia() {
		body, err := proto.Marshal(item)
		require.NoError(t, err)
		p.MediaBodies = append(p.MediaBodies, body)
	}
	return &p
}

func TestMixedECPrompt(t *testing.T) {
	f := newExpandedMediaFixture(t)
	client := scanTestVLLMRequest(t, f.callback)
	mixed, covered := mixedECPrompt(&client, preparedPromptOf(t, f.prompt), f.partial.AsMap())
	require.NotNil(t, mixed)
	require.Equal(t, 1, covered)
	frame, err := client.Frame(vllmwire.LegOptions{PreparedPrompt: mixed})
	require.NoError(t, err)
	var got vllmpb.GenerateRequest
	require.NoError(t, proto.Unmarshal(frame[grpcframe.HeaderLen:], &got))
	requireVLLMPrompt(t, f.mixed, &got)
}

// mixedECPrompt declines, so the leg sends full media, whenever it cannot pair
// every prepared item with a client expanded item at the same placeholder or
// the descriptors cover nothing.
func TestMixedECPrompt_Declines(t *testing.T) {
	f := newExpandedMediaFixture(t)
	kwargs, err := structpb.NewStruct(map[string]any{"video": map[string]any{"fps": 1}})
	require.NoError(t, err)
	withKwargs := proto.CloneOf(f.callback)
	withKwargs.MediaIoKwargs = kwargs
	textPrompt := proto.CloneOf(f.callback)
	textPrompt.Prompt = &vllmpb.GenerateRequest_Text{Text: "two images"}
	rawItem := proto.CloneOf(f.callback)
	rawItem.Media[1] = &vllmpb.MediaItem{Modality: vllmpb.Modality_MODALITY_IMAGE, Source: &vllmpb.MediaItem_RawBytes{RawBytes: []byte("png-bytes-b")}}
	noHash := proto.CloneOf(f.callback)
	noHash.Media[1].GetExpanded().MmHash = nil
	moved := proto.CloneOf(f.callback)
	moved.Media[1].GetExpanded().Offset = 2
	oneItem := proto.CloneOf(f.callback)
	oneItem.Media = oneItem.Media[:1]
	emptyHash := proto.CloneOf(f.callback)
	emptyHash.Media[1].GetExpanded().MmHash = proto.String("")
	samePlaceholder := proto.CloneOf(f.callback)
	samePlaceholder.Media[1] = proto.CloneOf(samePlaceholder.Media[0])
	samePrepared := proto.CloneOf(f.prompt)
	samePrepared.Media[1] = proto.CloneOf(samePrepared.Media[0])
	preparedExpanded := proto.CloneOf(f.prompt)
	preparedExpanded.Media[1] = proto.CloneOf(f.callback.Media[1])
	otherIDs := proto.CloneOf(f.prompt)
	otherIDs.TokenIds = []uint32{1, 32000, 32000, 32000, 3}
	for _, tc := range []struct {
		name   string
		client *vllmpb.GenerateRequest
		prompt *vllmpb.PromptInfo
		params *structpb.Struct
	}{
		{"no_descriptor", f.callback, f.prompt, &structpb.Struct{}},
		{"media_io_kwargs", withKwargs, f.prompt, f.partial},
		{"text_prompt", textPrompt, f.prompt, f.partial},
		{"token_ids_differ", f.callback, otherIDs, f.partial},
		{"raw_client_item", rawItem, f.prompt, f.partial},
		{"expanded_without_mm_hash", noHash, f.prompt, f.partial},
		{"placeholder_differs", moved, f.prompt, f.partial},
		{"item_count_differs", oneItem, f.prompt, f.partial},
		{"empty_mm_hash", emptyHash, f.prompt, f.partial},
		{"duplicate_client_placeholder", samePlaceholder, f.prompt, f.partial},
		{"duplicate_prepared_placeholder", f.callback, samePrepared, f.partial},
		{"prepared_item_not_features", f.callback, preparedExpanded, f.partial},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := scanTestVLLMRequest(t, tc.client)
			mixed, covered := mixedECPrompt(&client, preparedPromptOf(t, tc.prompt), tc.params.AsMap())
			require.Nil(t, mixed)
			require.Zero(t, covered)
		})
	}
}
