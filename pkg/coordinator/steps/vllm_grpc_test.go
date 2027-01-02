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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/go-cmp/cmp"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func scanTestVLLMRequest(t *testing.T, pb *vllmpb.GenerateRequest) vllmwire.Request {
	t.Helper()
	payload, err := proto.Marshal(pb)
	require.NoError(t, err)
	req, err := vllmwire.ScanGenerateRequest(payload)
	require.NoError(t, err)
	return req
}

func TestVLLMGRPC_RejectsSGLangConnector(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	gwClient := gateway.New(config.GatewayConfig{Address: "http://127.0.0.1:1"})
	prefill, err := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.SGLang})
	require.NoError(t, err)
	decode, err := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.SGLang})
	require.NoError(t, err)

	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-1",
		KVTransferParams: map[string]any{},
		ResponseWriter:   httptest.NewRecorder(),
		GRPC: &pipeline.VLLMGRPCRequest{
			Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"},
			}),
		},
	}

	require.ErrorContains(t, prefill.Execute(ctx, reqCtx), "does not support kv-sglang")
	require.ErrorContains(t, decode.Execute(ctx, reqCtx), "does not support kv-sglang")
}

func TestVLLMGRPC_JSONStepsSkipVLLMRequests(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	var renderCalls atomic.Int32
	renderSrv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		renderCalls.Add(1)
	}))
	t.Cleanup(renderSrv.Close)

	renderStep, err := NewRenderStep(nil, map[string]any{"address": renderSrv.URL})
	require.NoError(t, err)
	replaceStep, err := NewReplaceMediaURLsStep(nil, nil)
	require.NoError(t, err)

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-skip",
		OriginalPath: vllmpb.Inference_Generate_FullMethodName,
		GRPC: &pipeline.VLLMGRPCRequest{
			Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
			}),
		},
	}

	require.NoError(t, replaceStep.Execute(ctx, reqCtx))
	require.NoError(t, renderStep.Execute(ctx, reqCtx))
	require.Zero(t, renderCalls.Load())
}

func TestVLLMGRPC_EncodeSkipsTextOnly(t *testing.T) {
	gw := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{})
	step, err := NewEncodeStep(gateway.New(config.GatewayConfig{Address: gw.URL()}), nil)
	require.NoError(t, err)
	reqCtx := &pipeline.RequestContext{
		GRPC: &pipeline.VLLMGRPCRequest{
			Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_Text{Text: "text only"},
			}),
		},
	}
	require.NoError(t, step.Execute(t.Context(), reqCtx))
	require.Zero(t, reqCtx.EncodeFanout)
	require.Empty(t, gw.Calls())
}

func requireVLLMPrompt(t *testing.T, want, got *vllmpb.GenerateRequest) {
	t.Helper()
	require.Empty(t, cmp.Diff(want.GetTokenIds(), got.GetTokenIds(), protocmp.Transform()))
	require.Empty(t, cmp.Diff(want.GetMedia(), got.GetMedia(), protocmp.Transform()))
	require.Empty(t, cmp.Diff(want.GetMediaIoKwargs(), got.GetMediaIoKwargs(), protocmp.Transform()))
}

// preparedPromptFixture holds a client request, the prompt an encoder prepares
// for it, and the transfer params the legs report.
type preparedPromptFixture struct {
	client, expanded                    *vllmpb.GenerateRequest
	prompt, legacy, repeated, mediaOnly *vllmpb.PromptInfo
	endsInMedia, endsInEmbed            *vllmpb.PromptInfo
	endsInNonEmbed, crossedKeys         *vllmpb.PromptInfo
	single, full, partial, partialSent  *structpb.Struct
	crossedEC, blocks, noBlocks         *structpb.Struct
}

func newPreparedPromptFixture(t *testing.T) preparedPromptFixture {
	t.Helper()
	kwargs, err := structpb.NewStruct(map[string]any{"video": map[string]any{"fps": 1}})
	require.NoError(t, err)
	ids := []uint32{1, 32000, 32000, 32000, 2}
	media := []*vllmpb.MediaItem{
		{Modality: vllmpb.Modality_MODALITY_IMAGE, Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
			Identifier: "image-1", MmHash: proto.String("hash-1"), Offset: 1, Length: 2, Kwargs: []byte{0x81, 0xa3, 'c', 'p', 'u', 1},
		}}},
		{Modality: vllmpb.Modality_MODALITY_IMAGE, Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
			Identifier: "hash-2", Offset: 3, Length: 1, Kwargs: []byte{0x80},
		}}},
	}
	f := preparedPromptFixture{
		client: &vllmpb.GenerateRequest{
			Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 32000, 32000, 2}}},
			Media: []*vllmpb.MediaItem{
				{Modality: vllmpb.Modality_MODALITY_IMAGE, Uuid: "client-image", Source: &vllmpb.MediaItem_DataUri{DataUri: "data:image/png;base64,AAAA"}},
				{Modality: vllmpb.Modality_MODALITY_IMAGE, Source: &vllmpb.MediaItem_RawBytes{RawBytes: []byte("pixels")}},
			},
			MediaIoKwargs: kwargs,
			Stopping:      &vllmpb.StoppingCriteria{MaxNewTokens: 50, MinNewTokens: 10},
			Response:      &vllmpb.ResponseOptions{OutputTokenIds: true},
		},
		expanded:  &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: ids}}, Media: media},
		prompt:    &vllmpb.PromptInfo{TokenIds: ids, Media: media},
		legacy:    &vllmpb.PromptInfo{TokenIds: ids},
		mediaOnly: &vllmpb.PromptInfo{Media: media},
	}
	f.repeated = proto.CloneOf(f.prompt)
	f.repeated.Media[1].GetFeatures().Identifier = "image-1"
	// The last prompt token falls inside the second item.
	f.endsInMedia = proto.CloneOf(f.prompt)
	f.endsInMedia.Media[1].GetFeatures().Length = 2
	f.endsInNonEmbed = proto.CloneOf(f.endsInMedia)
	f.endsInNonEmbed.Media[1].GetFeatures().IsEmbed = []bool{true, false}
	f.endsInEmbed = proto.CloneOf(f.endsInMedia)
	f.endsInEmbed.Media[1].GetFeatures().IsEmbed = []bool{false, true}
	// The second item's identifier equals the first item's mm_hash.
	f.crossedKeys = proto.CloneOf(f.prompt)
	f.crossedKeys.Media[1].GetFeatures().Identifier = "hash-1"
	newStruct := func(m map[string]any) *structpb.Struct {
		s, err := structpb.NewStruct(m)
		require.NoError(t, err)
		return s
	}
	desc := map[string]any{"remote_host": "10.9.0.1", "remote_port": 5555}
	f.single = newStruct(map[string]any{"image-1": desc})
	f.full = newStruct(map[string]any{"image-1": desc, "hash-2": desc})
	f.partial = newStruct(map[string]any{"image-1": desc, "other": desc, "hash-2": map[string]any{}})
	// PreparePrefillECParams drops the empty hash-2 descriptor.
	f.partialSent = newStruct(map[string]any{"image-1": desc, "other": desc})
	f.crossedEC = newStruct(map[string]any{"hash-1": desc})
	f.blocks = newStruct(map[string]any{"remote_block_ids": []any{[]any{1}}})
	f.noBlocks = newStruct(map[string]any{"remote_host": "10.0.0.2"})
	return f
}

// newPreparedPromptGateway answers encode with prompt and ecOut, and prefill
// with kvOut.
func newPreparedPromptGateway(t *testing.T, kvName string, prompt *vllmpb.PromptInfo, ecOut, kvOut *structpb.Struct) (*gateway.Client, *rerunGateway) {
	t.Helper()
	return newRerunGateway(t, func(w http.ResponseWriter, phase string, _ int) {
		resp := grpctest.DefaultVLLMResponse()
		resp.PromptInfo.NumPromptTokens = 5
		switch phase {
		case gateway.PhaseEncode:
			resp.PromptInfo = prompt
			resp.Outputs.FinishInfo.EcTransferParams = ecOut
		case gateway.PhasePrefill:
			resp.Outputs.FinishInfo.KvTransferParams = kvOut
			if kvName == kv.Offloading {
				w.Header().Set(routing.KVCachePrefillHeader, "10.0.0.2:5002")
			}
		}
		grpctest.WriteFrames(t, w, resp)
	})
}

// requireEncodeLeg checks that encode ran once on the client prompt and media
// and requested only the prepared prompt.
func requireEncodeLeg(t *testing.T, client *vllmpb.GenerateRequest, reqCtx *pipeline.RequestContext, gw *rerunGateway) {
	t.Helper()
	require.Equal(t, 1, reqCtx.EncodeFanout)
	encodes := gw.requests(gateway.PhaseEncode)
	require.Len(t, encodes, 1)
	requireVLLMPrompt(t, client, encodes[0])
	require.Equal(t, uint32(1), encodes[0].GetStopping().GetMaxNewTokens())
	require.Zero(t, encodes[0].GetStopping().GetMinNewTokens())
	require.Empty(t, cmp.Diff(&vllmpb.ResponseOptions{PromptTokenIds: true, PromptMedia: true}, encodes[0].GetResponse(), protocmp.Transform()))
}

// requireDecodeLeg checks the single decode request against want and the
// client's stopping and response options, and returns it.
func requireDecodeLeg(t *testing.T, client, want *vllmpb.GenerateRequest, gw *rerunGateway) *vllmpb.GenerateRequest {
	t.Helper()
	decodes := gw.requests(gateway.PhaseDecode)
	require.Len(t, decodes, 1)
	requireVLLMPrompt(t, want, decodes[0])
	require.Empty(t, cmp.Diff(client.GetStopping(), decodes[0].GetStopping(), protocmp.Transform()))
	require.Empty(t, cmp.Diff(client.GetResponse(), decodes[0].GetResponse(), protocmp.Transform()))
	return decodes[0]
}

func TestVLLMGRPC_PreparedPromptEncodePrefillDecode(t *testing.T) {
	f := newPreparedPromptFixture(t)
	tests := []struct {
		name                    string
		ecName, kvName          string
		prompt                  *vllmpb.PromptInfo
		ecOut, kvOut            *structpb.Struct
		wantPrefill, wantDecode *vllmpb.GenerateRequest
		wantEC                  *structpb.Struct
		wantKV                  bool
	}{
		{
			name: "nixl", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.prompt, ecOut: f.full, kvOut: f.blocks,
			wantPrefill: f.expanded, wantDecode: f.expanded, wantEC: f.full, wantKV: true,
		},
		{
			name: "legacy_encoder", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.legacy, ecOut: f.full, kvOut: f.blocks,
			wantPrefill: f.client, wantDecode: f.client, wantEC: f.full, wantKV: true,
		},
		{
			name: "missing_blocks", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.prompt, ecOut: f.full, kvOut: f.noBlocks,
			wantPrefill: f.expanded, wantDecode: f.client, wantEC: f.full,
		},
		{
			name: "missing_ec", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.prompt, kvOut: f.blocks,
			wantPrefill: f.client, wantDecode: f.expanded, wantKV: true,
		},
		{
			name: "partial_ec", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.prompt, ecOut: f.partial, kvOut: f.blocks,
			wantPrefill: f.client, wantDecode: f.expanded, wantEC: f.partialSent, wantKV: true,
		},
		{
			name: "ends_in_media", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.endsInMedia, ecOut: f.full, kvOut: f.blocks,
			wantPrefill: &vllmpb.GenerateRequest{Prompt: f.expanded.Prompt, Media: f.endsInMedia.Media},
			wantDecode:  f.client, wantEC: f.full, wantKV: true,
		},
		{
			name: "ends_in_embed", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.endsInEmbed, ecOut: f.full, kvOut: f.blocks,
			wantPrefill: &vllmpb.GenerateRequest{Prompt: f.expanded.Prompt, Media: f.endsInEmbed.Media},
			wantDecode:  f.client, wantEC: f.full, wantKV: true,
		},
		{
			name: "ends_in_non_embed", ecName: ec.NIXL, kvName: kv.NIXL, prompt: f.endsInNonEmbed, ecOut: f.full, kvOut: f.blocks,
			wantPrefill: &vllmpb.GenerateRequest{Prompt: f.expanded.Prompt, Media: f.endsInNonEmbed.Media},
			wantDecode:  &vllmpb.GenerateRequest{Prompt: f.expanded.Prompt, Media: f.endsInNonEmbed.Media}, wantEC: f.full, wantKV: true,
		},
		{
			name: "shared_storage", ecName: ec.SharedStorage, kvName: kv.SharedStorage, prompt: f.prompt, kvOut: f.blocks,
			wantPrefill: f.expanded, wantDecode: f.client, wantKV: true,
		},
		{
			name: "offloading", ecName: ec.NIXL, kvName: kv.Offloading, prompt: f.prompt, ecOut: f.full, kvOut: f.blocks,
			wantPrefill: f.expanded, wantDecode: f.client, wantEC: f.full, wantKV: true,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			gwClient, gw := newPreparedPromptGateway(t, tc.kvName, tc.prompt, tc.ecOut, tc.kvOut)
			params := map[string]any{ParamECConnector: tc.ecName, ParamKVConnector: tc.kvName}
			encode, err := NewEncodeStep(gwClient, map[string]any{ParamECConnector: tc.ecName})
			require.NoError(t, err)
			prefill, err := NewPrefillStep(gwClient, params)
			require.NoError(t, err)
			decode, err := NewDecodeStep(gwClient, params)
			require.NoError(t, err)
			reqCtx := &pipeline.RequestContext{
				GRPC:           &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, f.client)},
				ResponseWriter: httptest.NewRecorder(),
			}
			require.NoError(t, encode.Execute(t.Context(), reqCtx))
			require.NoError(t, prefill.Execute(t.Context(), reqCtx))
			require.NoError(t, decode.Execute(t.Context(), reqCtx))
			require.Zero(t, counterValue(t, reg, parityMetric, nil))

			requireEncodeLeg(t, f.client, reqCtx, gw)
			prefills := gw.requests(gateway.PhasePrefill)
			require.Len(t, prefills, 1)
			requireVLLMPrompt(t, tc.wantPrefill, prefills[0])
			require.Nil(t, prefills[0].GetResponse())
			require.Empty(t, cmp.Diff(tc.wantEC, prefills[0].GetKv().GetEcTransferParams(), protocmp.Transform()))
			dec := requireDecodeLeg(t, f.client, tc.wantDecode, gw)
			require.Equal(t, tc.wantKV, dec.GetKv().GetKvTransferParams() != nil)
			require.Nil(t, dec.GetKv().GetEcTransferParams())
		})
	}
}

func TestVLLMGRPC_PreparedPromptEncodeDecode(t *testing.T) {
	f := newPreparedPromptFixture(t)
	tests := []struct {
		name       string
		ecName     string
		prompt     *vllmpb.PromptInfo
		ecOut      *structpb.Struct
		wantDecode *vllmpb.GenerateRequest
		wantEC     *structpb.Struct
	}{
		{name: "nixl", ecName: ec.NIXL, prompt: f.prompt, ecOut: f.full, wantDecode: f.expanded, wantEC: f.full},
		{
			name: "repeated_identifier", ecName: ec.NIXL, prompt: f.repeated, ecOut: f.single,
			wantDecode: &vllmpb.GenerateRequest{Prompt: f.expanded.Prompt, Media: f.repeated.Media}, wantEC: f.single,
		},
		{name: "legacy_encoder", ecName: ec.NIXL, prompt: f.legacy, ecOut: f.full, wantDecode: f.client, wantEC: f.full},
		{name: "missing_ids", ecName: ec.NIXL, prompt: f.mediaOnly, ecOut: f.full, wantDecode: f.client, wantEC: f.full},
		{name: "partial_ec", ecName: ec.NIXL, prompt: f.prompt, ecOut: f.partial, wantDecode: f.client, wantEC: f.partialSent},
		{name: "crossed_keys", ecName: ec.NIXL, prompt: f.crossedKeys, ecOut: f.crossedEC, wantDecode: f.client, wantEC: f.crossedEC},
		{name: "shared_storage", ecName: ec.SharedStorage, prompt: f.prompt, wantDecode: f.expanded},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
			gwClient, gw := newPreparedPromptGateway(t, "", tc.prompt, tc.ecOut, nil)
			params := map[string]any{ParamECConnector: tc.ecName}
			encode, err := NewEncodeStep(gwClient, params)
			require.NoError(t, err)
			decode, err := NewDecodeStep(gwClient, params)
			require.NoError(t, err)
			reqCtx := &pipeline.RequestContext{
				GRPC:           &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, f.client)},
				ResponseWriter: httptest.NewRecorder(),
			}
			require.NoError(t, encode.Execute(t.Context(), reqCtx))
			require.NoError(t, decode.Execute(t.Context(), reqCtx))
			require.Zero(t, counterValue(t, reg, parityMetric, nil))

			requireEncodeLeg(t, f.client, reqCtx, gw)
			dec := requireDecodeLeg(t, f.client, tc.wantDecode, gw)
			require.Nil(t, dec.GetKv().GetKvTransferParams())
			require.Empty(t, cmp.Diff(tc.wantEC, dec.GetKv().GetEcTransferParams(), protocmp.Transform()))
		})
	}
}

// vLLM decode computes the whole prompt of these requests and loads no
// connector KV, so the prefill step sends nothing and decode loads the encoder
// cache itself.
func TestVLLMGRPC_SkipsPrefill(t *testing.T) {
	f := newPreparedPromptFixture(t)
	tests := []struct {
		name     string
		kvName   string
		kv       *vllmpb.KVCacheParameters
		response *vllmpb.ResponseOptions
	}{
		{name: "prompt_logprobs", kvName: kv.NIXL, response: &vllmpb.ResponseOptions{PromptLogprobs: true}},
		{name: "bypass_prefix_cache", kvName: kv.NIXL, kv: &vllmpb.KVCacheParameters{BypassPrefixCache: true}},
		{name: "shared_storage", kvName: kv.SharedStorage, response: &vllmpb.ResponseOptions{PromptLogprobs: true}},
		{name: "offloading", kvName: kv.Offloading, response: &vllmpb.ResponseOptions{PromptLogprobs: true}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			client := proto.CloneOf(f.client)
			client.Kv = tc.kv
			client.Response = tc.response
			gwClient, gw := newPreparedPromptGateway(t, tc.kvName, f.prompt, f.full, f.blocks)
			params := map[string]any{ParamECConnector: ec.NIXL, ParamKVConnector: tc.kvName}
			encode, err := NewEncodeStep(gwClient, map[string]any{ParamECConnector: ec.NIXL})
			require.NoError(t, err)
			prefill, err := NewPrefillStep(gwClient, params)
			require.NoError(t, err)
			decode, err := NewDecodeStep(gwClient, params)
			require.NoError(t, err)
			reqCtx := &pipeline.RequestContext{
				GRPC:           &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, client)},
				ResponseWriter: httptest.NewRecorder(),
			}
			require.NoError(t, encode.Execute(t.Context(), reqCtx))
			require.NoError(t, prefill.Execute(t.Context(), reqCtx))
			require.NoError(t, decode.Execute(t.Context(), reqCtx))

			require.Empty(t, gw.requests(gateway.PhasePrefill))
			require.True(t, reqCtx.PrefillSkipped)
			require.False(t, reqCtx.PrefillRan)
			dec := requireDecodeLeg(t, client, f.expanded, gw)
			require.Nil(t, dec.GetKv().GetKvTransferParams())
			require.Empty(t, cmp.Diff(f.full, dec.GetKv().GetEcTransferParams(), protocmp.Transform()))
			require.Equal(t, tc.kv.GetBypassPrefixCache(), dec.GetKv().GetBypassPrefixCache())
		})
	}
}

func TestVLLMGRPC_OnlyEncodeParsesPromptMedia(t *testing.T) {
	item := &vllmpb.MediaItem{}
	item.ProtoReflect().SetUnknown([]byte{0x80}) // Truncated field tag.
	gw, _ := newRerunGateway(t, func(w http.ResponseWriter, _ string, _ int) {
		grpctest.WriteFrames(t, w, &vllmpb.GenerateResponse{
			PromptInfo: &vllmpb.PromptInfo{Media: []*vllmpb.MediaItem{item}},
		})
	})
	encode, err := NewEncodeStep(gw, nil)
	require.NoError(t, err)
	prefill, err := NewPrefillStep(gw, nil)
	require.NoError(t, err)

	reqCtx, _ := newRerunRequest(t, nil, false)
	require.ErrorIs(t, encode.Execute(t.Context(), reqCtx), vllmwire.ErrMalformed)
	reqCtx, _ = newRerunRequest(t, nil, false)
	require.NoError(t, prefill.Execute(t.Context(), reqCtx))
}

func TestVLLMGRPC_FullMediaWithoutEncode(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	makeMediaReq := func() vllmwire.Request {
		return scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
			Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 32000, 32000, 2}}},
			Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 16},
			Media: []*vllmpb.MediaItem{
				{
					Modality: vllmpb.Modality_MODALITY_IMAGE,
					Uuid:     "uuid-img-42",
					Source: &vllmpb.MediaItem_Features{
						Features: &vllmpb.PreprocessedMediaFeatures{
							Identifier: "mm-hash-42",
							Offset:     1,
							Length:     2,
							MmHash:     proto.String("mm-hash-42"),
							Kwargs:     []byte("ipc-tensor-payload"),
						},
					},
				},
				{
					Modality: vllmpb.Modality_MODALITY_IMAGE,
					Uuid:     "uuid-raw-43",
					Source:   &vllmpb.MediaItem_RawBytes{RawBytes: []byte("raw-pixel-payload")},
				},
			},
		})
	}

	t.Run("prefill_then_decode_without_encode_sends_full_media_to_both", func(t *testing.T) {
		var (
			mu         sync.Mutex
			prefillReq *vllmpb.GenerateRequest
			decodeReq  *vllmpb.GenerateRequest
		)
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var genReq vllmpb.GenerateRequest
			grpctest.ReadRequest(t, r, &genReq)
			switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
			case gateway.PhasePrefill:
				mu.Lock()
				prefillReq = proto.Clone(&genReq).(*vllmpb.GenerateRequest)
				mu.Unlock()
				grpctest.WriteFrames(t, w, &vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 4},
					Outputs: &vllmpb.SequenceOutput{
						FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1},
					},
				})
			case gateway.PhaseDecode:
				mu.Lock()
				decodeReq = proto.Clone(&genReq).(*vllmpb.GenerateRequest)
				mu.Unlock()
				grpctest.WriteFrames(t, w, &vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 4},
					Outputs: &vllmpb.SequenceOutput{
						TokenIds:   []uint32{9},
						FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_STOP, NumOutputTokens: 1},
					},
				})
			}
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		preStep, err := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.SharedStorage})
		require.NoError(t, err)
		decStep, err := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.SharedStorage})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:        "req-pd-mm",
			KVTransferParams: map[string]any{},
			ResponseWriter:   httptest.NewRecorder(),
			GRPC:             &pipeline.VLLMGRPCRequest{Req: makeMediaReq()},
		}
		require.NoError(t, preStep.Execute(ctx, reqCtx))
		require.NoError(t, decStep.Execute(ctx, reqCtx))

		mu.Lock()
		defer mu.Unlock()
		require.Len(t, prefillReq.GetMedia(), 2)
		require.Equal(t, []byte("ipc-tensor-payload"), prefillReq.GetMedia()[0].GetFeatures().GetKwargs())
		require.Equal(t, []byte("raw-pixel-payload"), prefillReq.GetMedia()[1].GetRawBytes())
		require.Len(t, decodeReq.GetMedia(), 2)
		require.Equal(t, []byte("ipc-tensor-payload"), decodeReq.GetMedia()[0].GetFeatures().GetKwargs())
		require.Equal(t, []byte("raw-pixel-payload"), decodeReq.GetMedia()[1].GetRawBytes())
	})

	t.Run("conditional_decode_probe_and_decode_only_send_full_media", func(t *testing.T) {
		var (
			mu        sync.Mutex
			probeReq  *vllmpb.GenerateRequest
			decodeReq *vllmpb.GenerateRequest
		)
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var genReq vllmpb.GenerateRequest
			grpctest.ReadRequest(t, r, &genReq)
			if r.Header.Get("Prefer") == "if-available" {
				mu.Lock()
				probeReq = proto.Clone(&genReq).(*vllmpb.GenerateRequest)
				mu.Unlock()
				grpcframe.WriteError(w, codes.FailedPrecondition, "cache miss")
				return
			}
			mu.Lock()
			decodeReq = proto.Clone(&genReq).(*vllmpb.GenerateRequest)
			mu.Unlock()
			grpctest.WriteFrames(t, w, &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{
					TokenIds:   []uint32{9},
					FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_STOP, NumOutputTokens: 1},
				},
			})
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		condStep, err := NewConditionalDecodeStep(gwClient, nil)
		require.NoError(t, err)
		decStep, err := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.SharedStorage})
		require.NoError(t, err)

		reqCtx := &pipeline.RequestContext{
			RequestID:        "req-cond-mm",
			KVTransferParams: map[string]any{},
			ResponseWriter:   httptest.NewRecorder(),
			GRPC:             &pipeline.VLLMGRPCRequest{Req: makeMediaReq()},
		}
		require.NoError(t, condStep.Execute(ctx, reqCtx))
		require.NoError(t, decStep.Execute(ctx, reqCtx))

		mu.Lock()
		defer mu.Unlock()
		require.Len(t, probeReq.GetMedia(), 2)
		require.Equal(t, []byte("ipc-tensor-payload"), probeReq.GetMedia()[0].GetFeatures().GetKwargs())
		require.Equal(t, []byte("raw-pixel-payload"), probeReq.GetMedia()[1].GetRawBytes())
		require.Len(t, decodeReq.GetMedia(), 2, "decode-only passthrough must preserve all media")
		require.Equal(t, []byte("raw-pixel-payload"), decodeReq.GetMedia()[1].GetRawBytes())
	})
}

func TestVLLMGRPC_PrefillMissingNIXLParamsKeepsDecodeCachedTokens(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		// Prefill returns num_cached_tokens=20, but NO kv_transfer_params under kv-nixl.
		grpctest.WriteFrames(t, w, &vllmpb.GenerateResponse{
			Outputs: &vllmpb.SequenceOutput{
				FinishInfo: &vllmpb.FinishInfo{
					FinishReason:    vllmpb.FinishInfo_LENGTH,
					NumOutputTokens: 1,
					NumCachedTokens: proto.Uint32(20),
				},
			},
		})
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	prefillStep, err := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)

	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-no-nixl",
		KVTransferParams: map[string]any{},
		ResponseWriter:   httptest.NewRecorder(),
		GRPC: &pipeline.VLLMGRPCRequest{
			Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
			}),
		},
	}

	require.NoError(t, prefillStep.Execute(ctx, reqCtx))
	require.Nil(t, reqCtx.PrefillCachedTokens, "missing kv_transfer_params under kv-nixl means decode recomputes prompt")
}

func TestVLLMGRPC_DecodeClassifiesTransportError(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	closedSrv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	closedURL := closedSrv.URL
	closedSrv.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: closedURL})
	decodeStep, err := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)

	rec := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-transport-err",
		KVTransferParams: map[string]any{},
		ResponseWriter:   rec,
		GRPC: &pipeline.VLLMGRPCRequest{
			Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
			}),
		},
	}

	err = decodeStep.Execute(ctx, reqCtx)
	require.Error(t, err)
	require.Equal(t, coordmetrics.ErrorCodeUpstreamTransport, coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts))
	require.Equal(t, "14", rec.Header().Get(grpcframe.HeaderStatus)) // codes.Unavailable == 14
}

func TestVLLMGRPC_FrameSegmentsWithTransferParamsAllocationBudget(t *testing.T) {
	ids := make([]uint32, 8192)
	for i := range ids {
		ids[i] = uint32(i%32000 + 1)
	}
	req := scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
		RequestId: "alloc-budget-req",
		Model:     "meta-llama/Llama-3.1-70B",
		Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: ids}},
		Stopping:  &vllmpb.StoppingCriteria{MaxNewTokens: 256, MinNewTokens: 8},
		Kv:        &vllmpb.KVCacheParameters{CacheSalt: "tenant-salt"},
	})

	nixlKV := map[string]any{
		"do_remote_prefill": true,
		"do_remote_decode":  false,
		"remote_engine_id":  "eng-prefill-1",
		"remote_host":       "10.1.2.3",
		"remote_port":       json.Number("5557"),
		"remote_block_ids":  []any{json.Number("11"), json.Number("12"), json.Number("13"), json.Number("14")},
	}

	prefillAllocs := testing.AllocsPerRun(100, func() {
		segs, err := req.FrameSegments(vllmwire.LegOptions{
			CapSingleToken:   true,
			KVTransferParams: nixlKV,
		})
		if err != nil || len(segs) == 0 {
			t.Fatalf("FrameSegments prefill: %v", err)
		}
	})
	decodeAllocs := testing.AllocsPerRun(100, func() {
		segs, err := req.FrameSegments(vllmwire.LegOptions{
			KVTransferParams: nixlKV,
		})
		if err != nil || len(segs) == 0 {
			t.Fatalf("FrameSegments decode: %v", err)
		}
	})
	require.LessOrEqual(t, prefillAllocs, 4.0, "prefill FrameSegments with NIXL KV must not regress to structpb allocations")
	require.LessOrEqual(t, decodeAllocs, 4.0, "decode FrameSegments with NIXL KV must not regress to structpb allocations")
}

func TestBuildHTTPGenerateResponse_OutputMode(t *testing.T) {
	reqCtx := &pipeline.RequestContext{
		RequestID: "req-out-mode",
		Model:     "llama",
	}
	genResp := &vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 4},
		Outputs: &vllmpb.SequenceOutput{
			NumTokens: 1,
			TokenIds:  []uint32{7},
			Text:      "",
			FinishInfo: &vllmpb.FinishInfo{
				FinishReason:    vllmpb.FinishInfo_STOP,
				NumOutputTokens: 1,
			},
		},
	}

	tokResp := buildHTTPGenerateResponse(reqCtx, &pipeline.HTTPGenerateReply{}, genResp)
	tokRaw, err := json.Marshal(&tokResp)
	require.NoError(t, err)
	var tokMap map[string]any
	require.NoError(t, json.Unmarshal(tokRaw, &tokMap))
	require.Equal(t, pipeline.GenerateOutputModeTokens, tokMap["output_mode"])
	_, hasTokText := tokMap["choices"].([]any)[0].(map[string]any)["text"]
	require.False(t, hasTokText)

	txtResp := buildHTTPGenerateResponse(reqCtx, &pipeline.HTTPGenerateReply{OutputMode: pipeline.GenerateOutputModeText}, genResp)
	txtRaw, err := json.Marshal(&txtResp)
	require.NoError(t, err)
	var txtMap map[string]any
	require.NoError(t, json.Unmarshal(txtRaw, &txtMap))
	require.Equal(t, pipeline.GenerateOutputModeText, txtMap["output_mode"])
	txtVal, hasTxtText := txtMap["choices"].([]any)[0].(map[string]any)["text"]
	require.True(t, hasTxtText)
	require.Equal(t, "", txtVal)
}

func TestVLLMGRPC_ResponseHeadersFlowFromConditionalDecodeMiss(t *testing.T) {
	for _, deferral := range []string{"http_204", "http_412", "trailers_only_failed_precondition", "failed_precondition_trailer"} {
		t.Run(deferral, func(t *testing.T) {
			decodeFrame := grpctest.Frame(t, &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{
					TokenIds:   []uint32{9},
					FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_STOP, NumOutputTokens: 1},
				},
			})
			var (
				mu            sync.Mutex
				decodeHeaders http.Header
			)
			gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				if r.Header.Get("Prefer") == "if-available" {
					w.Header().Set("X-LLM-D-Disagg-Revision", "revision-b")
					switch deferral {
					case "http_204":
						w.WriteHeader(http.StatusNoContent)
					case "http_412":
						w.WriteHeader(http.StatusPreconditionFailed)
					case "trailers_only_failed_precondition":
						grpcframe.WriteError(w, codes.FailedPrecondition, "cache miss")
					case "failed_precondition_trailer":
						w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
						w.WriteHeader(http.StatusOK)
						w.(http.Flusher).Flush()
						grpctest.WriteStatusTrailer(w, codes.FailedPrecondition, "cache miss")
					}
					return
				}
				mu.Lock()
				decodeHeaders = r.Header.Clone()
				mu.Unlock()
				w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(decodeFrame)
				grpctest.WriteStatusTrailer(w, codes.OK, "")
			}))

			gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
			condStep, err := NewConditionalDecodeStep(gwClient, nil)
			require.NoError(t, err)
			decStep, err := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.SharedStorage})
			require.NoError(t, err)
			p, err := pipeline.NewWithForwardResponseHeaders(
				[]pipeline.Step{condStep, decStep}, []string{"X-LLM-D-Disagg-Revision"})
			require.NoError(t, err)

			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-cond-revision",
				OriginalPath:     vllmpb.Inference_Generate_FullMethodName,
				KVTransferParams: map[string]any{},
				ResponseWriter:   httptest.NewRecorder(),
				GRPC: &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
					Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
				})},
			}
			require.NoError(t, p.Execute(t.Context(), reqCtx))

			mu.Lock()
			defer mu.Unlock()
			require.NotNil(t, decodeHeaders, "decode leg did not run")
			require.Equal(t, "revision-b", decodeHeaders.Get("X-LLM-D-Disagg-Revision"))
		})
	}
}

func TestUnaryTokenClientGetsMergedStreamedResponse(t *testing.T) {
	// force_stream turns the merge on. The per-request size is above the 64 MiB
	// message limit, so that limit is the merge ceiling here.
	const (
		mergeBufferSize     = "1GiB"
		mergeMaxRequestSize = "128MiB"
	)
	cand := func(id uint32) *vllmpb.CandidateTokenInfo {
		return &vllmpb.CandidateTokenInfo{Tokens: []*vllmpb.CandidateTokenInfo_TokenInfo{{Id: id, Logprob: -1, Rank: 1}}}
	}
	finish := &vllmpb.FinishInfo{
		FinishReason:    vllmpb.FinishInfo_STOP,
		NumOutputTokens: 4,
		NumCachedTokens: proto.Uint32(0),
	}
	// vLLM GenerateStream sends prompt_info on the first frame and
	// finish_info / sampling_mask on the last.
	threeFrames := []*vllmpb.GenerateResponse{
		{
			PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 5},
			Outputs: &vllmpb.SequenceOutput{
				Text: "Hello", NumTokens: 2, TokenIds: []uint32{11, 12},
				Logprobs: []float32{-0.1, -0.2}, Ranks: []uint32{1, 2},
				CandidateTokens: []*vllmpb.CandidateTokenInfo{cand(11), cand(12)},
			},
		},
		{
			Outputs: &vllmpb.SequenceOutput{
				Text: " ", NumTokens: 1, TokenIds: []uint32{13},
				Logprobs: []float32{-0.3}, Ranks: []uint32{3},
				CandidateTokens: []*vllmpb.CandidateTokenInfo{cand(13)},
			},
		},
		{
			Outputs: &vllmpb.SequenceOutput{
				Text: "world", NumTokens: 1, TokenIds: []uint32{14},
				Logprobs: []float32{-0.4}, Ranks: []uint32{4},
				CandidateTokens: []*vllmpb.CandidateTokenInfo{cand(14)},
				FinishInfo:      finish,
				SamplingMask:    []*vllmpb.TokenIds{{Ids: []uint32{14, 15}}},
			},
		},
	}
	mergedThree := &vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 5},
		Outputs: &vllmpb.SequenceOutput{
			Text: "Hello world", NumTokens: 4, TokenIds: []uint32{11, 12, 13, 14},
			Logprobs: []float32{-0.1, -0.2, -0.3, -0.4}, Ranks: []uint32{1, 2, 3, 4},
			CandidateTokens: []*vllmpb.CandidateTokenInfo{cand(11), cand(12), cand(13), cand(14)},
			FinishInfo:      finish,
			SamplingMask:    []*vllmpb.TokenIds{{Ids: []uint32{14, 15}}},
		},
	}
	// finish_info and sampling_mask arrive on a middle frame; the last frame
	// carries neither.
	finishMidFrames := []*vllmpb.GenerateResponse{
		threeFrames[0],
		threeFrames[2],
		{Outputs: &vllmpb.SequenceOutput{Text: "!", NumTokens: 1, TokenIds: []uint32{15}}},
	}
	mergedFinishMid := &vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 5},
		Outputs: &vllmpb.SequenceOutput{
			Text: "Helloworld!", NumTokens: 4, TokenIds: []uint32{11, 12, 14, 15},
			Logprobs: []float32{-0.1, -0.2, -0.4}, Ranks: []uint32{1, 2, 4},
			CandidateTokens: []*vllmpb.CandidateTokenInfo{cand(11), cand(12), cand(14)},
			FinishInfo:      finish,
			SamplingMask:    []*vllmpb.TokenIds{{Ids: []uint32{14, 15}}},
		},
	}
	// withUnknown returns a copy of m carrying raw unknown-field bytes, as a
	// newer worker proto would send.
	withUnknown := func(m proto.Message, raw []byte) proto.Message {
		m = proto.Clone(m)
		m.ProtoReflect().SetUnknown(raw)
		return m
	}
	unknownTop := protowire.AppendVarint(protowire.AppendTag(nil, 9001, protowire.VarintType), 7)
	unknownOut := protowire.AppendBytes(protowire.AppendTag(nil, 9002, protowire.BytesType), []byte("x"))
	unknownFrames := []*vllmpb.GenerateResponse{
		withUnknown(threeFrames[0], unknownTop).(*vllmpb.GenerateResponse),
		threeFrames[1],
		{Outputs: withUnknown(threeFrames[2].GetOutputs(), unknownOut).(*vllmpb.SequenceOutput)},
	}
	mergedUnknown := withUnknown(mergedThree, unknownTop).(*vllmpb.GenerateResponse)
	mergedUnknown.Outputs = withUnknown(mergedThree.GetOutputs(), unknownOut).(*vllmpb.SequenceOutput)
	// A truncated tag makes the frame fail to parse.
	badFrame := withUnknown(grpctest.DefaultVLLMResponse(), []byte{0xff, 0xff}).(*vllmpb.GenerateResponse)
	// Two frames under the per-frame limit whose sum exceeds the merge limit.
	bigText := strings.Repeat("a", maxGRPCFrameBytes/2+1)
	bigFrames := []*vllmpb.GenerateResponse{
		{Outputs: &vllmpb.SequenceOutput{Text: bigText, NumTokens: 1, TokenIds: []uint32{11}}},
		{Outputs: &vllmpb.SequenceOutput{Text: bigText, NumTokens: 1, TokenIds: []uint32{12}}},
	}
	// abortAfterOneFrame resets the stream after one frame, before trailers.
	abortAfterOneFrame := func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.WriteHeader(http.StatusOK)
		b, err := grpcframe.MarshalProto(threeFrames[0])
		if err != nil {
			panic(err)
		}
		_, _ = w.Write(b)
		w.(http.Flusher).Flush()
		panic(http.ErrAbortHandler)
	}
	oneFrame := []*vllmpb.GenerateResponse{grpctest.DefaultVLLMResponse()}
	prefillFrame := []*vllmpb.GenerateResponse{{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 5},
		Outputs:    &vllmpb.SequenceOutput{FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1}},
	}}
	ecOut, err := structpb.NewStruct(map[string]any{"img-1": map[string]any{"remote_host": "10.0.0.1"}})
	require.NoError(t, err)
	encodeFrame := []*vllmpb.GenerateResponse{{
		Outputs: &vllmpb.SequenceOutput{FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1, EcTransferParams: ecOut}},
	}}

	textReq := &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3, 4, 5}}}}
	mediaReq := &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 32000, 2}}},
		Media: []*vllmpb.MediaItem{{
			Modality: vllmpb.Modality_MODALITY_IMAGE,
			Uuid:     "img-1",
			Source:   &vllmpb.MediaItem_DataUri{DataUri: "data:image/png;base64,AAAA"},
		}},
	}

	type httpWant struct {
		text             string
		tokenIDs         []uint32
		finishReason     string
		promptTokens     int
		completionTokens int
	}

	tests := []struct {
		name    string
		step    string // encode, prefill, conditional-decode, decode
		stream  bool
		http    bool
		req     *vllmpb.GenerateRequest
		frames  []*vllmpb.GenerateResponse
		respErr error // gRPC status the worker ends the stream with
		// handler replaces the scripted worker; the call is not recorded.
		handler http.HandlerFunc

		wantPath string
		wantErr  bool
		// wantCode is the grpc-status a unary gRPC client sees on error.
		wantCode codes.Code
		// wantStatus is the upstream HTTP status an HTTP client's error
		// carries; 0 is a 502 transport-class failure.
		wantStatus int
		wantErrIs  error
		// wantDeferred means conditional-decode leaves the request to the
		// rest of the pipeline.
		wantDeferred bool
		// wantClient is the gRPC frames the client receives; nil means none.
		wantClient []*vllmpb.GenerateResponse
		wantHTTP   *httpWant
	}{
		{
			name: "decode unary client with one worker frame gets that frame", step: "decode",
			req: textReq, frames: oneFrame,
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantClient: oneFrame,
		},
		{
			name: "decode unary client with three worker frames gets one merged frame", step: "decode",
			req: textReq, frames: threeFrames,
			wantPath:   vllmpb.Inference_GenerateStream_FullMethodName,
			wantClient: []*vllmpb.GenerateResponse{mergedThree},
		},
		{
			name: "conditional-decode unary client with one worker frame gets that frame", step: "conditional-decode",
			req: textReq, frames: oneFrame,
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantClient: oneFrame,
		},
		{
			name: "conditional-decode unary client with three worker frames gets one merged frame", step: "conditional-decode",
			req: textReq, frames: threeFrames,
			wantPath:   vllmpb.Inference_GenerateStream_FullMethodName,
			wantClient: []*vllmpb.GenerateResponse{mergedThree},
		},
		{
			name: "decode streaming client gets worker frames unchanged", step: "decode", stream: true,
			req: textReq, frames: threeFrames,
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantClient: threeFrames,
		},
		{
			name: "decode HTTP generate stream false builds one JSON body from all frames", step: "decode", http: true,
			req: textReq, frames: threeFrames,
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName,
			wantHTTP: &httpWant{
				text: "Hello world", tokenIDs: []uint32{11, 12, 13, 14},
				finishReason: "stop", promptTokens: 5, completionTokens: 4,
			},
		},
		{
			name: "decode unary client gets the worker error and no frame when the stream fails after frames", step: "decode",
			req: textReq, frames: threeFrames[:2], respErr: status.Error(codes.Internal, "engine died"),
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantErr: true, wantCode: codes.Internal,
		},
		{
			name: "decode HTTP generate stream false writes nothing when the stream fails after frames", step: "decode", http: true,
			req: textReq, frames: threeFrames[:2], respErr: status.Error(codes.Internal, "engine died"),
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantErr: true, wantStatus: http.StatusBadGateway,
		},
		{
			name: "decode unary client fails with no worker frame and OK status", step: "decode",
			req:      textReq,
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantErr: true, wantCode: codes.Internal,
		},
		{
			name: "decode HTTP generate stream false fails with no worker frame and OK status", step: "decode", http: true,
			req:      textReq,
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantErr: true,
		},
		{
			name: "decode unary client keeps unknown fields from worker frames", step: "decode",
			req: textReq, frames: unknownFrames,
			wantPath:   vllmpb.Inference_GenerateStream_FullMethodName,
			wantClient: []*vllmpb.GenerateResponse{mergedUnknown},
		},
		{
			name: "decode unary client keeps finish_info and sampling_mask sent before the last frame", step: "decode",
			req: textReq, frames: finishMidFrames,
			wantPath:   vllmpb.Inference_GenerateStream_FullMethodName,
			wantClient: []*vllmpb.GenerateResponse{mergedFinishMid},
		},
		{
			name: "decode unary client fails when a worker frame does not parse", step: "decode",
			req: textReq, frames: []*vllmpb.GenerateResponse{threeFrames[0], badFrame},
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantErr: true, wantCode: codes.Internal,
		},
		{
			name: "decode HTTP generate stream false fails when a worker frame does not parse", step: "decode", http: true,
			req: textReq, frames: []*vllmpb.GenerateResponse{threeFrames[0], badFrame},
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantErr: true,
		},
		{
			name: "decode unary client fails when worker frames together exceed the message limit", step: "decode",
			req: textReq, frames: bigFrames,
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantErr: true, wantCode: codes.Unavailable,
			wantErrIs: grpcframe.ErrTooLarge,
		},
		{
			name: "decode unary client fails when the worker stream resets after a frame", step: "decode",
			req: textReq, handler: abortAfterOneFrame,
			wantErr: true, wantCode: codes.Unavailable,
		},
		{
			name: "decode HTTP generate stream false fails when the worker stream resets after a frame", step: "decode", http: true,
			req: textReq, handler: abortAfterOneFrame,
			wantErr: true,
		},
		{
			name: "conditional-decode unary client defers on cache miss", step: "conditional-decode",
			req: textReq, respErr: status.Error(codes.FailedPrecondition, "kv cache miss"),
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantDeferred: true,
		},
		{
			name: "conditional-decode unary client defers on cache miss after frames", step: "conditional-decode",
			req: textReq, frames: oneFrame, respErr: status.Error(codes.FailedPrecondition, "kv cache miss"),
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantDeferred: true,
		},
		{
			name: "conditional-decode HTTP generate stream false defers on cache miss after frames", step: "conditional-decode", http: true,
			req: textReq, frames: oneFrame, respErr: status.Error(codes.FailedPrecondition, "kv cache miss"),
			wantPath: vllmpb.Inference_GenerateStream_FullMethodName, wantDeferred: true,
		},
		{
			name: "prefill stays unary", step: "prefill",
			req: textReq, frames: prefillFrame,
			wantPath: vllmpb.Inference_Generate_FullMethodName,
		},
		{
			name: "encode stays unary", step: "encode",
			req: mediaReq, frames: encodeFrame,
			wantPath: vllmpb.Inference_Generate_FullMethodName,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()

			up := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{
				Respond: func(grpctest.VLLMCall) ([]*vllmpb.GenerateResponse, error) { return tc.frames, tc.respErr },
			})
			upURL := up.URL()
			if tc.handler != nil {
				upURL = grpctest.NewH2CServer(t, tc.handler).URL
			}
			gwClient := gateway.New(config.GatewayConfig{Address: upURL})

			rec := httptest.NewRecorder()
			vllmReq := &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, tc.req)}
			if tc.http {
				vllmReq.HTTP = &pipeline.HTTPGenerateReply{OutputMode: pipeline.GenerateOutputModeText}
			}
			reqCtx := &pipeline.RequestContext{
				RequestID:        "req-merge",
				Model:            "llama",
				Stream:           tc.stream,
				KVTransferParams: map[string]any{},
				ResponseWriter:   rec,
				GRPC:             vllmReq,
			}

			switch tc.step {
			case "decode":
				s, err := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.SharedStorage})
				require.NoError(t, err)
				require.NoError(t, EnableForceStream([]pipeline.Step{s}, mergeBufferSize, mergeMaxRequestSize, ""))
				if execErr := s.Execute(ctx, reqCtx); tc.wantErr {
					require.Error(t, execErr)
					if tc.wantErrIs != nil {
						require.ErrorIs(t, execErr, tc.wantErrIs)
					}
					if tc.http {
						upstreamErr, ok := errors.AsType[*pipeline.UpstreamError](execErr)
						require.True(t, ok, "HTTP client error must be an upstream error: %v", execErr)
						require.Equal(t, tc.wantStatus, upstreamErr.StatusCode)
					} else {
						require.Equal(t, strconv.Itoa(int(tc.wantCode)), rec.Header().Get(grpcframe.HeaderStatus), "client grpc-status")
					}
				} else {
					require.NoError(t, execErr)
				}
			case "conditional-decode":
				s, err := NewConditionalDecodeStep(gwClient, nil)
				require.NoError(t, err)
				require.NoError(t, EnableForceStream([]pipeline.Step{s}, mergeBufferSize, mergeMaxRequestSize, ""))
				if execErr := s.Execute(ctx, reqCtx); tc.wantDeferred {
					require.NoError(t, execErr)
				} else {
					require.ErrorIs(t, execErr, pipeline.ErrPipelineDone)
				}
			case "prefill":
				s, err := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.SharedStorage})
				require.NoError(t, err)
				require.NoError(t, s.Execute(ctx, reqCtx))
			case "encode":
				s, err := NewEncodeStep(gwClient, map[string]any{ParamECConnector: ec.NIXL})
				require.NoError(t, err)
				require.NoError(t, s.Execute(ctx, reqCtx))
			default:
				t.Fatalf("unknown step %q", tc.step)
			}

			if tc.handler == nil {
				calls := up.Calls()
				require.Len(t, calls, 1)
				require.Equal(t, tc.wantPath, calls[0].Path, "worker RPC method")
			}

			switch {
			case tc.wantHTTP != nil:
				var got httpGenerateUnaryResponse
				require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &got))
				choice := got.Choices[0]
				require.NotNil(t, choice.Text)
				require.Equal(t, tc.wantHTTP.text, *choice.Text)
				require.Equal(t, tc.wantHTTP.tokenIDs, choice.TokenIDs)
				require.NotNil(t, choice.FinishReason)
				require.Equal(t, tc.wantHTTP.finishReason, *choice.FinishReason)
				require.NotNil(t, choice.Logprobs)
				require.Len(t, choice.Logprobs.Content, len(tc.wantHTTP.tokenIDs))
				require.Equal(t, tc.wantHTTP.promptTokens, got.Usage.PromptTokens)
				require.Equal(t, tc.wantHTTP.completionTokens, got.Usage.CompletionTokens)
			case tc.wantClient != nil:
				raw := grpctest.ReadFrames(t, rec.Body)
				got := make([]*vllmpb.GenerateResponse, len(raw))
				for i, f := range raw {
					got[i] = &vllmpb.GenerateResponse{}
					grpctest.Unmarshal(t, f, got[i])
				}
				require.Empty(t, cmp.Diff(tc.wantClient, got, protocmp.Transform()), "client frames (-want +got)")
			case tc.http || tc.wantDeferred:
				require.Zero(t, rec.Body.Len(), "step must not write to the client")
			default:
				require.Empty(t, grpctest.ReadFrames(t, rec.Body), "client must get no message")
			}
		})
	}
}

// A merged stream that is malformed (a frame that does not parse, or no frame
// with OK status) is an upstream fault, not a transport one: the client gets
// INTERNAL and conditional-decode counts an error probe. A mid-stream reset
// stays a transport error.
func TestUnaryTokenClientGetsInternalWhenMergedStreamIsMalformed(t *testing.T) {
	// A truncated tag makes the frame fail to parse.
	badFrame := proto.Clone(grpctest.DefaultVLLMResponse()).(*vllmpb.GenerateResponse)
	badFrame.ProtoReflect().SetUnknown([]byte{0xff, 0xff})
	abortAfterOneFrame := func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.WriteHeader(http.StatusOK)
		b, err := grpcframe.MarshalProto(grpctest.DefaultVLLMResponse())
		if err != nil {
			panic(err)
		}
		_, _ = w.Write(b)
		w.(http.Flusher).Flush()
		panic(http.ErrAbortHandler)
	}
	textReq := &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}}}

	tests := []struct {
		name    string
		http    bool
		frames  []*vllmpb.GenerateResponse
		handler http.HandlerFunc
		// wantProbe is the conditional-decode probe result counted once.
		wantProbe string
		// wantCode is the grpc-status a gRPC client sees.
		wantCode codes.Code
	}{
		{
			name:      "gRPC client gets INTERNAL when a worker frame does not parse",
			frames:    []*vllmpb.GenerateResponse{grpctest.DefaultVLLMResponse(), badFrame},
			wantProbe: coordmetrics.ProbeResultError, wantCode: codes.Internal,
		},
		{
			name:      "gRPC client gets INTERNAL when the worker sends no frame and OK status",
			wantProbe: coordmetrics.ProbeResultError, wantCode: codes.Internal,
		},
		{
			name: "HTTP generate stream false counts an error probe when a worker frame does not parse", http: true,
			frames:    []*vllmpb.GenerateResponse{grpctest.DefaultVLLMResponse(), badFrame},
			wantProbe: coordmetrics.ProbeResultError,
		},
		{
			name: "HTTP generate stream false counts an error probe when the worker sends no frame and OK status", http: true,
			wantProbe: coordmetrics.ProbeResultError,
		},
		{
			name:      "gRPC client still gets UNAVAILABLE when the worker stream resets after a frame",
			handler:   abortAfterOneFrame,
			wantProbe: coordmetrics.ProbeResultTransportError, wantCode: codes.Unavailable,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			up := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{
				Respond: func(grpctest.VLLMCall) ([]*vllmpb.GenerateResponse, error) { return tc.frames, nil },
			})
			upURL := up.URL()
			if tc.handler != nil {
				upURL = grpctest.NewH2CServer(t, tc.handler).URL
			}
			reg := prometheus.NewRegistry()
			require.NoError(t, coordmetrics.Register(reg))
			coordmetrics.Reset()
			s, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: upURL}), nil)
			require.NoError(t, err)
			require.NoError(t, EnableForceStream([]pipeline.Step{s}, "1GiB", "128MiB", ""))

			rec := httptest.NewRecorder()
			vllmReq := &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, textReq)}
			if tc.http {
				vllmReq.HTTP = &pipeline.HTTPGenerateReply{OutputMode: pipeline.GenerateOutputModeText}
			}
			execErr := s.Execute(ctx, &pipeline.RequestContext{
				RequestID: "req-malformed", Model: "llama", KVTransferParams: map[string]any{},
				ResponseWriter: rec, GRPC: vllmReq,
			})

			require.Error(t, execErr, "the step must fail, not defer")
			require.NotErrorIs(t, execErr, pipeline.ErrPipelineDone)
			if tc.http {
				// The HTTP handler writes the error, so the step must leave the
				// response untouched.
				var written *pipeline.ResponseWrittenError
				require.False(t, errors.As(execErr, &written), "HTTP client must get an unwritten error, got %v", execErr)
				var upstream *pipeline.UpstreamError
				require.ErrorAs(t, execErr, &upstream)
				require.Zero(t, rec.Body.Len(), "HTTP client body")
				require.Empty(t, rec.Header().Get(grpcframe.HeaderStatus), "HTTP client grpc-status")
			} else {
				require.Equal(t, strconv.Itoa(int(tc.wantCode)), rec.Header().Get(grpcframe.HeaderStatus), "client grpc-status")
			}
			for _, result := range []string{coordmetrics.ProbeResultTransportError, coordmetrics.ProbeResultError} {
				want := 0.0
				if result == tc.wantProbe {
					want = 1
				}
				require.InDelta(t, want, probeCount(t, reg, result), 1e-9, "probe result %q", result)
			}
		})
	}
}

func TestVLLMGRPC_SignsOnlyTransferLegs(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte("test-shared-secret-key-000000001")}, 0)
	require.NoError(t, err)

	type legCall struct {
		phase   string
		prefer  string
		authHdr string
		rawBody []byte
	}
	var (
		mu    sync.Mutex
		calls []legCall
	)
	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, readErr := io.ReadAll(r.Body)
		if readErr != nil {
			t.Errorf("read gRPC request body: %v", readErr)
			return
		}
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		prefer := r.Header.Get("Prefer")
		mu.Lock()
		calls = append(calls, legCall{
			phase:   phase,
			prefer:  prefer,
			authHdr: r.Header.Get(reqcommon.TrustedCallerAuthHeaderKey),
			rawBody: raw,
		})
		mu.Unlock()

		if prefer == "if-available" {
			w.WriteHeader(http.StatusPreconditionFailed)
			return
		}
		switch phase {
		case gateway.PhaseEncode:
			ecStruct, sErr := structpb.NewStruct(map[string]any{
				"hash-img-1": map[string]any{"remote_host": "10.9.0.1", "remote_port": 5555},
			})
			if sErr != nil {
				t.Errorf("build ec_transfer_params struct: %v", sErr)
				return
			}
			grpctest.WriteFrames(t, w, &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{
					FinishInfo: &vllmpb.FinishInfo{
						FinishReason:     vllmpb.FinishInfo_LENGTH,
						NumOutputTokens:  1,
						EcTransferParams: ecStruct,
					},
				},
			})
		case gateway.PhasePrefill:
			kvStruct, sErr := structpb.NewStruct(map[string]any{
				"remote_host": "10.9.0.2",
				"remote_port": 6666,
			})
			if sErr != nil {
				t.Errorf("build kv_transfer_params struct: %v", sErr)
				return
			}
			grpctest.WriteFrames(t, w, &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{
					FinishInfo: &vllmpb.FinishInfo{
						FinishReason:     vllmpb.FinishInfo_LENGTH,
						NumOutputTokens:  1,
						KvTransferParams: kvStruct,
					},
				},
			})
		case gateway.PhaseDecode:
			grpctest.WriteFrames(t, w, &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{
					TokenIds: []uint32{42},
					FinishInfo: &vllmpb.FinishInfo{
						FinishReason:    vllmpb.FinishInfo_STOP,
						NumOutputTokens: 1,
					},
				},
			})
		default:
			t.Errorf("unexpected phase %q", phase)
		}
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL}, gateway.WithTrustedCallerAuth(auth))
	condStep, err := NewConditionalDecodeStep(gwClient, nil)
	require.NoError(t, err)
	encodeStep, err := NewEncodeStep(gwClient, map[string]any{ParamECConnector: ec.NIXL})
	require.NoError(t, err)
	prefillStep, err := NewPrefillStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL, ParamECConnector: ec.NIXL})
	require.NoError(t, err)
	decodeStep, err := NewDecodeStep(gwClient, map[string]any{ParamKVConnector: kv.NIXL, ParamECConnector: ec.NIXL})
	require.NoError(t, err)

	reqCtx := &pipeline.RequestContext{
		RequestID:        "req-grpc-auth-legs",
		KVTransferParams: map[string]any{},
		ResponseWriter:   httptest.NewRecorder(),
		GRPC: &pipeline.VLLMGRPCRequest{
			Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
				Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 32000, 2}}},
				Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 16},
				Media: []*vllmpb.MediaItem{
					{
						Modality: vllmpb.Modality_MODALITY_IMAGE,
						Uuid:     "hash-img-1",
						Source:   &vllmpb.MediaItem_DataUri{DataUri: "data:image/png;base64,AAAA"},
					},
				},
			}),
		},
	}

	require.NoError(t, condStep.Execute(ctx, reqCtx))
	require.NoError(t, encodeStep.Execute(ctx, reqCtx))
	require.NoError(t, prefillStep.Execute(ctx, reqCtx))
	require.NoError(t, decodeStep.Execute(ctx, reqCtx))

	mu.Lock()
	defer mu.Unlock()
	require.Len(t, calls, 4)

	// Conditional-decode and encode carry no transfer params and stay unsigned.
	require.Equal(t, "if-available", calls[0].prefer)
	require.Empty(t, calls[0].authHdr)
	require.Equal(t, gateway.PhaseEncode, calls[1].phase)
	require.Empty(t, calls[1].authHdr)

	// Prefill and decode carry transfer params and carry valid signatures.
	require.Equal(t, gateway.PhasePrefill, calls[2].phase)
	require.NoError(t, auth.Verify(calls[2].authHdr, calls[2].phase, calls[2].rawBody))
	require.Equal(t, gateway.PhaseDecode, calls[3].phase)
	require.NoError(t, auth.Verify(calls[3].authHdr, calls[3].phase, calls[3].rawBody))
}

func TestUnaryVLLMResponseRejectsOversizedHeader(t *testing.T) {
	header := make([]byte, grpcframe.HeaderLen)
	require.NoError(t, grpcframe.PutHeader(header, reqcommon.MaxPrefillResponseBytes-grpcframe.HeaderLen+1))
	resp := &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(bytes.NewReader(header))}
	defer resp.Body.Close()
	_, err := readUnaryVLLMResponse(t.Context(), logr.Discard(), PrefillStepName, &pipeline.RequestContext{}, resp, false)
	require.ErrorIs(t, err, grpcframe.ErrTooLarge)
}

func TestNewVLLMParityIDsForwarded(t *testing.T) {
	textReq := &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
	})}
	idsReq := &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2}}},
	})}
	for _, tc := range []struct {
		name             string
		req              *pipeline.VLLMGRPCRequest
		preparedTokenIDs bool
		want             bool
	}{
		{name: "text_without_prepared_prompt", req: textReq, preparedTokenIDs: false, want: false},
		{name: "text_with_prepared_prompt", req: textReq, preparedTokenIDs: true, want: true},
		{name: "token_ids_without_prepared_prompt", req: idsReq, preparedTokenIDs: false, want: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := newVLLMParity(promptTokenParityWarn, tc.req, tc.preparedTokenIDs)
			require.Equal(t, tc.want, got.idsForwarded)
		})
	}
}
