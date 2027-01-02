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

package vllmwire

import (
	"bytes"
	"encoding/json"
	"math"
	"slices"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/protoscan"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
)

func mustMarshal(t testing.TB, m proto.Message) []byte {
	t.Helper()
	b, err := proto.Marshal(m)
	require.NoError(t, err)
	return b
}

func mustStruct(t testing.TB, m map[string]any) *structpb.Struct {
	t.Helper()
	st, err := structpb.NewStruct(m)
	require.NoError(t, err)
	return st
}

func decodeRequestFrame(t testing.TB, framed []byte) *vllmpb.GenerateRequest {
	t.Helper()
	payload, err := grpcframe.ParsePayload(framed)
	require.NoError(t, err)
	require.Len(t, framed, grpcframe.HeaderLen+len(payload))
	var got vllmpb.GenerateRequest
	require.NoError(t, proto.Unmarshal(payload, &got))
	return &got
}

func decodeResponseFrame(t testing.TB, framed []byte) *vllmpb.GenerateResponse {
	t.Helper()
	payload, err := grpcframe.ParsePayload(framed)
	require.NoError(t, err)
	require.Len(t, framed, grpcframe.HeaderLen+len(payload))
	var got vllmpb.GenerateResponse
	require.NoError(t, proto.Unmarshal(payload, &got))
	return &got
}

func requireProtoEqual(t testing.TB, want, got proto.Message) {
	t.Helper()
	if diff := cmp.Diff(want, got, protocmp.Transform()); diff != "" {
		t.Fatalf("mismatch (-want +got):\n%s", diff)
	}
}

func concat(parts ...[]byte) []byte {
	return bytes.Join(parts, nil)
}

// sampleGenerateRequest covers every top-level field, spoofed client
// transfer params, and both raw and preprocessed media.
func sampleGenerateRequest(t testing.TB) *vllmpb.GenerateRequest {
	t.Helper()
	return &vllmpb.GenerateRequest{
		RequestId:   "req-123",
		Model:       "meta-llama/Llama-3.1-8B-Instruct",
		Prompt:      &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{128000, 9906, 1917, 128009}}},
		Temperature: proto.Float32(0.7),
		Sampling: &vllmpb.RandomSampling{
			NumSequences: 1,
			TopK:         proto.Uint32(40),
			TopP:         proto.Float32(0.95),
			MinP:         proto.Float32(0.05),
			Seed:         proto.Int64(42),
		},
		Decoding: &vllmpb.DecodingParameters{
			PresencePenalty:        proto.Float32(0.1),
			FrequencyPenalty:       proto.Float32(0.2),
			RepetitionPenalty:      proto.Float32(1.05),
			AllowedTokenIds:        []uint32{1, 2, 3},
			LegacyStructuredOutput: &vllmpb.DecodingParameters_JsonObject{JsonObject: true},
		},
		Stopping: &vllmpb.StoppingCriteria{
			MaxNewTokens:        128,
			MinNewTokens:        16,
			StopTokenIds:        []uint32{128001, 128009},
			StopStrings:         []string{"</end>"},
			IncludeStopStrings:  true,
			IgnoreEos:           true,
			ThinkingTokenBudget: proto.Int64(64),
		},
		Response: &vllmpb.ResponseOptions{
			OutputText:        proto.Bool(true),
			OutputTokenIds:    true,
			SkipSpecialTokens: proto.Bool(false),
		},
		Kv: &vllmpb.KVCacheParameters{
			BypassPrefixCache:        true,
			CacheSalt:                "tenant-salt-1",
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: mustStruct(t, map[string]any{"spoofed_kv": "evil"})},
			EcTransferParamsEncoding: &vllmpb.KVCacheParameters_EcTransferParams{EcTransferParams: mustStruct(t, map[string]any{"spoofed_ec": "evil"})},
		},
		TruncatePromptTokens: 2048,
		Priority:             3,
		SessionId:            proto.String("sess-1"),
		Media: []*vllmpb.MediaItem{
			{
				Modality: vllmpb.Modality_MODALITY_IMAGE,
				Source:   &vllmpb.MediaItem_RawBytes{RawBytes: bytes.Repeat([]byte{0xab}, 256)},
				MimeType: "image/png",
				Uuid:     "img-1",
			},
			{
				Modality: vllmpb.Modality_MODALITY_IMAGE,
				Source:   &vllmpb.MediaItem_Url{Url: "https://example.com/a.png"},
			},
			{
				Modality: vllmpb.Modality_MODALITY_VIDEO,
				Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
					Kwargs:     bytes.Repeat([]byte{0xcd}, 4096),
					Identifier: "vid-ident",
					Offset:     1,
					Length:     2,
					MmHash:     proto.String("hash-vid"),
					IsEmbed:    []bool{true, true},
				}},
				Uuid: "vid-1",
			},
		},
		LoraName:     "adapter-a",
		Watermarking: proto.Bool(true),
	}
}

func cleanSample(t testing.TB) *vllmpb.GenerateRequest {
	t.Helper()
	req := sampleGenerateRequest(t)
	req.Kv.KvTransferParamsEncoding = nil
	req.Kv.EcTransferParamsEncoding = nil
	return req
}

func nixlPrefillKV() map[string]any {
	return map[string]any{
		"do_remote_decode":  true,
		"do_remote_prefill": false,
		"remote_engine_id":  nil,
		"remote_block_ids":  nil,
		"remote_host":       nil,
		"remote_port":       nil,
	}
}

func TestScanGenerateRequestAccessors(t *testing.T) {
	orig := sampleGenerateRequest(t)
	payload := mustMarshal(t, orig)
	snapshot := append([]byte(nil), payload...)

	req, err := ScanGenerateRequest(payload)
	require.NoError(t, err)
	require.Equal(t, snapshot, payload, "ScanGenerateRequest must not mutate its input")

	require.Equal(t, "req-123", req.RequestID())
	require.Equal(t, orig.Model, req.Model())
	require.Equal(t, "adapter-a", req.LoraName())
	require.Equal(t, PromptTokenIDs, req.Prompt)
	require.Equal(t, PromptTokenIDs, req.Prompt)
	require.Nil(t, req.Text())
	require.Equal(t, 4, req.TokenCount())
	ids, err := req.TokenIDs()
	require.NoError(t, err)
	require.Equal(t, []uint32{128000, 9906, 1917, 128009}, ids)
	ids2, err := req.TokenIDs()
	require.NoError(t, err)
	require.Same(t, &ids[0], &ids2[0], "TokenIDs decodes once and caches")

	salt, ok := req.CacheSalt()
	require.True(t, ok)
	require.Equal(t, "tenant-salt-1", string(salt))
	require.True(t, req.bypassPrefixCache)
	maxTok, ok := req.MaxNewTokens()
	require.True(t, ok)
	require.Equal(t, uint32(128), maxTok)
	n, ok := req.NumSequences()
	require.True(t, ok)
	require.Equal(t, uint32(1), n)
	prio, ok := req.Priority()
	require.True(t, ok)
	require.Equal(t, int32(3), prio)
	require.True(t, req.HadClientTransferParams())
	kvMap, ok, err := req.ClientKVTransferParams()
	require.NoError(t, err)
	require.True(t, ok)
	require.Equal(t, map[string]any{"spoofed_kv": "evil"}, kvMap)
	require.True(t, req.HasMedia())
	require.Equal(t, 3, req.media.count)
	require.True(t, req.HasTruncatePromptTokens())

	// Text prompt: Text aliases the payload, TokenIDs is nil.
	textReq, err := ScanGenerateRequest(mustMarshal(t, &vllmpb.GenerateRequest{
		Prompt:   &vllmpb.GenerateRequest_Text{Text: "hello"},
		Priority: -7,
	}))
	require.NoError(t, err)
	require.Equal(t, PromptText, textReq.Prompt)
	require.Equal(t, "hello", string(textReq.Text()))
	require.Zero(t, textReq.TokenCount())
	ids, err = textReq.TokenIDs()
	require.NoError(t, err)
	require.Nil(t, ids)
	prio, ok = textReq.Priority()
	require.True(t, ok)
	require.Equal(t, int32(-7), prio)
	_, ok = textReq.MaxNewTokens()
	require.False(t, ok)
	_, ok = textReq.NumSequences()
	require.False(t, ok)
	_, ok = textReq.CacheSalt()
	require.False(t, ok)
	_, ok, err = textReq.ClientKVTransferParams()
	require.NoError(t, err)
	require.False(t, ok)

	// Empty request.
	emptyReq, err := ScanGenerateRequest(nil)
	require.NoError(t, err)
	require.Equal(t, PromptNone, emptyReq.Prompt)
	require.Equal(t, PromptNone, emptyReq.Prompt)
	require.Empty(t, emptyReq.RequestID())
	require.Empty(t, emptyReq.Model())
	require.False(t, emptyReq.HasMedia())
	require.False(t, emptyReq.HasTruncatePromptTokens())
}

func TestHasTruncatePromptTokens(t *testing.T) {
	explicitZero := protowire.AppendVarint(protowire.AppendTag(nil, reqTruncate, protowire.VarintType), 0)
	nonZero := mustMarshal(t, &vllmpb.GenerateRequest{TruncatePromptTokens: 512})
	badWireType := protowire.AppendBytes(protowire.AppendTag(nil, reqTruncate, protowire.BytesType), []byte("bad"))

	tests := []struct {
		name    string
		payload []byte
		want    bool
		wantErr bool
	}{
		{name: "omitted", payload: mustMarshal(t, &vllmpb.GenerateRequest{}), want: false},
		{name: "non_zero", payload: nonZero, want: true},
		{name: "explicit_wire_zero", payload: explicitZero, want: false},
		{name: "merged_non_zero_overridden_by_zero", payload: concat(nonZero, explicitZero), want: false},
		{name: "merged_zero_overridden_by_non_zero", payload: concat(explicitZero, nonZero), want: true},
		{name: "malformed_wire_type", payload: badWireType, wantErr: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req, err := ScanGenerateRequest(tt.payload)
			if tt.wantErr {
				require.ErrorIs(t, err, ErrMalformed)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tt.want, req.HasTruncatePromptTokens())
		})
	}
}

func TestScanGenerateRequestZeroCopyAndZeroAlloc(t *testing.T) {
	cleanPayload := mustMarshal(t, cleanSample(t))
	cleanReq, err := ScanGenerateRequest(cleanPayload)
	require.NoError(t, err)
	require.False(t, cleanReq.HadClientTransferParams())
	require.Zero(t, testing.AllocsPerRun(100, func() {
		_, _ = ScanGenerateRequest(cleanPayload)
	}))

	segs, err := cleanReq.FrameSegments(LegOptions{})
	require.NoError(t, err)
	require.GreaterOrEqual(t, len(segs), 3)
	require.Len(t, segs[0], grpcframe.HeaderLen)
	require.Equal(t, grpcframe.HeaderLen, cap(segs[0]), "head slice must not have spare capacity into tail")
	// Every segment between head and tail aliases cleanPayload.
	for _, seg := range segs[1 : len(segs)-1] {
		offset := bytes.Index(cleanPayload, seg)
		require.NotEqual(t, -1, offset)
		require.Same(t, &cleanPayload[offset], &seg[0], "span must alias the input payload")
	}
	// Text and token bytes alias as well.
	tokReq, err := ScanGenerateRequest(mustMarshal(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "alias-me"},
	}))
	require.NoError(t, err)
	require.Equal(t, "alias-me", string(tokReq.Text()))

	// The stripped frame equals the proto-level sanitized request.
	framed, err := cleanReq.Frame(LegOptions{})
	require.NoError(t, err)
	requireProtoEqual(t, cleanSample(t), decodeRequestFrame(t, framed))
}

func TestScanGenerateRequestStripsClientTransferParams(t *testing.T) {
	orig := sampleGenerateRequest(t)
	req, err := ScanGenerateRequest(mustMarshal(t, orig))
	require.NoError(t, err)
	framed, err := req.Frame(LegOptions{})
	require.NoError(t, err)
	requireProtoEqual(t, cleanSample(t), decodeRequestFrame(t, framed))

	// When kv only held transfer params, stripping leaves kv unset.
	onlySpoofed := &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
		Kv: &vllmpb.KVCacheParameters{
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: mustStruct(t, map[string]any{"do_remote_decode": true})},
		},
	}
	spoofReq, err := ScanGenerateRequest(mustMarshal(t, onlySpoofed))
	require.NoError(t, err)
	require.True(t, spoofReq.HadClientTransferParams())
	spoofFramed, err := spoofReq.Frame(LegOptions{})
	require.NoError(t, err)
	requireProtoEqual(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
	}, decodeRequestFrame(t, spoofFramed))

	// An empty kv message is preserved as an empty message.
	emptyKV, err := ScanGenerateRequest(mustMarshal(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "x"},
		Kv:     &vllmpb.KVCacheParameters{},
	}))
	require.NoError(t, err)
	emptyFramed, err := emptyKV.Frame(LegOptions{})
	require.NoError(t, err)
	require.NotNil(t, decodeRequestFrame(t, emptyFramed).Kv)
}

func TestScanGenerateRequestClientTransferParamsJSON(t *testing.T) {
	orig := sampleGenerateRequest(t)
	orig.Kv.KvTransferParamsEncoding = &vllmpb.KVCacheParameters_KvTransferParamsJson{
		KvTransferParamsJson: `{"spoofed_kv":"evil","port":5557}`,
	}
	orig.Kv.EcTransferParamsEncoding = &vllmpb.KVCacheParameters_EcTransferParamsJson{
		EcTransferParamsJson: `{"spoofed_ec":"evil"}`,
	}

	req, err := ScanGenerateRequest(mustMarshal(t, orig))
	require.NoError(t, err)
	require.True(t, req.HadClientTransferParams())
	kvMap, ok, err := req.ClientKVTransferParams()
	require.NoError(t, err)
	require.True(t, ok)
	require.Equal(t, map[string]any{"spoofed_kv": "evil", "port": float64(5557)}, kvMap)

	framed, err := req.Frame(LegOptions{})
	require.NoError(t, err)
	requireProtoEqual(t, cleanSample(t), decodeRequestFrame(t, framed))

	onlyJSONCases := []struct {
		name   string
		kv     *vllmpb.KVCacheParameters
		wantOK bool
		wantKV map[string]any
	}{
		{
			name: "only_kv_transfer_params_json",
			kv: &vllmpb.KVCacheParameters{
				KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParamsJson{
					KvTransferParamsJson: `{"do_remote_decode":true}`,
				},
			},
			wantOK: true,
			wantKV: map[string]any{"do_remote_decode": true},
		},
		{
			name: "empty_json_object",
			kv: &vllmpb.KVCacheParameters{
				KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParamsJson{
					KvTransferParamsJson: `{}`,
				},
			},
			wantOK: true,
			wantKV: map[string]any{},
		},
		{
			name: "only_ec_transfer_params_json",
			kv: &vllmpb.KVCacheParameters{
				EcTransferParamsEncoding: &vllmpb.KVCacheParameters_EcTransferParamsJson{
					EcTransferParamsJson: `{"mm_hash":"abc"}`,
				},
			},
			wantOK: false,
		},
	}
	for _, tc := range onlyJSONCases {
		t.Run(tc.name, func(t *testing.T) {
			in := &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
				Kv:     tc.kv,
			}
			scanned, err := ScanGenerateRequest(mustMarshal(t, in))
			require.NoError(t, err)
			require.True(t, scanned.HadClientTransferParams())

			gotKV, ok, err := scanned.ClientKVTransferParams()
			require.NoError(t, err)
			require.Equal(t, tc.wantOK, ok)
			require.Equal(t, tc.wantKV, gotKV)

			out, err := scanned.Frame(LegOptions{})
			require.NoError(t, err)
			requireProtoEqual(t, &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
			}, decodeRequestFrame(t, out))
		})
	}

	// Oneof merge rules across repeated kv messages: the later branch wins.
	structPart1 := mustMarshal(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "m"},
		Kv: &vllmpb.KVCacheParameters{
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{
				KvTransferParams: mustStruct(t, map[string]any{"a": 1, "k": "struct-1"}),
			},
		},
	})
	structPart2 := mustMarshal(t, &vllmpb.GenerateRequest{
		Kv: &vllmpb.KVCacheParameters{
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{
				KvTransferParams: mustStruct(t, map[string]any{"b": 2, "k": "struct-2"}),
			},
		},
	})
	jsonPart1 := mustMarshal(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "m"},
		Kv: &vllmpb.KVCacheParameters{
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParamsJson{
				KvTransferParamsJson: `{"j":1,"k":"json-1"}`,
			},
		},
	})
	jsonPart2 := mustMarshal(t, &vllmpb.GenerateRequest{
		Kv: &vllmpb.KVCacheParameters{
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParamsJson{
				KvTransferParamsJson: `{"k":"json-2"}`,
			},
		},
	})

	mergeCases := []struct {
		name    string
		payload []byte
		want    map[string]any
	}{
		{
			name:    "struct_then_json",
			payload: concat(structPart1, jsonPart1),
			want:    map[string]any{"j": float64(1), "k": "json-1"},
		},
		{
			name:    "json_then_merged_structs",
			payload: concat(jsonPart1, structPart1, structPart2),
			want:    map[string]any{"a": float64(1), "b": float64(2), "k": "struct-2"},
		},
		{
			name:    "struct_then_json_then_struct",
			payload: concat(structPart1, jsonPart1, structPart2),
			want:    map[string]any{"b": float64(2), "k": "struct-2"},
		},
		{
			name:    "json_then_json_last_wins",
			payload: concat(jsonPart1, jsonPart2),
			want:    map[string]any{"k": "json-2"},
		},
	}
	for _, tc := range mergeCases {
		t.Run(tc.name, func(t *testing.T) {
			scanned, err := ScanGenerateRequest(tc.payload)
			require.NoError(t, err)
			require.True(t, scanned.HadClientTransferParams())

			gotKV, ok, err := scanned.ClientKVTransferParams()
			require.NoError(t, err)
			require.True(t, ok)
			require.Equal(t, tc.want, gotKV)
		})
	}

	invalidJSONCases := []struct {
		name string
		raw  []byte
	}{
		{name: "empty_string", raw: nil},
		{name: "truncated_json", raw: []byte("{")},
		{name: "json_array", raw: []byte("[1]")},
		{name: "json_null", raw: []byte("null")},
		{name: "trailing_tokens", raw: []byte("{} {}")},
		{name: "invalid_utf8", raw: []byte("{\"k\":\"\xff\"}")},
	}
	for _, tc := range invalidJSONCases {
		t.Run(tc.name, func(t *testing.T) {
			kvBody := protowire.AppendBytes(protowire.AppendTag(nil, kvTransferParamsJSON, protowire.BytesType), tc.raw)
			payload := protowire.AppendBytes(protowire.AppendTag(nil, reqKV, protowire.BytesType), kvBody)

			scanned, err := ScanGenerateRequest(payload)
			require.NoError(t, err)
			require.True(t, scanned.HadClientTransferParams())

			out, err := scanned.Frame(LegOptions{})
			require.NoError(t, err)
			require.Nil(t, decodeRequestFrame(t, out).Kv)

			_, ok, err := scanned.ClientKVTransferParams()
			require.False(t, ok)
			require.ErrorIs(t, err, ErrMalformed)
		})
	}
}

func TestScanGenerateRequestMergedMessages(t *testing.T) {
	part1 := mustMarshal(t, &vllmpb.GenerateRequest{
		RequestId: "first",
		Response:  &vllmpb.ResponseOptions{PromptTokenIds: true},
		Model:     "m",
		Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2}}},
		Stopping:  &vllmpb.StoppingCriteria{MaxNewTokens: 50, MinNewTokens: 10, StopStrings: []string{"A"}},
		Kv: &vllmpb.KVCacheParameters{
			CacheSalt:                "salt-1",
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: mustStruct(t, map[string]any{"a": 1, "k": "one"})},
		},
		Media: []*vllmpb.MediaItem{{Uuid: "m1"}},
	})
	part2 := mustMarshal(t, &vllmpb.GenerateRequest{
		RequestId: "second",
		Response:  &vllmpb.ResponseOptions{PromptLogprobs: true},
		Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{3, 4}}},
		Stopping:  &vllmpb.StoppingCriteria{MaxNewTokens: 80, StopStrings: []string{"B"}},
		Kv: &vllmpb.KVCacheParameters{
			BypassPrefixCache:        true,
			CacheSalt:                "salt-2",
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: mustStruct(t, map[string]any{"k": "two"})},
		},
		Media: []*vllmpb.MediaItem{{Uuid: "m2"}},
	})
	merged := concat(part1, part2)
	var want vllmpb.GenerateRequest
	require.NoError(t, proto.Unmarshal(merged, &want))

	req, err := ScanGenerateRequest(merged)
	require.NoError(t, err)
	require.Equal(t, "second", req.RequestID())
	require.Equal(t, 4, req.TokenCount())
	ids, err := req.TokenIDs()
	require.NoError(t, err)
	require.Equal(t, []uint32{1, 2, 3, 4}, ids)
	maxTok, _ := req.MaxNewTokens()
	require.Equal(t, uint32(80), maxTok)
	salt, _ := req.CacheSalt()
	require.Equal(t, "salt-2", string(salt))
	require.True(t, req.bypassPrefixCache)
	require.Equal(t, 2, req.media.count)
	kvMap, ok, err := req.ClientKVTransferParams()
	require.NoError(t, err)
	require.True(t, ok)
	require.Equal(t, want.GetKv().GetKvTransferParams().AsMap(), kvMap)

	// Decode leg: everything merged as proto.Unmarshal merges it, minus transfer params.
	framed, err := req.Frame(LegOptions{})
	require.NoError(t, err)
	wantClean := proto.Clone(&want).(*vllmpb.GenerateRequest)
	wantClean.Kv.KvTransferParamsEncoding = nil
	requireProtoEqual(t, wantClean, decodeRequestFrame(t, framed))

	// Prefill leg: capped stopping keeps merged stop strings.
	prefill, err := req.Frame(LegOptions{CapSingleToken: true})
	require.NoError(t, err)
	got := decodeRequestFrame(t, prefill)
	require.Nil(t, got.Response)
	require.Equal(t, uint32(1), got.GetStopping().GetMaxNewTokens())
	require.Zero(t, got.GetStopping().GetMinNewTokens())
	require.Equal(t, []string{"A", "B"}, got.GetStopping().GetStopStrings())

	// prompt oneof: a later text clears token_ids and vice versa.
	textFirst := mustMarshal(t, &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "first"}})
	tokensSecond := mustMarshal(t, &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{9, 8}}}})
	tokReq, err := ScanGenerateRequest(concat(textFirst, tokensSecond))
	require.NoError(t, err)
	require.Equal(t, PromptTokenIDs, tokReq.Prompt)
	ids, err = tokReq.TokenIDs()
	require.NoError(t, err)
	require.Equal(t, []uint32{9, 8}, ids)
	txtReq, err := ScanGenerateRequest(concat(tokensSecond, textFirst))
	require.NoError(t, err)
	require.Equal(t, PromptText, txtReq.Prompt)
	require.Equal(t, "first", string(txtReq.Text()))
	require.Zero(t, txtReq.TokenCount())
}

func TestTokenIDsEncodings(t *testing.T) {
	ids := make([]uint32, 1000)
	for i := range ids {
		ids[i] = uint32(i * 131) //#nosec G115 -- test data
	}
	ids[999] = math.MaxUint32
	req, err := ScanGenerateRequest(mustMarshal(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: ids}},
	}))
	require.NoError(t, err)
	require.Equal(t, 1000, req.TokenCount())
	got, err := req.TokenIDs()
	require.NoError(t, err)
	require.Equal(t, ids, got)
	require.Equal(t, len(got), cap(got), "one exact-size allocation")

	// Unpacked encoding (one varint field per element) is valid proto3 input.
	var unpacked []byte
	for _, id := range ids[:5] {
		unpacked = protowire.AppendTag(unpacked, tokenIDsIDs, protowire.VarintType)
		unpacked = protowire.AppendVarint(unpacked, uint64(id))
	}
	payload := protowire.AppendBytes(protowire.AppendTag(nil, reqTokenIDs, protowire.BytesType), unpacked)
	req, err = ScanGenerateRequest(payload)
	require.NoError(t, err)
	require.Equal(t, 5, req.TokenCount())
	got, err = req.TokenIDs()
	require.NoError(t, err)
	require.Equal(t, []uint32{0, 131, 262, 393, 524}, got)

	// Values above uint32 are rejected, never truncated.
	over := protowire.AppendBytes(protowire.AppendTag(nil, tokenIDsIDs, protowire.BytesType), protowire.AppendVarint(nil, math.MaxUint32+1))
	payload = protowire.AppendBytes(protowire.AppendTag(nil, reqTokenIDs, protowire.BytesType), over)
	req, err = ScanGenerateRequest(payload)
	require.NoError(t, err)
	_, err = req.TokenIDs()
	require.ErrorIs(t, err, ErrMalformed)
}

func TestScanGenerateRequestMalformed(t *testing.T) {
	wrapStopping := func(inner []byte) []byte {
		return protowire.AppendBytes(protowire.AppendTag(nil, reqStopping, protowire.BytesType), inner)
	}
	wrapKV := func(inner []byte) []byte {
		return protowire.AppendBytes(protowire.AppendTag(nil, reqKV, protowire.BytesType), inner)
	}
	cases := map[string][]byte{
		"bad tag":                 {0xff, 0xff, 0xff, 0xff, 0xff, 0x0f},
		"truncated tag":           {0x80},
		"truncated bytes":         {0x0a, 0x08, 'a', 'b'},
		"stopping varint":         protowire.AppendVarint(protowire.AppendTag(nil, reqStopping, protowire.VarintType), 1),
		"kv varint":               protowire.AppendVarint(protowire.AppendTag(nil, reqKV, protowire.VarintType), 1),
		"request_id varint":       protowire.AppendVarint(protowire.AppendTag(nil, reqRequestID, protowire.VarintType), 1),
		"model varint":            protowire.AppendVarint(protowire.AppendTag(nil, reqModel, protowire.VarintType), 1),
		"session_id varint":       protowire.AppendVarint(protowire.AppendTag(nil, reqSession, protowire.VarintType), 1),
		"text varint":             protowire.AppendVarint(protowire.AppendTag(nil, reqText, protowire.VarintType), 1),
		"token_ids varint":        protowire.AppendVarint(protowire.AppendTag(nil, reqTokenIDs, protowire.VarintType), 1),
		"media varint":            protowire.AppendVarint(protowire.AppendTag(nil, reqMedia, protowire.VarintType), 1),
		"sampling varint":         protowire.AppendVarint(protowire.AppendTag(nil, reqSampling, protowire.VarintType), 1),
		"lora varint":             protowire.AppendVarint(protowire.AppendTag(nil, reqLoraName, protowire.VarintType), 1),
		"priority bytes":          protowire.AppendString(protowire.AppendTag(nil, reqPriority, protowire.BytesType), "x"),
		"truncated kv body":       append(protowire.AppendTag(nil, reqKV, protowire.BytesType), 5, 0x08),
		"max_new_tokens type":     wrapStopping(protowire.AppendString(protowire.AppendTag(nil, stopMaxNewTokens, protowire.BytesType), "bad")),
		"min_new_tokens type":     wrapStopping(protowire.AppendString(protowire.AppendTag(nil, stopMinNewTokens, protowire.BytesType), "bad")),
		"kv transfer varint":      wrapKV(protowire.AppendVarint(protowire.AppendTag(nil, kvTransferParams, protowire.VarintType), 1)),
		"kv transfer json varint": wrapKV(protowire.AppendVarint(protowire.AppendTag(nil, kvTransferParamsJSON, protowire.VarintType), 1)),
		"ec transfer varint":      wrapKV(protowire.AppendVarint(protowire.AppendTag(nil, ecTransferParams, protowire.VarintType), 1)),
		"ec transfer json varint": wrapKV(protowire.AppendVarint(protowire.AppendTag(nil, ecTransferParamsJSON, protowire.VarintType), 1)),
		"cache_salt varint":       wrapKV(protowire.AppendVarint(protowire.AppendTag(nil, kvCacheSalt, protowire.VarintType), 1)),
		"bypass bytes":            wrapKV(protowire.AppendString(protowire.AppendTag(nil, kvBypassPrefixCache, protowire.BytesType), "x")),
		"kv transfer body":        wrapKV(protowire.AppendBytes(protowire.AppendTag(nil, kvTransferParams, protowire.BytesType), []byte{0x80})),
		"token_ids body":          protowire.AppendBytes(protowire.AppendTag(nil, reqTokenIDs, protowire.BytesType), []byte{0x80}),
		"media body":              protowire.AppendBytes(protowire.AppendTag(nil, reqMedia, protowire.BytesType), []byte{0x80}),
		"media features body": protowire.AppendBytes(protowire.AppendTag(nil, reqMedia, protowire.BytesType),
			protowire.AppendBytes(protowire.AppendTag(nil, mediaFeatures, protowire.BytesType), []byte{0x80})),
		"num_sequences bytes": protowire.AppendBytes(protowire.AppendTag(nil, reqSampling, protowire.BytesType), protowire.AppendString(protowire.AppendTag(nil, samplingNumSequences, protowire.BytesType), "x")),
	}
	for name, input := range cases {
		_, err := ScanGenerateRequest(input)
		require.ErrorIs(t, err, ErrMalformed, name)
	}
}

func TestFrameSegmentsLegOptionsMatchProto(t *testing.T) {
	orig := sampleGenerateRequest(t)
	nixlDecodeKV := map[string]any{
		"do_remote_decode":  false,
		"do_remote_prefill": true,
		"remote_engine_id":  "eng-1",
		"remote_block_ids":  []int{10, 11, 12},
		"remote_host":       "10.0.0.8",
		"remote_port":       json.Number("5557"),
		"tp_size":           4,
		"empty_str":         "",
		"zero_int":          0,
		"false_flag":        false,
		"string_list":       []string{"10.0.1.5", "10.0.1.6"},
		"map_list":          []map[string]any{{"transfer_id": "tx-1"}},
	}
	wantDecodeKV := mustStruct(t, map[string]any{
		"do_remote_decode":  false,
		"do_remote_prefill": true,
		"remote_engine_id":  "eng-1",
		"remote_block_ids":  []any{10, 11, 12},
		"remote_host":       "10.0.0.8",
		"remote_port":       float64(5557),
		"tp_size":           4,
		"empty_str":         "",
		"zero_int":          0,
		"false_flag":        false,
		"string_list":       []any{"10.0.1.5", "10.0.1.6"},
		"map_list":          []any{map[string]any{"transfer_id": "tx-1"}},
	})
	ecParams := map[string]any{
		"ec_connector_extra": map[string]any{"keys": []string{"mm-hash-1", "mm-hash-2"}},
	}
	wantEC := mustStruct(t, map[string]any{
		"ec_connector_extra": map[string]any{"keys": []any{"mm-hash-1", "mm-hash-2"}},
	})

	tests := []struct {
		name string
		base *vllmpb.GenerateRequest
		opts LegOptions
		want func(*vllmpb.GenerateRequest)
	}{
		{
			name: "encode leg caps max_new_tokens=1, clears min_new_tokens, keeps all media",
			base: orig,
			opts: LegOptions{CapSingleToken: true, ECTransferParams: ecParams},
			want: func(r *vllmpb.GenerateRequest) {
				r.Stopping.MaxNewTokens = 1
				r.Stopping.MinNewTokens = 0
				r.Response = nil
				r.Kv.KvTransferParamsEncoding = nil
				r.Kv.EcTransferParamsEncoding = &vllmpb.KVCacheParameters_EcTransferParams{EcTransferParams: wantEC}
			},
		},
		{
			name: "prefill leg attaches kv and ec transfer params while keeping cache_salt",
			base: orig,
			opts: LegOptions{CapSingleToken: true, KVTransferParams: nixlPrefillKV(), ECTransferParams: ecParams},
			want: func(r *vllmpb.GenerateRequest) {
				r.Stopping.MaxNewTokens = 1
				r.Stopping.MinNewTokens = 0
				r.Response = nil
				r.Kv.KvTransferParamsEncoding = &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: mustStruct(t, nixlPrefillKV())}
				r.Kv.EcTransferParamsEncoding = &vllmpb.KVCacheParameters_EcTransferParams{EcTransferParams: wantEC}
			},
		},
		{
			name: "decode leg preserves client stopping and media",
			base: orig,
			opts: LegOptions{KVTransferParams: nixlDecodeKV},
			want: func(r *vllmpb.GenerateRequest) {
				r.Kv.KvTransferParamsEncoding = &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: wantDecodeKV}
				r.Kv.EcTransferParamsEncoding = nil
			},
		},
		{
			name: "request id override replaces the client id",
			base: orig,
			opts: LegOptions{RequestID: "sidecar-uuid"},
			want: func(r *vllmpb.GenerateRequest) {
				r.RequestId = "sidecar-uuid"
				r.Kv.KvTransferParamsEncoding = nil
				r.Kv.EcTransferParamsEncoding = nil
			},
		},
		{
			name: "request id override on a request without one",
			base: &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}},
			opts: LegOptions{RequestID: "new-id"},
			want: func(r *vllmpb.GenerateRequest) { r.RequestId = "new-id" },
		},
		{
			name: "prefill leg synthesizes stopping when client omitted stopping and kv",
			base: &vllmpb.GenerateRequest{
				RequestId: "r-minimal",
				Prompt:    &vllmpb.GenerateRequest_Text{Text: "hi"},
			},
			opts: LegOptions{CapSingleToken: true, KVTransferParams: map[string]any{"do_remote_decode": true}},
			want: func(r *vllmpb.GenerateRequest) {
				r.Stopping = &vllmpb.StoppingCriteria{MaxNewTokens: 1}
				r.Kv = &vllmpb.KVCacheParameters{KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: mustStruct(t, map[string]any{"do_remote_decode": true})}}
			},
		},
		{
			name: "decode leg with no stopping and no kv emits neither",
			base: &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}},
			opts: LegOptions{},
			want: func(*vllmpb.GenerateRequest) {},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			scanned, err := ScanGenerateRequest(mustMarshal(t, tc.base))
			require.NoError(t, err)
			segs, err := scanned.FrameSegments(tc.opts)
			require.NoError(t, err)
			require.Len(t, segs[0], grpcframe.HeaderLen)
			require.Equal(t, grpcframe.HeaderLen, cap(segs[0]))

			want := proto.Clone(tc.base).(*vllmpb.GenerateRequest)
			tc.want(want)
			requireProtoEqual(t, want, decodeRequestFrame(t, concat(segs...)))

			framed, err := scanned.Frame(tc.opts)
			require.NoError(t, err)
			require.Len(t, framed, len(concat(segs...)))
			requireProtoEqual(t, want, decodeRequestFrame(t, framed))
		})
	}

	// Fields that the descriptor does not know pass through once.
	t.Run("unknown fields survive", func(t *testing.T) {
		payload := mustMarshal(t, orig)
		payload = protowire.AppendVarint(protowire.AppendTag(payload, 99, protowire.VarintType), 7)
		payload = protowire.AppendString(protowire.AppendTag(payload, 100, protowire.BytesType), "opaque")
		payload = protowire.AppendFixed64(protowire.AppendTag(payload, 101, protowire.Fixed64Type), 42)
		scanned, err := ScanGenerateRequest(payload)
		require.NoError(t, err)
		framed, err := scanned.Frame(LegOptions{CapSingleToken: true, RequestID: "x"})
		require.NoError(t, err)
		got := decodeRequestFrame(t, framed)
		unknown := got.ProtoReflect().GetUnknown()
		var nums []protowire.Number
		for len(unknown) > 0 {
			num, wt, n := protowire.ConsumeTag(unknown)
			m := protowire.ConsumeFieldValue(num, wt, unknown[n:])
			nums = append(nums, num)
			unknown = unknown[n+m:]
		}
		require.Equal(t, []protowire.Number{99, 100, 101}, nums)
	})

	t.Run("bad transfer params", func(t *testing.T) {
		scanned, err := ScanGenerateRequest(mustMarshal(t, orig))
		require.NoError(t, err)
		_, err = scanned.FrameSegments(LegOptions{KVTransferParams: map[string]any{"x": math.NaN()}})
		require.Error(t, err)
		_, err = scanned.FrameSegments(LegOptions{ECTransferParams: map[string]any{"x": struct{}{}}})
		require.Error(t, err)
	})
}

func TestFrameSegmentsPromptResponse(t *testing.T) {
	client := mustMarshal(t, &vllmpb.ResponseOptions{OutputLogprobs: true})
	client = protowire.AppendVarint(protowire.AppendTag(client, respOptPromptMedia, protowire.VarintType), 0)
	req, err := ScanGenerateRequest(protowire.AppendBytes(protowire.AppendTag(nil, reqResponse, protowire.BytesType), client))
	require.NoError(t, err)

	tests := []struct {
		name string
		opts LegOptions
		want *vllmpb.ResponseOptions
	}{
		{
			name: "capped_prompt",
			opts: LegOptions{CapSingleToken: true, RequestPromptTokenIDs: true, RequestPromptMedia: true},
			want: &vllmpb.ResponseOptions{PromptTokenIds: true, PromptMedia: true},
		},
		{
			name: "capped_media_only",
			opts: LegOptions{CapSingleToken: true, RequestPromptMedia: true},
			want: &vllmpb.ResponseOptions{PromptMedia: true},
		},
		{
			name: "merge_prompt",
			opts: LegOptions{RequestPromptTokenIDs: true, RequestPromptMedia: true},
			want: &vllmpb.ResponseOptions{OutputLogprobs: true, PromptTokenIds: true, PromptMedia: true},
		},
		{
			name: "merge_tokens_only",
			opts: LegOptions{RequestPromptTokenIDs: true},
			want: &vllmpb.ResponseOptions{OutputLogprobs: true, PromptTokenIds: true},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			frame, err := req.Frame(tc.opts)
			require.NoError(t, err)
			requireProtoEqual(t, tc.want, decodeRequestFrame(t, frame).Response)
		})
	}
}

func TestFrameSegmentsPreparedPrompt(t *testing.T) {
	client := &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{7, 8}}}
	expanded := &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 300}}}
	raw := []*vllmpb.MediaItem{{Source: &vllmpb.MediaItem_RawBytes{RawBytes: []byte("image")}}}
	kwargs := mustStruct(t, map[string]any{"image": "rgb"})
	media := promptMediaItems()
	prepared := &PreparedPrompt{
		TokenIDsPacked: []byte{1, 0xac, 2},
		MediaBodies:    [][]byte{mustMarshal(t, media[0]), mustMarshal(t, media[1])},
	}
	tests := []struct {
		name string
		base *vllmpb.GenerateRequest
		opts LegOptions
		want *vllmpb.GenerateRequest
	}{
		{
			name: "encode_keeps_media_io_kwargs",
			base: &vllmpb.GenerateRequest{Prompt: client},
			opts: LegOptions{CapSingleToken: true, RequestPromptTokenIDs: true, RequestPromptMedia: true},
			want: &vllmpb.GenerateRequest{
				Prompt: client, Media: raw, MediaIoKwargs: kwargs,
				Response: &vllmpb.ResponseOptions{PromptTokenIds: true, PromptMedia: true},
				Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 1},
			},
		},
		{
			name: "replace_text_and_media",
			base: &vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"}},
			opts: LegOptions{PreparedPrompt: prepared, CapSingleToken: true},
			want: &vllmpb.GenerateRequest{Prompt: expanded, Media: media, Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 1}},
		},
		{
			name: "replace_token_ids_and_media",
			base: &vllmpb.GenerateRequest{Prompt: client},
			opts: LegOptions{PreparedPrompt: prepared},
			want: &vllmpb.GenerateRequest{Prompt: expanded, Media: media},
		},
	}
	// Every client request also carries raw media, media_io_kwargs, prompt
	// truncation, and an unknown field. Every leg keeps the last two.
	unknown := protowire.AppendVarint(protowire.AppendTag(nil, 99, protowire.VarintType), 7)
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			base, want := proto.CloneOf(tc.base), proto.CloneOf(tc.want)
			base.Media, base.MediaIoKwargs, base.TruncatePromptTokens = raw, kwargs, 512
			base.ProtoReflect().SetUnknown(unknown)
			want.TruncatePromptTokens = base.TruncatePromptTokens
			want.ProtoReflect().SetUnknown(unknown)
			req, err := ScanGenerateRequest(mustMarshal(t, base))
			require.NoError(t, err)

			segs, err := req.FrameSegments(tc.opts)
			require.NoError(t, err)
			// FrameSegments leaves req unchanged for later legs.
			fallback, err := req.Frame(LegOptions{})
			require.NoError(t, err)
			requireProtoEqual(t, base, decodeRequestFrame(t, fallback))
			frame, err := req.Frame(tc.opts)
			require.NoError(t, err)
			require.Equal(t, concat(segs...), frame)
			requireProtoEqual(t, want, decodeRequestFrame(t, frame))
			// A later token_ids oneof would hide a retained text field.
			payload := frame[grpcframe.HeaderLen:]
			kept, err := protoscan.SizeWithout(payload, reqText)
			require.NoError(t, err)
			require.Equal(t, len(payload), kept)
		})
	}
}

func TestFrameSegmentsPreparedPromptTooLarge(t *testing.T) {
	req, err := ScanGenerateRequest(nil)
	require.NoError(t, err)
	body := make([]byte, 1<<20)
	prepared := &PreparedPrompt{
		TokenIDsPacked: []byte{1},
		MediaBodies:    slices.Repeat([][]byte{body}, grpcframe.MaxPayloadLen/len(body)+1),
	}
	_, err = req.FrameSegments(LegOptions{PreparedPrompt: prepared})
	require.ErrorIs(t, err, grpcframe.ErrTooLarge)
}

func TestFrameSegmentsPreparedPromptInvalid(t *testing.T) {
	ids, media := []byte{1}, [][]byte{mustMarshal(t, promptMediaItems()[0])}
	tests := []struct {
		name     string
		prepared PreparedPrompt
	}{
		{name: "token_ids_only", prepared: PreparedPrompt{TokenIDsPacked: ids}},
		{name: "media_only", prepared: PreparedPrompt{MediaBodies: media}},
	}
	req, err := ScanGenerateRequest(nil)
	require.NoError(t, err)
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := req.FrameSegments(LegOptions{PreparedPrompt: &tc.prepared})
			require.Error(t, err)
		})
	}
}

func TestFrameSegmentsMediaOverride(t *testing.T) {
	orig := sampleGenerateRequest(t)
	scanned, err := ScanGenerateRequest(mustMarshal(t, orig))
	require.NoError(t, err)
	items, err := scanned.MediaItems()
	require.NoError(t, err)
	require.Len(t, items, 3)

	require.Error(t, scanned.SetMediaBodies([][]byte{nil}), "count mismatch")
	bodies := [][]byte{
		items[0].RewrittenBody("content-0", nil),
		items[1].RewrittenBody("content-1", nil),
		items[2].Body,
	}
	require.NoError(t, scanned.SetMediaBodies(bodies))

	// Frames carry the rewritten uuids.
	framed, err := scanned.Frame(LegOptions{})
	require.NoError(t, err)
	want := cleanSample(t)
	want.Media[0].Uuid = "content-0"
	want.Media[1].Uuid = "content-1"
	requireProtoEqual(t, want, decodeRequestFrame(t, framed))

	// MediaItems reflects the overrides.
	items, err = scanned.MediaItems()
	require.NoError(t, err)
	require.Equal(t, "content-0", items[0].UUID)
	require.Equal(t, "content-1", items[1].UUID)

	// Restore client bytes.
	require.NoError(t, scanned.SetMediaBodies(nil))
	framed, err = scanned.Frame(LegOptions{})
	require.NoError(t, err)
	requireProtoEqual(t, cleanSample(t), decodeRequestFrame(t, framed))
}

func TestFrameSegmentsAllocations(t *testing.T) {
	payload := mustMarshal(t, cleanSample(t))
	req, err := ScanGenerateRequest(payload)
	require.NoError(t, err)

	require.LessOrEqual(t, testing.AllocsPerRun(100, func() {
		_, _ = req.FrameSegments(LegOptions{})
	}), 2.0, "client media without KV: segments slice plus scratch buffer")

	kv := nixlPrefillKV()
	require.LessOrEqual(t, testing.AllocsPerRun(100, func() {
		_, _ = req.FrameSegments(LegOptions{CapSingleToken: true, KVTransferParams: kv})
	}), 2.0, "6-key NIXL KV map: segments slice plus scratch buffer")

	require.LessOrEqual(t, testing.AllocsPerRun(100, func() {
		_, _ = req.FrameSegments(LegOptions{RequestID: "override"})
	}), 2.0, "request id override")

	prepared := &PreparedPrompt{TokenIDsPacked: []byte{1, 2}, MediaBodies: [][]byte{mustMarshal(t, promptMediaItems()[0])}}
	preparedKV := LegOptions{PreparedPrompt: prepared, CapSingleToken: true, KVTransferParams: kv}
	_, err = req.FrameSegments(preparedKV)
	require.NoError(t, err)
	require.LessOrEqual(t, testing.AllocsPerRun(100, func() {
		_, _ = req.FrameSegments(preparedKV)
	}), 2.0, "prepared prompt with NIXL KV")

	require.LessOrEqual(t, testing.AllocsPerRun(100, func() {
		_, _ = req.FrameSegments(LegOptions{PreparedPrompt: prepared, CapSingleToken: true})
	}), 2.0, "prepared prompt: segments slice plus scratch buffer")

	// Every scratch-buffer segment is capped so a caller append cannot write
	// into the next segment.
	segs, err := req.FrameSegments(LegOptions{PreparedPrompt: prepared, RequestID: "override", CapSingleToken: true})
	require.NoError(t, err)
	for i, seg := range segs {
		if len(seg) > 0 && bytes.Contains(payload, seg) {
			continue // aliases the payload
		}
		require.Equal(t, len(seg), cap(seg), "segment %d", i)
	}
}

func TestEncoderSubFrame(t *testing.T) {
	orig := sampleGenerateRequest(t)
	scanned, err := ScanGenerateRequest(mustMarshal(t, orig))
	require.NoError(t, err)
	items, err := scanned.MediaItems()
	require.NoError(t, err)

	ec := map[string]any{"consumer": "zmq://x", "items": []map[string]any{{"transfer_id": "t-1"}}}
	offset := uint64(1)
	opts := EncoderSubFrameOptions{
		RequestID:        "req-123-mm-2",
		TokenIDs:         []uint32{128000, 9906, 1917},
		Item:             items[2],
		FeaturesOffset:   &offset,
		ECTransferParams: ec,
	}
	frame, err := scanned.EncoderSubFrame(opts)
	require.NoError(t, err)

	want := proto.Clone(orig).(*vllmpb.GenerateRequest)
	want.RequestId = "req-123-mm-2"
	want.Prompt = &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{128000, 9906, 1917}}}
	item := proto.Clone(orig.Media[2]).(*vllmpb.MediaItem)
	item.GetFeatures().Offset = 1
	want.Media = []*vllmpb.MediaItem{item}
	want.Stopping.MaxNewTokens = 1
	want.Stopping.MinNewTokens = 0
	want.Response = nil
	want.Kv.KvTransferParamsEncoding = nil
	want.Kv.EcTransferParamsEncoding = &vllmpb.KVCacheParameters_EcTransferParams{EcTransferParams: mustStruct(t, map[string]any{"consumer": "zmq://x", "items": []any{map[string]any{"transfer_id": "t-1"}}})}
	requireProtoEqual(t, want, decodeRequestFrame(t, frame))

	opts.RequestPromptMedia = true
	frame, err = scanned.EncoderSubFrame(opts)
	require.NoError(t, err)
	want.Response = &vllmpb.ResponseOptions{PromptMedia: true}
	requireProtoEqual(t, want, decodeRequestFrame(t, frame))

	// Minimal request: no stopping, no kv, raw item, empty token list, zero offset drops the field.
	minimal := &vllmpb.GenerateRequest{
		Model:  "m",
		Prompt: &vllmpb.GenerateRequest_Text{Text: "ignored"},
		Media: []*vllmpb.MediaItem{{
			Modality: vllmpb.Modality_MODALITY_IMAGE,
			Source:   &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{Offset: 7, Length: 2}},
		}},
	}
	scanned, err = ScanGenerateRequest(mustMarshal(t, minimal))
	require.NoError(t, err)
	items, err = scanned.MediaItems()
	require.NoError(t, err)
	zero := uint64(0)
	frame, err = scanned.EncoderSubFrame(EncoderSubFrameOptions{Item: items[0], FeaturesOffset: &zero})
	require.NoError(t, err)
	got := decodeRequestFrame(t, frame)
	requireProtoEqual(t, &vllmpb.GenerateRequest{
		Model:  "m",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{}},
		Media: []*vllmpb.MediaItem{{
			Modality: vllmpb.Modality_MODALITY_IMAGE,
			Source:   &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{Length: 2}},
		}},
		Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 1},
	}, got)

	_, err = scanned.EncoderSubFrame(EncoderSubFrameOptions{Item: items[0], ECTransferParams: map[string]any{"x": math.Inf(1)}})
	require.Error(t, err)
}

func TestEncoderSubFrameAllocations(t *testing.T) {
	// Interleave fields kept and removed by the scanner to exceed inlineSpans.
	pair := mustMarshal(t, &vllmpb.GenerateRequest{RequestId: "id", Model: "m"})
	payload := concat(bytes.Repeat(pair, inlineSpans+1), mustMarshal(t, cleanSample(t)))
	req, err := ScanGenerateRequest(payload)
	require.NoError(t, err)
	items, err := req.MediaItems()
	require.NoError(t, err)
	opts := EncoderSubFrameOptions{Item: items[0], TokenIDs: []uint32{1}, RequestPromptMedia: true}
	_, err = req.EncoderSubFrame(opts)
	require.NoError(t, err)
	require.LessOrEqual(t, testing.AllocsPerRun(100, func() {
		_, _ = req.EncoderSubFrame(opts)
	}), 1.0, "only the output frame")
}

func TestMediaItems(t *testing.T) {
	orig := sampleGenerateRequest(t)
	payload := mustMarshal(t, orig)
	scanned, err := ScanGenerateRequest(payload)
	require.NoError(t, err)
	items, err := scanned.MediaItems()
	require.NoError(t, err)
	require.Len(t, items, 3)

	require.Equal(t, vllmpb.Modality_MODALITY_IMAGE, items[0].Modality)
	require.Equal(t, "img-1", items[0].UUID)
	require.False(t, items[0].HasFeatures)
	require.Equal(t, mustMarshal(t, orig.Media[0]), items[0].Body)
	offset := bytes.Index(payload, items[0].Body)
	require.Same(t, &payload[offset], &items[0].Body[0], "Body aliases the payload")

	require.Empty(t, items[1].UUID)
	require.False(t, items[1].HasFeatures)

	require.Equal(t, vllmpb.Modality_MODALITY_VIDEO, items[2].Modality)
	require.Equal(t, "vid-1", items[2].UUID)
	require.True(t, items[2].HasFeatures)
	require.Equal(t, "vid-ident", string(items[2].Identifier))
	require.True(t, items[2].HasMMHash)
	require.Equal(t, "hash-vid", string(items[2].MMHash))
	require.Equal(t, uint64(1), items[2].Offset)
	require.Equal(t, uint64(2), items[2].Length)

	// No media.
	none, err := ScanGenerateRequest(mustMarshal(t, &vllmpb.GenerateRequest{}))
	require.NoError(t, err)
	items, err = none.MediaItems()
	require.NoError(t, err)
	require.Nil(t, items)

	// source oneof: features followed by url -> url wins, clearing features.
	featItem := mustMarshal(t, &vllmpb.MediaItem{
		Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{Identifier: "img-1", Offset: 2, Length: 4}},
	})
	urlItem := mustMarshal(t, &vllmpb.MediaItem{Source: &vllmpb.MediaItem_Url{Url: "https://example.com/a.png"}})
	mergedPayload := protowire.AppendBytes(protowire.AppendTag(nil, reqMedia, protowire.BytesType), concat(featItem, urlItem))
	mergedReq, err := ScanGenerateRequest(mergedPayload)
	require.NoError(t, err)
	items, err = mergedReq.MediaItems()
	require.NoError(t, err)
	require.False(t, items[0].HasFeatures)
	require.Nil(t, items[0].Identifier)
	require.Zero(t, items[0].Offset)

	// Malformed item fields surface from MediaItems.
	for name, bad := range map[string][]byte{
		"modality bytes":  protowire.AppendString(protowire.AppendTag(nil, mediaModality, protowire.BytesType), "x"),
		"uuid varint":     protowire.AppendVarint(protowire.AppendTag(nil, mediaUUID, protowire.VarintType), 1),
		"url varint":      protowire.AppendVarint(protowire.AppendTag(nil, mediaURL, protowire.VarintType), 1),
		"features varint": protowire.AppendVarint(protowire.AppendTag(nil, mediaFeatures, protowire.VarintType), 1),
		"offset bytes": protowire.AppendBytes(protowire.AppendTag(nil, mediaFeatures, protowire.BytesType),
			protowire.AppendString(protowire.AppendTag(nil, featOffset, protowire.BytesType), "x")),
		"mm_hash varint": protowire.AppendBytes(protowire.AppendTag(nil, mediaFeatures, protowire.BytesType),
			protowire.AppendVarint(protowire.AppendTag(nil, featMMHash, protowire.VarintType), 1)),
	} {
		badReq, err := ScanGenerateRequest(protowire.AppendBytes(protowire.AppendTag(nil, reqMedia, protowire.BytesType), bad))
		require.NoError(t, err, name)
		_, err = badReq.MediaItems()
		require.ErrorIs(t, err, ErrMalformed, name)
	}
}

func TestMediaItemContentDigestAndRewrittenBody(t *testing.T) {
	a := MediaItem{Body: mustMarshal(t, &vllmpb.MediaItem{Source: &vllmpb.MediaItem_RawBytes{RawBytes: []byte("img")}, Uuid: "a"})}
	b := MediaItem{Body: mustMarshal(t, &vllmpb.MediaItem{Source: &vllmpb.MediaItem_RawBytes{RawBytes: []byte("img")}, Uuid: "b"})}
	c := MediaItem{Body: mustMarshal(t, &vllmpb.MediaItem{Source: &vllmpb.MediaItem_RawBytes{RawBytes: []byte("other")}})}
	require.Equal(t, a.ContentDigest(), b.ContentDigest(), "uuid is excluded from the digest")
	require.NotEqual(t, a.ContentDigest(), c.ContentDigest())
	require.Len(t, a.ContentDigest(), 64)

	// No rewrite returns the same slice.
	require.Same(t, &a.Body[0], &a.RewrittenBody("", nil)[0])

	// uuid override replaces every uuid field with exactly one.
	dup := MediaItem{Body: concat(a.Body, b.Body)}
	var got vllmpb.MediaItem
	require.NoError(t, proto.Unmarshal(dup.RewrittenBody("z", nil), &got))
	require.Equal(t, "z", got.GetUuid())
	require.Equal(t, "img", string(got.GetRawBytes()))
	uuidFields := 0
	require.NoError(t, protoscan.ForEachField(dup.RewrittenBody("z", nil), func(num protowire.Number, _ protowire.Type, _, _ []byte) error {
		if num == mediaUUID {
			uuidFields++
		}
		return nil
	}))
	require.Equal(t, 1, uuidFields)

	// Features offset rewrite drops a zero offset and keeps the other fields.
	feat := MediaItem{Body: mustMarshal(t, &vllmpb.MediaItem{
		Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
			Kwargs: []byte{1, 2}, Identifier: "id", Offset: 5, Length: 3, MmHash: proto.String("h"),
		}},
		Uuid: "u",
	})}
	for _, off := range []uint64{0, 1, 300} {
		o := off
		require.NoError(t, proto.Unmarshal(feat.RewrittenBody("", &o), &got))
		require.Equal(t, off, got.GetFeatures().GetOffset())
		require.Equal(t, uint64(3), got.GetFeatures().GetLength())
		require.Equal(t, "id", got.GetFeatures().GetIdentifier())
		require.Equal(t, "u", got.GetUuid())
		require.NoError(t, proto.Unmarshal(feat.RewrittenBody("v", &o), &got))
		require.Equal(t, "v", got.GetUuid())
		require.Equal(t, off, got.GetFeatures().GetOffset())
	}
}

func TestRewritePriority(t *testing.T) {
	withPriority, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model: "old-model", LoraName: "old-lora", Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}, Priority: 99,
	})
	require.NoError(t, err)
	withoutPriority, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model: "old-model", Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"},
	})
	require.NoError(t, err)

	for _, prio := range []int32{-10, -1, 0, 1, 42, math.MinInt32, math.MaxInt32} {
		for _, base := range [][]byte{withPriority, withoutPriority} {
			framed, err := RewritePriority(base, prio)
			require.NoError(t, err)
			got := decodeRequestFrame(t, framed)
			require.Equal(t, prio, got.GetPriority())
			require.Equal(t, "old-model", got.GetModel())
			require.Equal(t, "hi", got.GetText())
		}
	}

	// No client priority and priority 0: same frame, no allocation.
	same, err := RewritePriority(withoutPriority, 0)
	require.NoError(t, err)
	require.Same(t, &withoutPriority[0], &same[0])
	require.Zero(t, testing.AllocsPerRun(100, func() { _, _ = RewritePriority(withoutPriority, 0) }))
	require.Equal(t, 1.0, testing.AllocsPerRun(100, func() { _, _ = RewritePriority(withPriority, -4) }))

	_, err = RewritePriority([]byte{0, 0, 0, 0, 3, 0x12, 0x05, 'a'}, -1)
	require.ErrorIs(t, err, ErrMalformed)
	_, err = RewritePriority([]byte{0, 0}, -1)
	require.Error(t, err)
}

// kvFetchHints returns a one-action KVHintsEnvelope naming source.
func kvFetchHints(t testing.TB, source string) *vllmpb.KVHintsEnvelope {
	t.Helper()
	return &vllmpb.KVHintsEnvelope{
		ProtocolVersion: "1",
		MessageId:       "msg-" + source,
		Actions: []*vllmpb.KVHintAction{{
			ActionId:        "fetch-0",
			ActionType:      "kv.fetch",
			PayloadEncoding: &vllmpb.KVHintAction_Payload{Payload: mustStruct(t, map[string]any{"source": source})},
		}},
	}
}

func TestRewriteModelAndLoraName(t *testing.T) {
	base, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model: "old-model", LoraName: "old-lora", Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}, Priority: 99,
	})
	require.NoError(t, err)

	framed, err := RewriteModel(base, "new-model")
	require.NoError(t, err)
	got := decodeRequestFrame(t, framed)
	require.Equal(t, "new-model", got.GetModel())
	require.Equal(t, "old-lora", got.GetLoraName())
	require.Equal(t, int32(99), got.GetPriority())
	require.Equal(t, 1.0, testing.AllocsPerRun(100, func() { _, _ = RewriteModel(base, "new-model") }))

	framed, err = RewriteLoraName(base, "new-lora")
	require.NoError(t, err)
	got = decodeRequestFrame(t, framed)
	require.Equal(t, "old-model", got.GetModel())
	require.Equal(t, "new-lora", got.GetLoraName())

	// Empty value drops the field. Duplicate fields collapse to one.
	dup := concat(base, base[grpcframe.HeaderLen:])
	dup, err = grpcframe.FramePayload(dup[grpcframe.HeaderLen:])
	require.NoError(t, err)
	framed, err = RewriteLoraName(dup, "")
	require.NoError(t, err)
	got = decodeRequestFrame(t, framed)
	require.Empty(t, got.GetLoraName())
	require.Equal(t, "old-model", got.GetModel())

	_, err = RewriteModel([]byte{0, 0, 0, 0, 3, 0x12, 0x05, 'a'}, "m")
	require.ErrorIs(t, err, ErrMalformed)
	_, err = RewriteModel(nil, "m")
	require.Error(t, err)
}

func TestDropTransferParams(t *testing.T) {
	spoofed, err := grpcframe.MarshalProto(sampleGenerateRequest(t))
	require.NoError(t, err)
	framed, dropped, err := DropTransferParams(spoofed)
	require.NoError(t, err)
	require.Equal(t, []string{"kv.kv_transfer_params", "kv.ec_transfer_params"}, dropped)
	requireProtoEqual(t, cleanSample(t), decodeRequestFrame(t, framed))
	// Two allocations: the rewritten frame and the dropped-names slice.
	require.Equal(t, 2.0, testing.AllocsPerRun(100, func() { _, _, _ = DropTransferParams(spoofed) }))

	// A kv message that held only transfer params is removed.
	onlySpoofed, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
		Kv: &vllmpb.KVCacheParameters{
			EcTransferParamsEncoding: &vllmpb.KVCacheParameters_EcTransferParams{EcTransferParams: mustStruct(t, map[string]any{"mm_hash": "abc"})},
		},
	})
	require.NoError(t, err)
	framed, dropped, err = DropTransferParams(onlySpoofed)
	require.NoError(t, err)
	require.Equal(t, []string{"kv.ec_transfer_params"}, dropped)
	requireProtoEqual(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
	}, decodeRequestFrame(t, framed))

	// A request without transfer params comes back as the same frame.
	clean, err := grpcframe.MarshalProto(cleanSample(t))
	require.NoError(t, err)
	framed, dropped, err = DropTransferParams(clean)
	require.NoError(t, err)
	require.Empty(t, dropped)
	require.Same(t, &clean[0], &framed[0])
	require.Zero(t, testing.AllocsPerRun(100, func() { _, _, _ = DropTransferParams(clean) }))

	// Protobuf merges repeated kv messages, so each one loses its transfer params
	// and duplicate field names are reported once.
	second := mustMarshal(t, &vllmpb.GenerateRequest{Kv: &vllmpb.KVCacheParameters{
		KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: mustStruct(t, map[string]any{"do_remote_prefill": true})},
	}})
	merged, err := grpcframe.FramePayload(concat(spoofed[grpcframe.HeaderLen:], second))
	require.NoError(t, err)
	framed, dropped, err = DropTransferParams(merged)
	require.NoError(t, err)
	require.Equal(t, []string{"kv.kv_transfer_params", "kv.ec_transfer_params"}, dropped)
	requireProtoEqual(t, cleanSample(t), decodeRequestFrame(t, framed))

	// An untouched empty kv message before a stripped kv message is kept intact.
	emptyKV := protowire.AppendBytes(protowire.AppendTag(nil, reqKV, protowire.BytesType), nil)
	withEmpty, err := grpcframe.FramePayload(concat(emptyKV, onlySpoofed[grpcframe.HeaderLen:]))
	require.NoError(t, err)
	framed, dropped, err = DropTransferParams(withEmpty)
	require.NoError(t, err)
	require.Equal(t, []string{"kv.ec_transfer_params"}, dropped)
	require.Equal(t, len(framed), cap(framed), "pass 1 and pass 2 sizing must match")
	requireProtoEqual(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
		Kv:     &vllmpb.KVCacheParameters{},
	}, decodeRequestFrame(t, framed))

	// JSON transfer param fields are also stripped by both DropTransferParams
	// and ScanGenerateRequest.
	jsonPayload := mustMarshal(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
		Kv: &vllmpb.KVCacheParameters{
			CacheSalt:                "tenant-a",
			KvTransferParamsEncoding: &vllmpb.KVCacheParameters_KvTransferParamsJson{KvTransferParamsJson: `{"do_remote_prefill":true}`},
			EcTransferParamsEncoding: &vllmpb.KVCacheParameters_EcTransferParamsJson{EcTransferParamsJson: `{"mm_hash":"abc"}`},
		},
	})
	jsonFrame, err := grpcframe.FramePayload(jsonPayload)
	require.NoError(t, err)
	framed, dropped, err = DropTransferParams(jsonFrame)
	require.NoError(t, err)
	require.Equal(t, []string{"kv.kv_transfer_params_json", "kv.ec_transfer_params_json"}, dropped)
	requireProtoEqual(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
		Kv:     &vllmpb.KVCacheParameters{CacheSalt: "tenant-a"},
	}, decodeRequestFrame(t, framed))

	scannedJSON, err := ScanGenerateRequest(jsonPayload)
	require.NoError(t, err)
	require.True(t, scannedJSON.HadClientTransferParams())
	scannedFrame, err := scannedJSON.Frame(LegOptions{})
	require.NoError(t, err)
	requireProtoEqual(t, &vllmpb.GenerateRequest{
		Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
		Kv:     &vllmpb.KVCacheParameters{CacheSalt: "tenant-a"},
	}, decodeRequestFrame(t, scannedFrame))

	// kv_hints names a peer the engine connects to, so it is dropped with the
	// transfer params and reported after them in schema order.
	withHints := sampleGenerateRequest(t)
	withHints.KvHints = kvFetchHints(t, "203.0.113.7:7000")
	hinted, err := grpcframe.MarshalProto(withHints)
	require.NoError(t, err)
	framed, dropped, err = DropTransferParams(hinted)
	require.NoError(t, err)
	require.Equal(t, []string{"kv.kv_transfer_params", "kv.ec_transfer_params", "kv_hints"}, dropped)
	requireProtoEqual(t, cleanSample(t), decodeRequestFrame(t, framed))
	require.Equal(t, 2.0, testing.AllocsPerRun(100, func() { _, _, _ = DropTransferParams(hinted) }))

	// The engine merges repeated kv_hints fields, so every one is dropped and
	// the name is reported once.
	hintsOnly := cleanSample(t)
	hintsOnly.KvHints = kvFetchHints(t, "203.0.113.7:7000")
	repeatedHints, err := grpcframe.FramePayload(concat(
		mustMarshal(t, hintsOnly),
		mustMarshal(t, &vllmpb.GenerateRequest{KvHints: kvFetchHints(t, "198.51.100.1:7000")}),
	))
	require.NoError(t, err)
	framed, dropped, err = DropTransferParams(repeatedHints)
	require.NoError(t, err)
	require.Equal(t, []string{"kv_hints"}, dropped)
	require.Equal(t, len(framed), cap(framed), "pass 1 and pass 2 sizing must match")
	requireProtoEqual(t, cleanSample(t), decodeRequestFrame(t, framed))

	framed, dropped, err = DropTransferParams([]byte{0, 0, 0, 0, 3, 0x12, 0x05, 'a'})
	require.ErrorIs(t, err, ErrMalformed)
	require.Nil(t, framed)
	require.Nil(t, dropped)
	framed, dropped, err = DropTransferParams(nil)
	require.Error(t, err)
	require.Nil(t, framed)
	require.Nil(t, dropped)
}

func TestScanGenerateResponse(t *testing.T) {
	kvStruct := mustStruct(t, map[string]any{
		"do_remote_prefill": true,
		"remote_engine_id":  "prefill-0",
		"remote_port":       float64(5557),
	})
	ecStruct := mustStruct(t, map[string]any{"mm_hash": "abc123"})

	tests := []struct {
		name string
		resp *vllmpb.GenerateResponse
		want ResponseInfo
	}{
		{
			name: "first stream chunk with prompt info and token delta",
			resp: &vllmpb.GenerateResponse{
				PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 512, TokenIds: []uint32{1, 2, 3}, Media: promptMediaItems()},
				Outputs:    &vllmpb.SequenceOutput{Index: 0, Text: "Hey", NumTokens: 1, TokenIds: []uint32{9906}},
			},
			want: ResponseInfo{HasPromptInfo: true, NumPromptTokens: 512, HasOutputs: true},
		},
		{
			name: "intermediate token chunk",
			resp: &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{Index: 1, Text: "lo", NumTokens: 2}},
			want: ResponseInfo{HasOutputs: true},
		},
		{
			name: "terminal prefill response with cached=0 and transfer structs",
			resp: &vllmpb.GenerateResponse{
				PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 64, NumCachedTokens: proto.Uint32(0), NumCacheCreationTokens: proto.Uint32(48)},
				Outputs: &vllmpb.SequenceOutput{
					NumTokens: 1,
					FinishInfo: &vllmpb.FinishInfo{
						NumOutputTokens:  1,
						FinishReason:     vllmpb.FinishInfo_LENGTH,
						NumCachedTokens:  proto.Uint32(0),
						KvTransferParams: kvStruct,
						EcTransferParams: ecStruct,
					},
				},
			},
			want: ResponseInfo{
				HasPromptInfo: true, NumPromptTokens: 64, HasOutputs: true,
				HasCacheCreationTokens: true, NumCacheCreationTokens: 48, hasPromptCachedTokens: true,
				HasFinishInfo: true, NumOutputTokens: 1,
				HasCachedTokens: true, NumCachedTokens: 0, hasKVTransferParams: true, hasECTransferParams: true,
			},
		},
		{
			name: "terminal without cached tokens",
			resp: &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{
				FinishInfo: &vllmpb.FinishInfo{NumOutputTokens: 7, FinishReason: vllmpb.FinishInfo_STOP},
			}},
			want: ResponseInfo{HasOutputs: true, HasFinishInfo: true, NumOutputTokens: 7},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			payload := mustMarshal(t, tc.resp)
			got, err := ScanGenerateResponse(payload)
			require.NoError(t, err)
			got.promptInfoRaw, got.kvTransferRaw, got.ecTransferRaw = nil, nil, nil
			require.Equal(t, tc.want, got)
			require.Zero(t, testing.AllocsPerRun(100, func() { _, _ = ScanGenerateResponse(payload) }))

			got, err = ScanGenerateResponse(payload)
			require.NoError(t, err)
			kv, err := got.KVTransferParams()
			require.NoError(t, err)
			ec, err := got.ECTransferParams()
			require.NoError(t, err)
			if got.hasKVTransferParams {
				require.Equal(t, kvStruct.AsMap(), kv)
				require.Equal(t, ecStruct.AsMap(), ec)
			} else {
				require.Nil(t, kv)
				require.Nil(t, ec)
			}
		})
	}

	// Repeated finish_info.kv_transfer_params bodies merge.
	part1 := mustMarshal(t, &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{FinishInfo: &vllmpb.FinishInfo{
		KvTransferParams: mustStruct(t, map[string]any{"a": 1, "k": "one"}),
		EcTransferParams: mustStruct(t, map[string]any{"e": 1}),
	}}})
	part2 := mustMarshal(t, &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{FinishInfo: &vllmpb.FinishInfo{
		KvTransferParams: mustStruct(t, map[string]any{"k": "two"}),
		EcTransferParams: mustStruct(t, map[string]any{"f": 2}),
	}}})
	merged := concat(part1, part2)
	var wantResp vllmpb.GenerateResponse
	require.NoError(t, proto.Unmarshal(merged, &wantResp))
	info, err := ScanGenerateResponse(merged)
	require.NoError(t, err)
	kv, err := info.KVTransferParams()
	require.NoError(t, err)
	require.Equal(t, wantResp.GetOutputs().GetFinishInfo().GetKvTransferParams().AsMap(), kv)
	ec, err := info.ECTransferParams()
	require.NoError(t, err)
	require.Equal(t, wantResp.GetOutputs().GetFinishInfo().GetEcTransferParams().AsMap(), ec)

	// Malformed inputs.
	payload := mustMarshal(t, tests[2].resp)
	_, err = ScanGenerateResponse(payload[:len(payload)-1])
	require.ErrorIs(t, err, ErrMalformed)
	wrapOutputs := func(inner []byte) []byte {
		return protowire.AppendBytes(protowire.AppendTag(nil, respOutputs, protowire.BytesType), inner)
	}
	wrapFinish := func(inner []byte) []byte {
		return wrapOutputs(protowire.AppendBytes(protowire.AppendTag(nil, seqFinishInfo, protowire.BytesType), inner))
	}
	wrapPrompt := func(num protowire.Number) []byte {
		return protowire.AppendBytes(protowire.AppendTag(nil, respPromptInfo, protowire.BytesType), protowire.AppendString(protowire.AppendTag(nil, num, protowire.BytesType), "x"))
	}
	for name, bad := range map[string][]byte{
		"prompt_info varint":    protowire.AppendVarint(protowire.AppendTag(nil, respPromptInfo, protowire.VarintType), 1),
		"outputs varint":        protowire.AppendVarint(protowire.AppendTag(nil, respOutputs, protowire.VarintType), 1),
		"num_prompt bytes":      wrapPrompt(promptNumTokens),
		"prompt cached bytes":   wrapPrompt(promptNumCachedTokens),
		"prompt creation bytes": wrapPrompt(promptNumCacheCreationTokens),
		"finish varint":         wrapOutputs(protowire.AppendVarint(protowire.AppendTag(nil, seqFinishInfo, protowire.VarintType), 1)),
		"num_output bytes":      wrapFinish(protowire.AppendString(protowire.AppendTag(nil, finishNumOutputTokens, protowire.BytesType), "x")),
		"cached bytes":          wrapFinish(protowire.AppendString(protowire.AppendTag(nil, finishNumCachedTokens, protowire.BytesType), "x")),
		"kv varint":             wrapFinish(protowire.AppendVarint(protowire.AppendTag(nil, finishKVTransferParams, protowire.VarintType), 1)),
		"kv json varint":        wrapFinish(protowire.AppendVarint(protowire.AppendTag(nil, finishKVTransferParamsJSON, protowire.VarintType), 1)),
		"ec varint":             wrapFinish(protowire.AppendVarint(protowire.AppendTag(nil, finishECTransferParams, protowire.VarintType), 1)),
		"ec json varint":        wrapFinish(protowire.AppendVarint(protowire.AppendTag(nil, finishECTransferParamsJSON, protowire.VarintType), 1)),
	} {
		_, err := ScanGenerateResponse(bad)
		require.ErrorIs(t, err, ErrMalformed, name)
	}
	// A malformed Struct body is reported by the decoder, not the scanner.
	info, err = ScanGenerateResponse(wrapFinish(protowire.AppendBytes(protowire.AppendTag(nil, finishKVTransferParams, protowire.BytesType), []byte{0x80})))
	require.NoError(t, err)
	_, err = info.KVTransferParams()
	require.ErrorIs(t, err, ErrMalformed)
}

func TestOnlyPrefillProgress(t *testing.T) {
	frame := func(resp *vllmpb.GenerateResponse) []byte {
		framed, err := grpcframe.MarshalProto(resp)
		require.NoError(t, err)
		return framed
	}
	message := &vllmpb.GenerateResponse{PrefillProgress: &vllmpb.PrefillProgress{RemainingPrefillTokens: 4096}}
	progress := frame(message)
	output := frame(&vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{NumTokens: 1}})
	// The second field has a tag and no value.
	malformed, err := grpcframe.FinishFrame(slices.Concat(make([]byte, grpcframe.HeaderLen), mustMarshal(t, message),
		protowire.AppendTag(nil, respPrefillProgress, protowire.BytesType)))
	require.NoError(t, err)

	tests := []struct {
		name string
		body []byte
		want bool
	}{
		{name: "progress_frames", body: slices.Concat(progress, progress), want: true},
		{name: "progress_then_output", body: slices.Concat(progress, output)},
		{name: "prompt_info", body: frame(&vllmpb.GenerateResponse{PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 3}})},
		{name: "cut_frame", body: progress[:len(progress)-1]},
		{name: "progress_then_cut_output", body: slices.Concat(progress, output[:3])},
		{name: "progress_then_malformed_field", body: malformed},
		{name: "empty_message", body: frame(&vllmpb.GenerateResponse{})},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, OnlyPrefillProgress(tc.body))
		})
	}
}

func TestScanGenerateResponseTransferParamsJSON(t *testing.T) {
	successCases := []struct {
		name   string
		resp   *vllmpb.GenerateResponse
		wantKV map[string]any
		wantEC map[string]any
	}{
		{
			name: "json_only",
			resp: &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{
					FinishInfo: &vllmpb.FinishInfo{
						NumOutputTokens:      1,
						FinishReason:         vllmpb.FinishInfo_LENGTH,
						KvTransferParamsJson: proto.String(`{"remote_host":"10.0.0.1","remote_port":5557}`),
						EcTransferParamsJson: proto.String(`{"mm_hash":{"transfer_id":"ec-1"}}`),
					},
				},
			},
			wantKV: map[string]any{"remote_host": "10.0.0.1", "remote_port": float64(5557)},
			wantEC: map[string]any{"mm_hash": map[string]any{"transfer_id": "ec-1"}},
		},
		{
			name: "json_preferred_over_struct",
			resp: &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{
					FinishInfo: &vllmpb.FinishInfo{
						NumOutputTokens:      1,
						FinishReason:         vllmpb.FinishInfo_LENGTH,
						KvTransferParams:     mustStruct(t, map[string]any{"source": "struct"}),
						KvTransferParamsJson: proto.String(`{"source":"json"}`),
						EcTransferParams:     mustStruct(t, map[string]any{"source": "struct"}),
						EcTransferParamsJson: proto.String(`{"source":"json"}`),
					},
				},
			},
			wantKV: map[string]any{"source": "json"},
			wantEC: map[string]any{"source": "json"},
		},
		{
			name: "empty_json_object",
			resp: &vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{
					FinishInfo: &vllmpb.FinishInfo{
						NumOutputTokens:      1,
						FinishReason:         vllmpb.FinishInfo_STOP,
						KvTransferParamsJson: proto.String(`{}`),
						EcTransferParamsJson: proto.String(`{}`),
					},
				},
			},
			wantKV: map[string]any{},
			wantEC: map[string]any{},
		},
	}

	for _, tc := range successCases {
		t.Run(tc.name, func(t *testing.T) {
			payload := mustMarshal(t, tc.resp)
			require.Zero(t, testing.AllocsPerRun(100, func() { _, _ = ScanGenerateResponse(payload) }))

			info, err := ScanGenerateResponse(payload)
			require.NoError(t, err)
			kv, err := info.KVTransferParams()
			require.NoError(t, err)
			require.Equal(t, tc.wantKV, kv)
			ec, err := info.ECTransferParams()
			require.NoError(t, err)
			require.Equal(t, tc.wantEC, ec)
		})
	}

	// Repeated FinishInfo optional string fields keep the last value.
	part1 := mustMarshal(t, &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{FinishInfo: &vllmpb.FinishInfo{
		KvTransferParamsJson: proto.String(`{"a":1,"k":"one"}`),
		EcTransferParamsJson: proto.String(`{"e":1}`),
	}}})
	part2 := mustMarshal(t, &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{FinishInfo: &vllmpb.FinishInfo{
		KvTransferParamsJson: proto.String(`{"k":"two"}`),
		EcTransferParamsJson: proto.String(`{"f":2}`),
	}}})
	info, err := ScanGenerateResponse(concat(part1, part2))
	require.NoError(t, err)
	kv, err := info.KVTransferParams()
	require.NoError(t, err)
	require.Equal(t, map[string]any{"k": "two"}, kv)
	ec, err := info.ECTransferParams()
	require.NoError(t, err)
	require.Equal(t, map[string]any{"f": float64(2)}, ec)

	wrapFinish := func(inner []byte) []byte {
		seq := protowire.AppendBytes(protowire.AppendTag(nil, seqFinishInfo, protowire.BytesType), inner)
		return protowire.AppendBytes(protowire.AppendTag(nil, respOutputs, protowire.BytesType), seq)
	}
	errorCases := []struct {
		name string
		raw  []byte
	}{
		{name: "empty_string", raw: nil},
		{name: "truncated_json", raw: []byte("{")},
		{name: "json_array", raw: []byte("[1]")},
		{name: "json_null", raw: []byte("null")},
		{name: "trailing_tokens", raw: []byte("{} {}")},
		{name: "invalid_utf8", raw: []byte("{\"k\":\"\xff\"}")},
	}
	for _, tc := range errorCases {
		t.Run("invalid_kv_"+tc.name, func(t *testing.T) {
			// Malformed kv_transfer_params_json fails even when Struct is also set.
			finBody := protowire.AppendBytes(protowire.AppendTag(nil, finishKVTransferParams, protowire.BytesType), mustMarshal(t, mustStruct(t, map[string]any{"ok": true})))
			finBody = protowire.AppendBytes(protowire.AppendTag(finBody, finishKVTransferParamsJSON, protowire.BytesType), tc.raw)

			got, err := ScanGenerateResponse(wrapFinish(finBody))
			require.NoError(t, err)
			_, err = got.KVTransferParams()
			require.ErrorIs(t, err, ErrMalformed)
		})
		t.Run("invalid_ec_"+tc.name, func(t *testing.T) {
			finBody := protowire.AppendBytes(protowire.AppendTag(nil, finishECTransferParams, protowire.BytesType), mustMarshal(t, mustStruct(t, map[string]any{"ok": true})))
			finBody = protowire.AppendBytes(protowire.AppendTag(finBody, finishECTransferParamsJSON, protowire.BytesType), tc.raw)

			got, err := ScanGenerateResponse(wrapFinish(finBody))
			require.NoError(t, err)
			_, err = got.ECTransferParams()
			require.ErrorIs(t, err, ErrMalformed)
		})
	}
}

func promptMediaItems() []*vllmpb.MediaItem {
	return []*vllmpb.MediaItem{
		{Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
			Identifier: "image-1", Offset: 1, Length: 2, Kwargs: []byte{0x81, 0xa3, 'c', 'p', 'u', 1},
		}}},
		{Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
			Identifier: "image-2", Offset: 3, Length: 1, Kwargs: []byte{0x80},
		}}},
	}
}

func TestPreparedPrompt(t *testing.T) {
	media := promptMediaItems()
	bodies := [][]byte{mustMarshal(t, media[0]), mustMarshal(t, media[1])}
	packed := mustMarshal(t, &vllmpb.GenerateResponse{PromptInfo: &vllmpb.PromptInfo{
		NumPromptTokens: 2, TokenIds: []uint32{0, 300}, Media: media[:1],
	}})
	unpacked := protowire.AppendTag(nil, promptTokenIDs, protowire.VarintType)
	unpacked = append(unpacked, 0x81, 0) // Non-canonical 1.
	unpacked = protowire.AppendVarint(protowire.AppendTag(unpacked, promptTokenIDs, protowire.VarintType), 128)
	unpacked = protowire.AppendBytes(protowire.AppendTag(unpacked, promptMedia, protowire.BytesType), bodies[1])
	unpacked = protowire.AppendBytes(protowire.AppendTag(nil, respPromptInfo, protowire.BytesType), unpacked)
	tests := []struct {
		name    string
		payload []byte
		want    PreparedPrompt
	}{
		{name: "no_prompt_info"},
		{
			name:    "media_only",
			payload: mustMarshal(t, &vllmpb.GenerateResponse{PromptInfo: &vllmpb.PromptInfo{Media: media}}),
			want:    PreparedPrompt{MediaBodies: bodies},
		},
		{
			name:    "packed",
			payload: packed,
			want:    PreparedPrompt{TokenIDsPacked: []byte{0, 0xac, 2}, MediaBodies: bodies[:1]},
		},
		{
			name:    "unpacked",
			payload: unpacked,
			want:    PreparedPrompt{TokenIDsPacked: []byte{1, 0x80, 1}, MediaBodies: bodies[1:]},
		},
		{
			name:    "merged_prompt_info",
			payload: concat(packed, unpacked),
			want:    PreparedPrompt{TokenIDsPacked: []byte{0, 0xac, 2, 1, 0x80, 1}, MediaBodies: bodies},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			info, err := ScanGenerateResponse(tc.payload)
			require.NoError(t, err)
			got, err := info.PreparedPrompt()
			require.NoError(t, err)
			clear(tc.payload)
			require.Equal(t, tc.want, got)
		})
	}
}

func TestPreparedPromptMalformed(t *testing.T) {
	for name, body := range map[string][]byte{
		"token_ids_fixed32": protowire.AppendFixed32(protowire.AppendTag(nil, promptTokenIDs, protowire.Fixed32Type), 1),
		"truncated_packed":  protowire.AppendBytes(protowire.AppendTag(nil, promptTokenIDs, protowire.BytesType), []byte{1, 0x80}),
		"token_id_overflow": protowire.AppendVarint(protowire.AppendTag(nil, promptTokenIDs, protowire.VarintType), math.MaxUint32+1),
		"media_varint":      protowire.AppendVarint(protowire.AppendTag(nil, promptMedia, protowire.VarintType), 1),
		"media_body":        protowire.AppendBytes(protowire.AppendTag(nil, promptMedia, protowire.BytesType), []byte{0x80}),
		"media_features": protowire.AppendBytes(protowire.AppendTag(nil, promptMedia, protowire.BytesType),
			protowire.AppendBytes(protowire.AppendTag(nil, mediaFeatures, protowire.BytesType), []byte{0x80})),
		"media_modality_bytes": protowire.AppendBytes(protowire.AppendTag(nil, promptMedia, protowire.BytesType),
			protowire.AppendBytes(protowire.AppendTag(nil, mediaModality, protowire.BytesType), nil)),
		"features_identifier_varint": protowire.AppendBytes(protowire.AppendTag(nil, promptMedia, protowire.BytesType),
			protowire.AppendBytes(protowire.AppendTag(nil, mediaFeatures, protowire.BytesType),
				protowire.AppendVarint(protowire.AppendTag(nil, featIdentifier, protowire.VarintType), 1))),
	} {
		t.Run(name, func(t *testing.T) {
			payload := protowire.AppendBytes(protowire.AppendTag(nil, respPromptInfo, protowire.BytesType), body)
			info, err := ScanGenerateResponse(payload)
			require.NoError(t, err)
			_, err = info.PreparedPrompt()
			require.ErrorIs(t, err, ErrMalformed)
		})
	}
}

func TestRewriteCacheCounts(t *testing.T) {
	// 1. Intermediate token frame: returned untouched (same slice, 0 allocs),
	// even with non-canonical varints.
	interPayload := mustMarshal(t, &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{Text: "token", NumTokens: 1, TokenIds: []uint32{42}},
	})
	interFrame, err := grpcframe.FramePayload(interPayload)
	require.NoError(t, err)
	interCounts := CacheCounts{CachedTokens: proto.Uint32(96), CacheCreationTokens: proto.Uint32(160)}
	gotInter, err := RewriteCacheCounts(interFrame, interCounts)
	require.NoError(t, err)
	require.Same(t, &interFrame[0], &gotInter[0])
	require.Zero(t, testing.AllocsPerRun(100, func() { _, _ = RewriteCacheCounts(interFrame, interCounts) }))

	// 2. Terminal frame that already carries the counts: same slice, 0 allocs.
	matchingCounts := CacheCounts{CachedTokens: proto.Uint32(48), CacheCreationTokens: proto.Uint32(16)}
	matchingFrame, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 64, NumCachedTokens: proto.Uint32(48), NumCacheCreationTokens: proto.Uint32(16)},
		Outputs: &vllmpb.SequenceOutput{FinishInfo: &vllmpb.FinishInfo{
			NumOutputTokens: 10,
			FinishReason:    vllmpb.FinishInfo_STOP,
			StopReason:      &vllmpb.FinishInfo_EosTokenId{EosTokenId: 128009},
			NumCachedTokens: proto.Uint32(48),
		}},
	})
	require.NoError(t, err)
	gotMatching, err := RewriteCacheCounts(matchingFrame, matchingCounts)
	require.NoError(t, err)
	require.Same(t, &matchingFrame[0], &gotMatching[0])
	require.Zero(t, testing.AllocsPerRun(100, func() { _, _ = RewriteCacheCounts(matchingFrame, matchingCounts) }))

	// 3. Terminal frames that need substitution: from nil, from a value, to 0, to a multi-byte varint.
	richTerminal := &vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 256, TokenIds: []uint32{1, 2, 3}},
		Outputs: &vllmpb.SequenceOutput{
			Index: 0, Text: "world!", NumTokens: 2, TokenIds: []uint32{1917, 0},
			Logprobs: []float32{-0.1, -0.2}, Ranks: []uint32{1, 1},
			FinishInfo: &vllmpb.FinishInfo{
				NumOutputTokens:  32,
				FinishReason:     vllmpb.FinishInfo_STOP,
				StopReason:       &vllmpb.FinishInfo_StopString{StopString: "!"},
				NumCachedTokens:  proto.Uint32(4),
				KvTransferParams: mustStruct(t, map[string]any{"remote_engine_id": "e1"}),
			},
			SamplingMask: []*vllmpb.TokenIds{{Ids: []uint32{7, 8}}},
		},
	}
	for _, cached := range []uint32{0, 64, 100000} {
		in := proto.Clone(richTerminal).(*vllmpb.GenerateResponse)
		if cached == 64 {
			in.Outputs.FinishInfo.NumCachedTokens = nil
		}
		frame, err := grpcframe.MarshalProto(in)
		require.NoError(t, err)
		counts := CacheCounts{CachedTokens: &cached}
		rewritten, err := RewriteCacheCounts(frame, counts)
		require.NoError(t, err)
		require.Equal(t, 1.0, testing.AllocsPerRun(100, func() { _, _ = RewriteCacheCounts(frame, counts) }))
		want := proto.Clone(in).(*vllmpb.GenerateResponse)
		want.Outputs.FinishInfo.NumCachedTokens = proto.Uint32(cached)
		want.PromptInfo.NumCachedTokens = proto.Uint32(cached)
		requireProtoEqual(t, want, decodeResponseFrame(t, rewritten))
	}

	// 4. Concatenated duplicate outputs messages on the wire.
	part1 := mustMarshal(t, &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{Text: "a", NumTokens: 1}})
	part2 := mustMarshal(t, &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{FinishInfo: &vllmpb.FinishInfo{
		NumOutputTokens: 1, FinishReason: vllmpb.FinishInfo_LENGTH, NumCachedTokens: proto.Uint32(2),
	}}})
	dupFrame, err := grpcframe.FramePayload(concat(part1, part2))
	require.NoError(t, err)
	dupRewritten, err := RewriteCacheCounts(dupFrame, CacheCounts{CachedTokens: proto.Uint32(80)})
	require.NoError(t, err)
	gotDup := decodeResponseFrame(t, dupRewritten)
	require.Equal(t, uint32(80), gotDup.GetOutputs().GetFinishInfo().GetNumCachedTokens())
	require.Equal(t, "a", gotDup.GetOutputs().GetText())

	// 5. Wire inputs with a repeated num_cached_tokens in one finish_info, and
	// with a repeated finish_info in one outputs, rewrite like a full decode.
	finishBody := mustMarshal(t, richTerminal.GetOutputs().GetFinishInfo())
	dupCached := protowire.AppendVarint(protowire.AppendTag(append([]byte{}, finishBody...), finishNumCachedTokens, protowire.VarintType), 9)
	seqDupCached := protowire.AppendBytes(protowire.AppendTag(nil, seqFinishInfo, protowire.BytesType), dupCached)
	seqDupFinish := protowire.AppendBytes(protowire.AppendTag(nil, seqFinishInfo, protowire.BytesType), finishBody)
	seqDupFinish = protowire.AppendBytes(protowire.AppendTag(seqDupFinish, seqFinishInfo, protowire.BytesType), finishBody)
	for name, seqBody := range map[string][]byte{"repeated num_cached_tokens": seqDupCached, "repeated finish_info": seqDupFinish} {
		payload := protowire.AppendBytes(protowire.AppendTag(nil, respOutputs, protowire.BytesType), seqBody)
		frame, err := grpcframe.FramePayload(payload)
		require.NoError(t, err)
		rewritten, err := RewriteCacheCounts(frame, CacheCounts{CachedTokens: proto.Uint32(80)})
		require.NoError(t, err, name)
		var want vllmpb.GenerateResponse
		require.NoError(t, proto.Unmarshal(payload, &want))
		want.Outputs.FinishInfo.NumCachedTokens = proto.Uint32(80)
		requireProtoEqual(t, &want, decodeResponseFrame(t, rewritten))
	}

	// 6. Errors: bad frame header, malformed payload.
	bad := []byte{0, 0, 0, 0, 3, 0x12, 0x05, 'a'}
	got, err := RewriteCacheCounts(bad, CacheCounts{CachedTokens: proto.Uint32(1)})
	require.ErrorIs(t, err, ErrMalformed)
	require.Nil(t, got)
	got, err = RewriteCacheCounts([]byte{0, 0}, CacheCounts{CachedTokens: proto.Uint32(1)})
	require.Error(t, err)
	require.Nil(t, got)
}

func TestRewriteCacheCountsPromptInfo(t *testing.T) {
	maxCount := uint32(math.MaxUint32)
	prompt := func(cached, created *uint32) *vllmpb.PromptInfo {
		return &vllmpb.PromptInfo{
			NumPromptTokens: 360, TokenIds: []uint32{1, 300, 70000}, Logprobs: []float32{0, -0.5, -1},
			NumCachedTokens: cached, NumCacheCreationTokens: created, Media: promptMediaItems(),
		}
	}
	delta := &vllmpb.SequenceOutput{Text: "Hey", NumTokens: 1, TokenIds: []uint32{9906}}
	finish := func(cached *uint32) *vllmpb.SequenceOutput {
		return &vllmpb.SequenceOutput{Text: "!", FinishInfo: &vllmpb.FinishInfo{NumOutputTokens: 1, NumCachedTokens: cached}}
	}

	tests := []struct {
		name   string
		resp   *vllmpb.GenerateResponse
		counts CacheCounts
		want   *vllmpb.GenerateResponse
	}{
		{
			name:   "first_stream_frame",
			resp:   &vllmpb.GenerateResponse{PromptInfo: prompt(proto.Uint32(320), proto.Uint32(0)), Outputs: delta},
			counts: CacheCounts{CachedTokens: proto.Uint32(0), CacheCreationTokens: proto.Uint32(320)},
			want:   &vllmpb.GenerateResponse{PromptInfo: prompt(proto.Uint32(0), proto.Uint32(320)), Outputs: delta},
		},
		{
			name:   "unary_response",
			resp:   &vllmpb.GenerateResponse{PromptInfo: prompt(proto.Uint32(320), proto.Uint32(0)), Outputs: finish(proto.Uint32(320))},
			counts: CacheCounts{CachedTokens: &maxCount, CacheCreationTokens: &maxCount},
			want:   &vllmpb.GenerateResponse{PromptInfo: prompt(&maxCount, &maxCount), Outputs: finish(&maxCount)},
		},
		{
			name:   "finish_info_already_matches",
			resp:   &vllmpb.GenerateResponse{PromptInfo: prompt(proto.Uint32(320), nil), Outputs: finish(proto.Uint32(64))},
			counts: CacheCounts{CachedTokens: proto.Uint32(64)},
			want:   &vllmpb.GenerateResponse{PromptInfo: prompt(proto.Uint32(64), nil), Outputs: finish(proto.Uint32(64))},
		},
		{
			name:   "creation_count_only",
			resp:   &vllmpb.GenerateResponse{PromptInfo: prompt(proto.Uint32(320), proto.Uint32(0)), Outputs: finish(proto.Uint32(320))},
			counts: CacheCounts{CacheCreationTokens: proto.Uint32(256)},
			want:   &vllmpb.GenerateResponse{PromptInfo: prompt(proto.Uint32(320), proto.Uint32(256)), Outputs: finish(proto.Uint32(320))},
		},
		{
			name:   "cached_count_only_keeps_creation_count",
			resp:   &vllmpb.GenerateResponse{PromptInfo: prompt(proto.Uint32(320), proto.Uint32(16))},
			counts: CacheCounts{CachedTokens: proto.Uint32(0)},
			want:   &vllmpb.GenerateResponse{PromptInfo: prompt(proto.Uint32(0), proto.Uint32(16))},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			frame, err := grpcframe.MarshalProto(tc.resp)
			require.NoError(t, err)
			rewritten, err := RewriteCacheCounts(frame, tc.counts)
			require.NoError(t, err)
			requireProtoEqual(t, tc.want, decodeResponseFrame(t, rewritten))
			require.Len(t, rewritten, grpcframe.HeaderLen+proto.Size(tc.want), "the replaced counts must not stay on the wire")
			require.Equal(t, 1.0, testing.AllocsPerRun(100, func() { _, _ = RewriteCacheCounts(frame, tc.counts) }))
		})
	}
}

func TestRewriteCacheCountsRepeatedPromptInfo(t *testing.T) {
	payload := concat(
		mustMarshal(t, &vllmpb.GenerateResponse{PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 5, NumCachedTokens: proto.Uint32(4)}}),
		mustMarshal(t, &vllmpb.GenerateResponse{PromptInfo: &vllmpb.PromptInfo{TokenIds: []uint32{7}, NumCachedTokens: proto.Uint32(3)}}),
	)
	frame, err := grpcframe.FramePayload(payload)
	require.NoError(t, err)
	rewritten, err := RewriteCacheCounts(frame, CacheCounts{CachedTokens: proto.Uint32(1), CacheCreationTokens: proto.Uint32(2)})
	require.NoError(t, err)
	requireProtoEqual(t, &vllmpb.GenerateResponse{PromptInfo: &vllmpb.PromptInfo{
		NumPromptTokens: 5, TokenIds: []uint32{7}, NumCachedTokens: proto.Uint32(1), NumCacheCreationTokens: proto.Uint32(2),
	}}, decodeResponseFrame(t, rewritten))
}

// Benchmarks.

func benchRequest(b *testing.B, tokens int) []byte {
	b.Helper()
	ids := make([]uint32, tokens)
	for i := range ids {
		ids[i] = uint32(i % 32000) //#nosec G115 -- bounded
	}
	req := cleanSample(b)
	req.Prompt = &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: ids}}
	return mustMarshal(b, req)
}

func BenchmarkScanGenerateRequest(b *testing.B) {
	payload := benchRequest(b, 8192)
	b.ReportAllocs()
	b.SetBytes(int64(len(payload)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ScanGenerateRequest(payload); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkFrameSegments(b *testing.B) {
	payload := benchRequest(b, 8192)
	req, err := ScanGenerateRequest(payload)
	if err != nil {
		b.Fatal(err)
	}
	nixlDecodeKV := map[string]any{
		"do_remote_decode":  false,
		"do_remote_prefill": true,
		"remote_engine_id":  "eng-1",
		"remote_block_ids":  []int{10, 11, 12},
		"remote_host":       "10.0.0.8",
		"remote_port":       json.Number("5557"),
	}
	prepared := &PreparedPrompt{TokenIDsPacked: []byte{1, 2}, MediaBodies: [][]byte{mustMarshal(b, promptMediaItems()[0])}}
	cases := []struct {
		name string
		opts LegOptions
	}{
		{"encode/EC", LegOptions{CapSingleToken: true, ECTransferParams: map[string]any{"ec": map[string]any{"keys": []string{"a", "b"}}}}},
		{"prefill/PreparedPrompt/NIXL", LegOptions{CapSingleToken: true, PreparedPrompt: prepared, KVTransferParams: nixlPrefillKV()}},
		{"decode/NIXL", LegOptions{KVTransferParams: nixlDecodeKV}},
		{"passthrough/RequestID", LegOptions{RequestID: "sidecar-uuid"}},
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := req.FrameSegments(tc.opts); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkEncoderSubFrame(b *testing.B) {
	req, err := ScanGenerateRequest(benchRequest(b, 1024))
	if err != nil {
		b.Fatal(err)
	}
	items, err := req.MediaItems()
	if err != nil {
		b.Fatal(err)
	}
	opts := EncoderSubFrameOptions{
		RequestID:        "r-mm-0",
		TokenIDs:         []uint32{1, 2, 3, 4},
		Item:             items[2],
		ECTransferParams: map[string]any{"consumer": "zmq://x"},
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := req.EncoderSubFrame(opts); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkScanGenerateResponse(b *testing.B) {
	payload := mustMarshal(b, &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{Text: "tok", NumTokens: 1, TokenIds: []uint32{42}, Logprobs: []float32{-0.5}},
	})
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := ScanGenerateResponse(payload); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkRewriteCacheCounts(b *testing.B) {
	inter, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{Text: "tok", NumTokens: 1, TokenIds: []uint32{42}},
	})
	if err != nil {
		b.Fatal(err)
	}
	terminal, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{Text: "!", NumTokens: 1, FinishInfo: &vllmpb.FinishInfo{
			NumOutputTokens: 32, FinishReason: vllmpb.FinishInfo_STOP, NumCachedTokens: proto.Uint32(4),
		}},
	})
	if err != nil {
		b.Fatal(err)
	}
	counts := CacheCounts{CachedTokens: proto.Uint32(64)}
	b.Run("intermediate", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := RewriteCacheCounts(inter, counts); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("terminal", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			if _, err := RewriteCacheCounts(terminal, counts); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkRewritePriority(b *testing.B) {
	frame, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model: "m", Prompt: &vllmpb.GenerateRequest_Text{Text: "hello world"}, Priority: 3,
	})
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if _, err := RewritePriority(frame, -2); err != nil {
			b.Fatal(err)
		}
	}
}

func TestSliceEncoderSpanAndEncoderTokenIDs(t *testing.T) {
	got, err := SliceEncoderSpan([]int{1, 10, 20, 30}, 1, 1, 2, true)
	if err != nil || !slices.Equal(got, []int{1, 10, 20}) {
		t.Fatalf("SliceEncoderSpan valid = %v, %v", got, err)
	}
	emptyAllowed, err := SliceEncoderSpan([]int{1, 10}, 1, 2, 0, true)
	if err != nil || !slices.Equal(emptyAllowed, []int{1}) {
		t.Fatalf("SliceEncoderSpan allowEmpty = %v, %v", emptyAllowed, err)
	}
	if _, err := SliceEncoderSpan([]uint32{1, 10}, 1, 1, 0, false); err == nil {
		t.Fatal("expected error for zero-length span when allowEmpty=false")
	}
	if _, err := SliceEncoderSpan([]uint32{1, 10}, 1, 1, math.MaxUint64, true); err == nil {
		t.Fatal("expected overflow-safe bounds error")
	}

	item := MediaItem{HasFeatures: true, Offset: 1, Length: 2}
	u32, err := item.EncoderTokenIDs([]uint32{9, 100, 101, 102})
	if err != nil || !slices.Equal(u32, []uint32{9, 100, 101}) {
		t.Fatalf("EncoderTokenIDs = %v, %v", u32, err)
	}
	if _, err := item.EncoderTokenIDs(nil); err == nil {
		t.Fatal("expected error on empty prompt")
	}
}

func TestRequestsPerTokenExtras(t *testing.T) {
	topN := &vllmpb.CandidateTokens{Select: &vllmpb.CandidateTokens_TopN{TopN: 5}}
	tests := []struct {
		name string
		resp *vllmpb.ResponseOptions
		want bool
	}{
		{name: "no response options", want: false},
		{name: "text and token ids only", resp: &vllmpb.ResponseOptions{OutputText: proto.Bool(true), OutputTokenIds: true, SkipSpecialTokens: proto.Bool(false)}, want: false},
		{name: "prompt token ids", resp: &vllmpb.ResponseOptions{PromptTokenIds: true}, want: true},
		{name: "prompt_media", resp: &vllmpb.ResponseOptions{PromptMedia: true}, want: true},
		{name: "prompt logprobs", resp: &vllmpb.ResponseOptions{PromptLogprobs: true}, want: true},
		{name: "prompt candidates", resp: &vllmpb.ResponseOptions{PromptCandidates: topN}, want: true},
		{name: "output logprobs", resp: &vllmpb.ResponseOptions{OutputLogprobs: true}, want: true},
		{name: "output candidates", resp: &vllmpb.ResponseOptions{OutputCandidates: topN}, want: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req, err := ScanGenerateRequest(mustMarshal(t, &vllmpb.GenerateRequest{
				Prompt:   &vllmpb.GenerateRequest_Text{Text: "hello"},
				Response: tc.resp,
			}))
			require.NoError(t, err)
			require.Equal(t, tc.want, req.RequestsPerTokenExtras())
		})
	}
}

func TestPreparedPromptMediaItems(t *testing.T) {
	body := mustMarshal(t, &vllmpb.MediaItem{
		Modality: vllmpb.Modality_MODALITY_IMAGE,
		Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
			Identifier: "uuid:a", MmHash: proto.String("hash-a"), Offset: 1, Length: 2, Kwargs: []byte{0x80},
		}},
	})
	tests := []struct {
		name     string
		prepared *PreparedPrompt
		want     [][2]string // identifier, mm_hash
	}{
		{name: "nil"},
		{name: "no_media", prepared: &PreparedPrompt{TokenIDsPacked: []byte{1}}},
		{name: "features", prepared: &PreparedPrompt{MediaBodies: [][]byte{body}}, want: [][2]string{{"uuid:a", "hash-a"}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			items, err := tc.prepared.MediaItems()
			require.NoError(t, err)
			var got [][2]string
			for _, item := range items {
				got = append(got, [2]string{string(item.Identifier), string(item.MMHash)})
			}
			require.Equal(t, tc.want, got)
		})
	}
}

func TestPreparedPromptLastTokenNeedsMedia(t *testing.T) {
	item := func(offset, length uint64, isEmbed []bool) []byte {
		return mustMarshal(t, &vllmpb.MediaItem{Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
			Offset: offset, Length: length, IsEmbed: isEmbed, Kwargs: []byte{0x80},
		}}})
	}
	ids := protowire.AppendVarint(protowire.AppendVarint(protowire.AppendVarint(nil, 1), 900), 900)
	tests := []struct {
		name     string
		prepared *PreparedPrompt
		want     bool
	}{
		{name: "media_before_last", prepared: &PreparedPrompt{TokenIDsPacked: ids, MediaBodies: [][]byte{item(1, 1, nil)}}},
		{name: "last_in_media", prepared: &PreparedPrompt{TokenIDsPacked: ids, MediaBodies: [][]byte{item(1, 2, nil)}}, want: true},
		{name: "last_embed", prepared: &PreparedPrompt{TokenIDsPacked: ids, MediaBodies: [][]byte{item(1, 2, []bool{false, true})}}, want: true},
		{name: "last_not_embed", prepared: &PreparedPrompt{TokenIDsPacked: ids, MediaBodies: [][]byte{item(1, 2, []bool{true, false})}}},
		{name: "short_mask", prepared: &PreparedPrompt{TokenIDsPacked: ids, MediaBodies: [][]byte{item(1, 2, []bool{false})}}, want: true},
		{name: "no_token_ids", prepared: &PreparedPrompt{MediaBodies: [][]byte{item(0, 1, nil)}}, want: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, tc.prepared.LastTokenNeedsMedia())
		})
	}
}

func TestPreparedPromptCoveredByECDescriptors(t *testing.T) {
	item := func(identifier string) []byte {
		return mustMarshal(t, &vllmpb.MediaItem{Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
			Identifier: identifier, MmHash: proto.String("hash-" + identifier),
		}}})
	}
	desc := map[string]any{"peer_host": "h"}
	tests := []struct {
		name   string
		bodies [][]byte
		params map[string]any
		want   bool
	}{
		{name: "all_items", bodies: [][]byte{item("a"), item("b")}, params: map[string]any{"a": desc, "b": desc}, want: true},
		{name: "missing_last_item", bodies: [][]byte{item("a"), item("b")}, params: map[string]any{"a": desc}},
		{name: "keyed_by_mm_hash", bodies: [][]byte{item("a")}, params: map[string]any{"hash-a": desc}},
		{name: "empty_identifier", bodies: [][]byte{item("")}, params: map[string]any{"": desc}},
		{name: "malformed_media", bodies: [][]byte{{0x12, 0x05, 'a'}}, params: map[string]any{"a": desc}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			prepared := &PreparedPrompt{MediaBodies: tc.bodies}
			require.Equal(t, tc.want, prepared.CoveredByECDescriptors(tc.params))
		})
	}
}

func TestPreparedPromptMediaItemsMalformed(t *testing.T) {
	prepared := &PreparedPrompt{MediaBodies: [][]byte{{0x12, 0x05, 'a'}}}
	_, err := prepared.MediaItems()
	require.ErrorIs(t, err, ErrMalformed)
}
