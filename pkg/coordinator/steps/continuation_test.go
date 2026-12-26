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
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

func TestHoldsPrefillKV(t *testing.T) {
	withBlocks := map[string]any{reqcommon.FieldRemoteBlockIDs: []any{float64(1)}}
	noBlocks := map[string]any{reqcommon.FieldRemoteBlockIDs: []any{}}
	room := map[string]any{reqcommon.FieldBootstrapHost: "10.0.0.1", reqcommon.FieldBootstrapPort: 8998, reqcommon.FieldBootstrapRoom: int64(7)}
	peer := &pipeline.P2PPeer{Host: "10.0.0.1", Port: 5555}
	tests := []struct {
		name       string
		connector  string
		prefillRan bool
		params     map[string]any
		peer       *pipeline.P2PPeer
		want       bool
	}{
		{name: "nixl with remote blocks", connector: kv.NIXL, prefillRan: true, params: withBlocks, want: true},
		{name: "nixl without remote blocks", connector: kv.NIXL, prefillRan: true, params: noBlocks},
		{name: "nixl before prefill", connector: kv.NIXL, params: withBlocks},
		{name: "nixl after shared storage prefill", connector: kv.NIXL, prefillRan: true, params: map[string]any{}},
		{name: "sglang with bootstrap room", connector: kv.SGLang, prefillRan: true, params: room, want: true},
		{name: "sglang after nixl prefill with remote blocks", connector: kv.SGLang, prefillRan: true, params: withBlocks, want: true},
		{name: "sglang after nixl prefill without remote blocks", connector: kv.SGLang, prefillRan: true, params: noBlocks},
		{name: "sglang after shared storage prefill", connector: kv.SGLang, prefillRan: true},
		{name: "sglang before prefill", connector: kv.SGLang, params: room},
		{name: "offloading with prefill peer", connector: kv.Offloading, prefillRan: true, peer: peer, want: true},
		{name: "offloading after another prefill connector", connector: kv.Offloading, prefillRan: true},
		{name: "shared storage", connector: kv.SharedStorage, prefillRan: true, params: withBlocks},
		{name: "none", connector: kv.None, prefillRan: true, params: withBlocks},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			conn, err := buildKVConnector(map[string]any{ParamKVConnector: tc.connector})
			require.NoError(t, err)
			reqCtx := &pipeline.RequestContext{PrefillRan: tc.prefillRan, KVTransferParams: tc.params, PrefillPeer: tc.peer}
			require.Equal(t, tc.want, holdsPrefillKV(conn, reqCtx))
			if tc.want {
				require.Equal(t, map[string]string{routing.DecodeContinuationHeader: "true"}, continuationHeaders(conn, reqCtx))
			} else {
				require.Nil(t, continuationHeaders(conn, reqCtx))
			}
		})
	}
}

// decodeHeaderServer answers every call as a chat completion and records the
// continuation header and stream field of each.
type decodeHeaderCall struct {
	continuation string
	stream       any
}

func decodeHeaderServer(t *testing.T, calls *[]decodeHeaderCall, mu *sync.Mutex, forcedStream string) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var parsed map[string]any
		_ = json.Unmarshal(raw, &parsed)
		mu.Lock()
		*calls = append(*calls, decodeHeaderCall{continuation: r.Header.Get(routing.DecodeContinuationHeader), stream: parsed["stream"]})
		mu.Unlock()
		if parsed["stream"] == true && forcedStream != "" {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			fmt.Fprint(w, forcedStream)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
	}))
	t.Cleanup(server.Close)
	return server
}

func TestDecodeStep_MarksContinuation(t *testing.T) {
	tests := []struct {
		name       string
		connector  string
		prefillRan bool
		params     map[string]any
		want       string
	}{
		{name: "after nixl prefill", connector: kv.NIXL, prefillRan: true, params: map[string]any{reqcommon.FieldRemoteBlockIDs: []any{float64(1)}}, want: "true"},
		{name: "nixl prefill without blocks", connector: kv.NIXL, prefillRan: true, params: map[string]any{}},
		{name: "decode only", connector: kv.NIXL},
		{name: "after shared storage prefill", connector: kv.SharedStorage, prefillRan: true, params: map[string]any{}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var (
				mu    sync.Mutex
				calls []decodeHeaderCall
			)
			server := decodeHeaderServer(t, &calls, &mu, "")
			step, err := NewDecodeStep(gateway.New(config.GatewayConfig{Address: server.URL}), map[string]any{ParamKVConnector: tc.connector})
			require.NoError(t, err)
			reqCtx := &pipeline.RequestContext{
				RequestID:    "req-continuation",
				OriginalPath: testChatCompletionsPath,
				// A client copy of the marker is dropped, never forwarded.
				OriginalHeaders:  http.Header{http.CanonicalHeaderKey(routing.DecodeContinuationHeader): {"true"}},
				PrefillRan:       tc.prefillRan,
				KVTransferParams: tc.params,
				Body: map[string]any{
					"model":    "llama-3",
					"messages": []any{map[string]any{"role": "user", "content": "hi"}},
				},
				ResponseWriter: httptest.NewRecorder(),
			}
			require.NoError(t, step.Execute(context.Background(), reqCtx))
			mu.Lock()
			defer mu.Unlock()
			require.Len(t, calls, 1)
			require.Equal(t, tc.want, calls[0].continuation)
		})
	}
}

// TestDecodeStep_SpentHandoffFallbackIsNotContinuation verifies that the forced
// attempt carries the marker, while the pass-through that follows a failed
// forced attempt does not: it dropped the spent handoff and pulls no held KV.
func TestDecodeStep_SpentHandoffFallbackIsNotContinuation(t *testing.T) {
	var (
		mu    sync.Mutex
		calls []decodeHeaderCall
	)
	server := decodeHeaderServer(t, &calls, &mu, "data: not-json\n\n")
	step, err := newForcedDecodeStep(t, gateway.New(config.GatewayConfig{Address: server.URL}), "1GiB", "1GiB", map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)
	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-continuation-spent",
		OriginalPath: reqcommon.PathVLLMGenerate,
		PrefillRan:   true,
		KVTransferParams: map[string]any{
			reqcommon.FieldRemoteBlockIDs: []any{1, 2},
			reqcommon.FieldRemoteEngineID: "prefill-pod-a",
		},
		Body: map[string]any{
			"model": "llama-3", "stream": false,
			"token_ids":       []any{1},
			"sampling_params": map[string]any{"max_tokens": 8},
		},
		ResponseWriter: httptest.NewRecorder(),
	}
	require.NoError(t, step.Execute(context.Background(), reqCtx))
	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, []decodeHeaderCall{
		{continuation: "true", stream: true},
		{continuation: "", stream: false},
	}, calls)
}

func TestDecodeStep_VLLMGRPCMarksContinuation(t *testing.T) {
	frame := grpctest.Frame(t, &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{
			TokenIds:   []uint32{9},
			FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_STOP, NumOutputTokens: 1},
		},
	})
	var (
		mu  sync.Mutex
		got []string
	)
	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		mu.Lock()
		got = append(got, r.Header.Get(routing.DecodeContinuationHeader))
		mu.Unlock()
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(frame)
		grpctest.WriteStatusTrailer(w, codes.OK, "")
	}))
	step, err := NewDecodeStep(gateway.New(config.GatewayConfig{Address: gw.URL}), map[string]any{ParamKVConnector: kv.NIXL})
	require.NoError(t, err)
	for _, prefillRan := range []bool{true, false} {
		reqCtx := &pipeline.RequestContext{
			RequestID:        "req-continuation-grpc",
			OriginalPath:     vllmpb.Inference_Generate_FullMethodName,
			PrefillRan:       prefillRan,
			KVTransferParams: map[string]any{reqcommon.FieldRemoteBlockIDs: []any{float64(1)}},
			ResponseWriter:   httptest.NewRecorder(),
			GRPC: &pipeline.VLLMGRPCRequest{Req: scanTestVLLMRequest(t, &vllmpb.GenerateRequest{
				Prompt: &vllmpb.GenerateRequest_Text{Text: "hello"},
			})},
		}
		require.NoError(t, step.Execute(t.Context(), reqCtx))
	}
	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, []string{"true", ""}, got)
}
