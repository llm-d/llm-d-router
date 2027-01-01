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

package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// The gRPC request bodies decode with UseNumber, so the token-id and
// placeholder fields hold json.Number. An integer can be written 5, 5.0 or
// 5e0; all three name the same value and NonNegativeInt reads each.
func TestParseUint32ArrayJSONNumberForms(t *testing.T) {
	tests := []struct {
		name       string
		raw        any
		allowEmpty bool
		want       []uint32
		errOK      bool
		errPart    string
	}{
		{name: "integer literal", raw: []any{json.Number("5")}, want: []uint32{5}},
		{name: "decimal form", raw: []any{json.Number("5.0")}, want: []uint32{5}},
		{name: "exponent form", raw: []any{json.Number("1e3")}, want: []uint32{1000}},
		{name: "float64 decoded", raw: []any{float64(9)}, want: []uint32{9}},
		{name: "uint32_decoded", raw: []uint32{9}, want: []uint32{9}},
		{name: "empty_uint32_allowed", raw: []uint32{}, allowEmpty: true, want: []uint32{}},
		{name: "empty_uint32_rejected", raw: []uint32{}, errOK: true, errPart: "token_ids"},
		{name: "non-integral rejected", raw: []any{json.Number("5.5")}, errOK: true, errPart: "token_ids"},
		{name: "above uint32 rejected", raw: []any{json.Number("5000000000")}, errOK: true, errPart: "token_ids"},
		{name: "bad element names the field and index", raw: []any{json.Number("1"), json.Number("2"), "x"}, errOK: true, errPart: "index 2"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseUint32Array(tt.raw, "token_ids", tt.allowEmpty)
			if tt.errOK {
				require.Error(t, err)
				require.Contains(t, err.Error(), tt.errPart)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tt.want, got)
		})
	}
}

func TestServeVLLMGRPC_SanitizesOriginalBodyAndLogsFieldNamesOnly(t *testing.T) {
	attackerKV, err := structpb.NewStruct(map[string]any{"remote_host": "198.51.100.42"})
	require.NoError(t, err)

	cleanProto := &vllmpb.GenerateRequest{
		RequestId: "req-clean-1",
		Model:     "qwen3-4b",
		Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{101, 412, 889}}},
		Kv:        &vllmpb.KVCacheParameters{CacheSalt: "tenant-a"},
	}
	hintOnlyProto := proto.Clone(cleanProto).(*vllmpb.GenerateRequest)
	hintOnlyProto.KvHints = &vllmpb.KVHintsEnvelope{
		ProtocolVersion: "0.1",
		MessageId:       "secret-hint-id",
		Actions: []*vllmpb.KVHintAction{{
			ActionId:   "fetch-0",
			ActionType: "kv.fetch",
			PayloadEncoding: &vllmpb.KVHintAction_PayloadJson{
				PayloadJson: `{"source_control_endpoint":"tcp://203.0.113.7:17771"}`,
			},
		}},
	}
	bothProto := proto.Clone(hintOnlyProto).(*vllmpb.GenerateRequest)
	bothProto.Kv.KvTransferParamsEncoding = &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: attackerKV}

	cases := []struct {
		name       string
		in         *vllmpb.GenerateRequest
		wantFields []string
	}{
		{
			name:       "kv_hints_only",
			in:         hintOnlyProto,
			wantFields: []string{"kv_hints"},
		},
		{
			name:       "kv_transfer_and_kv_hints",
			in:         bothProto,
			wantFields: []string{"kv.kv_transfer_params", "kv_hints"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			step := &capturingStep{}
			srv, srvErr := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, srvErr)

			frame := grpctest.Frame(t, tc.in)
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, vllmpb.Inference_Generate_FullMethodName, bytes.NewReader(frame))
			lines := handlerLogLines(t, func() {
				srv.httpServer.Handler.ServeHTTP(rec, req)
			})

			require.Equal(t, http.StatusOK, rec.Code)
			require.NotNil(t, step.captured)

			var gotOrig vllmpb.GenerateRequest
			require.NoError(t, proto.Unmarshal(step.captured.OriginalBody[grpcframe.HeaderLen:], &gotOrig))
			require.Empty(t, cmp.Diff(cleanProto, &gotOrig, protocmp.Transform()))

			vllmReq, ok := step.captured.GRPC.(*pipeline.VLLMGRPCRequest)
			require.True(t, ok)
			built, buildErr := vllmReq.Req.Frame(vllmwire.LegOptions{})
			require.NoError(t, buildErr)
			var gotBuilt vllmpb.GenerateRequest
			require.NoError(t, proto.Unmarshal(built[grpcframe.HeaderLen:], &gotBuilt))
			require.Empty(t, cmp.Diff(cleanProto, &gotBuilt, protocmp.Transform()))

			foundDropLog := false
			for _, line := range lines {
				require.NotContains(t, line, "203.0.113.7", "client kv_hints values must not reach logs")
				require.NotContains(t, line, "198.51.100.42", "client kv_transfer_params values must not reach logs")
				require.NotContains(t, line, "secret-hint-id", "client message_id must not reach logs")
				if strings.Contains(line, "dropped client-supplied transfer params from gRPC GenerateRequest") {
					foundDropLog = true
					for _, field := range tc.wantFields {
						require.Contains(t, line, field)
					}
				}
			}
			require.True(t, foundDropLog, "expected transfer-param drop log line in %v", lines)
		})
	}

	t.Run("loopback_callback_strips_kv_hints", func(t *testing.T) {
		step := &capturingStep{}
		srv := newLoopbackServer(t, loopbackConfig("127.0.0.1:8000"), step)

		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, vllmpb.Inference_GenerateStream_FullMethodName, bytes.NewReader(grpctest.Frame(t, hintOnlyProto)))
		srv.callbackServer.Handler.ServeHTTP(rec, req)

		require.Equal(t, http.StatusOK, rec.Code)
		require.NotNil(t, step.captured)
		var gotOrig vllmpb.GenerateRequest
		require.NoError(t, proto.Unmarshal(step.captured.OriginalBody[grpcframe.HeaderLen:], &gotOrig))
		require.Empty(t, cmp.Diff(cleanProto, &gotOrig, protocmp.Transform()))
	})

	t.Run("clean_frame_keeps_original_bytes_and_zero_drop_allocs", func(t *testing.T) {
		step := &capturingStep{}
		srv, srvErr := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
		require.NoError(t, srvErr)

		cleanFrame := grpctest.Frame(t, cleanProto)
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, vllmpb.Inference_Generate_FullMethodName, bytes.NewReader(cleanFrame))
		lines := handlerLogLines(t, func() {
			srv.httpServer.Handler.ServeHTTP(rec, req)
		})
		require.Equal(t, http.StatusOK, rec.Code)
		require.NotNil(t, step.captured)
		require.Equal(t, cleanFrame, step.captured.OriginalBody)
		for _, line := range lines {
			require.NotContains(t, line, "dropped client-supplied transfer params")
		}
		require.Zero(t, testing.AllocsPerRun(100, func() {
			_, _, _ = vllmwire.DropTransferParams(cleanFrame)
		}))
		res, scanErr := scanVLLMGenerate(httptest.NewRequest(http.MethodPost, vllmpb.Inference_Generate_FullMethodName, nil), cleanFrame)
		require.NoError(t, scanErr)
		require.Empty(t, res.droppedTransferFields)
		require.Same(t, &cleanFrame[0], &res.body[0], "clean frame must not be copied")
	})
}
