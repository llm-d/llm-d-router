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
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

// callbackImage is one image as the vllm-rs frontend sends it on the
// generation callback: MediaItem.expanded with the raw bytes, the placeholder
// range in the expanded token_ids and the content hash, without uuid or
// mime_type.
func callbackImage(raw string, offset, length uint64, hash string) *vllmpb.MediaItem {
	return &vllmpb.MediaItem{Modality: vllmpb.Modality_MODALITY_IMAGE, Source: &vllmpb.MediaItem_Expanded{Expanded: &vllmpb.ExpandedMedia{
		Source: &vllmpb.ExpandedMedia_RawBytes{RawBytes: []byte(raw)}, Offset: offset, Length: length, MmHash: proto.String(hash),
	}}}
}

// preparedImage is the metadata-only item an encoder returns in
// PromptInfo.media, keyed by the image's mm_hash.
func preparedImage(offset, length uint64, hash string) *vllmpb.MediaItem {
	return &vllmpb.MediaItem{Modality: vllmpb.Modality_MODALITY_IMAGE, Source: &vllmpb.MediaItem_Features{Features: &vllmpb.PreprocessedMediaFeatures{
		Identifier: hash, MmHash: proto.String(hash), Offset: offset, Length: length, Kwargs: []byte{0x80},
	}}}
}

// An image request forwarded with forward_media comes back on the vLLM
// generation callback with its images expanded. Encode receives them unchanged.
// Prefill receives the encoder's metadata-only item for every image the EC
// connector covers and the expanded image for the others. Decode, after
// kv-nixl prefill, receives metadata-only items and no image bytes.
func TestLoopbackImageCallbackThroughEncodePrefillDecode(t *testing.T) {
	const hashA, hashB = "content:aaaa", "content:bbbb"
	tokenIDs := []uint32{1, 32000, 32000, 32000, 2}
	callback := &vllmpb.GenerateRequest{
		RequestId: "frontend-req",
		Model:     "m",
		Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: tokenIDs}},
		Media:     []*vllmpb.MediaItem{callbackImage("png-bytes-a", 1, 2, hashA), callbackImage("jpeg-bytes-b", 3, 1, hashB)},
		Stopping:  &vllmpb.StoppingCriteria{MaxNewTokens: 16},
	}
	prepared := []*vllmpb.MediaItem{preparedImage(1, 2, hashA), preparedImage(3, 1, hashB)}
	mixed := []*vllmpb.MediaItem{prepared[0], callback.GetMedia()[1]}
	desc := map[string]any{"remote_host": "10.9.0.1", "remote_port": 5555}
	ecDescriptors, err := structpb.NewStruct(map[string]any{hashA: desc, hashB: desc})
	require.NoError(t, err)
	// vLLM ECCPUConnector marks an encoding it cannot serve unavailable.
	ecPartial, err := structpb.NewStruct(map[string]any{hashA: desc, hashB: map[string]any{
		"modality": "image", "item_indices": []any{1}, "metadata": map[string]any{}, "unavailable": true,
	}})
	require.NoError(t, err)
	ecPartialSent, err := structpb.NewStruct(map[string]any{hashA: desc})
	require.NoError(t, err)
	kvBlocks, err := structpb.NewStruct(map[string]any{"remote_block_ids": []any{[]any{1}}})
	require.NoError(t, err)
	frame := grpctest.Frame(t, callback)

	for _, tc := range []struct {
		name             string
		ecConnector      string
		encoderEC        *structpb.Struct
		wantPrefillEC    *structpb.Struct
		wantPrefillMedia []*vllmpb.MediaItem
	}{
		{"ec_nixl", ec.NIXL, ecDescriptors, ecDescriptors, prepared},
		{"ec_nixl_partial", ec.NIXL, ecPartial, ecPartialSent, mixed},
		{"ec_shared_storage", ec.SharedStorage, ecDescriptors, nil, prepared},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			worker := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{Respond: func(call grpctest.VLLMCall) ([]*vllmpb.GenerateResponse, error) {
				resp := grpctest.DefaultVLLMResponse()
				switch call.Header.Get(reqcommon.EPPProfileHeaderKey) {
				case gateway.PhaseEncode:
					resp.PromptInfo = &vllmpb.PromptInfo{NumPromptTokens: 5, TokenIds: tokenIDs, Media: prepared}
					resp.Outputs.FinishInfo.EcTransferParams = tc.encoderEC
				case gateway.PhasePrefill:
					resp.Outputs.FinishInfo.KvTransferParams = kvBlocks
				}
				return []*vllmpb.GenerateResponse{resp}, nil
			}})
			gw := gateway.New(config.GatewayConfig{Address: worker.URL()})
			legParams := map[string]any{steps.ParamECConnector: tc.ecConnector, steps.ParamKVConnector: kv.NIXL}
			encode, err := steps.NewEncodeStep(gw, map[string]any{steps.ParamECConnector: tc.ecConnector})
			require.NoError(t, err)
			prefill, err := steps.NewPrefillStep(gw, legParams)
			require.NoError(t, err)
			decode, err := steps.NewDecodeStep(gw, legParams)
			require.NoError(t, err)

			// The fake frontend answers the forwarded request by sending the
			// callback, as vllm-rs does.
			var (
				srv         *Server
				mu          sync.Mutex
				callbackRec *httptest.ResponseRecorder
			)
			frontend := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				rec := httptest.NewRecorder()
				req := httptest.NewRequestWithContext(r.Context(), http.MethodPost, vllmpb.Inference_GenerateStream_FullMethodName, bytes.NewReader(frame))
				srv.callbackServer.Handler.ServeHTTP(rec, req)
				mu.Lock()
				callbackRec = rec
				mu.Unlock()
			}))
			t.Cleanup(frontend.Close)
			cfg := loopbackConfig(frontend.Listener.Addr().String())
			cfg.Loopback.ForwardMedia = imageOnly
			srv, err = New(cfg, pipeline.New([]pipeline.Step{buildReplaceMediaURLs(t, nil), encode, prefill, decode}), gw,
				WithWorkerProtocol(config.WorkerProtocolGRPC))
			require.NoError(t, err)
			t.Cleanup(func() {
				_ = srv.httpServer.Close()
				_ = srv.callbackServer.Close()
			})

			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(chatImageDataURIBody)))
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())

			mu.Lock()
			require.NotNil(t, callbackRec, "frontend must send the callback")
			frames := grpctest.ReadFrames(t, callbackRec.Body)
			mu.Unlock()
			require.NotEmpty(t, frames, "decode must answer the callback")
			var out vllmpb.GenerateResponse
			grpctest.Unmarshal(t, frames[len(frames)-1], &out)
			require.Equal(t, vllmpb.FinishInfo_STOP, out.GetOutputs().GetFinishInfo().GetFinishReason())

			legs := map[string][]*vllmpb.GenerateRequest{}
			for _, call := range worker.Calls() {
				phase := call.Header.Get(reqcommon.EPPProfileHeaderKey)
				legs[phase] = append(legs[phase], call.Request)
			}
			require.Len(t, legs[gateway.PhaseEncode], 1)
			require.Len(t, legs[gateway.PhasePrefill], 1)
			require.Len(t, legs[gateway.PhaseDecode], 1)

			enc := legs[gateway.PhaseEncode][0]
			require.Empty(t, cmp.Diff(callback.GetMedia(), enc.GetMedia(), protocmp.Transform()), "encode gets the expanded images unchanged")
			require.Equal(t, tokenIDs, enc.GetTokenIds().GetIds())
			require.True(t, enc.GetResponse().GetPromptMedia())
			require.True(t, enc.GetResponse().GetPromptTokenIds())

			pre, dec := legs[gateway.PhasePrefill][0], legs[gateway.PhaseDecode][0]
			require.Equal(t, tokenIDs, pre.GetTokenIds().GetIds())
			require.Empty(t, cmp.Diff(tc.wantPrefillMedia, pre.GetMedia(), protocmp.Transform()))
			require.Equal(t, tokenIDs, dec.GetTokenIds().GetIds())
			require.Empty(t, cmp.Diff(prepared, dec.GetMedia(), protocmp.Transform()), "metadata only, no image bytes")
			require.Empty(t, cmp.Diff(tc.wantPrefillEC, legs[gateway.PhasePrefill][0].GetKv().GetEcTransferParams(), protocmp.Transform()))

			// replace-media-urls ran once, for the prefetch before the forward,
			// and was skipped on the callback.
			for _, step := range []string{steps.ReplaceMediaURLsStepName, steps.EncodeStepName, steps.PrefillStepName, steps.DecodeStepName} {
				require.Equal(t, uint64(1), metricstest.HistogramCount(t, reg, stepDurationMetric, map[string]string{"step": step}), step)
			}
		})
	}
}
