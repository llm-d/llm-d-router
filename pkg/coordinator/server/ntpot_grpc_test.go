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

package server_test

import (
	"errors"
	"io"
	"net/http"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

// requireNTPOTIsDurationPerToken asserts one normalized observation whose value
// is the request's own duration divided by outputTokens. Both histograms are
// observed from the same elapsed time at the ingress boundary, so their sums
// relate exactly and the assertion needs no wall-clock expectation.
func requireNTPOTIsDurationPerToken(t *testing.T, reg *prometheus.Registry, model string, outputTokens float64) {
	t.Helper()
	labels := map[string]string{"model_name": model}
	require.Equal(t, uint64(1), metricstest.HistogramCount(t, reg, "llm_d_coordinator_request_ntpot_seconds", labels))
	duration := metricstest.HistogramSum(t, reg, "llm_d_coordinator_request_duration_seconds", labels)
	require.Positive(t, duration, "the request must have taken measurable time")
	require.InEpsilon(t, duration/outputTokens, metricstest.HistogramSum(t, reg, "llm_d_coordinator_request_ntpot_seconds", labels), 1e-9)
}

// The native vLLM worker protocol carries the output-token count in a terminal
// frame's finish info, which the coordinator reads off the wire while the
// frames stream to the client.
func TestVLLMGRPC_RecordsNTPOTFromFinishInfo(t *testing.T) {
	reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)

	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
		case gateway.PhasePrefill:
			writeGatewayVLLMFrames(t, w, &vllmpb.GenerateResponse{
				PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 3},
				Outputs: &vllmpb.SequenceOutput{
					FinishInfo: &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_LENGTH, NumOutputTokens: 1},
				},
			})
		case gateway.PhaseDecode:
			writeGatewayVLLMFrames(t, w,
				&vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 3},
					Outputs:    &vllmpb.SequenceOutput{Text: "par", TokenIds: []uint32{7}},
				},
				&vllmpb.GenerateResponse{
					PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 3},
					Outputs: &vllmpb.SequenceOutput{
						Text:     "partial out",
						TokenIds: []uint32{7, 8, 9, 10},
						FinishInfo: &vllmpb.FinishInfo{
							FinishReason:    vllmpb.FinishInfo_STOP,
							NumOutputTokens: 4,
						},
					},
				},
			)
		default:
			t.Errorf("unexpected profile %q", r.Header.Get(reqcommon.EPPProfileHeaderKey))
		}
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	addr := startCoordinatorH2C(t, config.ServerConfig{}, newVLLMPDPipeline(t, gwClient, kv.SharedStorage), gwClient,
		server.WithWorkerProtocol(config.WorkerProtocolGRPC))

	stream, err := dialVLLMClient(t, addr).GenerateStream(testCtx(t), &vllmpb.GenerateRequest{
		Model:  "llama",
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
	})
	require.NoError(t, err)

	var frames int
	for {
		_, recvErr := stream.Recv()
		if errors.Is(recvErr, io.EOF) {
			break
		}
		require.NoError(t, recvErr)
		frames++
	}
	require.Equal(t, 2, frames)

	requireNTPOTIsDurationPerToken(t, reg, "llama", 4)
}

// SGLang reports the output-token count in each frame's meta info, and the
// coordinator forwards the worker's bytes untouched, so the count is read from
// the stream as it passes.
func TestSGLangGRPC_RecordsNTPOTFromMetaInfo(t *testing.T) {
	reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)

	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.WriteHeader(http.StatusOK)
		for _, frame := range []*sglangapiv1.GenerateResponse{
			{
				Text: "par",
				MetaInfo: &sglangapiv1.GenerateMetaInfo{
					PromptTokens:     3,
					CompletionTokens: 1,
				},
			},
			{
				Text: "partial out",
				MetaInfo: &sglangapiv1.GenerateMetaInfo{
					PromptTokens:     3,
					CompletionTokens: 4,
					FinishReason: &sglangapiv1.FinishReason{
						Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}},
					},
				},
			},
		} {
			frameBytes, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: frame},
			})
			if err != nil {
				t.Errorf("marshal decode frame: %v", err)
				return
			}
			_, _ = w.Write(frameBytes)
			_ = http.NewResponseController(w).Flush()
		}
		w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	decode, err := steps.NewDecodeStep(gwClient, map[string]any{steps.ParamKVConnector: kv.SGLang})
	require.NoError(t, err)
	addr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New([]pipeline.Step{decode}), gwClient)

	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	defer conn.Close()

	stream, err := sglangapiv1.NewSglangServiceClient(conn).Generate(testCtx(t), &sglangapiv1.GenerateRequest{
		Text:   &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_One{One: "Hello"}},
		Stream: proto.Bool(true),
	})
	require.NoError(t, err)

	var frames int
	for {
		_, recvErr := stream.Recv()
		if errors.Is(recvErr, io.EOF) {
			break
		}
		require.NoError(t, recvErr)
		frames++
	}
	require.Equal(t, 2, frames)

	requireNTPOTIsDurationPerToken(t, reg, coordmetrics.ModelUnknown, 4)
}
