/*
Copyright 2025 The Kubernetes Authors.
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

// Package epp contains integration tests for the Endpoint Picker extension.
package epp

import (
	"slices"
	"strings"
	"testing"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"
	crmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/protoscan"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	pb "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc/api/gen"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
)

const (
	testConfigWithVllmGRPCParser = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: queue-scorer
  - type: kv-cache-utilization-scorer
  - type: prefix-cache-scorer
  - type: lora-affinity-scorer
  - type: vllmgrpc-parser
  - type: mock-metrics-source
  - type: core-metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-scorer
      - pluginRef: kv-cache-utilization-scorer
      - pluginRef: prefix-cache-scorer
      - pluginRef: lora-affinity-scorer
requestHandler:
  parsers:
  - pluginRef: vllmgrpc-parser
dataLayer:
  injectDefaults: false
  sources:
  - pluginRef: mock-metrics-source
`
)

func TestFullDuplexStreamed_GRPC_KubeInferenceObjectiveRequest(t *testing.T) {
	tests := []struct {
		name          string
		requests      []*extProcPb.ProcessingRequest
		pods          []eppharness.PodState
		wantResponses []*extProcPb.ProcessingResponse
		wantMetrics   map[string]string
		// requiresCRDs indicates that this test case relies on specific Gateway API CRD features (like
		// InferenceModelRewrite) which are not available in Standalone runMode without CRD.
		requiresCRDs bool
		// ignoreErrorMessage compares the immediate response body without its error message.
		ignoreErrorMessage bool
	}{
		// --- Standard Routing Logic ---
		{
			name:     "select lower queue and kv cache",
			requests: fwkepp.ReqGRPCLLM(eppharness.Logger(), "test1", inferenceObjectiveWithPriority4, fwkepp.GenerateGRPCMethodName),
			pods: []eppharness.PodState{
				eppharness.P(0, 3, 0.2),
				eppharness.P(1, 0, 0.1), // Winner (Low Queue, Low KV)
				eppharness.P(2, 10, 0.2),
			},
			wantResponses: ExpectGRPCRouteTo("192.168.1.2:8000", "test1", fwkepp.GenerateGRPCMethodName),
			wantMetrics: map[string]string{
				"llm_d_epp_request_total":   eppharness.CleanMetric(eppharness.MetricReqTotal("", "", 4)),
				"llm_d_epp_ready_endpoints": eppharness.CleanMetric(eppharness.MetricReadyPods(3)),
			},
		},
		{
			name:     "select lower queue and kv cache for embedRequest",
			requests: fwkepp.ReqGRPCLLM(eppharness.Logger(), "test1", inferenceObjectiveWithPriority4, fwkepp.EmbedGRPCMethodName),
			pods: []eppharness.PodState{
				eppharness.P(0, 3, 0.2),
				eppharness.P(1, 0, 0.1), // Winner (Low Queue, Low KV)
				eppharness.P(2, 10, 0.2),
			},
			wantResponses: ExpectGRPCRouteTo("192.168.1.2:8000", "test1", fwkepp.EmbedGRPCMethodName),
			wantMetrics: map[string]string{
				"llm_d_epp_request_total":   eppharness.CleanMetric(eppharness.MetricReqTotal("", "", 4)),
				"llm_d_epp_ready_endpoints": eppharness.CleanMetric(eppharness.MetricReadyPods(3)),
			},
		},
		{
			name:     "select lower queue with streaming request",
			requests: fwkepp.ReqGRPCLLMWithStream(eppharness.Logger(), "test-stream", inferenceObjectiveWithPriority4, fwkepp.GenerateGRPCMethodName),
			pods: []eppharness.PodState{
				eppharness.P(0, 3, 0.2),
				eppharness.P(1, 0, 0.1), // Winner
				eppharness.P(2, 10, 0.2),
			},
			wantResponses: ExpectGRPCRouteToWithStream("192.168.1.2:8000", "test-stream", fwkepp.GenerateGRPCMethodName),
			wantMetrics: map[string]string{
				"llm_d_epp_request_total":   eppharness.CleanMetric(eppharness.MetricReqTotal("", "", 4)),
				"llm_d_epp_ready_endpoints": eppharness.CleanMetric(eppharness.MetricReadyPods(3)),
			},
		},
		{
			name:     "do not shed requests by default",
			requests: fwkepp.ReqGRPCLLM(eppharness.Logger(), "test2", "", fwkepp.GenerateGRPCMethodName),
			pods: []eppharness.PodState{
				eppharness.P(0, 6, 0.2, "foo", "bar"), // Winner (Lowest saturated)
				eppharness.P(1, 0, 0.85, "foo"),
				eppharness.P(2, 10, 0.9, "foo"),
			},
			wantResponses: ExpectGRPCRouteTo("192.168.1.1:8000", "test2", fwkepp.GenerateGRPCMethodName),
			wantMetrics: map[string]string{
				"llm_d_epp_request_total": eppharness.CleanMetric(eppharness.MetricReqTotal("", "", 0)),
			},
		},

		// --- Error Handling & Edge Cases ----
		// Two upstream cases ("invalid gRPC payload", "unsupported gRPC method")
		// were dropped here because local pkg/epp diverges from upstream:
		//   - The "invalid payload" error message was shortened to
		//     "invalid or unsupported gRPC payload"
		//     (vllmgrpc.go:88).
		//   - Unsupported gRPC paths now signal Skip in ParseRequest and fall
		//     back to random endpoint routing per #882 (vllmgrpc.go:117-119),
		//     instead of returning BadRequest.
		// Tracked as a follow-up; either the assertions get updated to match
		// the new behavior, or the cases get rewritten as skip/fallback tests.
		{
			name: "split body across chunks",
			requests: func() []*extProcPb.ProcessingRequest {
				req := &pb.GenerateRequest{
					Input: &pb.GenerateRequest_Text{
						Text: "test3",
					},
				}
				gRPCPayload, _ := fwkepp.CreateGrpcPayload(req)
				return fwkepp.ReqRaw(
					map[string]string{
						"hi":                         "mom",
						reqcommon.RequestIDHeaderKey: "test-request-id",
						":path":                      fwkepp.GenerateGRPCMethodName,
					},
					string(gRPCPayload[0:len(gRPCPayload)/2]),
					string(gRPCPayload[len(gRPCPayload)/2:]),
				)
			}(),
			pods: []eppharness.PodState{
				eppharness.P(0, 4, 0.2, "foo", "bar"),
				eppharness.P(1, 4, 0.85, "foo"),
			},
			wantResponses: ExpectGRPCRouteTo("192.168.1.1:8000", "test3", fwkepp.GenerateGRPCMethodName),
			wantMetrics: map[string]string{
				"llm_d_epp_request_total": eppharness.CleanMetric(eppharness.MetricReqTotal("", "", 0)),
			},
		},
		{
			name:               "no backend pods available",
			requests:           fwkepp.ReqHeaderOnly(map[string]string{"content-type": "application/json"}),
			pods:               nil,
			wantResponses:      ExpectRejectNoEndpoints(),
			ignoreErrorMessage: true,
		},

		// // --- Subsetting & Metadata ---
		{
			name: "subsetting: select best from subset",
			// Only pods in the subset list are eligible.
			requests: fwkepp.GenerateStreamedGRPCRequestSet(eppharness.Logger(), "test2", "",
				[]string{"192.168.1.1:8000", "192.168.1.2:8000", "192.168.1.3:8000"}, fwkepp.GenerateGRPCMethodName),
			pods: []eppharness.PodState{
				eppharness.P(0, 0, 0.2, "foo"),
				eppharness.P(1, 0, 0.1, "foo", modelSQLLoraTarget), // Winner (Low Queue + Matches Subset)
				eppharness.P(2, 10, 0.2, "foo"),
			},
			wantResponses: ExpectGRPCRouteTo("192.168.1.2:8000", "test2", fwkepp.GenerateGRPCMethodName),
		},
		{
			name:     "subsetting: partial match",
			requests: fwkepp.GenerateStreamedGRPCRequestSet(eppharness.Logger(), "test2", "", []string{"192.168.1.3:8000"}, fwkepp.GenerateGRPCMethodName),
			pods: []eppharness.PodState{
				eppharness.P(0, 0, 0.2, "foo"),
				eppharness.P(1, 0, 0.1, "foo", modelSQLLoraTarget),
				eppharness.P(2, 10, 0.2, "foo"), // Winner (Matches Subset, despite load)
			},
			wantResponses: ExpectGRPCRouteTo("192.168.1.3:8000", "test2", fwkepp.GenerateGRPCMethodName),
		},
		{
			name:     "subsetting: no pods match",
			requests: fwkepp.GenerateStreamedGRPCRequestSet(eppharness.Logger(), "test2", "", []string{"192.168.1.99:8000"}, fwkepp.GenerateGRPCMethodName),
			pods: []eppharness.PodState{
				eppharness.P(0, 0, 0.2, "foo"),
				eppharness.P(1, 0, 0.1, "foo", modelSQLLoraTarget),
			},
			wantResponses:      ExpectRejectNoEndpoints(),
			ignoreErrorMessage: true,
		},

		// --- Response Processing (Non-streaming) ---
		{
			name: "response buffering: multi-chunk",
			requests: func() []*extProcPb.ProcessingRequest {
				resp := &pb.GenerateResponse{
					Response: &pb.GenerateResponse_Chunk{
						Chunk: &pb.GenerateStreamChunk{
							TokenIds: []uint32{1, 2, 3, 4, 5, 6, 7},
						},
					},
				}
				gRPCPayload, _ := fwkepp.CreateGrpcPayload(resp)
				return ReqRequestHeadersAndResponseGRPC(
					map[string]string{":path": fwkepp.GenerateGRPCMethodName},
					map[string]string{"content-type": "application/grpc"},
					gRPCPayload[:len(gRPCPayload)/2],
					gRPCPayload[len(gRPCPayload)/2:],
				)
			}(),
			pods: []eppharness.PodState{eppharness.P(0, 4, 0.2)},
			wantResponses: func() []*extProcPb.ProcessingResponse {
				resp := &pb.GenerateResponse{
					Response: &pb.GenerateResponse_Chunk{
						Chunk: &pb.GenerateStreamChunk{
							TokenIds: []uint32{1, 2, 3, 4, 5, 6, 7},
						},
					},
				}
				gRPCPayload, _ := fwkepp.CreateGrpcPayload(resp)
				return ExpectBufferResp(string(gRPCPayload), "application/grpc")
			}(),
		},
		{
			name: "response buffering: invalid gRPC",
			requests: ReqRequestHeadersAndResponseGRPC(
				map[string]string{":path": fwkepp.GenerateGRPCMethodName},
				map[string]string{"content-type": "application/grpc"},
				[]byte("no healthy upstream"),
			),
			pods:          []eppharness.PodState{eppharness.P(0, 4, 0.2)},
			wantResponses: ExpectBufferResp("no healthy upstream", "application/grpc"),
		},
		{
			name: "response with token usage",
			requests: func() []*extProcPb.ProcessingRequest {
				resp := &pb.GenerateResponse{
					Response: &pb.GenerateResponse_Complete{
						Complete: &pb.GenerateComplete{
							PromptTokens:     7,
							CompletionTokens: 10,
						},
					},
				}
				gRPCPayload, _ := fwkepp.CreateGrpcPayload(resp)
				return ReqRequestHeadersAndResponseGRPC(
					map[string]string{":path": fwkepp.GenerateGRPCMethodName},
					map[string]string{"content-type": "application/grpc"},
					gRPCPayload[:len(gRPCPayload)/2],
					gRPCPayload[len(gRPCPayload)/2:],
				)
			}(),
			pods: []eppharness.PodState{eppharness.P(0, 4, 0.2)},
			wantResponses: func() []*extProcPb.ProcessingResponse {
				resp := &pb.GenerateResponse{
					Response: &pb.GenerateResponse_Complete{
						Complete: &pb.GenerateComplete{
							PromptTokens:     7,
							CompletionTokens: 10,
						},
					},
				}
				gRPCPayload, _ := fwkepp.CreateGrpcPayload(resp)
				return ExpectBufferResp(string(gRPCPayload), "application/grpc")
			}(),
			// Labels are empty because we skipped the Request phase.
			wantMetrics: map[string]string{},
		},
		{
			name: "response streaming with token usage",
			requests: func() []*extProcPb.ProcessingRequest {
				reqs := fwkepp.ReqGRPCLLMWithStream(eppharness.Logger(), "test-stream", inferenceObjectiveWithPriority4, fwkepp.GenerateGRPCMethodName)

				resp1 := &pb.GenerateResponse{
					Response: &pb.GenerateResponse_Chunk{
						Chunk: &pb.GenerateStreamChunk{
							TokenIds: []uint32{1, 2, 3},
						},
					},
				}
				resp2 := &pb.GenerateResponse{
					Response: &pb.GenerateResponse_Complete{
						Complete: &pb.GenerateComplete{
							PromptTokens:     7,
							CompletionTokens: 10,
						},
					},
				}

				gRPCPayload1, _ := fwkepp.CreateGrpcPayload(resp1)
				gRPCPayload2, _ := fwkepp.CreateGrpcPayload(resp2)

				respHeaders := &extProcPb.ProcessingRequest{
					Request: &extProcPb.ProcessingRequest_ResponseHeaders{
						ResponseHeaders: &extProcPb.HttpHeaders{
							Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
								{Key: "content-type", Value: "application/grpc"},
							}},
						},
					},
				}
				respBody1 := &extProcPb.ProcessingRequest{
					Request: &extProcPb.ProcessingRequest_ResponseBody{
						ResponseBody: &extProcPb.HttpBody{
							Body: gRPCPayload1,
						},
					},
				}
				respBody2 := &extProcPb.ProcessingRequest{
					Request: &extProcPb.ProcessingRequest_ResponseBody{
						ResponseBody: &extProcPb.HttpBody{
							Body: gRPCPayload2,
						},
					},
				}
				respTrailers := &extProcPb.ProcessingRequest{
					Request: &extProcPb.ProcessingRequest_ResponseTrailers{
						ResponseTrailers: &extProcPb.HttpTrailers{},
					},
				}

				return append(reqs, respHeaders, respBody1, respBody2, respTrailers)
			}(),
			pods: []eppharness.PodState{eppharness.P(0, 4, 0.2)},
			wantResponses: func() []*extProcPb.ProcessingResponse {
				reqs := ExpectGRPCRouteToWithStream("192.168.1.1:8000", "test-stream", fwkepp.GenerateGRPCMethodName)

				resp1 := &pb.GenerateResponse{
					Response: &pb.GenerateResponse_Chunk{
						Chunk: &pb.GenerateStreamChunk{
							TokenIds: []uint32{1, 2, 3},
						},
					},
				}
				resp2 := &pb.GenerateResponse{
					Response: &pb.GenerateResponse_Complete{
						Complete: &pb.GenerateComplete{
							PromptTokens:     7,
							CompletionTokens: 10,
						},
					},
				}
				gRPCPayload1, _ := fwkepp.CreateGrpcPayload(resp1)
				gRPCPayload2, _ := fwkepp.CreateGrpcPayload(resp2)

				// Expect Headers response
				respRespHeaders := fwkepp.NewResponseHeaders(
					&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
						Key:      "x-went-into-resp-headers",
						RawValue: []byte("true"),
					}},
					&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
						Key:      "content-type",
						RawValue: []byte("application/grpc"),
					}},
				)

				// Expect Streaming body frame responses
				respChunk1 := fwkepp.NewResponseStreamChunk(string(gRPCPayload1), false)
				respChunk2 := fwkepp.NewResponseStreamChunk(string(gRPCPayload2), false)

				return append(reqs, respRespHeaders, respChunk1, respChunk2)
			}(),
			wantMetrics: map[string]string{},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()

			h := eppharness.NewTestHarness(ctx, t, eppharness.WithStandardMode(), eppharness.WithConfigText(testConfigWithVllmGRPCParser)).WithBaseResources()

			h.WithPods(tc.pods).WaitForSync(len(tc.pods), modelMyModel)
			if len(tc.pods) > 0 {
				h.WaitForReadyPodsMetric(len(tc.pods))
			}

			responses, err := fwkepp.StreamedRequest(t, h.Client, tc.requests, len(tc.wantResponses))
			require.NoError(t, err)

			if diff := cmp.Diff(tc.wantResponses, responses,
				protocmp.Transform(),
				protocmp.SortRepeated(func(a, b *configPb.HeaderValueOption) bool {
					return a.GetHeader().GetKey() < b.GetHeader().GetKey()
				}),
				protocmp.SortRepeated(func(a, b string) bool { return a < b }),
				errorBodyOption(tc.ignoreErrorMessage),
			); diff != "" {
				t.Errorf("Response mismatch (-want +got): %v", diff)
			}

			if len(tc.wantMetrics) > 0 {
				h.ExpectMetrics(tc.wantMetrics)
			}
		})
	}
}

const testConfigWithSGLangGRPCParser = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: queue-scorer
  - type: kv-cache-utilization-scorer
  - type: prefix-cache-scorer
  - type: sglanggrpc-parser
  - type: passthrough-parser
  - type: mock-metrics-source
  - type: core-metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-scorer
      - pluginRef: kv-cache-utilization-scorer
      - pluginRef: prefix-cache-scorer
requestHandler:
  propagatePriority: true
  parsers:
  - pluginRef: sglanggrpc-parser
  - pluginRef: passthrough-parser
dataLayer:
  injectDefaults: false
  sources:
  - pluginRef: mock-metrics-source
`

func TestFullDuplexStreamed_SGLangGRPC(t *testing.T) {
	streamTrue := true
	prio4 := int64(4)

	t.Run("routes Generate, rewrites priority, and parses split streaming usage", func(t *testing.T) {
		ctx := t.Context()
		h := eppharness.NewTestHarness(ctx, t, eppharness.WithStandardMode(), eppharness.WithConfigText(testConfigWithSGLangGRPCParser)).WithBaseResources()
		pods := []eppharness.PodState{
			eppharness.P(0, 5, 0.4),
			eppharness.P(1, 0, 0.1), // Winner
		}
		h.WithPods(pods).WaitForSync(len(pods), modelMyModel)
		h.WaitForReadyPodsMetric(len(pods))

		inPayload, err := grpcframe.MarshalProto(&sglangapiv1.GenerateRequest{
			InputIds: &sglangapiv1.TokenIdsOrList{
				Value: &sglangapiv1.TokenIdsOrList_One{
					One: &sglangapiv1.TokenIds{Ids: []int64{11, 22, 33}},
				},
			},
			Stream: &streamTrue,
		})
		require.NoError(t, err)

		expectedForwardedPayload, err := grpcframe.MarshalProto(&sglangapiv1.GenerateRequest{
			InputIds: &sglangapiv1.TokenIdsOrList{
				Value: &sglangapiv1.TokenIdsOrList_One{
					One: &sglangapiv1.TokenIds{Ids: []int64{11, 22, 33}},
				},
			},
			Stream:   &streamTrue,
			Priority: &prio4,
		})
		require.NoError(t, err)

		respFrame1, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{
			Item: &sglangapiv1.GenerateStreamItem_Frame{
				Frame: &sglangapiv1.GenerateResponse{
					Text: "Hi",
					MetaInfo: &sglangapiv1.GenerateMetaInfo{
						PromptTokens:     3,
						CompletionTokens: 1,
						CachedTokens:     2,
					},
				},
			},
		})
		require.NoError(t, err)
		respFrame2, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{
			Item: &sglangapiv1.GenerateStreamItem_Frame{
				Frame: &sglangapiv1.GenerateResponse{
					Text: "Hello",
					MetaInfo: &sglangapiv1.GenerateMetaInfo{
						PromptTokens:     3,
						CompletionTokens: 5,
						CachedTokens:     2,
						FinishReason: &sglangapiv1.FinishReason{
							Kind: &sglangapiv1.FinishReason_Length{
								Length: &sglangapiv1.FinishLength{Length: proto.Uint64(5)},
							},
						},
					},
				},
			},
		})
		require.NoError(t, err)
		combinedResp := append(append([]byte{}, respFrame1...), respFrame2...)
		splitIdx := len(respFrame1) + 3 // split inside respFrame2 header

		reqs := fwkepp.ReqRaw(
			map[string]string{
				"hi":                         "mom",
				reqcommon.RequestIDHeaderKey: "test-request-id",
				":path":                      sglangapiv1.SglangService_Generate_FullMethodName,
				metadata.ObjectiveKey:        inferenceObjectiveWithPriority4,
			},
			string(inPayload),
		)
		reqs = append(reqs,
			&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseHeaders{
					ResponseHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
							{Key: reqcommon.HeaderContentType, Value: grpcframe.MediaType},
						}},
					},
				},
			},
			&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseBody{
					ResponseBody: &extProcPb.HttpBody{Body: combinedResp[:splitIdx]},
				},
			},
			&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseBody{
					ResponseBody: &extProcPb.HttpBody{Body: combinedResp[splitIdx:]},
				},
			},
			&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseTrailers{
					ResponseTrailers: &extProcPb.HttpTrailers{},
				},
			},
		)

		wantResponses := fwkepp.NewRequestBufferedResponse(
			"192.168.1.2:8000",
			expectedForwardedPayload,
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{Key: "hi", RawValue: []byte("mom")}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      reqcommon.RequestIDHeaderKey,
				RawValue: []byte("test-request-id"),
			}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      ":path",
				RawValue: []byte(sglangapiv1.SglangService_Generate_FullMethodName),
			}},
		)
		wantResponses = append(wantResponses,
			fwkepp.NewResponseHeaders(
				&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
					Key:      "x-went-into-resp-headers",
					RawValue: []byte("true"),
				}},
				&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
					Key:      reqcommon.HeaderContentType,
					RawValue: []byte(grpcframe.MediaType),
				}},
			),
			fwkepp.NewResponseStreamChunk(string(combinedResp[:splitIdx]), false),
			fwkepp.NewResponseStreamChunk(string(combinedResp[splitIdx:]), false),
			&extProcPb.ProcessingResponse{
				Response: &extProcPb.ProcessingResponse_ResponseTrailers{
					ResponseTrailers: &extProcPb.TrailersResponse{},
				},
			},
		)

		responses, err := fwkepp.StreamedRequest(t, h.Client, reqs, len(wantResponses))
		require.NoError(t, err)
		if diff := cmp.Diff(wantResponses, responses,
			protocmp.Transform(),
			protocmp.SortRepeated(func(a, b *configPb.HeaderValueOption) bool {
				return a.GetHeader().GetKey() < b.GetHeader().GetKey()
			}),
			protocmp.SortRepeated(func(a, b string) bool { return a < b }),
		); diff != "" {
			t.Fatalf("Response mismatch (-want +got): %v", diff)
		}

		h.ExpectMetrics(map[string]string{
			"llm_d_epp_request_total": eppharness.CleanMetric(eppharness.MetricReqTotalForSurface(reqcommon.APITypeSGLangGenerate.Surface(), "", "", 4)),
		})
		for name, wantSum := range map[string]float64{
			"llm_d_epp_request_input_tokens":  3,
			"llm_d_epp_request_output_tokens": 5,
			"llm_d_epp_request_cached_tokens": 2,
		} {
			count, sum := gatheredHistogramCountAndSum(t, name)
			require.Equal(t, uint64(1), count, name)
			require.Equal(t, wantSum, sum, name)
		}
	})

	t.Run("control RPC falls back to passthrough-parser", func(t *testing.T) {
		ctx := t.Context()
		h := eppharness.NewTestHarness(ctx, t, eppharness.WithStandardMode(), eppharness.WithConfigText(testConfigWithSGLangGRPCParser)).WithBaseResources()
		pods := []eppharness.PodState{eppharness.P(0, 0, 0.1)}
		h.WithPods(pods).WaitForSync(len(pods), modelMyModel)
		h.WaitForReadyPodsMetric(len(pods))

		healthPayload, err := grpcframe.MarshalProto(&sglangapiv1.HealthCheckRequest{})
		require.NoError(t, err)
		reqs := fwkepp.ReqRaw(
			map[string]string{
				"hi":                         "mom",
				reqcommon.RequestIDHeaderKey: "test-request-id",
				":path":                      sglangapiv1.SglangService_HealthCheck_FullMethodName,
			},
			string(healthPayload),
		)
		wantResponses := fwkepp.NewRequestBufferedResponse(
			"192.168.1.1:8000",
			healthPayload,
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{Key: "hi", RawValue: []byte("mom")}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      reqcommon.RequestIDHeaderKey,
				RawValue: []byte("test-request-id"),
			}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      ":path",
				RawValue: []byte(sglangapiv1.SglangService_HealthCheck_FullMethodName),
			}},
		)
		responses, err := fwkepp.StreamedRequest(t, h.Client, reqs, len(wantResponses))
		require.NoError(t, err)
		if diff := cmp.Diff(wantResponses, responses,
			protocmp.Transform(),
			protocmp.SortRepeated(func(a, b *configPb.HeaderValueOption) bool {
				return a.GetHeader().GetKey() < b.GetHeader().GetKey()
			}),
			protocmp.SortRepeated(func(a, b string) bool { return a < b }),
		); diff != "" {
			t.Fatalf("Response mismatch (-want +got): %v", diff)
		}
	})
}

func gatheredHistogramCountAndSum(t *testing.T, name string) (uint64, float64) {
	t.Helper()
	families, err := crmetrics.Registry.Gather()
	require.NoError(t, err)
	var count uint64
	var sum float64
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, m := range family.GetMetric() {
			if h := m.GetHistogram(); h != nil {
				count += h.GetSampleCount()
				sum += h.GetSampleSum()
			}
		}
	}
	return count, sum
}

const testConfigWithVllmInferenceParser = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - type: queue-scorer
  - type: kv-cache-utilization-scorer
  - type: prefix-cache-scorer
  - type: vllminference-parser
  - type: passthrough-parser
  - type: mock-metrics-source
  - type: core-metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-scorer
      - pluginRef: kv-cache-utilization-scorer
      - pluginRef: prefix-cache-scorer
requestHandler:
  propagatePriority: true
  parsers:
  - pluginRef: vllminference-parser
  - pluginRef: passthrough-parser
dataLayer:
  injectDefaults: false
  sources:
  - pluginRef: mock-metrics-source
`

var (
	vllmPriorityField = protoscan.FieldNum(&vllmpb.GenerateRequest{}, "priority")
	vllmLoraNameField = protoscan.FieldNum(&vllmpb.GenerateRequest{}, "lora_name")
)

// vllmFrameWithTrailingField frames req with one more field num appended by
// appendValue after the marshaled fields, which is how the parser rewrites a
// field: the client fields stay in place and the new value goes last.
func vllmFrameWithTrailingField(t *testing.T, req *vllmpb.GenerateRequest, num protowire.Number, appendValue func([]byte) []byte) []byte {
	t.Helper()
	payload, err := proto.Marshal(req)
	require.NoError(t, err)
	wt := protowire.BytesType
	if num == vllmPriorityField {
		wt = protowire.VarintType
	}
	payload = appendValue(protowire.AppendTag(payload, num, wt))
	framed, err := grpcframe.FramePayload(payload)
	require.NoError(t, err)
	return framed
}

func TestFullDuplexStreamed_VllmInference(t *testing.T) {
	cached2 := uint32(2)

	t.Run("routes GenerateStream, negates priority, and merges split streaming usage", func(t *testing.T) {
		ctx := t.Context()
		h := eppharness.NewTestHarness(ctx, t, eppharness.WithStandardMode(), eppharness.WithConfigText(testConfigWithVllmInferenceParser)).WithBaseResources()
		pods := []eppharness.PodState{
			eppharness.P(0, 5, 0.4),
			eppharness.P(1, 0, 0.1), // Winner
		}
		h.WithPods(pods).WaitForSync(len(pods), modelMyModel)
		h.WaitForReadyPodsMetric(len(pods))

		inReq := &vllmpb.GenerateRequest{
			Model:  modelMyModel,
			Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{11, 22, 33}}},
		}
		inPayload, err := grpcframe.MarshalProto(inReq)
		require.NoError(t, err)
		// The parser appends the negated objective priority after the client
		// fields, so the forwarded frame is the client payload plus one field.
		negated := int64(-4)
		wantForwarded := vllmFrameWithTrailingField(t, inReq, vllmPriorityField, func(b []byte) []byte {
			return protowire.AppendVarint(b, uint64(negated)) //#nosec G115 -- two's complement is the protobuf int32 encoding
		})

		respStart, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
			PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 3},
		})
		require.NoError(t, err)
		respDelta, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
			Outputs: &vllmpb.SequenceOutput{Text: "Hi", NumTokens: 1},
		})
		require.NoError(t, err)
		respFinal, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
			Outputs: &vllmpb.SequenceOutput{
				Text:      " there",
				NumTokens: 1,
				FinishInfo: &vllmpb.FinishInfo{
					NumOutputTokens: 5,
					FinishReason:    vllmpb.FinishInfo_LENGTH,
					NumCachedTokens: &cached2,
				},
			},
		})
		require.NoError(t, err)

		combinedResp := slices.Concat(respStart, respDelta, respFinal)
		splitIdx := len(respStart) + len(respDelta) + 3 // split inside respFinal header

		reqs := fwkepp.ReqRaw(
			map[string]string{
				"hi":                         "mom",
				reqcommon.RequestIDHeaderKey: "test-request-id",
				":path":                      vllmpb.Inference_GenerateStream_FullMethodName,
				metadata.ObjectiveKey:        inferenceObjectiveWithPriority4,
			},
			string(inPayload),
		)
		reqs = append(reqs,
			&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseHeaders{
					ResponseHeaders: &extProcPb.HttpHeaders{
						Headers: &configPb.HeaderMap{Headers: []*configPb.HeaderValue{
							{Key: reqcommon.HeaderContentType, Value: grpcframe.MediaType},
						}},
					},
				},
			},
			&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseBody{
					ResponseBody: &extProcPb.HttpBody{Body: combinedResp[:splitIdx]},
				},
			},
			&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseBody{
					ResponseBody: &extProcPb.HttpBody{Body: combinedResp[splitIdx:]},
				},
			},
			&extProcPb.ProcessingRequest{
				Request: &extProcPb.ProcessingRequest_ResponseTrailers{
					ResponseTrailers: &extProcPb.HttpTrailers{},
				},
			},
		)

		wantResponses := fwkepp.NewRequestBufferedResponse(
			"192.168.1.2:8000",
			wantForwarded,
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{Key: "hi", RawValue: []byte("mom")}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      reqcommon.RequestIDHeaderKey,
				RawValue: []byte("test-request-id"),
			}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      ":path",
				RawValue: []byte(vllmpb.Inference_GenerateStream_FullMethodName),
			}},
		)
		wantResponses = append(wantResponses,
			fwkepp.NewResponseHeaders(
				&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
					Key:      "x-went-into-resp-headers",
					RawValue: []byte("true"),
				}},
				&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
					Key:      reqcommon.HeaderContentType,
					RawValue: []byte(grpcframe.MediaType),
				}},
			),
			fwkepp.NewResponseStreamChunk(string(combinedResp[:splitIdx]), false),
			fwkepp.NewResponseStreamChunk(string(combinedResp[splitIdx:]), false),
			&extProcPb.ProcessingResponse{
				Response: &extProcPb.ProcessingResponse_ResponseTrailers{
					ResponseTrailers: &extProcPb.TrailersResponse{},
				},
			},
		)

		responses, err := fwkepp.StreamedRequest(t, h.Client, reqs, len(wantResponses))
		require.NoError(t, err)
		if diff := cmp.Diff(wantResponses, responses,
			protocmp.Transform(),
			protocmp.SortRepeated(func(a, b *configPb.HeaderValueOption) bool {
				return a.GetHeader().GetKey() < b.GetHeader().GetKey()
			}),
			protocmp.SortRepeated(func(a, b string) bool { return a < b }),
		); diff != "" {
			t.Fatalf("Response mismatch (-want +got): %v", diff)
		}

		h.ExpectMetrics(map[string]string{
			"llm_d_epp_request_total": eppharness.CleanMetric(eppharness.MetricReqTotalForSurface(reqcommon.APITypeVLLMGenerate.Surface(), modelMyModel, modelMyModel, 4)),
		})
		for name, wantSum := range map[string]float64{
			"llm_d_epp_request_input_tokens":  3,
			"llm_d_epp_request_output_tokens": 5,
			"llm_d_epp_request_cached_tokens": 2,
		} {
			count, sum := gatheredHistogramCountAndSum(t, name)
			require.Equal(t, uint64(1), count, name)
			require.Equal(t, wantSum, sum, name)
		}
	})

	// A LoRA request on unary Generate: the target model rewrite lands in
	// lora_name and model keeps the base model.
	t.Run("routes unary Generate to the LoRA pod and rewrites lora_name", func(t *testing.T) {
		ctx := t.Context()
		h := eppharness.NewTestHarness(ctx, t, eppharness.WithStandardMode(), eppharness.WithConfigText(testConfigWithVllmInferenceParser)).WithBaseResources()
		pods := []eppharness.PodState{
			eppharness.P(0, 5, 0.4, "foo"),
			eppharness.P(1, 0, 0.1, "foo", modelSQLLoraTarget), // Winner
		}
		h.WithPods(pods).WaitForSync(len(pods), modelMyModel)
		h.WaitForReadyPodsMetric(len(pods))

		inReq := &vllmpb.GenerateRequest{
			Model:    modelMyModel,
			LoraName: modelSQLLora,
			Prompt:   &vllmpb.GenerateRequest_Text{Text: "SELECT 1"},
		}
		inPayload, err := grpcframe.MarshalProto(inReq)
		require.NoError(t, err)
		base := proto.Clone(inReq).(*vllmpb.GenerateRequest)
		base.LoraName = ""
		wantForwarded := vllmFrameWithTrailingField(t, base, vllmLoraNameField, func(b []byte) []byte {
			return protowire.AppendString(b, modelSQLLoraTarget)
		})

		reqs := fwkepp.ReqRaw(
			map[string]string{
				"hi":                         "mom",
				reqcommon.RequestIDHeaderKey: "test-request-id",
				":path":                      vllmpb.Inference_Generate_FullMethodName,
				metadata.ModelNameRewriteKey: modelSQLLoraTarget,
			},
			string(inPayload),
		)
		wantResponses := fwkepp.NewRequestBufferedResponse(
			"192.168.1.2:8000",
			wantForwarded,
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{Key: "hi", RawValue: []byte("mom")}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      reqcommon.RequestIDHeaderKey,
				RawValue: []byte("test-request-id"),
			}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      ":path",
				RawValue: []byte(vllmpb.Inference_Generate_FullMethodName),
			}},
		)
		responses, err := fwkepp.StreamedRequest(t, h.Client, reqs, len(wantResponses))
		require.NoError(t, err)
		if diff := cmp.Diff(wantResponses, responses,
			protocmp.Transform(),
			protocmp.SortRepeated(func(a, b *configPb.HeaderValueOption) bool {
				return a.GetHeader().GetKey() < b.GetHeader().GetKey()
			}),
			protocmp.SortRepeated(func(a, b string) bool { return a < b }),
		); diff != "" {
			t.Fatalf("Response mismatch (-want +got): %v", diff)
		}
		h.ExpectMetrics(map[string]string{
			"llm_d_epp_request_total": eppharness.CleanMetric(eppharness.MetricReqTotalForSurface(reqcommon.APITypeVLLMGenerate.Surface(), modelSQLLora, modelSQLLoraTarget, 0)),
		})
	})

	t.Run("vllm.Control RPC in grpcAllowedMethods routes via passthrough-parser", func(t *testing.T) {
		ctx := t.Context()
		configText := strings.Replace(testConfigWithVllmInferenceParser, "requestHandler:\n",
			"requestHandler:\n  grpcAllowedMethods:\n  - "+vllmpb.Control_GetModelInfo_FullMethodName+"\n", 1)
		h := eppharness.NewTestHarness(ctx, t, eppharness.WithStandardMode(), eppharness.WithConfigText(configText)).WithBaseResources()
		pods := []eppharness.PodState{eppharness.P(0, 0, 0.1)}
		h.WithPods(pods).WaitForSync(len(pods), modelMyModel)
		h.WaitForReadyPodsMetric(len(pods))

		ctrlPayload, err := grpcframe.MarshalProto(&vllmpb.GetModelInfoRequest{})
		require.NoError(t, err)
		reqs := fwkepp.ReqRaw(
			map[string]string{
				"hi":                         "mom",
				reqcommon.RequestIDHeaderKey: "test-request-id",
				":path":                      vllmpb.Control_GetModelInfo_FullMethodName,
				reqcommon.HeaderContentType:  grpcframe.MediaType,
			},
			string(ctrlPayload),
		)
		wantResponses := fwkepp.NewRequestBufferedResponse(
			"192.168.1.1:8000",
			ctrlPayload,
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{Key: "hi", RawValue: []byte("mom")}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      reqcommon.RequestIDHeaderKey,
				RawValue: []byte("test-request-id"),
			}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      ":path",
				RawValue: []byte(vllmpb.Control_GetModelInfo_FullMethodName),
			}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key:      reqcommon.HeaderContentType,
				RawValue: []byte(grpcframe.MediaType),
			}},
		)
		responses, err := fwkepp.StreamedRequest(t, h.Client, reqs, len(wantResponses))
		require.NoError(t, err)
		if diff := cmp.Diff(wantResponses, responses,
			protocmp.Transform(),
			protocmp.SortRepeated(func(a, b *configPb.HeaderValueOption) bool {
				return a.GetHeader().GetKey() < b.GetHeader().GetKey()
			}),
			protocmp.SortRepeated(func(a, b string) bool { return a < b }),
		); diff != "" {
			t.Fatalf("Response mismatch (-want +got): %v", diff)
		}
	})

	t.Run("vllm.Control RPC outside grpcAllowedMethods is denied", func(t *testing.T) {
		ctx := t.Context()
		h := eppharness.NewTestHarness(ctx, t, eppharness.WithStandardMode(), eppharness.WithConfigText(testConfigWithVllmInferenceParser)).WithBaseResources()
		pods := []eppharness.PodState{eppharness.P(0, 0, 0.1)}
		h.WithPods(pods).WaitForSync(len(pods), modelMyModel)
		h.WaitForReadyPodsMetric(len(pods))

		ctrlPayload, err := grpcframe.MarshalProto(&vllmpb.GetModelInfoRequest{})
		require.NoError(t, err)
		reqs := fwkepp.ReqRaw(
			map[string]string{
				reqcommon.RequestIDHeaderKey: "test-request-id",
				":path":                      vllmpb.Control_GetModelInfo_FullMethodName,
				reqcommon.HeaderContentType:  grpcframe.MediaType,
			},
			string(ctrlPayload),
		)
		wantResponses := ExpectReject(envoyTypePb.StatusCode_Forbidden, "gRPC method is not allowed (request_id: test-request-id)")
		responses, err := fwkepp.StreamedRequest(t, h.Client, reqs, len(wantResponses))
		require.NoError(t, err)
		if diff := cmp.Diff(wantResponses, responses, protocmp.Transform()); diff != "" {
			t.Fatalf("Response mismatch (-want +got): %v", diff)
		}
	})
}

// TestFullDuplexStreamed_NativeGRPCTransferFields checks the frame that the EPP
// forwards when a client sets the transfer fields of a native gRPC generate
// request, which name the peer that a worker pulls KV blocks from.
func TestFullDuplexStreamed_NativeGRPCTransferFields(t *testing.T) {
	const trustCaller = "requestHandler:\n  bodyFieldsSanitizationPolicy: trustCaller\n"

	transferParams, err := structpb.NewStruct(map[string]any{"do_remote_prefill": true})
	require.NoError(t, err)
	vllmClean := &vllmpb.GenerateRequest{
		Model:  modelMyModel,
		Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{11, 22, 33}}},
		Kv:     &vllmpb.KVCacheParameters{CacheSalt: "tenant-a"},
	}
	vllmSpoofed := proto.Clone(vllmClean).(*vllmpb.GenerateRequest)
	vllmSpoofed.Kv.KvTransferParamsEncoding = &vllmpb.KVCacheParameters_KvTransferParams{KvTransferParams: transferParams}
	vllmSpoofed.Kv.EcTransferParamsEncoding = &vllmpb.KVCacheParameters_EcTransferParams{EcTransferParams: transferParams}

	sglangClean := &sglangapiv1.GenerateRequest{
		InputIds: &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{11, 22, 33}}}},
	}
	sglangSpoofed := proto.Clone(sglangClean).(*sglangapiv1.GenerateRequest)
	sglangSpoofed.BootstrapHost = &sglangapiv1.OptionalStringOrList{Value: &sglangapiv1.OptionalStringOrList_One{
		One: &sglangapiv1.OptionalString{Value: proto.String("10.0.0.9")},
	}}
	sglangSpoofed.BootstrapPort = &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{
		One: &sglangapiv1.OptionalInt64{Value: proto.Int64(8998)},
	}}
	sglangSpoofed.BootstrapRoom = &sglangapiv1.OptionalInt64OrList{Value: &sglangapiv1.OptionalInt64OrList_One{
		One: &sglangapiv1.OptionalInt64{Value: proto.Int64(7)},
	}}
	sglangSpoofed.RoutedDpRank = proto.Int64(3)
	sglangSpoofed.DisaggPrefillDpRank = proto.Int64(5)
	// sglanggrpc-parser writes the priority of the objective on each request,
	// which is 0 without an objective.
	withSGLangPriority := func(req *sglangapiv1.GenerateRequest) *sglangapiv1.GenerateRequest {
		out := proto.Clone(req).(*sglangapiv1.GenerateRequest)
		out.Priority = proto.Int64(0)
		return out
	}

	tests := []struct {
		name       string
		configText string
		path       string
		request    proto.Message
		// wantForwarded is the request that the worker gets.
		wantForwarded proto.Message
	}{
		{
			name:          "vllm_inference_default_policy_drops",
			configText:    testConfigWithVllmInferenceParser,
			path:          vllmpb.Inference_Generate_FullMethodName,
			request:       vllmSpoofed,
			wantForwarded: vllmClean,
		},
		{
			name:          "vllm_inference_trust_caller_keeps",
			configText:    strings.Replace(testConfigWithVllmInferenceParser, "requestHandler:\n", trustCaller, 1),
			path:          vllmpb.Inference_Generate_FullMethodName,
			request:       vllmSpoofed,
			wantForwarded: vllmSpoofed,
		},
		{
			name:          "sglang_default_policy_drops",
			configText:    testConfigWithSGLangGRPCParser,
			path:          sglangapiv1.SglangService_Generate_FullMethodName,
			request:       sglangSpoofed,
			wantForwarded: withSGLangPriority(sglangClean),
		},
		{
			name:          "sglang_trust_caller_keeps",
			configText:    strings.Replace(testConfigWithSGLangGRPCParser, "requestHandler:\n", trustCaller, 1),
			path:          sglangapiv1.SglangService_Generate_FullMethodName,
			request:       sglangSpoofed,
			wantForwarded: withSGLangPriority(sglangSpoofed),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			require.Contains(t, tc.configText, "requestHandler:\n")
			h := eppharness.NewTestHarness(t.Context(), t, eppharness.WithStandardMode(), eppharness.WithConfigText(tc.configText)).WithBaseResources()
			pods := []eppharness.PodState{eppharness.P(0, 0, 0.1)}
			h.WithPods(pods).WaitForSync(len(pods), modelMyModel)
			h.WaitForReadyPodsMetric(len(pods))

			frame, err := grpcframe.MarshalProto(tc.request)
			require.NoError(t, err)
			wantFrame, err := grpcframe.MarshalProto(tc.wantForwarded)
			require.NoError(t, err)

			reqs := fwkepp.ReqRaw(
				map[string]string{
					reqcommon.RequestIDHeaderKey: "test-request-id",
					":path":                      tc.path,
					reqcommon.HeaderContentType:  grpcframe.MediaType,
				},
				string(frame),
			)
			wantResponses := fwkepp.NewRequestBufferedResponse(
				"192.168.1.1:8000",
				wantFrame,
				&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
					Key:      reqcommon.RequestIDHeaderKey,
					RawValue: []byte("test-request-id"),
				}},
				&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
					Key:      ":path",
					RawValue: []byte(tc.path),
				}},
				&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
					Key:      reqcommon.HeaderContentType,
					RawValue: []byte(grpcframe.MediaType),
				}},
			)
			responses, err := fwkepp.StreamedRequest(t, h.Client, reqs, len(wantResponses))
			require.NoError(t, err)
			if diff := cmp.Diff(wantResponses, responses,
				protocmp.Transform(),
				protocmp.SortRepeated(func(a, b *configPb.HeaderValueOption) bool {
					return a.GetHeader().GetKey() < b.GetHeader().GetKey()
				}),
				protocmp.SortRepeated(func(a, b string) bool { return a < b }),
			); diff != "" {
				t.Fatalf("Response mismatch (-want +got): %v", diff)
			}
		})
	}
}
