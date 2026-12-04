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
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

func unmarshalGatewaySGLangReq(t *testing.T, r *http.Request) (*sglangapiv1.GenerateRequest, bool) {
	t.Helper()
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		if r.Context().Err() == nil {
			t.Errorf("read gateway request: %v", err)
		}
		return nil, false
	}
	payload, err := grpcframe.ParsePayload(raw)
	if err != nil {
		t.Errorf("parse gateway gRPC payload: %v", err)
		return nil, false
	}
	var genReq sglangapiv1.GenerateRequest
	if err := proto.Unmarshal(payload, &genReq); err != nil {
		t.Errorf("unmarshal GenerateRequest: %v", err)
		return nil, false
	}
	return &genReq, true
}

func writeGatewaySGLangFrame(t *testing.T, w http.ResponseWriter, item *sglangapiv1.GenerateStreamItem) {
	t.Helper()
	frameBytes, err := grpcframe.MarshalProto(item)
	if err != nil {
		t.Errorf("marshal GenerateStreamItem: %v", err)
		return
	}
	_, _ = w.Write(frameBytes)
}

type sglangHTTPResponse struct {
	StatusCode int
	Header     http.Header
}

func postSGLangGenerate(t *testing.T, addr, body string) (sglangHTTPResponse, []byte) {
	t.Helper()
	req, err := http.NewRequestWithContext(testCtx(t), http.MethodPost, "http://"+addr+reqcommon.PathSGLangGenerate, strings.NewReader(body))
	require.NoError(t, err)
	req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	defer func() { _ = resp.Body.Close() }()
	raw, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	return sglangHTTPResponse{StatusCode: resp.StatusCode, Header: resp.Header.Clone()}, raw
}

func TestSGLangHTTPGenerate_UnaryPDConcurrentAndFieldMapping(t *testing.T) {
	reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
	rendezvous := make(chan struct{})
	var (
		mu            sync.Mutex
		prefillProto  int
		decodeProto   int
		prefillPath   string
		decodePath    string
		prefillGenReq *sglangapiv1.GenerateRequest
		decodeGenReq  *sglangapiv1.GenerateRequest
		decodeHeaders http.Header
	)

	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		genReq, ok := unmarshalGatewaySGLangReq(t, r)
		if !ok {
			return
		}

		profile := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		switch profile {
		case gateway.PhasePrefill:
			mu.Lock()
			prefillProto = r.ProtoMajor
			prefillPath = r.URL.Path
			prefillGenReq = proto.Clone(genReq).(*sglangapiv1.GenerateRequest)
			mu.Unlock()

			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.Header().Set(routing.PrefillEndpointHeader, "10.2.3.4:30000")
			w.Header().Set(routing.PrefillDataParallelRankHeader, "2")
			w.Header().Set(reqcommon.PeerTopologyHeaderKey, "host=node12,zone=us-east1-a")
			w.Header().Set(reqcommon.DisaggregatedRevisionHeaderKey, "rev-7")
			w.WriteHeader(http.StatusOK)
			_ = http.NewResponseController(w).Flush()

			// Block until decode reaches the gateway, proving concurrent execution.
			select {
			case <-rendezvous:
			case <-r.Context().Done():
				return
			}

			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{
						MetaInfo: &sglangapiv1.GenerateMetaInfo{
							PromptTokens: 64,
							CachedTokens: 48,
							FinishReason: &sglangapiv1.FinishReason{
								Kind: &sglangapiv1.FinishReason_Length{
									Length: &sglangapiv1.FinishLength{Length: proto.Uint64(1)},
								},
							},
						},
					},
				},
			})
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)

		case gateway.PhaseDecode:
			mu.Lock()
			decodeProto = r.ProtoMajor
			decodePath = r.URL.Path
			decodeGenReq = proto.Clone(genReq).(*sglangapiv1.GenerateRequest)
			decodeHeaders = r.Header.Clone()
			mu.Unlock()

			close(rendezvous)

			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.Header().Set(reqcommon.PeerTopologyHeaderKey, "host=leak-check")
			w.Header().Set(routing.PrefillEndpointHeader, "10.9.9.9:30000")
			w.WriteHeader(http.StatusOK)

			nan := math.NaN()
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{
						Text: "hello there",
						MetaInfo: &sglangapiv1.GenerateMetaInfo{
							Id:               "rid-99",
							PromptTokens:     60, // disagrees with prefill's 64 to exercise parity check
							CompletionTokens: 2,
							CachedTokens:     0,
							FinishReason: &sglangapiv1.FinishReason{
								Kind: &sglangapiv1.FinishReason_Stop{
									Stop: &sglangapiv1.FinishStop{
										Matched: &sglangapiv1.Matched{
											Value: &sglangapiv1.Matched_Token{Token: 2},
										},
									},
								},
							},
							OutputTokenLogprobs: &sglangapiv1.LogprobEntries{
								Entries: []*sglangapiv1.LogprobEntry{
									{Logprob: &nan, TokenId: 101},
									{Logprob: proto.Float64(-0.25), TokenId: 102, Text: proto.String(" there")},
								},
							},
						},
						OutputIds: &sglangapiv1.TokenIds{Ids: []int64{101, 102}},
					},
				},
			})
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)

		default:
			t.Errorf("unexpected profile %q", profile)
			w.WriteHeader(http.StatusBadRequest)
		}
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	prefill, err := steps.NewPrefillStep(gwClient, map[string]any{"kv_connector": kv.SGLang})
	require.NoError(t, err)
	decode, err := steps.NewDecodeStep(gwClient, map[string]any{
		"kv_connector":        kv.SGLang,
		"prompt_token_parity": "warn",
	})
	require.NoError(t, err)
	p, err := pipeline.NewWithForwardResponseHeaders([]pipeline.Step{prefill, decode}, []string{reqcommon.DisaggregatedRevisionHeaderKey})
	require.NoError(t, err)

	addr := startCoordinatorH2C(t, config.ServerConfig{}, p, gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

	reqBody := `{
		"model": "llama-3",
		"rid": "rid-99",
		"input_ids": [1, 2, 3, 4],
		"stream": false,
		"sampling_params": {
			"max_new_tokens": 16,
			"temperature": null,
			"stop": ["END"],
			"stop_token_ids": [2],
			"logit_bias": {"42": 1.5},
			"sampling_seed": 9007199254740993,
			"custom_params": {"k": 1},
			"watermark": {"enabled": true, "key": "wm"}
		},
		"return_logprob": true,
		"return_text_in_logprobs": true,
		"extra_key": "tenant-a",
		"cache_salt": "salt-1",
		"image_data": {"url": "https://img.example/a.png", "detail": "high"},
		"mm_hashes": ["h1"]
	}`
	resp, raw := postSGLangGenerate(t, addr, reqBody)
	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, reqcommon.ContentTypeJSON, resp.Header.Get(reqcommon.HeaderContentType))
	require.Empty(t, resp.Header.Get(reqcommon.PeerTopologyHeaderKey), "internal header must not leak to client")
	require.Empty(t, resp.Header.Get(routing.PrefillEndpointHeader), "internal header must not leak to client")

	wantJSON := `{"text":"hello there","meta_info":{"id":"rid-99","prompt_tokens":60,"completion_tokens":2,"finish_reason":{"type":"stop","matched":2},"output_token_logprobs":[[null,101,null],[-0.25,102," there"]],"cached_tokens":48,"reasoning_tokens":0,"cached_tokens_details":null,"dp_rank":null},"output_ids":[101,102]}`
	require.Equal(t, wantJSON, string(raw))

	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, 2, prefillProto)
	require.Equal(t, 2, decodeProto)
	require.Equal(t, sglangapiv1.SglangService_Generate_FullMethodName, prefillPath)
	require.Equal(t, sglangapiv1.SglangService_Generate_FullMethodName, decodePath)
	require.Equal(t, "host=node12,zone=us-east1-a", decodeHeaders.Get(reqcommon.PeerTopologyHeaderKey))
	require.Equal(t, "rev-7", decodeHeaders.Get(reqcommon.DisaggregatedRevisionHeaderKey))

	require.Equal(t, "127.0.0.1", prefillGenReq.GetBootstrapHost().GetOne().GetValue())
	require.Equal(t, "10.2.3.4", decodeGenReq.GetBootstrapHost().GetOne().GetValue())
	require.Equal(t, prefillGenReq.GetBootstrapPort().GetOne().GetValue(), decodeGenReq.GetBootstrapPort().GetOne().GetValue())
	require.Equal(t, prefillGenReq.GetBootstrapRoom().GetOne().GetValue(), decodeGenReq.GetBootstrapRoom().GetOne().GetValue())
	require.NotNil(t, decodeGenReq.DisaggPrefillDpRank)
	require.Equal(t, int64(2), *decodeGenReq.DisaggPrefillDpRank)

	wantSP := &sglangapiv1.SamplingParams{
		MaxNewTokens: proto.Int64(16),
		Temperature:  proto.Float64(1),
		Stop:         &sglangapiv1.StringOrList{Value: &sglangapiv1.StringOrList_Many{Many: &sglangapiv1.StringList{Items: []string{"END"}}}},
		StopTokenIds: &sglangapiv1.Int64List{Items: []int64{2}},
		LogitBias:    map[string]float64{"42": 1.5},
		SamplingSeed: proto.Int64(9007199254740993),
		CustomParams: proto.String(`{"k": 1}`),
		Watermark:    &sglangapiv1.WatermarkRequestConfig{Enabled: proto.Bool(true), Key: proto.String("wm")},
	}
	if diff := cmp.Diff(wantSP, decodeGenReq.GetSamplingParams().GetOne(), protocmp.Transform()); diff != "" {
		t.Fatalf("SamplingParams mismatch (-want +got):\n%s", diff)
	}
	require.Equal(t, []int64{1, 2, 3, 4}, decodeGenReq.GetInputIds().GetOne().GetIds())
	require.Equal(t, "tenant-a", decodeGenReq.GetExtraKey().GetOne())
	require.Equal(t, "salt-1", decodeGenReq.GetCacheSalt().GetOne())
	require.Equal(t, []string{"h1"}, decodeGenReq.GetMmHashes().GetOne().GetItems())

	mismatchMetric := promptMismatchCount(t, reg, reqcommon.APITypeSGLangGenerate.String(), true)
	require.Equal(t, float64(1), mismatchMetric)
}

func TestSGLangHTTPGenerate_UnaryBatchAndMultiSampleArray(t *testing.T) {
	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		genReq, ok := unmarshalGatewaySGLangReq(t, r)
		if !ok {
			return
		}
		profile := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		if profile == gateway.PhasePrefill {
			w.Header().Set(routing.PrefillEndpointHeader, "10.0.0.1:30000")
			w.WriteHeader(http.StatusOK)
			_ = http.NewResponseController(w).Flush()
			for idx, cached := range []uint32{11, 22} {
				writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
					Item: &sglangapiv1.GenerateStreamItem_Frame{
						Frame: &sglangapiv1.GenerateResponse{
							Index: proto.Uint32(uint32(idx)), //#nosec G115 -- small loop index
							MetaInfo: &sglangapiv1.GenerateMetaInfo{
								PromptTokens: 30,
								CachedTokens: cached,
								FinishReason: &sglangapiv1.FinishReason{
									Kind: &sglangapiv1.FinishReason_Length{Length: &sglangapiv1.FinishLength{Length: proto.Uint64(1)}},
								},
							},
						},
					},
				})
			}
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
			return
		}

		w.WriteHeader(http.StatusOK)
		if genReq.GetText().GetMany() != nil {
			// Emit index 1 before index 0 to verify deterministic index sorting.
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{
						Text:  "second",
						Index: proto.Uint32(1),
						MetaInfo: &sglangapiv1.GenerateMetaInfo{
							PromptTokens:     30,
							CompletionTokens: 1,
							FinishReason:     &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}},
						},
					},
				},
			})
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{
						Text:  "first",
						Index: proto.Uint32(0),
						MetaInfo: &sglangapiv1.GenerateMetaInfo{
							PromptTokens:     30,
							CompletionTokens: 1,
							FinishReason:     &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}},
						},
					},
				},
			})
		} else {
			for idx, text := range []string{"sample-a", "sample-b"} {
				writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
					Item: &sglangapiv1.GenerateStreamItem_Frame{
						Frame: &sglangapiv1.GenerateResponse{
							Text:  text,
							Index: proto.Uint32(uint32(idx)), //#nosec G115 -- small loop index
							MetaInfo: &sglangapiv1.GenerateMetaInfo{
								PromptTokens:     30,
								CompletionTokens: 1,
								FinishReason:     &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}},
							},
						},
					},
				})
			}
		}
		w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	addr := startCoordinatorH2C(t, config.ServerConfig{}, newSGLangPDPipeline(t, gwClient), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

	t.Run("batch_sorted_by_index_with_per_item_cached_tokens", func(t *testing.T) {
		resp, raw := postSGLangGenerate(t, addr, `{"text":["p0","p1"],"stream":false}`)
		require.Equal(t, http.StatusOK, resp.StatusCode)
		var items []map[string]any
		require.NoError(t, json.Unmarshal(raw, &items))
		require.Len(t, items, 2)
		require.Equal(t, "first", items[0]["text"])
		require.Equal(t, float64(0), items[0]["index"])
		require.Equal(t, float64(11), items[0]["meta_info"].(map[string]any)["cached_tokens"])
		require.Equal(t, "second", items[1]["text"])
		require.Equal(t, float64(1), items[1]["index"])
		require.Equal(t, float64(22), items[1]["meta_info"].(map[string]any)["cached_tokens"])
	})

	t.Run("multi_sample_n_gt_1_returns_array", func(t *testing.T) {
		resp, raw := postSGLangGenerate(t, addr, `{"text":"hello","sampling_params":{"n":2}}`)
		require.Equal(t, http.StatusOK, resp.StatusCode)
		var items []map[string]any
		require.NoError(t, json.Unmarshal(raw, &items))
		require.Len(t, items, 2)
		require.Equal(t, "sample-a", items[0]["text"])
		require.Equal(t, "sample-b", items[1]["text"])
	})
}

func TestSGLangHTTPGenerate_StreamingSSE(t *testing.T) {
	t.Run("pd_sse_frames_cached_tokens_and_done", func(t *testing.T) {
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, ok := unmarshalGatewaySGLangReq(t, r)
			if !ok {
				return
			}
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
				w.Header().Set(routing.PrefillEndpointHeader, "10.0.0.2:30000")
				w.WriteHeader(http.StatusOK)
				_ = http.NewResponseController(w).Flush()
				writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
					Item: &sglangapiv1.GenerateStreamItem_Frame{
						Frame: &sglangapiv1.GenerateResponse{
							MetaInfo: &sglangapiv1.GenerateMetaInfo{
								PromptTokens: 20,
								CachedTokens: 15,
								FinishReason: &sglangapiv1.FinishReason{
									Kind: &sglangapiv1.FinishReason_Length{Length: &sglangapiv1.FinishLength{Length: proto.Uint64(1)}},
								},
							},
						},
					},
				})
				w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
				return
			}

			w.WriteHeader(http.StatusOK)
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{
						Text: "Hello",
						MetaInfo: &sglangapiv1.GenerateMetaInfo{
							Id:               "s-1",
							PromptTokens:     20,
							CompletionTokens: 1,
							CachedTokens:     0,
						},
						OutputIds: &sglangapiv1.TokenIds{Ids: []int64{10}},
					},
				},
			})
			_ = http.NewResponseController(w).Flush()

			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{
						Text: "Hello world",
						MetaInfo: &sglangapiv1.GenerateMetaInfo{
							Id:               "s-1",
							PromptTokens:     20,
							CompletionTokens: 2,
							CachedTokens:     0,
							FinishReason: &sglangapiv1.FinishReason{
								Kind: &sglangapiv1.FinishReason_Stop{
									Stop: &sglangapiv1.FinishStop{
										Matched: &sglangapiv1.Matched{Value: &sglangapiv1.Matched_Str{Str: "!"}},
									},
								},
							},
						},
						OutputIds: &sglangapiv1.TokenIds{Ids: []int64{10, 11}},
					},
				},
			})
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		addr := startCoordinatorH2C(t, config.ServerConfig{}, newSGLangPDPipeline(t, gwClient), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

		resp, raw := postSGLangGenerate(t, addr, `{"text":"hi","stream":true}`)
		require.Equal(t, http.StatusOK, resp.StatusCode)
		require.Equal(t, reqcommon.MediaTypeEventStream, resp.Header.Get(reqcommon.HeaderContentType))
		require.Equal(t, "no-cache", resp.Header.Get("Cache-Control"))

		events := parseSSEEvents(t, raw)
		require.Len(t, events, 3)

		var chunk0, chunk1 map[string]any
		require.NoError(t, json.Unmarshal([]byte(events[0]), &chunk0))
		require.Equal(t, "Hello", chunk0["text"])
		require.Nil(t, chunk0["meta_info"].(map[string]any)["finish_reason"])

		require.NoError(t, json.Unmarshal([]byte(events[1]), &chunk1))
		require.Equal(t, "Hello world", chunk1["text"])
		meta1 := chunk1["meta_info"].(map[string]any)
		require.Equal(t, float64(15), meta1["cached_tokens"])
		require.Equal(t, map[string]any{"type": "stop", "matched": "!"}, meta1["finish_reason"])

		require.Equal(t, reqcommon.SSEDoneMarker, events[2])
	})

	t.Run("mid_stream_error_emits_sse_error_without_done", func(t *testing.T) {
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, ok := unmarshalGatewaySGLangReq(t, r)
			if !ok {
				return
			}
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{Text: "partial"},
				},
			})
			_ = http.NewResponseController(w).Flush()
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Error{
					Error: &sglangapiv1.GenerateStreamError{
						Error: &sglangapiv1.ErrorBody{
							Message:   "kv transfer lost",
							Code:      500,
							Type:      proto.String("RuntimeError"),
							Retryable: proto.Bool(false),
						},
					},
				},
			})
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		decode, err := steps.NewDecodeStep(gwClient, map[string]any{"kv_connector": kv.SGLang})
		require.NoError(t, err)
		addr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New([]pipeline.Step{decode}), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

		resp, raw := postSGLangGenerate(t, addr, `{"text":"hi","stream":true}`)
		require.Equal(t, http.StatusOK, resp.StatusCode)
		events := parseSSEEvents(t, raw)
		require.Len(t, events, 2)
		require.Contains(t, events[0], `"text":"partial"`)
		require.Equal(t, `{"error":{"message":"kv transfer lost","code":500,"type":"RuntimeError","retryable":false}}`, events[1])
	})

	t.Run("mid_stream_grpc_trailer_error_omits_done", func(t *testing.T) {
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, ok := unmarshalGatewaySGLangReq(t, r)
			if !ok {
				return
			}
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{Text: "first"},
				},
			})
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, strconv.Itoa(int(codes.Unavailable)))
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		decode, err := steps.NewDecodeStep(gwClient, map[string]any{"kv_connector": kv.SGLang})
		require.NoError(t, err)
		addr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New([]pipeline.Step{decode}), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

		resp, raw := postSGLangGenerate(t, addr, `{"text":"hi","stream":true}`)
		require.Equal(t, http.StatusOK, resp.StatusCode)
		events := parseSSEEvents(t, raw)
		require.Len(t, events, 1)
		require.Contains(t, events[0], `"text":"first"`)
	})

	t.Run("mid_stream_batch_error_continues_other_items_and_ends_with_done", func(t *testing.T) {
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, ok := unmarshalGatewaySGLangReq(t, r)
			if !ok {
				return
			}
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{Text: "a", Index: proto.Uint32(0)},
				},
			})
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Error{
					Error: &sglangapiv1.GenerateStreamError{
						Error: &sglangapiv1.ErrorBody{Message: "item 1 failed", Code: 400},
						Index: proto.Uint32(1),
					},
				},
			})
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{
						Text:  "ab",
						Index: proto.Uint32(0),
						MetaInfo: &sglangapiv1.GenerateMetaInfo{
							FinishReason: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}},
						},
					},
				},
			})
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		decode, err := steps.NewDecodeStep(gwClient, map[string]any{"kv_connector": kv.SGLang})
		require.NoError(t, err)
		addr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New([]pipeline.Step{decode}), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

		resp, raw := postSGLangGenerate(t, addr, `{"text":["p0","p1"],"stream":true}`)
		require.Equal(t, http.StatusOK, resp.StatusCode)
		events := parseSSEEvents(t, raw)
		require.Len(t, events, 4)
		require.Contains(t, events[0], `"text":"a"`)
		require.Equal(t, `{"error":{"message":"item 1 failed","code":400},"index":1}`, events[1])
		require.Contains(t, events[2], `"text":"ab"`)
		require.Equal(t, reqcommon.SSEDoneMarker, events[3])
	})
}

func TestSGLangHTTPGenerate_SanitizationAndValidation(t *testing.T) {
	var (
		mu          sync.Mutex
		lastDecode  *sglangapiv1.GenerateRequest
		gatewayHits atomic.Int32
	)
	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gatewayHits.Add(1)
		genReq, ok := unmarshalGatewaySGLangReq(t, r)
		if !ok {
			return
		}
		mu.Lock()
		lastDecode = proto.Clone(genReq).(*sglangapiv1.GenerateRequest)
		mu.Unlock()
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.WriteHeader(http.StatusOK)
		writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
			Item: &sglangapiv1.GenerateStreamItem_Frame{
				Frame: &sglangapiv1.GenerateResponse{Text: "ok"},
			},
		})
		w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	decode, err := steps.NewDecodeStep(gwClient, map[string]any{"kv_connector": kv.SGLang})
	require.NoError(t, err)
	addr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New([]pipeline.Step{decode}), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

	t.Run("strips_bootstrap_dp_and_transfer_params_preserving_int64_seed", func(t *testing.T) {
		body := `{
			"text": "hello",
			"kv_transfer_params": {"remote_host": "10.9.9.9"},
			"ec_transfer_params": {"h": "x"},
			"bootstrap_host": "10.8.8.8",
			"bootstrap_port": 7777,
			"bootstrap_room": 123456,
			"routed_dp_rank": 3,
			"disagg_prefill_dp_rank": 4,
			"unknown_top_level_python_field": true,
			"sampling_params": {
				"sampling_seed": 9007199254740993
			}
		}`
		resp, _ := postSGLangGenerate(t, addr, body)
		require.Equal(t, http.StatusOK, resp.StatusCode)

		mu.Lock()
		req := lastDecode
		mu.Unlock()
		require.NotNil(t, req)
		require.Nil(t, req.BootstrapHost)
		require.Nil(t, req.BootstrapPort)
		require.Nil(t, req.BootstrapRoom)
		require.Nil(t, req.RoutedDpRank)
		require.Nil(t, req.DisaggPrefillDpRank)
		require.Equal(t, int64(9007199254740993), req.GetSamplingParams().GetOne().GetSamplingSeed())
	})

	badInputs := []struct {
		name    string
		body    string
		wantSub string
	}{
		{name: "invalid_json", body: `{"text":`, wantSub: "invalid JSON"},
		{name: "missing_prompt", body: `{"stream":false}`, wantSub: "text or input_ids is required"},
		{name: "both_text_and_input_ids", body: `{"text":"a","input_ids":[1]}`, wantSub: "cannot specify both text and input_ids"},
		{name: "empty_input_ids", body: `{"input_ids":[]}`, wantSub: "input_ids cannot be empty"},
		{name: "empty_text_batch", body: `{"text":[]}`, wantSub: "text batch cannot be empty"},
		{name: "empty_input_ids_batch_item", body: `{"input_ids":[[1],[]]}`, wantSub: "input_ids batch item cannot be empty"},
		{name: "unknown_sampling_param", body: `{"text":"a","sampling_params":{"bogus":1}}`, wantSub: `unknown field "bogus"`},
		{name: "unknown_watermark_field", body: `{"text":"a","sampling_params":{"watermark":{"extra":1}}}`, wantSub: `unknown field "extra"`},
		{name: "unknown_media_ref_field", body: `{"text":"a","image_data":{"url":"u","extra":1}}`, wantSub: `unknown field "extra"`},
		{name: "bad_logit_bias_key", body: `{"text":"a","sampling_params":{"logit_bias":{"not_int":1}}}`, wantSub: "expected integer string key"},
		{name: "null_non_optional_scalar", body: `{"text":"a","return_prompt_token_ids":null}`, wantSub: "null is not allowed"},
		{name: "non_bool_stream", body: `{"text":"a","stream":"yes"}`, wantSub: "stream must be a boolean"},
	}

	hitsBefore := gatewayHits.Load()
	for _, tc := range badInputs {
		t.Run("rejects_"+tc.name, func(t *testing.T) {
			resp, raw := postSGLangGenerate(t, addr, tc.body)
			require.Equal(t, http.StatusBadRequest, resp.StatusCode)
			var errResp reqcommon.OpenAIErrorResponse
			require.NoError(t, json.Unmarshal(raw, &errResp))
			require.Contains(t, errResp.Error.Message, tc.wantSub)
		})
	}
	require.Equal(t, hitsBefore, gatewayHits.Load(), "rejected requests must not reach gateway")
}

func TestSGLangHTTPGenerate_ErrorAndStatusMapping(t *testing.T) {
	t.Run("decode_grpc_status_codes_and_stream_errors", func(t *testing.T) {
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			genReq, ok := unmarshalGatewaySGLangReq(t, r)
			if !ok {
				return
			}
			mode := genReq.GetText().GetOne()
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)

			switch mode {
			case "invalid_arg":
				grpcframe.WriteError(w, codes.InvalidArgument, "bad arg")
			case "unauthenticated":
				grpcframe.WriteError(w, codes.Unauthenticated, "no auth")
			case "permission_denied":
				grpcframe.WriteError(w, codes.PermissionDenied, "denied")
			case "not_found":
				grpcframe.WriteError(w, codes.NotFound, "missing")
			case "rate_limited":
				grpcframe.WriteError(w, codes.ResourceExhausted, "busy")
			case "deadline":
				grpcframe.WriteError(w, codes.DeadlineExceeded, "slow")
			case "unavailable":
				grpcframe.WriteError(w, codes.Unavailable, "down")
			case "internal":
				grpcframe.WriteError(w, codes.Internal, "secret stacktrace")
			case "missing_grpc_status":
				w.WriteHeader(http.StatusOK)
			case "empty_ok_unary":
				w.WriteHeader(http.StatusOK)
				w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
			case "stream_err_400":
				w.WriteHeader(http.StatusOK)
				writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
					Item: &sglangapiv1.GenerateStreamItem_Error{
						Error: &sglangapiv1.GenerateStreamError{
							Error: &sglangapiv1.ErrorBody{Message: "prompt exceeds context window", Code: 400},
						},
					},
				})
				w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
			case "stream_err_500":
				w.WriteHeader(http.StatusOK)
				writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
					Item: &sglangapiv1.GenerateStreamItem_Error{
						Error: &sglangapiv1.GenerateStreamError{
							Error: &sglangapiv1.ErrorBody{Message: "internal cuda oom details", Code: 500},
						},
					},
				})
				w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
			default:
				w.WriteHeader(http.StatusBadGateway)
			}
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		decode, err := steps.NewDecodeStep(gwClient, map[string]any{"kv_connector": kv.SGLang})
		require.NoError(t, err)
		addr := startCoordinatorH2C(t, config.ServerConfig{}, pipeline.New([]pipeline.Step{decode}), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

		cases := []struct {
			mode       string
			stream     bool
			wantStatus int
			wantSub    string
			forbidSub  string
		}{
			{mode: "invalid_arg", wantStatus: http.StatusBadRequest},
			{mode: "unauthenticated", wantStatus: http.StatusUnauthorized},
			{mode: "permission_denied", wantStatus: http.StatusForbidden},
			{mode: "not_found", wantStatus: http.StatusNotFound},
			{mode: "rate_limited", wantStatus: http.StatusTooManyRequests},
			{mode: "deadline", wantStatus: http.StatusBadGateway},
			{mode: "unavailable", wantStatus: http.StatusBadGateway},
			{mode: "internal", wantStatus: http.StatusBadGateway, forbidSub: "secret stacktrace"},
			{mode: "missing_grpc_status", wantStatus: http.StatusBadGateway},
			{mode: "empty_ok_unary", wantStatus: http.StatusBadGateway},
			{mode: "stream_err_400", wantStatus: http.StatusBadRequest, wantSub: "prompt exceeds context window"},
			{mode: "stream_err_400", stream: true, wantStatus: http.StatusBadRequest, wantSub: "prompt exceeds context window"},
			{mode: "stream_err_500", wantStatus: http.StatusBadGateway, forbidSub: "internal cuda oom details"},
			{mode: "stream_err_500", stream: true, wantStatus: http.StatusBadGateway, forbidSub: "internal cuda oom details"},
		}
		for _, tc := range cases {
			name := tc.mode
			if tc.stream {
				name += "_stream"
			}
			t.Run(name, func(t *testing.T) {
				body := `{"text":"` + tc.mode + `","stream":` + strconv.FormatBool(tc.stream) + `}`
				resp, raw := postSGLangGenerate(t, addr, body)
				require.Equal(t, tc.wantStatus, resp.StatusCode)
				require.Equal(t, reqcommon.ContentTypeJSON, resp.Header.Get(reqcommon.HeaderContentType))
				require.Empty(t, resp.Header.Get(grpcframe.HeaderStatus), "HTTP error must not emit raw grpc-status header")
				if tc.wantSub != "" {
					require.Contains(t, string(raw), tc.wantSub)
				}
				if tc.forbidSub != "" {
					require.NotContains(t, string(raw), tc.forbidSub)
				}
			})
		}
	})

	t.Run("prefill_stream_failure_maps_to_http_error", func(t *testing.T) {
		for _, tc := range []struct {
			name       string
			errCode    uint32
			wantStatus int
		}{
			{name: "prefill_400", errCode: 400, wantStatus: http.StatusBadRequest},
			{name: "prefill_500", errCode: 500, wantStatus: http.StatusBadGateway},
		} {
			t.Run(tc.name, func(t *testing.T) {
				decodeStarted := make(chan struct{})
				gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					_, ok := unmarshalGatewaySGLangReq(t, r)
					if !ok {
						return
					}
					w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
					if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
						w.Header().Set(routing.PrefillEndpointHeader, "10.0.0.3:30000")
						w.WriteHeader(http.StatusOK)
						_ = http.NewResponseController(w).Flush()
						<-decodeStarted
						writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
							Item: &sglangapiv1.GenerateStreamItem_Error{
								Error: &sglangapiv1.GenerateStreamError{
									Error: &sglangapiv1.ErrorBody{Message: "prefill failed", Code: tc.errCode, Retryable: proto.Bool(false)},
								},
							},
						})
						w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
						return
					}
					close(decodeStarted)
					<-r.Context().Done()
				}))

				gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
				addr := startCoordinatorH2C(t, config.ServerConfig{}, newSGLangPDPipeline(t, gwClient), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

				resp, _ := postSGLangGenerate(t, addr, `{"text":"hi","stream":false}`)
				require.Equal(t, tc.wantStatus, resp.StatusCode)
				require.Equal(t, reqcommon.ContentTypeJSON, resp.Header.Get(reqcommon.HeaderContentType))
				require.Empty(t, resp.Header.Get(grpcframe.HeaderStatus))
			})
		}
	})
}

func TestSGLangHTTPGenerate_ClientCancellationCancelsPrefillAndDecode(t *testing.T) {
	prefillCanceled := make(chan struct{})
	decodeCanceled := make(chan struct{})

	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, ok := unmarshalGatewaySGLangReq(t, r)
		if !ok {
			return
		}
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
			w.Header().Set(routing.PrefillEndpointHeader, "10.0.0.4:30000")
			w.WriteHeader(http.StatusOK)
			_ = http.NewResponseController(w).Flush()
			<-r.Context().Done()
			close(prefillCanceled)
			return
		}

		w.WriteHeader(http.StatusOK)
		writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
			Item: &sglangapiv1.GenerateStreamItem_Frame{
				Frame: &sglangapiv1.GenerateResponse{Text: "first"},
			},
		})
		_ = http.NewResponseController(w).Flush()
		<-r.Context().Done()
		close(decodeCanceled)
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	addr := startCoordinatorH2C(t, config.ServerConfig{}, newSGLangPDPipeline(t, gwClient), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

	reqCtx, cancel := context.WithCancel(testCtx(t))
	defer cancel()
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, "http://"+addr+reqcommon.PathSGLangGenerate, strings.NewReader(`{"text":"hi","stream":true}`))
	require.NoError(t, err)
	req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)

	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	defer func() { _ = resp.Body.Close() }()
	require.Equal(t, http.StatusOK, resp.StatusCode)

	scanner := bufio.NewScanner(resp.Body)
	require.True(t, scanner.Scan(), "expected first SSE line before cancel")
	require.Contains(t, scanner.Text(), `"text":"first"`)

	cancel()
	_ = resp.Body.Close()

	select {
	case <-prefillCanceled:
	case <-testCtx(t).Done():
		t.Fatal("timed out waiting for prefill worker cancellation")
	}
	select {
	case <-decodeCanceled:
	case <-testCtx(t).Done():
		t.Fatal("timed out waiting for decode worker cancellation")
	}
}

func TestSGLangHTTPGenerate_MaxStepReruns(t *testing.T) {
	newRerunPipeline := func(t *testing.T, gwClient *gateway.Client, maxReruns int) *pipeline.Pipeline {
		t.Helper()
		prefill, err := steps.NewPrefillStep(gwClient, map[string]any{"kv_connector": kv.SGLang})
		require.NoError(t, err)
		decode, err := steps.NewDecodeStep(gwClient, map[string]any{"kv_connector": kv.SGLang})
		require.NoError(t, err)
		p := pipeline.New([]pipeline.Step{prefill, decode})
		p.SetMaxStepReruns(maxReruns)
		return p
	}

	t.Run("decode_retryable_error_reruns_prefill_and_decode_unary_and_stream", func(t *testing.T) {
		for _, stream := range []bool{false, true} {
			name := "unary"
			if stream {
				name = "stream"
			}
			t.Run(name, func(t *testing.T) {
				var (
					mu           sync.Mutex
					prefillRooms []int64
					decodeRooms  []int64
				)
				gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					genReq, ok := unmarshalGatewaySGLangReq(t, r)
					if !ok {
						return
					}
					room := genReq.GetBootstrapRoom().GetOne().GetValue()
					w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)

					if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
						mu.Lock()
						prefillRooms = append(prefillRooms, room)
						mu.Unlock()
						w.Header().Set(routing.PrefillEndpointHeader, "10.0.0.5:30000")
						w.WriteHeader(http.StatusOK)
						_ = http.NewResponseController(w).Flush()
						writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
							Item: &sglangapiv1.GenerateStreamItem_Frame{
								Frame: &sglangapiv1.GenerateResponse{
									MetaInfo: &sglangapiv1.GenerateMetaInfo{
										PromptTokens: 10,
										CachedTokens: 6,
										FinishReason: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Length{Length: &sglangapiv1.FinishLength{Length: proto.Uint64(1)}}},
									},
								},
							},
						})
						w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
						return
					}

					mu.Lock()
					decodeRooms = append(decodeRooms, room)
					attempt := len(decodeRooms)
					mu.Unlock()

					w.WriteHeader(http.StatusOK)
					if attempt == 1 {
						writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
							Item: &sglangapiv1.GenerateStreamItem_Error{
								Error: &sglangapiv1.GenerateStreamError{
									Error: &sglangapiv1.ErrorBody{Message: "bootstrap timeout", Code: 503, Retryable: proto.Bool(true)},
								},
							},
						})
						w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
						return
					}
					writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
						Item: &sglangapiv1.GenerateStreamItem_Frame{
							Frame: &sglangapiv1.GenerateResponse{
								Text: "recovered",
								MetaInfo: &sglangapiv1.GenerateMetaInfo{
									PromptTokens:     10,
									CompletionTokens: 1,
									FinishReason:     &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}},
								},
							},
						},
					})
					w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
				}))

				gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
				addr := startCoordinatorH2C(t, config.ServerConfig{}, newRerunPipeline(t, gwClient, 1), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

				resp, raw := postSGLangGenerate(t, addr, `{"text":"hi","stream":`+strconv.FormatBool(stream)+`}`)
				require.Equal(t, http.StatusOK, resp.StatusCode)
				require.Contains(t, string(raw), `"text":"recovered"`)
				require.Contains(t, string(raw), `"cached_tokens":6`)
				if stream {
					require.Contains(t, string(raw), reqcommon.SSEDone+"\n\n")
				}

				mu.Lock()
				defer mu.Unlock()
				require.Len(t, prefillRooms, 2)
				require.Len(t, decodeRooms, 2)
				require.Equal(t, prefillRooms[0], decodeRooms[0])
				require.Equal(t, prefillRooms[1], decodeRooms[1])
				require.NotEqual(t, prefillRooms[0], prefillRooms[1], "rerun must allocate a fresh bootstrap_room")
			})
		}
	})

	t.Run("prefill_retryable_error_reruns_and_succeeds", func(t *testing.T) {
		var (
			prefillAttempts atomic.Int32
			decodeAttempt1  = make(chan struct{})
		)
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, ok := unmarshalGatewaySGLangReq(t, r)
			if !ok {
				return
			}
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
				attempt := prefillAttempts.Add(1)
				w.Header().Set(routing.PrefillEndpointHeader, "10.0.0.6:30000")
				w.WriteHeader(http.StatusOK)
				_ = http.NewResponseController(w).Flush()
				if attempt == 1 {
					<-decodeAttempt1
					writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
						Item: &sglangapiv1.GenerateStreamItem_Error{
							Error: &sglangapiv1.GenerateStreamError{
								Error: &sglangapiv1.ErrorBody{Message: "transient prefill error", Code: 503, Retryable: proto.Bool(true)},
							},
						},
					})
					w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
					return
				}
				writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
					Item: &sglangapiv1.GenerateStreamItem_Frame{
						Frame: &sglangapiv1.GenerateResponse{
							MetaInfo: &sglangapiv1.GenerateMetaInfo{
								PromptTokens: 8,
								CachedTokens: 4,
								FinishReason: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Length{Length: &sglangapiv1.FinishLength{Length: proto.Uint64(1)}}},
							},
						},
					},
				})
				w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
				return
			}

			if prefillAttempts.Load() == 1 {
				close(decodeAttempt1)
				<-r.Context().Done()
				return
			}
			w.WriteHeader(http.StatusOK)
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Frame{
					Frame: &sglangapiv1.GenerateResponse{
						Text: "prefill-recovered",
						MetaInfo: &sglangapiv1.GenerateMetaInfo{
							PromptTokens:     8,
							CompletionTokens: 1,
							FinishReason:     &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}},
						},
					},
				},
			})
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		addr := startCoordinatorH2C(t, config.ServerConfig{}, newRerunPipeline(t, gwClient, 1), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

		resp, raw := postSGLangGenerate(t, addr, `{"text":"hi","stream":false}`)
		require.Equal(t, http.StatusOK, resp.StatusCode)
		require.Contains(t, string(raw), `"text":"prefill-recovered"`)
		require.Contains(t, string(raw), `"cached_tokens":4`)
		require.Equal(t, int32(2), prefillAttempts.Load())
	})

	t.Run("exhausted_reruns_returns_502", func(t *testing.T) {
		var attempts atomic.Int32
		gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, ok := unmarshalGatewaySGLangReq(t, r)
			if !ok {
				return
			}
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
				w.Header().Set(routing.PrefillEndpointHeader, "10.0.0.7:30000")
				w.WriteHeader(http.StatusOK)
				_ = http.NewResponseController(w).Flush()
				<-r.Context().Done()
				return
			}
			attempts.Add(1)
			w.WriteHeader(http.StatusOK)
			writeGatewaySGLangFrame(t, w, &sglangapiv1.GenerateStreamItem{
				Item: &sglangapiv1.GenerateStreamItem_Error{
					Error: &sglangapiv1.GenerateStreamError{
						Error: &sglangapiv1.ErrorBody{Message: "still failing", Code: 503, Retryable: proto.Bool(true)},
					},
				},
			})
			w.Header().Set(http.TrailerPrefix+grpcframe.HeaderStatus, grpcframe.StatusOK)
		}))

		gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
		addr := startCoordinatorH2C(t, config.ServerConfig{}, newRerunPipeline(t, gwClient, 1), gwClient, server.WithWorkerProtocol(config.WorkerProtocolGRPC))

		resp, _ := postSGLangGenerate(t, addr, `{"text":"hi","stream":false}`)
		require.Equal(t, http.StatusBadGateway, resp.StatusCode)
		require.Equal(t, int32(2), attempts.Load())
	})
}

func TestSGLangHTTPGenerate_DefaultWorkerProtocolHTTPPassthrough(t *testing.T) {
	var (
		mu         sync.Mutex
		gotPath    string
		gotBody    string
		gotProfile string
	)
	gw := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		gotPath = r.URL.Path
		gotBody = string(raw)
		gotProfile = r.Header.Get(reqcommon.EPPProfileHeaderKey)
		mu.Unlock()
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"text":"passthrough-ok"}`))
	}))

	gwClient := gateway.New(config.GatewayConfig{Address: gw.URL})
	// Default worker_protocol is "http".
	addr := startCoordinatorH2C(t, config.ServerConfig{}, newSGLangPDPipeline(t, gwClient), gwClient)

	resp, raw := postSGLangGenerate(t, addr, `{"text":"hi"}`)
	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, `{"text":"passthrough-ok"}`, string(raw))

	mu.Lock()
	defer mu.Unlock()
	require.Equal(t, reqcommon.PathSGLangGenerate, gotPath)
	require.Equal(t, `{"text":"hi"}`, gotBody)
	require.Equal(t, gateway.PhaseDecode, gotProfile)
}

func parseSSEEvents(t *testing.T, raw []byte) []string {
	t.Helper()
	var events []string
	for block := range bytes.SplitSeq(raw, []byte("\n\n")) {
		trimmed := bytes.TrimSpace(block)
		if len(trimmed) == 0 {
			continue
		}
		line := string(trimmed)
		require.True(t, strings.HasPrefix(line, reqcommon.SSEDataPrefix), "unexpected SSE line %q", line)
		events = append(events, strings.TrimPrefix(line, reqcommon.SSEDataPrefix))
	}
	return events
}
