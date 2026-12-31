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

package engine

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/go-cmp/cmp"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	uberzap "go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"google.golang.org/protobuf/proto"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"
	crzap "sigs.k8s.io/controller-runtime/pkg/log/zap"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanggrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

const (
	respBodyFixture = `
	{
		"id": "cmpl-573498d260f2423f9e42817bbba3743a",
		"object": "text_completion",
		"created": 1732563765,
		"model": "Qwen/Qwen3-32B",
		"choices": [
			{
				"index": 0,
				"text": " Chronicle\nThe San Francisco Chronicle has a new book review section, and it's a good one. The reviews are short, but they're well-written and well-informed. The Chronicle's book review section is a good place to start if you're looking for a good book review.\nThe Chronicle's book review section is a good place to start if you're looking for a good book review. The Chronicle's book review section",
				"logprobs": null,
				"finish_reason": "length",
				"stop_reason": null,
				"prompt_logprobs": null
			}
		],
		"usage": {
			"prompt_tokens": 11,
			"total_tokens": 111,
			"completion_tokens": 100
		}
	}
	`

	respBodyWithoutUsage = `
	{
		"id": "cmpl-573498d260f2423f9e42817bbba3743a",
		"object": "text_completion",
		"created": 1732563765,
		"model": "Qwen/Qwen3-32B",
		"choices": [
			{
				"index": 0,
				"text": " Chronicle\nThe San Francisco Chronicle has a new book review section, and it's a good one. The reviews are short, but they're well-written and well-informed. The Chronicle's book review section is a good place to start if you're looking for a good book review.\nThe Chronicle's book review section is a good place to start if you're looking for a good book review. The Chronicle's book review section",
				"logprobs": null,
				"finish_reason": "length",
				"stop_reason": null,
				"prompt_logprobs": null
			}
		]
	}
	`

	respBodyInvalidJSON = `
	{
		"id": "cmpl-573498d260f2423f9e42817bbba3743a",
		"object": "text_completion",
		"created": 1732563765,
		"model": "Qwen/Qwen3-32B",
		"choices": [
			{
				"invalid json"
			}
		]
	}
	`

	//#nosec G101 -- JSON response body fixture, not a credential
	respBodyWithCachedTokens = `
	{
		"id": "cmpl-573498d260f2423f9e42817bbba3743a",
		"object": "text_completion",
		"created": 1732563765,
		"model": "Qwen/Qwen3-32B",
		"choices": [
			{
				"index": 0,
				"text": " Chronicle\nThe San Francisco Chronicle has a new book review section, and it's a good one. The reviews are short, but they're well-written and well-informed. The Chronicle's book review section is a good place to start if you're looking for a good book review.\nThe Chronicle's book review section is a good place to start if you're looking for a good book review. The Chronicle's book review section",
				"logprobs": null,
				"finish_reason": "length",
				"stop_reason": null,
				"prompt_logprobs": null
			}
		],
		"usage": {
			"prompt_tokens": 11,
			"total_tokens": 111,
			"completion_tokens": 100,
			"prompt_tokens_details": {
				"cached_tokens": 10
			}
		}
	}
	`

	respStreamingBodyWithoutUsage = `data: {"id":"cmpl-41764c93-f9d2-4f31-be08-3ba04fa25394","object":"text_completion","created":1740002445,"model":"food-review-0","choices":[],"usage":null}
	`

	respStreamingBodyWithUsage = `data: {"id":"cmpl-41764c93-f9d2-4f31-be08-3ba04fa25394","object":"text_completion","created":1740002445,"model":"food-review-0","choices":[],"usage":{"prompt_tokens":7,"total_tokens":17,"completion_tokens":10}}
data: [DONE]
	`
	//#nosec G101 -- JSON response body fixture, not a credential
	respStreamingBodyWithUsageAndCachedTokens = `data: {"id":"cmpl-41764c93-f9d2-4f31-be08-3ba04fa25394","object":"text_completion","created":1740002445,"model":"food-review-0","choices":[],"usage":{"prompt_tokens":7,"total_tokens":17,"completion_tokens":10,"prompt_tokens_details":{"cached_tokens":5}}}
data: [DONE]
	`
)

type recordingSessionDirector struct {
	noopDirector
	bodyCalls []bool
}

func (d *recordingSessionDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	d.bodyCalls = append(d.bodyCalls, endOfStream)
	return reqCtx
}

func findHistogramMetric(t *testing.T, name string, labels map[string]string) *dto.Histogram {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, metric := range family.GetMetric() {
			if metricHasLabels(metric, labels) {
				return metric.GetHistogram()
			}
		}
	}
	t.Fatalf("metric %q with labels %v not found", name, labels)
	return nil
}

func histogramSampleCount(t *testing.T, name string, labels map[string]string) uint64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != name {
			continue
		}
		for _, metric := range family.GetMetric() {
			if metricHasLabels(metric, labels) {
				return metric.GetHistogram().GetSampleCount()
			}
		}
	}
	return 0
}

func metricHasLabels(metric *dto.Metric, labels map[string]string) bool {
	got := make(map[string]string, len(metric.GetLabel()))
	for _, label := range metric.GetLabel() {
		got[label.GetName()] = label.GetValue()
	}
	for key, want := range labels {
		if got[key] != want {
			return false
		}
	}
	return true
}

func TestSessionHandleResponseBody(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(t.Context())

	tests := []struct {
		name string
		body []byte
		want fwkrequest.Usage
	}{
		{
			name: "success",
			body: []byte(respBodyFixture),
			want: fwkrequest.Usage{
				PromptTokens:     11,
				TotalTokens:      111,
				CompletionTokens: 100,
			},
		},
		{
			name: "success_with_cached_tokens",
			body: []byte(respBodyWithCachedTokens),
			want: fwkrequest.Usage{
				PromptTokens:     11,
				TotalTokens:      111,
				CompletionTokens: 100,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{
					CachedTokens: 10,
				},
			},
		},
		{
			name: "body_without_usage",
			body: []byte(respBodyWithoutUsage),
			want: fwkrequest.Usage{},
		},
		{
			name: "invalid_json_body",
			body: []byte(respBodyInvalidJSON),
			want: fwkrequest.Usage{},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			sess := NewSession(ctx, SessionDeps{
				ParserRegistry: newTestParserRegistry(),
				Director:       &noopDirector{},
			})
			sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
			sess.OnResponseBodyChunk(ctx, test.body, true)
			if diff := cmp.Diff(test.want, sess.Usage); diff != "" {
				t.Errorf("Usage mismatch (-want, +got): %v", diff)
			}
		})
	}
}

func TestSessionHandleStreamedResponseBody(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	tests := []struct {
		name string
		body []byte
		want fwkrequest.Usage
	}{
		{
			name: "streaming_without_usage",
			body: []byte(respStreamingBodyWithoutUsage),
		},
		{
			name: "streaming_with_usage",
			body: []byte(respStreamingBodyWithUsage),
			want: fwkrequest.Usage{
				PromptTokens:     7,
				TotalTokens:      17,
				CompletionTokens: 10,
			},
		},
		{
			name: "streaming_with_usage_and_cached_tokens",
			body: []byte(respStreamingBodyWithUsageAndCachedTokens),
			want: fwkrequest.Usage{
				PromptTokens:     7,
				TotalTokens:      17,
				CompletionTokens: 10,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{
					CachedTokens: 5,
				},
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			sess := NewSession(ctx, SessionDeps{
				ParserRegistry: newTestParserRegistry(),
				Director:       &noopDirector{},
			})
			sess.ModelServerStreaming = true
			sess.Response.Headers = map[string]string{"content-type": "text/event-stream; charset=utf-8"}
			sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

			sess.OnResponseBodyChunk(ctx, test.body, true)
			if diff := cmp.Diff(test.want, sess.Usage); diff != "" {
				t.Errorf("Usage mismatch (-want, +got): %v", diff)
			}
		})
	}
}

func TestSessionHandleResponseBody_WithoutSchedulingRequest(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	timeBaseline := time.Now()
	sess := NewSession(ctx, SessionDeps{
		ParserRegistry: newTestParserRegistry(),
		Director:       &noopDirector{},
	})
	sess.IncomingModelName = "incoming-model"
	sess.TargetModelName = "target-model"
	sess.Priority = 3
	sess.RequestReceivedTimestamp = timeBaseline
	sess.ResponseCompleteTimestamp = timeBaseline.Add(time.Second)
	sess.Response.Headers = map[string]string{}

	require.NotPanics(t, func() {
		sess.handleResponseBody(ctx, []byte(respBodyFixture), true)
	})

	histogram := findHistogramMetric(t, "llm_d_epp_request_ntpot_seconds", map[string]string{
		"model_name":        "incoming-model",
		"target_model_name": "target-model",
		"fairness_id":       reqcommon.DefaultFairnessID,
		"priority":          "3",
	})
	require.Equal(t, uint64(1), histogram.GetSampleCount())
}

func TestSessionHandleResponseMetricsByAPISurface(t *testing.T) {
	for _, apiType := range []reqcommon.APIType{reqcommon.APITypeMessages, reqcommon.APITypeChatCompletions} {
		for _, mode := range []string{"json", "streaming", "interrupted"} {
			t.Run(apiType.String()+"_"+mode, func(t *testing.T) {
				eppmetrics.Register()
				eppmetrics.Reset()
				t.Cleanup(eppmetrics.Reset)
				streaming := mode != "json"
				complete := mode != "interrupted"
				contentType := reqcommon.ContentTypeJSON
				chunks := [][]byte{[]byte(`{"content":[{"type":"text","text":"hi"}],"usage":{"input_tokens":2,"output_tokens":3,"cache_read_input_tokens":1}}`)}
				if apiType == reqcommon.APITypeChatCompletions {
					chunks = [][]byte{[]byte(`{"choices":[{"message":{"content":"hi"}}],"usage":{"prompt_tokens":3,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":1}}}`)}
				}
				if streaming {
					contentType = reqcommon.MediaTypeEventStream
					if apiType == reqcommon.APITypeMessages {
						chunks = [][]byte{
							[]byte("event: message_start\ndata: " + `{"type":"message_start","message":{"usage":{"input_tokens":2,"cache_read_input_tokens":1}}}` + "\n\n"),
							[]byte("event: message_delta\ndata: " + `{"type":"message_delta","usage":{"output_tokens":3}}` + "\n\n"),
							[]byte("event: message_stop\ndata: " + `{"type":"message_stop"}` + "\n\n"),
						}
					} else {
						chunks = [][]byte{
							[]byte("data: " + `{"choices":[{"delta":{"content":"hi"}}]}` + "\n\n"),
							[]byte("data: " + `{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":1}}}` + "\n\n"),
							[]byte("data: [DONE]\n\n"),
						}
					}
				}
				ctx := logutil.NewTestLoggerIntoContext(t.Context())
				sess := NewSession(ctx, SessionDeps{
					Director: &noopDirector{},
					ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{
						openai.NewOpenAIParser(), anthropic.NewAnthropicParser(),
					}, logr.Discard()),
				})
				sess.IncomingModelName = "model"
				sess.TargetModelName = "model"
				sess.RequestReceivedTimestamp = time.Now().Add(-time.Second)
				sess.ModelServerStreaming = streaming
				sess.Request.Headers = map[string]string{":path": apiType.Path()}
				sess.Response.Headers = map[string]string{reqcommon.HeaderContentType: contentType}

				size := 0
				for i, chunk := range chunks {
					last := complete && i == len(chunks)-1
					if last {
						sess.ResponseCompleteTimestamp = time.Now()
					}
					sess.handleResponseBody(ctx, chunk, last)
					size += len(chunk)
				}
				labels := map[string]string{"api_surface": apiType.String()}
				for name, sum := range map[string]float64{
					"llm_d_epp_request_input_tokens": 3, "llm_d_epp_request_output_tokens": 3,
					"llm_d_epp_request_cached_tokens": 1, "llm_d_epp_response_size_bytes": float64(size),
				} {
					if complete {
						histogram := findHistogramMetric(t, name, labels)
						require.Equal(t, uint64(1), histogram.GetSampleCount(), name)
						require.Equal(t, sum, histogram.GetSampleSum(), name)
					} else {
						require.Zero(t, histogramSampleCount(t, name, labels), name)
					}
				}
				wantCount := uint64(0)
				if complete {
					wantCount = 1
				}
				for _, name := range []string{"llm_d_epp_request_ntpot_seconds", "llm_d_epp_request_ttft_seconds"} {
					require.Equal(t, wantCount, histogramSampleCount(t, name, labels), name)
				}
				if !streaming {
					wantCount = 0
				}
				require.Equal(t, wantCount, histogramSampleCount(t, "llm_d_epp_request_streaming_tpot_seconds", labels))
				wantITL := uint64(0)
				if streaming {
					wantITL = uint64(len(chunks) - 1)
				}
				require.Equal(t, wantITL, histogramSampleCount(t, "llm_d_epp_request_streaming_itl_seconds", labels))
			})
		}
	}
}

func TestSessionHandleResponseBody_ModelStreamingTokenAccumulation(t *testing.T) {
	t.Parallel()

	type chunkStream struct {
		body        []byte
		endOfStream bool
	}

	tests := []struct {
		name      string
		chunks    []chunkStream
		wantUsage fwkrequest.Usage
	}{
		{
			name: "usage_and_done_in_same_chunk",
			chunks: []chunkStream{
				{body: []byte(`data: {"usage":{"prompt_tokens":5,"completion_tokens":10,"total_tokens":15}}` + "\n" + `data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "usage_in_chunk1_done_in_chunk2",
			chunks: []chunkStream{
				{body: []byte(`data: {"usage":{"prompt_tokens":5,"completion_tokens":10,"total_tokens":15}}` + "\n"), endOfStream: false},
				{body: []byte(`data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "fragmented_content_usage_done",
			chunks: []chunkStream{
				{body: []byte(`data: {"choices":[{"text":"Hello"}]}` + "\n"), endOfStream: false},
				{body: []byte(`data: {"usage":{"prompt_tokens":5,"completion_tokens":10,"total_tokens":15}}` + "\n"), endOfStream: false},
				{body: []byte(`data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "split_mid_event_usage_line",
			chunks: []chunkStream{
				{body: []byte(`data: {"choices":[{"text":"Hello"}]}` + "\n" + `data: {"usage":{"prompt_tok`), endOfStream: false},
				{body: []byte(`ens":5,"completion_tokens":10,"total_tokens":15}}` + "\n"), endOfStream: false},
				{body: []byte(`data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "split_mid_event_ends_without_newline",
			chunks: []chunkStream{
				{body: []byte(`data: {"usage":{"prompt_tokens":5,`), endOfStream: false},
				{body: []byte(`"completion_tokens":10,"total_tokens":15}}`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "no_usage_data",
			chunks: []chunkStream{
				{body: []byte(`data: {"choices":[{"text":"Hello"}]}` + "\n"), endOfStream: false},
				{body: []byte(`data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{},
		},
		{
			name: "cached_tokens_only_on_second_usage_chunk",
			chunks: []chunkStream{
				{body: []byte(`data: {"usage":{"prompt_tokens":100,"completion_tokens":1,"total_tokens":101,"prompt_tokens_details":null}}` + "\n"), endOfStream: false},
				{body: []byte(`data: {"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":64}}}` + "\n" + `data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{
				PromptTokens:       100,
				CompletionTokens:   10,
				TotalTokens:        110,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 64},
			},
		},
		{
			name: "cached_tokens_only_on_first_usage_chunk",
			chunks: []chunkStream{
				{body: []byte(`data: {"usage":{"prompt_tokens":100,"completion_tokens":1,"total_tokens":101,"prompt_tokens_details":{"cached_tokens":64}}}` + "\n"), endOfStream: false},
				{body: []byte(`data: {"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":0}}}` + "\n" + `data: [DONE]`), endOfStream: true},
			},
			wantUsage: fwkrequest.Usage{
				PromptTokens:       100,
				CompletionTokens:   10,
				TotalTokens:        110,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 64},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{
				ParserRegistry: newTestParserRegistry(),
				Director:       &noopDirector{},
			})
			sess.ModelServerStreaming = true
			sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}
			sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

			for _, chunk := range tc.chunks {
				sess.OnResponseBodyChunk(ctx, chunk.body, chunk.endOfStream)
			}
			assert.Equal(t, tc.wantUsage, sess.Usage)
		})
	}
}

func TestSessionHandleResponseBody_BatchPrefill(t *testing.T) {
	t.Parallel()
	parser := openai.NewOpenAIParser()
	result, err := parser.ParseRequest(t.Context(), []byte(`{"prompt":["x","y"],"stream":true,"n":2}`), map[string]string{":path": "/v1/completions"})
	require.NoError(t, err)

	sess := NewSession(t.Context(), SessionDeps{Director: &recordingSessionDirector{}})
	sess.Parser = parser
	sess.ModelServerStreaming = true
	sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}
	sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
	sess.ObserveBatchPrefill = result.ObserveBatchPrefill

	for _, tc := range []struct {
		chunk    string
		progress fwkrh.BatchPrefillProgress
	}{
		{"data: {\"choices\":[{\"index\":1,\"text\":\"a\"}]}\n\n", fwkrh.BatchPrefillPending},
		{"data: {\"choices\":[{\"index\":0,\"text\":\"b\"}]}\n\ndata: {\"cho", fwkrh.BatchPrefillPending},
		{"ices\":[{\"index\":2,\"text\":\"c\"}]}\r\n\r\n", fwkrh.BatchPrefillDone},
		{"data: {\"choices\":[{\"index\":3,\"text\":\"d\"}]}\n\n", fwkrh.BatchPrefillReported},
	} {
		sess.OnResponseBodyChunk(t.Context(), []byte(tc.chunk), false)
		require.Equal(t, tc.progress, sess.TakeBatchPrefillProgress(false))
	}
	require.Nil(t, sess.ObserveBatchPrefill)
	require.EqualValues(t, 4, sess.StreamedEvents)
}

func TestSessionBatchPrefillDisconnect(t *testing.T) {
	t.Parallel()
	sess := NewSession(t.Context(), SessionDeps{})
	sess.ObserveBatchPrefill = func([]byte) bool { return false }
	require.Equal(t, fwkrh.BatchPrefillDone, sess.TakeBatchPrefillProgress(true))
	require.Nil(t, sess.ObserveBatchPrefill)
}

// TestSessionHandleResponseBody_SkipsEmptyIntermediateChunks covers body frames
// that carry no bytes, or only the SSE comment lines a stream opens with: the
// plugins see a chunk only when it delivers response content, so the first
// chunk they see is the first response byte, and they always see the end of
// the stream.
func TestSessionHandleResponseBody_SkipsEmptyIntermediateChunks(t *testing.T) {
	t.Parallel()
	type frame struct {
		body        []byte
		endOfStream bool
	}
	// respStreamingBodyWithUsage ends in a partial line, which joins the next
	// chunk. A row that sends a chunk after the data needs whole lines.
	wholeLines := strings.TrimRight(respStreamingBodyWithUsage, "\t")
	tests := []struct {
		name          string
		chunks        []frame
		wantBodyCalls []bool
	}{
		{
			name: "empty_frames_around_data",
			chunks: []frame{
				{body: nil},
				{body: []byte(respStreamingBodyWithUsage)},
				{body: []byte{}},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, true},
		},
		{
			name: "only_empty_frames_before_end",
			chunks: []frame{
				{body: nil},
				{body: []byte{}},
				{body: []byte(respStreamingBodyWithUsage), endOfStream: true},
			},
			wantBodyCalls: []bool{true},
		},
		{
			name: "keepalives_before_data",
			chunks: []frame{
				{body: []byte(": keepalive\n\n")},
				{body: []byte(": keepalive\n\n")},
				{body: []byte(respStreamingBodyWithUsage)},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, true},
		},
		{
			name: "keepalive_split_across_frames",
			chunks: []frame{
				{body: []byte(": keep")},
				{body: []byte("alive\n\n")},
				{body: []byte(respStreamingBodyWithUsage)},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, true},
		},
		{
			name: "keepalive_ended_by_carriage_returns",
			chunks: []frame{
				{body: []byte(": keepalive\r\r")},
				{body: []byte("data: {}\n\n")},
				{body: []byte(respStreamingBodyWithUsage)},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, false, true},
		},
		{
			name: "keepalive_and_data_in_one_frame",
			chunks: []frame{
				{body: []byte(": keepalive\n\n" + respStreamingBodyWithUsage)},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, true},
		},
		{
			name: "data_line_split_across_frames",
			chunks: []frame{
				{body: []byte(respStreamingBodyWithUsage[:10])},
				{body: []byte(respStreamingBodyWithUsage[10:])},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, false, true},
		},
		{
			name: "comment_after_data",
			chunks: []frame{
				{body: []byte(wholeLines)},
				{body: []byte(": keepalive\n\n")},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, false, true},
		},
		{
			name: "oversized_first_data_line_split",
			chunks: []frame{
				{body: []byte("data: " + strings.Repeat("x", maxSSELineBytes))},
				{body: []byte("\n" + wholeLines)},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, false, true},
		},
		{
			name: "oversized_first_data_line_whole",
			chunks: []frame{
				{body: []byte("data: " + strings.Repeat("x", maxSSELineBytes) + "\n\n")},
				{body: []byte(wholeLines)},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, false, true},
		},
		{
			name: "oversized_opening_comment_split",
			chunks: []frame{
				{body: []byte(": " + strings.Repeat("x", maxSSELineBytes))},
				{body: []byte("\n\n")},
				{body: []byte(wholeLines)},
				{body: nil, endOfStream: true},
			},
			wantBodyCalls: []bool{false, true},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			director := &recordingSessionDirector{}
			sess := NewSession(t.Context(), SessionDeps{
				ParserRegistry: newTestParserRegistry(),
				Director:       director,
			})
			sess.ModelServerStreaming = true
			sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}
			sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

			for _, chunk := range tc.chunks {
				sess.OnResponseBodyChunk(t.Context(), chunk.body, chunk.endOfStream)
			}
			assert.Equal(t, tc.wantBodyCalls, director.bodyCalls)
			assert.Equal(t, 10, sess.Usage.CompletionTokens)
		})
	}
}

// A stream that ends while it holds only keepalives, as when prefill fails,
// still reaches the plugins, which release the request's load at its end.
func TestSessionHandleResponseBody_EndsStreamOfOnlyComments(t *testing.T) {
	t.Parallel()
	director := &recordingSessionDirector{}
	sess := NewSession(t.Context(), SessionDeps{
		ParserRegistry: newTestParserRegistry(),
		Director:       director,
	})
	sess.ModelServerStreaming = true
	sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}
	sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

	sess.OnResponseBodyChunk(t.Context(), []byte(": keepalive\n\n"), false)
	sess.OnResponseBodyChunk(t.Context(), []byte(": keepalive\n\n"), true)

	assert.Equal(t, []bool{true}, director.bodyCalls)
	assert.True(t, sess.FirstTokenTimestamp.IsZero())
}

// The keepalives a stream opens with set neither the first token time nor an
// inter-token latency sample: TTFT is the time of the first event.
func TestSessionHandleResponseBody_TimesFirstTokenPastOpeningComments(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		sess := NewSession(t.Context(), SessionDeps{
			ParserRegistry: newTestParserRegistry(),
			Director:       &recordingSessionDirector{},
		})
		sess.ModelServerStreaming = true
		sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}
		sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

		sess.OnResponseBodyChunk(t.Context(), []byte(": keepalive\n\n"), false)
		time.Sleep(15 * time.Second)
		sess.OnResponseBodyChunk(t.Context(), []byte(": keepalive\n\n"), false)
		time.Sleep(15 * time.Second)
		dataReceived := time.Now()
		sess.OnResponseBodyChunk(t.Context(), []byte(respStreamingBodyWithUsage), false)

		assert.True(t, dataReceived.Equal(sess.FirstTokenTimestamp), "FirstTokenTimestamp = %v, want %v", sess.FirstTokenTimestamp, dataReceived)
		assert.Nil(t, sess.itlObserver, "no inter-token latency is observed before the second event chunk")
	})
}

// vLLM with --enable-prefill-progress sends frames before the first output that hold only the number of prompt tokens
// left to compute, in GenerateResponse.prefill_progress.
func TestSessionHandleResponseBody_PrefillProgress(t *testing.T) {
	t.Parallel()
	frame := func(message *vllmpb.GenerateResponse) []byte {
		framed, err := grpcframe.MarshalProto(message)
		require.NoError(t, err)
		return framed
	}
	progress := frame(&vllmpb.GenerateResponse{PrefillProgress: &vllmpb.PrefillProgress{RemainingPrefillTokens: 4096}})
	output := frame(&vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 8192},
		Outputs:    &vllmpb.SequenceOutput{Text: "hi", NumTokens: 1},
	})
	newSession := func(t *testing.T, path string) (*Session, *recordingSessionDirector) {
		director := &recordingSessionDirector{}
		sess := NewSession(t.Context(), SessionDeps{
			Director:       director,
			ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{vllminference.NewVllmInferenceParser()}, logr.Discard()),
		})
		sess.Request.Headers = map[string]string{":path": path}
		sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
		sess.ModelServerStreaming = true
		sess.OnResponseHeaders(t.Context(), ResponseHeadersInput{Headers: map[string]string{
			reqcommon.PseudoHeaderStatus: "200",
			reqcommon.HeaderContentType:  grpcframe.MediaType,
		}})
		return sess, director
	}

	t.Run("before_the_output", func(t *testing.T) {
		t.Parallel()
		sess, director := newSession(t, vllmpb.Inference_GenerateStream_FullMethodName)
		for range 2 {
			out, _ := sess.OnResponseBodyChunk(t.Context(), progress, false)
			assert.Equal(t, progress, out, "the client still gets the frame")
		}
		assert.Empty(t, director.bodyCalls)
		assert.True(t, sess.FirstTokenTimestamp.IsZero(), "no token yet")
		assert.True(t, sess.lastChunkReceivedTimestamp.IsZero(), "no inter-token latency yet")

		sess.OnResponseBodyChunk(t.Context(), output, false)
		sess.OnResponseBodyChunk(t.Context(), nil, true)
		assert.False(t, sess.FirstTokenTimestamp.IsZero())
		assert.Equal(t, []bool{false, true}, director.bodyCalls)
		assert.Equal(t, 8192, sess.Usage.PromptTokens)
	})

	t.Run("at_the_end_of_the_stream", func(t *testing.T) {
		t.Parallel()
		sess, director := newSession(t, vllmpb.Inference_GenerateStream_FullMethodName)
		sess.OnResponseBodyChunk(t.Context(), progress, false)
		sess.OnResponseBodyChunk(t.Context(), progress, true)
		assert.Equal(t, []bool{true}, director.bodyCalls)
		assert.True(t, sess.FirstTokenTimestamp.IsZero())
	})

	t.Run("on_another_api", func(t *testing.T) {
		t.Parallel()
		sess, _ := newSession(t, sglangapiv1.SglangService_Generate_FullMethodName)
		sess.OnResponseBodyChunk(t.Context(), progress, false)
		assert.False(t, sess.FirstTokenTimestamp.IsZero())
	})
}

func TestSessionHandleResponseBody_AnthropicCacheReadAcrossChunks(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name         string
		messageStart string
		messageDelta string
		want         fwkrequest.Usage
	}{
		{
			name:         "delta_placeholder_zero_keeps_cache_read",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":2000}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":30,"output_tokens":15,"cache_read_input_tokens":0}}`,
			want: fwkrequest.Usage{
				PromptTokens:       2030,
				CompletionTokens:   15,
				TotalTokens:        2045,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2000},
			},
		},
		{
			name:         "delta_omitting_cache_fields_keeps_cache_read_and_creation",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":2000,"cache_creation_input_tokens":100}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":30,"output_tokens":15}}`,
			want: fwkrequest.Usage{
				PromptTokens:       2130,
				CompletionTokens:   15,
				TotalTokens:        2145,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2000},
			},
		},
		{
			name:         "delta_increasing_input_tokens_below_start_plus_cache_creation",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":2000,"cache_creation_input_tokens":100}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":80,"output_tokens":15}}`,
			want: fwkrequest.Usage{
				PromptTokens:       2180,
				CompletionTokens:   15,
				TotalTokens:        2195,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2000},
			},
		},
		{
			name:         "delta_superseding_input_tokens_keeps_earlier_cache_read",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":2679,"cache_read_input_tokens":800}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":10682,"output_tokens":510,"cache_read_input_tokens":0}}`,
			want: fwkrequest.Usage{
				PromptTokens:       11482,
				CompletionTokens:   510,
				TotalTokens:        11992,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 800},
			},
		},
		{
			name:         "delta_superseding_input_tokens_with_cache_creation",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":2679,"cache_read_input_tokens":800,"cache_creation_input_tokens":500}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":10682,"output_tokens":510,"cache_read_input_tokens":0}}`,
			want: fwkrequest.Usage{
				PromptTokens:       11982,
				CompletionTokens:   510,
				TotalTokens:        12492,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 800},
			},
		},
		{
			name:         "delta_with_output_tokens_only",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":30,"cache_read_input_tokens":2000,"cache_creation_input_tokens":100}}}`,
			messageDelta: `{"type":"message_delta","usage":{"output_tokens":15}}`,
			want: fwkrequest.Usage{
				PromptTokens:       2130,
				CompletionTokens:   15,
				TotalTokens:        2145,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2000},
			},
		},
		{
			name:         "delta_updating_input_tokens_keeps_earlier_cache_buckets",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":25,"cache_read_input_tokens":2000,"cache_creation_input_tokens":100}}}`,
			messageDelta: `{"type":"message_delta","usage":{"input_tokens":30,"output_tokens":15,"cache_read_input_tokens":0}}`,
			want: fwkrequest.Usage{
				PromptTokens:       2130,
				CompletionTokens:   15,
				TotalTokens:        2145,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2000},
			},
		},
		{
			name:         "explicit_cache_miss_with_output_tokens_only_on_delta",
			messageStart: `{"type":"message_start","message":{"usage":{"input_tokens":25,"cache_read_input_tokens":0}}}`,
			messageDelta: `{"type":"message_delta","usage":{"output_tokens":15}}`,
			want: fwkrequest.Usage{
				PromptTokens:       25,
				CompletionTokens:   15,
				TotalTokens:        40,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 0},
			},
		},
	}

	stop := "event: message_stop\ndata: " + `{"type":"message_stop"}` + "\n\n"
	blockDelta := "event: content_block_delta\ndata: " + `{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}` + "\n\n"
	layouts := []struct {
		name   string
		chunks func(start, delta string) []string
	}{
		{"message_delta_in_final_frame", func(start, delta string) []string { return []string{start, blockDelta, delta + stop} }},
		{"message_stop_final_frame", func(start, delta string) []string { return []string{start, delta, stop} }},
		{"empty_final_frame", func(start, delta string) []string { return []string{start, delta, ""} }},
	}

	for _, tc := range tests {
		for _, layout := range layouts {
			t.Run(tc.name+"_"+layout.name, func(t *testing.T) {
				t.Parallel()
				sess := NewSession(t.Context(), SessionDeps{
					ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{anthropic.NewAnthropicParser()}, logr.Discard()),
					Director:       &noopDirector{},
				})
				sess.ModelServerStreaming = true
				sess.Request.Headers = map[string]string{":path": reqcommon.APITypeMessages.Path()}
				sess.Response.Headers = map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}
				sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

				chunks := layout.chunks(
					"event: message_start\ndata: "+tc.messageStart+"\n\n",
					"event: message_delta\ndata: "+tc.messageDelta+"\n\n",
				)
				for i, chunk := range chunks {
					sess.OnResponseBodyChunk(t.Context(), []byte(chunk), i == len(chunks)-1)
				}
				assert.Equal(t, tc.want, sess.Usage)
			})
		}
	}
}

func TestSessionHandleResponseBody_SGLangParallelSamplingAcrossChunks(t *testing.T) {
	t.Parallel()

	sse := func(index int, completion int, finished bool) string {
		finish := "null"
		if finished {
			finish = `{"type":"stop"}`
		}
		return fmt.Sprintf(`data: {"text":"x","index":%d,"meta_info":{"prompt_tokens":10,"completion_tokens":%d,"cached_tokens":4,"finish_reason":%s}}`+"\n\n",
			index, completion, finish)
	}
	grpcFrame := func(index uint32, completion uint64, finished bool) string {
		meta := &sglangapiv1.GenerateMetaInfo{PromptTokens: 10, CompletionTokens: completion, CachedTokens: 4}
		if finished {
			meta.FinishReason = &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Length{
				Length: &sglangapiv1.FinishLength{Length: proto.Uint64(completion)},
			}}
		}
		framed, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{
			Frame: &sglangapiv1.GenerateResponse{Text: "x", Index: proto.Uint32(index), MetaInfo: meta},
		}})
		require.NoError(t, err)
		return string(framed)
	}

	tests := []struct {
		name        string
		parser      fwkrh.Parser
		path        string
		contentType string
		chunks      []string
		want        fwkrequest.Usage
	}{
		{
			name:        "http_samples_finishing_in_separate_chunks",
			parser:      sglanghttp.NewSGLangHTTPParser(),
			path:        "/generate",
			contentType: reqcommon.MediaTypeEventStream,
			chunks: []string{
				sse(0, 1, false) + sse(1, 1, false),
				sse(1, 5, true),
				sse(0, 2, false),
				sse(0, 3, true) + "data: [DONE]\n\n",
			},
			want: fwkrequest.Usage{
				PromptTokens: 10, CompletionTokens: 8, TotalTokens: 18,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 4},
			},
		},
		{
			name:        "http_samples_finishing_in_one_chunk",
			parser:      sglanghttp.NewSGLangHTTPParser(),
			path:        "/generate",
			contentType: reqcommon.MediaTypeEventStream,
			chunks: []string{
				sse(0, 1, false) + sse(1, 1, false) + sse(2, 1, false),
				sse(2, 4, true) + sse(0, 3, true) + sse(1, 6, true) + "data: [DONE]\n\n",
			},
			want: fwkrequest.Usage{
				PromptTokens: 10, CompletionTokens: 13, TotalTokens: 23,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 4},
			},
		},
		{
			name:        "http_single_sample_without_index",
			parser:      sglanghttp.NewSGLangHTTPParser(),
			path:        "/generate",
			contentType: reqcommon.MediaTypeEventStream,
			chunks: []string{
				`data: {"text":"he","meta_info":{"prompt_tokens":10,"completion_tokens":2,"finish_reason":null}}` + "\n\n",
				`data: {"text":"hello","meta_info":{"prompt_tokens":10,"completion_tokens":5,"finish_reason":{"type":"stop"}}}` + "\n\n",
				"data: [DONE]\n\n",
			},
			want: fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15},
		},
		{
			name:        "grpc_samples_finishing_in_separate_chunks",
			parser:      sglanggrpc.NewSGLangGRPCParser(),
			path:        sglangapiv1.SglangService_Generate_FullMethodName,
			contentType: grpcframe.MediaType + "+proto",
			chunks: []string{
				grpcFrame(0, 1, false) + grpcFrame(1, 1, false),
				grpcFrame(0, 3, true),
				grpcFrame(1, 7, true),
				"",
			},
			want: fwkrequest.Usage{
				PromptTokens: 10, CompletionTokens: 10, TotalTokens: 20,
				PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 4},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			sess := NewSession(t.Context(), SessionDeps{
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{tc.parser}, logr.Discard()),
				Director:       &noopDirector{},
			})
			sess.Request.Headers = map[string]string{":path": tc.path}
			sess.Response.Headers = map[string]string{reqcommon.HeaderContentType: tc.contentType}
			sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
			sess.ModelServerStreaming = true

			for i, chunk := range tc.chunks {
				sess.OnResponseBodyChunk(t.Context(), []byte(chunk), i == len(tc.chunks)-1)
			}
			assert.Equal(t, tc.want, sess.Usage)
		})
	}
}

func TestSessionHandleResponseBody_LargeResponsesCompletedSplit(t *testing.T) {
	t.Parallel()

	stream := "event: response.output_text.delta\n" +
		`data: {"type":"response.output_text.delta","delta":"hi"}` + "\n\n" +
		"event: response.completed\n" +
		`data: {"type":"response.completed","response":{"instructions":"` + strings.Repeat("x", 200_000) +
		`","usage":{"input_tokens":290000,"output_tokens":900,"total_tokens":290900}}}` + "\n\n"
	want := fwkrequest.Usage{PromptTokens: 290000, CompletionTokens: 900, TotalTokens: 290900}

	for _, chunkSize := range []int{len(stream), 65536, 16384, 1000} {
		t.Run("chunk_"+strconv.Itoa(chunkSize), func(t *testing.T) {
			t.Parallel()
			sess := NewSession(t.Context(), SessionDeps{
				ParserRegistry: newTestParserRegistry(),
				Director:       &noopDirector{},
			})
			sess.ModelServerStreaming = true
			sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}
			sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

			for i := 0; i < len(stream); i += chunkSize {
				end := min(i+chunkSize, len(stream))
				sess.OnResponseBodyChunk(t.Context(), []byte(stream[i:end]), end == len(stream))
			}
			assert.Equal(t, want.PromptTokens, sess.Usage.PromptTokens)
			assert.Equal(t, want.CompletionTokens, sess.Usage.CompletionTokens)
			assert.Equal(t, 2, sess.StreamedEvents)
		})
	}
}

func TestSessionHandleResponseBody_AnthropicUsageAccumulation(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	chunks := [][]byte{
		[]byte(`event: message_start` + "\n" + `data: {"type":"message_start","message":{"usage":{"input_tokens":1000,"cache_read_input_tokens":800}}}` + "\n\n"),
		[]byte(`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello"}}` + "\n\n"),
		[]byte(`event: message_delta` + "\n" + `data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":200}}` + "\n\n"),
		[]byte(`event: message_stop` + "\n" + `data: {"type":"message_stop"}`),
	}

	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	sess := NewSession(ctx, SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{anthropic.NewAnthropicParser()}, logr.Discard()),
		Director:       &noopDirector{},
	})
	sess.IncomingModelName = "incoming-model"
	sess.TargetModelName = "target-model"
	sess.ModelServerStreaming = true
	sess.Request.Headers = map[string]string{":path": "/v1/messages"}
	sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}
	sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

	for i, chunk := range chunks {
		sess.OnResponseBodyChunk(ctx, chunk, i == len(chunks)-1)
	}

	wantUsage := fwkrequest.Usage{
		PromptTokens:       1800,
		CompletionTokens:   200,
		TotalTokens:        2000,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 800},
	}
	assert.Equal(t, wantUsage, sess.Usage)

	labels := map[string]string{
		"model_name":        "incoming-model",
		"target_model_name": "target-model",
		"fairness_id":       reqcommon.DefaultFairnessID,
		"priority":          "0",
		"api_surface":       reqcommon.APITypeMessages.String(),
	}
	inputTokens := findHistogramMetric(t, "llm_d_epp_request_input_tokens", labels)
	require.Equal(t, uint64(1), inputTokens.GetSampleCount())
	require.Equal(t, float64(1800), inputTokens.GetSampleSum())

	cachedTokens := findHistogramMetric(t, "llm_d_epp_request_cached_tokens", labels)
	require.Equal(t, uint64(1), cachedTokens.GetSampleCount())
	require.Equal(t, float64(800), cachedTokens.GetSampleSum())

	outputTokens := findHistogramMetric(t, "llm_d_epp_request_output_tokens", labels)
	require.Equal(t, uint64(1), outputTokens.GetSampleCount())
	require.Equal(t, float64(200), outputTokens.GetSampleSum())
}

func TestSessionHandleResponseBody_AnthropicCumulativeUsage(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	chunks := [][]byte{
		[]byte(`event: message_start` + "\n" + `data: {"type":"message_start","message":{"usage":{"input_tokens":1000,"cache_read_input_tokens":800}}}` + "\n\n"),
		[]byte(`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello"}}` + "\n\n"),
		[]byte(`event: message_delta` + "\n" + `data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":1000,"cache_read_input_tokens":800,"output_tokens":200}}` + "\n\n"),
		[]byte(`event: message_stop` + "\n" + `data: {"type":"message_stop"}`),
	}

	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	sess := NewSession(ctx, SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{anthropic.NewAnthropicParser()}, logr.Discard()),
		Director:       &noopDirector{},
	})
	sess.IncomingModelName = "incoming-model"
	sess.TargetModelName = "target-model"
	sess.ModelServerStreaming = true
	sess.Request.Headers = map[string]string{":path": "/v1/messages"}
	sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}
	sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

	for i, chunk := range chunks {
		sess.OnResponseBodyChunk(ctx, chunk, i == len(chunks)-1)
	}

	wantUsage := fwkrequest.Usage{
		PromptTokens:       1800,
		CompletionTokens:   200,
		TotalTokens:        2000,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 800},
	}
	assert.Equal(t, wantUsage, sess.Usage)

	labels := map[string]string{
		"model_name":        "incoming-model",
		"target_model_name": "target-model",
		"fairness_id":       reqcommon.DefaultFairnessID,
		"priority":          "0",
		"api_surface":       reqcommon.APITypeMessages.String(),
	}
	inputTokens := findHistogramMetric(t, "llm_d_epp_request_input_tokens", labels)
	require.Equal(t, uint64(1), inputTokens.GetSampleCount())
	require.Equal(t, float64(1800), inputTokens.GetSampleSum())

	cachedTokens := findHistogramMetric(t, "llm_d_epp_request_cached_tokens", labels)
	require.Equal(t, uint64(1), cachedTokens.GetSampleCount())
	require.Equal(t, float64(800), cachedTokens.GetSampleSum())

	outputTokens := findHistogramMetric(t, "llm_d_epp_request_output_tokens", labels)
	require.Equal(t, uint64(1), outputTokens.GetSampleCount())
	require.Equal(t, float64(200), outputTokens.GetSampleSum())
}

func TestSessionHandleResponseBody_IncompleteStreamRecordsNoTokens(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	chunks := [][]byte{
		[]byte(`event: message_start` + "\n" + `data: {"type":"message_start","message":{"usage":{"input_tokens":1000,"cache_read_input_tokens":800}}}` + "\n\n"),
		[]byte(`event: content_block_delta` + "\n" + `data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello"}}` + "\n\n"),
	}

	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	sess := NewSession(ctx, SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{anthropic.NewAnthropicParser()}, logr.Discard()),
		Director:       &noopDirector{},
	})
	sess.IncomingModelName = "incoming-model"
	sess.TargetModelName = "target-model"
	sess.ModelServerStreaming = true
	sess.Request.Headers = map[string]string{":path": "/v1/messages"}
	sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}
	sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

	for _, chunk := range chunks {
		sess.OnResponseBodyChunk(ctx, chunk, false)
	}

	assert.Equal(t, 1800, sess.Usage.PromptTokens)
	labels := map[string]string{
		"model_name":        "incoming-model",
		"target_model_name": "target-model",
		"fairness_id":       reqcommon.DefaultFairnessID,
		"priority":          "0",
	}
	assert.Zero(t, histogramSampleCount(t, "llm_d_epp_request_input_tokens", labels))
	assert.Zero(t, histogramSampleCount(t, "llm_d_epp_request_cached_tokens", labels))
	assert.Zero(t, histogramSampleCount(t, "llm_d_epp_request_output_tokens", labels))
}

func TestSessionHandleResponseBody_RecordsUsageAndTTFTOnRequestSpan(t *testing.T) {
	usageChunk := `data: {"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":64}}}` + "\n"
	tests := []struct {
		name      string
		chunks    []string
		streaming bool
		endStream bool
		wantTTFT  bool
		want      map[attribute.Key]attribute.Value
	}{
		{
			name:      "usage_with_cached_tokens",
			chunks:    []string{`data: {"choices":[{"text":"Hello"}]}` + "\n", usageChunk + `data: [DONE]`},
			streaming: true,
			endStream: true,
			wantTTFT:  true,
			want: map[attribute.Key]attribute.Value{
				semconv.GenAIUsageInputTokensKey:          attribute.IntValue(100),
				semconv.GenAIUsageOutputTokensKey:         attribute.IntValue(10),
				semconv.GenAIUsageCacheReadInputTokensKey: attribute.IntValue(64),
			},
		},
		{
			name:      "no_usage_reported",
			chunks:    []string{`data: {"choices":[{"text":"Hello"}]}` + "\n", `data: [DONE]`},
			streaming: true,
			endStream: true,
			wantTTFT:  true,
			want:      map[attribute.Key]attribute.Value{},
		},
		{
			name:      "usage_without_cache_details",
			chunks:    []string{`data: {"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110}}` + "\n" + `data: [DONE]`},
			streaming: true,
			endStream: true,
			wantTTFT:  true,
			want: map[attribute.Key]attribute.Value{
				semconv.GenAIUsageInputTokensKey:  attribute.IntValue(100),
				semconv.GenAIUsageOutputTokensKey: attribute.IntValue(10),
			},
		},
		{
			name:      "zero_cached_tokens_reported",
			chunks:    []string{`data: {"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":0}}}` + "\n" + `data: [DONE]`},
			streaming: true,
			endStream: true,
			wantTTFT:  true,
			want: map[attribute.Key]attribute.Value{
				semconv.GenAIUsageInputTokensKey:          attribute.IntValue(100),
				semconv.GenAIUsageOutputTokensKey:         attribute.IntValue(10),
				semconv.GenAIUsageCacheReadInputTokensKey: attribute.IntValue(0),
			},
		},
		{
			name:      "stream_does_not_reach_end",
			chunks:    []string{usageChunk},
			streaming: true,
			endStream: false,
			want:      map[attribute.Key]attribute.Value{},
		},
		{
			name:      "stream_ends_without_body_bytes",
			chunks:    []string{""},
			streaming: true,
			endStream: true,
			want:      map[attribute.Key]attribute.Value{},
		},
		{
			name:      "non_streaming_response",
			chunks:    []string{`{"choices":[{"text":"Hello"}],"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110}}`},
			endStream: true,
			want: map[attribute.Key]attribute.Value{
				semconv.GenAIUsageInputTokensKey:  attribute.IntValue(100),
				semconv.GenAIUsageOutputTokensKey: attribute.IntValue(10),
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
			t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
			ctx, span := provider.Tracer("test").Start(context.Background(), "request")

			contentType := "application/json"
			if tc.streaming {
				contentType = "text/event-stream"
			}
			sess := NewSession(ctx, SessionDeps{
				ParserRegistry: newTestParserRegistry(),
				Director:       &noopDirector{},
			})
			sess.RequestReceivedTimestamp = time.Now().Add(-time.Second)
			sess.ModelServerStreaming = tc.streaming
			sess.Response.Headers = map[string]string{"content-type": contentType}
			sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

			for i, chunk := range tc.chunks {
				sess.OnResponseBodyChunk(ctx, []byte(chunk), tc.endStream && i == len(tc.chunks)-1)
			}
			span.End()

			require.Len(t, recorder.Ended(), 1)
			got := map[attribute.Key]attribute.Value{}
			var ttft attribute.Value
			for _, kv := range recorder.Ended()[0].Attributes() {
				if kv.Key == semconv.LLMDEPPTTFTMsKey {
					ttft = kv.Value
					continue
				}
				got[kv.Key] = kv.Value
			}
			assert.Equal(t, tc.want, got)
			if tc.wantTTFT {
				wantTTFT := float64(sess.FirstTokenTimestamp.Sub(sess.RequestReceivedTimestamp)) / float64(time.Millisecond)
				assert.Equal(t, attribute.FLOAT64, ttft.Type())
				assert.InDelta(t, wantTTFT, ttft.AsFloat64(), 1e-6)
			} else {
				assert.Equal(t, attribute.EMPTY, ttft.Type(), "unexpected TTFT")
			}
		})
	}
}

func TestSessionBuildResponseHeaderMutations_SanitizationAndFlowQueueDuration(t *testing.T) {
	t.Parallel()

	t.Run("sanitization", func(t *testing.T) {
		t.Parallel()
		sess := NewSession(t.Context(), SessionDeps{})
		sess.Response.Headers = map[string]string{
			"x-backend-server":              "vllm-v0.6.3",
			metadata.ObjectiveKey:           "sensitive-objective-id",
			metadata.OldObjectiveKey:        "old-sensitive-objective-id",
			metadata.DestinationEndpointKey: "10.2.0.5:8080",
			"content-length":                "500",
			"x-llm-d-peer-topology":         "host=node12,zone=us-east1-a",
			errcommon.RetryAfterHeaderKey:   "5",
		}

		mut := sess.buildResponseHeaderMutations(nil, nil, "")
		assert.Contains(t, mut.Set, "x-backend-server")
		assert.Contains(t, mut.Set, "x-went-into-resp-headers")
		assert.NotContains(t, mut.Set, metadata.ObjectiveKey)
		assert.NotContains(t, mut.Set, metadata.OldObjectiveKey)
		assert.NotContains(t, mut.Set, metadata.DestinationEndpointKey)
		assert.NotContains(t, mut.Set, "content-length")
		assert.Equal(t, "host=node12,zone=us-east1-a", mut.Set["x-llm-d-peer-topology"])
		assert.Equal(t, "5", mut.Set[errcommon.RetryAfterHeaderKey])
	})

	t.Run("flow_queue_duration", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name      string
			admitted  bool
			duration  time.Duration
			wantValue string
			wantEmit  bool
		}{
			{name: "not_admitted_omits_header", admitted: false},
			{name: "admitted_zero_wait_emits_0", admitted: true, duration: 500 * time.Microsecond, wantValue: "0", wantEmit: true},
			{name: "admitted_wait_emits_ms", admitted: true, duration: 1500 * time.Millisecond, wantValue: "1500", wantEmit: true},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				sess := NewSession(t.Context(), SessionDeps{})
				sess.FlowControlAdmitted = tc.admitted
				sess.FlowControlQueueDuration = tc.duration
				sess.Response.Headers = map[string]string{}

				mut := sess.buildResponseHeaderMutations(nil, nil, "")
				if tc.wantEmit {
					assert.Equal(t, tc.wantValue, mut.Set[metadata.FlowQueueDurationHeaderKey])
				} else {
					assert.NotContains(t, mut.Set, metadata.FlowQueueDurationHeaderKey)
				}
			})
		}
	})

	t.Run("strips_failed_stage", func(t *testing.T) {
		t.Parallel()
		withMarker := NewSession(t.Context(), SessionDeps{})
		withMarker.Response.Headers = map[string]string{
			routing.FailedStageHeader: routing.StagePrefill,
			"content-type":            "application/json",
		}
		mut := withMarker.buildResponseHeaderMutations(nil, nil, "")
		require.Equal(t, []string{routing.FailedStageHeader}, mut.Remove)
		assert.NotContains(t, mut.Set, routing.FailedStageHeader)
		assert.Equal(t, "application/json", mut.Set["content-type"])

		withoutMarker := NewSession(t.Context(), SessionDeps{})
		withoutMarker.Response.Headers = map[string]string{"content-type": "application/json"}
		mut = withoutMarker.buildResponseHeaderMutations(nil, nil, "")
		assert.Empty(t, mut.Remove)
		assert.Equal(t, "application/json", mut.Set["content-type"])
	})
}

func TestSessionResponseSizeAndStreamedEvents(t *testing.T) {
	t.Parallel()

	t.Run("response_size_accumulation", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name             string
			chunks           [][]byte
			wantResponseSize int
		}{
			{name: "single_chunk", chunks: [][]byte{[]byte("hello world")}, wantResponseSize: 11},
			{name: "multiple_chunks", chunks: [][]byte{[]byte("chunk1"), []byte("chunk2"), []byte("chunk3")}, wantResponseSize: 18},
			{name: "empty_chunk", chunks: [][]byte{[]byte("")}, wantResponseSize: 0},
			{name: "mixed_chunks_with_empty", chunks: [][]byte{[]byte("data"), []byte(""), []byte("more")}, wantResponseSize: 8},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()
				ctx := logutil.NewTestLoggerIntoContext(t.Context())
				sess := NewSession(ctx, SessionDeps{
					ParserRegistry: newTestParserRegistry(),
					Director:       &noopDirector{},
				})
				sess.Response.Headers = map[string]string{}
				sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
				for i, chunk := range tt.chunks {
					sess.handleResponseBody(ctx, chunk, i == len(tt.chunks)-1)
				}
				assert.Equal(t, tt.wantResponseSize, sess.ResponseSize)
			})
		}
	})

	t.Run("streamed_event_accumulation", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name               string
			headers            map[string]string
			chunks             [][]byte
			wantStreamedEvents int
		}{
			{
				name:    "events_accumulate_across_chunks",
				headers: map[string]string{"content-type": "text/event-stream"},
				chunks: [][]byte{
					[]byte(`data: {"choices":[{"text":"He"}]}` + "\n" + `data: {"choices":[{"text":"llo"}]}` + "\n"),
					[]byte(`data: {"choices":[{"text":"!"}]}` + "\n" + `data: [DONE]`),
				},
				wantStreamedEvents: 3,
			},
			{
				name:               "truncated_stream_keeps_count",
				headers:            map[string]string{"content-type": "text/event-stream"},
				chunks:             [][]byte{[]byte(`data: {"choices":[{"text":"He"}]}` + "\n")},
				wantStreamedEvents: 1,
			},
			{
				name:    "event_cut_after_prefix_counts_once",
				headers: map[string]string{"content-type": "text/event-stream"},
				chunks: [][]byte{
					[]byte(`data: {"choices":[{"text":"He"}]}` + "\n" + `data: {"cho`),
					[]byte(`ices":[{"text":"llo"}]}` + "\n" + `data: [DONE]`),
				},
				wantStreamedEvents: 2,
			},
			{
				name:               "non_streamed_response_counts_nothing",
				headers:            map[string]string{"content-type": "application/json"},
				chunks:             [][]byte{[]byte(respBodyFixture)},
				wantStreamedEvents: 0,
			},
		}

		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()
				ctx := logutil.NewTestLoggerIntoContext(t.Context())
				sess := NewSession(ctx, SessionDeps{
					ParserRegistry: newTestParserRegistry(),
					Director:       &noopDirector{},
				})
				sess.Response.Headers = tt.headers
				sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
				for i, chunk := range tt.chunks {
					sess.handleResponseBody(ctx, chunk, i == len(tt.chunks)-1)
				}
				assert.Equal(t, tt.wantStreamedEvents, sess.StreamedEvents)
			})
		}
	})
}

func TestSessionUsageFinalEventWins(t *testing.T) {
	t.Parallel()
	usageLine := func(c int) string {
		return fmt.Sprintf("data: {\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":%d,\"total_tokens\":%d}}\n", c, 5+c)
	}
	sess := NewSession(t.Context(), SessionDeps{
		ParserRegistry: newTestParserRegistry(),
		Director:       &noopDirector{},
	})
	sess.ModelServerStreaming = true
	sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}
	sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}

	chunks := []string{
		usageLine(1) + `data: {"usage":{"prompt_tokens":5,"completion_to`,
		`kens":2,"total_tokens":7}}` + "\n" + usageLine(3),
	}
	for i, c := range chunks {
		sess.OnResponseBodyChunk(t.Context(), []byte(c), i == len(chunks)-1)
	}
	assert.Equal(t, 3, sess.Usage.CompletionTokens)
	assert.Equal(t, 8, sess.Usage.TotalTokens)
}

// The session records when the request arrived, when the first response bytes
// arrived and when the response completed.
func TestSessionRecordsLifecycleTimestamps(t *testing.T) {
	t.Parallel()
	for _, tt := range []struct {
		name        string
		parser      fwkrh.Parser
		stream      bool
		contentType string
		// chunks is the response body. With no chunks the response ends at its
		// headers.
		chunks []string
		// wantFirstChunk is the index of the chunk whose arrival is the first
		// token time, or -1 when no first token time is recorded.
		wantFirstChunk int
	}{
		{
			name:           "streamed_response",
			parser:         openai.NewOpenAIParser(),
			stream:         true,
			contentType:    reqcommon.MediaTypeEventStream,
			chunks:         []string{"", "data: {}\n\n", "data: {}\n\n", "data: [DONE]\n\n"},
			wantFirstChunk: 1,
		},
		{
			// A buffered response is handled as a whole when its last chunk
			// arrives, so its first token time is its completion time.
			name:           "buffered_response",
			parser:         openai.NewOpenAIParser(),
			contentType:    "application/json",
			chunks:         []string{`{"choices":`, `[]`, `}`},
			wantFirstChunk: 2,
		},
		{
			name:           "opaque_response",
			parser:         passthrough.NewPassthroughParser(),
			contentType:    "application/octet-stream",
			chunks:         []string{"", "raw", "bytes"},
			wantFirstChunk: 1,
		},
		{
			name:           "opaque_response_ending_at_headers",
			parser:         passthrough.NewPassthroughParser(),
			contentType:    "application/octet-stream",
			wantFirstChunk: -1,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			synctest.Test(t, func(t *testing.T) {
				ctx := logutil.NewTestLoggerIntoContext(t.Context())
				sess := NewSession(ctx, SessionDeps{
					ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{tt.parser}, logr.Discard()),
					Director:       &noopDirector{},
				})
				defer sess.Close(ctx)

				requestReceived := time.Now()
				_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
					Method:  http.MethodPost,
					Path:    reqcommon.PathCompletions,
					Headers: map[string]string{reqcommon.HeaderContentType: "application/json"},
					HasBody: true,
				})
				require.NoError(t, err)
				time.Sleep(time.Second)
				_, err = sess.OnRequestBody(ctx, fmt.Appendf(nil, `{"model":"m","prompt":"hi","stream":%t}`, tt.stream), nil)
				require.NoError(t, err)
				time.Sleep(time.Second)
				wantComplete := time.Now()
				sess.OnResponseHeaders(ctx, ResponseHeadersInput{
					StatusCode:  http.StatusOK,
					Headers:     map[string]string{reqcommon.HeaderContentType: tt.contentType},
					EndOfStream: len(tt.chunks) == 0,
				})
				assert.Equal(t, tt.stream, sess.ModelServerStreaming)

				var wantFirst time.Time
				for i, chunk := range tt.chunks {
					time.Sleep(time.Second)
					if i == tt.wantFirstChunk {
						wantFirst = time.Now()
					}
					last := i == len(tt.chunks)-1
					if last {
						wantComplete = time.Now()
					}
					sess.OnResponseBodyChunk(ctx, []byte(chunk), last)
					if i < tt.wantFirstChunk {
						assert.True(t, sess.FirstTokenTimestamp.IsZero(), "first token time after chunk %d", i)
					}
					if !last {
						assert.True(t, sess.ResponseCompleteTimestamp.IsZero(), "completion time after chunk %d", i)
					}
				}

				assert.WithinDuration(t, requestReceived, sess.RequestReceivedTimestamp, 0)
				if tt.wantFirstChunk < 0 {
					assert.True(t, sess.FirstTokenTimestamp.IsZero())
				} else {
					assert.WithinDuration(t, wantFirst, sess.FirstTokenTimestamp, 0)
				}
				assert.WithinDuration(t, wantComplete, sess.ResponseCompleteTimestamp, 0)
			})
		})
	}
}

func TestSessionHandleResponseBody_VllmInferenceSplitFrames(t *testing.T) {
	t.Parallel()
	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	cached9 := uint32(9)
	startFrame := grpctest.Frame(t, &vllmpb.GenerateResponse{
		PromptInfo: &vllmpb.PromptInfo{NumPromptTokens: 15},
	})
	deltaFrame := grpctest.Frame(t, &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{Text: "hey", NumTokens: 1},
	})
	endFrame := grpctest.Frame(t, &vllmpb.GenerateResponse{
		Outputs: &vllmpb.SequenceOutput{
			Text:      "lo",
			NumTokens: 1,
			FinishInfo: &vllmpb.FinishInfo{
				NumOutputTokens: 6,
				FinishReason:    vllmpb.FinishInfo_STOP,
				NumCachedTokens: &cached9,
			},
		},
	})

	sess := NewSession(ctx, SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{vllminference.NewVllmInferenceParser()}, logr.Discard()),
		Director:       &noopDirector{},
	})
	combined := slices.Concat(startFrame, deltaFrame, endFrame)
	sess.Request.Headers = map[string]string{":path": vllmpb.Inference_GenerateStream_FullMethodName}
	sess.Response.Headers = map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType}
	sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
	sess.ModelServerStreaming = true

	cut1 := len(startFrame) + 2
	cut2 := len(startFrame) + len(deltaFrame) + 3
	sess.OnResponseBodyChunk(ctx, combined[:cut1], false)
	assert.Equal(t, 0, sess.StreamedEvents)
	assert.Equal(t, 15, sess.Usage.PromptTokens)
	assert.Nil(t, sess.Usage.PromptTokenDetails)

	sess.OnResponseBodyChunk(ctx, combined[cut1:cut2], false)
	assert.Equal(t, 1, sess.StreamedEvents)

	sess.OnResponseBodyChunk(ctx, combined[cut2:], false)
	sess.OnResponseBodyChunk(ctx, nil, true)
	assert.Equal(t, 2, sess.StreamedEvents)
	assert.Equal(t, fwkrequest.Usage{
		PromptTokens:     15,
		CompletionTokens: 6,
		TotalTokens:      21,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{
			CachedTokens: 9,
		},
	}, sess.Usage)
}

func TestSessionHandleResponseBody_Completion(t *testing.T) {
	t.Parallel()
	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	completionBody := []byte(`{"object":"text_completion","choices":[{"index":0,"text":"hello","finish_reason":"stop"}]}`)
	tests := []struct {
		name        string
		statusCode  int
		endOfStream bool
		want        *fwkrh.Completion
	}{
		{name: "status_200", statusCode: http.StatusOK, endOfStream: true, want: &fwkrh.Completion{Text: "hello", FinishReason: "stop"}},
		{name: "error_status", statusCode: http.StatusInternalServerError, endOfStream: true},
		{name: "before_end_of_stream", statusCode: http.StatusOK},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			sess := NewSession(ctx, SessionDeps{
				ParserRegistry: newTestParserRegistry(),
				Director:       &noopDirector{},
			})
			sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
			if test.statusCode != http.StatusOK {
				sess.OnResponseHeaders(ctx, ResponseHeadersInput{
					Headers: map[string]string{":status": strconv.Itoa(test.statusCode)},
				})
			}
			sess.handleResponseBody(ctx, completionBody, test.endOfStream)
			if diff := cmp.Diff(test.want, sess.Completion); diff != "" {
				t.Errorf("Completion mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestSessionOnResponseHeaders_EmitsOnlyChangedHeaders(t *testing.T) {
	t.Parallel()

	t.Run("emits_only_changed_headers", func(t *testing.T) {
		t.Parallel()
		mutatingDirector := &responseMutatingDirector{
			mutate: func(headers map[string]string) {
				headers["x-rewritten"] = "new"
				headers["x-llm-d-peer-topology"] = "host=node12"
			},
		}
		sess := NewSession(t.Context(), SessionDeps{Director: mutatingDirector})
		action := sess.OnResponseHeaders(t.Context(), ResponseHeadersInput{
			Headers: map[string]string{
				":status":                 "200",
				"content-type":            "application/json",
				"x-backend-server":        "vllm",
				"x-rewritten":             "old",
				routing.FailedStageHeader: routing.StagePrefill,
			},
		})
		assert.Equal(t, map[string]string{
			"x-went-into-resp-headers": "true",
			"x-rewritten":              "new",
			"x-llm-d-peer-topology":    "host=node12",
		}, action.Mutations.Set)
		assert.Equal(t, []string{routing.FailedStageHeader}, action.Mutations.Remove)
	})

	t.Run("synthesized_status_not_emitted_unless_rewritten", func(t *testing.T) {
		t.Parallel()
		inbound := map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON}
		sess := NewSession(t.Context(), SessionDeps{Director: &noopDirector{}})
		action := sess.OnResponseHeaders(t.Context(), ResponseHeadersInput{
			StatusCode: http.StatusOK,
			Headers:    inbound,
		})
		assert.Equal(t, "200", sess.Response.Headers[reqcommon.PseudoHeaderStatus])
		assert.NotContains(t, action.Mutations.Set, reqcommon.PseudoHeaderStatus)
		assert.Equal(t, map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON}, inbound)

		rewritingDirector := &responseMutatingDirector{
			mutate: func(headers map[string]string) {
				headers[reqcommon.PseudoHeaderStatus] = "201"
			},
		}
		rewritingSess := NewSession(t.Context(), SessionDeps{Director: rewritingDirector})
		rewritten := rewritingSess.OnResponseHeaders(t.Context(), ResponseHeadersInput{
			StatusCode: http.StatusOK,
		})
		assert.Equal(t, "201", rewritten.Mutations.Set[reqcommon.PseudoHeaderStatus])

		// A prior frame's synthesized status must not suppress an explicit write on the next frame.
		secondDirector := &responseMutatingDirector{}
		multiSess := NewSession(t.Context(), SessionDeps{Director: secondDirector})
		first := multiSess.OnResponseHeaders(t.Context(), ResponseHeadersInput{
			StatusCode: http.StatusContinue,
		})
		assert.NotContains(t, first.Mutations.Set, reqcommon.PseudoHeaderStatus)
		secondDirector.mutate = func(headers map[string]string) {
			headers[reqcommon.PseudoHeaderStatus] = "100"
		}
		second := multiSess.OnResponseHeaders(t.Context(), ResponseHeadersInput{})
		assert.Equal(t, "100", second.Mutations.Set[reqcommon.PseudoHeaderStatus])
	})

	t.Run("duplicate_inbound_header_left_alone_and_repopulate_clears_stale", func(t *testing.T) {
		t.Parallel()
		sess := NewSession(t.Context(), SessionDeps{Director: &noopDirector{}})
		action := sess.OnResponseHeaders(t.Context(), ResponseHeadersInput{
			Headers: map[string]string{
				":status":      "100",
				"x-first-only": "stale",
				"x-dup":        "second",
				"x-unique":     "stay",
			},
			Duplicates: sets.New("x-dup"),
		})
		assert.NotContains(t, action.Mutations.Set, "x-dup")
		assert.NotContains(t, action.Mutations.Set, "x-unique")
		assert.Equal(t, "stale", sess.Response.Headers["x-first-only"])

		// Second response headers frame clears stale headers from the first frame.
		sess.OnResponseHeaders(t.Context(), ResponseHeadersInput{
			Headers: map[string]string{
				":status": "200",
				"status":  "503",
			},
			HasGRPCStatus: true,
			GRPCStatus:    "13",
		})
		assert.NotContains(t, sess.Response.Headers, "x-first-only")
		assert.Equal(t, "13", sess.ResponseGRPCStatus)
		assert.Equal(t, errcommon.ModelServerError, sess.responseStatusCode)
	})
}

type responseMutatingDirector struct {
	noopDirector
	mutate func(headers map[string]string)
}

func (d *responseMutatingDirector) HandleResponseHeader(_ context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	if d.mutate != nil {
		d.mutate(reqCtx.Response.Headers)
	}
	return reqCtx
}

func TestSessionOnResponseBodyChunk_ModesAndTrailers(t *testing.T) {
	t.Parallel()

	t.Run("buffer_mode_multi_chunk_and_model_rewrite", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Director:       &noopDirector{},
			ParserRegistry: newTestParserRegistry(),
		})
		sess.IncomingModelName = "client-model"
		sess.TargetModelName = "backend-model"
		action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
			StatusCode: http.StatusOK,
			Headers:    map[string]string{"content-type": "application/json"},
		})
		assert.Equal(t, BodyModeBuffer, action.BodyMode)
		assert.True(t, action.LengthChanges)

		out, meta := sess.OnResponseBodyChunk(ctx, []byte(`{"model":"back`), false)
		assert.Nil(t, out)
		assert.Nil(t, meta)

		out, _ = sess.OnResponseBodyChunk(ctx, []byte(`end-model","choices":[]}`), true)
		assert.Equal(t, `{"model":"client-model","choices":[]}`, string(out))
		assert.True(t, sess.ResponseComplete())

		// Further chunks after completion are no-ops.
		out, meta = sess.OnResponseBodyChunk(ctx, []byte(`ignored`), true)
		assert.Nil(t, out)
		assert.Nil(t, meta)
	})

	t.Run("opaque_mode_chunks_and_headers_eos", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		director := &recordingSessionDirector{}
		sess := NewSession(ctx, SessionDeps{
			Director:       director,
			ParserRegistry: newTestParserRegistry(),
		})
		sess.opaqueResponse = true
		action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
			StatusCode: http.StatusOK,
			Headers:    map[string]string{"content-type": "application/octet-stream"},
		})
		assert.Equal(t, BodyModeOpaque, action.BodyMode)

		out, _ := sess.OnResponseBodyChunk(ctx, []byte("part1"), false)
		assert.Equal(t, []byte("part1"), out)
		assert.False(t, sess.FirstTokenTimestamp.IsZero())
		assert.Equal(t, 5, sess.ResponseSize)

		out, _ = sess.OnResponseBodyChunk(ctx, []byte("part2"), true)
		assert.Equal(t, []byte("part2"), out)
		assert.Equal(t, 10, sess.ResponseSize)
		assert.True(t, sess.ResponseComplete())
		assert.Equal(t, []bool{true}, director.bodyCalls)

		// Headers-only EoS on opaque response completes immediately.
		director2 := &recordingSessionDirector{}
		sess2 := NewSession(ctx, SessionDeps{
			Director:       director2,
			ParserRegistry: newTestParserRegistry(),
		})
		sess2.opaqueResponse = true
		sess2.OnResponseHeaders(ctx, ResponseHeadersInput{
			StatusCode:  http.StatusOK,
			EndOfStream: true,
		})
		assert.True(t, sess2.ResponseComplete())
		assert.Equal(t, []bool{true}, director2.bodyCalls)
	})

	t.Run("response_trailers_grpc_status", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: &noopDirector{}})
		sess.OnResponseTrailers(ctx, map[string]string{grpcframe.HeaderStatus: grpcframe.StatusOK})
		assert.Equal(t, grpcframe.StatusOK, sess.ResponseGRPCStatus)
		assert.Empty(t, sess.responseStatusCode)

		sess.OnResponseTrailers(ctx, map[string]string{grpcframe.HeaderStatus: "14"})
		assert.Equal(t, "14", sess.ResponseGRPCStatus)
		assert.Equal(t, errcommon.ModelServerError, sess.responseStatusCode)
		assert.Equal(t, fwkrh.TerminationCauseError, sess.TerminationCause)
	})
}

// A response that is not streamed comes back in one piece up to
// heldResponseBytes, and as it arrives past that. The parser sees the same body
// either way.
func TestSessionOnResponseBodyChunk_HeldResponse(t *testing.T) {
	t.Parallel()
	response := func(size, modelAt int) []byte {
		const head, model, tail = `{"object":"text_completion","pad":"`, `","model":"pod-model","pad2":"`,
			`","choices":[{"index":0,"text":"done","finish_reason":"stop"}],"usage":{"prompt_tokens":11,"total_tokens":111,"completion_tokens":100}}`
		before := modelAt - len(head) - len(`","`)
		after := size - len(head) - before - len(model) - len(tail)
		return []byte(head + strings.Repeat("a", before) + model + strings.Repeat("b", after) + tail)
	}
	// run returns the session, the number of calls that returned bytes before the
	// end of the response, and all bytes returned.
	run := func(t *testing.T, incoming string, body []byte, chunkSize int) (sess *Session, early int, got []byte) {
		ctx := t.Context()
		sess = NewSession(ctx, SessionDeps{Director: &recordingSessionDirector{}, ParserRegistry: newTestParserRegistry()})
		sess.IncomingModelName, sess.TargetModelName = incoming, "pod-model"
		sess.OnResponseHeaders(ctx, ResponseHeadersInput{
			StatusCode: http.StatusOK,
			Headers:    map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON},
		})
		for chunk := range slices.Chunk(bytes.Clone(body), chunkSize) {
			out, _ := sess.OnResponseBodyChunk(ctx, chunk, false)
			if len(out) > 0 {
				early++
			}
			got = append(got, out...)
		}
		assert.True(t, bytes.Equal(body, sess.respBody), "the parser does not get the body as the pod sent it")
		out, _ := sess.OnResponseBodyChunk(ctx, nil, true)
		return sess, early, append(got, out...)
	}

	const chunkSize = 1 << 10
	tests := []struct {
		name      string
		incoming  string
		size      int
		modelAt   int
		wantEarly int
	}{
		{name: "at_the_limit", incoming: "client-model", size: heldResponseBytes, modelAt: 100},
		{name: "one_byte_over", incoming: "client-model", size: heldResponseBytes + 1, modelAt: 100, wantEarly: 1},
		{name: "name_in_the_held_bytes", incoming: "client-model", size: 3 * heldResponseBytes, modelAt: 100, wantEarly: 128},
		{name: "name_across_the_limit", incoming: "client-model", size: 3 * heldResponseBytes, modelAt: heldResponseBytes + chunkSize - 5, wantEarly: 128},
		{name: "name_across_later_chunks", incoming: "client-model", size: 3 * heldResponseBytes, modelAt: 2*heldResponseBytes - 5, wantEarly: 128},
		{name: "name_of_the_same_length", incoming: "lora-name", size: 3 * heldResponseBytes, modelAt: 100, wantEarly: 128},
		{name: "same_length_across_the_limit", incoming: "lora-name", size: 3 * heldResponseBytes, modelAt: heldResponseBytes + chunkSize - 5, wantEarly: 128},
		{name: "name_unchanged", incoming: "pod-model", size: 3 * heldResponseBytes, modelAt: 100, wantEarly: 128},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			body := response(tc.size, tc.modelAt)
			require.Len(t, body, tc.size)

			sess, early, got := run(t, tc.incoming, body, chunkSize)
			assert.Equal(t, tc.wantEarly, early)
			want := bytes.ReplaceAll(body, []byte(`"model":"pod-model"`), []byte(`"model":"`+tc.incoming+`"`))
			assert.True(t, bytes.Equal(want, got), "the client did not get the body with the model name replaced")

			whole, _, _ := run(t, tc.incoming, body, tc.size)
			assert.Equal(t, fwkrequest.Usage{PromptTokens: 11, TotalTokens: 111, CompletionTokens: 100}, sess.Usage)
			require.NotNil(t, sess.Completion)
			assert.Equal(t, whole.Completion, sess.Completion)
			assert.Equal(t, tc.size, sess.ResponseSize)
			assert.True(t, sess.ResponseComplete())
			assert.Equal(t, []bool{true}, sess.deps.Director.(*recordingSessionDirector).bodyCalls)
		})
	}
}

// A large response that breaks off inside a model name still returns every byte.
func TestSessionOnResponseBodyChunk_LargeResponseBreaksOff(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{Director: &recordingSessionDirector{}, ParserRegistry: newTestParserRegistry()})
	sess.IncomingModelName, sess.TargetModelName = "client-model", "pod-model"
	sess.OnResponseHeaders(ctx, ResponseHeadersInput{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON},
	})
	body := `{"pad":"` + strings.Repeat("a", heldResponseBytes) + `","model":"pod-`

	first, _ := sess.OnResponseBodyChunk(ctx, []byte(body), false)
	assert.Equal(t, strings.TrimSuffix(body, `"model":"pod-`), string(first))
	rest, _ := sess.OnResponseBodyChunk(ctx, nil, true)
	assert.Equal(t, `"model":"pod-`, string(rest))
}

// One chunk can end the hold and cross maxBufferedResponseBytes.
func TestSessionOnResponseBodyChunk_OversizedChunkAfterHeldBytes(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{Director: &recordingSessionDirector{}, ParserRegistry: newTestParserRegistry()})
	sess.IncomingModelName, sess.TargetModelName = "client-model", "pod-model"
	sess.OnResponseHeaders(ctx, ResponseHeadersInput{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON},
	})
	held, _ := sess.OnResponseBodyChunk(ctx, []byte(`{"model":"pod-`), false)
	assert.Empty(t, held)

	chunk := append([]byte(`model","data":[`), bytes.Repeat([]byte("1"), maxBufferedResponseBytes)...)
	want := append([]byte(`{"model":"client-model","data":[`), chunk[len(`model","data":[`):]...)
	got, _ := sess.OnResponseBodyChunk(ctx, chunk, false)
	assert.True(t, bytes.Equal(want, got), "the session dropped or repeated the held bytes")
	assert.Equal(t, len(`{"model":"pod-`)+len(chunk), sess.ResponseSize)
}

// The time a response is held back counts as processing time. Once the session
// returns it as it arrives, waiting for the pod no longer does.
func TestSessionOnResponseBodyChunk_ProcessingTime(t *testing.T) {
	for name, tc := range map[string]struct {
		chunk int
		want  time.Duration
	}{
		"held_to_the_end":  {chunk: heldResponseBytes / 4, want: 4 * time.Second},
		"returned_earlier": {chunk: heldResponseBytes * 3 / 4, want: 2 * time.Second},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				ctx := t.Context()
				sess := NewSession(ctx, SessionDeps{Director: &recordingSessionDirector{}, ParserRegistry: newTestParserRegistry()})
				sess.OnResponseHeaders(ctx, ResponseHeadersInput{
					StatusCode: http.StatusOK,
					Headers:    map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON},
				})
				for i := range 4 {
					time.Sleep(time.Second)
					sess.OnResponseBodyChunk(ctx, bytes.Repeat([]byte("1"), tc.chunk), i == 3)
				}
				assert.Equal(t, tc.want, sess.responseProcessingDuration)
			})
		})
	}
}

// Past maxBufferedResponseBytes the session drops the copy for the parser.
func TestSessionOnResponseBodyChunk_OversizedBuffer(t *testing.T) {
	t.Parallel()
	const usage = `],"usage":{"prompt_tokens":11,"total_tokens":111,"completion_tokens":100}}`
	tests := []struct {
		name        string
		contentType string
		target      string
		head        string
		wantHead    string
		wantUsage   fwkrequest.Usage
	}{
		{
			name:        "json_model_name_rewritten",
			contentType: reqcommon.ContentTypeJSON,
			target:      "pod-model",
			head:        `{"model":"pod-model","data":[`,
			wantHead:    `{"model":"client-model","data":[`,
			wantUsage:   fwkrequest.Usage{PromptTokens: 11, TotalTokens: 111, CompletionTokens: 100},
		},
		{
			name:        "json_model_name_unchanged",
			contentType: reqcommon.ContentTypeJSON,
			target:      "client-model",
			head:        `{"model":"client-model","data":[`,
			wantHead:    `{"model":"client-model","data":[`,
			wantUsage:   fwkrequest.Usage{PromptTokens: 11, TotalTokens: 111, CompletionTokens: 100},
		},
		{
			name:        "binary_body_is_not_scanned_for_usage",
			contentType: "video/mp4",
			target:      "pod-model",
			head:        `{"model":"pod-model","data":[`,
			wantHead:    `{"model":"pod-model","data":[`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			director := &recordingSessionDirector{}
			sess := NewSession(ctx, SessionDeps{Director: director, ParserRegistry: newTestParserRegistry()})
			sess.IncomingModelName, sess.TargetModelName = "client-model", tc.target
			action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
				StatusCode: http.StatusOK,
				Headers:    map[string]string{reqcommon.HeaderContentType: tc.contentType},
			})
			require.Equal(t, BodyModeBuffer, action.BodyMode)

			buffered := append([]byte(tc.head), bytes.Repeat([]byte("1"), maxBufferedResponseBytes-len(tc.head))...)
			var got []byte
			for chunk := range slices.Chunk(buffered, 1<<20) {
				out, _ := sess.OnResponseBodyChunk(ctx, chunk, false)
				got = append(got, out...)
			}
			assert.Len(t, sess.respBody, maxBufferedResponseBytes)

			out, _ := sess.OnResponseBodyChunk(ctx, []byte("2"), false)
			got = append(got, out...)
			assert.Empty(t, sess.respBody)
			out, _ = sess.OnResponseBodyChunk(ctx, []byte("3"), false)
			assert.Equal(t, "3", string(out))
			assert.Empty(t, director.bodyCalls)

			out, _ = sess.OnResponseBodyChunk(ctx, []byte(usage), true)
			assert.Equal(t, usage, string(out))
			assert.True(t, sess.ResponseComplete())
			assert.Equal(t, []bool{true}, director.bodyCalls)
			assert.Equal(t, maxBufferedResponseBytes+2+len(usage), sess.ResponseSize)
			assert.False(t, sess.FirstTokenTimestamp.IsZero())
			assert.Equal(t, tc.wantUsage, sess.Usage)

			want := slices.Concat([]byte(tc.wantHead), buffered[len(tc.head):], []byte("2"))
			require.True(t, bytes.Equal(want, got), "the session changed or dropped buffered bytes")
		})
	}
}

// Both transports pass the trailers before the final body call, so a buffered
// body is scanned for an SGLang error item after a non-OK grpc-status set the
// response status.
func TestSessionSGLangGRPCErrorItemWithTrailers(t *testing.T) {
	t.Parallel()
	frame := func(item *sglangapiv1.GenerateStreamItem) []byte {
		framed, err := grpcframe.MarshalProto(item)
		require.NoError(t, err)
		return framed
	}
	output := frame(&sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{Frame: &sglangapiv1.GenerateResponse{
		Text: "hi",
		MetaInfo: &sglangapiv1.GenerateMetaInfo{PromptTokens: 3, CompletionTokens: 1,
			FinishReason: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Length{Length: &sglangapiv1.FinishLength{Length: proto.Uint64(1)}}}},
	}}})
	clientError := frame(&sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Error{Error: &sglangapiv1.GenerateStreamError{
		Error: &sglangapiv1.ErrorBody{Code: 400, Message: "bad request"},
	}}})

	tests := []struct {
		name       string
		status     string
		streaming  bool
		body       []byte
		grpcStatus string
		evict      bool
		wantStatus int
		wantCode   string
	}{
		{name: "buffered_error_item", status: "200", body: clientError, grpcStatus: "13", wantStatus: 400, wantCode: errcommon.ModelServerClientError},
		{name: "streamed_error_item", status: "200", streaming: true, body: clientError, grpcStatus: "13", wantStatus: 400, wantCode: errcommon.ModelServerClientError},
		{name: "buffered_without_error_item", status: "200", body: output, grpcStatus: "13", wantCode: errcommon.ModelServerError},
		{name: "buffered_ok_trailers", status: "200", body: output, grpcStatus: grpcframe.StatusOK},
		{name: "error_header_status_kept", status: "503", body: clientError, grpcStatus: "13", wantCode: errcommon.ModelServerError},
		{name: "evicted_after_trailers", status: "200", body: clientError, grpcStatus: "13", evict: true, wantCode: errcommon.ModelServerError},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{
				Director:       &noopDirector{},
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{sglanggrpc.NewSGLangGRPCParser()}, logr.Discard()),
			})
			sess.Request.Headers = map[string]string{":path": sglangapiv1.SglangService_Generate_FullMethodName}
			sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID}
			sess.ModelServerStreaming = tc.streaming
			sess.OnResponseHeaders(ctx, ResponseHeadersInput{Headers: map[string]string{
				reqcommon.PseudoHeaderStatus: tc.status,
				reqcommon.HeaderContentType:  grpcframe.MediaType,
			}})

			sess.OnResponseBodyChunk(ctx, tc.body, false)
			sess.OnResponseTrailers(ctx, map[string]string{grpcframe.HeaderStatus: tc.grpcStatus})
			if tc.evict {
				sess.evicted = true
			}
			sess.OnResponseBodyChunk(ctx, nil, true)

			assert.Equal(t, tc.wantStatus, sess.ResponseStreamErrorStatus)
			assert.Equal(t, tc.wantCode, sess.responseStatusCode)
		})
	}
}

func TestSession_ForwardedToolCallingObservation(t *testing.T) {
	prev := otel.GetTracerProvider()
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	otel.SetTracerProvider(provider)
	t.Cleanup(func() {
		otel.SetTracerProvider(prev)
		_ = provider.Shutdown(context.Background())
	})

	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{
		Director:                    &hookDirector{},
		ParserRegistry:              newTestParserRegistry(),
		ToolCallingTelemetryEnabled: true,
	})
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    reqcommon.PathChatCompletions,
		Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathChatCompletions},
		HasBody: true,
	})
	require.NoError(t, err)
	_, err = sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[]}`), nil)
	require.NoError(t, err)

	sess.OnResponseHeaders(sess.CallContext(), ResponseHeadersInput{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{"content-type": "application/json"},
	})
	respBytes := []byte(`{"choices":[{"message":{"tool_calls":[{"function":{"name":"fn","arguments":"{}"}}]}}]}`)
	out, _ := sess.OnResponseBodyChunk(sess.CallContext(), respBytes, true)
	sess.ObserveForwardedResponse(out, true)
	sess.MarkForwardedResponseComplete()
	sess.Close(ctx)

	ended := recorder.Ended()
	require.Len(t, ended, 1)
	attrs := attribute.NewSet(ended[0].Attributes()...)
	up, ok := attrs.Value(semconv.LLMDToolCallingResponseUpstreamPresentKey)
	require.True(t, ok)
	assert.True(t, up.AsBool())
	fwd, ok := attrs.Value(semconv.LLMDToolCallingResponseForwardedPresentKey)
	require.True(t, ok)
	assert.True(t, fwd.AsBool())
}

func TestSession_OversizedResponseToolCallingIncomplete(t *testing.T) {
	prev := otel.GetTracerProvider()
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	otel.SetTracerProvider(provider)
	t.Cleanup(func() {
		otel.SetTracerProvider(prev)
		_ = provider.Shutdown(context.Background())
	})

	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{
		Director:                    &hookDirector{},
		ParserRegistry:              newTestParserRegistry(),
		ToolCallingTelemetryEnabled: true,
	})
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    reqcommon.PathChatCompletions,
		Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathChatCompletions},
		HasBody: true,
	})
	require.NoError(t, err)
	_, err = sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[]}`), nil)
	require.NoError(t, err)
	sess.OnResponseHeaders(sess.CallContext(), ResponseHeadersInput{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON},
	})

	// The linked proxy forwards a body it does not rewrite while the session buffers it.
	for _, body := range [][]byte{[]byte(`{"choices":[`), bytes.Repeat([]byte(" "), maxBufferedResponseBytes), []byte(`]}`)} {
		sess.OnResponseBodyChunk(sess.CallContext(), body, false)
		sess.ObserveForwardedResponse(body, false)
	}
	sess.OnResponseBodyChunk(sess.CallContext(), nil, true)
	sess.ObserveForwardedResponse(nil, true)
	sess.MarkForwardedResponseComplete()
	sess.Close(ctx)

	ended := recorder.Ended()
	require.Len(t, ended, 1)
	attrs := attribute.NewSet(ended[0].Attributes()...)
	for _, key := range []attribute.Key{
		semconv.LLMDToolCallingResponseUpstreamDetectionIncompleteKey,
		semconv.LLMDToolCallingResponseForwardedDetectionIncompleteKey,
	} {
		incomplete, ok := attrs.Value(key)
		require.True(t, ok)
		assert.True(t, incomplete.AsBool(), string(key))
	}
}

func TestSessionHandleResponseBody_StreamingMetricsAndReset(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	tp := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample()))
	t.Cleanup(func() { require.NoError(t, tp.Shutdown(context.Background())) })

	deps := SessionDeps{
		ParserRegistry: newTestParserRegistry(),
		Director:       &noopDirector{},
	}
	chunks := [][]byte{
		[]byte("data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"usage\":null}\n\n"),
		[]byte("data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\" there\"}}],\"usage\":null}\n\n"),
		[]byte("data: {\"id\":\"chatcmpl-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_tokens\":12}}\n\n"),
		[]byte("data: [DONE]\n\n"),
	}
	itlLabels := map[string]string{
		"model_name":        "model-a",
		"target_model_name": "target-a",
		"fairness_id":       "tenant-a",
		"priority":          "1000",
		"api_surface":       reqcommon.APITypeChatCompletions.String(),
	}
	parserLabels := map[string]string{
		"extension_point": fwkrh.ResponseParsingExtensionPoint,
		"plugin_type":     openai.OpenAIParserType,
		"plugin_name":     openai.OpenAIParserType,
	}

	runRequest := func() trace.SpanContext {
		ctx := logutil.NewTestLoggerIntoContext(t.Context())
		ctx, span := tp.Tracer("engine-test").Start(ctx, "request")
		defer span.End()

		sess := NewSession(ctx, deps)
		sess.IncomingModelName = "model-a"
		sess.TargetModelName = "target-a"
		sess.Priority = 1000
		sess.RequestReceivedTimestamp = time.Now().Add(-time.Second)
		sess.ModelServerStreaming = true
		sess.Request.Headers = map[string]string{":path": reqcommon.PathChatCompletions}
		sess.Response.Headers = map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}
		sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: "tenant-a"}

		for i, chunk := range chunks {
			eos := i == len(chunks)-1
			if eos {
				sess.ResponseCompleteTimestamp = time.Now().Add(time.Millisecond)
			}
			sess.handleResponseBody(ctx, chunk, eos)
		}
		return span.SpanContext()
	}

	assertStreamMetrics := func(wantSpan trace.SpanContext) {
		t.Helper()
		itlHist := findHistogramMetric(t, "llm_d_epp_request_streaming_itl_seconds", itlLabels)
		require.Equal(t, uint64(len(chunks)-1), itlHist.GetSampleCount())
		require.Equal(t, uint64(len(chunks)), histogramSampleCount(t, "llm_d_epp_plugin_duration_seconds", parserLabels))

		var foundExemplar bool
		for _, bucket := range itlHist.GetBucket() {
			if bucket.Exemplar == nil {
				continue
			}
			labels := make(map[string]string, len(bucket.Exemplar.GetLabel()))
			for _, l := range bucket.Exemplar.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			require.Equal(t, wantSpan.TraceID().String(), labels[metricsutil.ExemplarTraceIDLabel])
			require.Equal(t, wantSpan.SpanID().String(), labels[metricsutil.ExemplarSpanIDLabel])
			foundExemplar = true
		}
		require.True(t, foundExemplar, "sampled streaming request must attach a trace exemplar to ITL")
	}

	assertStreamMetrics(runRequest())

	eppmetrics.Reset()
	assertStreamMetrics(runRequest())

	// Single-chunk stream must not create an ITL series.
	eppmetrics.Reset()
	singleCtx := logutil.NewTestLoggerIntoContext(t.Context())
	singleSess := NewSession(singleCtx, deps)
	singleSess.IncomingModelName = "model-a"
	singleSess.TargetModelName = "target-a"
	singleSess.Priority = 1000
	singleSess.RequestReceivedTimestamp = time.Now().Add(-time.Second)
	singleSess.ResponseCompleteTimestamp = time.Now().Add(time.Millisecond)
	singleSess.ModelServerStreaming = true
	singleSess.Request.Headers = map[string]string{":path": reqcommon.PathChatCompletions}
	singleSess.Response.Headers = map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}
	singleSess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: "tenant-a"}
	singleSess.handleResponseBody(singleCtx, chunks[2], true)

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != "llm_d_epp_request_streaming_itl_seconds" {
			continue
		}
		for _, metric := range family.GetMetric() {
			require.False(t, metricHasLabels(metric, itlLabels), "single-chunk stream must not create an ITL series")
		}
	}
}

func TestHandleResponseBody_StreamingChunkAllocs(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	ctx := log.IntoContext(t.Context(), logr.Discard())
	sess := NewSession(ctx, SessionDeps{
		ParserRegistry: newTestParserRegistry(),
		Director:       &noopDirector{},
	})
	sess.IncomingModelName = "meta-llama/Llama-3.1-8B-Instruct"
	sess.TargetModelName = "meta-llama/Llama-3.1-8B-Instruct"
	sess.Priority = 1000
	sess.ModelServerStreaming = true
	sess.Request.Headers = map[string]string{":path": reqcommon.PathChatCompletions}
	sess.Response.Headers = map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}
	sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: "tenant-a"}

	chunk := []byte("data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1740002445,\"model\":\"meta-llama/Llama-3.1-8B-Instruct\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"token\"},\"logprobs\":null,\"finish_reason\":null}],\"usage\":null}\n\n")

	// Warm the first two chunks so parser and per-request metric observers are resolved.
	sess.OnResponseBodyChunk(ctx, chunk, false)
	sess.OnResponseBodyChunk(ctx, chunk, false)

	const maxAllocsPerChunk = 1
	allocs := testing.AllocsPerRun(100, func() {
		sess.OnResponseBodyChunk(ctx, chunk, false)
	})
	if allocs > maxAllocsPerChunk {
		t.Errorf("steady-state streaming chunk allocations regressed: got %.1f, ceiling %d", allocs, maxAllocsPerChunk)
	}
}

func buildBenchSessionResponseHeaders(total int) map[string]string {
	headers := map[string]string{
		":status":       "200",
		"content-type":  "text/event-stream; charset=utf-8",
		"date":          "Fri, 04 Dec 2026 15:00:00 GMT",
		"server":        "uvicorn",
		"cache-control": "no-cache",
		"x-request-id":  "req-bench-0123456789abcdef",
	}
	for i := 0; len(headers) < total; i++ {
		headers[fmt.Sprintf("x-upstream-header-%02d", i)] = fmt.Sprintf("upstream-value-%02d", i)
	}
	return headers
}

func TestSessionBuildResponseHeaderMutations_ConstantAllocsForUnchangedHeaders(t *testing.T) {
	ctx := log.IntoContext(t.Context(), logr.Discard())
	measure := func(count int) float64 {
		sess := NewSession(ctx, SessionDeps{Director: &noopDirector{}})
		headers := buildBenchSessionResponseHeaders(count)
		sess.Response.Headers = headers
		return testing.AllocsPerRun(50, func() {
			_ = sess.buildResponseHeaderMutations(headers, nil, "")
		})
	}

	allocs15 := measure(15)
	allocs40 := measure(40)
	assert.Equal(t, allocs15, allocs40,
		"unchanged upstream headers must not scale response mutation allocations (15 headers: %.1f, 40 headers: %.1f)",
		allocs15, allocs40)
}

// BenchmarkHandleResponseBody_Streaming measures Session.OnResponseBodyChunk across
// a 64-chunk OpenAI SSE stream: 62 content chunks carrying "usage":null,
// one final usage chunk, and the [DONE] terminator.
func BenchmarkHandleResponseBody_Streaming(b *testing.B) {
	eppmetrics.Register()
	eppmetrics.Reset()

	const contentChunks = 62
	contentChunk := []byte("data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1740002445,\"model\":\"meta-llama/Llama-3.1-8B-Instruct\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"token\"},\"logprobs\":null,\"finish_reason\":null}],\"usage\":null}\n\n")
	usageChunk := []byte("data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1740002445,\"model\":\"meta-llama/Llama-3.1-8B-Instruct\",\"choices\":[],\"usage\":{\"prompt_tokens\":128,\"completion_tokens\":62,\"total_tokens\":190}}\n\n")
	doneChunk := []byte("data: [DONE]\n\n")

	logger := crzap.New(crzap.Level(uberzap.NewAtomicLevelAt(zapcore.InfoLevel)))
	ctx := log.IntoContext(context.Background(), logger)
	deps := SessionDeps{
		ParserRegistry: newTestParserRegistry(),
		Director:       &noopDirector{},
	}
	reqHeaders := map[string]string{":path": reqcommon.PathChatCompletions}
	respHeaders := map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}
	schedReq := &fwksched.InferenceRequest{FairnessID: "tenant-a"}
	received := time.Now().Add(-time.Second)

	runStream := func(priority int) {
		sess := newSession(ctx, &deps)
		sess.IncomingModelName = "meta-llama/Llama-3.1-8B-Instruct"
		sess.TargetModelName = "meta-llama/Llama-3.1-8B-Instruct"
		sess.Priority = priority
		sess.RequestReceivedTimestamp = received
		sess.ModelServerStreaming = true
		sess.Request.Headers = reqHeaders
		sess.Response.Headers = respHeaders
		sess.SchedulingRequest = schedReq

		for range contentChunks {
			sess.OnResponseBodyChunk(ctx, contentChunk, false)
		}
		sess.OnResponseBodyChunk(ctx, usageChunk, false)
		sess.OnResponseBodyChunk(ctx, doneChunk, true)
	}

	for _, tc := range []struct {
		name     string
		priority int
	}{
		{name: "priority_0", priority: 0},
		{name: "priority_1000", priority: 1000},
	} {
		b.Run("serial_"+tc.name, func(b *testing.B) {
			eppmetrics.Reset()
			b.ReportAllocs()
			for b.Loop() {
				runStream(tc.priority)
			}
		})

		b.Run("parallel_"+tc.name, func(b *testing.B) {
			eppmetrics.Reset()
			b.ReportAllocs()
			b.ResetTimer()
			b.RunParallel(func(pb *testing.PB) {
				for pb.Next() {
					runStream(tc.priority)
				}
			})
		})
	}
}
