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

package engine

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"
	"google.golang.org/protobuf/proto"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanggrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

// client receives it once the usage-only frame is removed.
const (
	usageStreamContent = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n" +
		"data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
	usageStreamFrame = "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n"
	usageStreamDone  = "data: [DONE]\n\n"
	usageStream      = usageStreamContent + usageStreamFrame + usageStreamDone
	usageStreamWant  = usageStreamContent + usageStreamDone
)

func TestToolCallingResponseSkipsNonRecordingSpan(t *testing.T) {
	provider := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.NeverSample()))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, unsampled := provider.Tracer("test").Start(context.Background(), "request")
	t.Cleanup(func() { unsampled.End() })
	_, disabled := noop.NewTracerProvider().Tracer("test").Start(context.Background(), "request")
	t.Cleanup(func() { disabled.End() })

	for _, tt := range []struct {
		name string
		span trace.Span
	}{
		{name: "nil"},
		{name: "disabled", span: disabled},
		{name: "unsampled", span: unsampled},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if tt.span != nil {
				require.False(t, tt.span.IsRecording())
			}
			for _, eventStream := range []bool{false, true} {
				name := "JSON"
				if eventStream {
					name = "SSE"
				}
				t.Run(name, func(t *testing.T) {
					reqCtx := &Session{
						deps:                           &SessionDeps{},
						toolCallingSurface:             reqcommon.APITypeChatCompletions,
						toolCallingRequest:             true,
						toolCallingResponseEventStream: eventStream,
					}
					payload := []byte(`{"choices":[{"message":{"tool_calls":[{"id":"call_1"}]}}]}`)
					if eventStream {
						payload = []byte("data: " + string(payload) + "\n\n")
						reqCtx.span = tt.span
						reqCtx.observeToolCallingResponse(payload[:3], false, false)
						reqCtx.span = tt.span
						reqCtx.observeToolCallingResponse(payload[:3], false, true)
						assert.Nil(t, reqCtx.toolCallingUpstreamDetector)
						assert.Nil(t, reqCtx.toolCallingForwardedDetector)
						payload = payload[3:]
					}
					reqCtx.span = tt.span
					reqCtx.observeToolCallingResponse(payload, true, false)
					reqCtx.span = tt.span
					reqCtx.observeToolCallingResponse(payload, true, true)
					assert.Nil(t, reqCtx.toolCallingUpstreamDetector)
					assert.Nil(t, reqCtx.toolCallingForwardedDetector)
					assert.False(t, reqCtx.toolCallingUpstreamPresent)
					assert.False(t, reqCtx.toolCallingForwardedPresent)
					assert.False(t, reqCtx.toolCallingResponseRecorded)
				})
			}
			t.Run("interrupted", func(t *testing.T) {
				reqCtx := &Session{deps: &SessionDeps{}, toolCallingRequest: true}
				reqCtx.span = tt.span
				reqCtx.recordToolCallingResponse()
				assert.False(t, reqCtx.toolCallingResponseRecorded)
			})
		})
	}
}

func TestObserveToolCallingResponseRecordsUpstreamAndForwardedPresence(t *testing.T) {
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, span := provider.Tracer("test").Start(context.Background(), "request")

	reqCtx := &Session{
		deps:               &SessionDeps{},
		toolCallingSurface: reqcommon.APITypeChatCompletions,
		toolCallingRequest: true,
	}
	upstream := []byte(`{"model":"internal","choices":[{"message":{"tool_calls":[{"function":{"name":"sentinel_name","arguments":"sentinel_arguments"}}]}}]}`)
	forwarded := []byte(`{"model":"public","choices":[{"message":{"content":"no tool call"}}]}`)
	reqCtx.span = span
	reqCtx.observeToolCallingResponse(upstream, true, false)
	reqCtx.span = span
	reqCtx.observeToolCallingResponse(forwarded, true, true)
	reqCtx.responseComplete, reqCtx.toolCallingForwardedComplete = true, true
	reqCtx.span = span
	reqCtx.recordToolCallingResponse()
	span.End()

	ended := recorder.Ended()
	require.Len(t, ended, 1)
	attributes := make(map[string]bool, len(ended[0].Attributes()))
	for _, attribute := range ended[0].Attributes() {
		attributes[string(attribute.Key)] = attribute.Value.AsBool()
		assert.NotContains(t, attribute.Value.String(), "sentinel_")
	}
	assert.True(t, attributes[string(semconv.LLMDToolCallingResponseUpstreamPresentKey)])
	assert.False(t, attributes[string(semconv.LLMDToolCallingResponseForwardedPresentKey)])
	assert.False(t, attributes[string(semconv.LLMDToolCallingResponseUpstreamDetectionIncompleteKey)])
	assert.False(t, attributes[string(semconv.LLMDToolCallingResponseForwardedDetectionIncompleteKey)])
}

func TestObserveToolCallingResponseReportsOversizedSSEDetection(t *testing.T) {
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, span := provider.Tracer("test").Start(context.Background(), "request")

	reqCtx := &Session{
		deps:                           &SessionDeps{},
		toolCallingSurface:             reqcommon.APITypeChatCompletions,
		toolCallingRequest:             true,
		toolCallingResponseEventStream: true,
	}
	oversized := make([]byte, 2<<20)
	copy(oversized, "data: ")
	for i := len("data: "); i < len(oversized); i++ {
		oversized[i] = 'x'
	}
	reqCtx.span = span
	reqCtx.observeToolCallingResponse(oversized, true, false)
	reqCtx.span = span
	reqCtx.observeToolCallingResponse(oversized, true, true)
	reqCtx.responseComplete, reqCtx.toolCallingForwardedComplete = true, true
	reqCtx.span = span
	reqCtx.recordToolCallingResponse()
	span.End()

	ended := recorder.Ended()
	require.Len(t, ended, 1)
	attributes := make(map[string]bool, len(ended[0].Attributes()))
	for _, attribute := range ended[0].Attributes() {
		attributes[string(attribute.Key)] = attribute.Value.AsBool()
	}
	assert.False(t, attributes[string(semconv.LLMDToolCallingResponseUpstreamPresentKey)])
	assert.False(t, attributes[string(semconv.LLMDToolCallingResponseForwardedPresentKey)])
	assert.True(t, attributes[string(semconv.LLMDToolCallingResponseUpstreamDetectionIncompleteKey)])
	assert.True(t, attributes[string(semconv.LLMDToolCallingResponseForwardedDetectionIncompleteKey)])
}

func TestObserveToolCallingResponseHandlesFragmentedSSE(t *testing.T) {
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, span := provider.Tracer("test").Start(context.Background(), "request")

	reqCtx := &Session{
		deps:                           &SessionDeps{},
		toolCallingSurface:             reqcommon.APITypeMessages,
		toolCallingRequest:             true,
		toolCallingResponseEventStream: true,
	}
	first := []byte("event: content_block_start\ndata: {\"type\":\"content_block_start\",")
	second := []byte("\"content_block\":{\"type\":\"tool_use\"}}\n\n")
	reqCtx.span = span
	reqCtx.observeToolCallingResponse(first, false, false)
	reqCtx.span = span
	reqCtx.observeToolCallingResponse(first, false, true)
	require.False(t, reqCtx.toolCallingUpstreamPresent)
	require.False(t, reqCtx.toolCallingForwardedPresent)
	require.False(t, reqCtx.toolCallingResponseRecorded)
	reqCtx.span = span
	reqCtx.observeToolCallingResponse(second, true, false)
	reqCtx.span = span
	reqCtx.observeToolCallingResponse(second, true, true)
	require.False(t, reqCtx.toolCallingResponseRecorded)
	reqCtx.responseComplete, reqCtx.toolCallingForwardedComplete = true, true
	reqCtx.span = span
	reqCtx.recordToolCallingResponse()

	require.True(t, reqCtx.toolCallingResponseRecorded)
	require.True(t, reqCtx.toolCallingUpstreamPresent)
	require.True(t, reqCtx.toolCallingForwardedPresent)
	span.End()
	ended := recorder.Ended()
	require.Len(t, ended, 1)
	require.ElementsMatch(t, (toolcalling.ResponseSummary{
		ToolCallingRequested:     true,
		UpstreamToolCallPresent:  true,
		ForwardedToolCallPresent: true,
	}).SpanAttributes(), ended[0].Attributes())
}

func TestObserveToolCallingResponseSkipsNonToolRequest(t *testing.T) {
	provider := sdktrace.NewTracerProvider()
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, span := provider.Tracer("test").Start(context.Background(), "request")
	t.Cleanup(func() { span.End() })
	require.True(t, span.IsRecording())

	reqCtx := &Session{deps: &SessionDeps{}, toolCallingSurface: reqcommon.APITypeChatCompletions}
	reqCtx.span = span
	reqCtx.observeToolCallingResponse([]byte(`{"choices":[]}`), true, false)
	reqCtx.span = span
	reqCtx.observeToolCallingResponse([]byte(`{"choices":[]}`), true, true)

	assert.Nil(t, reqCtx.toolCallingUpstreamDetector)
	assert.Nil(t, reqCtx.toolCallingForwardedDetector)
	assert.False(t, reqCtx.toolCallingResponseRecorded)
}

func TestClearToolCallingResponseDetectors(t *testing.T) {
	upstreamDetector, err := toolcalling.NewResponseDetector(reqcommon.APITypeChatCompletions, true)
	require.NoError(t, err)
	forwardedDetector, err := toolcalling.NewResponseDetector(reqcommon.APITypeChatCompletions, true)
	require.NoError(t, err)
	partial := []byte(`data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"sentinel_arguments"}}]}}]}`)
	upstreamDetector.Observe(partial, false)
	forwardedDetector.Observe(partial, false)

	reqCtx := &Session{
		deps:                         &SessionDeps{},
		toolCallingUpstreamDetector:  upstreamDetector,
		toolCallingForwardedDetector: forwardedDetector,
	}
	reqCtx.clearToolCallingResponseDetectors()

	assert.Nil(t, reqCtx.toolCallingUpstreamDetector)
	assert.Nil(t, reqCtx.toolCallingForwardedDetector)
	assert.False(t, upstreamDetector.Observe(nil, true), "closed upstream detector must discard the partial event")
	assert.False(t, forwardedDetector.Observe(nil, true), "closed forwarded detector must discard the partial event")
}

// filterChunks runs chunks through one usage frame filter, ending the stream on the last.
func filterChunks(chunks ...string) string {
	var f usageFrameFilter
	var out strings.Builder
	for i, chunk := range chunks {
		out.Write(f.filter([]byte(chunk), i == len(chunks)-1))
	}
	return out.String()
}

func TestUsageFrameFilter(t *testing.T) {
	t.Parallel()

	crlf := strings.ReplaceAll(usageStream, "\n", "\r\n")
	crlfWant := strings.ReplaceAll(usageStreamWant, "\n", "\r\n")
	for _, tc := range []struct{ name, stream, want string }{
		{"LF", usageStream, usageStreamWant},
		{"CRLF", crlf, crlfWant},
	} {
		t.Run(tc.name+" split at every offset", func(t *testing.T) {
			for i := 0; i <= len(tc.stream); i++ {
				require.Equal(t, tc.want, filterChunks(tc.stream[:i], tc.stream[i:]), "split at %d", i)
			}
		})
		t.Run(tc.name+" one byte per chunk", func(t *testing.T) {
			chunks := make([]string, len(tc.stream))
			for i := range tc.stream {
				chunks[i] = tc.stream[i : i+1]
			}
			require.Equal(t, tc.want, filterChunks(chunks...))
		})
	}

	tests := []struct {
		name   string
		chunks []string
		want   string
	}{
		{
			name:   "usage beside choices is the stream's own",
			chunks: []string{"data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":5}}\n\n" + usageStreamDone},
			want:   "data: {\"choices\":[{\"delta\":{}}],\"usage\":{\"prompt_tokens\":5}}\n\n" + usageStreamDone,
		},
		{
			name:   "unterminated usage frame at end of stream",
			chunks: []string{usageStreamContent, strings.TrimRight(usageStreamFrame, "\n")},
			want:   usageStreamContent,
		},
		{
			name:   "line after the frame is kept when it is not blank",
			chunks: []string{strings.TrimSuffix(usageStreamFrame, "\n") + usageStreamDone},
			want:   usageStreamDone,
		},
		{
			name:   "stream without a usage frame",
			chunks: []string{usageStreamContent, usageStreamDone},
			want:   usageStreamContent + usageStreamDone,
		},
		{
			name: "vllm_generate_stream",
			chunks: []string{
				generateStreamContent,
				"data: {\"request_id\":\"r\",\"output_mode\":\"tokens\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3},\"metrics\":{\"speculative_decoding\":{}}}\n\n",
				usageStreamDone,
			},
			want: generateStreamContent + usageStreamDone,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, filterChunks(tc.chunks...))
		})
	}
}

// generateStreamContent is a content frame of vLLM's /inference/v1/generate
// stream, which carries "usage": null beside its choice.
const generateStreamContent = "data: {\"request_id\":\"r\",\"output_mode\":\"tokens\",\"choices\":[{\"index\":0,\"token_ids\":[42],\"finish_reason\":null}],\"usage\":null}\n\n"

func TestUsageFrameFilterHoldsOnlyAPartialLine(t *testing.T) {
	t.Parallel()

	var f usageFrameFilter
	chunk := []byte(usageStreamContent)
	out := f.filter(chunk, false)
	require.Equal(t, usageStreamContent, string(out))
	require.Same(t, &chunk[0], &out[0], "a chunk with nothing to drop is forwarded without a copy")

	require.Empty(t, f.filter([]byte(usageStreamDone[:7]), false), "a partial line waits for its end")
	require.Equal(t, usageStreamDone, string(f.filter([]byte(usageStreamDone[7:]), false)))
}

func TestUsageFrameFilterForwardsLongLineEarly(t *testing.T) {
	t.Parallel()

	var f usageFrameFilter
	head := "data: " + strings.Repeat("x", maxUsageFrameBytes)
	require.Equal(t, head, string(f.filter([]byte(head), false)), "a line longer than any usage frame is not held")
	require.Equal(t, "y", string(f.filter([]byte("y"), false)))
	require.Equal(t, "z\n\n"+usageStreamDone, string(f.filter([]byte("z\n\n"+usageStreamFrame+usageStreamDone), true)))
}

// A line held across many chunks must not be re-copied on every chunk: the
// held buffer keeps its spare capacity, so allocations stay logarithmic in the
// number of chunks rather than one per chunk.
func TestUsageFrameFilterHoldsLineWithoutCopyingPerChunk(t *testing.T) {
	const chunks = 200
	piece := []byte("xxxxxxxxxxxxxxxxxxxx")
	allocs := testing.AllocsPerRun(5, func() {
		var f usageFrameFilter
		for range chunks {
			f.filter(piece, false)
		}
	})
	require.Less(t, allocs, float64(chunks/4), "a held line was re-copied on every chunk")
}

func TestDropRequestedUsageFrame(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name        string
		requested   bool
		contentType string
		want        string
	}{
		{"requested on an event stream", true, "text/event-stream; charset=utf-8", usageStreamWant},
		{"not requested", false, "text/event-stream", usageStream},
		{"requested on a JSON reply", true, "application/json", usageStream},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &Session{
				deps: &SessionDeps{},
				RequestContext: requestcontrol.RequestContext{
					StreamUsageRequested: tc.requested,
					Response:             &requestcontrol.Response{Headers: map[string]string{reqcommon.HeaderContentType: tc.contentType}},
				},
			}
			require.Equal(t, tc.want, string(reqCtx.dropRequestedUsageFrame([]byte(usageStream), true)))
		})
	}
}

func TestCompleteSSELines(t *testing.T) {
	t.Parallel()

	oversized := strings.Repeat("x", maxSSELineBytes)
	tests := []struct {
		name   string
		chunks []string
		want   []string // parser input per chunk
	}{
		{
			name:   "partial line carried to the next chunk",
			chunks: []string{"a\nb", "c", "d\ne", "f"},
			want:   []string{"a\n", "", "bcd\n", "ef"},
		},
		{
			name:   "final chunk returned whole with the carry",
			chunks: []string{"a\nb", "c\nd"},
			want:   []string{"a\n", "bc\nd"},
		},
		{
			name:   "oversized line dropped up to its newline",
			chunks: []string{"a\n" + oversized, "x", "tail\nb\n", "c"},
			want:   []string{"a\n", "", "b\n", "c"},
		},
		{
			name:   "oversized tail in one chunk dropped up to its newline",
			chunks: []string{"a\n" + oversized + "x", "tail\nb\n", "c"},
			want:   []string{"a\n", "b\n", "c"},
		},
		{
			name:   "oversized complete line dropped without skipping the next chunk",
			chunks: []string{"a\n" + oversized + "x\n", "b\n"},
			want:   []string{"a\n", "b\n"},
		},
		{
			name:   "short lines over the cap in total kept",
			chunks: []string{strings.Repeat(strings.Repeat("y", 1023)+"\n", 5000), "b\n"},
			want:   []string{strings.Repeat(strings.Repeat("y", 1023)+"\n", 5000), "b\n"},
		},
		{
			name:   "oversized last line at end of stream dropped",
			chunks: []string{"a\n" + oversized, "x"},
			want:   []string{"a\n", ""},
		},
		{
			name:   "oversized tail of the final chunk dropped",
			chunks: []string{"a\n", "b\n" + oversized + "x"},
			want:   []string{"a\n", "b\n"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &Session{deps: &SessionDeps{}}
			for i, chunk := range tc.chunks {
				got := completeSSELines(context.Background(), reqCtx, []byte(chunk), i == len(tc.chunks)-1)
				assert.Equal(t, tc.want[i], string(got), "chunk %d", i)
			}
		})
	}
}

// The Anthropic streaming format reports prompt tokens in message_start and completion
// tokens in a message_delta that reaches the EPP in a later chunk.

func TestRewriteModelName(t *testing.T) {
	tests := []struct {
		name          string
		body          string
		targetModel   string
		incomingModel string
		want          string
		wantMutated   bool
	}{
		{
			name:          "non-streaming response with model rewrite",
			body:          `{"id":"cmpl-123","model":"vllm-backend-01","choices":[]}`,
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          `{"id":"cmpl-123","model":"gpt-4-proxy","choices":[]}`,
			wantMutated:   true,
		},
		{
			name:          "streaming SSE chunk with model rewrite",
			body:          `data: {"id":"cmpl-123","model":"vllm-backend-01","choices":[]}` + "\n\n",
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          `data: {"id":"cmpl-123","model":"gpt-4-proxy","choices":[]}` + "\n\n",
			wantMutated:   true,
		},
		{
			name:          "no rewrite when names are the same",
			body:          `{"model":"same-model"}`,
			targetModel:   "same-model",
			incomingModel: "same-model",
			want:          `{"model":"same-model"}`,
			wantMutated:   false,
		},
		{
			name:          "no rewrite when target is empty",
			body:          `{"model":"some-model"}`,
			targetModel:   "",
			incomingModel: "gpt-4-proxy",
			want:          `{"model":"some-model"}`,
			wantMutated:   false,
		},
		{
			name:          "no rewrite when incoming is empty",
			body:          `{"model":"some-model"}`,
			targetModel:   "some-model",
			incomingModel: "",
			want:          `{"model":"some-model"}`,
			wantMutated:   false,
		},
		{
			name:          "model field with space after colon",
			body:          `{"model": "vllm-backend-01"}`,
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          `{"model": "gpt-4-proxy"}`,
			wantMutated:   true,
		},
		{
			name:          "body without model field is unchanged",
			body:          `{"id":"cmpl-123","choices":[]}`,
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          `{"id":"cmpl-123","choices":[]}`,
			wantMutated:   false,
		},
		{
			name:          "DONE marker is not affected",
			body:          "data: [DONE]\n",
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          "data: [DONE]\n",
			wantMutated:   false,
		},
		{
			name:          "empty body is unchanged",
			body:          "",
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          "",
			wantMutated:   false,
		},
		{
			name:          "equal-length model rewrite in place",
			body:          `data: {"id":"cmpl-1","model":"vllm-backend-01","choices":[]}` + "\n\n",
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			want:          `data: {"id":"cmpl-1","model":"public-model-01","choices":[]}` + "\n\n",
			wantMutated:   true,
		},
		{
			name:          "equal-length multiple occurrences in one chunk",
			body:          `data: {"model":"vllm-backend-01"}` + "\n\n" + `data: {"model":"vllm-backend-01"}` + "\n\n",
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			want:          `data: {"model":"public-model-01"}` + "\n\n" + `data: {"model":"public-model-01"}` + "\n\n",
			wantMutated:   true,
		},
		{
			name:          "shorter replacement multiple occurrences in one chunk",
			body:          `data: {"model":"meta-llama/Llama-3.1-8B-Instruct"}` + "\n\n" + `data: {"model":"meta-llama/Llama-3.1-8B-Instruct"}` + "\n\n",
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "llama-8b",
			want:          `data: {"model":"llama-8b"}` + "\n\n" + `data: {"model":"llama-8b"}` + "\n\n",
			wantMutated:   true,
		},
		{
			name:          "longer replacement multiple occurrences in one chunk",
			body:          `data: {"model":"llama-8b"}` + "\n\n" + `data: {"model":"llama-8b"}` + "\n\n",
			targetModel:   "llama-8b",
			incomingModel: "meta-llama/Llama-3.1-8B-Instruct",
			want:          `data: {"model":"meta-llama/Llama-3.1-8B-Instruct"}` + "\n\n" + `data: {"model":"meta-llama/Llama-3.1-8B-Instruct"}` + "\n\n",
			wantMutated:   true,
		},
		{
			name:          "spaced model field multiple occurrences",
			body:          `data: {"model": "vllm-backend-01"}` + "\n\n" + `data: {"model": "vllm-backend-01"}` + "\n\n",
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
			want:          `data: {"model": "gpt-4-proxy"}` + "\n\n" + `data: {"model": "gpt-4-proxy"}` + "\n\n",
			wantMutated:   true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &Session{
				deps: &SessionDeps{},
				RequestContext: requestcontrol.RequestContext{
					TargetModelName:   tc.targetModel,
					IncomingModelName: tc.incomingModel,
				},
			}
			got, mutated := reqCtx.rewriteModelName([]byte(tc.body))
			assert.Equal(t, tc.want, string(got))
			assert.Equal(t, tc.wantMutated, mutated)
		})
	}
}

func TestRewriteModelName_ReusesStateAcrossChunks(t *testing.T) {
	reqCtx := &Session{
		deps: &SessionDeps{},
		RequestContext: requestcontrol.RequestContext{
			TargetModelName:   "vllm-backend-01",
			IncomingModelName: "gpt-4-proxy",
		},
	}

	chunks := []struct {
		in          string
		want        string
		wantMutated bool
	}{
		{
			in:          `data: {"id":"1","model":"vllm-backend-01","choices":[{"delta":{"content":"a"}}]}` + "\n\n",
			want:        `data: {"id":"1","model":"gpt-4-proxy","choices":[{"delta":{"content":"a"}}]}` + "\n\n",
			wantMutated: true,
		},
		{
			in:          `data: {"id":"2","model":"vllm-backend-01","choices":[{"delta":{"content":"longer text payload in chunk two"}}]}` + "\n\n",
			want:        `data: {"id":"2","model":"gpt-4-proxy","choices":[{"delta":{"content":"longer text payload in chunk two"}}]}` + "\n\n",
			wantMutated: true,
		},
		{
			in:          "data: [DONE]\n\n",
			want:        "data: [DONE]\n\n",
			wantMutated: false,
		},
	}
	for _, chunk := range chunks {
		got, mutated := reqCtx.rewriteModelName([]byte(chunk.in))
		assert.Equal(t, chunk.want, string(got))
		assert.Equal(t, chunk.wantMutated, mutated)
	}

	// Updating the model names refreshes the cached needles.
	reqCtx.TargetModelName = "model-a"
	reqCtx.IncomingModelName = "model-b"
	in := []byte(`{"model":"model-a"}`)
	got, mutated := reqCtx.rewriteModelName(in)
	assert.True(t, mutated)
	assert.Equal(t, `{"model":"model-b"}`, string(got))
	assert.Equal(t, &in[0], &got[0], "equal-length rewrite should mutate in place")
}

func TestRewriteModelName_Allocs(t *testing.T) {
	equalLenBody := []byte(`data: {"id":"chatcmpl-1","model":"vllm-backend-01","choices":[{"index":0,"delta":{"content":"token"}}],"usage":null}` + "\n\n")
	cases := []struct {
		name          string
		body          []byte
		targetModel   string
		incomingModel string
		contentType   string
		wantMutated   bool
	}{
		{
			name:          "equal_length",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			wantMutated:   true,
		},
		{
			name:          "shorter",
			body:          []byte(`data: {"id":"chatcmpl-1","model":"meta-llama/Llama-3.1-8B-Instruct","choices":[{"index":0,"delta":{"content":"token"}}],"usage":null}` + "\n\n"),
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "llama-8b",
			wantMutated:   true,
		},
		{
			name:          "longer",
			body:          []byte(`data: {"id":"chatcmpl-1","model":"llama-8b","choices":[{"index":0,"delta":{"content":"token"}}],"usage":null}` + "\n\n"),
			targetModel:   "llama-8b",
			incomingModel: "meta-llama/Llama-3.1-8B-Instruct",
			wantMutated:   true,
		},
		{
			name:          "spaced",
			body:          []byte(`data: {"id": "chatcmpl-1", "model": "meta-llama/Llama-3.1-8B-Instruct", "choices": [{"delta": {"content": "token"}}]}` + "\n\n"),
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "llama-8b",
			wantMutated:   true,
		},
		{
			name:          "no_match",
			body:          []byte("data: [DONE]\n\n"),
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "llama-8b",
			wantMutated:   false,
		},
		{
			name:          "same_model",
			body:          []byte(`data: {"id":"chatcmpl-1","model":"meta-llama/Llama-3.1-8B-Instruct","choices":[]}` + "\n\n"),
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "meta-llama/Llama-3.1-8B-Instruct",
			wantMutated:   false,
		},
		{
			name:          "content_type_json_with_charset",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "application/json; charset=utf-8",
			wantMutated:   true,
		},
		{
			name:          "content_type_uppercase_json",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "APPLICATION/JSON",
			wantMutated:   true,
		},
		{
			name:          "content_type_event_stream",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "text/event-stream; charset=utf-8",
			wantMutated:   true,
		},
		{
			name:          "content_type_uppercase_problem_json",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "Application/Problem+JSON",
			wantMutated:   true,
		},
		{
			name:          "content_type_grpc_skipped",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   grpcframe.MediaType,
			wantMutated:   false,
		},
		{
			name:          "content_type_uppercase_grpc_skipped",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "APPLICATION/GRPC+PROTO",
			wantMutated:   false,
		},
		{
			name:          "content_type_uppercase_audio_skipped",
			body:          equalLenBody,
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
			contentType:   "Audio/PCM",
			wantMutated:   false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &Session{
				deps: &SessionDeps{},
				RequestContext: requestcontrol.RequestContext{
					TargetModelName:   tc.targetModel,
					IncomingModelName: tc.incomingModel,
				},
			}
			if tc.contentType != "" {
				reqCtx.Response = &requestcontrol.Response{Headers: map[string]string{reqcommon.HeaderContentType: tc.contentType}}
			}
			work := make([]byte, len(tc.body))
			copy(work, tc.body)
			_, mutated := reqCtx.rewriteModelName(work)
			require.Equal(t, tc.wantMutated, mutated)

			allocs := testing.AllocsPerRun(100, func() {
				copy(work, tc.body)
				_, _ = reqCtx.rewriteModelName(work)
			})
			assert.Zero(t, allocs, "steady-state chunk rewrite should not allocate")
		})
	}

	t.Run("first_chunk_with_precomputed_needles", func(t *testing.T) {
		body := []byte(`data: {"id":"chatcmpl-1","model":"llama-8b","choices":[{"delta":{"content":"token"}}]}` + "\n\n")
		var rewriter modelNameRewriter
		rewriter.init("llama-8b", "meta-llama/Llama-3.1-8B-Instruct")
		allocs := testing.AllocsPerRun(100, func() {
			rewriter.buf = nil
			_, _ = rewriter.rewrite(body, "llama-8b", "meta-llama/Llama-3.1-8B-Instruct")
		})
		assert.LessOrEqual(t, allocs, float64(1), "first differing-length chunk should allocate at most the output buffer")
	})
}

func TestRewriteModelName_ContentTypes(t *testing.T) {
	t.Parallel()
	const (
		target   = "llama-canary"
		incoming = "llama"
		body     = `{"model":"llama-canary"}`
		rewrote  = `{"model":"llama"}`
	)

	type headerCase struct {
		name          string
		respCT        string
		respEnc       string
		grpcStatus    string
		requestIsGRPC bool
	}
	newSess := func(tc headerCase) *Session {
		respHeaders := map[string]string{reqcommon.HeaderContentType: tc.respCT}
		if tc.respEnc != "" {
			respHeaders[reqcommon.HeaderContentEncoding] = tc.respEnc
		}
		return &Session{
			RequestContext: requestcontrol.RequestContext{
				TargetModelName:    target,
				IncomingModelName:  incoming,
				ResponseGRPCStatus: tc.grpcStatus,
				Response:           &requestcontrol.Response{Headers: respHeaders},
			},
			requestIsGRPC: tc.requestIsGRPC,
		}
	}

	rewritable := []headerCase{
		{name: "empty_content_type", respCT: ""},
		{name: "application_json", respCT: reqcommon.ContentTypeJSON},
		{name: "application_json_charset", respCT: "application/json; charset=utf-8"},
		{name: "application_json_whitespace", respCT: " application/json ; charset=utf-8"},
		{name: "application_json_uppercase", respCT: "APPLICATION/JSON"},
		{name: "application_json_identity_encoding", respCT: reqcommon.ContentTypeJSON, respEnc: "identity"},
		{name: "application_json_uppercase_identity_encoding", respCT: reqcommon.ContentTypeJSON, respEnc: "IDENTITY"},
		{name: "text_event_stream", respCT: reqcommon.MediaTypeEventStream},
		{name: "text_event_stream_charset", respCT: "text/event-stream; charset=utf-8"},
		{name: "problem_json", respCT: "application/problem+json"},
		{name: "problem_json_uppercase_suffix", respCT: "application/problem+JSON"},
		{name: "vnd_json_with_param", respCT: "application/vnd.api+json; charset=utf-8"},
	}

	for _, tc := range rewritable {
		t.Run("rewrites_"+tc.name, func(t *testing.T) {
			t.Parallel()
			sess := newSess(tc)

			got, mutated := sess.rewriteModelName([]byte(body))
			assert.True(t, mutated)
			assert.Equal(t, rewrote, string(got))

			streamed := sess.rewriteStreamedModelName([]byte(body+`"`), false)
			assert.Equal(t, rewrote, string(streamed))
			assert.Equal(t, `"`, string(sess.modelNameRewriteCarry))
		})
	}

	skipped := []headerCase{
		{name: "grpc", respCT: grpcframe.MediaType},
		{name: "grpc_proto", respCT: grpcframe.MediaType + "+proto"},
		{name: "grpc_json", respCT: grpcframe.MediaType + "+json"},
		{name: "grpc_json_with_param", respCT: "application/grpc+json; charset=utf-8"},
		{name: "grpc_uppercase", respCT: "APPLICATION/GRPC"},
		{name: "grpc_web_json", respCT: "application/grpc-web+json"},
		{name: "grpc_web_text_json", respCT: "application/grpc-web-text+json"},
		{name: "connect_json", respCT: "application/connect+json"},
		{name: "empty_resp_on_grpc_request", respCT: "", requestIsGRPC: true},
		{name: "empty_resp_with_grpc_status", respCT: "", grpcStatus: grpcframe.StatusOK},
		{name: "json_with_gzip_encoding", respCT: reqcommon.ContentTypeJSON, respEnc: "gzip"},
		{name: "json_with_deflate_encoding", respCT: reqcommon.ContentTypeJSON, respEnc: "deflate"},
		{name: "json_with_zstd_encoding", respCT: reqcommon.ContentTypeJSON, respEnc: "zstd"},
		{name: "json_with_gzip_and_identity_encoding", respCT: reqcommon.ContentTypeJSON, respEnc: "gzip, identity"},
		{name: "event_stream_with_br_encoding", respCT: reqcommon.MediaTypeEventStream, respEnc: "br"},
		{name: "empty_content_type_with_gzip_encoding", respCT: "", respEnc: "gzip"},
		{name: "whitespace_only_content_type", respCT: "   "},
		{name: "ambiguous_multi_value_plus_json", respCT: "text/plain, application/problem+json"},
		{name: "malformed_second_slash_json", respCT: "application/foo/bar+json"},
		{name: "malformed_no_slash_json", respCT: "foo+json"},
		{name: "malformed_empty_subtype_json", respCT: "application/+json"},
		{name: "malformed_bare_plus_json", respCT: "+json"},
		{name: "malformed_empty_type_json", respCT: "/a+json"},
		{name: "audio_mpeg", respCT: "audio/mpeg"},
		{name: "video_mp4", respCT: "video/mp4"},
		{name: "octet_stream", respCT: "application/octet-stream"},
		{name: "text_plain", respCT: "text/plain; charset=utf-8"},
		{name: "text_vtt", respCT: "text/vtt"},
		{name: "subrip", respCT: "application/x-subrip"},
	}

	for _, tc := range skipped {
		t.Run("skips_"+tc.name, func(t *testing.T) {
			t.Parallel()
			sess := newSess(tc)

			got, mutated := sess.rewriteModelName([]byte(body))
			assert.False(t, mutated)
			assert.Equal(t, body, string(got))

			chunk := []byte(body + `"`)
			streamed := sess.rewriteStreamedModelName(chunk, false)
			assert.Equal(t, string(chunk), string(streamed))
			assert.Empty(t, sess.modelNameRewriteCarry)
		})
	}
}

func TestRewriteStreamedModelName_FlushesCarryWhenRewritingDisablesMidStream(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{Director: &noopDirector{}})
	sess.IncomingModelName = "llama"
	sess.TargetModelName = "llama-canary"
	sess.OnResponseHeaders(ctx, ResponseHeadersInput{Headers: map[string]string{}})

	first := sess.rewriteStreamedModelName([]byte(`prefix"`), false)
	assert.Equal(t, "prefix", string(first))
	assert.Equal(t, `"`, string(sess.modelNameRewriteCarry))

	// Simulates ResponseTrailers recording grpc-status before the end-of-stream flush.
	sess.OnResponseTrailers(ctx, map[string]string{grpcframe.HeaderStatus: grpcframe.StatusOK})
	flushed := sess.rewriteStreamedModelName([]byte("tail"), true)
	assert.Equal(t, `"tail`, string(flushed))
	assert.Empty(t, sess.modelNameRewriteCarry)
}

func TestSessionOnResponseHeaders_LengthChangesSkipsNonRewritableResponses(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name              string
		headers           map[string]string
		duplicates        sets.Set[string]
		opaqueResponse    bool
		wantBodyMode      BodyMode
		wantLengthChanges bool
	}{
		{
			name:              "json_rewritten",
			headers:           map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON},
			wantBodyMode:      BodyModeBuffer,
			wantLengthChanges: true,
		},
		{
			name:              "opaque_json_skipped",
			headers:           map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON},
			opaqueResponse:    true,
			wantBodyMode:      BodyModeOpaque,
			wantLengthChanges: false,
		},
		{
			name:              "grpc_skipped",
			headers:           map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType},
			wantBodyMode:      BodyModeBuffer,
			wantLengthChanges: false,
		},
		{
			name:              "audio_skipped",
			headers:           map[string]string{reqcommon.HeaderContentType: "audio/mpeg"},
			wantBodyMode:      BodyModeBuffer,
			wantLengthChanges: false,
		},
		{
			name:              "duplicate_content_encoding_skipped",
			headers:           map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON, reqcommon.HeaderContentEncoding: "identity"},
			duplicates:        sets.New(reqcommon.HeaderContentEncoding),
			wantBodyMode:      BodyModeBuffer,
			wantLengthChanges: false,
		},
		{
			name:              "duplicate_content_type_skipped",
			headers:           map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON},
			duplicates:        sets.New(reqcommon.HeaderContentType),
			wantBodyMode:      BodyModeBuffer,
			wantLengthChanges: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{Director: &noopDirector{}})
			sess.IncomingModelName = "llama"
			sess.TargetModelName = "llama-canary"
			sess.opaqueResponse = tc.opaqueResponse

			action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
				Headers:    tc.headers,
				Duplicates: tc.duplicates,
			})
			assert.Equal(t, tc.wantBodyMode, action.BodyMode)
			assert.Equal(t, tc.wantLengthChanges, action.LengthChanges)
		})
	}

	t.Run("repopulation_resets_cached_rewrite_state", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: &noopDirector{}})
		sess.IncomingModelName = "llama"
		sess.TargetModelName = "llama-canary"

		first := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
			Headers:    map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON},
			Duplicates: sets.New(reqcommon.HeaderContentEncoding),
		})
		assert.False(t, first.LengthChanges)
		assert.False(t, sess.canRewriteResponseModelName())

		second := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
			Headers: map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON},
		})
		assert.True(t, second.LengthChanges)
		assert.True(t, sess.canRewriteResponseModelName())
	})
}

// TestRewriteStreamedModelName drives one streamed response through the rewrite chunk by
// chunk. An occurrence that straddles a chunk boundary is rewritten once it completes,
// and only the bytes that could still become an occurrence are held back, so the test
// asserts each chunk's output rather than the concatenated stream.
func TestRewriteStreamedModelName(t *testing.T) {
	tests := []struct {
		name          string
		targetModel   string
		incomingModel string
		chunks        []string
		want          []string
	}{
		{
			name:          "compact encoding in one chunk",
			targetModel:   "llama-canary",
			incomingModel: "llama",
			chunks:        []string{`{"model":"llama-canary","x":1}`},
			want:          []string{`{"model":"llama","x":1}`},
		},
		{
			name:          "spaced encoding in one chunk",
			targetModel:   "llama-canary",
			incomingModel: "llama",
			chunks:        []string{`{"model": "llama-canary","x":1}`},
			want:          []string{`{"model": "llama","x":1}`},
		},
		{
			name:          "compact occurrence split inside the model name",
			targetModel:   "llama-canary",
			incomingModel: "llama",
			chunks:        []string{`{"model":"llama-`, `canary","x":1}`},
			want:          []string{`{`, `"model":"llama","x":1}`},
		},
		{
			name:          "spaced occurrence split inside the model name",
			targetModel:   "llama-canary",
			incomingModel: "llama",
			chunks:        []string{`{"model": "llama-`, `canary","x":1}`},
			want:          []string{`{`, `"model": "llama","x":1}`},
		},
		{
			name:          "carry held across two boundaries",
			targetModel:   "llama-canary",
			incomingModel: "llama",
			chunks:        []string{`{"model":`, `"llama-`, `canary","x":1}`},
			want:          []string{`{`, ``, `"model":"llama","x":1}`},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &Session{deps: &SessionDeps{}, RequestContext: requestcontrol.RequestContext{TargetModelName: tc.targetModel, IncomingModelName: tc.incomingModel}}
			got := make([]string, len(tc.chunks))
			for i, chunk := range tc.chunks {
				got[i] = string(reqCtx.rewriteStreamedModelName([]byte(chunk), i == len(tc.chunks)-1))
			}
			assert.Equal(t, tc.want, got)
		})
	}

	t.Run("one-byte chunks", func(t *testing.T) {
		const body = `{"model":"llama-canary"}`
		reqCtx := &Session{deps: &SessionDeps{}, RequestContext: requestcontrol.RequestContext{TargetModelName: "llama-canary", IncomingModelName: "llama"}}

		got := make([]string, 0, len(body))
		for i := 0; i < len(body); i++ {
			got = append(got, string(reqCtx.rewriteStreamedModelName([]byte{body[i]}, i == len(body)-1)))
		}

		// The opening brace passes through; the occurrence is then held one byte at a time
		// until its closing quote arrives, which rewrites it and releases all but the
		// quote; the next chunk joins that quote with the closing brace.
		want := append([]string{"{"}, make([]string, len(`"model":"llama-canary`))...)
		want = append(want, `"model":"llama`, `"}`)
		assert.Equal(t, want, got)
	})
}

func BenchmarkRewriteModelName(b *testing.B) {
	cases := []struct {
		name          string
		body          []byte
		targetModel   string
		incomingModel string
	}{
		{
			name:          "equal_length",
			body:          []byte(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1740002445,"model":"vllm-backend-01","choices":[{"index":0,"delta":{"content":"token"},"logprobs":null,"finish_reason":null}],"usage":null}` + "\n\n"),
			targetModel:   "vllm-backend-01",
			incomingModel: "public-model-01",
		},
		{
			name:          "shorter",
			body:          []byte(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1740002445,"model":"meta-llama/Llama-3.1-8B-Instruct","choices":[{"index":0,"delta":{"content":"token"},"logprobs":null,"finish_reason":null}],"usage":null}` + "\n\n"),
			targetModel:   "meta-llama/Llama-3.1-8B-Instruct",
			incomingModel: "llama-8b",
		},
		{
			name:          "longer",
			body:          []byte(`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1740002445,"model":"llama-8b","choices":[{"index":0,"delta":{"content":"token"},"logprobs":null,"finish_reason":null}],"usage":null}` + "\n\n"),
			targetModel:   "llama-8b",
			incomingModel: "meta-llama/Llama-3.1-8B-Instruct",
		},
		{
			name:          "spaced",
			body:          []byte(`data: {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1740002445, "model": "vllm-backend-01", "choices": [{"index": 0, "delta": {"content": "token"}}], "usage": null}` + "\n\n"),
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
		},
		{
			name:          "no_match",
			body:          []byte("data: [DONE]\n\n"),
			targetModel:   "vllm-backend-01",
			incomingModel: "gpt-4-proxy",
		},
	}

	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			reqCtx := &Session{
				deps: &SessionDeps{},
				RequestContext: requestcontrol.RequestContext{
					TargetModelName:   tc.targetModel,
					IncomingModelName: tc.incomingModel,
				},
			}
			work := make([]byte, len(tc.body))
			copy(work, tc.body)
			_, _ = reqCtx.rewriteModelName(work)

			b.ReportAllocs()
			for b.Loop() {
				copy(work, tc.body)
				_, _ = reqCtx.rewriteModelName(work)
			}
		})
	}
}

// BenchmarkObserveToolCallingResponse includes span creation, response observation,
// deferred response finalization, detector cleanup, and span completion. Providers
// have no exporters; the benchmark measures local work for one complete response.
func BenchmarkObserveToolCallingResponse(b *testing.B) {
	ctx := context.Background()
	recording := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample()))
	unsampled := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.NeverSample()))
	b.Cleanup(func() {
		if err := recording.Shutdown(ctx); err != nil {
			b.Fatal(err)
		}
		if err := unsampled.Shutdown(ctx); err != nil {
			b.Fatal(err)
		}
	})

	for _, size := range []int{1024, 64 * 1024} {
		padding := strings.Repeat("x", size)
		for _, api := range []struct {
			surface reqcommon.APIType
			json    string
			sse     string
		}{
			{
				surface: reqcommon.APITypeChatCompletions,
				json:    `{"choices":[{"message":{"content":"` + padding + `","tool_calls":[{"id":"call_1","type":"function","function":{"name":"sentinel_name","arguments":"{}"}}]}}]}`,
				sse:     "data: " + `{"choices":[{"delta":{"content":"` + padding + `"}}]}` + "\n\ndata: " + `{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"sentinel_name","arguments":"{}"}}]}}]}` + "\n\n",
			},
			{
				surface: reqcommon.APITypeMessages,
				json:    `{"content":[{"type":"text","text":"` + padding + `"},{"type":"tool_use","id":"call_1","name":"sentinel_name","input":{}}]}`,
				sse:     "event: content_block_delta\ndata: " + `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"` + padding + `"}}` + "\n\nevent: content_block_start\ndata: " + `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"call_1","name":"sentinel_name","input":{}}}` + "\n\n",
			},
		} {
			for _, mode := range []struct {
				name        string
				body        []byte
				eventStream bool
			}{
				{name: "JSON", body: []byte(api.json)},
				{name: "SSE", body: []byte(api.sse), eventStream: true},
			} {
				chunks := [][]byte{mode.body}
				if mode.eventStream {
					chunks = nil
					for offset := 0; offset < len(mode.body); offset += 128 {
						chunks = append(chunks, mode.body[offset:min(offset+128, len(mode.body))])
					}
				}
				detector, err := toolcalling.NewResponseDetector(api.surface, mode.eventStream)
				if err != nil {
					b.Fatal(err)
				}
				for i, chunk := range chunks {
					if found := detector.Observe(chunk, i == len(chunks)-1); i == len(chunks)-1 && !found {
						b.Fatal("benchmark response must contain a detectable tool call")
					}
				}
				for _, tracing := range []struct {
					name     string
					provider trace.TracerProvider
				}{
					{name: "disabled", provider: noop.NewTracerProvider()},
					{name: "unsampled", provider: unsampled},
					{name: "recording", provider: recording},
				} {
					for _, toolRequest := range []bool{false, true} {
						request := "non_tool"
						if toolRequest {
							request = "tool"
						}
						b.Run(fmt.Sprintf("%s/%s/%d/%s/%s", api.surface, mode.name, size, tracing.name, request), func(b *testing.B) {
							tracer := tracing.provider.Tracer("benchmark")
							deps := &SessionDeps{}
							b.ReportAllocs()
							for b.Loop() {
								_, span := tracer.Start(ctx, "request")
								reqCtx := &Session{
									deps:                           deps,
									toolCallingSurface:             api.surface,
									toolCallingRequest:             toolRequest,
									toolCallingResponseEventStream: mode.eventStream,
								}
								for i, chunk := range chunks {
									reqCtx.span = span
									reqCtx.observeToolCallingResponse(chunk, i == len(chunks)-1, false)
									reqCtx.span = span
									reqCtx.observeToolCallingResponse(chunk, i == len(chunks)-1, true)
								}
								reqCtx.responseComplete, reqCtx.toolCallingForwardedComplete = true, true
								reqCtx.span = span
								reqCtx.recordToolCallingResponse()
								reqCtx.clearToolCallingResponseDetectors()
								span.End()
							}
						})
					}
				}
			}
		}
	}
}

// TestCapAppliesToWholeLine asserts maxSSELineBytes bounds every line,
// not only the one carried across chunks.
func TestCapAppliesToWholeLine(t *testing.T) {
	t.Run("oversized line complete in one chunk", func(t *testing.T) {
		reqCtx := &Session{deps: &SessionDeps{}}
		got := completeSSELines(context.Background(), reqCtx,
			[]byte(strings.Repeat("x", maxSSELineBytes+1)+"\n"), false)
		assert.Empty(t, got, "a line over the cap must be dropped")
	})

	t.Run("oversized line closed by a later chunk", func(t *testing.T) {
		reqCtx := &Session{deps: &SessionDeps{}}
		completeSSELines(context.Background(), reqCtx, []byte(strings.Repeat("x", maxSSELineBytes-10)), false)
		got := completeSSELines(context.Background(), reqCtx, []byte(strings.Repeat("y", 100)+"\n"), false)
		assert.Empty(t, got, "a line over the cap must be dropped")
	})
}

func TestHandleResponseBody_GRPCFrameCarryAndOversizedSkip(t *testing.T) {
	ctx := logutil.NewTestLoggerIntoContext(context.Background())

	frame1, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{
		Item: &sglangapiv1.GenerateStreamItem_Frame{
			Frame: &sglangapiv1.GenerateResponse{
				Text: "Hi",
				MetaInfo: &sglangapiv1.GenerateMetaInfo{
					PromptTokens:     15,
					CompletionTokens: 2,
					CachedTokens:     9,
				},
			},
		},
	})
	require.NoError(t, err)

	frame2, err := grpcframe.MarshalProto(&sglangapiv1.GenerateStreamItem{
		Item: &sglangapiv1.GenerateStreamItem_Frame{
			Frame: &sglangapiv1.GenerateResponse{
				Text: "Hello",
				MetaInfo: &sglangapiv1.GenerateMetaInfo{
					PromptTokens:     15,
					CompletionTokens: 6,
					CachedTokens:     9,
					FinishReason: &sglangapiv1.FinishReason{
						Kind: &sglangapiv1.FinishReason_Length{
							Length: &sglangapiv1.FinishLength{Length: proto.Uint64(6)},
						},
					},
				},
			},
		},
	})
	require.NoError(t, err)

	t.Run("frames split across header and payload boundaries", func(t *testing.T) {
		deps := SessionDeps{
			ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{sglanggrpc.NewSGLangGRPCParser()}, logr.Discard()),
			Director:       &noopDirector{},
		}
		combined := append(append([]byte{}, frame1...), frame2...)
		reqCtx := &Session{
			deps: &deps,
			RequestContext: requestcontrol.RequestContext{
				Request:              &requestcontrol.Request{Headers: map[string]string{":path": sglangapiv1.SglangService_Generate_FullMethodName}},
				Response:             &requestcontrol.Response{Headers: map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType + "+proto"}},
				SchedulingRequest:    &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
				ModelServerStreaming: true,
			},
		}
		// Cut inside the 5-byte header of frame1, then inside frame2's payload, then finish on trailer.
		cut1 := 3
		cut2 := len(frame1) + 4
		reqCtx.handleResponseBody(ctx, combined[:cut1], false)
		assert.Equal(t, 0, reqCtx.StreamedEvents)
		reqCtx.handleResponseBody(ctx, combined[cut1:cut2], false)
		assert.Equal(t, 1, reqCtx.StreamedEvents)
		reqCtx.handleResponseBody(ctx, combined[cut2:], false)
		assert.Equal(t, 2, reqCtx.StreamedEvents)
		reqCtx.handleResponseBody(ctx, nil, true)

		assert.Equal(t, fwkrequest.Usage{
			PromptTokens:     15,
			CompletionTokens: 6,
			TotalTokens:      21,
			PromptTokenDetails: &fwkrequest.PromptTokenDetails{
				CachedTokens: 9,
			},
		}, reqCtx.Usage)
	})

	t.Run("oversized frame skipped without buffering while preserving subsequent terminal frame", func(t *testing.T) {
		deps := SessionDeps{
			ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{sglanggrpc.NewSGLangGRPCParser()}, logr.Discard()),
			Director:       &noopDirector{},
		}
		reqCtx := &Session{
			deps: &deps,
			RequestContext: requestcontrol.RequestContext{
				Request:              &requestcontrol.Request{Headers: map[string]string{":path": sglangapiv1.SglangService_Generate_FullMethodName}},
				Response:             &requestcontrol.Response{Headers: map[string]string{reqcommon.HeaderContentType: grpcframe.MediaType}},
				SchedulingRequest:    &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
				ModelServerStreaming: true,
			},
		}
		oversizedLen := uint32(maxGRPCFrameBytes + 32)
		headerAndHead := make([]byte, grpcframe.HeaderLen+16)
		binary.BigEndian.PutUint32(headerAndHead[1:grpcframe.HeaderLen], oversizedLen)

		// First chunk: valid frame1 followed by start of oversized frame.
		reqCtx.handleResponseBody(ctx, append(append([]byte{}, frame1...), headerAndHead...), false)
		assert.Equal(t, 1, reqCtx.StreamedEvents)
		assert.Empty(t, reqCtx.grpcFrameCarry)
		assert.Equal(t, uint64(oversizedLen)-16, reqCtx.grpcSkip.remaining)

		// Second chunk: rest of oversized frame followed by valid terminal frame2.
		secondChunk := append(bytes.Repeat([]byte{0}, int(oversizedLen)-16), frame2...)
		reqCtx.handleResponseBody(ctx, secondChunk, false)
		reqCtx.handleResponseBody(ctx, nil, true)

		assert.Equal(t, 2, reqCtx.StreamedEvents)
		assert.Equal(t, 6, reqCtx.Usage.CompletionTokens)
		assert.Equal(t, 15, reqCtx.Usage.PromptTokens)
	})
}

func TestCompleteGRPCFrames_EdgeCases(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	makeFrame := func(payload []byte) []byte {
		out := make([]byte, grpcframe.HeaderLen+len(payload))
		binary.BigEndian.PutUint32(out[1:grpcframe.HeaderLen], uint32(len(payload)))
		copy(out[grpcframe.HeaderLen:], payload)
		return out
	}

	t.Run("compressed_flag_corrupts_stream_and_skips_later_chunks", func(t *testing.T) {
		t.Parallel()
		s := &Session{deps: &SessionDeps{}}
		valid := makeFrame([]byte("ok"))
		compressed := []byte{1, 0, 0, 0, 2, 'a', 'b'}
		got := completeGRPCFrames(ctx, s, append(append([]byte{}, valid...), compressed...), false)
		assert.True(t, s.grpcStreamCorrupted)
		assert.Equal(t, append(append([]byte{}, valid...), compressed...), got)
		assert.Nil(t, completeGRPCFrames(ctx, s, makeFrame([]byte("later")), true))
	})

	t.Run("compressed_flag_in_split_header", func(t *testing.T) {
		t.Parallel()
		s := &Session{}
		frame := makeFrame([]byte("ok"))
		frame[0] = 1
		assert.Empty(t, completeGRPCFrames(ctx, s, frame[:2], false))
		assert.False(t, s.grpcStreamCorrupted)
		assert.Equal(t, frame, completeGRPCFrames(ctx, s, frame[2:], false))
		assert.True(t, s.grpcStreamCorrupted)
		assert.Nil(t, completeGRPCFrames(ctx, s, makeFrame([]byte("later")), true))
	})

	t.Run("partial_frame_survives_caller_buffer_reuse", func(t *testing.T) {
		t.Parallel()
		s := &Session{}
		frame := makeFrame([]byte("ok"))
		first := bytes.Clone(frame[:grpcframe.HeaderLen+1])
		assert.Empty(t, completeGRPCFrames(ctx, s, first, false))
		first[grpcframe.HeaderLen] = 'x'
		assert.Equal(t, frame, completeGRPCFrames(ctx, s, frame[len(first):], true))
	})

	t.Run("oversized_frame_complete_in_single_chunk_preserves_following_frame", func(t *testing.T) {
		t.Parallel()
		s := &Session{deps: &SessionDeps{}}
		oversizedLen := maxGRPCFrameBytes + 1
		valid := makeFrame([]byte("after"))
		compressed := []byte{1, 0, 0, 0, 1, 'z'}
		input := make([]byte, grpcframe.HeaderLen+oversizedLen+len(valid)+len(compressed))
		binary.BigEndian.PutUint32(input[1:grpcframe.HeaderLen], uint32(oversizedLen))
		copy(input[grpcframe.HeaderLen+oversizedLen:], valid)
		copy(input[grpcframe.HeaderLen+oversizedLen+len(valid):], compressed)

		got := completeGRPCFrames(ctx, s, input, false)
		assert.Equal(t, append(valid, compressed...), got)
		assert.True(t, s.grpcStreamCorrupted)
	})

	t.Run("oversized_frame_spanning_chunks_stops_on_eos", func(t *testing.T) {
		t.Parallel()
		s := &Session{deps: &SessionDeps{}}
		oversizedLen := maxGRPCFrameBytes + 100
		hdr := make([]byte, grpcframe.HeaderLen+10)
		binary.BigEndian.PutUint32(hdr[1:grpcframe.HeaderLen], uint32(oversizedLen))

		assert.Empty(t, completeGRPCFrames(ctx, s, hdr, false))
		assert.Equal(t, uint64(oversizedLen-10), s.grpcSkip.remaining)

		// Partial middle chunk reduces remaining skip count; EoS clears it.
		assert.Nil(t, completeGRPCFrames(ctx, s, make([]byte, 20), false))
		assert.Equal(t, uint64(oversizedLen-30), s.grpcSkip.remaining)
		assert.Nil(t, completeGRPCFrames(ctx, s, make([]byte, 10), true))
		assert.Nil(t, s.grpcSkip)
	})

	t.Run("partial_frame_carry_reuse_and_eos_flush", func(t *testing.T) {
		t.Parallel()
		s := &Session{deps: &SessionDeps{}}
		full := makeFrame([]byte("hello"))
		// Feed 1 byte at a time so carry is reused across chunks, then flush partial at EoS.
		assert.Empty(t, completeGRPCFrames(ctx, s, full[:2], false))
		assert.Empty(t, completeGRPCFrames(ctx, s, full[2:4], false))
		assert.Empty(t, completeGRPCFrames(ctx, s, full[4:7], false))
		assert.Equal(t, full[:8], completeGRPCFrames(ctx, s, full[7:8], true))

		// Partial trailing frame after an oversized skip flushes through the copied path on EoS.
		s2 := &Session{deps: &SessionDeps{}}
		oversizedLen := maxGRPCFrameBytes + 1
		partial := full[:7]
		input2 := make([]byte, grpcframe.HeaderLen+oversizedLen+len(partial))
		binary.BigEndian.PutUint32(input2[1:grpcframe.HeaderLen], uint32(oversizedLen))
		copy(input2[grpcframe.HeaderLen+oversizedLen:], partial)
		assert.Equal(t, partial, completeGRPCFrames(ctx, s2, input2, true))
	})
}
