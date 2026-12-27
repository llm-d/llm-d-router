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
	"context"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

// A chat-completions usage line over maxSSELineBytes must still record its usage
// instead of silently zeroing the request metrics.
func TestOversizedChatUsageLineSalvaged(t *testing.T) {
	t.Parallel()

	pad := strings.Repeat("x", maxSSELineBytes+1024)
	stream := `data: {"id":"c","choices":[{"delta":{"content":"` + pad + `"}}],"usage":{"prompt_tokens":2901,"completion_tokens":42,"total_tokens":2943}}` + "\n" +
		"data: [DONE]"

	deps := SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
		Director:       &noopDirector{},
	}
	reqCtx := &Session{
		deps: &deps,
		RequestContext: requestcontrol.RequestContext{
			Response:          &requestcontrol.Response{Headers: map[string]string{"content-type": "text/event-stream"}},
			SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
		},
	}
	for i := 0; i < len(stream); i += 65536 {
		end := min(i+65536, len(stream))
		reqCtx.handleResponseBody(context.Background(), []byte(stream[i:end]), end == len(stream))
	}

	assert.Equal(t, 2901, reqCtx.Usage.PromptTokens, "usage must be salvaged from the dropped line")
	assert.Equal(t, 42, reqCtx.Usage.CompletionTokens)
	assert.Equal(t, 2943, reqCtx.Usage.TotalTokens)
}

// A response.completed event far above the cap repeats instructions and output before
// the usage object; the dropped line must still yield the Responses-API usage fields.
func TestOversizedResponsesCompletedSalvaged(t *testing.T) {
	t.Parallel()

	event := "event: response.completed\n" +
		`data: {"type":"response.completed","response":{"id":"r","instructions":"` + strings.Repeat("x", maxSSELineBytes*2) +
		`","usage":{"input_tokens":38617,"output_tokens":80,"total_tokens":38697,"input_tokens_details":{"cached_tokens":775}}}}` + "\n\n" +
		"data: [DONE]"

	deps := SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
		Director:       &noopDirector{},
	}
	reqCtx := &Session{
		deps: &deps,
		RequestContext: requestcontrol.RequestContext{
			Response:          &requestcontrol.Response{Headers: map[string]string{"content-type": "text/event-stream"}},
			SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
		},
	}
	for i := 0; i < len(event); i += 16384 {
		end := min(i+16384, len(event))
		reqCtx.handleResponseBody(context.Background(), []byte(event[i:end]), end == len(event))
	}

	assert.Equal(t, 38617, reqCtx.Usage.PromptTokens, "input_tokens must be salvaged from the dropped response.completed")
	assert.Equal(t, 80, reqCtx.Usage.CompletionTokens)
	assert.Equal(t, 38697, reqCtx.Usage.TotalTokens)
	require.NotNil(t, reqCtx.Usage.PromptTokenDetails)
	assert.Equal(t, 775, reqCtx.Usage.PromptTokenDetails.CachedTokens)
}

// response.completed echoes the request's metadata, which can hold a client
// "usage" object. Over the cap, the salvaged usage must be the response's own,
// as the parser reads it under the cap.
func TestOversizedResponsesCompletedIgnoresEchoedClientUsage(t *testing.T) {
	t.Parallel()

	usage := `"usage":{"input_tokens":35,"output_tokens":2,"total_tokens":37}`
	echoed := `"metadata":{"usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2}}`
	tests := []struct {
		name     string
		padBytes int
		members  string
	}{
		{name: "echoed_usage_after_usage", padBytes: maxSSELineBytes, members: usage + "," + echoed},
		{name: "echoed_usage_before_usage", padBytes: maxSSELineBytes, members: echoed + "," + usage},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			stream := "event: response.completed\n" +
				`data: {"type":"response.completed","response":{"id":"r","output":[{"type":"message","content":[{"type":"output_text","text":"` +
				strings.Repeat("x", tc.padBytes) + `"}]}],` + tc.members + `}}` + "\n\n" +
				"data: [DONE]"

			deps := SessionDeps{
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
				Director:       &noopDirector{},
			}
			reqCtx := &Session{
				deps: &deps,
				RequestContext: requestcontrol.RequestContext{
					Response:          &requestcontrol.Response{Headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}},
					SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
				},
			}
			for i := 0; i < len(stream); i += 65536 {
				end := min(i+65536, len(stream))
				reqCtx.handleResponseBody(t.Context(), []byte(stream[i:end]), end == len(stream))
			}

			assert.Equal(t, fwkrequest.Usage{PromptTokens: 35, CompletionTokens: 2, TotalTokens: 37}, reqCtx.Usage)
		})
	}
}

func TestOversizedSGLangUsageLineSalvaged(t *testing.T) {
	t.Parallel()

	deps := SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{sglanghttp.NewSGLangHTTPParser()}, logr.Discard()),
		Director:       &noopDirector{},
	}
	reqCtx := &Session{
		deps: &deps,
		RequestContext: requestcontrol.RequestContext{
			Request:           &requestcontrol.Request{Headers: map[string]string{":path": "/provider" + reqcommon.APITypeSGLangGenerate.Path()}},
			Response:          &requestcontrol.Response{Headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}},
			SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
		},
	}
	pad := strings.Repeat("x", maxSSELineBytes)
	chunks := []string{
		`data: {"text":"` + pad + `\"meta_info\":{\"prompt_tokens\":999,\"finish_reason\":{}}","meta_`,
		`info":{"prompt_tokens":37,"completion_tokens":8,"cached_tokens":12,"finish_reason":{"type":"stop"}},`,
		`"debug":{"meta_info":{"prompt_tokens":999,"completion_tokens":999,"finish_reason":{}},"usage":{"prompt_tokens":99,"completion_tokens":99}}}` + "\n\n",
		"data: [DONE]\n\n",
	}
	for i, chunk := range chunks {
		reqCtx.handleResponseBody(t.Context(), []byte(chunk), i == len(chunks)-1)
	}

	assert.Equal(t, fwkrequest.Usage{
		PromptTokens:       37,
		CompletionTokens:   8,
		TotalTokens:        45,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 12},
	}, reqCtx.Usage)
}

// A parallel-sampling final event over maxSSELineBytes loses its sample index
// when salvaged, but its completion tokens must still add to the other samples
// whichever order the samples finish in.
func TestOversizedSGLangSampleFinalEventSummed(t *testing.T) {
	t.Parallel()

	pad := strings.Repeat("x", maxSSELineBytes)
	entry := `[-0.6931471805599453,100000,"tok\"\\]["]`
	logprobs := strings.Repeat(entry+`,`, 2000) + entry
	small := `data: {"text":"x","index":0,"meta_info":{"prompt_tokens":10,"completion_tokens":3,"finish_reason":{"type":"stop"}}}` + "\n\n"
	big := `data: {"text":"` + pad + `","index":1,"meta_info":{"prompt_tokens":10,"completion_tokens":5,"input_token_logprobs":[` + logprobs + `],"finish_reason":{"type":"length"}}}` + "\n\n"
	running := `data: {"text":"x","index":0,"meta_info":{"prompt_tokens":10,"completion_tokens":1,"finish_reason":null}}` + "\n\n" +
		`data: {"text":"x","index":1,"meta_info":{"prompt_tokens":10,"completion_tokens":1,"finish_reason":null}}` + "\n\n"

	big0 := `data: {"text":"` + pad + `","index":0,"meta_info":{"prompt_tokens":10,"completion_tokens":3,"input_token_logprobs":[` + logprobs + `],"finish_reason":{"type":"stop"}}}` + "\n\n"

	for name, stream := range map[string]string{
		"oversized sample last":  running + small + big + "data: [DONE]\n\n",
		"oversized sample first": running + big + small + "data: [DONE]\n\n",
		// No chunk lists a sample, so only the salvaged counts can be summed.
		"every sample oversized": running + big0 + big + "data: [DONE]\n\n",
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			deps := SessionDeps{
				ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{sglanghttp.NewSGLangHTTPParser()}, logr.Discard()),
				Director:       &noopDirector{},
			}
			reqCtx := &Session{
				deps: &deps,
				RequestContext: requestcontrol.RequestContext{
					Request:           &requestcontrol.Request{Headers: map[string]string{":path": "/provider" + reqcommon.APITypeSGLangGenerate.Path()}},
					Response:          &requestcontrol.Response{Headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}},
					SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
				},
			}
			for i := 0; i < len(stream); i += 65536 {
				end := min(i+65536, len(stream))
				reqCtx.handleResponseBody(t.Context(), []byte(stream[i:end]), end == len(stream))
			}
			assert.Equal(t, 8, reqCtx.Usage.CompletionTokens, "the salvaged sample must add to the indexed one")
			assert.Equal(t, 18, reqCtx.Usage.TotalTokens)
		})
	}
}

func TestOversizedSGLangMetadataIgnoredByOtherParser(t *testing.T) {
	t.Parallel()

	deps := SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{passthrough.NewPassthroughParser()}, logr.Discard()),
		Director:       &noopDirector{},
	}
	reqCtx := &Session{
		deps: &deps,
		RequestContext: requestcontrol.RequestContext{
			Request:           &requestcontrol.Request{Headers: map[string]string{":path": "/v1/audio/generate"}},
			Response:          &requestcontrol.Response{Headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}},
			SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
		},
	}
	line := `data: {"text":"` + strings.Repeat("x", maxSSELineBytes) +
		`","meta_info":{"prompt_tokens":37,"completion_tokens":8,"finish_reason":{"type":"stop"}}}`
	reqCtx.handleResponseBody(t.Context(), []byte(line), true)

	assert.Equal(t, fwkrequest.Usage{}, reqCtx.Usage)
}

func TestSalvageSGLangMetaInfo(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		line string
		want *fwkrequest.Usage
	}{
		{
			name: "zero_cached_tokens",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":0,"cached_tokens":0,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 5, TotalTokens: 5, PromptTokenDetails: &fwkrequest.PromptTokenDetails{}},
		},
		{
			name: "intermediate_event_with_embedded_usage",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"cached_tokens":2,"finish_reason":null},"debug":{"usage":{"prompt_tokens":99,"completion_tokens":99}}}`,
		},
		{
			name: "missing_finish_reason",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1}}`,
		},
		{
			name: "malformed_token_count",
			line: `data: {"meta_info":{"prompt_tokens":"5","completion_tokens":1,"finish_reason":{"type":"stop"}}}`,
		},
		{
			name: "nested_metadata",
			line: `data: {"debug":[{"meta_info":{"prompt_tokens":5,"completion_tokens":1,"finish_reason":{"type":"stop"}}}]}`,
		},
		{
			name: "nested_under_response",
			line: `data: {"response":{"meta_info":{"prompt_tokens":5,"completion_tokens":1,"finish_reason":{"type":"stop"}}}}`,
		},
		{
			name: "arrays_before_counts",
			line: `data: {"meta_info":{"input_token_logprobs":[[-0.5,10,"a"],[null,11,"b"]],"input_top_logprobs":[[[0.1,12],[0.2,13]]],"prompt_tokens":5,"completion_tokens":1,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 1, TotalTokens: 6},
		},
		{
			name: "counts_then_arrays_then_cached",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"output_token_logprobs":[[-0.5,10,"a"],[-0.25,11,"b"]],"output_top_logprobs":[[[0.1,12]]],"cached_tokens":2,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 1, TotalTokens: 6, PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2}},
		},
		{
			name: "arrays_with_fake_counts_and_escapes",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"input_token_logprobs":[["{\"meta_info\":{\"prompt_tokens\":999}}"],["\"prompt_tokens\":999"],["\\]"],["[\"x\\\"]"],["{\"a\":[1,2]}"]],"cached_tokens":2,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 1, TotalTokens: 6, PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2}},
		},
		{
			name: "nested_arrays_and_objects_in_arrays",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"input_top_logprobs":[[{"a":[1,2]},{"prompt_tokens":999,"foo":{"bar":[3,4]}}]],"cached_tokens":2,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 1, TotalTokens: 6, PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2}},
		},
		{
			name: "repeated_empty_arrays",
			line: `data: {"meta_info":{"a":[],"b":[],"prompt_tokens":5,"c":[],"completion_tokens":1,"d":[],"cached_tokens":2,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 1, TotalTokens: 6, PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2}},
		},
		{
			name: "malformed_balanced_array_yields_counts",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"input_token_logprobs":[1,],"cached_tokens":2,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 1, TotalTokens: 6, PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2}},
		},
		{
			name: "arrays_with_finish_reason_null",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"input_token_logprobs":[[-0.5,10]],"finish_reason":null}}`,
		},
		{
			name: "arrays_missing_finish_reason",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"input_token_logprobs":[[-0.5,10]]}}`,
		},
		{
			name: "arrays_without_counts",
			line: `data: {"meta_info":{"input_token_logprobs":[[-0.5,10]],"finish_reason":{"type":"stop"}}}`,
		},
		{
			name: "nested_fake_counts_inside_meta_info",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"debug":{"meta_info":{"prompt_tokens":999,"completion_tokens":999,"finish_reason":{"type":"stop"}}},"cached_tokens":2,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 1, TotalTokens: 6, PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2}},
		},
		{
			name: "array_wrapped_meta_info",
			line: `data: {"meta_info":[{"prompt_tokens":5,"completion_tokens":1,"finish_reason":{"type":"stop"}}]}`,
		},
		{
			name: "metadata_usage_inside_meta_info",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"usage":{"prompt_tokens":99,"completion_tokens":99},"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 1, TotalTokens: 6},
		},
		{
			name: "escaped_meta_info_in_text",
			line: `data: {"text":"\"meta_info\":{\"prompt_tokens\":999,\"completion_tokens\":999,\"finish_reason\":{\"type\":\"stop\"}}"}`,
		},
		{
			name: "nested_debug_meta_info",
			line: `data: {"text":"x","debug":{"meta_info":{"prompt_tokens":999,"completion_tokens":999,"finish_reason":{"type":"stop"}}}}`,
		},
		{
			// The samples share the prompt, as in the parser's own accounting.
			name: "parallel_samples",
			line: `[{"text":"a","meta_info":{"prompt_tokens":5,"completion_tokens":1,"cached_tokens":2,"finish_reason":{"type":"stop"}}},` +
				`{"text":"b","meta_info":{"prompt_tokens":5,"completion_tokens":3,"cached_tokens":2,"finish_reason":{"type":"length"}}}]`,
			want: &fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 4, TotalTokens: 9, PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 2}},
		},
		{
			name: "nested_meta_info_in_a_sample",
			line: `[{"debug":{"meta_info":{"prompt_tokens":5,"completion_tokens":1,"finish_reason":{"type":"stop"}}}}]`,
		},
		{
			name: "metadata_usage_with_real_meta_info",
			line: `data: {"meta_info":{"prompt_tokens":37,"completion_tokens":8,"finish_reason":{"type":"stop"}},"metadata":{"usage":{"prompt_tokens":99,"completion_tokens":99}}}`,
			want: &fwkrequest.Usage{PromptTokens: 37, CompletionTokens: 8, TotalTokens: 45},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reqCtx := &Session{deps: &SessionDeps{}, RequestContext: requestcontrol.RequestContext{Parser: sglanghttp.NewSGLangHTTPParser()}}
			salvageDroppedSSELine(t.Context(), reqCtx, []byte(tc.line), true)
			assert.Equal(t, tc.want, reqCtx.salvagedUsage)
		})
	}
}

// A usage key appearing inside a JSON string (e.g. echoed instructions) must not match;
// only the real usage object later in the dropped line counts.
func TestSalvageIgnoresUsageInsideStrings(t *testing.T) {
	t.Parallel()

	stream := `{` +
		`"instructions":"say ` + `\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":1}` + ` now",` +
		`"output":[],"usage":{"prompt_tokens":77,"completion_tokens":8,"total_tokens":85}}`

	reqCtx := &Session{deps: &SessionDeps{}}
	salvageDroppedSSELine(context.Background(), reqCtx, []byte(stream), true)

	require.NotNil(t, reqCtx.salvagedUsage, "the real usage object must win over the one embedded in a string")
	assert.Equal(t, 77, reqCtx.salvagedUsage.PromptTokens)
	assert.Equal(t, 8, reqCtx.salvagedUsage.CompletionTokens)
	assert.Equal(t, 85, reqCtx.salvagedUsage.TotalTokens)
}

// Direct scanner coverage: chat, Responses and Anthropic field namings.
func TestScanDroppedSSEUsage(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		line string
		want fwkrequest.Usage
	}{
		{
			name: "chat completions",
			line: `data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":10,"total_tokens":15}}`,
			want: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "responses api input and output tokens",
			line: `data: {"type":"response.completed","response":{"usage":{"input_tokens":31,"output_tokens":7,"total_tokens":38}}}`,
			want: fwkrequest.Usage{PromptTokens: 31, CompletionTokens: 7, TotalTokens: 38},
		},
		{
			name: "anthropic message delta",
			line: `data: {"type":"message_delta","delta":{"text":"x"},"usage":{"input_tokens":30,"output_tokens":15}}`,
			want: fwkrequest.Usage{PromptTokens: 30, CompletionTokens: 15, TotalTokens: 45},
		},
		{
			name: "no usage object",
			line: `data: {"choices":[{"delta":{"text":"hi"}}]}`,
			want: fwkrequest.Usage{},
		},
		{
			name: "ignore SGLang meta_info for other APIs",
			line: `data: {"text":"hi","meta_info":{"prompt_tokens":3,"completion_tokens":4,"finish_reason":{"type":"stop"}}}`,
			want: fwkrequest.Usage{},
		},
		{
			name: "anthropic_message_start",
			line: `data: {"type":"message_start","message":{"id":"m","content":[],"usage":{"input_tokens":25,"output_tokens":1}}}`,
			want: fwkrequest.Usage{PromptTokens: 25, CompletionTokens: 1, TotalTokens: 26},
		},
		{
			name: "chat_completions_ignore_usage_under_other_object",
			line: `data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":10,"total_tokens":15},"metadata":{"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}}`,
			want: fwkrequest.Usage{PromptTokens: 5, CompletionTokens: 10, TotalTokens: 15},
		},
		{
			name: "ignore_usage_under_object_after_wrapper",
			line: `data: {"response":{"usage":{"input_tokens":31,"output_tokens":7,"total_tokens":38}},"debug":{"usage":{"input_tokens":1,"output_tokens":1}}}`,
			want: fwkrequest.Usage{PromptTokens: 31, CompletionTokens: 7, TotalTokens: 38},
		},
		{
			name: "ignore_wrapper_below_top_level",
			line: `data: {"debug":{"response":{"usage":{"input_tokens":1,"output_tokens":1}}}}`,
			want: fwkrequest.Usage{},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := scanDroppedSSEUsage([]byte(tc.line))
			if tc.want == (fwkrequest.Usage{}) {
				assert.Nil(t, got)
				return
			}
			require.NotNil(t, got)
			assert.Equal(t, tc.want.PromptTokens, got.PromptTokens)
			assert.Equal(t, tc.want.CompletionTokens, got.CompletionTokens)
			assert.Equal(t, tc.want.TotalTokens, got.TotalTokens)
		})
	}
}

// A "usage" key whose value is a string must not desynchronize quote tracking,
// or the token object later in the same dropped line is missed.
func TestSalvageStringValuedUsageKey(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		line string
		want fwkrequest.Usage
	}{
		{
			name: "string none before real usage",
			line: `{"usage":"none","response":{"usage":{"input_tokens":31,"output_tokens":7,"total_tokens":38}}}`,
			want: fwkrequest.Usage{PromptTokens: 31, CompletionTokens: 7, TotalTokens: 38},
		},
		{
			name: "empty string before real usage",
			line: `{"usage":"","usage":{"input_tokens":8,"output_tokens":9,"total_tokens":17}}`,
			want: fwkrequest.Usage{PromptTokens: 8, CompletionTokens: 9, TotalTokens: 17},
		},
		{
			name: "string value is the word usage",
			line: `{"usage":"usage","usage":{"input_tokens":4,"output_tokens":5,"total_tokens":9}}`,
			want: fwkrequest.Usage{PromptTokens: 4, CompletionTokens: 5, TotalTokens: 9},
		},
		{
			name: "whitespace around colon and string value",
			line: `{"usage" : "none","response":{"usage":{"input_tokens":31,"output_tokens":7,"total_tokens":38}}}`,
			want: fwkrequest.Usage{PromptTokens: 31, CompletionTokens: 7, TotalTokens: 38},
		},
		{
			name: "line_breaks_around_colon",
			line: "{\"usage\"\r\n:\n{\"prompt_tokens\":11,\"completion_tokens\":100,\"total_tokens\":111}}",
			want: fwkrequest.Usage{PromptTokens: 11, CompletionTokens: 100, TotalTokens: 111},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := scanDroppedSSEUsage([]byte(tc.line))
			require.NotNil(t, got)
			assert.Equal(t, tc.want.PromptTokens, got.PromptTokens)
			assert.Equal(t, tc.want.CompletionTokens, got.CompletionTokens)
			assert.Equal(t, tc.want.TotalTokens, got.TotalTokens)
		})
	}
}

// Anthropic cache_read_input_tokens is part of the prompt total and is also the
// cached-token metric. Nested cached_tokens still wins when both are present.
func TestSalvageAnthropicCacheReadTokens(t *testing.T) {
	t.Parallel()

	t.Run("root cache read and cache creation", func(t *testing.T) {
		t.Parallel()

		got := scanDroppedSSEUsage([]byte(`data: {"type":"message_delta","usage":{"input_tokens":30,"cache_creation_input_tokens":4,"cache_read_input_tokens":12,"output_tokens":15}}`))
		require.NotNil(t, got)
		assert.Equal(t, 46, got.PromptTokens)
		assert.Equal(t, 15, got.CompletionTokens)
		assert.Equal(t, 61, got.TotalTokens)
		require.NotNil(t, got.PromptTokenDetails)
		assert.Equal(t, 12, got.PromptTokenDetails.CachedTokens)
	})

	t.Run("nested cached_tokens is kept", func(t *testing.T) {
		t.Parallel()

		got := scanDroppedSSEUsage([]byte(`{"usage":{"input_tokens":30,"cache_read_input_tokens":12,"output_tokens":1,"total_tokens":43,"input_tokens_details":{"cached_tokens":7}}}`))
		require.NotNil(t, got)
		assert.Equal(t, 42, got.PromptTokens)
		assert.Equal(t, 1, got.CompletionTokens)
		assert.Equal(t, 43, got.TotalTokens)
		require.NotNil(t, got.PromptTokenDetails)
		assert.Equal(t, 7, got.PromptTokenDetails.CachedTokens)
	})
}

// A "usage" value larger than the collection cap is not a token block. Skipping
// it must stay in phase so the real usage object later in the line is recovered,
// including when the capped string itself contains usage-shaped text.
func TestSalvageSkipsOversizedUsageObject(t *testing.T) {
	t.Parallel()

	want := fwkrequest.Usage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}
	real := `,"usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}`

	t.Run("sibling usage after a capped object", func(t *testing.T) {
		t.Parallel()

		blob := strings.Repeat("x", maxSalvageObjectBytes+32)
		got := scanDroppedSSEUsage([]byte(`{"response":{"usage":{"blob":"` + blob + `"}}` + real))
		require.NotNil(t, got)
		assert.Equal(t, want.PromptTokens, got.PromptTokens)
		assert.Equal(t, want.CompletionTokens, got.CompletionTokens)
		assert.Equal(t, want.TotalTokens, got.TotalTokens)
	})

	t.Run("usage text inside the capped string", func(t *testing.T) {
		t.Parallel()

		blob := strings.Repeat("x", maxSalvageObjectBytes) + `\"usage\":{\"input_tokens\":999,\"output_tokens\":1}`
		got := scanDroppedSSEUsage([]byte(`{"response":{"usage":{"blob":"` + blob + `"}}` + real))
		require.NotNil(t, got)
		assert.Equal(t, want.PromptTokens, got.PromptTokens)
		assert.Equal(t, want.CompletionTokens, got.CompletionTokens)
		assert.Equal(t, want.TotalTokens, got.TotalTokens)
	})
}

// A chunk that both finishes an oversized line and carries the next event must
// salvage only the dropped line. The following event stays in the bytes returned
// for parsing, and its usage must not replace the dropped line's token counts.
func TestOverflowChunkKeepsFollowingEventOutOfSalvage(t *testing.T) {
	t.Parallel()

	prefix := `{"pad":"`
	first := prefix + strings.Repeat("x", maxSSELineBytes-len(prefix))
	require.Len(t, first, maxSSELineBytes)
	require.NotContains(t, first, "\n")

	second := strings.Repeat("y", 8) + `","usage":{"prompt_tokens":100,"completion_tokens":50,"total_tokens":150}}` + "\n" +
		`data: {"usage":{"output_tokens":7}}` + "\n"

	reqCtx := &Session{deps: &SessionDeps{}}
	ctx := context.Background()
	require.Nil(t, completeSSELines(ctx, reqCtx, []byte(first), false))
	assert.Nil(t, reqCtx.salvagedUsage, "the dropped line has not ended yet, so nothing is salvaged")

	kept := completeSSELines(ctx, reqCtx, []byte(second), true)
	require.NotNil(t, reqCtx.salvagedUsage)
	assert.Equal(t, 100, reqCtx.salvagedUsage.PromptTokens)
	assert.Equal(t, 50, reqCtx.salvagedUsage.CompletionTokens)
	assert.Equal(t, 150, reqCtx.salvagedUsage.TotalTokens)
	assert.Contains(t, string(kept), `data: {"usage":{"output_tokens":7}}`)
	assert.NotContains(t, string(kept), `"prompt_tokens":100`)
}

// A dropped line that never reaches its newline before the stream ends must
// still have its usage salvaged at end-of-stream, not lost with the request.
func TestSalvageStreamEndsBeforeNewline(t *testing.T) {
	t.Parallel()

	stream := `data: {"choices":[{"delta":{"content":"` + strings.Repeat("x", maxSSELineBytes) +
		`"}}],"usage":{"prompt_tokens":42,"completion_tokens":7,"total_tokens":49}}`

	deps := SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
		Director:       &noopDirector{},
	}
	reqCtx := &Session{
		deps: &deps,
		RequestContext: requestcontrol.RequestContext{
			Response:          &requestcontrol.Response{Headers: map[string]string{"content-type": "text/event-stream"}},
			SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
		},
	}
	for i := 0; i < len(stream); i += 65536 {
		end := min(i+65536, len(stream))
		reqCtx.handleResponseBody(context.Background(), []byte(stream[i:end]), end == len(stream))
	}

	assert.Equal(t, 42, reqCtx.Usage.PromptTokens, "usage must be salvaged even though the dropped line never ends with a newline")
	assert.Equal(t, 7, reqCtx.Usage.CompletionTokens)
	assert.Equal(t, 49, reqCtx.Usage.TotalTokens)
}

// A chunk that ends an oversized data line and leaves a tail over the cap must
// salvage the two usages separately. The tail is fed first, so running
// dropOversizedLines before the tail switch keeps each salvager to one line
// instead of flushing the data line into the still-open tail scan.
func TestOversizedTailAndDataLineSalvagedSeparately(t *testing.T) {
	t.Parallel()

	dataLine := `data: {"usage":{"prompt_tokens":100,"completion_tokens":50,"total_tokens":150}}` + "\n"
	pad := strings.Repeat("x", maxSSELineBytes)
	first := pad + dataLine + `data: {"usage":{"prompt_tokens":200,"completion_tokens":70,"total_tokens":270}}` + pad

	reqCtx := &Session{deps: &SessionDeps{}}
	ctx := context.Background()
	require.Nil(t, completeSSELines(ctx, reqCtx, []byte(first), false))
	// The data line's usage is salvaged by dropOversizedLines before the tail
	// scan opens; nothing is merged into Usage until HandleResponseBody runs.
	require.NotNil(t, reqCtx.salvagedUsage)
	assert.Equal(t, 100, reqCtx.salvagedUsage.PromptTokens)

	// The tail's usage finishes on the next chunk, which ends the stream.
	completeSSELines(ctx, reqCtx, nil, true)
	require.NotNil(t, reqCtx.salvagedUsage)
	assert.Equal(t, 200, reqCtx.salvagedUsage.PromptTokens, "the tail's usage must not be clobbered by the data line's")
	assert.Equal(t, 70, reqCtx.salvagedUsage.CompletionTokens)
	assert.Equal(t, 270, reqCtx.salvagedUsage.TotalTokens)
}

// A chunk holding a normal usage line followed by a dropped oversized line must
// keep the dropped line's usage: it is the last usage event in the chunk, and the
// parser merges the normal line first, so the salvaged usage must merge after it.
func TestSalvagedUsageWinsOverEarlierParsedLine(t *testing.T) {
	t.Parallel()

	small := `data: {"choices":[{"delta":{"content":"hi"}}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}` + "\n"
	big := `data: {"choices":[{"delta":{"content":"` + strings.Repeat("x", maxSSELineBytes) +
		`"}}],"usage":{"prompt_tokens":999,"completion_tokens":999,"total_tokens":1998}}` + "\n"

	deps := SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard()),
		Director:       &noopDirector{},
	}
	reqCtx := &Session{
		deps: &deps,
		RequestContext: requestcontrol.RequestContext{
			Response:          &requestcontrol.Response{Headers: map[string]string{"content-type": "text/event-stream"}},
			SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
		},
	}
	reqCtx.handleResponseBody(context.Background(), []byte(small+big), true)

	assert.Equal(t, 999, reqCtx.Usage.PromptTokens, "the dropped oversized line is the last usage event and must win")
	assert.Equal(t, 999, reqCtx.Usage.CompletionTokens)
	assert.Equal(t, 1998, reqCtx.Usage.TotalTokens)
}

func TestOversizedSGLangUsageLineWithLogprobsSalvaged(t *testing.T) {
	t.Parallel()

	deps := SessionDeps{
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{sglanghttp.NewSGLangHTTPParser()}, logr.Discard()),
		Director:       &noopDirector{},
	}
	reqCtx := &Session{
		deps: &deps,
		RequestContext: requestcontrol.RequestContext{
			Request:           &requestcontrol.Request{Headers: map[string]string{":path": "/provider" + reqcommon.APITypeSGLangGenerate.Path()}},
			Response:          &requestcontrol.Response{Headers: map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}},
			SchedulingRequest: &fwksched.InferenceRequest{FairnessID: reqcommon.DefaultFairnessID},
		},
	}
	pad := strings.Repeat("x", maxSSELineBytes)
	entry := `[-0.6931471805599453,100000,"tok\"\\][",{"nested":[1,2],"prompt_tokens":999}]`
	logprobs := strings.Repeat(entry+`,`, 1500) + entry
	meta := `{"prompt_tokens":37,"completion_tokens":8,"cached_tokens":12,"input_token_logprobs":[` + logprobs + `],"input_top_logprobs":[[[0.1,12],[0.2,13]]],"finish_reason":{"type":"stop"}}`
	stream := `data: {"text":"` + pad + `","meta_info":` + meta + `}` + "\n\ndata: [DONE]\n\n"
	require.Greater(t, len(meta), maxSalvageObjectBytes)
	require.Greater(t, len(stream), maxSSELineBytes)

	idxTok := strings.Index(stream, `tok`)
	require.Greater(t, idxTok, maxSSELineBytes/2)
	cuts := []int{0, maxSSELineBytes / 2, idxTok + 2, idxTok + 20, idxTok + 30, len(stream)}
	for i := 0; i < len(cuts)-1; i++ {
		reqCtx.handleResponseBody(t.Context(), []byte(stream[cuts[i]:cuts[i+1]]), i == len(cuts)-2)
	}

	assert.Equal(t, fwkrequest.Usage{
		PromptTokens:       37,
		CompletionTokens:   8,
		TotalTokens:        45,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 12},
	}, reqCtx.Usage)
}

func TestOversizedSGLangScalarMetaInfoOverCapSkipped(t *testing.T) {
	t.Parallel()

	reqCtx := &Session{RequestContext: requestcontrol.RequestContext{Parser: sglanghttp.NewSGLangHTTPParser()}}
	line := `data: {"meta_info":{"id":"` + strings.Repeat("i", maxSalvageObjectBytes+32) +
		`","prompt_tokens":5,"completion_tokens":1,"finish_reason":{"type":"stop"}}}`
	salvageDroppedSSELine(t.Context(), reqCtx, []byte(line), true)
	assert.Nil(t, reqCtx.salvagedUsage)
}

func TestSalvageMalformedSGLangObjectKeepsOuterState(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		line string
		want *fwkrequest.Usage
	}{
		{
			name: "unbalanced_close_brace_in_array",
			line: `data: {"meta_info":{"a":[},"text":"x"}`,
		},
		{
			name: "unbalanced_close_brace_in_array_then_valid_meta_info",
			line: `data: {"meta_info":{"a":[},"meta_info":{"prompt_tokens":7,"completion_tokens":2,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 7, CompletionTokens: 2, TotalTokens: 9},
		},
		{
			name: "stray_close_bracket_at_zero_array_depth",
			line: `data: {"meta_info":{"prompt_tokens":5,"a":],"completion_tokens":1,"finish_reason":{"type":"stop"}}}`,
		},
		{
			name: "stray_close_bracket_then_valid_meta_info",
			line: `data: {"meta_info":{"prompt_tokens":5,"a":]},"meta_info":{"prompt_tokens":9,"completion_tokens":2,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 9, CompletionTokens: 2, TotalTokens: 11},
		},
		{
			name: "unclosed_array",
			line: `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"input_token_logprobs":[[-0.5,10,"a"`,
		},
		{
			name: "malformed_object_then_valid_meta_info",
			line: `data: {"meta_info":{"prompt_tokens":5,]}, "meta_info":{"prompt_tokens":9,"completion_tokens":2,"finish_reason":{"type":"stop"}}}`,
			want: &fwkrequest.Usage{PromptTokens: 9, CompletionTokens: 2, TotalTokens: 11},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			reqCtx := &Session{RequestContext: requestcontrol.RequestContext{Parser: sglanghttp.NewSGLangHTTPParser()}}
			salvageDroppedSSELine(t.Context(), reqCtx, []byte(tc.line), true)
			assert.Equal(t, tc.want, reqCtx.salvagedUsage)
		})
	}
}

func TestSalvageTruncatedSGLangArrayAtEndOfStream(t *testing.T) {
	t.Parallel()

	reqCtx := &Session{RequestContext: requestcontrol.RequestContext{Parser: sglanghttp.NewSGLangHTTPParser()}}
	line := `data: {"meta_info":{"prompt_tokens":5,"completion_tokens":1,"input_token_logprobs":[[-0.5,10,"a"`
	salvageDroppedSSELine(t.Context(), reqCtx, []byte(line[:50]), false)
	require.Nil(t, reqCtx.salvagedUsage)
	salvageDroppedSSELine(t.Context(), reqCtx, []byte(line[50:]), true)
	assert.Nil(t, reqCtx.salvagedUsage)
}

func TestSGLangLogprobsUsageUnderLimit(t *testing.T) {
	t.Parallel()

	parser := sglanghttp.NewSGLangHTTPParser()
	meta := `{"prompt_tokens":37,"completion_tokens":8,"cached_tokens":12,"input_token_logprobs":[[-0.5,10,"a\"b]c"],[null,11,[1,2,{"x":1}]]],"input_top_logprobs":[[[0.1,12],[0.2,13]]],"finish_reason":{"type":"stop"}}`
	want := &fwkrequest.Usage{
		PromptTokens:       37,
		CompletionTokens:   8,
		TotalTokens:        45,
		PromptTokenDetails: &fwkrequest.PromptTokenDetails{CachedTokens: 12},
	}

	stream := []byte(`data: {"text":"hi","meta_info":` + meta + `}` + "\n\ndata: [DONE]\n\n")
	got, err := parser.ParseResponse(t.Context(), stream, map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}, true)
	require.NoError(t, err)
	require.NotNil(t, got)
	assert.Equal(t, want, got.Usage)

	body := []byte(`{"text":"hi","meta_info":` + meta + `}`)
	got, err = parser.ParseResponse(t.Context(), body, nil, true)
	require.NoError(t, err)
	require.NotNil(t, got)
	assert.Equal(t, want, got.Usage)
}
