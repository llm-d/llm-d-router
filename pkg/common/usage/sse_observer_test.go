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

package usage

import (
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestSSEResponseObserverContext(t *testing.T) {
	if got := SSEResponseObserverFromContext(nil); got != nil { //nolint:staticcheck // testing nil context guard
		t.Fatalf("nil context returned %v, want nil", got)
	}
	base := t.Context()
	if got := SSEResponseObserverFromContext(base); got != nil {
		t.Fatalf("context without an observer returned %v, want nil", got)
	}
	if got := WithSSEResponseObserver(base, nil); got != base {
		t.Fatalf("WithSSEResponseObserver(nil) should return original context")
	}
	obs := NewSSEResponseObserver()
	ctx := WithSSEResponseObserver(base, obs)
	if got := SSEResponseObserverFromContext(ctx); got != obs {
		t.Fatalf("SSEResponseObserverFromContext = %v, want %v", got, obs)
	}
}

func TestSSEResponseObserver_OpenAIUsageAndMerging(t *testing.T) {
	obs := NewSSEResponseObserver()
	obs.RecordUsageBlock(map[string]any{
		"prompt_tokens":         float64(10),
		"completion_tokens":     float64(4),
		"prompt_tokens_details": map[string]any{"cached_tokens": float64(6)},
	}, "", "")
	obs.RecordUsageBlock(map[string]any{
		"prompt_tokens":         float64(10),
		"completion_tokens":     float64(12),
		"total_tokens":          float64(22),
		"prompt_tokens_details": map[string]any{"cached_tokens": float64(0)},
	}, "", "")

	snap := obs.Snapshot()
	if !snap.HasUsage {
		t.Fatal("HasUsage = false, want true")
	}
	if snap.Usage.PromptTokens != 10 || snap.Usage.CompletionTokens != 12 || snap.Usage.TotalTokens != 22 {
		t.Fatalf("unexpected usage counts: %+v", snap.Usage)
	}
	// Non-zero cached count is preserved over a later placeholder zero.
	if !snap.Usage.HasCachedTokens || snap.Usage.CachedTokens != 6 {
		t.Fatalf("unexpected cached tokens: %+v", snap.Usage)
	}
}

func TestSSEResponseObserver_ExplicitZeroCachedTokens(t *testing.T) {
	obs := NewSSEResponseObserver()
	obs.RecordUsageBlock(map[string]any{
		"prompt_tokens":         float64(15),
		"completion_tokens":     float64(5),
		"total_tokens":          float64(20),
		"prompt_tokens_details": map[string]any{"cached_tokens": float64(0)},
	}, "", "")

	snap := obs.Snapshot()
	if !snap.Usage.HasCachedTokens || snap.Usage.CachedTokens != 0 {
		t.Fatalf("expected HasCachedTokens=true, CachedTokens=0; got %+v", snap.Usage)
	}
}

func TestSSEResponseObserver_ResponsesTerminalGuard(t *testing.T) {
	obs := NewSSEResponseObserver()
	obs.RecordUsageBlock(map[string]any{
		"input_tokens":  float64(5),
		"output_tokens": float64(1),
	}, reqcommon.FieldResponse, "response.in_progress")
	if obs.Snapshot().HasUsage {
		t.Fatal("response.in_progress must not record usage")
	}

	obs.RecordUsageBlock(map[string]any{
		"input_tokens":         float64(31),
		"output_tokens":        float64(12),
		"total_tokens":         float64(43),
		"input_tokens_details": map[string]any{"cached_tokens": float64(16)},
	}, reqcommon.FieldResponse, reqcommon.ResponsesEventCompleted)

	snap := obs.Snapshot()
	if !snap.HasUsage || snap.Usage.PromptTokens != 31 || snap.Usage.CompletionTokens != 12 ||
		snap.Usage.TotalTokens != 43 || !snap.Usage.HasCachedTokens || snap.Usage.CachedTokens != 16 {
		t.Fatalf("unexpected responses usage: %+v", snap)
	}
}

func TestSSEResponseObserver_MessagesDisjointInputFolding(t *testing.T) {
	obs := NewSSEResponseObserver()
	obs.RecordUsageBlock(map[string]any{
		"input_tokens":                float64(25),
		"cache_read_input_tokens":     float64(10),
		"cache_creation_input_tokens": float64(5),
	}, reqcommon.FieldMessage, reqcommon.MessageEventStart)
	obs.RecordUsageBlock(map[string]any{
		"input_tokens":  float64(30),
		"output_tokens": float64(15),
	}, "", reqcommon.MessageEventDelta)

	snap := obs.Snapshot()
	if !snap.HasUsage {
		t.Fatal("HasUsage = false, want true")
	}
	if snap.Usage.PromptTokens != 45 || snap.Usage.CompletionTokens != 15 || snap.Usage.TotalTokens != 60 {
		t.Fatalf("unexpected messages usage: %+v", snap.Usage)
	}
	if !snap.Usage.HasCachedTokens || snap.Usage.CachedTokens != 10 {
		t.Fatalf("unexpected messages cached tokens: %+v", snap.Usage)
	}
}

func TestSSEResponseObserver_MessagesIgnoresOtherUsage(t *testing.T) {
	obs := NewSSEResponseObserver()
	obs.RecordUsageBlock(map[string]any{"input_tokens": float64(25)}, "", reqcommon.MessageEventStart)
	obs.RecordUsageBlock(map[string]any{"output_tokens": float64(15)}, reqcommon.FieldMessage, reqcommon.MessageEventDelta)
	obs.RecordUsageBlock(map[string]any{"input_tokens": float64(9)}, reqcommon.FieldMessage, "message_stop")

	if snap := obs.Snapshot(); snap.HasUsage || snap.Usage != (Tokens{}) {
		t.Fatalf("usage outside message_start's message and message_delta's top level must be ignored: %+v", snap)
	}
}

func TestSSEResponseObserver_EventTypeFilters(t *testing.T) {
	block := map[string]any{
		"input_tokens":  float64(7),
		"output_tokens": float64(3),
		"total_tokens":  float64(10),
	}
	for _, tc := range []struct {
		name      string
		wrapper   string
		eventType string
		wantUsage bool
	}{
		{name: "speech_audio_delta", eventType: "speech.audio.delta"},
		{name: "speech_audio_done", eventType: reqcommon.SpeechAudioEventDone, wantUsage: true},
		{name: "responses_in_progress", wrapper: reqcommon.FieldResponse, eventType: "response.in_progress"},
		{name: "responses_completed", wrapper: reqcommon.FieldResponse, eventType: reqcommon.ResponsesEventCompleted, wantUsage: true},
		{name: "responses_incomplete", wrapper: reqcommon.FieldResponse, eventType: reqcommon.ResponsesEventIncomplete, wantUsage: true},
		{name: "responses_failed", wrapper: reqcommon.FieldResponse, eventType: reqcommon.ResponsesEventFailed, wantUsage: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			obs := NewSSEResponseObserver()
			obs.RecordUsageBlock(block, tc.wrapper, tc.eventType)
			snap := obs.Snapshot()
			if snap.HasUsage != tc.wantUsage {
				t.Fatalf("HasUsage = %v, want %v", snap.HasUsage, tc.wantUsage)
			}
			want := Tokens{}
			if tc.wantUsage {
				want = Tokens{PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10}
			}
			if snap.Usage != want {
				t.Fatalf("Usage = %+v, want %+v", snap.Usage, want)
			}
		})
	}
}

func TestSSEResponseObserver_ObserveNonUsageChunkAndErrors(t *testing.T) {
	obs := NewSSEResponseObserver()
	obs.ObserveNonUsageChunk([]byte(
		"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
			"data: {\"choices\":[{\"delta\":{\"content\":\"!\"}}]}\n\n" +
			"data: [DONE]\n\n",
	))
	snap := obs.Snapshot()
	if snap.StreamedEvents != 2 || snap.StreamErrorStatus != 0 {
		t.Fatalf("unexpected healthy snapshot: %+v", snap)
	}

	obs.ObserveNonUsageChunk([]byte("data: {\"error\":{\"message\":\"boom\",\"code\":503}}\n\n"))
	obs.ObserveNonUsageChunk([]byte("data: {\"error\":{\"message\":\"second\",\"code\":500}}\n\n"))
	snap = obs.Snapshot()
	if snap.StreamedEvents != 4 {
		t.Fatalf("StreamedEvents = %d, want 4", snap.StreamedEvents)
	}
	if snap.StreamErrorStatus != 503 {
		t.Fatalf("StreamErrorStatus = %d, want 503 (first error wins)", snap.StreamErrorStatus)
	}
}

func TestSSEResponseObserver_ObserveNonUsageChunkHealthyAllocs(t *testing.T) {
	cases := []struct {
		name  string
		chunk string
	}{
		{
			name:  "basic_content_delta",
			chunk: "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n",
		},
		{
			name:  "null_finish_reason_and_empty_tool_placeholders",
			chunk: "data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\",\"tool_calls\":[],\"function_call\":null},\"finish_reason\":null}]}\n\n",
		},
		{
			name:  "messages_content_delta",
			chunk: "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			obs := NewSSEResponseObserver()
			chunk := []byte(tc.chunk)
			allocs := testing.AllocsPerRun(100, func() {
				obs.ObserveNonUsageChunk(chunk)
			})
			if allocs != 0 {
				t.Fatalf("ObserveNonUsageChunk allocated %v times on healthy chunk, want 0", allocs)
			}
		})
	}
}

func TestSSEResponseObserver_ResponseSignals(t *testing.T) {
	cached := 16
	cases := []struct {
		name             string
		opts             Options
		chunks           []string
		wantFinishReason string
		wantHasToolCalls bool
	}{
		{
			name: "chat_tool_calls_delta_and_finish_reason",
			chunks: []string{
				"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\"}]},\"finish_reason\":null}]}\n\n",
				"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
				"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n",
				"data: [DONE]\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonToolCalls,
			wantHasToolCalls: true,
		},
		{
			name: "chat_function_call_delta_and_stop",
			chunks: []string{
				"data: {\"choices\":[{\"index\":0,\"delta\":{\"function_call\":{\"name\":\"lookup\"}},\"finish_reason\":null}]}\n\n",
				"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
				"data: [DONE]\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonStop,
			wantHasToolCalls: true,
		},
		{
			name: "chat_multi_choice_reports_choice_zero_finish_reason",
			chunks: []string{
				"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"length\"}]}\n\n",
				"data: {\"choices\":[{\"index\":1,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
				"data: [DONE]\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonLength,
			wantHasToolCalls: true,
		},
		{
			name: "chat_finish_reason_same_frame_as_usage_with_rewrite",
			opts: Options{CachedTokens: &cached},
			chunks: []string{
				"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":4,\"total_tokens\":24,\"prompt_tokens_details\":{\"cached_tokens\":8}}}\n\n",
				"data: [DONE]\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonStop,
			wantHasToolCalls: false,
		},
		{
			name: "chat_split_finish_reason_line_across_writes",
			chunks: []string{
				"data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_",
				"reason\":\"length\"}]}\n\n",
				"data: [DONE]\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonLength,
			wantHasToolCalls: false,
		},
		{
			name: "chat_unterminated_tail_flush_captures_finish_reason",
			chunks: []string{
				`data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
			},
			wantFinishReason: reqcommon.FinishReasonStop,
			wantHasToolCalls: false,
		},
		{
			name: "responses_completed_with_function_call_and_string_delta_noise",
			chunks: []string{
				"data: {\"type\":\"response.output_text.delta\",\"delta\":\"mention function_call and finish_reason in text\"}\n\n",
				"data: {\"type\":\"response.output_item.added\",\"item\":{\"type\":\"function_call\",\"name\":\"lookup\"}}\n\n",
				"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"function_call\"}],\"usage\":{\"input_tokens\":40,\"output_tokens\":10,\"total_tokens\":50}}}\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonToolCalls,
			wantHasToolCalls: true,
		},
		{
			name: "responses_completed_without_usage",
			chunks: []string{
				"data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output\":[{\"type\":\"message\"}]}}\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonStop,
			wantHasToolCalls: false,
		},
		{
			name: "responses_incomplete_max_output_tokens",
			chunks: []string{
				"data: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"},\"usage\":{\"input_tokens\":10,\"output_tokens\":3,\"total_tokens\":13}}}\n\n",
			},
			wantFinishReason: reqcommon.FinishReasonLength,
			wantHasToolCalls: false,
		},
		{
			name: "responses_failed",
			chunks: []string{
				"data: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"usage\":{\"input_tokens\":10,\"output_tokens\":0,\"total_tokens\":10}}}\n\n",
			},
			wantFinishReason: "failed",
			wantHasToolCalls: false,
		},
		{
			name: "messages_tool_use_and_stop_reason",
			chunks: []string{
				"data: {\"type\":\"message_start\",\"message\":{\"stop_reason\":null,\"usage\":{\"input_tokens\":10}}}\n\n",
				"data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_1\"}}\n\n",
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":12}}\n\n",
			},
			wantFinishReason: reqcommon.StopReasonToolUse,
			wantHasToolCalls: true,
		},
		{
			name: "messages_max_tokens_without_usage",
			chunks: []string{
				"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"}}\n\n",
			},
			wantFinishReason: "max_tokens",
			wantHasToolCalls: false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			obs := NewSSEResponseObserver()
			opts := tc.opts
			opts.SSEObserver = obs
			rec := httptest.NewRecorder()
			w, finalize := NewResponseWriter(rec, opts, true)
			for _, chunk := range tc.chunks {
				if _, err := w.Write([]byte(chunk)); err != nil {
					t.Fatalf("Write(%q) error = %v", chunk, err)
				}
			}
			obs.Flush()
			if err := finalize(); err != nil {
				t.Fatalf("finalize() error = %v", err)
			}
			snap := obs.Snapshot()
			if snap.FinishReason != tc.wantFinishReason {
				t.Errorf("FinishReason = %q, want %q", snap.FinishReason, tc.wantFinishReason)
			}
			if snap.HasToolCalls != tc.wantHasToolCalls {
				t.Errorf("HasToolCalls = %v, want %v", snap.HasToolCalls, tc.wantHasToolCalls)
			}
			if strings.HasPrefix(tc.name, "chat_finish_reason_same_frame") && !strings.Contains(rec.Body.String(), `"cached_tokens":16`) {
				t.Errorf("expected rewritten cached_tokens=16, got %s", rec.Body.String())
			}
		})
	}
}

func TestSSEResponseObserver_ConcurrentRace(t *testing.T) {
	obs := NewSSEResponseObserver()
	flushed := false
	obs.SetFlush(func() { flushed = true })

	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 50 {
				obs.RecordDataEvent()
				obs.ObserveNonUsageChunk([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n"))
				obs.RecordUsageBlock(map[string]any{
					"prompt_tokens":     float64(10),
					"completion_tokens": float64(5),
				}, "", "")
				obs.RecordStreamError(500)
				_ = obs.Snapshot()
			}
		}()
	}
	wg.Wait()
	obs.Flush()
	if !flushed {
		t.Fatal("Flush callback was not invoked")
	}
	snap := obs.Snapshot()
	if snap.StreamedEvents != 400 || snap.StreamErrorStatus != 500 || snap.Usage.PromptTokens != 10 {
		t.Fatalf("unexpected concurrent snapshot: %+v", snap)
	}
}
