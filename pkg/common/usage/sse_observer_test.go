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

func TestSSEResponseObserver_MessagesZeroInputBesideCacheCounts(t *testing.T) {
	obs := NewSSEResponseObserver()
	obs.RecordUsageBlock(map[string]any{
		"input_tokens": float64(320),
	}, reqcommon.FieldMessage, reqcommon.MessageEventStart)
	obs.RecordUsageBlock(map[string]any{
		"input_tokens":                float64(0),
		"output_tokens":               float64(15),
		"cache_read_input_tokens":     float64(256),
		"cache_creation_input_tokens": float64(64),
	}, "", reqcommon.MessageEventDelta)

	want := Tokens{PromptTokens: 320, CompletionTokens: 15, TotalTokens: 335, CachedTokens: 256, HasCachedTokens: true}
	if got := obs.Snapshot().Usage; got != want {
		t.Fatalf("usage = %+v, want %+v", got, want)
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
	obs := NewSSEResponseObserver()
	chunk := []byte("data: {\"id\":\"chatcmpl-1\",\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n")
	allocs := testing.AllocsPerRun(100, func() {
		obs.ObserveNonUsageChunk(chunk)
	})
	if allocs != 0 {
		t.Fatalf("ObserveNonUsageChunk allocated %v times on healthy chunk, want 0", allocs)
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
