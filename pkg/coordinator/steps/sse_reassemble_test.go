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

package steps

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// frame unmarshals a streaming SSE data payload the way the scanner does, so the
// numeric types the reassembler sees (float64) match the runtime path.
func frame(t *testing.T, payload string) map[string]any {
	t.Helper()
	var m map[string]any
	require.NoError(t, json.Unmarshal([]byte(payload), &m))
	return m
}

// decodedReply encodes r's reply and decodes it, so assertions read the reply a
// client receives.
func decodedReply(t *testing.T, r *sseReassembler) map[string]any {
	t.Helper()
	payload, err := r.encodeReply()
	require.NoError(t, err)
	var m map[string]any
	require.NoError(t, json.Unmarshal(payload, &m))
	return m
}

func TestSSEReassemble_Chat(t *testing.T) {
	r := newSSEReassembler(sseShapeChat, 0)
	r.add(frame(t, `{"id":"cmpl-1","object":"chat.completion.chunk","created":100,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"He"},"finish_reason":null}]}`))
	r.add(frame(t, `{"choices":[{"index":0,"delta":{"content":"llo"},"finish_reason":null}]}`))
	r.add(frame(t, `{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`))
	r.add(frame(t, `{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`))

	got := decodedReply(t, r)
	require.Equal(t, "cmpl-1", got["id"])
	require.Equal(t, "chat.completion", got["object"])
	require.Equal(t, "m", got["model"])
	require.EqualValues(t, 100, got["created"])

	choices := got["choices"].([]any)
	require.Len(t, choices, 1)
	choice := choices[0].(map[string]any)
	require.EqualValues(t, 0, choice["index"])
	require.Equal(t, "stop", choice["finish_reason"])
	msg := choice["message"].(map[string]any)
	require.Equal(t, "assistant", msg["role"])
	require.Equal(t, "Hello", msg["content"])

	usage := got["usage"].(map[string]any)
	require.EqualValues(t, 5, usage["prompt_tokens"])
	require.EqualValues(t, 2, usage["completion_tokens"])
	require.EqualValues(t, 7, usage["total_tokens"])
}

func TestDeltaHasUnfoldableField(t *testing.T) {
	tests := []struct {
		name  string
		delta map[string]any
		want  bool
	}{
		{"empty", map[string]any{}, false},
		{"role only", map[string]any{"role": "assistant"}, false},
		{"content only", map[string]any{"content": "hi"}, false},
		{"role and content", map[string]any{"role": "assistant", "content": "hi"}, false},
		{"null tool_calls ignored", map[string]any{"content": "hi", "tool_calls": nil}, false},
		{"reasoning", map[string]any{"reasoning": "let me think"}, false},
		{"reasoning_content", map[string]any{"reasoning_content": "let me think"}, false},
		{"non_string_reasoning", map[string]any{"reasoning": []any{"think"}}, true},
		{"non_string_reasoning_content", map[string]any{"reasoning_content": true}, true},
		{"tool_calls", map[string]any{"content": "", "tool_calls": []any{map[string]any{}}}, true},
		{"refusal", map[string]any{"refusal": "no"}, true},
		{"annotations", map[string]any{"content": "x", "annotations": []any{}}, true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, deltaHasUnfoldableField(tc.delta))
		})
	}
}

func TestSSEReassemble_FlagsLossyDelta(t *testing.T) {
	r := newSSEReassembler(sseShapeChat, 0)
	r.add(frame(t, `{"choices":[{"index":0,"delta":{"role":"assistant"}}]}`))
	require.False(t, r.lossyFrame, "a role-only delta is not lossy")

	r.add(frame(t, `{"choices":[{"index":0,"delta":{"reasoning":"let me think","refusal":"no"}}]}`))
	require.True(t, r.lossyFrame, "a refusal alongside reasoning must flag the reply lossy")
}

// TestSSEReassemble_IgnoresMalformedFrameParts verifies the reassembler skips a
// choices entry that is not an object and a frame with no choices array, folding
// only the well-formed choice, so a malformed frame cannot panic or corrupt the
// reply.
func TestSSEReassemble_IgnoresMalformedFrameParts(t *testing.T) {
	r := newSSEReassembler(sseShapeChat, 0)
	// A choices array mixing a non-object entry with a real one.
	r.add(frame(t, `{"choices":["not-an-object",{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`))
	// A frame whose choices field is not an array at all.
	r.add(frame(t, `{"choices":"nope"}`))
	r.add(frame(t, `{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`))

	choices := decodedReply(t, r)["choices"].([]any)
	require.Len(t, choices, 1)
	msg := choices[0].(map[string]any)["message"].(map[string]any)
	require.Equal(t, "hi", msg["content"])
}

// TestSSEReassemble_ChoicesChargedToCeiling verifies each choice the reassembler
// keeps is charged its per-choice envelope overhead, so an upstream that streams
// many empty choices trips the per-request ceiling instead of growing the choice
// map past the reservation. A choice index seen again is not charged twice.
func TestSSEReassemble_ChoicesChargedToCeiling(t *testing.T) {
	r := newSSEReassembler(sseShapeText, 0)
	r.add(frame(t, `{"choices":[{"index":0,"text":""}]}`))
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes, r.bufferedBytes(), "a new choice is charged its overhead")
	r.add(frame(t, `{"choices":[{"index":0,"text":"hi"}]}`))
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes+len("hi"), r.bufferedBytes(), "a repeated index is not charged again")

	var sb strings.Builder
	for i := 0; i < 1000; i++ {
		fmt.Fprintf(&sb, "data: {\"choices\":[{\"index\":%d,\"text\":\"\",\"finish_reason\":\"stop\"}]}\n\n", i)
	}
	sb.WriteString("data: [DONE]\n\n")
	err := scanForcedResponse(strings.NewReader(sb.String()), newSSEReassembler(sseShapeText, 100000000), forceStreamSizes{ceiling: 64 << 10}, nil, nil)
	require.ErrorIs(t, err, errForceStreamCeiling, "empty choices past the reservation trip the ceiling")
}

// TestSSEReassemble_UnfoldedChoiceKeyIsLossy verifies a non-null choice key the
// fold does not reassemble marks the reply lossy, for the chat, text and generate
// shapes. The frames are vLLM v0.31 stream shapes: return_token_ids streams
// token_ids on a chat or text choice, and enable_return_routed_experts streams
// routed_experts on a generate choice. A null value carries no data and is ignored,
// since vLLM's generate stream sends routed_experts and sampling_mask as null on
// every chunk.
func TestSSEReassemble_UnfoldedChoiceKeyIsLossy(t *testing.T) {
	for _, tc := range []struct {
		name  string
		shape sseShape
		frame string
		want  bool
	}{
		{"chat token_ids", sseShapeChat, `{"choices":[{"index":0,"delta":{"content":"hi"},"logprobs":null,"finish_reason":null,"token_ids":[151667]}]}`, true},
		{"text token_ids", sseShapeText, `{"choices":[{"index":0,"text":"hi","logprobs":null,"finish_reason":null,"prompt_token_ids":null,"token_ids":[13]}]}`, true},
		{"text prompt_token_ids", sseShapeText, `{"choices":[{"index":0,"text":"hi","prompt_token_ids":[1,2]}]}`, true},
		{"generate routed_experts", sseShapeGenerate, `{"request_id":"g","choices":[{"index":0,"token_ids":[13],"routed_experts":"AAEC"}]}`, true},
		{"generate sampling_mask", sseShapeGenerate, `{"request_id":"g","choices":[{"index":0,"token_ids":[13],"sampling_mask":[[1]]}]}`, true},
		{"logprobs value", sseShapeText, `{"choices":[{"index":0,"text":"hi","logprobs":{"tokens":["hi"]}}]}`, true},
		{"generate nulls", sseShapeGenerate, `{"request_id":"g","choices":[{"index":0,"logprobs":null,"finish_reason":null,"token_ids":[13],"routed_experts":null,"sampling_mask":null}],"usage":null}`, false},
		{"chat folded keys", sseShapeChat, `{"choices":[{"index":0,"delta":{"content":"hi"},"logprobs":null,"finish_reason":"stop","stop_reason":"7"}]}`, false},
		{"text folded keys", sseShapeText, `{"choices":[{"index":0,"text":"","logprobs":null,"finish_reason":"stop","stop_reason":"7","prompt_token_ids":null,"token_ids":null}]}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newSSEReassembler(tc.shape, 0)
			r.add(frame(t, tc.frame))
			require.Equal(t, tc.want, r.lossyFrame)
		})
	}
}

// TestSSEReassemble_UnfoldedTopLevelKeyIsLossy verifies a non-null top-level key
// outside the envelope the fold rebuilds marks the reply lossy. vLLM's chat stream
// with return_token_ids sends prompt_token_ids on its first chunk, which the
// non-streaming reply carries at the top level.
func TestSSEReassemble_UnfoldedTopLevelKeyIsLossy(t *testing.T) {
	for _, tc := range []struct {
		name  string
		shape sseShape
		frame string
		want  bool
	}{
		{"chat prompt_token_ids", sseShapeChat, `{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}],"prompt_token_ids":[151644,872],"prompt_text":null}`, true},
		{"generate mm_placeholders", sseShapeGenerate, `{"request_id":"g","choices":[],"mm_placeholders":{"image":[]}}`, true},
		{"chat envelope only", sseShapeChat, `{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","system_fingerprint":"fp","choices":[],"usage":{"prompt_tokens":9}}`, false},
		{"chat null extras", sseShapeChat, `{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"prompt_token_ids":null,"prompt_text":null,"metrics":null}`, false},
		{"generate envelope only", sseShapeGenerate, `{"request_id":"g","choices":[],"usage":{"prompt_tokens":3}}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newSSEReassembler(tc.shape, 0)
			r.add(frame(t, tc.frame))
			require.Equal(t, tc.want, r.lossyFrame)
		})
	}
}

// TestSSEReassemble_KeepsMetrics verifies the per-request metrics vLLM puts on
// the final include_usage chunk, with --enable-per-request-metrics or under
// speculative decoding, are kept on the reply rather than taken as unfolded data.
// vLLM's non-streaming reply carries the same top-level metrics.
func TestSSEReassemble_KeepsMetrics(t *testing.T) {
	for _, tc := range []struct {
		name  string
		shape sseShape
		last  string
	}{
		{"chat", sseShapeChat, `{"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":3},"metrics":{"ttft_s":0.05,"speculative_decoding":{"num_drafts":2}}}`},
		{"text", sseShapeText, `{"id":"c","object":"text_completion","created":1,"model":"m","choices":[],"usage":{"prompt_tokens":3},"metrics":{"ttft_s":0.05,"speculative_decoding":{"num_drafts":2}}}`},
		{"generate", sseShapeGenerate, `{"request_id":"g","choices":[],"usage":{"prompt_tokens":3},"metrics":{"ttft_s":0.05,"speculative_decoding":{"num_drafts":2}}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newSSEReassembler(tc.shape, 1)
			r.add(frame(t, tc.last))
			require.False(t, r.lossyFrame, "metrics is folded, not dropped")
			require.Equal(t, map[string]any{"ttft_s": 0.05, "speculative_decoding": map[string]any{"num_drafts": float64(2)}}, decodedReply(t, r)["metrics"])
		})
	}
}

// TestSSEReassemble_StopReason verifies stop_reason, which vLLM's non-streaming
// choices always carry and its stream sets on the finish chunk, is kept on every
// chat, text and generate choice, defaulting to null.
func TestSSEReassemble_StopReason(t *testing.T) {
	for _, tc := range []struct {
		name   string
		shape  sseShape
		frames []string
		want   any
	}{
		{"text stop string", sseShapeText, []string{`{"choices":[{"index":0,"text":" 5, 6, "}]}`, `{"choices":[{"index":0,"text":"","finish_reason":"stop","stop_reason":"7"}]}`}, "7"},
		{"chat stop token id", sseShapeChat, []string{`{"choices":[{"index":0,"delta":{"content":"hi"}}]}`, `{"choices":[{"index":0,"delta":{},"finish_reason":"stop","stop_reason":151645}]}`}, float64(151645)},
		{"generate no stop", sseShapeGenerate, []string{`{"request_id":"g","choices":[{"index":0,"finish_reason":"length","token_ids":[1]}]}`}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newSSEReassembler(tc.shape, 0)
			for _, f := range tc.frames {
				r.add(frame(t, f))
			}
			choice := decodedReply(t, r)["choices"].([]any)[0].(map[string]any)
			require.Contains(t, choice, "stop_reason", "stop_reason is always present")
			require.Equal(t, tc.want, choice["stop_reason"])
		})
	}
}

// TestSSEReassemble_UsageChargedToCeiling verifies the retained usage block counts
// toward bufferedBytes, so usage-only frames that add new fields, or grow an
// existing one, trip the per-request ceiling instead of growing the heap past the
// reservation. A field that repeats at the same size is charged once, so the
// trailing usage frame of a well-behaved stream costs only its own size.
func TestSSEReassemble_UsageChargedToCeiling(t *testing.T) {
	r := newSSEReassembler(sseShapeChat, 0)
	r.add(frame(t, `{"choices":[],"usage":{"prompt_tokens":5}}`))
	first := r.bufferedBytes()
	require.Positive(t, first, "a retained usage field is charged")
	r.add(frame(t, `{"choices":[],"usage":{"prompt_tokens":5}}`))
	require.Equal(t, first, r.bufferedBytes(), "a repeated field is not charged twice")
	r.add(frame(t, `{"choices":[],"usage":{"completion_tokens":2}}`))
	require.Greater(t, r.bufferedBytes(), first, "a new field is charged")

	var sb strings.Builder
	for i := 0; i < 1000; i++ {
		fmt.Fprintf(&sb, "data: {\"choices\":[],\"usage\":{\"field_%04d\":\"%s\"}}\n\n", i, strings.Repeat("x", 64))
	}
	sb.WriteString("data: [DONE]\n\n")
	err := scanForcedResponse(strings.NewReader(sb.String()), newSSEReassembler(sseShapeChat, 1), forceStreamSizes{ceiling: 4096}, nil, nil)
	require.ErrorIs(t, err, errForceStreamCeiling, "usage-only frames past the reservation trip the ceiling")

	// One key, first seen small, then resent with a value past the reservation.
	grow := "data: {\"choices\":[],\"usage\":{\"note\":\"x\"}}\n\n" +
		"data: {\"choices\":[],\"usage\":{\"note\":\"" + strings.Repeat("y", 3500) + "\"}}\n\n" +
		"data: {\"choices\":[],\"usage\":{\"note\":\"" + strings.Repeat("y", 4500) + "\"}}\n\n" +
		"data: [DONE]\n\n"
	err = scanForcedResponse(strings.NewReader(grow), newSSEReassembler(sseShapeChat, 1), forceStreamSizes{ceiling: 4096}, nil, nil)
	require.ErrorIs(t, err, errForceStreamCeiling, "a repeated field that grows is charged its growth")

	// A field that shrinks gives back the difference, so the charge tracks what is held.
	shrink := newSSEReassembler(sseShapeChat, 0)
	shrink.add(frame(t, `{"choices":[],"usage":{"note":"`+strings.Repeat("y", 100)+`"}}`))
	shrink.add(frame(t, `{"choices":[],"usage":{"note":"y"}}`))
	require.EqualValues(t, len(`note`)+len(`"y"`), shrink.bufferedBytes())
}

// TestSSEReassemble_MergesUsageAcrossFrames verifies usage folds field by field
// across frames: a server that reports halves in separate frames (or overrides an
// earlier value) ends with every field, matching mergeUsage.
func TestSSEReassemble_MergesUsageAcrossFrames(t *testing.T) {
	r := newSSEReassembler(sseShapeChat, 0)
	r.add(frame(t, `{"choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`))
	r.add(frame(t, `{"choices":[],"usage":{"prompt_tokens":5}}`))
	r.add(frame(t, `{"choices":[],"usage":{"completion_tokens":2,"total_tokens":7}}`))

	usage := decodedReply(t, r)["usage"].(map[string]any)
	require.EqualValues(t, 5, usage["prompt_tokens"])
	require.EqualValues(t, 2, usage["completion_tokens"])
	require.EqualValues(t, 7, usage["total_tokens"])
}

func TestSSEReassemble_Text(t *testing.T) {
	r := newSSEReassembler(sseShapeText, 0)
	r.add(frame(t, `{"id":"cmpl-2","object":"text_completion","created":200,"model":"m","choices":[{"index":0,"text":"He","finish_reason":null}]}`))
	r.add(frame(t, `{"choices":[{"index":0,"text":"llo","finish_reason":"length"}]}`))
	r.add(frame(t, `{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}`))

	got := decodedReply(t, r)
	require.Equal(t, "cmpl-2", got["id"])
	require.Equal(t, "text_completion", got["object"])

	choices := got["choices"].([]any)
	require.Len(t, choices, 1)
	choice := choices[0].(map[string]any)
	require.EqualValues(t, 0, choice["index"])
	require.Equal(t, "Hello", choice["text"])
	require.Equal(t, "length", choice["finish_reason"])

	usage := got["usage"].(map[string]any)
	require.EqualValues(t, 7, usage["total_tokens"])
}

// The text shape has no chunk-vs-final object rename, so an object the stream
// never carried defaults rather than coming through empty.
func TestSSEReassemble_TextDefaultsObject(t *testing.T) {
	r := newSSEReassembler(sseShapeText, 0)
	r.add(frame(t, `{"id":"g-1","choices":[{"index":0,"text":"hi"}]}`))
	require.Equal(t, "text_completion", decodedReply(t, r)["object"])
}

func TestSSEReassemble_MultipleChoices(t *testing.T) {
	r := newSSEReassembler(sseShapeChat, 0)
	r.add(frame(t, `{"choices":[{"index":1,"delta":{"reasoning":"second"}},{"index":0,"delta":{"reasoning":"first"}}]}`))
	r.add(frame(t, `{"id":"c","object":"chat.completion.chunk","model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"A"}},{"index":1,"delta":{"role":"assistant","content":"B"}}]}`))
	r.add(frame(t, `{"choices":[{"index":1,"delta":{"content":"b"},"finish_reason":"stop"},{"index":0,"delta":{"content":"a"},"finish_reason":"stop"}]}`))

	choices := decodedReply(t, r)["choices"].([]any)
	require.Len(t, choices, 2)

	byIndex := map[int]map[string]any{}
	for _, c := range choices {
		cm := c.(map[string]any)
		idx := int(cm["index"].(float64))
		byIndex[idx] = cm
	}
	require.Equal(t, "Aa", byIndex[0]["message"].(map[string]any)["content"])
	require.Equal(t, "Bb", byIndex[1]["message"].(map[string]any)["content"])
	require.Equal(t, "first", byIndex[0]["message"].(map[string]any)["reasoning"])
	require.Equal(t, "second", byIndex[1]["message"].(map[string]any)["reasoning"])
}

// Choices must come out ordered by index regardless of the order the frames
// first mentioned them.
func TestSSEReassemble_ChoiceOrder(t *testing.T) {
	r := newSSEReassembler(sseShapeText, 0)
	r.add(frame(t, `{"choices":[{"index":2,"text":"c"},{"index":0,"text":"a"}]}`))
	r.add(frame(t, `{"choices":[{"index":1,"text":"b"}]}`))

	choices := decodedReply(t, r)["choices"].([]any)
	require.Len(t, choices, 3)
	for i, c := range choices {
		require.EqualValues(t, i, c.(map[string]any)["index"])
	}
}

func TestSSEReassemble_BufferedBytesTracksContent(t *testing.T) {
	r := newSSEReassembler(sseShapeText, 0)
	require.Zero(t, r.bufferedBytes())
	r.add(frame(t, `{"choices":[{"index":0,"text":"hello"}]}`))
	// The new choice's envelope overhead plus its text.
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes+5, r.bufferedBytes())
	r.add(frame(t, `{"choices":[{"index":0,"text":"!"}]}`))
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes+6, r.bufferedBytes())
}

func TestSSEReassemble_ReasoningBytes(t *testing.T) {
	for _, field := range []string{"reasoning", "reasoning_content"} {
		t.Run(field, func(t *testing.T) {
			r := newSSEReassembler(sseShapeChat, 1)
			r.add(frame(t, fmt.Sprintf(`{"choices":[{"delta":{%q:"one"}}]}`, field)))
			r.add(frame(t, fmt.Sprintf(`{"choices":[{"delta":{%q:" two","content":"answer"}}]}`, field)))
			want := forceStreamPerChoiceOverheadBytes + len("one two") + len("answer")
			require.EqualValues(t, want, r.bufferedBytes())

			newReplyStream(r).drain(true)
			require.EqualValues(t, forceStreamPerChoiceOverheadBytes, r.bufferedBytes())
			require.EqualValues(t, want, r.relayedBytes())
		})
	}
}

func TestShapeForAPIType(t *testing.T) {
	for _, tc := range []struct {
		apiType reqcommon.APIType
		want    sseShape
	}{
		{reqcommon.APITypeChatCompletions, sseShapeChat},
		{reqcommon.APITypeCompletions, sseShapeText},
		{reqcommon.APITypeVLLMGenerate, sseShapeGenerate},
		{reqcommon.APITypeResponses, sseShapeResponses},
		{reqcommon.APITypeMessages, sseShapeMessages},
	} {
		got, ok := shapeForAPIType(tc.apiType)
		require.True(t, ok)
		require.Equal(t, tc.want, got)
	}

	// An API the force-stream path does not handle reports ok=false, so the caller
	// declines to force-stream rather than misparsing the stream as text.
	_, ok := shapeForAPIType(reqcommon.APITypeSGLangGenerate)
	require.False(t, ok)
}

// TestSSEReassemble_ChoiceBeyondNIsLossy verifies a choice whose index is at or
// beyond the declared n marks the reply lossy rather than being dropped, so the
// request falls back instead of returning a 200 missing that choice. vLLM's
// completions stream numbers choices output.index + prompt_idx*n, so a prompt list
// of two with n=1 streams indices 0 and 1. The choice is still not stored, so an
// upstream reporting surplus choices cannot grow memory past the reservation.
func TestSSEReassemble_ChoiceBeyondNIsLossy(t *testing.T) {
	r := newSSEReassembler(sseShapeText, 1)
	r.add(frame(t, `{"choices":[{"index":0,"text":"keep"},{"index":1,"text":"second prompt"}]}`))

	require.True(t, r.lossyFrame, "a choice past n must fall back, not be dropped")
	require.Len(t, r.choices, 1, "the surplus choice is not stored")
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes+len("keep"), r.bufferedBytes())
}

// TestSSEReassemble_DropsNegativeChoiceIndex verifies a choice with a negative
// index is ignored rather than creating a map entry, so a misbehaving upstream
// cannot grow the choice map with out-of-range indices.
func TestSSEReassemble_DropsNegativeChoiceIndex(t *testing.T) {
	r := newSSEReassembler(sseShapeText, 1)
	r.add(frame(t, `{"choices":[{"index":-1,"text":"drop"},{"index":0,"text":"keep"}]}`))

	require.Len(t, r.choices, 1, "the negative-index choice must not create an entry")
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes+len("keep"), r.bufferedBytes())
	choices := decodedReply(t, r)["choices"].([]any)
	require.Len(t, choices, 1)
	require.EqualValues(t, 0, choices[0].(map[string]any)["index"])
	require.Equal(t, "keep", choices[0].(map[string]any)["text"])
}

// TestSSEReassemble_ChoiceIndex verifies how a choice's index selects its
// accumulator. An absent or null index folds into choice 0, so a single-choice
// stream that omits it still reassembles. An index present but not a non-negative
// integer (a malformed frame) is dropped like a negative one, rather than
// truncated or guessed into another choice.
func TestSSEReassemble_ChoiceIndex(t *testing.T) {
	tests := []struct {
		name  string
		index string
		want  bool
	}{
		{"absent", ``, true},
		{"null", `"index":null,`, true},
		{"non-numeric", `"index":"oops",`, false},
		{"non-integral", `"index":1.5,`, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r := newSSEReassembler(sseShapeText, 2)
			r.add(frame(t, `{"choices":[{`+tc.index+`"text":"hi"}]}`))

			choices := decodedReply(t, r)["choices"].([]any)
			if !tc.want {
				require.Empty(t, choices, "an invalid index must not create a choice")
				require.Zero(t, r.bufferedBytes(), "a dropped choice is not charged to the ceiling")
				return
			}
			require.Len(t, choices, 1)
			require.EqualValues(t, 0, choices[0].(map[string]any)["index"])
			require.Equal(t, "hi", choices[0].(map[string]any)["text"])
		})
	}
}

// TestSSEReassemble_CapturesSystemFingerprint verifies the chat envelope carries
// system_fingerprint through from the first chunk that sets it to the reply.
func TestSSEReassemble_CapturesSystemFingerprint(t *testing.T) {
	r := newSSEReassembler(sseShapeChat, 0)
	r.add(frame(t, `{"id":"c","model":"m","system_fingerprint":"fp_123","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}`))
	r.add(frame(t, `{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`))

	require.Equal(t, "fp_123", decodedReply(t, r)["system_fingerprint"])
}

// The Responses stream is typed events; response.completed carries the terminal
// response object, which the reassembler emits verbatim. The deltas before it
// drive only the per-request ceiling, so the reply is exactly the object the pod
// would have returned non-streaming.
func TestSSEReassemble_Responses(t *testing.T) {
	completed := `{"id":"resp-1","object":"response","model":"llama-3","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Hello world"}]}],"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}`

	r := newSSEReassembler(sseShapeResponses, 0)
	r.add(frame(t, `{"type":"response.created","response":{"id":"resp-1","model":"llama-3","status":"in_progress"}}`))
	r.add(frame(t, `{"type":"response.output_text.delta","delta":"Hello"}`))
	r.add(frame(t, `{"type":"response.output_text.delta","delta":" world"}`))
	r.add(frame(t, `{"type":"response.completed","response":`+completed+`}`))

	// Only the generated text is charged to the ceiling, not the envelope.
	require.EqualValues(t, len("Hello world"), r.bufferedBytes())

	var want map[string]any
	require.NoError(t, json.Unmarshal([]byte(completed), &want))
	require.Equal(t, want, decodedReply(t, r))
}

// TestSSEReassemble_ResponsesDeltaAfterTerminal verifies a stray output_text.delta
// arriving after the terminal event is ignored: the captured object stands and the
// ceiling estimate does not grow, so a reply the pod already completed is not
// re-charged and cannot re-trip the ceiling.
func TestSSEReassemble_ResponsesDeltaAfterTerminal(t *testing.T) {
	completed := `{"id":"r","object":"response","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"hi"}]}]}`
	r := newSSEReassembler(sseShapeResponses, 0)
	r.add(frame(t, `{"type":"response.output_text.delta","delta":"hi"}`))
	r.add(frame(t, `{"type":"response.completed","response":`+completed+`}`))
	before := r.bufferedBytes()

	r.add(frame(t, `{"type":"response.output_text.delta","delta":"xxxxxxxxxx"}`))
	require.Equal(t, before, r.bufferedBytes(), "a post-terminal delta must not grow the ceiling estimate")

	var want map[string]any
	require.NoError(t, json.Unmarshal([]byte(completed), &want))
	require.Equal(t, want, decodedReply(t, r), "the completed object stands despite the late delta")
}

// A terminal event other than response.completed (response.incomplete on a
// truncated generation, response.failed on an error) carries its own status and,
// on failure, an error block. The reassembler emits that object verbatim rather
// than synthesizing a completed reply, so the client sees the real outcome.
func TestSSEReassemble_ResponsesTerminalStates(t *testing.T) {
	tests := []struct {
		name  string
		event string
		resp  string
	}{
		{
			name:  "incomplete",
			event: reqcommon.ResponsesEventIncomplete,
			resp:  `{"id":"resp-1","object":"response","model":"m","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"partial"}]}],"usage":{"input_tokens":5,"output_tokens":3,"total_tokens":8}}`,
		},
		{
			name:  "failed",
			event: reqcommon.ResponsesEventFailed,
			resp:  `{"id":"resp-1","object":"response","model":"m","status":"failed","error":{"code":"server_error","message":"boom"}}`,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r := newSSEReassembler(sseShapeResponses, 0)
			r.add(frame(t, `{"type":"response.created","response":{"id":"resp-1","model":"m","status":"in_progress"}}`))
			r.add(frame(t, `{"type":"response.output_text.delta","delta":"partial"}`))
			r.add(frame(t, `{"type":"`+tc.event+`","response":`+tc.resp+`}`))

			var want map[string]any
			require.NoError(t, json.Unmarshal([]byte(tc.resp), &want))
			require.Equal(t, want, decodedReply(t, r))
		})
	}
}

// Without a terminal event, a Responses stream has no status or usage carrier, so
// it is not a servable reply: terminated reports false and scanForcedResponse
// (tested separately) treats it as truncated and falls back, rather than
// synthesizing a complete-looking object.
func TestSSEReassemble_ResponsesNoTerminalEventNotTerminated(t *testing.T) {
	r := newSSEReassembler(sseShapeResponses, 0)
	r.add(frame(t, `{"type":"response.created","response":{"id":"resp-2","model":"m","status":"in_progress"}}`))
	r.add(frame(t, `{"type":"response.output_text.delta","delta":"hi"}`))

	require.False(t, r.terminated(), "a Responses stream with no terminal event is not a complete reply")
}

// The Anthropic Messages stream is typed events; the reply is assembled from the
// envelope (message_start), the text deltas (content_block_delta/text_delta), and
// the terminal message_delta (stop_reason + authoritative usage). The reassembled
// reply must match the pod's non-streaming message object.
func TestSSEReassemble_Messages(t *testing.T) {
	r := newSSEReassembler(sseShapeMessages, 0)
	r.add(frame(t, `{"type":"message_start","message":{"id":"msg_1","model":"claude","role":"assistant","usage":{"input_tokens":25}}}`))
	r.add(frame(t, `{"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello"}}`))
	r.add(frame(t, `{"type":"content_block_delta","delta":{"type":"text_delta","text":" world"}}`))
	r.add(frame(t, `{"type":"message_delta","delta":{"stop_reason":"stop_sequence","stop_sequence":"</done>"},"usage":{"input_tokens":25,"output_tokens":2}}`))
	r.add(frame(t, `{"type":"message_stop"}`))

	require.True(t, r.terminated())
	// The text plus the two retained usage fields, input_tokens charged once.
	require.EqualValues(t, len("Hello world")+len(`input_tokens`+`25`)+len(`output_tokens`+`2`), r.bufferedBytes())

	got := decodedReply(t, r)
	require.Equal(t, "msg_1", got["id"])
	require.Equal(t, "message", got["type"])
	require.Equal(t, "assistant", got["role"])
	require.Equal(t, "claude", got["model"])
	require.Equal(t, "stop_sequence", got["stop_reason"])
	require.Equal(t, "</done>", got["stop_sequence"])

	content := got["content"].([]any)
	require.Len(t, content, 1)
	block := content[0].(map[string]any)
	require.Equal(t, "text", block["type"])
	require.Equal(t, "Hello world", block["text"])

	// Usage is the message_delta block, which carries the final output_tokens.
	usage := got["usage"].(map[string]any)
	require.EqualValues(t, 25, usage["input_tokens"])
	require.EqualValues(t, 2, usage["output_tokens"])
}

// message_delta usage is cumulative and authoritative: its input_tokens supersede
// the message_start value and its output_tokens are added.
func TestSSEReassemble_MessagesUsageMerge(t *testing.T) {
	r := newSSEReassembler(sseShapeMessages, 0)
	r.add(frame(t, `{"type":"message_start","message":{"usage":{"input_tokens":2679,"output_tokens":3}}}`))
	r.add(frame(t, `{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}`))
	r.add(frame(t, `{"type":"message_delta","usage":{"input_tokens":10682,"cache_creation_input_tokens":64,"cache_read_input_tokens":128,"output_tokens":510,"server_tool_use":{"web_search_requests":1}}}`))

	usage := decodedReply(t, r)["usage"].(map[string]any)
	require.EqualValues(t, 10682, usage["input_tokens"], "message_delta input_tokens supersede message_start")
	require.EqualValues(t, 510, usage["output_tokens"])
	require.EqualValues(t, 64, usage["cache_creation_input_tokens"])
	require.EqualValues(t, 128, usage["cache_read_input_tokens"])
	require.Equal(t, map[string]any{"web_search_requests": float64(1)}, usage["server_tool_use"])
}

// A non-text content block marks the reply lossy so force-streaming falls back and
// the pass-through keeps the block. It is detected both when announced in
// content_block_start and when its delta arrives.
func TestSSEReassemble_MessagesNonTextLossy(t *testing.T) {
	for _, tc := range []struct {
		name  string
		frame string
	}{
		{"tool_use content_block_start", `{"type":"content_block_start","content_block":{"type":"tool_use","id":"t1","name":"get_weather"}}`},
		{"input_json_delta", `{"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{\"city\""}}`},
		{"thinking_delta", `{"type":"content_block_delta","delta":{"type":"thinking_delta","thinking":"let me think"}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newSSEReassembler(sseShapeMessages, 0)
			r.add(frame(t, `{"type":"message_start","message":{"id":"m","role":"assistant"}}`))
			require.False(t, r.lossyFrame)
			r.add(frame(t, tc.frame))
			require.True(t, r.lossyFrame, "a non-text block must flag the reply lossy")
		})
	}
}

// A text content_block_start and a text_delta do not make the reply lossy.
func TestSSEReassemble_MessagesTextNotLossy(t *testing.T) {
	r := newSSEReassembler(sseShapeMessages, 0)
	r.add(frame(t, `{"type":"content_block_start","content_block":{"type":"text","text":""}}`))
	r.add(frame(t, `{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}`))
	require.False(t, r.lossyFrame)
}

// Without a terminal event (message_delta/message_stop), a Messages stream is not a
// complete reply: terminated reports false and scanForcedResponse treats it as a
// truncation and falls back.
func TestSSEReassemble_MessagesNoTerminalNotTerminated(t *testing.T) {
	r := newSSEReassembler(sseShapeMessages, 0)
	r.add(frame(t, `{"type":"message_start","message":{"id":"m"}}`))
	r.add(frame(t, `{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}`))
	require.False(t, r.terminated())
}

// Frames mirror the real vLLM /inference/v1/generate stream: one token_id per
// frame under a generate-tokens-* request_id, finish_reason on the final content
// frame, then a trailing choices:[] usage frame (data: [DONE] follows upstream).
// The reassembled reply matches the endpoint's non-streaming reply: a request_id
// envelope with prompt_logprobs and kv_transfer_params null, per choice {index,
// logprobs, finish_reason, stop_reason, token_ids}, and the usage block.
func TestSSEReassemble_Generate(t *testing.T) {
	r := newSSEReassembler(sseShapeGenerate, 0)
	r.add(frame(t, `{"request_id":"generate-tokens-abc","choices":[{"index":0,"logprobs":null,"finish_reason":null,"token_ids":[576]}],"usage":null}`))
	r.add(frame(t, `{"request_id":"generate-tokens-abc","choices":[{"index":0,"logprobs":null,"finish_reason":null,"token_ids":[9396]}],"usage":null}`))
	r.add(frame(t, `{"request_id":"generate-tokens-abc","choices":[{"index":0,"logprobs":null,"finish_reason":"length","token_ids":[374]}],"usage":null}`))
	r.add(frame(t, `{"request_id":"generate-tokens-abc","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":16,"total_tokens":26}}`))

	got := decodedReply(t, r)
	// The generate reply carries a request_id envelope with prompt_logprobs and
	// kv_transfer_params null, not the OpenAI id/object/model fields.
	require.Equal(t, "generate-tokens-abc", got["request_id"])
	require.NotContains(t, got, "object")
	require.NotContains(t, got, "id")
	require.Contains(t, got, "prompt_logprobs")
	require.Nil(t, got["prompt_logprobs"])
	require.Contains(t, got, "kv_transfer_params")
	require.Nil(t, got["kv_transfer_params"])
	// vLLM's non-streaming generate reply carries usage, and its stream reports
	// it in a trailing include_usage frame, so the forced reply keeps it.
	require.Equal(t, map[string]any{"prompt_tokens": float64(10), "completion_tokens": float64(16), "total_tokens": float64(26)}, got["usage"])

	choices := got["choices"].([]any)
	require.Len(t, choices, 1)
	choice := choices[0].(map[string]any)
	require.EqualValues(t, 0, choice["index"])
	require.Equal(t, "length", choice["finish_reason"])
	require.Nil(t, choice["logprobs"])
	// A dense model's reply carries no routed_experts field.
	require.NotContains(t, choice, "routed_experts")
	require.Equal(t, []any{float64(576), float64(9396), float64(374)}, choice["token_ids"])
}

// A choice that carried no tokens still emits token_ids as an array, matching
// the documented generate reply shape rather than a null.
func TestSSEReassemble_GenerateEmptyTokens(t *testing.T) {
	r := newSSEReassembler(sseShapeGenerate, 0)
	r.add(frame(t, `{"request_id":"g","choices":[{"index":0,"finish_reason":"stop"}]}`))
	choice := decodedReply(t, r)["choices"].([]any)[0].(map[string]any)
	require.Equal(t, []any{}, choice["token_ids"])
}

func TestSSEReassemble_GenerateBufferedBytesCountsTokens(t *testing.T) {
	r := newSSEReassembler(sseShapeGenerate, 0)
	require.Zero(t, r.bufferedBytes())
	r.add(frame(t, `{"request_id":"g","choices":[{"index":0,"token_ids":[1,2,3]}]}`))
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes+3*forceStreamBytesPerToken, r.bufferedBytes())
}

// TestEncodeReply pins the bytes of each shape's reply: encoding/json's sorted
// key order and string escaping, with finish_reason and stop_reason after the
// choice content. Each reply is encoded once after its last frame, as buffered
// delivery does, and drained after every frame, as incremental delivery does;
// both must produce the same bytes.
func TestEncodeReply(t *testing.T) {
	for _, tc := range []struct {
		name       string
		shape      sseShape
		maxChoices int
		frames     []string
		want       string
	}{
		{
			name:       "chat",
			shape:      sseShapeChat,
			maxChoices: 1,
			frames: []string{
				`{"id":"cmpl-1","object":"chat.completion.chunk","created":100,"model":"m","system_fingerprint":"fp","choices":[{"index":0,"delta":{"role":"assistant","content":"<b>\"Hi\""},"finish_reason":null}]}`,
				`{"choices":[{"index":0,"delta":{"content":" & bye\n"},"finish_reason":"stop"}]}`,
				`{"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}`,
			},
			want: `{"choices":[{"index":0,"logprobs":null,"message":{"content":"\u003cb\u003e\"Hi\" \u0026 bye\n","role":"assistant"},"finish_reason":"stop","stop_reason":null}],"created":100,"id":"cmpl-1","model":"m","object":"chat.completion","system_fingerprint":"fp","usage":{"completion_tokens":2,"prompt_tokens":5,"total_tokens":7}}`,
		},
		{
			name:       "chat_reasoning",
			shape:      sseShapeChat,
			maxChoices: 1,
			frames: []string{
				`{"choices":[{"index":0,"delta":{"role":"assistant","content":"","reasoning":null}}]}`,
				`{"choices":[{"index":0,"delta":{"reasoning":"a < "}}]}`,
				`{"choices":[{"index":0,"delta":{"content":"yes"}}]}`,
				`{"choices":[{"index":0,"delta":{"reasoning":"b","content":"!"},"finish_reason":"stop"}]}`,
			},
			want: `{"choices":[{"index":0,"logprobs":null,"message":{"reasoning":"a \u003c b","content":"yes!","role":"assistant"},"finish_reason":"stop","stop_reason":null}],"object":"chat.completion"}`,
		},
		{
			name:       "chat_reasoning_only",
			shape:      sseShapeChat,
			maxChoices: 1,
			frames: []string{
				`{"choices":[{"delta":{"role":"assistant","content":"","reasoning":""}}]}`,
				`{"choices":[{"delta":{"reasoning":"think"},"finish_reason":"length"}]}`,
			},
			want: `{"choices":[{"index":0,"logprobs":null,"message":{"reasoning":"think","content":null,"role":"assistant"},"finish_reason":"length","stop_reason":null}],"object":"chat.completion"}`,
		},
		{
			name:       "chat_late_reasoning_content",
			shape:      sseShapeChat,
			maxChoices: 1,
			frames: []string{
				`{"choices":[{"delta":{"content":"yes","reasoning":null}}]}`,
				`{"choices":[{"delta":{"reasoning_content":"a "}}]}`,
				`{"choices":[{"delta":{"reasoning_content":"b"},"finish_reason":"stop"}]}`,
			},
			want: `{"choices":[{"index":0,"logprobs":null,"message":{"content":"yes","reasoning_content":"a b","role":"assistant"},"finish_reason":"stop","stop_reason":null}],"object":"chat.completion"}`,
		},
		{
			name:       "chat_multiple_choices",
			shape:      sseShapeChat,
			maxChoices: 2,
			frames: []string{
				`{"id":"c","model":"m","choices":[{"index":1,"delta":{"role":"assistant","content":"B"}},{"index":0,"delta":{"role":"assistant","content":"A"}}]}`,
				`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"},{"index":1,"delta":{},"finish_reason":"length"}]}`,
				`{"id":"c","model":"m","choices":[],"usage":{"prompt_tokens":1},"metrics":{"ttft_s":0.5}}`,
			},
			want: `{"choices":[{"index":0,"logprobs":null,"message":{"content":"A","role":"assistant"},"finish_reason":"stop","stop_reason":null},{"index":1,"logprobs":null,"message":{"content":"B","role":"assistant"},"finish_reason":"length","stop_reason":null}],"id":"c","metrics":{"ttft_s":0.5},"model":"m","object":"chat.completion","usage":{"prompt_tokens":1}}`,
		},
		{
			name:       "chat_choices_out_of_order",
			shape:      sseShapeChat,
			maxChoices: 2,
			frames: []string{
				`{"choices":[{"index":1,"delta":{"content":"B"}}]}`,
				`{"choices":[{"index":0,"delta":{"content":"A"}}]}`,
				`{"choices":[{"index":1,"delta":{"content":"b"},"finish_reason":"stop"}]}`,
				`{"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":"stop"}]}`,
			},
			want: `{"choices":[{"index":0,"logprobs":null,"message":{"content":"Aa","role":"assistant"},"finish_reason":"stop","stop_reason":null},{"index":1,"logprobs":null,"message":{"content":"Bb","role":"assistant"},"finish_reason":"stop","stop_reason":null}],"object":"chat.completion"}`,
		},
		{
			name:       "chat_choice_finishes_before_next",
			shape:      sseShapeChat,
			maxChoices: 2,
			frames: []string{
				`{"choices":[{"index":0,"delta":{"content":"A"},"finish_reason":"stop"}]}`,
				`{"choices":[{"index":1,"delta":{"content":"B"}}]}`,
				`{"choices":[{"index":1,"delta":{"content":"b"},"finish_reason":"length"}]}`,
			},
			want: `{"choices":[{"index":0,"logprobs":null,"message":{"content":"A","role":"assistant"},"finish_reason":"stop","stop_reason":null},{"index":1,"logprobs":null,"message":{"content":"Bb","role":"assistant"},"finish_reason":"length","stop_reason":null}],"object":"chat.completion"}`,
		},
		{
			name:       "chat_late_frame_for_first_choice",
			shape:      sseShapeChat,
			maxChoices: 2,
			frames: []string{
				`{"choices":[{"index":0,"delta":{"content":"A"}},{"index":1,"delta":{"content":"B"}}]}`,
				`{"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":"stop"}]}`,
				`{"choices":[{"index":0,"delta":{}}]}`,
				`{"choices":[{"index":1,"delta":{"content":"b"},"finish_reason":"stop"}]}`,
			},
			want: `{"choices":[{"index":0,"logprobs":null,"message":{"content":"Aa","role":"assistant"},"finish_reason":"stop","stop_reason":null},{"index":1,"logprobs":null,"message":{"content":"Bb","role":"assistant"},"finish_reason":"stop","stop_reason":null}],"object":"chat.completion"}`,
		},
		{
			name:       "chat_unfinished",
			shape:      sseShapeChat,
			maxChoices: 1,
			frames:     []string{`{"choices":[{"index":0,"delta":{}}]}`},
			want:       `{"choices":[{"index":0,"logprobs":null,"message":{"content":"","role":"assistant"},"finish_reason":null,"stop_reason":null}],"object":"chat.completion"}`,
		},
		{
			name:       "text",
			shape:      sseShapeText,
			maxChoices: 1,
			frames: []string{
				`{"id":"cmpl-2","object":"text_completion","created":200,"model":"m","choices":[{"index":0,"text":"He","finish_reason":null}]}`,
				`{"choices":[{"index":0,"text":"llo","finish_reason":"stop","stop_reason":"END"}]}`,
			},
			want: `{"choices":[{"index":0,"logprobs":null,"text":"Hello","finish_reason":"stop","stop_reason":"END"}],"created":200,"id":"cmpl-2","model":"m","object":"text_completion"}`,
		},
		{
			name:       "generate",
			shape:      sseShapeGenerate,
			maxChoices: 1,
			frames: []string{
				`{"request_id":"gen-1","choices":[{"index":0,"token_ids":[576,9396]}]}`,
				`{"request_id":"gen-1","choices":[{"index":0,"token_ids":[374],"finish_reason":"length"}]}`,
				`{"request_id":"gen-1","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}`,
			},
			want: `{"choices":[{"index":0,"logprobs":null,"token_ids":[576,9396,374],"finish_reason":"length","stop_reason":null}],"kv_transfer_params":null,"prompt_logprobs":null,"request_id":"gen-1","usage":{"completion_tokens":3,"prompt_tokens":10,"total_tokens":13}}`,
		},
		{
			name:       "generate_no_tokens",
			shape:      sseShapeGenerate,
			maxChoices: 1,
			frames:     []string{`{"choices":[{"index":0,"finish_reason":"stop"}]}`},
			want:       `{"choices":[{"index":0,"logprobs":null,"token_ids":[],"finish_reason":"stop","stop_reason":null}],"kv_transfer_params":null,"prompt_logprobs":null}`,
		},
		{
			name:  "messages with a string stop sequence",
			shape: sseShapeMessages,
			frames: []string{
				`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude","usage":{"input_tokens":25,"output_tokens":1}}}`,
				`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
				`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}`,
				`{"type":"message_delta","delta":{"stop_reason":"stop","stop_sequence":"done\n"},"usage":{"output_tokens":2}}`,
				`{"type":"message_stop"}`,
			},
			want: `{"content":[{"text":"Hi","type":"text"}],"id":"msg_1","model":"claude","role":"assistant","stop_reason":"stop","stop_sequence":"done\n","type":"message","usage":{"input_tokens":25,"output_tokens":2}}`,
		},
		{
			name:  "messages",
			shape: sseShapeMessages,
			frames: []string{
				`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude","usage":{"input_tokens":25,"output_tokens":1}}}`,
				`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
				`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}`,
				`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" <world>"}}`,
				`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}`,
				`{"type":"message_stop"}`,
			},
			want: `{"content":[{"text":"Hello \u003cworld\u003e","type":"text"}],"id":"msg_1","model":"claude","role":"assistant","stop_reason":"end_turn","type":"message","usage":{"input_tokens":25,"output_tokens":2}}`,
		},
		{
			name:       "chat usage only",
			shape:      sseShapeChat,
			maxChoices: 0,
			frames:     []string{`{"choices":[],"usage":{"prompt_tokens":5,"total_tokens":6}}`},
			want:       `{"choices":[],"object":"chat.completion","usage":{"prompt_tokens":5,"total_tokens":6}}`,
		},
		{
			name:  "responses",
			shape: sseShapeResponses,
			frames: []string{
				`{"type":"response.output_text.delta","delta":"Hi"}`,
				`{"type":"response.completed","response":{"id":"resp_1","object":"response","status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"Hi"}]}],"usage":{"input_tokens":3,"output_tokens":1}}}`,
			},
			want: `{"id":"resp_1","object":"response","output":[{"content":[{"text":"Hi","type":"output_text"}],"type":"message"}],"status":"completed","usage":{"input_tokens":3,"output_tokens":1}}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			whole := newSSEReassembler(tc.shape, tc.maxChoices)
			stream := newReplyStream(newSSEReassembler(tc.shape, tc.maxChoices))
			var drained []byte
			for _, f := range tc.frames {
				whole.add(frame(t, f))
				stream.r.add(frame(t, f))
				stream.drain(false)
				drained = append(drained, stream.take()...)
			}
			stream.drain(true)
			drained = append(drained, stream.take()...)

			require.False(t, whole.lossyFrame)
			require.False(t, stream.r.lossyFrame)
			got, err := whole.encodeReply()
			require.NoError(t, err)
			require.NoError(t, stream.e.err)
			require.Equal(t, tc.want, string(got))
			require.Equal(t, tc.want, string(drained), "draining after every frame encodes the same reply")
		})
	}
}

// TestReplyStream_DrainReleasesContent verifies that draining moves folded
// content out of the reassembler, so the per-request ceiling bounds only what
// is still held.
func TestReplyStream_DrainReleasesContent(t *testing.T) {
	stream := newReplyStream(newSSEReassembler(sseShapeChat, 1))
	stream.r.add(frame(t, `{"choices":[{"index":0,"delta":{"content":"Hello"}}]}`))
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes+len("Hello"), stream.r.bufferedBytes())

	stream.drain(false)
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes, stream.r.bufferedBytes())
}

func TestReplyStream_DrainReleasesReasoning(t *testing.T) {
	stream := newReplyStream(newSSEReassembler(sseShapeChat, 1))
	stream.r.add(frame(t, `{"choices":[{"delta":{"role":"assistant","content":""}}]}`))
	stream.drain(false)
	require.Empty(t, stream.take())

	stream.r.add(frame(t, `{"choices":[{"delta":{"reasoning_content":"think"}}]}`))
	stream.drain(false)
	require.Contains(t, string(stream.take()), `"reasoning_content":"think`)
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes, stream.r.bufferedBytes())
	require.EqualValues(t, forceStreamPerChoiceOverheadBytes+len("think"), stream.r.relayedBytes())
}
