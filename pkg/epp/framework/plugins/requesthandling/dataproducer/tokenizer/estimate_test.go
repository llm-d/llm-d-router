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

package tokenizer

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/png"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/cespare/xxhash/v2"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// hashTokens hashes a token block the way the scorer's HashBlock does: uint32s
// reinterpreted as little-endian bytes.
func hashTokens(t []uint32) uint64 {
	if len(t) == 0 {
		return 0
	}
	return xxhash.Sum64(unsafe.Slice((*byte)(unsafe.Pointer(&t[0])), len(t)*4)) //#nosec G103 -- mirrors HashBlock's production reinterpretation, length guarded above
}

// referencePack packs raw into little-endian tokens one 4-byte group at a time,
// the encoding the estimate backend's cache keys depend on. It shares no code
// with the streaming packer, so the tests can compare the two against it.
func referencePack(raw []byte) []uint32 {
	if len(raw) == 0 {
		return nil
	}
	out := make([]uint32, (len(raw)+fwkrequest.BytesPerToken-1)/fwkrequest.BytesPerToken)
	for i := range out {
		var group [fwkrequest.BytesPerToken]byte
		copy(group[:], raw[i*fwkrequest.BytesPerToken:])
		out[i] = binary.LittleEndian.Uint32(group[:])
	}
	return out
}

func TestPackBytes(t *testing.T) {
	assert.Nil(t, PackBytes(nil))
	assert.Equal(t, []uint32{0x64636261}, PackBytes([]byte("abcd")))
	assert.Equal(t, []uint32{0x64636261, 0x65}, PackBytes([]byte("abcde")), "tail is zero-padded")
	for _, raw := range [][]byte{{}, []byte("a"), []byte("abcd"), []byte("abcde"), []byte("日本語")} {
		assert.Equal(t, referencePack(raw), PackBytes(raw), "PackBytes(%q)", raw)
	}
}

// TestPackString_MatchesReferencePack asserts the string path produces exactly
// the tokens the byte path produces, including the zero-padded tail, so a
// prompt packed either way gets the same cache keys.
func TestPackString_MatchesReferencePack(t *testing.T) {
	assert.Nil(t, PackString(""))
	for _, s := range []string{
		"a", "ab", "abc", "abcd", "abcde", "abcdef", "abcdefg", "abcdefgh",
		"the quick brown fox jumps over!!",
		"", "\x00", "\x00\x00\x00\x00", "héllo wörld", "日本語のテキスト",
		strings.Repeat("x", 1000), strings.Repeat("x", 1001),
	} {
		assert.Equal(t, referencePack([]byte(s)), PackString(s), "PackString(%q)", s)
	}
}

// TestPackString_KeyPreserving asserts the string path keeps the scorer's cache
// keys, the property TestPackBytes_KeyPreserving pins for the byte path.
func TestPackString_KeyPreserving(t *testing.T) {
	s := "the quick brown fox jumps over!!" // len 32, 4-byte aligned
	require.Zero(t, len(s)%fwkrequest.BytesPerToken, "fixture must be %d-byte aligned, got len %d", fwkrequest.BytesPerToken, len(s))
	tokens := PackString(s)
	require.Len(t, tokens, len(s)/fwkrequest.BytesPerToken)
	assert.Equal(t, xxhash.Sum64String(s), hashTokens(tokens), "packed-token hash != string hash; estimate path is not key-preserving")
}

// FuzzPackString asserts every input packs to the same tokens the reference
// encoder produces and never panics on a length the tail path has not seen.
func FuzzPackString(f *testing.F) {
	for _, s := range []string{"", "a", "abcd", "abcde", "日本語"} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) {
		require.Equal(t, referencePack([]byte(s)), PackString(s), "PackString(%q)", s)
	})
}

// TestTokenPacker_SplitWrites asserts that writing a stream in pieces packs to
// the tokens of the same bytes written at once. A token that spans two writes
// is the case the packer's tail buffer exists for: role, text, and placeholder
// tokens all meet at boundaries the stream does not control.
func TestTokenPacker_SplitWrites(t *testing.T) {
	const whole = "the quick brown fox jumps over the lazy dog"
	want := referencePack([]byte(whole))
	for split := 0; split <= len(whole); split++ {
		var p tokenPacker
		p.WriteString(whole[:split])
		p.WriteString(whole[split:])
		assert.Equal(t, want, p.Finish(), "string split at %d", split)

		p = tokenPacker{}
		p.WriteBytes([]byte(whole[:split]))
		p.WriteBytes([]byte(whole[split:]))
		assert.Equal(t, want, p.Finish(), "byte split at %d", split)

		p = tokenPacker{}
		p.WriteString(whole[:split])
		p.WriteBytes([]byte(whole[split:]))
		assert.Equal(t, want, p.Finish(), "mixed split at %d", split)
	}
}

// TestTokenPacker_AlignPadsTail asserts Align finishes a short tail as one
// zero-padded token and reports the offset the next token lands on, the
// contract the multimodal placeholder offsets rely on.
func TestTokenPacker_AlignPadsTail(t *testing.T) {
	var p tokenPacker
	p.WriteString("abcdab")
	assert.Equal(t, 2, p.Align(), "offset is the token count the padding leaves, where the next token lands")
	assert.Equal(t, []uint32{0x64636261, 0x6261}, p.Finish(), "the short tail is one zero-padded token")

	p = tokenPacker{}
	p.AppendToken(0x7f, 2)
	assert.Equal(t, 2, p.Align(), "a token boundary needs no padding")
	p.WriteString("abcd")
	assert.Equal(t, []uint32{0x7f, 0x7f, 0x64636261}, p.Finish())
}

// packedSink keeps the packer results alive so the compiler cannot elide the
// allocation an allocation test counts.
var packedSink []uint32

// sizeBaseline counts what reserving bytes for a stream costs, which is the
// floor a walk that writes them along it can pay. Tests compare against it
// rather than against 1: under -race every allocation is counted twice, so a
// fixed count would be wrong there while an extra grow is still an extra count.
func sizeBaseline(bytes int) float64 {
	return testing.AllocsPerRun(3, func() {
		var p tokenPacker
		p.Grow(bytes)
		packedSink = p.Finish()
	})
}

// TestTokenPacker_ReservesTail writes into a packer that was not sized first:
// the token a partial tail needs is reserved by the write that creates the tail,
// so Finish pads in place instead of copying the tokens already written. A grow
// that reserves only the whole tokens is short by one for these lengths, which a
// size class does not round up to a spare token.
func TestTokenPacker_ReservesTail(t *testing.T) {
	for _, n := range []int{1025, 1026, 1027, 1153, 1<<20 + 1, 1<<20 + 2, 1<<20 + 3} {
		s := strings.Repeat("x", n)
		raw := []byte(s)
		want := (n + fwkrequest.BytesPerToken - 1) / fwkrequest.BytesPerToken
		baseline := sizeBaseline(n)

		allocs := testing.AllocsPerRun(3, func() {
			var p tokenPacker
			p.WriteString(s)
			packedSink = p.Finish()
		})
		assert.Equal(t, baseline, allocs, "WriteString of %d bytes packs in one allocation", n)
		require.Len(t, packedSink, want, "WriteString of %d bytes", n)

		allocs = testing.AllocsPerRun(3, func() {
			var p tokenPacker
			p.WriteBytes(raw)
			packedSink = p.Finish()
		})
		assert.Equal(t, baseline, allocs, "WriteBytes of %d bytes packs in one allocation", n)
		require.Len(t, packedSink, want, "WriteBytes of %d bytes", n)

		// A write that has to flush the tail of an earlier write reserves the
		// token the flush lands on as well.
		for _, head := range []int{1, 2, 3} {
			allocs = testing.AllocsPerRun(3, func() {
				var p tokenPacker
				p.WriteString(s[:head])
				p.WriteString(s[head:])
				packedSink = p.Finish()
			})
			assert.Equal(t, baseline, allocs, "WriteString of %d bytes after %d", n, head)
			require.Equal(t, referencePack(raw), packedSink, "split at %d of %d bytes", head, n)
		}
	}
}

// TestPackString_UnalignedTailIsOneAllocation covers the tail the whole-token
// loop leaves behind: a prompt whose length is not a multiple of BytesPerToken
// still needs its padded token, and a grow that reserves only the whole tokens
// makes Finish copy the entire result. The prompt sizes are the ones a size
// class does not round up to a spare token, so an undersized grow shows as a
// second allocation rather than hiding in slack.
func TestPackString_UnalignedTailIsOneAllocation(t *testing.T) {
	for _, n := range []int{1025, 1026, 1027, 1153, 1<<20 + 1, 1<<20 + 2, 1<<20 + 3} {
		s := strings.Repeat("x", n)
		raw := []byte(s)
		want := (n + fwkrequest.BytesPerToken - 1) / fwkrequest.BytesPerToken
		baseline := sizeBaseline(n)

		// The closure holds the packer alone: an assertion inside it would count
		// the allocations the assertion makes.
		allocs := testing.AllocsPerRun(3, func() { packedSink = PackString(s) })
		assert.Equal(t, baseline, allocs, "PackString of %d bytes packs in one allocation", n)
		require.Len(t, packedSink, want, "PackString of %d bytes", n)

		allocs = testing.AllocsPerRun(3, func() { packedSink = PackBytes(raw) })
		assert.Equal(t, baseline, allocs, "PackBytes of %d bytes packs in one allocation", n)
		require.Len(t, packedSink, want, "PackBytes of %d bytes", n)
	}
}

// TestChatCompletions_OneAllocation asserts a conversation's tokens are one
// allocation, the property a length pre-pass buys: grown per write instead, the
// slice reallocates and copies the tokens already written, so a text-only chat
// allocates its tokens twice over.
func TestChatCompletions_OneAllocation(t *testing.T) {
	const messages = 40
	b := estimateBackend{}
	text := strings.Repeat("the quick brown fox ", 64<<10/20/messages)
	chat := (&fwkrequest.ChatCompletionsRequest{}).WithMessages(make([]fwkrequest.Message, messages))
	for i := range chat.Messages() {
		chat.Messages()[i] = fwkrequest.Message{
			Role:    "user",
			Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{{Type: reqcommon.PartTypeText, Text: text}}},
		}
	}
	allocs := testing.AllocsPerRun(3, func() {
		var p tokenPacker
		_ = b.chatCompletions(&p, chat, mmMetadata{})
		packedSink = p.Finish()
	})
	packed := len(packedSink) // sizeBaseline runs the packer again below
	assert.Equal(t, sizeBaseline(chatTextBytes(chat.Messages())), allocs,
		"a text-only chat packs in one allocation")
	require.Positive(t, packed)

	anthropicMessages := make([]fwkrequest.AnthropicMessage, messages)
	for i := range anthropicMessages {
		anthropicMessages[i] = fwkrequest.AnthropicMessage{
			Role:    "user",
			Content: fwkrequest.AnthropicContent{Structured: []fwkrequest.AnthropicContentBlock{{Type: reqcommon.PartTypeText, Text: text}}},
		}
	}
	msgs := (&fwkrequest.MessagesRequest{}).WithMessages(anthropicMessages)
	allocs = testing.AllocsPerRun(3, func() {
		var p tokenPacker
		_ = b.messages(&p, msgs)
		packedSink = p.Finish()
	})
	packed = len(packedSink)
	assert.Equal(t, sizeBaseline(messagesTextBytes(msgs.Messages())), allocs,
		"a text-only messages request packs in one allocation")
	require.Positive(t, packed)

	toolCalls := []json.RawMessage{
		json.RawMessage(`{"id":"call_1","type":"function","function":{"name":"tool_0","arguments":"plain-args-0"}}`),
		json.RawMessage(`{"id":"call_2","type":"function","function":{"name":"tool_1","arguments":"plain-args-1"}}`),
	}
	chatWithCalls := (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{
		{Role: "user", Content: fwkrequest.Content{Raw: text}},
		{Role: "assistant", Content: fwkrequest.Content{Raw: text}, ToolCalls: toolCalls},
	})
	allocs = testing.AllocsPerRun(3, func() {
		var p tokenPacker
		_ = b.chatCompletions(&p, chatWithCalls, mmMetadata{})
		packedSink = p.Finish()
	})
	gotCalls := packedSink
	assert.Equal(t, sizeBaseline(chatTextBytes(chatWithCalls.Messages())), allocs,
		"a chat with plain raw tool calls packs in one allocation")
	wantCalls := referencePack([]byte("user" + text + "assistant" + text + "tool_0plain-args-0tool_1plain-args-1"))
	assert.Equal(t, wantCalls, gotCalls)
}

// TestTextBytes_CoversTextFields asserts the size pass sums the text the two
// walks write as plain strings or raw JSON. Multimodal assets are excluded on
// purpose: they grow the packer when written, and counting them here would
// repeat the media decode the walk already pays for once.
func TestTextBytes_CoversTextFields(t *testing.T) {
	const text = "the quick brown fox jumps over the lazy dog"
	const args = `{"city":"Paris"}`
	call1 := json.RawMessage(`{"function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}`)
	call2 := json.RawMessage(`{"function":{"name":"get_time","arguments":{"zone":"UTC"}}}`)
	msgs := []fwkrequest.Message{
		{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
			{Type: reqcommon.PartTypeText, Text: text},
			{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: pngBase64DataURL}},
		}}},
		{Role: "assistant", Content: fwkrequest.Content{Raw: text}, ToolCalls: []json.RawMessage{call1, call2}},
	}
	// role + text part of msg 1; role + raw content + raw tool-call byte lengths
	// of msg 2. The image block is skipped.
	wantChat := len("user") + len(text) + len("assistant") + len(text) + len(call1) + len(call2)
	assert.Equal(t, wantChat, chatTextBytes(msgs))

	anthropic := []fwkrequest.AnthropicMessage{
		{Role: "user", Content: fwkrequest.AnthropicContent{Structured: []fwkrequest.AnthropicContentBlock{
			{Type: reqcommon.PartTypeText, Text: text},
			{Type: blockTypeThinking, Thinking: text},
			{Type: blockTypeToolUse, ID: "toolu_1", Name: "get_weather", Input: json.RawMessage(args)},
		}}},
		{Role: "assistant", Content: fwkrequest.AnthropicContent{Raw: text}},
	}
	// role + text + thinking + tool_use ID/Name/Input of msg 1; role + raw of msg 2.
	wantMessages := len("user") + len(text) + len(text) + len("toolu_1") + len("get_weather") + len(args) + len("assistant") + len(text)
	assert.Equal(t, wantMessages, messagesTextBytes(anthropic))
}

// TestChatCompletions_UnalignedToolsBeforeImage pins the offset an image lands
// on when marshaled tools leave a partial token ahead of it. The old dry-mode
// size pass started counting at zero instead of len(tools), so Align shifted
// by one token and the reservation came up short. The offset now comes from
// the real stream, which referencePack computes independently.
func TestChatCompletions_UnalignedToolsBeforeImage(t *testing.T) {
	tools := []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}`)}
	rawTools, err := json.Marshal(tools)
	require.NoError(t, err)
	require.NotZero(t, len(rawTools)%fwkrequest.BytesPerToken, "tools must leave a partial token")

	const text = "the quick brown fox jumps over the lazy dog"
	body := &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
		Tools: tools,
	}).WithMessages([]fwkrequest.Message{{
		Role: "user",
		Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
			{Type: reqcommon.PartTypeText, Text: text},
			{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: pngBase64DataURL}},
		}},
	}})}
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	features := tp.Prompts[0].MultiModalFeatures
	require.Len(t, features, 1)

	// The image is aligned after tools + role + text; referencePack encodes
	// those bytes whole, so its length is the offset the feature must report.
	prefix := append(append([]byte{}, rawTools...), "user"...)
	prefix = append(prefix, text...)
	assert.Equal(t, len(referencePack(prefix)), features[0].Offset,
		"unaligned tools must not shift the image offset")
}

// TestEstimateBackend_Conversations asserts a conversations request is packed
// from the JSON encoding of its items, the one body whose prompt is a structure
// rather than a string.
func TestEstimateBackend_Conversations(t *testing.T) {
	items := []fwkrequest.ConversationItem{{Type: "message"}}
	body := &fwkrequest.InferenceRequestBody{Conversations: &fwkrequest.ConversationsRequest{Items: items}}
	raw, err := json.Marshal(items)
	require.NoError(t, err)
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack(raw), tp.Prompts[0].TokenIDs)
}

// producedTokenIDs returns the token IDs that an estimating token-producer
// attaches to a request with one prompt.
func producedTokenIDs(t *testing.T, body *fwkrequest.InferenceRequestBody) []uint32 {
	t.Helper()
	p, err := PluginFactory("estimate", plugin.StrictDecoder(json.RawMessage(`{"estimate":{}}`)), plugin.NewEppHandle(t.Context(), nil))
	require.NoError(t, err)
	req := &fwksched.InferenceRequest{Body: body}
	require.NoError(t, p.(fwkrh.DataProducer).Produce(t.Context(), req, nil))
	require.Len(t, body.TokenizedRequest.Prompts, 1)
	return body.TokenizedRequest.Prompts[0].TokenIDs
}

// TestEstimateBackend_ConversationsRawItems asserts that the raw items of the
// payload pack like the decoded ones.
func TestEstimateBackend_ConversationsRawItems(t *testing.T) {
	raw := json.RawMessage(`[ {"id": "msg_1", "content": [{"text": "hi", "type": "input_text"}], "role": "user", "type": "message"}, {"type": "reasoning"} ]`)
	var items []fwkrequest.ConversationItem
	require.NoError(t, json.Unmarshal(raw, &items))
	for name, body := range map[string]*fwkrequest.InferenceRequestBody{
		"raw":     {Conversations: &fwkrequest.ConversationsRequest{}, Payload: fwkrequest.PayloadMap{"items": raw}},
		"decoded": {Conversations: &fwkrequest.ConversationsRequest{Items: items}, Payload: fwkrequest.PayloadMap{"items": []any{}}},
	} {
		t.Run(name, func(t *testing.T) {
			got := producedTokenIDs(t, body)
			require.Equal(t, referencePack([]byte(`[{"type":"message","role":"user","content":[{"text":"hi","type":"input_text"}]},{"type":"reasoning"}]`)), got)
		})
	}
}

// FuzzTokenPacker asserts that any input, split at any point, packs to the
// tokens the byte path produces for it whole.
func FuzzTokenPacker(f *testing.F) {
	f.Add("", uint(0))
	f.Add("abcd", uint(2))
	f.Add("abcde", uint(5))
	f.Add("日本語のテキスト", uint(7))
	f.Fuzz(func(t *testing.T, s string, split uint) {
		at := 0
		if len(s) > 0 {
			at = int(split) % (len(s) + 1)
		}
		var p tokenPacker
		p.WriteString(s[:at])
		p.WriteString(s[at:])
		require.Equal(t, referencePack([]byte(s)), p.Finish(), "split at %d of %q", at, s)
	})
}

// FuzzWriteCompactJSON verifies that writeCompactJSON matches json.Compact on
// valid JSON inputs and never mutates a packer when returning false.
func FuzzWriteCompactJSON(f *testing.F) {
	f.Add([]byte(`{"type": "function", "name": "get_weather"}`))
	f.Add([]byte(" [ 1 , \"a \\\" b \\\\ \" , null , true ] \r\n"))
	f.Add([]byte(`{"expr":"x < y & z > w"}`))
	f.Add([]byte("{\"sep\":\"\u2028\u2029\"}"))
	f.Add([]byte(`{"unterminated":"abc`))
	f.Add([]byte(`"\"`))
	f.Add([]byte("   \t\r\n"))
	f.Add([]byte{})
	f.Fuzz(func(t *testing.T, raw []byte) {
		var p tokenPacker
		p.WriteString("prefix")
		wantOutLen, wantN, wantTail := len(p.out), p.n, p.tail

		ok := p.writeCompactJSON(raw)
		if !ok {
			require.False(t, json.Valid(raw), "valid JSON rejected: %q", raw)
			require.Equal(t, wantOutLen, len(p.out))
			require.Equal(t, wantN, p.n)
			require.Equal(t, wantTail, p.tail)
			require.Equal(t, referencePack([]byte("prefix")), p.Finish())
			return
		}
		if json.Valid(raw) {
			var compacted bytes.Buffer
			require.NoError(t, json.Compact(&compacted, raw))
			want := append([]byte("prefix"), compacted.Bytes()...)
			require.Equal(t, referencePack(want), p.Finish())
		}
	})
}

func benchRawTools(b *testing.B, count int, pretty bool) ([]json.RawMessage, json.RawMessage, int) {
	b.Helper()
	desc := strings.Repeat("fetch matching records from the index. ", 5)
	queryDesc := strings.Repeat("search filter expression. ", 3)
	chatTools := make([]json.RawMessage, count)
	var respBuf bytes.Buffer
	respBuf.WriteByte('[')
	total := count + 1
	for i := range count {
		tool := map[string]any{
			"type": "function",
			"function": map[string]any{
				"name":        "tool_" + strconv.Itoa(i),
				"description": desc,
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"query":   map[string]any{"type": "string", "description": queryDesc},
						"limit":   map[string]any{"type": "integer", "minimum": 1, "maximum": 100},
						"filters": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					},
					"required": []any{"query"},
				},
			},
		}
		var (
			raw []byte
			err error
		)
		if pretty {
			raw, err = json.MarshalIndent(tool, "", "  ")
		} else {
			raw, err = json.Marshal(tool)
		}
		require.NoError(b, err)
		chatTools[i] = raw
		total += len(raw)
		if i > 0 {
			respBuf.WriteByte(',')
			if pretty {
				respBuf.WriteByte('\n')
			}
		}
		respBuf.Write(raw)
	}
	respBuf.WriteByte(']')
	return chatTools, respBuf.Bytes(), total
}

// BenchmarkEstimatePromptWithTools measures estimateBackend.produce on a 128 KiB
// prompt with 20 raw tool definitions for both Chat Completions and Responses.
func BenchmarkEstimatePromptWithTools(b *testing.B) {
	const promptSize = 128 << 10
	const toolCount = 20
	text := strings.Repeat("the quick brown fox ", promptSize/20)
	compactChat, compactResp, compactBytes := benchRawTools(b, toolCount, false)
	prettyChat, prettyResp, prettyBytes := benchRawTools(b, toolCount, true)

	for _, tc := range []struct {
		name  string
		body  *fwkrequest.InferenceRequestBody
		bytes int
	}{
		{
			name: "chat_compact",
			body: &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
				Tools: compactChat,
			}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: text}}})},
			bytes: len(text) + compactBytes,
		},
		{
			name: "chat_pretty",
			body: &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
				Tools: prettyChat,
			}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: text}}})},
			bytes: len(text) + prettyBytes,
		},
		{
			name: "responses_compact",
			body: &fwkrequest.InferenceRequestBody{Responses: (&fwkrequest.ResponsesRequest{
				Tools: compactResp,
			}).WithInput(text)},
			bytes: len(text) + len(compactResp),
		},
		{
			name: "responses_pretty",
			body: &fwkrequest.InferenceRequestBody{Responses: (&fwkrequest.ResponsesRequest{
				Tools: prettyResp,
			}).WithInput(text)},
			bytes: len(text) + len(prettyResp),
		},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.SetBytes(int64(tc.bytes))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := (estimateBackend{}).produce(context.Background(), tc.body); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkEstimateMessagesTools measures estimateBackend.produce on a new
// /v1/messages request with 40 tool definitions.
func BenchmarkEstimateMessagesTools(b *testing.B) {
	definitions := make([]map[string]any, 40)
	for i := range definitions {
		definitions[i] = map[string]any{
			"name":        "tool_" + strconv.Itoa(i),
			"description": strings.Repeat("fetch matching records from the index. ", 20),
			"input_schema": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query":   map[string]any{"type": "string", "description": strings.Repeat("search filter expression. ", 10)},
					"limit":   map[string]any{"type": "integer", "minimum": 1, "maximum": 100},
					"filters": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
				},
				"required": []any{"query"},
			},
		}
	}
	definitions[39]["cache_control"] = map[string]any{"type": "ephemeral"}
	tools, err := json.Marshal(definitions)
	require.NoError(b, err)
	messages := []fwkrequest.AnthropicMessage{{Role: "user", Content: fwkrequest.AnthropicContent{Raw: "hi"}}}

	b.SetBytes(int64(len(tools)))
	b.ReportAllocs()
	for b.Loop() {
		body := &fwkrequest.InferenceRequestBody{Messages: (&fwkrequest.MessagesRequest{}).WithRawTools(tools).WithMessages(messages)}
		if _, err := (estimateBackend{}).produce(b.Context(), body); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkEstimateChatToolCalls measures estimateBackend.produce on a 128 KiB
// prompt followed by an assistant message whose eight tool calls carry JSON
// object arguments, compact and pretty. Object arguments stream through
// writeCompactJSON: no re-validation, no copy, and literal HTML characters, the
// same contract the raw Tools path keeps.
func BenchmarkEstimateChatToolCalls(b *testing.B) {
	const promptSize = 128 << 10
	text := strings.Repeat("the quick brown fox ", promptSize/20)
	compact := make([]json.RawMessage, 8)
	for i := range compact {
		name := "call_" + strconv.Itoa(i)
		compact[i] = json.RawMessage(`{"id":"` + name + `","type":"function","function":{"name":"get_weather","arguments":{"city":"Zurich","unit":"celsius","forecast":[{"day":1,"high":18.5,"low":9.5},{"day":2,"high":20.25,"low":11.0}],"note":"keeps <b>& literal"}}}`)
	}
	pretty := make([]json.RawMessage, len(compact))
	prettyBytes := 0
	for i, call := range compact {
		var out bytes.Buffer
		if err := json.Indent(&out, call, "", "    "); err != nil {
			b.Fatal(err)
		}
		pretty[i] = out.Bytes()
		prettyBytes += len(pretty[i])
	}
	compactBytes := 0
	for _, call := range compact {
		compactBytes += len(call)
	}
	for _, tc := range []struct {
		name  string
		calls []json.RawMessage
		bytes int
	}{
		{name: "object_args_compact", calls: compact, bytes: len(text) + compactBytes},
		{name: "object_args_pretty", calls: pretty, bytes: len(text) + prettyBytes},
	} {
		b.Run(tc.name, func(b *testing.B) {
			calls := make([]json.RawMessage, len(tc.calls))
			copy(calls, tc.calls)
			body := &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).
				WithMessages([]fwkrequest.Message{
					{Role: "user", Content: fwkrequest.Content{Raw: text}},
					{Role: "assistant", ToolCalls: calls},
				})}
			b.SetBytes(int64(tc.bytes))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := (estimateBackend{}).produce(context.Background(), body); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkEstimateTextPrompt measures a text prompt through produce, the path
// a completions, embeddings, or generate request with a text input takes on the
// estimate backend.
func BenchmarkEstimateTextPrompt(b *testing.B) {
	for _, tc := range []struct {
		name string
		size int
	}{
		{"4KiB", 4 << 10},
		{"128KiB", 128 << 10},
		{"1MiB", 1 << 20},
	} {
		text := strings.Repeat("the quick brown fox ", tc.size/20)
		body := &fwkrequest.InferenceRequestBody{Generate: &fwkrequest.GenerateRequest{Text: text}}
		b.Run(tc.name, func(b *testing.B) {
			b.SetBytes(int64(len(text)))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := (estimateBackend{}).produce(context.Background(), body); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkEstimateChatPrompt measures a chat-completions conversation of text
// messages through produce. This is the path that used to grow one []byte over
// the whole conversation and then copy it into tokens; the packer writes each
// role and text straight into the token stream instead.
func BenchmarkEstimateChatPrompt(b *testing.B) {
	const messages = 40
	for _, tc := range []struct {
		name string
		size int
	}{
		{"4KiB", 4 << 10},
		{"128KiB", 128 << 10},
		{"1MiB", 1 << 20},
	} {
		text := strings.Repeat("the quick brown fox ", tc.size/20/messages)
		chat := (&fwkrequest.ChatCompletionsRequest{}).WithMessages(make([]fwkrequest.Message, messages))
		for i := range chat.Messages() {
			chat.Messages()[i] = fwkrequest.Message{
				Role:    "user",
				Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{{Type: reqcommon.PartTypeText, Text: text}}},
			}
		}
		body := &fwkrequest.InferenceRequestBody{ChatCompletions: chat}
		b.Run(tc.name, func(b *testing.B) {
			b.SetBytes(int64(len(text) * messages))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := (estimateBackend{}).produce(context.Background(), body); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// TestPackBytes_KeyPreserving asserts packed-token hashing matches raw-byte
// hashing, so the scorer's cache keys are unchanged.
func TestPackBytes_KeyPreserving(t *testing.T) {
	raw := []byte("the quick brown fox jumps over!!") // len 32, 4-byte aligned
	require.Zero(t, len(raw)%fwkrequest.BytesPerToken, "fixture must be %d-byte aligned, got len %d", fwkrequest.BytesPerToken, len(raw))
	tokens := PackBytes(raw)
	require.Len(t, tokens, len(raw)/fwkrequest.BytesPerToken)
	assert.Equal(t, xxhash.Sum64(raw), hashTokens(tokens), "packed-token hash != raw-byte hash; estimate path is not key-preserving")
}

// TestEstimateBackend_UnsupportedBody asserts a body the backend cannot read
// is reported as unsupported rather than estimated as an empty prompt.
func TestEstimateBackend_UnsupportedBody(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Payload: fwkrequest.RawPayload(`{"prompt":"hi"}`),
	})
	require.ErrorIs(t, err, errUnsupportedBody)
	assert.Nil(t, tp)
}

// TestEstimateBackend_TruncatePromptTokensProducesNoTokens asserts a request
// with truncate_prompt_tokens yields no tokens, since vLLM serves only the
// truncated prompt and the estimate cannot tell which tokens it keeps. Its
// multimodal features are kept.
func TestEstimateBackend_TruncatePromptTokensProducesNoTokens(t *testing.T) {
	truncate := fwkrequest.PayloadMap{reqcommon.FieldTruncatePromptTokens: float64(1)}
	imageConv := []fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
		{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: pngBase64DataURL}},
	}}}}
	tests := map[string]struct {
		body *fwkrequest.InferenceRequestBody
		// wantFeatures holds the feature count of each prompt; empty means no prompt.
		wantFeatures []int
	}{
		"chat": {body: &fwkrequest.InferenceRequestBody{
			ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{
				{Role: "user", Content: fwkrequest.Content{Raw: strings.Repeat("hello world ", 40)}},
			}),
			Payload: truncate,
		}},
		"chat_image": {body: &fwkrequest.InferenceRequestBody{
			ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{
				Role: "user",
				Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
					{Type: "text", Text: "describe this"},
					{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: pngBase64DataURL}},
				}},
			}}),
			Payload: truncate,
		}, wantFeatures: []int{1}},
		"embeddings_image_batch": {body: &fwkrequest.InferenceRequestBody{
			Embeddings: &fwkrequest.EmbeddingsRequest{Messages: fwkrequest.EmbeddingsMessages{
				imageConv, imageConv, imageConv,
			}},
			Payload: truncate,
		}, wantFeatures: []int{1, 1, 1}},
		"completions_text": {body: &fwkrequest.InferenceRequestBody{
			Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: strings.Repeat("hello world ", 40)}},
			Payload:     truncate,
		}},
		"completions_token_ids": {body: &fwkrequest.InferenceRequestBody{
			Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{1, 2, 3, 4}}}},
			Payload:     truncate,
		}},
		"embeddings_token_ids": {body: &fwkrequest.InferenceRequestBody{
			Embeddings: &fwkrequest.EmbeddingsRequest{Input: fwkrequest.EmbeddingsInput{TokenIDs: [][]uint32{{1, 2, 3, 4}}}},
			Payload:    truncate,
		}},
		// Parsers that keep a proto or byte payload report the field via the flag.
		"parsed_flag_without_payload_map": {body: &fwkrequest.InferenceRequestBody{
			Completions:          &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: strings.Repeat("hello world ", 40)}},
			TruncatePromptTokens: true,
		}},
	}
	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			tp, err := estimateBackend{}.produce(t.Context(), tc.body)
			if len(tc.wantFeatures) == 0 {
				require.ErrorIs(t, err, errUnsupportedBody)
				assert.Nil(t, tp)
				return
			}
			require.NoError(t, err)
			assert.Zero(t, tp.TokenCount())
			require.Len(t, tp.Prompts, len(tc.wantFeatures))
			for i, want := range tc.wantFeatures {
				assert.Len(t, tp.Prompts[i].MultiModalFeatures, want)
			}
		})
	}
}

// TestProduce_EstimateTruncatePromptTokens runs parsed OpenAI requests through
// Plugin.Produce: a set truncate_prompt_tokens stores no tokens, an image part
// keeps its feature, and an explicit null estimates the whole prompt.
func TestProduce_EstimateTruncatePromptTokens(t *testing.T) {
	p := &Plugin{typedName: plugin.TypedName{Type: PluginType, Name: "test"}, backend: estimateBackend{}}
	imageContent := `[{"type":"text","text":"describe this"},{"type":"image_url","image_url":{"url":"` + pngBase64DataURL + `"}}]`
	tests := map[string]struct {
		path         string
		raw          string
		wantTokens   bool
		wantFeatures int
		wantNil      bool
	}{
		"chat_truncated": {
			path:    "/v1/chat/completions",
			raw:     `{"model":"m","truncate_prompt_tokens":8,"messages":[{"role":"user","content":"hello world hello world"}]}`,
			wantNil: true,
		},
		"chat_image_truncated": {
			path:         "/v1/chat/completions",
			raw:          `{"model":"m","truncate_prompt_tokens":8,"messages":[{"role":"user","content":` + imageContent + `}]}`,
			wantFeatures: 1,
		},
		"completions_truncated": {
			path:    "/v1/completions",
			raw:     `{"model":"m","truncate_prompt_tokens":8,"prompt":"hello world hello world"}`,
			wantNil: true,
		},
		"responses_truncation_auto": {
			path:    "/v1/responses",
			raw:     `{"model":"m","truncation":"auto","input":"hello world hello world"}`,
			wantNil: true,
		},
		"responses_truncation_disabled": {
			path:       "/v1/responses",
			raw:        `{"model":"m","truncation":"disabled","input":"hello world hello world"}`,
			wantTokens: true,
		},
		"completions_null": {
			path:       "/v1/completions",
			raw:        `{"model":"m","truncate_prompt_tokens":null,"prompt":"hello world hello world"}`,
			wantTokens: true,
		},
	}
	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			parsed, err := openai.NewOpenAIParser().ParseRequest(t.Context(), []byte(tc.raw), map[string]string{":path": tc.path})
			require.NoError(t, err)
			req := &fwksched.InferenceRequest{Body: parsed.Body}
			require.NoError(t, p.Produce(t.Context(), req, nil))
			tp := req.Body.TokenizedRequest
			if tc.wantNil {
				assert.Nil(t, tp)
				return
			}
			require.NotNil(t, tp)
			assert.Equal(t, tc.wantTokens, tp.TokenCount() > 0)
			require.Len(t, tp.Prompts, 1)
			assert.Len(t, tp.Prompts[0].MultiModalFeatures, tc.wantFeatures)
		})
	}
}

// TestEstimateBackend_NullTruncatePromptTokensEstimates asserts a null
// truncate_prompt_tokens leaves the prompt estimated in full.
func TestEstimateBackend_NullTruncatePromptTokensEstimates(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{1, 2, 3, 4}}}},
		Payload:     fwkrequest.PayloadMap{reqcommon.FieldTruncatePromptTokens: nil},
	})
	require.NoError(t, err)
	assert.Equal(t, []uint32{1, 2, 3, 4}, tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_GeneratePassthrough asserts pre-tokenized input is kept
// as real tokens, not re-estimated.
func TestEstimateBackend_GeneratePassthrough(t *testing.T) {
	in := []uint32{7, 8, 9}
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Generate: &fwkrequest.GenerateRequest{TokenIDs: in},
	})
	require.NoError(t, err)
	assert.Equal(t, in, tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_GenerateTextEstimatesPseudoTokens asserts text generate
// input is byte-estimated into pseudo-tokens.
func TestEstimateBackend_GenerateTextEstimatesPseudoTokens(t *testing.T) {
	prompt := "hello world"
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Generate: &fwkrequest.GenerateRequest{Text: prompt},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte(prompt)), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_ImagesEstimatesPromptPseudoTokens asserts an
// images-generations/edits request's prompt text is byte-estimated into
// pseudo-tokens, like other text-only protocols. The request's size, steps,
// and image count describe the generation's output cost, not its input, so
// they are not part of this estimate.
func TestEstimateBackend_ImagesEstimatesPromptPseudoTokens(t *testing.T) {
	prompt := "a cat wearing a hat"
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Images: &fwkrequest.ImagesGenerationsRequest{Prompt: prompt, Size: "1024x1024"},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte(prompt)), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_ImagesIncludesNegativePrompt asserts an
// images-generations/edits request's negative prompt is folded into the
// estimated text alongside the prompt, since both are encoded for
// classifier-free guidance.
func TestEstimateBackend_ImagesIncludesNegativePrompt(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Images: &fwkrequest.ImagesGenerationsRequest{Prompt: "a cat wearing a hat", NegativePrompt: "blurry"},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte("a cat wearing a hat\nblurry")), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_ImagesIgnoresWhitespaceOnlyNegativePrompt asserts a
// whitespace-only negative prompt is treated as absent.
func TestEstimateBackend_ImagesIgnoresWhitespaceOnlyNegativePrompt(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Images: &fwkrequest.ImagesGenerationsRequest{Prompt: "a cat wearing a hat", NegativePrompt: "   "},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte("a cat wearing a hat")), tp.Prompts[0].TokenIDs)
}

// pngBytes encodes a width x height PNG so a captured image head carries a
// decodable dimension header.
func pngBytes(t *testing.T, width, height int) []byte {
	t.Helper()
	var buf bytes.Buffer
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	require.NoError(t, png.Encode(&buf, img))
	return buf.Bytes()
}

// imageTokens is the expected placeholder count for pixel dimensions under the
// built-in defaults, spelled out so each case states its own resolution.
func imageTokens(w, h int) int {
	n := (w * h) / imageTokenFactor
	if n < 1 {
		return 1
	}
	return n
}

// TestImagesEstimator_CapturedImageDimensionTokens asserts an edits request's
// uploaded image is estimated from its decoded dimensions: a 128x64 PNG yields
// 128*64/factor placeholder tokens, reported as an image feature behind the
// conditioning text and counted in the request's tokens.
func TestImagesEstimator_CapturedImageDimensionTokens(t *testing.T) {
	png := pngBytes(t, 128, 64)
	media := fwkrequest.UploadedMedia{ContentType: "image/png", SizeBytes: int64(len(png)), Head: png, Hash: xxhash.Sum64(png)}
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Images: &fwkrequest.ImagesGenerationsRequest{Prompt: "add a hat", InputImages: []fwkrequest.UploadedMedia{media}},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	features := tp.Prompts[0].MultiModalFeatures
	require.Len(t, features, 1)
	assert.Equal(t, reqcommon.ModalityImage, features[0].Modality)
	assert.Equal(t, imageTokens(128, 64), features[0].Length)
	assert.Equal(t, strconv.FormatUint(media.Hash, 16), features[0].Hash)
	assert.Equal(t, len(referencePack([]byte("add a hat"))), features[0].Offset)
	assert.Equal(t, features[0].Offset+features[0].Length, tp.TokenCount())
}

// TestImagesEstimator_MultipleImagesSumTokens asserts a multi-image edit
// reports one image feature per uploaded image, in order and back to back, and
// its token count is the text plus the placeholders of every image.
func TestImagesEstimator_MultipleImagesSumTokens(t *testing.T) {
	first, second := pngBytes(t, 128, 64), pngBytes(t, 256, 128)
	images := []fwkrequest.UploadedMedia{
		{ContentType: "image/png", SizeBytes: int64(len(first)), Head: first, Hash: xxhash.Sum64(first)},
		{ContentType: "image/png", SizeBytes: int64(len(second)), Head: second, Hash: xxhash.Sum64(second)},
	}
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Images: &fwkrequest.ImagesGenerationsRequest{Prompt: "add a hat", InputImages: images},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	features := tp.Prompts[0].MultiModalFeatures
	require.Len(t, features, 2)
	textTokens := len(referencePack([]byte("add a hat")))
	assert.Equal(t, textTokens, features[0].Offset)
	assert.Equal(t, imageTokens(128, 64), features[0].Length)
	assert.Equal(t, strconv.FormatUint(images[0].Hash, 16), features[0].Hash)
	assert.Equal(t, features[0].Offset+features[0].Length, features[1].Offset)
	assert.Equal(t, imageTokens(256, 128), features[1].Length)
	assert.Equal(t, strconv.FormatUint(images[1].Hash, 16), features[1].Hash)
	assert.Equal(t, textTokens+imageTokens(128, 64)+imageTokens(256, 128), tp.TokenCount())
}

// TestImagesEstimator_UndecodableHeadUsesDefaultResolution asserts an image
// head that carries no readable dimension header falls back to the default
// resolution, so the request still carries image weight.
func TestImagesEstimator_UndecodableHeadUsesDefaultResolution(t *testing.T) {
	media := fwkrequest.UploadedMedia{ContentType: "image/png", SizeBytes: 4096, Head: []byte("not an image header")}
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Images: &fwkrequest.ImagesGenerationsRequest{Prompt: "add a hat", InputImages: []fwkrequest.UploadedMedia{media}},
	})
	require.NoError(t, err)
	features := tp.Prompts[0].MultiModalFeatures
	require.Len(t, features, 1)
	assert.Equal(t, imageTokens(defaultImageWidth, defaultImageHeight), features[0].Length)
}

// TestImagesEstimator_WebPHeadDimensions asserts a WebP upload resolves to its
// real dimensions the way chat webp content does, by hand-peeking the header
// no Go decoder is registered for.
func TestImagesEstimator_WebPHeadDimensions(t *testing.T) {
	head := webpHeader("VP8L", 512, 256)
	media := fwkrequest.UploadedMedia{ContentType: "image/webp", SizeBytes: int64(len(head)), Head: head, Hash: xxhash.Sum64(head)}
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Images: &fwkrequest.ImagesGenerationsRequest{Prompt: "add a hat", InputImages: []fwkrequest.UploadedMedia{media}},
	})
	require.NoError(t, err)
	features := tp.Prompts[0].MultiModalFeatures
	require.Len(t, features, 1)
	assert.Equal(t, imageTokens(512, 256), features[0].Length)
}

// TestImagesEstimator_GenerationsCarriesNoFeature asserts a request without an
// uploaded image (images-generations shares the typed body) estimates the text
// alone and reports no features.
func TestImagesEstimator_GenerationsCarriesNoFeature(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Images: &fwkrequest.ImagesGenerationsRequest{Prompt: "a cat wearing a hat"},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Empty(t, tp.Prompts[0].MultiModalFeatures)
	assert.Equal(t, referencePack([]byte("a cat wearing a hat")), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_AudioGenerateEstimatesPromptPseudoTokens asserts an
// audio-generate request's text prompt is byte-estimated into pseudo-tokens,
// like other text-only protocols.
func TestEstimateBackend_AudioGenerateEstimatesPromptPseudoTokens(t *testing.T) {
	prompt := "a dog barking in the rain"
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		AudioGenerate: &fwkrequest.AudioGenerateRequest{Input: prompt},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte(prompt)), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_AudioGenerateIncludesNegativePrompt asserts an
// audio-generate request's negative prompt is folded into the estimated
// text alongside the input prompt, since both are encoded for classifier-free
// guidance.
func TestEstimateBackend_AudioGenerateIncludesNegativePrompt(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		AudioGenerate: &fwkrequest.AudioGenerateRequest{Input: "a dog barking", NegativePrompt: "silence"},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte("a dog barking\nsilence")), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_AudioGenerateIgnoresWhitespaceOnlyNegativePrompt
// asserts a whitespace-only negative prompt is treated as absent.
func TestEstimateBackend_AudioGenerateIgnoresWhitespaceOnlyNegativePrompt(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		AudioGenerate: &fwkrequest.AudioGenerateRequest{Input: "a dog barking", NegativePrompt: "   "},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte("a dog barking")), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_TextToSpeechEstimatesPseudoTokens asserts TTS input text
// is byte-estimated into pseudo-tokens, like generate text.
func TestEstimateBackend_TextToSpeechEstimatesPseudoTokens(t *testing.T) {
	input := "hello world"
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		TextToSpeech: &fwkrequest.TextToSpeechRequest{Input: input},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte(input)), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_TextToSpeechIncludesInstructions asserts TTS
// instructions are folded into the estimated text alongside input, matching
// vLLM Omni's usage accounting.
func TestEstimateBackend_TextToSpeechIncludesInstructions(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		TextToSpeech: &fwkrequest.TextToSpeechRequest{Input: "hello", Instructions: "cheerful radio voice"},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte("hello\ncheerful radio voice")), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_TextToSpeechIgnoresWhitespaceOnlyInstructions asserts
// whitespace-only instructions are treated as absent, matching vLLM Omni's
// usage accounting, which only charges instructions tokens when the
// instructions text is non-blank.
func TestEstimateBackend_TextToSpeechIgnoresWhitespaceOnlyInstructions(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		TextToSpeech: &fwkrequest.TextToSpeechRequest{Input: "hello", Instructions: "   "},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte("hello")), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_TextToSpeechIncludesRefText asserts a voice-cloning
// reference-audio transcript is folded into the estimated text alongside
// input, matching vLLM Omni's engine prefill, which tokenizes it as real
// text, not just metadata.
func TestEstimateBackend_TextToSpeechIncludesRefText(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		TextToSpeech: &fwkrequest.TextToSpeechRequest{Input: "hello", RefText: "this is the reference clip"},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte("hello\nthis is the reference clip")), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_TextToSpeechIncludesInstructionsAndRefText asserts
// instructions and ref_text are both folded in together, alongside input.
func TestEstimateBackend_TextToSpeechIncludesInstructionsAndRefText(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		TextToSpeech: &fwkrequest.TextToSpeechRequest{Input: "hello", Instructions: "cheerful", RefText: "reference clip"},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte("hello\ncheerful\nreference clip")), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_TextToSpeechIgnoresWhitespaceOnlyRefText asserts a
// whitespace-only reference transcript is treated as absent.
func TestEstimateBackend_TextToSpeechIgnoresWhitespaceOnlyRefText(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		TextToSpeech: &fwkrequest.TextToSpeechRequest{Input: "hello", RefText: "   "},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Equal(t, referencePack([]byte("hello")), tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_CompletionsTokenIDsPassthrough asserts token-ID completions
// input is passed through as real tokens, not byte-estimated.
func TestEstimateBackend_CompletionsTokenIDsPassthrough(t *testing.T) {
	in := []uint32{11, 22, 33}
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{in}}},
	})
	require.NoError(t, err)
	assert.Equal(t, in, tp.Prompts[0].TokenIDs, "token IDs must pass through, not be byte-estimated")
}

// TestEstimateBackend_CompletionsNestedTokenIDsPassthrough asserts nested
// token-ID arrays are passed through with one PromptTokens entry per sub-array.
func TestEstimateBackend_CompletionsNestedTokenIDsPassthrough(t *testing.T) {
	in := [][]uint32{{11, 22}, {33, 44, 55}}
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{TokenIDs: in}},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 2)
	assert.Equal(t, []uint32{11, 22}, tp.Prompts[0].TokenIDs)
	assert.Equal(t, []uint32{33, 44, 55}, tp.Prompts[1].TokenIDs)
	assert.Equal(t, 5, tp.TokenCount())
}

// TestEstimateBackend_EmbeddingsTokenIDsPassthrough asserts token-ID embeddings
// input is passed through as real tokens.
func TestEstimateBackend_EmbeddingsTokenIDsPassthrough(t *testing.T) {
	in := []uint32{4, 5}
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Embeddings: &fwkrequest.EmbeddingsRequest{Input: fwkrequest.EmbeddingsInput{TokenIDs: [][]uint32{in}}},
	})
	require.NoError(t, err)
	assert.Equal(t, in, tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_EmbeddingsNestedTokenIDsPassthrough asserts nested
// token-ID arrays are passed through with one PromptTokens entry per sub-array.
func TestEstimateBackend_EmbeddingsNestedTokenIDsPassthrough(t *testing.T) {
	in := [][]uint32{{4, 5}, {6, 7, 8}}
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Embeddings: &fwkrequest.EmbeddingsRequest{Input: fwkrequest.EmbeddingsInput{TokenIDs: in}},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 2)
	assert.Equal(t, []uint32{4, 5}, tp.Prompts[0].TokenIDs)
	assert.Equal(t, []uint32{6, 7, 8}, tp.Prompts[1].TokenIDs)
	assert.Equal(t, 5, tp.TokenCount())
}

// TestEstimateBackend_EmbeddingsTextEstimatesPlainText asserts string
// embeddings input is byte-estimated from its text, like completions.
func TestEstimateBackend_EmbeddingsTextEstimatesPlainText(t *testing.T) {
	tests := []struct {
		name  string
		input fwkrequest.EmbeddingsInput
		want  string
	}{
		{name: "single string", input: fwkrequest.EmbeddingsInput{Raw: "abcdefgh"}, want: "abcdefgh"},
		{name: "string array", input: fwkrequest.EmbeddingsInput{Strings: []string{"abcd", "efgh"}}, want: "abcd efgh"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
				Embeddings: &fwkrequest.EmbeddingsRequest{Input: tt.input},
			})
			require.NoError(t, err)
			require.Len(t, tp.Prompts, 1)
			assert.Equal(t, referencePack([]byte(tt.want)), tp.Prompts[0].TokenIDs)
		})
	}
}

// TestEstimateBackend_EmbeddingsMessagesMatchChat asserts each embeddings
// conversation is estimated as its own prompt, the same way as a chat request
// carrying that conversation, including its multimodal features.
func TestEstimateBackend_EmbeddingsMessagesMatchChat(t *testing.T) {
	image := []fwkrequest.Message{{
		Role: "user",
		Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
			{Type: "text", Text: "a page"},
			{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: pngBase64DataURL}},
		}},
	}}
	query := []fwkrequest.Message{{Role: "query", Content: fwkrequest.Content{Raw: "what is shown"}}}

	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Embeddings: &fwkrequest.EmbeddingsRequest{Messages: fwkrequest.EmbeddingsMessages{image, query}},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 2)
	for i, conversation := range [][]fwkrequest.Message{image, query} {
		chat, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
			ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages(conversation),
		})
		require.NoError(t, err)
		assert.Equal(t, chat.Prompts[0], tp.Prompts[i], "conversation %d", i)
	}
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	assert.Equal(t, reqcommon.ModalityImage, tp.Prompts[0].MultiModalFeatures[0].Modality)
	assert.Empty(t, tp.Prompts[1].MultiModalFeatures)
}

// TestEstimateBackend_EmbeddingsMessagesShareMMBudget asserts that batched
// embeddings conversations share the request-wide multimodal placeholder budget
// instead of resetting it per conversation.
func TestEstimateBackend_EmbeddingsMessagesShareMMBudget(t *testing.T) {
	b := estimateBackend{
		img:         newImageEstimator(&estimateConfig{Image: &imageEstimateConfig{Mode: imageModeStatic, Static: &staticImageConfig{StaticToken: 60}}}),
		maxMMTokens: 100,
	}
	conv := func(url string) []fwkrequest.Message {
		return []fwkrequest.Message{{
			Role: "user",
			Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
				{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: url}},
			}},
		}}
	}

	tp, err := b.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Embeddings: &fwkrequest.EmbeddingsRequest{
			Messages: fwkrequest.EmbeddingsMessages{
				conv("https://example.com/1.png"),
				conv("https://example.com/2.png"),
				conv("https://example.com/3.png"),
			},
		},
	})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 3)
	assert.Equal(t, 60, tp.Prompts[0].MultiModalFeatures[0].Length)
	assert.Equal(t, 40, tp.Prompts[1].MultiModalFeatures[0].Length)
	assert.Equal(t, 1, tp.Prompts[2].MultiModalFeatures[0].Length)
}

// TestEstimateBackend_CompletionsDeterministic asserts the same prompt produces
// the same tokens (locality precondition) and that distinct prompts differ.
func TestEstimateBackend_CompletionsDeterministic(t *testing.T) {
	body := func(s string) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: s}}}
	}
	a, err := estimateBackend{}.produce(context.Background(), body("hello world"))
	require.NoError(t, err)
	b, err := estimateBackend{}.produce(context.Background(), body("hello world"))
	require.NoError(t, err)
	assert.Equal(t, hashTokens(a.Prompts[0].TokenIDs), hashTokens(b.Prompts[0].TokenIDs), "same prompt produced different tokens")
	c, err := estimateBackend{}.produce(context.Background(), body("hello there"))
	require.NoError(t, err)
	assert.NotEqual(t, hashTokens(a.Prompts[0].TokenIDs), hashTokens(c.Prompts[0].TokenIDs), "distinct prompts produced identical tokens")
}

// pngBase64Raw is a 64x32 RGBA PNG (bare base64 payload), yielding
// 64*32/imageTokenFactor = 2 placeholder tokens under the dynamic estimator.
const pngBase64Raw = "iVBORw0KGgoAAAANSUhEUgAAAEAAAAAgCAIAAAAt/+nTAAAARUlEQVR4nOzP0QnAUAzDwBSy/8zlTSECdxj/a2fmu7x9d5mAmoCagJqAmoCagJqAmoCagJqAmoCagJqAmoCagJqAmoCagNofAAD//57WAN8yR4QZAAAAAElFTkSuQmCC"
const pngBase64DataURL = "data:image/png;base64," + pngBase64Raw

// TestEstimateBackend_ChatImageFeature asserts a chat image emits a multimodal
// feature with the image modality and the URL content hash, occupies more than
// one placeholder pseudo-token (weighting), and points within the token stream.
func TestEstimateBackend_ChatImageFeature(t *testing.T) {
	body := &fwkrequest.InferenceRequestBody{
		ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{
			Role: "user",
			Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
				{Type: "text", Text: "describe this"},
				{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: pngBase64DataURL}},
			}},
		}}),
	}
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	f := tp.Prompts[0].MultiModalFeatures[0]
	assert.Equal(t, reqcommon.ModalityImage, f.Modality)
	assert.Equal(t, strconv.FormatUint(xxhash.Sum64String(pngBase64DataURL), 16), f.Hash)
	assert.Greater(t, f.Length, 1, "image length must be > 1 (placeholder weighting)")
	assert.GreaterOrEqual(t, f.Offset, 0)
	tokens := tp.Prompts[0].TokenIDs
	assert.LessOrEqual(t, f.Offset+f.Length, len(tokens), "feature span [%d,%d) outside token stream of len %d", f.Offset, f.Offset+f.Length, len(tokens))
	// Placeholder tokens are the URL hash repeated; verify the span carries weight.
	for i := f.Offset; i < f.Offset+f.Length; i++ {
		assert.Equal(t, uint32(xxhash.Sum64String(pngBase64DataURL)), tokens[i], "token %d: got %d, want image placeholder token", i, tokens[i]) //#nosec G115 -- same hash-truncation pattern as appendMMAsset, test-only
	}
}

// TestEstimateBackend_ResponsesImageFeature mirrors
// TestEstimateBackend_ChatImageFeature for a /v1/responses body: an
// input_image content part must report a multimodal feature, since the
// disagg profile handler selects the encode profile from
// MultiModalFeatures alone.
func TestEstimateBackend_ResponsesImageFeature(t *testing.T) {
	body := &fwkrequest.InferenceRequestBody{Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{map[string]any{
		"role": "user",
		"content": []any{
			map[string]any{"type": "input_text", "text": "Describe what you see."},
			map[string]any{"type": "input_image", "image_url": pngBase64DataURL},
		},
	}})}
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	f := tp.Prompts[0].MultiModalFeatures[0]
	assert.Equal(t, reqcommon.ModalityImage, f.Modality)
	assert.Equal(t, strconv.FormatUint(xxhash.Sum64String(pngBase64DataURL), 16), f.Hash)
}

func TestEstimateBackend_ResponsesToolOutputImages(t *testing.T) {
	b := estimateBackend{
		img:         imageEstimator{mode: imageModeStatic, staticToken: 7},
		maxMMTokens: 17,
	}
	first := map[string]any{"type": reqcommon.PartTypeInputImage, reqcommon.FieldImageURL: "https://example.com/a.png"}
	second := map[string]any{"type": reqcommon.PartTypeInputImage, reqcommon.FieldImageURL: "https://example.com/b.png"}
	body := &fwkrequest.InferenceRequestBody{Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{
		map[string]any{"role": "user", "content": []any{first}},
		map[string]any{"type": "function_call_output", "call_id": "call_1", "output": []any{
			map[string]any{"text": "abc"},
			second,
			map[string]any{"type": "input_text", "text": "next"},
			first,
		}},
	})}

	tp, err := b.produce(t.Context(), body)
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	prompt := tp.Prompts[0]
	require.Len(t, prompt.MultiModalFeatures, 3)
	features := prompt.MultiModalFeatures
	// The message uses seven of the 17 image tokens. Each text part
	// takes one token and the last image gets the remaining three.
	assert.Equal(t, reqcommon.ModalityImage, features[1].Modality)
	assert.NotEqual(t, features[0].Hash, features[1].Hash)
	assert.Equal(t, features[0].Hash, features[2].Hash)
	assert.Equal(t, 9, features[1].Offset)
	assert.Equal(t, 7, features[1].Length)
	assert.Equal(t, 17, features[2].Offset)
	assert.Equal(t, 3, features[2].Length)
	require.Len(t, prompt.TokenIDs, 20)
	assert.Equal(t, referencePack([]byte("abc")), prompt.TokenIDs[8:9])
	assert.Equal(t, referencePack([]byte("next")), prompt.TokenIDs[16:17])
}

//nolint:goconst // "role"/"content"/"type" JSON keys read clearly inline; not worth naming
func TestEstimateBackend_ResponsesTextOnlyNoFeatures(t *testing.T) {
	body := &fwkrequest.InferenceRequestBody{Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{map[string]any{"role": "user", "content": "hello there"}})}
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	assert.Empty(t, tp.Prompts[0].MultiModalFeatures)
	assert.NotEmpty(t, tp.Prompts[0].TokenIDs)
}

// responsesTokenCount runs the estimate backend on a single Input item and
// returns its token count, for comparing how much a field contributes.
func responsesTokenCount(t *testing.T, item map[string]any) int {
	t.Helper()
	body := &fwkrequest.InferenceRequestBody{Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{item})}
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	return len(tp.Prompts[0].TokenIDs)
}

// TestEstimateBackend_ResponsesAgenticItemsCounted verifies that
// function_call, function_call_output, and reasoning items contribute their
// text-bearing fields to the byte estimate rather than counting as zero.
// Undercounting these item types -- the bulk of an agentic Responses turn --
// feeds a too-short estimate into the P/D disaggregation decider,
// context-length admission, and prefix-hash scoring.
func TestEstimateBackend_ResponsesAgenticItemsCounted(t *testing.T) {
	long := strings.Repeat("x", 4000)

	empty := responsesTokenCount(t, map[string]any{"type": "function_call", "call_id": "call_1"})

	withArgs := responsesTokenCount(t, map[string]any{
		"type": "function_call", "call_id": "call_1", "name": "search", "arguments": long,
	})
	assert.Greater(t, withArgs, empty, "function_call arguments must count toward the estimate")

	withOutput := responsesTokenCount(t, map[string]any{
		"type": "function_call_output", "call_id": "call_1", "output": long,
	})
	assert.Greater(t, withOutput, empty, "function_call_output output must count toward the estimate")

	withOutputParts := responsesTokenCount(t, map[string]any{
		"type": "function_call_output", "call_id": "call_1",
		"output": []any{map[string]any{"type": "output_text", "text": long}},
	})
	assert.Greater(t, withOutputParts, empty, "function_call_output output parts must count toward the estimate")

	withSummary := responsesTokenCount(t, map[string]any{
		"type": "reasoning", "id": "r1",
		"summary": []any{map[string]any{"type": "summary_text", "text": long}},
	})
	assert.Greater(t, withSummary, empty, "reasoning summary must count toward the estimate")
}

// TestEstimateBackend_ResponsesTools checks that raw Responses tools seed the
// prefix stream compacted, and that a literal null tools field adds nothing,
// the same as an absent one.
func TestEstimateBackend_ResponsesTools(t *testing.T) {
	build := func(tools string) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{Responses: (&fwkrequest.ResponsesRequest{
			Tools: json.RawMessage(tools),
		}).WithInput("hello world")}
	}
	produce := func(tools string) []uint32 {
		tp, err := estimateBackend{}.produce(context.Background(), build(tools))
		require.NoError(t, err)
		require.Len(t, tp.Prompts, 1)
		return tp.Prompts[0].TokenIDs
	}

	none := produce("")
	assert.Equal(t, none, produce(`null`), "null tools must not change the stream")
	assert.Equal(t, none, produce(" null \n"), "null tools with whitespace must not change the stream")
	compact := produce(`[{"type":"function","name":"get_weather"}]`)
	assert.NotEqual(t, none, compact, "tools were ignored by the prefix estimator")
	assert.Equal(t, compact, produce("[ {\"type\": \"function\",\n \"name\": \"get_weather\"} ]"),
		"insignificant whitespace in tools must not change the stream")
	escaped := `[{"desc":"a \"quoted\" \\ tail","expr":"x < y & z > w"}]`
	prettyEscaped := "[ { \"desc\" : \"a \\\"quoted\\\" \\\\ tail\" , \r\n \"expr\" : \"x < y & z > w\" } ]"
	assert.Equal(t, referencePack([]byte(escaped+"hello world")), produce(prettyEscaped),
		"pretty formatting must compact without escaping literal HTML characters or altering strings")
	assert.Equal(t, none, produce(`[{"name":"unterminated`),
		"unterminated string in tools must roll back before input")
	assert.Equal(t, none, produce(`[ {"name": "unterminated`),
		"unterminated string after whitespace in tools must roll back partial bytes before input")

	produceWithInstr := func(tools string) []uint32 {
		tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
			Responses: (&fwkrequest.ResponsesRequest{
				Tools: json.RawMessage(tools),
			}).WithInstructions("system prompt").WithInput("hello world"),
		})
		require.NoError(t, err)
		require.Len(t, tp.Prompts, 1)
		return tp.Prompts[0].TokenIDs
	}
	assert.Equal(t, produceWithInstr(""), produceWithInstr(`[ {"name": "unterminated`),
		"unterminated string after whitespace in tools must roll back partial bytes before instructions and input")

	emptyInputTP, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Responses: &fwkrequest.ResponsesRequest{Tools: json.RawMessage(`[ {"name": "unterminated`)},
	})
	require.NoError(t, err)
	assert.Nil(t, emptyInputTP.Prompts[0].TokenIDs,
		"rollback with empty input must leave TokenIDs nil")
}

// TestEstimateBackend_ResponsesSkipsUnrecognizedItems documents that an item
// of a type this code does not know contributes nothing, rather than
// guessing at its shape. function_call, function_call_output, and reasoning
// have known shapes and contribute their text-bearing fields (see
// TestEstimateBackend_ResponsesAgenticItemsCounted).
func TestEstimateBackend_ResponsesSkipsUnrecognizedItems(t *testing.T) {
	body := &fwkrequest.InferenceRequestBody{Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{
		map[string]any{"type": "some_future_item_type", "payload": strings.Repeat("x", 4000)},
		map[string]any{"role": "user", "content": "hi"},
	})}
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	assert.Empty(t, tp.Prompts[0].MultiModalFeatures)
	assert.NotEmpty(t, tp.Prompts[0].TokenIDs)
}

func TestEstimateBackend_ChatModalityLabels(t *testing.T) {
	chat := func(block fwkrequest.ContentBlock) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{block}}}})}
	}
	for _, tc := range []struct {
		name  string
		block fwkrequest.ContentBlock
		want  reqcommon.Modality
	}{
		{"image", fwkrequest.ContentBlock{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: "https://example.com/a.png"}}, reqcommon.ModalityImage},
		{"audio", fwkrequest.ContentBlock{Type: "input_audio", InputAudio: fwkrequest.AudioBlock{Data: "AAAA", Format: "wav"}}, reqcommon.ModalityAudio},
		{"video", fwkrequest.ContentBlock{Type: "video_url", VideoURL: fwkrequest.VideoBlock{URL: "https://example.com/clip.mp4"}}, reqcommon.ModalityVideo},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tp, err := estimateBackend{}.produce(context.Background(), chat(tc.block))
			require.NoError(t, err)
			require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
			require.Equal(t, tc.want, tp.Prompts[0].MultiModalFeatures[0].Modality)
		})
	}
}

// TestEstimateBackend_ChatImageWeightingDistinct asserts two images with
// different placeholder counts produce different token streams, so image
// weighting affects locality keys.
func TestEstimateBackend_ChatImageWeightingDistinct(t *testing.T) {
	chat := func(url string) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
			{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: url}},
		}}}})}
	}
	// Non-decodable URL falls back to the default 640x360 resolution.
	def, err := estimateBackend{}.produce(context.Background(), chat("https://example.com/a.png"))
	require.NoError(t, err)
	assert.Equal(t, (defaultImageWidth*defaultImageHeight)/imageTokenFactor, def.Prompts[0].MultiModalFeatures[0].Length, "default image length")
	small, err := estimateBackend{}.produce(context.Background(), chat(pngBase64DataURL))
	require.NoError(t, err)
	assert.NotEqual(t, def.Prompts[0].MultiModalFeatures[0].Length, small.Prompts[0].MultiModalFeatures[0].Length, "different images yielded identical placeholder counts")
}

// chatImageBody builds a chat request carrying a single image_url block.
func chatImageBody(url string) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
		{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: url}},
	}}}})}
}

// TestImageEstimator_StaticMode asserts static mode emits a constant placeholder
// count regardless of image dimensions.
func TestImageEstimator_StaticMode(t *testing.T) {
	b := estimateBackend{img: newImageEstimator(&estimateConfig{Image: &imageEstimateConfig{Mode: imageModeStatic, Static: &staticImageConfig{StaticToken: 7}}})}
	tp, err := b.produce(context.Background(), chatImageBody(pngBase64DataURL))
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	assert.Equal(t, 7, tp.Prompts[0].MultiModalFeatures[0].Length, "static image length")
}

// TestImageEstimator_CustomFactor asserts the dynamic factor knob changes the
// placeholder count for the default resolution.
func TestImageEstimator_CustomFactor(t *testing.T) {
	b := estimateBackend{img: newImageEstimator(&estimateConfig{Image: &imageEstimateConfig{Dynamic: &dynamicImageConfig{Factor: 2048}}})}
	// Non-decodable URL falls back to the default 640x360 resolution.
	tp, err := b.produce(context.Background(), chatImageBody("https://example.com/a.png"))
	require.NoError(t, err)
	assert.Equal(t, (defaultImageWidth*defaultImageHeight)/2048, tp.Prompts[0].MultiModalFeatures[0].Length, "custom-factor image length")
}

// TestImageEstimator_CustomDefaultResolution asserts the default-resolution knob
// is used when an image's dimensions cannot be decoded.
func TestImageEstimator_CustomDefaultResolution(t *testing.T) {
	b := estimateBackend{img: newImageEstimator(&estimateConfig{Image: &imageEstimateConfig{
		DefaultResolution: &resolution{Width: 1024, Height: 1024},
	}})}
	tp, err := b.produce(context.Background(), chatImageBody("https://example.com/a.png"))
	require.NoError(t, err)
	assert.Equal(t, (1024*1024)/imageTokenFactor, tp.Prompts[0].MultiModalFeatures[0].Length, "custom default-resolution length")
}

// chatVideoBody builds a chat request carrying a single video_url block.
func chatVideoBody(url string) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
		{Type: "video_url", VideoURL: fwkrequest.VideoBlock{URL: url}},
	}}}})}
}

// TestVideoEstimator_Default asserts the zero-config estimator uses sampled
// frames (duration*sampleFPS) and dynamic tokens-per-frame (w*h/factor).
func TestVideoEstimator_Default(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	frames := defaultVideoDuration * defaultVideoSampleFPS
	tpf := (defaultVideoWidth * defaultVideoHeight) / videoTokenFactor
	assert.Equal(t, frames*tpf, tp.Prompts[0].MultiModalFeatures[0].Length, "default video length")
}

// TestVideoEstimator_StaticTokensPerFrame asserts static mode emits a constant
// per-frame count.
func TestVideoEstimator_StaticTokensPerFrame(t *testing.T) {
	b := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		TokensPerFrame: &tokensPerFrameConfig{Mode: videoTPFModeStatic, Static: &tokensPerFrameStaticMode{NumTokensPerFrame: 100}},
	}})}
	tp, err := b.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	frames := defaultVideoDuration * defaultVideoSampleFPS
	assert.Equal(t, frames*100, tp.Prompts[0].MultiModalFeatures[0].Length, "static tokens-per-frame video length")
}

// TestVideoEstimator_DynamicFactor asserts the dynamic factor knob changes the
// per-frame count for the default resolution.
func TestVideoEstimator_DynamicFactor(t *testing.T) {
	b := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		TokensPerFrame: &tokensPerFrameConfig{Mode: videoTPFModeDynamic, Dynamic: &tokensPerFrameDynamicMode{Factor: 2048}},
	}})}
	tp, err := b.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	frames := defaultVideoDuration * defaultVideoSampleFPS
	tpf := (defaultVideoWidth * defaultVideoHeight) / 2048
	assert.Equal(t, frames*tpf, tp.Prompts[0].MultiModalFeatures[0].Length, "custom-factor video length")
}

// TestVideoEstimator_SampledFrames asserts sampled frames scale with sampleFPS
// and defaultDuration.
func TestVideoEstimator_SampledFrames(t *testing.T) {
	b := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		DefaultDuration: 8,
		Frames:          &framesConfig{Mode: videoFramesModeSampled, Sampled: &framesSampledMode{SampleFPS: 2}},
		TokensPerFrame:  &tokensPerFrameConfig{Mode: videoTPFModeStatic, Static: &tokensPerFrameStaticMode{NumTokensPerFrame: 10}},
	}})}
	tp, err := b.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	assert.Equal(t, 8*2*10, tp.Prompts[0].MultiModalFeatures[0].Length, "sampled-frames video length")
}

// TestVideoEstimator_StridedFramesCapped asserts strided frames apply the
// stride divisor and the maxFrames cap.
func TestVideoEstimator_StridedFramesCapped(t *testing.T) {
	b := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		DefaultDuration: 10,
		Frames:          &framesConfig{Mode: videoFramesModeStrided, MaxFrames: 16, Strided: &framesStridedMode{DefaultSourceFPS: 24, FrameStride: 4}},
		TokensPerFrame:  &tokensPerFrameConfig{Mode: videoTPFModeStatic, Static: &tokensPerFrameStaticMode{NumTokensPerFrame: 100}},
	}})}
	tp, err := b.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	// duration*sourceFPS/stride = 10*24/4 = 60, capped to 16; 16*100 tokens.
	assert.Equal(t, 16*100, tp.Prompts[0].MultiModalFeatures[0].Length, "strided-frames video length")
}

// TestVideoEstimator_StridedFramesFloored asserts strided frames apply the
// minFrames floor when the strided count falls below it.
func TestVideoEstimator_StridedFramesFloored(t *testing.T) {
	b := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		DefaultDuration: 1,
		Frames:          &framesConfig{Mode: videoFramesModeStrided, MinFrames: 8, Strided: &framesStridedMode{DefaultSourceFPS: 24, FrameStride: 4}},
		TokensPerFrame:  &tokensPerFrameConfig{Mode: videoTPFModeStatic, Static: &tokensPerFrameStaticMode{NumTokensPerFrame: 100}},
	}})}
	tp, err := b.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	// duration*sourceFPS/stride = 1*24/4 = 6, floored to 8; 8*100 tokens.
	assert.Equal(t, 8*100, tp.Prompts[0].MultiModalFeatures[0].Length, "strided-frames floored video length")
}

// TestVideoEstimator_MaxVideoTokens asserts the overall cap bounds the total
// placeholder count.
func TestVideoEstimator_MaxVideoTokens(t *testing.T) {
	b := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		MaxVideoTokens: 500,
	}})}
	tp, err := b.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	// Default frames*tpf = 10*225 = 2250, capped to 500.
	assert.Equal(t, 500, tp.Prompts[0].MultiModalFeatures[0].Length, "max-video-tokens cap")
}

// TestVideoEstimator_Qwen3AndGemma4 asserts the two documented model shapes
// compute the expected placeholder counts.
func TestVideoEstimator_Qwen3AndGemma4(t *testing.T) {
	qwen3 := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		DefaultResolution: &resolution{Width: 640, Height: 480},
		DefaultDuration:   10,
		TokensPerFrame:    &tokensPerFrameConfig{Mode: videoTPFModeDynamic, Dynamic: &tokensPerFrameDynamicMode{Factor: 1024}},
		Frames:            &framesConfig{Mode: videoFramesModeSampled, Sampled: &framesSampledMode{SampleFPS: 2}},
		MaxVideoTokens:    100000,
	}})}
	tp, err := qwen3.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	// frames = 10*2 = 20, tpf = 640*480/1024 = 300, tokens = 6000.
	assert.Equal(t, 20*((640*480)/1024), tp.Prompts[0].MultiModalFeatures[0].Length, "qwen3-shaped video length")

	gemma4 := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		DefaultDuration: 10,
		TokensPerFrame:  &tokensPerFrameConfig{Mode: videoTPFModeStatic, Static: &tokensPerFrameStaticMode{NumTokensPerFrame: 256}},
		Frames:          &framesConfig{Mode: videoFramesModeStrided, MaxFrames: 16, Strided: &framesStridedMode{DefaultSourceFPS: 24, FrameStride: 4}},
	}})}
	tp, err = gemma4.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	// frames = min(10*24/4, 16) = 16, tokens = 16*256.
	assert.Equal(t, 16*256, tp.Prompts[0].MultiModalFeatures[0].Length, "gemma4-shaped video length")
}

// TestParseVideoMetadataHeaders covers full, partial, missing, and malformed
// header sets, and the accepted resolution formats.
func TestParseVideoMetadataHeaders(t *testing.T) {
	for _, tc := range []struct {
		name    string
		headers map[string]string
		want    videoMetadata
	}{
		{
			name: "all present",
			headers: map[string]string{
				metadata.VideoFPSHeaderKey:        "30",
				metadata.VideoDurationHeaderKey:   "12.5",
				metadata.VideoResolutionHeaderKey: "1920x1080",
			},
			want: videoMetadata{width: 1920, height: 1080, duration: 12.5, fps: 30},
		},
		{
			name:    "resolution only",
			headers: map[string]string{metadata.VideoResolutionHeaderKey: "640x360"},
			want:    videoMetadata{width: 640, height: 360},
		},
		{
			name:    "uppercase separator",
			headers: map[string]string{metadata.VideoResolutionHeaderKey: "1280X720"},
			want:    videoMetadata{width: 1280, height: 720},
		},
		{
			name:    "spaces trimmed",
			headers: map[string]string{metadata.VideoResolutionHeaderKey: " 800 x 600 "},
			want:    videoMetadata{width: 800, height: 600},
		},
		{
			name:    "empty",
			headers: map[string]string{},
			want:    videoMetadata{},
		},
		{
			name: "malformed values ignored",
			headers: map[string]string{
				metadata.VideoFPSHeaderKey:        "abc",
				metadata.VideoDurationHeaderKey:   "",
				metadata.VideoResolutionHeaderKey: "not-a-res",
			},
			want: videoMetadata{},
		},
		{
			name: "non-positive ignored",
			headers: map[string]string{
				metadata.VideoFPSHeaderKey:        "-1",
				metadata.VideoDurationHeaderKey:   "0",
				metadata.VideoResolutionHeaderKey: "0x0",
			},
			want: videoMetadata{},
		},
		{
			name:    "partial resolution ignored",
			headers: map[string]string{metadata.VideoResolutionHeaderKey: "1920x"},
			want:    videoMetadata{},
		},
		{
			name: "non-finite ignored",
			headers: map[string]string{
				metadata.VideoFPSHeaderKey:      "+Inf",
				metadata.VideoDurationHeaderKey: "Inf",
			},
			want: videoMetadata{},
		},
		{
			name: "nan and negative infinity ignored",
			headers: map[string]string{
				metadata.VideoFPSHeaderKey:      "NaN",
				metadata.VideoDurationHeaderKey: "-Inf",
			},
			want: videoMetadata{},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, parseVideoMetadataHeaders(tc.headers))
		})
	}
}

// videoCtx returns a context carrying the given video metadata, as the tokenizer
// plugin sets from the x-llm-d-video-* request headers.
func videoCtx(v videoMetadata) context.Context {
	return withMMMetadata(context.Background(), mmMetadata{video: v})
}

// TestMMMetadataContextRoundTrip asserts the metadata survives the context hop and
// that an unset context yields the zero value.
func TestMMMetadataContextRoundTrip(t *testing.T) {
	meta := mmMetadata{video: videoMetadata{width: 1280, height: 720, duration: 4, fps: 25}}
	assert.Equal(t, meta, mmMetadataFromContext(withMMMetadata(context.Background(), meta)))
	assert.Equal(t, mmMetadata{}, mmMetadataFromContext(context.Background()), "unset context must yield the zero value")
}

// TestVideoEstimator_HeaderMetadataOverridesDefaults asserts header-provided
// duration and resolution override the defaults in the zero-config estimator.
func TestVideoEstimator_HeaderMetadataOverridesDefaults(t *testing.T) {
	ctx := videoCtx(videoMetadata{width: 320, height: 240, duration: 3})
	withMeta, err := estimateBackend{}.produce(ctx, chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	// sampled frames = duration(3)*sampleFPS(2) = 6; dynamic tpf = 320*240/1024 = 75.
	assert.Equal(t, 6*((320*240)/videoTokenFactor), withMeta.Prompts[0].MultiModalFeatures[0].Length)

	def, err := estimateBackend{}.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	assert.NotEqual(t, def.Prompts[0].MultiModalFeatures[0].Length, withMeta.Prompts[0].MultiModalFeatures[0].Length, "header metadata must change the count")
}

// TestVideoEstimator_HeaderFPSStridedMode asserts header source FPS and duration
// drive strided frame counting.
func TestVideoEstimator_HeaderFPSStridedMode(t *testing.T) {
	b := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		Frames:         &framesConfig{Mode: videoFramesModeStrided, Strided: &framesStridedMode{FrameStride: 2}},
		TokensPerFrame: &tokensPerFrameConfig{Mode: videoTPFModeStatic, Static: &tokensPerFrameStaticMode{NumTokensPerFrame: 1}},
	}})}
	// strided frames = int(duration(3)*fps(30))/2 = 45.
	tp, err := b.produce(videoCtx(videoMetadata{duration: 3, fps: 30}), chatVideoBody("https://cdn.example.com/movie.mp4"))
	require.NoError(t, err)
	assert.Equal(t, 45, tp.Prompts[0].MultiModalFeatures[0].Length)
}

// TestVideoEstimator_SampledIgnoresHeaderFPS asserts sampled mode honors the
// header duration but not the header source FPS (sampleFPS is authoritative).
func TestVideoEstimator_SampledIgnoresHeaderFPS(t *testing.T) {
	b := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		Frames:         &framesConfig{Mode: videoFramesModeSampled, Sampled: &framesSampledMode{SampleFPS: 2}},
		TokensPerFrame: &tokensPerFrameConfig{Mode: videoTPFModeStatic, Static: &tokensPerFrameStaticMode{NumTokensPerFrame: 1}},
	}})}
	// Same 3s duration, different source fps: both must yield 3*2 = 6.
	fps30, err := b.produce(videoCtx(videoMetadata{duration: 3, fps: 30}), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	fps60, err := b.produce(videoCtx(videoMetadata{duration: 3, fps: 60}), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	assert.Equal(t, 6, fps30.Prompts[0].MultiModalFeatures[0].Length)
	assert.Equal(t, fps30.Prompts[0].MultiModalFeatures[0].Length, fps60.Prompts[0].MultiModalFeatures[0].Length, "sampled mode must ignore header source fps")
}

// TestVideoEstimator_NoHeadersUseDefaults asserts that without header metadata the
// estimator falls back to the built-in defaults.
func TestVideoEstimator_NoHeadersUseDefaults(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	frames := defaultVideoDuration * defaultVideoSampleFPS
	tpf := (defaultVideoWidth * defaultVideoHeight) / videoTokenFactor
	assert.Equal(t, frames*tpf, tp.Prompts[0].MultiModalFeatures[0].Length, "default video length")
}

// TestVideoEstimator_TemporalMergeAndMinFrames asserts sampled frames are floored
// by minFrames and merged by temporalPatchSize (qwen3-vl shape). Static tpf=1
// isolates the frame-group count.
func TestVideoEstimator_TemporalMergeAndMinFrames(t *testing.T) {
	b := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{
		Frames:         &framesConfig{Mode: videoFramesModeSampled, MinFrames: 4, Sampled: &framesSampledMode{SampleFPS: 2, TemporalPatchSize: 2}},
		TokensPerFrame: &tokensPerFrameConfig{Mode: videoTPFModeStatic, Static: &tokensPerFrameStaticMode{NumTokensPerFrame: 1}},
	}})}
	// 10s: 10*2 = 20 sampled frames, /2 temporal merge = 10 groups.
	long, err := b.produce(videoCtx(videoMetadata{duration: 10}), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	assert.Equal(t, 10, long.Prompts[0].MultiModalFeatures[0].Length)
	// 1s: 2 sampled frames floored to minFrames 4, /2 merge = 2 groups.
	short, err := b.produce(videoCtx(videoMetadata{duration: 1}), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	assert.Equal(t, 2, short.Prompts[0].MultiModalFeatures[0].Length)
}

// TestVideoEstimator_HeaderRespectsMaxVideoTokens asserts the overall cap still
// bounds a count derived from header metadata.
func TestVideoEstimator_HeaderRespectsMaxVideoTokens(t *testing.T) {
	b := estimateBackend{vid: newVideoEstimator(&estimateConfig{Video: &videoEstimateConfig{MaxVideoTokens: 100}})}
	// Uncapped would be 6*75 = 450; capped to 100.
	tp, err := b.produce(videoCtx(videoMetadata{width: 320, height: 240, duration: 3}), chatVideoBody("https://example.com/clip.mp4"))
	require.NoError(t, err)
	assert.Equal(t, 100, tp.Prompts[0].MultiModalFeatures[0].Length)
}

// chatInputAudioBody builds a chat request carrying a single input_audio block.
func chatInputAudioBody(data, format string) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
		{Type: "input_audio", InputAudio: fwkrequest.AudioBlock{Data: data, Format: format}},
	}}}})}
}

// TestEstimateBackend_ChatAudioFeature asserts a chat audio emits a multimodal
// feature with the audio modality and the URL content hash, occupies more than
// one placeholder pseudo-token (weighting), and points within the token stream.
func TestEstimateBackend_ChatAudioFeature(t *testing.T) {
	const url = "https://example.com/speech.wav"
	body := &fwkrequest.InferenceRequestBody{
		ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{
			Role: "user",
			Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
				{Type: "text", Text: "transcribe this"},
				{Type: "audio_url", AudioURL: fwkrequest.AudioURLBlock{URL: url}},
			}},
		}}),
	}
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	f := tp.Prompts[0].MultiModalFeatures[0]
	assert.Equal(t, reqcommon.ModalityAudio, f.Modality)
	assert.Equal(t, strconv.FormatUint(xxhash.Sum64String(url), 16), f.Hash)
	assert.Greater(t, f.Length, 1, "audio length must be > 1 (placeholder weighting)")
	assert.GreaterOrEqual(t, f.Offset, 0)
	tokens := tp.Prompts[0].TokenIDs
	assert.LessOrEqual(t, f.Offset+f.Length, len(tokens), "feature span [%d,%d) outside token stream of len %d", f.Offset, f.Offset+f.Length, len(tokens))
	for i := f.Offset; i < f.Offset+f.Length; i++ {
		assert.Equal(t, uint32(xxhash.Sum64String(url)), tokens[i], "token %d: got %d, want audio placeholder token", i, tokens[i]) //#nosec G115 -- test fixture, xxhash truncated to placeholder token width
	}
}

// TestAudioEstimator_DefaultDuration asserts a clip with no readable payload
// falls back to the default duration, and that the fallback is configurable. A
// clip that does carry a payload takes its duration from it instead; those cases
// live in the WAV and byte-rate tests below.
func TestAudioEstimator_DefaultDuration(t *testing.T) {
	expected := defaultAudioOverheadTokens + int(defaultAudioTokensPerSecond*defaultAudioDuration)

	tp, err := estimateBackend{}.produce(context.Background(), chatAudioURLBody("https://example.com/speech.wav"))
	require.NoError(t, err)
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	assert.Equal(t, expected, tp.Prompts[0].MultiModalFeatures[0].Length, "a clip carried by URL has no payload to measure")

	configured := estimateBackend{aud: newAudioEstimator(&estimateConfig{Audio: &audioEstimateConfig{DefaultDuration: 4}})}
	tp2, err := configured.produce(context.Background(), chatAudioURLBody("https://example.com/speech.wav"))
	require.NoError(t, err)
	require.Len(t, tp2.Prompts[0].MultiModalFeatures, 1)
	assert.Equal(t, defaultAudioOverheadTokens+int(defaultAudioTokensPerSecond*4), tp2.Prompts[0].MultiModalFeatures[0].Length)
}

// TestParseAudioMetadataHeaders covers full, partial, missing, and malformed
// header sets, matching the structure of TestParseVideoMetadataHeaders.
func TestParseAudioMetadataHeaders(t *testing.T) {
	for _, tc := range []struct {
		name    string
		headers map[string]string
		want    audioMetadata
	}{
		{
			name:    "duration present",
			headers: map[string]string{metadata.AudioDurationHeaderKey: "12.5"},
			want:    audioMetadata{duration: 12.5},
		},
		{
			name:    "empty",
			headers: map[string]string{},
			want:    audioMetadata{},
		},
		{
			name:    "malformed value ignored",
			headers: map[string]string{metadata.AudioDurationHeaderKey: "abc"},
			want:    audioMetadata{},
		},
		{
			name:    "byte rate present",
			headers: map[string]string{metadata.AudioBytesPerSecondHeaderKey: "16000"},
			want:    audioMetadata{bytesPerSecond: 16000},
		},
		{
			name: "both present",
			headers: map[string]string{
				metadata.AudioDurationHeaderKey:       "12.5",
				metadata.AudioBytesPerSecondHeaderKey: "16000",
			},
			want: audioMetadata{duration: 12.5, bytesPerSecond: 16000},
		},
		{
			name:    "malformed byte rate ignored",
			headers: map[string]string{metadata.AudioBytesPerSecondHeaderKey: "fast"},
			want:    audioMetadata{},
		},
		{
			name:    "non-positive ignored",
			headers: map[string]string{metadata.AudioDurationHeaderKey: "-1"},
			want:    audioMetadata{},
		},
		{
			name:    "positive infinity ignored",
			headers: map[string]string{metadata.AudioDurationHeaderKey: "+Inf"},
			want:    audioMetadata{},
		},
		{
			name:    "nan ignored",
			headers: map[string]string{metadata.AudioDurationHeaderKey: "NaN"},
			want:    audioMetadata{},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, parseAudioMetadataHeaders(tc.headers))
		})
	}
}

// chatAudioURLBody builds a chat request carrying a single audio_url block, the
// shape of a clip carried by reference rather than by payload.
func chatAudioURLBody(url string) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
		{Type: "audio_url", AudioURL: fwkrequest.AudioURLBlock{URL: url}},
	}}}})}
}

// audioCtx carries audio metadata the way the request headers would.
func audioCtx(a audioMetadata) context.Context {
	return withMMMetadata(context.Background(), mmMetadata{audio: a})
}

// wavBase64 builds a base64 16-bit PCM WAV payload with the given sample rate,
// channel count, and data-chunk length, the shape a client sends in an
// input_audio block. Its byte rate is sampleRate*channels*2, so the duration the
// estimator reads back is dataLen/byteRate.
func wavBase64(sampleRate, channels, dataLen int) string {
	const bitsPerSample = 16
	blockAlign := channels * bitsPerSample / 8
	byteRate := sampleRate * blockAlign
	buf := make([]byte, 0, 44+dataLen)
	put32 := func(v int) { buf = binary.LittleEndian.AppendUint32(buf, uint32(v)) }
	put16 := func(v int) { buf = binary.LittleEndian.AppendUint16(buf, uint16(v)) }
	buf = append(buf, "RIFF"...)
	put32(36 + dataLen)
	buf = append(buf, "WAVE"...)
	buf = append(buf, "fmt "...)
	put32(16) // PCM fmt chunk size
	put16(1)  // PCM
	put16(channels)
	put32(sampleRate)
	put32(byteRate)
	put16(blockAlign)
	put16(bitsPerSample)
	buf = append(buf, "data"...)
	put32(dataLen)
	buf = append(buf, make([]byte, dataLen)...)
	return base64.StdEncoding.EncodeToString(buf)
}

// rawAudioBase64 builds a base64 payload of n bytes that is not a WAV, so the
// estimator falls back to its byte rate.
func rawAudioBase64(n int) string {
	return base64.StdEncoding.EncodeToString(make([]byte, n))
}

// audioTokens is the expected count for a clip of the given length under the
// built-in defaults, spelled out so each case below states its own duration.
func audioTokens(seconds float64) int {
	return defaultAudioOverheadTokens + int(defaultAudioTokensPerSecond*seconds)
}

// TestAudioEstimator_WAVDuration asserts the zero-config estimator reads the
// duration out of a PCM WAV header: 48000 bytes at 32000 B/s is 1.5s.
func TestAudioEstimator_WAVDuration(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), chatInputAudioBody(wavBase64(16000, 1, 48000), "wav"))
	require.NoError(t, err)
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	assert.Equal(t, audioTokens(1.5), tp.Prompts[0].MultiModalFeatures[0].Length)
}

// TestAudioEstimator_WAVDataURL asserts a payload sent as a data URL rather than
// bare base64 resolves to the same duration, so both client shapes agree.
func TestAudioEstimator_WAVDataURL(t *testing.T) {
	clip := wavBase64(16000, 1, 48000) // 1.5s

	bare, err := estimateBackend{}.produce(context.Background(), chatInputAudioBody(clip, "wav"))
	require.NoError(t, err)
	dataURL, err := estimateBackend{}.produce(context.Background(), chatInputAudioBody("data:audio/wav;base64,"+clip, "wav"))
	require.NoError(t, err)

	assert.Equal(t, audioTokens(1.5), bare.Prompts[0].MultiModalFeatures[0].Length)
	assert.Equal(t, bare.Prompts[0].MultiModalFeatures[0].Length, dataURL.Prompts[0].MultiModalFeatures[0].Length)
}

// TestAudioEstimator_WAVByteRateFromHeader asserts the duration comes from the
// byte rate the payload declares, not from an assumed one: the same 176400-byte
// clip is 5.5125s as 16kHz mono and 1s as 44.1kHz 16-bit stereo.
func TestAudioEstimator_WAVByteRateFromHeader(t *testing.T) {
	const dataLen = 176400

	mono, err := estimateBackend{}.produce(context.Background(), chatInputAudioBody(wavBase64(16000, 1, dataLen), "wav"))
	require.NoError(t, err)
	assert.Equal(t, audioTokens(5.5125), mono.Prompts[0].MultiModalFeatures[0].Length, "176400 bytes at 32000 B/s")

	stereo, err := estimateBackend{}.produce(context.Background(), chatInputAudioBody(wavBase64(44100, 2, dataLen), "wav"))
	require.NoError(t, err)
	assert.Equal(t, audioTokens(1), stereo.Prompts[0].MultiModalFeatures[0].Length, "the same bytes at 176400 B/s are one second")
}

// TestAudioEstimator_NonWAVUsesByteRate asserts a payload that is not a WAV is
// converted through the byte rate: 48000 bytes at the default 16000 B/s is 3s.
func TestAudioEstimator_NonWAVUsesByteRate(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), chatInputAudioBody(rawAudioBase64(48000), "mp3"))
	require.NoError(t, err)
	assert.Equal(t, audioTokens(3), tp.Prompts[0].MultiModalFeatures[0].Length)
}

// TestAudioEstimator_DefaultBytesPerSecond asserts the configured default byte
// rate changes the duration read out of a non-WAV payload.
func TestAudioEstimator_DefaultBytesPerSecond(t *testing.T) {
	b := estimateBackend{aud: newAudioEstimator(&estimateConfig{Audio: &audioEstimateConfig{
		DefaultBytesPerSecond: 32000,
	}})}
	tp, err := b.produce(context.Background(), chatInputAudioBody(rawAudioBase64(32000), "mp3"))
	require.NoError(t, err)
	assert.Equal(t, audioTokens(1), tp.Prompts[0].MultiModalFeatures[0].Length, "32000 bytes at 32000 B/s is one second")
}

// TestAudioEstimator_HeaderBytesPerSecondWins asserts the byte rate a request
// declares beats the configured default, so clips of different bitrates in one
// deployment are each measured with their own rate.
func TestAudioEstimator_HeaderBytesPerSecondWins(t *testing.T) {
	b := estimateBackend{aud: newAudioEstimator(&estimateConfig{Audio: &audioEstimateConfig{
		DefaultBytesPerSecond: 32000,
	}})}
	body := chatInputAudioBody(rawAudioBase64(32000), "mp3")

	tp, err := b.produce(withMMMetadata(context.Background(), mmMetadata{audio: audioMetadata{bytesPerSecond: 16000}}), body)
	require.NoError(t, err)
	assert.Equal(t, audioTokens(2), tp.Prompts[0].MultiModalFeatures[0].Length, "32000 bytes at 16000 B/s is two seconds")
}

// TestAudioEstimator_DurationHeaderBeatsByteRate asserts a declared duration
// short-circuits the byte-rate path entirely.
func TestAudioEstimator_DurationHeaderBeatsByteRate(t *testing.T) {
	tp, err := estimateBackend{}.produce(
		withMMMetadata(context.Background(), mmMetadata{audio: audioMetadata{duration: 5, bytesPerSecond: 1}}),
		chatInputAudioBody(rawAudioBase64(32000), "mp3"))
	require.NoError(t, err)
	assert.Equal(t, audioTokens(5), tp.Prompts[0].MultiModalFeatures[0].Length)
}

// TestAudioEstimateConfig_FlatShape checks the audio fields load directly under
// estimate.audio and the old dynamic block is rejected.
func TestAudioEstimateConfig_FlatShape(t *testing.T) {
	handle := plugin.NewEppHandle(context.Background(), nil)
	p, err := PluginFactory("estimate", plugin.StrictDecoder(json.RawMessage(
		`{"estimate":{"audio":{"tokensPerSecond":25,"overheadTokens":2,"defaultBytesPerSecond":32000,"defaultDuration":5,"maxAudioTokens":750}}}`)), handle)
	require.NoError(t, err)
	assert.Equal(t,
		audioEstimator{tokensPerSec: 25, overheadTokens: 2, defBytesPerSec: 32000, defDuration: 5, maxTokens: 750},
		p.(*Plugin).backend.(estimateBackend).aud)

	_, err = PluginFactory("estimate", plugin.StrictDecoder(json.RawMessage(
		`{"estimate":{"audio":{"dynamic":{"tokensPerSecond":25}}}}`)), handle)
	require.ErrorContains(t, err, `unknown field "dynamic"`)
}

// TestAudioEstimator_MaxAudioTokens asserts the cap bounds the tower's tokens for
// a long clip, the way maxVideoTokens bounds a long video, with the overhead
// added on top, as models add their markers outside their own limit.
func TestAudioEstimator_MaxAudioTokens(t *testing.T) {
	b := estimateBackend{aud: newAudioEstimator(&estimateConfig{Audio: &audioEstimateConfig{MaxAudioTokens: 10}})}
	tp, err := b.produce(context.Background(), chatInputAudioBody(wavBase64(16000, 1, 48000), "wav"))
	require.NoError(t, err)
	assert.Equal(t, 10+defaultAudioOverheadTokens, tp.Prompts[0].MultiModalFeatures[0].Length, "uncapped this clip is %d", audioTokens(1.5))
}

// TestAudioEstimator_HeaderDurationOverridesPayload asserts a header-provided
// duration wins over the duration the payload itself declares.
func TestAudioEstimator_HeaderDurationOverridesPayload(t *testing.T) {
	body := chatInputAudioBody(wavBase64(16000, 1, 48000), "wav")

	withMeta, err := estimateBackend{}.produce(audioCtx(audioMetadata{duration: 30}), body)
	require.NoError(t, err)
	assert.Equal(t, audioTokens(30), withMeta.Prompts[0].MultiModalFeatures[0].Length)

	fromPayload, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	assert.Equal(t, audioTokens(1.5), fromPayload.Prompts[0].MultiModalFeatures[0].Length, "the header must win over the payload")
}

// TestAudioEstimator_MalformedPayloadStillCounts asserts a truncated or
// non-decodable payload yields a positive count rather than zero weight.
func TestAudioEstimator_MalformedPayloadStillCounts(t *testing.T) {
	for _, tc := range []struct{ name, data string }{
		{"not base64", "!!!!not-base64!!!!"},
		{"riff without fmt", base64.StdEncoding.EncodeToString([]byte("RIFF????WAVEjunkjunk"))},
		{"truncated header", base64.StdEncoding.EncodeToString([]byte("RIFF"))},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tp, err := estimateBackend{}.produce(context.Background(), chatInputAudioBody(tc.data, "wav"))
			require.NoError(t, err)
			assert.GreaterOrEqual(t, tp.Prompts[0].MultiModalFeatures[0].Length, 1)
		})
	}
}

// TestAudioEstimator_Qwen3OmniAndGemma4 asserts the two model shapes the issue
// calls out are reachable by configuration alone. Both are dynamic mode and
// differ only in rate: gemma4's mel front end takes 20ms frames at a 10ms hop
// through two stride-2 convolutions, a token per 40ms, while Qwen3-Omni's
// encoder turns each 1s chunk into 13 tokens. Qwen3-VL has no audio tower, so
// Qwen3-Omni is the audio member of that family. Both wrap a clip in begin/end
// markers, which is the per-clip overhead of 2.
func TestAudioEstimator_Qwen3OmniAndGemma4(t *testing.T) {
	clip := wavBase64(16000, 1, 96000) // 96000 bytes at 32000 B/s is 3s

	gemma4 := estimateBackend{aud: newAudioEstimator(&estimateConfig{Audio: &audioEstimateConfig{
		TokensPerSecond: 25,
		OverheadTokens:  2,
		MaxAudioTokens:  100000,
	}})}
	tp, err := gemma4.produce(context.Background(), chatInputAudioBody(clip, "wav"))
	require.NoError(t, err)
	assert.Equal(t, 3*25+2, tp.Prompts[0].MultiModalFeatures[0].Length, "gemma4-shaped audio length")

	qwen3omni := estimateBackend{aud: newAudioEstimator(&estimateConfig{Audio: &audioEstimateConfig{
		TokensPerSecond: 13,
		OverheadTokens:  2,
	}})}
	tp, err = qwen3omni.produce(context.Background(), chatInputAudioBody(clip, "wav"))
	require.NoError(t, err)
	assert.Equal(t, 3*13+2, tp.Prompts[0].MultiModalFeatures[0].Length, "qwen3omni-shaped audio length")
}

// transcriptionsBody builds a request body carrying an uploaded audio file part,
// the shape the openai parser produces for /v1/audio/transcriptions.
func transcriptionsBody(prompt string, media fwkrequest.UploadedMedia) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{Transcriptions: &fwkrequest.TranscriptionRequest{
		Prompt: prompt,
		Audio:  media,
	}}
}

// uploadedWAV returns the UploadedMedia the parser captures for a WAV file
// part. Head carries the same leading bytes the parser retains.
func uploadedWAV(t *testing.T, sampleRate, channels, dataLen int) fwkrequest.UploadedMedia {
	t.Helper()
	raw, err := base64.StdEncoding.DecodeString(wavBase64(sampleRate, channels, dataLen))
	require.NoError(t, err)
	head := raw
	if len(head) > fwkrequest.UploadedMediaHeadBytes {
		head = head[:fwkrequest.UploadedMediaHeadBytes]
	}
	return fwkrequest.UploadedMedia{ContentType: "audio/wav", SizeBytes: int64(len(raw)), Head: head, Hash: xxhash.Sum64(raw)}
}

// TestTranscriptionsEstimator_WAVDuration asserts an uploaded WAV file part
// resolves to its exact duration: 48000 data bytes at 32000 B/s is 1.5s. The
// feature mirrors the chat audio representation: hash, offset behind the
// conditioning text, and placeholder span counted in the request's tokens.
func TestTranscriptionsEstimator_WAVDuration(t *testing.T) {
	media := uploadedWAV(t, 16000, 1, 48000)
	tp, err := estimateBackend{}.produce(context.Background(), transcriptionsBody("hint", media))
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	features := tp.Prompts[0].MultiModalFeatures
	require.Len(t, features, 1)
	assert.Equal(t, reqcommon.ModalityAudio, features[0].Modality)
	assert.Equal(t, audioTokens(1.5), features[0].Length)
	assert.Equal(t, strconv.FormatUint(media.Hash, 16), features[0].Hash)
	assert.Equal(t, len(referencePack([]byte("hint"))), features[0].Offset)
	assert.Equal(t, features[0].Offset+features[0].Length, tp.TokenCount())
}

// TestTranscriptionsEstimator_Hotwords asserts hotwords contribute input text
// ahead of the audio placeholder, as the engine includes them in the ASR prompt.
func TestTranscriptionsEstimator_Hotwords(t *testing.T) {
	media := uploadedWAV(t, 16000, 1, 48000)
	body := transcriptionsBody("hint", media)
	body.Transcriptions.Hotwords = "llm-d router"
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)

	features := tp.Prompts[0].MultiModalFeatures
	require.Len(t, features, 1)
	assert.Equal(t, len(referencePack([]byte("hint\nllm-d router"))), features[0].Offset)
}

// TestTranscriptionsEstimator_NonWAVUsesByteRate asserts an uploaded file that
// is not a WAV converts through the byte rate: 48000 bytes at the default
// 16000 B/s is 3s.
func TestTranscriptionsEstimator_NonWAVUsesByteRate(t *testing.T) {
	media := fwkrequest.UploadedMedia{ContentType: "audio/mpeg", SizeBytes: 48000, Head: []byte("ID3 not a riff header")}
	tp, err := estimateBackend{}.produce(context.Background(), transcriptionsBody("", media))
	require.NoError(t, err)
	assert.Equal(t, audioTokens(3), tp.Prompts[0].MultiModalFeatures[0].Length)
}

// TestTranscriptionsEstimator_DurationHeaderWins asserts a header-declared
// duration beats the payload-derived one.
func TestTranscriptionsEstimator_DurationHeaderWins(t *testing.T) {
	media := fwkrequest.UploadedMedia{ContentType: "audio/mpeg", SizeBytes: 480000}
	tp, err := estimateBackend{}.produce(audioCtx(audioMetadata{duration: 5}), transcriptionsBody("", media))
	require.NoError(t, err)
	assert.Equal(t, audioTokens(5), tp.Prompts[0].MultiModalFeatures[0].Length)
}

// TestTranscriptionsEstimator_NoFilePart asserts a form without a file part
// still carries the default-duration weight rather than zero.
func TestTranscriptionsEstimator_NoFilePart(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), transcriptionsBody("", fwkrequest.UploadedMedia{}))
	require.NoError(t, err)
	assert.Equal(t, audioTokens(defaultAudioDuration), tp.Prompts[0].MultiModalFeatures[0].Length)
}

// TestEstimateBackend_ChatAudioWeightingDistinct asserts two clips of different
// length produce different token streams, so audio weighting reaches the
// locality keys instead of collapsing to one placeholder.
func TestEstimateBackend_ChatAudioWeightingDistinct(t *testing.T) {
	short, err := estimateBackend{}.produce(context.Background(), chatInputAudioBody(wavBase64(16000, 1, 32000), "wav"))
	require.NoError(t, err)
	long, err := estimateBackend{}.produce(context.Background(), chatInputAudioBody(wavBase64(16000, 1, 128000), "wav"))
	require.NoError(t, err)

	assert.Equal(t, audioTokens(1), short.Prompts[0].MultiModalFeatures[0].Length, "1s clip")
	assert.Equal(t, audioTokens(4), long.Prompts[0].MultiModalFeatures[0].Length, "4s clip")
	assert.NotEqual(t, len(short.Prompts[0].TokenIDs), len(long.Prompts[0].TokenIDs), "clip length must change the token stream")
}

// TestEstimateBackend_MessagesImageFeature asserts an Anthropic messages image
// emits a multimodal feature with image modality, a content-derived hash, and
// span inside the token stream. The base64 source must hash by its raw payload.
func TestEstimateBackend_MessagesImageFeature(t *testing.T) {
	body := &fwkrequest.InferenceRequestBody{
		Messages: (&fwkrequest.MessagesRequest{}).WithMessages([]fwkrequest.AnthropicMessage{{
			Role: "user",
			Content: fwkrequest.AnthropicContent{Structured: []fwkrequest.AnthropicContentBlock{
				{Type: "text", Text: "describe this"},
				{Type: "image", Source: imageSource(fwkrequest.AnthropicImageSource{
					Type: "base64", MediaType: "image/png", Data: pngBase64Raw,
				})},
			}},
		}}),
	}
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	f := tp.Prompts[0].MultiModalFeatures[0]
	assert.Equal(t, reqcommon.ModalityImage, f.Modality)
	assert.Equal(t, strconv.FormatUint(xxhash.Sum64String(pngBase64Raw), 16), f.Hash, "base64 source must hash by its raw payload")
	assert.Greater(t, f.Length, 1, "image length must be > 1 (placeholder weighting)")
	assert.GreaterOrEqual(t, f.Offset, 0)
	assert.LessOrEqual(t, f.Offset+f.Length, tp.TokenCount(), "feature span [%d,%d) outside token stream of len %d", f.Offset, f.Offset+f.Length, tp.TokenCount())
}

// TestEstimateBackend_MessagesURLImageKey asserts a url-typed source is hashed
// by its URL unchanged (no synthesized data-URL prefix).
func TestEstimateBackend_MessagesURLImageKey(t *testing.T) {
	const url = "https://example.com/a.png"
	body := &fwkrequest.InferenceRequestBody{
		Messages: (&fwkrequest.MessagesRequest{}).WithMessages([]fwkrequest.AnthropicMessage{{
			Role: "user",
			Content: fwkrequest.AnthropicContent{Structured: []fwkrequest.AnthropicContentBlock{
				{Type: "image", Source: imageSource(fwkrequest.AnthropicImageSource{Type: "url", URL: url})},
			}},
		}}),
	}
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	assert.Equal(t, strconv.FormatUint(xxhash.Sum64String(url), 16), tp.Prompts[0].MultiModalFeatures[0].Hash)
}

// TestEstimateBackend_MessagesDeterministic asserts identical requests produce
// identical tokens and that changing the system prompt changes the stream.
// CacheSalt is intentionally NOT tested -- the approximateprefix layer mixes it
// into the seed, not this estimator.
func TestEstimateBackend_MessagesDeterministic(t *testing.T) {
	build := func(system, userText string) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{Messages: (&fwkrequest.MessagesRequest{}).
			WithSystem(fwkrequest.AnthropicContent{Raw: system}).
			WithMessages([]fwkrequest.AnthropicMessage{
				{Role: "user", Content: fwkrequest.AnthropicContent{Raw: userText}},
			})}
	}
	a, err := estimateBackend{}.produce(context.Background(), build("you are helpful", "hello world"))
	require.NoError(t, err)
	b, err := estimateBackend{}.produce(context.Background(), build("you are helpful", "hello world"))
	require.NoError(t, err)
	assert.Equal(t, hashTokens(a.Prompts[0].TokenIDs), hashTokens(b.Prompts[0].TokenIDs), "identical messages requests produced different tokens")
	c, err := estimateBackend{}.produce(context.Background(), build("you are concise", "hello world"))
	require.NoError(t, err)
	assert.NotEqual(t, hashTokens(a.Prompts[0].TokenIDs), hashTokens(c.Prompts[0].TokenIDs), "different system prompts produced identical tokens")
}

// vLLM drops the billing line from system text and keeps it elsewhere, so the
// estimated prompt does the same.
func TestEstimateBackend_BillingLine(t *testing.T) {
	const line = "x-anthropic-billing-header: cch=1;"
	chat := func(role string, content fwkrequest.Content) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{
			{Role: role, Content: content}, {Role: "user", Content: fwkrequest.Content{Raw: "hi"}},
		})}
	}
	messages := func(system fwkrequest.AnthropicContent, inline string) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{Messages: (&fwkrequest.MessagesRequest{}).WithSystem(system).WithMessages([]fwkrequest.AnthropicMessage{
			{Role: "system", Content: fwkrequest.AnthropicContent{Raw: inline}}, {Role: "user", Content: fwkrequest.AnthropicContent{Raw: "hi"}},
		})}
	}
	responses := func(instructions any, role string, content any) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{Responses: (&fwkrequest.ResponsesRequest{}).WithInstructions(instructions).WithInput([]any{
			map[string]any{"role": role, "content": content}, map[string]any{"role": "user", "content": "hi"},
		})}
	}
	for _, tt := range []struct {
		name string
		body *fwkrequest.InferenceRequestBody
		want string
	}{
		{"chat_string", chat("system", fwkrequest.Content{Raw: line + "\nsys"}), "systemsysuserhi"},
		{"chat_line_part", chat("system", fwkrequest.Content{Structured: []fwkrequest.ContentBlock{{Type: "text", Text: line}, {Type: "text", Text: "sys"}}}), "systemsysuserhi"},
		{"chat_line_and_text_part", chat("system", fwkrequest.Content{Structured: []fwkrequest.ContentBlock{{Type: "text", Text: line + "\nsys"}}}), "systemsysuserhi"},
		{"chat_line_only", chat("system", fwkrequest.Content{Raw: line}), "systemuserhi"},
		{"chat_user_keeps_line", chat("user", fwkrequest.Content{Raw: line}), "user" + line + "userhi"},
		{"messages_string", messages(fwkrequest.AnthropicContent{Raw: line + "\nsys"}, "more"), "syssystemmoreuserhi"},
		{"messages_line_block", messages(fwkrequest.AnthropicContent{Structured: []fwkrequest.AnthropicContentBlock{{Type: "text", Text: line}, {Type: "text", Text: "sys"}}}, "more"), "syssystemmoreuserhi"},
		{"messages_line_and_text_block", messages(fwkrequest.AnthropicContent{Structured: []fwkrequest.AnthropicContentBlock{{Type: "text", Text: line + "\nsys"}}}, "more"), "syssystemmoreuserhi"},
		{"messages_inline_system", messages(fwkrequest.AnthropicContent{Raw: "sys"}, line+"\nmore"), "syssystemmoreuserhi"},
		{"responses_instructions", responses(line+"\nsys", "user", "hey"), "sysuserheyuserhi"},
		{"responses_string", responses(nil, "system", line+"\nsys"), "systemsysuserhi"},
		{"responses_part", responses(nil, "system", []any{map[string]any{"type": "input_text", "text": line + "\nsys"}}), "systemsysuserhi"},
		{"responses_developer_keeps_line", responses(nil, "developer", line), "developer" + line + "userhi"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tp, err := estimateBackend{}.produce(context.Background(), tt.body)
			require.NoError(t, err)
			assert.Equal(t, PackString(tt.want), tp.Prompts[0].TokenIDs)
		})
	}
}

// TestEstimateBackend_ChatToolsBeforeSystem asserts the tools list is emitted
// before the system message, so requests sharing tools but differing in system
// share their leading tokens.
func TestEstimateBackend_ChatToolsBeforeSystem(t *testing.T) {
	tools := []json.RawMessage{json.RawMessage(`{"name":"search_for_long_enough_byte_segment_for_this_ordering_test"}`)}
	toolsJSON, err := json.Marshal(tools)
	require.NoError(t, err)
	// -1 skips the token straddling the tools/system byte boundary.
	sharedTokens := len(toolsJSON)/fwkrequest.BytesPerToken - 1
	chat := func(systemContent string) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
			Tools: tools,
		}).WithMessages([]fwkrequest.Message{
			{Role: "system", Content: fwkrequest.Content{Raw: systemContent}},
			{Role: "user", Content: fwkrequest.Content{Raw: "hi"}},
		})}
	}
	a, err := estimateBackend{}.produce(context.Background(), chat("you are a helpful assistant"))
	require.NoError(t, err)
	b, err := estimateBackend{}.produce(context.Background(), chat("you are a concise assistant"))
	require.NoError(t, err)
	require.NotEqual(t, hashTokens(a.Prompts[0].TokenIDs), hashTokens(b.Prompts[0].TokenIDs), "streams identical, system was not applied")
	for i := 0; i < sharedTokens; i++ {
		assert.Equal(t, a.Prompts[0].TokenIDs[i], b.Prompts[0].TokenIDs[i], "token %d differs: tools should seed the prefix before system", i)
	}
}

// TestEstimateBackend_MessagesToolsBeforeSystem is the /v1/messages analog of
// TestEstimateBackend_ChatToolsBeforeSystem.
func TestEstimateBackend_MessagesToolsBeforeSystem(t *testing.T) {
	tools := []fwkrequest.AnthropicTool{{
		Name:        "search_for_long_enough_byte_segment_for_this_ordering_test",
		Description: "ensures stable byte length",
		InputSchema: json.RawMessage(`{"type": "object"}`),
	}}
	toolsJSON, err := json.Marshal(tools)
	require.NoError(t, err)
	// -1 skips the token straddling the tools/system byte boundary.
	sharedTokens := len(toolsJSON)/fwkrequest.BytesPerToken - 1
	build := func(systemContent string) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{Messages: (&fwkrequest.MessagesRequest{}).
			WithSystem(fwkrequest.AnthropicContent{Raw: systemContent}).
			WithTools(tools).
			WithMessages([]fwkrequest.AnthropicMessage{
				{Role: "user", Content: fwkrequest.AnthropicContent{Raw: "hi"}},
			})}
	}
	a, err := estimateBackend{}.produce(context.Background(), build("you are a helpful assistant"))
	require.NoError(t, err)
	b, err := estimateBackend{}.produce(context.Background(), build("you are a concise assistant"))
	require.NoError(t, err)
	require.NotEqual(t, hashTokens(a.Prompts[0].TokenIDs), hashTokens(b.Prompts[0].TokenIDs), "streams identical, system was not applied")
	for i := 0; i < sharedTokens; i++ {
		assert.Equal(t, a.Prompts[0].TokenIDs[i], b.Prompts[0].TokenIDs[i], "token %d differs: tools should seed the prefix before system", i)
	}
}

// TestEstimateBackend_ChatToolsAffectPrefix asserts the tools list participates
// in the prefix stream so distinct tool sets do not collide on the same key.
func TestEstimateBackend_ChatToolsAffectPrefix(t *testing.T) {
	chat := func(tools []json.RawMessage) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
			Tools: tools,
		}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hello world"}}})}
	}
	noTools, err := estimateBackend{}.produce(context.Background(), chat(nil))
	require.NoError(t, err)
	weather := []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"get_weather"}}`)}
	withTools, err := estimateBackend{}.produce(context.Background(), chat(weather))
	require.NoError(t, err)
	assert.NotEqual(t, hashTokens(noTools.Prompts[0].TokenIDs), hashTokens(withTools.Prompts[0].TokenIDs), "tools list was ignored by the prefix estimator")
	stock := []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"get_stock_price"}}`)}
	otherTools, err := estimateBackend{}.produce(context.Background(), chat(stock))
	require.NoError(t, err)
	assert.NotEqual(t, hashTokens(withTools.Prompts[0].TokenIDs), hashTokens(otherTools.Prompts[0].TokenIDs), "different tools lists produced identical tokens")
}

// TestEstimateBackend_ChatToolsCompaction checks that raw chat tools stream as
// a compacted JSON array without changing string content or escaping HTML chars.
func TestEstimateBackend_ChatToolsCompaction(t *testing.T) {
	cases := []struct {
		name  string
		tools []json.RawMessage
		want  string
	}{
		{
			name:  "compact_object",
			tools: []json.RawMessage{json.RawMessage(`{"type":"function","name":"get_weather"}`)},
			want:  `[{"type":"function","name":"get_weather"}]`,
		},
		{
			name:  "pretty_whitespace",
			tools: []json.RawMessage{json.RawMessage(" \t{\r\n  \"a\" : [ 1 , 2 ] ,\n  \"b\" : true\r\n} ")},
			want:  `[{"a":[1,2],"b":true}]`,
		},
		{
			name:  "whitespace_inside_strings",
			tools: []json.RawMessage{json.RawMessage(`{"desc": "keep   spaces \t and \n escapes"}`)},
			want:  `[{"desc":"keep   spaces \t and \n escapes"}]`,
		},
		{
			name:  "escaped_quotes_and_backslashes",
			tools: []json.RawMessage{json.RawMessage(`{"a": "\" ", "b": "\\" , "c": "\\\" ", "d": ""}`)},
			want:  `[{"a":"\" ","b":"\\","c":"\\\" ","d":""}]`,
		},
		{
			name:  "html_chars_and_unicode",
			tools: []json.RawMessage{json.RawMessage("{\"expr\": \"x < y & z > w\", \"sep\": \"\u2028\u2029\", \"cjk\": \"路由\"}")},
			want:  "[{\"expr\":\"x < y & z > w\",\"sep\":\"\u2028\u2029\",\"cjk\":\"路由\"}]",
		},
		{
			name:  "nil_and_null_elements",
			tools: []json.RawMessage{nil, json.RawMessage(" null \n"), json.RawMessage(`{ "k" : 1 }`)},
			want:  `[null,null,{"k":1}]`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
				Tools: tc.tools,
			}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hi"}}})}
			tp, err := estimateBackend{}.produce(context.Background(), body)
			require.NoError(t, err)
			require.Len(t, tp.Prompts, 1)
			assert.Equal(t, referencePack([]byte(tc.want+"userhi")), tp.Prompts[0].TokenIDs)
		})
	}
}

// TestEstimateBackend_ChatToolsInvalidRollback checks that an invalid raw chat
// tool discards the whole tools array without leaking partial prefix bytes.
func TestEstimateBackend_ChatToolsInvalidRollback(t *testing.T) {
	noToolsBody := &fwkrequest.InferenceRequestBody{
		ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hello world"}}}),
	}
	noTools, err := estimateBackend{}.produce(context.Background(), noToolsBody)
	require.NoError(t, err)

	cases := []struct {
		name  string
		tools []json.RawMessage
	}{
		{name: "empty_element", tools: []json.RawMessage{json.RawMessage(`{"a":1}`), json.RawMessage("")}},
		{name: "whitespace_element", tools: []json.RawMessage{json.RawMessage(`{"a":1}`), json.RawMessage(" \t\r\n ")}},
		{name: "unterminated_string", tools: []json.RawMessage{json.RawMessage(`{"a":1}`), json.RawMessage(`{"a":"open`)}},
		{name: "trailing_escaped_quote", tools: []json.RawMessage{json.RawMessage(`{"a":1}`), json.RawMessage(`{"a":"\"`)}},
		{name: "bare_quote", tools: []json.RawMessage{json.RawMessage(`"`)}},
		{name: "quote_backslash", tools: []json.RawMessage{json.RawMessage(`"\`)}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			withMsg, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
					Tools: tc.tools,
				}).WithMessages(noToolsBody.ChatCompletions.Messages()),
			})
			require.NoError(t, err)
			assert.Equal(t, noTools.Prompts[0].TokenIDs, withMsg.Prompts[0].TokenIDs)

			emptyMsg, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
				ChatCompletions: &fwkrequest.ChatCompletionsRequest{Tools: tc.tools},
			})
			require.NoError(t, err)
			assert.Nil(t, emptyMsg.Prompts[0].TokenIDs)
		})
	}
}

// TestTokenPacker_WriteCompactJSONArrayRestoresPrefix checks that a failed
// array write restores p.out, p.n, and the partial p.tail bytes of a prefix
// whose length is not a multiple of BytesPerToken.
func TestTokenPacker_WriteCompactJSONArrayRestoresPrefix(t *testing.T) {
	var p tokenPacker
	p.WriteString("prefix")
	assert.False(t, p.writeCompactJSONArray([]json.RawMessage{json.RawMessage(`{"a":1}`), json.RawMessage(`{"b":"open`)}))
	assert.Equal(t, referencePack([]byte("prefix")), p.Finish())
}

// TestEstimateBackend_ChatToolCallsObjectArgsNoExtraAllocs verifies that
// tool calls with object arguments add no heap allocations beyond a text-only
// chat request: the arguments stream through writeCompactJSON instead of a
// json.Marshal copy per call.
func TestEstimateBackend_ChatToolCallsObjectArgsNoExtraAllocs(t *testing.T) {
	text := strings.Repeat("hello world ", 128)
	baseBody := &fwkrequest.InferenceRequestBody{
		ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: text}}}),
	}
	compact := make([]json.RawMessage, 8)
	pretty := make([]json.RawMessage, 8)
	for i := range compact {
		name := "call_" + strconv.Itoa(i)
		compact[i] = json.RawMessage(`{"id":"` + name + `","type":"function","function":{"name":"get_weather","arguments":{"city":"Zurich","unit":"celsius","forecast":[{"day":1,"high":18.5,"low":9.5}],"note":"keeps <b>& literal"}}}`)
		var out bytes.Buffer
		if err := json.Indent(&out, compact[i], "", "    "); err != nil {
			t.Fatal(err)
		}
		pretty[i] = out.Bytes()
	}
	baseAllocs := testing.AllocsPerRun(50, func() {
		_, _ = estimateBackend{}.produce(context.Background(), baseBody)
	})
	for _, tc := range []struct {
		name  string
		calls []json.RawMessage
	}{
		{name: "compact", calls: compact},
		{name: "pretty", calls: pretty},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := make([]json.RawMessage, len(tc.calls))
			copy(calls, tc.calls)
			body := &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).
				WithMessages([]fwkrequest.Message{
					{Role: "user", Content: fwkrequest.Content{Raw: text}},
					{Role: "assistant", ToolCalls: calls},
				})}
			got := testing.AllocsPerRun(50, func() {
				_, _ = estimateBackend{}.produce(context.Background(), body)
			})
			assert.Equal(t, baseAllocs, got, "object tool-call arguments must not allocate")
		})
	}
}

// TestEstimateBackend_ChatToolsNoExtraAllocs verifies that streaming raw chat
// tools adds no heap allocations beyond a text-only chat request.
func TestEstimateBackend_ChatToolsNoExtraAllocs(t *testing.T) {
	text := strings.Repeat("hello world ", 128)
	baseBody := &fwkrequest.InferenceRequestBody{
		ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: text}}}),
	}
	compact := make([]json.RawMessage, 20)
	pretty := make([]json.RawMessage, 20)
	for i := range 20 {
		compact[i] = json.RawMessage(`{"type":"function","function":{"name":"tool_` + strconv.Itoa(i) + `","description":"fetch records"}}`)
		pretty[i] = json.RawMessage("{\n  \"type\": \"function\",\n  \"function\": {\n    \"name\": \"tool_" + strconv.Itoa(i) + "\",\n    \"description\": \"fetch records\"\n  }\n}")
	}
	baseAllocs := testing.AllocsPerRun(50, func() {
		_, _ = estimateBackend{}.produce(context.Background(), baseBody)
	})
	for _, tc := range []struct {
		name  string
		tools []json.RawMessage
	}{
		{name: "compact", tools: compact},
		{name: "pretty", tools: pretty},
		{name: "nil_elements", tools: make([]json.RawMessage, 1000)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := &fwkrequest.InferenceRequestBody{ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
				Tools: tc.tools,
			}).WithMessages(baseBody.ChatCompletions.Messages())}
			got := testing.AllocsPerRun(50, func() {
				_, _ = estimateBackend{}.produce(context.Background(), body)
			})
			assert.Equal(t, baseAllocs, got)
		})
	}
}

// TestResponses_OneAllocation verifies that a Responses request with pretty raw
// tools, string instructions, and a non-empty string input packs into one
// allocation of the token buffer.
func TestResponses_OneAllocation(t *testing.T) {
	var prettyResp bytes.Buffer
	prettyResp.WriteByte('[')
	for i := range 20 {
		if i > 0 {
			prettyResp.WriteString(",\n")
		}
		prettyResp.WriteString("{\n  \"type\": \"function\",\n  \"function\": {\n    \"name\": \"tool_" + strconv.Itoa(i) + "\",\n    \"description\": \"fetch records\"\n  }\n}")
	}
	prettyResp.WriteByte(']')
	var compactResp bytes.Buffer
	require.NoError(t, json.Compact(&compactResp, prettyResp.Bytes()))

	const instructions = "you are a helpful assistant"
	input := strings.Repeat("hello world ", 1024)
	for _, tc := range []struct {
		name         string
		instructions string
	}{
		{name: "input_only"},
		{name: "with_instructions", instructions: instructions},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resp := (&fwkrequest.ResponsesRequest{
				Tools: prettyResp.Bytes(),
			}).WithInput(input)
			if tc.instructions != "" {
				resp.WithInstructions(tc.instructions)
			}
			allocs := testing.AllocsPerRun(50, func() {
				var p tokenPacker
				_ = (estimateBackend{}).responses(&p, resp)
				packedSink = p.Finish()
			})
			got := packedSink
			wantBytes := len(prettyResp.Bytes()) + len(tc.instructions) + len(input)
			assert.Equal(t, sizeBaseline(wantBytes), allocs,
				"responses with tools and string input must pack in one allocation")
			want := compactResp.String() + tc.instructions + input
			assert.Equal(t, referencePack([]byte(want)), got)
		})
	}
}

// TestEstimateBackend_MessagesToolsAffectPrefix is the /v1/messages analog of
// TestEstimateBackend_ChatToolsAffectPrefix.
func TestEstimateBackend_MessagesToolsAffectPrefix(t *testing.T) {
	build := func(tools []fwkrequest.AnthropicTool) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{Messages: (&fwkrequest.MessagesRequest{}).WithTools(tools).WithMessages([]fwkrequest.AnthropicMessage{
			{Role: "user", Content: fwkrequest.AnthropicContent{Raw: "hello world"}},
		})}
	}
	noTools, err := estimateBackend{}.produce(context.Background(), build(nil))
	require.NoError(t, err)
	withTools, err := estimateBackend{}.produce(context.Background(), build([]fwkrequest.AnthropicTool{{
		Name:        "get_weather",
		Description: "Get the current weather",
	}}))
	require.NoError(t, err)
	assert.NotEqual(t, hashTokens(noTools.Prompts[0].TokenIDs), hashTokens(withTools.Prompts[0].TokenIDs), "tools list was ignored by the messages prefix estimator")
	otherTools, err := estimateBackend{}.produce(context.Background(), build([]fwkrequest.AnthropicTool{{
		Name:        "get_stock_price",
		Description: "Get a stock price",
	}}))
	require.NoError(t, err)
	assert.NotEqual(t, hashTokens(withTools.Prompts[0].TokenIDs), hashTokens(otherTools.Prompts[0].TokenIDs), "different tools lists produced identical tokens")
}

// TestEstimateBackend_MessagesRawTools asserts that raw tools pack like the
// decoded ones: the fields of a definition in a fixed order, without the ones
// that are no part of the prompt.
func TestEstimateBackend_MessagesRawTools(t *testing.T) {
	for _, tc := range []struct {
		name  string
		tools string
		want  string
	}{
		{
			name:  "compact",
			tools: `[{"name":"f","description":"d","input_schema":{"type":"object"}},{"name":"g","strict":false}]`,
			want:  `[{"name":"f","description":"d","input_schema":{"type":"object"}},{"name":"g","strict":false}]`,
		},
		{
			name:  "cache_breakpoint_and_type",
			tools: `[{"type":"custom","name":"f","input_schema":{},"cache_control":{"type":"ephemeral"}}]`,
			want:  `[{"name":"f","input_schema":{}}]`,
		},
		{
			name:  "spaces_and_another_field_order",
			tools: " [ { \"defer_loading\" : true, \"input_schema\": {\n  \"b\": 1, \"a\": [1, 2]\n}, \"name\": \"f\" } ] ",
			want:  `[{"name":"f","input_schema":{"b":1,"a":[1,2]},"defer_loading":true}]`,
		},
		{
			name:  "literal_html",
			tools: `[{"name":"f","description":"a < b & c"}]`,
			want:  `[{"name":"f","description":"a < b & c"}]`,
		},
		{
			name:  "null_and_empty_fields",
			tools: `[{"name":"f","description":"","strict":null}]`,
			want:  `[{"name":"f"}]`,
		},
		{
			name:  "no_known_field",
			tools: `[{"type":"custom"}]`,
			want:  `[{}]`,
		},
		{
			name:  "null_element_is_decoded",
			tools: `[{"name":"f"},null]`,
			want:  `[{"name":"f"},{"name":""}]`,
		},
		{
			name:  "empty_array",
			tools: `[]`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := producedTokenIDs(t, &fwkrequest.InferenceRequestBody{
				Messages: (&fwkrequest.MessagesRequest{}).WithRawTools(json.RawMessage(tc.tools)).WithMessages([]fwkrequest.AnthropicMessage{
					{Role: "user", Content: fwkrequest.AnthropicContent{Raw: "hi"}},
				}),
			})
			require.Equal(t, referencePack([]byte(tc.want+"userhi")), got)
		})
	}
}

// TestEstimateBackend_NonChatNoFeatures asserts non-chat protocols carry no
// multimodal features.
func TestEstimateBackend_NonChatNoFeatures(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: "hello"}},
	})
	require.NoError(t, err)
	assert.Nil(t, tp.Prompts[0].MultiModalFeatures, "non-chat features should be nil")
}

// TestEstimateBackend_MultiStringCompletionsPopulatesPrompts asserts that a
// multi-string completions prompt estimates each string independently and
// populates Prompts.
func TestEstimateBackend_MultiStringCompletionsPopulatesPrompts(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Completions: &fwkrequest.CompletionsRequest{
			Prompt: fwkrequest.Prompt{Strings: []string{"hello world", "foo bar"}},
		},
	})
	if err != nil {
		t.Fatalf("produce: %v", err)
	}
	if len(tp.Prompts) != 2 {
		t.Fatalf("Prompts: got %d prompts, want 2", len(tp.Prompts))
	}
	if tp.TokenCount() != len(tp.Prompts[0].TokenIDs)+len(tp.Prompts[1].TokenIDs) {
		t.Errorf("flat TokenIDs length %d != sum of per-prompt lengths %d+%d",
			tp.TokenCount(), len(tp.Prompts[0].TokenIDs), len(tp.Prompts[1].TokenIDs))
	}
}

// TestEstimateBackend_SingleStringCompletionsSetsPrompts asserts that a
// single-element string array uses a length-1 Prompts slice.
func TestEstimateBackend_SingleStringCompletionsSetsPrompts(t *testing.T) {
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{
		Completions: &fwkrequest.CompletionsRequest{
			Prompt: fwkrequest.Prompt{Strings: []string{"hello world"}},
		},
	})
	if err != nil {
		t.Fatalf("produce: %v", err)
	}
	if len(tp.Prompts) != 1 {
		t.Errorf("single-string prompt should set length-1 Prompts, got %d", len(tp.Prompts))
	}
}

// TestEstimateBackend_MessagesToolBlocksAffectPrefix asserts tool_use,
// tool_result, and thinking blocks participate in the prefix stream so
// conversations differing only in tool traffic do not collide on one key.
func TestEstimateBackend_MessagesToolBlocksAffectPrefix(t *testing.T) {
	build := func(blocks []fwkrequest.AnthropicContentBlock) *fwkrequest.InferenceRequestBody {
		return &fwkrequest.InferenceRequestBody{Messages: (&fwkrequest.MessagesRequest{}).WithMessages([]fwkrequest.AnthropicMessage{
			{Role: "assistant", Content: fwkrequest.AnthropicContent{Structured: blocks}},
		})}
	}
	base := build([]fwkrequest.AnthropicContentBlock{})
	baseOut, err := estimateBackend{}.produce(context.Background(), base)
	require.NoError(t, err)

	thinking := build([]fwkrequest.AnthropicContentBlock{{Type: "thinking", Thinking: "deep thought"}})
	thinkingOut, err := estimateBackend{}.produce(context.Background(), thinking)
	require.NoError(t, err)
	assert.NotEqual(t, hashTokens(baseOut.Prompts[0].TokenIDs), hashTokens(thinkingOut.Prompts[0].TokenIDs),
		"thinking text was ignored by the prefix estimator")

	toolUse := build([]fwkrequest.AnthropicContentBlock{{
		Type: "tool_use", ID: "toolu_01", Name: "get_weather", Input: json.RawMessage(`{"city":"Zurich"}`),
	}})
	toolUseOut, err := estimateBackend{}.produce(context.Background(), toolUse)
	require.NoError(t, err)
	assert.NotEqual(t, hashTokens(baseOut.Prompts[0].TokenIDs), hashTokens(toolUseOut.Prompts[0].TokenIDs),
		"tool_use input was ignored by the prefix estimator")

	toolResult := build([]fwkrequest.AnthropicContentBlock{{
		Type: "tool_result", ToolUseID: "toolu_01",
		Content: json.RawMessage(`"Sunny, 22C"`),
	}})
	toolResultOut, err := estimateBackend{}.produce(context.Background(), toolResult)
	require.NoError(t, err)
	assert.NotEqual(t, hashTokens(baseOut.Prompts[0].TokenIDs), hashTokens(toolResultOut.Prompts[0].TokenIDs),
		"tool_result content was ignored by the prefix estimator")
}

// chatEstimate decodes a /v1/chat/completions body the way the parser does and
// runs the estimate backend on it.
func chatEstimate(t *testing.T, raw string) []uint32 {
	t.Helper()
	var chat fwkrequest.ChatCompletionsRequest
	require.NoError(t, json.Unmarshal([]byte(raw), &chat))
	tp, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{ChatCompletions: &chat})
	require.NoError(t, err)
	require.Len(t, tp.Prompts, 1)
	return tp.Prompts[0].TokenIDs
}

// TestEstimateBackend_ChatToolCallsAffectPrefix asserts assistant tool_calls
// participate in the prefix stream, as tool_use blocks do for /v1/messages and
// function_call items do for /v1/responses.
func TestEstimateBackend_ChatToolCallsAffectPrefix(t *testing.T) {
	turn := func(name, args string) string {
		call, err := json.Marshal(map[string]any{
			"id": "call_1", "type": "function",
			"function": map[string]any{"name": name, "arguments": args},
		})
		require.NoError(t, err)
		return `{"messages":[{"role":"user","content":"run"},{"role":"assistant","content":null,"tool_calls":[` + string(call) + `]}]}`
	}
	noCall := chatEstimate(t, `{"messages":[{"role":"user","content":"run"},{"role":"assistant","content":null}]}`)
	zurich := chatEstimate(t, turn("get_weather", `{"city":"Zurich"}`))
	paris := chatEstimate(t, turn("get_weather", `{"city":"Paris"}`))
	other := chatEstimate(t, turn("get_time", `{"city":"Zurich"}`))

	assert.NotEqual(t, hashTokens(noCall), hashTokens(zurich), "tool_calls were ignored by the prefix estimator")
	assert.NotEqual(t, hashTokens(zurich), hashTokens(paris), "tool call arguments were ignored by the prefix estimator")
	assert.NotEqual(t, hashTokens(zurich), hashTokens(other), "tool call name was ignored by the prefix estimator")

	long := chatEstimate(t, turn("write_file", strings.Repeat("x", 4000)))
	assert.Greater(t, len(long), len(noCall)+900, "tool call arguments must count toward the estimate")
}

// TestEstimateBackend_ChatToolCallsRawJSON checks extraction order, duplicate
// keys, Unicode handling, object arguments, and invalid shapes on raw calls.
func TestEstimateBackend_ChatToolCallsRawJSON(t *testing.T) {
	cases := []struct {
		name            string
		calls           []json.RawMessage
		want            string
		nonCalibratable bool
	}{
		{
			name:  "escaped_string_arguments_name_first",
			calls: []json.RawMessage{json.RawMessage(`{"id":"c1","type":"function","function":{"arguments":"{\"city\":\"Zurich\"}","name":"get_weather"}}`)},
			want:  `get_weather{"city":"Zurich"}`,
		},
		{
			name:  "plain_ascii_name_and_arguments",
			calls: []json.RawMessage{json.RawMessage(`{"function":{"name":"echo","arguments":"hello"}}`)},
			want:  "echohello",
		},
		{
			name:  "unicode_and_escaped_key",
			calls: []json.RawMessage{json.RawMessage(`{"func\u0074ion":{"name":"路由","arguments":"café"}}`)},
			want:  "路由café",
		},
		{
			name:  "invalid_utf8_replaced",
			calls: []json.RawMessage{json.RawMessage("{\"function\":{\"name\":\"a\xffb\",\"arguments\":\"c\"}}")},
			want:  "a\uFFFDbc",
		},
		{
			name:  "null_and_missing_arguments",
			calls: []json.RawMessage{json.RawMessage(`{"function":{"name":"ping","arguments":null}}`), json.RawMessage(`{"function":{"name":"pong"}}`)},
			want:  "pingpong",
		},
		{
			name:  "empty_function_object",
			calls: []json.RawMessage{json.RawMessage(`{"function":{}}`)},
			want:  "",
		},
		{
			name:  "object_arguments_compacted_in_input_order",
			calls: []json.RawMessage{json.RawMessage(`{"function":{"name":"get_time","arguments":{"z": 1, "a": 2}}}`)},
			want:  `get_time{"z":1,"a":2}`,
		},
		{
			name:  "object_arguments_keep_html_literal",
			calls: []json.RawMessage{json.RawMessage(`{"function":{"name":"write","arguments":{"q":"a<b&c>","z":1}}}`)},
			// json.Marshal escaped these to \u003c-style escapes on the old path.
			want: `write{"q":"a<b&c>","z":1}`,
		},
		{
			name:  "object_arguments_pretty_whitespace_compacted",
			calls: []json.RawMessage{json.RawMessage("{\n  \"function\": {\n    \"name\": \"f\",\n    \"arguments\": {\"z\":  1, \"a\":\t2}\n  }\n}")},
			want:  `f{"z":1,"a":2}`,
		},
		{
			name:  "duplicate_keys_last_wins",
			calls: []json.RawMessage{json.RawMessage(`{"function":"bad","function":{"name":"a","name":"b","arguments":"1","arguments":"2"}}`)},
			want:  "b2",
		},
		{
			name:  "non_string_name_ignored",
			calls: []json.RawMessage{json.RawMessage(`{"function":{"name":123,"arguments":"ok"}}`)},
			want:  "ok",
		},
		{
			name:            "numeric_arguments",
			calls:           []json.RawMessage{json.RawMessage(`{"function":{"name":"f","arguments":42}}`)},
			want:            "f",
			nonCalibratable: true,
		},
		{
			name:            "array_arguments",
			calls:           []json.RawMessage{json.RawMessage(`{"function":{"name":"f","arguments":[1]}}`)},
			want:            "f",
			nonCalibratable: true,
		},
		{
			name:            "nil_call",
			calls:           []json.RawMessage{nil},
			nonCalibratable: true,
		},
		{
			name:            "empty_call",
			calls:           []json.RawMessage{json.RawMessage("")},
			nonCalibratable: true,
		},
		{
			name:            "null_call",
			calls:           []json.RawMessage{json.RawMessage("null")},
			nonCalibratable: true,
		},
		{
			name:            "array_call",
			calls:           []json.RawMessage{json.RawMessage("[]")},
			nonCalibratable: true,
		},
		{
			name:            "missing_function",
			calls:           []json.RawMessage{json.RawMessage(`{"type":"function"}`)},
			nonCalibratable: true,
		},
		{
			name:            "null_function",
			calls:           []json.RawMessage{json.RawMessage(`{"function":null}`)},
			nonCalibratable: true,
		},
		{
			name:            "duplicate_function_null_last",
			calls:           []json.RawMessage{json.RawMessage(`{"function":{"name":"ok"},"function":null}`)},
			nonCalibratable: true,
		},
		{
			name:            "truncated_call",
			calls:           []json.RawMessage{json.RawMessage(`{"function":{"name":"ok"},`)},
			nonCalibratable: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var p tokenPacker
			appendChatToolCalls(&p, tc.calls)
			assert.Equal(t, referencePack([]byte(tc.want)), p.Finish())
			assert.Equal(t, tc.nonCalibratable, p.nonCalibratable)
		})
	}
}

// A payload that cannot decode as standard base64 -- URL-safe alphabet, for
// example -- still has a length, so the byte-rate estimate applies. Falling
// back to the default duration here would weigh such clips at 10 s regardless
// of size.
func TestAudioEstimator_UndecodableBase64UsesByteRate(t *testing.T) {
	// 64,000 URL-safe characters: no standard-base64 decode, but
	// Base64DecodedLen still yields 48,000 bytes, 3 s at the default rate.
	payload := strings.Repeat("_-", 32000)
	tp, err := estimateBackend{}.produce(context.Background(), chatInputAudioBody(payload, "wav"))
	require.NoError(t, err)
	require.Len(t, tp.Prompts[0].MultiModalFeatures, 1)
	assert.Equal(t, audioTokens(3), tp.Prompts[0].MultiModalFeatures[0].Length)
	assert.NotEqual(t, audioTokens(defaultAudioDuration), tp.Prompts[0].MultiModalFeatures[0].Length,
		"an undecodable payload must not fall back to the default duration")
}

// speechPrefixHashes estimates a speech body and returns its prefix block
// hashes, applying the cache salt the way Plugin.Produce does.
func speechPrefixHashes(t *testing.T, speech *fwkrequest.TextToSpeechRequest) [][]prefixhash.BlockHash {
	t.Helper()
	body := &fwkrequest.InferenceRequestBody{TextToSpeech: speech}
	tp, err := estimateBackend{}.produce(context.Background(), body)
	require.NoError(t, err)
	body.TokenizedRequest = tp
	tp.CacheSalt = CacheSaltFromBody(body)
	return prefixhash.GetBlockHashes(context.Background(), &fwksched.InferenceRequest{
		TargetModel: "qwen3-tts",
		Body:        body,
	}, 16, 2048)
}

// The engine salts a speech request's prefix cache on its full conditioning,
// so the router's fingerprint must separate requests that differ only in
// conditioning: the estimate carries the spoken text alone, and without the
// salt two voices over the same text would fingerprint identically and the
// prefix-cache-affinity-filter would stick them to an endpoint holding no
// shared prefix.
func TestSpeechPrefixFingerprint_SeparatesConditioning(t *testing.T) {
	base := func() *fwkrequest.TextToSpeechRequest {
		return &fwkrequest.TextToSpeechRequest{Input: "hello there", Instructions: "cheerfully"}
	}

	vivian := speechPrefixHashes(t, base())
	ryan := base()
	ryan.Voice = "ryan"
	assert.NotEqual(t, vivian, speechPrefixHashes(t, ryan), "a different voice must change the fingerprint")

	french := base()
	french.Language = "fr"
	assert.NotEqual(t, vivian, speechPrefixHashes(t, french), "a different language must change the fingerprint")

	clone := base()
	clone.RefAudio = json.RawMessage(`"https://example.com/voice.wav"`)
	assert.NotEqual(t, vivian, speechPrefixHashes(t, clone), "reference-audio conditioning must change the fingerprint")

	secondSpeaker := base()
	secondSpeaker.RefAudio2 = json.RawMessage(`"https://example.com/second-voice.wav"`)
	assert.NotEqual(t, vivian, speechPrefixHashes(t, secondSpeaker), "second-speaker reference-audio conditioning must change the fingerprint")

	references := base()
	references.References = json.RawMessage(`[{"audio_path": "https://example.com/voice.wav", "text": "hello there"}]`)
	assert.NotEqual(t, vivian, speechPrefixHashes(t, references), "the references alias must change the fingerprint")

	assert.Equal(t, vivian, speechPrefixHashes(t, base()), "the same conditioning must fingerprint stably")

	salted := base()
	salted.CacheSalt = "tenant-a"
	assert.NotEqual(t, vivian, speechPrefixHashes(t, salted), "a client salt must compose into the fingerprint")
}

// The engine hashes the full input into its conditioning salt over placeholder
// token IDs, so requests sharing a text prefix but differing in suffix share no
// prompt block. The salt must separate them at block 0, not just at the block
// where the suffixes diverge.
func TestSpeechPrefixFingerprint_SharedTextPrefixDoesNotMatch(t *testing.T) {
	prefix := strings.Repeat("welcome to customer support ", 8)
	first := speechPrefixHashes(t, &fwkrequest.TextToSpeechRequest{Input: prefix + "alpha", Voice: "vivian"})
	second := speechPrefixHashes(t, &fwkrequest.TextToSpeechRequest{Input: prefix + "bravo", Voice: "vivian"})
	require.Greater(t, len(first[0]), 1)
	assert.NotEqual(t, first[0][0], second[0][0], "a shared text prefix with a different suffix must not match block 0")
}

// A decoded JSON string can contain a literal NUL; length-prefixing each field
// keeps a value from shifting into the next field.
func TestSpeechCacheSalt_EmbeddedNULDoesNotCollide(t *testing.T) {
	first := &fwkrequest.TextToSpeechRequest{Input: "a\x00b", Instructions: "c"}
	second := &fwkrequest.TextToSpeechRequest{Input: "a", Instructions: "b\x00c"}
	assert.NotEqual(t,
		CacheSaltFromBody(&fwkrequest.InferenceRequestBody{TextToSpeech: first}),
		CacheSaltFromBody(&fwkrequest.InferenceRequestBody{TextToSpeech: second}),
		"a NUL inside a field must not merge it with the next field")
}

// The conditioning salt composes with a client-supplied one rather than
// replacing it, mirroring the engine's composition.
func TestSpeechCacheSalt_ComposesClientSalt(t *testing.T) {
	base := &fwkrequest.TextToSpeechRequest{Input: "hello", Voice: "vivian"}
	salted := *base
	salted.CacheSalt = "tenant-a"

	derived := CacheSaltFromBody(&fwkrequest.InferenceRequestBody{TextToSpeech: base})
	composed := CacheSaltFromBody(&fwkrequest.InferenceRequestBody{TextToSpeech: &salted})
	assert.Equal(t, "tenant-a:"+derived, composed)
	assert.NotEqual(t, derived, composed)
}

// Conditioning changes the fingerprint but not the input weight: the salt
// seeds block hashes only, so the token estimate stays the spoken text.
func TestSpeechPrefixFingerprint_ConditioningLeavesWeightUnchanged(t *testing.T) {
	plain := &fwkrequest.TextToSpeechRequest{Input: "hello there"}
	voiced := &fwkrequest.TextToSpeechRequest{Input: "hello there", Voice: "ryan", Language: "en", TaskType: "CustomVoice"}

	plainTP, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{TextToSpeech: plain})
	require.NoError(t, err)
	voicedTP, err := estimateBackend{}.produce(context.Background(), &fwkrequest.InferenceRequestBody{TextToSpeech: voiced})
	require.NoError(t, err)

	assert.Equal(t, plainTP.Prompts[0].TokenIDs, voicedTP.Prompts[0].TokenIDs)
	assert.Equal(t, plainTP.TokenCount(), voicedTP.TokenCount())
}

// The adapter-folded conditioning fields separate fingerprints the way the
// engine's per-adapter salts do: fish omni's pre-computed reference codes and
// indextts2's extra-params emotion settings.
func TestSpeechPrefixFingerprint_AdapterConditioning(t *testing.T) {
	base := func() *fwkrequest.TextToSpeechRequest {
		return &fwkrequest.TextToSpeechRequest{Input: "hello there", Voice: "vivian"}
	}
	plain := speechPrefixHashes(t, base())

	codes := base()
	codes.RefAudioCodes = json.RawMessage(`[[1,2,3],[4,5,6]]`)
	assert.NotEqual(t, plain, speechPrefixHashes(t, codes), "different reference codes must change the fingerprint")

	emotion := base()
	emotion.ExtraParams = json.RawMessage(`{"emo_alpha": 0.8, "use_emo_text": true}`)
	assert.NotEqual(t, plain, speechPrefixHashes(t, emotion), "emotion conditioning must change the fingerprint")

	assert.Equal(t, plain, speechPrefixHashes(t, base()), "the same conditioning must fingerprint stably")
}

// Randomized conditioning (indextts2's use_random) salts every engine request
// freshly, so two identical requests must not fingerprint alike: the router
// would otherwise predict a shared prefix the engine never holds.
func TestSpeechPrefixFingerprint_UseRandomIsolatesRequests(t *testing.T) {
	body := func() *fwkrequest.TextToSpeechRequest {
		return &fwkrequest.TextToSpeechRequest{
			Input:       "hello there",
			Voice:       "vivian",
			ExtraParams: json.RawMessage(`{"use_random": true}`),
		}
	}
	first := speechPrefixHashes(t, body())
	second := speechPrefixHashes(t, body())
	assert.NotEqual(t, first, second, "two use_random requests must not share a fingerprint")

	stable := &fwkrequest.TextToSpeechRequest{
		Input:       "hello there",
		Voice:       "vivian",
		ExtraParams: json.RawMessage(`{"use_random": false}`),
	}
	assert.Equal(t, speechPrefixHashes(t, stable), speechPrefixHashes(t, stable), "use_random false must fingerprint stably")
}
