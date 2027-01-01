/*
Copyright 2026 The Kubernetes Authors.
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

package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/google/go-cmp/cmp"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
)

func parseChatReference(t *testing.T, body []byte) (*request.ChatCompletionsRequest, request.PayloadMap, error) {
	t.Helper()
	var chat request.ChatCompletionsRequest
	if err := request.UnmarshalExactCase(body, &chat); err != nil {
		return nil, nil, requestBodyDecodeError(err, "chat completions", errInvalidChatCompletions)
	}
	if err := validateChatCompletionsMessages(chat.Messages()); err != nil {
		return nil, nil, errInvalidChatCompletions
	}
	payload, err := parserutil.UnmarshalEnvelope(body, envelopeRawFields[chatCompletionsAPI]...)
	if err != nil {
		return nil, nil, err
	}
	return &chat, request.PayloadMap(payload), nil
}

// assertChatParity checks that parseChatCompletionsBodyAndEnvelope returns the
// same typed body, payload map, and error text as the reference decoders, and
// reports whether the single-pass scanner handled body without falling back.
func assertChatParity(t *testing.T, body []byte) bool {
	t.Helper()
	wantChat, wantMap, wantErr := parseChatReference(t, body)
	gotBody, gotMap, gotErr := parseChatCompletionsBodyAndEnvelope(body)
	_, _, fastOK := parseChatCompletionsFast(body)
	if (wantErr == nil) != (gotErr == nil) {
		t.Fatalf("error = %v, want %v for body %q", gotErr, wantErr, body)
	}
	if wantErr != nil {
		if gotErr.Error() != wantErr.Error() {
			t.Errorf("error = %q, want %q for body %q", gotErr, wantErr, body)
		}
		return fastOK
	}
	if diff := cmp.Diff(wantChat, gotBody.ChatCompletions, ignoreLazyFields); diff != "" {
		t.Errorf("ChatCompletions mismatch for body %q (-want +got):\n%s", body, diff)
	}
	if diff := cmp.Diff(wantChat.Messages(), gotBody.ChatCompletions.Messages()); diff != "" {
		t.Errorf("Messages mismatch for body %q (-want +got):\n%s", body, diff)
	}
	if diff := cmp.Diff(wantMap, gotMap); diff != "" {
		t.Errorf("PayloadMap mismatch for body %q (-want +got):\n%s", body, diff)
	}
	return fastOK
}

func TestParseChatCompletionsFast_ParityWithReference(t *testing.T) {
	t.Parallel()

	invalidUTF8Body := append(
		[]byte(`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"bad `),
		0xff, 0xfe,
	)
	invalidUTF8Body = append(invalidUTF8Body, []byte(` text"},{"type":"image_url","image_url":{"url":"https://example.com/`)...)
	invalidUTF8Body = append(invalidUTF8Body, 0xff)
	invalidUTF8Body = append(invalidUTF8Body, []byte(`.png"}}]}]}`)...)

	cases := []struct {
		name     string
		body     []byte
		wantFast bool
	}{
		{
			name:     "simple_text_and_envelope_fields",
			wantFast: true,
			body: []byte(`{
				"model": "gpt-4o",
				"stream": true,
				"stream_options": {"include_usage": true},
				"max_tokens": 256,
				"max_completion_tokens": 512,
				"temperature": 0.7,
				"cache_salt": "tenant-a",
				"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
				"return_assistant_tokens_mask": true,
				"continue_final_message": true,
				"add_generation_prompt": false,
				"chat_template_kwargs": {"enable_thinking": true, "nested": {"k": 1}},
				"modalities": ["text", "audio"],
				"documents": [{"title": "doc1", "text": "hello"}],
				"tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
				"prompt": "kept-raw-string",
				"messages": [
					{"role": "system", "content": "You are helpful."},
					{"role": "user", "content": "Hello\n\"world\" \uD83D\uDE00"},
					{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function"}], "reasoning_content": "thought", "reasoning": ""}
				]
			}`),
		},
		{
			name:     "all_multimodal_parts_and_bare_strings",
			wantFast: true,
			body: []byte(`{
				"model": "mm-model",
				"messages": [{
					"role": "user",
					"content": [
						{"type": "text", "text": "describe all media"},
						{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high"}},
						{"image_url": "https://example.com/bare-img.jpg"},
						{"type": "audio_url", "audio_url": {"url": "https://example.com/a.mp3"}},
						{"audio_url": "https://example.com/bare-audio.wav"},
						{"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}},
						{"video_url": "https://example.com/bare-video.mp4"},
						{"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
						{"input_audio": {"data": "AAA=", "format": "mp3"}}
					]
				}]
			}`),
		},
		{
			name:     "untyped_media_inference_precedence",
			wantFast: true,
			body: []byte(`{
				"model": "mm",
				"messages": [{
					"role": "user",
					"content": [
						{"image_url": {"url": "https://img"}, "audio_url": {"url": "https://aud"}},
						{"audio_url": {"url": "https://aud"}, "input_audio": {"data": "AAA", "format": "wav"}},
						{"input_audio": {"data": "AAA", "format": "wav"}, "video_url": {"url": "https://vid"}},
						{"type": "custom", "image_url": {"url": "https://img"}}
					]
				}]
			}`),
		},
		{
			name:     "exact_case_keys_ignore_wrong_case",
			wantFast: true,
			body: []byte(`{
				"model": "m",
				"Cache_Salt": "wrong",
				"cache_salt": "right",
				"Messages": [{"role": "user", "content": "wrong"}],
				"messages": [{
					"Role": "assistant",
					"role": "user",
					"Content": "wrong",
					"content": [{
						"Type": "text",
						"Text": "wrong",
						"type": "image_url",
						"Image_URL": {"url": "https://wrong"},
						"image_url": {"URL": "https://wrong-case", "url": "https://right"}
					}]
				}]
			}`),
		},
		{
			name:     "escaped_keys_and_escaped_media_url",
			wantFast: true,
			body: []byte(`{
				"model": "m",
				"mess\u0061ges": [{
					"r\u006fle": "user",
					"content": [{
						"type": "image_url",
						"im\u0061ge_url": {"\u0075rl": "https://example.com\/a\/b?x=1\u0026y=2"}
					}]
				}]
			}`),
		},
		{
			name:     "invalid_utf8_replacement",
			wantFast: true,
			body:     invalidUTF8Body,
		},
		{
			name:     "null_and_empty_optional_fields",
			wantFast: true,
			body: []byte(`{
				"model": "m",
				"tools": null,
				"documents": [],
				"modalities": ["text", null],
				"chat_template": null,
				"chat_template_kwargs": null,
				"cache_salt": null,
				"continue_final_message": null,
				"messages": [
					{"role": "user", "content": null, "tool_calls": null, "reasoning_content": null, "reasoning": ""},
					{"role": "assistant", "content": null, "tool_calls": []},
					{"role": "assistant", "content": null, "tool_calls": [{"id": "1"}], "tool_calls": [{"id": "2"}]},
					{"role": "user", "content": []},
					null
				]
			}`),
		},
		{
			name:     "duplicate_inner_keys_last_wins",
			wantFast: true,
			body: []byte(`{
				"model": "m",
				"messages": [{"role": "user", "content": [
					{"type": "image_url", "image_url": {"url": "https://a", "url": "https://b"}},
					{"type": "image_url", "image_url": {"url": "https://a"}, "image_url": {"detail": "low"}},
					{"type": "text", "text": "a", "text": null}
				]}]
			}`),
		},
		{
			name:     "duplicate_model_falls_back_cleanly",
			wantFast: false,
			body:     []byte(`{"model":"m1","model":"m2","messages":[{"role":"user","content":"hi"}]}`),
		},
		{
			name:     "duplicate_messages_falls_back_cleanly",
			wantFast: false,
			body: []byte(`{
				"model": "m",
				"messages": [{"role": "user", "content": "first"}],
				"messages": [{"role": "user", "content": [{"type": "text", "text": "second"}]}]
			}`),
		},
		{
			name:     "duplicate_chat_template_kwargs_falls_back_cleanly",
			wantFast: false,
			body: []byte(`{
				"model": "m",
				"chat_template_kwargs": {"a": 1},
				"chat_template_kwargs": {"b": 2},
				"messages": [{"role": "user", "content": "hi"}]
			}`),
		},
		{
			name:     "duplicate_cache_salt_followed_by_null_falls_back_cleanly",
			wantFast: false,
			body:     []byte(`{"model":"m","cache_salt":"keep","cache_salt":null,"messages":[{"role":"user","content":"hi"}]}`),
		},
		{
			name:     "duplicate_mixed_content_falls_back_cleanly",
			wantFast: false,
			body:     []byte(`{"model":"m","messages":[{"role":"user","content":"raw","content":[{"type":"text","text":"block"}]}]}`),
		},
		{
			name:     "duplicate_modalities_with_null_element_falls_back",
			wantFast: false,
			body:     []byte(`{"model":"m","modalities":["audio"],"modalities":[null],"messages":[{"role":"user","content":"hi"}]}`),
		},
		{
			name:     "trailing_whitespace",
			wantFast: true,
			body:     []byte(" \t{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}\r\n\t "),
		},
		{
			name:     "duplicate_text_keys_last_wins",
			wantFast: true,
			body: []byte(`{"model":"m","messages":[` +
				`{"role":"user","content":"first","content":"se\u0063ond"},` +
				`{"role":"user","content":[{"type":"text","text":"a\nb","text":"c"},{"type":"text","text":"d","text":null}]},` +
				`{"role":"user","content":[{"type":"text","text":"x"}],"content":[{"type":"image_url","image_url":"u"}]}]}`),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			if _, _, wantErr := parseChatReference(t, tc.body); wantErr != nil {
				t.Fatalf("reference parse failed: %v", wantErr)
			}
			if fastOK := assertChatParity(t, tc.body); fastOK != tc.wantFast {
				t.Errorf("parseChatCompletionsFast() ok = %v, want %v", fastOK, tc.wantFast)
			}
		})
	}
}

func TestParseChatCompletionsFast_ErrorParity(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name string
		body []byte
	}{
		{name: "empty_body", body: []byte("")},
		{name: "malformed_json", body: []byte(`{"messages": [`)},
		{name: "trailing_garbage", body: []byte(`{"messages":[{"role":"user","content":"hi"}]} trailing`)},
		{name: "trailing_comma", body: []byte(`{"messages":[{"role":"user","content":"hi"}],}`)},
		{name: "missing_final_brace", body: []byte(`{"messages":[{"role":"user","content":"hi"}]`)},
		{name: "missing_final_brace_trailing_space", body: []byte("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}] \n")},
		{name: "null_body", body: []byte(`null`)},
		{name: "array_body", body: []byte(`[]`)},
		{name: "missing_messages", body: []byte(`{"model":"m"}`)},
		{name: "empty_messages", body: []byte(`{"model":"m","messages":[]}`)},
		{name: "wrong_case_messages_only", body: []byte(`{"model":"m","Messages":[{"role":"user","content":"hi"}]}`)},
		{name: "messages_not_array", body: []byte(`{"messages":"not-an-array"}`)},
		{name: "message_not_object", body: []byte(`{"messages":[123]}`)},
		{name: "content_not_string_or_array", body: []byte(`{"messages":[{"role":"user","content":123}]}`)},
		{name: "content_block_invalid_text", body: []byte(`{"messages":[{"role":"user","content":[{"type":"text","text":123}]}]}`)},
		{name: "image_url_wrong_type", body: []byte(`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":42}]}]}`)},
		{name: "image_url_nested_url_wrong_type", body: []byte(`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":42}}]}]}`)},
		{name: "input_audio_bare_string", body: []byte(`{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":"AAA"}]}]}`)},
		{name: "tools_not_array", body: []byte(`{"messages":[{"role":"user","content":"hi"}],"tools":{}}`)},
		{name: "tool_calls_not_array", body: []byte(`{"messages":[{"role":"assistant","content":null,"tool_calls":{}}]}`)},
		{name: "modalities_non_string", body: []byte(`{"messages":[{"role":"user","content":"hi"}],"modalities":[1]}`)},
		{name: "continue_final_message_not_bool", body: []byte(`{"messages":[{"role":"user","content":"hi"}],"continue_final_message":"yes"}`)},
		{name: "control_byte_in_string", body: []byte("{\"messages\":[{\"role\":\"user\",\"content\":\"a\x01b\"}]}")},
		{name: "duplicate_messages_then_null", body: []byte(`{"messages":[{"role":"user","content":"hi"}],"messages":null}`)},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			_, _, wantErr := parseChatReference(t, tc.body)
			_, _, gotErr := parseChatCompletionsBodyAndEnvelope(tc.body)
			if wantErr == nil {
				t.Fatalf("expected reference error for %q", tc.name)
			}
			if gotErr == nil {
				t.Fatalf("parseChatCompletionsBodyAndEnvelope() succeeded, want error: %v", wantErr)
			}
			if gotErr.Error() != wantErr.Error() {
				t.Errorf("error string = %q, want %q", gotErr.Error(), wantErr.Error())
			}

			var wantFieldErr, gotFieldErr *fwkrh.RequestFieldError
			if errors.As(wantErr, &wantFieldErr) != errors.As(gotErr, &gotFieldErr) {
				t.Errorf("RequestFieldError mismatch: got %T (%v), want %T (%v)", gotErr, gotErr, wantErr, wantErr)
			}
			var wantSyntaxErr, gotSyntaxErr *json.SyntaxError
			if errors.As(wantErr, &wantSyntaxErr) != errors.As(gotErr, &gotSyntaxErr) {
				t.Errorf("json.SyntaxError mismatch: got %T (%v), want %T (%v)", gotErr, gotErr, wantErr, wantErr)
			}
		})
	}
}

func stringAliasesSlice(s string, buf []byte) bool {
	if len(s) == 0 || len(buf) == 0 {
		return false
	}
	sPtr := uintptr(unsafe.Pointer(unsafe.StringData(s)))
	start := uintptr(unsafe.Pointer(unsafe.SliceData(buf)))
	end := start + uintptr(len(buf))
	return sPtr >= start && sPtr < end
}

func TestParseChatCompletionsFast_ZeroCopyMediaAndSafeResponsePhaseView(t *testing.T) {
	t.Parallel()

	rawMedia := base64.StdEncoding.EncodeToString(bytes.Repeat([]byte("A"), 64*1024))
	imgURI := "data:image/png;base64," + rawMedia
	audioData := rawMedia
	vidURI := "data:video/mp4;base64," + rawMedia
	audURI := "https://example.com/audio.wav"

	body := []byte(`{"model":"vision-model","cache_salt":"salt-123","messages":[{"role":"user","content":[` +
		`{"type":"text","text":"describe this"},` +
		`{"type":"image_url","image_url":{"url":"` + imgURI + `"}},` +
		`{"type":"audio_url","audio_url":{"url":"` + audURI + `"}},` +
		`{"type":"video_url","video_url":{"url":"` + vidURI + `"}},` +
		`{"type":"input_audio","input_audio":{"data":"` + audioData + `","format":"wav"}}` +
		`]},{"role":"assistant","content":"plain reply"},` +
		`{"role":"user","content":"line\none"},{"role":"user","content":"x\u00e9y"}],` +
		`"tools":[{"type":"function","function":{"name":"a"}}, {"type":"function","function":{"name":"b"}}],` +
		`"documents":[{"title":"d1"},{"text":"d2"}]}`)

	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/chat/completions"}
	res, err := parser.ParseRequest(context.Background(), body, headers)
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}
	if !res.JSONValidated {
		t.Fatalf("JSONValidated = false, want true")
	}

	blocks := res.Body.ChatCompletions.Messages()[0].Content.Structured
	if len(blocks) != 5 {
		t.Fatalf("len(blocks) = %d, want 5", len(blocks))
	}

	// Plain-ASCII media payloads must zero-copy alias body.
	if blocks[1].ImageURL.URL != imgURI || !stringAliasesSlice(blocks[1].ImageURL.URL, body) {
		t.Errorf("ImageURL.URL expected zero-copy view over body")
	}
	if blocks[2].AudioURL.URL != audURI || !stringAliasesSlice(blocks[2].AudioURL.URL, body) {
		t.Errorf("AudioURL.URL expected zero-copy view over body")
	}
	if blocks[3].VideoURL.URL != vidURI || !stringAliasesSlice(blocks[3].VideoURL.URL, body) {
		t.Errorf("VideoURL.URL expected zero-copy view over body")
	}
	if blocks[4].InputAudio.Data != audioData || !stringAliasesSlice(blocks[4].InputAudio.Data, body) {
		t.Errorf("InputAudio.Data expected zero-copy view over body")
	}

	// Non-media strings that can be retained across phases must NOT alias body.
	if stringAliasesSlice(res.Body.Model, body) {
		t.Errorf("Model must not alias body")
	}
	if stringAliasesSlice(res.Body.ChatCompletions.CacheSalt, body) {
		t.Errorf("CacheSalt must not alias body")
	}
	if blocks[0].Text != "describe this" || stringAliasesSlice(blocks[0].Text, body) {
		t.Errorf("Text block = %q, want a copy of %q", blocks[0].Text, "describe this")
	}
	if raw := res.Body.ChatCompletions.Messages()[1].Content.Raw; raw != "plain reply" || stringAliasesSlice(raw, body) {
		t.Errorf("Content.Raw = %q, want a copy of %q", raw, "plain reply")
	}
	// Short texts are decoded and copied as they are scanned.
	for i, want := range []string{"line\none", "x\u00e9y"} {
		if raw := res.Body.ChatCompletions.Messages()[i+2].Content.Raw; raw != want || stringAliasesSlice(raw, body) {
			t.Errorf("Messages[%d].Content.Raw = %q, want a copy of %q", i+2, raw, want)
		}
	}
	if stringAliasesSlice(res.Body.ChatCompletions.Messages()[0].Role, body) {
		t.Errorf("Role must not alias body")
	}

	// Tool and document elements alias body, and their capacity ends at the
	// element so that an append cannot overwrite the bytes after it.
	for name, tc := range map[string]struct {
		got  []json.RawMessage
		want []string
	}{
		"tools":     {res.Body.ChatCompletions.Tools, []string{`{"type":"function","function":{"name":"a"}}`, `{"type":"function","function":{"name":"b"}}`}},
		"documents": {res.Body.ChatCompletions.Documents, []string{`{"title":"d1"}`, `{"text":"d2"}`}},
	} {
		if len(tc.got) != len(tc.want) {
			t.Fatalf("len(%s) = %d, want %d", name, len(tc.got), len(tc.want))
		}
		for i, raw := range tc.got {
			if string(raw) != tc.want[i] {
				t.Errorf("%s[%d] = %s, want %s", name, i, raw, tc.want[i])
			}
			if !stringAliasesSlice(unsafe.String(unsafe.SliceData(raw), len(raw)), body) {
				t.Errorf("%s[%d] does not alias body", name, i)
			}
			if cap(raw) != len(raw) {
				t.Errorf("cap(%s[%d]) = %d, want len %d", name, i, cap(raw), len(raw))
			}
		}
	}

	// ResponsePhaseView drops ChatCompletions, Payload, and RawBody so nothing
	// retained into the response phase pins body.
	view := res.Body.ResponsePhaseView()
	if view.ChatCompletions != nil || view.Payload != nil || view.RawBody != nil {
		t.Errorf("ResponsePhaseView retained request-phase fields: %+v", view)
	}
	if view.Model != "vision-model" || stringAliasesSlice(view.Model, body) {
		t.Errorf("ResponsePhaseView.Model = %q (aliases=%v), want copied %q", view.Model, stringAliasesSlice(view.Model, body), "vision-model")
	}
}

// TestParseChatCompletionsFast_DefersLargeTextCopies covers texts longer than
// largeTextLen, which stay views of body until the messages are read. The body
// has more of them than pendingTexts keeps inline, and some are replaced by a
// later duplicate key before the copies are made.
func TestParseChatCompletionsFast_DefersLargeTextCopies(t *testing.T) {
	t.Parallel()

	plain := strings.Repeat("a", 2*largeTextLen)
	escaped := strings.Repeat("line\n", largeTextLen/3)
	nonASCII := strings.Repeat("\u00e9", largeTextLen)
	blockText := strings.Repeat("b", 2*largeTextLen)
	replaced := strings.Repeat("c", 2*largeTextLen)
	last := strings.Repeat("d", 2*largeTextLen)
	quote := func(s string) string {
		b, err := json.Marshal(s)
		if err != nil {
			t.Fatal(err)
		}
		return string(b)
	}
	body := []byte(`{"model":"m","messages":[` +
		`{"role":"user","content":` + quote(plain) + `},` +
		`{"role":"user","content":` + quote(escaped) + `},` +
		`{"role":"user","content":` + quote(nonASCII) + `},` +
		`{"role":"user","content":[{"type":"text","text":` + quote(blockText) + `},` +
		`{"type":"text","text":` + quote(replaced) + `,"text":"short"}]},` +
		`{"role":"user","content":` + quote(replaced) + `,"content":` + quote(last) + `}]}`)

	if !assertChatParity(t, body) {
		t.Fatalf("parseChatCompletionsFast() fell back, want the single-pass scan")
	}
	chat, _, ok := parseChatCompletionsFast(body)
	if !ok {
		t.Fatalf("parseChatCompletionsFast() ok = false")
	}
	msgs := chat.Messages()
	for _, tc := range []struct {
		name, got, want string
	}{
		{"Messages[0]", msgs[0].Content.Raw, plain},
		{"Messages[1]", msgs[1].Content.Raw, escaped},
		{"Messages[2]", msgs[2].Content.Raw, nonASCII},
		{"Messages[3].Structured[0]", msgs[3].Content.Structured[0].Text, blockText},
		{"Messages[3].Structured[1]", msgs[3].Content.Structured[1].Text, "short"},
		{"Messages[4]", msgs[4].Content.Raw, last},
	} {
		if tc.got != tc.want {
			t.Errorf("%s = %.40q..., want %.40q...", tc.name, tc.got, tc.want)
		}
		if stringAliasesSlice(tc.got, body) {
			t.Errorf("%s aliases body, want a copy", tc.name)
		}
	}

	// A body that falls back after the large texts gives the reference result.
	invalid := append(bytes.Clone(body[:len(body)-1]), `,"tools":{}}`...)
	if assertChatParity(t, invalid) {
		t.Errorf("parseChatCompletionsFast() ok = true for invalid tools, want false")
	}
}

// Parsing must not copy large texts: its allocations do not grow with their
// number, unlike those of the first Messages call.
func TestOpenAIParser_ChatTextsCopiedOnFirstRead(t *testing.T) {
	allocations := func(texts int, read bool) float64 {
		message := `{"role":"user","content":"` + strings.Repeat(`a\n`, largeTextLen) + `"}`
		body := []byte(`{"model":"m","messages":[` + strings.Repeat(message+",", texts-1) + message + `]}`)
		return testing.AllocsPerRun(20, func() {
			result, err := NewOpenAIParser().ParseRequest(t.Context(), body, map[string]string{":path": reqcommon.PathChatCompletions})
			if err != nil {
				t.Fatal(err)
			}
			if read && len(result.Body.ChatCompletions.Messages()) != texts {
				t.Fatal("wrong message count")
			}
		})
	}
	// Recording 100 texts grows two slices, which takes a few allocations.
	if one, many := allocations(1, false), allocations(100, false); many > one+20 {
		t.Errorf("ParseRequest allocations = %v for 100 texts, %v for one", many, one)
	}
	if unread, read := allocations(100, false), allocations(100, true); read < unread+100 {
		t.Errorf("allocations with a read = %v, without = %v; want texts copied by the read", read, unread)
	}
}

func TestParseChatCompletionsFast_VisionChat10MiBIntegrity(t *testing.T) {
	t.Parallel()

	const visionImageBase64Bytes = 10 << 20
	imgURI := "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(bytes.Repeat([]byte{0xab}, visionImageBase64Bytes*3/4))
	body := []byte(`{"model":"vision-model","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":[{"type":"text","text":"Describe this image in detail."},{"type":"image_url","image_url":{"url":"` + imgURI + `"}}]}]}`)
	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/chat/completions"}

	res, err := parser.ParseRequest(context.Background(), body, headers)
	if err != nil {
		t.Fatalf("ParseRequest() error = %v", err)
	}
	blocks := res.Body.ChatCompletions.Messages()[0].Content.Structured
	if len(blocks) != 2 {
		t.Fatalf("len(blocks) = %d, want 2", len(blocks))
	}
	if blocks[0].Type != reqcommon.PartTypeText || blocks[0].Text != "Describe this image in detail." {
		t.Errorf("unexpected text block: %+v", blocks[0])
	}
	if blocks[1].Type != reqcommon.PartTypeImageURL || !strings.HasPrefix(blocks[1].ImageURL.URL, "data:image/jpeg;base64,") {
		t.Errorf("unexpected image block prefix")
	}
	if blocks[1].ImageURL.URL != imgURI {
		t.Errorf("ImageURL.URL content mismatch (got len %d, want %d)", len(blocks[1].ImageURL.URL), len(imgURI))
	}
	if !stringAliasesSlice(blocks[1].ImageURL.URL, body) {
		t.Errorf("10 MiB ImageURL.URL must zero-copy alias body")
	}
}

// chatFieldSample returns a non-zero JSON value for t, the Go type of a field
// the chat scanner populates.
func chatFieldSample(t *testing.T, rt reflect.Type) string {
	t.Helper()
	switch rt {
	case reflect.TypeFor[request.Content]():
		return "[" + chatFieldSample(t, reflect.TypeFor[request.ContentBlock]()) + "]"
	case reflect.TypeFor[request.NonEmptyJSON]():
		return `"sample"`
	case reflect.TypeFor[json.RawMessage]():
		return `{"sample":1}`
	}
	switch rt.Kind() {
	case reflect.String:
		return `"sample"`
	case reflect.Bool:
		return "true"
	case reflect.Map:
		return `{"sample":1}`
	case reflect.Interface:
		return `{"id":"sample"}`
	case reflect.Slice:
		return "[" + chatFieldSample(t, rt.Elem()) + "]"
	case reflect.Struct:
		fields := make([]string, 0, rt.NumField())
		for _, f := range chatJSONFields(rt) {
			fields = append(fields, strconv.Quote(f.name)+":"+chatFieldSample(t, f.rt))
		}
		return "{" + strings.Join(fields, ",") + "}"
	}
	t.Fatalf("no JSON sample for %v: add one to chatFieldSample and handle the field in chat_scan.go", rt)
	return ""
}

type chatJSONField struct {
	name string
	rt   reflect.Type
}

func chatJSONFields(rt reflect.Type) []chatJSONField {
	var fields []chatJSONField
	if rt == reflect.TypeFor[request.ChatCompletionsRequest]() {
		// ChatCompletionsRequest exposes messages through a method.
		fields = append(fields, chatJSONField{name: reqcommon.FieldMessages, rt: reflect.TypeFor[[]request.Message]()})
	}
	for f := range rt.Fields() {
		name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
		if !f.IsExported() || name == "-" || name == "" {
			continue
		}
		fields = append(fields, chatJSONField{name: name, rt: f.Type})
	}
	return fields
}

// chatNestedStruct returns the struct type whose fields the scanner reads
// inside a field of type rt, or nil for leaf fields.
func chatNestedStruct(rt reflect.Type) reflect.Type {
	if rt == reflect.TypeFor[request.Content]() {
		return reflect.TypeFor[request.ContentBlock]()
	}
	if rt.Kind() == reflect.Slice {
		rt = rt.Elem()
	}
	if rt.Kind() == reflect.Struct && len(chatJSONFields(rt)) > 0 {
		return rt
	}
	return nil
}

// TestParseChatCompletionsFast_HandlesEveryField sets each JSON field of
// ChatCompletionsRequest and of the structs nested in it, one at a time, and
// requires the single-pass scanner to decode it without falling back and to
// match the reference decoders. A field added to these types fails here until
// chat_scan.go decodes it.
func TestParseChatCompletionsFast_HandlesEveryField(t *testing.T) {
	t.Parallel()

	const baseMessages = `"messages":[{"role":"user","content":"hi"}]`
	topLevel := func(field string) string {
		if strings.HasPrefix(field, `"messages":`) {
			return "{" + field + "}"
		}
		return "{" + baseMessages + "," + field + "}"
	}

	var walk func(rt reflect.Type, path string, wrap func(field string) string)
	walk = func(rt reflect.Type, path string, wrap func(field string) string) {
		for _, f := range chatJSONFields(rt) {
			fieldPath := path + "." + f.name
			body := []byte(wrap(strconv.Quote(f.name) + ":" + chatFieldSample(t, f.rt)))
			if !assertChatParity(t, body) {
				t.Errorf("%s: parseChatCompletionsFast fell back for body %s; decode the field in chat_scan.go", fieldPath, body)
			}
			nested := chatNestedStruct(f.rt)
			if nested == nil {
				continue
			}
			name, isList := f.name, f.rt.Kind() == reflect.Slice || f.rt == reflect.TypeFor[request.Content]()
			walk(nested, fieldPath, func(field string) string {
				value := "{" + field + "}"
				if isList {
					value = "[" + value + "]"
				}
				return wrap(strconv.Quote(name) + ":" + value)
			})
		}
	}
	walk(reflect.TypeFor[request.ChatCompletionsRequest](), "ChatCompletionsRequest", topLevel)

	all := []byte(chatFieldSample(t, reflect.TypeFor[request.ChatCompletionsRequest]()))
	if !assertChatParity(t, all) {
		t.Errorf("parseChatCompletionsFast fell back for body %s", all)
	}
}

// TestParseChatCompletionsFast_NestingDepthLimit checks that the scanner
// enforces the encoding/json nesting limit at every level where it skips or
// captures a nested value.
func TestParseChatCompletionsFast_NestingDepthLimit(t *testing.T) {
	t.Parallel()

	const maxDepth = 10000
	cases := []struct {
		name           string
		prefix, suffix string
		// open is the number of containers already open where the nested value starts.
		open int
	}{
		{name: "top_level_field", prefix: `{"x":`, suffix: `,"messages":[{"role":"user","content":"hi"}]}`, open: 1},
		{name: "tools_element", prefix: `{"messages":[{"role":"user","content":"hi"}],"tools":[`, suffix: `]}`, open: 2},
		{name: "chat_template_kwargs_value", prefix: `{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"k":`, suffix: `}}`, open: 2},
		{name: "message_field", prefix: `{"messages":[{"role":"user","content":"hi","x":`, suffix: `}]}`, open: 3},
		{name: "tool_calls_element", prefix: `{"messages":[{"role":"user","content":"hi","tool_calls":[`, suffix: `]}]}`, open: 4},
		{name: "content_block_field", prefix: `{"messages":[{"role":"user","content":[{"type":"text","text":"a","x":`, suffix: `}]}]}`, open: 5},
		{name: "image_url_field", prefix: `{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"u","x":`, suffix: `}}]}]}`, open: 6},
		{name: "input_audio_field", prefix: `{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"d","x":`, suffix: `}}]}]}`, open: 6},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			for _, depth := range []int{maxDepth, maxDepth + 1} {
				n := depth - tc.open
				body := []byte(tc.prefix + strings.Repeat("[", n) + strings.Repeat("]", n) + tc.suffix)
				// cmp.Diff is quadratic on values this deep, so only acceptance
				// and error text are compared here.
				_, _, refErr := parseChatReference(t, body)
				_, _, gotErr := parseChatCompletionsBodyAndEnvelope(body)
				_, _, fastOK := parseChatCompletionsFast(body)
				if fmt.Sprint(gotErr) != fmt.Sprint(refErr) {
					t.Errorf("depth %d: error = %v, want %v", depth, gotErr, refErr)
				}
				if wantOK := depth <= maxDepth; (refErr == nil) != wantOK || fastOK != wantOK {
					t.Errorf("depth %d: reference error = %v, fast ok = %v, want accepted = %v", depth, refErr, fastOK, wantOK)
				}
			}
		})
	}
}

// FuzzParseChatCompletionsMatchesReference checks that the single-pass scanner
// and its fallback return the same typed body, payload map, and error text as
// UnmarshalExactCase and UnmarshalEnvelope for arbitrary input.
func FuzzParseChatCompletionsMatchesReference(f *testing.F) {
	// large is long enough for scanText to defer its copy.
	large := strings.Repeat("a", largeTextLen)
	for _, seed := range []string{
		`{"messages":[{"role":"user","content":"` + large + `","content":"y"},{"content":[{"text":"` + large + `\n"},{"text":"` + large + `é","text":null}]},{"content":"` + large + `"}],"tools":[{"a":1}]}`,
		`{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
		`{"model":"m","stream":true,"stream_options":{"include_usage":true},"temperature":0.5,"max_tokens":16,"prompt":"p","n":1e3,"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA","detail":"high"}}]}]}`,
		`{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAA","format":"wav"}},{"audio_url":"x"},{"video_url":{"url":"v"}},{"image_url":"i"}]}],"tools":[{"a":1}],"documents":[],"modalities":["text",null],"chat_template":"t","chat_template_kwargs":{"k":1},"cache_salt":"s","add_generation_prompt":true,"continue_final_message":false,"return_assistant_tokens_mask":null}`,
		`{"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"1"}],"reasoning":"x","reasoning_content":""},null]}`,
		`{"messages":[{"role":"user","content":[{"type":"text","text":"a","type":null},null]}]}`,
		`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"a","url":null}}]}]}`,
		`{"messages":[{"role":"user","content":"x","content":"y"}],"cache_salt":"a","cache_salt":"b"}`,
		`{"messages":[{"role":"user","content":"x"}],"messages":null}`,
		`{"Messages":[{"Role":"user","Content":"x"}],"messages":[{"role":"user","content":"\u00e9\ud800"}],"model":"\u006d"}`,
		`{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"a"},"input_audio":{"format":"wav"}}]}]}`,
		"{\"messages\":[{\"role\":\"user\",\"content\":\"bad \xff utf8\"}]}",
		`{"messages":[{"role":"user","content":"hi"}],"tools":{}}`,
		`{"modalities":["audio"],"modalities":[null],"messages":[{"role":"user","content":"hi"}]}`,
		`{"messages":[{"role":"user","content":[{"type":"text","text":"a\nb","text":"c"},{"text":"d","text":null}],"content":[{"text":"e"}]},{"content":"x","content":"y"}],"tools":[{"a":1}],"documents":[[]]}`,
		`{"messages":[{"role":"user","content":123}]}`,
		`{"messages":[]}`,
		`{"messages": [ {"role" : "user" , "content" : "hi" } ] } `,
		`{"messages":[{"role":"user","content":"hi"}],}`,
		`[]`,
		``,
	} {
		f.Add([]byte(seed))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		assertChatParity(t, body)
	})
}
