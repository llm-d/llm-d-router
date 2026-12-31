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

package anthropic

import (
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
)

// parseReference decodes the envelope and then every typed field of body, the
// result and errors that ParseRequest must reproduce.
func parseReference(body []byte) (map[string]any, *request.MessagesRequest, error) {
	payload, err := parserutil.UnmarshalEnvelope(body, "system")
	if err != nil {
		return nil, nil, fmt.Errorf("error unmarshaling request body: %w", err)
	}
	// Decode errors contain the name of this type.
	type MessagesRequest struct {
		Messages  []request.AnthropicMessage `json:"messages"`
		System    request.AnthropicContent   `json:"system"`
		Tools     []request.AnthropicTool    `json:"tools"`
		CacheSalt string                     `json:"cache_salt"`
	}
	var req MessagesRequest
	if err := request.UnmarshalExactCase(body, &req); err != nil {
		var typeErr *json.UnmarshalTypeError
		if errors.As(err, &typeErr) && typeErr.Field != "" {
			err = &fwkrh.RequestFieldError{Field: typeErr.Field, Err: err}
		}
		return nil, nil, fmt.Errorf("error parsing messages request: %w", err)
	}
	if len(req.Messages) == 0 {
		return nil, nil, errors.New("invalid messages request: must have at least one message")
	}
	if _, err := reqcommon.StreamRequested(payload); err != nil {
		return nil, nil, fmt.Errorf("invalid messages stream field: %w", err)
	}
	want := (&request.MessagesRequest{CacheSalt: req.CacheSalt}).
		WithMessages(req.Messages).WithSystem(req.System).WithTools(req.Tools)
	return payload, want, nil
}

func assertParity(t *testing.T, body []byte) {
	t.Helper()
	wantPayload, want, wantErr := parseReference(body)
	got, err := NewAnthropicParser().ParseRequest(t.Context(), body, map[string]string{":path": reqcommon.PathMessages})
	if wantErr != nil {
		if err == nil || err.Error() != wantErr.Error() {
			t.Fatalf("error = %v, want %v for body %q", err, wantErr, body)
		}
		var gotField, wantField *fwkrh.RequestFieldError
		if errors.As(err, &gotField) != errors.As(wantErr, &wantField) || (wantField != nil && gotField.Field != wantField.Field) {
			t.Fatalf("field error = %v, want %v for body %q", gotField, wantField, body)
		}
		return
	}
	if err != nil {
		t.Fatalf("error = %v, want none for body %q", err, body)
	}
	if diff := cmp.Diff(request.PayloadMap(wantPayload), got.Body.Payload); diff != "" {
		t.Errorf("payload mismatch for body %q (-want +got):\n%s", body, diff)
	}
	assertSameMessages(t, want, got.Body.Messages)
}

// parityBodies are accepted bodies whose decoded value depends on how
// encoding/json treats null, repeated keys, escapes, or invalid UTF-8.
var parityBodies = []struct{ name, body string }{
	{name: "all_fields", body: `{"model":"m","max_tokens":8,"cache_salt":"s","system":[{"type":"text","text":"a\"b"}],` +
		`"tools":[{"name":"n","description":"d","input_schema":{"b":1,"a":[1e400]},"strict":true,"defer_loading":false}],` +
		`"messages":[{"role":"user","content":"h\u00e9\n"},{"role":"assistant","content":[{"type":"thinking","thinking":"t"},` +
		`{"type":"tool_use","id":"i","name":"n","input":{"z":1,"a":2}}]},{"role":"user","content":[` +
		`{"type":"tool_result","tool_use_id":"i","content":[{"type":"text","text":"r"}]},{"type":"image","source":{"type":"url","url":"u"}}]}]}`},
	{name: "null_fields", body: `{"messages":[{"role":"user","content":"hi"}],"system":null,"tools":null,"cache_salt":null}`},
	{name: "null_items", body: `{"messages":[null,{"role":null,"content":null},{"content":[null,{"type":null,"source":null,"content":null}]}],"tools":[null,{"strict":null}]}`},
	{name: "empty_items", body: `{"messages":[{}],"system":[],"tools":[]}`},
	{name: "empty_strings", body: `{"messages":[{"role":"","content":""}],"system":"","cache_salt":""}`},
	{name: "unknown_and_other_case_keys", body: `{"messages":[{"Role":1,"role":"user","x":[{}],"content":[{"Text":1,"text":"a"}]}],"Tools":1,"System":1,"tools":[{"Name":1}]}`},
	{name: "whitespace", body: " {\n\"messages\" : [ { \"role\" : \"user\" , \"content\" : [ { \"text\" : \"a\" } ] } ] ,\t\"system\" : \"s\" }\r\n"},
	{name: "escaped_keys", body: `{"mess\u0061ges":[{"r\u006fle":"user","c\u006fntent":[{"t\u0065xt":"a"}]}],"syst\u0065m":"s"}`},
	{name: "invalid_utf8", body: "{\"messages\":[{\"role\":\"\xff\",\"content\":\"a\xff\\ud800b\",\"\xff\":1}],\"system\":\"\xfe\",\"tools\":[{\"input_schema\":\"\xff\"}]}"},
	{name: "repeated_messages", body: `{"messages":[{"role":"user","content":"a"},{"role":"b"}],"messages":[{"content":[{"text":"c"}]}]}`},
	{name: "repeated_system", body: `{"messages":[{}],"system":"a","system":[{"text":"b"}]}`},
	{name: "repeated_tools", body: `{"messages":[{}],"tools":[{"name":"a","strict":true}],"tools":[{"description":"b"}]}`},
	{name: "null_after_value", body: `{"messages":[{}],"cache_salt":"s","cache_salt":null,"system":"a","system":null}`},
	{name: "repeated_keys_in_items", body: `{"messages":[{"role":"a","role":"b","role":null,"content":"x","content":[{"text":"a","text":null}],"content":null}]}`},
	{name: "number_outside_float64", body: `{"messages":[{}],"temperature":1e400,"system":"s"}`},
	{name: "deep_input", body: `{"messages":[{"content":[{"input":` + strings.Repeat("[", 9000) + strings.Repeat("]", 9000) + `}]}]}`},
}

func TestAnthropicParser_LazyFieldsMatchFullDecode(t *testing.T) {
	for _, tt := range parityBodies {
		t.Run(tt.name, func(t *testing.T) {
			if _, _, err := parseReference([]byte(tt.body)); err != nil {
				t.Fatalf("reference error = %v", err)
			}
			assertParity(t, []byte(tt.body))
		})
	}
}

func FuzzAnthropicParserMatchesFullDecode(f *testing.F) {
	for _, tt := range parityBodies {
		f.Add([]byte(tt.body))
	}
	for _, body := range []string{
		``, `null`, `[]`, `{"messages":[`, `{"messages":[]}`, `{"messages":[ ]}`, `{"messages":[1]}`, `{"messages":{}}`,
		`{"messages":[{"role":1}],"system":5}`, `{"system":{},"messages":[{"content":{}}],"tools":{}}`,
		`{"messages":[{"content":[{"text":1}]}],"tools":[{"strict":"x"}]}`, `{"messages":[{}],"cache_salt":1,"stream":1}`,
		`{"mess\u0061ges":[1]}`, `{"messages":`, `{"messages":[{}]`, `{"messages":[{}],"system":"s"`,
	} {
		f.Add([]byte(body))
	}
	f.Fuzz(func(t *testing.T, body []byte) {
		assertParity(t, body)
	})
}

// The shapes list the fields of these Go types by hand. A field missing from its
// shape would let a value of the wrong type pass ParseRequest and read as zero.
func TestAnthropicParser_ShapesCoverEveryField(t *testing.T) {
	for _, tt := range []struct {
		name   string
		goType reflect.Type
		format string
	}{
		{name: "message", goType: reflect.TypeFor[request.AnthropicMessage](), format: `{"messages":[{%q:%s}]}`},
		{name: "message_block", goType: reflect.TypeFor[request.AnthropicContentBlock](), format: `{"messages":[{"content":[{%q:%s}]}]}`},
		{name: "system_block", goType: reflect.TypeFor[request.AnthropicContentBlock](), format: `{"messages":[{}],"system":[{%q:%s}]}`},
		{name: "tool", goType: reflect.TypeFor[request.AnthropicTool](), format: `{"messages":[{}],"tools":[{%q:%s}]}`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			for _, field := range reflect.VisibleFields(tt.goType) {
				key, _, _ := strings.Cut(field.Tag.Get("json"), ",")
				for _, value := range []string{`null`, `"x"`, `1`, `true`, `[]`, `[1]`, `[{}]`, `{}`} {
					assertParity(t, fmt.Appendf(nil, tt.format, key, value))
				}
			}
		})
	}
}

// Every field of MessagesRequest needs a case in parseMessagesEnvelope and in
// MessagesRequest.UnmarshalJSON. The repeated key takes the full decode.
func TestAnthropicParser_SetsEveryField(t *testing.T) {
	for _, field := range reflect.VisibleFields(reflect.TypeFor[request.MessagesRequest]()) {
		if !field.IsExported() {
			continue
		}
		key, _, _ := strings.Cut(field.Tag.Get("json"), ",")
		for _, format := range []string{`{"messages":[{}],%q:"x"}`, `{"messages":[{}],"messages":[{}],%q:"x"}`} {
			body := fmt.Appendf(nil, format, key)
			got, err := NewAnthropicParser().ParseRequest(t.Context(), body, map[string]string{":path": reqcommon.PathMessages})
			if err != nil {
				t.Fatalf("ParseRequest(%s) error = %v", body, err)
			}
			if reflect.ValueOf(got.Body.Messages).Elem().FieldByIndex(field.Index).IsZero() {
				t.Errorf("%s is not set from %s", field.Name, body)
			}
		}
	}
}

// Parsing must not decode messages, system, or tools: its allocations do not
// depend on how many items they hold, unlike those of the first read. Later reads
// reuse the value.
func TestAnthropicParser_FieldsDecodedOnFirstRead(t *testing.T) {
	const (
		block = `{"type":"text","text":"say \"hi\""}`
		items = 200
	)
	repeat := func(item string, n int) string { return `[` + strings.Repeat(item+",", n-1) + item + `]` }
	for _, tt := range []struct {
		name string
		body func(n int) string
		read func(*request.MessagesRequest) int
	}{
		{
			name: "messages",
			body: func(n int) string {
				return `{"model":"m","system":null,"tools":null,"messages":` + repeat(`{"role":"user","content":[`+block+`]}`, n) + `}`
			},
			read: func(r *request.MessagesRequest) int { return len(r.Messages()) },
		},
		{
			name: "system",
			body: func(n int) string { return `{"messages":[{}],"system":` + repeat(block, n) + `}` },
			read: func(r *request.MessagesRequest) int { return len(r.System().Structured) },
		},
		{
			name: "tools",
			body: func(n int) string {
				return `{"messages":[{}],"tools":` + repeat(`{"name":"n","input_schema":{"type":"object"},"strict":true}`, n) + `}`
			},
			read: func(r *request.MessagesRequest) int { return len(r.Tools()) },
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			allocations := func(n, reads int) float64 {
				body := []byte(tt.body(n))
				return testing.AllocsPerRun(5, func() {
					result, err := NewAnthropicParser().ParseRequest(t.Context(), body, map[string]string{":path": reqcommon.PathMessages})
					if err != nil {
						t.Fatal(err)
					}
					for range reads {
						if got := tt.read(result.Body.Messages); got != n {
							t.Fatalf("read %d items, want %d", got, n)
						}
					}
				})
			}
			if one, many := allocations(1, 0), allocations(items, 0); many > one+items/2 {
				t.Errorf("ParseRequest allocations = %v for %d items, %v for one", many, items, one)
			}
			unread, once, twice := allocations(items, 0), allocations(items, 1), allocations(items, 2)
			if once < unread+items {
				t.Errorf("allocations with a read = %v, without = %v; want the read to decode the items", once, unread)
			}
			if twice > once+items/2 {
				t.Errorf("allocations with two reads = %v, with one = %v; want the items decoded once", twice, once)
			}
		})
	}
}
