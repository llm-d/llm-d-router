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

package request

import (
	"bytes"
	"encoding/json"
	"errors"
	"reflect"
	"runtime"
	"runtime/debug"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func TestDecodeRequestBody(t *testing.T) {
	const body = `{"model":"m","max_tokens":5,"tools":{"b":{},"a":{}}}`

	tests := []struct {
		name      string
		raw       string
		inspected map[string]struct{}
		want      map[string]any
		wantErr   bool
	}{
		{
			name:      "inspected fields decoded, non-inspected kept as exact bytes",
			raw:       body,
			inspected: map[string]struct{}{"model": {}, "max_tokens": {}},
			want: map[string]any{
				"model":      "m",
				"max_tokens": float64(5),
				"tools":      json.RawMessage(`{"b":{},"a":{}}`),
			},
		},
		{
			name:      "caller-supplied set decides which fields are decoded",
			raw:       body,
			inspected: map[string]struct{}{"tools": {}},
			want: map[string]any{
				"model":      json.RawMessage(`"m"`),
				"max_tokens": json.RawMessage(`5`),
				"tools":      map[string]any{"b": map[string]any{}, "a": map[string]any{}},
			},
		},
		{
			name:      "nil inspected set keeps everything raw",
			raw:       body,
			inspected: nil,
			want: map[string]any{
				"model":      json.RawMessage(`"m"`),
				"max_tokens": json.RawMessage(`5`),
				"tools":      json.RawMessage(`{"b":{},"a":{}}`),
			},
		},
		{
			name:      "empty inspected set keeps everything raw",
			raw:       body,
			inspected: map[string]struct{}{},
			want: map[string]any{
				"model":      json.RawMessage(`"m"`),
				"max_tokens": json.RawMessage(`5`),
				"tools":      json.RawMessage(`{"b":{},"a":{}}`),
			},
		},
		{
			name:      "empty_object",
			raw:       `{}`,
			inspected: map[string]struct{}{"model": {}},
			want:      map[string]any{},
		},
		{
			name:      "whitespace_empty_object",
			raw:       " \t\r\n{ \n }\t ",
			inspected: map[string]struct{}{"model": {}},
			want:      map[string]any{},
		},
		{
			name:      "duplicate_keys_last_wins",
			raw:       `{"model":"first","messages":[1],"model":"second","messages":[2]}`,
			inspected: map[string]struct{}{"model": {}},
			want: map[string]any{
				"model":    "second",
				"messages": json.RawMessage(`[2]`),
			},
		},
		{
			name:      "escaped_key_matches_inspected",
			raw:       `{"\u006dodel":"m","tools":{"a":"b\"}\\\""}}`,
			inspected: map[string]struct{}{"model": {}},
			want: map[string]any{
				"model": "m",
				"tools": json.RawMessage(`{"a":"b\"}\\\""}`),
			},
		},
		{
			name:      "duplicate_inspected_overflow_then_valid",
			raw:       `{"model":1e1000,"model":"ok"}`,
			inspected: map[string]struct{}{"model": {}},
			want:      map[string]any{"model": "ok"},
		},
		{
			name:      "escaped_duplicate_inspected_overflow_then_valid",
			raw:       `{"\u006dodel":1e1000,"model":"ok"}`,
			inspected: map[string]struct{}{"model": {}},
			want:      map[string]any{"model": "ok"},
		},
		{
			name:      "inspected_field_overflow_errors",
			raw:       `{"model":1e1000}`,
			inspected: map[string]struct{}{"model": {}},
			wantErr:   true,
		},
		{name: "array body errors", raw: `[1,2]`, wantErr: true},
		{name: "null body errors", raw: `null`, wantErr: true},
		{name: "string body errors", raw: `"text"`, wantErr: true},
		{name: "invalid JSON errors", raw: `{`, wantErr: true},
		{name: "trailing_data_errors", raw: `{"model":"m"} {}`, wantErr: true},
		{name: "empty_input_errors", raw: ``, wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := DecodeRequestBody([]byte(tc.raw), tc.inspected)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("DecodeRequestBody(%s) = %v, want error", tc.raw, got)
				}
				return
			}
			if err != nil {
				t.Fatalf("DecodeRequestBody(%s) unexpected error: %v", tc.raw, err)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("DecodeRequestBody(%s) = %#v, want %#v", tc.raw, got, tc.want)
			}
		})
	}

	t.Run("non-inspected large integer round-trips byte-identical", func(t *testing.T) {
		raw := `{"seed":9007199254740993,"tools":{"zebra":{},"apple":{}}}`
		got, err := DecodeRequestBody([]byte(raw), map[string]struct{}{"model": {}})
		if err != nil {
			t.Fatalf("DecodeRequestBody(%s) unexpected error: %v", raw, err)
		}
		out, err := json.Marshal(got)
		if err != nil {
			t.Fatalf("json.Marshal: %v", err)
		}
		if string(out) != raw {
			t.Errorf("json.Marshal round-trip = %s, want %s", out, raw)
		}
		spliced, err := MarshalRequestBody(got)
		if err != nil {
			t.Fatalf("MarshalRequestBody: %v", err)
		}
		if string(spliced) != raw {
			t.Errorf("MarshalRequestBody round-trip = %s, want %s", spliced, raw)
		}
	})
}

func TestDecodeRequestBodyAliasesInputAndCapsCapacity(t *testing.T) {
	t.Parallel()
	data := []byte(`{"model":"Qwen/Qwen3-32B","messages":[{"role":"user","content":"hello"}],"tools":{"b":{},"a":{}}}`)
	orig := bytes.Clone(data)

	got, err := DecodeRequestBody(data, map[string]struct{}{"model": {}})
	if err != nil {
		t.Fatalf("DecodeRequestBody() error = %v", err)
	}
	for _, key := range []string{"messages", "tools"} {
		raw, ok := got[key].(json.RawMessage)
		if !ok {
			t.Fatalf("%s type = %T, want json.RawMessage", key, got[key])
		}
		start := bytes.Index(data, raw)
		if start < 0 {
			t.Fatalf("%s slice %q not found in input", key, raw)
		}
		if &raw[0] != &data[start] {
			t.Errorf("%s copied bytes instead of aliasing input", key)
		}
		if cap(raw) != len(raw) {
			t.Errorf("%s cap = %d, want %d so append cannot overwrite input", key, cap(raw), len(raw))
		}
		_ = append(raw, 'X')
	}
	if !bytes.Equal(data, orig) {
		t.Fatalf("appending to raw field modified input bytes")
	}
}

func TestDecodeRequestBodyAllocationsConstantAcrossPayloadSizes(t *testing.T) {
	inspected := map[string]struct{}{
		"model":          {},
		"stream":         {},
		"stream_options": {},
		"max_tokens":     {},
	}
	measure := func(msgSize int) float64 {
		data := []byte(`{"model":"Qwen/Qwen3-32B","stream":true,"max_tokens":256,"messages":[{"role":"user","content":"` +
			strings.Repeat("x", msgSize) + `"}]}`)
		runtime.GC()
		prev := debug.SetGCPercent(-1)
		defer debug.SetGCPercent(prev)
		return testing.AllocsPerRun(50, func() {
			if _, err := DecodeRequestBody(data, inspected); err != nil {
				t.Fatal(err)
			}
		})
	}

	small, large := measure(1<<10), measure(256<<10)
	if large > small+2 {
		t.Fatalf("allocations grew with messages size: 1KiB = %.0f, 256KiB = %.0f", small, large)
	}
}

func TestVisitJSONObjectCallbackErrorStops(t *testing.T) {
	t.Parallel()
	sentinel := errors.New("stop")
	visited := 0
	ok, err := VisitJSONObject([]byte(`{"a":1,"b":2,"c":3}`), func(string, json.RawMessage, bool) error {
		visited++
		return sentinel
	})
	if !ok || !errors.Is(err, sentinel) || visited != 1 {
		t.Fatalf("VisitJSONObject() = (%v, %v, visited=%d), want (true, sentinel, 1)", ok, err, visited)
	}
}

func splitJSONObject(data []byte) (map[string]json.RawMessage, bool) {
	var fields map[string]json.RawMessage
	ok, _ := VisitJSONObject(data, func(key string, raw json.RawMessage, _ bool) error {
		if fields == nil {
			fields = make(map[string]json.RawMessage, 8)
		}
		fields[key] = raw
		return nil
	})
	if !ok {
		return nil, false
	}
	if fields == nil {
		return make(map[string]json.RawMessage), true
	}
	return fields, true
}

func TestSplitJSONObject(t *testing.T) {
	t.Parallel()

	data := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`)
	fields, ok := splitJSONObject(data)
	if !ok {
		t.Fatalf("splitJSONObject() ok = false, want true")
	}
	want := map[string]json.RawMessage{
		"model":    json.RawMessage(`"m"`),
		"messages": json.RawMessage(`[{"role":"user","content":"hi"}]`),
	}
	if diff := cmp.Diff(want, fields); diff != "" {
		t.Fatalf("splitJSONObject() mismatch (-want +got):\n%s", diff)
	}
	raw := fields["messages"]
	start := bytes.Index(data, raw)
	if &raw[0] != &data[start] || cap(raw) != len(raw) {
		t.Errorf("messages slice does not alias data with capped capacity")
	}

	empty, ok := splitJSONObject([]byte(" { } "))
	if !ok || empty == nil || len(empty) != 0 {
		t.Fatalf("splitJSONObject(empty) = (%v, %v), want (non-nil empty map, true)", empty, ok)
	}

	for _, bad := range []string{"", "null", "[]", `"s"`, "{", `{} {}`} {
		if got, ok := splitJSONObject([]byte(bad)); ok || got != nil {
			t.Errorf("splitJSONObject(%q) = (%v, %v), want (nil, false)", bad, got, ok)
		}
	}
}

func TestVisitJSONArrayElements(t *testing.T) {
	t.Parallel()

	data := []byte(` [ "plain" , "a\"b\\c][", {"k":[1,2]}, null , 42 ] `)
	var elems []json.RawMessage
	ok, err := VisitJSONArrayElements(data, func(elem json.RawMessage) error {
		elems = append(elems, elem)
		return nil
	})
	if err != nil || !ok {
		t.Fatalf("VisitJSONArrayElements() = (%v, %v), want (true, nil)", ok, err)
	}
	var want []json.RawMessage
	if err := json.Unmarshal(data, &want); err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(want, elems); diff != "" {
		t.Fatalf("elements mismatch (-want +got):\n%s", diff)
	}
	for i, elem := range elems {
		start := bytes.Index(data, elem)
		if start < 0 || &elem[0] != &data[start] || cap(elem) != len(elem) {
			t.Errorf("elem[%d] does not alias input with capped capacity", i)
		}
	}

	visited := 0
	ok, err = VisitJSONArrayElements([]byte(" [ ] "), func(json.RawMessage) error {
		visited++
		return nil
	})
	if err != nil || !ok || visited != 0 {
		t.Fatalf("empty array = (%v, %v, visited=%d), want (true, nil, 0)", ok, err, visited)
	}

	sentinel := errors.New("stop")
	count := 0
	ok, err = VisitJSONArrayElements([]byte(`[1,2,3]`), func(json.RawMessage) error {
		count++
		return sentinel
	})
	if !ok || !errors.Is(err, sentinel) || count != 1 {
		t.Fatalf("early stop = (%v, %v, count=%d), want (true, sentinel, 1)", ok, err, count)
	}

	for _, bad := range []string{"", "{}", "[", "[1", `["unterminated`, "[1 2]", "[1,]", "[1] trailing", `["\\\"]`} {
		ok, err := VisitJSONArrayElements([]byte(bad), func(json.RawMessage) error { return nil })
		if err != nil || ok {
			t.Errorf("VisitJSONArrayElements(%q) = (%v, %v), want (false, nil)", bad, ok, err)
		}
	}
}

func FuzzDecodeRequestBodyMatchesUnmarshal(f *testing.F) {
	inspected := map[string]struct{}{"model": {}, "stream": {}, "max_tokens": {}}
	for _, input := range []string{
		`{}`, ` { } `, `null`, `[]`, `"text"`, `{`, `{} {}`,
		`{"model":"a","model":"b","a":1,"a":2}`,
		`{"model":1e1000}`,
		`{"model":1e1000,"model":"ok"}`,
		`{"\u006dodel":1e1000,"model":"ok"}`,
		`{"\u006dodel":"x","é":1,"\ud800":2}`,
		"{\"k\xff\":1}",
		"{\"model\":\"v\xff\",\"raw\":\"a\xffb\"}",
		`{"s":"a\"b\\c]}{[","n":-1.5e+3,"t":true,"f":false,"z":null}`,
		`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}}]}],"stream":true}`,
		"{\n\t\"a\" :\r\n[ 1 , {\"b\" : [ ] } ] ,\"c\":{}\n}",
	} {
		f.Add([]byte(input))
	}

	referenceDecode := func(raw []byte) (map[string]any, error) {
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(raw, &fields); err != nil {
			return nil, err
		}
		if fields == nil {
			return nil, errors.New("request body is not a JSON object")
		}
		parsed := make(map[string]any, len(fields))
		for k, v := range fields {
			if _, ok := inspected[k]; !ok {
				parsed[k] = v
				continue
			}
			var decoded any
			if err := json.Unmarshal(v, &decoded); err != nil {
				return nil, err
			}
			parsed[k] = decoded
		}
		return parsed, nil
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		got, gotErr := DecodeRequestBody(data, inspected)
		want, wantErr := referenceDecode(data)
		if (gotErr == nil) != (wantErr == nil) {
			t.Fatalf("DecodeRequestBody(%q) err=%v, want err=%v", data, gotErr, wantErr)
		}
		if gotErr != nil {
			return
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("DecodeRequestBody(%q) mismatch (-want +got):\n%s", data, diff)
		}
	})
}

func BenchmarkDecodeRequestBody(b *testing.B) {
	inspected := map[string]struct{}{
		FieldModel:            {},
		FieldStream:           {},
		FieldStreamOptions:    {},
		FieldPrompt:           {},
		FieldKVTransferParams: {},
		FieldECTransferParams: {},
		FieldSamplingParams:   {},
	}
	for _, tc := range []struct {
		name string
		size int
	}{
		{name: "Chat1KiB", size: 1 << 10},
		{name: "Chat64KiB", size: 64 << 10},
		{name: "Chat512KiB", size: 512 << 10},
	} {
		raw := []byte(`{"model":"Qwen/Qwen3-32B","stream":true,"stream_options":{"include_usage":true},"temperature":0.2,"top_p":0.95,"max_tokens":256,"messages":[{"role":"system","content":"` +
			strings.Repeat("Summarize the distributed systems latency budget and tail behavior across replication groups. ", tc.size/94+1) +
			`"},{"role":"user","content":"Provide a concise summary."}]}`)
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(raw)))
			for b.Loop() {
				out, err := DecodeRequestBody(raw, inspected)
				if err != nil {
					b.Fatal(err)
				}
				_ = out
			}
		})
	}
}
