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
			name:      "inspected_strings_decoded",
			raw:       "{\"model\":\"a\\u00e9\\n\",\"user\":\"\xff\"}",
			inspected: map[string]struct{}{"model": {}, "user": {}},
			want:      map[string]any{"model": "aé\n", "user": "\ufffd"},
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
			name:      "duplicate_inspected_valid_then_overflow",
			raw:       `{"model":"ok","model":1e1000}`,
			inspected: map[string]struct{}{"model": {}},
			wantErr:   true,
		},
		{
			name:      "escaped_duplicate_inspected_valid_then_overflow",
			raw:       `{"model":"ok","\u006dodel":1e1000}`,
			inspected: map[string]struct{}{"model": {}},
			wantErr:   true,
		},
		{
			name:      "escaped_string_in_fallback",
			raw:       `{"model":1e1000,"\u006dodel":"a\u00e9\n"}`,
			inspected: map[string]struct{}{"model": {}},
			want:      map[string]any{"model": "aé\n"},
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
	const english = "Summarize the distributed systems latency budget and tail behavior across replication groups. "
	for _, tc := range []struct {
		name string
		// unit is repeated to fill the system prompt; it is already JSON-escaped.
		unit string
		size int
	}{
		{name: "Chat1KiB", unit: english, size: 1 << 10},
		{name: "Chat64KiB", unit: english, size: 64 << 10},
		{name: "Chat512KiB", unit: english, size: 512 << 10},
		{name: "EscapedJSON1MiB", unit: `{\"tool\":\"search\",\"args\":{\"q\":\"pods\",\"n\":3}}\n`, size: 1 << 20},
		{name: "CJK1MiB", unit: "路由器把请求发送到负载最低的节点。", size: 1 << 20},
	} {
		raw := []byte(`{"model":"Qwen/Qwen3-32B","stream":true,"stream_options":{"include_usage":true},"temperature":0.2,"top_p":0.95,"max_tokens":256,"messages":[{"role":"system","content":"` +
			strings.Repeat(tc.unit, tc.size/len(tc.unit)+1) +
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

func TestTokenArraySurvivesSanitizedBodyReplacement(t *testing.T) {
	for _, tc := range []struct{ name, input string }{
		{"compact", "[1,2,3]"},
		{"normalized", "[1.0, 2e0,3]"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := []byte(`{"prompt":` + tc.input + `,"kv_transfer_params":{"data":"` + strings.Repeat("x", 65536) + `"}}`)
			body, err := DecodeRequestBodyWithTokenIDs(raw, map[string]struct{}{FieldPrompt: {}})
			if err != nil {
				t.Fatal(err)
			}
			StripTransferParams(body)
			clear(raw)
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != `{"prompt":[1,2,3]}` {
				t.Fatalf("sanitized body = %s", got)
			}
		})
	}
}

func TestPaddedTokenArrayStorage(t *testing.T) {
	for _, tc := range []struct{ name, input, want string }{
		{"long_exponent", "1e+" + strings.Repeat("0", 4<<20) + "1", "10"},
		{"negative_exponent", "10E-" + strings.Repeat("0", 64) + "1", "1"},
		{"zero_exponent", "-0e" + strings.Repeat("0", 64), "-0"},
		{"one_gap", "1," + strings.Repeat(" ", 4<<20) + "2", "1,2"},
		{"long_decimal", strings.Repeat("0."+strings.Repeat("0", 62)+",", 32767) + "0", strings.Repeat("0,", 32767) + "0"},
		{"distributed", strings.Repeat("0"+strings.Repeat(" ", 62)+",", 32767) + "0", strings.Repeat("0,", 32767) + "0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := []byte(`{"prompt":[` + tc.input + `]}`)
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			body, err := DecodeRequestBodyWithTokenIDs(raw, map[string]struct{}{FieldPrompt: {}})
			if err != nil {
				t.Fatal(err)
			}
			got, err := MarshalRequestBody(body)
			runtime.ReadMemStats(&after)
			if err != nil || string(got) != `{"prompt":[`+tc.want+`]}` {
				t.Fatalf("unexpected body of length %d, error = %v", len(got), err)
			}
			if n := after.TotalAlloc - before.TotalAlloc; n > 1<<20 {
				t.Fatalf("padded tokens allocated %d bytes, want at most 1 MiB", n)
			}
		})
	}
}
