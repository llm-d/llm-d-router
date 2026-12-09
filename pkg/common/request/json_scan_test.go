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

package request

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

// splitJSONObject collects VisitJSONObject's top-level members into a raw map
// so unit, fuzz, and boundary tests can compare the single-pass scanner
// directly against encoding/json.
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

func TestDecodeValidJSONString(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name       string
		quoted     string
		plainASCII bool
		want       string
	}{
		{name: "plain_ascii", quoted: `"hello"`, plainASCII: true, want: "hello"},
		{name: "empty_string", quoted: `""`, plainASCII: true, want: ""},
		{name: "escaped", quoted: `"line\n\"q\"\uD83D\uDE00"`, plainASCII: false, want: "line\n\"q\"\U0001F600"},
		{name: "utf8", quoted: `"café"`, plainASCII: false, want: "café"},
		{name: "invalid_utf8", quoted: "\"a\xffb\"", plainASCII: false, want: "a\ufffdb"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := DecodeValidJSONString([]byte(tc.quoted), tc.plainASCII); got != tc.want {
				t.Errorf("DecodeValidJSONString(%q, %v) = %q, want %q", tc.quoted, tc.plainASCII, got, tc.want)
			}
		})
	}
}

func FuzzSplitJSONObjectMatchesUnmarshal(f *testing.F) {
	for _, input := range []string{
		`{}`, ` { } `, `null`, `[]`, `"text"`, `{`, `{} {}`,
		`{"a":1,"a":2}`, `{"model":"x","é":1,"\ud800":2}`,
		"{\"k\xff\":1}", `{"s":"a\"b\\c]}{[","n":-1.5e+3,"t":true,"f":false,"z":null}`,
		`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}}]}],"stream":true}`,
		"{\n\t\"a\" :\r\n[ 1 , {\"b\" : [ ] } ] ,\"c\":{}\n}",
	} {
		f.Add([]byte(input))
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		got, ok := splitJSONObject(data)
		var want map[string]json.RawMessage
		err := json.Unmarshal(data, &want)
		if !ok {
			// A declined object falls back to the copying json.Unmarshal path.
			if err == nil && want != nil {
				t.Fatalf("splitJSONObject declined object %q", data)
			}
			return
		}
		if err != nil {
			t.Fatalf("splitJSONObject accepted %q, json.Unmarshal: %v", data, err)
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("splitJSONObject(%q) mismatch (-json.Unmarshal +splitJSONObject):\n%s", data, diff)
		}
	})
}

func TestSplitJSONObjectValidationBoundaries(t *testing.T) {
	t.Parallel()

	invalid := []struct {
		name  string
		input string
	}{
		{name: "empty", input: ""},
		{name: "control_char_in_string", input: "{\"a\":\"x\x01y\"}"},
		{name: "control_char_in_key", input: "{\"a\nb\":1}"},
		{name: "invalid_escape", input: `{"a":"\x20"}`},
		{name: "short_unicode_escape", input: `{"a":"\u123"}`},
		{name: "non_hex_unicode_escape", input: `{"a":"\u123g"}`},
		{name: "unterminated_escape", input: `{"a":"\`},
		{name: "leading_zero_number", input: `{"a":01}`},
		{name: "negative_leading_zero", input: `{"a":-01}`},
		{name: "bare_minus", input: `{"a":-}`},
		{name: "leading_plus", input: `{"a":+1}`},
		{name: "trailing_decimal_point", input: `{"a":1.}`},
		{name: "missing_exponent_digits", input: `{"a":1e+}`},
		{name: "bad_true_literal", input: `{"a":trux}`},
		{name: "bad_false_literal", input: `{"a":falsx}`},
		{name: "bad_null_literal", input: `{"a":nulx}`},
		{name: "adjacent_number_and_literal", input: `{"a":1true}`},
		{name: "double_decimal_number", input: `{"a":1.2.3}`},
		{name: "adjacent_zeroes", input: `{"a":00}`},
		{name: "double_exponent", input: `{"a":1e2e3}`},
		{name: "nested_adjacent_number_and_literal", input: `{"a":[1true]}`},
		{name: "mismatched_closing_brace", input: `{"a":[1}`},
		{name: "mismatched_closing_bracket", input: `{"a":{"b":1]}`},
		{name: "trailing_comma_object", input: `{"a":1,}`},
		{name: "trailing_comma_array", input: `{"a":[1,]}`},
		{name: "missing_colon", input: `{"a" 1}`},
		{name: "non_string_key", input: `{1:2}`},
		{name: "trailing_token", input: `{"a":1} true`},
		{name: "exceeds_max_nesting_depth_array", input: `{"a":` + strings.Repeat("[", maxJSONNestingDepth) + strings.Repeat("]", maxJSONNestingDepth) + `}`},
		{name: "exceeds_max_nesting_depth_object", input: `{"a":` + strings.Repeat(`{"a":`, maxJSONNestingDepth) + `1` + strings.Repeat(`}`, maxJSONNestingDepth) + `}`},
		{name: "exceeds_max_nesting_depth_empty_array", input: `{"a":` + strings.Repeat("[", maxJSONNestingDepth-1) + `[]` + strings.Repeat("]", maxJSONNestingDepth-1) + `}`},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			data := []byte(tc.input)
			if json.Valid(data) {
				t.Fatalf("encoding/json accepted expected-invalid input %q", tc.input)
			}
			if _, ok := splitJSONObject(data); ok {
				t.Fatalf("splitJSONObject accepted invalid input %q", tc.input)
			}
			if _, err := DecodeRequestBody(data, nil); err == nil {
				t.Fatalf("DecodeRequestBody accepted invalid input %q", tc.input)
			}
		})
	}

	for _, tc := range []struct {
		name  string
		input string
	}{
		{
			name:  "nested_arrays",
			input: `{"a":` + strings.Repeat("[", maxJSONNestingDepth-1) + strings.Repeat("]", maxJSONNestingDepth-1) + `}`,
		},
		{
			name:  "nested_objects",
			input: `{"a":` + strings.Repeat(`{"a":`, maxJSONNestingDepth-1) + `1` + strings.Repeat(`}`, maxJSONNestingDepth-1) + `}`,
		},
		{
			name:  "nested_empty_objects",
			input: `{"a":` + strings.Repeat(`{"a":`, maxJSONNestingDepth-2) + `{}` + strings.Repeat(`}`, maxJSONNestingDepth-2) + `}`,
		},
	} {
		t.Run("at_limit_"+tc.name, func(t *testing.T) {
			t.Parallel()
			data := []byte(tc.input)
			if !json.Valid(data) {
				t.Fatalf("encoding/json rejected input at maxJSONNestingDepth=%d", maxJSONNestingDepth)
			}
			if _, ok := splitJSONObject(data); !ok {
				t.Fatalf("splitJSONObject rejected valid input at maxJSONNestingDepth=%d", maxJSONNestingDepth)
			}
		})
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

func TestCountJSONObjectKeys(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name  string
		input string
		want  int
	}{
		{name: "empty_object", input: `{}`, want: 0},
		{name: "empty_object_with_whitespace", input: " \t{\n\r }\n ", want: 0},
		{name: "single_key", input: `{"a":1}`, want: 1},
		{name: "multiple_scalar_keys", input: `{"a":1,"b":"two","c":true,"d":null}`, want: 4},
		{name: "duplicate_keys_counted_as_raw_members", input: `{"a":1,"a":2}`, want: 2},
		{name: "nested_objects_and_arrays", input: `{"team":{"type":"choice","criteria":{"billing":null,"shipping":[1,2,{"x":"}"}]}},"urgent":{"type":"noul"}}`, want: 2},
		{name: "escaped_quotes_and_backslashes", input: `{"k\"1":"a\"b\\c}{","k\\2":"\\\"","k3":42}`, want: 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := CountJSONObjectKeys([]byte(tt.input))
			if !ok || got != tt.want {
				t.Errorf("CountJSONObjectKeys(%q) = (%d, %v), want (%d, true)", tt.input, got, ok, tt.want)
			}
		})
	}

	for _, bad := range []string{
		"", "[]", "{", `{"a"`, `{"a":`, `{"a":1`, `{"a":}`, `{1:2}`,
		`{"a":1,}`, `{"a":1 "b":2}`, `{"unterminated`, `{} trailing`, `{"a":1} trailing`,
		`{"k":"\\\"}`,
	} {
		got, ok := CountJSONObjectKeys([]byte(bad))
		if ok || got != 0 {
			t.Errorf("CountJSONObjectKeys(%q) = (%d, %v), want (0, false)", bad, got, ok)
		}
	}
}
