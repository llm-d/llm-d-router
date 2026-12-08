/*
Copyright 2026 The Kubernetes Authors.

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

package parserutil

import (
	"encoding/json"
	"errors"
	"runtime"
	"runtime/debug"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestUnmarshalUsesNumber(t *testing.T) {
	var got any
	if err := Unmarshal([]byte(`{"integer":9007199254740993,"nested":[1.5]}  `), &got); err != nil {
		t.Fatalf("Unmarshal() error = %v", err)
	}

	want := map[string]any{
		"integer": json.Number("9007199254740993"),
		"nested":  []any{json.Number("1.5")},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Unmarshal() mismatch (-want +got):\n%s", diff)
	}
}

func TestUnmarshalEnvelope(t *testing.T) {
	got, err := UnmarshalEnvelope([]byte(` {
 "model": "m", "stream": true, "seed": 9007199254740993, "null": null, "prompt": "raw\ntext",
 "tools": [ {"parameters": {"z": 1e0, "a": 2}} ],
 "extra": { "z": "last", "a": "<first>" }
}`), "prompt")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"model": "m", "stream": true, "seed": json.Number("9007199254740993"), "null": nil, "prompt": json.RawMessage(`"raw\ntext"`),
		"tools": json.RawMessage(`[ {"parameters": {"z": 1e0, "a": 2}} ]`),
		"extra": json.RawMessage(`{ "z": "last", "a": "<first>" }`),
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("envelope mismatch (-want +got):\n%s", diff)
	}
	for _, input := range []string{"{", "[]", "{} {}", "{} trailing"} {
		if _, err := UnmarshalEnvelope([]byte(input), "prompt"); err == nil {
			t.Errorf("accepted invalid envelope %q", input)
		}
	}
}

func TestUnmarshalEnvelopeScalars(t *testing.T) {
	input := `{"prompt":"line\n\"quoted\" \\ \uD83D\uDE00","greeting":"café","clé":"plain","bad_utf8":"a` + "\xff" + `b","stream":false,"max_tokens":8,"seed":-9007199254740993,"large":1e1000,"fraction":-1.50e-2,"empty":"","null":null}`
	var want map[string]any
	if err := Unmarshal([]byte(input), &want); err != nil {
		t.Fatal(err)
	}
	got, err := UnmarshalEnvelope([]byte(input), "system")
	if err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Fatalf("scalar mismatch (-want +got):\n%s", diff)
	}
}

func FuzzJSONMapAcceptance(f *testing.F) {
	for _, input := range []string{
		`{}`, `null`, `[]`, `true`, `"text"`, `{`,
		`{"prompt":[1,2],"seed":1e1000}`, `{"prompt":null,"seed":-9007199254740993}`,
		`{"prompt":"\uD800","prompt":{"z":1,"a":2}}`,
		`{"prompt":[1,2,]}`, `{} {}`, `{} trailing`,
	} {
		f.Add([]byte(input))
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		var fields map[string]json.RawMessage
		wantErr := Unmarshal(data, &fields)
		for _, decode := range []func([]byte) (map[string]any, error){
			func(data []byte) (map[string]any, error) { return UnmarshalEnvelope(data, "prompt") },
			func(data []byte) (map[string]any, error) { return UnmarshalMapWithRawField(data, "prompt") },
		} {
			_, err := decode(data)
			if (err == nil) != (wantErr == nil) {
				t.Fatalf("acceptance differs: map decoder = %v, raw-field decoder = %v", wantErr, err)
			}
			if errors.Is(wantErr, ErrTrailingData) && !errors.Is(err, ErrTrailingData) {
				t.Fatalf("error = %v, want trailing-data classification", err)
			}
		}
	})
}

const maxJSONNestingDepth = 10000

// splitObject collects VisitJSONObject's top-level members into a raw map so fuzz
// and boundary tests can compare the fast-path scanner directly against
// encoding/json.
func splitObject(data []byte) (map[string]json.RawMessage, bool) {
	fields := make(map[string]json.RawMessage)
	ok, _ := reqcommon.VisitJSONObject(data, func(key string, raw json.RawMessage, _ bool) error {
		fields[key] = raw
		return nil
	})
	if !ok {
		return nil, false
	}
	return fields, true
}

func FuzzSplitObjectMatchesUnmarshal(f *testing.F) {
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
		got, ok := splitObject(data)
		var want map[string]json.RawMessage
		err := json.Unmarshal(data, &want)
		if !ok {
			// A declined object falls back to the copying json.Unmarshal path.
			if err == nil && want != nil {
				t.Fatalf("splitObject declined object %q", data)
			}
			return
		}
		if err != nil {
			t.Fatalf("splitObject accepted %q, json.Unmarshal: %v", data, err)
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Fatalf("splitObject(%q) mismatch (-json.Unmarshal +splitObject):\n%s", data, diff)
		}
	})
}

func TestVisitArrayElements(t *testing.T) {
	t.Parallel()
	data := []byte(` [ "plain" , "a\"b\\c][", {"k":[1,2]}, null , 42 ] `)
	var elems []json.RawMessage
	ok, err := VisitArrayElements(data, func(elem json.RawMessage) error {
		elems = append(elems, elem)
		return nil
	})
	if err != nil || !ok {
		t.Fatalf("VisitArrayElements() = (%v, %v), want (true, nil)", ok, err)
	}
	var want []json.RawMessage
	if err := json.Unmarshal(data, &want); err != nil {
		t.Fatal(err)
	}
	if diff := cmp.Diff(want, elems); diff != "" {
		t.Fatalf("elements mismatch (-want +got):\n%s", diff)
	}
	for i, elem := range elems {
		if cap(elem) != len(elem) {
			t.Errorf("elem[%d] cap = %d, want %d", i, cap(elem), len(elem))
		}
	}

	// Empty array succeeds with zero elements.
	visited := 0
	ok, err = VisitArrayElements([]byte(" [ ] "), func(json.RawMessage) error {
		visited++
		return nil
	})
	if err != nil || !ok || visited != 0 {
		t.Fatalf("empty array = (%v, %v, visited=%d), want (true, nil, 0)", ok, err, visited)
	}

	// Callback error stops iteration and is returned unchanged.
	sentinel := errors.New("stop")
	count := 0
	ok, err = VisitArrayElements([]byte(`[1,2,3]`), func(json.RawMessage) error {
		count++
		return sentinel
	})
	if !ok || !errors.Is(err, sentinel) || count != 1 {
		t.Fatalf("early stop = (%v, %v, count=%d), want (true, sentinel, 1)", ok, err, count)
	}

	// Malformed inputs report ok=false without panicking.
	for _, bad := range []string{"", "{}", "[", "[1", `["unterminated`, "[1 2]", "[1,]", "[1] trailing", `["\\\"]`} {
		ok, err := VisitArrayElements([]byte(bad), func(json.RawMessage) error { return nil })
		if err != nil || ok {
			t.Errorf("VisitArrayElements(%q) = (%v, %v), want (false, nil)", bad, ok, err)
		}
	}
}

func TestUnmarshalEnvelopeSharesInput(t *testing.T) {
	data := []byte(`{"model":"m","messages":[{"role":"user","content":"hello"}],"prompt":"text"}`)
	got, err := UnmarshalEnvelope(data, "prompt")
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"messages", "prompt"} {
		raw := got[key].(json.RawMessage)
		start := strings.Index(string(data), string(raw))
		if &raw[0] != &data[start] {
			t.Errorf("%s is a copy, want a slice of the input", key)
		}
		if cap(raw) != len(raw) {
			t.Errorf("%s capacity = %d, want %d so an append cannot write into the input", key, cap(raw), len(raw))
		}
	}
}

func TestUnmarshalEnvelopeStringAllocations(t *testing.T) {
	// Disable GC during measurement so the 240 KiB input does not trigger a GC
	// cycle that clears encoding/json's sync.Pool mid-sample. Under -race,
	// sync.Pool.Put still drops 1/4 of pooled decoders at random, so allow a small
	// constant margin while catching logarithmic buffer growth across input sizes.
	allocations := func(size int) float64 {
		data := []byte(`{"model":"m","max_tokens":1,"prompt":"` + strings.Repeat("x", size) + `"}`)
		runtime.GC()
		prev := debug.SetGCPercent(-1)
		defer debug.SetGCPercent(prev)
		return testing.AllocsPerRun(80, func() {
			if _, err := UnmarshalEnvelope(data, "prompt"); err != nil {
				t.Fatal(err)
			}
		})
	}
	small, large := allocations(1024), allocations(240*1024)
	if large > small+2 {
		t.Fatalf("string decoding allocations grow with input size: 1 KiB = %.0f, 240 KiB = %.0f", small, large)
	}
}

func BenchmarkUnmarshalEnvelope(b *testing.B) {
	for _, tc := range []struct {
		name string
		size int
	}{{"1KiB", 1024}, {"240KiB", 240 * 1024}} {
		b.Run(tc.name, func(b *testing.B) {
			data := []byte(`{"model":"m","max_tokens":1,"prompt":"` + strings.Repeat("x", tc.size) + `"}`)
			b.ReportAllocs()
			b.SetBytes(int64(len(data)))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := UnmarshalEnvelope(data, "prompt"); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestUnmarshalRejectsTrailingData(t *testing.T) {
	tests := []struct {
		name      string
		input     string
		wantError string
	}{
		{
			name:      "second JSON value",
			input:     `{} {}`,
			wantError: ErrTrailingData.Error(),
		},
		{
			name:      "malformed trailing data",
			input:     `{} trailing`,
			wantError: "unexpected trailing data after JSON value: invalid character 'a' in literal true (expecting 'u')",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got any
			err := Unmarshal([]byte(tt.input), &got)
			if !errors.Is(err, ErrTrailingData) {
				t.Fatalf("Unmarshal() error = %v, want unexpected trailing data", err)
			}
			if err.Error() != tt.wantError {
				t.Errorf("Unmarshal() error = %q, want %q", err, tt.wantError)
			}
		})
	}
}

func TestUnmarshalMapWithRawField(t *testing.T) {
	const (
		input    = `{"model":"test","token_ids":[[1.0, 2e0], [3,4]],"seed":9007199254740993,"nested":{"value":1.5}}`
		rawField = "token_ids"
		wantRaw  = `[[1.0, 2e0], [3,4]]`
	)

	var want map[string]any
	if err := Unmarshal([]byte(input), &want); err != nil {
		t.Fatalf("full decode error = %v", err)
	}

	got, err := UnmarshalMapWithRawField([]byte(input), rawField)
	if err != nil {
		t.Fatalf("UnmarshalMapWithRawField() error = %v", err)
	}

	raw, ok := got[rawField].(json.RawMessage)
	if !ok {
		t.Fatalf("%s type = %T, want json.RawMessage", rawField, got[rawField])
	}
	if string(raw) != wantRaw {
		t.Fatalf("%s = %s, want %s", rawField, raw, wantRaw)
	}

	var decoded any
	if err := Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("raw field decode error = %v", err)
	}
	got[rawField] = decoded
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("UnmarshalMapWithRawField() mismatch (-want +got):\n%s", diff)
	}
}

func TestUnmarshalMapWithRawFieldRejectsInvalidJSON(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		wantErr error
	}{
		{
			name:  "malformed raw field",
			input: `{"token_ids":[1,2,]}`,
		},
		{
			name:    "trailing value",
			input:   `{"token_ids":[1,2]} true`,
			wantErr: ErrTrailingData,
		},
		{
			name:  "non-object",
			input: `[1,2]`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := UnmarshalMapWithRawField([]byte(tt.input), "token_ids")
			if err == nil {
				t.Fatal("UnmarshalMapWithRawField() unexpectedly succeeded")
			}
			if tt.wantErr != nil && !errors.Is(err, tt.wantErr) {
				t.Fatalf("UnmarshalMapWithRawField() error = %v, want %v", err, tt.wantErr)
			}
		})
	}
}

func TestObjectField(t *testing.T) {
	want := map[string]any{"a": json.Number("1")}
	cases := map[string]struct {
		payload map[string]any
		want    map[string]any
		ok      bool
	}{
		"map":           {payload: map[string]any{"k": map[string]any{"a": 1}}, want: map[string]any{"a": 1}, ok: true},
		"raw object":    {payload: map[string]any{"k": json.RawMessage(`{"a":1}`)}, want: want, ok: true},
		"raw null":      {payload: map[string]any{"k": json.RawMessage(`null`)}},
		"raw array":     {payload: map[string]any{"k": json.RawMessage(`[1]`)}},
		"raw malformed": {payload: map[string]any{"k": json.RawMessage(`{`)}},
		"string":        {payload: map[string]any{"k": "x"}},
		"absent":        {payload: map[string]any{}},
		"nil payload":   {},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			got, ok := ObjectField(tc.payload, "k")
			if ok != tc.ok {
				t.Fatalf("ok = %v, want %v", ok, tc.ok)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Fatalf("ObjectField() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestSplitObject_ValidationBoundaries(t *testing.T) {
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
			data := []byte(tc.input)
			if json.Valid(data) {
				t.Fatalf("encoding/json accepted expected-invalid input %q", tc.input)
			}
			if _, ok := splitObject(data); ok {
				t.Fatalf("splitObject accepted invalid input %q", tc.input)
			}
			if _, err := UnmarshalEnvelope(data, "prompt"); err == nil {
				t.Fatalf("UnmarshalEnvelope accepted invalid input %q", tc.input)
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
			data := []byte(tc.input)
			if !json.Valid(data) {
				t.Fatalf("encoding/json rejected input at maxJSONNestingDepth=%d", maxJSONNestingDepth)
			}
			if _, ok := splitObject(data); !ok {
				t.Fatalf("splitObject rejected valid input at maxJSONNestingDepth=%d", maxJSONNestingDepth)
			}
		})
	}
}
