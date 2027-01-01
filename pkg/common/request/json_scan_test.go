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
	"fmt"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

// splitJSONObject collects VisitJSONObjectBytes's top-level members into a raw map
// so unit, fuzz, and boundary tests can compare the single-pass scanner
// directly against encoding/json.
func splitJSONObject(data []byte) (map[string]json.RawMessage, bool) {
	var fields map[string]json.RawMessage
	ok, _ := VisitJSONObjectBytes(data, func(key []byte, raw json.RawMessage) error {
		if fields == nil {
			fields = make(map[string]json.RawMessage, 8)
		}
		fields[string(key)] = raw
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

func TestVisitJSONObjectNumbersFieldScanner(t *testing.T) {
	cases := []struct {
		name     string
		data     string
		rejected string // key whose value the scanner refuses
		wantOK   bool
		wantSafe bool
		want     map[string]string
	}{
		{
			name:     "numbers_in_scanned_values_are_not_checked",
			data:     ` {"heavy":[1e999],"n":1,"s":"x"} `,
			wantOK:   true,
			wantSafe: true,
			want:     map[string]string{"heavy": `[1e999]`, "n": `1`, "s": `"x"`},
		},
		{
			name:   "numbers_in_other_values_are_checked",
			data:   `{"n":1e999,"heavy":[1]}`,
			wantOK: true,
			want:   map[string]string{"heavy": `[1]`, "n": `1e999`},
		},
		{
			name:     "escaped_key",
			data:     `{"he\u0061vy":"x"}`,
			wantOK:   true,
			wantSafe: true,
			want:     map[string]string{"heavy": `"x"`},
		},
		{
			name:     "scanner_refuses_the_value",
			data:     `{"n":1,"heavy":{}}`,
			rejected: "heavy",
			wantSafe: true,
			want:     map[string]string{"n": `1`},
		},
		{
			name:     "value_is_missing",
			data:     `{"heavy": `,
			wantSafe: true,
			want:     map[string]string{},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data := []byte(tc.data)
			scan := func(key []byte, i int) (int, bool) {
				if string(key) != "heavy" {
					return i, true
				}
				end, _, ok := ScanJSONValue(data, i, 1)
				return end, ok && string(key) != tc.rejected
			}
			got := map[string]string{}
			ok, safe, err := VisitJSONObjectNumbers(data, scan, func(key []byte, raw json.RawMessage, _ bool) error {
				got[string(key)] = string(raw)
				return nil
			})
			if ok != tc.wantOK || safe != tc.wantSafe || err != nil {
				t.Errorf("VisitJSONObjectNumbers() = (%v, %v, %v), want (%v, %v, nil)", ok, safe, err, tc.wantOK, tc.wantSafe)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("visited members mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestVisitJSONObjectNumbersFieldScannerOutOfRange(t *testing.T) {
	data := []byte(`{"heavy":[1]}`)
	for _, end := range []int{-1, 0, len(data) + 1} {
		scan := func([]byte, int) (int, bool) { return end, true }
		ok, _, err := VisitJSONObjectNumbers(data, scan, func(_ []byte, raw json.RawMessage, _ bool) error {
			t.Errorf("end %d: visited value %q", end, raw)
			return nil
		})
		if ok || err != nil {
			t.Errorf("end %d: VisitJSONObjectNumbers() = (%v, _, %v), want (false, _, nil)", end, ok, err)
		}
	}
}

func TestVisitJSONObjectBytes(t *testing.T) {
	data := []byte(`{"choices":[1,2],"ind\u0065x":3,"a\"b":"c"}`)
	want, valid := splitJSONObject(data)
	got := make(map[string]json.RawMessage)
	ok, err := VisitJSONObjectBytes(data, func(key []byte, raw json.RawMessage) error {
		if cap(key) != len(key) || cap(raw) != len(raw) {
			t.Errorf("uncapped member %q", key)
		}
		got[string(key)] = raw
		return nil
	})
	if err != nil || !ok || !valid {
		t.Fatalf("unexpected parse result %v, %v", ok, err)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("fields (-want +got)\n%s", diff)
	}
}

func TestVisitJSONObjectCallbackErrorStops(t *testing.T) {
	t.Parallel()
	sentinel := errors.New("stop")
	visited := 0
	ok, err := VisitJSONObjectBytes([]byte(`{"a":1,"b":2,"c":3}`), func([]byte, json.RawMessage) error {
		visited++
		return sentinel
	})
	if !ok || !errors.Is(err, sentinel) || visited != 1 {
		t.Fatalf("VisitJSONObjectBytes() = (%v, %v, visited=%d), want (true, sentinel, 1)", ok, err, visited)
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

func TestScanJSONString_SWARAllBytesAndOffsets(t *testing.T) {
	t.Parallel()

	// Test every possible byte value (0x00..0xff) at every lane offset (0..15)
	// inside a string longer than 8 bytes to cover every SWAR word alignment.
	for b := 0; b <= 0xff; b++ {
		for offset := range 16 {
			var buf []byte
			buf = append(buf, '"')
			for range offset {
				buf = append(buf, 'A')
			}
			buf = append(buf, byte(b))
			if byte(b) == '\\' {
				buf = append(buf, 'n')
			}
			for range 16 {
				buf = append(buf, 'B')
			}
			buf = append(buf, '"')

			end, plain, ok := ScanJSONString(buf, 0)
			switch {
			case b < 0x20:
				if ok {
					t.Fatalf("byte 0x%02x at offset %d: ScanJSONString ok = true, want false", b, offset)
				}
			case b == '"':
				wantEnd := 1 + offset + 1
				if !ok || !plain || end != wantEnd {
					t.Fatalf("quote at offset %d: got (end=%d, plain=%v, ok=%v), want (%d, true, true)", offset, end, plain, ok, wantEnd)
				}
			case b == '\\':
				if !ok || plain || end != len(buf) {
					t.Fatalf("backslash at offset %d: got (end=%d, plain=%v, ok=%v), want (%d, false, true)", offset, end, plain, ok, len(buf))
				}
			case b >= 0x80:
				if !ok || plain || end != len(buf) {
					t.Fatalf("non-ASCII 0x%02x at offset %d: got (end=%d, plain=%v, ok=%v), want (%d, false, true)", b, offset, end, plain, ok, len(buf))
				}
			default:
				if !ok || !plain || end != len(buf) {
					t.Fatalf("plain ASCII 0x%02x at offset %d: got (end=%d, plain=%v, ok=%v), want (%d, true, true)", b, offset, end, plain, ok, len(buf))
				}
			}
		}
	}
}

// scanJSONStringByteByByte is scanJSONString without the eight-byte scan.
func scanJSONStringByteByByte(data []byte, i int) (int, bool, bool) {
	if i >= len(data) || data[i] != '"' {
		return 0, false, false
	}
	plain := true
	for i++; i < len(data); {
		c := data[i]
		switch {
		case c == '"':
			return i + 1, plain, true
		case c < 0x20:
			return 0, false, false
		case c >= 0x80:
			plain = false
			i++
		case c != '\\':
			i++
		case i+1 >= len(data):
			return 0, false, false
		default:
			plain = false
			switch data[i+1] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
				i += 2
			case 'u':
				if i+5 >= len(data) || !isHexDigit(data[i+2]) || !isHexDigit(data[i+3]) ||
					!isHexDigit(data[i+4]) || !isHexDigit(data[i+5]) {
					return 0, false, false
				}
				i += 6
			default:
				return 0, false, false
			}
		}
	}
	return 0, false, false
}

// TestScanJSONString_BytePairsAtEveryOffset checks every pair of byte values at
// every offset within an eight-byte word against a byte-by-byte scan and
// json.Valid, covering how the word scan resumes after each kind of byte.
func TestScanJSONString_BytePairsAtEveryOffset(t *testing.T) {
	t.Parallel()

	buf := make([]byte, 0, 32)
	for offset := range 8 {
		for pair := range 1 << 16 {
			buf = append(buf[:0], '"')
			buf = append(buf, strings.Repeat("A", offset)...)
			buf = append(buf, byte(pair>>8), byte(pair))
			buf = append(buf, "BBBBBBBBB\""...)

			end, plain, ok := ScanJSONString(buf, 0)
			wantEnd, wantPlain, wantOK := scanJSONStringByteByByte(buf, 0)
			if end != wantEnd || plain != wantPlain || ok != wantOK {
				t.Fatalf("ScanJSONString(%q) = (%d, %v, %v), want (%d, %v, %v)", buf, end, plain, ok, wantEnd, wantPlain, wantOK)
			}
			if ok && end == len(buf) && !json.Valid(buf) {
				t.Fatalf("ScanJSONString(%q) accepted a string json.Valid rejects", buf)
			}
			if !ok && json.Valid(buf) {
				t.Fatalf("ScanJSONString(%q) rejected a string json.Valid accepts", buf)
			}
		}
	}
}

func TestDecodeValidJSONString_MatchesStdlib(t *testing.T) {
	t.Parallel()

	cases := []string{
		`""`,
		`"plain ascii"`,
		`"\"\\\/\b\f\n\r\t"`,
		`"line1\nline2\t\"quoted\"\\end"`,
		`"trailing\\"`,
		`"路由器把请求发送到负载最低的节点。"`,
		`"mixed 路由器\n\"ok\" 日本語"`,
		`"\u0000\u001f\u003cdiv\u003e\u0026\u007f"`,
		`"\u4e2d\u6587\u00e9\u00E9\ufffd"`,
		`"\uD83D\uDE00"`,
		`"\ud83d\ude00-\uD800\uDC00-\uDBFF\uDFFF"`,
		`"\uD800"`,
		`"\uDC00"`,
		`"\uD800abc"`,
		`"\uD83D\u0041"`,
		`"\uDC00\uD800"`,
		`"\uD800\uD83D\uDE00"`,
		`"\uD83D\uD83D\uDE00\uDC00"`,
		`"a` + "\xff" + `b"`,
		`"a` + "\xff" + `\nb\u003c"`,
		`"` + "\xed\xa0\x80" + `"`,
		`"` + "\xc0\xaf\xe0\x80\xaf\xf5\x80\x80\x80" + `"`,
		// Inputs the direct decoder rejects use the json.Unmarshal fallback.
		``,
		`"`,
		`"\"`,
		`ab`,
		`"\x"`,
		`"\u123"`,
		`"\uD83D\u"`,
		`"\uD83D\u12"`,
		`"\uD83D\uZZZZ"`,
	}

	for _, tc := range cases {
		raw := []byte(tc)
		var want string
		_ = json.Unmarshal(raw, &want)
		if got := DecodeValidJSONString(raw, false); got != want {
			t.Errorf("DecodeValidJSONString(%q, false) = %q, want %q", tc, got, want)
		}
		if end, plain, ok := ScanJSONString(raw, 0); ok && end == len(raw) {
			if got := DecodeValidJSONString(raw, plain); got != want {
				t.Errorf("DecodeValidJSONString(%q, %v) = %q, want %q", tc, plain, got, want)
			}
		}
	}

	// Cover every BMP code unit, including control chars and all lone surrogates.
	for cp := range 1 << 16 {
		raw := fmt.Appendf(nil, `"\u%04x"`, cp)
		var want string
		_ = json.Unmarshal(raw, &want)
		if got := DecodeValidJSONString(raw, false); got != want {
			t.Fatalf("DecodeValidJSONString(%q, false) = %q, want %q", raw, got, want)
		}
	}
}

func TestDecodeValidJSONString_OneAlloc(t *testing.T) {
	escaped, err := json.Marshal(strings.Repeat("{\"k\":\"v\",\"t\":\"a\nb\"}\n", 64))
	if err != nil {
		t.Fatal(err)
	}
	cjk, err := json.Marshal(strings.Repeat("路由器把请求发送到负载最低的节点。", 64))
	if err != nil {
		t.Fatal(err)
	}
	pad := strings.Repeat("a", 64)
	cases := []struct {
		name string
		raw  []byte
	}{
		{name: "escaped_json", raw: escaped},
		{name: "raw_cjk", raw: cjk},
		{name: "quote", raw: []byte(`"` + pad + `\""`)},
		{name: "backslash", raw: []byte(`"` + pad + `\\"`)},
		{name: "slash", raw: []byte(`"` + pad + `\/"`)},
		{name: "backspace", raw: []byte(`"` + pad + `\b"`)},
		{name: "formfeed", raw: []byte(`"` + pad + `\f"`)},
		{name: "carriage_return", raw: []byte(`"` + pad + `\r"`)},
		{name: "newline", raw: []byte(`"` + pad + `\n"`)},
		{name: "tab", raw: []byte(`"` + pad + `\t"`)},
		{name: "unicode_lower_hex", raw: []byte(`"` + pad + `\u003c\u00e9"`)},
		{name: "unicode_upper_hex", raw: []byte(`"` + pad + `\u003C\u00E9"`)},
		{name: "surrogate_pair", raw: []byte(`"` + pad + `\uD83D\uDE00"`)},
		{name: "lone_surrogate", raw: []byte(`"` + pad + `\uD800"`)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var want string
			if err := json.Unmarshal(tc.raw, &want); err != nil {
				t.Fatalf("json.Unmarshal: %v", err)
			}
			if _, ok := unescapeValidUTF8JSON(tc.raw[1 : len(tc.raw)-1]); !ok {
				t.Fatal("unescapeValidUTF8JSON returned ok=false, expected direct decode")
			}
			var got string
			allocs := testing.AllocsPerRun(50, func() {
				got = DecodeValidJSONString(tc.raw, false)
			})
			if got != want {
				t.Errorf("DecodeValidJSONString = %q, want %q", got, want)
			}
			if allocs != 1 {
				t.Errorf("DecodeValidJSONString allocs = %v, want 1", allocs)
			}
		})
	}
}

func TestDecodeValidJSONString_TrimsEscapeHeavy(t *testing.T) {
	htmlEscaped, err := json.Marshal(strings.Repeat("<div>a < b && c > d</div>", 64))
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name string
		raw  []byte
	}{
		{name: "escaped_cjk", raw: []byte(`"` + strings.Repeat(`\u4e2d`, 1024) + `"`)},
		{name: "html_escaped", raw: htmlEscaped},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var want string
			if err := json.Unmarshal(tc.raw, &want); err != nil {
				t.Fatalf("json.Unmarshal: %v", err)
			}
			if _, ok := unescapeValidUTF8JSON(tc.raw[1 : len(tc.raw)-1]); !ok {
				t.Fatal("unescapeValidUTF8JSON returned ok=false, expected direct decode")
			}
			var got string
			allocs := testing.AllocsPerRun(50, func() {
				got = DecodeValidJSONString(tc.raw, false)
			})
			if got != want {
				t.Errorf("DecodeValidJSONString = %q, want %q", got, want)
			}
			if allocs != 2 {
				t.Errorf("DecodeValidJSONString allocs = %v, want 2", allocs)
			}
		})
	}
}

func FuzzDecodeValidJSONString(f *testing.F) {
	for _, seed := range []string{
		`""`, `"hello"`, `"a\nb\"c\\d\/e\bf\fg\rh\ti"`,
		`"\u003c\u003e\u0026"`, `"\uD83D\uDE00"`, `"\uD800\uD83D\uDE00"`,
		`"日本語\n测试"`, "\"a\xffb\"", "\"a\xff\\nb\"",
	} {
		f.Add([]byte(seed))
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		end, plain, ok := ScanJSONString(data, 0)
		if !ok || end != len(data) {
			return
		}
		var want string
		_ = json.Unmarshal(data, &want)
		if got := DecodeValidJSONString(data, plain); got != want {
			t.Fatalf("DecodeValidJSONString(%q, %v) = %q, want %q", data, plain, got, want)
		}
		if got := DecodeValidJSONString(data, false); got != want {
			t.Fatalf("DecodeValidJSONString(%q, false) = %q, want %q", data, got, want)
		}
	})
}
