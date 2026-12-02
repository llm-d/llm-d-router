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
	"fmt"
	"math"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"
)

type definedStringMarshaler string

func (d definedStringMarshaler) MarshalJSON() ([]byte, error) {
	return json.Marshal("defined:" + string(d))
}

type sampleStruct struct {
	Name  string `json:"name"`
	Count int    `json:"count"`
}

type customValueMarshaler struct {
	Label string
}

func (c customValueMarshaler) MarshalJSON() ([]byte, error) {
	return json.Marshal("val:" + c.Label)
}

type customPtrMarshaler struct {
	Label string
}

func (c *customPtrMarshaler) MarshalJSON() ([]byte, error) {
	return json.Marshal("ptr:" + c.Label)
}

var errCustomMarshal = errors.New("custom marshal failure")

type failingMarshaler struct{}

func (failingMarshaler) MarshalJSON() ([]byte, error) {
	return nil, errCustomMarshal
}

func TestMarshalRequestBody_NilAndEmpty(t *testing.T) {
	tests := []struct {
		name string
		body map[string]any
		want string
	}{
		{name: "nil map", body: nil, want: "null"},
		{name: "empty map", body: map[string]any{}, want: "{}"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := MarshalRequestBody(tc.body)
			if err != nil {
				t.Fatalf("MarshalRequestBody unexpected error: %v", err)
			}
			wantStd, err := json.Marshal(tc.body)
			if err != nil {
				t.Fatalf("json.Marshal unexpected error: %v", err)
			}
			if string(got) != tc.want {
				t.Errorf("MarshalRequestBody = %s, want %s", got, tc.want)
			}
			if !bytes.Equal(got, wantStd) {
				t.Errorf("MarshalRequestBody = %s, json.Marshal = %s", got, wantStd)
			}
		})
	}
}

func TestMarshalRequestBody_ScalarsAndSlicesParity(t *testing.T) {
	var nilTokens []uint32
	emptyTokens := []uint32{}

	body := map[string]any{
		"a_nil":          nil,
		"b_bool_true":    true,
		"c_bool_false":   false,
		"d_string":       "meta-llama/Llama-3.1-70B-Instruct",
		"e_int_zero":     0,
		"f_int_neg":      -42,
		"g_int64_min":    int64(math.MinInt64),
		"h_int64_max":    int64(math.MaxInt64),
		"i_int32_min":    int32(math.MinInt32),
		"j_int32_max":    int32(math.MaxInt32),
		"k_uint64_max":   uint64(math.MaxUint64),
		"l_uint32_max":   uint32(math.MaxUint32),
		"m_tokens_nil":   nilTokens,
		"n_tokens_empty": emptyTokens,
		"o_tokens_vals":  []uint32{0, 1, 42, 128000, math.MaxUint32},
	}

	got, err := MarshalRequestBody(body)
	if err != nil {
		t.Fatalf("MarshalRequestBody: %v", err)
	}
	want, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("mismatch:\n got: %s\nwant: %s", got, want)
	}
}

func TestMarshalRequestBody_MoreThan16KeysSorted(t *testing.T) {
	body := make(map[string]any, 25)
	for i := 24; i >= 0; i-- {
		body[fmt.Sprintf("key_%02d", i)] = i
	}
	got, err := MarshalRequestBody(body)
	if err != nil {
		t.Fatalf("MarshalRequestBody: %v", err)
	}
	want, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("mismatch:\n got: %s\nwant: %s", got, want)
	}
}

func TestMarshalRequestBody_StringEscapingParity(t *testing.T) {
	var allControls strings.Builder
	for b := range byte(0x20) {
		allControls.WriteByte(b)
	}
	cases := []struct {
		name string
		val  string
	}{
		{name: "empty", val: ""},
		{name: "plain ascii", val: "hello world 0123456789 !#$%'()*+,-./:;=?@[]^_`{|}~"},
		{name: "del 0x7f", val: "a\x7fb"},
		{name: "all controls 0x00..0x1f", val: allControls.String()},
		{name: "quotes and backslashes", val: `say "hi" \ path\to\file`},
		{name: "html sensitive", val: "<script>a & b > c</script>"},
		{name: "line and paragraph separators", val: "a\u2028b\u2029c"},
		{name: "valid multibyte utf8", val: "hello world \u4e16\u754c \u043f\u0440\u0438\u0432\u0435\u0442 \U0001f680"},
		{name: "mixed escapes and utf8", val: "\t\"<\u4e16>\n\u2028\x00\b\f\r\\&"},
	}

	for _, tc := range cases {
		t.Run("value_"+tc.name, func(t *testing.T) {
			body := map[string]any{"v": tc.val}
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatalf("MarshalRequestBody: %v", err)
			}
			want, err := json.Marshal(body)
			if err != nil {
				t.Fatalf("json.Marshal: %v", err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("value %q:\n got: %s\nwant: %s", tc.val, got, want)
			}
		})
		t.Run("key_"+tc.name, func(t *testing.T) {
			body := map[string]any{tc.val: 1}
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatalf("MarshalRequestBody: %v", err)
			}
			want, err := json.Marshal(body)
			if err != nil {
				t.Fatalf("json.Marshal: %v", err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("key %q:\n got: %s\nwant: %s", tc.val, got, want)
			}
		})
	}
}

func TestMarshalRequestBody_InvalidUTF8(t *testing.T) {
	cases := []struct {
		name string
		val  string
		want string
	}{
		{name: "single invalid byte", val: "a\xffb", want: `{"k":"a\ufffdb"}`},
		{name: "two invalid bytes", val: "\xff\xfe", want: `{"k":"\ufffd\ufffd"}`},
		{name: "truncated 3-byte utf8", val: "x\xe2\x80y", want: `{"k":"x\ufffd\ufffdy"}`},
		{name: "mixed valid and invalid", val: "\u4e16\x80\U0001f680\xff", want: "{\"k\":\"\u4e16\\ufffd\U0001f680\\ufffd\"}"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			body := map[string]any{"k": tc.val}
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatalf("MarshalRequestBody: %v", err)
			}
			if !json.Valid(got) {
				t.Fatalf("output is not valid JSON: %s", got)
			}
			if string(got) != tc.want {
				t.Errorf("got %s, want %s", got, tc.want)
			}
			stdOut, err := json.Marshal(body)
			if err != nil {
				t.Fatalf("json.Marshal: %v", err)
			}
			var gotDecoded, stdDecoded any
			if err := json.Unmarshal(got, &gotDecoded); err != nil {
				t.Fatalf("unmarshal got: %v", err)
			}
			if err := json.Unmarshal(stdOut, &stdDecoded); err != nil {
				t.Fatalf("unmarshal std: %v", err)
			}
			if !reflect.DeepEqual(gotDecoded, stdDecoded) {
				t.Errorf("semantic mismatch: got %#v, want %#v", gotDecoded, stdDecoded)
			}
		})
	}
}

func TestMarshalRequestBody_FloatsParityAndErrors(t *testing.T) {
	f64Vals := []float64{
		0.0,
		math.Copysign(0, -1),
		1.0,
		-1.5,
		1e-10,
		1e-9,
		1e-8,
		1e-7,
		1e-6,
		1e20,
		1e21,
		-1e-7,
		-1e-6,
		-0.0000012345678901234567,
		-1e20,
		-1e21,
		math.Pi,
		math.MaxFloat64,
		math.SmallestNonzeroFloat64,
	}
	for _, f := range f64Vals {
		t.Run(fmt.Sprintf("f64_%g", f), func(t *testing.T) {
			body := map[string]any{"f": f}
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatalf("MarshalRequestBody(%v): %v", f, err)
			}
			want, err := json.Marshal(body)
			if err != nil {
				t.Fatalf("json.Marshal(%v): %v", f, err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("f64 %v: got %s, want %s", f, got, want)
			}
		})
	}

	f32Vals := []float32{
		0.0,
		float32(math.Copysign(0, -1)),
		1.0,
		-1.5,
		1e-10,
		1e-9,
		1e-8,
		1e-7,
		1e-6,
		1e20,
		1e21,
		-1e-7,
		-1e-6,
		-0.0000012345678901234567,
		-1e20,
		-1e21,
		math.MaxFloat32,
		math.SmallestNonzeroFloat32,
	}
	for _, f := range f32Vals {
		t.Run(fmt.Sprintf("f32_%g", f), func(t *testing.T) {
			body := map[string]any{"f": f}
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatalf("MarshalRequestBody(%v): %v", f, err)
			}
			want, err := json.Marshal(body)
			if err != nil {
				t.Fatalf("json.Marshal(%v): %v", f, err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("f32 %v: got %s, want %s", f, got, want)
			}
		})
	}

	nonFinite := []struct {
		name string
		val  any
	}{
		{name: "f64_NaN", val: math.NaN()},
		{name: "f64_+Inf", val: math.Inf(1)},
		{name: "f64_-Inf", val: math.Inf(-1)},
		{name: "f32_NaN", val: float32(math.NaN())},
		{name: "f32_+Inf", val: float32(math.Inf(1))},
		{name: "f32_-Inf", val: float32(math.Inf(-1))},
	}
	for _, tc := range nonFinite {
		t.Run(tc.name, func(t *testing.T) {
			_, err := MarshalRequestBody(map[string]any{"temp": tc.val})
			if err == nil {
				t.Fatalf("expected error for %s", tc.name)
			}
			if !strings.Contains(err.Error(), "temp") {
				t.Errorf("error %q should mention field name", err)
			}
		})
	}
}

func TestMarshalRequestBody_JSONNumber(t *testing.T) {
	valid := []json.Number{
		"",
		"0",
		"-0",
		"42",
		"-9007199254740993",
		"9007199254740993",
		"3.14159",
		"0.0",
		"1e10",
		"1E+10",
		"-2.5e-7",
	}
	for _, num := range valid {
		t.Run("valid_"+string(num), func(t *testing.T) {
			body := map[string]any{"n": num}
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatalf("MarshalRequestBody(%q): %v", num, err)
			}
			want, err := json.Marshal(body)
			if err != nil {
				t.Fatalf("json.Marshal(%q): %v", num, err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("json.Number(%q): got %s, want %s", num, got, want)
			}
		})
	}

	invalid := []json.Number{
		"NaN",
		"Infinity",
		"01",
		"-01",
		"+1",
		"1.",
		".5",
		"1.e5",
		"1e",
		"1e+",
		"1e-",
		"1e+a",
		"1ea",
		" 1 ",
		"abc",
		"-",
		"1.2.3",
	}
	for _, num := range invalid {
		t.Run("invalid_"+string(num), func(t *testing.T) {
			if _, err := MarshalRequestBody(map[string]any{"n": num}); err == nil {
				t.Errorf("expected error for invalid json.Number(%q)", num)
			}
		})
	}

	t.Run("invalid number error omits raw value", func(t *testing.T) {
		const secret = "SECRET_TOKEN_12345"
		_, err := MarshalRequestBody(map[string]any{"secret_field": json.Number(secret)})
		if err == nil {
			t.Fatal("expected error for invalid json.Number")
		}
		if !strings.Contains(err.Error(), "secret_field") {
			t.Errorf("error %q should contain field name", err)
		}
		if strings.Contains(err.Error(), secret) {
			t.Errorf("error %q must not contain raw json.Number value", err)
		}
	})
}

func TestMarshalRequestBody_RawMessage(t *testing.T) {
	var nilRaw json.RawMessage
	var nilPtr *json.RawMessage
	ptrToNil := &nilRaw
	emptyRaw := json.RawMessage{}
	ptrToEmpty := &emptyRaw
	wsRaw := json.RawMessage(" \t\r\n")
	ptrToWS := &wsRaw
	paddedRaw := json.RawMessage(" \t\r\n{\"zebra\":1,\"apple\":9007199254740993,\"html\":\"<b>a&b</b>\"}\r\n\t ")
	ptrToPadded := &paddedRaw

	t.Run("nil forms encode as null", func(t *testing.T) {
		body := map[string]any{
			"a_nil_raw":    nilRaw,
			"b_nil_ptr":    nilPtr,
			"c_ptr_to_nil": ptrToNil,
		}
		got, err := MarshalRequestBody(body)
		if err != nil {
			t.Fatalf("MarshalRequestBody: %v", err)
		}
		want := `{"a_nil_raw":null,"b_nil_ptr":null,"c_ptr_to_nil":null}`
		if string(got) != want {
			t.Fatalf("got %s, want %s", got, want)
		}
	})

	t.Run("empty and RFC whitespace-only error", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			val  any
		}{
			{name: "empty raw", val: emptyRaw},
			{name: "ptr to empty raw", val: ptrToEmpty},
			{name: "rfc ws raw", val: wsRaw},
			{name: "ptr to rfc ws raw", val: ptrToWS},
		} {
			t.Run(tc.name, func(t *testing.T) {
				_, err := MarshalRequestBody(map[string]any{"raw": tc.val})
				if err == nil {
					t.Fatalf("expected error for %s", tc.name)
				}
				if !strings.Contains(err.Error(), "raw") {
					t.Errorf("error %q should mention key", err)
				}
			})
		}
	})

	t.Run("splices trimmed raw verbatim preserving order html and large ints", func(t *testing.T) {
		body := map[string]any{
			"a_val": paddedRaw,
			"b_ptr": ptrToPadded,
		}
		got, err := MarshalRequestBody(body)
		if err != nil {
			t.Fatalf("MarshalRequestBody: %v", err)
		}
		wantObj := `{"zebra":1,"apple":9007199254740993,"html":"<b>a&b</b>"}`
		want := `{"a_val":` + wantObj + `,"b_ptr":` + wantObj + `}`
		if string(got) != want {
			t.Fatalf("got:\n%s\nwant:\n%s", got, want)
		}
	})

	t.Run("non-RFC whitespace is not trimmed", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			raw  string
		}{
			{name: "vertical tab and form feed", raw: "\v1\f"},
			{name: "unicode nbsp", raw: "\u00a01\u00a0"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got, err := MarshalRequestBody(map[string]any{"x": json.RawMessage(tc.raw)})
				if err != nil {
					t.Fatalf("MarshalRequestBody: %v", err)
				}
				want := `{"x":` + tc.raw + `}`
				if string(got) != want {
					t.Errorf("got %q, want %q", got, want)
				}
			})
		}
	})

	t.Run("no aliasing mutation of caller raw slice", func(t *testing.T) {
		orig := json.RawMessage(`{"role":"user","content":"hello"}`)
		snapshot := string(orig)
		out, err := MarshalRequestBody(map[string]any{"messages": orig})
		if err != nil {
			t.Fatalf("MarshalRequestBody: %v", err)
		}
		for i := range out {
			out[i] = 'X'
		}
		if string(orig) != snapshot {
			t.Fatalf("mutating output corrupted caller raw slice: got %q, want %q", orig, snapshot)
		}
	})
}

func TestMarshalRequestBody_CompositeFallbackAndErrors(t *testing.T) {
	body := map[string]any{
		"a_map":         map[string]any{"do_remote_decode": true, "port": 8080},
		"b_any_slice":   []any{"a", 1, true, nil},
		"c_str_slice":   []string{"stop1", "stop2"},
		"d_struct":      sampleStruct{Name: "s", Count: 3},
		"e_val_marshal": customValueMarshaler{Label: "v"},
		"f_ptr_marshal": &customPtrMarshaler{Label: "p"},
		"g_scalar":      "ok",
	}
	got, err := MarshalRequestBody(body)
	if err != nil {
		t.Fatalf("MarshalRequestBody: %v", err)
	}
	want, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("mismatch:\n got: %s\nwant: %s", got, want)
	}

	t.Run("unsupported chan error wrapped with key", func(t *testing.T) {
		_, err := MarshalRequestBody(map[string]any{"bad_chan": make(chan int)})
		if err == nil {
			t.Fatal("expected error")
		}
		if !strings.Contains(err.Error(), "bad_chan") {
			t.Errorf("error %q should contain field name", err)
		}
		var typeErr *json.UnsupportedTypeError
		if !errors.As(err, &typeErr) {
			t.Errorf("expected wrapped *json.UnsupportedTypeError, got %T: %v", err, err)
		}
	})

	t.Run("unsupported func error wrapped with key", func(t *testing.T) {
		_, err := MarshalRequestBody(map[string]any{"bad_fn": func() {}})
		if err == nil {
			t.Fatal("expected error")
		}
		if !strings.Contains(err.Error(), "bad_fn") {
			t.Errorf("error %q should contain field name", err)
		}
	})

	t.Run("custom marshaler error wrapped with key", func(t *testing.T) {
		_, err := MarshalRequestBody(map[string]any{"bad_custom": failingMarshaler{}})
		if err == nil {
			t.Fatal("expected error")
		}
		if !strings.Contains(err.Error(), "bad_custom") {
			t.Errorf("error %q should contain field name", err)
		}
		if !errors.Is(err, errCustomMarshal) {
			t.Errorf("expected errors.Is(err, errCustomMarshal), got %v", err)
		}
	})
}

func TestMarshalRequestBody_AdversarialEdgeCases(t *testing.T) {
	t.Run("plain byte slice base64 encodes instead of raw splicing", func(t *testing.T) {
		body := map[string]any{"data": []byte(`{"injected":true}`)}
		got, err := MarshalRequestBody(body)
		if err != nil {
			t.Fatalf("MarshalRequestBody: %v", err)
		}
		want, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("json.Marshal: %v", err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("got %s, want %s", got, want)
		}
	})

	t.Run("defined scalar type uses custom MarshalJSON", func(t *testing.T) {
		body := map[string]any{"s": definedStringMarshaler("abc")}
		got, err := MarshalRequestBody(body)
		if err != nil {
			t.Fatalf("MarshalRequestBody: %v", err)
		}
		want, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("json.Marshal: %v", err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("got %s, want %s", got, want)
		}
	})

	t.Run("typed nil pointers encode as null", func(t *testing.T) {
		var nilStr *string
		var nilInt *int
		var nilStruct *sampleStruct
		body := map[string]any{
			"a_str":    nilStr,
			"b_int":    nilInt,
			"c_struct": nilStruct,
		}
		got, err := MarshalRequestBody(body)
		if err != nil {
			t.Fatalf("MarshalRequestBody: %v", err)
		}
		want, err := json.Marshal(body)
		if err != nil {
			t.Fatalf("json.Marshal: %v", err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("got %s, want %s", got, want)
		}
	})

	t.Run("json.Number injection payloads rejected without echoing value", func(t *testing.T) {
		for _, bad := range []string{
			`1,"admin":true`,
			`1},"injected":{"a":1`,
			"1\x00",
		} {
			_, err := MarshalRequestBody(map[string]any{"num": json.Number(bad)})
			if err == nil {
				t.Errorf("expected error for json.Number(%q)", bad)
				continue
			}
			if strings.Contains(err.Error(), bad) {
				t.Errorf("error %q must not echo raw payload %q", err.Error(), bad)
			}
		}
	})

	t.Run("key counts 15 16 17 sort deterministically", func(t *testing.T) {
		for _, count := range []int{15, 16, 17} {
			body := make(map[string]any, count)
			for i := range count {
				body[fmt.Sprintf("k%02d", count-i)] = i
			}
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatalf("count=%d MarshalRequestBody: %v", count, err)
			}
			want, err := json.Marshal(body)
			if err != nil {
				t.Fatalf("count=%d json.Marshal: %v", count, err)
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("count=%d mismatch:\n got: %s\nwant: %s", count, got, want)
			}
		}
	})

	t.Run("invalid UTF-8 map keys replaced with ufffd", func(t *testing.T) {
		body := map[string]any{
			"bad\xffkey":     "v1",
			"trunc\xe2\x80k": "v2",
		}
		got, err := MarshalRequestBody(body)
		if err != nil {
			t.Fatalf("MarshalRequestBody: %v", err)
		}
		if !json.Valid(got) {
			t.Fatalf("invalid JSON output: %s", got)
		}
		if !bytes.Contains(got, []byte(`"bad\ufffdkey"`)) || !bytes.Contains(got, []byte(`"trunc\ufffd\ufffdk"`)) {
			t.Fatalf("expected \\ufffd escapes in keys, got: %s", got)
		}
	})

	t.Run("concurrent read-only calls race free", func(t *testing.T) {
		body := makePrefillDecodeBody(4 << 10)
		want, err := MarshalRequestBody(body)
		if err != nil {
			t.Fatalf("MarshalRequestBody: %v", err)
		}
		var wg sync.WaitGroup
		for range 16 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for range 20 {
					got, mErr := MarshalRequestBody(body)
					if mErr != nil {
						t.Errorf("MarshalRequestBody: %v", mErr)
						return
					}
					if !bytes.Equal(got, want) {
						t.Errorf("concurrent output mismatch")
						return
					}
				}
			}()
		}
		wg.Wait()
	})
}

func decodeJSONUseNumber(b []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	return v, nil
}

func FuzzMarshalRequestBody(f *testing.F) {
	f.Add("model", "gpt-4", 1.5, "42", `{"z":1,"a":2}`)
	f.Add("k\n\t\"<>", "a\x00\b\f\r\n\t\x1f<>&\u2028\u2029", math.Copysign(0, -1), "", `[1,2,3]`)
	f.Add("invalid\xffkey", "bad\xff\xfeutf8", 1e-7, "9007199254740993", ` "raw<>&" `)
	f.Add("num", "\u4e16\u754c\U0001f680", 1e21, "NaN", `{bad`)
	f.Add("edge", "plain", math.NaN(), "01", "   ")
	f.Add("inf", "x", math.Inf(1), "1e+", "true")
	f.Add("bigexp", "0", 1e-7, "1E700", "1e999")

	f.Fuzz(func(t *testing.T, key, strVal string, fVal float64, numStr, rawStr string) {
		// Non-raw parity check against json.Marshal.
		nonRaw := map[string]any{
			key:       strVal,
			"float":   fVal,
			"f32":     float32(fVal),
			"num":     json.Number(numStr),
			"flag":    true,
			"tokens":  []uint32{1, 2, 3},
			"nested":  map[string]any{"x": strVal},
			"nothing": nil,
		}
		got, err := MarshalRequestBody(nonRaw)
		stdOut, stdErr := json.Marshal(nonRaw)
		if (err != nil) != (stdErr != nil) {
			t.Fatalf("error mismatch: MarshalRequestBody err=%v, json.Marshal err=%v", err, stdErr)
		}
		if err == nil {
			if !json.Valid(got) {
				t.Fatalf("MarshalRequestBody produced invalid JSON: %s", got)
			}
			gotVal, uErr := decodeJSONUseNumber(got)
			if uErr != nil {
				t.Fatalf("unmarshal MarshalRequestBody output: %v", uErr)
			}
			stdVal, uErr := decodeJSONUseNumber(stdOut)
			if uErr != nil {
				t.Fatalf("unmarshal json.Marshal output: %v", uErr)
			}
			if !reflect.DeepEqual(gotVal, stdVal) {
				t.Fatalf("semantic mismatch:\n got: %#v\nwant: %#v", gotVal, stdVal)
			}
			// Byte-for-byte parity holds for all valid UTF-8 strings on both
			// jsonv2 (Go 1.27 default) and nojsonv2; invalid UTF-8 differs only
			// in whether U+FFFD is emitted as \ufffd or raw UTF-8 bytes.
			if utf8.ValidString(key) && utf8.ValidString(strVal) && !bytes.Equal(got, stdOut) {
				t.Fatalf("byte mismatch:\n got: %s\nwant: %s", got, stdOut)
			}
		}

		// Valid raw field splicing check.
		if json.Valid([]byte(rawStr)) {
			withRaw := map[string]any{
				"model": strVal,
				"raw":   json.RawMessage(rawStr),
			}
			rawGot, rawErr := MarshalRequestBody(withRaw)
			if rawErr != nil {
				t.Fatalf("MarshalRequestBody with valid raw %q failed: %v", rawStr, rawErr)
			}
			if !json.Valid(rawGot) {
				t.Fatalf("MarshalRequestBody with valid raw %q produced invalid JSON: %s", rawStr, rawGot)
			}
			rawStd, stdRawErr := json.Marshal(withRaw)
			if stdRawErr != nil {
				t.Fatalf("json.Marshal with valid raw %q failed: %v", rawStr, stdRawErr)
			}
			gotVal, uErr := decodeJSONUseNumber(rawGot)
			if uErr != nil {
				t.Fatalf("unmarshal rawGot: %v", uErr)
			}
			stdVal, uErr := decodeJSONUseNumber(rawStd)
			if uErr != nil {
				t.Fatalf("unmarshal rawStd: %v", uErr)
			}
			if !reflect.DeepEqual(gotVal, stdVal) {
				t.Fatalf("raw semantic mismatch:\n got: %#v\nwant: %#v", gotVal, stdVal)
			}
		}
	})
}

func makeRawMessages(targetBytes int) json.RawMessage {
	const chunk = `{"role":"user","content":"The quick brown fox jumps over the lazy dog in distributed inference routing."},`
	var b strings.Builder
	b.Grow(targetBytes + 256)
	b.WriteByte('[')
	for b.Len() < targetBytes {
		b.WriteString(chunk)
	}
	b.WriteString(`{"role":"user","content":"Summarize."}]`)
	return json.RawMessage(b.String())
}

func makeRawTools() json.RawMessage {
	return json.RawMessage(`[{"type":"function","function":{"name":"lookup","description":"Look up records","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"}},"required":["query"]}}}]`)
}

func makePrefillDecodeBody(messagesBytes int) map[string]any {
	return map[string]any{
		"model":       "meta-llama/Llama-3.1-70B-Instruct",
		"messages":    makeRawMessages(messagesBytes),
		"tools":       makeRawTools(),
		"stream":      true,
		"max_tokens":  1024,
		"min_tokens":  1,
		"temperature": 0.7,
		"kv_transfer_params": map[string]any{
			"do_remote_decode":  true,
			"do_remote_prefill": false,
			"remote_engine_id":  "engine-1",
			"remote_host":       "10.0.0.12",
			"remote_port":       8080,
		},
		"stream_options": map[string]any{
			"include_usage": true,
		},
	}
}

func makeTokens32KBody() map[string]any {
	tokens := make([]uint32, 32768)
	for i := range tokens {
		tokens[i] = uint32(1000 + (i*31)%128000)
	}
	return map[string]any{
		"model":            "meta-llama/Llama-3.1-70B-Instruct",
		"prompt_token_ids": tokens,
		"max_tokens":       1,
		"stream":           false,
		"temperature":      0.0,
	}
}

func allocedBytesPerRun(f func()) uint64 {
	const runs = 50
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	f() // warm up
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for range runs {
		f()
	}
	runtime.ReadMemStats(&after)
	return (after.TotalAlloc - before.TotalAlloc) / uint64(runs)
}

func TestMarshalRequestBody_AllocationsPureRawAndScalars(t *testing.T) {
	body := map[string]any{
		"model":       "meta-llama/Llama-3.1-70B-Instruct",
		"messages":    makeRawMessages(64 << 10),
		"tools":       makeRawTools(),
		"stream":      true,
		"max_tokens":  1024,
		"temperature": 0.7,
	}

	out, err := MarshalRequestBody(body)
	if err != nil {
		t.Fatalf("MarshalRequestBody: %v", err)
	}

	var sink []byte
	run := func() {
		var mErr error
		sink, mErr = MarshalRequestBody(body)
		if mErr != nil {
			t.Fatal(mErr)
		}
	}

	allocs := testing.AllocsPerRun(50, run)
	if allocs > 2 {
		t.Errorf("pure raw+scalar 64 KiB body allocated %.1f allocs/run, want <= 2", allocs)
	}
	bytesPerRun := allocedBytesPerRun(run)
	maxBytes := uint64(len(out)) + 16*1024 // allows Go runtime size-class rounding (e.g. 64 KiB -> 72 KiB), forbids 2x copy
	if bytesPerRun > maxBytes {
		t.Errorf("pure raw+scalar 64 KiB body allocated %d B/run (out=%d B), want <= %d B", bytesPerRun, len(out), maxBytes)
	}
	_ = sink
}

func TestMarshalRequestBody_AllocationsRealisticPrefillDecode(t *testing.T) {
	body := makePrefillDecodeBody(64 << 10)

	out, err := MarshalRequestBody(body)
	if err != nil {
		t.Fatalf("MarshalRequestBody: %v", err)
	}

	var sink []byte
	run := func() {
		var mErr error
		sink, mErr = MarshalRequestBody(body)
		if mErr != nil {
			t.Fatal(mErr)
		}
	}

	allocs := testing.AllocsPerRun(50, run)
	if allocs > 30 {
		t.Errorf("realistic 64 KiB prefill/decode body allocated %.1f allocs/run, want <= 30", allocs)
	}
	bytesPerRun := allocedBytesPerRun(run)
	// Output buffer (~65 KiB rounded to size class) plus tiny composite maps;
	// cloning or reformatting the 64 KiB raw messages would add >= 64 KiB.
	maxBytes := uint64(len(out)) + 20*1024
	if bytesPerRun > maxBytes {
		t.Errorf("realistic 64 KiB prefill/decode body allocated %d B/run (out=%d B), want <= %d B", bytesPerRun, len(out), maxBytes)
	}
	_ = sink
}

func TestMarshalRequestBody_AllocationsMaxWidthFloat64(t *testing.T) {
	// -0.0000012345678901234567 formats to 25 bytes; verify Pass 1 reserves
	// enough capacity so large raw bodies do not trigger growslice.
	body := map[string]any{
		"messages":    makeRawMessages(512 << 10),
		"temperature": -0.0000012345678901234567,
	}

	out, err := MarshalRequestBody(body)
	if err != nil {
		t.Fatalf("MarshalRequestBody: %v", err)
	}

	var sink []byte
	run := func() {
		var mErr error
		sink, mErr = MarshalRequestBody(body)
		if mErr != nil {
			t.Fatal(mErr)
		}
	}

	allocs := testing.AllocsPerRun(50, run)
	if allocs > 2 {
		t.Errorf("max-width float64 512 KiB body allocated %.1f allocs/run, want <= 2", allocs)
	}
	bytesPerRun := allocedBytesPerRun(run)
	maxBytes := uint64(len(out)) + 16*1024
	if bytesPerRun > maxBytes {
		t.Errorf("max-width float64 512 KiB body allocated %d B/run (out=%d B), want <= %d B", bytesPerRun, len(out), maxBytes)
	}
	_ = sink
}

func TestMarshalRequestBody_AllocationsLargeUint32Slice(t *testing.T) {
	tokens := make([]uint32, 32768)
	for i := range tokens {
		switch i % 5 {
		case 0:
			tokens[i] = math.MaxUint32 - uint32(i)
		case 1:
			tokens[i] = uint32(1_000_000 + i)
		case 2:
			tokens[i] = uint32(10_000_000 + i)
		case 3:
			tokens[i] = uint32(100_000_000 + i)
		default:
			tokens[i] = uint32(1_000_000_000 + i)
		}
	}
	body := map[string]any{
		"model":            "meta-llama/Llama-3.1-70B-Instruct",
		"prompt_token_ids": tokens,
	}

	out, err := MarshalRequestBody(body)
	if err != nil {
		t.Fatalf("MarshalRequestBody: %v", err)
	}

	var sink []byte
	run := func() {
		var mErr error
		sink, mErr = MarshalRequestBody(body)
		if mErr != nil {
			t.Fatal(mErr)
		}
	}

	allocs := testing.AllocsPerRun(50, run)
	if allocs > 2 {
		t.Errorf("large []uint32 32K body allocated %.1f allocs/run, want <= 2", allocs)
	}
	bytesPerRun := allocedBytesPerRun(run)
	maxBytes := uint64(len(out)) + 16*1024
	if bytesPerRun > maxBytes {
		t.Errorf("large []uint32 32K body allocated %d B/run (out=%d B), want <= %d B", bytesPerRun, len(out), maxBytes)
	}
	_ = sink
}

func TestUint32SliceEncodedLen_ExactBoundaries(t *testing.T) {
	boundaries := []uint32{
		0, 9,
		10, 99,
		100, 999,
		1_000, 9_999,
		10_000, 99_999,
		100_000, 999_999,
		1_000_000, 9_999_999,
		10_000_000, 99_999_999,
		100_000_000, 999_999_999,
		1_000_000_000, math.MaxUint32,
	}
	std, err := json.Marshal(boundaries)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	if got := uint32SliceEncodedLen(boundaries); got != len(std) {
		t.Errorf("uint32SliceEncodedLen(boundaries) = %d, want %d", got, len(std))
	}
	if got := uint32SliceEncodedLen([]uint32{}); got != 2 {
		t.Errorf("uint32SliceEncodedLen(empty) = %d, want 2", got)
	}
	if got := uint32SliceEncodedLen([]uint32{0}); got != 3 {
		t.Errorf("uint32SliceEncodedLen([0]) = %d, want 3", got)
	}
}

func BenchmarkMarshalRequestBody(b *testing.B) {
	workloads := []struct {
		name string
		body map[string]any
	}{
		{name: "Chat64KiB_PrefillDecode", body: makePrefillDecodeBody(64 << 10)},
		{name: "Chat512KiB_PrefillDecode", body: makePrefillDecodeBody(512 << 10)},
		{name: "Tokens32K", body: makeTokens32KBody()},
		{name: "Small1KiB", body: makePrefillDecodeBody(1 << 10)},
	}

	for _, w := range workloads {
		sample, err := MarshalRequestBody(w.body)
		if err != nil {
			b.Fatalf("setup %s: %v", w.name, err)
		}
		b.Run(w.name+"/MarshalRequestBody", func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(sample)))
			for b.Loop() {
				out, err := MarshalRequestBody(w.body)
				if err != nil {
					b.Fatal(err)
				}
				_ = out
			}
		})
		b.Run(w.name+"/json.Marshal", func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(sample)))
			for b.Loop() {
				out, err := json.Marshal(w.body)
				if err != nil {
					b.Fatal(err)
				}
				_ = out
			}
		})
	}
}
