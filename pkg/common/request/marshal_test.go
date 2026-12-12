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
		{name: "nil_map", body: nil, want: "null"},
		{name: "empty_map", body: map[string]any{}, want: "{}"},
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

func TestMarshalRequestBody_InterleavedInlineAndFallbackParity(t *testing.T) {
	var nilTokens []uint32
	var nilStruct *sampleStruct

	tests := []struct {
		name string
		body map[string]any
	}{
		{
			name: "within_stack_limit",
			body: map[string]any{
				"01_fb_map":      map[string]any{"k": "v", "n": 1},
				"02_nil":         nil,
				"03_bool":        true,
				"04_fb_slice":    []any{"a", 2, false},
				"05_string":      "hello <world> & \"friends\"",
				"06_int":         -7,
				"07_fb_struct":   sampleStruct{Name: "s", Count: 3},
				"08_float64":     3.14159,
				"09_json_number": json.Number("9007199254740993"),
				"10_fb_custom":   customValueMarshaler{Label: "v"},
				"11_tokens":      []uint32{10, 20, 30},
				"12_fb_bytes":    []byte("raw-bytes"),
			},
		},
		{
			name: "above_stack_limit_all_inline_and_fallback_types",
			body: map[string]any{
				"01_fb_map":         map[string]any{"do_remote_decode": true, "port": 8080},
				"02_nil":            nil,
				"03_bool_true":      true,
				"04_fb_any_slice":   []any{"x", 1, nil},
				"05_bool_false":     false,
				"06_string":         "meta-llama/Llama-3.1-70B-Instruct",
				"07_fb_str_slice":   []string{"stop1", "stop2"},
				"08_int":            -42,
				"09_int64":          int64(math.MinInt64),
				"10_fb_struct":      sampleStruct{Name: "alpha", Count: 9},
				"11_int32":          int32(math.MaxInt32),
				"12_uint64":         uint64(math.MaxUint64),
				"13_fb_val_marshal": customValueMarshaler{Label: "val"},
				"14_uint32":         uint32(math.MaxUint32),
				"15_float64":        -0.0000012345678901234567,
				"16_fb_ptr_marshal": &customPtrMarshaler{Label: "ptr"},
				"17_float32":        float32(1e-7),
				"18_json_num_empty": json.Number(""),
				"19_fb_defined":     definedStringMarshaler("def"),
				"20_json_num_val":   json.Number("-2.5e-7"),
				"21_tokens_nil":     nilTokens,
				"22_fb_bytes":       []byte(`{"k":1}`),
				"23_tokens_empty":   []uint32{},
				"24_tokens_vals":    []uint32{0, 42, math.MaxUint32},
				"25_fb_typed_nil":   nilStruct,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := MarshalRequestBody(tc.body)
			if err != nil {
				t.Fatalf("MarshalRequestBody: %v", err)
			}
			want, err := json.Marshal(tc.body)
			if err != nil {
				t.Fatalf("json.Marshal: %v", err)
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("mismatch:\n got: %s\nwant: %s", got, want)
			}
		})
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
		{name: "plain_ascii", val: "hello world 0123456789 !#$%'()*+,-./:;=?@[]^_`{|}~"},
		{name: "del_0x7f", val: "a\x7fb"},
		{name: "all_controls_0x00_to_0x1f", val: allControls.String()},
		{name: "quotes_and_backslashes", val: `say "hi" \ path\to\file`},
		{name: "html_sensitive", val: "<script>a & b > c</script>"},
		{name: "line_and_paragraph_separators", val: "a\u2028b\u2029c"},
		{name: "valid_multibyte_utf8", val: "hello world \u4e16\u754c \u043f\u0440\u0438\u0432\u0435\u0442 \U0001f680"},
		{name: "mixed_escapes_and_utf8", val: "\t\"<\u4e16>\n\u2028\x00\b\f\r\\&"},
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
		{name: "single_invalid_byte", val: "a\xffb", want: `{"k":"a\ufffdb"}`},
		{name: "two_invalid_bytes", val: "\xff\xfe", want: `{"k":"\ufffd\ufffd"}`},
		{name: "truncated_3_byte_utf8", val: "x\xe2\x80y", want: `{"k":"x\ufffd\ufffdy"}`},
		{name: "mixed_valid_and_invalid", val: "\u4e16\x80\U0001f680\xff", want: "{\"k\":\"\u4e16\\ufffd\U0001f680\\ufffd\"}"},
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
	f64Cases := []struct {
		name string
		val  float64
	}{
		{name: "zero", val: 0.0},
		{name: "neg_zero", val: math.Copysign(0, -1)},
		{name: "one", val: 1.0},
		{name: "neg_one_half", val: -1.5},
		{name: "exp_neg_10", val: 1e-10},
		{name: "exp_neg_9", val: 1e-9},
		{name: "exp_neg_8", val: 1e-8},
		{name: "exp_neg_7", val: 1e-7},
		{name: "exp_neg_6", val: 1e-6},
		{name: "exp_20", val: 1e20},
		{name: "exp_21", val: 1e21},
		{name: "neg_exp_neg_7", val: -1e-7},
		{name: "neg_exp_neg_6", val: -1e-6},
		{name: "neg_max_width_decimal", val: -0.0000012345678901234567},
		{name: "neg_exp_20", val: -1e20},
		{name: "neg_exp_21", val: -1e21},
		{name: "pi", val: math.Pi},
		{name: "max_float64", val: math.MaxFloat64},
		{name: "smallest_nonzero_float64", val: math.SmallestNonzeroFloat64},
	}
	for _, tc := range f64Cases {
		t.Run("f64_"+tc.name, func(t *testing.T) {
			body := map[string]any{"f": tc.val}
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatalf("MarshalRequestBody(%v): %v", tc.val, err)
			}
			want, err := json.Marshal(body)
			if err != nil {
				t.Fatalf("json.Marshal(%v): %v", tc.val, err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("f64 %v: got %s, want %s", tc.val, got, want)
			}
		})
	}

	f32Cases := []struct {
		name string
		val  float32
	}{
		{name: "zero", val: 0.0},
		{name: "neg_zero", val: float32(math.Copysign(0, -1))},
		{name: "one", val: 1.0},
		{name: "neg_one_half", val: -1.5},
		{name: "exp_neg_10", val: 1e-10},
		{name: "exp_neg_9", val: 1e-9},
		{name: "exp_neg_8", val: 1e-8},
		{name: "exp_neg_7", val: 1e-7},
		{name: "exp_neg_6", val: 1e-6},
		{name: "exp_20", val: 1e20},
		{name: "exp_21", val: 1e21},
		{name: "neg_exp_neg_7", val: -1e-7},
		{name: "neg_exp_neg_6", val: -1e-6},
		{name: "neg_max_width_decimal", val: -0.0000012345678901234567},
		{name: "neg_exp_20", val: -1e20},
		{name: "neg_exp_21", val: -1e21},
		{name: "max_float32", val: math.MaxFloat32},
		{name: "smallest_nonzero_float32", val: math.SmallestNonzeroFloat32},
	}
	for _, tc := range f32Cases {
		t.Run("f32_"+tc.name, func(t *testing.T) {
			body := map[string]any{"f": tc.val}
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatalf("MarshalRequestBody(%v): %v", tc.val, err)
			}
			want, err := json.Marshal(body)
			if err != nil {
				t.Fatalf("json.Marshal(%v): %v", tc.val, err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("f32 %v: got %s, want %s", tc.val, got, want)
			}
		})
	}

	nonFinite := []struct {
		name string
		val  any
	}{
		{name: "f64_nan", val: math.NaN()},
		{name: "f64_pos_inf", val: math.Inf(1)},
		{name: "f64_neg_inf", val: math.Inf(-1)},
		{name: "f32_nan", val: float32(math.NaN())},
		{name: "f32_pos_inf", val: float32(math.Inf(1))},
		{name: "f32_neg_inf", val: float32(math.Inf(-1))},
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
	valid := []struct {
		name string
		num  json.Number
	}{
		{name: "empty", num: ""},
		{name: "zero", num: "0"},
		{name: "neg_zero", num: "-0"},
		{name: "int", num: "42"},
		{name: "neg_large_int", num: "-9007199254740993"},
		{name: "pos_large_int", num: "9007199254740993"},
		{name: "decimal", num: "3.14159"},
		{name: "zero_decimal", num: "0.0"},
		{name: "lower_exp", num: "1e10"},
		{name: "upper_pos_exp", num: "1E+10"},
		{name: "neg_decimal_neg_exp", num: "-2.5e-7"},
	}
	for _, tc := range valid {
		t.Run("valid_"+tc.name, func(t *testing.T) {
			body := map[string]any{"n": tc.num}
			got, err := MarshalRequestBody(body)
			if err != nil {
				t.Fatalf("MarshalRequestBody(%q): %v", tc.num, err)
			}
			want, err := json.Marshal(body)
			if err != nil {
				t.Fatalf("json.Marshal(%q): %v", tc.num, err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("json.Number(%q): got %s, want %s", tc.num, got, want)
			}
		})
	}

	invalid := []struct {
		name string
		num  json.Number
	}{
		{name: "nan", num: "NaN"},
		{name: "infinity", num: "Infinity"},
		{name: "leading_zero", num: "01"},
		{name: "neg_leading_zero", num: "-01"},
		{name: "leading_plus", num: "+1"},
		{name: "trailing_dot", num: "1."},
		{name: "leading_dot", num: ".5"},
		{name: "dot_before_exp", num: "1.e5"},
		{name: "missing_exp_digits", num: "1e"},
		{name: "missing_pos_exp_digits", num: "1e+"},
		{name: "missing_neg_exp_digits", num: "1e-"},
		{name: "alpha_after_sign_exp", num: "1e+a"},
		{name: "alpha_after_exp", num: "1ea"},
		{name: "padded_spaces", num: " 1 "},
		{name: "letters", num: "abc"},
		{name: "lone_minus", num: "-"},
		{name: "double_dot", num: "1.2.3"},
	}
	for _, tc := range invalid {
		t.Run("invalid_"+tc.name, func(t *testing.T) {
			if _, err := MarshalRequestBody(map[string]any{"n": tc.num}); err == nil {
				t.Errorf("expected error for invalid json.Number(%q)", tc.num)
			}
		})
	}

	t.Run("invalid_number_error_omits_raw_value", func(t *testing.T) {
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

	t.Run("nil_forms_encode_as_null", func(t *testing.T) {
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

	t.Run("empty_and_rfc_whitespace_only_error", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			val  any
		}{
			{name: "empty_raw", val: emptyRaw},
			{name: "ptr_to_empty_raw", val: ptrToEmpty},
			{name: "rfc_ws_raw", val: wsRaw},
			{name: "ptr_to_rfc_ws_raw", val: ptrToWS},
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

	t.Run("splices_trimmed_raw_verbatim", func(t *testing.T) {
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

	t.Run("non_rfc_whitespace_not_trimmed", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			raw  string
		}{
			{name: "vertical_tab_and_form_feed", raw: "\v1\f"},
			{name: "unicode_nbsp", raw: "\u00a01\u00a0"},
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

	t.Run("no_aliasing_mutation_of_caller_raw_slice", func(t *testing.T) {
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

	t.Run("unsupported_chan_error_wrapped_with_key", func(t *testing.T) {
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

	t.Run("unsupported_func_error_wrapped_with_key", func(t *testing.T) {
		_, err := MarshalRequestBody(map[string]any{"bad_fn": func() {}})
		if err == nil {
			t.Fatal("expected error")
		}
		if !strings.Contains(err.Error(), "bad_fn") {
			t.Errorf("error %q should contain field name", err)
		}
	})

	t.Run("custom_marshaler_error_wrapped_with_key", func(t *testing.T) {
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
	t.Run("plain_byte_slice_base64_encodes", func(t *testing.T) {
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

	t.Run("defined_scalar_type_uses_custom_marshal_json", func(t *testing.T) {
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

	t.Run("typed_nil_pointers_encode_as_null", func(t *testing.T) {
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

	t.Run("json_number_injection_rejected_without_echo", func(t *testing.T) {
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

	t.Run("key_counts_across_stack_boundary_sort_deterministically", func(t *testing.T) {
		for _, count := range []int{15, 16, 17, 25} {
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

	t.Run("invalid_utf8_map_keys_replaced_with_ufffd", func(t *testing.T) {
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

	t.Run("concurrent_read_only_calls_race_free", func(t *testing.T) {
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

func assertJSONParity(t *testing.T, body map[string]any, checkByteEqual bool) {
	t.Helper()
	got, err := MarshalRequestBody(body)
	stdOut, stdErr := json.Marshal(body)
	if (err != nil) != (stdErr != nil) {
		t.Fatalf("error mismatch: MarshalRequestBody err=%v, json.Marshal err=%v", err, stdErr)
	}
	if err != nil {
		return
	}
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
	if checkByteEqual && !bytes.Equal(got, stdOut) {
		t.Fatalf("byte mismatch:\n got: %s\nwant: %s", got, stdOut)
	}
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
		// Split independent checks so an invalid json.Number or out-of-range
		// float32 does not short-circuit string, key, and float64 parity.
		validUTF8 := utf8.ValidString(key) && utf8.ValidString(strVal)
		assertJSONParity(t, map[string]any{
			key:       strVal,
			"flag":    true,
			"tokens":  []uint32{1, 2, 3},
			"nested":  map[string]any{"x": strVal},
			"nothing": nil,
		}, validUTF8)

		assertJSONParity(t, map[string]any{"f64": fVal}, true)
		assertJSONParity(t, map[string]any{"f32": float32(fVal)}, true)
		assertJSONParity(t, map[string]any{"num": json.Number(numStr)}, true)

		if json.Valid([]byte(rawStr)) {
			assertJSONParity(t, map[string]any{
				"model": strVal,
				"raw":   json.RawMessage(rawStr),
			}, false)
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
	if allocs != 1 {
		t.Errorf("pure raw+scalar 64 KiB body allocated %.1f allocs/run, want 1", allocs)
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
	if allocs != 1 {
		t.Errorf("max-width float64 512 KiB body allocated %.1f allocs/run, want 1", allocs)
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
	if allocs != 1 {
		t.Errorf("large []uint32 32K body allocated %.1f allocs/run, want 1", allocs)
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
		b.Run(w.name+"/MarshalRequestBodySegments", func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(sample)))
			for b.Loop() {
				segs, err := MarshalRequestBodySegments(w.body)
				if err != nil {
					b.Fatal(err)
				}
				_ = segs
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

func TestMarshalRequestBodySegments_ParityAndZeroCopy(t *testing.T) {
	belowThreshold := json.RawMessage(`"` + strings.Repeat("a", segmentSplitThreshold-3) + `"`)
	atThreshold := json.RawMessage(`"` + strings.Repeat("b", segmentSplitThreshold-2) + `"`)
	paddedLarge := json.RawMessage(" \t\n" + `"` + strings.Repeat("c", segmentSplitThreshold+128) + `"` + "\r\n ")
	ptrLarge := json.RawMessage(`"` + strings.Repeat("d", segmentSplitThreshold+64) + `"`)

	largeComposite := map[string]any{
		"blob": strings.Repeat("e", segmentSplitThreshold+256),
	}

	manyKeys := make(map[string]any, 20)
	for i := range 18 {
		manyKeys[fmt.Sprintf("k%02d", i)] = i
	}
	manyKeys["m_large"] = atThreshold
	manyKeys["z_large"] = &ptrLarge

	tests := []struct {
		name      string
		body      map[string]any
		wantSegs  int
		aliasRaw  []byte // when non-nil, expects this slice's backing array in one segment
		aliasSlot int
	}{
		{
			name:     "nil_map",
			body:     nil,
			wantSegs: 1,
		},
		{
			name:     "empty_map",
			body:     map[string]any{},
			wantSegs: 1,
		},
		{
			name: "raw_just_below_threshold_stays_single_segment",
			body: map[string]any{
				"messages": belowThreshold,
				"model":    "llama-3",
				"stream":   true,
			},
			wantSegs: 1,
		},
		{
			name: "raw_at_threshold_splits_into_three_segments",
			body: map[string]any{
				"messages": atThreshold,
				"model":    "llama-3",
				"stream":   false,
			},
			wantSegs:  3,
			aliasRaw:  atThreshold,
			aliasSlot: 1,
		},
		{
			name: "padded_raw_trimmed_and_aliased_without_copy",
			body: map[string]any{
				"messages": paddedLarge,
			},
			wantSegs:  3,
			aliasRaw:  trimJSONSpace(paddedLarge),
			aliasSlot: 1,
		},
		{
			name: "adjacent_large_raw_and_pointer_raw",
			body: map[string]any{
				"a": atThreshold,
				"b": &ptrLarge,
			},
			wantSegs:  5,
			aliasRaw:  ptrLarge,
			aliasSlot: 3,
		},
		{
			name: "large_composite_fallback_emitted_as_segment",
			body: map[string]any{
				"extra": largeComposite,
				"model": "llama-3",
			},
			wantSegs: 3,
		},
		{
			name:     "more_than_16_keys_with_multiple_large_fields",
			body:     manyKeys,
			wantSegs: 5,
		},
		{
			name:     "realistic_prefill_decode_64k",
			body:     makePrefillDecodeBody(64 << 10),
			wantSegs: 3,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			want, err := MarshalRequestBody(tc.body)
			if err != nil {
				t.Fatalf("MarshalRequestBody: %v", err)
			}
			segs, err := MarshalRequestBodySegments(tc.body)
			if err != nil {
				t.Fatalf("MarshalRequestBodySegments: %v", err)
			}
			if len(segs) != tc.wantSegs {
				t.Fatalf("len(segs) = %d, want %d", len(segs), tc.wantSegs)
			}
			for i, s := range segs {
				if len(s) == 0 {
					t.Errorf("segment %d is empty", i)
				}
			}
			if gotLen := SegmentsLen(segs); gotLen != int64(len(want)) {
				t.Errorf("SegmentsLen = %d, want %d", gotLen, len(want))
			}
			joined := JoinSegments(segs)
			if !bytes.Equal(joined, want) {
				t.Errorf("joined segments differ from MarshalRequestBody (len %d vs %d)", len(joined), len(want))
			}
			if tc.aliasRaw != nil {
				gotSeg := segs[tc.aliasSlot]
				if &gotSeg[0] != &tc.aliasRaw[0] {
					t.Errorf("segment %d copied raw payload instead of aliasing it", tc.aliasSlot)
				}
			}
			if len(segs) > 1 {
				// Inline fragment segments are at even indices; their capacities
				// must be capped at their lengths so appending cannot overwrite
				// the next inline fragment in the shared buffer.
				for i := 0; i < len(segs); i += 2 {
					if cap(segs[i]) != len(segs[i]) {
						t.Errorf("inline segment %d cap = %d, want len %d", i, cap(segs[i]), len(segs[i]))
					}
				}
			}
		})
	}
}

func TestMarshalRequestBodySegments_Errors(t *testing.T) {
	emptyRaw := json.RawMessage("   \t\n")
	cases := []struct {
		name string
		body map[string]any
	}{
		{name: "nan_float64", body: map[string]any{"x": math.NaN()}},
		{name: "inf_float32", body: map[string]any{"x": float32(math.Inf(1))}},
		{name: "invalid_json_number", body: map[string]any{"x": json.Number("01")}},
		{name: "whitespace_raw", body: map[string]any{"x": emptyRaw}},
		{name: "whitespace_ptr_raw", body: map[string]any{"x": &emptyRaw}},
		{name: "unmarshalable_type", body: map[string]any{"x": make(chan int)}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := MarshalRequestBodySegments(tc.body); err == nil {
				t.Fatalf("MarshalRequestBodySegments(%s): expected error, got nil", tc.name)
			}
		})
	}
}

func TestMarshalRequestBodySegments_AllocationsIndependentOfRawPayloadSize(t *testing.T) {
	for _, tc := range []struct {
		name string
		size int
	}{
		{name: "64KiB", size: 64 << 10},
		{name: "512KiB", size: 512 << 10},
	} {
		t.Run("pure_raw_and_scalar_"+tc.name, func(t *testing.T) {
			body := map[string]any{
				"max_tokens":  1,
				"messages":    makeRawMessages(tc.size),
				"model":       "meta-llama/Llama-3.1-8B-Instruct",
				"stream":      false,
				"temperature": 0.7,
			}
			var sink [][]byte
			run := func() {
				var err error
				sink, err = MarshalRequestBodySegments(body)
				if err != nil {
					t.Fatal(err)
				}
			}
			allocs := testing.AllocsPerRun(50, run)
			if allocs != 2 {
				t.Errorf("pure raw+scalar %s allocated %.1f allocs/run, want 2", tc.name, allocs)
			}
			if got := allocedBytesPerRun(run); got > 4096 {
				t.Errorf("pure raw+scalar %s allocated %d B/run, want <= 4096 B", tc.name, got)
			}
			_ = sink
		})

		t.Run("prefill_decode_"+tc.name, func(t *testing.T) {
			body := makePrefillDecodeBody(tc.size)
			var sink [][]byte
			run := func() {
				var err error
				sink, err = MarshalRequestBodySegments(body)
				if err != nil {
					t.Fatal(err)
				}
			}
			if got := allocedBytesPerRun(run); got > 8192 {
				t.Errorf("prefill/decode %s allocated %d B/run, want <= 8192 B (raw payload was copied)", tc.name, got)
			}
			_ = sink
		})
	}
}
