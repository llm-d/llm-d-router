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
	"encoding/json"
	jsonv2 "encoding/json/v2"
	"strings"
	"testing"
)

// shapeFixture has one field for each kind that testJSONShape describes.
type shapeFixture struct {
	S string          `json:"s"`
	B *bool           `json:"b"`
	R json.RawMessage `json:"r"`
	L []struct {
		S string `json:"s"`
	} `json:"l"`
}

var testJSONShape = &JSONShape{Fields: map[string]*JSONShape{
	"s": {String: true},
	"b": {Bool: true},
	"l": {Elem: &JSONShape{Fields: map[string]*JSONShape{"s": {String: true}}}},
}}

// fitsShape reports whether shape accepts data as one whole value.
func fitsShape(data []byte, shape *JSONShape) bool {
	end, ok := shape.Scan(data, 0)
	return ok && end == len(data)
}

func TestJSONShapeScan(t *testing.T) {
	t.Parallel()

	exactCase := jsonv2.JoinOptions(json.DefaultOptionsV1(), jsonv2.MatchCaseInsensitiveNames(false))
	check := func(input string, want bool) {
		data := []byte(input)
		if got := jsonv2.Unmarshal(data, &shapeFixture{}, exactCase) == nil; got != want {
			t.Errorf("Unmarshal(%q) accepted = %v, want %v", input, got, want)
		}
		if got := fitsShape(data, testJSONShape); got != want {
			t.Errorf("Scan(%q) = %v, want %v", input, got, want)
		}
	}
	for _, input := range []string{
		`null`, `{}`, "{ \n}",
		`{"s":"x","b":true,"r":{"s":1,"l":[1e400]},"l":[{"s":"y"},{},null]}`,
		`{"s":null,"b":null,"r":null,"l":null}`,
		"{ \"s\" : \"x\" ,\r\n\t\"b\" : false , \"r\" : 1\n, \"l\" : [ { \"s\" : \"y\" } , null ] }",
		`{"l":[]}`, `{"l":[ ]}`, `{"b":false}`,
		`{"r":"]}\"","s":"x"}`, `{"r":{"a":"\\","b":["}",{"c":[]}]},"s":"x"}`, `{"r":-1.5e3}`,
		`{"s":"\\"}`, `{"s":"a\"b\\\"","b":true}`, `{"\\":1,"\"":1,"s":"x"}`,
		`{"other":1,"S":1,"":1}`,
		`{"s":"a","s":"b"}`,
		`{"\u0073":"x","h\u00e9":1}`,
		"{\"s\":\"\\ud800\xff\",\"\xff\":1}",
	} {
		check(input, true)
	}
	for _, input := range []string{
		`1`, `"x"`, `true`, `[]`, `{"s":1}`, `{"s":true}`, `{"s":[]}`, `{"s":{}}`, `{"b":"x"}`, `{"b":0}`,
		`{"l":{}}`, `{"l":"x"}`, `{"l":[1]}`, `{"l":[{"s":1}]}`, `{"l":[{},{"s":1}]}`, `{"\u0073":1}`,
		`{"s":1,"s":"x"}`, `{"r":"\\","s":1}`, `{"r":"\"","s":1}`, `{"r":[{"a":"]"}],"s":1}`, `{"r":1 ,"s":1}`, `{"b":true,"s":1}`,
		``, `{`, `{"s"`, `{"s"}`, `{"s":}`, `{"s":"x",}`, `{"s":"x"`, `{"s" "x"}`, `{"s":"x" "b":true}`, `{"s":"x]`, `{"s":"\x"}`,
		`{,}`, `{s:1}`, `{"l":[`, `{"l":[,]}`, `{"l":[{},]}`, `{"l":[{} {}]}`, `{"l":[{}`, `{"l":[}`, `{"r":[1,]}`, `{"r":01}`, `{"b":t}`, `nul`, "{\"s\":\"\n\"}",
	} {
		check(input, false)
	}
}

func TestJSONShapeScan_ZeroShapeFitsOnlyNull(t *testing.T) {
	t.Parallel()

	for _, input := range []string{`"x"`, `true`, `1`, `[]`, `{}`} {
		if fitsShape([]byte(input), &JSONShape{}) {
			t.Errorf("accepted %s", input)
		}
	}
	if !fitsShape([]byte(`null`), &JSONShape{}) {
		t.Error("rejected null")
	}
}

func TestJSONShapeScan_DepthLimit(t *testing.T) {
	t.Parallel()

	// The body, "l", and its element open four containers around the nested arrays.
	const maxNested = maxJSONNestingDepth - 4
	for nested, want := range map[int]bool{maxNested: true, maxNested + 1: false} {
		value := `{"l":[{"x":` + strings.Repeat("[", nested) + strings.Repeat("]", nested) + `}]}`
		if got := json.Valid([]byte(`{"v":` + value + `}`)); got != want {
			t.Errorf("json.Valid with %d nested arrays = %v, want %v", nested, got, want)
		}
		if got := fitsShape([]byte(value), testJSONShape); got != want {
			t.Errorf("Scan with %d nested arrays = %v, want %v", nested, got, want)
		}
	}
}

func FuzzJSONShapeScan(f *testing.F) {
	for _, input := range []string{
		`{"s":"x","b":true,"r":{"s":1,"l":[1e400]},"l":[{"s":"y"},{},null]}`, `{ "r" : "\\\"" , "s" : 1 }`,
		`{"\u0073":1}`, `{"l":[{"s":"a"},{"s":1}]}`, `{"s":"`, `{"s"`, `{"l":[{`, `"`, `{"s" "x"}`, `{{`, `[,,]`,
	} {
		f.Add([]byte(input))
	}
	exactCase := jsonv2.JoinOptions(json.DefaultOptionsV1(), jsonv2.MatchCaseInsensitiveNames(false))
	f.Fuzz(func(t *testing.T, data []byte) {
		start := SkipJSONSpace(data, 0)
		end, got := testJSONShape.Scan(data, start)
		got = got && SkipJSONSpace(data, end) == len(data)
		// Scan counts one container around the value, so its depth limit is one lower.
		object := append(append([]byte(`{"v":`), data...), '}')
		var v struct {
			V shapeFixture `json:"v"`
		}
		if want := json.Valid(data) && jsonv2.Unmarshal(object, &v, exactCase) == nil; got != want {
			t.Errorf("Scan(%q) = %v, want %v", data, got, want)
		}
	})
}
