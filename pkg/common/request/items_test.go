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
	"math"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"unsafe"
)

// longText is a string that DecodeItems and MarshalRequestBodySegments don't copy.
var longText = strings.Repeat("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", 80)

func imageMessages(url string) json.RawMessage {
	return json.RawMessage(`[{"role":"user","content":[{"type":"text","text":"What is this?"},{"type":"image_url","image_url":{"url":"` + url + `","detail":"low"}}]}]`)
}

// itemCases are arrays that must decode as with json.Unmarshal, or fail as it does.
var itemCases = []struct{ name, raw string }{
	{name: "empty_array", raw: `[]`},
	{name: "empty_array_in_spaces", raw: ` [ ] `},
	{name: "null", raw: `null`},
	{name: "object", raw: `{}`},
	{name: "string", raw: `"a"`},
	{name: "number", raw: `1`},
	{name: "no_input", raw: ``},
	{name: "unclosed_array", raw: `[`},
	{name: "comma_before_bracket", raw: `[1,]`},
	{name: "missing_comma_in_array", raw: `[1 2]`},
	{name: "comma_before_brace", raw: `[{"a":1,}]`},
	{name: "missing_colon", raw: `[{"a" 1}]`},
	{name: "missing_comma_in_object", raw: `[{"a":1 "b":2}]`},
	{name: "number_as_key", raw: `[{1:2}]`},
	{name: "text_after_array", raw: `[1]x`},
	{name: "bare_word", raw: `[x]`},
	{name: "every_type", raw: `[null,true,false,0,-0,1.5e3,"",{},[],[[]],{"a":{}}]`},
	{name: "number_out_of_range", raw: `[1e999]`},
	{name: "numbers", raw: `[1,2.25,-3,1e-7,123456789012345678901234567890]`},
	{name: "spaces_and_a_repeated_key", raw: `[ {"a" : 1 , "b" : [ 1 , 2 ] , "a" : {"c":null}} ]`},
	{name: "escapes", raw: `["\u00e9","é","\ud83d\ude00","\ud800","a\/b\n\t\"\\","<&>"]`},
	{name: "invalid_utf8", raw: "[\"a\xffb\"]"},
	{name: "control_byte_in_string", raw: "[\"a\x01b\"]"},
	{name: "long_string", raw: `["` + longText + `"]`},
	{name: "long_string_with_non_ascii", raw: `["` + longText + `é"]`},
	{name: "long_string_with_escaped_slash", raw: `["` + longText + `\/` + longText + `"]`},
	{name: "long_string_with_escape_and_long_key", raw: `["` + longText + `\u003c",{"` + longText + `":"` + longText + `"}]`},
	{name: "long_string_with_invalid_utf8", raw: `["` + longText + "\xff\"]"},
	{name: "unclosed_long_string", raw: `["` + longText},
	{name: "newline_in_long_string", raw: `["` + longText + "\n\"]"},
	{name: "nested", raw: strings.Repeat("[", 40) + strings.Repeat("]", 40)},
	{name: "nested_too_deep", raw: strings.Repeat("[", 10001) + strings.Repeat("]", 10001)},
	{name: "inline_image", raw: string(imageMessages("data:image/png;base64," + longText))},
}

func checkDecodeItems(t *testing.T, raw string) {
	t.Helper()
	var want []any
	wantErr := json.Unmarshal([]byte(raw), &want)
	got, err := DecodeItems(json.RawMessage(raw))
	if (err == nil) != (wantErr == nil) {
		t.Fatalf("DecodeItems error = %v, json.Unmarshal error = %v", err, wantErr)
	}
	if err != nil {
		if err.Error() != wantErr.Error() {
			t.Fatalf("DecodeItems error = %v, want %v", err, wantErr)
		}
		return
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("DecodeItems = %.1000q, json.Unmarshal gives %.1000q", got, want)
	}
	checkSegmentsParity(t, map[string]any{"messages": got, "model": "m"})
}

// checkSegmentsParity compares the joined segments with json.Marshal.
func checkSegmentsParity(t *testing.T, body map[string]any) {
	t.Helper()
	want, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	segs, err := MarshalRequestBodySegments(body)
	if err != nil {
		t.Fatalf("MarshalRequestBodySegments: %v", err)
	}
	if got := JoinSegments(segs); string(got) != string(want) {
		t.Fatalf("segments differ from json.Marshal:\n got %.500q\nwant %.500q", got, want)
	}
}

func TestDecodeItems(t *testing.T) {
	for _, tc := range itemCases {
		t.Run(tc.name, func(t *testing.T) { checkDecodeItems(t, tc.raw) })
	}
}

func FuzzDecodeItems(f *testing.F) {
	for _, tc := range itemCases {
		f.Add(tc.raw)
	}
	f.Fuzz(checkDecodeItems)
}

// TestDecodeItems_LongStringIsNotCopied follows an inline image through the
// decoded items and an edit next to it into the segments of a request body.
func TestDecodeItems_LongStringIsNotCopied(t *testing.T) {
	url := "data:image/png;base64," + longText
	raw := imageMessages(url)
	items, err := DecodeItems(raw)
	if err != nil {
		t.Fatal(err)
	}
	part := items[0].(map[string]any)["content"].([]any)[1].(map[string]any)
	part["uuid"] = "hash"
	got := part["image_url"].(map[string]any)["url"].(string)
	inBody := &raw[strings.Index(string(raw), url)]
	if got != url || unsafe.StringData(got) != inBody {
		t.Fatal("the image URL is a copy, want a view of the body")
	}

	body := map[string]any{"messages": items, "model": "m", "stream": true}
	segs, err := MarshalRequestBodySegments(body)
	if err != nil {
		t.Fatal(err)
	}
	if len(segs) != 3 || string(segs[1]) != url || &segs[1][0] != inBody {
		t.Fatalf("got %d segments, want the image URL from the body between two others", len(segs))
	}
	checkSegmentsParity(t, body)
}

func TestMarshalRequestBodySegments_Items(t *testing.T) {
	below, at := longText[:segmentSplitThreshold-1], longText[:segmentSplitThreshold]
	tests := []struct {
		name     string
		items    any
		wantSegs int
	}{
		{name: "below_the_threshold", items: []any{below[:100], below[:200]}, wantSegs: 1},
		{name: "at_the_threshold", items: []any{at}, wantSegs: 3},
		{name: "two_long_strings", items: []any{map[string]any{"b": at, "a": []any{1.5, at, nil}}}, wantSegs: 5},
		{name: "long_strings_in_a_map", items: map[string]any{"data": at, "z": true}, wantSegs: 3},
		{name: "long_string_with_an_escape", items: []any{at + "<"}, wantSegs: 3},
		{name: "long_key", items: []any{map[string]any{at: 1}}, wantSegs: 3},
		{name: "long_string_after_a_long_escaped_one", items: []any{at + "\n", at}, wantSegs: 5},
		{name: "invalid_utf8", items: []any{at, "a\xffb", at + "\xff", map[string]any{"a\xff": "b"}}, wantSegs: 5},
		{name: "maps_in_a_typed_slice", items: []map[string]any{{"image_url": map[string]any{"url": at}, "type": "image_url"}, nil}, wantSegs: 3},
		{name: "typed_slice_in_a_map", items: []any{map[string]any{"content": []map[string]any{{"url": at}}, "parts": []map[string]any(nil)}}, wantSegs: 3},
		{name: "nested_other_types", items: []any{at, json.RawMessage(` {"a" : "<"} `), 7, json.Number("1.0"), []uint32{1, 2}, map[string]any(nil), []any(nil)}, wantSegs: 3},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			body := map[string]any{"messages": tc.items, "model": "m"}
			segs, err := MarshalRequestBodySegments(body)
			if err != nil {
				t.Fatal(err)
			}
			if len(segs) != tc.wantSegs {
				t.Errorf("got %d segments, want %d", len(segs), tc.wantSegs)
			}
			for i, seg := range segs {
				if cap(seg) != len(seg) {
					t.Errorf("segment %d has capacity %d for %d bytes", i, cap(seg), len(seg))
				}
			}
			checkSegmentsParity(t, body)
			contiguous, err := MarshalRequestBody(body)
			if err != nil || string(contiguous) != string(JoinSegments(segs)) {
				t.Errorf("MarshalRequestBody differs from the segments (error %v)", err)
			}
		})
	}
}

func TestMarshalRequestBodySegments_ItemErrors(t *testing.T) {
	cyclicMap, cyclicArray, cyclicTyped := map[string]any{}, make([]any, 1), make([]map[string]any, 1)
	cyclicMap["self"] = cyclicMap
	cyclicArray[0] = cyclicArray
	cyclicTyped[0] = map[string]any{"self": cyclicTyped}
	for _, tc := range []struct {
		name  string
		items any
	}{
		{name: "nan", items: []any{longText, map[string]any{"a": math.NaN()}}},
		{name: "channel", items: []any{longText, map[string]any{"a": make(chan int)}}},
		{name: "map_that_holds_itself", items: cyclicMap},
		{name: "array_that_holds_itself", items: cyclicArray},
		{name: "typed_slice_that_holds_itself", items: cyclicTyped},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := MarshalRequestBodySegments(map[string]any{"messages": tc.items}); err == nil {
				t.Error("want an error")
			}
		})
	}
}

// TestMarshalRequestBodySegments_ForwardsOnlyTextWithoutEscapes puts every byte
// at every offset of the last word of a long string, and at the byte behind it.
// Only a string that json.Marshal writes unchanged may go out as a view of
// itself.
func TestMarshalRequestBodySegments_ForwardsOnlyTextWithoutEscapes(t *testing.T) {
	const n = segmentSplitThreshold + 1
	for c := range 256 {
		// The other bytes need no escape, so a string of the one byte shows it.
		quoted, err := json.Marshal(string([]byte{byte(c)}))
		if err != nil {
			t.Fatal(err)
		}
		encoded := string(quoted[1 : len(quoted)-1])
		want := encoded == string([]byte{byte(c)})
		for at := n - 9; at < n; at++ {
			value := longText[:at] + string([]byte{byte(c)}) + longText[at+1:n]
			segs, err := MarshalRequestBodySegments(map[string]any{"messages": []any{value}})
			if err != nil {
				t.Fatal(err)
			}
			if forwarded := unsafe.StringData(value) == &segs[1][0]; forwarded != want {
				t.Fatalf("byte %#x at %d of %d: forwarded = %v, want %v", c, at, n, forwarded, want)
			}
			if got := string(JoinSegments(segs)); got != `{"messages":["`+longText[:at]+encoded+longText[at+1:n]+`"]}` {
				t.Fatalf("byte %#x at %d of %d: the segments differ from json.Marshal", c, at, n)
			}
		}
	}
}

// TestMarshalRequestBodySegments_LongEscapedTextIsCopiedOnce bounds what a long
// prompt that needs escapes costs next to an image.
func TestMarshalRequestBodySegments_LongEscapedTextIsCopiedOnce(t *testing.T) {
	prompt := strings.Repeat("if err != nil {\n\treturn err\n}\n", 1<<17/32)
	body := map[string]any{"messages": []any{map[string]any{"content": []any{
		map[string]any{"type": "text", "text": prompt},
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": longText}},
	}}}}
	encoded, err := json.Marshal(prompt)
	if err != nil {
		t.Fatal(err)
	}
	// The race detector makes sync.Pool drop some of the buffers, which then grow
	// again, so the cheapest run counts.
	got := uint64(math.MaxUint64)
	for range 20 {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		if _, err := MarshalRequestBodySegments(body); err != nil {
			t.Fatal(err)
		}
		runtime.ReadMemStats(&after)
		got = min(got, after.TotalAlloc-before.TotalAlloc)
	}
	if limit := 3 * uint64(len(encoded)) / 2; got > limit {
		t.Errorf("allocated %d bytes for %d encoded ones, want at most %d", got, len(encoded), limit)
	}
}

func BenchmarkInlineImage(b *testing.B) {
	raw := imageMessages("data:image/png;base64," + strings.Repeat(longText, 16<<20/len(longText)))
	b.SetBytes(int64(len(raw)))
	b.ReportAllocs()
	for b.Loop() {
		items, err := DecodeItems(raw)
		if err != nil {
			b.Fatal(err)
		}
		if _, err := MarshalRequestBodySegments(map[string]any{"messages": items, "model": "m"}); err != nil {
			b.Fatal(err)
		}
	}
}
