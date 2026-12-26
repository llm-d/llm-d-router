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
var itemCases = []string{
	`[]`, ` [ ] `, `null`, `{}`, `"a"`, `1`, ``, `[`, `[1,]`, `[1 2]`, `[{"a":1,}]`, `[{"a" 1}]`, `[{"a":1 "b":2}]`, `[{1:2}]`, `[1]x`, `[x]`,
	`[null,true,false,0,-0,1.5e3,1e999,"",{},[],[[]],{"a":{}}]`,
	`[1,2.25,-3,1e-7,123456789012345678901234567890]`,
	`[ {"a" : 1 , "b" : [ 1 , 2 ] , "a" : {"c":null}} ]`,
	`["\u00e9","é","\ud83d\ude00","\ud800","a\/b\n\t\"\\","<&>"]`,
	"[\"a\xffb\"]", "[\"a\x01b\"]",
	`["` + longText + `"]`,
	`["` + longText + `é"]`,
	`["` + longText + `\/` + longText + `"]`,
	`["` + longText + `\u003c",{"` + longText + `":"` + longText + `"}]`,
	`["` + longText + "\xff\"]", `["` + longText, "[\"" + longText + "\n\"]",
	strings.Repeat("[", 40) + strings.Repeat("]", 40),
	strings.Repeat("[", 10001) + strings.Repeat("]", 10001),
	string(imageMessages("data:image/png;base64," + longText)),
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
	for _, raw := range itemCases {
		t.Run("", func(t *testing.T) { checkDecodeItems(t, raw) })
	}
}

func FuzzDecodeItems(f *testing.F) {
	for _, raw := range itemCases {
		f.Add(raw)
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
			for i := 0; i < len(segs); i += 2 {
				if cap(segs[i]) != len(segs[i]) {
					t.Errorf("segment %d has capacity %d for %d bytes", i, cap(segs[i]), len(segs[i]))
				}
			}
			checkSegmentsParity(t, body)
			contiguous, err := MarshalRequestBody(body)
			if err != nil || string(contiguous) != string(JoinSegments(segs)) {
				t.Errorf("MarshalRequestBody differs from the segments (error %v)", err)
			}
		})
	}
	for name, value := range map[string]any{"nan": math.NaN(), "channel": make(chan int)} {
		if _, err := MarshalRequestBodySegments(map[string]any{"messages": []any{at, map[string]any{"a": value}}}); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

func TestNeedsNoJSONEscape(t *testing.T) {
	for c := range 256 {
		for _, n := range []int{8, 13} {
			for at := range n {
				text := []byte(longText[:n])
				text[at] = byte(c)
				encoded, err := json.Marshal(string(text))
				if err != nil {
					t.Fatal(err)
				}
				if got, want := needsNoJSONEscape(text), c < 0x80 && string(encoded) == `"`+string(text)+`"`; got != want {
					t.Fatalf("byte %#x at %d of %d: got %v, want %v", c, at, n, got, want)
				}
			}
		}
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
