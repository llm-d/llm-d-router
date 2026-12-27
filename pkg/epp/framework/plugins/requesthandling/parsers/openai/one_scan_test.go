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

package openai

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

// TestParseRequestOneScanMatchesTypedDecode compares the one-scan decode of a body
// with the typed decode, whose result and errors it has to keep. A repeated key
// sends the same body through the typed decode.
func TestParseRequestOneScanMatchesTypedDecode(t *testing.T) {
	bodies := map[string][]string{
		"/v1/completions": {
			`{"prompt":"text"}`,
			`{"prompt":"","prompt_embeds":["e"]}`,
			`{"prompt":"a\"b\\n\u00e9\ud83d\ude00\ud800 é😀"}`,
			`{"prompt":["a","b"],"cache_salt":"s","echo":true}`,
			`{"prompt":[1,2,3],"echo":false}`,
			`{"prompt":[[1,2],[3]],"stream":true}`,
			`{"prompt":[1.0,2e0]}`,
			`{"prompt":[-1]}`,
			`{"prompt":[1.5]}`,
			`{"prompt":[1,"a"]}`,
			`{"prompt":[]}`,
			`{"prompt":null}`,
			`{"prompt":5}`,
			`{"prompt":{"a":1}}`,
			`{"Prompt":"text"}`,
			`{"prompt":"text","Prompt":"other"}`,
			`{"prompt":"text","cache_salt":null,"echo":null}`,
			`{"prompt":"text","cache_salt":5}`,
			`{"prompt":"text","cache_salt":["s"]}`,
			`{"prompt":"text","echo":"true"}`,
			`{"prompt":"text","echo":1}`,
			`{"prompt":"text","echo":[true]}`,
			`{"prompt":"text","model":7,"max_tokens":3}`,
		},
		"/v1/embeddings": {
			`{"input":"text","cache_salt":"s"}`,
			`{"input":""}`,
			`{"input":"a\"b\\n\u00e9\ud83d\ude00\ud800 é😀"}`,
			`{"input":["a","b"]}`,
			`{"input":[1,2,3]}`,
			`{"input":[[1,2],[3]]}`,
			`{"input":[1.5]}`,
			`{"input":[1,"a"]}`,
			`{"input":[]}`,
			`{"input":null}`,
			`{"input":5}`,
			`{"input":{"a":1}}`,
			`{"Input":"text"}`,
			`{"input":[{"role":"user","content":"hi"}]}`,
			`{"input":[[{"role":"user","content":"hi"}],[{"role":"user","content":[{"type":"text","text":"x"}]}]]}`,
			`{"messages":[{"role":"user","content":"hi"}],"input":"text"}`,
			`{"messages":[],"input":"text"}`,
			`{"messages":null,"input":[1,2]}`,
			`{"messages":[[]]}`,
			`{"messages":"m","input":"text"}`,
			`{"messages":[{"role":5}],"input":"text"}`,
			`{"messages":{"role":"user"}}`,
			`{"input":"text","cache_salt":5}`,
			`{"input":"text","cache_salt":["s"]}`,
			`{}`,
		},
	}
	parser := NewOpenAIParser()
	for path, list := range bodies {
		for _, body := range list {
			t.Run(path+" "+body, func(t *testing.T) {
				headers := map[string]string{":path": path}
				got, err := parser.ParseRequest(t.Context(), []byte(body), headers)
				repeated := strings.TrimSuffix(body, "}") + `,"zz":1,"zz":1}`
				want, wantErr := parser.ParseRequest(t.Context(), []byte(strings.Replace(repeated, "{,", "{", 1)), headers)
				if (err == nil) != (wantErr == nil) || err != nil && err.Error() != wantErr.Error() {
					t.Fatalf("ParseRequest() error = %v, typed decode error = %v", err, wantErr)
				}
				if err != nil {
					return
				}
				wantPayload, _ := want.Body.Payload.AsMap()
				delete(wantPayload, "zz")
				want.Body.RawBody = got.Body.RawBody
				if diff := cmp.Diff(want.Body, got.Body); diff != "" {
					t.Errorf("ParseRequest() mismatch (-typed +got):\n%s", diff)
				}
			})
		}
	}
}
