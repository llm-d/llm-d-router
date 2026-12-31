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

package vllmwire

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// knownCallbackDifferences lists the recorded requests that write some text in
// another form than the reference, as pairs of the two forms.
var knownCallbackDifferences = map[string][]string{
	// vllm-project/vllm#77466 fixed the exponent after the release.
	"v0.36.0/chat_tools":       {"1e-7", "1e-07"},
	"v0.36.0/chat_tool_result": {"1e-7", "1e-07", "0.0000001", "1e-07"},
}

// callback is one line of a recording.
type callback struct {
	Name      string   `json:"name"`
	Request   []byte   `json:"request"`
	Reference []uint32 `json:"reference_token_ids"`
}

// TestReleaseCallbacks reads the token requests that the frontend sidecar of a
// vLLM release sent for hack/engine-capture/loopback/corpus.json. Each request
// has to scan and to carry the tokens that the release's Python server rendered
// for the same input.
func TestReleaseCallbacks(t *testing.T) {
	dirs, err := filepath.Glob(filepath.Join("testdata", "releases", "vllm", "*"))
	require.NoError(t, err)
	require.NotEmpty(t, dirs)
	for _, dir := range dirs {
		t.Run(filepath.Base(dir), func(t *testing.T) {
			for _, recorded := range readCallbacks(t, filepath.Join(dir, "callbacks.ndjson")) {
				t.Run(recorded.Name, func(t *testing.T) {
					req, err := ScanGenerateRequest(recorded.Request)
					require.NoError(t, err)
					require.Equal(t, recorded.Name, req.RequestID())
					tokens, err := req.TokenIDs()
					require.NoError(t, err)

					got, want := tokenText(tokens), tokenText(recorded.Reference)
					forms, known := knownCallbackDifferences[filepath.Base(dir)+"/"+recorded.Name]
					require.Equal(t, want, strings.NewReplacer(forms...).Replace(got))
					require.Equal(t, known, got != want, "no longer different, remove it from knownCallbackDifferences")
				})
			}
		})
	}
}

// readCallbacks reads a recording. A recorder that fails leaves an empty file.
func readCallbacks(t *testing.T, path string) []callback {
	t.Helper()
	raw, err := os.ReadFile(path)
	require.NoError(t, err)
	var callbacks []callback
	for lines := json.NewDecoder(bytes.NewReader(raw)); lines.More(); {
		var recorded callback
		require.NoError(t, lines.Decode(&recorded))
		callbacks = append(callbacks, recorded)
	}
	require.NotEmpty(t, callbacks, "%s is empty", path)
	return callbacks
}

// tokenText writes each token as one character. The model of the recordings has
// one token per byte and numbers them from '!', so printable ASCII reads as
// itself.
func tokenText(tokens []uint32) string {
	var text strings.Builder
	for _, token := range tokens {
		text.WriteRune('!' + rune(token)) //#nosec G115 -- the model has 262 tokens
	}
	return text.String()
}
