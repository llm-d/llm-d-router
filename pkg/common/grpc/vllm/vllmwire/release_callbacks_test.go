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
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// knownCallbackDifferences explains each recorded request whose tokens differ
// from the reference.
var knownCallbackDifferences = map[string]string{
	"v0.36.0/chat_tools":       "writes 1e-07 in a tool schema as 1e-7, fixed after the release by vllm-project/vllm#77466",
	"v0.36.0/chat_tool_result": "writes 1e-07 in a tool call as 1e-7 or 0.0000001, fixed after the release by vllm-project/vllm#77466",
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
			raw, err := os.ReadFile(filepath.Join(dir, "callbacks.ndjson"))
			require.NoError(t, err)

			for lines := json.NewDecoder(bytes.NewReader(raw)); ; {
				var callback struct {
					Name      string   `json:"name"`
					Request   []byte   `json:"request"`
					Reference []uint32 `json:"reference_token_ids"`
				}
				err := lines.Decode(&callback)
				if errors.Is(err, io.EOF) {
					break
				}
				require.NoError(t, err)
				t.Run(callback.Name, func(t *testing.T) {
					req, err := ScanGenerateRequest(callback.Request)
					require.NoError(t, err)
					require.Equal(t, callback.Name, req.RequestID())
					tokens, err := req.TokenIDs()
					require.NoError(t, err)
					if reason, known := knownCallbackDifferences[filepath.Base(dir)+"/"+callback.Name]; known {
						require.NotEqual(t, callback.Reference, tokens, "no longer different, remove the entry: %s", reason)
						return
					}
					require.Equal(t, callback.Reference, tokens)
				})
			}
		})
	}
}
