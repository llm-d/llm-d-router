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

package engineadapter

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

// releaseCapture is the capture.json that hack/engine-capture/capture.sh
// writes next to the KV event batches of one engine release.
type releaseCapture struct {
	Engine string `json:"engine"`
	Model  string `json:"model"`
	Topic  string `json:"topic"`
}

// TestReleaseCaptures decodes every KV event batch captured from an engine
// release under testdata/releases/<engine>/<version> with that engine's
// adapter. A release that changes the wire format fails the subtest named for
// it.
func TestReleaseCaptures(t *testing.T) {
	files, err := filepath.Glob(filepath.Join("testdata", "releases", "*", "*", "capture.json"))
	require.NoError(t, err)
	require.NotEmpty(t, files, "no release captures under testdata/releases")
	for _, file := range files {
		dir := filepath.Dir(file)
		engine := filepath.Base(filepath.Dir(dir))
		t.Run(engine+"_"+filepath.Base(dir), func(t *testing.T) {
			raw, err := os.ReadFile(file)
			require.NoError(t, err)
			var capture releaseCapture
			require.NoError(t, json.Unmarshal(raw, &capture))
			require.Equal(t, engine, capture.Engine)
			topicFilter := kvevents.DefaultConfig().TopicFilter
			require.True(t, strings.HasPrefix(capture.Topic, topicFilter),
				"the subscriber's default filter %q drops topic %q", topicFilter, capture.Topic)
			adapter, err := NewAdapter(capture.Engine)
			require.NoError(t, err)

			payloads, err := filepath.Glob(filepath.Join(dir, "*.msgpack"))
			require.NoError(t, err)
			require.NotEmpty(t, payloads)
			// indexable counts the BlockStored events that kvevents.Pool puts into the
			// prefix index: those without a cache group, or of a group it indexes.
			stored, indexable := 0, 0
			for _, path := range payloads {
				payload, err := os.ReadFile(path)
				require.NoError(t, err)
				_, model, batch, err := adapter.ParseMessage(&kvevents.RawMessage{Topic: capture.Topic, Payload: payload})
				require.NoError(t, err, path)
				assert.Equal(t, capture.Model, model, path)
				assert.Empty(t, batch.SkippedTags, "%s: events the adapter does not decode", path)
				for _, event := range batch.Events {
					if s, ok := event.(*kvevents.BlockStoredEvent); ok {
						stored++
						assert.NotEmpty(t, s.Tokens, path)
						assert.Positive(t, s.BlockSize, path)
						if s.GroupIdx == nil {
							assert.NotEmpty(t, s.BlockHashes, path)
							indexable++
							continue
						}
						switch s.KVCacheSpecKind {
						case kvevents.KVCacheSpecKindSlidingWindow, kvevents.KVCacheSpecKindSlidingWindowMla:
							// The tokens cover every block, the hashes only those that a
							// later hit can need, which can be none.
							assert.LessOrEqual(t, len(s.BlockHashes)*s.BlockSize, len(s.Tokens), path)
							if assert.NotNil(t, s.KVCacheSpecSlidingWindowSize, path) {
								assert.Positive(t, *s.KVCacheSpecSlidingWindowSize, path)
							}
						case kvevents.KVCacheSpecKindFullAttention, kvevents.KVCacheSpecKindMlaAttention, kvevents.KVCacheSpecKindSinkFull:
							indexable++
							fallthrough
						default:
							// A kind that no recording had before fails here if it leaves out blocks.
							assert.NotEmpty(t, s.BlockHashes, path)
							assert.Len(t, s.Tokens, len(s.BlockHashes)*s.BlockSize, path)
						}
					}
				}
			}
			assert.Positive(t, stored, "the capture holds no BlockStored event")
			assert.Positive(t, indexable, "the capture holds no BlockStored event that the pool indexes")
		})
	}
}
