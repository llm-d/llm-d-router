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

package kvevents_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

// corpusFixture is the sidecar of one conformance fixture. The paired
// .msgpack file holds the stored event batch; testdata/corpus/README.md
// documents the format and provenance.
type corpusFixture struct {
	Description        string              `json:"description"`
	Engine             string              `json:"engine"`
	Pin                corpusPin           `json:"pin"`
	Provenance         string              `json:"provenance"`
	Topic              string              `json:"topic"`
	Model              string              `json:"model"`
	CanonicalBlockSize int                 `json:"canonical_block_size"`
	Expect             []corpusExpectation `json:"expect"`
}

// corpusPin names the engine commit and emitter lines a fixture's bytes
// reflect.
type corpusPin struct {
	Repo     string   `json:"repo"`
	Commit   string   `json:"commit"`
	Emitters []string `json:"emitters"`
}

// corpusExpectation is the index state one pod must report for a query token
// sequence after the replay. An empty BlocksByTier asserts the pod is absent.
type corpusExpectation struct {
	Pod          string         `json:"pod"`
	Tokens       []uint32       `json:"tokens"`
	BlocksByTier map[string]int `json:"blocks_by_tier"`
}

// TestConformanceCorpus replays every stored batch under testdata/corpus
// through the adapter its sidecar names and a fresh pool, and asserts the
// index state the sidecar declares. The fixture bytes are pinned to the
// engine commits in the sidecars, so an engine-side layout change lands here
// as a fixture diff instead of a skip counter in production.
func TestConformanceCorpus(t *testing.T) {
	sidecars, err := filepath.Glob(filepath.Join("testdata", "corpus", "*.json"))
	require.NoError(t, err)
	require.NotEmpty(t, sidecars, "the corpus must hold at least one fixture")

	for _, sidecarPath := range sidecars {
		t.Run(strings.TrimSuffix(filepath.Base(sidecarPath), ".json"), func(t *testing.T) {
			raw, err := os.ReadFile(sidecarPath)
			require.NoError(t, err)
			var fixture corpusFixture
			require.NoError(t, json.Unmarshal(raw, &fixture))
			requireSidecarComplete(t, &fixture)

			payload, err := os.ReadFile(strings.TrimSuffix(sidecarPath, ".json") + ".msgpack")
			require.NoError(t, err)

			ctx := logging.NewTestLoggerIntoContext(t.Context())
			tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
				BlockSizeTokens: fixture.CanonicalBlockSize,
			})
			require.NoError(t, err)
			cfg, err := kvcache.NewDefaultConfig()
			require.NoError(t, err)
			indexer, err := kvcache.NewKVCacheIndexer(ctx, cfg, tp)
			require.NoError(t, err)
			adapter, err := engineadapter.NewAdapter(fixture.Engine)
			require.NoError(t, err)
			poolConfig := kvevents.DefaultConfig()
			poolConfig.Concurrency = 1
			pool, err := kvevents.NewPool(poolConfig, indexer.KVBlockIndex(), tp, adapter)
			require.NoError(t, err)
			t.Cleanup(func() { pool.Shutdown(ctx) })

			// An undecodable payload is dropped with only a counter bump, and
			// an untouched index satisfies an empty expectation, so the replay
			// also asserts no decode drop was counted. Drops from a message
			// without a subscriber-bound pod identifier land on "unknown".
			droppedBefore := readCounterVec(t, metrics.EventsDropped, "unknown", "decode_error")
			pool.ProcessRawMessageForTest(ctx, &kvevents.RawMessage{Topic: fixture.Topic, Payload: payload})
			require.Equal(t, droppedBefore, readCounterVec(t, metrics.EventsDropped, "unknown", "decode_error"),
				"fixture payload must decode")

			for _, want := range fixture.Expect {
				keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, want.Tokens, fixture.Model, nil)
				require.NoError(t, err)
				matches, err := indexer.MatchBlockKeys(ctx, keys, nil)
				require.NoError(t, err)
				match, found := matches[want.Pod]
				if len(want.BlocksByTier) == 0 {
					assert.False(t, found, "pod %s must not hold any queried block", want.Pod)
					continue
				}
				require.True(t, found, "pod %s must hold the queried prefix", want.Pod)
				assert.Equal(t, want.BlocksByTier, match.BlocksByTier, "pod %s", want.Pod)
			}
		})
	}
}

// requireSidecarComplete rejects a fixture whose sidecar does not carry the
// pin and provenance the corpus exists to record.
func requireSidecarComplete(t *testing.T, fixture *corpusFixture) {
	t.Helper()
	require.NotEmpty(t, fixture.Engine, "sidecar must name the engine adapter")
	require.NotEmpty(t, fixture.Pin.Repo, "sidecar must name the engine repository")
	require.Len(t, fixture.Pin.Commit, 40, "sidecar must pin a full engine commit SHA")
	require.NotEmpty(t, fixture.Pin.Emitters, "sidecar must cite the emitter lines the bytes reflect")
	require.Contains(t, []string{"synthesized", "captured"}, fixture.Provenance)
	require.Positive(t, fixture.CanonicalBlockSize)
	require.NotEmpty(t, fixture.Expect, "sidecar must assert the index state")
}
