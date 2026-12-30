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
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

// TestWindowModelCapture replays the events recorded from vLLM releases with a
// model that has sliding-window groups. Of the tokens it generates, vLLM keeps
// the blocks of the full-attention group only. A later request can therefore
// hit the prompt, but nothing after it, and the two indexes have to say so.
func TestWindowModelCapture(t *testing.T) {
	files, err := filepath.Glob(filepath.Join("engineadapter", "testdata", "releases", "vllm", "*-window", "capture.json"))
	require.NoError(t, err)
	require.NotEmpty(t, files, "no capture of a window model")
	for _, file := range files {
		dir := filepath.Dir(file)
		t.Run(filepath.Base(dir), func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(t.Context())
			raw, err := os.ReadFile(file)
			require.NoError(t, err)
			var capture struct{ Model, Topic string }
			require.NoError(t, json.Unmarshal(raw, &capture))
			adapter, err := engineadapter.NewAdapter(kvevents.EngineTypeVLLM)
			require.NoError(t, err)

			payloads, err := filepath.Glob(filepath.Join(dir, "*.msgpack"))
			require.NoError(t, err)
			require.Greater(t, len(payloads), 1, "the capture must hold the prompt and a generated block")
			var messages []*kvevents.RawMessage
			for _, path := range payloads {
				payload, err := os.ReadFile(path)
				require.NoError(t, err)
				messages = append(messages, &kvevents.RawMessage{Topic: capture.Topic, Payload: payload})
			}
			// The first message stores the prompt, the second the block after it.
			prompt, size, full, windows := storesOf(t, adapter, messages[0])
			generated, _, _, _ := storesOf(t, adapter, messages[1])
			require.NotEmpty(t, windows, "the capture must hold a window group")

			index, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
			require.NoError(t, err)
			tokens, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: size, HashSeed: "test"})
			require.NoError(t, err)
			cfg := kvevents.DefaultConfig()
			cfg.IndexSlidingWindowGroups = true
			pool, err := kvevents.NewPool(cfg, index, tokens, adapter)
			require.NoError(t, err)
			for _, message := range messages {
				pool.ProcessRawMessageForTest(ctx, message)
			}

			keys, err := tokens.TokensToKVBlockKeys(kvblock.EmptyBlockHash, append(prompt, generated...), capture.Model, nil)
			require.NoError(t, err)
			require.Len(t, keys, (len(prompt)+len(generated))/size)
			groupsOf := func(index kvblock.Index, key kvblock.BlockHash) []int {
				found, err := index.Lookup(ctx, []kvblock.BlockHash{key}, nil)
				require.NoError(t, err)
				groups := []int{}
				for _, entry := range found[key] {
					groups = append(groups, int(entry.GroupIdx))
				}
				return groups
			}
			for i, key := range keys {
				require.Equal(t, []int{full}, groupsOf(index, key), "block %d", i)
				want := windows
				if i >= len(prompt)/size {
					want = nil
				}
				require.ElementsMatch(t, want, groupsOf(pool.WindowIndex(), key), "block %d", i)
			}
		})
	}
}

// storesOf returns the tokens and the block size of the stores in message, its
// full-attention group and its sliding-window groups.
func storesOf(t *testing.T, adapter kvevents.EngineAdapter, message *kvevents.RawMessage) (tokens []uint32, blockSize, full int, windows []int) {
	t.Helper()
	_, _, batch, err := adapter.ParseMessage(message)
	require.NoError(t, err)
	for _, event := range batch.Events {
		store, ok := event.(*kvevents.BlockStoredEvent)
		if !ok {
			continue
		}
		require.NotNil(t, store.GroupIdx)
		if store.KVCacheSpecKind == kvevents.KVCacheSpecKindSlidingWindow {
			windows = append(windows, *store.GroupIdx)
		} else {
			tokens, blockSize, full = store.Tokens, store.BlockSize, *store.GroupIdx
		}
	}
	require.NotEmpty(t, tokens)
	return tokens, blockSize, full, windows
}
