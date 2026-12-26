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
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// Synthetic vLLM events represent one pool with two attached readers.
// Evicting the first chunk leaves a suffix only the GPU prefix can reach.
func TestSharedCPUReaders(t *testing.T) {
	for _, tt := range []struct {
		name    string
		unit    int
		grouped bool
	}{
		{"kvpoold", kvcrBlockSize, true},
		{"lmcache", 256, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(t.Context())
			h := newKVCRHarness(t, ctx)
			const owner = "pool-N"
			candidates := sets.New("a", "b", "c")

			tokens := kvcrTokens(512)
			keys, err := h.tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, kvcrModel, nil)
			require.NoError(t, err)
			// a has a local GPU prefix. b is attached but has no GPU copy.
			// c has the same GPU prefix as a but cannot read the pool.
			for _, ep := range []string{"a", "c"} {
				h.publish(t, ctx, ep, kvcrBlockStored(kvcrHashes(16, 100), nil, tokens[:256], 16, "GPU", ""))
			}
			unit := tt.unit
			reader := kvcache.SharedCPUReader{Pool: owner, BlocksPerChunk: unit / kvcrBlockSize, MinLoadBlocks: 1}
			readers := map[string]kvcache.SharedCPUReader{"a": reader, "b": reader}
			var parent any
			var first []uint64
			for start := 0; start < len(tokens); start += unit {
				hash := uint64(1000 + start)
				stored := kvcrBlockStored([]uint64{hash}, parent, tokens[start:start+unit], unit, kvcache.NodeCPUTier, "")
				if !tt.grouped {
					delete(stored, "group_idx")
					delete(stored, "kv_cache_spec_kind")
				}
				h.publish(t, ctx, owner, stored)
				parent = hash
				if start < 256 {
					first = append(first, hash)
				}
			}
			require.Equal(t, 32, h.matches(t, ctx, tokens)[owner].ConfirmedBlocks)
			check := func(wantA, wantB int) {
				t.Helper()
				got, err := h.indexer.MatchBlockKeysWithSharedCPU(ctx, keys, len(keys), candidates, readers)
				require.NoError(t, err)
				require.NotContains(t, got, owner)
				require.Equal(t, 16, got["c"].ConfirmedBlocks)
				assert.Equal(t, wantA, got["a"].ConfirmedBlocks)
				assert.Equal(t, wantB, got["b"].ConfirmedBlocks)
			}
			check(32, 32)

			removed := kvcrBlockRemoved(first, kvcache.NodeCPUTier, "")
			if !tt.grouped {
				delete(removed, "group_idx")
			}
			h.publish(t, ctx, owner, removed)
			require.Zero(t, h.matches(t, ctx, tokens)[owner].ConfirmedBlocks)
			tail, err := h.indexer.MatchBlockKeys(ctx, keys[16:], sets.New(owner))
			require.NoError(t, err)
			require.Equal(t, 16, tail[owner].ConfirmedBlocks)
			check(32, 0)

			h.publish(t, ctx, owner, map[string]any{"type": "AllBlocksCleared"})
			tail, err = h.indexer.MatchBlockKeys(ctx, keys[16:], sets.New(owner))
			require.NoError(t, err)
			require.Empty(t, tail)
			check(16, 0)
		})
	}
}

func TestSharedCPUUnresolvedParent(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	h := newKVCRHarness(t, ctx)
	skipped := metrics.KVEventStoresSkipped.WithLabelValues("full_attention", "unresolved_pool_parent")
	before := testutil.ToFloat64(skipped)
	for _, tier := range []string{kvcache.CPUTier, kvcache.NodeCPUTier} {
		h.publish(t, ctx, "pool-N", kvcrBlockStored([]uint64{2}, uint64(1), kvcrTokens(256), 256, tier, ""))
	}
	require.Equal(t, before+1, testutil.ToFloat64(skipped))
}
