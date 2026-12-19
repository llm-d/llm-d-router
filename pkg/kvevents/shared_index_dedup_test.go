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

package kvevents

import (
	"context"
	"testing"

	"github.com/alicebob/miniredis/v2"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// A replica that joins after a block was stored has no local reference count
// for it. Its remove must not evict the shared Redis entry while the pod still
// holds a reference through another store announcement.
func TestSharedRedisDedup_UnknownRemoveIsSuppressed(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	server := miniredis.RunT(t)

	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: 16,
		HashSeed:        "test",
	})
	require.NoError(t, err)

	newReplica := func() (*Pool, kvblock.Index) {
		idx, err := kvblock.NewRedisIndex(&kvblock.RedisIndexConfig{Address: server.Addr()})
		require.NoError(t, err)
		pool, err := NewPool(DefaultConfig(), idx, tp, nil)
		require.NoError(t, err)
		return pool, idx
	}

	first, firstIndex := newReplica()
	late, _ := newReplica()

	tokens := makeTokens(64)
	hashes := makeEngineKeys(4, 800)
	store := func(pool *Pool) {
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: hashes, Tokens: tokens, DeviceTier: "cpu"},
		}}, "10.0.0.1:8000", "test-model")
	}
	store(first)
	store(first)
	late.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockRemovedEvent{BlockHashes: hashes, DeviceTier: "cpu"},
	}}, "10.0.0.1:8000", "test-model")

	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, keys, 4)
	lookup, err := firstIndex.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	for _, key := range keys {
		require.NotEmpty(t, lookup[key], "block %s must remain indexed after an unknown remove", key)
	}
}
