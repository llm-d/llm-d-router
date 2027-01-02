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
	"sync/atomic"
	"testing"

	"github.com/alicebob/miniredis/v2"
	miniredisserver "github.com/alicebob/miniredis/v2/server"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/codes"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// roundTripHook counts the calls a Redis client makes to the server.
type roundTripHook struct {
	count int
	// afterRead runs once, after the first pipeline that reads engine keys.
	afterRead func()
}

func (h *roundTripHook) DialHook(next redis.DialHook) redis.DialHook { return next }

func (h *roundTripHook) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, cmd redis.Cmder) error {
		h.count++
		return next(ctx, cmd)
	}
}

func (h *roundTripHook) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return func(ctx context.Context, cmds []redis.Cmder) error {
		h.count++
		err := next(ctx, cmds)
		if run := h.afterRead; run != nil && cmds[0].Name() == "zrange" {
			h.afterRead = nil
			run()
		}
		return err
	}
}

// unbatchedIndex hides the RedisIndex it embeds from kvblock.BatchWrites.
type unbatchedIndex struct{ kvblock.Index }

func newRedisIndexForPool(t *testing.T) (*kvblock.RedisIndex, *miniredis.Miniredis) {
	t.Helper()
	server := miniredis.RunT(t)
	index, err := kvblock.NewRedisIndex(&kvblock.RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)
	return index.(*kvblock.RedisIndex), server
}

// TestProcessEventBatch_Redis checks that event batches leave Redis in the state
// that writing each event on its own does, and how many round trips they take.
func TestProcessEventBatch_Redis(t *testing.T) {
	const (
		blockSize = 16
		pod       = "10.0.0.1:8000"
		model     = "test-model"
	)
	tokens := makeTokens(40 * blockSize)
	// store returns a store of the tokens [start, end) in blocks of size tokens,
	// which chains on parent.
	store := func(start, end, size int, parent uint64, hashes ...uint64) *BlockStoredEvent {
		return &BlockStoredEvent{BlockHashes: hashes, Tokens: tokens[start:end], BlockSize: size, ParentHash: parent}
	}
	remove := func(hashes ...uint64) *BlockRemovedEvent { return &BlockRemovedEvent{BlockHashes: hashes} }

	// One chain, one store per block, hashed 100 to 139.
	chain := []GenericEvent{store(0, blockSize, blockSize, 0, 100)}
	for i := 1; i < 40; i++ {
		chain = append(chain, store(i*blockSize, (i+1)*blockSize, blockSize, uint64(99+i), uint64(100+i)))
	}
	salted := store(0, blockSize, blockSize, 0, 100)
	salted.ExtraKeys = [][]any{{"salt"}}
	offloaded := store(0, blockSize, blockSize, 0, 100)
	offloaded.DeviceTier = "cpu"

	tests := []struct {
		name       string
		batches    [][]GenericEvent
		roundTrips int
	}{
		{name: "chained_stores", batches: [][]GenericEvent{chain}, roundTrips: 2},
		{name: "parent_from_earlier_batch", batches: [][]GenericEvent{chain[:20], chain[20:]}, roundTrips: 4},
		{
			name: "removals_and_stores_again",
			batches: [][]GenericEvent{
				chain,
				{remove(139), remove(138), remove(137), chain[37], chain[38], remove(138), remove(136)},
			},
			roundTrips: 4,
		},
		{
			name:       "suppressed_removal",
			batches:    [][]GenericEvent{{chain[0], chain[0]}, {remove(100)}},
			roundTrips: 1,
		},
		{
			name:       "device_tier_update",
			batches:    [][]GenericEvent{{chain[0], chain[1], &BlockStoredEvent{BlockHashes: []uint64{100, 101}, DeviceTier: "cpu"}}},
			roundTrips: 2,
		},
		{
			// Each engine block covers two canonical blocks.
			name: "device_tier_update_of_larger_blocks",
			batches: [][]GenericEvent{{
				store(0, 64, 32, 0, 100, 101), &BlockStoredEvent{BlockHashes: []uint64{100, 101}, DeviceTier: "cpu"}, remove(100),
			}},
			roundTrips: 2,
		},
		{
			// The offloaded store lacks the salt, so only the mapping of the
			// first store names its request key.
			name:       "offload_of_block_in_batch",
			batches:    [][]GenericEvent{{salted, offloaded}},
			roundTrips: 2,
		},
		{
			name: "small_blocks_after_canonical_block",
			batches: [][]GenericEvent{{
				chain[0], store(16, 32, 4, 100, 201, 202, 203, 204),
			}},
			roundTrips: 2,
		},
		{
			// The second store completes the canonical block that the removed
			// block starts.
			name:       "removal_of_completed_block_start",
			batches:    [][]GenericEvent{{store(0, 4, 4, 0, 201), store(4, 16, 4, 201, 202, 203, 204), remove(201)}},
			roundTrips: 2,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			index, server := newRedisIndexForPool(t)
			unbatched, unbatchedServer := newRedisIndexForPool(t)
			pool, _, tp := newTestPool(t, blockSize)
			pool.index = index
			unbatchedPool, err := NewPool(DefaultConfig(), unbatchedIndex{unbatched}, tp, nil)
			require.NoError(t, err)
			hook := &roundTripHook{}
			index.RedisClient.AddHook(hook)

			for _, events := range tt.batches {
				pool.processEventBatch(t.Context(), &EventBatch{Events: events}, pod, model)
				unbatchedPool.processEventBatch(t.Context(), &EventBatch{Events: events}, pod, model)
				require.Equal(t, unbatchedServer.Dump(), server.Dump())
			}
			require.Equal(t, tt.roundTrips, hook.count)
		})
	}
}

// TestProcessEventBatch_RedisRestoresMappingRemovedMeanwhile has another router
// remove the last entry of a block, and with it the engine key mapping, between
// the read and the write of a batch that stores the block on the CPU tier. The
// removal of the CPU copy must still find its entry.
func TestProcessEventBatch_RedisRestoresMappingRemovedMeanwhile(t *testing.T) {
	const (
		blockSize = 16
		model     = "test-model"
	)
	tokens := makeTokens(2 * blockSize)
	stored := &BlockStoredEvent{BlockHashes: []uint64{100}, Tokens: tokens[:blockSize], BlockSize: blockSize}
	next := &BlockStoredEvent{BlockHashes: []uint64{101}, Tokens: tokens[blockSize:], BlockSize: blockSize}
	withTokens := *stored
	withTokens.DeviceTier = "cpu"
	for name, offloaded := range map[string]*BlockStoredEvent{
		"without_tokens": {BlockHashes: []uint64{100}, DeviceTier: "cpu"},
		"with_tokens":    &withTokens,
	} {
		t.Run(name, func(t *testing.T) {
			index, server := newRedisIndexForPool(t)
			otherIndex, err := kvblock.NewRedisIndex(&kvblock.RedisIndexConfig{Address: server.Addr()})
			require.NoError(t, err)
			pool, _, tp := newTestPool(t, blockSize)
			pool.index = index
			other, err := NewPool(DefaultConfig(), otherIndex, tp, nil)
			require.NoError(t, err)
			removeFrom := func(p *Pool, pod, tier string) {
				p.processEventBatch(t.Context(), &EventBatch{Events: []GenericEvent{
					&BlockRemovedEvent{BlockHashes: []uint64{100}, DeviceTier: tier},
				}}, pod, model)
			}

			other.processEventBatch(t.Context(), &EventBatch{Events: []GenericEvent{stored}}, "pod-b", model)
			hook := &roundTripHook{afterRead: func() { removeFrom(other, "pod-b", "") }}
			index.RedisClient.AddHook(hook)
			pool.processEventBatch(t.Context(), &EventBatch{Events: []GenericEvent{offloaded, next}}, "pod-a", model)
			require.Equal(t, 2, hook.count, "one read, one write")

			keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens[:blockSize], model, nil)
			require.NoError(t, err)
			require.Equal(t, map[string]bool{"cpu": true}, entryTiers(t, index, keys[0]))
			removeFrom(pool, "pod-a", "cpu")
			require.Empty(t, entryTiers(t, index, keys[0]))
		})
	}
}

func TestProcessEventBatch_RedisLearnsFormatAfterWrite(t *testing.T) {
	pool, _, _ := newTestPool(t, 16)
	index, server := newRedisIndexForPool(t)
	pool.index = index
	const pod = "10.0.0.1:8000"
	var writes, early atomic.Int64
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, _ ...string) bool {
		if command == "HSET" {
			writes.Add(1)
			if _, ok := pool.CacheFormats().Get(pod); ok {
				early.Add(1)
			}
		}
		return false
	})

	pool.processEventBatch(t.Context(), &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{BlockHashes: []uint64{100}, Tokens: makeTokens(16), BlockSize: 16},
	}}, pod, "test-model")

	require.EqualValues(t, 1, writes.Load())
	require.Zero(t, early.Load())
	_, ok := pool.CacheFormats().Get(pod)
	require.True(t, ok)
}

// The stores of a refused batch are not known to be missing, so requests still
// look the pod's blocks up under its format.
func TestProcessEventBatch_RedisLearnsFormatAfterRefusedWrite(t *testing.T) {
	pool, _, _ := newTestPool(t, 16)
	index, server := newRedisIndexForPool(t)
	pool.index = index
	const pod = "10.0.0.1:8000"
	server.Server().SetPreHook(func(peer *miniredisserver.Peer, command string, _ ...string) bool {
		if command != "HSET" {
			return false
		}
		peer.WriteError("MISCONF Errors writing to the AOF file")
		return true
	})

	batch := EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{BlockHashes: []uint64{100}, Tokens: makeTokens(16), BlockSize: 16},
	}}
	require.False(t, pool.processEventBatch(t.Context(), &batch, pod, "test-model"))
	// A consumer hears of a refused write that holds no removal too.
	require.ErrorIs(t, pool.ProcessEvents(t.Context(), EventSource{Endpoint: pod, ModelName: "test-model"}, batch), ErrIndexWrite)

	_, ok := pool.CacheFormats().Get(pod)
	require.True(t, ok)
}

func TestProcessEventBatch_RedisResolvesWindowStores(t *testing.T) {
	pool, _, tp := newWindowTestPool(t)
	index, _ := newRedisIndexForPool(t)
	pool.index = index
	window := 128
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 3000)

	process(t.Context(), pool,
		groupStore(1, KVCacheSpecKindSlidingWindow, &window, tokens, engineKeys, 0),
		groupStore(0, KVCacheSpecKindFullAttention, nil, tokens, engineKeys, 0))

	keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, windowTestModel, nil)
	require.NoError(t, err)
	requireGroups(t.Context(), t, index, keys, 0)
	requireGroups(t.Context(), t, pool.WindowIndex(), keys, 1)
}

// Stores ahead of an AllBlocksCleared in the same batch are cleared and no
// longer resolve as parents, and the ones behind it stay.
func TestProcessEventBatch_RedisClearInsideBatch(t *testing.T) {
	const blockSize = 16
	pool, _, _ := newTestPool(t, blockSize)
	index, server := newRedisIndexForPool(t)
	pool.index = index

	tokens := makeTokens(3 * blockSize)
	pool.processEventBatch(t.Context(), &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{BlockHashes: []uint64{100}, Tokens: tokens[:blockSize], BlockSize: blockSize},
		&AllBlocksClearedEvent{},
		&BlockStoredEvent{BlockHashes: []uint64{101}, Tokens: tokens[blockSize : 2*blockSize], BlockSize: blockSize, ParentHash: 100},
		&BlockStoredEvent{BlockHashes: []uint64{102}, Tokens: tokens[2*blockSize:], BlockSize: blockSize},
	}}, "10.0.0.1:8000", "test-model")

	engineKey := ModelEngineKey("test-model", 102)
	requestKey, err := index.GetRequestKey(t.Context(), engineKey)
	require.NoError(t, err)
	require.ElementsMatch(t, []string{requestKey.String(), "engine:" + engineKey.String()}, server.Keys())
}

func TestProcessRawMessage_RedisSpans(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	index, server := newRedisIndexForPool(t)
	server.SetError("NOREPLICAS")
	msg := &RawMessage{
		Topic: "kv@10.0.0.1:8000@test-model", Payload: []byte{1}, SourceEndpoint: "10.0.0.1:8000",
	}

	untraced, _, _ := newTestPool(t, 16)
	untraced.index = kvblock.NewTracedIndex(index)
	untraced.adapter = &sourceEndpointAdapter{}
	untraced.processRawMessage(t.Context(), msg)
	require.Empty(t, recorder.Ended(), "no spans when Config.Tracing is false")

	pool := newTracingPool(t)
	pool.index = kvblock.NewTracedIndex(index)
	pool.adapter = &sourceEndpointAdapter{}
	pool.processRawMessage(t.Context(), msg)
	flush := findEventSpan(t, recorder, "index_flush")
	require.Equal(t, findEventSpan(t, recorder, "events_process").SpanContext().SpanID(), flush.Parent().SpanID())
	require.Equal(t, codes.Error, flush.Status().Code)
}
