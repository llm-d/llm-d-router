/*
Copyright 2025 The llm-d Authors.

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

package kvblock_test

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/alicebob/miniredis/v2"
	miniredisserver "github.com/alicebob/miniredis/v2/server"
	"github.com/go-logr/logr/funcr"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	. "github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// createRedisIndexForTesting creates a new RedisIndex with a mock Redis server for testing.
func createRedisIndexForTesting(t testing.TB) Index {
	t.Helper()
	server, err := miniredis.Run()
	require.NoError(t, err)

	// Store server reference for cleanup
	t.Cleanup(func() {
		server.Close()
	})

	redisConfig := &RedisIndexConfig{
		Address: server.Addr(),
	}
	index, err := NewRedisIndex(redisConfig)
	require.NoError(t, err)
	return index
}

// TestRedisIndexBehavior tests the Redis index implementation using common test behaviors.
func TestRedisIndexBehavior(t *testing.T) {
	testCommonIndexBehavior(t, createRedisIndexForTesting)
}

func TestRedisClear_SkipsNonHashKeys(t *testing.T) {
	server, err := miniredis.Run()
	require.NoError(t, err)
	defer server.Close()

	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	ctx := t.Context()
	const coordinationKey = "coord:revision:request-1"
	keys := []BlockHash{111, 222}
	target := PodEntry{PodIdentifier: "target", DeviceTier: "gpu"}
	keeper := PodEntry{PodIdentifier: "keeper", DeviceTier: "gpu"}
	require.NoError(t, index.Add(ctx, nil, keys, []PodEntry{target, keeper}))
	require.NoError(t, server.Set(coordinationKey, "v1"))
	var coordinationHKeys atomic.Int64
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, args ...string) bool {
		if command == "HKEYS" && len(args) == 1 && args[0] == coordinationKey {
			coordinationHKeys.Add(1)
		}
		return false
	})

	require.NoError(t, index.Clear(ctx, target.PodIdentifier))
	require.Zero(t, coordinationHKeys.Load(), "Clear must not read coordination strings as hashes")

	for _, key := range keys {
		result, err := index.Lookup(ctx, []BlockHash{key}, nil)
		require.NoError(t, err)
		require.Equal(t, []PodEntry{keeper}, result[key])
	}
	value, err := server.Get(coordinationKey)
	require.NoError(t, err)
	require.Equal(t, "v1", value)
}

func TestRedisClear_ConnectionFailureReturnsError(t *testing.T) {
	server, err := miniredis.Run()
	require.NoError(t, err)

	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	server.Close()

	require.ErrorContains(t, index.Clear(t.Context(), "target"), "clear scan failed")
}

// TestRedisClear_RemovesOrphanedEngineMappings verifies that clearing the only
// pod holding a set of blocks leaves no engine:<hash> mapping behind, since no
// later BlockRemoved can prune it.
func TestRedisClear_RemovesOrphanedEngineMappings(t *testing.T) {
	tests := []struct {
		name        string
		engineKeys  []BlockHash
		requestKeys []BlockHash
	}{
		{name: "one_to_one", engineKeys: []BlockHash{101, 102, 103}, requestKeys: []BlockHash{1, 2, 3}},
		{name: "one_to_many", engineKeys: []BlockHash{201}, requestKeys: []BlockHash{11, 12, 13, 14}},
		{name: "many_to_one", engineKeys: []BlockHash{301, 302, 303, 304}, requestKeys: []BlockHash{31}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := miniredis.RunT(t)
			index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
			require.NoError(t, err)

			ctx := t.Context()
			pod := PodEntry{PodIdentifier: "pod-a:8000", DeviceTier: "gpu"}
			require.NoError(t, index.Add(ctx, tt.engineKeys, tt.requestKeys, []PodEntry{pod}))

			require.NoError(t, index.Clear(ctx, pod.PodIdentifier))

			got, err := index.Lookup(ctx, tt.requestKeys, nil)
			require.NoError(t, err)
			require.Empty(t, got)
			require.Empty(t, server.Keys(), "Clear of the only pod must leave no keys in Redis")
		})
	}
}

// TestRedisClear_KeepsEngineMappingsOfOtherPods verifies that Clear keeps an
// engine key mapping while another pod still holds one of its request keys.
func TestRedisClear_KeepsEngineMappingsOfOtherPods(t *testing.T) {
	index := createRedisIndexForTesting(t)
	ctx := t.Context()
	target := PodEntry{PodIdentifier: "target", DeviceTier: "gpu"}
	keeper := PodEntry{PodIdentifier: "keeper", DeviceTier: "gpu"}
	require.NoError(t, index.Add(ctx, []BlockHash{11}, []BlockHash{21, 22}, []PodEntry{target}))
	require.NoError(t, index.Add(ctx, nil, []BlockHash{22}, []PodEntry{keeper}))

	require.NoError(t, index.Clear(ctx, target.PodIdentifier))

	got, err := index.GetRequestKey(ctx, 11)
	require.NoError(t, err)
	require.Equal(t, BlockHash(22), got)
}

// roundTripCounter counts one round trip per command or pipeline sent.
type roundTripCounter struct{ trips atomic.Int64 }

func (c *roundTripCounter) DialHook(next redis.DialHook) redis.DialHook { return next }

func (c *roundTripCounter) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, cmd redis.Cmder) error {
		c.trips.Add(1)
		return next(ctx, cmd)
	}
}

func (c *roundTripCounter) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return func(ctx context.Context, cmds []redis.Cmder) error {
		c.trips.Add(1)
		return next(ctx, cmds)
	}
}

func TestRedisClear_PipelinesRoundTrips(t *testing.T) {
	const numKeys = 1000
	tests := []struct {
		name        string
		targetEvery int
	}{
		{name: "target_holds_every_key", targetEvery: 1},
		{name: "target_holds_some_keys", targetEvery: 7},
		{name: "target_holds_no_key", targetEvery: numKeys + 1},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			index := createRedisIndexForTesting(t)
			keeper := PodEntry{PodIdentifier: "keeper", DeviceTier: "gpu"}
			keys := make([]BlockHash, numKeys)
			for i := range keys {
				keys[i] = BlockHash(i + 1)
				entries := []PodEntry{keeper}
				if (i+1)%tt.targetEvery == 0 {
					// A tier per key exposes an HDEL sent to the wrong key.
					entries = append(entries, PodEntry{PodIdentifier: "target", DeviceTier: keys[i].String()})
				}
				require.NoError(t, index.Add(ctx, nil, keys[i:i+1], entries))
			}

			counter := &roundTripCounter{}
			index.(*RedisIndex).RedisClient.AddHook(counter)
			require.NoError(t, index.Clear(ctx, "target"))
			trips := counter.trips.Load()
			t.Logf("Clear took %d round trips for %d keys", trips, numKeys)

			got, err := index.Lookup(ctx, keys, nil)
			require.NoError(t, err)
			for _, key := range keys {
				require.Equal(t, []PodEntry{keeper}, got[key], "key %s", key)
			}
			require.Less(t, trips, int64(50))
		})
	}
}

func TestRedisClear_ReturnsCommandErrorAndCanBeRepeated(t *testing.T) {
	for _, failing := range []string{"HKEYS", "HDEL"} {
		t.Run(strings.ToLower(failing), func(t *testing.T) {
			server := miniredis.RunT(t)
			index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
			require.NoError(t, err)
			require.NoError(t, index.Add(t.Context(), nil, []BlockHash{1, 2, 3}, []PodEntry{{PodIdentifier: "target"}}))

			var calls atomic.Int64
			failedKey := make(chan string, 1)
			server.Server().SetPreHook(func(peer *miniredisserver.Peer, command string, args ...string) bool {
				if command != failing || calls.Add(1) != 2 {
					return false
				}
				failedKey <- args[0]
				peer.WriteError("ERR injected")
				return true
			})

			err = index.Clear(t.Context(), "target")
			require.Len(t, failedKey, 1, "expected the second %s to fail", failing)
			key := <-failedKey
			require.ErrorContains(t, err, "failed for "+key+": ERR injected")
			require.NoError(t, index.Clear(t.Context(), "target"))
			require.Empty(t, server.Keys())
		})
	}
}

func TestRedisClear_ReturnsContextCanceled(t *testing.T) {
	server := miniredis.RunT(t)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)
	require.NoError(t, index.Add(t.Context(), nil, []BlockHash{1}, []PodEntry{{PodIdentifier: "target"}}))

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, _ ...string) bool {
		if command == "HKEYS" {
			cancel()
		}
		return false
	})

	require.ErrorIs(t, index.Clear(ctx, "target"), context.Canceled)
	require.True(t, server.Exists("1"))
}

func TestRedisClear_KeepsFieldsAddedAfterRead(t *testing.T) {
	server := miniredis.RunT(t)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)
	keys := []BlockHash{1}
	require.NoError(t, index.Add(t.Context(), nil, keys, []PodEntry{{PodIdentifier: "target"}}))

	added := []PodEntry{{PodIdentifier: "keeper"}, {PodIdentifier: "target", DeviceTier: "cpu"}}
	addErr := make(chan error, 1)
	var firstRead sync.Once
	var read atomic.Bool
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, _ ...string) bool {
		// Adding on the first command after HKEYS exposes a second read.
		if read.Swap(false) {
			addErr <- index.Add(t.Context(), nil, keys, added)
		}
		if command == "HKEYS" {
			firstRead.Do(func() { read.Store(true) })
		}
		return false
	})

	require.NoError(t, index.Clear(t.Context(), "target"))
	require.Len(t, addErr, 1, "expected Add to run after HKEYS")
	require.NoError(t, <-addErr)
	got, err := index.Lookup(t.Context(), keys, nil)
	require.NoError(t, err)
	require.ElementsMatch(t, added, got[1])
}

// TestRedisIndexEvictLookupFailure verifies that a lookup failure (e.g. lost
// connectivity) is propagated instead of being reported as a successful no-op,
// so callers and metrics do not treat a failed eviction as completed.
func TestRedisIndexEvictLookupFailure(t *testing.T) {
	server, err := miniredis.Run()
	require.NoError(t, err)

	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	server.Close()

	require.Error(t, index.Evict(t.Context(), EngineKey, []BlockHash{0xC1EA00F1}, []PodEntry{{}}))
}

// TestRedisIndexEvictMissingEngineKeyIsNoOp pins the intentional no-op when
// the engine key has no request-key mapping: eviction of an absent key is not
// an error and must not be counted as a failure.
func TestRedisIndexEvictMissingEngineKeyIsNoOp(t *testing.T) {
	index := createRedisIndexForTesting(t)

	require.NoError(t, index.Evict(t.Context(), EngineKey, []BlockHash{0xC1EA00F2}, []PodEntry{{}}))
}

// TestRedisBatchEvictPreservesMappingAndPrunesNext verifies that the batched
// engine-key prune script advances to the next group after a group whose
// request key is retained by another pod's entry.
func TestRedisBatchEvictPreservesMappingAndPrunesNext(t *testing.T) {
	ctx := t.Context()
	index := createRedisIndexForTesting(t)
	pod := PodEntry{PodIdentifier: "target", DeviceTier: "gpu"}
	keeper := PodEntry{PodIdentifier: "keeper", DeviceTier: "gpu"}

	require.NoError(t, index.Add(ctx,
		[]BlockHash{11}, []BlockHash{21, 22}, []PodEntry{pod}))
	require.NoError(t, index.Add(ctx,
		[]BlockHash{12}, []BlockHash{23}, []PodEntry{pod}))
	require.NoError(t, index.Add(ctx,
		nil, []BlockHash{21}, []PodEntry{keeper}))

	require.NoError(t, index.Evict(ctx,
		EngineKey, []BlockHash{11, 12}, []PodEntry{pod}))

	result, err := index.Lookup(ctx, []BlockHash{21}, nil)
	require.NoError(t, err)
	require.Equal(t, []PodEntry{keeper}, result[21])

	for _, key := range []BlockHash{22, 23} {
		result, err := index.Lookup(ctx, []BlockHash{key}, nil)
		require.NoError(t, err)
		require.Empty(t, result[key])
	}

	_, err = index.GetRequestKey(ctx, 11)
	require.NoError(t, err)
	_, err = index.GetRequestKey(ctx, 12)
	require.Error(t, err)
}

// TestRedisIndexEngineEvictKeepsMappingAddedConcurrently holds pod B's HSET
// until pod A's engine-key eviction of the same block has finished. Pod B's
// entry must stay reachable through its engine key, or later removals and child
// stores for that engine key cannot resolve it.
func TestRedisIndexEngineEvictKeepsMappingAddedConcurrently(t *testing.T) {
	ctx := t.Context()
	server, err := miniredis.Run()
	require.NoError(t, err)
	t.Cleanup(server.Close)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	const (
		engineKey  BlockHash = 9001
		requestKey BlockHash = 1
	)
	podA := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	podB := PodEntry{PodIdentifier: "10.0.0.2:8000", DeviceTier: "gpu"}
	require.NoError(t, index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{podA}))

	reached, release := make(chan struct{}), make(chan struct{})
	var once sync.Once
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, args ...string) bool {
		if command == "HSET" && len(args) > 1 && args[0] == requestKey.String() &&
			strings.Contains(args[1], podB.PodIdentifier) {
			once.Do(func() {
				close(reached)
				<-release
			})
		}
		return false
	})

	added := make(chan error, 1)
	go func() {
		added <- index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{podB})
	}()
	<-reached
	require.NoError(t, index.Evict(ctx, EngineKey, []BlockHash{engineKey}, []PodEntry{podA}))
	close(release)
	require.NoError(t, <-added)

	result, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	require.Equal(t, []PodEntry{podB}, result[requestKey])
	got, err := index.GetRequestKey(ctx, engineKey)
	require.NoError(t, err, "engine key mapping removed while pod B's entry remains")
	require.Equal(t, requestKey, got)
}

// TestRedisIndexEngineEvictKeepsMappingChangedSinceRead verifies that an
// engine-key eviction whose group was read before another store remapped the
// engine key keeps the new mapping, so the later BlockRemoved for that engine
// key still resolves it.
func TestRedisIndexEngineEvictKeepsMappingChangedSinceRead(t *testing.T) {
	const (
		engineKey BlockHash = 9101
		oldKey    BlockHash = 1
		newKey    BlockHash = 2
	)
	podA := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	podB := PodEntry{PodIdentifier: "10.0.0.2:8000", DeviceTier: "gpu"}

	tests := []struct {
		name       string
		dropOldSet bool
	}{
		{name: "mapping_added_to_set"},
		{name: "set_recreated_with_other_key", dropOldSet: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			server := miniredis.RunT(t)
			index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
			require.NoError(t, err)
			require.NoError(t, index.Add(ctx, []BlockHash{engineKey}, []BlockHash{oldKey}, []PodEntry{podA}))

			// Remap the engine key after Evict has read its group and before
			// the prune script runs.
			remapped := make(chan error, 1)
			var once sync.Once
			server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, _ ...string) bool {
				if command == "EVALSHA" || command == "EVAL" {
					once.Do(func() {
						if tt.dropOldSet {
							server.Del("engine:" + engineKey.String())
						}
						remapped <- index.Add(ctx, []BlockHash{engineKey}, []BlockHash{newKey}, []PodEntry{podB})
					})
				}
				return false
			})

			require.NoError(t, index.Evict(ctx, EngineKey, []BlockHash{engineKey}, []PodEntry{podA}))
			require.NoError(t, <-remapped)

			require.NoError(t, index.Evict(ctx, EngineKey, []BlockHash{engineKey}, []PodEntry{podB}))
			result, err := index.Lookup(ctx, []BlockHash{newKey}, nil)
			require.NoError(t, err)
			require.Empty(t, result, "pod B's BlockRemoved must resolve the engine key to its request key")
		})
	}
}

// TestRedisIndexEngineEvictBetweenHSetAndZAddPreservesMapping holds pod B's
// ZADD after pod B's HSET has already written to requestKey, while pod A's
// engine-key Evict runs pruneEngineKeyScript. Because HSET ran first, HLEN > 0
// keeps the engine key mapping alive without MULTI/EXEC.
func TestRedisIndexEngineEvictBetweenHSetAndZAddPreservesMapping(t *testing.T) {
	ctx := t.Context()
	server, err := miniredis.Run()
	require.NoError(t, err)
	t.Cleanup(server.Close)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	const (
		engineKey  BlockHash = 9001
		requestKey BlockHash = 1
	)
	podA := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	podB := PodEntry{PodIdentifier: "10.0.0.2:8000", DeviceTier: "gpu"}
	require.NoError(t, index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{podA}))

	reached, release := make(chan struct{}), make(chan struct{})
	releaseHook := sync.OnceFunc(func() { close(release) })
	defer releaseHook()
	var once sync.Once
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, args ...string) bool {
		if command == "ZADD" && len(args) > 0 && args[0] == "engine:"+engineKey.String() {
			once.Do(func() {
				close(reached)
				<-release
			})
		}
		return false
	})

	added := make(chan error, 1)
	go func() {
		added <- index.Add(ctx, []BlockHash{engineKey}, []BlockHash{requestKey}, []PodEntry{podB})
	}()
	<-reached
	require.NoError(t, index.Evict(ctx, EngineKey, []BlockHash{engineKey}, []PodEntry{podA}))

	// Verify BEFORE releasing pod B's ZADD: pod B's HSET already ran, so
	// pruneEngineKeyScript must have kept engineKey alive without MULTI/EXEC.
	got, err := index.GetRequestKey(ctx, engineKey)
	require.NoError(t, err, "engine key mapping removed while pod B's HSET was already present")
	require.Equal(t, requestKey, got)

	releaseHook()
	require.NoError(t, <-added)

	result, err := index.Lookup(ctx, []BlockHash{requestKey}, nil)
	require.NoError(t, err)
	require.Equal(t, []PodEntry{podB}, result[requestKey])
	got, err = index.GetRequestKey(ctx, engineKey)
	require.NoError(t, err, "engine key mapping removed while pod B's entry remains")
	require.Equal(t, requestKey, got)
}

// TestRedisIndexAddUsesNonTransactionalPipeline verifies Add uses a plain
// Pipeline (no MULTI/EXEC), sends one multi-field HSET per request key before
// one variadic ZADD per engine key.
func TestRedisIndexAddUsesNonTransactionalPipeline(t *testing.T) {
	ctx := t.Context()
	server, err := miniredis.Run()
	require.NoError(t, err)
	t.Cleanup(server.Close)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	var mu sync.Mutex
	var cmds []string
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, _ ...string) bool {
		mu.Lock()
		cmds = append(cmds, command)
		mu.Unlock()
		return false
	})

	pods := []PodEntry{
		{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"},
		{PodIdentifier: "10.0.0.2:8000", DeviceTier: "gpu"},
	}
	// 1:many mapping (1 engine key -> 2 request keys) with 2 pod entries:
	// expects 2 multi-field HSETs followed by 1 variadic ZADD and no MULTI/EXEC.
	require.NoError(t, index.Add(ctx, []BlockHash{101}, []BlockHash{1, 2}, pods))

	mu.Lock()
	got := append([]string(nil), cmds...)
	mu.Unlock()

	require.NotContains(t, got, "MULTI")
	require.NotContains(t, got, "EXEC")
	require.Equal(t, []string{"HSET", "HSET", "ZADD"}, got)
}

// TestRedisLookup_OneBadKeyDoesNotDiscardOtherMatches verifies that a single
// key with a Redis type conflict (for example a stale key of the wrong type
// sharing the request-key namespace) does not fail keys elsewhere in the
// same Lookup call.
func TestRedisLookup_OneBadKeyDoesNotDiscardOtherMatches(t *testing.T) {
	server, err := miniredis.Run()
	require.NoError(t, err)
	defer server.Close()

	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	goodKey := BlockHash(111)
	err = index.Add(t.Context(), nil, []BlockHash{goodKey},
		[]PodEntry{{PodIdentifier: "pod-a", DeviceTier: "gpu"}})
	require.NoError(t, err)

	// Request keys carry no namespace prefix, so a key of the wrong Redis
	// type can collide with one.
	badKey := BlockHash(222)
	require.NoError(t, server.Set(badKey.String(), "not-a-hash"))

	result, err := index.Lookup(t.Context(), []BlockHash{goodKey, badKey}, sets.Set[string]{})
	require.NoError(t, err)
	require.Contains(t, result, goodKey)
	require.NotContains(t, result, badKey)
}

// TestRedisLookup_ConnectionFailureReturnsError verifies that a Lookup call
// still reports an error when the pipeline round-trip fails outright, rather
// than silently returning an empty result.
func TestRedisLookup_ConnectionFailureReturnsError(t *testing.T) {
	server, err := miniredis.Run()
	require.NoError(t, err)

	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	server.Close()

	result, err := index.Lookup(t.Context(), []BlockHash{111, 222}, sets.Set[string]{})
	require.Error(t, err)
	require.Empty(t, result)
}

// TestRedisLookup_SingleBadKeyIsNotAPipelineFailure verifies that a Lookup
// call for exactly one key -- the shape every single-block prompt uses --
// does not misclassify that key's own WRONGTYPE conflict as a pipeline
// round-trip failure. len(results) == 1 made every result error, which is
// exactly the shape a genuine connection failure also produces.
func TestRedisLookup_SingleBadKeyIsNotAPipelineFailure(t *testing.T) {
	server, err := miniredis.Run()
	require.NoError(t, err)
	defer server.Close()

	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	badKey := BlockHash(222)
	require.NoError(t, server.Set(badKey.String(), "not-a-hash"))

	result, err := index.Lookup(t.Context(), []BlockHash{badKey}, sets.Set[string]{})
	require.NoError(t, err)
	require.Empty(t, result)
}

// TestRedisLookup_AllKeysBadIsNotAPipelineFailure verifies that a Lookup
// call where every key hits a WRONGTYPE conflict reports the same outcome
// as a normal zero-block cache miss (no error, empty result), not a
// pipeline failure -- the same prefix-chain shape as
// TestRedisLookup_SingleBadKeyIsNotAPipelineFailure, just with more than
// one key all erroring the same way.
func TestRedisLookup_AllKeysBadIsNotAPipelineFailure(t *testing.T) {
	server, err := miniredis.Run()
	require.NoError(t, err)
	defer server.Close()

	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	badKey1, badKey2 := BlockHash(222), BlockHash(333)
	require.NoError(t, server.Set(badKey1.String(), "not-a-hash"))
	require.NoError(t, server.Set(badKey2.String(), "not-a-hash"))

	result, err := index.Lookup(t.Context(), []BlockHash{badKey1, badKey2}, sets.Set[string]{})
	require.NoError(t, err)
	require.Empty(t, result)
}

// A lookup that reaches the end of the cached prefix is the normal case on
// almost every request, so it must not log at the default verbosity.
func TestRedisLookup_PrefixEndIsQuietAtDefaultVerbosity(t *testing.T) {
	index := createRedisIndexForTesting(t)
	var logged []string
	logger := funcr.New(func(prefix, args string) {
		logged = append(logged, prefix+" "+args)
	}, funcr.Options{Verbosity: 0})
	ctx := log.IntoContext(context.Background(), logger)

	pod := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	require.NoError(t, index.Add(ctx, nil, []BlockHash{1}, []PodEntry{pod}))

	got, err := index.Lookup(ctx, []BlockHash{1, 2, 3}, sets.New[string]())
	require.NoError(t, err)
	require.Equal(t, map[BlockHash][]PodEntry{1: {pod}}, got)
	require.Empty(t, logged)
}

func TestRedisLookup_StopsBeforeLaterChunksAfterPrefixMiss(t *testing.T) {
	server := miniredis.RunT(t)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	ctx := t.Context()
	pod := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	keys := make([]BlockHash, 769)
	for i := range keys {
		keys[i] = BlockHash(i + 1)
	}
	require.NoError(t, index.Add(ctx, nil, keys[:256], []PodEntry{pod}))

	var hkeysCount atomic.Int64
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, _ ...string) bool {
		if command == "HKEYS" {
			hkeysCount.Add(1)
		}
		return false
	})

	got, err := index.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	require.Len(t, got, 256)
	// The first miss is at key 257, so Lookup must not send the third chunk.
	// The miss is discovered in the second chunk, after both chunks have been
	// sent, and the third chunk must not be started.
	require.Equal(t, int64(768), hkeysCount.Load())
}

func TestRedisLookup_ChunkedFullHitPreservesKeys(t *testing.T) {
	server := miniredis.RunT(t)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	ctx := t.Context()
	pod := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	keys := make([]BlockHash, 257)
	for i := range keys {
		keys[i] = BlockHash(i + 1)
	}
	require.NoError(t, index.Add(ctx, nil, keys, []PodEntry{pod}))

	var hkeysCount atomic.Int64
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, _ ...string) bool {
		if command == "HKEYS" {
			hkeysCount.Add(1)
		}
		return false
	})

	got, err := index.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	require.Len(t, got, len(keys))
	require.Equal(t, []PodEntry{pod}, got[keys[256]])
	require.Equal(t, []PodEntry{pod}, got[keys[200]])
	require.Equal(t, int64(len(keys)), hkeysCount.Load())
}

func TestRedisLookup_ChunkTwoTransportFailureDiscardsPartialResults(t *testing.T) {
	server := miniredis.RunT(t)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	ctx := t.Context()
	pod := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	keys := make([]BlockHash, 513)
	for i := range keys {
		keys[i] = BlockHash(i + 1)
	}
	require.NoError(t, index.Add(ctx, nil, keys[:256], []PodEntry{pod}))

	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, args ...string) bool {
		if command == "HKEYS" && len(args) == 1 && args[0] == keys[256].String() {
			server.Close()
		}
		return false
	})

	got, err := index.Lookup(ctx, keys, nil)
	require.Error(t, err)
	require.Nil(t, got)
}

func TestRedisLookup_ChunkTwoWrongTypeReturnsPartialResults(t *testing.T) {
	server := miniredis.RunT(t)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	ctx := t.Context()
	pod := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	keys := make([]BlockHash, 513)
	for i := range keys {
		keys[i] = BlockHash(i + 1)
	}
	require.NoError(t, index.Add(ctx, nil, keys[:256], []PodEntry{pod}))
	require.NoError(t, server.Set(keys[256].String(), "not-a-hash"))

	got, err := index.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	require.Len(t, got, 256)
	require.Equal(t, []PodEntry{pod}, got[keys[255]])
	require.NotContains(t, got, keys[256])
}

func TestRedisLookup_ChunkTwoPodFilterMissStopsLookup(t *testing.T) {
	server := miniredis.RunT(t)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	ctx := t.Context()
	selected := PodEntry{PodIdentifier: "10.0.0.1:8000", DeviceTier: "gpu"}
	unselected := PodEntry{PodIdentifier: "10.0.0.2:8000", DeviceTier: "gpu"}
	keys := make([]BlockHash, 769)
	for i := range keys {
		keys[i] = BlockHash(i + 1)
	}
	require.NoError(t, index.Add(ctx, nil, keys[:256], []PodEntry{selected}))
	require.NoError(t, index.Add(ctx, nil, []BlockHash{keys[256]}, []PodEntry{unselected}))

	var hkeysCount atomic.Int64
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, _ ...string) bool {
		if command == "HKEYS" {
			hkeysCount.Add(1)
		}
		return false
	})

	got, err := index.Lookup(ctx, keys, sets.New(selected.PodIdentifier))
	require.NoError(t, err)
	require.Len(t, got, 256)
	require.Equal(t, int64(768), hkeysCount.Load())
}

func TestRedisLookup_SkipsSpeculativeFields(t *testing.T) {
	const (
		legacySpecOrphan = `{"PodIdentifier":"orphan:8000","DeviceTier":"","Speculative":true,"HasGroup":false,"GroupIdx":0}`
		legacySpecTiered = `{"PodIdentifier":"orphan-gpu:8000","DeviceTier":"gpu","Speculative":true,"HasGroup":true,"GroupIdx":1}`
		confirmedNoField = `{"PodIdentifier":"pod-new:8000","DeviceTier":"gpu"}`
	)

	confirmedPod := PodEntry{PodIdentifier: "pod-cpu:8000", DeviceTier: "cpu"}
	confirmedNew := PodEntry{PodIdentifier: "pod-new:8000", DeviceTier: "gpu"}

	tests := []struct {
		name        string
		rawFields   map[BlockHash][]string
		confirmed   map[BlockHash][]PodEntry
		speculative map[BlockHash][]PodEntry
		lookupKeys  []BlockHash
		filter      sets.Set[string]
		want        map[BlockHash][]PodEntry
	}{
		{
			name: "speculative_only_returns_empty",
			rawFields: map[BlockHash][]string{
				1: {legacySpecOrphan},
				2: {legacySpecOrphan},
			},
			lookupKeys: []BlockHash{1, 2},
			want:       map[BlockHash][]PodEntry{},
		},
		{
			name: "skips_speculative_and_keeps_confirmed_on_same_key",
			rawFields: map[BlockHash][]string{
				1: {legacySpecOrphan, legacySpecTiered, confirmedNoField},
			},
			confirmed: map[BlockHash][]PodEntry{
				1: {confirmedPod},
			},
			speculative: map[BlockHash][]PodEntry{
				1: {{PodIdentifier: "orphan-add:8000", Speculative: true}},
			},
			lookupKeys: []BlockHash{1},
			want: map[BlockHash][]PodEntry{
				1: {confirmedPod, confirmedNew},
			},
		},
		{
			name: "speculative_only_key_cuts_prefix_chain",
			rawFields: map[BlockHash][]string{
				2: {legacySpecOrphan},
			},
			confirmed: map[BlockHash][]PodEntry{
				1: {confirmedPod},
				3: {confirmedPod},
			},
			lookupKeys: []BlockHash{1, 2, 3},
			want: map[BlockHash][]PodEntry{
				1: {confirmedPod},
			},
		},
		{
			name: "filtered_lookup_ignores_speculative_match",
			rawFields: map[BlockHash][]string{
				1: {legacySpecOrphan},
			},
			confirmed: map[BlockHash][]PodEntry{
				1: {confirmedPod},
			},
			lookupKeys: []BlockHash{1},
			filter:     sets.New("orphan:8000"),
			want:       map[BlockHash][]PodEntry{},
		},
		{
			name: "repeated_keys_skip_speculative_consistently",
			rawFields: map[BlockHash][]string{
				1: {legacySpecOrphan},
			},
			confirmed: map[BlockHash][]PodEntry{
				1: {confirmedPod},
			},
			lookupKeys: []BlockHash{1, 1},
			want: map[BlockHash][]PodEntry{
				1: {confirmedPod},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := miniredis.RunT(t)
			index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
			require.NoError(t, err)

			ctx := t.Context()
			for key, fields := range tt.rawFields {
				for _, field := range fields {
					server.HSet(key.String(), field, "")
				}
			}
			for key, entries := range tt.confirmed {
				require.NoError(t, index.Add(ctx, nil, []BlockHash{key}, entries))
			}
			for key, entries := range tt.speculative {
				require.NoError(t, index.Add(ctx, nil, []BlockHash{key}, entries))
			}

			got, err := index.Lookup(ctx, tt.lookupKeys, tt.filter)
			require.NoError(t, err)
			require.Len(t, got, len(tt.want))
			for key, wantEntries := range tt.want {
				require.ElementsMatch(t, wantEntries, got[key])
			}
		})
	}
}

func TestRedisClear_RemovesSpeculativeFields(t *testing.T) {
	server := miniredis.RunT(t)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	ctx := t.Context()
	key := BlockHash(42)
	const orphanField = `{"PodIdentifier":"orphan:8000","DeviceTier":"","Speculative":true,"HasGroup":false,"GroupIdx":0}`
	server.HSet(key.String(), orphanField, "")
	keeper := PodEntry{PodIdentifier: "keeper:8000", DeviceTier: "gpu"}
	require.NoError(t, index.Add(ctx, nil, []BlockHash{key}, []PodEntry{keeper}))

	require.NoError(t, index.Clear(ctx, "orphan:8000"))

	fields, err := server.HKeys(key.String())
	require.NoError(t, err)
	require.NotContains(t, fields, orphanField, "Clear must remove legacy speculative fields from Redis")
	require.Len(t, fields, 1)

	got, err := index.Lookup(ctx, []BlockHash{key}, nil)
	require.NoError(t, err)
	require.Equal(t, []PodEntry{keeper}, got[key])
}

func TestRedisLookup_ConcurrentWithSpeculativeFields(t *testing.T) {
	server := miniredis.RunT(t)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	ctx := t.Context()
	keys := []BlockHash{1, 2, 3, 4}
	confirmed := PodEntry{PodIdentifier: "pod-gpu:8000", DeviceTier: "gpu"}
	speculative := PodEntry{PodIdentifier: "orphan:8000", Speculative: true}
	require.NoError(t, index.Add(ctx, nil, keys, []PodEntry{confirmed, speculative}))

	const workers = 8
	errCh := make(chan error, workers*20+2)
	var wg sync.WaitGroup
	for range workers {
		wg.Go(func() {
			for range 20 {
				got, err := index.Lookup(ctx, keys, nil)
				if err != nil {
					errCh <- err
					return
				}
				for _, k := range keys {
					for _, e := range got[k] {
						if e.PodIdentifier == speculative.PodIdentifier {
							errCh <- fmt.Errorf("unexpected speculative entry %+v for key %v", e, k)
							return
						}
					}
				}
			}
		})
	}
	wg.Go(func() {
		for range 10 {
			if err := index.Add(ctx, nil, keys, []PodEntry{confirmed, speculative}); err != nil {
				errCh <- err
				return
			}
		}
	})
	wg.Go(func() {
		for range 5 {
			if err := index.Clear(ctx, speculative.PodIdentifier); err != nil {
				errCh <- err
				return
			}
		}
	})
	wg.Wait()
	close(errCh)
	for err := range errCh {
		require.NoError(t, err)
	}
}
