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
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/alicebob/miniredis/v2"
	miniredisserver "github.com/alicebob/miniredis/v2/server"
	"github.com/go-logr/logr/funcr"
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

// TestRedisIndexEngineEvictKeepsMappingAddedConcurrently holds pod B's HSET,
// which Add sends after its ZADD, until pod A's engine-key eviction of the same
// block has finished. Pod B's entry must stay reachable through its engine key,
// or later removals and child stores for that engine key cannot resolve it.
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

// Versions up to v1.0.0 wrote speculative rows to Redis and evicted them when
// an in-process lease expired, so a replica that stopped before the lease ran
// out left them behind. Lookup skips them by their raw bytes, which keeps
// working once PodEntry has no Speculative field to decode them into.
func TestRedisLookup_SkipsSpeculativeRowsFromEarlierVersions(t *testing.T) {
	server := miniredis.RunT(t)
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)

	keys := []BlockHash{1, 2}
	confirmed := PodEntry{PodIdentifier: "pod-b:8000", DeviceTier: "cpu"}
	require.NoError(t, index.Add(t.Context(), nil, keys[:1], []PodEntry{confirmed}))
	for _, key := range keys {
		server.HSet(key.String(),
			`{"PodIdentifier":"pod-a:8000","DeviceTier":"","Speculative":true,"HasGroup":false,"GroupIdx":0}`, "")
	}

	got, err := index.Lookup(t.Context(), keys, sets.New[string]())
	require.NoError(t, err)
	require.Equal(t, map[BlockHash][]PodEntry{1: {confirmed}}, got)
}
