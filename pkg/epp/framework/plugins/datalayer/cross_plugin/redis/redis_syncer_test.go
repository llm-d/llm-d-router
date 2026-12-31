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

package redis

import (
	"bytes"
	"context"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	miniredisserver "github.com/alicebob/miniredis/v2/server"
	goredis "github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
)

const (
	testEndpointID      = "vortex/backend-rank-0"
	testReplicaID       = "epp-a"
	testStateTTL        = time.Minute
	testCoordinationTTL = 3 * time.Minute
)

var testStateKey = fwkdl.StateKey("inflight")

type customValue struct {
	Count int
}

type cloneableInt int

func (v cloneableInt) Clone() fwkdl.Cloneable { return v }

type commandRecorder struct {
	commands []goredis.Cmder
	err      error
}

func (r *commandRecorder) DialHook(next goredis.DialHook) goredis.DialHook {
	return func(ctx context.Context, network, addr string) (net.Conn, error) {
		return next(ctx, network, addr)
	}
}

func (r *commandRecorder) ProcessHook(_ goredis.ProcessHook) goredis.ProcessHook {
	return func(_ context.Context, cmd goredis.Cmder) error {
		r.commands = append(r.commands, cmd)
		return r.err
	}
}

func (r *commandRecorder) ProcessPipelineHook(_ goredis.ProcessPipelineHook) goredis.ProcessPipelineHook {
	return func(_ context.Context, commands []goredis.Cmder) error {
		r.commands = append(r.commands, commands...)
		return r.err
	}
}

type hgetallCounter struct {
	count atomic.Int64
}

type miniredisHExpireCompatibilityHook struct{}

func (h *miniredisHExpireCompatibilityHook) DialHook(next goredis.DialHook) goredis.DialHook {
	return next
}

func (h *miniredisHExpireCompatibilityHook) ProcessHook(next goredis.ProcessHook) goredis.ProcessHook {
	return func(ctx context.Context, cmd goredis.Cmder) error {
		rewriteHPExpireForMiniredis(cmd)
		return next(ctx, cmd)
	}
}

func (h *miniredisHExpireCompatibilityHook) ProcessPipelineHook(next goredis.ProcessPipelineHook) goredis.ProcessPipelineHook {
	return func(ctx context.Context, cmds []goredis.Cmder) error {
		for _, cmd := range cmds {
			rewriteHPExpireForMiniredis(cmd)
		}
		return next(ctx, cmds)
	}
}

func rewriteHPExpireForMiniredis(cmd goredis.Cmder) {
	if !strings.EqualFold(cmd.Name(), "HPEXPIRE") {
		return
	}
	args := cmd.Args()
	ttlMillis, ok := args[2].(int64)
	if !ok {
		return
	}
	args[0] = "HEXPIRE"
	args[2] = (ttlMillis + 999) / 1000
}

func (c *hgetallCounter) DialHook(next goredis.DialHook) goredis.DialHook { return next }

func (c *hgetallCounter) ProcessHook(next goredis.ProcessHook) goredis.ProcessHook {
	return func(ctx context.Context, cmd goredis.Cmder) error {
		c.record(cmd)
		return next(ctx, cmd)
	}
}

func (c *hgetallCounter) ProcessPipelineHook(next goredis.ProcessPipelineHook) goredis.ProcessPipelineHook {
	return func(ctx context.Context, cmds []goredis.Cmder) error {
		for _, cmd := range cmds {
			c.record(cmd)
		}
		return next(ctx, cmds)
	}
}

func (c *hgetallCounter) record(cmd goredis.Cmder) {
	if cmd.Name() == "hgetall" {
		c.count.Add(1)
	}
}

func newTestSyncer(t testing.TB, server *miniredis.Miniredis, replicaID string) (*RedisSyncer, *hgetallCounter) {
	t.Helper()
	counter := &hgetallCounter{}
	client := goredis.NewClient(&goredis.Options{Addr: server.Addr()})
	client.AddHook(&miniredisHExpireCompatibilityHook{})
	client.AddHook(counter)
	t.Cleanup(func() { require.NoError(t, client.Close()) })
	return &RedisSyncer{
		replicaID:       replicaID,
		client:          client,
		stateTTL:        testStateTTL,
		coordinationTTL: testCoordinationTTL,
	}, counter
}

func seedReplica(t testing.TB, server *miniredis.Miniredis, key fwkdl.StateKey, replicaID string, value any) {
	t.Helper()
	data, err := crossreplica.EncodeValue(value)
	require.NoError(t, err)
	server.HSet(string(key)+":"+testEndpointID, replicaID, string(data))
}

func sumInts(values []any) any {
	total := 0
	for _, value := range values {
		total += value.(int)
	}
	return total
}

func sumCloneableInts(values []any) any {
	var total cloneableInt
	for _, value := range values {
		total += value.(cloneableInt)
	}
	return total
}

func sumCustomValues(values []any) any {
	total := &customValue{}
	for _, value := range values {
		total.Count += value.(*customValue).Count
	}
	return total
}

func getSum(t testing.TB, syncer *RedisSyncer, key fwkdl.StateKey, endpointID string, local any) int {
	t.Helper()
	value := syncer.get(fwkdl.CrossReplicaSpec{StateKey: key, Aggregate: sumInts}, endpointID, local)
	return value.(int)
}

func TestSetPreparesPeerAggregateAndGetCombinesLiveLocal(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, counter := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, testStateKey, "epp-b", cloneableInt(7))
	local := cloneableInt(4)
	var aggregateCalls atomic.Int64
	aggregate := func(values []any) any {
		aggregateCalls.Add(1)
		return sumCloneableInts(values)
	}
	spec := fwkdl.CrossReplicaSpec{
		StateKey:  testStateKey,
		Read:      func(string) fwkdl.Cloneable { return local },
		Aggregate: aggregate,
	}

	require.NoError(t, syncer.Set(context.Background(), spec, testEndpointID))
	require.Equal(t, int64(1), counter.count.Load())
	require.Equal(t, int64(1), aggregateCalls.Load())
	cached, ok := syncer.cache.Load(syncer.hashKey(testStateKey, testEndpointID))
	require.True(t, ok)
	require.Equal(t, cloneableInt(7), cached.(*aggregateCacheEntry).value)

	value, ok, err := syncer.Get(context.Background(), spec, testEndpointID)
	require.NoError(t, err)
	require.True(t, ok)
	require.Equal(t, cloneableInt(11), value)

	local = 5
	value, ok, err = syncer.Get(context.Background(), spec, testEndpointID)
	require.NoError(t, err)
	require.True(t, ok)
	require.Equal(t, cloneableInt(12), value)

	require.Equal(t, int64(1), counter.count.Load(), "Get must not read Redis")
	require.Equal(t, int64(3), aggregateCalls.Load())
}

func TestGetAggregatesLiveLocalWithoutPeers(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	hashKey := syncer.hashKey(testStateKey, testEndpointID)
	syncer.cache.Store(hashKey, &aggregateCacheEntry{value: 7, peers: 1})

	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))
	cached, ok := syncer.cache.Load(hashKey)
	require.True(t, ok)
	require.Zero(t, cached.(*aggregateCacheEntry).peers)
	total := getSum(t, syncer, testStateKey, testEndpointID, 5)
	require.Equal(t, 5, total)
}

func TestSetAndGetConcurrent(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	spec := fwkdl.CrossReplicaSpec{
		StateKey:  testStateKey,
		Read:      func(string) fwkdl.Cloneable { return cloneableInt(1) },
		Aggregate: sumCloneableInts,
	}

	const iterations = 50
	errs := make(chan error, 4*iterations)
	var wg sync.WaitGroup
	for range 2 {
		wg.Go(func() {
			for range iterations {
				errs <- syncer.Set(context.Background(), spec, testEndpointID)
				_, _, err := syncer.Get(context.Background(), spec, testEndpointID)
				errs <- err
			}
		})
	}
	wg.Wait()
	close(errs)

	for err := range errs {
		require.NoError(t, err)
	}
}

func TestSetSupportsUnregisteredConcreteValue(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, testStateKey, "epp-b", &customValue{Count: 7})

	require.NoError(t, syncer.set(
		context.Background(), testStateKey, testEndpointID, &customValue{Count: 4}, sumCustomValues, testStateTTL,
	))
	value := syncer.get(
		fwkdl.CrossReplicaSpec{StateKey: testStateKey, Aggregate: sumCustomValues}, testEndpointID, &customValue{Count: 4},
	)

	require.Equal(t, &customValue{Count: 11}, value)
}

func TestEncodeValueUsesConcreteValueStream(t *testing.T) {
	data, err := crossreplica.EncodeValue(&customValue{Count: 7})
	require.NoError(t, err)

	decoder := gob.NewDecoder(bytes.NewReader(data))
	var value customValue
	require.NoError(t, decoder.Decode(&value))
	require.Equal(t, customValue{Count: 7}, value)
}

func TestEncodeValueSupportsInFlightLoad(t *testing.T) {
	want := &attrconcurrency.InFlightLoad{Tokens: 7, Requests: 2}
	data, err := crossreplica.EncodeValue(want)
	require.NoError(t, err)

	actual, err := crossreplica.DecodeValue(data, &attrconcurrency.InFlightLoad{})
	require.NoError(t, err)
	require.Equal(t, want, actual)
}

func TestSetRefreshesPreparedAggregate(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, counter := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, testStateKey, "epp-b", 7)
	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))

	seedReplica(t, server, testStateKey, "epp-b", 9)
	total := getSum(t, syncer, testStateKey, testEndpointID, 4)
	require.Equal(t, 11, total)

	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))
	total = getSum(t, syncer, testStateKey, testEndpointID, 4)
	require.Equal(t, 13, total)
	require.Equal(t, int64(2), counter.count.Load())
}

func peerSnapshot(t testing.TB, syncer *RedisSyncer) (any, uint64, bool) {
	t.Helper()
	return syncer.PeerSnapshot(fwkdl.CrossReplicaSpec{StateKey: testStateKey, Aggregate: sumInts}, testEndpointID)
}

func TestSetSkipsDecodeWhenPeersUnchanged(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, testStateKey, "epp-b", 7)
	var aggregateCalls atomic.Int64
	aggregate := func(values []any) any {
		aggregateCalls.Add(1)
		return sumInts(values)
	}

	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, aggregate, testStateTTL))
	first, firstVersion, ok := peerSnapshot(t, syncer)
	require.True(t, ok)
	require.Equal(t, 7, first)
	require.Equal(t, int64(1), aggregateCalls.Load())

	// A change to this replica's own field does not change the peer version.
	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 5, aggregate, testStateTTL))
	_, version, _ := peerSnapshot(t, syncer)
	require.Equal(t, firstVersion, version)
	require.Equal(t, int64(1), aggregateCalls.Load())

	seedReplica(t, server, testStateKey, "epp-b", 9)
	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 5, aggregate, testStateTTL))
	peer, version, _ := peerSnapshot(t, syncer)
	require.Equal(t, 9, peer)
	require.NotEqual(t, firstVersion, version)
	require.Equal(t, int64(2), aggregateCalls.Load())
}

func TestPeerSnapshotVersionTracksPeerSet(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	hashKey := syncer.hashKey(testStateKey, testEndpointID)
	seedReplica(t, server, testStateKey, "epp-b", 7)
	seedReplica(t, server, testStateKey, "epp-c", 9)

	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))
	peer, both, _ := peerSnapshot(t, syncer)
	require.Equal(t, 16, peer)

	server.HDel(hashKey, "epp-c")
	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))
	peer, onlyB, _ := peerSnapshot(t, syncer)
	require.Equal(t, 7, peer)
	require.NotEqual(t, both, onlyB)

	seedReplica(t, server, testStateKey, "epp-c", 9)
	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))
	peer, rejoined, _ := peerSnapshot(t, syncer)
	require.Equal(t, 16, peer)
	require.Equal(t, both, rejoined)

	server.HDel(hashKey, "epp-b")
	server.HDel(hashKey, "epp-c")
	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))
	peer, none, ok := peerSnapshot(t, syncer)
	require.True(t, ok)
	require.Equal(t, 0, peer)
	require.NotEqual(t, both, none)
	require.NotEqual(t, onlyB, none)
	require.Equal(t, 5, getSum(t, syncer, testStateKey, testEndpointID, 5))
}

func TestPeerSnapshotBeforeSetAndAfterDelete(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, testStateKey, "epp-b", 7)

	_, _, ok := peerSnapshot(t, syncer)
	require.False(t, ok)

	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))
	_, _, ok = peerSnapshot(t, syncer)
	require.True(t, ok)

	require.NoError(t, syncer.Delete(context.Background(), testStateKey, testEndpointID))
	_, _, ok = peerSnapshot(t, syncer)
	require.False(t, ok)
}

func TestSetAggregatesPeersInReplicaIDOrder(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, testStateKey, "epp-z", "third")
	seedReplica(t, server, testStateKey, "epp-b", "first")
	seedReplica(t, server, testStateKey, "epp-m", "second")
	aggregate := func(values []any) any {
		parts := make([]string, 0, len(values))
		for _, value := range values {
			parts = append(parts, value.(string))
		}
		return strings.Join(parts, ",")
	}

	for range 20 {
		require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, "local", aggregate, testStateTTL))
		cached, ok := syncer.cache.Load(syncer.hashKey(testStateKey, testEndpointID))
		require.True(t, ok)
		require.Equal(t, "first,second,third", cached.(*aggregateCacheEntry).value)
	}
}

func TestConcurrentSet(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	const callers = 16
	errs := make(chan error, callers)

	var wg sync.WaitGroup
	for i := range callers {
		wg.Go(func() {
			errs <- syncer.set(context.Background(), testStateKey, fmt.Sprintf("endpoint-%d", i), i, sumInts, testStateTTL)
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
}

func TestGetReturnsLiveLocalBeforeSet(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, counter := newTestSyncer(t, server, testReplicaID)

	aggregateCalls := 0
	value := syncer.get(fwkdl.CrossReplicaSpec{StateKey: testStateKey, Aggregate: func(values []any) any {
		aggregateCalls++
		return sumInts(values)
	}}, testEndpointID, 4)

	require.Equal(t, 4, value)
	require.Zero(t, aggregateCalls)
	require.Zero(t, counter.count.Load())
}

func TestSetSkipsUndecodableFields(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, testStateKey, "fresh", 7)
	server.HSet(syncer.hashKey(testStateKey, testEndpointID), "corrupt", "not-gob")

	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))

	total := getSum(t, syncer, testStateKey, testEndpointID, 4)
	require.Equal(t, 11, total)
}

func TestDeleteInvalidatesAggregateAndReplicaField(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, testStateKey, "epp-b", 7)
	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))

	require.NoError(t, syncer.Delete(context.Background(), testStateKey, testEndpointID))

	_, ok := syncer.cache.Load(syncer.hashKey(testStateKey, testEndpointID))
	require.False(t, ok)
	exists, err := syncer.client.HExists(context.Background(), syncer.hashKey(testStateKey, testEndpointID), testReplicaID).Result()
	require.NoError(t, err)
	require.False(t, exists)
}

func TestDeleteInvalidatesAggregateWhenRedisFails(t *testing.T) {
	recorder := &commandRecorder{err: errors.New("redis unavailable")}
	client := goredis.NewClient(&goredis.Options{})
	client.AddHook(recorder)
	t.Cleanup(func() { require.NoError(t, client.Close()) })
	syncer := &RedisSyncer{replicaID: testReplicaID, client: client, stateTTL: testStateTTL}
	hashKey := syncer.hashKey(testStateKey, testEndpointID)
	syncer.cache.Store(hashKey, &aggregateCacheEntry{value: 7})

	err := syncer.Delete(context.Background(), testStateKey, testEndpointID)

	require.ErrorContains(t, err, "redis unavailable")
	_, ok := syncer.cache.Load(hashKey)
	require.False(t, ok)
}

func TestSetWritesAndReadsAggregateInOneTransaction(t *testing.T) {
	recorder := &commandRecorder{}
	client := goredis.NewClient(&goredis.Options{})
	client.AddHook(recorder)
	t.Cleanup(func() { require.NoError(t, client.Close()) })
	syncer := &RedisSyncer{replicaID: testReplicaID, client: client, stateTTL: testStateTTL}
	hashKey := syncer.hashKey(testStateKey, testEndpointID)

	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))

	require.Len(t, recorder.commands, 7)
	require.Equal(t, "multi", recorder.commands[0].Name())
	require.Equal(t, "hset", recorder.commands[1].Name())
	require.Equal(t, []any{"HPEXPIRE", hashKey, int64(60000), "FIELDS", 1, testReplicaID}, recorder.commands[2].Args())
	require.Equal(t, []any{"pexpire", hashKey, int64(60000), "nx"}, recorder.commands[3].Args())
	require.Equal(t, []any{"pexpire", hashKey, int64(60000), "gt"}, recorder.commands[4].Args())
	require.Equal(t, "hgetall", recorder.commands[5].Name())
	require.Equal(t, "exec", recorder.commands[6].Name())
}

func TestSetAppliesFieldTTL(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	hashKey := syncer.hashKey(testStateKey, testEndpointID)

	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))
	server.HSet(hashKey, "peer", "value")
	server.SetTTL(hashKey, 2*testStateTTL)
	server.FastForward(testStateTTL + time.Second)

	exists, err := syncer.client.HExists(context.Background(), hashKey, testReplicaID).Result()
	require.NoError(t, err)
	require.False(t, exists)
	exists, err = syncer.client.HExists(context.Background(), hashKey, "peer").Result()
	require.NoError(t, err)
	require.True(t, exists)
}

func ttlSpec(stateTTL time.Duration) fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey:  testStateKey,
		Read:      func(string) fwkdl.Cloneable { return cloneableInt(4) },
		Aggregate: sumCloneableInts,
		StateTTL:  stateTTL,
	}
}

func TestSetUsesLargerOfSpecAndSyncerTTL(t *testing.T) {
	for _, tc := range []struct {
		name     string
		stateTTL time.Duration
		want     time.Duration
	}{
		{name: "zero keeps syncer TTL", want: testStateTTL},
		{name: "shorter keeps syncer TTL", stateTTL: time.Second, want: testStateTTL},
		{name: "longer extends", stateTTL: 2 * testStateTTL, want: 2 * testStateTTL},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := miniredis.RunT(t)
			syncer, _ := newTestSyncer(t, server, testReplicaID)
			hashKey := syncer.hashKey(testStateKey, testEndpointID)

			for range 3 {
				require.NoError(t, syncer.Set(context.Background(), ttlSpec(tc.stateTTL), testEndpointID))
				server.FastForward(time.Second)
			}
			require.NoError(t, syncer.Set(context.Background(), ttlSpec(tc.stateTTL), testEndpointID))
			require.Equal(t, tc.want, server.HTTL(hashKey, testReplicaID))
			require.Equal(t, tc.want, server.TTL(hashKey))

			batchKey := syncer.hashKey(testStateKey, "ns/other")
			require.Empty(t, syncer.SetBatch(context.Background(), ttlSpec(tc.stateTTL), []string{"ns/other"}, time.Second))
			require.Equal(t, tc.want, server.HTTL(batchKey, testReplicaID))
			require.Equal(t, tc.want, server.TTL(batchKey))
		})
	}
}

func TestKeyExpiryIsOnlyExtended(t *testing.T) {
	server := miniredis.RunT(t)
	long, _ := newTestSyncer(t, server, "epp-long")
	short, _ := newTestSyncer(t, server, "epp-short")
	hashKey := long.hashKey(testStateKey, testEndpointID)

	require.NoError(t, long.Set(context.Background(), ttlSpec(2*testStateTTL), testEndpointID))
	require.NoError(t, short.Set(context.Background(), ttlSpec(0), testEndpointID))
	require.Equal(t, 2*testStateTTL, server.TTL(hashKey), "a shorter TTL must not shorten the key")
	require.Equal(t, 2*testStateTTL, server.HTTL(hashKey, "epp-long"))
	require.Equal(t, testStateTTL, server.HTTL(hashKey, "epp-short"))

	// Simulate a replica without per-spec TTLs, which resets the key expiry
	// with a plain PEXPIRE; the next upgraded Set extends it again.
	server.SetTTL(hashKey, 2*time.Second)
	require.NoError(t, short.Set(context.Background(), ttlSpec(0), testEndpointID))
	require.Equal(t, testStateTTL, server.TTL(hashKey))

	// SetBatch follows the same rules on a key that already has an expiry.
	require.Empty(t, long.SetBatch(context.Background(), ttlSpec(2*testStateTTL), []string{testEndpointID}, time.Second))
	require.Empty(t, short.SetBatch(context.Background(), ttlSpec(0), []string{testEndpointID}, time.Second))
	require.Equal(t, 2*testStateTTL, server.TTL(hashKey), "a shorter TTL must not shorten the key")
	require.Equal(t, testStateTTL, server.HTTL(hashKey, "epp-short"))
	server.SetTTL(hashKey, 2*time.Second)
	require.Empty(t, short.SetBatch(context.Background(), ttlSpec(0), []string{testEndpointID}, time.Second))
	require.Equal(t, testStateTTL, server.TTL(hashKey))
}

func TestGetOrSetReturnsFirstValueAcrossStores(t *testing.T) {
	server := miniredis.RunT(t)
	syncerA, _ := newTestSyncer(t, server, "epp-a")
	syncerB, _ := newTestSyncer(t, server, "epp-b")
	ctx := context.Background()

	actual, existed, err := syncerA.GetOrSet(ctx, "request", "request-id", "a")
	require.NoError(t, err)
	require.False(t, existed)
	require.Equal(t, "a", actual)

	actual, existed, err = syncerB.GetOrSet(ctx, "request", "request-id", "b")
	require.NoError(t, err)
	require.True(t, existed)
	require.Equal(t, "a", actual)
}

func TestGetOrSetSupportsUnregisteredConcreteValue(t *testing.T) {
	server := miniredis.RunT(t)
	syncerA, _ := newTestSyncer(t, server, "epp-a")
	syncerB, _ := newTestSyncer(t, server, "epp-b")
	ctx := context.Background()

	actual, existed, err := syncerA.GetOrSet(ctx, "request", "request-id", &customValue{Count: 1})
	require.NoError(t, err)
	require.False(t, existed)
	require.Equal(t, &customValue{Count: 1}, actual)

	actual, existed, err = syncerB.GetOrSet(ctx, "request", "request-id", &customValue{Count: 2})
	require.NoError(t, err)
	require.True(t, existed)
	require.Equal(t, &customValue{Count: 1}, actual)
}

func TestGetOrSetIsLinearizable(t *testing.T) {
	server := miniredis.RunT(t)
	const callers = 16
	type result struct {
		actual  any
		existed bool
		err     error
	}
	results := make(chan result, callers)

	var wg sync.WaitGroup
	for i := range callers {
		syncer, _ := newTestSyncer(t, server, fmt.Sprintf("epp-%d", i))
		wg.Go(func() {
			actual, existed, err := syncer.GetOrSet(
				context.Background(), "request", "request-id", syncer.replicaID,
			)
			results <- result{actual: actual, existed: existed, err: err}
		})
	}
	wg.Wait()
	close(results)

	winners := 0
	var winner any
	allResults := make([]result, 0, callers)
	for result := range results {
		require.NoError(t, result.err)
		allResults = append(allResults, result)
		if !result.existed {
			winners++
			winner = result.actual
		}
	}
	require.Equal(t, 1, winners)
	for _, result := range allResults {
		require.Equal(t, winner, result.actual)
	}
}

func TestGetOrSetDoesNotCollideWithEndpointHashes(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	ctx := context.Background()

	peer, err := crossreplica.EncodeValue(7)
	require.NoError(t, err)
	server.HSet(syncer.hashKey("request", "request-id"), "epp-b", string(peer))
	require.NoError(t, syncer.set(ctx, "request", "request-id", 4, sumInts, testStateTTL))
	actual, existed, err := syncer.GetOrSet(ctx, "request", "request-id", "decision")
	require.NoError(t, err)
	require.False(t, existed)
	require.Equal(t, "decision", actual)

	total := getSum(t, syncer, "request", "request-id", 4)
	require.Equal(t, 11, total)
}

func TestGetOrSetExpires(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	syncer.coordinationTTL = time.Second
	ctx := context.Background()

	_, existed, err := syncer.GetOrSet(ctx, "request", "request-id", "first")
	require.NoError(t, err)
	require.False(t, existed)

	server.FastForward(2 * syncer.coordinationTTL)
	actual, existed, err := syncer.GetOrSet(ctx, "request", "request-id", "second")
	require.NoError(t, err)
	require.False(t, existed)
	require.Equal(t, "second", actual)
}

func TestGetOrSetPropagatesRedisErrors(t *testing.T) {
	recorder := &commandRecorder{err: errors.New("redis unavailable")}
	client := goredis.NewClient(&goredis.Options{})
	client.AddHook(recorder)
	t.Cleanup(func() { require.NoError(t, client.Close()) })
	syncer := &RedisSyncer{client: client, coordinationTTL: testCoordinationTTL}

	actual, existed, err := syncer.GetOrSet(context.Background(), "request", "request-id", "candidate")

	require.ErrorContains(t, err, "redis unavailable")
	require.False(t, existed)
	require.Nil(t, actual)
}

func TestSetRecoversAfterRedisBecomesAvailable(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	address := listener.Addr().String()
	require.NoError(t, listener.Close())

	client := goredis.NewClient(&goredis.Options{
		Addr:         address,
		DialTimeout:  100 * time.Millisecond,
		ReadTimeout:  100 * time.Millisecond,
		WriteTimeout: 100 * time.Millisecond,
		MaxRetries:   0,
	})
	client.AddHook(&miniredisHExpireCompatibilityHook{})
	t.Cleanup(func() { require.NoError(t, client.Close()) })
	syncer := &RedisSyncer{replicaID: testReplicaID, client: client, stateTTL: testStateTTL}

	require.Error(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))

	server := miniredis.NewMiniRedis()
	require.NoError(t, server.StartAddr(address))
	t.Cleanup(server.Close)
	seedReplica(t, server, testStateKey, "epp-b", 7)

	require.EventuallyWithT(t, func(collect *assert.CollectT) {
		assert.NoError(collect, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))
	}, time.Second, 10*time.Millisecond)
	total := getSum(t, syncer, testStateKey, testEndpointID, 4)
	require.Equal(t, 11, total)
}

func TestGetOrSetRejectsNilCandidate(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)

	actual, existed, err := syncer.GetOrSet(context.Background(), "request", "request-id", nil)

	require.ErrorContains(t, err, "candidate must not be nil")
	require.False(t, existed)
	require.Nil(t, actual)
}

func TestGetOrSetUsesOneAtomicRedisCommand(t *testing.T) {
	recorder := &commandRecorder{err: goredis.Nil}
	client := goredis.NewClient(&goredis.Options{})
	client.AddHook(recorder)
	t.Cleanup(func() { require.NoError(t, client.Close()) })
	syncer := &RedisSyncer{client: client, coordinationTTL: testCoordinationTTL}

	actual, existed, err := syncer.GetOrSet(context.Background(), "request", "request-id", "candidate")

	require.NoError(t, err)
	require.False(t, existed)
	require.Equal(t, "candidate", actual)
	require.Len(t, recorder.commands, 1)
	args := recorder.commands[0].Args()
	require.Len(t, args, 7)
	require.Equal(t, "set", args[0])
	require.Equal(t, syncer.coordKey("request", "request-id"), args[1])
	_, ok := args[2].([]byte)
	require.True(t, ok)
	require.Equal(t, []any{"ex", int64(180), "NX", "get"}, args[3:])
}

func TestFactoryConfiguration(t *testing.T) {
	server := miniredis.RunT(t)
	testCases := []struct {
		name                string
		params              string
		wantErr             string
		wantStateTTL        time.Duration
		wantCoordinationTTL time.Duration
	}{
		{
			name:                "defaults",
			params:              fmt.Sprintf("{\"address\": %q}", server.Addr()),
			wantStateTTL:        crossreplica.DefaultStateTTL,
			wantCoordinationTTL: defaultCoordinationTTL,
		},
		{
			name:                "explicit TTLs",
			params:              fmt.Sprintf("{\"address\": %q, \"stateTTL\": \"500ms\", \"coordinationTTL\": \"30s\"}", server.Addr()),
			wantStateTTL:        500 * time.Millisecond,
			wantCoordinationTTL: 30 * time.Second,
		},
		{
			name:    "invalid state TTL",
			params:  fmt.Sprintf("{\"address\": %q, \"stateTTL\": \"soon\"}", server.Addr()),
			wantErr: "invalid stateTTL",
		},
		{
			name:    "invalid coordination TTL",
			params:  fmt.Sprintf("{\"address\": %q, \"coordinationTTL\": \"soon\"}", server.Addr()),
			wantErr: "invalid coordinationTTL",
		},
		{
			name:    "zero state TTL",
			params:  fmt.Sprintf("{\"address\": %q, \"stateTTL\": \"0s\"}", server.Addr()),
			wantErr: "stateTTL must be at least 1ms",
		},
		{
			name:    "sub-millisecond coordination TTL",
			params:  fmt.Sprintf("{\"address\": %q, \"coordinationTTL\": \"500us\"}", server.Addr()),
			wantErr: "coordinationTTL must be at least 1ms",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			plugin, err := RedisSyncerFactory("redis", json.NewDecoder(strings.NewReader(tc.params)), nil)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			syncer := plugin.(*RedisSyncer)
			t.Cleanup(func() { require.NoError(t, syncer.client.Close()) })
			require.Equal(t, tc.wantStateTTL, syncer.stateTTL)
			require.Equal(t, tc.wantCoordinationTTL, syncer.coordinationTTL)
			require.Equal(t, RedisSyncerType, syncer.TypedName().Type)
			require.Equal(t, "redis", syncer.TypedName().Name)
		})
	}
}

func TestFactoryDoesNotRequireRedisAvailability(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	address := listener.Addr().String()
	require.NoError(t, listener.Close())

	plugin, err := RedisSyncerFactory("redis", json.NewDecoder(strings.NewReader(
		fmt.Sprintf(`{"address": %q}`, address),
	)), nil)

	require.NoError(t, err)
	syncer := plugin.(*RedisSyncer)
	t.Cleanup(func() { require.NoError(t, syncer.client.Close()) })
}

func TestFactoryHonorsDeleteDeadline(t *testing.T) {
	server := miniredis.RunT(t)
	plugin, err := RedisSyncerFactory("redis", json.NewDecoder(strings.NewReader(
		fmt.Sprintf(`{"address": %q}`, server.Addr()),
	)), nil)
	require.NoError(t, err)
	syncer := plugin.(*RedisSyncer)
	t.Cleanup(func() { require.NoError(t, syncer.client.Close()) })
	require.NoError(t, syncer.client.Ping(t.Context()).Err())

	var received atomic.Bool
	server.Server().SetPreHook(func(_ *miniredisserver.Peer, command string, _ ...string) bool {
		if command == "HDEL" {
			received.Store(true)
			return true
		}
		return false
	})
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	started := time.Now()
	err = syncer.Delete(ctx, testStateKey, testEndpointID)
	require.Error(t, err)
	require.True(t, received.Load(), "Redis must receive the command before its deadline")
	require.Less(t, time.Since(started), time.Second, "Redis reads must respect the caller's deadline")
}

func TestFactoryClosesClientWithHandleContext(t *testing.T) {
	server := miniredis.RunT(t)
	ctx, cancel := context.WithCancel(context.Background())
	handle := fwkplugin.NewEppHandle(ctx, nil)
	plugin, err := RedisSyncerFactory("redis", json.NewDecoder(strings.NewReader(
		fmt.Sprintf(`{"address": %q}`, server.Addr()),
	)), handle)
	require.NoError(t, err)
	syncer := plugin.(*RedisSyncer)

	cancel()

	require.Eventually(t, func() bool {
		return errors.Is(syncer.client.Ping(context.Background()).Err(), goredis.ErrClosed)
	}, time.Second, 10*time.Millisecond)
}

func TestFactoryGeneratesDistinctReplicaIDs(t *testing.T) {
	server := miniredis.RunT(t)
	newSyncer := func() *RedisSyncer {
		plugin, err := RedisSyncerFactory("redis", json.NewDecoder(strings.NewReader(
			fmt.Sprintf(`{"address": %q}`, server.Addr()),
		)), nil)
		require.NoError(t, err)
		syncer := plugin.(*RedisSyncer)
		t.Cleanup(func() { require.NoError(t, syncer.client.Close()) })
		return syncer
	}

	syncerA := newSyncer()
	syncerB := newSyncer()

	require.NotEqual(t, syncerA.replicaID, syncerB.replicaID)
}

func TestPeerAggregateHeldWhileRedisIsUnreachable(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	syncer.stateTTL = 20 * time.Millisecond
	seedReplica(t, server, testStateKey, "epp-b", 7)
	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, syncer.stateTTL))
	_, version, _ := peerSnapshot(t, syncer)

	server.Close()
	time.Sleep(3 * syncer.stateTTL)
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	require.Error(t, syncer.set(ctx, testStateKey, testEndpointID, 4, sumInts, syncer.stateTTL))

	require.Equal(t, 11, getSum(t, syncer, testStateKey, testEndpointID, 4))
	peer, heldVersion, ok := peerSnapshot(t, syncer)
	require.True(t, ok)
	require.Equal(t, 7, peer)
	require.Equal(t, version, heldVersion)
}

func TestSetAfterOutageDropsDepartedPeers(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, testStateKey, "epp-b", 7)
	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))

	server.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	require.Error(t, syncer.set(ctx, testStateKey, testEndpointID, 4, sumInts, testStateTTL))
	require.Equal(t, 11, getSum(t, syncer, testStateKey, testEndpointID, 4))

	require.NoError(t, server.Restart())
	server.HDel(string(testStateKey)+":"+testEndpointID, "epp-b")
	require.NoError(t, syncer.set(context.Background(), testStateKey, testEndpointID, 4, sumInts, testStateTTL))

	require.Equal(t, 4, getSum(t, syncer, testStateKey, testEndpointID, 4))
	cached, ok := syncer.cache.Load(syncer.hashKey(testStateKey, testEndpointID))
	require.True(t, ok)
	require.Zero(t, cached.(*aggregateCacheEntry).peers)
}

// agePeerAggregate makes the cached peer aggregate look last refreshed age ago.
func agePeerAggregate(t *testing.T, syncer *RedisSyncer, key fwkdl.StateKey, age time.Duration) {
	t.Helper()
	hashKey := syncer.hashKey(key, testEndpointID)
	cached, ok := syncer.cache.Load(hashKey)
	require.True(t, ok)
	aged := *cached.(*aggregateCacheEntry)
	aged.refreshedAt = time.Now().Add(-age)
	syncer.cache.Store(hashKey, &aged)
}

func TestGetMarksPeerAggregateHeldPastTTL(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	seedReplica(t, server, testStateKey, "epp-b", cloneableInt(7))
	spec := fwkdl.CrossReplicaSpec{
		StateKey:  testStateKey,
		Read:      func(string) fwkdl.Cloneable { return cloneableInt(4) },
		Aggregate: sumCloneableInts,
		MarkHeld:  func(peer any) any { return peer.(cloneableInt) + 100 },
		StateTTL:  2 * testStateTTL,
	}
	get := func() any {
		value, _, err := syncer.Get(t.Context(), spec, testEndpointID)
		require.NoError(t, err)
		return value
	}
	require.NoError(t, syncer.Set(t.Context(), spec, testEndpointID))

	agePeerAggregate(t, syncer, testStateKey, testStateTTL+time.Second)
	require.Equal(t, cloneableInt(11), get(), "the spec's longer TTL has not passed")

	agePeerAggregate(t, syncer, testStateKey, 2*testStateTTL+time.Second)
	require.Equal(t, cloneableInt(111), get())
	peer, _, ok := syncer.PeerSnapshot(spec, testEndpointID)
	require.True(t, ok)
	require.Equal(t, cloneableInt(7), peer)

	require.NoError(t, syncer.Set(t.Context(), spec, testEndpointID))
	require.Equal(t, cloneableInt(11), get(), "a refresh that finds the peers unchanged makes them current")
}
