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
	"context"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/stretchr/testify/require"
)

func TestActiveReplicas(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	peer, _ := newTestSyncer(t, server, "epp-b")
	ctx := context.Background()

	_, ok := syncer.ActiveReplicas()
	require.False(t, ok, "no count before the first publication")

	require.NoError(t, syncer.set(ctx, testStateKey, testEndpointID, 1, sumInts, testStateTTL))
	count, ok := syncer.ActiveReplicas()
	require.True(t, ok)
	require.Equal(t, 1, count)

	require.NoError(t, peer.set(ctx, testStateKey, testEndpointID, 1, sumInts, testStateTTL))
	require.Empty(t, syncer.SetBatch(ctx, batchIntSpec(), []string{testEndpointID}, time.Second))
	count, _ = syncer.ActiveReplicas()
	require.Equal(t, 2, count, "a peer counts once it publishes")

	server.FastForward(testStateTTL + time.Second)
	require.NoError(t, syncer.set(ctx, testStateKey, testEndpointID, 1, sumInts, testStateTTL))
	count, _ = syncer.ActiveReplicas()
	require.Equal(t, 1, count, "a peer whose field expired stops counting")

	require.NoError(t, peer.set(ctx, testStateKey, testEndpointID, 1, sumInts, testStateTTL))
	require.NoError(t, syncer.set(ctx, testStateKey, testEndpointID, 1, sumInts, testStateTTL))
	server.Close()
	failCtx, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel()
	require.Error(t, syncer.set(failCtx, testStateKey, testEndpointID, 1, sumInts, testStateTTL))
	count, ok = syncer.ActiveReplicas()
	require.True(t, ok)
	require.Equal(t, 2, count, "an unreachable store keeps the last count")
}

func TestObserveReplicasUsesLargestRecentCount(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)

	t0 := time.Unix(1000, 0)
	syncer.observeReplicasAt("a", map[string]string{"epp-b": ""}, testStateTTL, t0)
	syncer.observeReplicasAt("b", map[string]string{testReplicaID: ""}, testStateTTL, t0)
	count, _ := syncer.ActiveReplicas()
	require.Equal(t, 2, count, "this replica counts itself and the largest hash wins")

	syncer.observeReplicasAt("b", map[string]string{testReplicaID: ""}, testStateTTL, t0.Add(2*testStateTTL))
	count, _ = syncer.ActiveReplicas()
	require.Equal(t, 1, count, "an observation older than stateTTL stops counting")
}

func TestObserveReplicasExpiresSupportingMax(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)

	t0 := time.Unix(1000, 0)
	syncer.observeReplicasAt("a", map[string]string{testReplicaID: "", "epp-b": ""}, testStateTTL, t0)
	syncer.observeReplicasAt("b", map[string]string{testReplicaID: ""}, testStateTTL, t0.Add(testStateTTL/2))
	count, ok := syncer.ActiveReplicas()
	require.True(t, ok)
	require.Equal(t, 2, count, "hash a is still within stateTTL")

	syncer.observeReplicasAt("b", map[string]string{testReplicaID: ""}, testStateTTL, t0.Add(testStateTTL+time.Second))
	count, ok = syncer.ActiveReplicas()
	require.True(t, ok)
	require.Equal(t, 1, count, "hash a expired so the cached maximum must drop to 1")
}

func TestObserveReplicasPrefersStateTTLHash(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	alone := map[string]string{testReplicaID: ""}
	withPeer := map[string]string{testReplicaID: "", "epp-b": ""}

	t0 := time.Unix(1000, 0)
	syncer.observeReplicasAt("extended", withPeer, 5*testStateTTL, t0)
	count, ok := syncer.ActiveReplicas()
	require.True(t, ok)
	require.Equal(t, 2, count, "an extended hash counts when no other hash was read")

	syncer.observeReplicasAt("default", alone, testStateTTL, t0)
	syncer.observeReplicasAt("other-extended", alone, 5*testStateTTL, t0)
	count, _ = syncer.ActiveReplicas()
	require.Equal(t, 1, count, "a stateTTL hash wins over a larger extended one")

	syncer.observeReplicasAt("extended", withPeer, 5*testStateTTL, t0.Add(testStateTTL))
	syncer.observeReplicasAt("other-extended", alone, 5*testStateTTL, t0.Add(testStateTTL))
	count, _ = syncer.ActiveReplicas()
	require.Equal(t, 1, count, "the stateTTL hash is still within stateTTL")

	syncer.observeReplicasAt("other-extended", alone, 5*testStateTTL, t0.Add(testStateTTL+time.Second))
	count, _ = syncer.ActiveReplicas()
	require.Equal(t, 2, count, "extended hashes count again once the stateTTL hash is stale")
}

func TestActiveReplicasDropsCrashedPeerWithExtendedTTL(t *testing.T) {
	server := miniredis.RunT(t)
	crashed, _ := newTestSyncer(t, server, "epp-crashed")
	survivor, _ := newTestSyncer(t, server, "epp-survivor")
	replacement, _ := newTestSyncer(t, server, "epp-replacement")
	load, prefix := ttlSpec(0), ttlSpec(5*testStateTTL)
	load.StateKey, prefix.StateKey = "load", "prefix"
	endpoints := []string{testEndpointID}
	// The survivor publishes with Set and the replacement with SetBatch.
	publishSurvivor := func() {
		require.NoError(t, survivor.Set(t.Context(), load, testEndpointID))
		require.NoError(t, survivor.Set(t.Context(), prefix, testEndpointID))
	}
	publishReplacement := func() {
		require.Empty(t, replacement.SetBatch(t.Context(), load, endpoints, time.Second))
		require.Empty(t, replacement.SetBatch(t.Context(), prefix, endpoints, time.Second))
	}

	require.NoError(t, crashed.Set(t.Context(), load, testEndpointID))
	require.NoError(t, crashed.Set(t.Context(), prefix, testEndpointID))
	publishSurvivor()
	count, _ := survivor.ActiveReplicas()
	require.Equal(t, 2, count)

	server.FastForward(testStateTTL + time.Second)
	publishReplacement()
	publishSurvivor()
	publishReplacement()
	require.NotEmpty(t, server.HGet(survivor.hashKey(prefix.StateKey, testEndpointID), "epp-crashed"),
		"the crashed replica's prefix value is kept")
	count, _ = survivor.ActiveReplicas()
	require.Equal(t, 2, count, "the survivor counts itself and the replacement")
	count, _ = replacement.ActiveReplicas()
	require.Equal(t, 2, count, "the replacement counts itself and the survivor")
}

func TestActiveReplicasExcludesDrainingPeer(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)
	peer, _ := newTestSyncer(t, server, "epp-b")
	ctx := context.Background()

	require.NoError(t, peer.set(ctx, testStateKey, testEndpointID, 5, sumInts, testStateTTL))
	require.NoError(t, syncer.set(ctx, testStateKey, testEndpointID, 1, sumInts, testStateTTL))
	count, _ := syncer.ActiveReplicas()
	require.Equal(t, 2, count)

	peer.StartDrain()
	require.NoError(t, peer.set(ctx, testStateKey, testEndpointID, 5, sumInts, testStateTTL))
	require.NoError(t, syncer.set(ctx, testStateKey, testEndpointID, 1, sumInts, testStateTTL))
	total := syncer.get(ctx, testStateKey, testEndpointID, 1, sumInts)
	require.Equal(t, 6, total, "a draining peer's in-flight load still counts")
	count, _ = syncer.ActiveReplicas()
	require.Equal(t, 1, count, "a draining peer no longer divides the budget")

	drainingCount, _ := peer.ActiveReplicas()
	require.Equal(t, 2, drainingCount, "the draining replica's own view is unchanged")

	// Verify SetBatch also publishes the draining marker and excludes the draining peer.
	batchPeer, _ := newTestSyncer(t, server, "epp-c")
	batchPeer.StartDrain()
	require.Empty(t, batchPeer.SetBatch(ctx, batchIntSpec(), []string{testEndpointID}, time.Second))
	require.Empty(t, syncer.SetBatch(ctx, batchIntSpec(), []string{testEndpointID}, time.Second))
	count, _ = syncer.ActiveReplicas()
	require.Equal(t, 1, count, "a peer draining via SetBatch is also excluded")

	// Verify delete removes both the replica's value field and its draining marker.
	hashKey := peer.hashKey(testStateKey, testEndpointID)
	require.NotEmpty(t, server.HGet(hashKey, drainingPrefix+"epp-b"))
	require.NoError(t, peer.delete(ctx, testStateKey, testEndpointID))
	require.Empty(t, server.HGet(hashKey, "epp-b"))
	require.Empty(t, server.HGet(hashKey, drainingPrefix+"epp-b"), "delete must remove the draining marker")
}
