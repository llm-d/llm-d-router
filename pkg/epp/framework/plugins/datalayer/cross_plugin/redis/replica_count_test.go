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
	"k8s.io/utils/clock"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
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
	syncer.observeReplicasAt("a", map[string]string{"epp-b": ""}, t0)
	syncer.observeReplicasAt("b", map[string]string{testReplicaID: ""}, t0)
	count, _ := syncer.ActiveReplicas()
	require.Equal(t, 2, count, "this replica counts itself and the largest hash wins")

	syncer.observeReplicasAt("b", map[string]string{testReplicaID: ""}, t0.Add(2*testStateTTL))
	count, _ = syncer.ActiveReplicas()
	require.Equal(t, 1, count, "an observation older than stateTTL stops counting")
}

func TestObserveReplicasExpiresSupportingMax(t *testing.T) {
	server := miniredis.RunT(t)
	syncer, _ := newTestSyncer(t, server, testReplicaID)

	t0 := time.Unix(1000, 0)
	syncer.observeReplicasAt("a", map[string]string{testReplicaID: "", "epp-b": ""}, t0)
	syncer.observeReplicasAt("b", map[string]string{testReplicaID: ""}, t0.Add(testStateTTL/2))
	count, ok := syncer.ActiveReplicas()
	require.True(t, ok)
	require.Equal(t, 2, count, "hash a is still within stateTTL")

	syncer.observeReplicasAt("b", map[string]string{testReplicaID: ""}, t0.Add(testStateTTL+time.Second))
	count, ok = syncer.ActiveReplicas()
	require.True(t, ok)
	require.Equal(t, 1, count, "hash a expired so the cached maximum must drop to 1")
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

// queuedBand is a flow registry stand-in with one priority band that holds this many requests.
type queuedBand uint64

func (queuedBand) AllOrderedPriorityLevels() []int { return []int{80} }

func (b queuedBand) CapacitySnapshot(int) (contracts.CapacitySnapshot, error) {
	return contracts.CapacitySnapshot{Band: contracts.CapacityDimension{Len: uint64(b)}}, nil
}

func TestActiveReplicasExcludesReadersOfBandDemand(t *testing.T) {
	server := miniredis.RunT(t)
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	syncers := map[string]*RedisSyncer{}
	var demands []flowcontrol.DeploymentDemand
	for _, replica := range []string{"decode-a", "decode-b", "prefill-a", "prefill-b", "prefill-c"} {
		syncer, _ := newTestSyncer(t, server, replica)
		syncers[replica] = syncer
		deployment := replica[:len(replica)-2]
		publisher := crossreplica.NewPublisher(syncer, queuedBand(3), "ns/"+deployment, deployment,
			10*time.Millisecond, time.Second, clock.RealClock{})
		if deployment == "prefill" {
			demands = append(demands, publisher.DeploymentDemand("ns/decode"))
		}
		go publisher.Run(ctx)
	}

	for _, demand := range demands {
		require.Eventually(t, func() bool {
			waiting, ok := demand.WaitingRequests()
			return ok && waiting == 6
		}, 5*time.Second, 10*time.Millisecond, "both decode replicas reach the prefill deployment")
	}
	for replica, want := range map[string]int{"decode-a": 2, "decode-b": 2, "prefill-a": 3, "prefill-b": 3, "prefill-c": 3} {
		require.Eventually(t, func() bool {
			count, ok := syncers[replica].ActiveReplicas()
			return ok && count == want
		}, 5*time.Second, 10*time.Millisecond, "%s counts its own deployment only", replica)
	}
	fields, err := server.HKeys(syncers["decode-a"].hashKey(crossreplica.PriorityBandDemandStateKeyPrefix+"ns/decode", "80"))
	require.NoError(t, err)
	require.ElementsMatch(t, []string{"decode-a", "decode-b"}, fields)
}
