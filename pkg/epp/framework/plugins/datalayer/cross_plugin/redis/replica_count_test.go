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

	syncer.observeReplicas("a", map[string]string{"epp-b": ""})
	syncer.observeReplicas("b", map[string]string{testReplicaID: ""})
	count, _ := syncer.ActiveReplicas()
	require.Equal(t, 2, count, "this replica counts itself and the largest hash wins")

	syncer.replicas.mu.Lock()
	for key, observation := range syncer.replicas.seen {
		observation.at = observation.at.Add(-2 * testStateTTL)
		syncer.replicas.seen[key] = observation
	}
	syncer.replicas.computed = syncer.replicas.computed.Add(-2 * testStateTTL)
	syncer.replicas.mu.Unlock()
	syncer.observeReplicas("b", map[string]string{testReplicaID: ""})
	count, _ = syncer.ActiveReplicas()
	require.Equal(t, 1, count, "an observation older than stateTTL stops counting")
}
