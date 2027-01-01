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

package crossreplica

import (
	"context"
	"errors"
	"maps"
	"math"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/clock"
	clocktesting "k8s.io/utils/clock/testing"
	crmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// peerAggregateSyncer answers Get as the syncers do: the live local value combined with a cached peer aggregate.
type peerAggregateSyncer struct {
	*fakeDemandSyncer
	mu   sync.Mutex
	peer map[string]*bandDemand
	// noValue lists the IDs Get reports as holding no value.
	noValue map[string]bool
	getErr  error
}

func (s *peerAggregateSyncer) Get(_ context.Context, spec fwkdl.CrossReplicaSpec, id string) (any, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.getErr != nil {
		return nil, false, s.getErr
	}
	if s.noValue[id] {
		return nil, false, nil
	}
	local := spec.Read(id)
	peer, ok := s.peer[id]
	if !ok {
		return local, true, nil
	}
	return spec.Aggregate([]any{local, peer}), true, nil
}

func newPeerTestPublisher(t *testing.T) (*Publisher, *peerAggregateSyncer, *clocktesting.FakeClock) {
	t.Helper()
	syncer := &peerAggregateSyncer{fakeDemandSyncer: newFakeDemandSyncer(), peer: map[string]*bandDemand{}}
	clk := clocktesting.NewFakeClock(time.Unix(0, 0))
	return NewPublisher(syncer, twoBands(), "ns/pool", "pool", 20*time.Millisecond, time.Second, clk), syncer, clk
}

func TestPeerDemand_ReportsPeersOnly(t *testing.T) {
	t.Parallel()
	p, syncer, _ := newPeerTestPublisher(t)
	syncer.peer["100"] = &bandDemand{Requests: 5, Bytes: 500}
	view := p.PeerDemand()

	_, ok := view.QueuedRequests(100)
	assert.False(t, ok, "no view before the first refresh")

	require.NoError(t, p.view.refresh(context.Background()))
	queued, ok := view.QueuedRequests(100)
	assert.True(t, ok)
	assert.Equal(t, uint64(5), queued, "the local 3 queued requests are not peer demand")
	queued, ok = view.QueuedRequests(0)
	assert.True(t, ok)
	assert.Zero(t, queued)
}

func TestPeerDemand_DispatchingRequestsSumsPeerBands(t *testing.T) {
	t.Parallel()
	p, syncer, clk := newPeerTestPublisher(t)
	syncer.peer["100"] = &bandDemand{Requests: 5, Dispatching: 2}
	syncer.peer["0"] = &bandDemand{Dispatching: 4}
	p.Dispatching().Add("local", 100)
	view := p.PeerDemand()

	_, ok := view.DispatchingRequests()
	assert.False(t, ok, "no view before the first refresh")

	require.NoError(t, p.view.refresh(context.Background()))
	dispatching, ok := view.DispatchingRequests()
	assert.True(t, ok)
	assert.Equal(t, uint64(6), dispatching, "the local dispatch is not peer demand")

	clk.Step(peerDemandMaxAgeIntervals*20*time.Millisecond + time.Millisecond)
	_, ok = view.DispatchingRequests()
	assert.False(t, ok, "older than the max age")
}

func TestPeerDemand_DispatchingRequestsSaturatesAcrossBands(t *testing.T) {
	t.Parallel()
	p, syncer, _ := newPeerTestPublisher(t)
	syncer.peer["100"] = &bandDemand{Dispatching: math.MaxUint64}
	syncer.peer["0"] = &bandDemand{Dispatching: 4}

	require.NoError(t, p.view.refresh(context.Background()))
	dispatching, ok := p.PeerDemand().DispatchingRequests()
	assert.True(t, ok)
	assert.Equal(t, uint64(math.MaxUint64), dispatching)
}

func TestPeerDemand_AgesOutWithoutRefresh(t *testing.T) {
	t.Parallel()
	p, syncer, clk := newPeerTestPublisher(t)
	syncer.peer["100"] = &bandDemand{Requests: 5}
	view := p.PeerDemand()
	require.NoError(t, p.view.refresh(context.Background()))

	clk.Step(peerDemandMaxAgeIntervals * 20 * time.Millisecond)
	_, ok := view.QueuedRequests(100)
	assert.True(t, ok, "current up to the max age")

	clk.Step(time.Millisecond)
	_, ok = view.QueuedRequests(100)
	assert.False(t, ok, "older than the max age")
}

func TestPeerDemand_ReadErrorKeepsThePreviousSnapshot(t *testing.T) {
	t.Parallel()
	p, syncer, clk := newPeerTestPublisher(t)
	syncer.peer["100"] = &bandDemand{Requests: 5}
	view := p.PeerDemand()
	require.NoError(t, p.view.refresh(context.Background()))

	syncer.mu.Lock()
	syncer.getErr = errors.New("unavailable")
	syncer.mu.Unlock()
	clk.Step(20 * time.Millisecond)
	assert.Error(t, p.view.refresh(context.Background()))
	queued, ok := view.QueuedRequests(100)
	assert.True(t, ok)
	assert.Equal(t, uint64(5), queued)

	clk.Step(peerDemandMaxAgeIntervals * 20 * time.Millisecond)
	_, ok = view.QueuedRequests(100)
	assert.False(t, ok)
}

func TestPeerDemand_RefreshedByEachPublishCycle(t *testing.T) {
	t.Parallel()
	p, syncer, _ := newPeerTestPublisher(t)
	syncer.peer["100"] = &bandDemand{Requests: 5}
	view := p.PeerDemand()

	p.publishAll(context.Background())
	queued, ok := view.QueuedRequests(100)
	assert.True(t, ok)
	assert.Equal(t, uint64(5), queued)
}

func TestPeerDemand_NotRefreshedByAFailedPublish(t *testing.T) {
	t.Parallel()
	p, syncer, _ := newPeerTestPublisher(t)
	syncer.peer["100"] = &bandDemand{Requests: 5}
	syncer.fakeDemandSyncer.mu.Lock()
	syncer.setErr = errors.New("unavailable")
	syncer.fakeDemandSyncer.mu.Unlock()

	p.publishAll(context.Background())
	_, ok := p.PeerDemand().QueuedRequests(100)
	assert.False(t, ok, "a syncer whose writes fail may answer reads from a cache that no longer follows the peers")
}

func TestPeerDemand_SaturatesQueuedPlusDispatching(t *testing.T) {
	t.Parallel()
	p, syncer, _ := newPeerTestPublisher(t)
	syncer.peer["100"] = &bandDemand{Requests: math.MaxUint64, Dispatching: 2}

	require.NoError(t, p.view.refresh(context.Background()))
	queued, ok := p.PeerDemand().QueuedRequests(100)
	assert.True(t, ok)
	assert.Equal(t, uint64(math.MaxUint64), queued)
}

func peerQueuedGauge(t *testing.T, priority, scope string) float64 {
	t.Helper()
	families, err := crmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != "llm_d_epp_flow_control_peer_queued_requests" {
			continue
		}
		for _, m := range family.GetMetric() {
			labels := map[string]string{}
			for _, label := range m.GetLabel() {
				labels[label.GetName()] = label.GetValue()
			}
			if labels["priority"] == priority && labels["inference_pool"] == scope {
				return m.GetGauge().GetValue()
			}
		}
	}
	require.FailNow(t, "no peer queued requests series", "priority %s, scope %s", priority, scope)
	return 0
}

func TestPeerDemand_GaugeReadsZeroForABandWithoutAValue(t *testing.T) {
	t.Parallel()
	metrics.Register()
	const scope = "ns/gauge-reset"
	syncer := &peerAggregateSyncer{fakeDemandSyncer: newFakeDemandSyncer(), peer: map[string]*bandDemand{}}
	p := NewPublisher(syncer, twoBands(), scope, "pool", 20*time.Millisecond, time.Second, clocktesting.NewFakeClock(time.Unix(0, 0)))
	syncer.peer["100"] = &bandDemand{Requests: 5}
	require.NoError(t, p.view.refresh(context.Background()))
	require.InDelta(t, 5, peerQueuedGauge(t, "100", scope), 0)

	syncer.noValue = map[string]bool{"100": true}
	require.NoError(t, p.view.refresh(context.Background()))
	assert.Zero(t, peerQueuedGauge(t, "100", scope))
}

// blockedGetSyncer holds every Get until its context ends.
type blockedGetSyncer struct {
	*fakeDemandSyncer
}

func (s *blockedGetSyncer) Get(ctx context.Context, _ fwkdl.CrossReplicaSpec, _ string) (any, bool, error) {
	<-ctx.Done()
	return nil, false, ctx.Err()
}

func TestPublisher_BoundsTheReadAfterPublish(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		syncer := &blockedGetSyncer{fakeDemandSyncer: newFakeDemandSyncer()}
		p := NewPublisher(syncer, twoBands(), "ns/pool", "pool", 20*time.Millisecond, time.Second, clock.RealClock{})
		began := time.Now()

		p.publishAll(t.Context())

		assert.Equal(t, 2*time.Second, time.Since(began), "each read, the peer demand and the replicas gauges, gives up at the publish timeout")
		assert.Equal(t, []string{key0, key100, bands}, syncer.setKeys(), "the publish itself is unaffected")
	})
}

// sharedDemandSyncer sums the values that every replica published under a key, as the syncers do across replicas.
type sharedDemandSyncer struct {
	*fakeDemandSyncer
	replica string
	store   map[string]map[string]*bandDemand
}

func (s *sharedDemandSyncer) Set(_ context.Context, spec fwkdl.CrossReplicaSpec, id string) error {
	value, ok := spec.Read(id).(*bandDemand)
	if !ok {
		return nil
	}
	key := string(spec.StateKey) + ":" + id
	if s.store[key] == nil {
		s.store[key] = map[string]*bandDemand{}
	}
	s.store[key][s.replica] = value
	return nil
}

func (s *sharedDemandSyncer) Get(_ context.Context, spec fwkdl.CrossReplicaSpec, id string) (any, bool, error) {
	var values []any
	if value := spec.Read(id); value != nil {
		values = append(values, value)
	}
	for replica, v := range s.store[string(spec.StateKey)+":"+id] {
		if replica != s.replica {
			values = append(values, v)
		}
	}
	return spec.Aggregate(values), true, nil
}

func TestDeploymentDemand_ReadsTheOtherDeploymentOnly(t *testing.T) {
	t.Parallel()
	store := map[string]map[string]*bandDemand{}
	clk := clocktesting.NewFakeClock(time.Unix(0, 0))
	publisher := func(replica, scope string, registry bandOccupancy) *Publisher {
		p := NewPublisher(&sharedDemandSyncer{newFakeDemandSyncer(), replica, store}, registry, scope, scope,
			20*time.Millisecond, time.Second, clk)
		p.sources = p.sources[:1] // the band snapshot has another type
		return p
	}
	// Each replica holds the three queued requests of band 100 that twoBands sets.
	prefillA, prefillB := publisher("prefill-a", "ns/prefill", twoBands()), publisher("prefill-b", "ns/prefill", twoBands())
	decodeA, decodeB := publisher("decode-a", "ns/decode", twoBands()), publisher("decode-b", "ns/decode", twoBands())
	decodeB.Dispatching().Add("dispatched", 0)
	demand := prefillA.DeploymentDemand("ns/decode")

	_, ok := demand.WaitingRequests()
	assert.False(t, ok, "no view before the first refresh")

	for _, p := range []*Publisher{decodeA, decodeB, prefillB, prefillA} {
		p.publishAll(context.Background())
	}
	waiting, ok := demand.WaitingRequests()
	assert.True(t, ok)
	assert.Equal(t, uint64(7), waiting, "three queued requests on each decode replica and one dispatched")
	assert.ElementsMatch(t, []string{"decode-a", "decode-b"},
		slices.Collect(maps.Keys(store[PriorityBandDemandStateKeyPrefix+"ns/decode:100"])), "the reader publishes nothing")

	require.NoError(t, decodeA.view.refresh(context.Background()))
	queued, ok := decodeA.PeerDemand().QueuedRequests(100)
	assert.True(t, ok)
	assert.Equal(t, uint64(3), queued, "a deployment that reads the demand adds nothing to it")

	clk.Step(peerDemandMaxAgeIntervals*20*time.Millisecond + time.Millisecond)
	_, ok = demand.WaitingRequests()
	assert.False(t, ok, "older than the max age")
}
