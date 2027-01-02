/*
Copyright 2027 The llm-d Authors.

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
	"bytes"
	"context"
	"encoding/gob"
	"errors"
	"math"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	clocktesting "k8s.io/utils/clock/testing"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

func flowSnapshot(entries ...ReplicaFlowEntry) *ReplicaFlowSnapshot {
	return &ReplicaFlowSnapshot{Entries: entries}
}

func TestAggregateReplicaFlowSnapshot(t *testing.T) {
	old := ReplicaFlowEntry{ReplicaID: 7, InFlight: 9, ReclaimEpoch: 1, EvictableByBand: map[int]int{-1: 4}}
	x := ReplicaFlowEntry{ReplicaID: 7, ReclaimEpoch: 2, EvictableByBand: map[int]int{-2: 1, -1: 1}}
	y := ReplicaFlowEntry{ReplicaID: 7, ReclaimEpoch: 2, EvictableByBand: map[int]int{-1: 1, -2: 3}}
	first, last := ReplicaFlowEntry{ReplicaID: 1}, ReplicaFlowEntry{ReplicaID: 8}
	a, b, c := flowSnapshot(old, last), flowSnapshot(first, x), flowSnapshot(y)
	merge := func(values ...any) *ReplicaFlowSnapshot {
		return aggregateReplicaFlowSnapshot(values).(*ReplicaFlowSnapshot)
	}
	assert.Equal(t, flowSnapshot(), merge())
	assert.Equal(t, a, merge(a, merge()))
	assert.Equal(t, a, merge(a, a))
	assert.Equal(t, merge(a, b), merge(b, a))
	assert.Equal(t, merge(b, c), merge(c, b))
	assert.Equal(t, merge(merge(a, b), c), merge(a, merge(b, c)))
	assert.Equal(t, flowSnapshot(first, y, last), merge(a, b, c))
}

func TestReplicaFlowSnapshotTieBreak(t *testing.T) {
	for _, tc := range []struct {
		name      string
		low, high ReplicaFlowEntry
	}{
		{"in_flight", ReplicaFlowEntry{}, ReplicaFlowEntry{InFlight: 1}},
		{"pending", ReplicaFlowEntry{}, ReplicaFlowEntry{PendingReclaim: 0.1}},
		{"demand", ReplicaFlowEntry{}, ReplicaFlowEntry{Demand: 1}},
		{"enforced", ReplicaFlowEntry{}, ReplicaFlowEntry{EnforcedShare: 0.5}},
		{"held", ReplicaFlowEntry{}, ReplicaFlowEntry{HeldShare: 0.5}},
		{"drain", ReplicaFlowEntry{}, ReplicaFlowEntry{LocalDrainRate: 1}},
		{"empty", ReplicaFlowEntry{}, ReplicaFlowEntry{EvictableByBand: map[int]int{}}},
		{"bands", ReplicaFlowEntry{EvictableByBand: map[int]int{}}, ReplicaFlowEntry{EvictableByBand: map[int]int{-1: 1}}},
		{"priority", ReplicaFlowEntry{EvictableByBand: map[int]int{-2: 1}}, ReplicaFlowEntry{EvictableByBand: map[int]int{-1: 1}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.low.ReplicaID, tc.high.ReplicaID = 1, 1
			a, b := flowSnapshot(tc.low), flowSnapshot(tc.high)
			assert.Equal(t, b, aggregateReplicaFlowSnapshot([]any{a, b}))
			assert.Equal(t, b, aggregateReplicaFlowSnapshot([]any{b, a}))
		})
	}
}

func TestReplicaFlowSnapshotFloatBits(t *testing.T) {
	for _, pair := range [][2]float64{
		{0, math.Copysign(0, -1)},
		{math.NaN(), math.Float64frombits(math.Float64bits(math.NaN()) + 1)},
	} {
		a := flowSnapshot(ReplicaFlowEntry{ReplicaID: 1, Demand: pair[0]})
		b := flowSnapshot(ReplicaFlowEntry{ReplicaID: 1, Demand: pair[1]})
		for _, values := range [][]any{{a, b}, {b, a}} {
			got := aggregateReplicaFlowSnapshot(values).(*ReplicaFlowSnapshot)
			assert.Equal(t, math.Float64bits(pair[1]), math.Float64bits(got.Entries[0].Demand))
		}
	}
}

func TestReplicaFlowSnapshotClone(t *testing.T) {
	s := flowSnapshot(ReplicaFlowEntry{ReplicaID: 1, EvictableByBand: map[int]int{-1: 2}},
		ReplicaFlowEntry{ReplicaID: 2, EvictableByBand: map[int]int{-2: 3}},
		ReplicaFlowEntry{ReplicaID: 3}, ReplicaFlowEntry{ReplicaID: 4, EvictableByBand: map[int]int{}})
	clone := s.Clone().(*ReplicaFlowSnapshot)
	require.Equal(t, s, clone)
	assert.Nil(t, clone.Entries[2].EvictableByBand)
	assert.NotNil(t, clone.Entries[3].EvictableByBand)
	assert.Empty(t, clone.Entries[3].EvictableByBand)
	clone.Entries[0].InFlight++
	clone.Entries[0].EvictableByBand[-1]++
	delete(clone.Entries[1].EvictableByBand, -2)
	assert.Zero(t, s.Entries[0].InFlight)
	assert.Equal(t, map[int]int{-1: 2}, s.Entries[0].EvictableByBand)
	assert.Equal(t, map[int]int{-2: 3}, s.Entries[1].EvictableByBand)
}

func TestReplicaFlowSnapshotGob(t *testing.T) {
	for _, want := range []*ReplicaFlowSnapshot{
		{},
		flowSnapshot(ReplicaFlowEntry{ReplicaID: 1}, ReplicaFlowEntry{ReplicaID: 2, EvictableByBand: map[int]int{}},
			ReplicaFlowEntry{ReplicaID: 3, InFlight: 7, EvictableByBand: map[int]int{-1: 2, -2: 1},
				PendingReclaim: 0.1, ReclaimEpoch: 2, Demand: 5, EnforcedShare: 0.5, HeldShare: 0.6, LocalDrainRate: 2.5}),
	} {
		var buf bytes.Buffer
		require.NoError(t, gob.NewEncoder(&buf).Encode(want))
		var got *ReplicaFlowSnapshot
		require.NoError(t, gob.NewDecoder(&buf).Decode(&got))
		assert.Equal(t, want, got)
	}
}

func TestReplicaFlowViewDefaults(t *testing.T) {
	peer := flowSnapshot(ReplicaFlowEntry{ReplicaID: 1})
	view := NewReplicaFlowView(nil, time.Minute)
	view.observe(peer)
	assert.Contains(t, view.Snapshot(), uint64(1))

	clk := clocktesting.NewFakeClock(time.Time{})
	view = NewReplicaFlowView(clk, -time.Second)
	view.observe(peer)
	assert.Contains(t, view.Snapshot(), uint64(1))
	clk.Step(time.Nanosecond)
	assert.Empty(t, view.Snapshot())
}

func TestReplicaFlowViewEpoch(t *testing.T) {
	clk := clocktesting.NewFakeClock(time.Unix(-100, 0))
	view := NewReplicaFlowView(clk, time.Minute)
	assert.Empty(t, view.Snapshot())
	first := clk.Now()
	peer := ReplicaFlowEntry{ReplicaID: 9, ReclaimEpoch: 1, EvictableByBand: map[int]int{-1: 2}}
	view.observe(flowSnapshot(peer))
	clk.Step(time.Second)
	peer.InFlight++
	view.observe(flowSnapshot(peer))
	got := view.Snapshot()[9]
	assert.True(t, first.Equal(got.EpochChangedAt))
	assert.True(t, clk.Now().Equal(got.ObservedAt))
	assert.Equal(t, peer, got.ReplicaFlowEntry)
	clk.Step(time.Second)
	peer.ReclaimEpoch++
	view.observe(flowSnapshot(peer))
	got = view.Snapshot()[9]
	assert.True(t, clk.Now().Equal(got.EpochChangedAt))
	assert.True(t, clk.Now().Equal(got.ObservedAt))
}

func TestReplicaFlowViewExpiry(t *testing.T) {
	first := time.Unix(1, 0)
	clk := clocktesting.NewFakeClock(first)
	view := NewReplicaFlowView(clk, time.Second)
	a := ReplicaFlowEntry{ReplicaID: 1, EvictableByBand: map[int]int{-1: 2}}
	b := ReplicaFlowEntry{ReplicaID: 2}
	view.observe(flowSnapshot(a, b))
	a.EvictableByBand[-1]++
	view.Snapshot()[1].EvictableByBand[-1]++
	assert.Equal(t, 2, view.Snapshot()[1].EvictableByBand[-1])
	clk.Step(time.Second)
	view.observe(flowSnapshot(b))
	got := view.Snapshot()
	assert.NotContains(t, got, uint64(1))
	require.Contains(t, got, uint64(2))
	assert.True(t, first.Equal(got[2].EpochChangedAt))
	clk.Step(time.Second)
	assert.Contains(t, view.Snapshot(), uint64(2))
	clk.Step(time.Nanosecond)
	assert.Empty(t, view.Snapshot())
	view.observe(flowSnapshot(b))
	assert.True(t, clk.Now().Equal(view.Snapshot()[2].EpochChangedAt))
}

func TestPublisherReplicaFlow(t *testing.T) {
	clk := clocktesting.NewFakeClock(time.Time{})
	view := NewReplicaFlowView(clk, time.Second)
	peer := ReplicaFlowEntry{ReplicaID: 42, InFlight: 3}
	syncer := &peerSyncer{fakeDemandSyncer: newFakeDemandSyncer(),
		peer: map[fwkdl.StateKey]fwkdl.Cloneable{"flowcontrol-replica-state:ns/pool": flowSnapshot(peer)}}
	read := func() ReplicaFlowEntry { return ReplicaFlowEntry{InFlight: 2} }
	p := NewPublisher(syncer, twoBands(), "ns/pool", "pool", time.Second, time.Second, clk, nil, WithReplicaFlow(view, read))
	p.publishAll(t.Context())
	key := "flowcontrol-replica-state:ns/pool:all"
	require.Contains(t, syncer.sets, key)
	local := syncer.sets[key].(*ReplicaFlowSnapshot)
	require.Len(t, local.Entries, 1)
	assert.NotZero(t, local.Entries[0].ReplicaID)
	assert.Equal(t, uint64(2), local.Entries[0].InFlight)
	require.Len(t, view.Snapshot(), 1)
	assert.Equal(t, peer, view.Snapshot()[42].ReplicaFlowEntry)
	clk.Step(time.Second + time.Nanosecond)
	syncer.getErr = errors.New("unavailable")
	p.publishAll(t.Context())
	assert.Equal(t, local, syncer.sets[key])
	assert.Empty(t, view.Snapshot())
}

func TestPublisherReplicaFlowTick(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		clk := clocktesting.NewFakeClock(time.Time{})
		view := NewReplicaFlowView(clk, time.Second)
		syncer := &peerSyncer{fakeDemandSyncer: newFakeDemandSyncer(),
			peer: map[fwkdl.StateKey]fwkdl.Cloneable{"flowcontrol-replica-state:ns/pool": flowSnapshot(ReplicaFlowEntry{ReplicaID: 7})}}
		p := NewPublisher(syncer, twoBands(), "ns/pool", "pool", time.Second, time.Second, clk,
			WithReplicaFlow(view, func() ReplicaFlowEntry { return ReplicaFlowEntry{} }))
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		go p.Run(ctx)
		synctest.Wait()
		assert.Empty(t, syncer.setKeys())
		clk.Step(time.Second)
		synctest.Wait()
		require.Contains(t, view.Snapshot(), uint64(7))
		syncer.mu.Lock()
		syncer.setErr = errors.New("write failed")
		syncer.mu.Unlock()
		clk.Step(time.Second + time.Nanosecond)
		synctest.Wait()
		assert.Empty(t, view.Snapshot(), "a failed write must not refresh cached peers")
	})
}
