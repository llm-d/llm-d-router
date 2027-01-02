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
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"k8s.io/utils/clock"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// TestWaitWindow: a band's published wait covers the requests dispatched in the last
// types.RecentWaitWindow.
func TestWaitWindow(t *testing.T) {
	t0 := time.Unix(1_800_000_000, 0)
	totals := map[int]waitTotals{}
	w := &waitWindows{totals: func() map[int]waitTotals { return totals }}
	at := func(d time.Duration, sum float64, count uint64) bandState {
		// Each dispatch happened 3s before the cycle that reads it.
		if count > totals[60].count {
			totals[60] = waitTotals{sum: sum, count: count, last: t0.Add(d - 3*time.Second)}
		}
		w.refresh(t0.Add(d), []int{60})
		return w.values[60]
	}
	last := float64(t0.Add(7 * time.Second).Unix())
	assert.Equal(t, bandState{Priority: 60}, at(0, 0, 0), "nothing dispatched")
	assert.Equal(t, bandState{Priority: 60, WaitSum: 20, WaitCount: 2, LastDispatch: last}, at(10*time.Second, 20, 2))
	assert.Equal(t, bandState{Priority: 60, WaitSum: 20, WaitCount: 2, LastDispatch: last}, at(25*time.Second, 20, 2), "no dispatch since")
	assert.Equal(t, bandState{Priority: 60, LastDispatch: last}, at(41*time.Second, 20, 2), "out of the window")
	assert.Equal(t, bandState{Priority: 60, WaitSum: 5, WaitCount: 1, LastDispatch: last + 32}, at(42*time.Second, 25, 3))
}

// TestWaitWindowNewBand: a band whose first request is dispatched before its first cycle counts it,
// but a band that went away and came back does not count its old dispatches again.
func TestWaitWindowNewBand(t *testing.T) {
	t0 := time.Unix(1_800_000_000, 0)
	totals := map[int]waitTotals{40: {sum: 4, count: 1, last: t0}}
	w := &waitWindows{totals: func() map[int]waitTotals { return totals }}
	w.refresh(t0.Add(time.Second), []int{40})
	assert.Equal(t, bandState{Priority: 40, WaitSum: 4, WaitCount: 1, LastDispatch: float64(t0.Unix())}, w.values[40])

	w.refresh(t0.Add(40*time.Second), nil) // the band went away
	w.refresh(t0.Add(80*time.Second), []int{40})
	assert.Equal(t, bandState{Priority: 40}, w.values[40], "its old dispatch is not recent")
}

// TestRecentWaitCountsExpired: under overload most requests expire after their TTL, or are
// cancelled by clients that give up first, while a few dispatch fast. Both count in the wait, so it
// goes over the hub's default 10s maxWaitSeconds, but only a dispatch is progress.
func TestRecentWaitCountsExpired(t *testing.T) {
	metrics.Reset()
	t.Cleanup(metrics.Reset)
	record := func(outcome types.QueueOutcome, wait time.Duration, n int) {
		for range n {
			metrics.RecordFlowControlRequestQueueDuration(context.Background(), "f", "60", outcome.String(), "pool", "m", "m", wait)
		}
	}
	t0 := time.Unix(1_800_000_000, 0)
	w := &waitWindows{totals: recentWaitTotals}
	w.refresh(t0, []int{60})

	record(types.QueueOutcomeEvictedTTL, 20*time.Second, 60)
	record(types.QueueOutcomeEvictedContextCancelled, 20*time.Second, 30)
	record(types.QueueOutcomeDispatched, 500*time.Millisecond, 10)
	w.refresh(t0.Add(time.Second), []int{60})
	band := w.values[60]
	assert.Equal(t, uint64(100), band.WaitCount)
	assert.InDelta(t, 18.05, band.recentWait(), 1e-9, "(90*20 + 10*0.5)/100")
	dispatched := band.LastDispatch
	assert.NotZero(t, dispatched)

	record(types.QueueOutcomeEvictedTTL, 20*time.Second, 5)
	record(types.QueueOutcomeEvictedContextCancelled, 20*time.Second, 5)
	w.refresh(t0.Add(2*time.Second), []int{60})
	assert.Equal(t, dispatched, w.values[60].LastDispatch, "an expiry or a cancellation is not progress")

	record(types.QueueOutcomeEvictedContextCancelled, 50*time.Millisecond, 300)
	w.refresh(t0.Add(2500*time.Millisecond), []int{60})
	band = w.values[60]
	sum, count := types.RecentWaitTotals(band.WaitSum, float64(band.WaitCount), band.CancelledSum, float64(band.CancelledCount))
	assert.InDelta(t, 1305.0, sum, 1e-9, "65 expiries of 20 s and 10 dispatches of 0.5 s")
	assert.InDelta(t, 75.0, count, 0, "all 335 cancels are dropped, so cancels of 50 ms do not pull the wait down (#5335)")
	assert.InDelta(t, 17.4, band.recentWait(), 1e-9)

	metrics.RecordFlowControlRequestQueueDuration(context.Background(), "f", "70", types.QueueOutcomeEvictedTTL.String(), "pool", "m", "m", time.Second)
	w.refresh(t0.Add(3*time.Second), []int{60, 70})
	assert.Zero(t, w.values[70].LastDispatch, "a band that never dispatched has no last dispatch")
}

// TestRecentWaitAcrossReplicas: cancels are kept or dropped on the sum over the replicas, not per
// replica, so the gauge is the rule applied to the fleet's totals.
func TestRecentWaitAcrossReplicas(t *testing.T) {
	replica := func(sum float64, count uint64, cancelledSum float64, cancelledCount uint64) *bandSnapshot {
		return &bandSnapshot{Bands: []bandState{{Priority: 60, WaitSum: sum, WaitCount: count,
			CancelledSum: cancelledSum, CancelledCount: cancelledCount}}}
	}
	fleet := func(replicas ...any) float64 {
		return aggregateBandSnapshot(replicas).(*bandSnapshot).Bands[0].recentWait()
	}
	// A: 10 expiries of 30 s and 20 cancels of 20 s. B: 40 dispatches of 1 s. The cancels are below
	// A's own mean but above the fleet's, so they count.
	assert.InDelta(t, 740.0/70, fleet(replica(700, 30, 400, 20), replica(40, 40, 0, 0)), 1e-9)
	// A: only 300 cancels of 50 ms. B: 90 expiries of 20 s. A alone keeps its cancels; the fleet drops them.
	assert.InDelta(t, 20.0, fleet(replica(15, 300, 15, 300), replica(1800, 90, 0, 0)), 1e-9)
	// A replica without the cancelled fields counts all its requests.
	assert.InDelta(t, 4.0, fleet(replica(8, 2, 0, 0)), 1e-9)
}

// peerSyncer behaves like RedisSyncer: Get aggregates the peer's value only for the IDs this
// replica has set, and returns this replica's value alone for any other.
type peerSyncer struct {
	*fakeDemandSyncer
	peer   map[fwkdl.StateKey]fwkdl.Cloneable
	getErr error
}

func (s *peerSyncer) Get(_ context.Context, spec fwkdl.CrossReplicaSpec, id string) (any, bool, error) {
	if s.getErr != nil {
		return nil, false, s.getErr
	}
	s.mu.Lock()
	_, set := s.sets[string(spec.StateKey)+":"+id]
	s.mu.Unlock()
	if !set {
		return spec.Read(id), true, nil
	}
	return spec.Aggregate([]any{s.peer[spec.StateKey], spec.Read(id)}), true, nil
}

// TestWaitWindowCancelsBeforeWindow: cancels from before the window start are not in the window.
func TestWaitWindowCancelsBeforeWindow(t *testing.T) {
	t0 := time.Unix(1_800_000_000, 0)
	totals := map[int]waitTotals{40: {sum: 15, count: 300, cancelledSum: 15, cancelledCount: 300}}
	w := &waitWindows{totals: func() map[int]waitTotals { return totals }}
	w.refresh(t0, []int{40})
	// In the window: 400 expiries of 20 s and 100 cancels of 50 ms.
	totals[40] = waitTotals{sum: 15 + 8000 + 5, count: 800, cancelledSum: 20, cancelledCount: 400}
	w.refresh(t0.Add(40*time.Second), []int{40})
	assert.InDelta(t, 20.0, w.values[40].recentWait(), 1e-9)
}

// TestReplicasExporter: the gauges hold the sum over replicas, including a band only the peer has;
// a failed read keeps the gauges, and a removed band's gauges go away.
func TestReplicasExporter(t *testing.T) {
	registry := twoBands()
	totals := map[int]waitTotals{100: {sum: 12, count: 1}}
	demand := newPriorityBandDemandSource(registry, "ns/pool", nil)
	snapshot := newPriorityBandSnapshotSource(registry, "ns/pool", func() map[int]waitTotals { return totals }, time.Now)
	syncer := &peerSyncer{fakeDemandSyncer: newFakeDemandSyncer(), peer: map[fwkdl.StateKey]fwkdl.Cloneable{
		snapshot.spec.StateKey: &bandSnapshot{Bands: []bandState{
			{Priority: 0, Requests: 2, WaitSum: 19, WaitCount: 301, CancelledSum: 15, CancelledCount: 300, LastDispatch: 7},
			{Priority: 50, Requests: 2, WaitSum: 4, WaitCount: 1, LastDispatch: 7},
			{Priority: 100, Requests: 2, WaitSum: 4, WaitCount: 1, LastDispatch: 7},
		}},
	}}
	type band struct{ held, wait, last float64 }
	got := map[string]band{}
	exporter := &replicasExporter{syncer: syncer, snapshot: snapshot.spec, poolName: "pool",
		record: func(priority, pool string, held, recentWait, lastDispatch float64) {
			assert.Equal(t, "pool", pool, "labeled with the pool name, not the scope")
			got[priority] = band{held, recentWait, lastDispatch}
		},
		remove: func(priority, _ string) { delete(got, priority) }}
	p := newPublisher(syncer, []*crossReplicaSource{demand, snapshot}, time.Hour, time.Second, clock.RealClock{})
	p.exporter = exporter

	p.publishAll(context.Background())                            // 100's dispatch before the first cycle counts
	totals[100] = waitTotals{sum: 24, count: 2, last: time.Now()} // one more dispatch that waited 12s
	p.publishAll(context.Background())
	assert.Equal(t, band{held: 5, wait: 28.0 / 3, last: got["100"].last}, got["100"], "3+2 held; (24+4)/(2+1) waited")
	assert.Greater(t, got["100"].last, 7.0, "this replica dispatched last")
	assert.Equal(t, band{held: 2, wait: 4, last: 7}, got["0"], "the peer's alone, without its 300 fast cancels")
	assert.Equal(t, band{held: 2, wait: 4, last: 7}, got["50"], "a band only the peer has")

	before := maps.Clone(got)
	syncer.getErr = errors.New("syncer down")
	p.publishAll(context.Background())
	assert.Equal(t, before, got, "a failed read keeps the gauges")

	syncer.getErr = nil
	syncer.peer[snapshot.spec.StateKey] = &bandSnapshot{}
	registry.removeBand(0)
	p.publishAll(context.Background())
	assert.Equal(t, []string{"100"}, slices.Collect(maps.Keys(got)))
}
