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

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// TestWaitWindow: a band's published wait covers the requests dispatched in the last
// types.RecentWaitWindow.
func TestWaitWindow(t *testing.T) {
	t0 := time.Unix(1_800_000_000, 0)
	totals := map[int]waitTotals{}
	w := &waitWindows{totals: func() map[int]waitTotals { return totals }}
	at := func(d time.Duration, sum float64, count uint64) bandState {
		// Each dispatch happened 3s before the cycle that reads it.
		if count > 0 {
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

// TestReplicasExporter: the gauges hold the sum over replicas, including a band only the peer has;
// a failed read keeps the gauges, and a removed band's gauges go away.
func TestReplicasExporter(t *testing.T) {
	registry := twoBands()
	totals := map[int]waitTotals{100: {sum: 12, count: 1}}
	demand := newPriorityBandDemandSource(registry, "ns/pool")
	snapshot := newPriorityBandSnapshotSource(registry, "ns/pool", func() map[int]waitTotals { return totals }, time.Now)
	syncer := &peerSyncer{fakeDemandSyncer: newFakeDemandSyncer(), peer: map[fwkdl.StateKey]fwkdl.Cloneable{
		snapshot.spec.StateKey: &bandSnapshot{Bands: []bandState{
			{Priority: 0, Requests: 2, WaitSum: 4, WaitCount: 1, LastDispatch: 7},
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
	assert.Equal(t, band{held: 2, wait: 4, last: 7}, got["0"], "the peer's alone")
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
