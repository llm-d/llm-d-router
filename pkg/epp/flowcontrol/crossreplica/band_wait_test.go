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
	"testing"
	"time"

	"github.com/stretchr/testify/assert"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// TestWaitWindow: a band's published wait covers the requests dispatched in the last waitWindow.
func TestWaitWindow(t *testing.T) {
	t0 := time.Unix(1_800_000_000, 0)
	totals := map[int]waitTotals{}
	w := &waitWindows{totals: func() map[int]waitTotals { return totals }}
	at := func(d time.Duration, sum float64, count uint64) *bandWait {
		totals[60] = waitTotals{sum: sum, count: count}
		w.refresh(t0.Add(d), []int{60})
		return w.read("60").(*bandWait)
	}
	last := float64(t0.Add(10 * time.Second).Unix())
	assert.Equal(t, &bandWait{}, at(0, 0, 0), "nothing dispatched")
	assert.Equal(t, &bandWait{Sum: 20, Count: 2, LastDispatch: last}, at(10*time.Second, 20, 2))
	assert.Equal(t, &bandWait{Sum: 20, Count: 2, LastDispatch: last}, at(25*time.Second, 20, 2), "no dispatch since")
	assert.Equal(t, &bandWait{Sum: 0, Count: 0, LastDispatch: last}, at(41*time.Second, 20, 2), "out of the window")
	assert.Equal(t, &bandWait{Sum: 5, Count: 1, LastDispatch: last + 32}, at(42*time.Second, 25, 3))
	assert.Equal(t, &bandWait{}, w.read("40"), "unknown band")
}

// aggregatingSyncer returns, as Get, the aggregate of a peer's value and this replica's.
type aggregatingSyncer struct {
	*fakeDemandSyncer
	peer map[fwkdl.StateKey]fwkdl.Cloneable
}

func (s *aggregatingSyncer) Get(_ context.Context, spec fwkdl.CrossReplicaSpec, id string) (any, bool, error) {
	return spec.Aggregate([]any{s.peer[spec.StateKey], spec.Read(id)}), true, nil
}

// TestReplicasExporter: the gauges hold the sum over replicas, and a removed band's gauges go away.
func TestReplicasExporter(t *testing.T) {
	registry := twoBands()
	totals := map[int]waitTotals{100: {sum: 12, count: 1}}
	demand := newPriorityBandDemandSource(registry, "ns/pool")
	wait := newPriorityBandWaitSource(registry, "ns/pool", func() map[int]waitTotals { return totals }, time.Now)
	syncer := &aggregatingSyncer{fakeDemandSyncer: newFakeDemandSyncer(), peer: map[fwkdl.StateKey]fwkdl.Cloneable{
		demand.spec.StateKey: &bandDemand{Requests: 2},
		wait.spec.StateKey:   &bandWait{Sum: 4, Count: 1, LastDispatch: 7},
	}}
	type band struct{ held, wait, last float64 }
	got := map[string]band{}
	exporter := &replicasExporter{syncer: syncer, registry: registry, demand: demand.spec, wait: wait.spec, scope: "ns/pool",
		record: func(priority, _ string, held, recentWait, lastDispatch float64) {
			got[priority] = band{held, recentWait, lastDispatch}
		},
		remove: func(priority, _ string) { delete(got, priority) }}
	p := newPublisher(syncer, []*crossReplicaSource{demand, wait}, time.Hour, time.Second, nil)
	p.exporter = exporter

	p.publishAll(context.Background())          // the first cycle is the window's baseline
	totals[100] = waitTotals{sum: 24, count: 2} // one dispatch that waited 12s
	p.publishAll(context.Background())
	assert.Equal(t, band{held: 5, wait: 8, last: got["100"].last}, got["100"], "3+2 held; (12+4)/(1+1) waited")
	assert.Greater(t, got["100"].last, 7.0, "this replica dispatched last")
	assert.Equal(t, band{held: 2, wait: 4, last: 7}, got["0"], "the peer's alone")

	registry.removeBand(0)
	p.publishAll(context.Background())
	assert.NotContains(t, got, "0")
}
