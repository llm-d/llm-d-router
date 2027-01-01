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
	"cmp"
	"slices"
	"sync"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

const (
	PriorityBandSnapshotStateKeyPrefix = "flowcontrol-priorityband-snapshot:"
	// snapshotID is the one ID every replica publishes its snapshot under, so the syncer holds the
	// peers' snapshots even for bands this replica does not have.
	snapshotID = "all"
)

// waitTotals are the queue time and count of the requests that left the queue since this process
// started (dispatched, expired or cancelled), the cancelled part of them, and when the last one was
// dispatched.
type waitTotals struct {
	sum            float64
	count          uint64
	cancelledSum   float64
	cancelledCount uint64
	last           time.Time
}

// waitSample is a band's totals at one publish cycle.
type waitSample struct {
	at time.Time
	waitTotals
}

// bandState is one priority band of a snapshot: the requests held now, the queue time and count of
// the requests that left the queue in the last types.RecentWaitWindow, the cancelled part of them,
// and when one was last dispatched (Unix seconds, 0 when never). Fields are exported for gob; a
// replica without the cancelled fields decodes as no cancels.
type bandState struct {
	Priority       int
	Requests       uint64
	WaitSum        float64
	WaitCount      uint64
	CancelledSum   float64
	CancelledCount uint64
	LastDispatch   float64
}

// recentWait is the band's mean recent wait, 0 when nothing left the queue. It runs on the sum over
// the replicas, so cancels are kept or dropped for the fleet as a whole.
func (b bandState) recentWait() float64 {
	sum, count := types.RecentWaitTotals(b.WaitSum, float64(b.WaitCount), b.CancelledSum, float64(b.CancelledCount))
	if count == 0 {
		return 0
	}
	return sum / count
}

// bandSnapshot is every priority band of a replica, sorted by priority so it encodes the same way
// each cycle it does not change. Fields are exported for gob.
type bandSnapshot struct {
	Bands []bandState
}

func (s *bandSnapshot) Clone() fwkdl.Cloneable {
	return &bandSnapshot{Bands: slices.Clone(s.Bands)}
}

// waitWindows turns the per-band totals read each cycle into the window each replica publishes.
type waitWindows struct {
	mu     sync.Mutex
	totals func() map[int]waitTotals
	// history is kept for bands that went away too, so a band that comes back diffs against its
	// last totals instead of counting them as recent.
	history map[int][]waitSample
	values  map[int]bandState
}

// refresh reads the totals once per publish cycle and recomputes each band's window.
func (w *waitWindows) refresh(now time.Time, priorities []int) {
	totals := w.totals()
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.history == nil {
		w.history = map[int][]waitSample{}
	}
	values := make(map[int]bandState, len(priorities))
	for _, priority := range priorities {
		cur := waitSample{at: now, waitTotals: totals[priority]}
		samples := w.history[priority]
		if len(samples) == 0 {
			// A band seen for the first time: all that left its queue is recent.
			samples = []waitSample{{at: now}}
		}
		value := bandState{Priority: priority, LastDispatch: w.values[priority].LastDispatch}
		// Only a dispatch moves last: an expiry or a cancellation is not progress.
		if n := len(samples); cur.last.After(samples[n-1].last) {
			value.LastDispatch = float64(cur.last.UnixNano()) / 1e9
		}
		if n := len(samples); cur.count < samples[n-1].count {
			samples = nil // the totals were reset
		}
		samples = append(samples, cur)
		// Keep one sample at or before the window start as the baseline.
		for len(samples) > 2 && !samples[1].at.After(now.Add(-types.RecentWaitWindow)) {
			samples = samples[1:]
		}
		base := samples[0]
		value.WaitSum, value.WaitCount = cur.sum-base.sum, cur.count-base.count
		value.CancelledSum, value.CancelledCount = cur.cancelledSum-base.cancelledSum, cur.cancelledCount-base.cancelledCount
		w.history[priority], values[priority] = samples, value
	}
	w.values = values
}

// snapshot is this replica's bands with the requests each holds now and the windows of the last refresh.
func (w *waitWindows) snapshot(registry bandOccupancy) *bandSnapshot {
	w.mu.Lock()
	defer w.mu.Unlock()
	s := &bandSnapshot{Bands: make([]bandState, 0, len(w.values))}
	for _, value := range w.values {
		if c, err := registry.CapacitySnapshot(value.Priority); err == nil {
			value.Requests = c.Band.Len
		}
		s.Bands = append(s.Bands, value)
	}
	slices.SortFunc(s.Bands, func(a, b bandState) int { return cmp.Compare(a.Priority, b.Priority) })
	return s
}

// newPriorityBandSnapshotSource shares, under one ID, every priority band of this replica with the
// requests it holds and the wait of the requests that left its queues in the last types.RecentWaitWindow.
func newPriorityBandSnapshotSource(registry bandOccupancy, scope string, totals func() map[int]waitTotals,
	now func() time.Time) *crossReplicaSource {
	windows := &waitWindows{totals: totals}
	return &crossReplicaSource{
		spec: fwkdl.CrossReplicaSpec{
			StateKey:  fwkdl.StateKey(PriorityBandSnapshotStateKeyPrefix + scope),
			Read:      func(string) fwkdl.Cloneable { return windows.snapshot(registry) },
			Aggregate: aggregateBandSnapshot,
		},
		ids: func() []string {
			windows.refresh(now(), registry.AllOrderedPriorityLevels())
			return []string{snapshotID}
		},
	}
}

// aggregateBandSnapshot sums the bands of every replica by priority, keeping the latest dispatch.
func aggregateBandSnapshot(values []any) any {
	byPriority := map[int]bandState{}
	for _, v := range values {
		s, ok := v.(*bandSnapshot)
		if !ok {
			continue
		}
		for _, b := range s.Bands {
			total := byPriority[b.Priority]
			total.Priority = b.Priority
			total.Requests = saturatingAdd(total.Requests, b.Requests)
			total.WaitSum += b.WaitSum
			total.WaitCount = saturatingAdd(total.WaitCount, b.WaitCount)
			total.CancelledSum += b.CancelledSum
			total.CancelledCount = saturatingAdd(total.CancelledCount, b.CancelledCount)
			total.LastDispatch = max(total.LastDispatch, b.LastDispatch)
			byPriority[b.Priority] = total
		}
	}
	total := &bandSnapshot{Bands: make([]bandState, 0, len(byPriority))}
	for _, b := range byPriority {
		total.Bands = append(total.Bands, b)
	}
	slices.SortFunc(total.Bands, func(a, b bandState) int { return cmp.Compare(a.Priority, b.Priority) })
	return total
}
