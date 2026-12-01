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
	"strconv"
	"sync"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

const (
	priorityBandWaitStateKeyPrefix = "flowcontrol-priorityband-wait:"
	// waitWindow is how far back a band's wait looks. It matches the multi-cluster hub's
	// flowControlWaitWindow, which reads the exported mean in its place.
	waitWindow = 30 * time.Second
)

// waitTotals are the queue time and count of the requests dispatched since this process started,
// and when the last one was dispatched.
type waitTotals struct {
	sum   float64
	count uint64
	last  time.Time
}

// bandWait is the value each replica publishes for one priority band: the queue time and count
// of the requests it dispatched in the last waitWindow, and when it last dispatched one
// (Unix seconds, 0 when never). Fields are exported for gob.
type bandWait struct {
	Sum          float64
	Count        uint64
	LastDispatch float64
}

func (w *bandWait) Clone() fwkdl.Cloneable {
	c := *w
	return &c
}

// waitSample is a band's totals at one publish cycle.
type waitSample struct {
	at time.Time
	waitTotals
}

// waitWindows turns the per-band totals read each cycle into the window each replica publishes.
type waitWindows struct {
	mu      sync.Mutex
	totals  func() map[int]waitTotals
	history map[int][]waitSample
	values  map[int]*bandWait
}

// refresh reads the totals once per publish cycle and recomputes each band's window.
func (w *waitWindows) refresh(now time.Time, priorities []int) {
	totals := w.totals()
	w.mu.Lock()
	defer w.mu.Unlock()
	history, values := make(map[int][]waitSample, len(priorities)), make(map[int]*bandWait, len(priorities))
	for _, priority := range priorities {
		cur := waitSample{at: now, waitTotals: totals[priority]}
		samples, last := w.history[priority], w.values[priority]
		value := &bandWait{}
		if last != nil {
			value.LastDispatch = last.LastDispatch
		}
		if n := len(samples); n > 0 && cur.count > samples[n-1].count {
			value.LastDispatch = float64(cur.last.UnixNano()) / 1e9
		}
		if n := len(samples); n > 0 && cur.count < samples[n-1].count {
			samples = nil // the totals were reset
		}
		samples = append(samples, cur)
		// Keep one sample at or before the window start as the baseline.
		for len(samples) > 2 && !samples[1].at.After(now.Add(-waitWindow)) {
			samples = samples[1:]
		}
		value.Sum, value.Count = cur.sum-samples[0].sum, cur.count-samples[0].count
		history[priority], values[priority] = samples, value
	}
	w.history, w.values = history, values
}

func (w *waitWindows) read(id string) fwkdl.Cloneable {
	priority, err := strconv.Atoi(id)
	if err != nil {
		return &bandWait{}
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if value := w.values[priority]; value != nil {
		return value.Clone()
	}
	return &bandWait{}
}

// newPriorityBandWaitSource shares, per priority band, the wait of the requests this replica
// dispatched in the last waitWindow.
func newPriorityBandWaitSource(registry bandOccupancy, scope string, totals func() map[int]waitTotals,
	now func() time.Time) *crossReplicaSource {
	windows := &waitWindows{totals: totals}
	return &crossReplicaSource{
		spec: fwkdl.CrossReplicaSpec{
			StateKey:  fwkdl.StateKey(priorityBandWaitStateKeyPrefix + scope),
			Read:      windows.read,
			Aggregate: aggregateBandWait,
		},
		ids: func() []string {
			priorities := registry.AllOrderedPriorityLevels()
			windows.refresh(now(), priorities)
			ids := make([]string, len(priorities))
			for i, priority := range priorities {
				ids[i] = strconv.Itoa(priority)
			}
			return ids
		},
	}
}

func aggregateBandWait(values []any) any {
	total := &bandWait{}
	for _, v := range values {
		if w, ok := v.(*bandWait); ok {
			total.Sum += w.Sum
			total.Count += w.Count
			total.LastDispatch = max(total.LastDispatch, w.LastDispatch)
		}
	}
	return total
}
