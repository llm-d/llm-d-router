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

package internal

import (
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
)

type standingSweepTestRegistry struct {
	contracts.FlowRegistry
	short time.Duration
}

func (r standingSweepTestRegistry) StandingSweepPeriod(time.Duration) time.Duration { return r.short }
func (r standingSweepTestRegistry) NeedsStandingSweep(priority int, _ time.Duration) bool {
	return priority == 1
}

func TestStandingSweepCadence(t *testing.T) {
	const ms = time.Millisecond
	for _, tc := range []struct {
		name   string
		period time.Duration
		visits [][3]int // elapsed milliseconds, cumulative standing visits, cumulative ordinary visits
	}{
		{"aligned", 100 * ms, [][3]int{{100, 1, 0}, {900, 2, 0}, {1000, 3, 1}, {1100, 4, 1}}},
		{"unaligned", 300 * ms, [][3]int{{300, 1, 0}, {900, 2, 0}, {1000, 3, 1}, {1200, 4, 1}}},
		{"delayed", 300 * ms, [][3]int{{1350, 1, 1}, {1499, 1, 1}, {1500, 2, 1}, {1800, 3, 1}, {2000, 4, 2}, {2100, 5, 2}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				h := newTestHarness(t, time.Second)
				h.processor.registry = standingSweepTestRegistry{h.MockRegistryDataPlane, tc.period}
				h.addQueue(flowcontrol.FlowKey{ID: "short", Priority: 1})
				h.addQueue(flowcontrol.FlowKey{ID: "ordinary", Priority: 0})
				visits := make(map[int]int)
				h.PriorityBandAccessorFunc = func(priority int) (flowcontrol.PriorityBandAccessor, error) {
					visits[priority]++
					return h.priorityBandAccessor(priority)
				}
				h.processor.wg.Add(1)
				go h.processor.runCleanupSweep(h.ctx)
				defer func() { h.cancel(); h.processor.wg.Wait() }()
				synctest.Wait()
				previous := 0
				for _, row := range tc.visits {
					h.clock.Step(time.Duration(row[0]-previous) * ms)
					synctest.Wait()
					require.Equalf(t, row[1], visits[1], "short band at %dms", row[0])
					require.Equalf(t, row[2], visits[0], "ordinary band at %dms", row[0])
					previous = row[0]
				}
			})
		})
	}
}

func TestStandingSweepExpiry(t *testing.T) {
	for _, tc := range []struct {
		name        string
		empty       bool
		standing    bool
		age         time.Duration
		wantExpired bool
	}{
		{"ordinary_request_ttl_not_advanced", false, true, 150 * time.Millisecond, false},
		{"queue_without_standing_tracker", false, false, 2 * time.Second, false},
		{"empty_pool_deadline_not_advanced", true, true, 2 * time.Second, false},
		{"exhausted_standing_window", false, true, 2 * time.Second, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newTestHarness(t, time.Second)
			q := h.addQueue(testFlow)
			if tc.standing {
				q.Standing = registry.NewStandingQueue(time.Second, 100*time.Millisecond, h.clock)
			}
			item := h.newTestItem("item", testFlow, 10*time.Millisecond)
			h.processor.enqueue(item)
			if tc.empty {
				h.processor.regime.Store(&regimeSample{empty: true})
			}
			if tc.standing && tc.age >= time.Second {
				// Another request of the flow waited out the long budget when this one arrived.
				q.Standing.LongBudgetExpired(item.EnqueueTime().Add(-time.Second), item.EnqueueTime())
			}
			h.clock.Step(tc.age)
			h.processor.sweepQueues(true, nil)
			if (item.FinalState() != nil) != tc.wantExpired {
				t.Fatalf("extra sweep outcome for %s = %v", tc.name, item.FinalState())
			}
		})
	}
}
