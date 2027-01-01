/*
Copyright 2025 The Kubernetes Authors.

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

package metrics

import (
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestBoundedLabel(t *testing.T) {
	b := NewBoundedLabel(2)

	require.Equal(t, "a", b.Bound("a"), "first value admitted")
	require.Equal(t, "b", b.Bound("b"), "second value admitted")
	require.Equal(t, OverflowValue, b.Bound("c"), "value beyond cap collapses to overflow")
	require.Equal(t, "a", b.Bound("a"), "already-admitted value still returns itself after cap")
	require.Equal(t, OverflowValue, b.Bound("d"), "further unseen values keep collapsing")
	require.Equal(t, "", b.Bound(""), "empty value passes through without consuming a slot")
}

// Request headers can carry bytes that are not valid UTF-8, and Prometheus
// panics on such a label value. Oversized values must not be retained for the
// process lifetime either. Both fold to the overflow value without consuming a
// cap slot.
func TestBoundedLabelRejectsInvalidAndOversizedValues(t *testing.T) {
	b := NewBoundedLabel(2)

	invalid := "model\xff"
	oversized := strings.Repeat("m", MaxLabelValueLength+1)
	atLimit := strings.Repeat("m", MaxLabelValueLength)

	got, overflow := b.BoundWithOverflow(invalid)
	require.Equal(t, OverflowValue, got, "non-UTF-8 value folds to overflow")
	require.True(t, overflow)

	got, overflow = b.BoundWithOverflow(oversized)
	require.Equal(t, OverflowValue, got, "value longer than MaxLabelValueLength folds to overflow")
	require.True(t, overflow)

	require.Equal(t, atLimit, b.Bound(atLimit), "value at MaxLabelValueLength is admitted")
	require.Equal(t, "a", b.Bound("a"), "rejected values did not consume a cap slot")
	require.Equal(t, OverflowValue, b.Bound("c"), "cap is now full")

	b.Pin(invalid)
	require.Equal(t, OverflowValue, b.Bound(invalid), "pinning does not admit a non-UTF-8 value")
}

// Pinned names model operator-configured values (for example EPP's
// InferenceModelRewrite sources and targets): they must emit their real label
// even when the cap is exhausted by unconfigured values, and must not consume
// cap slots themselves.
func TestBoundedLabelPin(t *testing.T) {
	b := NewBoundedLabel(2)

	b.Pin("configured")
	b.Pin("configured") // idempotent
	require.Equal(t, "a", b.Bound("a"), "pin does not consume a cap slot")
	require.Equal(t, "b", b.Bound("b"), "cap still has room for a second unconfigured name")
	require.Equal(t, OverflowValue, b.Bound("c"), "cap full for unconfigured names")
	require.Equal(t, "configured", b.Bound("configured"), "pinned name survives a full cap")

	b.Pin("late")
	require.Equal(t, "late", b.Bound("late"), "name pinned after the cap fills still emits its real label")
}

func TestBoundedLabelConcurrentAdmissionsUnderCap(t *testing.T) {
	b := NewBoundedLabel(1000)
	got := make([]string, 500)
	var wg sync.WaitGroup
	for i := 0; i < 500; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			got[i] = b.Bound(fmt.Sprintf("m%d", i))
		}(i)
	}
	wg.Wait()
	for i, g := range got {
		require.Equal(t, fmt.Sprintf("m%d", i), g)
	}
}

// Overflow is reported only when the cap folds a value. A client sending the literal overflow
// value takes a slot like any other ID while the cap has room, and is folded once it is full.
func TestBoundedLabelBoundWithOverflow(t *testing.T) {
	type step struct {
		in       string
		want     string
		overflow bool
		pinned   bool
	}
	tests := []struct {
		name  string
		steps []step
	}{
		{name: "literal overflow value under the cap", steps: []step{
			{in: "", want: ""},
			{in: OverflowValue, want: OverflowValue},
			{in: "a", want: "a"},
			{in: "b", want: OverflowValue, overflow: true},
			{in: "a", want: "a"},
			{in: OverflowValue, want: OverflowValue},
			{in: "pinned", want: "pinned", pinned: true},
		}},
		{name: "literal overflow value after the cap fills", steps: []step{
			{in: "a", want: "a"},
			{in: "b", want: "b"},
			{in: OverflowValue, want: OverflowValue, overflow: true},
		}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			b := NewBoundedLabel(2)
			b.Pin("pinned")
			for _, s := range test.steps {
				got, overflow := b.BoundWithOverflow(s.in)
				require.Equal(t, s.want, got, "value %q", s.in)
				require.Equal(t, s.overflow, overflow, "overflow for %q", s.in)
				got, pinned := b.BoundWithPinned(s.in)
				require.Equal(t, s.want, got, "value %q", s.in)
				require.Equal(t, s.pinned, pinned, "pin for %q", s.in)
			}
		})
	}
}

func TestBoundedLabelStats(t *testing.T) {
	const invalid = "model\xff"
	oversized := strings.Repeat("m", MaxLabelValueLength+1)
	tests := []struct {
		name   string
		limit  int
		values []string
		want   LabelStats
	}{
		{name: "unused", limit: 2, want: LabelStats{Limit: 2}},
		{name: "folded_by_limit", limit: 1, values: []string{"a", "b", "c", "b"},
			want: LabelStats{Values: 1, Limit: 1, LimitOverflows: 3}},
		{name: "pinned_empty_and_admitted", limit: 1, values: []string{"a", "a", "", "pinned"},
			want: LabelStats{Values: 1, Limit: 1}},
		{name: "invalid_with_room", limit: 1, values: []string{invalid, oversized},
			want: LabelStats{Limit: 1, InvalidOverflows: 2}},
		{name: "invalid_when_full", limit: 1, values: []string{"a", invalid, oversized},
			want: LabelStats{Values: 1, Limit: 1, InvalidOverflows: 2}},
		{name: "limit_zero", limit: 0, values: []string{"a", "", "pinned", invalid},
			want: LabelStats{LimitOverflows: 1, InvalidOverflows: 1}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			b := NewBoundedLabel(test.limit)
			b.Pin("pinned")
			for _, v := range test.values {
				b.Bound(v)
			}
			require.Equal(t, test.want, b.Stats())
		})
	}
}

// Racing admissions near a full cap must report exactly one overflow per folded value, or the
// overflow counter drifts from the series it describes. Stats read during the race never show a
// limit overflow under a cap with room.
func TestBoundedLabelBoundWithOverflowConcurrent(t *testing.T) {
	const n = 500
	b := NewBoundedLabel(1)
	// Queue the lookups behind the write lock. Releasing it lets the queued readers all see room, so
	// the folds among them happen at the check under the write lock.
	b.mu.Lock()
	var wg, started sync.WaitGroup
	started.Add(n)
	var mu sync.Mutex
	folded, overflows := 0, 0
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			started.Done()
			got, overflow := b.BoundWithOverflow(fmt.Sprintf("m%d", i))
			mu.Lock()
			defer mu.Unlock()
			if got == OverflowValue {
				folded++
			}
			if overflow {
				overflows++
			}
		}(i)
	}
	started.Wait()
	b.mu.Unlock()
	for range n {
		if stats := b.Stats(); stats.LimitOverflows > 0 {
			require.Equal(t, stats.Limit, stats.Values)
		}
	}
	wg.Wait()
	require.Equal(t, n-1, folded)
	require.Equal(t, n-1, overflows)
	require.Equal(t, LabelStats{Values: 1, Limit: 1, LimitOverflows: n - 1}, b.Stats())
}

// The fallback fairness ID stays visible once client IDs fill the cap, unless the
// operator disabled per-ID labels with a cap of 0.
func TestFairnessIDLimitPinsDefaultFlow(t *testing.T) {
	t.Cleanup(func() { SetFairnessIDLabelLimit(DefaultFairnessIDLabelLimit) })

	SetFairnessIDLabelLimit(1)
	require.Equal(t, "team-a", BoundFairnessID("team-a"))
	got, overflow := BoundFairnessIDWithOverflow("team-b")
	require.Equal(t, OverflowValue, got)
	require.True(t, overflow)
	got, overflow = BoundFairnessIDWithOverflow(request.DefaultFairnessID)
	require.Equal(t, request.DefaultFairnessID, got)
	require.False(t, overflow)

	SetFairnessIDLabelLimit(0)
	require.Equal(t, OverflowValue, BoundFairnessID(request.DefaultFairnessID))
}

// An operator-configured fairness ID stays visible once client IDs fill the cap
// and takes no cap slot, whether it is pinned before or after the limit is set.
func TestPinFairnessID(t *testing.T) {
	resetFairnessPins(t)

	SetFairnessIDLabelLimit(1)
	PinFairnessID("configured")
	require.Equal(t, "first", BoundFairnessID("first"), "pin does not consume the cap slot")
	require.Equal(t, OverflowValue, BoundFairnessID("second"))
	got, overflow := BoundFairnessIDWithOverflow("configured")
	require.Equal(t, "configured", got)
	require.False(t, overflow)

	// Startup builds plugins, which pin, before it applies the flag's limit.
	SetFairnessIDLabelLimit(1)
	require.Equal(t, "first", BoundFairnessID("first"))
	require.Equal(t, OverflowValue, BoundFairnessID("second"))
	require.Equal(t, "configured", BoundFairnessID("configured"))

	// A limit of 0 turns per-ID labels off for pinned IDs too.
	SetFairnessIDLabelLimit(0)
	require.Equal(t, OverflowValue, BoundFairnessID("configured"))
	PinFairnessID("pinned-at-zero")
	require.Equal(t, OverflowValue, BoundFairnessID("pinned-at-zero"))

	// A pin made at 0 takes effect once the limit is raised.
	SetFairnessIDLabelLimit(1)
	require.Equal(t, "first", BoundFairnessID("first"))
	require.Equal(t, "pinned-at-zero", BoundFairnessID("pinned-at-zero"))
}

// A fairness ID that equals the overflow value is not pinned, so it still counts
// as overflow once the cap is full.
func TestPinFairnessIDSkipsOverflowValue(t *testing.T) {
	resetFairnessPins(t)

	SetFairnessIDLabelLimit(1)
	PinFairnessID(OverflowValue)
	require.Equal(t, "first", BoundFairnessID("first"))
	_, overflow := BoundFairnessIDWithOverflow(OverflowValue)
	require.True(t, overflow)
}

// PinFairnessID records only IDs the cap can emit as their own label value.
func TestPinFairnessIDIgnoresUnemittableIDs(t *testing.T) {
	resetFairnessPins(t)

	SetFairnessIDLabelLimit(1)
	long := strings.Repeat("a", MaxLabelValueLength+1)
	for _, id := range []string{"", OverflowValue, long, "bad-\xff"} {
		PinFairnessID(id)
	}
	require.Equal(t, 0, PinnedFairnessIDCount())
	require.Equal(t, OverflowValue, BoundFairnessID(long))
}

// FairnessIDAdmitted reports the IDs that keep their own label and takes no cap slot itself.
func TestFairnessIDAdmitted(t *testing.T) {
	resetFairnessPins(t)

	SetFairnessIDLabelLimit(1)
	PinFairnessID("configured")
	require.False(t, FairnessIDAdmitted("probe"), "an ID not seen yet is not admitted")
	require.Equal(t, "first", BoundFairnessID("first"), "checking an ID takes no cap slot")
	require.Equal(t, OverflowValue, BoundFairnessID("second"))

	require.True(t, FairnessIDAdmitted("first"), "an ID holding a cap slot is admitted")
	require.False(t, FairnessIDAdmitted("second"), "an ID the cap folded is not admitted")
	require.True(t, FairnessIDAdmitted("configured"), "a pinned ID is admitted without a cap slot")
}

// PinnedFairnessIDCount counts each pinned ID once.
func TestPinnedFairnessIDCountCountsDistinctIDs(t *testing.T) {
	resetFairnessPins(t)

	PinFairnessID("a")
	PinFairnessID("a")
	PinFairnessID("b")
	require.Equal(t, 2, PinnedFairnessIDCount())
}

// resetFairnessPins drops the pins a test made, which otherwise last for the
// rest of the test binary.
func resetFairnessPins(t *testing.T) {
	t.Helper()
	t.Cleanup(func() {
		fairnessPinsMu.Lock()
		fairnessPins = map[string]struct{}{}
		fairnessPinsMu.Unlock()
		SetFairnessIDLabelLimit(DefaultFairnessIDLabelLimit)
	})
}
