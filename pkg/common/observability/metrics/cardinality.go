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
	"sync"
	"sync/atomic"
	"unicode/utf8"

	"github.com/llm-d/llm-d-router/pkg/common/request"
)

// OverflowValue is the label value emitted by BoundedLabel.Bound once the cap
// fills. Callers that need to distinguish an "unknown" (empty) request-derived
// label value from the cap-overflow value should keep their own sentinel and
// gate empty inputs at the wrapper layer.
const OverflowValue = "other"

// MaxLabelValueLength is the longest request-derived label value BoundedLabel
// admits. Longer values fold to OverflowValue. Prometheus keeps every admitted
// value for the process lifetime and re-serializes it on every scrape, so a
// client that sends one multi-megabyte model name would pin that string in
// memory and on every scrape.
const MaxLabelValueLength = 256

// BoundedLabel caps the distinct values a Prometheus label may take. Values beyond
// the cap collapse to OverflowValue. Values passed to Pin are always admitted and
// do not count against the cap; a pinned value continues to emit its real label
// even after the cap has filled.
//
// The primitive is safe for concurrent use. It is agnostic of the label domain:
// caller packages construct their own limiters, choose their cap, and wrap Bound
// with any domain-specific empty-input handling.
type BoundedLabel struct {
	mu     sync.RWMutex
	seen   map[string]struct{}
	pinned map[string]struct{}
	limit  int

	limitOverflows   atomic.Uint64
	invalidOverflows atomic.Uint64
}

// LabelStats describes how full a BoundedLabel is and how many lookups it has folded to
// OverflowValue.
type LabelStats struct {
	// Values is the number of cap slots in use. A pin takes no slot.
	Values int
	Limit  int
	// LimitOverflows counts lookups folded because the cap was full.
	LimitOverflows uint64
	// InvalidOverflows counts lookups of values that are not valid UTF-8 or are longer than
	// MaxLabelValueLength.
	InvalidOverflows uint64
}

// NewBoundedLabel returns a BoundedLabel that admits up to limit distinct
// unpinned values before folding further values into OverflowValue.
func NewBoundedLabel(limit int) *BoundedLabel {
	return &BoundedLabel{
		seen:   make(map[string]struct{}),
		pinned: make(map[string]struct{}),
		limit:  limit,
	}
}

// Bound returns v if it is empty, pinned, already admitted, or there is room
// to admit it; otherwise OverflowValue. A value that is not valid UTF-8 or is
// longer than MaxLabelValueLength always returns OverflowValue: Prometheus
// panics on a label value that is not valid UTF-8, and request headers can
// carry arbitrary bytes. A value, once admitted, always returns
// itself, so paired calls (e.g. running-request increment and decrement) stay
// balanced. The one exception is a value that folded to OverflowValue and is
// later pinned: pairs in flight across that instant can leave a small bounded
// residue on the overflow series.
func (b *BoundedLabel) Bound(v string) string {
	bounded, _ := b.BoundWithOverflow(v)
	return bounded
}

// BoundWithOverflow is Bound that also reports whether the cap folded v. A
// caller-supplied OverflowValue that fits under the cap is not an overflow.
func (b *BoundedLabel) BoundWithOverflow(v string) (string, bool) {
	bounded, overflow, _ := b.bound(v)
	return bounded, overflow
}

// BoundWithPinned returns the bounded value and whether it is pinned.
func (b *BoundedLabel) BoundWithPinned(v string) (string, bool) {
	bounded, _, pinned := b.bound(v)
	return bounded, pinned
}

func (b *BoundedLabel) bound(v string) (value string, overflow, pinned bool) {
	if v == "" {
		return v, false, false
	}
	if !validLabelValue(v) {
		b.invalidOverflows.Add(1)
		return OverflowValue, true, false
	}
	b.mu.RLock()
	_, pinned = b.pinned[v]
	_, ok := b.seen[v]
	full := len(b.seen) >= b.limit
	b.mu.RUnlock()
	if pinned || ok {
		return v, false, pinned
	}
	if full {
		b.limitOverflows.Add(1)
		return OverflowValue, true, false
	}

	b.mu.Lock()
	defer b.mu.Unlock()
	if _, pinned = b.pinned[v]; pinned {
		return v, false, true
	}
	if _, ok := b.seen[v]; ok {
		return v, false, false
	}
	if len(b.seen) >= b.limit {
		b.limitOverflows.Add(1)
		return OverflowValue, true, false
	}
	b.seen[v] = struct{}{}
	return v, false, false
}

// Stats returns the current slot usage and overflow counts.
func (b *BoundedLabel) Stats() LabelStats {
	// Slots are never freed, so reading the overflow count before the slot count keeps the
	// result from showing a limit overflow while the cap still has room.
	limitOverflows := b.limitOverflows.Load()
	b.mu.RLock()
	values := len(b.seen)
	b.mu.RUnlock()
	return LabelStats{
		Values:           values,
		Limit:            b.limit,
		LimitOverflows:   limitOverflows,
		InvalidOverflows: b.invalidOverflows.Load(),
	}
}

// admitted reports whether v is pinned or holds a cap slot. It admits nothing.
func (b *BoundedLabel) admitted(v string) bool {
	b.mu.RLock()
	defer b.mu.RUnlock()
	_, pin := b.pinned[v]
	_, ok := b.seen[v]
	return pin || ok
}

// validLabelValue reports whether v fits Prometheus and the length cap.
func validLabelValue(v string) bool {
	return len(v) <= MaxLabelValueLength && utf8.ValidString(v)
}

// Pin marks v as always admitted without consuming a cap slot. Pins are never
// removed: a value deconfigured at runtime keeps emitting its real label,
// which matches Prometheus semantics (its existing series persist regardless)
// and keeps paired gauge calls balanced.
func (b *BoundedLabel) Pin(v string) {
	if v == "" {
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.pinned[v] = struct{}{}
}

// Fairness IDs are populated from a client request header (or an agent-identity
// attribute), so their cardinality is not operator-bounded. They label
// per-request, flow-control, and plugin metrics; without a cap, every distinct
// fairness ID ever observed permanently grows the time series set. The cap
// defaults to DefaultFairnessIDLabelLimit and collapses excess values to
// OverflowValue. The fallback ID for requests without one and the IDs passed to
// PinFairnessID are pinned so they stay visible after the cap fills. A cap of 0
// folds every ID, including the pinned ones, onto the single overflow series.
const DefaultFairnessIDLabelLimit = 1000

var fairnessLimiter atomic.Pointer[BoundedLabel]

// fairnessPins holds the IDs passed to PinFairnessID. SetFairnessIDLabelLimit
// pins them on each limiter it installs, so the two can run in either order.
// fairnessPinsMu also keeps a pin from landing on a limiter that is being replaced.
var (
	fairnessPinsMu sync.Mutex
	fairnessPins   = map[string]struct{}{}
)

func init() {
	SetFairnessIDLabelLimit(DefaultFairnessIDLabelLimit)
}

// SetFairnessIDLabelLimit configures the cap on distinct fairness_id label
// values from startup configuration. IDs passed to PinFairnessID stay pinned
// under the new cap.
func SetFairnessIDLabelLimit(limit int) {
	fairnessPinsMu.Lock()
	defer fairnessPinsMu.Unlock()
	limiter := NewBoundedLabel(limit)
	if limit > 0 {
		limiter.Pin(request.DefaultFairnessID)
		for id := range fairnessPins {
			limiter.Pin(id)
		}
	}
	fairnessLimiter.Store(limiter)
}

// BoundFairnessID caps the request-derived fairness_id label. Core code and
// plugins that emit a fairness_id label call this so they share one cap.
func BoundFairnessID(fairnessID string) string {
	return fairnessLimiter.Load().Bound(fairnessID)
}

// BoundFairnessIDWithOverflow is BoundFairnessID that also reports whether the
// cap folded the ID.
func BoundFairnessIDWithOverflow(fairnessID string) (string, bool) {
	return fairnessLimiter.Load().BoundWithOverflow(fairnessID)
}

// BoundFairnessIDWithPinned returns the bounded fairness ID and whether it is pinned.
func BoundFairnessIDWithPinned(fairnessID string) (string, bool) {
	return fairnessLimiter.Load().BoundWithPinned(fairnessID)
}

// FairnessIDAdmitted reports whether fairnessID is pinned or already holds a cap slot. Unlike
// BoundFairnessID, it never admits the ID.
func FairnessIDAdmitted(fairnessID string) bool {
	return fairnessLimiter.Load().admitted(fairnessID)
}

// FairnessIDLabelStats returns the stats of the limiter installed by the latest
// SetFairnessIDLabelLimit call, whose counts start at zero.
func FairnessIDLabelStats() LabelStats {
	return fairnessLimiter.Load().Stats()
}

// PinFairnessID keeps an operator-configured fairness ID on its own label value
// after the cap fills, unless the limit is 0. An ID pinned before it is first
// seen takes no cap slot. The pin lasts for the life of the process.
// It ignores "", OverflowValue, and IDs longer than MaxLabelValueLength or not
// valid UTF-8, since the cap never emits those as their own label value.
func PinFairnessID(fairnessID string) {
	if fairnessID == "" || fairnessID == OverflowValue || !validLabelValue(fairnessID) {
		return
	}
	fairnessPinsMu.Lock()
	defer fairnessPinsMu.Unlock()
	fairnessPins[fairnessID] = struct{}{}
	if limiter := fairnessLimiter.Load(); limiter.limit > 0 {
		limiter.Pin(fairnessID)
	}
}

// PinnedFairnessIDCount returns the number of distinct IDs recorded by PinFairnessID.
func PinnedFairnessIDCount() int {
	fairnessPinsMu.Lock()
	defer fairnessPinsMu.Unlock()
	return len(fairnessPins)
}
