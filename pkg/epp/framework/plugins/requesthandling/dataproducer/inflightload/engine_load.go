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

package inflightload

import (
	"math"
	"sync"
	"sync/atomic"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

const (
	// defaultEngineLoadMaxAge matches the 2s staleness threshold used by
	// selectivekv so brief scrape jitter keeps using the engine sample while
	// missed polls revert cleanly to router-tracked in-flight tokens.
	defaultEngineLoadMaxAge = 2 * time.Second
)

// reconciledView holds an immutable snapshot of an endpoint's anchored token
// count (engineBase + postScrapeLocalTokens) for lock-free hot-path reads.
type reconciledView struct {
	rawValue   float64
	scrapeTime time.Time
	total      int64
}

// dispatchNode tracks one unreleased local request dispatched to an endpoint
// so bursts dispatched after the last scraped engine sample remain visible
// until a newer scrape incorporates them or the request releases early.
type dispatchNode struct {
	owner    *endpointEngineLoad
	prev     *dispatchNode
	next     *dispatchNode
	ts       time.Time
	tokens   int64
	linked   bool        // guarded by owner.mu
	unlinked atomic.Bool // lock-free fast path for already-pruned entries
}

// release removes this dispatch's token contribution if it has not already been
// retired by a newer engine scrape. Idempotent and safe to call concurrently
// from any goroutine.
func (d *dispatchNode) release() {
	if d == nil || d.unlinked.Load() {
		return
	}
	owner := d.owner
	owner.mu.Lock()
	if d.linked {
		owner.unlinkLocked(d)
		owner.post = nonNeg(owner.post - d.tokens)
		owner.publishViewLocked()
	}
	owner.mu.Unlock()
}

// endpointEngineLoad reconciles an endpoint's scraped engine token-load gauge
// with local in-flight dispatches stamped after sample.ScrapeTime.
type endpointEngineLoad struct {
	mu             sync.Mutex
	head           *dispatchNode // oldest unreleased dispatch
	tail           *dispatchNode // newest unreleased dispatch
	hasAnchor      bool
	lastScrapeTime time.Time
	rawValue       float64
	base           int64
	post           int64
	// view caches the reconciled total for (rawValue, lastScrapeTime) when
	// base + post fits in int64, so steady-state DynamicAttribute.Get reads
	// avoid acquiring mu.
	view atomic.Pointer[reconciledView]
}

// add records an unreleased local dispatch. Timestamps are captured under e.mu
// so the intrusive list stays monotonically ordered from head to tail.
func (e *endpointEngineLoad) add(tokens int64, maxAge time.Duration) *dispatchNode {
	if tokens <= 0 {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()

	now := time.Now()
	pruned := e.pruneExpiredLocked(now, maxAge)
	return e.appendLocked(tokens, now, pruned)
}

// reconcileAndAdd reconciles sample (when hasSample is true) to capture the
// endpoint's anchored token load immediately before adding this dispatch, then
// appends the dispatch under the same mutex acquisition so concurrent
// dispatches observe strictly sequential pre-add totals without duplicates.
func (e *endpointEngineLoad) reconcileAndAdd(
	sample datalayer.ScalarSample,
	hasSample bool,
	tokens int64,
	maxAge time.Duration,
) (*dispatchNode, int64, bool) {
	e.mu.Lock()
	defer e.mu.Unlock()

	now := time.Now()
	pruned := e.pruneExpiredLocked(now, maxAge)
	var priorTotal int64
	var anchored bool
	if hasSample {
		priorTotal, anchored = e.reconcileLocked(sample, now, maxAge)
	}
	node := e.appendLocked(tokens, now, pruned)
	return node, priorTotal, anchored
}

// pruneExpiredLocked drops unreleased dispatches older than maxAge so the list
// stays bounded when an endpoint stops reporting the engine metric.
func (e *endpointEngineLoad) pruneExpiredLocked(now time.Time, maxAge time.Duration) bool {
	pruned := false
	for e.head != nil && now.Sub(e.head.ts) > maxAge {
		old := e.head
		e.unlinkLocked(old)
		e.post = nonNeg(e.post - old.tokens)
		pruned = true
	}
	return pruned
}

// appendLocked inserts a new dispatch node under e.mu and republishes the
// cached view whenever e.post changed (from pruning or insertion).
func (e *endpointEngineLoad) appendLocked(tokens int64, now time.Time, pruned bool) *dispatchNode {
	// Skip zero-token dispatches and dispatches whose timestamp precedes an
	// already-anchored ScrapeTime (possible only under synthetic future
	// ScrapeTime or clock skew); equal timestamps acquired after reconcile
	// causally follow that scrape and stay in post until a newer scrape
	// advances ScrapeTime.
	if tokens <= 0 || (e.hasAnchor && now.Before(e.lastScrapeTime)) {
		if pruned {
			e.publishViewLocked()
		}
		return nil
	}

	node := &dispatchNode{
		owner:  e,
		ts:     now,
		tokens: tokens,
		linked: true,
	}
	if e.tail == nil {
		e.head = node
		e.tail = node
	} else {
		node.prev = e.tail
		e.tail.next = node
		e.tail = node
	}
	if sum, ok := checkedAddInt64(e.post, tokens); ok {
		e.post = sum
	} else {
		e.post = math.MaxInt64
	}
	e.publishViewLocked()
	return node
}

// reconcile returns the anchored token load (engineBase + postScrapeLocalTokens)
// when sample is fresh, finite, non-negative, and the reconciled total fits in
// int64. Invalid, stale, or overflowing samples return (0, false) without
// mutating the dispatch list. When a preempted reader passes an older sample
// behind an already-anchored fresher scrape, reconcile returns that fresher
// anchored total if it is still within maxAge.
func (e *endpointEngineLoad) reconcile(sample datalayer.ScalarSample, now time.Time, maxAge time.Duration) (int64, bool) {
	if sample.ScrapeTime.IsZero() || now.Sub(sample.ScrapeTime) > maxAge {
		return 0, false
	}
	v := sample.Value
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v >= float64(math.MaxInt64) {
		return 0, false
	}

	if view := e.view.Load(); view != nil && view.rawValue == v && view.scrapeTime.Equal(sample.ScrapeTime) {
		return view.total, true
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	return e.reconcileLocked(sample, now, maxAge)
}

func (e *endpointEngineLoad) reconcileLocked(sample datalayer.ScalarSample, now time.Time, maxAge time.Duration) (int64, bool) {
	if sample.ScrapeTime.IsZero() || now.Sub(sample.ScrapeTime) > maxAge {
		return 0, false
	}
	v := sample.Value
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v >= float64(math.MaxInt64) {
		return 0, false
	}

	if e.hasAnchor && sample.ScrapeTime.Equal(e.lastScrapeTime) && e.rawValue == v {
		return checkedAddInt64(e.base, e.post)
	}
	if e.hasAnchor && sample.ScrapeTime.Before(e.lastScrapeTime) {
		if now.Sub(e.lastScrapeTime) <= maxAge {
			return checkedAddInt64(e.base, e.post)
		}
		return 0, false
	}

	// Every float64 in [0, float64(math.MaxInt64)) is <= 2^63-1024, so
	// math.Round(v) fits cleanly in int64.
	base := int64(math.Round(v))

	// Check whether base + remaining post fits in int64 before mutating state,
	// so an overflowing sample falls back cleanly without retiring dispatches.
	postAfterPrune := e.post
	for n := e.head; n != nil && !n.ts.After(sample.ScrapeTime); n = n.next {
		postAfterPrune = nonNeg(postAfterPrune - n.tokens)
	}
	total, ok := checkedAddInt64(base, postAfterPrune)
	if !ok {
		return 0, false
	}

	for e.head != nil && !e.head.ts.After(sample.ScrapeTime) {
		old := e.head
		e.unlinkLocked(old)
		e.post = nonNeg(e.post - old.tokens)
	}

	e.hasAnchor = true
	e.lastScrapeTime = sample.ScrapeTime
	e.rawValue = v
	e.base = base
	e.publishViewLocked()
	return total, true
}

func (e *endpointEngineLoad) unlinkLocked(d *dispatchNode) {
	if d.prev != nil {
		d.prev.next = d.next
	} else {
		e.head = d.next
	}
	if d.next != nil {
		d.next.prev = d.prev
	} else {
		e.tail = d.prev
	}
	d.prev = nil
	d.next = nil
	d.linked = false
	d.unlinked.Store(true)
}

func (e *endpointEngineLoad) publishViewLocked() {
	if !e.hasAnchor {
		return
	}
	total, ok := checkedAddInt64(e.base, e.post)
	if !ok {
		e.view.Store(nil)
		return
	}
	e.view.Store(&reconciledView{
		rawValue:   e.rawValue,
		scrapeTime: e.lastScrapeTime,
		total:      total,
	})
}

func checkedAddInt64(a, b int64) (int64, bool) {
	if a < 0 || b < 0 || a > math.MaxInt64-b {
		return 0, false
	}
	return a + b, true
}

// engineLoadTracker holds one endpointEngineLoad per registered endpoint.
type engineLoadTracker struct {
	mu        sync.RWMutex
	endpoints map[string]*endpointEngineLoad
}

func newEngineLoadTracker() *engineLoadTracker {
	return &engineLoadTracker{
		endpoints: make(map[string]*endpointEngineLoad),
	}
}

func (t *engineLoadTracker) getOrCreate(endpointID string) *endpointEngineLoad {
	t.mu.RLock()
	ep, exists := t.endpoints[endpointID]
	t.mu.RUnlock()
	if exists {
		return ep
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if ep, exists = t.endpoints[endpointID]; exists {
		return ep
	}
	ep = &endpointEngineLoad{}
	t.endpoints[endpointID] = ep
	return ep
}

func (t *engineLoadTracker) delete(endpointID string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	delete(t.endpoints, endpointID)
}
