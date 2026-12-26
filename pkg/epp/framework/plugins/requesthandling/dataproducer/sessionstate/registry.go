/*
Copyright 2026 The Kubernetes Authors.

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

package sessionstate

import (
	"container/list"
	"maps"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

type inflightRequest struct {
	estimate   int64
	endpoint   string
	thread     string
	stopCancel func() bool
}

type sessionRecord struct {
	identity string
	// state is guarded by SessionStateRegistry.mu.
	state       SessionState
	firstSeenAt time.Time
	// idleElem is the record's entry in SessionStateRegistry.idle, nil while
	// the session has a pending or in-flight request. Guarded by
	// SessionStateRegistry.mu.
	idleElem *list.Element
	// inflight maps a dispatched requestID to its charged prompt token estimate,
	// thread identifier, and optional context-cancel cleanup handle until settled.
	// Guarded by SessionStateRegistry.mu.
	inflight map[string]inflightRequest
	// threads tracks committed and in-flight KV footprints per conversation
	// thread within the session, guarded by SessionStateRegistry.mu.
	threads map[string]*ThreadFootprint
	// activeTau accumulates active session time while at least one turn is in
	// flight, freezing during quiescent periods. Guarded by
	// SessionStateRegistry.mu.
	activeTau   time.Duration
	activeSince time.Time
	// published is replaced after every write so request-path and endpoint-view
	// lookups do not take the registry lock.
	published atomic.Pointer[SessionState]

	// Endpoint bucket accounting state, guarded by SessionStateRegistry.mu.
	bucket            *endpointBucket
	accountedTokens   int64
	accountedArchived int64
	accountedEvicted  int64
	visitedEndpoints  map[string]struct{}
	// version increments on every state change so an eviction credit computed
	// from an older snapshot is discarded. Guarded by SessionStateRegistry.mu.
	version uint64
	// seenResident is the most leading prompt blocks a summary refresh found
	// on seenResidentOn since PromptBlockHashes was recorded. Guarded by
	// SessionStateRegistry.mu.
	seenResident   int
	seenResidentOn string
}

func (record *sessionRecord) seenResidentOnBoundLocked() int {
	if record.seenResidentOn != record.state.Endpoint {
		return 0
	}
	return record.seenResident
}

func (record *sessionRecord) syncVisitedEndpointsLocked() {
	if len(record.visitedEndpoints) == 0 {
		record.state.VisitedEndpoints = nil
		return
	}
	eps := make([]string, 0, len(record.visitedEndpoints))
	for ep := range record.visitedEndpoints {
		eps = append(eps, ep)
	}
	slices.Sort(eps)
	record.state.VisitedEndpoints = eps
}

func cloneSessionState(state SessionState) SessionState {
	state.InFlightRequestIDs = slices.Clone(state.InFlightRequestIDs)
	state.PromptBlockHashes = state.PromptBlockHashes.Clone()
	state.VisitedEndpoints = slices.Clone(state.VisitedEndpoints)
	state.Threads = maps.Clone(state.Threads)
	return state
}

func (record *sessionRecord) activeTauAtLocked(now time.Time) time.Duration {
	tau := record.activeTau
	if len(record.inflight) > 0 && !record.activeSince.IsZero() {
		if d := now.Sub(record.activeSince); d > 0 {
			tau += d
		}
	}
	return tau
}

func (record *sessionRecord) advanceActiveClockLocked(now time.Time) {
	if len(record.inflight) > 0 && !record.activeSince.IsZero() && now.After(record.activeSince) {
		record.activeTau = record.activeTauAtLocked(now)
		record.activeSince = now
	}
}

func (record *sessionRecord) ensureThreadLocked(id string) *ThreadFootprint {
	if record.threads == nil {
		record.threads = make(map[string]*ThreadFootprint)
	}
	if t, ok := record.threads[id]; ok {
		return t
	}
	record.pruneThreadsLocked()
	record.trimIdleThreadsLocked(MaxThreadsPerSession - 1)
	t := &ThreadFootprint{}
	record.threads[id] = t
	return t
}

// ownsPromptHashesLocked reports whether thread's prompt hashes should replace
// the session's PromptBlockHashes: the owning thread is unset, gone, the same
// thread, or no larger than thread after its charge. A small sibling thread
// therefore never replaces a larger thread's hashes.
func (record *sessionRecord) ownsPromptHashesLocked(thread string, t *ThreadFootprint) bool {
	owner := record.state.PromptHashesThread
	if owner == "" || owner == thread {
		return true
	}
	cur, ok := record.threads[owner]
	return !ok || t.Size() >= cur.Size()
}

func (record *sessionRecord) trimIdleThreadsLocked(limit int) {
	for len(record.threads) > limit {
		var victimID string
		var victim *ThreadFootprint
		for tid, t := range record.threads {
			if t.InFlightRequests > 0 {
				continue
			}
			if victim == nil || t.LastActiveTau < victim.LastActiveTau ||
				(t.LastActiveTau == victim.LastActiveTau && tid < victimID) {
				victimID = tid
				victim = t
			}
		}
		if victim == nil {
			break
		}
		delete(record.threads, victimID)
	}
}

func (record *sessionRecord) pruneThreadsLocked() {
	for tid, t := range record.threads {
		if len(record.threads) <= 1 {
			break
		}
		if t.InFlightRequests == 0 && record.activeTau-t.LastActiveTau > DefaultThreadWorkingSetWindow {
			delete(record.threads, tid)
		}
	}
	record.trimIdleThreadsLocked(MaxThreadsPerSession)
}

func (record *sessionRecord) syncThreadsLocked() {
	record.pruneThreadsLocked()
	var committed, inflight, workingSet int64
	var snapshot map[string]ThreadFootprint
	_, rootOnly := record.threads[record.identity]
	rootOnly = rootOnly && len(record.threads) == 1
	if len(record.threads) > 0 && !rootOnly {
		snapshot = make(map[string]ThreadFootprint, len(record.threads))
	}
	for tid, t := range record.threads {
		committed += t.CommittedTokens
		inflight += t.InFlightTokens
		workingSet += t.Size()
		if snapshot != nil {
			snapshot[tid] = *t
		}
	}
	record.state.ContextTokens = committed
	record.state.InFlightTokens = inflight
	record.state.WorkingSetTokens = workingSet
	record.state.ActiveClock = record.activeTau
	record.state.ActiveSince = record.activeSince
	record.state.Threads = snapshot
	if record.state.PromptHashesThread != "" && record.threads[record.state.PromptHashesThread] == nil {
		// The owning thread aged out, so its hashes no longer describe the session.
		record.state.PromptBlockHashes = attrprefix.PromptBlockHashes{}
		record.state.PromptHashesThread = ""
		record.state.LastCompletionTokens = 0
		record.state.LastCompletionEndpoint = ""
	}
}

func (record *sessionRecord) syncInflightLocked() {
	var total int64
	var ids []string
	if len(record.inflight) > 0 {
		ids = make([]string, 0, len(record.inflight))
		for reqID, entry := range record.inflight {
			total += entry.estimate
			ids = append(ids, reqID)
		}
		slices.Sort(ids)
	}
	record.state.InFlightRequests = int64(len(record.inflight))
	record.state.InFlightRequestIDs = ids
	record.state.InFlightTokens = total
}

func (record *sessionRecord) publishLocked() {
	state := record.state
	record.published.Store(&state)
}

type endpointBucket struct {
	registry    *SessionStateRegistry
	id          string
	records     map[string]*sessionRecord // guarded by registry.mu
	byID        sync.Map                  // sessionID -> *sessionRecord
	totalTokens atomic.Int64
	// archivedTokens and evictedTokens are the parts of totalTokens held by
	// archived sessions and by quiescent sessions whose blocks the prefix
	// index no longer holds, maintained incrementally for O(1) reads.
	archivedTokens atomic.Int64
	evictedTokens  atomic.Int64
	cached         atomic.Pointer[[]SessionState]
	summary        atomic.Pointer[EndpointSessionSummary]
	alive          atomic.Bool
}

func newEndpointBucket(registry *SessionStateRegistry, id string) *endpointBucket {
	b := &endpointBucket{
		registry: registry,
		id:       id,
	}
	b.alive.Store(true)
	return b
}

func (b *endpointBucket) summaryDynamicAttribute() *fwkdl.DynamicAttribute {
	return &fwkdl.DynamicAttribute{
		Get: func() fwkdl.Cloneable {
			if b == nil || !b.alive.Load() {
				return nil
			}
			snap := b.summary.Load()
			if snap == nil {
				return nil
			}
			return snap
		},
	}
}

func (b *endpointBucket) session(id string) (SessionState, bool) {
	if !b.alive.Load() {
		return SessionState{}, false
	}
	val, ok := b.byID.Load(id)
	if !ok {
		return SessionState{}, false
	}
	rec := val.(*sessionRecord)
	pub := rec.published.Load()
	if pub == nil || !b.alive.Load() || pub.Endpoint != b.id {
		return SessionState{}, false
	}
	state := cloneSessionState(*pub)
	state.Duration = max(b.registry.clockNow().Sub(rec.firstSeenAt), 0)
	return state, true
}

func (b *endpointBucket) sessions() []SessionState {
	if !b.alive.Load() {
		return nil
	}
	if cached := b.cached.Load(); cached != nil {
		return *cached
	}
	b.registry.mu.Lock()
	defer b.registry.mu.Unlock()
	if !b.alive.Load() {
		return nil
	}
	if cached := b.cached.Load(); cached != nil {
		return *cached
	}
	out := b.snapshotLocked()
	b.cached.Store(&out)
	return out
}

func (b *endpointBucket) snapshotLocked() []SessionState {
	if len(b.records) == 0 {
		return []SessionState{}
	}
	now := b.registry.clockNow()
	out := make([]SessionState, 0, len(b.records))
	for _, record := range b.records {
		state := cloneSessionState(record.state)
		state.Duration = max(now.Sub(record.firstSeenAt), 0)
		out = append(out, state)
	}
	return out
}

// observation is one request's view of its session. Counters and token totals
// are read live from the record; LastSeenAt and Duration are fixed when the
// request is observed.
type observation struct {
	record     *sessionRecord
	observedAt time.Time
	prevSeenAt time.Time
}

func (o observation) state() SessionState {
	state := cloneSessionState(*o.record.published.Load())
	state.LastSeenAt = o.prevSeenAt
	state.Duration = o.observedAt.Sub(o.record.firstSeenAt)
	return state
}

// SessionStateRegistry stores session history and owns its concurrency rules.
// Its zero value is ready for use and tracks any number of sessions.
type SessionStateRegistry struct {
	mu sync.Mutex
	// maxSessions bounds the number of tracked sessions; zero means unbounded.
	// Set before first use.
	maxSessions int
	sessions    map[string]*sessionRecord
	// idle holds the sessions without pending or in-flight requests, most
	// recently active first.
	idle list.List
	// pending maps the ID of a request observed at RequestHeader to its
	// session record until the request is dispatched or abandoned.
	pending map[string]*sessionRecord
	// byEndpoint indexes sessions and aggregates by bound endpoint ID.
	byEndpoint map[string]*endpointBucket
	// registeredEndpoints, when non-nil, restricts bindings to currently
	// registered live endpoints so a late dispatch after endpoint deletion
	// cannot create a zombie binding.
	registeredEndpoints map[string]fwkdl.Endpoint
	// now supplies wall-clock timestamps; nil defaults to time.Now. Set before
	// first use.
	now func() time.Time
	// emitMu serializes post-commit event flushing so events enter the sink in
	// exact commit order without holding r.mu. Lock order: emitMu -> mu.
	emitMu        sync.Mutex
	hasEventSink  atomic.Bool
	eventSink     func(SessionEvent)
	pendingEvents []SessionEvent
}

func (r *SessionStateRegistry) setEventSink(fn func(SessionEvent)) {
	r.mu.Lock()
	r.eventSink = fn
	r.hasEventSink.Store(fn != nil)
	if fn == nil {
		r.pendingEvents = nil
	}
	r.mu.Unlock()
}

func (r *SessionStateRegistry) enqueueEventLocked(ev SessionEvent) {
	if r.eventSink == nil {
		return
	}
	r.pendingEvents = append(r.pendingEvents, ev)
}

func (r *SessionStateRegistry) flushEvents() {
	if !r.hasEventSink.Load() {
		return
	}
	r.emitMu.Lock()
	defer r.emitMu.Unlock()

	r.mu.Lock()
	if len(r.pendingEvents) == 0 || r.eventSink == nil {
		r.pendingEvents = nil
		r.mu.Unlock()
		return
	}
	batch := r.pendingEvents
	r.pendingEvents = nil
	sink := r.eventSink
	r.mu.Unlock()

	for i := range batch {
		sink(batch[i])
	}
}

func (r *SessionStateRegistry) clockNow() time.Time {
	if r.now != nil {
		return r.now()
	}
	return time.Now()
}

func snapshotRecordLocked(record *sessionRecord, now time.Time) SessionState {
	state := cloneSessionState(record.state)
	state.Duration = max(now.Sub(record.firstSeenAt), 0)
	return state
}

// EnableEndpointTracking activates live endpoint registration checks so
// RecordDispatch binds only to currently registered endpoints.
func (r *SessionStateRegistry) EnableEndpointTracking() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.registeredEndpoints == nil {
		r.registeredEndpoints = make(map[string]fwkdl.Endpoint)
	}
}

// RegisterEndpoint records ep as the active endpoint for endpoint and returns
// its EndpointSessions view. Replacing a previous Endpoint instance under the
// same ID unbinds sessions from the old instance.
func (r *SessionStateRegistry) RegisterEndpoint(endpoint string, ep fwkdl.Endpoint) EndpointSessions {
	if endpoint == "" || ep == nil {
		return EndpointSessions{}
	}
	now := r.clockNow()
	r.mu.Lock()

	if r.registeredEndpoints == nil {
		r.registeredEndpoints = make(map[string]fwkdl.Endpoint)
	}
	var removed bool
	if registered, ok := r.registeredEndpoints[endpoint]; !ok || registered != ep {
		removed = r.removeEndpointLocked(endpoint, now)
	}
	r.registeredEndpoints[endpoint] = ep
	view := EndpointSessions{bucket: r.ensureBucketLocked(endpoint)}
	r.mu.Unlock()
	if removed {
		r.flushEvents()
	}
	return view
}

// UnregisterEndpoint removes ep if it is still the active endpoint for
// endpoint, unbinding its sessions. Returns false when ep was already replaced
// by a newer Endpoint object.
func (r *SessionStateRegistry) UnregisterEndpoint(endpoint string, ep fwkdl.Endpoint) bool {
	if endpoint == "" {
		return false
	}
	now := r.clockNow()
	r.mu.Lock()

	if registered, ok := r.registeredEndpoints[endpoint]; ok && ep != nil && registered != ep {
		r.mu.Unlock()
		return false
	}
	delete(r.registeredEndpoints, endpoint)
	removed := r.removeEndpointLocked(endpoint, now)
	r.mu.Unlock()
	if removed {
		r.flushEvents()
	}
	return true
}

// observe marks the session as seen at the current time and returns the
// request's view of it. A non-empty requestID marks the request as pending,
// which keeps the session from being evicted until RecordDispatch or
// ReleasePending is called with the same ID.
func (r *SessionStateRegistry) observe(identity, requestID string) observation {
	now := r.clockNow()
	r.mu.Lock()
	defer r.mu.Unlock()

	record := r.getOrCreate(identity, now)
	if requestID != "" {
		// A request ID observed twice moves to the newer record, so each
		// record counts exactly the pending entries that point to it.
		if detached := r.detachPendingLocked(requestID); detached != nil && detached != record {
			r.pendingChangedLocked(detached)
		}
		if r.pending == nil {
			r.pending = make(map[string]*sessionRecord)
		}
		r.pending[requestID] = record
		record.state.PendingRequests++
	}
	prevSeenAt := record.state.LastSeenAt
	record.state.LastSeenAt = now
	r.pendingChangedLocked(record)
	return observation{record: record, observedAt: now, prevSeenAt: prevSeenAt}
}

// GetState returns the state observed before the current request and marks the
// session as seen at the current time.
func (r *SessionStateRegistry) GetState(identity string) SessionState {
	return r.observe(identity, "").state()
}

// Lookup returns a cloned snapshot of the session's SessionState without creating a
// record or updating LastSeenAt.
func (r *SessionStateRegistry) Lookup(identity string) (SessionState, bool) {
	if identity == "" {
		return SessionState{}, false
	}
	r.mu.Lock()
	record, exists := r.sessions[identity]
	if !exists {
		r.mu.Unlock()
		return SessionState{}, false
	}
	state := cloneSessionState(record.state)
	firstSeenAt := record.firstSeenAt
	r.mu.Unlock()
	state.Duration = max(r.clockNow().Sub(firstSeenAt), 0)
	return state, true
}

// snapshotForSummary captures read-only copies of all tracked session states
// and the active endpoint buckets under one brief lock so summary refresh runs
// all prefix-cache peeks without holding r.mu.
func (r *SessionStateRegistry) snapshotForSummary() ([]SessionState, []creditBasis, map[string]*endpointBucket) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if len(r.byEndpoint) == 0 {
		return nil, nil, nil
	}
	buckets := make(map[string]*endpointBucket, len(r.byEndpoint))
	for id, bucket := range r.byEndpoint {
		if bucket != nil && bucket.alive.Load() {
			buckets[id] = bucket
		}
	}
	if len(buckets) == 0 {
		return nil, nil, nil
	}
	// record.state slices (PromptBlockHashes.Hashes, VisitedEndpoints,
	// InFlightRequestIDs) are replaced rather than mutated in place, so value
	// copies of record.state are safe to read after unlocking.
	sessions := make([]SessionState, 0, len(r.sessions))
	bases := make([]creditBasis, 0, len(r.sessions))
	for _, record := range r.sessions {
		sessions = append(sessions, record.state)
		bases = append(bases, creditBasis{version: record.version, seenResident: record.seenResidentOnBoundLocked()})
	}
	return sessions, bases, buckets
}

// creditBasis is the record bookkeeping an eviction credit is computed from.
type creditBasis struct {
	version uint64
	// seenResident is the most leading prompt blocks seen on the bound endpoint.
	seenResident int
}

// evictionCredit is the evicted part of one quiescent session's working set on
// its bound endpoint, computed from a snapshot at basis.version.
type evictionCredit struct {
	identity string
	basis    creditBasis
	tokens   int64
}

// applyEvictionCredits records each credit whose session has not changed since
// its snapshot. Any later state change clears the credit.
func (r *SessionStateRegistry) applyEvictionCredits(credits []evictionCredit) {
	if len(credits) == 0 {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, c := range credits {
		record, ok := r.sessions[c.identity]
		if !ok || record.version != c.basis.version {
			continue
		}
		record.seenResident, record.seenResidentOn = c.basis.seenResident, record.state.Endpoint
		if record.state.EvictedTokens == c.tokens {
			continue
		}
		record.state.EvictedTokens = c.tokens
		r.accountRecordLocked(c.identity, record)
	}
}

// RecordDispatch records one request dispatched for the session under its root
// session thread.
func (r *SessionStateRegistry) RecordDispatch(identity, requestID, endpoint string, promptEstimate int64, promptHashes attrprefix.PromptBlockHashes) bool {
	return r.RecordThreadDispatch(identity, identity, requestID, endpoint, promptEstimate, promptHashes)
}

// RecordThreadDispatch records one request dispatched for threadID within the
// session, binds or moves its endpoint when non-empty and registered, records
// opaque producer-tagged prompt block hashes when provided, charges
// promptEstimate into that thread's in-flight tokens, and ends the pending
// state of requestID, if any. Returns true when a new in-flight entry is
// inserted, and false for an empty identity or requestID or a duplicate
// in-flight requestID on the same session.
func (r *SessionStateRegistry) RecordThreadDispatch(identity, threadID, requestID, endpoint string, promptEstimate int64, promptHashes attrprefix.PromptBlockHashes) bool {
	if identity == "" || requestID == "" {
		return false
	}
	thread := NormalizeThreadID(threadID, identity)
	estimate := max(promptEstimate, 0)
	now := r.clockNow()
	r.mu.Lock()

	detached := r.detachPendingForSessionLocked(identity, requestID)
	record := r.getOrCreate(identity, now)
	if detached != nil && detached != record {
		r.pendingChangedLocked(detached)
	}
	if _, exists := record.inflight[requestID]; exists {
		r.pendingChangedLocked(record)
		r.mu.Unlock()
		return false
	}
	prevStatus := record.state.Status
	prevEndpoint := record.state.Endpoint
	if record.inflight == nil {
		record.inflight = make(map[string]inflightRequest)
	}
	dispatchedEndpoint := ""
	if endpoint != "" && (r.registeredEndpoints == nil || r.registeredEndpoints[endpoint] != nil) {
		dispatchedEndpoint = endpoint
		record.state.Endpoint = endpoint
		if record.visitedEndpoints == nil {
			record.visitedEndpoints = make(map[string]struct{})
		}
		if _, seen := record.visitedEndpoints[endpoint]; !seen {
			record.visitedEndpoints[endpoint] = struct{}{}
			record.syncVisitedEndpointsLocked()
		}
	}
	record.advanceActiveClockLocked(now)
	if len(record.inflight) == 0 {
		record.activeSince = now
	}
	record.pruneThreadsLocked()
	t := record.ensureThreadLocked(thread)
	t.InFlightTokens += estimate
	t.InFlightRequests++
	t.LastActiveTau = record.activeTau

	record.inflight[requestID] = inflightRequest{
		estimate: estimate,
		endpoint: dispatchedEndpoint,
		thread:   thread,
	}
	if promptHashes.ProducerName != "" && len(promptHashes.Hashes) > 0 && record.ownsPromptHashesLocked(thread, t) {
		record.state.PromptBlockHashes = promptHashes.Clone()
		record.seenResident = 0
		if record.state.PromptHashesThread != thread {
			record.state.PromptHashesThread = thread
			record.state.LastCompletionTokens = 0
			record.state.LastCompletionEndpoint = ""
		}
	}
	record.state.TurnsTaken++
	record.syncInflightLocked()
	record.syncThreadsLocked()
	setLifecycleStatusLocked(record, LifecycleStatusRunning, now)
	r.syncRecordLocked(identity, record)
	r.refreshIdleLocked(record)

	var emitted bool
	if r.eventSink != nil {
		if prevStatus != record.state.Status {
			r.enqueueEventLocked(SessionEvent{
				Type:           EventSessionStatusChanged,
				Reason:         ReasonRequestDispatched,
				Timestamp:      now,
				SessionID:      identity,
				PrevStatus:     prevStatus,
				CurrStatus:     record.state.Status,
				TargetEndpoint: record.state.Endpoint,
				Snapshot:       snapshotRecordLocked(record, now),
			})
			emitted = true
		}
		if record.state.Endpoint != "" && prevEndpoint != record.state.Endpoint {
			r.enqueueEventLocked(SessionEvent{
				Type:           EventSessionFootprintTransferred,
				Reason:         ReasonRequestDispatched,
				Timestamp:      now,
				SessionID:      identity,
				PrevStatus:     record.state.Status,
				CurrStatus:     record.state.Status,
				SourceEndpoint: prevEndpoint,
				TargetEndpoint: record.state.Endpoint,
				Snapshot:       snapshotRecordLocked(record, now),
			})
			emitted = true
		}
	}
	r.mu.Unlock()
	if emitted {
		r.flushEvents()
	}
	return true
}

// BindInFlightCancel attaches a context.AfterFunc stop callback to a live
// in-flight request of the session so the callback is unregistered as soon as the
// request settles. If a previous stop callback was bound, it is invoked. If the
// request is not currently in flight for the session, stop is invoked immediately.
func (r *SessionStateRegistry) BindInFlightCancel(identity, requestID string, stop func() bool) {
	if stop == nil {
		return
	}
	if identity == "" || requestID == "" {
		stop()
		return
	}
	r.mu.Lock()
	var prev func() bool
	bound := false
	if record, ok := r.sessions[identity]; ok {
		if entry, exists := record.inflight[requestID]; exists {
			prev = entry.stopCancel
			entry.stopCancel = stop
			record.inflight[requestID] = entry
			bound = true
		}
	}
	r.mu.Unlock()
	if !bound {
		stop()
		return
	}
	if prev != nil {
		prev()
	}
}

func setLifecycleStatusLocked(record *sessionRecord, next LifecycleStatus, now time.Time) {
	if record.state.Status == next {
		return
	}
	record.state.Status = next
	record.state.LastStateChangeAt = now
}

// TurnUsage is the token usage reported by one response.
type TurnUsage struct {
	InputTokens  int64
	OutputTokens int64
	TotalTokens  int64
	CachedTokens int64
}

// RecordResponse records the end of a dispatched request's response lifecycle.
// Charged in-flight estimates are settled regardless of termination cause; only
// naturally completed responses contribute completion, token totals,
// LastFinishReason, and LastTurnHadToolCall. When the last in-flight turn
// settles, status becomes acting only if that settling turn completed naturally
// with a tool call, and idle otherwise. Calls with an empty identity or
// requestID, or for an untracked requestID, are ignored.
func (r *SessionStateRegistry) RecordResponse(identity, requestID string, naturallyCompleted bool, usage TurnUsage, signal ResponseSignal) {
	if identity == "" || requestID == "" {
		return
	}
	now := r.clockNow()
	var stopCancel func() bool
	defer func() {
		if stopCancel != nil {
			stopCancel()
		}
	}()
	r.mu.Lock()

	record, exists := r.sessions[identity]
	if !exists {
		r.mu.Unlock()
		return
	}
	entry, ok := record.inflight[requestID]
	if !ok {
		r.mu.Unlock()
		return
	}
	prevStatus := record.state.Status
	record.advanceActiveClockLocked(now)
	delete(record.inflight, requestID)
	stopCancel = entry.stopCancel
	estimate := entry.estimate
	if t, found := record.threads[entry.thread]; found {
		t.InFlightTokens = max(t.InFlightTokens-estimate, 0)
		t.InFlightRequests = max(t.InFlightRequests-1, 0)
		switch {
		case naturallyCompleted && usage.TotalTokens > 0:
			t.CommittedTokens = usage.TotalTokens
		case naturallyCompleted && usage.InputTokens+usage.OutputTokens > 0:
			t.CommittedTokens = usage.InputTokens + usage.OutputTokens
		case signal.ErrorStatus:
			// The model server rejected the turn without usage: no KV was allocated.
		case estimate > t.CommittedTokens:
			t.CommittedTokens = estimate
		}
		t.LastActiveTau = record.activeTau
	}
	if len(record.inflight) == 0 {
		record.activeSince = time.Time{}
	}
	record.syncInflightLocked()
	record.syncThreadsLocked()
	record.state.LastResponseAt = now

	turnHadToolCall := false
	if naturallyCompleted {
		record.state.CompletedRequests++
		record.state.TotalInputTokens += usage.InputTokens
		record.state.TotalOutputTokens += usage.OutputTokens
		record.state.TotalCachedTokens += usage.CachedTokens
		switch {
		case entry.thread != NormalizeThreadID(record.state.PromptHashesThread, identity):
			// Completion tokens extend only the thread that owns PromptBlockHashes.
		case entry.endpoint != "" && (r.registeredEndpoints == nil || r.registeredEndpoints[entry.endpoint] != nil):
			record.state.LastCompletionTokens = usage.OutputTokens
			record.state.LastCompletionEndpoint = entry.endpoint
		default:
			record.state.LastCompletionTokens = 0
			record.state.LastCompletionEndpoint = ""
		}
		turnHadToolCall = signal.isToolCall()
		record.state.LastFinishReason = signal.FinishReason
		record.state.LastTurnHadToolCall = turnHadToolCall
	}
	switch {
	case len(record.inflight) > 0:
		setLifecycleStatusLocked(record, LifecycleStatusRunning, now)
	case naturallyCompleted && turnHadToolCall:
		setLifecycleStatusLocked(record, LifecycleStatusActing, now)
	default:
		setLifecycleStatusLocked(record, LifecycleStatusIdle, now)
	}
	r.syncRecordLocked(identity, record)
	r.refreshIdleLocked(record)

	var emitted bool
	if r.eventSink != nil && prevStatus != record.state.Status {
		r.enqueueEventLocked(SessionEvent{
			Type:       EventSessionStatusChanged,
			Reason:     ReasonResponseCompleted,
			Timestamp:  now,
			SessionID:  identity,
			PrevStatus: prevStatus,
			CurrStatus: record.state.Status,
			Snapshot:   snapshotRecordLocked(record, now),
		})
		emitted = true
	}
	r.mu.Unlock()
	if emitted {
		r.flushEvents()
	}
}

// enqueueEndpointRemovedLocked queues the unbinding event of one session. An
// endpoint can hold every tracked session, and the dispatcher buffers at most
// defaultEventBufferSize events, so events past that bound are counted as
// dropped instead of being cloned under r.mu.
func (r *SessionStateRegistry) enqueueEndpointRemovedLocked(record *sessionRecord, endpoint string, now time.Time) {
	if len(r.pendingEvents) >= defaultEventBufferSize {
		recordSessionEventDropped(dropReasonBufferFull)
		return
	}
	r.enqueueEventLocked(SessionEvent{
		Type:           EventSessionFootprintTransferred,
		Reason:         ReasonEndpointRemoved,
		Timestamp:      now,
		SessionID:      record.identity,
		PrevStatus:     record.state.Status,
		CurrStatus:     record.state.Status,
		SourceEndpoint: endpoint,
		TargetEndpoint: record.state.Endpoint,
		Snapshot:       snapshotRecordLocked(record, now),
	})
}

func (r *SessionStateRegistry) removeEndpointLocked(endpoint string, now time.Time) bool {
	var emitted bool
	bucket := r.byEndpoint[endpoint]
	if bucket != nil {
		bucket.alive.Store(false)
		bucket.summary.Store(nil)
		delete(r.byEndpoint, endpoint)
		for identity, record := range bucket.records {
			record.state.Endpoint = ""
			if record.state.LastCompletionEndpoint == endpoint {
				record.state.LastCompletionEndpoint = ""
				record.state.LastCompletionTokens = 0
			}
			delete(record.visitedEndpoints, endpoint)
			record.syncVisitedEndpointsLocked()
			r.syncRecordLocked(identity, record)
			if r.eventSink != nil {
				r.enqueueEndpointRemovedLocked(record, endpoint, now)
				emitted = true
			}
		}
	}
	for identity, record := range r.sessions {
		changed := false
		if _, visited := record.visitedEndpoints[endpoint]; visited {
			delete(record.visitedEndpoints, endpoint)
			record.syncVisitedEndpointsLocked()
			changed = true
		}
		if record.state.LastCompletionEndpoint == endpoint {
			record.state.LastCompletionEndpoint = ""
			record.state.LastCompletionTokens = 0
			changed = true
		}
		if changed {
			r.syncRecordLocked(identity, record)
			if r.eventSink != nil {
				r.enqueueEndpointRemovedLocked(record, endpoint, now)
				emitted = true
			}
		}
	}
	return emitted
}

// ReleasePending ends the pending state of a request that leaves without being
// dispatched. It is safe to call for an unknown or already released ID.
func (r *SessionStateRegistry) ReleasePending(requestID string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if record := r.detachPendingLocked(requestID); record != nil {
		r.pendingChangedLocked(record)
	}
}

// CancelInFlight removes an in-flight request of the session when its stream
// context is canceled or when the request is abandoned after dispatch. It rolls back
// InFlightRequestIDs, InFlightRequests, and InFlightTokens, and transitions the
// session from running to idle once no turns remain in flight (last-settled
// turn did not complete naturally with a tool call).
func (r *SessionStateRegistry) CancelInFlight(identity, requestID string) {
	if identity == "" || requestID == "" {
		return
	}
	now := r.clockNow()
	r.mu.Lock()
	stopCancel, emitted := r.cancelInFlightLocked(identity, requestID, now)
	r.mu.Unlock()
	if stopCancel != nil {
		stopCancel()
	}
	if emitted {
		r.flushEvents()
	}
}

// AbandonRequest releases pending and in-flight tracking for requestID in the
// session. When identity is empty, it falls back to releasing pending tracking
// only.
func (r *SessionStateRegistry) AbandonRequest(identity, requestID string) {
	if requestID == "" {
		return
	}
	now := r.clockNow()
	r.mu.Lock()
	if identity == "" {
		if record := r.detachPendingLocked(requestID); record != nil {
			r.pendingChangedLocked(record)
		}
		r.mu.Unlock()
		return
	}
	if record := r.detachPendingForSessionLocked(identity, requestID); record != nil {
		r.pendingChangedLocked(record)
	}
	stopCancel, emitted := r.cancelInFlightLocked(identity, requestID, now)
	r.mu.Unlock()
	if stopCancel != nil {
		stopCancel()
	}
	if emitted {
		r.flushEvents()
	}
}

func (r *SessionStateRegistry) cancelInFlightLocked(identity, requestID string, now time.Time) (func() bool, bool) {
	record, ok := r.sessions[identity]
	if !ok {
		return nil, false
	}
	entry, exists := record.inflight[requestID]
	if !exists {
		return nil, false
	}
	prevStatus := record.state.Status
	record.advanceActiveClockLocked(now)
	delete(record.inflight, requestID)
	if t, found := record.threads[entry.thread]; found {
		t.InFlightTokens = max(t.InFlightTokens-entry.estimate, 0)
		t.InFlightRequests = max(t.InFlightRequests-1, 0)
		t.LastActiveTau = record.activeTau
	}
	if len(record.inflight) == 0 {
		record.activeSince = time.Time{}
	}
	record.syncInflightLocked()
	record.syncThreadsLocked()
	record.state.LastResponseAt = now
	if len(record.inflight) == 0 && record.state.Status == LifecycleStatusRunning {
		setLifecycleStatusLocked(record, LifecycleStatusIdle, now)
	}
	r.syncRecordLocked(record.identity, record)
	r.refreshIdleLocked(record)
	var emitted bool
	if r.eventSink != nil && prevStatus != record.state.Status {
		r.enqueueEventLocked(SessionEvent{
			Type:       EventSessionStatusChanged,
			Reason:     ReasonRequestCanceled,
			Timestamp:  now,
			SessionID:  record.identity,
			PrevStatus: prevStatus,
			CurrStatus: record.state.Status,
			Snapshot:   snapshotRecordLocked(record, now),
		})
		emitted = true
	}
	return entry.stopCancel, emitted
}

func (r *SessionStateRegistry) detachPendingForSessionLocked(identity, requestID string) *sessionRecord {
	if requestID == "" {
		return nil
	}
	record, ok := r.pending[requestID]
	if !ok || record.identity != identity {
		return nil
	}
	delete(r.pending, requestID)
	record.state.PendingRequests--
	return record
}

// pendingChangedLocked publishes a new PendingRequests or LastSeenAt to
// request-path and endpoint-view readers and refreshes the record's idle list
// entry. The binding and token accounting are unchanged, so it does not need
// syncRecordLocked.
func (r *SessionStateRegistry) pendingChangedLocked(record *sessionRecord) {
	record.publishLocked()
	if record.bucket != nil {
		record.bucket.cached.Store(nil)
	}
	r.refreshIdleLocked(record)
}

// detachPendingLocked ends the pending state of requestID and returns its
// record, or nil for an empty, unknown or already released ID. The record is
// left off the idle list; the caller calls pendingChangedLocked once the
// request's own counters are settled, so a record whose request moves straight
// to dispatch never lands on the list between the two counts.
func (r *SessionStateRegistry) detachPendingLocked(requestID string) *sessionRecord {
	if requestID == "" {
		return nil
	}
	record, ok := r.pending[requestID]
	if !ok {
		return nil
	}
	delete(r.pending, requestID)
	record.state.PendingRequests--
	return record
}

// AdvanceActiveClocks advances the active-time clock of sessions with in-flight
// turns up to now and prunes finished subagent threads that fell outside
// DefaultThreadWorkingSetWindow.
func (r *SessionStateRegistry) AdvanceActiveClocks(now time.Time) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, record := range r.sessions {
		if len(record.inflight) == 0 {
			continue
		}
		record.advanceActiveClockLocked(now)
		record.syncThreadsLocked()
		r.syncRecordLocked(record.identity, record)
	}
}

// EvictIdle removes sessions whose latest request or response is older than
// ttl. Sessions with pending or in-flight requests are retained until those
// requests are abandoned or end.
func (r *SessionStateRegistry) EvictIdle(now time.Time, ttl time.Duration) {
	if ttl <= 0 {
		return
	}

	r.mu.Lock()
	defer r.mu.Unlock()
	for _, record := range r.sessions {
		if len(record.inflight) > 0 {
			record.advanceActiveClockLocked(now)
			record.syncThreadsLocked()
			r.syncRecordLocked(record.identity, record)
			continue
		}
		if record.state.PendingRequests > 0 {
			continue
		}
		lastActive := record.state.LastSeenAt
		if record.state.LastResponseAt.After(lastActive) {
			lastActive = record.state.LastResponseAt
		}
		if now.Sub(lastActive) > ttl {
			r.removeLocked(record)
		}
	}
}

// refreshIdleLocked moves an idle session to the front of the idle list and
// takes a session with a pending or in-flight request off it, so the bound
// never evicts a session a request still refers to.
func (r *SessionStateRegistry) refreshIdleLocked(record *sessionRecord) {
	// With no bound, nothing reads the idle list.
	if r.maxSessions <= 0 {
		return
	}
	if record.state.PendingRequests > 0 || record.state.InFlightRequests > 0 {
		if record.idleElem != nil {
			r.idle.Remove(record.idleElem)
			record.idleElem = nil
		}
		return
	}
	if record.idleElem != nil {
		r.idle.MoveToFront(record.idleElem)
		return
	}
	record.idleElem = r.idle.PushFront(record)
}

func (r *SessionStateRegistry) removeLocked(record *sessionRecord) {
	if record.idleElem != nil {
		r.idle.Remove(record.idleElem)
		record.idleElem = nil
	}
	record.state.Endpoint = ""
	r.syncRecordLocked(record.identity, record)
	delete(r.sessions, record.identity)
}

func (r *SessionStateRegistry) ensureBucketLocked(endpoint string) *endpointBucket {
	if r.byEndpoint == nil {
		r.byEndpoint = make(map[string]*endpointBucket)
	}
	if bucket := r.byEndpoint[endpoint]; bucket != nil {
		return bucket
	}
	bucket := newEndpointBucket(r, endpoint)
	r.byEndpoint[endpoint] = bucket
	return bucket
}

// syncRecordLocked publishes a changed record and updates endpoint accounting.
// A state change invalidates the record's eviction credit.
func (r *SessionStateRegistry) syncRecordLocked(identity string, record *sessionRecord) {
	record.version++
	record.state.EvictedTokens = 0
	r.accountRecordLocked(identity, record)
}

func (r *SessionStateRegistry) accountRecordLocked(identity string, record *sessionRecord) {
	record.publishLocked()

	var target *endpointBucket
	if record.state.Endpoint != "" {
		target = r.ensureBucketLocked(record.state.Endpoint)
	}

	if old := record.bucket; old != nil && old != target {
		delete(old.records, identity)
		old.byID.Delete(identity)
		old.totalTokens.Add(-record.accountedTokens)
		old.archivedTokens.Add(-record.accountedArchived)
		old.evictedTokens.Add(-record.accountedEvicted)
		old.cached.Store(nil)
		if len(old.records) == 0 && (r.registeredEndpoints == nil || r.registeredEndpoints[old.id] == nil) && r.byEndpoint[old.id] == old {
			old.alive.Store(false)
			old.summary.Store(nil)
			delete(r.byEndpoint, old.id)
		}
		record.bucket = nil
		record.accountedTokens = 0
		record.accountedArchived = 0
		record.accountedEvicted = 0
	}

	if target == nil {
		return
	}

	if record.bucket == nil {
		if target.records == nil {
			target.records = make(map[string]*sessionRecord)
		}
		target.records[identity] = record
		target.byID.Store(identity, record)
		record.bucket = target
	}

	newTokens := record.state.ContextSize()
	if newTokens != record.accountedTokens {
		target.totalTokens.Add(newTokens - record.accountedTokens)
		record.accountedTokens = newTokens
	}
	var newArchived, newEvicted int64
	if record.state.Status == LifecycleStatusArchived && record.state.InFlightRequests == 0 {
		newArchived = newTokens
	} else {
		newEvicted = min(max(record.state.EvictedTokens, 0), newTokens)
	}
	if newArchived != record.accountedArchived {
		target.archivedTokens.Add(newArchived - record.accountedArchived)
		record.accountedArchived = newArchived
	}
	if newEvicted != record.accountedEvicted {
		target.evictedTokens.Add(newEvicted - record.accountedEvicted)
		record.accountedEvicted = newEvicted
	}
	target.cached.Store(nil)
}

func (r *SessionStateRegistry) getOrCreate(identity string, now time.Time) *sessionRecord {
	if r.sessions == nil {
		r.sessions = make(map[string]*sessionRecord)
	}
	if record, exists := r.sessions[identity]; exists {
		return record
	}
	// At the bound, idle sessions are evicted, least recently active first.
	// When every tracked session has a pending or in-flight request, the new
	// session is added above the bound.
	for r.maxSessions > 0 && len(r.sessions) >= r.maxSessions {
		oldest := r.idle.Back()
		if oldest == nil {
			break
		}
		r.removeLocked(oldest.Value.(*sessionRecord))
	}
	record := &sessionRecord{
		identity: identity,
		state: SessionState{
			SessionID:         identity,
			LastSeenAt:        now,
			Status:            LifecycleStatusNew,
			LastStateChangeAt: now,
		},
		firstSeenAt: now,
	}
	record.publishLocked()
	r.sessions[identity] = record
	return record
}
