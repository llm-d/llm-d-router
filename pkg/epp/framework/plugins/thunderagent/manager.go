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

package thunderagent

import (
	"sort"
	"sync"
	"time"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
)

// endpointStaleAfter drops a pod entry that holds no sessions and has not been
// seen for this long.
const endpointStaleAfter = 5 * time.Second

// reservationTTL bounds an admission reservation whose session never reached
// PreRequest, such as a request cancelled between dispatch and binding.
// Counting a cancelled request as occupancy would be phantom load.
const reservationTTL = 5 * time.Second

// threadWorkingSetWindow is the session active-time window T over which an idle
// thread remains in the session's active working set A_T(t). Active time
// advances only while at least one turn of the session is in flight, freezing
// during human think-time while aging out finished short-lived subagents as
// other threads continue executing.
const threadWorkingSetWindow = 3 * time.Minute

// maxThreadsPerSession bounds per-session tracked threads against unbounded
// client-supplied thread identifiers.
const maxThreadsPerSession = 64

// sessionClass ranks a waiting session for admission. Lower dispatches
// first.
type sessionClass int

const (
	// classAdmitted is a session already admitted to a pod: bound to it,
	// at least one turn dispatched, not paused. Its footprint is already
	// counted and finishing its trajectory is what frees capacity, so its
	// turns always dispatch.
	classAdmitted sessionClass = iota
	// classPaused gave its room to another session's turn: its next turn
	// must fit its own pod again, but it outranks never-admitted sessions.
	classPaused
	// classNew is not admitted to any pod: it never dispatched, or its pod
	// left the pool. Admitted only when a pod has room.
	classNew
)

func (c sessionClass) String() string {
	switch c {
	case classAdmitted:
		return "admitted"
	case classPaused:
		return "paused"
	default:
		return "new"
	}
}

// threadState tracks one conversation thread (main agent or subagent) within a
// session. Guarded by sessionManager.mu.
type threadState struct {
	committedTokens int64
	inflightTokens  int64
	inflightCount   int
	lastActiveTau   time.Duration
}

func (t *threadState) size() int64 {
	return max(t.committedTokens, t.inflightTokens)
}

// session is one agent program, identified by its agent-identity session id,
// containing one or more concurrent or sequential subagent threads.
// All fields are guarded by sessionManager.mu.
type session struct {
	endpoint *endpointState
	// committedTokens is the sum of committedTokens across threads in the
	// active working set (or a single thread's total in unit-test fixtures).
	committedTokens int64
	// inflightTokens is the sum of the estimates of the session's turns in
	// flight across all threads.
	inflightTokens int64
	// workingSetTokens is sum_{a in A_T(t) U A_running(t)} max(c_a, i_a).
	workingSetTokens int64
	inflightCount    int
	// activeTau is the session's cumulative active clock tau_s(t), which
	// advances only while inflightCount > 0.
	activeTau      time.Duration
	activeSince    time.Time
	threads        map[string]*threadState
	lastActivity   time.Time
	lastResponseAt time.Time
	turnCount      int64
	// paused is set when Pick reclaims the session's room for another turn:
	// the session stops counting against its endpoint, and its next turn
	// must pass the fit check again before it dispatches.
	paused bool
	// Until reservedUntil, a session whose turn Pick has dispatched but
	// PreRequest has not yet charged counts reservedTokens against its
	// endpoint.
	reservedTokens float64
	reservedUntil  time.Time
}

func (s *session) activeTauAtLocked(now time.Time) time.Duration {
	tau := s.activeTau
	if s.inflightCount > 0 && !s.activeSince.IsZero() {
		if d := now.Sub(s.activeSince); d > 0 {
			tau += d
		}
	}
	return tau
}

// advanceActiveClockLocked updates tau_s(t) up to now if at least one turn is
// currently in flight.
func (s *session) advanceActiveClockLocked(now time.Time) {
	if s.inflightCount > 0 && !s.activeSince.IsZero() {
		s.activeTau = s.activeTauAtLocked(now)
		s.activeSince = now
	}
}

func (s *session) ensureThreadLocked(id string) *threadState {
	if s.threads == nil {
		s.threads = make(map[string]*threadState)
	}
	if t, ok := s.threads[id]; ok {
		return t
	}
	s.pruneThreadsLocked()
	s.trimIdleThreadsLocked(maxThreadsPerSession - 1)
	t := &threadState{}
	s.threads[id] = t
	return t
}

// trimIdleThreadsLocked evicts oldest idle threads until at most limit entries
// remain or every remaining entry has a turn in flight.
func (s *session) trimIdleThreadsLocked(limit int) {
	for len(s.threads) > limit {
		var victimID string
		var victim *threadState
		for tid, t := range s.threads {
			if t.inflightCount > 0 {
				continue
			}
			if victim == nil || t.lastActiveTau < victim.lastActiveTau ||
				(t.lastActiveTau == victim.lastActiveTau && tid < victimID) {
				victimID = tid
				victim = t
			}
		}
		if victim == nil {
			break
		}
		delete(s.threads, victimID)
	}
}

// pruneThreadsLocked drops idle threads that have fallen outside the active
// working-set window A_T(t) = {a : tau_s(t) - tau_s(t_a) <= T} and restores the
// per-session thread cap once concurrent bursts settle, retaining at least one
// thread while the session remains alive.
func (s *session) pruneThreadsLocked() {
	for tid, t := range s.threads {
		if len(s.threads) <= 1 {
			break
		}
		if t.inflightCount == 0 && s.activeTau-t.lastActiveTau > threadWorkingSetWindow {
			delete(s.threads, tid)
		}
	}
	s.trimIdleThreadsLocked(maxThreadsPerSession)
}

// sizeAfterChargeLocked returns the working-set footprint s.size() will report
// once chargeTurnLocked charges estimate tokens to thread at now.
func (s *session) sizeAfterChargeLocked(thread string, estimate int64, now time.Time) float64 {
	if len(s.threads) == 0 {
		return float64(max(s.committedTokens, s.inflightTokens+estimate))
	}
	tau := s.activeTauAtLocked(now)
	var total int64
	if cur, ok := s.threads[thread]; ok &&
		(cur.inflightCount > 0 || len(s.threads) == 1 || tau-cur.lastActiveTau <= threadWorkingSetWindow) {
		total = max(cur.committedTokens, cur.inflightTokens+estimate)
	} else {
		total = estimate
	}

	type idleEntry struct {
		id  string
		tau time.Duration
		sz  int64
	}
	var idle []idleEntry
	activeOthers := 0
	for tid, t := range s.threads {
		if tid == thread {
			continue
		}
		if t.inflightCount > 0 {
			total += t.size()
			activeOthers++
			continue
		}
		if tau-t.lastActiveTau > threadWorkingSetWindow {
			continue
		}
		total += t.size()
		if len(s.threads) >= maxThreadsPerSession {
			idle = append(idle, idleEntry{id: tid, tau: t.lastActiveTau, sz: t.size()})
		}
	}

	for 1+activeOthers+len(idle) > maxThreadsPerSession && len(idle) > 0 {
		oldest := 0
		for i := 1; i < len(idle); i++ {
			if idle[i].tau < idle[oldest].tau ||
				(idle[i].tau == idle[oldest].tau && idle[i].id < idle[oldest].id) {
				oldest = i
			}
		}
		total -= idle[oldest].sz
		idle[oldest] = idle[len(idle)-1]
		idle = idle[:len(idle)-1]
	}
	return float64(total)
}

func (s *session) syncWorkingSetLocked() {
	s.pruneThreadsLocked()
	var committed, inflight, workingSet int64
	for _, t := range s.threads {
		committed += t.committedTokens
		inflight += t.inflightTokens
		workingSet += t.size()
	}
	s.committedTokens = committed
	s.inflightTokens = inflight
	s.workingSetTokens = workingSet
}

func (s *session) chargeTurnLocked(thread string, estimate int64, now time.Time) {
	s.advanceActiveClockLocked(now)
	s.pruneThreadsLocked()
	if s.inflightCount == 0 {
		s.activeSince = now
	}
	t := s.ensureThreadLocked(thread)
	t.inflightTokens += estimate
	t.inflightCount++
	t.lastActiveTau = s.activeTau
	s.inflightCount++
	s.turnCount++
	s.lastActivity = now
	s.syncWorkingSetLocked()
}

func (s *session) settleTurnLocked(thread string, estimate, reportedTotal int64, now time.Time) {
	s.advanceActiveClockLocked(now)
	if t, ok := s.threads[thread]; ok {
		t.inflightTokens = max(t.inflightTokens-estimate, 0)
		t.inflightCount = max(t.inflightCount-1, 0)
		switch {
		case reportedTotal > 0:
			t.committedTokens = reportedTotal
		case estimate > t.committedTokens:
			t.committedTokens = estimate
		}
		t.lastActiveTau = s.activeTau
	}
	s.inflightCount = max(s.inflightCount-1, 0)
	if s.inflightCount == 0 {
		s.activeSince = time.Time{}
	}
	s.lastResponseAt = now
	s.lastActivity = now
	s.syncWorkingSetLocked()
}

// size is the session's KV working-set footprint in tokens:
// F_s(t) = sum_{a in A_T(t) U A_running(t)} max(c_a, i_a(t)).
// Within each thread, a new turn resends the thread's history so committed and
// in-flight tokens overlap (max); across active threads in the session, distinct
// trajectories coexist on the pod (sum).
func (s *session) size() float64 {
	if len(s.threads) > 0 {
		return float64(s.workingSetTokens)
	}
	return float64(max(s.committedTokens, s.inflightTokens))
}

// class ranks the session for admission. The order of the checks matters: a
// session whose pod left the pool re-enters as new even if it was paused.
func (s *session) class() sessionClass {
	if s.endpoint == nil || s.turnCount == 0 {
		return classNew
	}
	if s.paused {
		return classPaused
	}
	return classAdmitted
}

// footprint is the accounting rule: an unexpired reservation counts its
// reserved size, a paused session counts nothing, everything else counts
// its full footprint.
func (s *session) footprint(now time.Time) float64 {
	switch {
	case now.Before(s.reservedUntil):
		return s.reservedTokens
	case s.paused:
		return 0
	}
	return s.size()
}

// endpointState is the plugin's own record of one endpoint.
type endpointState struct {
	id       string
	capacity float64
	// sessions are the sessions bound to this pod.
	sessions map[string]*session
	// updatedAt is the last time this pod was seen.
	updatedAt time.Time
}

// occupancy is the endpoint's working set under the accounting rule.
func (p *endpointState) occupancy(now time.Time) float64 {
	var total float64
	for _, s := range p.sessions {
		total += s.footprint(now)
	}
	return total
}

// reclaimableLocked reports whether the session's room can be taken for
// another turn: it is admitted and counted in full, has no turn in flight,
// and has been idle for at least idleGracePeriod since its last response.
func (m *sessionManager) reclaimableLocked(s *session, now time.Time) bool {
	return s.turnCount > 0 && !s.paused && !now.Before(s.reservedUntil) && s.inflightTokens == 0 &&
		now.Sub(s.lastResponseAt) >= m.idleGracePeriod
}

// idleSessionsLocked returns the endpoint's sessions whose room can be
// reclaimed. Sessions with a turn queued are skipped: they are about to be
// active.
func (m *sessionManager) idleSessionsLocked(p *endpointState, now time.Time, queued map[string]bool) []*session {
	var idle []*session
	for id, s := range p.sessions {
		if m.reclaimableLocked(s, now) && !queued[id] {
			idle = append(idle, s)
		}
	}
	return idle
}

func (m *sessionManager) reclaimableTokensLocked(p *endpointState, now time.Time, queued map[string]bool) float64 {
	var total float64
	for id, s := range p.sessions {
		if m.reclaimableLocked(s, now) && !queued[id] {
			total += s.size()
		}
	}
	return total
}

// reclaimLocked pauses the endpoint's reclaimable sessions, longest idle
// first, until room covers need, and returns how many it paused.
func (m *sessionManager) reclaimLocked(p *endpointState, now time.Time, queued map[string]bool, room, need float64) int {
	if room >= need {
		return 0
	}
	idle := m.idleSessionsLocked(p, now, queued)
	sort.Slice(idle, func(i, j int) bool { return idle[i].lastResponseAt.Before(idle[j].lastResponseAt) })
	paused := 0
	for _, s := range idle {
		if room >= need {
			break
		}
		s.paused = true
		room += s.size()
		paused++
	}
	return paused
}

// sessionManager is the ledger shared by all of the thunder agent plugin's hooks.
type sessionManager struct {
	// mu guards everything below, including all session and endpointState
	// fields. The Locked suffix and the session / endpointState helpers all
	// assume the caller holds it.
	mu        sync.Mutex
	sessions  map[string]*session
	endpoints map[string]*endpointState

	ttl time.Duration
	// idleGracePeriod is how long a session keeps its room after its last response.
	idleGracePeriod time.Duration
}

func newSessionManager(cfg Config) *sessionManager {
	return &sessionManager{
		sessions:        make(map[string]*session),
		endpoints:       make(map[string]*endpointState),
		ttl:             2 * max(cfg.ForceAdmitTimeout.Duration, defaultForceAdmitTimeout),
		idleGracePeriod: cfg.IdleGracePeriod.Duration,
	}
}

// ensureEndpointLocked returns the ledger entry for an endpoint, creating
// it on first sight and refreshing its capacity.
func (m *sessionManager) ensureEndpointLocked(id string, capacity float64, now time.Time) *endpointState {
	p, ok := m.endpoints[id]
	if !ok {
		p = &endpointState{id: id, sessions: make(map[string]*session)}
		m.endpoints[id] = p
	}
	p.capacity = capacity
	p.updatedAt = now
	return p
}

// bindLocked returns the session for id bound to the given endpoint,
// creating the session on first sight and moving it if it was bound
// elsewhere.
func (m *sessionManager) bindLocked(id string, ep *endpointState) *session {
	s, ok := m.sessions[id]
	if !ok {
		s = &session{}
		m.sessions[id] = s
	}
	if s.endpoint != ep {
		if s.endpoint != nil {
			delete(s.endpoint.sessions, id)
		}
		s.endpoint = ep
		ep.sessions[id] = s
	}
	return s
}

// removeLocked drops a session from the ledger and from its endpoint.
func (m *sessionManager) removeLocked(id string) {
	s, ok := m.sessions[id]
	if !ok {
		return
	}
	if s.endpoint != nil {
		delete(s.endpoint.sessions, id)
	}
	delete(m.sessions, id)
}

// estimateTokens converts a request body size to a token estimate. The body
// also holds the JSON envelope, tool schemas and images, so the estimate is
// above the prompt token count.
// TODO(#3221): use the request's token count once it is available before flow
// control.
func estimateTokens(sizeBytes int) int64 {
	if sizeBytes <= 0 {
		return 0
	}
	return int64(sizeBytes / fwkrequest.BytesPerToken)
}

// gaugeSnapshot is the ledger state the metrics collector reports.
type gaugeSnapshot struct {
	endpoints             map[string]endpointGauge
	running, idle, paused int
}

type endpointGauge struct {
	workingSet float64
	capacity   float64
}

// sweep drops sessions with no turn in flight that have been idle past the
// TTL, and empty endpoints not seen for endpointStaleAfter.
func (m *sessionManager) sweep(now time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for id, s := range m.sessions {
		// Keep live reservations: a session Pick admitted has no activity yet,
		// so once its reservation expires unconfirmed the TTL below drops it.
		if now.Before(s.reservedUntil) {
			continue
		}
		if s.inflightTokens > 0 {
			s.advanceActiveClockLocked(now)
			s.syncWorkingSetLocked()
			continue
		}
		if now.Sub(s.lastActivity) <= m.ttl {
			continue
		}
		m.removeLocked(id)
	}
	for id, p := range m.endpoints {
		if len(p.sessions) == 0 && now.Sub(p.updatedAt) > endpointStaleAfter {
			delete(m.endpoints, id)
		}
	}
}

// removeEndpoint drops an endpoint that left the pool. Its sessions are
// unbound and keep their footprint, so their next turn binds them to the pod
// that serves it.
func (m *sessionManager) removeEndpoint(id string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	p, ok := m.endpoints[id]
	if !ok {
		return
	}
	for _, s := range p.sessions {
		s.endpoint = nil
		s.paused = false
	}
	delete(m.endpoints, id)
}

// snapshot returns the values to report.
func (m *sessionManager) snapshot(now time.Time) gaugeSnapshot {
	m.mu.Lock()
	defer m.mu.Unlock()

	snap := gaugeSnapshot{endpoints: make(map[string]endpointGauge, len(m.endpoints))}
	for _, s := range m.sessions {
		switch {
		case s.paused:
			snap.paused++
		case s.inflightTokens > 0:
			snap.running++
		default:
			snap.idle++
		}
	}
	for id, p := range m.endpoints {
		snap.endpoints[id] = endpointGauge{workingSet: p.occupancy(now), capacity: p.capacity}
	}
	return snap
}
