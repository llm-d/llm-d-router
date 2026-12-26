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

// sessionClass ranks a waiting session for admission. Lower dispatches
// first.
type sessionClass int

const (
	// classAdmitted is a session already admitted to a pod: bound to it,
	// with a turn in flight or accepted by the model server, not paused. Its
	// footprint is already counted and finishing its trajectory is what
	// frees capacity, so its turns always dispatch.
	classAdmitted sessionClass = iota
	// classPaused gave its room to another session's turn: its next turn
	// must fit its own pod again, or another pod with resumeOnOtherPod, but
	// it outranks never-admitted sessions.
	classPaused
	// classNew is not admitted to any pod: it never dispatched, the model
	// server rejected every turn it dispatched, or its pod left the pool.
	// Admitted only when a pod has room.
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

// session is one agent trajectory, identified by its agent-identity session id.
// All fields are guarded by sessionManager.mu.
type session struct {
	endpoint *endpointState
	// committedTokens is usage.total_tokens of the last completed turn.
	committedTokens int64
	// inflightTokens is the sum of the estimates of the session's turns in
	// flight.
	inflightTokens int64
	lastActivity   time.Time
	lastResponseAt time.Time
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

// size is the session's KV footprint in tokens. Each turn resends the whole
// history, so the committed total and the in-flight estimates cover the same
// KV and the larger one is taken.
func (s *session) size() float64 {
	if f := float64(s.inflightTokens); f > float64(s.committedTokens) {
		return f
	}
	return float64(s.committedTokens)
}

// class ranks the session for admission. The order of the checks matters: a
// session whose pod left the pool re-enters as new even if it was paused.
// A zero size means no turn is in flight and none was accepted.
func (s *session) class() sessionClass {
	if s.endpoint == nil || s.size() == 0 {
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
	return s.committedTokens > 0 && !s.paused && !now.Before(s.reservedUntil) && s.inflightTokens == 0 &&
		now.Sub(s.lastResponseAt) >= m.idleGracePeriod
}

func (m *sessionManager) sessionQueuedLocked(id string, queued map[string]bool) bool {
	return m.pendingBySession[id] > 0 || queued[id]
}

// idleSessionsLocked returns the endpoint's sessions whose room can be
// reclaimed. Sessions with a turn queued are skipped: they are about to be
// active.
func (m *sessionManager) idleSessionsLocked(p *endpointState, now time.Time, queued map[string]bool) []*session {
	var idle []*session
	for id, s := range p.sessions {
		if m.reclaimableLocked(s, now) && !m.sessionQueuedLocked(id, queued) {
			idle = append(idle, s)
		}
	}
	return idle
}

func (m *sessionManager) reclaimableTokensLocked(p *endpointState, now time.Time, queued map[string]bool) float64 {
	var total float64
	for id, s := range p.sessions {
		if m.reclaimableLocked(s, now) && !m.sessionQueuedLocked(id, queued) {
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
	// pendingByReq maps the RequestID of a request between RequestHeader and
	// PreRequest or RequestAbandoned to its session id; pendingBySession
	// counts those entries per session.
	pendingByReq     map[string]string
	pendingBySession map[string]int

	ttl time.Duration
	// idleGracePeriod is how long a session keeps its room after its last response.
	idleGracePeriod time.Duration
}

func newSessionManager(cfg Config) *sessionManager {
	return &sessionManager{
		sessions:         make(map[string]*session),
		endpoints:        make(map[string]*endpointState),
		pendingByReq:     make(map[string]string),
		pendingBySession: make(map[string]int),
		ttl:              2 * max(cfg.ForceAdmitTimeout.Duration, defaultForceAdmitTimeout),
		idleGracePeriod:  cfg.IdleGracePeriod.Duration,
	}
}

func (m *sessionManager) recordPending(sessionID, requestID string) {
	if sessionID == "" || requestID == "" {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.releasePendingLocked(requestID)
	m.pendingByReq[requestID] = sessionID
	m.pendingBySession[sessionID]++
}

func (m *sessionManager) releasePending(requestID string) {
	if requestID == "" {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.releasePendingLocked(requestID)
}

func (m *sessionManager) releasePendingLocked(requestID string) {
	if requestID == "" {
		return
	}
	id, ok := m.pendingByReq[requestID]
	if !ok {
		return
	}
	delete(m.pendingByReq, requestID)
	if n := m.pendingBySession[id] - 1; n > 0 {
		m.pendingBySession[id] = n
	} else {
		delete(m.pendingBySession, id)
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

// sweep drops sessions that hold no KV once their reservation expires,
// sessions with no turn in flight or pending that have been idle past the
// TTL, and empty endpoints not seen for endpointStaleAfter.
func (m *sessionManager) sweep(now time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for id, s := range m.sessions {
		// Keep live reservations: a session Pick admitted holds no KV until
		// PreRequest charges its turn.
		if now.Before(s.reservedUntil) {
			continue
		}
		// A session that holds no KV is dropped even with a turn queued, so
		// that turn is placed like a session never seen.
		if s.size() == 0 {
			m.removeLocked(id)
			continue
		}
		if s.inflightTokens > 0 || m.pendingBySession[id] > 0 {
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
