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
	"slices"
	"time"

	"k8s.io/apimachinery/pkg/util/sets"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

// SessionStateProducerType is the plugin type registered with the framework.
const SessionStateProducerType = "session-state-producer"

var (
	// SessionStateDataKey identifies session history published on the request
	// attribute store. The default producer is the session-state-producer.
	SessionStateDataKey = plugin.NewDataKey("SessionStateDataKey", SessionStateProducerType)

	// EndpointSessionsDataKey identifies the snapshot of sessions bound to an
	// endpoint published on each endpoint attribute map. The default producer is
	// the session-state-producer.
	EndpointSessionsDataKey = plugin.NewDataKey("EndpointSessionsDataKey", SessionStateProducerType)

	// EndpointSessionSummaryDataKey identifies the periodically refreshed,
	// block-deduplicated session rollup published on each endpoint attribute map
	// as a DynamicAttribute. The default producer is the session-state-producer.
	EndpointSessionSummaryDataKey = plugin.NewDataKey("EndpointSessionSummaryDataKey", SessionStateProducerType)
)

// LifecycleStatus describes the lifecycle phase of a session derived from
// dispatched turns and completed responses.
type LifecycleStatus string

const (
	// LifecycleStatusNew marks a session observed before any turn has been dispatched.
	LifecycleStatusNew LifecycleStatus = "new"
	// LifecycleStatusRunning marks a session with at least one in-flight turn.
	LifecycleStatusRunning LifecycleStatus = "running"
	// LifecycleStatusActing marks a quiescent session whose last settled turn
	// completed naturally and requested a client-side tool call.
	LifecycleStatusActing LifecycleStatus = "acting"
	// LifecycleStatusIdle marks a quiescent session not waiting on a tool call.
	LifecycleStatusIdle LifecycleStatus = "idle"
	// LifecycleStatusArchived marks a session whose cached state has been archived.
	LifecycleStatusArchived LifecycleStatus = "archived"
)

// ResponseSignal carries end-of-stream response facts used to derive lifecycle status.
type ResponseSignal struct {
	FinishReason string
	HasToolCalls bool
	// ErrorStatus reports a 4xx or 5xx model-server status. A rejected turn
	// without usage allocated no KV, so it commits no footprint.
	ErrorStatus bool
}

// isToolCall reports whether the response handed off to client-side tool execution.
func (s ResponseSignal) isToolCall() bool {
	if s.HasToolCalls {
		return true
	}
	switch s.FinishReason {
	case reqcommon.FinishReasonToolCalls, reqcommon.FinishReasonFunctionCall, reqcommon.StopReasonToolUse:
		return true
	default:
		return false
	}
}

const (
	// DefaultThreadWorkingSetWindow is the session active-time window T over
	// which an idle thread stays in a session's active working set A_T(t).
	// Active time advances only while at least one turn of the session is in
	// flight, freezing during human think-time while aging out finished
	// short-lived subagents as sibling threads continue executing.
	DefaultThreadWorkingSetWindow = 3 * time.Minute

	// MaxThreadsPerSession bounds per-session tracked threads against
	// unbounded client-supplied thread identifiers. Threads with a request in
	// flight are kept above the bound until they settle.
	MaxThreadsPerSession = 64

	// MaxThreadIDBytes bounds client-supplied thread identifiers before they
	// are stored as per-session map keys.
	MaxThreadIDBytes = 256
)

// ThreadFootprint tracks the committed and in-flight KV token footprint of
// one conversation thread (main agent or subagent) within a session.
type ThreadFootprint struct {
	CommittedTokens  int64
	InFlightTokens   int64
	InFlightRequests int
	LastActiveTau    time.Duration
}

// Size returns the thread's estimated KV footprint in tokens. Within one thread,
// each turn resends that thread's history, so committed and in-flight tokens
// overlap and the larger value is taken.
func (t ThreadFootprint) Size() int64 {
	return max(t.CommittedTokens, t.InFlightTokens)
}

// NormalizeThreadID returns threadID when non-empty and within
// MaxThreadIDBytes, otherwise falling back to sessionID.
func NormalizeThreadID(threadID, sessionID string) string {
	if threadID == "" || len(threadID) > MaxThreadIDBytes {
		return sessionID
	}
	return threadID
}

// SessionState is the session history visible to a request. The producer
// publishes it from RequestHeader, so flow-control and scheduling plugins read
// the latest counters, endpoint binding, and token totals while the request waits.
type SessionState struct {
	SessionID          string
	TurnsTaken         int64
	Duration           time.Duration
	LastSeenAt         time.Time
	LastResponseAt     time.Time
	InFlightRequests   int64
	InFlightRequestIDs []string
	// PendingRequests counts requests observed at RequestHeader that are not
	// yet dispatched or abandoned, such as requests waiting in any flow-control
	// queue or priority band.
	PendingRequests        int64
	CompletedRequests      int64
	TotalInputTokens       int64
	TotalOutputTokens      int64
	TotalCachedTokens      int64
	Endpoint               string
	ContextTokens          int64
	InFlightTokens         int64
	WorkingSetTokens       int64
	Threads                map[string]ThreadFootprint
	ActiveClock            time.Duration
	ActiveSince            time.Time
	Status                 LifecycleStatus
	LastStateChangeAt      time.Time
	LastFinishReason       string
	LastTurnHadToolCall    bool
	PromptBlockHashes      attrprefix.PromptBlockHashes
	PromptHashesThread     string
	LastCompletionTokens   int64
	LastCompletionEndpoint string
	VisitedEndpoints       []string
	EvictedTokens          int64
}

// ContextSize returns the session's KV working-set footprint in tokens:
// sum_{a in A_T(t) U A_running(t)} max(c_a, i_a(t)) across active threads,
// falling back to max(ContextTokens, InFlightTokens) for unthreaded snapshots.
func (s SessionState) ContextSize() int64 {
	if s.WorkingSetTokens > 0 {
		return max(s.WorkingSetTokens, max(s.ContextTokens, s.InFlightTokens))
	}
	return max(s.ContextTokens, s.InFlightTokens)
}

// WorkingSetSizeAfterCharge projects the session's working-set footprint in
// tokens after adding an in-flight turn of estimate tokens on threadID at now.
// Within a thread, committed and in-flight tokens overlap (max); across
// active threads in A_T(t) U A_running(t), distinct trajectories coexist (sum).
func (s SessionState) WorkingSetSizeAfterCharge(threadID string, estimate int64, now time.Time) int64 {
	est := max(estimate, 0)
	thread := NormalizeThreadID(threadID, s.SessionID)
	if len(s.Threads) == 0 {
		// Threads is nil while the root session thread is the only one tracked.
		if thread == s.SessionID {
			return max(s.ContextTokens, s.InFlightTokens+est)
		}
		return s.ContextSize() + est
	}
	tau := s.ActiveClock
	if s.InFlightRequests > 0 && !s.ActiveSince.IsZero() {
		if d := now.Sub(s.ActiveSince); d > 0 {
			tau += d
		}
	}

	var total int64
	if cur, ok := s.Threads[thread]; ok &&
		(cur.InFlightRequests > 0 || len(s.Threads) == 1 || tau-cur.LastActiveTau <= DefaultThreadWorkingSetWindow) {
		total = max(cur.CommittedTokens, cur.InFlightTokens+est)
	} else {
		total = est
	}

	type idleEntry struct {
		id  string
		tau time.Duration
		sz  int64
	}
	var idle []idleEntry
	activeOthers := 0
	for tid, t := range s.Threads {
		if tid == thread {
			continue
		}
		if t.InFlightRequests > 0 {
			total += t.Size()
			activeOthers++
			continue
		}
		if tau-t.LastActiveTau > DefaultThreadWorkingSetWindow {
			continue
		}
		total += t.Size()
		if len(s.Threads) >= MaxThreadsPerSession {
			idle = append(idle, idleEntry{id: tid, tau: t.LastActiveTau, sz: t.Size()})
		}
	}

	for 1+activeOthers+len(idle) > MaxThreadsPerSession && len(idle) > 0 {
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
	return total
}

// siblingThreadTokens returns the working-set tokens of active threads other
// than PromptHashesThread. A prefix peek covers only the hashed thread's
// blocks, so these tokens are credited on the bound endpoint alongside it.
func (s *SessionState) siblingThreadTokens() int64 {
	if len(s.Threads) == 0 {
		return 0
	}
	hashed, ok := s.Threads[NormalizeThreadID(s.PromptHashesThread, s.SessionID)]
	if !ok {
		return 0
	}
	return max(s.WorkingSetTokens-hashed.Size(), 0)
}

// EstimatePromptTokens converts a raw request size in bytes to a prompt token
// estimate, returning at least 1 token.
func EstimatePromptTokens(requestSizeBytes int) int64 {
	return max(int64(max(requestSizeBytes, 0)/fwkrequest.BytesPerToken), 1)
}

// EndpointSessions is a read-only view of sessions currently bound to an
// endpoint, published as an endpoint attribute under EndpointSessionsDataKey.
type EndpointSessions struct {
	bucket *endpointBucket
	static []SessionState
}

// NewEndpointSessions builds an EndpointSessions view over a copy of sessions.
func NewEndpointSessions(sessions []SessionState) EndpointSessions {
	if len(sessions) == 0 {
		return EndpointSessions{}
	}
	return EndpointSessions{static: slices.Clone(sessions)}
}

// Clone returns an EndpointSessions value safe for independent storage.
func (s EndpointSessions) Clone() fwkdl.Cloneable {
	if s.bucket != nil {
		return s
	}
	if len(s.static) == 0 {
		return EndpointSessions{}
	}
	return EndpointSessions{static: slices.Clone(s.static)}
}

// TotalContextTokens returns the sum of ContextSize() across sessions currently
// bound to the endpoint.
func (s EndpointSessions) TotalContextTokens() int64 {
	if s.bucket != nil {
		if !s.bucket.alive.Load() {
			return 0
		}
		return s.bucket.totalTokens.Load()
	}
	var total int64
	for i := range s.static {
		total += s.static[i].ContextSize()
	}
	return total
}

// ArchivedTokens returns the part of TotalContextTokens held by archived
// sessions with no turn in flight, which consumers may treat as free capacity.
func (s EndpointSessions) ArchivedTokens() int64 {
	if s.bucket != nil {
		if !s.bucket.alive.Load() {
			return 0
		}
		return s.bucket.archivedTokens.Load()
	}
	var total int64
	for i := range s.static {
		if s.static[i].Status == LifecycleStatusArchived && s.static[i].InFlightRequests == 0 {
			total += s.static[i].ContextSize()
		}
	}
	return total
}

// EvictedTokens returns the part of TotalContextTokens that quiescent sessions
// no longer hold on the endpoint according to the issuing prefix producer, as
// of the last summary refresh. It never covers archived or changed sessions.
func (s EndpointSessions) EvictedTokens() int64 {
	if s.bucket != nil {
		if !s.bucket.alive.Load() {
			return 0
		}
		return s.bucket.evictedTokens.Load()
	}
	var total int64
	for i := range s.static {
		if s.static[i].Status != LifecycleStatusArchived || s.static[i].InFlightRequests > 0 {
			total += min(max(s.static[i].EvictedTokens, 0), s.static[i].ContextSize())
		}
	}
	return total
}

// Session returns the current SessionState of id if bound to this endpoint.
func (s EndpointSessions) Session(id string) (SessionState, bool) {
	if id == "" {
		return SessionState{}, false
	}
	if s.bucket != nil {
		return s.bucket.session(id)
	}
	for i := range s.static {
		if s.static[i].SessionID == id {
			return s.static[i], true
		}
	}
	return SessionState{}, false
}

// Sessions returns a read-only slice of sessions currently bound to the
// endpoint; Duration and LastSeenAt reflect when the snapshot was populated.
// Callers must not mutate the returned slice.
func (s EndpointSessions) Sessions() []SessionState {
	if s.bucket != nil {
		return s.bucket.sessions()
	}
	return s.static
}

type attributePeeker interface {
	Peek(plugin.DataKey) (fwkdl.Cloneable, bool)
}

// ReadSessionState returns the SessionState published by the default producer
// on the request attribute store, or the zero value and false if absent.
func ReadSessionState(r *fwksched.InferenceRequest) (SessionState, bool) {
	return fwksched.ReadRequestAttribute[SessionState](r, SessionStateDataKey)
}

// EndpointSessionSummary is a precomputed, block-deduplicated per-endpoint
// rollup of session KV residency broken down by lifecycle status. It is
// refreshed off the dispatch goroutine and published as a DynamicAttribute so
// fairness pickers read it in O(1) without scanning sessions.
type EndpointSessionSummary struct {
	Sessions       sets.Set[string]
	ActingTokens   int64
	IdleTokens     int64
	ArchivedTokens int64
	RefreshedAt    time.Time
}

// Clone implements datalayer.Cloneable.
func (s *EndpointSessionSummary) Clone() fwkdl.Cloneable {
	if s == nil {
		return nil
	}
	var sessions sets.Set[string]
	if len(s.Sessions) > 0 {
		sessions = s.Sessions.Clone()
	}
	return &EndpointSessionSummary{
		Sessions:       sessions,
		ActingTokens:   s.ActingTokens,
		IdleTokens:     s.IdleTokens,
		ArchivedTokens: s.ArchivedTokens,
		RefreshedAt:    s.RefreshedAt,
	}
}

// PeekEndpointSessions returns the read-only EndpointSessions view published by
// the default producer on ep without cloning, or the zero value and false if absent.
func PeekEndpointSessions(ep fwkdl.Endpoint) (EndpointSessions, bool) {
	if ep == nil {
		return EndpointSessions{}, false
	}
	attrs := ep.GetAttributes()
	if attrs == nil {
		return EndpointSessions{}, false
	}
	var (
		raw fwkdl.Cloneable
		ok  bool
	)
	if peeker, isPeeker := attrs.(attributePeeker); isPeeker {
		raw, ok = peeker.Peek(EndpointSessionsDataKey)
	} else {
		raw, ok = attrs.Get(EndpointSessionsDataKey)
	}
	if !ok {
		return EndpointSessions{}, false
	}
	view, ok := raw.(EndpointSessions)
	return view, ok
}

// PeekEndpointSessionSummary returns the latest EndpointSessionSummary snapshot
// published by the default producer on ep without cloning, or (nil, false)
// before the first refresh or after endpoint removal. Callers must not mutate
// the returned summary or its Sessions set.
func PeekEndpointSessionSummary(ep fwkdl.Endpoint) (*EndpointSessionSummary, bool) {
	return PeekEndpointSessionSummaryForKey(ep, EndpointSessionSummaryDataKey)
}

// PeekEndpointSessionSummaryForKey returns the latest EndpointSessionSummary
// snapshot published under key on ep without cloning, or (nil, false) before
// the first refresh or after endpoint removal. Callers must not mutate the
// returned summary or its Sessions set.
func PeekEndpointSessionSummaryForKey(ep fwkdl.Endpoint, key plugin.DataKey) (*EndpointSessionSummary, bool) {
	if ep == nil {
		return nil, false
	}
	attrs := ep.GetAttributes()
	if attrs == nil {
		return nil, false
	}
	var (
		raw fwkdl.Cloneable
		ok  bool
	)
	if peeker, isPeeker := attrs.(attributePeeker); isPeeker {
		raw, ok = peeker.Peek(key)
	} else {
		raw, ok = attrs.Get(key)
	}
	if !ok {
		return nil, false
	}
	summary, ok := raw.(*EndpointSessionSummary)
	if !ok || summary == nil {
		return nil, false
	}
	return summary, true
}
