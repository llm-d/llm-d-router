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

package sessionstate

import "time"

// SessionEventReason identifies why a session lifecycle or footprint transition
// occurred.
type SessionEventReason string

const (
	// ReasonRequestDispatched marks a synchronous transition caused by PreRequest dispatch.
	ReasonRequestDispatched SessionEventReason = "RequestDispatched"
	// ReasonResponseCompleted marks a synchronous transition caused by EndOfStream settlement.
	ReasonResponseCompleted SessionEventReason = "ResponseCompleted"
	// ReasonRequestCanceled marks a synchronous transition caused by request cancellation or abandonment.
	ReasonRequestCanceled SessionEventReason = "RequestCanceled"
	// ReasonToolCallTimeout marks an asynchronous Acting -> Idle timeout transition.
	ReasonToolCallTimeout SessionEventReason = "ToolCallTimeout"
	// ReasonInactivityTimeout marks an asynchronous Idle -> Archived inactivity transition.
	ReasonInactivityTimeout SessionEventReason = "InactivityTimeout"
	// ReasonHarnessArchived marks an out-of-band archival requested by an agent harness or operator.
	ReasonHarnessArchived SessionEventReason = "HarnessArchived"
	// ReasonLoadRebalance marks an eager out-of-band KV footprint transfer between endpoints.
	ReasonLoadRebalance SessionEventReason = "LoadRebalance"
	// ReasonLazyMigration marks a lazy out-of-band KV footprint prefetch to a target endpoint.
	ReasonLazyMigration SessionEventReason = "LazyMigration"
	// ReasonEndpointRemoved marks session unbinding caused by endpoint deletion.
	ReasonEndpointRemoved SessionEventReason = "EndpointRemoved"
)

// IsLegalControlTransition reports whether an asynchronous control write may
// move a quiescent session from expected to next.
func IsLegalControlTransition(expected, next LifecycleStatus) bool {
	switch expected {
	case LifecycleStatusActing:
		return next == LifecycleStatusIdle || next == LifecycleStatusArchived
	case LifecycleStatusIdle:
		return next == LifecycleStatusArchived
	default:
		return false
	}
}

// SessionWriter exposes compare-and-swap control writes on session state.
// Every mutation checks under the registry lock that no turn is in flight or
// pending and that the expected preconditions hold. Missing sessions (or
// invalid keys/inputs) return (SessionState{}, false) with an empty SessionID;
// precondition or CAS failures on an existing session return
// (currentState, false) with a non-empty SessionID.
type SessionWriter interface {
	// TransitionStatus atomically transitions a quiescent session from
	// expectedStatus to newStatus when the transition is legal, the session is
	// currently in expectedStatus, and no turn is pending or in flight. Returns
	// (SessionState{}, false) when identity is empty or the session is not
	// found, (currentState, false) when preconditions fail, and
	// (updatedState, true) on success.
	TransitionStatus(
		identity string,
		expectedStatus LifecycleStatus,
		newStatus LifecycleStatus,
		reason SessionEventReason,
	) (SessionState, bool)

	// Archive atomically transitions a quiescent Acting or Idle session to
	// LifecycleStatusArchived when no turn is pending or in flight. Returns
	// (SessionState{}, false) when identity is empty or the session is not
	// found, (currentState, false) when preconditions fail, and
	// (updatedState, true) on success.
	Archive(identity string) (SessionState, bool)

	// TransferEndpointFootprint atomically records an out-of-band KV footprint
	// transfer for a quiescent session (no turn pending or in flight) from
	// sourceEndpoint to targetEndpoint, adding targetEndpoint to
	// VisitedEndpoints and optionally removing sourceEndpoint when removeSource
	// is true (updating LastCompletionEndpoint as well when it pointed to
	// sourceEndpoint). Returns (SessionState{}, false) when inputs are invalid
	// or the session is not found, (currentState, false) when preconditions
	// fail, and (updatedState, true) on success.
	TransferEndpointFootprint(
		identity string,
		sourceEndpoint string,
		targetEndpoint string,
		removeSource bool,
		reason SessionEventReason,
	) (SessionState, bool)
}

// SessionControlAPI combines SessionWriter with snapshot iteration helpers for
// asynchronous control loops.
type SessionControlAPI interface {
	SessionWriter

	// ForEachSession iterates over a point-in-time snapshot of all tracked
	// sessions without holding the registry lock during fn. Returning false
	// stops iteration early.
	ForEachSession(fn func(identity string, state SessionState) bool)

	// ForEachEndpointSession iterates over a point-in-time snapshot of sessions
	// currently present on endpointID without holding the registry lock during
	// fn. Returning false stops iteration early.
	ForEachEndpointSession(endpointID string, fn func(identity string, state SessionState) bool)
}

var (
	_ SessionWriter     = (*SessionStateRegistry)(nil)
	_ SessionControlAPI = (*SessionStateRegistry)(nil)
	_ SessionWriter     = (*Producer)(nil)
	_ SessionControlAPI = (*Producer)(nil)
)

type sessionSnapshotEntry struct {
	identity    string
	state       SessionState
	firstSeenAt time.Time
}

// ForEachSession iterates over a point-in-time snapshot of all tracked sessions
// without holding the registry lock while invoking fn.
func (r *SessionStateRegistry) ForEachSession(fn func(identity string, state SessionState) bool) {
	if fn == nil {
		return
	}
	r.mu.Lock()
	// record.state slices are replaced rather than mutated in place, so copying
	// the value struct under r.mu and deep-cloning slices after unlocking is safe.
	entries := make([]sessionSnapshotEntry, 0, len(r.sessions))
	for identity, record := range r.sessions {
		entries = append(entries, sessionSnapshotEntry{
			identity:    identity,
			state:       record.state,
			firstSeenAt: record.firstSeenAt,
		})
	}
	r.mu.Unlock()
	if len(entries) == 0 {
		return
	}

	now := r.clockNow()
	for i := range entries {
		state := cloneSessionState(entries[i].state)
		state.Duration = max(now.Sub(entries[i].firstSeenAt), 0)
		if !fn(entries[i].identity, state) {
			return
		}
	}
}

// ForEachEndpointSession iterates over a point-in-time snapshot of sessions
// bound to or having visited endpointID without holding the registry lock while
// invoking fn.
func (r *SessionStateRegistry) ForEachEndpointSession(endpointID string, fn func(identity string, state SessionState) bool) {
	if endpointID == "" || fn == nil {
		return
	}
	r.mu.Lock()
	var entries []sessionSnapshotEntry
	for identity, record := range r.sessions {
		if record.state.Endpoint != endpointID {
			if _, visited := record.visitedEndpoints[endpointID]; !visited {
				continue
			}
		}
		entries = append(entries, sessionSnapshotEntry{
			identity:    identity,
			state:       record.state,
			firstSeenAt: record.firstSeenAt,
		})
	}
	r.mu.Unlock()
	if len(entries) == 0 {
		return
	}

	now := r.clockNow()
	for i := range entries {
		state := cloneSessionState(entries[i].state)
		state.Duration = max(now.Sub(entries[i].firstSeenAt), 0)
		if !fn(entries[i].identity, state) {
			return
		}
	}
}

// TransitionStatus atomically moves the session from expectedStatus to newStatus when
// the transition is legal, the session currently has expectedStatus, and no
// turn is pending or in flight.
func (r *SessionStateRegistry) TransitionStatus(
	identity string,
	expectedStatus LifecycleStatus,
	newStatus LifecycleStatus,
	reason SessionEventReason,
) (SessionState, bool) {
	if identity == "" {
		return SessionState{}, false
	}
	now := r.clockNow()
	r.mu.Lock()

	record, exists := r.sessions[identity]
	if !exists {
		r.mu.Unlock()
		return SessionState{}, false
	}
	if !IsLegalControlTransition(expectedStatus, newStatus) ||
		record.state.PendingRequests > 0 ||
		len(record.inflight) > 0 ||
		record.state.InFlightRequests > 0 ||
		record.state.Status != expectedStatus {
		state := snapshotRecordLocked(record, now)
		r.mu.Unlock()
		return state, false
	}

	setLifecycleStatusLocked(record, newStatus, now)
	r.syncRecordLocked(identity, record)
	state := snapshotRecordLocked(record, now)
	var emitted bool
	if r.eventSink != nil {
		r.enqueueEventLocked(SessionEvent{
			Type:       EventSessionStatusChanged,
			Reason:     reason,
			Timestamp:  now,
			SessionID:  identity,
			PrevStatus: expectedStatus,
			CurrStatus: newStatus,
			Snapshot:   cloneSessionState(state),
		})
		emitted = true
	}
	r.mu.Unlock()
	if emitted {
		r.flushEvents()
	}
	return state, true
}

// Archive atomically transitions a quiescent Acting or Idle session to
// LifecycleStatusArchived.
func (r *SessionStateRegistry) Archive(identity string) (SessionState, bool) {
	if identity == "" {
		return SessionState{}, false
	}
	now := r.clockNow()
	r.mu.Lock()

	record, exists := r.sessions[identity]
	if !exists {
		r.mu.Unlock()
		return SessionState{}, false
	}
	prevStatus := record.state.Status
	if record.state.PendingRequests > 0 ||
		len(record.inflight) > 0 ||
		record.state.InFlightRequests > 0 ||
		!IsLegalControlTransition(prevStatus, LifecycleStatusArchived) {
		state := snapshotRecordLocked(record, now)
		r.mu.Unlock()
		return state, false
	}

	setLifecycleStatusLocked(record, LifecycleStatusArchived, now)
	r.syncRecordLocked(identity, record)
	state := snapshotRecordLocked(record, now)
	var emitted bool
	if r.eventSink != nil {
		r.enqueueEventLocked(SessionEvent{
			Type:       EventSessionStatusChanged,
			Reason:     ReasonHarnessArchived,
			Timestamp:  now,
			SessionID:  identity,
			PrevStatus: prevStatus,
			CurrStatus: LifecycleStatusArchived,
			Snapshot:   cloneSessionState(state),
		})
		emitted = true
	}
	r.mu.Unlock()
	if emitted {
		r.flushEvents()
	}
	return state, true
}

// TransferEndpointFootprint atomically records an out-of-band KV footprint
// transfer from sourceEndpoint to targetEndpoint for a quiescent session.
func (r *SessionStateRegistry) TransferEndpointFootprint(
	identity string,
	sourceEndpoint string,
	targetEndpoint string,
	removeSource bool,
	reason SessionEventReason,
) (SessionState, bool) {
	if identity == "" || sourceEndpoint == "" || targetEndpoint == "" || sourceEndpoint == targetEndpoint {
		return SessionState{}, false
	}
	now := r.clockNow()
	r.mu.Lock()

	record, exists := r.sessions[identity]
	if !exists {
		r.mu.Unlock()
		return SessionState{}, false
	}
	if record.state.PendingRequests > 0 ||
		len(record.inflight) > 0 ||
		record.state.InFlightRequests > 0 ||
		record.state.Status == LifecycleStatusRunning {
		state := snapshotRecordLocked(record, now)
		r.mu.Unlock()
		return state, false
	}
	_, visitedSource := record.visitedEndpoints[sourceEndpoint]
	if record.state.Endpoint != sourceEndpoint && !visitedSource {
		state := snapshotRecordLocked(record, now)
		r.mu.Unlock()
		return state, false
	}
	if r.registeredEndpoints != nil && r.registeredEndpoints[targetEndpoint] == nil {
		state := snapshotRecordLocked(record, now)
		r.mu.Unlock()
		return state, false
	}

	if record.visitedEndpoints == nil {
		record.visitedEndpoints = make(map[string]struct{})
	}
	record.visitedEndpoints[targetEndpoint] = struct{}{}
	if removeSource {
		delete(record.visitedEndpoints, sourceEndpoint)
		if record.state.Endpoint == sourceEndpoint || record.state.Endpoint == "" {
			record.state.Endpoint = targetEndpoint
		}
		if record.state.LastCompletionEndpoint == sourceEndpoint {
			record.state.LastCompletionEndpoint = targetEndpoint
		}
	} else {
		record.visitedEndpoints[sourceEndpoint] = struct{}{}
		if record.state.Endpoint == "" {
			record.state.Endpoint = targetEndpoint
		}
	}
	record.syncVisitedEndpointsLocked()
	r.syncRecordLocked(identity, record)
	state := snapshotRecordLocked(record, now)
	var emitted bool
	if r.eventSink != nil {
		r.enqueueEventLocked(SessionEvent{
			Type:           EventSessionFootprintTransferred,
			Reason:         reason,
			Timestamp:      now,
			SessionID:      identity,
			PrevStatus:     state.Status,
			CurrStatus:     state.Status,
			SourceEndpoint: sourceEndpoint,
			TargetEndpoint: targetEndpoint,
			Snapshot:       cloneSessionState(state),
		})
		emitted = true
	}
	r.mu.Unlock()
	if emitted {
		r.flushEvents()
	}
	return state, true
}

// ForEachSession delegates to the producer's session registry.
func (p *Producer) ForEachSession(fn func(identity string, state SessionState) bool) {
	p.registry.ForEachSession(fn)
}

// ForEachEndpointSession delegates to the producer's session registry.
func (p *Producer) ForEachEndpointSession(endpointID string, fn func(identity string, state SessionState) bool) {
	p.registry.ForEachEndpointSession(endpointID, fn)
}

// TransitionStatus delegates to the producer's session registry.
func (p *Producer) TransitionStatus(
	identity string,
	expectedStatus LifecycleStatus,
	newStatus LifecycleStatus,
	reason SessionEventReason,
) (SessionState, bool) {
	return p.registry.TransitionStatus(identity, expectedStatus, newStatus, reason)
}

// Archive delegates to the producer's session registry.
func (p *Producer) Archive(identity string) (SessionState, bool) {
	return p.registry.Archive(identity)
}

// TransferEndpointFootprint delegates to the producer's session registry.
func (p *Producer) TransferEndpointFootprint(
	identity string,
	sourceEndpoint string,
	targetEndpoint string,
	removeSource bool,
	reason SessionEventReason,
) (SessionState, bool) {
	return p.registry.TransferEndpointFootprint(identity, sourceEndpoint, targetEndpoint, removeSource, reason)
}
