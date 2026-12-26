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
	"slices"
	"strings"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/sessionstate"
)

// reservationTTL caps how long Pick's room reservation holds between Pick
// and PreRequest so a cancelled request cannot hold pod capacity indefinitely.
const reservationTTL = 5 * time.Second

type sessionClass int

const (
	classAdmitted sessionClass = iota
	classPaused
	classNew
)

func (c sessionClass) String() string {
	switch c {
	case classAdmitted:
		return "admitted"
	case classPaused:
		return "paused"
	case classNew:
		return "new"
	default:
		return "unknown"
	}
}

// localSession holds ThunderAgent's policy overlays (pause state and
// short-lived dispatch reservations) on top of session-state-producer's facts.
type localSession struct {
	endpointHint     string
	paused           bool
	pausedAtTurns    int64
	reservedEndpoint string
	reservedTokens   float64
	reservedInflight float64
	reservedUntil    time.Time
	reservedAtTurns  int64
	reservedUnbound  bool
}

func (l *localSession) pausedLive(state sessionstate.SessionState) bool {
	return l != nil && l.paused && state.Endpoint != "" && state.TurnsTaken == l.pausedAtTurns
}

func (l *localSession) reservationLive(state sessionstate.SessionState, now time.Time) bool {
	return l != nil && !l.reservedUntil.IsZero() && now.Before(l.reservedUntil) && state.TurnsTaken == l.reservedAtTurns
}

func (l *localSession) clearPause() {
	l.paused = false
	l.pausedAtTurns = 0
}

func (l *localSession) clearReservation() {
	l.reservedEndpoint = ""
	l.reservedTokens = 0
	l.reservedInflight = 0
	l.reservedUntil = time.Time{}
	l.reservedAtTurns = 0
	l.reservedUnbound = false
}

func (l *localSession) empty() bool {
	return !l.paused && l.reservedUntil.IsZero()
}

type resolvedSession struct {
	state    sessionstate.SessionState
	hasState bool
	isBound  bool
}

// endpointView is one pod's admission projection built under a.mu from a
// podSnapshot plus the local pause and reservation overlays.
type endpointView struct {
	id       string
	capacity float64
	load     float64
	room     float64
	spare    float64
	hasAttr  bool
	view     sessionstate.EndpointSessions
	victims  []sessionstate.SessionState
}

// podSnapshot holds one pod's session facts read before a.mu is taken, so Pick
// holds the lock for O(pods + |local| + |candidates|) work without scanning a
// pod's sessions or taking the registry lock.
type podSnapshot struct {
	id       string
	ep       fwkdl.Endpoint
	capacity float64
	view     sessionstate.EndpointSessions
	hasAttr  bool
	// base is the pod's active working set in O(1): TotalContextTokens minus
	// ArchivedTokens and EvictedTokens.
	base float64
	// spareRaw and victims cover sessions reclaimable before local overlays
	// and queued turns are applied; victims are oldest-response first.
	scanned  bool
	spareRaw float64
	victims  []sessionstate.SessionState
}

func (a *ThunderAgent) ensureLocalLocked(id string) *localSession {
	l, ok := a.local[id]
	if !ok {
		l = &localSession{}
		a.local[id] = l
	}
	return l
}

// boundSessionLocked looks up key on hintEndpoint first in O(1), falling back to
// per-endpoint lookups when hintEndpoint is empty or stale.
func (a *ThunderAgent) boundSessionLocked(id, hintEndpoint string) (sessionstate.SessionState, bool) {
	if id == "" {
		return sessionstate.SessionState{}, false
	}
	if hintEndpoint != "" {
		if entry := a.endpoints[hintEndpoint]; entry != nil {
			if view, ok := sessionstate.PeekEndpointSessions(entry.ep); ok {
				if s, ok := view.Session(id); ok {
					return s, true
				}
			}
		}
	}
	for epID, entry := range a.endpoints {
		if epID == hintEndpoint {
			continue
		}
		if view, ok := sessionstate.PeekEndpointSessions(entry.ep); ok {
			if s, ok := view.Session(id); ok {
				return s, true
			}
		}
	}
	return sessionstate.SessionState{}, false
}

func (a *ThunderAgent) localStateLocked(id string, l *localSession, candByID map[string]*candidate) resolvedSession {
	hint := ""
	if l != nil {
		hint = l.endpointHint
		if hint == "" {
			hint = l.reservedEndpoint
		}
	}
	var (
		candState sessionstate.SessionState
		hasCand   bool
	)
	if c := candByID[id]; c != nil && c.hasState {
		candState, hasCand = c.state, true
	}
	if hint == "" && hasCand {
		hint = candState.Endpoint
	}
	if s, ok := a.boundSessionLocked(id, hint); ok {
		return resolvedSession{state: s, hasState: true, isBound: true}
	}
	if hasCand {
		return resolvedSession{state: candState, hasState: true}
	}
	if l != nil && l.reservedUnbound {
		return resolvedSession{
			state:    sessionstate.SessionState{SessionID: id, TurnsTaken: l.reservedAtTurns},
			hasState: true,
		}
	}
	return resolvedSession{}
}

func (a *ThunderAgent) refreshOneLocked(id string, l *localSession, res resolvedSession, checkPool bool, now time.Time) bool {
	if l == nil {
		return false
	}
	boundLive := res.hasState && res.state.Endpoint != "" && (!checkPool || (res.isBound && a.endpoints[res.state.Endpoint] != nil))
	resumed := false
	if l.paused {
		switch {
		case !boundLive || res.state.Status == sessionstate.LifecycleStatusArchived:
			// An archived session holds no room, so there is nothing left to pause.
			l.clearPause()
		case res.state.TurnsTaken > l.pausedAtTurns:
			l.clearPause()
			l.endpointHint = res.state.Endpoint
			resumed = true
		}
	}
	if !l.reservedUntil.IsZero() {
		stillReserved := now.Before(l.reservedUntil) &&
			res.hasState &&
			res.state.TurnsTaken == l.reservedAtTurns &&
			(l.reservedUnbound || (boundLive && res.state.Endpoint == l.reservedEndpoint)) &&
			(!checkPool || a.endpoints[l.reservedEndpoint] != nil)
		if !stillReserved {
			l.clearReservation()
		}
	}
	if l.empty() {
		delete(a.local, id)
	} else if boundLive {
		l.endpointHint = res.state.Endpoint
	}
	return resumed
}

func (a *ThunderAgent) pruneExpiredLocalLocked(now time.Time) {
	for id, l := range a.local {
		if !l.reservedUntil.IsZero() && !now.Before(l.reservedUntil) {
			l.clearReservation()
		}
		if l.empty() {
			delete(a.local, id)
		}
	}
}

func (a *ThunderAgent) refreshLocalLocked(candByID map[string]*candidate, now time.Time) int {
	if len(a.local) == 0 {
		return 0
	}
	resumed := 0
	for id, l := range a.local {
		res := a.localStateLocked(id, l, candByID)
		if a.refreshOneLocked(id, l, res, true, now) {
			resumed++
		}
	}
	return resumed
}

// sessionFootprint is the room a session holds on its bound pod, in the same
// units the registry rolls up per endpoint: its working set, less the tokens
// the prefix index no longer holds for it. An archived session holds none.
func sessionFootprint(s sessionstate.SessionState) float64 {
	if s.Status == sessionstate.LifecycleStatusArchived && s.InFlightRequests == 0 {
		return 0
	}
	return float64(max(s.ContextSize()-max(s.EvictedTokens, 0), 0))
}

// baseLoad is the pod's active working set in O(1) from the registry's
// incrementally maintained endpoint rollup. It equals the sum of
// sessionFootprint over the sessions bound to the pod.
func baseLoad(view sessionstate.EndpointSessions) float64 {
	return float64(max(view.TotalContextTokens()-view.ArchivedTokens()-view.EvictedTokens(), 0))
}

// rawReclaimable reports whether s could give up its room, before local
// overlays and queued turns are considered.
func (a *ThunderAgent) rawReclaimable(s sessionstate.SessionState, now time.Time) bool {
	return s.TurnsTaken > 0 && s.InFlightRequests == 0 && s.PendingRequests == 0 && s.ContextSize() > 0 &&
		s.Status != sessionstate.LifecycleStatusArchived &&
		now.Sub(s.LastResponseAt) >= a.idleGracePeriod
}

// endpointSnapshotsLocked copies the tracked endpoints so their session facts
// can be read after a.mu is released.
func (a *ThunderAgent) endpointSnapshotsLocked() []podSnapshot {
	snaps := make([]podSnapshot, 0, len(a.endpoints))
	for id, entry := range a.endpoints {
		snaps = append(snaps, podSnapshot{id: id, ep: entry.ep, capacity: entry.capacity})
	}
	return snaps
}

// readPodSnapshots fills each snapshot's O(1) base load, and scans the
// sessions of the pods scan selects for reclaimable room. It runs without
// a.mu.
func (a *ThunderAgent) readPodSnapshots(snaps []podSnapshot, now time.Time, scan func(id string) bool) {
	for i := range snaps {
		ps := &snaps[i]
		ps.view, ps.hasAttr = sessionstate.PeekEndpointSessions(ps.ep)
		if !ps.hasAttr {
			continue
		}
		ps.base = baseLoad(ps.view)
		if scan == nil || !scan(ps.id) {
			continue
		}
		ps.scanned = true
		for _, s := range ps.view.Sessions() {
			if a.rawReclaimable(s, now) && sessionFootprint(s) > 0 {
				ps.spareRaw += sessionFootprint(s)
				ps.victims = append(ps.victims, s)
			}
		}
		slices.SortFunc(ps.victims, func(x, y sessionstate.SessionState) int {
			if cmp := x.LastResponseAt.Compare(y.LastResponseAt); cmp != 0 {
				return cmp
			}
			return strings.Compare(x.SessionID, y.SessionID)
		})
	}
}

func (a *ThunderAgent) sessionLoadDeltaLocked(res resolvedSession, l *localSession, now time.Time) (boundDelta, reservedLoad float64) {
	if res.isBound {
		boundDelta = a.footprintLocked(res.state, l, now) - sessionFootprint(res.state)
	}
	if res.hasState && l.reservationLive(res.state, now) && (!res.isBound || res.state.Endpoint != l.reservedEndpoint) {
		reservedLoad = l.reservedTokens
	}
	return boundDelta, reservedLoad
}

// buildPoolViewsLocked projects the snapshotted pods in
// O(pods + |local| + |candidates|): the O(1) base load plus local overlays,
// and the pre-scanned reclaimable room less sessions that are paused,
// reserved, or queued.
func (a *ThunderAgent) buildPoolViewsLocked(now time.Time, candByID map[string]*candidate, snaps []podSnapshot) map[string]*endpointView {
	if len(snaps) == 0 {
		return nil
	}
	backing := make([]endpointView, 0, len(snaps))
	pods := make(map[string]*endpointView, len(snaps))
	for i := range snaps {
		ps := &snaps[i]
		entry := a.endpoints[ps.id]
		if entry == nil || entry.ep != ps.ep {
			continue
		}
		backing = append(backing, endpointView{
			id:       ps.id,
			capacity: entry.capacity,
			load:     ps.base,
			spare:    ps.spareRaw,
			hasAttr:  ps.hasAttr,
			view:     ps.view,
			victims:  ps.victims,
		})
		pods[ps.id] = &backing[len(backing)-1]
	}

	unreclaimable := func(state sessionstate.SessionState) {
		if pv := pods[state.Endpoint]; pv != nil && a.rawReclaimable(state, now) {
			pv.spare -= sessionFootprint(state)
		}
	}
	for id, l := range a.local {
		res := a.localStateLocked(id, l, candByID)
		boundDelta, reservedLoad := a.sessionLoadDeltaLocked(res, l, now)
		if boundDelta != 0 {
			if pv := pods[res.state.Endpoint]; pv != nil {
				pv.load += boundDelta
			}
		}
		if reservedLoad != 0 {
			if pv := pods[l.reservedEndpoint]; pv != nil {
				pv.load += reservedLoad
			}
		}
		if res.isBound && (l.pausedLive(res.state) || l.reservationLive(res.state, now) || candByID[id] != nil) {
			unreclaimable(res.state)
		}
	}
	for id, c := range candByID {
		if a.local[id] == nil && c.isBound {
			unreclaimable(c.state)
		}
	}

	for _, pv := range pods {
		pv.load = max(pv.load, 0)
		pv.spare = max(pv.spare, 0)
		pv.room = a.roomLocked(pv)
	}
	return pods
}

func (a *ThunderAgent) footprintLocked(state sessionstate.SessionState, l *localSession, now time.Time) float64 {
	fp := sessionFootprint(state)
	if l.reservationLive(state, now) && l.reservedEndpoint == state.Endpoint {
		return max(fp, l.reservedTokens)
	}
	if l.pausedLive(state) {
		return 0
	}
	return fp
}

func (a *ThunderAgent) reclaimableLocked(state sessionstate.SessionState, l *localSession, now time.Time, queued map[string]*candidate) bool {
	id := state.SessionID
	if queued[id] != nil {
		return false
	}
	if !a.rawReclaimable(state, now) {
		return false
	}
	return !l.pausedLive(state) && !l.reservationLive(state, now)
}

// reclaimLocked pauses the pod's pre-scanned victims, oldest response first,
// until need fits. Session state changes without a.mu, so a victim that has
// since dispatched, or has a turn waiting in any queue, is skipped.
func (a *ThunderAgent) reclaimLocked(pv *endpointView, now time.Time, queued map[string]*candidate, need float64) int {
	room := a.roomLocked(pv)
	if need <= room || !pv.hasAttr {
		return 0
	}
	deficit := need - room

	paused := 0
	for _, v := range pv.victims {
		if deficit <= 0 {
			break
		}
		id := v.SessionID
		live, ok := pv.view.Session(id)
		if !ok || live.TurnsTaken != v.TurnsTaken || !a.reclaimableLocked(live, a.local[id], now, queued) {
			continue
		}
		l := a.ensureLocalLocked(id)
		fp := sessionFootprint(v)
		l.endpointHint = pv.id
		l.paused = true
		l.pausedAtTurns = v.TurnsTaken
		pv.load -= fp
		pv.room += fp
		pv.spare = max(pv.spare-fp, 0)
		deficit -= fp
		paused++
	}
	return paused
}

func (a *ThunderAgent) deleteEndpointLocked(id string) {
	delete(a.endpoints, id)
	delete(a.prefillSeen, id)
	for sid, l := range a.local {
		if l.endpointHint == id {
			l.clearPause()
			l.endpointHint = ""
		}
		if l.reservedEndpoint == id {
			l.clearReservation()
		}
		if l.empty() {
			delete(a.local, sid)
		}
	}
}

type ledgerSnapshot struct {
	running   int
	idle      int
	paused    int
	endpoints map[string]endpointSnapshot
}

type endpointSnapshot struct {
	workingSet float64
	capacity   float64
}

// snapshot computes metrics and debug state without mutating policy overlays.
// Per-session counts are read before a.mu is taken.
func (a *ThunderAgent) snapshot() ledgerSnapshot {
	a.mu.Lock()
	now := a.clock.Now()
	snaps := make([]podSnapshot, 0, len(a.endpoints))
	for id, entry := range a.endpoints {
		if now.Sub(entry.updatedAt) > endpointStaleAfter {
			continue
		}
		snaps = append(snaps, podSnapshot{id: id, ep: entry.ep, capacity: entry.capacity})
	}
	a.mu.Unlock()

	snap := ledgerSnapshot{
		endpoints: make(map[string]endpointSnapshot, len(snaps)),
	}
	a.readPodSnapshots(snaps, now, nil)
	loads := make(map[string]float64, len(snaps))
	for i := range snaps {
		ps := &snaps[i]
		loads[ps.id] = ps.base
		if !ps.hasAttr {
			continue
		}
		for _, s := range ps.view.Sessions() {
			switch {
			case s.InFlightRequests > 0:
				snap.running++
			case s.Status != sessionstate.LifecycleStatusArchived:
				snap.idle++
			}
		}
	}

	a.mu.Lock()
	for id, l := range a.local {
		res := a.localStateLocked(id, l, nil)
		if _, live := loads[res.state.Endpoint]; res.isBound && live && l.pausedLive(res.state) &&
			res.state.InFlightRequests == 0 && res.state.Status != sessionstate.LifecycleStatusArchived {
			snap.idle--
			snap.paused++
		}
		boundDelta, reservedLoad := a.sessionLoadDeltaLocked(res, l, now)
		if _, live := loads[res.state.Endpoint]; live {
			loads[res.state.Endpoint] += boundDelta
		}
		if _, live := loads[l.reservedEndpoint]; live {
			loads[l.reservedEndpoint] += reservedLoad
		}
	}
	a.mu.Unlock()
	// Sessions can start a turn or leave between the two reads above.
	snap.idle = max(snap.idle, 0)

	for i := range snaps {
		snap.endpoints[snaps[i].id] = endpointSnapshot{
			workingSet: max(loads[snaps[i].id], 0),
			capacity:   snaps[i].capacity,
		}
	}
	return snap
}
