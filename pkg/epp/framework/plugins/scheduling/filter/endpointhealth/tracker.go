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

package endpointhealth

import (
	"slices"
	"sync"
	"time"

	"github.com/go-logr/logr"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// pendingRequest tracks when an endpoint began waiting to produce output for a
// request, along with any paired prefill endpoint ID for stall ejection logs.
type pendingRequest struct {
	dispatchedAt time.Time
	peer         fwkdl.ID
}

// stallStrike records a tracked request that terminated silently after waiting
// at least stallDuration while the endpoint made no progress.
type stallStrike struct {
	at   time.Time
	peer fwkdl.ID
}

// responseRun is an endpoint's run of failed responses, in the form other
// plugins read. It is replaced when the run changes and never modified.
type responseRun struct {
	// address is the endpoint's address when the run started.
	address endpointAddress
	status  fwkdl.ResponseStatus
}

// endpointState is the health state of one endpoint.
type endpointState struct {
	// address is the endpoint's address when the state started.
	address endpointAddress
	// pollUnhealthy is the poll health decision of the latest evaluation.
	pollUnhealthy bool
	// responseRun is the endpoint's entry in tracker.responseRuns, nil when its
	// last counted response was no failure. Unlike responseFailures, an ejection
	// neither resets nor freezes it.
	responseRun *responseRun
	// responseFailures counts consecutive failed responses since the last
	// successful response or ejection.
	responseFailures int
	// ejections counts response and stall ejections since the endpoint last
	// showed it works. It scales the next ejection duration.
	ejections int
	// ejectedUntil is when the current ejection ends. Zero when the endpoint
	// is not ejected.
	ejectedUntil time.Time
	// ejectionReason is the reason of the latest ejection. It outlives the
	// ejection, so the backoff can tell what the endpoint has to show to reset
	// it, and is cleared with the backoff.
	ejectionReason string

	// lastProgress is when the endpoint last returned response body bytes
	// of a successful response. Zero until it does.
	lastProgress time.Time
	// pending maps the ID of each request tracked on the endpoint, and whose
	// response has not ended, to its wait start and optional paired prefill
	// endpoint. It is cleared when the endpoint is readmitted, so the requests
	// that waited before cannot stall-eject it again on their own.
	pending map[string]pendingRequest
	// silentStalls holds bounded, timestamped strikes (capped at
	// stallMinRequests) for tracked requests that terminated silently after
	// waiting at least stallDuration while the endpoint made no progress.
	// Strikes expire after 2*stallDuration and are cleared on progress,
	// ejection, or readmission.
	silentStalls []stallStrike
}

func (s *endpointState) clearSilentStalls() {
	s.silentStalls = nil
}

// pruneSilentStalls drops strikes whose age is at least ttl relative to now.
func (s *endpointState) pruneSilentStalls(now time.Time, ttl time.Duration) {
	if len(s.silentStalls) == 0 {
		return
	}
	n := 0
	for _, strike := range s.silentStalls {
		if now.Sub(strike.at) < ttl {
			s.silentStalls[n] = strike
			n++
		}
	}
	clear(s.silentStalls[n:])
	s.silentStalls = s.silentStalls[:n]
}

// stalledPeers returns the sorted distinct paired prefill endpoint IDs from
// aged pending requests and retained silent-stall strikes.
func (s *endpointState) stalledPeers(now time.Time, stallDuration time.Duration) []string {
	var seen map[fwkdl.ID]struct{}
	addPeer := func(peer fwkdl.ID) {
		if peer == (fwkdl.ID{}) {
			return
		}
		if seen == nil {
			seen = make(map[fwkdl.ID]struct{})
		}
		seen[peer] = struct{}{}
	}
	for _, strike := range s.silentStalls {
		addPeer(strike.peer)
	}
	for _, req := range s.pending {
		if now.Sub(req.dispatchedAt) >= stallDuration {
			addPeer(req.peer)
		}
	}
	if len(seen) == 0 {
		return nil
	}
	peers := make([]string, 0, len(seen))
	for peer := range seen {
		peers = append(peers, peer.String())
	}
	slices.Sort(peers)
	return peers
}

func (s *endpointState) ejected() bool {
	return !s.ejectedUntil.IsZero()
}

func (s *endpointState) excluded() bool {
	return s.pollUnhealthy || s.ejected()
}

// resetBackoff forgets the endpoint's past ejections.
func (s *endpointState) resetBackoff() {
	s.ejections = 0
	s.ejectionReason = ""
}

// tracker holds the health state of every endpoint one filter instance has
// seen. The filter and response hooks run concurrently for many requests, so
// all state is guarded by mu. A scheduling cycle or a successful response that
// changes no state only takes the read lock.
type tracker struct {
	cfg        config
	pluginName string

	mu        sync.RWMutex
	endpoints map[fwkdl.ID]*endpointState
	// excluded counts the endpoints whose state is excluded.
	excluded int
	// capUntil is the earliest end of the ejections that filled the ejection
	// cap when ejectionCapReached last counted them, so the cap stays reached
	// until then without a new count. Zero when unknown. An expired
	// ejection and an endpoint that leaves, joins or is recreated reset it.
	capUntil time.Time

	// responseRuns maps the fwkdl.ID of each endpoint with a run of failed
	// responses to its *responseRun. It is written under mu and read without,
	// because with stall health every response body chunk takes mu.
	responseRuns sync.Map
}

func newTracker(cfg config, pluginName string) *tracker {
	return &tracker{
		cfg:        cfg,
		pluginName: pluginName,
		endpoints:  make(map[fwkdl.ID]*endpointState),
	}
}

// pollUnhealthy reports whether a source's failure run is long enough to mark
// the endpoint unhealthy: at least pollFailureThreshold failed polls spanning at
// least pollFailureDuration. Requiring both keeps a single failed poll of a
// source with a long interval, and a burst of fast failures, from marking it.
func (t *tracker) pollUnhealthy(status *fwkdl.PollStatus, now time.Time) bool {
	if t.cfg.pollFailureThreshold == 0 || status == nil {
		return false
	}
	return status.ConsecutiveFailures >= t.cfg.pollFailureThreshold &&
		now.Sub(status.FailingSince) >= t.cfg.pollFailureDuration
}

// filter updates the state of each endpoint from its latest poll status in
// statuses, nil when poll health is disabled, and the passage of time, and
// returns the endpoints that are not excluded, or the endpoints slice itself
// when all of them are healthy already. It takes mu once for all of them,
// because response body chunks take it too.
func (t *tracker) filter(logger logr.Logger, endpoints []fwksched.Endpoint, statuses []*fwkdl.PollStatus,
	now time.Time) []fwksched.Endpoint {
	// Stall health has to look at the pending requests in every cycle.
	if !t.stallEnabled() {
		t.mu.RLock()
		healthy := t.allTrackedAndHealthyLocked(endpoints, statuses, now)
		t.mu.RUnlock()
		if healthy {
			return endpoints
		}
	}
	healthy := make([]fwksched.Endpoint, 0, len(endpoints))
	t.mu.Lock()
	defer t.mu.Unlock()
	for i, endpoint := range endpoints {
		var status *fwkdl.PollStatus
		if statuses != nil {
			status = statuses[i]
		}
		md := endpoint.GetMetadata()
		if !t.evaluate(logger, md.ID, addressOf(md), status, now) {
			healthy = append(healthy, endpoint)
		}
	}
	return healthy
}

// allTrackedAndHealthyLocked reports whether evaluate would change no state and
// exclude no endpoint while stall health is disabled. Callers hold mu for
// reading.
func (t *tracker) allTrackedAndHealthyLocked(endpoints []fwksched.Endpoint, statuses []*fwkdl.PollStatus, now time.Time) bool {
	for i, endpoint := range endpoints {
		md := endpoint.GetMetadata()
		st, ok := t.endpoints[md.ID]
		if !ok || st.address != addressOf(md) || st.excluded() {
			return false
		}
		if statuses != nil && t.pollUnhealthy(statuses[i], now) {
			return false
		}
	}
	return true
}

// evaluate updates the endpoint's state from its latest poll status and the
// passage of time, and reports whether the endpoint is excluded. Callers hold
// mu.
func (t *tracker) evaluate(logger logr.Logger, id fwkdl.ID, address endpointAddress, status *fwkdl.PollStatus, now time.Time) bool {
	st := t.state(id, address)
	wasExcluded := st.excluded()

	if unhealthy := t.pollUnhealthy(status, now); unhealthy != st.pollUnhealthy {
		st.pollUnhealthy = unhealthy
		if unhealthy {
			ejections.WithLabelValues(t.pluginName, reasonPoll).Inc()
			logger.Info("Endpoint metric polls keep failing, marking it unhealthy",
				"endpoint", id, "source", t.cfg.pollSource,
				"consecutiveFailures", status.ConsecutiveFailures, "failingFor", now.Sub(status.FailingSince))
		} else {
			st.pending = nil
			st.clearSilentStalls()
			readmissions.WithLabelValues(t.pluginName, reasonPoll).Inc()
			logger.Info("Endpoint metric polls recovered, clearing its poll unhealthy mark",
				"endpoint", id, "source", t.cfg.pollSource, "excluded", st.ejected())
		}
	}

	if st.ejected() && !now.Before(st.ejectedUntil) {
		st.ejectedUntil = time.Time{}
		t.capUntil = time.Time{}
		st.pending = nil
		st.clearSilentStalls()
		readmissions.WithLabelValues(t.pluginName, st.ejectionReason).Inc()
		logger.Info("Endpoint ejection expired",
			"endpoint", id, "reason", st.ejectionReason, "excluded", st.pollUnhealthy)
	}

	if t.stallEnabled() && !st.excluded() {
		t.evaluateStall(logger, id, st, now)
	}

	t.updateExcluded(wasExcluded, st.excluded())
	return st.excluded()
}

// evaluateStall ejects the endpoint when it has returned no response body
// bytes for stallDuration while at least stallMinRequests requests tracked on
// it since its last readmission have each waited that long (including requests
// that terminated silently after waiting stallDuration within the strike window).
// Callers hold mu.
func (t *tracker) evaluateStall(logger logr.Logger, id fwkdl.ID, st *endpointState, now time.Time) {
	st.pruneSilentStalls(now, t.strikeTTL())
	if !st.lastProgress.IsZero() && now.Sub(st.lastProgress) < t.cfg.stallDuration {
		return
	}
	// Filter calls this for every request while the endpoint stays in the pool,
	// so the scan stops at stallMinRequests.
	if len(st.pending)+len(st.silentStalls) < t.cfg.stallMinRequests {
		return
	}
	stalled := len(st.silentStalls)
	if stalled < t.cfg.stallMinRequests {
		for _, req := range st.pending {
			if now.Sub(req.dispatchedAt) >= t.cfg.stallDuration {
				stalled++
				if stalled == t.cfg.stallMinRequests {
					break
				}
			}
		}
	}
	if stalled < t.cfg.stallMinRequests {
		return
	}
	if t.ejectionCapReached(now) {
		logger.V(logutil.DEBUG).Info("Endpoint made no progress while requests waited on it, but maxEjectionPercent of the pool is already ejected",
			"endpoint", id, "pendingRequests", len(st.pending))
		return
	}
	peers := st.stalledPeers(now, t.cfg.stallDuration)
	silentStalls := len(st.silentStalls)
	duration := t.eject(st, reasonStall, now)
	switch {
	case len(peers) > 0 && silentStalls > 0:
		logger.Info("Endpoint made no progress while requests waited on it, ejecting it",
			"endpoint", id, "pendingRequests", len(st.pending), "silentStalls", silentStalls,
			"stallDuration", t.cfg.stallDuration, "ejectionDuration", duration, "prefillPeers", peers)
	case len(peers) > 0:
		logger.Info("Endpoint made no progress while requests waited on it, ejecting it",
			"endpoint", id, "pendingRequests", len(st.pending),
			"stallDuration", t.cfg.stallDuration, "ejectionDuration", duration, "prefillPeers", peers)
	case silentStalls > 0:
		logger.Info("Endpoint made no progress while requests waited on it, ejecting it",
			"endpoint", id, "pendingRequests", len(st.pending), "silentStalls", silentStalls,
			"stallDuration", t.cfg.stallDuration, "ejectionDuration", duration)
	default:
		logger.Info("Endpoint made no progress while requests waited on it, ejecting it",
			"endpoint", id, "pendingRequests", len(st.pending), "stallDuration", t.cfg.stallDuration, "ejectionDuration", duration)
	}
}

// eject starts an ejection of the endpoint for the given reason and returns
// its duration. Each ejection since the endpoint last showed it works lasts
// one ejectionDuration longer, up to maxEjectionDuration. Callers hold mu.
func (t *tracker) eject(st *endpointState, reason string, now time.Time) time.Duration {
	st.ejections++
	duration := min(t.cfg.ejectionDuration*time.Duration(st.ejections), t.cfg.maxEjectionDuration)
	st.ejectedUntil = now.Add(duration)
	st.ejectionReason = reason
	st.clearSilentStalls()
	ejections.WithLabelValues(t.pluginName, reason).Inc()
	return duration
}

func (t *tracker) stallEnabled() bool {
	return t.cfg.stallDuration > 0
}

// strikeTTL returns how long a silent-termination strike stays eligible to
// contribute to a stall ejection.
func (t *tracker) strikeTTL() time.Duration {
	return 2 * t.cfg.stallDuration
}

// observeDispatch records a request tracked for stall health on the endpoint.
// peer is the optional paired prefill endpoint ID for diagnostic logging.
func (t *tracker) observeDispatch(id fwkdl.ID, address endpointAddress, requestID string, peer fwkdl.ID, now time.Time) {
	t.mu.Lock()
	defer t.mu.Unlock()

	st := t.state(id, address)
	if st.pending == nil {
		st.pending = make(map[string]pendingRequest)
	}
	st.pending[requestID] = pendingRequest{dispatchedAt: now, peer: peer}
}

// observeBody records a response body event of a request sent to the
// endpoint. progress reports whether it delivered body bytes of a successful
// response, end whether the response ended, and silentEnd whether the end was a
// silent termination (disconnect, stream error, or unobserved termination
// without a server error status).
func (t *tracker) observeBody(id fwkdl.ID, address endpointAddress, requestID string,
	progress, end, silentEnd bool, now time.Time) {
	if !progress && !end {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	st, ok := t.endpoints[id]
	if !ok || st.address != address {
		return
	}
	if end {
		if entry, exists := st.pending[requestID]; exists {
			delete(st.pending, requestID)
			if silentEnd && !progress && !st.excluded() &&
				now.Sub(entry.dispatchedAt) >= t.cfg.stallDuration &&
				(st.lastProgress.IsZero() || now.Sub(st.lastProgress) >= t.cfg.stallDuration) {
				st.pruneSilentStalls(now, t.strikeTTL())
				strike := stallStrike{at: now, peer: entry.peer}
				if len(st.silentStalls) >= t.cfg.stallMinRequests {
					copy(st.silentStalls, st.silentStalls[1:])
					st.silentStalls[len(st.silentStalls)-1] = strike
				} else {
					st.silentStalls = append(st.silentStalls, strike)
				}
			}
		}
	}
	if !progress {
		return
	}
	// Chunks of concurrent streams read the time before they take mu, so a
	// chunk can arrive with an earlier time than the last one.
	if now.After(st.lastProgress) {
		st.lastProgress = now
	}
	// Progress during an ejection neither ends it nor resets the backoff of
	// the next one, as for responses.
	if !st.ejected() {
		st.clearSilentStalls()
		st.resetBackoff()
	}
}

// forget drops a request the endpoint no longer serves, without counting it
// as progress.
func (t *tracker) forget(id fwkdl.ID, address endpointAddress, requestID string) {
	t.mu.Lock()
	defer t.mu.Unlock()

	if st, ok := t.endpoints[id]; ok && st.address == address {
		delete(st.pending, requestID)
	}
}

// prunePending drops requests that have waited longer than ttl and silent-stall
// strikes that have expired. The EPP observes the end of every request it
// sends, so request pruning only bounds the state of a request whose end was
// never observed.
func (t *tracker) prunePending(now time.Time, ttl time.Duration) {
	t.mu.Lock()
	defer t.mu.Unlock()

	strikeTTL := t.strikeTTL()
	for _, st := range t.endpoints {
		for requestID, req := range st.pending {
			if now.Sub(req.dispatchedAt) > ttl {
				delete(st.pending, requestID)
			}
		}
		st.pruneSilentStalls(now, strikeTTL)
	}
}

// observeResponse records the outcome of one response the endpoint returned
// toward response health.
func (t *tracker) observeResponse(logger logr.Logger, id fwkdl.ID, address endpointAddress, failed bool, now time.Time) {
	if t.cfg.responseFailureThreshold == 0 {
		return
	}
	if !failed {
		// A success changes nothing when there is no failure run or backoff to
		// reset. A stall ejection's backoff stays; see below.
		t.mu.RLock()
		st, ok := t.endpoints[id]
		unchanged := ok && st.address == address && !st.ejected() && st.responseFailures == 0 && st.responseRun == nil &&
			(st.ejectionReason == "" || st.ejectionReason == reasonStall)
		t.mu.RUnlock()
		if unchanged {
			return
		}
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	// A response from the address the endpoint had before it was recreated
	// says nothing about the endpoint now.
	if st, ok := t.endpoints[id]; ok && st.address != address {
		return
	}
	st := t.state(id, address)
	t.updateResponseRun(id, st, failed, now)
	// Responses to requests scheduled before the ejection neither extend it
	// nor change the failure count and backoff of the next one.
	if st.ejected() {
		return
	}
	if !failed {
		st.responseFailures = 0
		// Only response body bytes reset the backoff of a stall ejection; see
		// EndpointHealthFilter.observeStallBody.
		if st.ejectionReason != reasonStall {
			st.resetBackoff()
		}
		return
	}
	st.responseFailures++
	if st.responseFailures < t.cfg.responseFailureThreshold {
		return
	}

	if t.ejectionCapReached(now) {
		// The failure run stays at the threshold, so the endpoint's next
		// failure ejects it once another ejection ends.
		logger.V(logutil.DEBUG).Info("Endpoint returned consecutive failed responses, but maxEjectionPercent of the pool is already ejected",
			"endpoint", id, "consecutiveFailures", st.responseFailures)
		return
	}

	wasExcluded := st.excluded()
	duration := t.eject(st, reasonResponse, now)
	logger.Info("Endpoint returned consecutive failed responses, ejecting it",
		"endpoint", id, "consecutiveFailures", st.responseFailures, "ejectionDuration", duration)
	st.responseFailures = 0
	t.updateExcluded(wasExcluded, st.excluded())
}

// updateResponseRun extends the endpoint's run of failed responses, or ends it
// when the response was no failure. Callers hold mu.
func (t *tracker) updateResponseRun(id fwkdl.ID, st *endpointState, failed bool, now time.Time) {
	if !failed {
		if st.responseRun != nil {
			st.responseRun = nil
			t.responseRuns.Delete(id)
		}
		return
	}
	run := &responseRun{address: st.address, status: fwkdl.ResponseStatus{ConsecutiveFailures: 1, FailingSince: now}}
	if st.responseRun != nil {
		run.status.ConsecutiveFailures += st.responseRun.status.ConsecutiveFailures
		run.status.FailingSince = st.responseRun.status.FailingSince
	}
	st.responseRun = run
	t.responseRuns.Store(id, run)
}

// publishedRun returns the run of failed responses of the endpoint at address
// as a *ResponseStatus, or nil when it has none. id is its fwkdl.ID. It does
// not take mu.
func (t *tracker) publishedRun(id any, address endpointAddress) fwkdl.Cloneable {
	entry, ok := t.responseRuns.Load(id)
	if !ok {
		return nil
	}
	run := entry.(*responseRun)
	if run.address != address {
		return nil
	}
	return &run.status
}

// ejectionCapReached reports whether maxEjectionPercent of the tracked
// endpoints are under a response or stall ejection. It counts an ejection that
// ended but that no evaluation has cleared yet as ended. Callers hold mu.
func (t *tracker) ejectionCapReached(now time.Time) bool {
	if t.cfg.maxEjectionPercent >= 100 {
		return false
	}
	limit := max(1, len(t.endpoints)*t.cfg.maxEjectionPercent/100)
	// Every ejected endpoint is excluded, so fewer exclusions than the limit
	// cannot fill the cap.
	if t.excluded < limit {
		return false
	}
	if !t.capUntil.IsZero() && now.Before(t.capUntil) {
		return true
	}
	ejected := 0
	var earliest time.Time
	for _, st := range t.endpoints {
		if st.ejected() && now.Before(st.ejectedUntil) {
			ejected++
			if earliest.IsZero() || st.ejectedUntil.Before(earliest) {
				earliest = st.ejectedUntil
			}
		}
	}
	if ejected < limit {
		t.capUntil = time.Time{}
		return false
	}
	t.capUntil = earliest
	return true
}

// prune drops the state of endpoints that are no longer in the pool.
func (t *tracker) prune(active []fwkdl.ID) {
	keep := make(map[fwkdl.ID]struct{}, len(active))
	for _, id := range active {
		keep[id] = struct{}{}
	}

	t.mu.Lock()
	defer t.mu.Unlock()
	for id, st := range t.endpoints {
		if _, ok := keep[id]; ok {
			continue
		}
		t.updateExcluded(st.excluded(), false)
		delete(t.endpoints, id)
		t.responseRuns.Delete(id)
		t.capUntil = time.Time{}
	}
}

// state returns the endpoint's state. It starts a new state on first use, and
// when the endpoint is recreated at another address under the same ID, such as
// a restarted pod that keeps its name. Callers hold mu.
func (t *tracker) state(id fwkdl.ID, address endpointAddress) *endpointState {
	st, ok := t.endpoints[id]
	if ok && st.address == address {
		return st
	}
	if ok {
		t.updateExcluded(st.excluded(), false)
		t.responseRuns.Delete(id)
	}
	st = &endpointState{address: address}
	t.endpoints[id] = st
	t.capUntil = time.Time{}
	return st
}

// updateExcluded keeps the excluded count and gauge in step with one
// endpoint's transition. Callers hold mu.
func (t *tracker) updateExcluded(was, is bool) {
	if was == is {
		return
	}
	if is {
		t.excluded++
	} else {
		t.excluded--
	}
	excludedEndpoints.WithLabelValues(t.pluginName).Set(float64(t.excluded))
}
