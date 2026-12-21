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
	"context"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// RequestHeader marks the request as pending for its session before flow
// control, so Pick does not pause, and sweep does not drop, a session that
// holds KV while a turn waits in any queue or priority band.
func (a *ThunderAgent) RequestHeader(_ context.Context, request *fwksched.InferenceRequest) error {
	id := sessionID(request)
	if id == "" || request.RequestID == "" {
		return nil
	}
	a.mgr.recordPending(id, request.RequestID)
	return nil
}

// RequestAbandoned ends the pending state of a request that leaves before
// PreRequest, such as a flow-control rejection or cancellation.
func (a *ThunderAgent) RequestAbandoned(_ context.Context, request *fwksched.InferenceRequest) {
	if request == nil || request.RequestID == "" {
		return
	}
	a.mgr.releasePending(request.RequestID)
}

// PreRequest adds the request's estimated prompt tokens to its session's
// in-flight tokens, binds the session to the picked endpoint, and stashes the
// estimate on the request for ResponseBody to remove. A session can have
// several turns in flight at once (parallel sub-agents), so each turn charges
// and later removes only its own estimate.
func (a *ThunderAgent) PreRequest(ctx context.Context, request *fwksched.InferenceRequest, schedulingResult *fwksched.SchedulingResult) error {
	if request == nil {
		return nil
	}
	id := sessionID(request)
	if id == "" {
		a.mgr.releasePending(request.RequestID)
		return nil
	}
	endpoint := pickedEndpoint(schedulingResult)
	if endpoint == nil {
		a.mgr.releasePending(request.RequestID)
		return nil
	}
	md := endpoint.GetMetadata()
	if md == nil {
		a.mgr.releasePending(request.RequestID)
		return nil
	}
	capacity := a.endpointCapacity(endpoint.GetMetrics())

	now := time.Now()
	m := a.mgr
	m.mu.Lock()
	m.releasePendingLocked(request.RequestID)
	movedFrom := ""
	if prev, ok := m.sessions[id]; ok && prev.class() == classAdmitted && prev.endpoint.id != md.ID.String() {
		movedFrom = prev.endpoint.id
	}
	s := m.bindLocked(id, m.ensureEndpointLocked(md.ID.String(), capacity, now))
	resumed := s.paused
	s.paused = false
	s.reservedUntil = time.Time{}
	// At least one token, so inflightTokens is nonzero exactly while a turn
	// is in flight.
	estimate := max(estimateTokens(request.RequestSizeBytes), 1)
	s.inflightTokens += estimate
	s.lastActivity = now
	m.mu.Unlock()

	request.PutAttribute(inflightEstimateKey, estimate)

	if resumed {
		a.metrics.resumes.Inc()
	}
	if movedFrom != "" {
		log.FromContext(ctx).V(logutil.DEBUG).Info("Session moved off its pod: the pod was filtered out, or other scorers outweigh thunder-agent",
			"fromPod", movedFrom, "toPod", md.ID.String())
	}
	return nil
}

// ResponseBodyEndOfStreamOnly implements fwkrh.ResponseBodyEndOfStreamOnly.
func (a *ThunderAgent) ResponseBodyEndOfStreamOnly() bool {
	return true
}

// ResponseBody settles a completed turn: it removes the turn's own in-flight
// estimate and replaces the session's committed tokens with the usage total.
// With no usage, the turn's byte estimate stands in for it, except when the
// model server answered with an error status: a rejected turn allocated no KV,
// so it leaves the committed tokens as they were. A session left with no turn
// in flight, none accepted and no live reservation holds no KV and is dropped,
// so its next turn is placed like a session never seen.
// Requests PreRequest did not charge are ignored.
func (a *ThunderAgent) ResponseBody(_ context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, _ *datalayer.EndpointMetadata) {
	if request == nil || response == nil || !response.EndOfStream {
		return
	}
	id := sessionID(request)
	if id == "" {
		return
	}
	estimate, ok := fwksched.ReadRequestAttribute[int64](request, inflightEstimateKey)
	if !ok {
		return
	}

	now := time.Now()
	m := a.mgr
	m.mu.Lock()
	s, ok := m.sessions[id]
	if !ok {
		m.mu.Unlock()
		return
	}
	s.inflightTokens = max(s.inflightTokens-estimate, 0)
	switch {
	case response.Usage.TotalTokens > 0:
		s.committedTokens = int64(response.Usage.TotalTokens)
	case isErrorStatus(response.Headers):
		// The engine rejected the turn: no KV was allocated, so keep the footprint.
	case estimate > s.committedTokens:
		s.committedTokens = estimate
	}
	if s.size() == 0 && !now.Before(s.reservedUntil) {
		m.removeLocked(id)
		m.mu.Unlock()
		return
	}
	s.lastResponseAt = now
	s.lastActivity = now
	m.mu.Unlock()
}

// isErrorStatus reports whether the response headers carry a 4xx or 5xx status.
func isErrorStatus(headers map[string]string) bool {
	status := headers[reqcommon.PseudoHeaderStatus]
	if status == "" {
		status = headers[reqcommon.HeaderStatus]
	}
	return status != "" && errcommon.ModelServerStatusCode(status) != ""
}

func pickedEndpoint(schedulingResult *fwksched.SchedulingResult) fwksched.Endpoint {
	if schedulingResult == nil {
		return nil
	}
	result, ok := schedulingResult.ProfileResults[schedulingResult.PrimaryProfileName]
	if !ok || result == nil || len(result.TargetEndpoints) == 0 {
		return nil
	}
	return result.TargetEndpoints[0]
}

// endpointCapacity returns a pod's KV cache capacity in tokens.
func (a *ThunderAgent) endpointCapacity(m *datalayer.Metrics) float64 {
	if m != nil && m.CacheBlockSize > 0 && m.CacheNumBlocks > 0 {
		return float64(m.CacheBlockSize) * float64(m.CacheNumBlocks)
	}
	return a.fallbackCapacityTokens
}
