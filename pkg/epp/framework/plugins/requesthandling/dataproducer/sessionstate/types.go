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
	// LifecycleStatusActing marks a quiescent session whose last served turn
	// requested a client-side tool call.
	LifecycleStatusActing LifecycleStatus = "acting"
	// LifecycleStatusIdle marks a quiescent session not waiting on a tool call.
	LifecycleStatusIdle LifecycleStatus = "idle"
	// LifecycleStatusArchived marks a session whose cached state has been archived.
	LifecycleStatusArchived LifecycleStatus = "archived"
)

// ResponseSignal carries end-of-stream response facts other than token usage.
type ResponseSignal struct {
	// Rejected marks a turn the model server did not serve: it answered with an
	// error status, or the request was never forwarded to it.
	Rejected     bool
	FinishReason string
	HasToolCalls bool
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
	CompletedRequests  int64
	TotalInputTokens   int64
	TotalOutputTokens  int64
	TotalCachedTokens  int64
	Endpoint           string
	// ContextTokens is the latest served turn's prompt plus all of its
	// completions, so a request with n > 1 counts every choice.
	ContextTokens          int64
	InFlightTokens         int64
	Status                 LifecycleStatus
	LastStateChangeAt      time.Time
	LastFinishReason       string
	LastTurnHadToolCall    bool
	PromptBlockHashes      attrprefix.PromptBlockHashes
	LastCompletionTokens   int64
	LastCompletionEndpoint string
	VisitedEndpoints       []string
}

// ContextSize returns the estimated context token footprint for the session.
// Each turn resends the conversation history, so the committed context total and
// the in-flight estimates overlap and the larger value is taken.
func (s SessionState) ContextSize() int64 {
	return max(s.ContextTokens, s.InFlightTokens)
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

// Sessions returns a copy of every session currently bound to the endpoint. It
// copies each session under the registry lock.
func (s EndpointSessions) Sessions() []SessionState {
	if s.bucket != nil {
		return s.bucket.sessions()
	}
	return slices.Clone(s.static)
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
// the default producer on ep without cloning, or the zero value and false if
// absent. Read a producer with a custom name from ep.GetAttributes() under
// EndpointSessionsDataKey.WithNonEmptyProducerName(name).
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
