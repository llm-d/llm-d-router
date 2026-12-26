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

// Package sessionstate provides a plugin that tracks agentic session
// history and publishes it before flow control for session-aware plugins.
package sessionstate

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/duration"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
)

const (
	defaultEvictionTTL            = time.Hour
	defaultEvictionSweepInterval  = 5 * time.Minute
	defaultSummaryRefreshInterval = time.Second
	// defaultMaxSessions holds about 65 MiB of session state when every
	// identity is defaultMaxIdentityBytes long.
	defaultMaxSessions = 100000
	// defaultMaxIdentityBytes is several times the length of the session IDs
	// the built-in agent headers carry.
	defaultMaxIdentityBytes = 256
)

// Parameters configures idle session eviction and the bounds on tracked state.
type Parameters struct {
	// EvictionTTLSeconds is the maximum idle time before session state is removed.
	// Zero disables eviction.
	EvictionTTLSeconds float64 `json:"evictionTtlSeconds,omitempty"`
	// EvictionSweepSeconds is how often idle session state is scanned.
	EvictionSweepSeconds float64 `json:"evictionSweepSeconds,omitempty"`
	// MaxSessions bounds the number of tracked sessions; the least recently
	// active idle session is evicted when the bound is reached. Zero disables
	// the bound.
	MaxSessions int `json:"maxSessions,omitempty"`
	// MaxIdentityBytes is the longest agent identity tracked; requests with a
	// longer identity get no session state. Zero disables the limit.
	MaxIdentityBytes int `json:"maxIdentityBytes,omitempty"`
	// PrefixProducerName selects which prefix-cache producer's
	// PromptBlockHashes attribute to capture in PreRequest. Empty defaults to
	// approx-prefix-cache-producer, a name a lone precise-prefix-cache-producer
	// also publishes under. Set it when several prefix producers are configured.
	PrefixProducerName string `json:"prefixProducerName,omitempty"`
	// SummaryRefreshSeconds is how often per-endpoint EndpointSessionSummary
	// rollups are refreshed off the dispatch goroutine. Zero disables the
	// background refresh ticker.
	SummaryRefreshSeconds float64 `json:"summaryRefreshSeconds,omitempty"`
	// ToolCallTimeoutSeconds transitions quiescent acting sessions to idle
	// after this many seconds without a follow-up turn. Zero disables the
	// transition. Timer checks run at evictionSweepSeconds resolution
	// (default 300s; capped to the shortest configured lifecycle timer when
	// evictionSweepSeconds is omitted).
	ToolCallTimeoutSeconds float64 `json:"toolCallTimeoutSeconds,omitempty"`
	// ArchiveAfterIdleSeconds transitions quiescent idle sessions to archived
	// after this many seconds without activity. Zero disables the transition.
	// Timer checks run at evictionSweepSeconds resolution (default 300s;
	// capped to the shortest configured lifecycle timer when
	// evictionSweepSeconds is omitted).
	ArchiveAfterIdleSeconds float64 `json:"archiveAfterIdleSeconds,omitempty"`
}

// evictionDurations returns the eviction TTL and sweep interval. A zero TTL
// disables eviction.
func (p Parameters) evictionDurations() (ttl, sweep time.Duration, err error) {
	return duration.TTLAndSweep("evictionTtlSeconds", p.EvictionTTLSeconds, "evictionSweepSeconds", p.EvictionSweepSeconds)
}

func optionalDurationSeconds(field string, seconds float64) (time.Duration, error) {
	if seconds == 0 {
		return 0, nil
	}
	if seconds < 0 {
		return 0, fmt.Errorf("%s must be >= 0, got %v", field, seconds)
	}
	return duration.FromSeconds(field, seconds)
}

// validate checks the parameters other than the eviction durations, which
// evictionDurations checks.
func (p Parameters) validate() error {
	if p.MaxSessions < 0 {
		return fmt.Errorf("maxSessions must be >= 0, got %d", p.MaxSessions)
	}
	if p.MaxIdentityBytes < 0 {
		return fmt.Errorf("maxIdentityBytes must be >= 0, got %d", p.MaxIdentityBytes)
	}
	return nil
}

var (
	_ fwkrh.RequestHeaderProcessor      = &Producer{}
	_ fwkrh.DataProducer                = &Producer{}
	_ fwkrh.PreRequest                  = &Producer{}
	_ fwkrh.ResponseBodyProcessor       = &Producer{}
	_ fwkrh.ResponseBodyEndOfStreamOnly = &Producer{}
	_ fwkrh.RequestAbandoned            = &Producer{}
	_ fwkplugin.ConsumerPlugin          = &Producer{}
	_ fwkdl.Registrant                  = &Producer{}
	_ fwkdl.EndpointExtractor           = (*Producer)(nil)
	_ SessionReader                     = (*Producer)(nil)
)

// Producer tracks session history within one EPP instance.
type Producer struct {
	typedName          fwkplugin.TypedName
	dk                 fwkplugin.DataKey
	endpointSessionsDK fwkplugin.DataKey
	endpointSummaryDK  fwkplugin.DataKey
	promptHashesDK     fwkplugin.DataKey

	handle     fwkplugin.Handle
	registry   SessionStateRegistry
	dispatcher *eventDispatcher

	evictionTTL            time.Duration
	evictionSweepInterval  time.Duration
	summaryRefreshInterval time.Duration
	toolCallTimeout        time.Duration
	archiveAfterIdle       time.Duration
	maxIdentityBytes       int
}

// Factory builds a session-state producer.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return newProducer(name, rawParameters, handle, nil)
}

func minPositiveDuration(values ...time.Duration) time.Duration {
	var minVal time.Duration
	for _, d := range values {
		if d > 0 && (minVal == 0 || d < minVal) {
			minVal = d
		}
	}
	return minVal
}

func newProducer(name string, rawParameters *json.Decoder, handle fwkplugin.Handle, clock func() time.Time) (*Producer, error) {
	params := Parameters{
		EvictionTTLSeconds:    defaultEvictionTTL.Seconds(),
		EvictionSweepSeconds:  math.NaN(),
		SummaryRefreshSeconds: defaultSummaryRefreshInterval.Seconds(),
		MaxSessions:           defaultMaxSessions,
		MaxIdentityBytes:      defaultMaxIdentityBytes,
	}
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("invalid config for %s plugin %q: %w", SessionStateProducerType, name, err)
		}
	}
	sweepExplicit := !math.IsNaN(params.EvictionSweepSeconds)
	if !sweepExplicit {
		params.EvictionSweepSeconds = defaultEvictionSweepInterval.Seconds()
	}
	ttl, sweep, err := params.evictionDurations()
	if err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", SessionStateProducerType, name, err)
	}
	summaryRefresh, err := optionalDurationSeconds("summaryRefreshSeconds", params.SummaryRefreshSeconds)
	if err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", SessionStateProducerType, name, err)
	}
	toolCallTimeout, err := optionalDurationSeconds("toolCallTimeoutSeconds", params.ToolCallTimeoutSeconds)
	if err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", SessionStateProducerType, name, err)
	}
	archiveAfterIdle, err := optionalDurationSeconds("archiveAfterIdleSeconds", params.ArchiveAfterIdleSeconds)
	if err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", SessionStateProducerType, name, err)
	}
	if err := params.validate(); err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", SessionStateProducerType, name, err)
	}

	if minTimer := minPositiveDuration(toolCallTimeout, archiveAfterIdle); minTimer > 0 && sweep > minTimer {
		if !sweepExplicit {
			sweep = minTimer
		} else {
			logCtx := context.Background()
			if handle != nil && handle.Context() != nil {
				logCtx = handle.Context()
			}
			log.FromContext(logCtx).Info(
				"evictionSweepSeconds exceeds configured session lifecycle timer; transitions may be delayed up to one sweep interval",
				"evictionSweepInterval", sweep,
				"toolCallTimeout", toolCallTimeout,
				"archiveAfterIdle", archiveAfterIdle,
			)
		}
	}

	p := &Producer{
		typedName:              fwkplugin.TypedName{Type: SessionStateProducerType, Name: name},
		dk:                     SessionStateDataKey.WithNonEmptyProducerName(name),
		endpointSessionsDK:     EndpointSessionsDataKey.WithNonEmptyProducerName(name),
		endpointSummaryDK:      EndpointSessionSummaryDataKey.WithNonEmptyProducerName(name),
		promptHashesDK:         attrprefix.PromptBlockHashesDataKey.WithNonEmptyProducerName(params.PrefixProducerName),
		handle:                 handle,
		evictionTTL:            ttl,
		evictionSweepInterval:  sweep,
		summaryRefreshInterval: summaryRefresh,
		toolCallTimeout:        toolCallTimeout,
		archiveAfterIdle:       archiveAfterIdle,
		maxIdentityBytes:       params.MaxIdentityBytes,
	}
	p.registry.maxSessions = params.MaxSessions
	p.registry.now = clock
	if handle != nil {
		if err := registerMetrics(handle.Metrics()); err != nil {
			return nil, fmt.Errorf("%s plugin %q: %w", SessionStateProducerType, name, err)
		}
		if ctx := handle.Context(); ctx != nil {
			p.dispatcher = newEventDispatcher(ctx, handle, defaultEventBufferSize, defaultEventSubscriberTimeout)
			p.dispatcher.onNoSubscribers = func() {
				p.registry.setEventSink(nil)
			}
			p.registry.setEventSink(p.dispatcher.enqueue)
			go p.dispatcher.run(ctx)
			if p.evictionTTL > 0 || p.toolCallTimeout > 0 || p.archiveAfterIdle > 0 {
				go p.runEviction(ctx)
			}
			if p.summaryRefreshInterval > 0 {
				go p.runSummaryRefresh(ctx)
			}
		}
	}
	return p, nil
}

// TypedName returns the type and name of the plugin.
func (p *Producer) TypedName() fwkplugin.TypedName {
	return p.typedName
}

// Produces declares the request and endpoint attributes written by this producer.
func (p *Producer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{
		p.dk:                 SessionState{},
		p.endpointSessionsDK: EndpointSessions{},
		p.endpointSummaryDK:  EndpointSessionSummary{},
	}
}

// Consumes declares agent identity as a required input. The agent-identity
// plugin is intentionally not a default producer, so operators must enable an
// identity provider explicitly rather than having one auto-created. The prompt
// block hashes come from a DataProducer, which runs after RequestHeader, and
// are read only in PreRequest.
func (p *Producer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required:             map[fwkplugin.DataKey]any{agentidentity.AgentIdentityKey: ""},
		Optional:             map[fwkplugin.DataKey]any{agentidentity.ThreadIDKey: ""},
		OptionalInPreRequest: map[fwkplugin.DataKey]any{p.promptHashesDK: attrprefix.PromptBlockHashes{}},
	}
}

// RegisterDependencies subscribes the producer to endpoint lifecycle events so
// it can attach session views to new endpoints and unbind sessions when an
// endpoint leaves the pool.
func (p *Producer) RegisterDependencies(r fwkdl.Registrar) error {
	p.registry.EnableEndpointTracking()
	return r.Register(fwkdl.PendingRegistration{
		Owner:      p.TypedName(),
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  p,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// Extract attaches EndpointSessions views on endpoint creation or update and
// clears session bindings when an endpoint is removed.
func (p *Producer) Extract(ctx context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil {
		return nil
	}
	id := metadataEndpointID(event.Endpoint.GetMetadata())
	if id == "" {
		return nil
	}

	switch event.Type {
	case fwkdl.EventDelete:
		if !p.registry.UnregisterEndpoint(id, event.Endpoint) {
			log.FromContext(ctx).V(logging.DEFAULT).Info("Ignoring stale delete for replaced endpoint", "endpoint", id)
			break
		}
		log.FromContext(ctx).V(logging.DEFAULT).Info("Cleared session bindings for deleted endpoint", "endpoint", id)
	case fwkdl.EventAddOrUpdate:
		view := p.registry.RegisterEndpoint(id, event.Endpoint)
		if attrs := event.Endpoint.GetAttributes(); attrs != nil {
			attrs.Put(p.endpointSessionsDK, view)
			if view.bucket != nil {
				fwkdl.NewSlot[*fwkdl.DynamicAttribute](p.endpointSummaryDK).Put(attrs, view.bucket.summaryDynamicAttribute())
			}
		}
		log.FromContext(ctx).V(logging.DEBUG).Info("Attached session view attribute to endpoint", "key", p.endpointSessionsDK.String(), "endpoint", id)
	}
	return nil
}

// RequestHeader marks the session as seen and publishes its state before flow
// control. The attribute resolves on every read, so a request waiting in a
// queue observes turns and responses recorded for the session in the meantime.
// The session is not evicted while the request is pending.
func (p *Producer) RequestHeader(ctx context.Context, request *fwksched.InferenceRequest) error {
	identity, tracked := p.readAgentIdentity(request)
	if !tracked {
		if identity != "" {
			log.FromContext(ctx).V(logging.DEBUG).Info("Agent identity exceeds maxIdentityBytes, session state is not tracked",
				"identityBytes", len(identity), "maxIdentityBytes", p.maxIdentityBytes)
		}
		return nil
	}
	obs := p.registry.observe(identity, request.RequestID)
	request.PutAttribute(p.dk, &fwksched.DynamicRequestAttribute{Get: func() any { return obs.state() }})
	return nil
}

// Produce is a no-op: RequestHeader already published the session state.
func (p *Producer) Produce(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) error {
	return nil
}

// RequestAbandoned ends the pending or in-flight state of a request that
// leaves before completion, for example when flow control rejects it or a
// sibling PreRequest plugin fails.
func (p *Producer) RequestAbandoned(_ context.Context, request *fwksched.InferenceRequest) {
	if request == nil {
		return
	}
	identity, ok := p.readAgentIdentity(request)
	if !ok {
		p.registry.ReleasePending(request.RequestID)
		return
	}
	p.registry.AbandonRequest(identity, request.RequestID)
}

// PreRequest records one dispatched turn, binds the primary profile's picked
// endpoint when present, and charges the prompt token estimate into
// InFlightTokens. A request counts once even when several profiles run.
func (p *Producer) PreRequest(ctx context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	identity, ok := p.readAgentIdentity(request)
	if !ok {
		return nil
	}

	promptHashes, _ := attrprefix.ReadPromptBlockHashes(request, p.promptHashesDK)
	thread := threadIDFor(request, identity)
	if p.registry.RecordThreadDispatch(identity, thread, request.RequestID, primaryEndpointID(result), EstimatePromptTokens(request.RequestSizeBytes), promptHashes) {
		if ctx != nil && request.RequestID != "" {
			reqID := request.RequestID
			stop := context.AfterFunc(ctx, func() {
				p.registry.CancelInFlight(identity, reqID)
			})
			p.registry.BindInFlightCancel(identity, reqID, stop)
		}
	}
	return nil
}

// ResponseBodyEndOfStreamOnly implements fwkrh.ResponseBodyEndOfStreamOnly.
func (p *Producer) ResponseBodyEndOfStreamOnly() bool {
	return true
}

func primaryEndpointID(result *fwksched.SchedulingResult) string {
	endpoint := result.PrimaryEndpoint()
	if endpoint == nil {
		return ""
	}
	return metadataEndpointID(endpoint.GetMetadata())
}

func metadataEndpointID(md *fwkdl.EndpointMetadata) string {
	if md == nil || (md.ID.Namespace == "" && md.ID.Name == "") {
		return ""
	}
	return md.ID.String()
}

// ResponseBody settles the turn after the response lifecycle ends.
func (p *Producer) ResponseBody(
	_ context.Context,
	request *fwksched.InferenceRequest,
	response *fwkrh.Response,
	_ *fwkdl.EndpointMetadata,
) {
	if response == nil || !response.EndOfStream {
		return
	}
	identity, ok := p.readAgentIdentity(request)
	if !ok {
		return
	}

	var cachedTokens int64
	if details := response.Usage.PromptTokenDetails; details != nil {
		cachedTokens = int64(details.CachedTokens)
	}
	p.registry.RecordResponse(
		identity,
		request.RequestID,
		response.TerminationCause == fwkrh.TerminationCauseNatural,
		TurnUsage{
			InputTokens:  int64(response.Usage.PromptTokens),
			OutputTokens: int64(response.Usage.CompletionTokens),
			TotalTokens:  int64(response.Usage.TotalTokens),
			CachedTokens: cachedTokens,
		},
		ResponseSignal{
			FinishReason: response.FinishReason,
			HasToolCalls: response.HasToolCalls,
			ErrorStatus:  isErrorStatus(response.Headers),
		},
	)
}

// isErrorStatus reports whether the response headers carry a 4xx or 5xx status.
func isErrorStatus(headers map[string]string) bool {
	status := headers[reqcommon.PseudoHeaderStatus]
	if status == "" {
		status = headers[reqcommon.HeaderStatus]
	}
	return status != "" && errcommon.ModelServerStatusCode(status) != ""
}

// readAgentIdentity returns the agent identity of the request and whether its
// session is tracked. An identity longer than maxIdentityBytes is not.
func (p *Producer) readAgentIdentity(request *fwksched.InferenceRequest) (identity string, tracked bool) {
	if request == nil {
		return "", false
	}
	identity, _ = fwksched.ReadRequestAttribute[string](request, agentidentity.AgentIdentityKey)
	return identity, identity != "" && (p.maxIdentityBytes == 0 || len(identity) <= p.maxIdentityBytes)
}

func threadIDFor(request *fwksched.InferenceRequest, sessionID string) string {
	if request == nil {
		return sessionID
	}
	id, ok := fwksched.ReadRequestAttribute[string](request, agentidentity.ThreadIDKey)
	if !ok {
		return sessionID
	}
	return NormalizeThreadID(id, sessionID)
}

func (p *Producer) runEviction(ctx context.Context) {
	ticker := time.NewTicker(p.evictionSweepInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			p.evictIdle(p.registry.clockNow())
		}
	}
}

func (p *Producer) evictIdle(now time.Time) {
	if p.evictionTTL > 0 {
		p.registry.EvictIdle(now, p.evictionTTL)
	} else {
		p.registry.AdvanceActiveClocks(now)
	}
	sweepLifecycleTimers(p, now, p.toolCallTimeout, p.archiveAfterIdle)
}

func lifecycleTimerAnchor(state SessionState) time.Time {
	anchor := state.LastResponseAt
	if state.LastSeenAt.After(anchor) {
		anchor = state.LastSeenAt
	}
	if anchor.IsZero() {
		return state.LastStateChangeAt
	}
	return anchor
}

func sweepLifecycleTimers(ctrl SessionControlAPI, now time.Time, toolCallTimeout, archiveAfterIdle time.Duration) {
	if ctrl == nil || (toolCallTimeout <= 0 && archiveAfterIdle <= 0) {
		return
	}
	ctrl.ForEachSession(func(identity string, state SessionState) bool {
		if state.InFlightRequests > 0 {
			return true
		}
		anchor := lifecycleTimerAnchor(state)
		if anchor.IsZero() {
			return true
		}
		switch state.Status {
		case LifecycleStatusActing:
			if toolCallTimeout > 0 && now.Sub(anchor) >= toolCallTimeout {
				ctrl.TransitionStatus(identity, LifecycleStatusActing, LifecycleStatusIdle, ReasonToolCallTimeout)
			}
		case LifecycleStatusIdle:
			if archiveAfterIdle > 0 && now.Sub(anchor) >= archiveAfterIdle {
				ctrl.TransitionStatus(identity, LifecycleStatusIdle, LifecycleStatusArchived, ReasonInactivityTimeout)
			}
		}
		return true
	})
}
