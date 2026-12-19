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

// Package predictiveautoscale implements a passive EPP DataProducer that computes
// Little's Law + Capacity-Ledger target replica counts and exports them as
// Prometheus metrics for KEDA, without altering request routing decisions.
package predictiveautoscale

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"strings"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/predictiveautoscale/constants"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

const (
	// PluginType is the registered EndpointPickerConfig plugin type.
	PluginType = constants.PredictiveAutoscaleProducerType

	uncachedStateKey = fwkplugin.StateKey("predictive-autoscale-uncached")
	inflightStateKey = fwkplugin.StateKey("predictive-autoscale-inflight")

	vllmAttrPromptLocalCompute = "prompt_tokens_local_compute"
	vllmAttrPromptTokensTotal  = "prompt_tokens_total"
	vllmAttrPrefixCacheHits    = "prefix_cache_hits"
	vllmAttrPrefixCacheQueries = "prefix_cache_queries"
)

var (
	// PredictiveAutoscaleDataKey is a passive DataKey owned by this producer.
	PredictiveAutoscaleDataKey = fwkplugin.NewDataKey("PredictiveAutoscaleDataKey", PluginType)

	_ fwkplugin.Plugin            = &Producer{}
	_ fwkplugin.ProducerPlugin    = &Producer{}
	_ fwkplugin.ConsumerPlugin    = &Producer{}
	_ fwkplugin.StateDumper       = &Producer{}
	_ fwkrh.DataProducer          = &Producer{}
	_ fwkrh.PreRequest            = &Producer{}
	_ fwkrh.ResponseBodyProcessor = &Producer{}
	_ fwkrh.RequestAbandoned      = &Producer{}
	_ fwkdl.Registrant            = &Producer{}
	_ fwkdl.EndpointExtractor     = (*Producer)(nil)
)

type uncachedByEndpoint map[string]int64

func (m uncachedByEndpoint) Clone() fwkplugin.StateData {
	cp := make(uncachedByEndpoint, len(m))
	maps.Copy(cp, m)
	return cp
}

type inflightByEndpoint map[string]int64

func (m inflightByEndpoint) Clone() fwkplugin.StateData {
	cp := make(inflightByEndpoint, len(m))
	maps.Copy(cp, m)
	return cp
}

// Producer observes pre-admission arrivals, prompt/prefix tokens, streaming output
// progress, and endpoint metrics to publish predictive autoscaling gauges.
type Producer struct {
	typedName               fwkplugin.TypedName
	cfg                     resolvedConfig
	pluginState             *fwkplugin.PluginState
	dataKey                 fwkplugin.DataKey
	prefixMatchInfoDK       fwkplugin.DataKey
	uncachedRequestTokensDK fwkplugin.DataKey
	inFlightLoadDK          fwkplugin.DataKey
	nowFn                   func() time.Time

	mu           sync.Mutex
	model        *engineModel
	endpoints    map[string]*endpointSnapshot
	activeReqs   map[string]*activeRequest
	seenArrivals map[string]time.Time
	lastSnapshot EvaluationSnapshot
}

// Factory constructs a Producer from EndpointPickerConfig parameters.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	ctx := handle.Context()
	if ctx == nil {
		ctx = context.Background()
	}
	cfg := DefaultConfig()
	if rawParameters != nil {
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse parameters for plugin %q: %w", name, err)
		}
	}
	if err := registerMetrics(handle.Metrics()); err != nil {
		return nil, err
	}
	p, err := NewProducer(ctx, name, cfg)
	if err != nil {
		return nil, fmt.Errorf("invalid parameters for plugin %q: %w", name, err)
	}
	p.startLoop(ctx)
	return p, nil
}

// NewProducer constructs a Producer without starting the background goroutine,
// allowing deterministic virtual-clock unit tests.
func NewProducer(ctx context.Context, name string, cfg Config) (*Producer, error) {
	resolved, err := cfg.resolve(name)
	if err != nil {
		return nil, err
	}
	return &Producer{
		typedName:               fwkplugin.TypedName{Type: PluginType, Name: name},
		cfg:                     resolved,
		pluginState:             fwkplugin.NewPluginState(ctx),
		dataKey:                 PredictiveAutoscaleDataKey.WithNonEmptyProducerName(name),
		prefixMatchInfoDK:       attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(resolved.prefixMatchInfoProducerName),
		uncachedRequestTokensDK: attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(resolved.inFlightLoadProducerName),
		inFlightLoadDK:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(resolved.inFlightLoadProducerName),
		nowFn:                   time.Now,
		model:                   newEngineModel(resolved),
		endpoints:               map[string]*endpointSnapshot{},
		activeReqs:              map[string]*activeRequest{},
		seenArrivals:            map[string]time.Time{},
	}, nil
}

func (p *Producer) startLoop(ctx context.Context) {
	// Publish an initial snapshot immediately so KEDA has fresh gauges at startup.
	p.Evaluate(p.nowFn())
	go func() {
		ticker := time.NewTicker(p.cfg.evaluationInterval)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case t := <-ticker.C:
				p.Evaluate(t)
			}
		}
	}()
}

// TypedName returns the plugin's type and instance name.
func (p *Producer) TypedName() fwkplugin.TypedName { return p.typedName }

// Produces declares the passive DataKey owned by this producer.
func (p *Producer) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{p.dataKey: struct{}{}}
}

// Consumes declares tokenized prompt as required and prefix-cache/inflight load as optional.
func (p *Producer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
		},
		Optional: map[fwkplugin.DataKey]any{
			p.prefixMatchInfoDK:       attrprefix.PrefixCacheMatchInfo{},
			p.uncachedRequestTokensDK: attrconcurrency.UncachedRequestTokens{},
			p.inFlightLoadDK:          attrconcurrency.InFlightLoad{},
		},
	}
}

// RegisterDependencies subscribes to endpoint add/update/delete notifications.
func (p *Producer) RegisterDependencies(r fwkdl.Registrar) error {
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

// Extract tracks endpoint membership, role labels, and creation times for cold-start discounting.
func (p *Producer) Extract(ctx context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}
	meta := event.Endpoint.GetMetadata()
	id := meta.ID.String()

	p.mu.Lock()
	defer p.mu.Unlock()

	switch event.Type {
	case fwkdl.EventDelete:
		delete(p.endpoints, id)
		log.FromContext(ctx).V(logutil.DEBUG).Info("predictive-autoscaler: endpoint deleted", "endpoint", id)
	case fwkdl.EventAddOrUpdate:
		now := p.nowFn()
		ep, exists := p.endpoints[id]
		if !exists {
			ep = &endpointSnapshot{
				id:        id,
				firstSeen: now,
			}
			p.endpoints[id] = ep
		}
		ep.role = p.classifyRole(meta.Labels)
		p.updateEndpointMetricsLocked(ep, event.Endpoint.GetMetrics(), now)
	}
	return nil
}

func (p *Producer) recordArrivalOnceLocked(request *fwksched.InferenceRequest, now time.Time) {
	if request == nil {
		return
	}
	if request.RequestID != "" {
		if _, seen := p.seenArrivals[request.RequestID]; seen {
			return
		}
		p.seenArrivals[request.RequestID] = now
	}
	p.model.recordArrival(now, p.isCritical(request))
}

// Produce records demand arrival, refreshes scraped endpoint metrics, and records
// per-candidate uncached prompt tokens and in-flight load.
func (p *Producer) Produce(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var promptTokens int64
	if request != nil && request.Body != nil && request.Body.TokenizedRequest != nil {
		promptTokens = int64(request.Body.TokenizedRequest.TokenCount())
	}
	uncachedMap := make(uncachedByEndpoint, len(endpoints))
	inflightMap := make(inflightByEndpoint, len(endpoints))
	now := p.nowFn()

	p.mu.Lock()
	p.recordArrivalOnceLocked(request, now)
	for _, ep := range endpoints {
		if ep == nil || ep.GetMetadata() == nil {
			continue
		}
		meta := ep.GetMetadata()
		id := meta.ID.String()
		snap, ok := p.endpoints[id]
		if !ok {
			snap = &endpointSnapshot{id: id, firstSeen: now}
			p.endpoints[id] = snap
		}
		snap.role = p.classifyRole(meta.Labels)
		p.updateEndpointMetricsLocked(snap, ep.GetMetrics(), now)

		uncachedMap[id] = computeUncachedTokens(ep, promptTokens, p.uncachedRequestTokensDK, p.prefixMatchInfoDK)
		inflightMap[id] = readInFlightCount(ep, p.inFlightLoadDK)
	}
	p.mu.Unlock()

	if err := ctx.Err(); err != nil {
		return err
	}
	if request != nil && request.RequestID != "" && p.pluginState != nil {
		p.pluginState.Write(request.RequestID, uncachedStateKey, uncachedMap)
		p.pluginState.Write(request.RequestID, inflightStateKey, inflightMap)
	}
	return nil
}

// PreRequest tracks dispatched requests for active-stream uncensored residency and TTFT calibration.
func (p *Producer) PreRequest(_ context.Context, request *fwksched.InferenceRequest, result *fwksched.SchedulingResult) error {
	if request == nil || request.RequestID == "" || result == nil {
		return nil
	}
	ep := result.PrimaryEndpoint()
	if ep == nil || ep.GetMetadata() == nil {
		return nil
	}
	meta := ep.GetMetadata()
	id := meta.ID.String()
	role := p.classifyRole(meta.Labels)

	var promptTokens int64
	if request.Body != nil && request.Body.TokenizedRequest != nil {
		promptTokens = int64(request.Body.TokenizedRequest.TokenCount())
	}
	if promptTokens == 0 && request.RequestSizeBytes > 0 {
		promptTokens = int64(request.RequestSizeBytes / fwkrequest.BytesPerToken)
	}

	uncached := promptTokens
	if p.pluginState != nil {
		if m, err := fwkplugin.ReadPluginStateKey[uncachedByEndpoint](p.pluginState, request.RequestID, uncachedStateKey); err == nil {
			if u, ok := m[id]; ok {
				uncached = u
			}
		}
	}

	now := p.nowFn()
	critical := p.isCritical(request)

	p.mu.Lock()
	p.model.recordAdmitted(now, float64(promptTokens), float64(uncached))
	p.activeReqs[request.RequestID] = &activeRequest{
		requestID:      request.RequestID,
		dispatchedAt:   now,
		endpointID:     id,
		role:           role,
		promptTokens:   float64(promptTokens),
		uncachedTokens: float64(uncached),
		critical:       critical,
	}
	p.mu.Unlock()
	return nil
}

// RequestAbandoned counts shed/rejected arrivals that left HandleRequest before Produce
// (e.g., flow-control rejection) and cleans up any per-request plugin state.
func (p *Producer) RequestAbandoned(_ context.Context, request *fwksched.InferenceRequest) {
	if request == nil {
		return
	}
	now := p.nowFn()
	if request.RequestID != "" && p.pluginState != nil {
		p.pluginState.Delete(request.RequestID)
	}
	p.mu.Lock()
	p.recordArrivalOnceLocked(request, now)
	if request.RequestID != "" {
		delete(p.activeReqs, request.RequestID)
	}
	p.mu.Unlock()
}

// ResponseBody observes first token (TTFT), live streaming progress, and completion usage.
func (p *Producer) ResponseBody(
	_ context.Context,
	request *fwksched.InferenceRequest,
	resp *fwkrh.Response,
	_ *fwkdl.EndpointMetadata,
) {
	if request == nil || resp == nil || request.RequestID == "" {
		return
	}
	now := p.nowFn()

	var inflightMap inflightByEndpoint
	if resp.StartOfStream && p.pluginState != nil {
		if m, err := fwkplugin.ReadPluginStateKey[inflightByEndpoint](p.pluginState, request.RequestID, inflightStateKey); err == nil {
			inflightMap = m
		}
	}

	p.mu.Lock()
	req, exists := p.activeReqs[request.RequestID]
	if exists {
		if resp.StartOfStream && req.firstTokenAt.IsZero() {
			req.firstTokenAt = now
			if !resp.EndOfStream {
				ttft := now.Sub(req.dispatchedAt).Seconds()
				p.model.recordPrefillObservation(req.uncachedTokens, ttft, int(inflightMap[req.endpointID]))
			}
		}
		if resp.StreamedEvents > req.streamedTokens {
			req.streamedTokens = resp.StreamedEvents
		} else if !resp.StartOfStream && !resp.EndOfStream {
			req.streamedTokens++
		}
		if resp.EndOfStream {
			p.recordCompletedLocked(req, resp, now)
			delete(p.activeReqs, request.RequestID)
		}
	}
	p.mu.Unlock()

	if resp.EndOfStream && p.pluginState != nil {
		p.pluginState.Delete(request.RequestID)
	}
}

func (p *Producer) recordCompletedLocked(req *activeRequest, resp *fwkrh.Response, now time.Time) {
	if resp.TerminationCause != "" && resp.TerminationCause != fwkrh.TerminationCauseNatural {
		return
	}
	outTokens := float64(resp.Usage.CompletionTokens)
	if outTokens <= 0 {
		outTokens = float64(req.streamedTokens)
	}
	if outTokens <= 0 {
		return
	}
	firstAt := req.firstTokenAt
	if !resp.FirstTokenTimestamp.IsZero() {
		firstAt = resp.FirstTokenTimestamp
	}
	var ttftSec, decodeSec, tpotSec float64
	if !firstAt.IsZero() && firstAt.After(req.dispatchedAt) {
		ttftSec = firstAt.Sub(req.dispatchedAt).Seconds()
	}
	if !firstAt.IsZero() && now.After(firstAt) && outTokens > 1 {
		decodeSec = now.Sub(firstAt).Seconds()
		tpotSec = decodeSec / (outTokens - 1.0)
	}
	p.model.recordCompletion(completionSample{
		at:            now,
		outputTokens:  outTokens,
		ttftSeconds:   ttftSec,
		tpotSeconds:   tpotSec,
		decodeSeconds: decodeSec,
	})
}

// Evaluate recomputes predictive autoscaling targets at time now and updates Prometheus gauges.
func (p *Producer) Evaluate(now time.Time) EvaluationSnapshot {
	p.mu.Lock()
	eps := make([]endpointSnapshot, 0, len(p.endpoints))
	for _, ep := range p.endpoints {
		eps = append(eps, *ep)
	}
	// Evict stale active requests older than 30 minutes to prevent leaks on lost streams.
	active := make([]*activeRequest, 0, len(p.activeReqs))
	for id, req := range p.activeReqs {
		if now.Sub(req.dispatchedAt) > 30*time.Minute {
			delete(p.activeReqs, id)
			continue
		}
		cp := *req
		active = append(active, &cp)
	}
	// Prune old arrival deduplication keys outside the demand window.
	arrivalCutoff := now.Add(-2 * p.cfg.demandWindow)
	for id, ts := range p.seenArrivals {
		if ts.Before(arrivalCutoff) {
			delete(p.seenArrivals, id)
		}
	}
	snap := p.model.evaluate(now, eps, active)
	p.lastSnapshot = snap
	p.mu.Unlock()

	p.publishMetrics(snap)
	return snap
}

func (p *Producer) publishMetrics(snap EvaluationSnapshot) {
	pool := p.cfg.poolName
	ts := float64(snap.EvaluatedAt.UnixNano()) / 1e9
	antiWindup := 0.0

	for role, dec := range snap.Roles {
		updatedTimestampGauge.WithLabelValues(pool, role).Set(ts)
		capacityRPSGauge.WithLabelValues(pool, role).Set(dec.CapacityRPS)
		etaGauge.WithLabelValues(pool, role).Set(dec.Eta)
		uncensoredOutputTokensGauge.WithLabelValues(pool, role).Set(dec.UncensoredOutTokens)
		outputCV2Gauge.WithLabelValues(pool, role).Set(dec.OutputCV2)
		effConcurrencyGauge.WithLabelValues(pool, role).Set(dec.EffConcurrency)
		prefillTimeGauge.WithLabelValues(pool, role).Set(dec.PrefillTimeSeconds)
		decodeResidencyGauge.WithLabelValues(pool, role).Set(dec.DecodeResidencySec)
		approxUncachedFractionGauge.WithLabelValues(pool, role).Set(dec.ApproxUncachedFraction)
		effectiveUncachedTokensGauge.WithLabelValues(pool, role).Set(dec.MeanUncachedTokens)
		if dec.HasVLLMUncached {
			vllmUncachedFractionGauge.WithLabelValues(pool, role).Set(dec.VLLMUncachedFraction)
		}

		for scope, req := range dec.RequiredReplicas {
			requiredReplicasGauge.WithLabelValues(pool, role, scope).Set(float64(req))
		}
		for scope, raw := range dec.RawRequiredReplicas {
			rawRequiredReplicasGauge.WithLabelValues(pool, role, scope).Set(float64(raw))
		}
		for scope, dem := range dec.DemandRPS {
			demandRPSGauge.WithLabelValues(pool, role, scope).Set(dem)
		}
		for _, w := range allBindingWalls {
			val := 0.0
			if w == dec.BindingWall {
				val = 1.0
			}
			bindingWallGauge.WithLabelValues(pool, role, w).Set(val)
		}
		if dec.AntiWindupActive {
			antiWindup = 1.0
		}
	}
	antiWindupActiveGauge.WithLabelValues(pool).Set(antiWindup)
}

// DumpState implements fwkplugin.StateDumper for /debug/plugins/state.
func (p *Producer) DumpState() (json.RawMessage, error) {
	p.mu.Lock()
	snap := p.lastSnapshot
	p.mu.Unlock()
	return json.Marshal(snap)
}

func (p *Producer) classifyRole(labels map[string]string) string {
	if p.cfg.mode == "colocated" {
		return "colocated"
	}
	role := labels[bylabel.RoleLabel]
	switch role {
	case bylabel.RolePrefill, bylabel.RoleEncodePrefill:
		return "prefill"
	case bylabel.RoleDecode:
		return "decode"
	default:
		return "decode"
	}
}

func (p *Producer) isCritical(request *fwksched.InferenceRequest) bool {
	if request == nil {
		return true
	}
	if p.cfg.priorityHeader != "" && request.Headers != nil {
		for k, v := range request.Headers {
			if strings.EqualFold(k, p.cfg.priorityHeader) {
				lower := strings.ToLower(strings.TrimSpace(v))
				if lower == "sheddable" || lower == "batch" || lower == "low" {
					return false
				}
				if lower == "critical" || lower == "interactive" || lower == "high" {
					return true
				}
			}
		}
	}
	return request.Objectives.Priority >= p.cfg.criticalPriorityThreshold
}

func (p *Producer) updateEndpointMetricsLocked(ep *endpointSnapshot, m *fwkdl.Metrics, now time.Time) {
	if m == nil {
		return
	}
	ep.runningReqs = m.RunningRequestsSize
	ep.waitingReqs = m.WaitingQueueSize
	ep.kvCacheUsage = m.KVCacheUsagePercent
	if m.CacheNumBlocks > 0 && m.CacheBlockSize > 0 {
		ep.kvTokenBudget = float64(m.CacheNumBlocks * m.CacheBlockSize)
	}
	ep.lastMetricsUpdated = m.UpdateTime

	recordForRole := p.cfg.mode != "pd" || ep.role == "prefill"

	if totalSample, ok := m.CustomScalarSample(vllmAttrPromptTokensTotal); ok {
		dTotal, totalAdv := observeCounterDelta(&ep.lastPromptTotal, &ep.lastPromptTotalAt, &ep.hasPromptTotal, totalSample)
		if computeSample, okC := m.CustomScalarSample(vllmAttrPromptLocalCompute); okC {
			dCompute, computeAdv := observeCounterDelta(&ep.lastLocalCompute, &ep.lastLocalComputeAt, &ep.hasLocalCompute, computeSample)
			if recordForRole && totalAdv && computeAdv && dTotal > 0 {
				p.model.recordVLLMSourceDelta(now, dCompute, dTotal)
			}
		}
	}

	if querySample, ok := m.CustomScalarSample(vllmAttrPrefixCacheQueries); ok {
		dQueries, queryAdv := observeCounterDelta(&ep.lastCacheQueries, &ep.lastCacheQueriesAt, &ep.hasCacheQueries, querySample)
		if hitSample, okH := m.CustomScalarSample(vllmAttrPrefixCacheHits); okH {
			dHits, hitAdv := observeCounterDelta(&ep.lastCacheHits, &ep.lastCacheHitsAt, &ep.hasCacheHits, hitSample)
			if recordForRole && queryAdv && hitAdv && dQueries > 0 {
				p.model.recordVLLMPrefixDelta(now, dHits, dQueries)
			}
		}
	}
}

func observeCounterDelta(prevVal *float64, prevAt *time.Time, hasPrev *bool, sample fwkdl.ScalarSample) (float64, bool) {
	if sample.ScrapeTime.IsZero() {
		return 0, false
	}
	if !*hasPrev {
		*hasPrev = true
		*prevVal = sample.Value
		*prevAt = sample.ScrapeTime
		return 0, false
	}
	if !sample.ScrapeTime.After(*prevAt) {
		return 0, false
	}
	delta := sample.Value - *prevVal
	if delta < 0 {
		// Counter reset (e.g. engine restart).
		delta = sample.Value
		if delta < 0 {
			delta = 0
		}
	}
	*prevVal = sample.Value
	*prevAt = sample.ScrapeTime
	return delta, true
}

func computeUncachedTokens(ep fwksched.Endpoint, promptTokens int64, uncachedKey, prefixKey fwkplugin.DataKey) int64 {
	if promptTokens < 0 {
		promptTokens = 0
	}
	if ep == nil {
		return promptTokens
	}
	if raw, ok := ep.Get(uncachedKey); ok {
		if u, ok := raw.(*attrconcurrency.UncachedRequestTokens); ok && u != nil && u.Tokens >= 0 {
			if promptTokens > 0 && u.Tokens > promptTokens {
				return promptTokens
			}
			return u.Tokens
		}
	}
	raw, ok := ep.Get(prefixKey)
	if !ok {
		return promptTokens
	}
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || info == nil || info.BlockSizeTokens() <= 0 {
		return promptTokens
	}
	blockSize := int64(info.BlockSizeTokens())
	matched := int64(info.CachedBlockCount()) * blockSize
	indexed := int64(info.TotalBlocks()) * blockSize
	uncached := indexed - matched
	if uncached < 0 {
		uncached = 0
	}
	tail := promptTokens - indexed
	if tail < 0 {
		tail = 0
	}
	total := uncached + tail
	if total > promptTokens {
		total = promptTokens
	}
	return total
}

func readInFlightCount(ep fwksched.Endpoint, key fwkplugin.DataKey) int64 {
	if ep == nil {
		return 0
	}
	raw, ok := ep.Get(key)
	if !ok {
		return 0
	}
	if load, ok := raw.(*attrconcurrency.InFlightLoad); ok && load != nil {
		return load.Requests
	}
	return 0
}
