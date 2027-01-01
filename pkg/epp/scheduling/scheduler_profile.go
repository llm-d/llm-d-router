/*
Copyright 2025 The Kubernetes Authors.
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

package scheduling

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

// internalSpanOpts is hoisted to avoid allocating a variadic option slice on
// every span start.
var internalSpanOpts = []trace.SpanStartOption{trace.WithSpanKind(trace.SpanKindInternal)}

// NewSchedulerProfile creates a new SchedulerProfile object and returns its pointer.
func NewSchedulerProfile() *SchedulerProfile {
	return &SchedulerProfile{
		filters: []fwksched.Filter{},
		scorers: []*WeightedScorer{},
		// picker remains nil since profile doesn't support multiple pickers
		pickMu: &sync.Mutex{},
	}
}

// SchedulerProfile provides a profile configuration for the scheduler which influence routing decisions.
type SchedulerProfile struct {
	name    string
	filters []fwksched.Filter
	scorers []*WeightedScorer
	picker  fwksched.Picker

	// reservers reserve the endpoint the picker selects, under
	// reservationName, as soon as the picker returns. Bound by
	// NewSchedulerWithConfig; empty means no reserving.
	reservers       []fwksched.EndpointReserver
	reservationName string
	// bound records that NewSchedulerWithConfig bound the profile, so the
	// scheduler leaves reserving its picks to the profile.
	bound bool
	// lockOnReserve gates pickMu around this profile's reserve when it runs
	// without pick-time scorers. It is true only when reservers are wired and
	// some profile re-reads the live load inside pickMu: then a reserve made
	// outside a pick critical section must be serialized against that reader.
	// Otherwise the reserve must stay lock-free. Reserving is not trivial
	// (plugin-state writes and tracker updates), so holding pickMu for it
	// queues a burst's reservations behind each other and each one becomes
	// visible later than the previous; with no locked reader nothing gains
	// from that serialization, and the delayed visibility reopens the herd.
	lockOnReserve bool
	// pickMu serializes the pick-time critical section: pick-time scorers,
	// picker and reservation. NewSchedulerWithConfig shares one mutex across
	// the profiles of a scheduler, because their picks can reserve the same
	// endpoints.
	pickMu *sync.Mutex
	// hasPickTimeScorers and hasPrePickScorers are computed in WithScorers
	// and AddPlugins (the two construction paths: programmatic and
	// config-loader) so the per-request path does not re-assert
	// PickTimeScorer on every scorer of every request.
	hasPickTimeScorers bool
	hasPrePickScorers  bool
}

// bindReservations makes the profile reserve every pick through reservers
// under the profile name the scheduler knows it by, and run its pick-time
// critical section under pickMu.
func (p *SchedulerProfile) bindReservations(name string, reservers []fwksched.EndpointReserver, pickMu *sync.Mutex, lockOnReserve bool) {
	p.reservationName = name
	p.reservers = reservers
	p.pickMu = pickMu
	p.lockOnReserve = lockOnReserve
	p.bound = true
}

// WithName sets the profile name that labels the profile's scheduler metrics.
func (p *SchedulerProfile) WithName(name string) *SchedulerProfile {
	p.name = name
	return p
}

// WithFilters sets the given filter plugins as the Filter plugins.
// if the SchedulerProfile has Filter plugins, this call replaces the existing plugins with the given ones.
func (p *SchedulerProfile) WithFilters(filters ...fwksched.Filter) *SchedulerProfile {
	p.filters = filters
	return p
}

// WithScorers sets the given scorer plugins as the Scorer plugins.
// if the SchedulerProfile has Scorer plugins, this call replaces the existing plugins with the given ones.
func (p *SchedulerProfile) WithScorers(scorers ...*WeightedScorer) *SchedulerProfile {
	p.scorers = scorers
	p.hasPickTimeScorers = false
	p.hasPrePickScorers = false
	for _, scorer := range scorers {
		if scorer.scoresAtPick() {
			p.hasPickTimeScorers = true
		} else {
			p.hasPrePickScorers = true
		}
	}
	return p
}

// WithPicker sets the given picker plugins as the Picker plugin.
// if the SchedulerProfile has Picker plugin, this call replaces the existing plugin with the given one.
func (p *SchedulerProfile) WithPicker(picker fwksched.Picker) *SchedulerProfile {
	p.picker = picker
	return p
}

// AddPlugins adds the given plugins to all scheduler plugins according to the interfaces each plugin implements.
// A plugin may implement more than one scheduler plugin interface.
// Special Case: In order to add a scorer, one must use the scorer.NewWeightedScorer function in order to provide a weight.
// if a scorer implements more than one interface, supplying a WeightedScorer is sufficient. The function will take the internal
// scorer object and register it to all interfaces it implements.
func (p *SchedulerProfile) AddPlugins(pluginObjects ...plugin.Plugin) error {
	for _, plugin := range pluginObjects {
		switch plugin.(type) {
		case fwksched.Filter, fwksched.Scorer, fwksched.Picker:
		default:
			return fmt.Errorf("plugin '%s' must implement Filter, Scorer, or Picker", plugin.TypedName())
		}
		if weightedScorer, ok := plugin.(*WeightedScorer); ok {
			p.scorers = append(p.scorers, weightedScorer)
			if weightedScorer.scoresAtPick() {
				p.hasPickTimeScorers = true
			} else {
				p.hasPrePickScorers = true
			}
			plugin = weightedScorer.Scorer // if we got WeightedScorer, unwrap the plugin
		} else if scorer, ok := plugin.(fwksched.Scorer); ok { // if we got a Scorer instead of WeightedScorer that's an error.
			return fmt.Errorf("failed to register scorer '%s' without a weight. follow function documentation to register a scorer", scorer.TypedName())
		}
		if filter, ok := plugin.(fwksched.Filter); ok {
			p.filters = append(p.filters, filter)
		}
		if picker, ok := plugin.(fwksched.Picker); ok {
			if p.picker != nil {
				return fmt.Errorf("failed to set '%s' as picker, already have a registered picker plugin '%s'", picker.TypedName(), p.picker.TypedName())
			}
			p.picker = picker
		}
	}
	return nil
}

func (p *SchedulerProfile) String() string {
	filterNames := make([]string, len(p.filters))
	for i, filter := range p.filters {
		filterNames[i] = filter.TypedName().String()
	}
	scorerNames := make([]string, len(p.scorers))
	for i, scorer := range p.scorers {
		scorerNames[i] = fmt.Sprintf("%s: %f", scorer.TypedName(), scorer.Weight())
	}

	return fmt.Sprintf(
		"{Filters: [%s], Scorers: [%s], Picker: %s}",
		strings.Join(filterNames, ", "),
		strings.Join(scorerNames, ", "),
		p.picker.TypedName(),
	)
}

// Run runs a SchedulerProfile. It invokes all the SchedulerProfile plugins for the given request in this
// order - Filters, Scorers, Picker - and then reserves the picked endpoint through the bound reservers.
// Scorers that opt into pick-time scoring (fwksched.PickTimeScorer) run after the other scorers, together
// with the picker and the reservation, in one critical section (see pickWithLiveLoad).
// After completing all, it returns the result.
func (p *SchedulerProfile) Run(ctx context.Context, request *fwksched.InferenceRequest, candidateEndpoints []fwksched.Endpoint) (*fwksched.ProfileRunResult, error) {
	return p.runWithLoggerAndTracer(ctx, log.FromContext(ctx), tracing.Tracer(TracerScope), request, candidateEndpoints)
}

func (p *SchedulerProfile) runWithLoggerAndTracer(ctx context.Context, logger logr.Logger, tracer trace.Tracer, request *fwksched.InferenceRequest, candidateEndpoints []fwksched.Endpoint) (*fwksched.ProfileRunResult, error) {
	var scopeBuf datalayer.ScopeBuffer

	endpoints, drainedBy := p.runFilterPlugins(ctx, logger, tracer, &scopeBuf, request, candidateEndpoints)
	if len(endpoints) == 0 {
		if _, ok := drainedBy.(fwkfc.SaturationDetector); ok {
			return nil, errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Msg:     "no candidate endpoint can accept the request within its capacity limit",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
			}
		}
		return nil, errcommon.Error{
			Code:    errcommon.ServiceUnavailable,
			Msg:     "no endpoints available for the given request",
			Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
		}
	}
	// if we got here, there is at least one endpoint to score
	endpoints, storage := p.runScorerPlugins(ctx, logger, tracer, &scopeBuf, request, endpoints)

	if p.hasPickTimeScorers {
		return p.pickWithLiveLoad(ctx, logger, tracer, &scopeBuf, request, endpoints, storage), nil
	}

	result := p.runPickerPlugin(ctx, logger, tracer, &scopeBuf, request, endpoints, storage)
	// Under the pick mutex, so a concurrent request in a sibling profile's
	// pickWithLiveLoad cannot re-score the live load before this reservation
	// lands (the burst race would otherwise reopen across profiles in mixed
	// configurations). With no reserver wired there is nothing to serialize
	// and nothing to reserve, so that path stays lock-free.
	if len(p.reservers) > 0 && p.lockOnReserve {
		p.pickMu.Lock()
		p.reserve(ctx, request, result)
		p.pickMu.Unlock()
	} else {
		p.reserve(ctx, request, result)
	}

	return result, nil
}

// pickWithLiveLoad runs the pick-time scorers, the picker and the reservation
// of the picked endpoint as one critical section: the load is read only after
// every earlier pick has been reserved, and this request's reservation lands
// before the next request reads it, so a concurrent burst is placed exactly
// as if its requests had been scheduled one at a time (see PickTimeScorer for
// the full rationale). The critical section holds only the pick-time scorers,
// the picker and the reservation; filters and the other scorers run
// concurrently before it.
func (p *SchedulerProfile) pickWithLiveLoad(ctx context.Context, logger logr.Logger, tracer trace.Tracer, scopeBuf *datalayer.ScopeBuffer, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint, storage []fwksched.ScoredEndpoint) *fwksched.ProfileRunResult {
	p.pickMu.Lock()
	defer p.pickMu.Unlock()

	endpoints, storage = p.addScores(ctx, logger, tracer, scopeBuf, request, endpoints, storage, true)
	result := p.runPickerPlugin(ctx, logger, tracer, scopeBuf, request, endpoints, storage)
	p.reserve(ctx, request, result)

	return result
}

// reserve reserves the picked endpoint through every bound reserver, so that
// requests scheduled concurrently observe the pick immediately instead of
// after the dispatch-time (PreRequest) accounting lands.
func (p *SchedulerProfile) reserve(ctx context.Context, request *fwksched.InferenceRequest, result *fwksched.ProfileRunResult) {
	if result == nil || len(result.TargetEndpoints) == 0 {
		return
	}
	for _, reserver := range p.reservers {
		reserver.ReserveProfileResult(ctx, request.RequestID, p.reservationName, result)
	}
}

// runFilterPlugins returns the endpoints left by the filters and, when none are
// left, the filter that removed the last of them.
func (p *SchedulerProfile) runFilterPlugins(ctx context.Context, logger logr.Logger, tracer trace.Tracer, scopeBuf *datalayer.ScopeBuffer, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) ([]fwksched.Endpoint, fwksched.Filter) {
	results := make([]fwksched.FilterResult, 0, len(p.filters))
	filteredEndpoints := endpoints
	var drainedBy fwksched.Filter
	debug := logger.V(logutil.DEBUG)
	debugEnabled := debug.Enabled()
	verbose := logger.V(logutil.VERBOSE)
	verboseEnabled := verbose.Enabled()
	if debugEnabled {
		debug.Info("Before running filter plugins", "endpoints", filteredEndpoints)
	}

	ctx, span := tracer.Start(ctx, semconv.LLMDEPPSpanFilterEndpoints, internalSpanOpts...)
	defer span.End()
	tracingActive := span.IsRecording()
	if tracingActive {
		span.SetAttributes(semconv.LLMDEPPFilterCandidateEndpoints(len(endpoints)))
		span.SetAttributes(requestSpanAttributes(request)...)
	}

	collector := decisionhistory.CollectorFromContext(ctx)
	for _, filter := range p.filters {
		typedName := filter.TypedName()
		if verboseEnabled {
			verbose.Info("Running filter plugin", "plugin", typedName)
		}
		// The violations are dropped: Filter has no error return, so a rejected
		// write cannot fail the request here. The scope has already dropped the
		// write, logged it, and counted it under
		// plugin_data_scope_violations_total, which is where a misdeclared filter
		// surfaces in production. Producers run under executePluginsAsDAG, which
		// does fail the request on one.
		scopedRequest, scoped, _ := scopeBuf.ScopeInvocation(logger, filterExtensionPoint, filter, request, filteredEndpoints)
		candidates := len(filteredEndpoints)
		before := time.Now()
		kept := callFilter(ctx, logger, filter, typedName, scopedRequest, scoped)
		metrics.RecordPluginProcessingLatency(filterExtensionPoint, typedName.Type, typedName.Name, time.Since(before))
		result := fwksched.FilterResult{Name: typedName.Name}
		// Unscope reuses the input slice from the preceding filter.
		if len(kept) < candidates {
			result.Removed = removedEndpoints(filteredEndpoints, kept)
		}
		results = append(results, result)
		filteredEndpoints = scopeBuf.Unscope(kept)
		// A counter panics on a negative Add, and a filter may return more
		// endpoints than it received.
		if eliminated := candidates - len(filteredEndpoints); eliminated > 0 {
			metrics.RecordSchedulerFilterEliminated(p.name, typedName.Type, typedName.Name, eliminated)
		}
		if collector != nil {
			collector.FilterRan(typedName.Type, typedName.Name, candidates, len(filteredEndpoints))
		}
		if debugEnabled {
			debug.Info("Completed running filter plugin successfully", "plugin", typedName, "endpoints", filteredEndpoints)
		}
		if len(filteredEndpoints) == 0 {
			if candidates > 0 {
				drainedBy = filter
			}
			if verboseEnabled {
				verbose.Info("Filter eliminated all endpoints", "plugin", typedName, "endpointsBefore", len(endpoints))
			}
			break
		}
	}
	if tracingActive {
		span.SetAttributes(semconv.LLMDEPPFilterFilteredEndpoints(len(filteredEndpoints)))
	}
	if verboseEnabled {
		verbose.Info("Completed running filter plugins", "remainingEndpoints", len(filteredEndpoints))
	}

	if request != nil && len(results) > 0 {
		request.PutAttribute(fwksched.FilterResultsKey(p.name), results)
	}
	return filteredEndpoints, drainedBy
}

func removedEndpoints(before, kept []fwksched.Endpoint) []fwkdl.ID {
	survivors := make(map[fwkdl.ID]struct{}, len(kept))
	for _, ep := range kept {
		if md := ep.GetMetadata(); md != nil {
			survivors[md.ID] = struct{}{}
		}
	}
	removed := make([]fwkdl.ID, 0, len(before)-len(kept))
	for _, ep := range before {
		if md := ep.GetMetadata(); md != nil {
			if _, ok := survivors[md.ID]; !ok {
				removed = append(removed, md.ID)
			}
		}
	}
	return removed
}

// runScorerPlugins runs the scorers that do not run at pick time and returns
// the candidate endpoints paired with their accumulated weighted scores,
// index-aligned: runPickerPlugin pairs endpoints[i] with storage[i].
func (p *SchedulerProfile) runScorerPlugins(ctx context.Context, logger logr.Logger, tracer trace.Tracer, scopeBuf *datalayer.ScopeBuffer, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) ([]fwksched.Endpoint, []fwksched.ScoredEndpoint) {
	storage := make([]fwksched.ScoredEndpoint, len(endpoints))
	// When every configured scorer runs at pick time (the all-pick-time
	// configuration), there is nothing to score in this phase: skip the
	// span and the loop instead of entering addScores only to skip every
	// scorer - the pick-time phase emits the scoring span. Profiles with
	// no scorers at all still emit the phase span, preserving the
	// telemetry contract.
	if !p.hasPrePickScorers && p.hasPickTimeScorers {
		return endpoints, storage
	}
	return p.addScores(ctx, logger, tracer, scopeBuf, request, endpoints, storage, false)
}

// addScores runs the scorers of one phase, the pick-time scorers when atPick
// is true and the other scorers otherwise, and accumulates their weighted
// scores into storage, returning endpoints and storage kept index-aligned
// (a scorer may score an endpoint the others did not, which grows both).
func (p *SchedulerProfile) addScores(ctx context.Context, logger logr.Logger, tracer trace.Tracer, scopeBuf *datalayer.ScopeBuffer, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint, storage []fwksched.ScoredEndpoint, atPick bool) ([]fwksched.Endpoint, []fwksched.ScoredEndpoint) {
	// Cache the leveled loggers and their enabled state once. The per-endpoint
	// Info call in the scoring loop below evaluates and boxes its variadic args
	// even when the verbosity gate would suppress output; on a 100-endpoint,
	// 4-scorer fleet that line alone accounted for ~80% of total allocations per
	// Scheduler.Schedule call. Guarding by Enabled() preserves debugging behavior
	// while removing the allocation when the level is off (the production default).
	debug := logger.V(logutil.DEBUG)
	debugEnabled := debug.Enabled()
	verbose := logger.V(logutil.VERBOSE)
	verboseEnabled := verbose.Enabled()
	completedMsg := "Completed running scorer plugins successfully"
	if atPick {
		// The candidates were already logged before the first scorer phase;
		// keep the critical section free of the endpoint dump.
		completedMsg = "Completed running pick-time scorer plugins successfully"
		if verboseEnabled {
			verbose.Info("Running pick-time scorer plugins")
		}
	} else if debugEnabled {
		debug.Info("Before running scorer plugins", "endpoints", endpoints)
	}

	// Parent span over the whole scorer chain. Per-scorer child spans (and any
	// plugin-internal spans) nest under it. Attributes are request- and
	// chain-level only; no per-endpoint keys, to keep span cardinality bounded.
	// The tracer is resolved once and threaded into runScorer so the per-scorer
	// spans reuse it rather than rebuilding instrumentation options per scorer.
	ctx, span := tracer.Start(ctx, semconv.LLMDEPPSpanScoring, internalSpanOpts...)
	defer span.End()
	// On the default (tracing-disabled) path Start returns a non-recording span;
	// skip all attribute and child-span construction so the scoring hot path
	// stays allocation-free, matching the rest of this package.
	tracingActive := span.IsRecording()
	if tracingActive {
		// Report the configured scorer count on both phases' spans (with a
		// pick-time scorer configured, addScores runs twice and each span
		// would otherwise report only its own phase's count, and the
		// attribute's documented meaning - the number of scorers configured
		// in the profile - would silently change between the two spans).
		span.SetAttributes(
			semconv.LLMDEPPScorerCount(len(p.scorers)),
			semconv.LLMDEPPScoringCandidateEndpoints(len(endpoints)),
		)
		span.SetAttributes(requestSpanAttributes(request)...)
	}

	// Accumulate weighted scores by ScopedEndpoint index instead of an
	// interface-keyed map. Keep resultEndpoints separate from endpoints so
	// an extra endpoint from one scorer does not leak into later scorers.
	// Keep resultEndpoints and storage index-aligned at the same length
	// because runPickerPlugin pairs endpoints[i] with storage[i].
	resultEndpoints := endpoints
	var indexByEndpoint map[fwksched.Endpoint]int

	collector := decisionhistory.CollectorFromContext(ctx)
	// Iterate through each scorer of this phase and accumulate the weighted scores.
	for _, scorer := range p.scorers {
		if scorer.scoresAtPick() != atPick {
			continue
		}
		typedName := scorer.TypedName()
		if verboseEnabled {
			verbose.Info("Running scorer plugin", "plugin", typedName)
		}
		scores := runScorer(ctx, logger, tracer, tracingActive, scopeBuf, scorer, request, endpoints)
		if collector != nil {
			collector.ScorerRan(typedName, scorer.Weight(), endpointScoresByID(scores))
		}
		for endpoint, score := range scores { // weight is relative to the sum of weights
			if debugEnabled {
				debug.Info("Calculated score", "plugin", typedName, "endpoint", endpoint.GetMetadata().ID, "score", score)
			}
			weighted := enforceScoreRange(score) * scorer.Weight()
			if se, ok := endpoint.(*datalayer.ScopedEndpoint); ok && scopeBuf.Owns(se) {
				storage[se.Index()].Score += weighted
				continue
			}
			unscoped := datalayer.UnscopeEndpoint(endpoint)
			if indexByEndpoint == nil {
				indexByEndpoint = make(map[fwksched.Endpoint]int, len(resultEndpoints))
				for i, ep := range resultEndpoints {
					indexByEndpoint[ep] = i
				}
			}
			if idx, ok := indexByEndpoint[unscoped]; ok {
				storage[idx].Score += weighted
			} else {
				indexByEndpoint[unscoped] = len(storage)
				resultEndpoints = append(resultEndpoints[:len(resultEndpoints):len(resultEndpoints)], unscoped)
				grown := make([]fwksched.ScoredEndpoint, len(storage)+1)
				copy(grown, storage)
				grown[len(storage)] = fwksched.ScoredEndpoint{Score: weighted}
				storage = grown
			}
		}
		if debugEnabled {
			debug.Info("Completed running scorer plugin successfully", "plugin", typedName)
		}
	}
	if verboseEnabled {
		verbose.Info(completedMsg)
	}

	return resultEndpoints, storage
}

// runScorer invokes a single weighted scorer and records its latency metric.
// The returned map is the scorer's own, keyed by scoped endpoints; the caller
// unwraps each key with datalayer.UnscopeEndpoint.
// When tracing is active it wraps the call in a scorer.<type> span
// annotated with the scorer's identity, weight, candidate count, and aggregate
// score signals; aggregates are derived from the returned score map only, with
// no per-endpoint attribute keys, to keep span cardinality bounded. When
// tracing is inactive no span or attribute work is performed.
func runScorer(ctx context.Context, logger logr.Logger, tracer trace.Tracer, tracingActive bool, scopeBuf *datalayer.ScopeBuffer, scorer *WeightedScorer, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	typedName := scorer.TypedName()

	// Scope against the wrapped plugin, not the WeightedScorer: the wrapper
	// embeds the Scorer interface, which does not carry Produces/Consumes, so
	// scoping the wrapper would hide every declaration the scorer makes.
	// violations dropped: Score has no error return, see runFilterPlugins
	scopedRequest, scoped, _ := scopeBuf.ScopeInvocation(logger, scorerExtensionPoint, scorer.Scorer, request, endpoints)

	if !tracingActive {
		before := time.Now()
		scores := callScorer(ctx, logger, scorer, typedName, scopedRequest, scoped)
		metrics.RecordPluginProcessingLatency(scorerExtensionPoint, typedName.Type, typedName.Name, time.Since(before))
		return scores
	}

	ctx, span := tracer.Start(ctx, "scorer."+typedName.Type, internalSpanOpts...)
	defer span.End()
	span.SetAttributes(
		semconv.LLMDEPPScorerType(typedName.Type),
		semconv.LLMDEPPScorerName(typedName.Name),
		semconv.LLMDEPPScorerWeight(scorer.Weight()),
		semconv.LLMDEPPScorerCandidateEndpoints(len(endpoints)),
	)

	before := time.Now()
	scores := callScorer(ctx, logger, scorer, typedName, scopedRequest, scoped)
	metrics.RecordPluginProcessingLatency(scorerExtensionPoint, typedName.Type, typedName.Name, time.Since(before))

	if len(scores) > 0 {
		var maxScore, totalScore float64
		first := true
		for _, s := range scores {
			if first || s > maxScore {
				maxScore = s
			}
			first = false
			totalScore += s
		}
		span.SetAttributes(
			semconv.LLMDEPPScorerScoreMax(maxScore),
			semconv.LLMDEPPScorerScoreAvg(totalScore/float64(len(scores))),
			semconv.LLMDEPPScorerEndpointsScored(len(scores)),
		)
	}

	return scores
}

func requestSpanAttributes(request *fwksched.InferenceRequest) []attribute.KeyValue {
	if request == nil {
		return nil
	}
	attributes := make([]attribute.KeyValue, 0, 2)
	if request.TargetModel != "" {
		attributes = append(attributes, semconv.GenAIRequestModel(request.TargetModel))
	}
	if clientRequestID := request.Headers[reqcommon.RequestIDHeaderKey]; clientRequestID != "" {
		attributes = append(attributes, semconv.GenAIRequestID(clientRequestID))
	}
	return attributes
}

// runPickerPlugin scopes candidates for the picker and restores the underlying
// endpoints in storage after Pick returns. Callers must pass index-aligned
// endpoints and storage slices of equal length.
func (p *SchedulerProfile) runPickerPlugin(ctx context.Context, logger logr.Logger, tracer trace.Tracer, scopeBuf *datalayer.ScopeBuffer, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint, storage []fwksched.ScoredEndpoint) *fwksched.ProfileRunResult {
	n := len(storage)
	if len(endpoints) != n {
		logger.Error(fmt.Errorf("mismatched endpoints (%d) and scored storage (%d)", len(endpoints), n),
			"Clamping picker candidates to shorter slice")
		n = min(len(endpoints), n)
		endpoints = endpoints[:n]
		storage = storage[:n]
	}
	// The picker sees each candidate through a scope until it returns; storage
	// is then restored in place, so ScoredCandidates and any target pointing
	// into storage carry the underlying endpoint. Violations dropped: Pick has
	// no error return, see runFilterPlugins.
	scoped, _ := scopeBuf.Scope(logger, pickerExtensionPoint, p.picker, endpoints)
	scoredEndpoints := make([]*fwksched.ScoredEndpoint, n)
	for i := range n {
		storage[i].Endpoint = scoped[i]
		scoredEndpoints[i] = &storage[i]
	}
	typedName := p.picker.TypedName()
	debug := logger.V(logutil.DEBUG)
	debugEnabled := debug.Enabled()
	if verbose := logger.V(logutil.VERBOSE); verbose.Enabled() {
		verbose.Info("Running picker plugin", "plugin", typedName)
	}
	if debugEnabled {
		debug.Info("Candidate pods for picking", "endpoints-weighted-score", fwksched.EndpointScores(scoredEndpoints))
	}

	ctx, span := tracer.Start(ctx, semconv.LLMDEPPSpanPickEndpoints, internalSpanOpts...)
	defer span.End()

	if span.IsRecording() {
		span.SetAttributes(semconv.LLMDEPPPickerCandidateEndpoints(len(scoredEndpoints)))
		// The picker almost always returns a single target, so its count carries
		// little signal. The score distribution across the strongest candidates is
		// what explains why an endpoint was chosen, so record the highest-scoring
		// few (names with their weighted scores). Captured before Pick because
		// pickers reorder scoredEndpoints in place.
		if names, scores := topScoredEndpoints(scoredEndpoints, maxTracedEndpointScores); len(names) > 0 {
			span.SetAttributes(
				semconv.LLMDEPPPickerTopEndpoints(names),
				semconv.LLMDEPPPickerTopScores(scores),
			)
		}
		span.SetAttributes(requestSpanAttributes(request)...)
	}

	before := time.Now()
	result := callPicker(ctx, logger, p.picker, typedName, scoredEndpoints)
	metrics.RecordPluginProcessingLatency(pickerExtensionPoint, typedName.Type, typedName.Name, time.Since(before))
	for i := range storage {
		storage[i].Endpoint = endpoints[i]
	}
	if debugEnabled {
		debug.Info("Completed running picker plugin successfully", "plugin", typedName, "result", result)
	}

	if result != nil {
		result.TargetEndpoints = datalayer.Unscope(result.TargetEndpoints)
		// Record the complete candidate set, which pickers narrow to their
		// selection. Pickers reorder and truncate the pointer slice, never the
		// backing array, so storage still holds every scored candidate.
		result.ScoredCandidates = storage
		if span.IsRecording() && len(result.TargetEndpoints) > 0 {
			targets := make([]string, len(result.TargetEndpoints))
			for i, ep := range result.TargetEndpoints {
				targets[i] = endpointID(ep)
			}
			span.SetAttributes(semconv.LLMDEPPPickerTargetEndpoints(targets))
		}
	}

	if c := decisionhistory.CollectorFromContext(ctx); c != nil {
		names, topScores := topScoredEndpoints(scoredEndpoints, c.TopK())
		var targets []string
		if result != nil {
			targets = make([]string, len(result.TargetEndpoints))
			for i, endpoint := range result.TargetEndpoints {
				targets[i] = endpointID(endpoint)
			}
		}
		c.Picked(names, topScores, targets)
	}

	return result
}

// endpointID returns the endpoint's ID, or an empty string when the endpoint
// carries no metadata.
func endpointID(endpoint fwksched.Endpoint) string {
	if metadata := endpoint.GetMetadata(); metadata != nil {
		return metadata.ID.String()
	}
	return ""
}

// endpointScoresByID rekeys a scorer's per-endpoint scores by endpoint ID for
// decision recording. Only called when a decision collector is present.
func endpointScoresByID(scores map[fwksched.Endpoint]float64) map[string]float64 {
	byID := make(map[string]float64, len(scores))
	for endpoint, score := range scores {
		byID[endpointID(endpoint)] = score
	}
	return byID
}

// topScoredEndpoints returns the names and weighted scores of the highest
// scoring candidates, ordered by descending score with the endpoint name as a
// stable tiebreaker and capped at limit. The returned slices are index-aligned.
func topScoredEndpoints(scored []*fwksched.ScoredEndpoint, limit int) ([]string, []float64) {
	ranked := make([]*fwksched.ScoredEndpoint, len(scored))
	copy(ranked, scored)
	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].Score != ranked[j].Score {
			return ranked[i].Score > ranked[j].Score
		}
		return endpointID(ranked[i]) < endpointID(ranked[j])
	})
	if limit < len(ranked) {
		ranked = ranked[:limit]
	}
	names := make([]string, len(ranked))
	scores := make([]float64, len(ranked))
	for i, se := range ranked {
		names[i] = endpointID(se)
		scores[i] = se.Score
	}
	return names, scores
}

func enforceScoreRange(score float64) float64 {
	if !(score >= 0) { // NaN also fails this comparison.
		return 0
	}
	if score > 1 {
		return 1
	}
	return score
}
