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

// Package prefixcacheaware provides an Admitter for cache-aware load shedding:
// it denies cache-cold sheddable requests while the pool is near saturation.
// A request is sheddable when its priority is below sheddablePriorityBelow
// (default 0); the others are admitted. Below the shed threshold every
// sheddable request is admitted. At or above it, a sheddable request is
// admitted when some endpoint has a prefix cache hit ratio of at least
// minHitRatio, when the prompt is shorter than one KV block, or when it is
// under minUncachedTokens. Otherwise it is denied with the typed error flow
// control uses for a saturated pool (429 by default, 503 optional, reason
// "rejected-saturated"). The status and reason header match that backpressure.
// The body is the fixed string "pool saturated, request rejected".
//
// The Admitter runs after the screeners and before the scheduler. Saturation is
// read on the post-screener pool. The hit-ratio and uncached-token checks use
// the pods the referenced detector's Filter keeps, including that filter's
// fail-open result. A detector that does not implement Filter contributes every
// post-screener pod to those checks. The admitter does not narrow the candidate
// set. Profile filters other than this detector still run later, inside the
// scheduler.
package prefixcacheaware

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"

	"github.com/prometheus/client_golang/prometheus"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

const (
	PluginType = "prefix-cache-aware-admitter"
)

var (
	_ fwkrh.Admitter           = &Plugin{}
	_ fwkplugin.ConsumerPlugin = &Plugin{}
)

// Plugin is the prefix-cache-aware admitter.
type Plugin struct {
	typedName                    fwkplugin.TypedName
	config                       Config
	errorCode                    string
	detector                     flowcontrol.SaturationDetector
	prefixMatchDataKey           fwkplugin.DataKey
	uncachedRequestTokensDataKey fwkplugin.DataKey
	saturationGauge              prometheus.Gauge
	hold                         *holdState
}

// Factory builds the admitter. The referenced detector must already be
// instantiated; the config loader guarantees this through the pluginRef tag.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	raw, err := ConfigParser(rawParameters, handle)
	if err != nil {
		return nil, err
	}
	config := raw.(*Config)
	if handle == nil {
		return nil, fmt.Errorf("%s requires a plugin handle to resolve saturationDetectorRef", PluginType)
	}
	p := handle.Plugin(config.SaturationDetectorRef)
	if p == nil {
		return nil, fmt.Errorf("saturationDetectorRef plugin not found: %s", config.SaturationDetectorRef)
	}
	det, ok := p.(flowcontrol.SaturationDetector)
	if !ok {
		return nil, fmt.Errorf("plugin %s must implement flowcontrol.SaturationDetector", config.SaturationDetectorRef)
	}
	if err := registerMetrics(handle.Metrics()); err != nil {
		return nil, err
	}
	return New(name, *config, det)
}

// New builds the admitter around an already resolved detector. It validates
// the config, so a caller cannot end up with an empty error code.
func New(name string, config Config, det flowcontrol.SaturationDetector) (*Plugin, error) {
	if err := config.validate(); err != nil {
		return nil, fmt.Errorf("invalid config: %w", err)
	}
	if det == nil {
		return nil, errors.New("saturation detector is required")
	}
	code, err := config.errorCode()
	if err != nil {
		return nil, err
	}
	return &Plugin{
		typedName:                    fwkplugin.TypedName{Type: PluginType, Name: name},
		config:                       config,
		errorCode:                    code,
		detector:                     det,
		prefixMatchDataKey:           attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(config.PrefixMatchInfoProducerName),
		uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
		saturationGauge:              observedSaturation.WithLabelValues(name),
		hold:                         newHoldState(),
	}, nil
}

func (p *Plugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

// Consumes declares the endpoint attributes the admitter and its detector read.
// Admit runs on endpoints scoped to this declaration, and the detector reads
// those same endpoints, so a key the detector consumes has to be declared here
// or the scope rejects the read. UncachedRequestTokens is required only when
// the small-request exemption is on; a missing value never exempts a request
// (see smallestUncached).
func (p *Plugin) Consumes() fwkplugin.DataDependencies {
	deps := fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			p.prefixMatchDataKey: attrprefix.PrefixCacheMatchInfo{},
		},
		Optional: map[fwkplugin.DataKey]any{},
	}
	if p.config.MinUncachedTokens > 0 {
		deps.Required[p.uncachedRequestTokensDataKey] = attrconcurrency.UncachedRequestTokens{}
	}
	mergeDetectorDeps(&deps, p.detector, map[flowcontrol.SaturationDetector]struct{}{})
	return deps
}

// childDetectors is implemented by a composite saturation detector that does not
// itself implement ConsumerPlugin. The children carry the data keys.
type childDetectors interface {
	ChildDetectors() []flowcontrol.SaturationDetector
}

// mergeDetectorDeps copies a detector's Consumes declarations into deps. A key
// the detector requires is required here, and is removed from Optional when the
// admitter had put it there. Children of a composite are visited first.
func mergeDetectorDeps(deps *fwkplugin.DataDependencies, det flowcontrol.SaturationDetector, seen map[flowcontrol.SaturationDetector]struct{}) {
	if det == nil {
		return
	}
	if _, ok := seen[det]; ok {
		return
	}
	seen[det] = struct{}{}
	if src, ok := det.(childDetectors); ok {
		for _, child := range src.ChildDetectors() {
			mergeDetectorDeps(deps, child, seen)
		}
	}
	consumer, ok := det.(fwkplugin.ConsumerPlugin)
	if !ok {
		return
	}
	child := consumer.Consumes()
	for key, value := range child.Required {
		deps.Required[key] = value
		delete(deps.Optional, key)
	}
	for key, value := range child.Optional {
		if _, required := deps.Required[key]; required {
			continue
		}
		deps.Optional[key] = value
	}
}

// shedMessage is the response body of a shed. It is deliberately the generic
// saturation wording: the decision inputs go to the debug log, not to the client.
const shedMessage = "pool saturated, request rejected"

// Admit applies the shed rule. It returns nil to admit, or a typed
// errcommon.Error carrying the configured status code and the
// rejected-saturated reason header to deny. See the package documentation.
//
// A nil request is admitted without reading saturation. An empty candidate
// list is too: the detectors report 1.0 for no endpoints and publish series
// with an empty stage, which flow control deletes after a real sample. A
// sheddable request on that list records not_applicable. Any other request
// updates the saturation gauge. A request that is not sheddable is then
// admitted. With the default sheddablePriorityBelow of 0 that is the split the
// other admitters use: only priority < 0 can be shed.
// The prefix match and the uncached token count are read from the endpoints.
func (p *Plugin) Admit(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	if request == nil {
		return nil
	}
	if len(endpoints) == 0 {
		if p.sheddable(request) {
			recordDecision(p.typedName.Name, outcomeNotApplicable)
		}
		return nil
	}

	if p.holdEnabled() {
		// Hold decides before Admit; a held request is never shed.
		return nil
	}
	logger := log.FromContext(ctx).V(logutil.DEBUG)
	saturation := p.poolSaturation(ctx, endpoints)
	p.recordSaturation(saturation)
	if !p.sheddable(request) {
		return nil
	}
	if saturation < p.config.ShedThreshold {
		recordDecision(p.typedName.Name, outcomeAdmittedBelowThreshold)
		return nil
	}

	kept := p.decisionEndpoints(ctx, request, endpoints)
	hot, bestHit, subBlock := p.classify(kept)

	if hot > 0 {
		logger.Info("PrefixCacheAwareAdmitter: shedding, hot request admitted",
			"saturation", saturation, "hotEndpoints", hot, "endpoints", len(endpoints))
		recordDecision(p.typedName.Name, outcomeAdmittedHot)
		return nil
	}

	// A prompt shorter than one KV block has no prefix to protect and almost no
	// prefill. Missing prefix data stays cold: only a present attribute with
	// TotalBlocks == 0 takes this branch.
	if subBlock {
		logger.Info("PrefixCacheAwareAdmitter: shedding, sub-block prompt admitted",
			"saturation", saturation, "endpoints", len(endpoints))
		recordDecision(p.typedName.Name, outcomeAdmittedSubBlock)
		return nil
	}

	if p.config.MinUncachedTokens > 0 {
		if smallest, known := p.smallestUncached(kept); known && smallest < p.config.MinUncachedTokens {
			logger.Info("PrefixCacheAwareAdmitter: shedding, small request exempt",
				"saturation", saturation, "uncachedTokens", smallest, "minUncachedTokens", p.config.MinUncachedTokens)
			recordDecision(p.typedName.Name, outcomeAdmittedSmallRequest)
			return nil
		}
	}

	logger.Info("PrefixCacheAwareAdmitter: shedding cold request",
		"saturation", saturation, "bestHitRatio", bestHit, "minHitRatio", p.config.MinHitRatio, "endpoints", len(endpoints))
	recordDecision(p.typedName.Name, outcomeShedCold)
	return errcommon.Error{
		Code:    p.errorCode,
		Msg:     shedMessage,
		Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
	}
}

// sheddable reports whether the shed rule applies to the request.
func (p *Plugin) sheddable(request *fwksched.InferenceRequest) bool {
	return request.Objectives.Priority < p.config.SheddablePriorityBelow
}

// decisionEndpoints is the set the hit-ratio and uncached-token checks use.
// Saturation stays on the post-screener list: it is the pool signal, and flow
// control reads it before profile filters run. When the referenced detector
// implements Filter, these checks use the pods Filter returns. That includes
// its fail-open result, where an empty kept list is replaced by the original
// list, so a home pod the scheduler will consider again still counts. A profile
// filter that is not this detector is not visible here.
func (p *Plugin) decisionEndpoints(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	filter, ok := p.detector.(fwksched.Filter)
	if !ok {
		return endpoints
	}
	return filter.Filter(ctx, request, endpoints)
}

// classify reports how many endpoints meet H, the best hit ratio among endpoints
// whose prompt spans at least one block, and whether every present prefix
// attribute describes a sub-block prompt.
func (p *Plugin) classify(endpoints []fwksched.Endpoint) (hot int, bestHit float64, subBlock bool) {
	sawBlocks := false
	sawEmpty := false
	for _, ep := range endpoints {
		info, ok := p.prefixMatch(ep)
		if !ok {
			continue
		}
		if info.TotalBlocks() <= 0 {
			sawEmpty = true
			continue
		}
		sawBlocks = true
		ratio := float64(info.MatchBlocks()) / float64(info.TotalBlocks())
		bestHit = max(bestHit, ratio)
		if ratio >= p.config.MinHitRatio {
			hot++
		}
	}
	return hot, bestHit, sawEmpty && !sawBlocks
}

func (p *Plugin) prefixMatch(ep fwksched.Endpoint) (*attrprefix.PrefixCacheMatchInfo, bool) {
	if ep == nil {
		return nil, false
	}
	raw, ok := ep.Get(p.prefixMatchDataKey)
	if !ok {
		return nil, false
	}
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || info == nil {
		return nil, false
	}
	return info, true
}

// uncachedTokens reads the request's uncached token projection on one endpoint.
// The second result is false when the endpoint has no such attribute.
func (p *Plugin) uncachedTokens(ep fwksched.Endpoint) (int64, bool) {
	raw, ok := ep.Get(p.uncachedRequestTokensDataKey)
	if !ok {
		return 0, false
	}
	tokens, ok := raw.(*attrconcurrency.UncachedRequestTokens)
	if !ok || tokens == nil {
		return 0, false
	}
	return tokens.Tokens, true
}

// smallestUncached is the uncached token count of the request on the endpoint
// where it is cheapest, i.e. the least prefill the pool would have to do for it.
// Endpoints without the attribute are skipped; if none has it the count is
// unknown and the caller must not exempt the request on the strength of it.
func (p *Plugin) smallestUncached(endpoints []fwksched.Endpoint) (smallest int64, known bool) {
	smallest = math.MaxInt64
	for _, ep := range endpoints {
		if ep == nil {
			continue
		}
		if tokens, ok := p.uncachedTokens(ep); ok {
			smallest = min(smallest, tokens)
			known = true
		}
	}
	return smallest, known
}

// poolSaturation evaluates S the way flow control does: per pipeline stage,
// taking the maximum. Averaging prefill and decode endpoints together would let
// an idle decode tier hide a saturated prefill tier (or the reverse), and a
// stage-scoped composite detector would lose its stage selection. Interleaved
// endpoints serve both stages and count in both, as in flow control. A pool
// with no endpoint in either stage (encode-only or unrecognised roles) is
// evaluated whole. Mirrors pkg/epp/flowcontrol/controller/internal/processor.go.
func (p *Plugin) poolSaturation(ctx context.Context, endpoints []fwksched.Endpoint) float64 {
	prefill, decode, interleaved := partitionByStage(endpoints)
	prefill = append(prefill, interleaved...)
	decode = append(decode, interleaved...)

	saturation := -1.0
	for _, stage := range []struct {
		name      string
		endpoints []fwkdl.Endpoint
	}{
		{flowcontrol.SaturationStagePrefill, prefill},
		{flowcontrol.SaturationStageDecode, decode},
	} {
		if len(stage.endpoints) == 0 {
			continue
		}
		saturation = max(saturation, p.detector.Saturation(flowcontrol.WithSaturationStage(ctx, stage.name), stage.endpoints))
	}
	if saturation < 0 {
		return p.detector.Saturation(ctx, asPool(endpoints))
	}
	return saturation
}

// partitionByStage buckets endpoints by their llm-d.ai/role label. No label or
// no metadata counts as decode, so a monolithic pool is one decode stage.
// Encode-only and unrecognised roles receive no prefill or decode traffic and
// are left out so they do not dilute either stage.
func partitionByStage(endpoints []fwksched.Endpoint) (prefill, decode, interleaved []fwkdl.Endpoint) {
	n := len(endpoints)
	wrappers := make([]poolEndpoint, n)
	prefill = make([]fwkdl.Endpoint, 0, n)
	decode = make([]fwkdl.Endpoint, 0, n)
	interleaved = make([]fwkdl.Endpoint, 0, n)
	for i, ep := range endpoints {
		if ep == nil {
			continue
		}
		wrappers[i].Endpoint = ep
		wrapped := &wrappers[i]
		role, labeled := "", false
		if meta := ep.GetMetadata(); meta != nil {
			role, labeled = meta.Labels[bylabel.RoleLabel]
		}
		if !labeled {
			decode = append(decode, wrapped)
			continue
		}
		switch role {
		case bylabel.RolePrefill, bylabel.RoleEncodePrefill:
			prefill = append(prefill, wrapped)
		case bylabel.RoleDecode:
			decode = append(decode, wrapped)
		case bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode:
			interleaved = append(interleaved, wrapped)
		}
	}
	return prefill, decode, interleaved
}

// poolEndpoint adapts a scheduling endpoint to the datalayer endpoint the
// detector's Saturation method reads. Updates are not supported and not needed.
// Pointer receivers share one backing array across the stage slices.
type poolEndpoint struct {
	fwksched.Endpoint
}

var _ fwkdl.Endpoint = (*poolEndpoint)(nil)

func (e *poolEndpoint) GetAttributes() fwkdl.AttributeMap      { return e.Endpoint }
func (e *poolEndpoint) UpdateMetadata(*fwkdl.EndpointMetadata) {}
func (e *poolEndpoint) UpdateMetrics(*fwkdl.Metrics)           {}

func asPool(endpoints []fwksched.Endpoint) []fwkdl.Endpoint {
	wrappers := make([]poolEndpoint, len(endpoints))
	pool := make([]fwkdl.Endpoint, 0, len(endpoints))
	for i, ep := range endpoints {
		if ep == nil {
			continue
		}
		wrappers[i].Endpoint = ep
		pool = append(pool, &wrappers[i])
	}
	return pool
}
