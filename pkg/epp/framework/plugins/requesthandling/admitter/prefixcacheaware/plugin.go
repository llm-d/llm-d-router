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
// Requests with priority >= 0 are admitted. Below the shed threshold every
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
	inFlightLoadDataKey          fwkplugin.DataKey
	uncachedRequestTokensDataKey fwkplugin.DataKey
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
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
		uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
	}, nil
}

func (p *Plugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

// Consumes declares the endpoint attributes the admitter and its detector read.
// UncachedRequestTokens is required only when the small-request exemption is
// on; a missing value never exempts a request (see smallestUncached).
func (p *Plugin) Consumes() fwkplugin.DataDependencies {
	deps := fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			p.prefixMatchDataKey:  attrprefix.PrefixCacheMatchInfo{},
			p.inFlightLoadDataKey: attrconcurrency.InFlightLoad{},
		},
		Optional: map[fwkplugin.DataKey]any{},
	}
	if p.config.MinUncachedTokens > 0 {
		deps.Required[p.uncachedRequestTokensDataKey] = attrconcurrency.UncachedRequestTokens{}
	} else {
		deps.Optional[p.uncachedRequestTokensDataKey] = attrconcurrency.UncachedRequestTokens{}
	}
	return deps
}

// shedMessage is the response body of a shed. It is deliberately the generic
// saturation wording: the decision inputs go to the debug log, not to the client.
const shedMessage = "pool saturated, request rejected"

// Admit applies the shed rule. It returns nil to admit, or a typed
// errcommon.Error carrying the configured status code and the
// rejected-saturated reason header to deny. See the package documentation.
//
// A nil request is admitted without reading saturation. Any other request
// updates the saturation gauge. Priority >= 0 is then admitted. That is the
// same sheddable split the other admitters use: only priority < 0 can be shed.
// The prefix match and the uncached token count are read from the endpoints.
func (p *Plugin) Admit(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	if request == nil {
		return nil
	}

	logger := log.FromContext(ctx).V(logutil.DEBUG)
	saturation := p.poolSaturation(ctx, endpoints)
	recordSaturation(p.typedName.Name, saturation)
	if request.Objectives.Priority >= 0 {
		return nil
	}
	if len(endpoints) == 0 {
		recordDecision(p.typedName.Name, outcomeNotApplicable)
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
	for _, ep := range endpoints {
		if ep == nil {
			continue
		}
		role := ""
		if meta := ep.GetMetadata(); meta != nil && meta.Labels != nil {
			role = meta.Labels[bylabel.RoleLabel]
		}
		switch role {
		case bylabel.RolePrefill, bylabel.RoleEncodePrefill:
			prefill = append(prefill, poolEndpoint{ep})
		case bylabel.RoleDecode, "":
			decode = append(decode, poolEndpoint{ep})
		case bylabel.RolePrefillDecode, bylabel.RoleEncodePrefillDecode:
			interleaved = append(interleaved, poolEndpoint{ep})
		}
	}
	return prefill, decode, interleaved
}

// poolEndpoint adapts a scheduling endpoint to the datalayer endpoint the
// detector's Saturation method reads. Updates are not supported and not needed.
type poolEndpoint struct {
	fwksched.Endpoint
}

func (e poolEndpoint) GetAttributes() fwkdl.AttributeMap      { return e.Endpoint }
func (e poolEndpoint) UpdateMetadata(*fwkdl.EndpointMetadata) {}
func (e poolEndpoint) UpdateMetrics(*fwkdl.Metrics)           {}

func asPool(endpoints []fwksched.Endpoint) []fwkdl.Endpoint {
	pool := make([]fwkdl.Endpoint, 0, len(endpoints))
	for _, ep := range endpoints {
		if ep != nil {
			pool = append(pool, poolEndpoint{ep})
		}
	}
	return pool
}
