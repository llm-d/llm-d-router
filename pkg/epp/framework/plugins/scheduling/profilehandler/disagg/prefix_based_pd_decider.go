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

package disagg

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

const (
	// PrefixBasedPDDeciderPluginType is the type-name of the prefixBasedPDDecider plugin.
	PrefixBasedPDDeciderPluginType = "prefix-based-pd-decider"
)

// PrefixBasedPDDeciderConfig holds the configuration for the prefixBasedPDDecider plugin.
type PrefixBasedPDDeciderConfig struct {
	// NonCachedTokens non cached minimum tokens that triggers disaggregated PD
	NonCachedTokens int `json:"nonCachedTokens"`

	// PromptTokens is the minimum estimated prompt length in tokens (approximated
	// as character-count / AverageCharactersPerToken) required before applying
	// prefix-cache-based disaggregation logic. Zero disables this prompt-length gate.
	PromptTokens int `json:"promptTokens"`

	// PrefixMatchInfoProducerName selects which prefix-cache producer's
	// PrefixCacheMatchInfo to read on the decode endpoint. Empty defaults to the
	// approximate-prefix producer.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`

	// PrefillBusyTokens is the number of tokens in flight at which a prefill
	// endpoint counts as busy. When the endpoint picked by the prefill profile
	// is busy, the decode endpoint prefills the request. Zero disables this
	// check.
	PrefillBusyTokens int64 `json:"prefillBusyTokens,omitempty"`

	// DecodeKVCacheUtilThreshold keeps the prefill on a busy prefill endpoint
	// when the decode endpoint's KV cache utilization is at or above this
	// fraction, or its latest scrape did not report it. It needs
	// PrefillBusyTokens. Zero sets no limit.
	DecodeKVCacheUtilThreshold float64 `json:"decodeKVCacheUtilThreshold,omitempty"`

	// InFlightLoadProducerName selects the in-flight load producer whose
	// InFlightLoad PrefillBusyTokens is compared with. Empty defaults to the
	// inflight-load-producer.
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`
}

func (p PrefixBasedPDDeciderConfig) validate() error {
	if p.NonCachedTokens < 0 {
		return errors.New("nonCachedTokens parameter of prefix disaggregation decider cannot be negative")
	}

	if p.PromptTokens < 0 {
		return errors.New("promptTokens parameter of prefix disaggregation decider cannot be negative")
	}

	if p.PrefillBusyTokens < 0 {
		return errors.New("prefillBusyTokens parameter of prefix disaggregation decider cannot be negative")
	}

	if p.DecodeKVCacheUtilThreshold < 0 || p.DecodeKVCacheUtilThreshold > 1 {
		return errors.New("decodeKVCacheUtilThreshold parameter of prefix disaggregation decider must be between 0 and 1")
	}

	if p.DecodeKVCacheUtilThreshold > 0 && p.PrefillBusyTokens == 0 {
		return errors.New("decodeKVCacheUtilThreshold parameter of prefix disaggregation decider needs prefillBusyTokens")
	}

	return nil
}

// compile-time type assertions
var (
	_ deciderPlugin           = &PrefixBasedPDDecider{}
	_ fwkrh.PreRequest        = &PrefixBasedPDDecider{}
	_ plugin.ConsumerPlugin   = &PrefixBasedPDDecider{}
	_ plugin.ProducerPlugin   = &PrefixBasedPDDecider{}
	_ prefixMatchInfoConsumer = &PrefixBasedPDDecider{}
	_ prefillPickDecider      = &PrefixBasedPDDecider{}
)

// remotePrefillDecisionAttributeKey memoizes the needsRemotePrefill outcome on
// the request so PreRequest can reuse the decision that disaggregate computed
// earlier in scheduling.
var remotePrefillDecisionAttributeKey = plugin.NewDataKey("remote-prefill-decision", PrefixBasedPDDeciderPluginType)

type remotePrefillDecision struct {
	endpointID fwkdl.ID
	needs      bool
	err        error
}

// PrefixBasedPDDecider is a PD decider plugin which decision is based prefix aware
type PrefixBasedPDDecider struct {
	typedName         plugin.TypedName
	config            PrefixBasedPDDeciderConfig
	prefixMatchInfoDK plugin.DataKey
	inFlightLoadDK    plugin.DataKey
}

// PrefixBasedPDDeciderPluginFactory defines the factory function for creating
// a new instance of the prefixBasedPDDecider.
func PrefixBasedPDDeciderPluginFactory(name string, rawParameters *json.Decoder,
	handle plugin.Handle) (plugin.Plugin, error) {
	config := PrefixBasedPDDeciderConfig{
		NonCachedTokens: 0,
		PromptTokens:    0,
	}

	if rawParameters != nil {
		if err := rawParameters.Decode(&config); err != nil {
			return nil, fmt.Errorf("failed to parse %s plugin config: %w", PrefixBasedPDDeciderPluginType, err)
		}
	}

	decider, err := NewPrefixBasedPDDecider(config)
	if err != nil {
		return nil, fmt.Errorf("failed to create %s plugin: %w", PrefixBasedPDDeciderPluginType, err)
	}

	return decider.WithName(name), nil
}

// NewPrefixBasedPDDecider initializes a NewPrefixBasedPDDecider prefix based PD decider Plugin and returns its pointer.
// If the configuration is invalid an error is returned.
func NewPrefixBasedPDDecider(config PrefixBasedPDDeciderConfig) (*PrefixBasedPDDecider, error) {
	if err := config.validate(); err != nil {
		return nil, err
	}

	if config.NonCachedTokens == 0 {
		log.Log.Info("Prefix-based PD disabled (NonCachedTokens=0)")
	}

	return &PrefixBasedPDDecider{
		typedName: plugin.TypedName{Type: PrefixBasedPDDeciderPluginType},
		config:    config,
		prefixMatchInfoDK: attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(
			config.PrefixMatchInfoProducerName,
		),
		inFlightLoadDK: attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(config.InFlightLoadProducerName),
	}, nil
}

func (d *PrefixBasedPDDecider) prefixMatchInfoDataKey() plugin.DataKey {
	return d.prefixMatchInfoDK
}

// TypedName returns the typed name of the plugin.
func (d *PrefixBasedPDDecider) TypedName() plugin.TypedName {
	return d.typedName
}

// WithName sets the name of the plugin.
func (d *PrefixBasedPDDecider) WithName(name string) *PrefixBasedPDDecider {
	d.typedName.Name = name
	return d
}

// Produces declares the request attributes the plugin writes: the
// conditional-decode decision the director reads to decide whether the
// "Prefer: if-available" header was evaluated and whether to answer a cache
// miss with 204, and the memoized remote-prefill outcome this plugin reads
// back in PreRequest.
func (d *PrefixBasedPDDecider) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{
		fwkrh.ConditionalDecodeHandledAttributeKey: fwkrh.ConditionalDecodeForward,
		remotePrefillDecisionAttributeKey:          remotePrefillDecision{},
	}
}

// Consumes declares the request- and endpoint-scoped data the plugin reads
// when evaluating the gate. Required so operators opting into the plugin
// standalone (not just as a disagg-profile-handler decider) get startup
// validation instead of a silent per-request forward when a producer is
// missing.
func (d *PrefixBasedPDDecider) Consumes() plugin.DataDependencies {
	required := map[plugin.DataKey]any{
		d.prefixMatchInfoDK:                  attrprefix.PrefixCacheMatchInfo{},
		tokenproducer.TokenizedPromptDataKey: fwkrequest.TokenizedRequest{},
	}
	if d.config.PrefillBusyTokens > 0 {
		required[d.inFlightLoadDK] = attrconcurrency.InFlightLoad{}
	}
	if d.config.DecodeKVCacheUtilThreshold > 0 {
		required[attrmetrics.ScalarMetricDataKey(metrics.KVCacheUsagePercentKey)] = attrmetrics.ScalarMetricValue(0)
		required[attrmetrics.ScalarSampleDataKey(fwkdl.ScalarFieldKVCacheUsagePercent)] = fwkdl.ScalarSample{}
	}
	return plugin.DataDependencies{Required: required}
}

// PreRequest gates requests carrying "Prefer: if-available". It claims the
// header for the director's default-deny check with the gate decision, even
// when that decision is to forward. Requests without the header are a no-op.
func (d *PrefixBasedPDDecider) PreRequest(ctx context.Context, request *scheduling.InferenceRequest,
	schedulingResult *scheduling.SchedulingResult) error {
	if request == nil || !routing.IsConditionalDecode(request.Headers) {
		return nil
	}
	fwkrh.PutConditionalDecodeDecision(request, d.conditionalDecodeDecision(ctx, request, schedulingResult))
	return nil
}

// conditionalDecodeDecision reports a cache miss, which the director answers
// with HTTP 204, only when the gate legitimately fires (the chosen decode
// endpoint's non-cached suffix meets NonCachedTokens) or when the scheduling
// result has no primary decode endpoint (defensive). Any error evaluating the
// gate (missing tokenization, missing/wrong-typed cache attribute) is logged
// and the request is forwarded, matching disaggregate's soft-fail.
func (d *PrefixBasedPDDecider) conditionalDecodeDecision(ctx context.Context, request *scheduling.InferenceRequest,
	schedulingResult *scheduling.SchedulingResult) fwkrh.ConditionalDecodeDecision {
	if d.config.NonCachedTokens == 0 {
		return fwkrh.ConditionalDecodeForward
	}
	logger := log.FromContext(ctx)
	debugLogger := logger.V(logging.DEBUG)
	endpoint := schedulingResult.PrimaryEndpoint()
	if endpoint == nil {
		debugLogger.Info("conditional-decode: no primary decode endpoint, not forwarding")
		return fwkrh.ConditionalDecodeMiss
	}
	needs, err := d.needsRemotePrefill(ctx, request, endpoint)
	if err != nil {
		logger.Error(err, "conditional-decode: error evaluating gate, forwarding")
		return fwkrh.ConditionalDecodeForward
	}
	if needs {
		debugLogger.Info("conditional-decode: non-cached suffix at or above threshold, not forwarding")
		return fwkrh.ConditionalDecodeMiss
	}
	debugLogger.Info("conditional-decode: forwarding")
	return fwkrh.ConditionalDecodeForward
}

// disaggregate reports whether remote prefill should run for this request.
// Fails soft: any read failure is logged and returns false so scheduling
// falls back to the decode-only path.
func (d *PrefixBasedPDDecider) disaggregate(ctx context.Context, request *scheduling.InferenceRequest, endpoint scheduling.Endpoint) bool {
	if decodeSkipsExternalKV(request) {
		log.FromContext(ctx).V(logging.DEBUG).Info("Decode computes the whole prompt, disaggregation not required")
		return false
	}
	needs, err := d.needsRemotePrefill(ctx, request, endpoint)
	if err != nil {
		log.FromContext(ctx).Error(err, "prefix decider: error evaluating disaggregation, decode only")
		return false
	}
	return needs
}

// acceptPrefillPick declines a busy prefill endpoint, unless the decode
// endpoint's KV cache is too full to take the prefill over or its latest scrape
// did not report how full it is. A prefill endpoint without the load attribute
// does not count as busy.
func (d *PrefixBasedPDDecider) acceptPrefillPick(ctx context.Context, decodeEndpoint, prefillEndpoint scheduling.Endpoint) bool {
	if d.config.PrefillBusyTokens == 0 {
		return true
	}
	raw, _ := prefillEndpoint.Get(d.inFlightLoadDK)
	load, ok := raw.(*attrconcurrency.InFlightLoad)
	if !ok || load.Tokens < d.config.PrefillBusyTokens {
		return true
	}
	if limit := d.config.DecodeKVCacheUtilThreshold; limit > 0 {
		m := decodeEndpoint.GetMetrics()
		sample, ok := m.ScalarSample(fwkdl.ScalarFieldKVCacheUsagePercent)
		if !ok || !sample.ScrapeTime.Equal(m.UpdateTime) || m.KVCacheUsagePercent >= limit {
			return true
		}
	}
	log.FromContext(ctx).V(logging.DEBUG).Info("Prefill endpoint is busy, prefilling on the decode endpoint",
		"prefillTokensInFlight", load.Tokens, "threshold", d.config.PrefillBusyTokens)
	return false
}

// needsRemotePrefill answers whether the request's non-cached suffix on the
// chosen endpoint meets NonCachedTokens. Returns (false, nil) when the plugin
// is disabled, the prompt is shorter than PromptTokens, or the prompt is
// shorter than NonCachedTokens. A non-nil error means the endpoint's cache
// state or the request's input length could not be read; both callers
// soft-fail on error — disaggregate returns false, PreRequest forwards.
//
// The outcome is memoized on the request: disaggregate populates it during
// scheduling, and PreRequest reuses it when the primary endpoint is unchanged.
func (d *PrefixBasedPDDecider) needsRemotePrefill(ctx context.Context, request *scheduling.InferenceRequest, endpoint scheduling.Endpoint) (bool, error) {
	if request == nil {
		return false, errors.New("request is nil")
	}
	if endpoint == nil || endpoint.GetMetadata() == nil {
		return d.computeNeedsRemotePrefill(ctx, request, endpoint)
	}
	endpointID := endpoint.GetMetadata().ID
	if cached, ok := scheduling.ReadRequestAttribute[remotePrefillDecision](request, remotePrefillDecisionAttributeKey); ok && cached.endpointID == endpointID {
		return cached.needs, cached.err
	}
	needs, err := d.computeNeedsRemotePrefill(ctx, request, endpoint)
	request.PutAttribute(remotePrefillDecisionAttributeKey, remotePrefillDecision{endpointID: endpointID, needs: needs, err: err})
	return needs, err
}

// computeNeedsRemotePrefill is the uncached implementation of
// needsRemotePrefill.
func (d *PrefixBasedPDDecider) computeNeedsRemotePrefill(ctx context.Context, request *scheduling.InferenceRequest, endpoint scheduling.Endpoint) (bool, error) {
	debugLogger := log.FromContext(ctx).V(logging.DEBUG)

	if d.config.NonCachedTokens == 0 {
		return false, nil
	}
	if endpoint == nil {
		return false, errors.New("endpoint is nil")
	}
	inputTokens, err := getUserInputLenInTokens(request)
	if err != nil {
		return false, fmt.Errorf("failed to get user input length in tokens: %w", err)
	}
	if d.config.PromptTokens > 0 && inputTokens < d.config.PromptTokens {
		debugLogger.Info("Input shorter than promptTokens, disaggregation not required",
			"inputTokens", inputTokens, "promptTokens", d.config.PromptTokens)
		return false, nil
	}
	if inputTokens < d.config.NonCachedTokens {
		debugLogger.Info("Input shorter than nonCachedTokens threshold, disaggregation not required",
			"inputTokens", inputTokens, "threshold", d.config.NonCachedTokens)
		return false, nil
	}
	prefixInfoRaw, ok := endpoint.Get(d.prefixMatchInfoDK)
	if !ok || prefixInfoRaw == nil {
		return false, fmt.Errorf("unable to read prefix cache state for %s", d.prefixMatchInfoDK)
	}
	info, ok := prefixInfoRaw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok {
		return false, fmt.Errorf("prefix cache match info from %s has unexpected type: %T",
			d.prefixMatchInfoDK, prefixInfoRaw)
	}
	hitPrefixTokens := info.CachedTokens()
	nonCachedTokens := inputTokens - hitPrefixTokens
	debugLogger.Info("Computed non-cached suffix",
		"hitPrefixTokens", hitPrefixTokens, "inputTokens", inputTokens,
		"nonCachedTokens", nonCachedTokens, "threshold", d.config.NonCachedTokens)
	return nonCachedTokens >= d.config.NonCachedTokens, nil
}

// decodeSkipsExternalKV reports whether the decode engine would compute the
// whole prompt of the request and leave the KV a prefill pod transfers unused.
func decodeSkipsExternalKV(request *scheduling.InferenceRequest) bool {
	if request == nil || request.Body == nil {
		return false
	}
	payload, ok := request.Body.Payload.(fwkrequest.PayloadMap)
	if !ok {
		return false
	}
	apiType, ok := reqcommon.MatchAPIType(inferencePath(request))
	return ok && reqcommon.SkipsExternalKV(payload, apiType)
}

// getUserInputLenInTokens returns the token count carried on the request.
// A missing TokenizedRequest is reported as an error so the soft-fail branch
// in PreRequest and disaggregate surfaces the tokenizer failure in the log
// rather than silently treating an untokenized request as zero-length input.
func getUserInputLenInTokens(request *scheduling.InferenceRequest) (int, error) {
	if request == nil || request.Body == nil {
		return 0, errors.New("request or request body is nil")
	}
	if request.Body.TokenizedRequest == nil {
		return 0, errors.New("prompt not tokenized")
	}
	return request.Body.TokenizedRequest.TokenCount(), nil
}
