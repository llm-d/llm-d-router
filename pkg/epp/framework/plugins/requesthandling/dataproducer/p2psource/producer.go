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

// Package p2psource selects a peer within one block of the most cached prompt
// prefix, publishes a request-wide reusable-prefix floor for scheduling, and
// after scheduling writes the selected peer into the request body as
// kv_transfer_params.remote_kv_source and the prefill endpoint's address and
// OffloadingConnector P2P tier port on the routing headers.
package p2psource

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"math"
	"net"
	"strconv"

	"github.com/google/uuid"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	p2psourceconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/p2psource/constants"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixmetrics"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

const (
	// PluginType is the registered type name of the p2p-source-producer.
	PluginType = p2psourceconstants.P2PSourcePluginType

	defaultMinCachedTokenDelta = 1
	outcomeNoLead              = "no-lead"

	// defaultP2PConnectorPort is the port of the vLLM OffloadingConnector P2P
	// tier on data parallel rank 0; rank r listens on defaultP2PConnectorPort+r.
	defaultP2PConnectorPort = 7777
)

// Config configures the p2p-source-producer.
type Config struct {
	// PrefixMatchInfoProducerName is the name of the data producer that
	// produces PrefixCacheMatchInfo. Empty selects the default producer.
	PrefixMatchInfoProducerName string `json:"prefixMatchInfoProducerName,omitempty"`
	// MinCachedTokenDelta is the minimum number of cached prompt tokens the
	// best peer must hold beyond the pod computing the prefix for the header
	// to be set. Must be >= 1; defaults to 1.
	MinCachedTokenDelta int `json:"minCachedTokenDelta,omitempty"`
	// DropPulledCopies, when true, adds the kv_hints action that makes the
	// engine drop the CPU copies the request pulled from a peer when the
	// request finishes. Off by default.
	DropPulledCopies bool `json:"dropPulledCopies,omitempty"`
	// PrefillProfileName is the disaggregation prefill profile name, matching
	// the disagg-profile-handler's profiles.prefill. Empty follows the prefill
	// profile name in the scheduling result, then "prefill".
	PrefillProfileName string `json:"prefillProfileName,omitempty"`
	// P2PConnectorPort is the OffloadingConnector P2P tier port of data
	// parallel rank 0 on every endpoint; rank r listens on P2PConnectorPort+r.
	// Must be a valid TCP port; defaults to defaultP2PConnectorPort.
	P2PConnectorPort int `json:"p2pConnectorPort,omitempty"`
	// CostModel, when set, decides the pull by comparing the prefill time the
	// pull saves against the transfer and the waits a pull pays on busy pods,
	// after the MinCachedTokenDelta floor. Nil keeps the fixed-delta decision.
	CostModel *CostModelConfig `json:"costModel,omitempty"`
	// TrackInFlightPulls, when true, counts the pulls this producer has
	// directed at each source endpoint and not yet released, and the prompt
	// tokens they pull, and exports them as the llm_d_epp_p2p_inflight_pulls
	// and llm_d_epp_p2p_inflight_pull_tokens gauges. Source selection reads
	// them only through PullPressureTokens and
	// CostModel.PullWaitMicrosecondsPerToken.
	TrackInFlightPulls bool `json:"trackInFlightPulls,omitempty"`
	// PullPressureTokens weighs a source by
	// 1/(1 + waiting queue + ranked pull tokens/PullPressureTokens) when
	// sampling. Ranked pull tokens are the prompt tokens of the source's
	// unreleased pulls whose computing pod had no requests waiting, so
	// PullPressureTokens is the pulled tokens that weigh as much as one
	// waiting request. It needs TrackInFlightPulls and is rejected with
	// CostModel, which weighs pulls by PullWaitMicrosecondsPerToken. 0 leaves
	// the weight unchanged.
	PullPressureTokens int `json:"pullPressureTokens,omitempty"`
	// TTFTByDecision records the TTFT of each streaming request whose stream
	// ends naturally in p2p_source_request_ttft_seconds, labelled with this
	// producer's decision.
	// It adds a response-body hook, so it is off by default. Only
	// PluginFactory applies it; New ignores it.
	TTFTByDecision bool `json:"ttftByDecision,omitempty"`
}

// CostModelConfig holds the calibrated constants of the pull cost model. The
// pull is emitted when
//
//	delta*(prefill - transfer) + fleetWeight*running(d)*delta*prefill
//	  > transferFixed + busy(s)*sourceWait + busy(d)*requeue
//
// with delta the cached-token advantage of the source over the computing
// pod, running(d) the requests running on the computing pod, and busy(x)
// true when pod x has at least BusyQueueThreshold requests waiting. The
// fleet term credits the prefill a pull keeps off a loaded pod: a recompute
// there delays every running request's decode steps, while a pull delays
// only the pulled request. A busy destination re-admits the pulled request
// through its waiting queue after the blocks arrive.
type CostModelConfig struct {
	// PrefillMicrosecondsPerToken is the destination's prefill cost per token.
	PrefillMicrosecondsPerToken float64 `json:"prefillMicrosecondsPerToken"`
	// TransferMicrosecondsPerToken is the P2P transfer cost per token. Must be
	// below PrefillMicrosecondsPerToken.
	TransferMicrosecondsPerToken float64 `json:"transferMicrosecondsPerToken"`
	// TransferFixedMs is the fixed cost of a pull on idle pods.
	TransferFixedMs float64 `json:"transferFixedMs,omitempty"`
	// SourceWaitMs is added when the source is busy. Pulls are served from
	// the source's CPU tier, not its scheduler; leave it 0 unless a busy
	// source is measured to delay pulls.
	SourceWaitMs float64 `json:"sourceWaitMs,omitempty"`
	// RequeueMs is added when the computing pod is busy.
	RequeueMs float64 `json:"requeueMs,omitempty"`
	// FleetWeight credits a pull with the prefill time it frees for each
	// request running on the computing pod, at this weight per running
	// request. 0 decides on the pulled request's own latency only.
	FleetWeight float64 `json:"fleetWeight,omitempty"`
	// BusyQueueThreshold is the waiting-queue depth at or above which a pod
	// counts as busy. Omitted or 0 defaults to 1; negative is rejected.
	BusyQueueThreshold int `json:"busyQueueThreshold,omitempty"`
	// PullWaitMicrosecondsPerToken, with TrackInFlightPulls, adds to a
	// source's rank the wait its ranked pull tokens put ahead of a new pull,
	// at this cost per token. 0 leaves the ranking unchanged.
	PullWaitMicrosecondsPerToken float64 `json:"pullWaitMicrosecondsPerToken,omitempty"`
}

const defaultBusyQueueThreshold = 1

func (c *CostModelConfig) validate() error {
	if c.BusyQueueThreshold == 0 {
		c.BusyQueueThreshold = defaultBusyQueueThreshold
	}
	switch {
	case c.PrefillMicrosecondsPerToken <= 0:
		return fmt.Errorf("costModel.prefillMicrosecondsPerToken must be > 0, got %v", c.PrefillMicrosecondsPerToken)
	case c.TransferMicrosecondsPerToken < 0:
		return fmt.Errorf("costModel.transferMicrosecondsPerToken must be >= 0, got %v", c.TransferMicrosecondsPerToken)
	case c.TransferMicrosecondsPerToken >= c.PrefillMicrosecondsPerToken:
		return fmt.Errorf("costModel.transferMicrosecondsPerToken (%v) must be below prefillMicrosecondsPerToken (%v)",
			c.TransferMicrosecondsPerToken, c.PrefillMicrosecondsPerToken)
	case c.TransferFixedMs < 0 || c.SourceWaitMs < 0 || c.RequeueMs < 0 || c.PullWaitMicrosecondsPerToken < 0:
		return errors.New("costModel wait constants must be >= 0")
	case c.FleetWeight < 0:
		return fmt.Errorf("costModel.fleetWeight must be >= 0, got %v", c.FleetWeight)
	case c.BusyQueueThreshold < 1:
		return fmt.Errorf("costModel.busyQueueThreshold must be >= 1, got %d", c.BusyQueueThreshold)
	}
	return nil
}

func (c *CostModelConfig) busy(waitingQueue int) bool {
	return waitingQueue >= c.BusyQueueThreshold
}

// sourceCost ranks a pull source before the computing pod is known: the wait
// a busy source adds, plus the recompute the destination pays for every
// token this source holds short of the best-cached one. The computing pod's
// own terms are equal across sources and drop out. The shortfall is priced
// without the fleet credit, which depends on the computing pod: the credit
// scales every source's shortfall by the same factor, but not the waits. So the
// ranking is unchanged only when the waits of all sources are equal; otherwise
// it undervalues cache for a loaded computing pod. pullTokens are the source's
// ranked pull tokens, priced at PullWaitMicrosecondsPerToken.
func (c *CostModelConfig) sourceCost(cached, maxCached, waitingQueue, pullTokens int) float64 {
	cost := float64(maxCached-cached) * (c.PrefillMicrosecondsPerToken - c.TransferMicrosecondsPerToken) / 1000
	if c.busy(waitingQueue) {
		cost += c.SourceWaitMs
	}
	cost += float64(pullTokens) * c.PullWaitMicrosecondsPerToken / 1000
	return cost
}

// evaluate returns the pull's gain and cost in milliseconds for a
// delta-token pull between a source and computing pod with the given
// waiting-queue depths and running-request count on the computing pod.
func (c *CostModelConfig) evaluate(delta, sourceWaiting, computingWaiting, computingRunning int) (gain, cost float64) {
	tokens := float64(delta)
	gain = tokens * (c.PrefillMicrosecondsPerToken - c.TransferMicrosecondsPerToken) / 1000
	gain += c.FleetWeight * float64(computingRunning) * tokens * c.PrefillMicrosecondsPerToken / 1000
	cost = c.TransferFixedMs
	if c.busy(sourceWaiting) {
		cost += c.SourceWaitMs
	}
	if c.busy(computingWaiting) {
		cost += c.RequeueMs
	}
	return gain, cost
}

// compile-time type assertions
var (
	_ fwkrh.DataProducer                = &Producer{}
	_ fwkrh.PreRequest                  = &Producer{}
	_ fwkrh.ResponseBodyProcessor       = &ttftRecorder{}
	_ fwkrh.ResponseBodyEndOfStreamOnly = &ttftRecorder{}
)

// decisionStateKey keys the decision PreRequest stores for ResponseBody.
const decisionStateKey = plugin.StateKey("p2p-decision")

// decisionState is one request's decision, the labels of its TTFT
// observation.
type decisionState struct {
	role       string
	outcome    string
	costMargin string
}

// Clone implements [plugin.StateData].
func (d *decisionState) Clone() plugin.StateData {
	if d == nil {
		return nil
	}
	cp := *d
	return &cp
}

// ttftRecorder is the producer with ttftByDecision set. Only it implements
// ResponseBodyProcessor, so a producer without the option adds no
// response-body hook.
type ttftRecorder struct {
	*Producer
}

// ResponseBodyEndOfStreamOnly implements fwkrh.ResponseBodyEndOfStreamOnly.
func (r *ttftRecorder) ResponseBodyEndOfStreamOnly() bool {
	return true
}

// ResponseBody records the TTFT of a streaming response under the decision
// PreRequest stored, and releases that decision when the stream ends. The
// director sets the receipt and first-token times on the end-of-stream call
// only, the timestamps the EPP's request TTFT uses. A stream that does not end
// naturally (a disconnect, error or eviction), or whose first byte is not
// after receipt, is not recorded.
func (r *ttftRecorder) ResponseBody(_ context.Context, request *scheduling.InferenceRequest,
	response *fwkrh.Response, _ *fwkdl.EndpointMetadata) {
	if request == nil || response == nil || !response.EndOfStream || request.RequestID == "" {
		return
	}
	decision, err := plugin.ReadPluginStateKey[*decisionState](r.pluginState, request.RequestID, decisionStateKey)
	r.pluginState.Delete(request.RequestID)
	if err != nil || !response.Streaming || response.TerminationCause != fwkrh.TerminationCauseNatural ||
		response.FirstTokenTimestamp.IsZero() || !response.FirstTokenTimestamp.After(response.ReceivedTimestamp) {
		return
	}
	recordRequestTTFT(r.typedName.Name, decision, response.FirstTokenTimestamp.Sub(response.ReceivedTimestamp).Seconds())
}

// Producer stashes a pull-source candidate holding within one block of the
// most cached prefix tokens and publishes a reusable-prefix floor during
// Produce. In PreRequest it writes that peer into the request body as
// kv_transfer_params.remote_kv_source when it out-caches the pod computing
// the prefix (the prefill endpoint under P/D disaggregation, the primary
// endpoint otherwise) by at least minCachedTokenDelta tokens, and sets the
// prefill endpoint's address and P2P tier port on the routing headers.
type Producer struct {
	typedName                   plugin.TypedName
	prefixMatchDataKey          plugin.DataKey
	reusablePrefixTokensDataKey plugin.DataKey
	decisionDataKey             plugin.DataKey
	minCachedTokenDelta         int
	dropPulledCopies            bool
	prefillProfile              string
	p2pConnectorPort            int
	attrKeyValue                plugin.DataKey
	costModel                   *CostModelConfig
	pullPressureTokens          int
	// pulls is nil unless TrackInFlightPulls is set.
	pulls *pullTracker
	// pluginState carries each request's decision to ResponseBody. Nil
	// unless ttftByDecision is set.
	pluginState *plugin.PluginState
}

// PluginFactory parses the raw plugin configuration and returns a configured
// Producer, wrapped with the response hooks its options need: the in-flight
// pull release hooks when TrackInFlightPulls is set, and TTFT recording by
// decision when ttftByDecision is set.
func PluginFactory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	cfg := Config{MinCachedTokenDelta: defaultMinCachedTokenDelta, P2PConnectorPort: defaultP2PConnectorPort}
	if rawParameters != nil {
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse %s plugin config: %w", PluginType, err)
		}
	}
	if cfg.MinCachedTokenDelta < 1 {
		return nil, fmt.Errorf("%s: minCachedTokenDelta must be >= 1, got %d", PluginType, cfg.MinCachedTokenDelta)
	}
	if !routing.IsTCPPort(cfg.P2PConnectorPort) {
		return nil, fmt.Errorf("%s: p2pConnectorPort must be between 1 and 65535, got %d", PluginType, cfg.P2PConnectorPort)
	}
	if cfg.CostModel != nil {
		if err := cfg.CostModel.validate(); err != nil {
			return nil, fmt.Errorf("%s: %w", PluginType, err)
		}
	}
	if cfg.PullPressureTokens < 0 {
		return nil, fmt.Errorf("%s: pullPressureTokens must be >= 0, got %d", PluginType, cfg.PullPressureTokens)
	}
	if cfg.PullPressureTokens > 0 && cfg.CostModel != nil {
		return nil, fmt.Errorf("%s: pullPressureTokens has no effect with costModel, set costModel.pullWaitMicrosecondsPerToken", PluginType)
	}
	if !cfg.TrackInFlightPulls && (cfg.PullPressureTokens > 0 || (cfg.CostModel != nil && cfg.CostModel.PullWaitMicrosecondsPerToken > 0)) {
		return nil, fmt.Errorf("%s: pullPressureTokens and costModel.pullWaitMicrosecondsPerToken require trackInFlightPulls", PluginType)
	}
	if handle != nil {
		if err := plugin.ValidateProfileName(handle, cfg.PrefillProfileName); err != nil {
			return nil, fmt.Errorf("%s: invalid prefillProfileName: %w", PluginType, err)
		}
		if err := registerMetrics(handle.Metrics()); err != nil {
			return nil, err
		}
	}
	p := New(name, cfg)
	if cfg.TrackInFlightPulls {
		if handle == nil {
			return nil, fmt.Errorf("%s: trackInFlightPulls requires a plugin handle", PluginType)
		}
		if err := registerPullMetrics(handle.Metrics()); err != nil {
			return nil, fmt.Errorf("%s: %w", PluginType, err)
		}
	}
	ctx := context.Background()
	if handle != nil && handle.Context() != nil {
		ctx = handle.Context()
	}
	var ttft *ttftRecorder
	if cfg.TTFTByDecision {
		p.pluginState = plugin.NewPluginState(ctx)
		ttft = &ttftRecorder{Producer: p}
	}
	if !cfg.TrackInFlightPulls {
		if ttft != nil {
			return ttft, nil
		}
		return p, nil
	}
	p.pulls = newPullTracker(ctx, name)
	return &trackingProducer{Producer: p, ttft: ttft}, nil
}

// New constructs a p2p-source-producer bound to the configured
// PrefixCacheMatchInfo producer name. TrackInFlightPulls needs the plugin
// handle, so only PluginFactory applies it.
func New(name string, cfg Config) *Producer {
	minCachedTokenDelta := cfg.MinCachedTokenDelta
	if minCachedTokenDelta < 1 {
		minCachedTokenDelta = defaultMinCachedTokenDelta
	}
	p2pConnectorPort := cfg.P2PConnectorPort
	if !routing.IsTCPPort(p2pConnectorPort) {
		p2pConnectorPort = defaultP2PConnectorPort
	}
	costModel := cfg.CostModel
	if costModel != nil && costModel.BusyQueueThreshold < 1 {
		defaulted := *costModel
		defaulted.BusyQueueThreshold = defaultBusyQueueThreshold
		costModel = &defaulted
	}
	return &Producer{
		typedName:                   plugin.TypedName{Type: PluginType, Name: name},
		prefixMatchDataKey:          attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(cfg.PrefixMatchInfoProducerName),
		reusablePrefixTokensDataKey: attrprefix.ReusablePrefixTokensDataKey.WithNonEmptyProducerName(name),
		decisionDataKey:             attrprefix.P2PSourceDecisionDataKey.WithNonEmptyProducerName(name),
		minCachedTokenDelta:         minCachedTokenDelta,
		dropPulledCopies:            cfg.DropPulledCopies,
		prefillProfile:              cfg.PrefillProfileName,
		p2pConnectorPort:            p2pConnectorPort,
		attrKeyValue:                plugin.NewDataKey("best-match", PluginType).WithNonEmptyProducerName(name),
		costModel:                   costModel,
		pullPressureTokens:          max(cfg.PullPressureTokens, 0),
	}
}

// TypedName returns the plugin's registered type and name.
func (p *Producer) TypedName() plugin.TypedName { return p.typedName }

// Produces declares the request-wide reusable prefix token floor, the
// best-match peer this plugin stashes on the request for its own PreRequest to
// read back, and the decision PreRequest publishes. All keys are name-bound to
// this instance, so two configured p2p-source producers do not share them.
func (p *Producer) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{
		p.reusablePrefixTokensDataKey: attrprefix.ReusablePrefixTokens(0),
		p.attrKeyValue:                (*bestMatchPeer)(nil),
		p.decisionDataKey:             attrprefix.P2PSourceDecision{},
	}
}

// Consumes declares the PrefixCacheMatchInfo dependency so the data-layer
// DAG orders the producing plugin before this one.
func (p *Producer) Consumes() plugin.DataDependencies {
	return plugin.DataDependencies{
		Required: map[plugin.DataKey]any{p.prefixMatchDataKey: attrprefix.PrefixCacheMatchInfo{}},
	}
}

// bestMatchPeer is the pull-source candidate chosen during Produce, stashed
// as a request attribute so PreRequest can compare it against the scheduled
// endpoint. hostPort is the serving endpoint, compared against the computing
// endpoint; address and p2pPort are what a pull dials. cachedTokens is the
// chosen peer's own count, which may be one block below the pool maximum.
type bestMatchPeer struct {
	id           fwkdl.ID
	hostPort     string
	rankIndex    int
	address      string
	p2pPort      int
	cachedTokens int
	hasTierData  bool
	// waitingQueue is the source's waiting-queue depth at Produce time, read
	// by the cost model in PreRequest.
	waitingQueue int
	// pullTokens is the source's ranked pull tokens at Produce time, for the
	// decision line. 0 without TrackInFlightPulls.
	pullTokens int
	// endpoint is the pull tracker's endpoint under id at Produce time. Nil
	// without TrackInFlightPulls, or when the source was already gone.
	endpoint fwkdl.Endpoint
}

// sourceMatch is an endpoint that caches part of the prompt and can serve it
// over P2P.
type sourceMatch struct {
	ep          scheduling.Endpoint
	p2pPort     int
	cached      int
	blockSize   int
	hasTierData bool
	// pullTokens is the endpoint's ranked pull tokens. Set only when source
	// selection weighs them.
	pullTokens int
}

// attrKey returns the request-attribute key carrying the best-match peer,
// name-bound to this plugin instance.
func (p *Producer) attrKey() plugin.DataKey {
	return p.attrKeyValue
}

// Produce reads each candidate's PrefixCacheMatchInfo, stashes the chosen
// source, and publishes its request-wide reusable-prefix floor. Among the
// endpoints within one block of the most cached prompt tokens, one is sampled
// with probability proportional to
// 1/(1+waiting queue), using a request-ID hash as the sampling coordinate.
// Load-blind argmax alone would send every consumer of a widely-replicated
// prefix to the same peer (equal counts lose to iteration order),
// concentrating pull traffic on one source. A hard minimum-queue rule would
// too: metrics refresh once per scrape interval, so a stale one-request
// difference would herd a whole window of requests onto the single "idle"
// peer. The one-block band keeps exact-count argmax from re-concentrating
// the moment one replica drifts a block ahead: a peer one block short costs
// the destination a single block of recompute, noise next to a queue-depth
// difference on the source. Proportional weights spread ties uniformly,
// mildly prefer a one-request-shorter queue, and starve deeply-queued
// sources. With a cost model, every source is ranked by the wait it adds
// plus the recompute its cache shortfall costs (CostModelConfig.sourceCost),
// and the sample is uniform among sources within one block's recompute of
// the minimum, so an idle source beats a busy one unless the busy one's extra
// cache outweighs the source wait. No-op when no candidate holds any cached
// block.
func (p *Producer) Produce(ctx context.Context, request *scheduling.InferenceRequest, endpoints []scheduling.Endpoint) error {
	// Endpoints without metadata cannot serve as sources (no address to
	// join), so they must not pin the pool maximum either: an inflated
	// maximum would exclude every real endpoint below.
	maxCached := 0
	matches := make([]sourceMatch, 0, len(endpoints))
	for _, ep := range endpoints {
		md := ep.GetMetadata()
		if md == nil {
			continue
		}
		cached, blockSize, hasTierData := p.sourceCachedTokens(ep)
		if cached == 0 {
			continue
		}
		p2pPort, ok := p.p2pPort(md)
		if !ok {
			log.FromContext(ctx).WithName(p.typedName.String()).V(logging.DEBUG).Info(
				"endpoint cannot serve as a P2P source: P2P tier port is outside 1-65535",
				"requestID", request.RequestID, "endpoint", md.ID, "p2pConnectorPort", p.p2pConnectorPort, "rank", md.GetRankIndex())
			continue
		}
		matches = append(matches, sourceMatch{ep: ep, p2pPort: p2pPort, cached: cached, blockSize: blockSize, hasTierData: hasTierData})
		if cached > maxCached {
			maxCached = cached
		}
	}

	if p.weighsPulls() {
		p.pulls.readRankedTokens(matches)
	}

	best := bestMatchPeer{}
	if maxCached > 0 {
		var candidates []sourceMatch
		var weights []float64
		total := 0.0
		if p.costModel != nil {
			// Cost-aware pick: every source is ranked by sourceCost, so an idle
			// source beats a busy one unless the busy one's extra cache is worth
			// more than the source wait. Sources within one block's recompute of
			// the minimum are sampled uniformly, keeping the anti-herding band.
			costs := make([]float64, len(matches))
			minCost := math.Inf(1)
			for i, m := range matches {
				costs[i] = p.costModel.sourceCost(m.cached, maxCached, waitingQueueSize(m.ep), m.pullTokens)
				minCost = math.Min(minCost, costs[i])
			}
			for i, m := range matches {
				if costs[i]-minCost > p.costModel.sourceCost(0, m.blockSize, 0, 0) {
					continue
				}
				candidates = append(candidates, m)
				weights = append(weights, 1)
				total++
			}
		} else {
			for _, m := range matches {
				if m.cached+m.blockSize < maxCached {
					continue
				}
				w := 1.0 / (1.0 + float64(waitingQueueSize(m.ep)) + p.pullPressure(m.pullTokens))
				candidates = append(candidates, m)
				weights = append(weights, w)
				total += w
			}
		}
		if len(candidates) > 0 {
			target := requestSpreadFraction(request.RequestID) * total
			chosen := len(candidates) - 1
			for i, w := range weights {
				if target < w {
					chosen = i
					break
				}
				target -= w
			}
			md := candidates[chosen].ep.GetMetadata()
			best = bestMatchPeer{
				id:           md.ID,
				hostPort:     net.JoinHostPort(md.Address, md.Port),
				rankIndex:    md.GetRankIndex(),
				address:      md.Address,
				p2pPort:      candidates[chosen].p2pPort,
				cachedTokens: candidates[chosen].cached,
				hasTierData:  candidates[chosen].hasTierData,
				waitingQueue: waitingQueueSize(candidates[chosen].ep),
			}
			if p.pulls != nil {
				best.endpoint, best.pullTokens = p.pulls.source(md.ID, md.Address)
				if p.weighsPulls() {
					// The value the source was picked with.
					best.pullTokens = candidates[chosen].pullTokens
				}
			}
		}
	}
	if best.cachedTokens > 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		request.PutAttribute(p.attrKey(), &best)
		if best.hasTierData {
			reusableTokens := best.cachedTokens - p.minCachedTokenDelta + 1
			if reusableTokens > 0 {
				if err := ctx.Err(); err != nil {
					return err
				}
				request.PutAttribute(p.reusablePrefixTokensDataKey, attrprefix.ReusablePrefixTokens(reusableTokens))
			}
		}
	}
	log.FromContext(ctx).WithName(p.typedName.String()).V(logging.TRACE).Info("Produce completed",
		"requestID", request.RequestID, "endpoints", len(endpoints),
		"bestHostPort", best.hostPort, "bestCachedTokens", best.cachedTokens)
	return nil
}

// weighsPulls reports whether source selection reads the ranked pull tokens.
func (p *Producer) weighsPulls() bool {
	return p.pulls != nil &&
		(p.pullPressureTokens > 0 || (p.costModel != nil && p.costModel.PullWaitMicrosecondsPerToken > 0))
}

// pullPressure is the waiting requests that pullTokens ranked pull tokens
// weigh as when sampling a source, or 0 when PullPressureTokens is unset.
func (p *Producer) pullPressure(pullTokens int) float64 {
	if p.pullPressureTokens == 0 {
		return 0
	}
	return float64(pullTokens) / float64(p.pullPressureTokens)
}

// waitingQueueSize returns the endpoint's waiting-queue depth, or 0 when
// metrics are absent so metric-less endpoints keep the delta-only behavior.
func waitingQueueSize(ep scheduling.Endpoint) int {
	m := ep.GetMetrics()
	if m == nil {
		return 0
	}
	return m.WaitingQueueSize
}

func runningRequests(ep scheduling.Endpoint) int {
	m := ep.GetMetrics()
	if m == nil {
		return 0
	}
	return m.RunningRequestsSize
}

// requestSpreadFraction maps a request ID onto [0, 1) so weighted source
// sampling is uniform across requests while staying deterministic per
// request.
func requestSpreadFraction(requestID string) float64 {
	h := fnv.New32a()
	_, _ = h.Write([]byte(requestID))
	return float64(h.Sum32()) / float64(1<<32)
}

// PreRequest writes the P2P routing outputs of the scheduled request. When
// the prefill profile has a target, it sets routing.KVCachePrefillHeader to that
// endpoint's address and P2P tier port; the serving address stays with the
// profile handler.
// When the best-match peer stashed by Produce out-caches the pod computing the
// prefix by at least minCachedTokenDelta tokens and, with a cost model
// configured, when the pull's gain exceeds its cost, it writes the peer into
// the request body as kv_transfer_params.remote_kv_source, unless the body
// already carries remote_prefiller: such a body is a decode request that
// pulls the prompt from a prefill pod, so a source next to it would be
// pointless. The same peer goes on routing.KVCacheSourceHeader.
func (p *Producer) PreRequest(ctx context.Context, request *scheduling.InferenceRequest, schedulingResult *scheduling.SchedulingResult) error {
	// WithAttributeScope allocates Headers on the original request before
	// taking the copy a plugin sees, so this guard never fires in the
	// director. It serves tests that build a request without headers and
	// call PreRequest directly.
	if request.Headers == nil {
		request.Headers = map[string]string{}
	}

	// One decision count per request, the decision published on the request
	// for a paired prefix-cache-affinity-filter, and one line with the decision
	// and its inputs, so pull behavior can be joined to request latency without
	// TRACE-level log volume. The inputs are collected only when the line is
	// enabled.
	dlog := log.FromContext(ctx).WithName(p.typedName.String()).V(logging.DEFAULT)
	logDecision := dlog.Enabled()
	outcome := "no-best-match"
	pulledTokens := 0
	costMargin := costMarginNone
	var kv []any
	if logDecision {
		kv = []any{"requestID", request.RequestID}
	}
	_, role := prefixmetrics.PredictionTarget(schedulingResult)
	defer func() {
		recordDecision(p.typedName.Name, role, outcome)
		request.PutAttribute(p.decisionDataKey, attrprefix.P2PSourceDecision{
			Outcome: outcome, EndpointRole: role,
			PrefixMatchKey: p.prefixMatchDataKey, PulledTokens: pulledTokens,
		})
		if p.pluginState != nil && request.RequestID != "" {
			p.pluginState.Write(request.RequestID, decisionStateKey,
				&decisionState{role: role, outcome: outcome, costMargin: costMargin})
			// ctx is the ext_proc stream context: binding it keeps the janitor
			// from reaping the decision of a stream that outlasts the
			// staleness threshold before its end-of-stream call.
			p.pluginState.BindLiveness(ctx, request.RequestID)
		}
		if logDecision {
			dlog.Info("p2p decision", append(kv, "outcome", outcome)...)
		}
	}()

	prefillProfile := p.prefillProfile
	if prefillProfile == "" {
		prefillProfile = schedulingResult.PrefillProfileName
	}
	if prefillProfile == "" {
		prefillProfile = scheduling.DefaultPrefillProfile
	}
	computing := schedulingResult.ProfileResults[schedulingResult.PrimaryProfileName]
	pr, exists := schedulingResult.ProfileResults[prefillProfile]
	prefillPicked := exists && pr != nil && len(pr.TargetEndpoints) > 0
	if logDecision {
		// On a disaggregated request, false means neither prefillProfileName nor
		// the scheduling result names a profile carrying a prefill endpoint, and
		// the sidecar offloading connector fails the request for the missing
		// header.
		kv = append(kv, "prefillProfile", prefillProfile, "prefillEndpoint", prefillPicked)
	}
	if prefillPicked {
		computing = pr
		if md := pr.TargetEndpoints[0].GetMetadata(); md != nil {
			p2pPort, ok := p.p2pPort(md)
			if !ok {
				outcome = "prefill-port-invalid"
				return fmt.Errorf("endpoint %s: p2pConnectorPort %d plus rank %d is outside 1-65535", md.ID, p.p2pConnectorPort, md.GetRankIndex())
			}
			routing.SetRoutingHeader(request.Headers, routing.KVCachePrefillHeader, net.JoinHostPort(md.Address, strconv.Itoa(p2pPort)))
		}
	}

	best, ok := scheduling.ReadRequestAttribute[*bestMatchPeer](request, p.attrKey())
	if !ok {
		return nil
	}

	if computing == nil || len(computing.TargetEndpoints) == 0 {
		outcome = "no-endpoint"
		return nil
	}
	endpoint := computing.TargetEndpoints[0]
	md := endpoint.GetMetadata()
	if md == nil {
		outcome = "no-endpoint"
		return nil
	}
	computingHostPort := net.JoinHostPort(md.Address, md.Port)
	computingCached := p.cachedTokenCount(endpoint)
	if logDecision {
		kv = append(kv, "best", best.hostPort, "bestCachedTokens", best.cachedTokens, "sourceWaiting", best.waitingQueue,
			"computing", computingHostPort, "computingCachedTokens", computingCached, "computingWaiting", waitingQueueSize(endpoint),
			"computingRunning", runningRequests(endpoint), "deltaTokens", best.cachedTokens-computingCached)
		if p.pulls != nil {
			kv = append(kv, "sourcePullTokens", best.pullTokens)
		}
	}
	// Never point the computing pod at itself: on vLLM v0.32.0 a self-named
	// source blocks the request for the full NIXL handshake timeout. The
	// delta check below only covers the first endpoint; with
	// maxNumOfEndpoints > 1 the routing layer receives every selected
	// endpoint and may serve the request from any of them.
	if isSelected(best, computing.TargetEndpoints) {
		outcome = "self"
		return nil
	}
	delta := best.cachedTokens - computingCached
	if delta <= 0 {
		outcome = outcomeNoLead
		return nil
	}
	if delta < p.minCachedTokenDelta {
		outcome = p2psourceconstants.OutcomeBelowFloor
		recordUnpulledTokens(p.typedName.Name, role, outcome, delta)
		return nil
	}
	params := kvTransferParams(request.Body)
	if _, ok := params[reqcommon.FieldRemotePrefiller]; ok {
		outcome = "decode-request"
		return nil
	}
	if p.costModel != nil {
		gain, cost := p.costModel.evaluate(delta, best.waitingQueue, waitingQueueSize(endpoint), runningRequests(endpoint))
		if logDecision {
			kv = append(kv, "gainMs", gain, "costMs", cost)
		}
		costMargin = costMarginBucket(gain - cost)
		if gain <= cost {
			outcome = p2psourceconstants.OutcomeDeclined
			recordUnpulledTokens(p.typedName.Name, role, outcome, delta)
			return nil
		}
	}
	if params == nil {
		params = map[string]any{}
	}
	params[reqcommon.FieldRemoteKVSource] = reqcommon.P2PPeerParams(uuid.NewString(), best.address, best.p2pPort)
	if !setKVTransferParams(request.Body, params) {
		// A body a parser kept as raw bytes cannot carry the source, and the
		// header must not announce one the body does not hold.
		outcome = "unparsed-body"
		return nil
	}
	outcome = p2psourceconstants.OutcomePulled
	pulledTokens = delta
	recordPredictedPulledTokens(p.typedName.Name, role, delta)
	dropPulledCopy := false
	if p.dropPulledCopies && best.hasTierData {
		if _, hasRemoteDecoder := params[reqcommon.FieldRemoteDecoder]; !hasRemoteDecoder {
			request.Body.MutatePayloadMap(func(payload fwkrequest.PayloadMap) {
				dropPulledCopy = reqcommon.AddDropPulledCopyHint(payload)
			})
		}
	}
	routing.SetRoutingHeader(request.Headers, routing.KVCacheSourceHeader, net.JoinHostPort(best.address, strconv.Itoa(best.p2pPort)))
	if logDecision {
		kv = append(kv, "p2pPort", best.p2pPort)
		if p.dropPulledCopies {
			kv = append(kv, "dropPulledCopy", dropPulledCopy)
		}
	}
	if p.pulls != nil {
		p.pulls.acquire(ctx, request.RequestID, best.id, best.endpoint, best.rankIndex, delta, waitingQueueSize(endpoint) == 0)
	}
	return nil
}

// isSelected reports whether best names one of the selected endpoints. Another
// rank endpoint behind the same serving host:port has its own P2P tier port and
// is a valid source peer.
func isSelected(best *bestMatchPeer, endpoints []scheduling.Endpoint) bool {
	for _, ep := range endpoints {
		if md := ep.GetMetadata(); md != nil &&
			net.JoinHostPort(md.Address, md.Port) == best.hostPort &&
			md.GetRankIndex() == best.rankIndex {
			return true
		}
	}
	return false
}

// p2pPort returns the endpoint's OffloadingConnector P2P tier port, the rank-0
// port plus the endpoint's data parallel rank, and false when the sum is not a
// TCP port, which the bound on p2pConnectorPort alone does not rule out.
// vLLM offsets the port by the global rank, which a rank endpoint carries in
// RankIndex.
func (p *Producer) p2pPort(md *fwkdl.EndpointMetadata) (int, bool) {
	return routing.RankPort(p.p2pConnectorPort, md.GetRankIndex())
}

// sourceCachedTokens returns the prompt tokens the endpoint can serve a P2P
// pull from, and its block size. Pulls are served from the source's CPU tier,
// so with per-tier data only the contiguous CPU-tier prefix counts; producers
// without tier data are trusted as-is - the configured producer instance must
// approximate the pull-servable (CPU) tier.
func (p *Producer) sourceCachedTokens(ep scheduling.Endpoint) (tokens, blockSize int, hasTierData bool) {
	info := p.matchInfo(ep)
	if info == nil {
		return 0, 0, false
	}
	if info.HasTierData() {
		blocks, _ := info.CachedBlocksForTier(kvcache.CPUTier)
		return blocks * info.BlockSizeTokens(), info.BlockSizeTokens(), true
	}
	return info.CachedBlockCount() * info.BlockSizeTokens(), info.BlockSizeTokens(), false
}

// cachedTokenCount returns the endpoint's confirmed cached prompt tokens
// across all tiers, or 0 when its PrefixCacheMatchInfo is absent.
func (p *Producer) cachedTokenCount(ep scheduling.Endpoint) int {
	info := p.matchInfo(ep)
	if info == nil {
		return 0
	}
	return info.ConfirmedCachedBlockCount() * info.BlockSizeTokens()
}

// matchInfo returns the endpoint's PrefixCacheMatchInfo without cloning when
// the endpoint supports Peek, or nil when absent. Callers must not mutate the
// returned value.
func (p *Producer) matchInfo(ep scheduling.Endpoint) *attrprefix.PrefixCacheMatchInfo {
	raw, ok := attrprefix.PeekAttribute(ep, p.prefixMatchDataKey)
	if !ok {
		return nil
	}
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok {
		return nil
	}
	return info
}
