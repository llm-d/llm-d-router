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
// Package weightedfairshare implements a fairness policy that shares a priority band between
// flows in proportion to operator-configured weights.
package weightedfairshare

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/duration"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// WeightedFairShareFairnessPolicyType is the registration type for this policy.
const WeightedFairShareFairnessPolicyType = "weighted-fair-share-fairness-policy"

// Config is the JSON parameters block for the policy.
type Config struct {
	IdleTTLSeconds float64 `json:"idleTtlSeconds,omitempty"`
	SweepSeconds   float64 `json:"sweepSeconds,omitempty"`

	// FlowWeights maps fairness ID to weight. Requests carry no weight.
	FlowWeights map[string]float64 `json:"flowWeights,omitempty"`

	// DefaultFlowWeight applies to any fairness ID absent from FlowWeights.
	DefaultFlowWeight float64 `json:"defaultFlowWeight,omitempty"`

	// Cost of a completed request, the quantity whose share follows the weights:
	//
	//	cost = CostPerRequest + CostPerInputToken*promptTokens + CostPerOutputToken*completionTokens
	CostPerRequest     float64 `json:"costPerRequest,omitempty"`
	CostPerInputToken  float64 `json:"costPerInputToken,omitempty"`
	CostPerOutputToken float64 `json:"costPerOutputToken,omitempty"`
}

// DefaultConfig returns the configuration used when no parameters are supplied.
func DefaultConfig() Config {
	return Config{
		IdleTTLSeconds:     3600,
		SweepSeconds:       300,
		DefaultFlowWeight:  1,
		CostPerRequest:     0,
		CostPerInputToken:  1,
		CostPerOutputToken: 2,
	}
}

// pruneDurations returns the idle TTL and sweep interval. A zero TTL turns
// pruning off.
func (c Config) pruneDurations() (idleTTL, sweep time.Duration, err error) {
	return duration.TTLAndSweep("idleTtlSeconds", c.IdleTTLSeconds, "sweepSeconds", c.SweepSeconds)
}

func (c Config) validate() error {
	switch {
	case c.CostPerRequest < 0:
		return fmt.Errorf("costPerRequest must be >= 0, got %v", c.CostPerRequest)
	case c.CostPerInputToken < 0:
		return fmt.Errorf("costPerInputToken must be >= 0, got %v", c.CostPerInputToken)
	case c.CostPerOutputToken < 0:
		return fmt.Errorf("costPerOutputToken must be >= 0, got %v", c.CostPerOutputToken)
	case c.CostPerRequest == 0 && c.CostPerInputToken == 0 && c.CostPerOutputToken == 0:
		return errors.New("cost coefficients cannot all be zero")
	case c.DefaultFlowWeight <= 0:
		return fmt.Errorf("defaultFlowWeight must be > 0, got %v", c.DefaultFlowWeight)
	}
	for id, w := range c.FlowWeights {
		if w <= 0 {
			return fmt.Errorf("flowWeights[%q]: weight must be > 0, got %v", id, w)
		}
	}
	return nil
}

var (
	_ flowcontrol.FairnessPolicy        = &weightedFairShare{}
	_ fwkrh.ResponseBodyProcessor       = &weightedFairShare{}
	_ fwkrh.ResponseBodyEndOfStreamOnly = &weightedFairShare{}
)

type weightedFairShare struct {
	name string
	cfg  Config

	idleTTL time.Duration // zero turns pruning off
	sweep   time.Duration

	// Keyed by FlowKey, so a tenant's flows at different priorities are accounted separately.
	state sync.Map // flowcontrol.FlowKey -> *flowState

	// Keyed by band priority and kept here rather than in the band's PolicyState, so the floor
	// lives as long as the flow state it is compared with. A band that is removed and provisioned
	// again gets a new PolicyState, while its flows keep their virtual service until the idle TTL.
	floors sync.Map // int -> *minVirtualService

	// Unix-nano time of the last idle sweep, run from Pick.
	lastSweep atomic.Int64

	// Per-instance so that several instances can share one registry.
	vserviceGauge *prometheus.GaugeVec
	weightGauge   *prometheus.GaugeVec
}

// WeightedFairShareFairnessPolicyFactory constructs the policy from its parameters block.
func WeightedFairShareFairnessPolicyFactory(
	name string,
	parameters *json.Decoder,
	handle fwkplugin.Handle,
) (fwkplugin.Plugin, error) {
	cfg := DefaultConfig()
	if parameters != nil {
		if err := parameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("invalid config for %s plugin %q: %w", WeightedFairShareFairnessPolicyType, name, err)
		}
	}
	idleTTL, sweep, err := cfg.pruneDurations()
	if err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", WeightedFairShareFairnessPolicyType, name, err)
	}
	if err := cfg.validate(); err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", WeightedFairShareFairnessPolicyType, name, err)
	}
	if name == "" {
		name = WeightedFairShareFairnessPolicyType
	}

	vservice, weight := newCollectors(name)
	if handle != nil {
		if reg := handle.Metrics(); reg != nil {
			for _, c := range []prometheus.Collector{vservice, weight} {
				if err := reg.Register(c); err != nil {
					return nil, fmt.Errorf("%s plugin %q: registering metrics: %w",
						WeightedFairShareFairnessPolicyType, name, err)
				}
			}
		}
	}
	// A fairness ID the operator gave a weight keeps its own metric label after the label cap fills.
	for id := range cfg.FlowWeights {
		metricsutil.PinFairnessID(id)
	}
	return &weightedFairShare{
		name:          name,
		cfg:           cfg,
		idleTTL:       idleTTL,
		sweep:         sweep,
		vserviceGauge: vservice,
		weightGauge:   weight,
	}, nil
}

func (p *weightedFairShare) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: WeightedFairShareFairnessPolicyType, Name: p.name}
}

// minVirtualService is the virtual service of the flow a band last picked. It never decreases.
type minVirtualService struct {
	mu             sync.Mutex
	virtualService float64
}

// NewState returns nil: the band's minVirtualService is kept by the policy, keyed by priority.
func (p *weightedFairShare) NewState(_ context.Context) any { return nil }

func (p *weightedFairShare) floorFor(priority int) *minVirtualService {
	if v, ok := p.floors.Load(priority); ok {
		if floor, ok := v.(*minVirtualService); ok {
			return floor
		}
	}
	candidate := &minVirtualService{}
	actual, _ := p.floors.LoadOrStore(priority, candidate)
	if floor, ok := actual.(*minVirtualService); ok {
		return floor
	}
	return candidate
}

// Pick serves the flow with the smallest virtual service (charged cost divided by weight), with
// head wait as the tie-break. Candidates below the band's minVirtualService are first raised to
// it, so a flow that was idle or is new gets no credit for the time it was absent.
func (p *weightedFairShare) Pick(
	_ context.Context,
	band flowcontrol.PriorityBandAccessor,
) (flowcontrol.FlowQueueAccessor, error) {
	if band == nil {
		return nil, nil //nolint:nilnil
	}
	minVS := p.floorFor(band.Priority())
	minVS.mu.Lock()
	defer minVS.mu.Unlock()

	now := time.Now()
	var best flowcontrol.FlowQueueAccessor
	bestVS, bestWait := math.Inf(1), time.Duration(math.MinInt64)

	band.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
		if queue == nil || queue.Len() == 0 {
			return true
		}
		head := queue.Peek()
		if head == nil {
			return true
		}
		key := queue.FlowKey()
		vs, raised := p.stateFor(key).catchUp(minVS.virtualService, now)
		if raised {
			setFlowGauge(p.vserviceGauge, key, vs)
		}

		wait := now.Sub(head.EnqueueTime())
		if vs < bestVS || (vs == bestVS && wait > bestWait) {
			best, bestVS, bestWait = queue, vs, wait
		}
		return true
	})

	p.maybePrune(now)
	if best != nil {
		minVS.virtualService = max(minVS.virtualService, bestVS)
	}
	return best, nil
}

// ResponseBodyEndOfStreamOnly implements fwkrh.ResponseBodyEndOfStreamOnly.
func (p *weightedFairShare) ResponseBodyEndOfStreamOnly() bool {
	return true
}

// ResponseBody charges the flow for a completed request.
func (p *weightedFairShare) ResponseBody(
	_ context.Context,
	request *fwksched.InferenceRequest,
	response *fwkrh.Response,
	_ *datalayer.EndpointMetadata,
) {
	if request == nil || response == nil || !response.EndOfStream {
		return
	}
	promptTokens := response.Usage.PromptTokens
	completionTokens := response.Usage.CompletionTokens
	if completionTokens <= 0 && response.StreamedEvents > 0 {
		completionTokens = response.StreamedEvents
		// The token producer runs after flow control, so the policy cannot declare
		// TokenizedPrompt as a dependency. At end of stream the body carries its count when one ran.
		if promptTokens <= 0 && request.Body != nil {
			promptTokens = request.Body.TokenizedRequest.TokenCount()
		}
	} else if promptTokens <= 0 && completionTokens <= 0 && response.ResponseSizeBytes > 0 && !isErrorResponse(response.Headers) {
		// A response no parser reads, such as one on a passthrough route, reports neither usage nor
		// events. Its observed size stands in for the output, and the request size for the prompt
		// when no tokenized prompt exists. An error response is not charged, since its body is not output.
		completionTokens = max(response.ResponseSizeBytes/fwkrequest.BytesPerToken, 1)
		// A negative reported count must not reduce the cost when no prompt size is known.
		promptTokens = 0
		if request.Body != nil {
			promptTokens = request.Body.TokenizedRequest.TokenCount()
		}
		if promptTokens <= 0 && request.RequestSizeBytes > 0 {
			promptTokens = max(request.RequestSizeBytes/fwkrequest.BytesPerToken, 1)
		}
	}
	cost := p.cfg.CostPerRequest +
		p.cfg.CostPerInputToken*float64(promptTokens) +
		p.cfg.CostPerOutputToken*float64(completionTokens)
	if cost == 0 {
		return
	}
	key := flowcontrol.FlowKey{ID: fairnessIDFor(request), Priority: request.Objectives.Priority}
	vs := p.stateFor(key).charge(cost/p.weightFor(key), time.Now())
	setFlowGauge(p.vserviceGauge, key, vs)
}

// isErrorResponse reports whether the response headers carry a status other than a 2xx HTTP
// status or an OK gRPC status. A status that is not a number counts as an error.
func isErrorResponse(headers map[string]string) bool {
	status := headers[reqcommon.PseudoHeaderStatus]
	if status == "" {
		status = headers[reqcommon.HeaderStatus]
	}
	if status != "" {
		if code, err := strconv.Atoi(status); err != nil || code < 200 || code >= 300 {
			return true
		}
	}
	grpcStatus := headers[grpcframe.HeaderStatus]
	return grpcStatus != "" && grpcStatus != grpcframe.StatusOK
}

// flowState is one flow's virtual service; lastSeen drives idle pruning.
type flowState struct {
	mu             sync.Mutex
	virtualService float64
	lastSeen       time.Time
}

// charge adds delta and returns the new virtual service.
func (s *flowState) charge(delta float64, now time.Time) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.virtualService += delta
	s.lastSeen = now
	return s.virtualService
}

// catchUp raises virtual service to at least minVS and returns it, and whether it was raised.
func (s *flowState) catchUp(minVS float64, now time.Time) (float64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.lastSeen = now
	if s.virtualService >= minVS {
		return s.virtualService, false
	}
	s.virtualService = minVS
	return minVS, true
}

func (s *flowState) lastTouch() time.Time {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.lastSeen
}

func (p *weightedFairShare) stateFor(key flowcontrol.FlowKey) *flowState {
	if v, ok := p.state.Load(key); ok {
		if st, ok := v.(*flowState); ok {
			return st
		}
	}
	candidate := &flowState{}
	actual, loaded := p.state.LoadOrStore(key, candidate)
	st, ok := actual.(*flowState)
	if !ok {
		return candidate
	}
	if !loaded {
		// The weight is fixed for the policy's lifetime, so it is published once per flow.
		setFlowGauge(p.weightGauge, key, p.weightFor(key))
		setFlowGauge(p.vserviceGauge, key, 0)
	}
	return st
}

// weightFor looks up the weight by fairness ID only, so it is the same at every priority.
func (p *weightedFairShare) weightFor(key flowcontrol.FlowKey) float64 {
	if w, ok := p.cfg.FlowWeights[key.ID]; ok && w > 0 {
		return w
	}
	return p.cfg.DefaultFlowWeight
}

// maybePrune runs an idle sweep at most once per sweepSeconds.
func (p *weightedFairShare) maybePrune(now time.Time) {
	if p.idleTTL <= 0 {
		return
	}
	last := p.lastSweep.Load()
	if last != 0 && now.UnixNano()-last < int64(p.sweep) {
		return
	}
	if !p.lastSweep.CompareAndSwap(last, now.UnixNano()) {
		return // another caller owns this interval
	}
	p.prune(now)
}

// prune drops flows untouched for longer than the idle TTL, with their metric series.
func (p *weightedFairShare) prune(now time.Time) {
	p.state.Range(func(key, value any) bool {
		st, ok := value.(*flowState)
		if !ok {
			p.state.Delete(key)
			return true
		}
		// A zero timestamp is a freshly created entry Pick has not read yet.
		if touched := st.lastTouch(); touched.IsZero() || now.Sub(touched) <= p.idleTTL {
			return true
		}
		p.state.Delete(key)
		if fk, ok := key.(flowcontrol.FlowKey); ok {
			priority := strconv.Itoa(fk.Priority)
			p.vserviceGauge.DeleteLabelValues(fk.ID, priority)
			p.weightGauge.DeleteLabelValues(fk.ID, priority)
		}
		return true
	})
}

// setFlowGauge sets a per-flow gauge under the shared fairness-ID label cap. Flows past the cap
// are skipped: one overflow series would only hold whichever flow wrote last.
func setFlowGauge(vec *prometheus.GaugeVec, key flowcontrol.FlowKey, v float64) {
	if label, overflow := metricsutil.BoundFairnessIDWithOverflow(key.ID); !overflow {
		vec.WithLabelValues(label, strconv.Itoa(key.Priority)).Set(v)
	}
}

func fairnessIDFor(req *fwksched.InferenceRequest) string {
	if req == nil || req.FairnessID == "" {
		return reqcommon.DefaultFairnessID
	}
	return req.FairnessID
}

func newCollectors(name string) (vservice, weight *prometheus.GaugeVec) {
	labels := prometheus.Labels{"policy": name}
	vservice = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Subsystem:   eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:        "weighted_fair_share_virtual_service",
		Help:        metricsutil.HelpMsgWithStability("Virtual service per fairness flow: charged cost divided by weight.", compbasemetrics.ALPHA),
		ConstLabels: labels,
	}, []string{"flow_id", "priority"})
	weight = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Subsystem:   eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:        "weighted_fair_share_flow_weight",
		Help:        metricsutil.HelpMsgWithStability("Weight resolved for a fairness flow.", compbasemetrics.ALPHA),
		ConstLabels: labels,
	}, []string{"flow_id", "priority"})
	return vservice, weight
}
