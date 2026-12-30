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

// Package programaware implements a flow-control fairness policy that
// schedules per-program queues using a swappable scoring strategy.
package programaware

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/duration"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

const ProgramAwarePluginType = "program-aware-fairness"

// enqueueTimeAttributeKey is the per-request attribute under which Pick
// stashes the flow-control enqueue timestamp for PreRequest to read back.
var enqueueTimeAttributeKey = plugin.NewDataKey("enqueue-time", ProgramAwarePluginType)

type Config struct {
	Strategy             string  `json:"strategy,omitempty"`
	EvictionTTLSeconds   float64 `json:"evictionTtlSeconds,omitempty"`
	EvictionSweepSeconds float64 `json:"evictionSweepSeconds,omitempty"`

	LASWeightService   float64 `json:"lasWeightService,omitempty"`
	LASWeightHeadWait  float64 `json:"lasWeightHeadWait,omitempty"`
	LASHalfLifeSeconds float64 `json:"lasHalfLifeSeconds,omitempty"`

	TurnPriorityTimeWeight        float64 `json:"turnPriorityTimeWeight,omitempty"`
	TurnPriorityInactivitySeconds float64 `json:"turnPriorityInactivitySeconds,omitempty"`
	SessionStateProducerName      string  `json:"sessionStateProducerName,omitempty"`
}

func DefaultConfig() Config {
	return Config{
		Strategy:             "las",
		EvictionTTLSeconds:   3600,
		EvictionSweepSeconds: 300,
		LASWeightService:     0.8,
		LASWeightHeadWait:    0.2,
		LASHalfLifeSeconds:   60,

		TurnPriorityTimeWeight:        0.05,
		TurnPriorityInactivitySeconds: 120,
	}
}

// evictionDurations returns the eviction TTL and sweep interval. A zero TTL
// turns eviction off.
func (c Config) evictionDurations() (ttl, sweep time.Duration, err error) {
	return duration.TTLAndSweep("evictionTtlSeconds", c.EvictionTTLSeconds, "evictionSweepSeconds", c.EvictionSweepSeconds)
}

func (c Config) validate() error {
	if c.LASWeightService < 0 {
		return fmt.Errorf("lasWeightService must be >= 0, got %v", c.LASWeightService)
	}
	if c.LASWeightHeadWait < 0 {
		return fmt.Errorf("lasWeightHeadWait must be >= 0, got %v", c.LASWeightHeadWait)
	}
	if c.LASHalfLifeSeconds < 0 {
		return fmt.Errorf("lasHalfLifeSeconds must be >= 0, got %v", c.LASHalfLifeSeconds)
	}
	if c.TurnPriorityTimeWeight < 0 {
		return fmt.Errorf("turnPriorityTimeWeight must be >= 0, got %v", c.TurnPriorityTimeWeight)
	}
	if c.TurnPriorityInactivitySeconds < 0 {
		return fmt.Errorf("turnPriorityInactivitySeconds must be >= 0, got %v", c.TurnPriorityInactivitySeconds)
	}
	return nil
}

var (
	_ flowcontrol.FairnessPolicy        = &ProgramAwarePlugin{}
	_ fwkrh.PreRequest                  = &ProgramAwarePlugin{}
	_ fwkrh.ResponseBodyProcessor       = &ProgramAwarePlugin{}
	_ fwkrh.ResponseBodyEndOfStreamOnly = &ProgramAwarePlugin{}
	_ plugin.StateDumper                = &ProgramAwarePlugin{}
	_ plugin.ProducerPlugin             = &ProgramAwarePlugin{}
	_ plugin.ConsumerPlugin             = &ProgramAwarePlugin{}
)

func ProgramAwarePluginFactory(name string, parameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	cfg := DefaultConfig()
	if parameters != nil {
		if err := parameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("invalid config for %s plugin %q: %w", ProgramAwarePluginType, name, err)
		}
	}
	ttl, sweep, err := cfg.evictionDurations()
	if err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", ProgramAwarePluginType, name, err)
	}
	if err := cfg.validate(); err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", ProgramAwarePluginType, name, err)
	}
	if name == "" {
		name = ProgramAwarePluginType
	}
	labels := prometheus.Labels{"policy": name}
	strategy, err := newStrategy(cfg, labels)
	if err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", ProgramAwarePluginType, name, err)
	}
	fairnessIndex, avgWaitTimeMs := newCollectors(labels)
	fairnessIndex.Set(1)
	p := &ProgramAwarePlugin{name: name, strategy: strategy, fairnessIndex: fairnessIndex, avgWaitTimeMs: avgWaitTimeMs}
	if handle != nil {
		if reg := handle.Metrics(); reg != nil {
			collectors := append([]prometheus.Collector{fairnessIndex, avgWaitTimeMs}, strategy.Collectors()...)
			for _, c := range collectors {
				if err := reg.Register(c); err != nil {
					return nil, fmt.Errorf("%s plugin %q: registering metrics: %w", ProgramAwarePluginType, name, err)
				}
			}
		}
		if ttl > 0 {
			go p.runEviction(handle.Context(), sweep, ttl)
		}
	}
	return p, nil
}

type ProgramAwarePlugin struct {
	name          string
	strategy      Strategy
	fairnessIndex prometheus.Gauge
	avgWaitTimeMs *prometheus.GaugeVec

	programMetrics sync.Map // key: program ID (string), value: *ProgramMetrics
}

// pickQueues is the state of a priority band: the queues that the Pick in progress
// has visited. Pick runs on every dispatch cycle, so it reuses the map, and visit
// is bound once, because a callback passed through PriorityBandAccessor escapes to
// the heap with all it captures.
type pickQueues struct {
	mu    sync.Mutex
	infos map[string]QueueInfo
	visit func(queue flowcontrol.FlowQueueAccessor) bool
}

func (p *ProgramAwarePlugin) newPickQueues() *pickQueues {
	q := &pickQueues{infos: make(map[string]QueueInfo)}
	q.visit = func(queue flowcontrol.FlowQueueAccessor) bool {
		if queue == nil {
			return true
		}
		id := queue.FlowKey().ID
		q.infos[id] = QueueInfo{
			Queue:   queue,
			Metrics: p.getOrCreateMetrics(id),
			Len:     queue.Len(),
		}
		return true
	}
	return q
}

func (p *ProgramAwarePlugin) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: ProgramAwarePluginType, Name: p.name}
}

// Produces declares the enqueue time Pick stashes on the request for this
// plugin's own PreRequest to read back.
func (p *ProgramAwarePlugin) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{enqueueTimeAttributeKey: time.Time{}}
}

// Consumes declares the request data the configured strategy reads.
func (p *ProgramAwarePlugin) Consumes() plugin.DataDependencies {
	return p.getStrategy().Consumes()
}

// fairnessDumpState is the sanitized snapshot returned by DumpState. Program IDs
// come from a user-controlled request header, so they are omitted; only these
// bounded aggregates are reported.
type fairnessDumpState struct {
	TotalPrograms int     `json:"totalPrograms"`
	TotalInFlight int64   `json:"totalInFlight"`
	FairnessIndex float64 `json:"fairnessIndex"`
}

// DumpState reports aggregate fairness health: how many programs are tracked,
// the total in-flight requests across them, and Jain's fairness index. Per-program
// IDs are deliberately excluded because they are user-controlled and high-cardinality.
// All three values come from a single pass over the program map.
func (p *ProgramAwarePlugin) DumpState() (json.RawMessage, error) {
	var totalPrograms int
	var totalInFlight int64
	var sum, sumSq, n float64
	p.programMetrics.Range(func(_, value any) bool {
		totalPrograms++
		m, ok := value.(*ProgramMetrics)
		if !ok {
			return true
		}
		totalInFlight += m.InFlight()
		if m.WaitCount() > 0 {
			x := m.AverageWaitTime()
			sum += x
			sumSq += x * x
			n++
		}
		return true
	})
	return json.Marshal(fairnessDumpState{
		TotalPrograms: totalPrograms,
		TotalInFlight: totalInFlight,
		FairnessIndex: jainFairnessIndex(sum, sumSq, n),
	})
}

// getStrategy falls back to a default LAS strategy for zero-value plugin
// instances constructed in tests.
func (p *ProgramAwarePlugin) getStrategy() Strategy {
	if p.strategy == nil {
		s, _ := newStrategy(DefaultConfig(), nil)
		return s
	}
	return p.strategy
}

func (p *ProgramAwarePlugin) getOrCreateMetrics(programID string) *ProgramMetrics {
	if a, ok := p.programMetrics.Load(programID); ok {
		if m, ok := a.(*ProgramMetrics); ok {
			return m
		}
	}
	// Seed lastCompletionTime so a program seen but never completing still
	// becomes evictable after ttl.
	fresh := &ProgramMetrics{lastCompletionTime: time.Now()}
	actual, _ := p.programMetrics.LoadOrStore(programID, fresh)
	if m, ok := actual.(*ProgramMetrics); ok {
		return m
	}
	p.programMetrics.Store(programID, fresh)
	return fresh
}

func programIDFor(req *fwksched.InferenceRequest) string {
	if req == nil || req.FairnessID == "" {
		return reqcommon.DefaultFairnessID
	}
	return req.FairnessID
}

func (p *ProgramAwarePlugin) NewState(_ context.Context) any { return p.newPickQueues() }

func (p *ProgramAwarePlugin) Pick(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
	if band == nil {
		return nil, nil //nolint:nilnil
	}

	// IterateQueues visits only active (non-empty) queues. That is sufficient: attained-service
	// decay is time-anchored inside the strategy, so an idle program's service ages out without its
	// queue being visited.
	queues, ok := band.PolicyState().(*pickQueues)
	if !ok {
		queues = p.newPickQueues()
	}
	queues.mu.Lock()
	defer queues.mu.Unlock()
	defer clear(queues.infos) // The band outlives the pass and must not keep the queues it saw reachable.
	band.IterateQueues(queues.visit)
	best := p.getStrategy().Pick(band.Priority(), queues.infos)

	// Stash the selected item's enqueue time on the request so PreRequest
	// can compute the queue wait time. Attribute lifetime tracks the
	// request, so abandoned requests cannot leak.
	if best != nil {
		if head := best.Peek(); head != nil {
			if req := head.OriginalRequest().InferenceRequest(); req != nil {
				req.PutAttribute(enqueueTimeAttributeKey, head.EnqueueTime())
			}
		}
	}

	if p.fairnessIndex != nil {
		p.fairnessIndex.Set(p.computeFairnessIndex())
	}
	return best, nil
}

func (p *ProgramAwarePlugin) PreRequest(_ context.Context, request *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	if request == nil {
		return nil
	}
	id := programIDFor(request)
	metrics := p.getOrCreateMetrics(id)

	enqueueTime, _ := fwksched.ReadRequestAttribute[time.Time](request, enqueueTimeAttributeKey)
	metrics.RecordDispatched(enqueueTime)
	setProgramGauge(p.avgWaitTimeMs, id, metrics.AverageWaitTime())

	p.getStrategy().OnPreRequest(metrics, request)
	return nil
}

// ResponseBodyEndOfStreamOnly implements fwkrh.ResponseBodyEndOfStreamOnly.
func (p *ProgramAwarePlugin) ResponseBodyEndOfStreamOnly() bool {
	return true
}

// ResponseBody acts on the final stream chunk only; intermediate chunks are
// no-ops.
func (p *ProgramAwarePlugin) ResponseBody(_ context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, _ *datalayer.EndpointMetadata) {
	if request == nil || response == nil || !response.EndOfStream {
		return
	}
	id := programIDFor(request)
	metrics := p.getOrCreateMetrics(id)

	p.getStrategy().OnCompleted(metrics, request, response)
	metrics.RecordCompletion(time.Now())
}

func (p *ProgramAwarePlugin) runEviction(ctx context.Context, interval, ttl time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			p.evictIdle(ttl)
		}
	}
}

// evictIdle is best-effort: a request landing strictly after the gate can
// recreate a freshly-deleted entry via getOrCreateMetrics.
func (p *ProgramAwarePlugin) evictIdle(ttl time.Duration) {
	now := time.Now()
	p.programMetrics.Range(func(key, value any) bool {
		m, ok := value.(*ProgramMetrics)
		if !ok {
			p.evictKey(key)
			return true
		}
		if m.InFlight() != 0 {
			return true
		}
		if now.Sub(m.LastCompletionTime()) <= ttl {
			return true
		}
		p.evictKey(key)
		return true
	})
}

func (p *ProgramAwarePlugin) evictKey(key any) {
	p.programMetrics.Delete(key)
	if id, ok := key.(string); ok {
		p.getStrategy().EvictProgram(id)
		if p.avgWaitTimeMs != nil {
			p.avgWaitTimeMs.DeleteLabelValues(id)
		}
	}
}

// jainFairnessIndex returns Jain's fairness index for the given sum, sum of
// squares, and count of per-program wait observations. It is 1.0 (perfectly
// fair) when fewer than two programs have observations.
func jainFairnessIndex(sum, sumSq, n float64) float64 {
	if n <= 1 || sumSq == 0 {
		return 1.0
	}
	return (sum * sum) / (n * sumSq)
}

// computeFairnessIndex returns Jain's Fairness Index over the average wait
// time per program. Programs with no wait observations are skipped.
func (p *ProgramAwarePlugin) computeFairnessIndex() float64 {
	var sum, sumSq, n float64
	p.programMetrics.Range(func(_, value any) bool {
		m, ok := value.(*ProgramMetrics)
		if !ok {
			return true
		}
		if m.WaitCount() == 0 {
			return true
		}
		x := m.AverageWaitTime()
		sum += x
		sumSq += x * x
		n++
		return true
	})
	return jainFairnessIndex(sum, sumSq, n)
}
