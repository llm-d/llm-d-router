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

	// waitStats tracks per-program queue wait observations for the wait-time and
	// Jain's fairness index metrics, which have no ground-truth equivalent in
	// SessionStateRegistry because the registry does not observe queue enqueue
	// timestamps.
	waitStats sync.Map // key: program ID (string), value: *waitStats

	// inFlight counts, per program, the dispatched requests whose response has
	// not ended. Eviction skips these programs. Guarded by inFlightMu.
	inFlightMu sync.Mutex
	inFlight   map[string]int64
}

func (p *ProgramAwarePlugin) startRequest(programID string) {
	p.inFlightMu.Lock()
	defer p.inFlightMu.Unlock()
	if p.inFlight == nil {
		p.inFlight = make(map[string]int64)
	}
	p.inFlight[programID]++
}

func (p *ProgramAwarePlugin) endRequest(programID string) {
	p.inFlightMu.Lock()
	defer p.inFlightMu.Unlock()
	if p.inFlight[programID] <= 1 {
		delete(p.inFlight, programID)
		return
	}
	p.inFlight[programID]--
}

func (p *ProgramAwarePlugin) hasInFlight(programID string) bool {
	p.inFlightMu.Lock()
	defer p.inFlightMu.Unlock()
	return p.inFlight[programID] > 0
}

func (p *ProgramAwarePlugin) totalInFlight() int64 {
	p.inFlightMu.Lock()
	defer p.inFlightMu.Unlock()
	var total int64
	for _, n := range p.inFlight {
		total += n
	}
	return total
}

// waitStats records running-mean queue wait time for one program.
type waitStats struct {
	mu              sync.Mutex
	averageWaitTime float64
	waitCount       int64
	// lastActiveAt is the later of the last recorded wait and the last
	// completed request.
	lastActiveAt time.Time
}

func (w *waitStats) touch(now time.Time) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.lastActiveAt = now
}

func (w *waitStats) recordWait(enqueueTime, now time.Time) (avg float64, recorded bool) {
	if enqueueTime.IsZero() {
		return 0, false
	}
	waitMs := float64(now.Sub(enqueueTime).Milliseconds())
	w.mu.Lock()
	defer w.mu.Unlock()
	w.waitCount++
	w.averageWaitTime += (waitMs - w.averageWaitTime) / float64(w.waitCount)
	w.lastActiveAt = now
	return w.averageWaitTime, true
}

func (w *waitStats) snapshot() (avg float64, count int64, lastActiveAt time.Time) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.averageWaitTime, w.waitCount, w.lastActiveAt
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

// DumpState reports aggregate wait-time fairness health: how many programs have
// wait observations, the total in-flight requests, and Jain's fairness index.
// Per-program IDs are omitted because they are user-controlled and
// high-cardinality.
func (p *ProgramAwarePlugin) DumpState() (json.RawMessage, error) {
	var totalPrograms int
	var sum, sumSq, n float64
	p.waitStats.Range(func(_, value any) bool {
		totalPrograms++
		w, ok := value.(*waitStats)
		if !ok {
			return true
		}
		if avg, count, _ := w.snapshot(); count > 0 {
			sum += avg
			sumSq += avg * avg
			n++
		}
		return true
	})
	return json.Marshal(fairnessDumpState{
		TotalPrograms: totalPrograms,
		TotalInFlight: p.totalInFlight(),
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

func (p *ProgramAwarePlugin) getOrCreateWaitStats(programID string) *waitStats {
	if a, ok := p.waitStats.Load(programID); ok {
		if w, ok := a.(*waitStats); ok {
			return w
		}
	}
	fresh := &waitStats{lastActiveAt: time.Now()}
	actual, _ := p.waitStats.LoadOrStore(programID, fresh)
	if w, ok := actual.(*waitStats); ok {
		return w
	}
	p.waitStats.Store(programID, fresh)
	return fresh
}

func programIDFor(req *fwksched.InferenceRequest) string {
	if req == nil || req.FairnessID == "" {
		return reqcommon.DefaultFairnessID
	}
	return req.FairnessID
}

func (p *ProgramAwarePlugin) NewState(_ context.Context) any { return nil }

func (p *ProgramAwarePlugin) Pick(_ context.Context, band flowcontrol.PriorityBandAccessor) (flowcontrol.FlowQueueAccessor, error) {
	if band == nil {
		return nil, nil //nolint:nilnil
	}

	// IterateQueues visits only active (non-empty) queues. That is sufficient: attained-service
	// decay is time-anchored inside the strategy, so an idle program's service ages out without its
	// queue being visited.
	infos := make(map[string]QueueInfo)
	band.IterateQueues(func(queue flowcontrol.FlowQueueAccessor) bool {
		if queue == nil {
			return true
		}
		id := queue.FlowKey().ID
		infos[id] = QueueInfo{
			Queue: queue,
			Len:   queue.Len(),
		}
		return true
	})

	best := p.getStrategy().Pick(band.Priority(), infos)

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
	p.startRequest(id)
	enqueueTime, _ := fwksched.ReadRequestAttribute[time.Time](request, enqueueTimeAttributeKey)
	if enqueueTime.IsZero() {
		return nil
	}
	w := p.getOrCreateWaitStats(id)
	if avg, ok := w.recordWait(enqueueTime, time.Now()); ok {
		setProgramGauge(p.avgWaitTimeMs, id, avg)
	}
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
	p.getStrategy().OnCompleted(request, response)
	id := programIDFor(request)
	if v, ok := p.waitStats.Load(id); ok {
		if w, ok := v.(*waitStats); ok {
			w.touch(time.Now())
		}
	}
	p.endRequest(id)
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

// evictIdle removes per-program wait stats and strategy state whose last
// activity is older than ttl. Programs with a request in flight are retained.
func (p *ProgramAwarePlugin) evictIdle(ttl time.Duration) {
	now := time.Now()
	p.waitStats.Range(func(key, value any) bool {
		w, ok := value.(*waitStats)
		if !ok {
			p.evictWaitKey(key)
			return true
		}
		_, _, lastActiveAt := w.snapshot()
		if id, ok := key.(string); ok && p.hasInFlight(id) {
			return true
		}
		if now.Sub(lastActiveAt) > ttl {
			p.evictWaitKey(key)
		}
		return true
	})
	p.getStrategy().EvictIdle(now, ttl, p.hasInFlight)
}

func (p *ProgramAwarePlugin) evictWaitKey(key any) {
	p.waitStats.Delete(key)
	if id, ok := key.(string); ok && p.avgWaitTimeMs != nil {
		p.avgWaitTimeMs.DeleteLabelValues(id)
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
	p.waitStats.Range(func(_, value any) bool {
		w, ok := value.(*waitStats)
		if !ok {
			return true
		}
		if avg, count, _ := w.snapshot(); count > 0 {
			sum += avg
			sumSq += avg * avg
			n++
		}
		return true
	})
	return jainFairnessIndex(sum, sumSq, n)
}
