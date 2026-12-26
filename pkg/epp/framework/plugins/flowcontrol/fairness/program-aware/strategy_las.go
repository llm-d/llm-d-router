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

package programaware

import (
	"math"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// Output tokens are weighted ~2x input tokens to reflect their relative cost.
const (
	weightInputToken  = 1
	weightOutputToken = 2
)

type lasState struct {
	mu              sync.Mutex
	attainedService float64
	// decayAnchor marks the instant up to which time-based decay has been folded into
	// attainedService. Decay is applied lazily by Service and AddService, so an idle program's
	// service ages out in wall-clock time without the program ever being visited by Pick, and it
	// accrues continuously, including while requests are in flight.
	decayAnchor time.Time
}

// decayLocked folds in the decay accrued since decayAnchor and advances the anchor to now.
// halfLifeSeconds of 0 disables decay. The caller must hold mu.
func (s *lasState) decayLocked(now time.Time, halfLifeSeconds float64) {
	if s.decayAnchor.IsZero() {
		s.decayAnchor = now
		return
	}
	elapsed := now.Sub(s.decayAnchor).Seconds()
	if elapsed <= 0 {
		return
	}
	if halfLifeSeconds > 0 {
		s.attainedService *= math.Exp2(-elapsed / halfLifeSeconds)
	}
	s.decayAnchor = now
}

// Service returns the attained service with decay up to now applied. Folding the decay in writes
// the decayed value back and advances the anchor, so Service mutates lasState.
func (s *lasState) Service(now time.Time, halfLifeSeconds float64) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.decayLocked(now, halfLifeSeconds)
	return s.attainedService
}

// AddService folds in pending decay, then accumulates cost, and returns the new total.
func (s *lasState) AddService(cost float64, now time.Time, halfLifeSeconds float64) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.decayLocked(now, halfLifeSeconds)
	s.attainedService += cost
	return s.attainedService
}

// DecayAnchor returns the timestamp of the last service update or decay fold.
func (s *lasState) DecayAnchor() time.Time {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.decayAnchor
}

func newAttainedServiceCollector(labels prometheus.Labels) *prometheus.GaugeVec {
	return prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem:   eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:        "program_aware_attained_service_tokens",
			Help:        metricsutil.HelpMsgWithStability("Time-decayed attained service (weighted tokens consumed) per program.", compbasemetrics.ALPHA),
			ConstLabels: labels,
		},
		[]string{"program_id"},
	)
}

var _ Strategy = &LASStrategy{}

type LASStrategy struct {
	weightService         float64
	weightHeadWait        float64
	halfLifeSeconds       float64
	attainedServiceTokens *prometheus.GaugeVec

	state sync.Map // key: program ID (string), value: *lasState
}

func (s *LASStrategy) getOrCreateState(id string) *lasState {
	if a, ok := s.state.Load(id); ok {
		if st, ok := a.(*lasState); ok {
			return st
		}
	}
	fresh := &lasState{}
	actual, _ := s.state.LoadOrStore(id, fresh)
	if st, ok := actual.(*lasState); ok {
		return st
	}
	s.state.Store(id, fresh)
	return fresh
}

func (s *LASStrategy) Name() string { return "las" }

func (s *LASStrategy) Pick(_ int, queues map[string]QueueInfo) flowcontrol.FlowQueueAccessor {
	type entry struct {
		service    float64
		headWaitMs float64
	}

	entries := make(map[string]entry)
	minService, maxService := 0.0, 0.0
	minWait, maxWait := 0.0, 0.0
	first := true
	now := time.Now()

	for id, qi := range queues {
		// Empty entries can appear transiently (a queue drained between iteration and scoring); they
		// carry nothing to score, and skipping them before getOrCreateState avoids resurrecting state
		// for a program the eviction sweep is concurrently removing.
		if qi.Queue == nil || qi.Len == 0 {
			continue
		}

		service := s.getOrCreateState(id).Service(now, s.halfLifeSeconds)
		var headWaitMs float64
		if head := qi.Queue.Peek(); head != nil {
			headWaitMs = float64(time.Since(head.EnqueueTime()).Milliseconds())
		}

		entries[id] = entry{service: service, headWaitMs: headWaitMs}

		if first {
			minService, maxService = service, service
			minWait, maxWait = headWaitMs, headWaitMs
			first = false
		} else {
			minService = min(minService, service)
			maxService = max(maxService, service)
			minWait = min(minWait, headWaitMs)
			maxWait = max(maxWait, headWaitMs)
		}
	}

	if len(entries) == 0 {
		return nil
	}

	var best flowcontrol.FlowQueueAccessor
	bestScore := math.Inf(-1)

	for id, e := range entries {
		// Invert service: lower attained service → higher score.
		normService := 1 - rangeNormalize(e.service, minService, maxService)
		normWait := rangeNormalize(e.headWaitMs, minWait, maxWait)
		score := s.weightService*normService + s.weightHeadWait*normWait
		if score > bestScore {
			bestScore = score
			best = queues[id].Queue
		}
	}

	return best
}

func (s *LASStrategy) OnCompleted(request *fwksched.InferenceRequest, response *fwkrh.Response) {
	if request == nil || response == nil {
		return
	}
	promptTokens, completionTokens := response.ChargedTokens(request.Body, request.RequestSizeBytes)
	cost := float64(weightInputToken*int64(promptTokens) + weightOutputToken*int64(completionTokens))
	id := programIDFor(request)
	service := s.getOrCreateState(id).AddService(cost, time.Now(), s.halfLifeSeconds)
	setProgramGauge(s.attainedServiceTokens, id, service)
}

func (s *LASStrategy) EvictProgram(id string) {
	s.state.Delete(id)
	if s.attainedServiceTokens != nil {
		s.attainedServiceTokens.DeleteLabelValues(id)
	}
}

func (s *LASStrategy) EvictIdle(now time.Time, ttl time.Duration, inFlight func(programID string) bool) {
	s.state.Range(func(key, value any) bool {
		id, ok := key.(string)
		if !ok {
			s.state.Delete(key)
			return true
		}
		st, ok := value.(*lasState)
		if !ok {
			s.EvictProgram(id)
			return true
		}
		anchor := st.DecayAnchor()
		if !anchor.IsZero() && now.Sub(anchor) > ttl && !inFlight(id) {
			s.EvictProgram(id)
		}
		return true
	})
}

func (s *LASStrategy) Collectors() []prometheus.Collector {
	return []prometheus.Collector{s.attainedServiceTokens}
}

func (s *LASStrategy) Consumes() plugin.DataDependencies { return plugin.DataDependencies{} }
