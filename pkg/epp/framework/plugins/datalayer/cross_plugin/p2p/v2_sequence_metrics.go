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

package p2p

import (
	"errors"
	"fmt"
	"maps"
	"slices"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

const seqMetricPrefix = "p2p_syncer_sequenced_"

func seqHelp(msg string) string {
	return metricsutil.HelpMsgWithStability(msg, compbasemetrics.ALPHA)
}

func seqGauge(name, help string, labels ...string) *prometheus.Desc {
	return prometheus.NewDesc(prometheus.BuildFQName("", metricsutil.LLMDRouterEndpointPickerSubsystem, seqMetricPrefix+name), seqHelp(help), labels, nil)
}

func seqCounter(name, help string, labels ...string) *prometheus.CounterVec {
	return prometheus.NewCounterVec(prometheus.CounterOpts{Subsystem: metricsutil.LLMDRouterEndpointPickerSubsystem, Name: seqMetricPrefix + name, Help: seqHelp(help)}, labels)
}

func newRepairPagesSentCounter() prometheus.Counter {
	return prometheus.NewCounter(prometheus.CounterOpts{
		Subsystem: metricsutil.LLMDRouterEndpointPickerSubsystem,
		Name:      seqMetricPrefix + "repair_pages_sent_total",
		Help:      seqHelp("Sequenced repair batch frames sent by the publisher."),
	})
}

var (
	seqRepairDuration = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Subsystem: metricsutil.LLMDRouterEndpointPickerSubsystem,
		Name:      seqMetricPrefix + "repair_duration_seconds",
		Help:      seqHelp("Elapsed time from opening a sequenced window repair request until the receiver cursor reaches the requested generation."),
		Buckets:   []float64{0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 15},
	}, []string{"state_key"})
	seqRepairsRequested      = seqCounter("repairs_requested_total", "Sequenced repair ranges emitted by the receiver, by whether the range opened a new gap or retried an unresolved gap.", "state_key", "kind")
	seqRepairRequestsHandled = seqCounter("repair_requests_handled_total", "Incoming sequenced repair ranges processed by the sender, by outcome.", "outcome")
	seqRepairPagesSent       = newRepairPagesSentCounter()
	seqStateCollector        = &sequencedStateCollector{
		syncers:           map[*P2PSyncer]struct{}{},
		laggingDesc:       seqGauge("lagging_windows", "Peer endpoint sequenced windows currently behind the publisher tip and awaiting repair.", "state_key"),
		maxLagDesc:        seqGauge("max_generation_lag", "Largest generation gap between advertised tip and applied cursor across lagging peer endpoint windows.", "state_key"),
		activeDesc:        seqGauge("active_repairs", "Active pending sequenced repair ranges across outbound v2 peer streams.", "state_key"),
		maxPeerActiveDesc: seqGauge("max_peer_active_repairs", "Largest number of active pending sequenced repair ranges on any single outbound v2 peer stream."),
	}
)

func registerMetrics(reg prometheus.Registerer, s *P2PSyncer) error {
	if reg == nil {
		return nil
	}
	createSeries()
	for _, collector := range []prometheus.Collector{
		sentMessages, sentBytes, drops, resends, linkCollector,
		seqRepairDuration, seqRepairsRequested, seqRepairRequestsHandled, seqRepairPagesSent, seqStateCollector,
	} {
		if err := reg.Register(collector); err != nil {
			var registered prometheus.AlreadyRegisteredError
			if errors.As(err, &registered) && registered.ExistingCollector == collector {
				continue
			}
			return fmt.Errorf("register p2p-syncer metric: %w", err)
		}
	}
	// Context cancellation can close a syncer during factory construction.
	s.startMu.Lock()
	defer s.startMu.Unlock()
	if s.ctx.Err() == nil {
		s.metricsEnabled = true
		seqStateCollector.register(s)
	}
	return nil
}

type sequencedStateCollector struct {
	mu                                                     sync.Mutex
	syncers                                                map[*P2PSyncer]struct{}
	laggingDesc, maxLagDesc, activeDesc, maxPeerActiveDesc *prometheus.Desc
}

func (c *sequencedStateCollector) register(s *P2PSyncer) {
	c.mu.Lock()
	c.syncers[s] = struct{}{}
	c.mu.Unlock()
}

func (c *sequencedStateCollector) unregister(s *P2PSyncer) {
	c.mu.Lock()
	delete(c.syncers, s)
	c.mu.Unlock()
}

func (c *sequencedStateCollector) live() []*P2PSyncer {
	c.mu.Lock()
	defer c.mu.Unlock()
	return slices.Collect(maps.Keys(c.syncers))
}

func (c *sequencedStateCollector) Describe(ch chan<- *prometheus.Desc) {
	ch <- c.laggingDesc
	ch <- c.maxLagDesc
	ch <- c.activeDesc
	ch <- c.maxPeerActiveDesc
}

type sequenceCounts struct {
	lagging, active int
	maxLag          uint64
}

func (c *sequencedStateCollector) Collect(ch chan<- prometheus.Metric) {
	totals := map[fwkdl.StateKey]sequenceCounts{}
	largest := 0
	for _, s := range c.live() {
		counts, peak := s.snapshotSequencedState()
		largest = max(largest, peak)
		for key, n := range counts {
			sum := totals[key]
			sum.lagging += n.lagging
			sum.active += n.active
			sum.maxLag = max(sum.maxLag, n.maxLag)
			totals[key] = sum
		}
	}
	for key, n := range totals {
		ch <- prometheus.MustNewConstMetric(c.laggingDesc, prometheus.GaugeValue, float64(n.lagging), string(key))
		ch <- prometheus.MustNewConstMetric(c.maxLagDesc, prometheus.GaugeValue, float64(n.maxLag), string(key))
		ch <- prometheus.MustNewConstMetric(c.activeDesc, prometheus.GaugeValue, float64(n.active), string(key))
	}
	ch <- prometheus.MustNewConstMetric(c.maxPeerActiveDesc, prometheus.GaugeValue, float64(largest))
}

func (s *P2PSyncer) snapshotSequencedState() (map[fwkdl.StateKey]sequenceCounts, int) {
	counts := map[fwkdl.StateKey]sequenceCounts{}
	s.recvMu.Lock()
	for key, spec := range s.specs {
		if _, ok := spec.prototype.(fwkdl.SequencedValue); !ok {
			continue
		}
		var n sequenceCounts
		for _, ep := range s.received[key] {
			for _, rv := range ep.byReplica {
				if rv.seq == nil || rv.seq.want == 0 {
					continue
				}
				if tip := rv.value.(fwkdl.SequencedValue).SequenceTip(); tip < rv.seq.want {
					n.lagging++
					n.maxLag = max(n.maxLag, rv.seq.want-tip)
				}
			}
		}
		counts[key] = n
	}
	s.recvMu.Unlock()
	largest := 0
	for _, link := range *s.linkList.Load() {
		if rt := link.repairs.Load(); rt != nil {
			rt.mu.Lock()
			largest = max(largest, len(rt.queue))
			for _, rk := range rt.queue {
				n := counts[rk.stateKey]
				n.active++
				counts[rk.stateKey] = n
			}
			rt.mu.Unlock()
		}
	}
	return counts, largest
}

func recordRepairRequested(key, kind string) { seqRepairsRequested.WithLabelValues(key, kind).Inc() }
func recordRepairDuration(key string, d time.Duration) {
	seqRepairDuration.WithLabelValues(key).Observe(d.Seconds())
}
func recordRepairRequestOutcome(outcome string, n int) {
	if n > 0 {
		seqRepairRequestsHandled.WithLabelValues(outcome).Add(float64(n))
	}
}

func resetSequencedMetrics() {
	seqRepairDuration.Reset()
	seqRepairsRequested.Reset()
	seqRepairRequestsHandled.Reset()
	seqRepairPagesSent = newRepairPagesSentCounter()
}
