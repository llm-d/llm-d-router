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

package loadsnapshot

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

var (
	activeSubscribersGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "load_snapshot_source_active_subscribers",
			Help: metricsutil.HelpMsgWithStability(
				"Number of endpoints with an active ZMQ load-snapshot subscriber.",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name"},
	)

	framesReceivedTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "load_snapshot_source_frames_received_total",
			Help: metricsutil.HelpMsgWithStability(
				"Total valid ZMQ load-snapshot frames received and published.",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name"},
	)

	framesDroppedTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "load_snapshot_source_frames_dropped_total",
			Help: metricsutil.HelpMsgWithStability(
				"Total ZMQ load-snapshot frames dropped by reason (decode_error, duplicate_sequence, conflated).",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "reason"},
	)

	reconnectsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "load_snapshot_source_reconnects_total",
			Help: metricsutil.HelpMsgWithStability(
				"Total ZMQ load-snapshot subscriber reconnect attempts by reason (dial_error, recv_error, idle_timeout).",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "reason"},
	)
)

var allCollectors = []prometheus.Collector{
	activeSubscribersGauge,
	framesReceivedTotal,
	framesDroppedTotal,
	reconnectsTotal,
}

type boundMetrics struct {
	activeSubscribers prometheus.Gauge
	framesReceived    prometheus.Counter
	dropDecodeError   prometheus.Counter
	dropDuplicateSeq  prometheus.Counter
	dropConflated     prometheus.Counter
	reconnDialErr     prometheus.Counter
	reconnRecvErr     prometheus.Counter
	reconnIdleTimeout prometheus.Counter
}

func newBoundMetrics(pluginName string) boundMetrics {
	return boundMetrics{
		activeSubscribers: activeSubscribersGauge.WithLabelValues(pluginName),
		framesReceived:    framesReceivedTotal.WithLabelValues(pluginName),
		dropDecodeError:   framesDroppedTotal.WithLabelValues(pluginName, "decode_error"),
		dropDuplicateSeq:  framesDroppedTotal.WithLabelValues(pluginName, "duplicate_sequence"),
		dropConflated:     framesDroppedTotal.WithLabelValues(pluginName, "conflated"),
		reconnDialErr:     reconnectsTotal.WithLabelValues(pluginName, "dial_error"),
		reconnRecvErr:     reconnectsTotal.WithLabelValues(pluginName, "recv_error"),
		reconnIdleTimeout: reconnectsTotal.WithLabelValues(pluginName, "idle_timeout"),
	}
}

func registerMetrics(registerer prometheus.Registerer) error {
	if registerer == nil {
		return nil
	}
	for _, c := range allCollectors {
		if err := registerer.Register(c); err != nil {
			var alreadyRegistered prometheus.AlreadyRegisteredError
			if errors.As(err, &alreadyRegistered) && alreadyRegistered.ExistingCollector == c {
				continue
			}
			return fmt.Errorf("register load-snapshot-source metric: %w", err)
		}
	}
	return nil
}
