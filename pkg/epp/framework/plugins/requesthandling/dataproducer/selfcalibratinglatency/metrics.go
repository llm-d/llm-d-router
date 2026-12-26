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

package selfcalibratinglatency

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

var (
	fleetThroughputGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "self_calibrating_latency_fleet_throughput_tokens_per_second",
			Help: metricsutil.HelpMsgWithStability(
				"Fleet-wide P85 calibrated prefill compute throughput (C_max) in tokens per second.",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name"},
	)

	fleetRequestRateGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "self_calibrating_latency_fleet_request_rate_per_second",
			Help: metricsutil.HelpMsgWithStability(
				"Fleet-wide P85 calibrated prefill request service rate (R_req) in requests per second.",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name"},
	)

	fleetFixedOverheadGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "self_calibrating_latency_fleet_fixed_overhead_seconds",
			Help: metricsutil.HelpMsgWithStability(
				"Fleet-wide median calibrated fixed non-compute TTFT overhead (T_prep) in seconds.",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name"},
	)

	calibratedEndpointsRatioGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "self_calibrating_latency_calibrated_endpoints_ratio",
			Help: metricsutil.HelpMsgWithStability(
				"Fraction of tracked prefill-capable endpoints that have collected enough samples for independent C_max calibration.",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name"},
	)

	predictionsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "self_calibrating_latency_predictions_total",
			Help: metricsutil.HelpMsgWithStability(
				"Total per-endpoint TTFT predictions emitted, by telemetry source and SLO outcome.",
				compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "source", "outcome"},
	)

	predictedTTFTSeconds = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "self_calibrating_latency_predicted_ttft_seconds",
			Help: metricsutil.HelpMsgWithStability(
				"Distribution of analytically predicted TTFT in seconds.",
				compbasemetrics.ALPHA),
			Buckets: metricsutil.GeneralLatencyBuckets,
		},
		[]string{"plugin_name"},
	)

	ttftErrorSeconds = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "self_calibrating_latency_ttft_error_seconds",
			Help: metricsutil.HelpMsgWithStability(
				"Absolute TTFT prediction error in seconds on streaming responses, labeled by direction (over when predicted exceeds observed, under otherwise).",
				compbasemetrics.ALPHA),
			Buckets: metricsutil.GeneralLatencyBuckets,
		},
		[]string{"plugin_name", "direction"},
	)
)

var allCollectors = []prometheus.Collector{
	fleetThroughputGauge,
	fleetRequestRateGauge,
	fleetFixedOverheadGauge,
	calibratedEndpointsRatioGauge,
	predictionsTotal,
	predictedTTFTSeconds,
	ttftErrorSeconds,
}

type predictionOutcome uint8

const (
	outcomeWithinSLO predictionOutcome = iota
	outcomeExceedsSLO
	outcomeNoSLO
	outcomeCount
)

func (o predictionOutcome) String() string {
	switch o {
	case outcomeWithinSLO:
		return "within_slo"
	case outcomeExceedsSLO:
		return "exceeds_slo"
	default:
		return "no_slo"
	}
}

// boundMetrics caches pre-curried Prometheus handles for one plugin instance so
// the Produce and ResponseBody hot paths avoid MetricVec RWMutex lookups and
// label-slice allocations.
type boundMetrics struct {
	fleetThroughput    prometheus.Gauge
	fleetRequestRate   prometheus.Gauge
	fleetFixedOverhead prometheus.Gauge
	calibratedRatio    prometheus.Gauge
	predictions        [telemetryOriginCount][outcomeCount]prometheus.Counter
	predictedTTFT      prometheus.Observer
	ttftErrorOver      prometheus.Observer
	ttftErrorUnder     prometheus.Observer
}

func newBoundMetrics(pluginName string) boundMetrics {
	bm := boundMetrics{
		fleetThroughput:    fleetThroughputGauge.WithLabelValues(pluginName),
		fleetRequestRate:   fleetRequestRateGauge.WithLabelValues(pluginName),
		fleetFixedOverhead: fleetFixedOverheadGauge.WithLabelValues(pluginName),
		calibratedRatio:    calibratedEndpointsRatioGauge.WithLabelValues(pluginName),
		predictedTTFT:      predictedTTFTSeconds.WithLabelValues(pluginName),
		ttftErrorOver:      ttftErrorSeconds.WithLabelValues(pluginName, "over"),
		ttftErrorUnder:     ttftErrorSeconds.WithLabelValues(pluginName, "under"),
	}
	for o := range telemetryOriginCount {
		for out := range outcomeCount {
			bm.predictions[o][out] = predictionsTotal.WithLabelValues(pluginName, o.String(), out.String())
		}
	}
	return bm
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
			return fmt.Errorf("register self-calibrating-latency-producer metric: %w", err)
		}
	}
	return nil
}
