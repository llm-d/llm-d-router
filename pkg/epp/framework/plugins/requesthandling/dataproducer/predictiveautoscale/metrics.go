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

package predictiveautoscale

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

var (
	allBindingWalls = []string{"prefill", "tpot", "kv", "slots", "transfer"}

	requiredReplicasGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_required_replicas",
			Help:      metricsutil.HelpMsgWithStability("Predictive Little's Law target replica count after persistence filtering and anti-windup.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role", "scope"},
	)

	rawRequiredReplicasGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_raw_required_replicas",
			Help:      metricsutil.HelpMsgWithStability("Unfiltered predictive Little's Law target replica count before persistence filtering.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role", "scope"},
	)

	updatedTimestampGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_updated_timestamp_seconds",
			Help:      metricsutil.HelpMsgWithStability("Unix timestamp of the last predictive autoscaler evaluation tick.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)

	capacityRPSGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_capacity_rps",
			Help:      metricsutil.HelpMsgWithStability("Estimated SLO-safe per-replica request throughput (req/s).", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)

	demandRPSGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_demand_rps",
			Help:      metricsutil.HelpMsgWithStability("Measured pre-admission request arrival rate (req/s) over the demand window.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role", "scope"},
	)

	bindingWallGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_binding_wall",
			Help:      metricsutil.HelpMsgWithStability("Indicator gauge (1 for current binding capacity wall, 0 otherwise).", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role", "wall"},
	)

	etaGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_eta",
			Help:      metricsutil.HelpMsgWithStability("Active utilization efficiency factor eta used by predictive sizing.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)

	antiWindupActiveGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_anti_windup_active",
			Help:      metricsutil.HelpMsgWithStability("1 when P/D prefill anti-windup is capping prefill scale-up due to decode backpressure, else 0.", compbasemetrics.ALPHA),
		},
		[]string{"pool"},
	)

	uncensoredOutputTokensGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_uncensored_output_tokens",
			Help:      metricsutil.HelpMsgWithStability("Effective mean output token length including right-censoring correction from active streams.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)

	outputCV2Gauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_output_cv2",
			Help:      metricsutil.HelpMsgWithStability("Estimated squared coefficient of variation (CV^2) of output token length.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)

	effConcurrencyGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_eff_concurrency",
			Help:      metricsutil.HelpMsgWithStability("Effective SLO-safe decode concurrency n_eff = min(S_cfg, n_TPOT, n_KV).", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)

	prefillTimeGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_prefill_time_seconds",
			Help:      metricsutil.HelpMsgWithStability("Estimated per-request prefill execution time E[t_pf] in seconds.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)

	decodeResidencyGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_decode_residency_seconds",
			Help:      metricsutil.HelpMsgWithStability("Estimated per-request decode residency E[t_dec] in seconds.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)

	vllmUncachedFractionGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_vllm_uncached_fraction",
			Help:      metricsutil.HelpMsgWithStability("vLLM-measured exact uncached prompt token fraction over the trailing vLLM counter window.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)

	approxUncachedFractionGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_approx_uncached_fraction",
			Help:      metricsutil.HelpMsgWithStability("Approximate uncached prompt token fraction estimated from approx-prefix-cache-producer.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)

	effectiveUncachedTokensGauge = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "autoscaling_effective_uncached_tokens",
			Help:      metricsutil.HelpMsgWithStability("Effective mean uncached prompt tokens used in prefill work calculation.", compbasemetrics.ALPHA),
		},
		[]string{"pool", "role"},
	)
)

func registerMetrics(registerer prometheus.Registerer) error {
	if registerer == nil {
		return errors.New("predictive autoscaler metrics registerer is required")
	}
	collectors := []prometheus.Collector{
		requiredReplicasGauge,
		rawRequiredReplicasGauge,
		updatedTimestampGauge,
		capacityRPSGauge,
		demandRPSGauge,
		bindingWallGauge,
		etaGauge,
		antiWindupActiveGauge,
		uncensoredOutputTokensGauge,
		outputCV2Gauge,
		effConcurrencyGauge,
		prefillTimeGauge,
		decodeResidencyGauge,
		vllmUncachedFractionGauge,
		approxUncachedFractionGauge,
		effectiveUncachedTokensGauge,
	}
	for _, collector := range collectors {
		if err := registerer.Register(collector); err != nil {
			var alreadyRegistered prometheus.AlreadyRegisteredError
			if errors.As(err, &alreadyRegistered) && alreadyRegistered.ExistingCollector == collector {
				continue
			}
			return fmt.Errorf("register predictive autoscale metric: %w", err)
		}
	}
	return nil
}
