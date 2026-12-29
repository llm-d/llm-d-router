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

package retryavoidance

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	// reasonStatus: the attempt's response status is in failureCodes.
	reasonStatus = "status"
	// reasonDisconnect: the client disconnected before any response body
	// arrived.
	reasonDisconnect = "disconnect"
)

var (
	failures = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "retry_avoidance_failures_total",
			Help:      metricsutil.HelpMsgWithStability("Failed attempts the retry avoidance filter recorded against an endpoint, by reason.", compbasemetrics.ALPHA),
		},
		[]string{"plugin_name", "reason"},
	)

	exclusions = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "retry_avoidance_exclusions_total",
			Help:      metricsutil.HelpMsgWithStability("Candidate endpoints the retry avoidance filter removed because an earlier attempt of the request failed on them.", compbasemetrics.ALPHA),
		},
		[]string{"plugin_name"},
	)

	exhaustions = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "retry_avoidance_keys_exhausted_total",
			Help:      metricsutil.HelpMsgWithStability("Retry keys whose attempts failed on more endpoints than maxExcludedEndpoints, after which the filter stopped excluding for them.", compbasemetrics.ALPHA),
		},
		[]string{"plugin_name"},
	)

	rejections = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "retry_avoidance_rejections_total",
			Help:      metricsutil.HelpMsgWithStability("Requests the retry avoidance filter rejected because rejectAfterInternalErrors endpoints answered earlier attempts of their key with 500.", compbasemetrics.ALPHA),
		},
		[]string{"plugin_name"},
	)

	failOpens = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "retry_avoidance_fail_open_total",
			Help:      metricsutil.HelpMsgWithStability("Filter calls in which every candidate had failed an earlier attempt of the request and all candidates were kept.", compbasemetrics.ALPHA),
		},
		[]string{"plugin_name"},
	)
)

// registerMetrics registers the filter collectors on the given registerer. A nil
// registerer is a no-op, so the filter runs without metrics when the handle
// supplies no recorder. Repeated registration of the same collector is tolerated.
func registerMetrics(registerer prometheus.Registerer) error {
	if registerer == nil {
		return nil
	}
	for _, collector := range []prometheus.Collector{failures, exclusions, exhaustions, rejections, failOpens} {
		if err := registerer.Register(collector); err != nil {
			var alreadyRegistered prometheus.AlreadyRegisteredError
			if errors.As(err, &alreadyRegistered) && alreadyRegistered.ExistingCollector == collector {
				continue
			}
			return fmt.Errorf("register retry avoidance filter metric: %w", err)
		}
	}
	return nil
}

// resetMetrics clears the collectors between tests.
func resetMetrics() {
	failures.Reset()
	exclusions.Reset()
	exhaustions.Reset()
	rejections.Reset()
	failOpens.Reset()
}
