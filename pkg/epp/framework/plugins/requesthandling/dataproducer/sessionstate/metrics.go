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

package sessionstate

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	dropReasonBufferFull        = "buffer_full"
	dropReasonDispatcherStopped = "dispatcher_stopped"
)

var sessionEventsDroppedTotal = prometheus.NewCounterVec(
	prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "session_events_dropped_total",
		Help:      metricsutil.HelpMsgWithStability("Total number of session lifecycle events dropped before subscriber delivery, by drop reason.", compbasemetrics.ALPHA),
	},
	[]string{"reason"},
)

// registerMetrics registers the producer's Prometheus collectors on registerer.
// A nil registerer is a no-op, and re-registering the same collector is ignored.
func registerMetrics(registerer prometheus.Registerer) error {
	if registerer == nil {
		return nil
	}
	if err := registerer.Register(sessionEventsDroppedTotal); err != nil {
		var alreadyRegistered prometheus.AlreadyRegisteredError
		if errors.As(err, &alreadyRegistered) && alreadyRegistered.ExistingCollector == sessionEventsDroppedTotal {
			return nil
		}
		return fmt.Errorf("register session events dropped metric: %w", err)
	}
	return nil
}

func recordSessionEventDropped(reason string) {
	sessionEventsDroppedTotal.WithLabelValues(reason).Inc()
}
