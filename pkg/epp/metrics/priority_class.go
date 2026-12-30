/*
Copyright 2026 The Kubernetes Authors.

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

package metrics

import (
	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
)

const (
	// PriorityClassUnknownReasonInvalid is the only reason label for an empty, unrecognized, or repeated priority-class header.
	PriorityClassUnknownReasonInvalid = "invalid"
)

var (
	// LlmdPriorityClassRequestsTotal counts requests by the resolved priority class.
	// Exposed as llm_d_epp_requests_total{priority_class,fairness_id}.
	LlmdPriorityClassRequestsTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "requests_total",
			Help:      metricsutil.HelpMsgWithStability("Requests by resolved priority class and tenant.", compbasemetrics.ALPHA),
		},
		[]string{"priority_class", "fairness_id"},
	)

	// LlmdPriorityClassShedTotal counts requests dropped by the sheddable rule.
	// Exposed as llm_d_epp_priority_class_shed_total{priority_class,fairness_id}.
	// The priority_class label is the resolved class. A saturated pool and a flow-control
	// capacity reject of a negative-band request both count. A queue-wait expiry, a per-flow
	// limit, a missing pool, a client disconnect, and an internal error do not.
	LlmdPriorityClassShedTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "priority_class_shed_total",
			Help:      metricsutil.HelpMsgWithStability("Negative-band requests dropped because the pool or its queue was full.", compbasemetrics.ALPHA),
		},
		[]string{"priority_class", "fairness_id"},
	)

	// LlmdPriorityClassUnknownTotal counts empty, unrecognized, or repeated priority-class headers.
	// The reason label is a bounded category. The raw header value is never a label.
	LlmdPriorityClassUnknownTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: LLMDRouterEndpointPickerSubsystem,
			Name:      "priority_class_unknown_total",
			Help:      metricsutil.HelpMsgWithStability("Priority-class headers that were empty, unrecognized, or repeated.", compbasemetrics.ALPHA),
		},
		[]string{"reason"},
	)
)

// RecordPriorityClassRequest increments the resolved priority-class request counter.
// The fairness id shares the existing label cap. An id that is not valid UTF-8 or
// is past that cap is recorded as "other" instead of panicking inside Prometheus.
func RecordPriorityClassRequest(fairnessID, priorityClass string) {
	LlmdPriorityClassRequestsTotal.WithLabelValues(priorityClass, metricsutil.BoundFairnessID(fairnessID)).Inc()
}

// RecordPriorityClassShed increments the sheddable drop counter.
func RecordPriorityClassShed(fairnessID, priorityClass string) {
	LlmdPriorityClassShedTotal.WithLabelValues(priorityClass, metricsutil.BoundFairnessID(fairnessID)).Inc()
}

// RecordPriorityClassUnknown increments the bounded unknown-priority-class counter.
func RecordPriorityClassUnknown(reason string) {
	LlmdPriorityClassUnknownTotal.WithLabelValues(reason).Inc()
}
