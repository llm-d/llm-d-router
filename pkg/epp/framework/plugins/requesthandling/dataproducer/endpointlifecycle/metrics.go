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

package endpointlifecycle

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	attrlifecycle "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/lifecycle"
)

const (
	stateNew             = "new"
	reasonDiscovered     = "discovered"
	reasonInitialSync    = "initial_sync"
	reasonCompletions    = "completions"
	reasonJoiningTimeout = "joining_timeout"
	reasonDeleted        = "deleted"
	reasonReplaced       = "replaced"
)

type lifecycleMetrics struct {
	count       *prometheus.GaugeVec
	transitions *prometheus.CounterVec
}

func newLifecycleMetrics(registerer prometheus.Registerer, producerName string) (*lifecycleMetrics, error) {
	if registerer == nil {
		return nil, errors.New("metrics registerer is required")
	}

	count := prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: metricsutil.LLMDRouterEndpointPickerSubsystem,
			Name:      "endpoint_lifecycle_count",
			Help: metricsutil.HelpMsgWithStability(
				"Current number of tracked endpoints by lifecycle state.",
				compbasemetrics.ALPHA,
			),
		},
		[]string{"producer_name", "state"},
	)

	transitions := prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: metricsutil.LLMDRouterEndpointPickerSubsystem,
			Name:      "endpoint_lifecycle_transitions_total",
			Help: metricsutil.HelpMsgWithStability(
				"Total endpoint lifecycle state transitions by source state, target state, and reason.",
				compbasemetrics.ALPHA,
			),
		},
		[]string{"producer_name", "from_state", "to_state", "reason"},
	)

	count, err := registerOrReuse(registerer, count)
	if err != nil {
		return nil, fmt.Errorf("register endpoint lifecycle count metric: %w", err)
	}
	transitions, err = registerOrReuse(registerer, transitions)
	if err != nil {
		return nil, fmt.Errorf("register endpoint lifecycle transitions metric: %w", err)
	}

	// Touch series without Set(0) so candidate construction on the same registry
	// initializes missing series without overwriting a live producer's gauges.
	for _, s := range []attrlifecycle.State{
		attrlifecycle.StateJoining,
		attrlifecycle.StateActive,
		attrlifecycle.StateDraining,
	} {
		count.WithLabelValues(producerName, string(s))
	}

	return &lifecycleMetrics{
		count:       count,
		transitions: transitions,
	}, nil
}

func registerOrReuse[T prometheus.Collector](registerer prometheus.Registerer, collector T) (T, error) {
	var zero T
	err := registerer.Register(collector)
	if err == nil {
		return collector, nil
	}
	var already prometheus.AlreadyRegisteredError
	if errors.As(err, &already) {
		if existing, ok := already.ExistingCollector.(T); ok {
			return existing, nil
		}
	}
	return zero, err
}
