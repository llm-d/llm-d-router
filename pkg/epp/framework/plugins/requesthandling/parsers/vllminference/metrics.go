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

package vllminference

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

var expandedMediaWithoutHash = prometheus.NewCounter(
	prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "vllm_expanded_media_without_hash_total",
		Help:      metricsutil.HelpMsgWithStability("vLLM ExpandedMedia items with no mm_hash and no uuid, whose placeholder tokens are scored as text.", compbasemetrics.ALPHA),
	},
)

// registerMetrics registers the parser collector on the given registerer. A nil
// registerer is a no-op. Repeated registration of the same collector is
// tolerated.
func registerMetrics(registerer prometheus.Registerer) error {
	if registerer == nil {
		return nil
	}
	if err := registerer.Register(expandedMediaWithoutHash); err != nil {
		var alreadyRegistered prometheus.AlreadyRegisteredError
		if errors.As(err, &alreadyRegistered) && alreadyRegistered.ExistingCollector == expandedMediaWithoutHash {
			return nil
		}
		return fmt.Errorf("register vLLM inference parser metric: %w", err)
	}
	return nil
}
