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

package tierttft

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const pluginNameLabel = "plugin_name"

// Values of the result label of tier_ttft_decisions_total.
const (
	resultScored     = "scored"
	resultNoTiers    = "scored_no_tiers"
	resultOverBudget = "scored_over_budget"
	resultNeutral    = "neutral_no_data"
)

func help(msg string) string { return metricsutil.HelpMsgWithStability(msg, compbasemetrics.ALPHA) }

var (
	decisionsTotal = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "tier_ttft_decisions_total",
		Help:      help("Scoring results: scored, scored_no_tiers (no endpoint has tier data, ranked by the load only), scored_over_budget or neutral_no_data (no prompt length)."),
	}, []string{pluginNameLabel, "result"})

	scoreSeconds = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "tier_ttft_score_duration_seconds",
		Help:      help("Time to score all candidate endpoints of one request."),
		Buckets:   []float64{.00001, .000025, .00005, .0001, .00025, .0005, .0008, .001, .0025, .005},
	}, []string{pluginNameLabel})
)

// metrics holds the collectors of one plugin instance.
type metrics struct {
	decisions    *prometheus.CounterVec
	scoreSeconds prometheus.Observer
}

// newMetrics registers the collectors on the given registerer. A nil
// registerer registers nothing. A collector that is already registered is
// kept, so two instances of the plugin share the collectors and differ by
// plugin_name.
func newMetrics(registerer prometheus.Registerer, pluginName string) (*metrics, error) {
	if registerer != nil {
		for _, collector := range []prometheus.Collector{decisionsTotal, scoreSeconds} {
			if err := registerer.Register(collector); err != nil {
				var already prometheus.AlreadyRegisteredError
				if errors.As(err, &already) && already.ExistingCollector == collector {
					continue
				}
				return nil, fmt.Errorf("register %s metric: %w", PluginType, err)
			}
		}
	}
	return &metrics{
		decisions:    decisionsTotal.MustCurryWith(prometheus.Labels{pluginNameLabel: pluginName}),
		scoreSeconds: scoreSeconds.WithLabelValues(pluginName),
	}, nil
}
