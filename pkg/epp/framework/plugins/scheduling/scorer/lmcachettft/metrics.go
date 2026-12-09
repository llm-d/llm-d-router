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

package lmcachettft

import (
	"errors"
	"fmt"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const pluginNameLabel = "plugin_name"

func help(msg string) string { return metricsutil.HelpMsgWithStability(msg, compbasemetrics.ALPHA) }

// register registers the collectors on the given registerer. A nil
// registerer is a no-op. A collector that is already registered is kept, so
// two instances of the plugin share the collectors and differ by plugin_name.
func register(registerer prometheus.Registerer, collectors ...prometheus.Collector) error {
	if registerer == nil {
		return nil
	}
	for _, collector := range collectors {
		if err := registerer.Register(collector); err != nil {
			var already prometheus.AlreadyRegisteredError
			if errors.As(err, &already) && already.ExistingCollector == collector {
				continue
			}
			return fmt.Errorf("register %s metric: %w", metricsOwner, err)
		}
	}
	return nil
}

const metricsOwner = PluginType

var (
	decisionsTotal = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_ttft_decisions_total",
		Help:      help("Scoring results: scored, scored_no_residency (no residency data, ranked by the GPU prefix and the queue wait), scored_over_budget or neutral_no_data (no prompt length)."),
	}, []string{pluginNameLabel, "result"})

	scoreSeconds = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_ttft_score_duration_seconds",
		Help:      help("Time to score all candidate endpoints of one request."),
		Buckets:   []float64{.00001, .000025, .00005, .0001, .00025, .0005, .0008, .001, .0025, .005},
	}, []string{pluginNameLabel})

	estimateErrorSeconds = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_ttft_estimate_error_seconds",
		Help:      help("Measured TTFT minus the estimate of the selected endpoint, per streaming request. A positive value is an estimate that was too low."),
		Buckets:   []float64{-1, -.5, -.25, -.1, -.05, -.025, -.01, 0, .01, .025, .05, .1, .25, .5, 1, 2, 5},
	}, []string{pluginNameLabel})

	inflightRequests = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_ttft_inflight_requests",
		Help:      help("Requests that this EPP sent and that have no last token, on all endpoints."),
	}, []string{pluginNameLabel})

	perRequestSeconds = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_ttft_per_request_seconds",
		Help:      help("Cost in the estimate of each request ahead on an endpoint, configured or learned."),
	}, []string{pluginNameLabel})

	fixedSeconds = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_ttft_fixed_seconds",
		Help:      help("Fixed cost of a request in the estimate, configured or learned."),
	}, []string{pluginNameLabel})
)

// metrics holds the collectors of one plugin instance.
type metrics struct {
	decisions        *prometheus.CounterVec
	scoreSeconds     prometheus.Observer
	estimateError    prometheus.Observer
	inflightRequests prometheus.Gauge
	perRequest       prometheus.Gauge
	fixed            prometheus.Gauge
}

func newMetrics(registerer prometheus.Registerer, pluginName string) (*metrics, error) {
	if err := register(registerer, decisionsTotal, scoreSeconds, estimateErrorSeconds, inflightRequests, perRequestSeconds, fixedSeconds); err != nil {
		return nil, err
	}
	return &metrics{
		decisions:        decisionsTotal.MustCurryWith(prometheus.Labels{pluginNameLabel: pluginName}),
		scoreSeconds:     scoreSeconds.WithLabelValues(pluginName),
		estimateError:    estimateErrorSeconds.WithLabelValues(pluginName),
		inflightRequests: inflightRequests.WithLabelValues(pluginName),
		perRequest:       perRequestSeconds.WithLabelValues(pluginName),
		fixed:            fixedSeconds.WithLabelValues(pluginName),
	}, nil
}
