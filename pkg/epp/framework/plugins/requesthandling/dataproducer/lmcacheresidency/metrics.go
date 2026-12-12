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

package lmcacheresidency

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

const metricsOwner = "lmcache-residency-producer"

var (
	produceSeconds = prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_residency_produce_duration_seconds",
		Help:      help("Time to hash the prompt and read the residency index, per request."),
		Buckets:   []float64{.00005, .0001, .00025, .0005, .001, .0025, .005, .01, .025},
	}, []string{pluginNameLabel})

	requestsTotal = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_residency_requests_total",
		Help:      help("Requests by lookup result: hit (an LMCache server holds a chunk of the prompt), miss (the index has keys and none matches) or no_index (the index is empty)."),
	}, []string{pluginNameLabel, "result"})

	skipsTotal = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_residency_skips_total",
		Help:      help("Lookups that gave no result, by reason: no_model (the target model has no LMCache model name), no_server (the node of the endpoint has no registered LMCache server) or unknown_server (the LMCache server sent no event for longer than staleAfter)."),
	}, []string{pluginNameLabel, "reason"})

	indexKeys = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_residency_index_keys",
		Help:      help("Keys in the residency index."),
	}, []string{pluginNameLabel})

	indexServers = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_residency_index_servers",
		Help:      help("LMCache servers in the residency index."),
	}, []string{pluginNameLabel})

	configMissing = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_residency_config_missing",
		Help:      help("Configured names that the last directory snapshot does not contain, by kind: model or l2_adapter. Such a name matches no chunk."),
	}, []string{pluginNameLabel, "kind"})
)

var (
	tierRequestsTotal = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_residency_tier_prefix_requests_total",
		Help:      help("Requests in shared-index mode by result: hit (an endpoint can read a chunk of the prompt), miss or no_data (no snapshot and no event yet)."),
	}, []string{pluginNameLabel, "result"})

	tierReadChunksTotal = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_residency_tier_prefix_read_chunks_total",
		Help:      help("Chunks that LMCache can read in its read order, summed over the endpoints of each request, in shared-index mode."),
	}, []string{pluginNameLabel})

	tierLostChunksTotal = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_residency_tier_prefix_lost_chunks_total",
		Help:      help("Chunks that LMCache can read and that the prefix of no tier covers, summed over the endpoints of each request, in shared-index mode. The prefix changes tier in the middle."),
	}, []string{pluginNameLabel})

	tierLostEndpointsTotal = prometheus.NewCounterVec(prometheus.CounterOpts{
		Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
		Name:      "lmcache_residency_tier_prefix_lost_endpoints_total",
		Help:      help("Endpoint evaluations with one lost chunk or more, in shared-index mode."),
	}, []string{pluginNameLabel})
)

// metrics holds the collectors of one plugin instance.
type metrics struct {
	produce       prometheus.Observer
	noModel       prometheus.Counter
	noServer      prometheus.Counter
	unknownServer prometheus.Counter
	indexKeys     prometheus.Gauge
	indexServers  prometheus.Gauge
	configMissing *prometheus.GaugeVec
	prompts       *prometheus.CounterVec

	tierRequests      *prometheus.CounterVec
	tierReadChunks    prometheus.Counter
	tierLostChunks    prometheus.Counter
	tierLostEndpoints prometheus.Counter
}

func newMetrics(registerer prometheus.Registerer, pluginName string) (*metrics, error) {
	if err := register(registerer, produceSeconds, requestsTotal, skipsTotal, indexKeys, indexServers, configMissing,
		tierRequestsTotal, tierReadChunksTotal, tierLostChunksTotal, tierLostEndpointsTotal); err != nil {
		return nil, err
	}
	name := prometheus.Labels{pluginNameLabel: pluginName}
	return &metrics{
		produce:       produceSeconds.WithLabelValues(pluginName),
		noModel:       skipsTotal.WithLabelValues(pluginName, "no_model"),
		noServer:      skipsTotal.WithLabelValues(pluginName, "no_server"),
		unknownServer: skipsTotal.WithLabelValues(pluginName, "unknown_server"),
		indexKeys:     indexKeys.WithLabelValues(pluginName),
		indexServers:  indexServers.WithLabelValues(pluginName),
		configMissing: configMissing.MustCurryWith(name),
		prompts:       requestsTotal.MustCurryWith(name),

		tierRequests:      tierRequestsTotal.MustCurryWith(name),
		tierReadChunks:    tierReadChunksTotal.WithLabelValues(pluginName),
		tierLostChunks:    tierLostChunksTotal.WithLabelValues(pluginName),
		tierLostEndpoints: tierLostEndpointsTotal.WithLabelValues(pluginName),
	}, nil
}
