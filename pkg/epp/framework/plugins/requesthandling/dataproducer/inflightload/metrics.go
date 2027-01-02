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

package inflightload

import (
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

var (
	inflightRequests = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "inflight_requests",
			Help:      metricsutil.HelpMsgWithStability("Current number of in-flight requests per endpoint, as tracked by the in-flight load producer.", compbasemetrics.ALPHA),
		},
		[]string{"endpoint_name", "namespace", "producer_name", "fairness_id", "priority"},
	)

	inflightTokens = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "inflight_tokens",
			Help:      metricsutil.HelpMsgWithStability("Current number of in-flight tokens per endpoint (uncached prompt tokens, optionally plus estimated output), as tracked by the in-flight load producer.", compbasemetrics.ALPHA),
		},
		[]string{"endpoint_name", "namespace", "producer_name", "fairness_id", "priority"},
	)

	prefillCompletions = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "inflight_prefill_completions_total",
			Help:      metricsutil.HelpMsgWithStability("Prefill completions that released in-flight load, by the signal that reported them: kv_event (the engine stored the prompt's last full block) or first_byte (first response byte).", compbasemetrics.ALPHA),
		},
		[]string{"producer_name", "signal"},
	)

	prefillPending = prometheus.NewGaugeVec(
		prometheus.GaugeOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "inflight_prefill_pending",
			Help:      metricsutil.HelpMsgWithStability("Dispatched requests whose prefill completion is awaited from KV events; a request leaves at its completion signal or when its in-flight entries are evicted.", compbasemetrics.ALPHA),
		},
		[]string{"producer_name"},
	)

	// TTFT prediction metrics, recorded only when ttftPredictionMetrics is configured.
	// Labels are bounded: estimator (inflight, inflight_plus_request) and
	// prompt_bucket (5 buckets, on ratio and error histograms only).

	ttftObserved = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "ttft_prediction_observed_seconds",
			Help:      metricsutil.HelpMsgWithStability("Time from dispatch to the first streamed response chunk for requests with TTFT prediction enabled.", compbasemetrics.ALPHA),
			Buckets:   ttftSecondsBuckets,
		},
		[]string{"producer_name"},
	)

	ttftPredicted = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "ttft_prediction_predicted_seconds",
			Help:      metricsutil.HelpMsgWithStability("TTFT predicted at dispatch per estimator: inflight = tokens/R, inflight_plus_request = (tokens + uncached prompt)/R.", compbasemetrics.ALPHA),
			Buckets:   ttftSecondsBuckets,
		},
		[]string{"producer_name", "estimator"},
	)

	ttftPredictionRatio = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "ttft_prediction_ratio",
			Help:      metricsutil.HelpMsgWithStability("Observed TTFT divided by predicted TTFT, per estimator. Requests with a zero prediction are not observed here.", compbasemetrics.ALPHA),
			Buckets:   ttftRatioBuckets,
		},
		[]string{"producer_name", "estimator", "prompt_bucket"},
	)

	ttftPredictionError = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "ttft_prediction_error_seconds",
			Help:      metricsutil.HelpMsgWithStability("Observed minus predicted TTFT, per estimator; negative values indicate overprediction.", compbasemetrics.ALPHA),
			Buckets:   ttftErrorBuckets,
		},
		[]string{"producer_name", "estimator", "prompt_bucket"},
	)

	// Cached-token check metrics, recorded with TTFT prediction metrics for
	// requests whose final usage carries prompt_tokens_details.cached_tokens.

	cachedTokensPromptTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "ttft_prediction_cached_check_prompt_tokens_total",
			Help:      metricsutil.HelpMsgWithStability("Prompt tokens reported by the model server for requests in the cached-token check.", compbasemetrics.ALPHA),
		},
		[]string{"producer_name", "prompt_bucket"},
	)

	cachedTokensPredictedTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "ttft_prediction_cached_check_predicted_tokens_total",
			Help:      metricsutil.HelpMsgWithStability("Cached prefix tokens the prefix producer predicted on the target endpoint at dispatch, for requests in the cached-token check.", compbasemetrics.ALPHA),
		},
		[]string{"producer_name", "prompt_bucket"},
	)

	cachedTokensActualTotal = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "ttft_prediction_cached_check_actual_tokens_total",
			Help:      metricsutil.HelpMsgWithStability("Cached prompt tokens reported by the model server (usage.prompt_tokens_details.cached_tokens), for requests in the cached-token check.", compbasemetrics.ALPHA),
		},
		[]string{"producer_name", "prompt_bucket"},
	)

	cachedTokensOutcomes = prometheus.NewCounterVec(
		prometheus.CounterOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "ttft_prediction_cached_check_requests_total",
			Help:      metricsutil.HelpMsgWithStability("Requests in the cached-token check by outcome: match (within 64 tokens), over (predicted more cached tokens than the server found), or under.", compbasemetrics.ALPHA),
		},
		[]string{"producer_name", "prompt_bucket", "outcome"},
	)

	cachedFractionError = prometheus.NewHistogramVec(
		prometheus.HistogramOpts{
			Subsystem: eppmetrics.LLMDRouterEndpointPickerSubsystem,
			Name:      "ttft_prediction_cached_fraction_error",
			Help:      metricsutil.HelpMsgWithStability("Predicted minus actual cached tokens as a fraction of prompt length; positive values mean the router predicted more cached tokens than the server found.", compbasemetrics.ALPHA),
			Buckets:   cachedFractionErrorBuckets,
		},
		[]string{"producer_name", "prompt_bucket"},
	)
)

var (
	// 5 ms to about 82 s.
	ttftSecondsBuckets = prometheus.ExponentialBuckets(0.005, 2, 15)
	// 1/64 to 64: factor of 2 per bucket around 1.
	ttftRatioBuckets = prometheus.ExponentialBuckets(1.0/64, 2, 13)
	// Symmetric around 0, 19 buckets from 10 ms to 40 s on either side.
	ttftErrorBuckets = symmetricBuckets([]float64{0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 10, 40})
	// Symmetric around 0, from 1% to 100% of prompt length on either side.
	cachedFractionErrorBuckets = symmetricBuckets([]float64{0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1})
)

// symmetricBuckets mirrors positive bucket bounds around zero:
// -b[n-1] ... -b[0], 0, b[0] ... b[n-1].
func symmetricBuckets(positive []float64) []float64 {
	out := make([]float64, 0, 2*len(positive)+1)
	for i := len(positive) - 1; i >= 0; i-- {
		out = append(out, -positive[i])
	}
	out = append(out, 0)
	return append(out, positive...)
}

// registerMetrics registers the producer-owned metrics with the plugin's metrics
// recorder. All metrics are shared package-level vectors, so a second producer
// instance re-registering them is a benign no-op; the producer_name label keeps
// each instance's per-endpoint series distinct.
func registerMetrics(registerer prometheus.Registerer) error {
	if registerer == nil {
		return errors.New("inflight load metrics registerer is required")
	}
	for _, collector := range []prometheus.Collector{
		inflightRequests, inflightTokens, prefillCompletions, prefillPending,
		ttftObserved, ttftPredicted, ttftPredictionRatio, ttftPredictionError,
		cachedTokensPromptTotal, cachedTokensPredictedTotal, cachedTokensActualTotal, cachedTokensOutcomes, cachedFractionError,
	} {
		if err := registerer.Register(collector); err != nil {
			var alreadyRegistered prometheus.AlreadyRegisteredError
			if errors.As(err, &alreadyRegistered) && alreadyRegistered.ExistingCollector == collector {
				continue
			}
			return fmt.Errorf("register inflight load metric: %w", err)
		}
	}
	return nil
}

// splitNamespacedName splits a "namespace/name" key (the string form of a
// k8s types.NamespacedName) into its name and namespace. A key with no
// separator is treated as a bare name with an empty namespace.
func splitNamespacedName(id string) (name, namespace string) {
	if i := strings.IndexByte(id, '/'); i >= 0 {
		return id[i+1:], id[:i]
	}
	return id, ""
}

// kvBlocksCollector reports llm_d_epp_inflight_kv_blocks for one producer. It reads both values
// when Prometheus scrapes, so a response chunk updates no gauge.
type kvBlocksCollector struct {
	producer *InFlightLoadProducer
	desc     *prometheus.Desc
}

func newKVBlocksCollector(producer *InFlightLoadProducer) *kvBlocksCollector {
	return &kvBlocksCollector{
		producer: producer,
		desc: prometheus.NewDesc(
			prometheus.BuildFQName("", eppmetrics.LLMDRouterEndpointPickerSubsystem, "inflight_kv_blocks"),
			metricsutil.HelpMsgWithStability("KV cache blocks in use per endpoint: source=router is the blocks the requests in flight hold as the in-flight load producer counts them (whole prompts and the tokens generated so far, a block several requests share counted once), source=engine is the engine's reported KV cache usage times its number of blocks.", compbasemetrics.ALPHA),
			[]string{"endpoint_name", "namespace", "source"},
			prometheus.Labels{"producer_name": producer.typedName.Name},
		),
	}
}

func (c *kvBlocksCollector) Describe(ch chan<- *prometheus.Desc) { ch <- c.desc }

// Collect reports the endpoints whose engine reports a block size, since the producer counts no
// blocks on the others.
func (c *kvBlocksCollector) Collect(ch chan<- prometheus.Metric) {
	c.producer.registeredEndpoints.Range(func(key, value any) bool {
		m := value.(datalayer.Endpoint).GetMetrics()
		if m == nil || m.CacheBlockSize <= 0 {
			return true
		}
		id := key.(string)
		name, namespace := splitNamespacedName(id)
		ch <- prometheus.MustNewConstMetric(c.desc, prometheus.GaugeValue, float64(c.producer.kvBlocks.blocks(id, m.CacheBlockSize)), name, namespace, "router")
		// As in kvcache-utilization-scorer: a scrape without the usage leaves the field at zero or
		// its last value.
		usage, ok := m.ScalarSample(datalayer.ScalarFieldKVCacheUsagePercent)
		if ok && usage.ScrapeTime.Equal(m.UpdateTime) && m.CacheNumBlocks > 0 {
			ch <- prometheus.MustNewConstMetric(c.desc, prometheus.GaugeValue, math.Round(usage.Value*float64(m.CacheNumBlocks)), name, namespace, "engine")
		}
		return true
	})
}
