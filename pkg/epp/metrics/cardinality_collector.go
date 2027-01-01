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

package metrics

import (
	"github.com/prometheus/client_golang/prometheus"
	compbasemetrics "k8s.io/component-base/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
)

var (
	descMetricLabelValues = prometheus.NewDesc(
		prometheus.BuildFQName("", LLMDRouterEndpointPickerSubsystem, "metric_label_values"),
		metricsutil.HelpMsgWithStability("Number of distinct values holding a slot under the metric label limit.", compbasemetrics.ALPHA),
		[]string{"limiter"}, nil,
	)
	descMetricLabelLimit = prometheus.NewDesc(
		prometheus.BuildFQName("", LLMDRouterEndpointPickerSubsystem, "metric_label_limit"),
		metricsutil.HelpMsgWithStability("Maximum number of distinct values the metric label limit admits.", compbasemetrics.ALPHA),
		[]string{"limiter"}, nil,
	)
	descMetricLabelOverflow = prometheus.NewDesc(
		prometheus.BuildFQName("", LLMDRouterEndpointPickerSubsystem, "metric_label_overflow_total"),
		metricsutil.HelpMsgWithStability("Total number of metric label lookups folded into the overflow label value, by reason.", compbasemetrics.ALPHA),
		[]string{"limiter", "reason"}, nil,
	)
)

// labelLimitCollector reads the label limiters at scrape time, so every series exists from
// startup.
type labelLimitCollector struct{}

var _ prometheus.Collector = labelLimitCollector{}

// Describe implements prometheus.Collector.
func (labelLimitCollector) Describe(ch chan<- *prometheus.Desc) {
	ch <- descMetricLabelValues
	ch <- descMetricLabelLimit
	ch <- descMetricLabelOverflow
}

// Collect implements prometheus.Collector.
func (labelLimitCollector) Collect(ch chan<- prometheus.Metric) {
	collectLabelStats(ch, "model_name", modelLabelLimiter.Stats())
	collectLabelStats(ch, "fairness_id", metricsutil.FairnessIDLabelStats())
}

func collectLabelStats(ch chan<- prometheus.Metric, limiter string, stats metricsutil.LabelStats) {
	ch <- prometheus.MustNewConstMetric(descMetricLabelValues, prometheus.GaugeValue, float64(stats.Values), limiter)
	ch <- prometheus.MustNewConstMetric(descMetricLabelLimit, prometheus.GaugeValue, float64(stats.Limit), limiter)
	ch <- prometheus.MustNewConstMetric(descMetricLabelOverflow, prometheus.CounterValue, float64(stats.LimitOverflows), limiter, "limit")
	ch <- prometheus.MustNewConstMetric(descMetricLabelOverflow, prometheus.CounterValue, float64(stats.InvalidOverflows), limiter, "invalid")
}
