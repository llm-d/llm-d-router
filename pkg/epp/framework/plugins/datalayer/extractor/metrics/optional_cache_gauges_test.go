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
	"math"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"k8s.io/utils/ptr"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

func TestMissingDirectCacheGaugesDoNotEmitExtractErrors(t *testing.T) {
	// Payload omits sglang:page_size and sglang:num_pages (matching newer/minimal SGLang builds).
	body := `# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{model_name="m"} 4
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="m"} 9
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="m"} 0.65
`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()

	p, err := buildPipeline(t, srv.URL, nil)
	require.NoError(t, err)

	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "sglang",
	})
	// Pre-populate cache fields to verify absent gauges leave them untouched rather than zeroing.
	initial := ep.GetMetrics().Clone()
	initial.CacheBlockSize = 16
	initial.CacheNumBlocks = 4096
	ep.UpdateMetrics(initial)

	beforeErrs := testutil.ToFloat64(eppmetrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(
		sourcemetrics.MetricsDataSourceType, MetricsExtractorType))

	require.NoError(t, p.source.Dispatch(t.Context(), ep))

	afterErrs := testutil.ToFloat64(eppmetrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(
		sourcemetrics.MetricsDataSourceType, MetricsExtractorType))
	assert.Equal(t, beforeErrs, afterErrs, "absent direct cache gauges must keep extract_errors_total unchanged")

	m := ep.GetMetrics()
	assert.Equal(t, 4, m.WaitingQueueSize)
	assert.Equal(t, 9, m.RunningRequestsSize)
	assert.InDelta(t, 0.65, m.KVCacheUsagePercent, 0.001)
	assert.Equal(t, 16, m.CacheBlockSize, "previous CacheBlockSize preserved when gauge is absent")
	assert.Equal(t, 4096, m.CacheNumBlocks, "previous CacheNumBlocks preserved when gauge is absent")
}

func TestDirectCacheGaugesMalformedValueStillErrors(t *testing.T) {
	ext, err := newCoreMetricsExtractorPlugin(t.Context(), "core-metrics-extractor", nil)
	require.NoError(t, err)

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "sglang"},
	}, fwkdl.NewMetrics())

	families := sourcemetrics.PrometheusMetricMap{
		"sglang:num_queue_reqs": {
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(1.0)}}},
		},
		"sglang:num_running_reqs": {
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(2.0)}}},
		},
		"sglang:token_usage": {
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.5)}}},
		},
		"sglang:page_size": {
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(math.NaN())}}},
		},
		"sglang:num_pages": {
			Type:   dto.MetricType_HISTOGRAM.Enum(),
			Metric: []*dto.Metric{{Histogram: &dto.Histogram{SampleCount: proto.Uint64(1)}}},
		},
	}

	err = ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload:  families,
		Endpoint: ep,
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "non-finite")
	assert.Contains(t, err.Error(), "unsupported metric type")
}
