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
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

func TestSGLangPrefillQueueExtraction(t *testing.T) {
	tests := []struct {
		name          string
		body          string
		rankIndex     int
		rankByHeader  bool
		wantPresent   bool
		wantBootstrap float64
		wantInflight  float64
		wantWaiting   int
		wantRunning   int
	}{
		{
			name: "prefill_worker_without_priority_label",
			body: `# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{model_name="m",dp_rank="0"} 2
sglang:num_queue_reqs{model_name="m",dp_rank="1"} 3
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="m",dp_rank="0"} 4
sglang:num_running_reqs{model_name="m",dp_rank="1"} 5
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="m",dp_rank="0"} 0.3
# TYPE sglang:page_size gauge
sglang:page_size{model_name="m"} 16
# TYPE sglang:num_pages gauge
sglang:num_pages{model_name="m"} 1024
# TYPE sglang:num_prefill_bootstrap_queue_reqs gauge
sglang:num_prefill_bootstrap_queue_reqs{model_name="m",dp_rank="0"} 3
sglang:num_prefill_bootstrap_queue_reqs{model_name="m",dp_rank="1"} 5
# TYPE sglang:num_prefill_inflight_queue_reqs gauge
sglang:num_prefill_inflight_queue_reqs{model_name="m",dp_rank="0"} 2
sglang:num_prefill_inflight_queue_reqs{model_name="m",dp_rank="1"} 6
`,
			wantPresent:   true,
			wantBootstrap: 8,
			wantInflight:  8,
			wantWaiting:   5,
			wantRunning:   9,
		},
		{
			name: "prefill_worker_with_priority_scheduling",
			body: `# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{model_name="m",priority=""} 3
sglang:num_queue_reqs{model_name="m",priority="0"} 1
sglang:num_queue_reqs{model_name="m",priority="1"} 2
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="m",priority=""} 6
sglang:num_running_reqs{model_name="m",priority="0"} 2
sglang:num_running_reqs{model_name="m",priority="1"} 4
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="m"} 0.45
# TYPE sglang:page_size gauge
sglang:page_size{model_name="m"} 16
# TYPE sglang:num_pages gauge
sglang:num_pages{model_name="m"} 1024
# TYPE sglang:num_prefill_bootstrap_queue_reqs gauge
sglang:num_prefill_bootstrap_queue_reqs{model_name="m",priority=""} 7
sglang:num_prefill_bootstrap_queue_reqs{model_name="m",priority="0"} 3
sglang:num_prefill_bootstrap_queue_reqs{model_name="m",priority="1"} 4
# TYPE sglang:num_prefill_inflight_queue_reqs gauge
sglang:num_prefill_inflight_queue_reqs{model_name="m",priority=""} 9
sglang:num_prefill_inflight_queue_reqs{model_name="m",priority="0"} 5
sglang:num_prefill_inflight_queue_reqs{model_name="m",priority="1"} 4
`,
			wantPresent:   true,
			wantBootstrap: 7,
			wantInflight:  9,
			wantWaiting:   3,
			wantRunning:   6,
		},
		{
			name: "rank_filtered_prefill_worker",
			body: `# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{dp_rank="0"} 1
sglang:num_queue_reqs{dp_rank="1"} 4
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{dp_rank="0"} 2
sglang:num_running_reqs{dp_rank="1"} 5
# TYPE sglang:token_usage gauge
sglang:token_usage{dp_rank="0"} 0.2
sglang:token_usage{dp_rank="1"} 0.7
# TYPE sglang:page_size gauge
sglang:page_size{dp_rank="1"} 16
# TYPE sglang:num_pages gauge
sglang:num_pages{dp_rank="1"} 1024
# TYPE sglang:num_prefill_bootstrap_queue_reqs gauge
sglang:num_prefill_bootstrap_queue_reqs{dp_rank="0"} 2
sglang:num_prefill_bootstrap_queue_reqs{dp_rank="1"} 11
# TYPE sglang:num_prefill_inflight_queue_reqs gauge
sglang:num_prefill_inflight_queue_reqs{dp_rank="0"} 3
sglang:num_prefill_inflight_queue_reqs{dp_rank="1"} 13
`,
			rankIndex:     1,
			rankByHeader:  true,
			wantPresent:   true,
			wantBootstrap: 11,
			wantInflight:  13,
			wantWaiting:   4,
			wantRunning:   5,
		},
		{
			name: "decode_or_unified_worker_omits_prefill_queues",
			body: `# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{model_name="m"} 1
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="m"} 2
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="m"} 0.3
# TYPE sglang:page_size gauge
sglang:page_size{model_name="m"} 16
# TYPE sglang:num_pages gauge
sglang:num_pages{model_name="m"} 1024
`,
			wantPresent: false,
			wantWaiting: 1,
			wantRunning: 2,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()

			p, err := buildPipeline(t, srv.URL, nil)
			require.NoError(t, err)

			host := mustHost(t, srv.URL)
			var ep fwkdl.Endpoint
			if tc.rankByHeader {
				ep = fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
					MetricsHost:  host,
					Labels:       map[string]string{DefaultEngineTypeLabelKey: "sglang"},
					RankIndex:    tc.rankIndex,
					RankByHeader: true,
				}, fwkdl.NewMetrics())
			} else {
				ep = newEndpointAt(host, map[string]string{DefaultEngineTypeLabelKey: "sglang"})
			}

			beforeErrs := testutil.ToFloat64(eppmetrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(
				sourcemetrics.MetricsDataSourceType, MetricsExtractorType))

			require.NoError(t, p.source.Dispatch(t.Context(), ep))

			afterErrs := testutil.ToFloat64(eppmetrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(
				sourcemetrics.MetricsDataSourceType, MetricsExtractorType))
			assert.Equal(t, beforeErrs, afterErrs, "LlmdDataLayerExtractErrorsTotal must not increment")

			m := ep.GetMetrics()
			assert.Equal(t, tc.wantWaiting, m.WaitingQueueSize)
			assert.Equal(t, tc.wantRunning, m.RunningRequestsSize)

			bootVal, hasBoot := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.SGLangPrefillBootstrapQueueReqsDataKey)
			assert.Equal(t, tc.wantPresent, hasBoot)
			bootSample, hasBootSample := m.CustomScalarSample(attrmetrics.SGLangPrefillBootstrapQueueReqsKey)
			assert.Equal(t, tc.wantPresent, hasBootSample)

			inflightVal, hasInflight := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.SGLangPrefillInflightQueueReqsDataKey)
			assert.Equal(t, tc.wantPresent, hasInflight)
			inflightSample, hasInflightSample := m.CustomScalarSample(attrmetrics.SGLangPrefillInflightQueueReqsKey)
			assert.Equal(t, tc.wantPresent, hasInflightSample)

			if tc.wantPresent {
				assert.InDelta(t, tc.wantBootstrap, float64(bootVal), 0.001)
				assert.InDelta(t, tc.wantBootstrap, bootSample.Value, 0.001)
				assert.InDelta(t, tc.wantInflight, float64(inflightVal), 0.001)
				assert.InDelta(t, tc.wantInflight, inflightSample.Value, 0.001)
			}
		})
	}
}

func TestSGLangPrefillQueuesProducesAndMetricFamilies(t *testing.T) {
	ext, err := newCoreMetricsExtractorPlugin(t.Context(), "core-metrics-extractor", nil)
	require.NoError(t, err)

	produced := ext.Produces()
	assert.Contains(t, produced, attrmetrics.SGLangPrefillBootstrapQueueReqsDataKey)
	assert.Contains(t, produced, attrmetrics.CustomScalarSampleDataKey(attrmetrics.SGLangPrefillBootstrapQueueReqsKey))
	assert.Contains(t, produced, attrmetrics.SGLangPrefillInflightQueueReqsDataKey)
	assert.Contains(t, produced, attrmetrics.CustomScalarSampleDataKey(attrmetrics.SGLangPrefillInflightQueueReqsKey))

	families := ext.MetricFamilies()
	assert.Contains(t, families, "sglang:num_prefill_bootstrap_queue_reqs")
	assert.Contains(t, families, "sglang:num_prefill_inflight_queue_reqs")
}
