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

func TestSGLangDecodePreallocQueueExtraction(t *testing.T) {
	tests := []struct {
		name         string
		body         string
		endpoint     func(host string) fwkdl.Endpoint
		wantPresent  bool
		wantPrealloc float64
		wantWaiting  int
		wantRunning  int
	}{
		{
			name: "decode_worker_without_priority_label",
			body: `# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{model_name="m",dp_rank="0"} 2
sglang:num_queue_reqs{model_name="m",dp_rank="1"} 3
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="m",dp_rank="0"} 5
sglang:num_running_reqs{model_name="m",dp_rank="1"} 7
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="m",dp_rank="0"} 0.4
# TYPE sglang:page_size gauge
sglang:page_size{model_name="m"} 16
# TYPE sglang:num_pages gauge
sglang:num_pages{model_name="m"} 1024
# TYPE sglang:num_decode_prealloc_queue_reqs gauge
sglang:num_decode_prealloc_queue_reqs{model_name="m",dp_rank="0"} 4
sglang:num_decode_prealloc_queue_reqs{model_name="m",dp_rank="1"} 6
`,
			endpoint: func(host string) fwkdl.Endpoint {
				return newEndpointAt(host, map[string]string{DefaultEngineTypeLabelKey: "sglang"})
			},
			wantPresent:  true,
			wantPrealloc: 10,
			wantWaiting:  5,
			wantRunning:  12,
		},
		{
			name: "decode_worker_with_priority_scheduling",
			body: `# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{model_name="m",priority=""} 3
sglang:num_queue_reqs{model_name="m",priority="1"} 3
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="m",priority=""} 8
sglang:num_running_reqs{model_name="m",priority="1"} 8
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="m"} 0.55
# TYPE sglang:page_size gauge
sglang:page_size{model_name="m"} 16
# TYPE sglang:num_pages gauge
sglang:num_pages{model_name="m"} 1024
# TYPE sglang:num_decode_prealloc_queue_reqs gauge
sglang:num_decode_prealloc_queue_reqs{model_name="m",priority=""} 9
sglang:num_decode_prealloc_queue_reqs{model_name="m",priority="0"} 4
sglang:num_decode_prealloc_queue_reqs{model_name="m",priority="1"} 5
`,
			endpoint: func(host string) fwkdl.Endpoint {
				return newEndpointAt(host, map[string]string{DefaultEngineTypeLabelKey: "sglang"})
			},
			wantPresent:  true,
			wantPrealloc: 9,
			wantWaiting:  3,
			wantRunning:  8,
		},
		{
			name: "rank_filtered_decode_worker",
			body: `# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{dp_rank="0"} 1
sglang:num_queue_reqs{dp_rank="1"} 2
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{dp_rank="0"} 3
sglang:num_running_reqs{dp_rank="1"} 4
# TYPE sglang:token_usage gauge
sglang:token_usage{dp_rank="0"} 0.2
sglang:token_usage{dp_rank="1"} 0.8
# TYPE sglang:page_size gauge
sglang:page_size{dp_rank="1"} 16
# TYPE sglang:num_pages gauge
sglang:num_pages{dp_rank="1"} 1024
# TYPE sglang:num_decode_prealloc_queue_reqs gauge
sglang:num_decode_prealloc_queue_reqs{dp_rank="0"} 2
sglang:num_decode_prealloc_queue_reqs{dp_rank="1"} 11
`,
			endpoint: func(host string) fwkdl.Endpoint {
				return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
					MetricsHost:  host,
					Labels:       map[string]string{DefaultEngineTypeLabelKey: "sglang"},
					RankIndex:    1,
					RankByHeader: true,
				}, fwkdl.NewMetrics())
			},
			wantPresent:  true,
			wantPrealloc: 11,
			wantWaiting:  2,
			wantRunning:  4,
		},
		{
			name: "prefill_or_unified_worker_omits_prealloc_queue",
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
			endpoint: func(host string) fwkdl.Endpoint {
				return newEndpointAt(host, map[string]string{DefaultEngineTypeLabelKey: "sglang"})
			},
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

			ep := tc.endpoint(mustHost(t, srv.URL))
			beforeErrs := testutil.ToFloat64(eppmetrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(
				sourcemetrics.MetricsDataSourceType, MetricsExtractorType))

			require.NoError(t, p.source.Dispatch(t.Context(), ep))

			afterErrs := testutil.ToFloat64(eppmetrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(
				sourcemetrics.MetricsDataSourceType, MetricsExtractorType))
			assert.Equal(t, beforeErrs, afterErrs, "LlmdDataLayerExtractErrorsTotal must not increment")

			m := ep.GetMetrics()
			assert.Equal(t, tc.wantWaiting, m.WaitingQueueSize)
			assert.Equal(t, tc.wantRunning, m.RunningRequestsSize)

			val, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.SGLangDecodePreallocQueueReqsDataKey)
			assert.Equal(t, tc.wantPresent, ok)
			if tc.wantPresent {
				assert.InDelta(t, tc.wantPrealloc, float64(val), 0.001)
				sample, hasSample := m.CustomScalarSample(attrmetrics.SGLangDecodePreallocQueueReqsKey)
				assert.True(t, hasSample)
				assert.InDelta(t, tc.wantPrealloc, sample.Value, 0.001)
			}
		})
	}
}

func TestSGLangExtractorProducesAndMetricFamilies(t *testing.T) {
	ext, err := newCoreMetricsExtractorPlugin(t.Context(), "core-metrics-extractor", nil)
	require.NoError(t, err)

	produced := ext.Produces()
	assert.Contains(t, produced, attrmetrics.SGLangDecodePreallocQueueReqsDataKey)
	assert.Contains(t, produced, attrmetrics.CustomScalarSampleDataKey(attrmetrics.SGLangDecodePreallocQueueReqsKey))
	assert.Contains(t, ext.MetricFamilies(), "sglang:num_decode_prealloc_queue_reqs")
}
