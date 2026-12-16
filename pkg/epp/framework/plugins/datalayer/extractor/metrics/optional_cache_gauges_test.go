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
	"strings"
	"sync"
	"testing"

	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

func TestMissingDirectCacheGaugesDoNotEmitExtractErrors(t *testing.T) {
	// Payload omits sglang:page_size and sglang:num_pages (matching older or custom SGLang builds).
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
	assert.NotErrorIs(t, err, errMetricNotFound)
	assert.Contains(t, err.Error(), "non-finite")
	assert.Contains(t, err.Error(), "unsupported metric type")
}

func TestDirectCacheGaugesRankMismatchSkipsWithoutError(t *testing.T) {
	ext, err := newCoreMetricsExtractorPlugin(t.Context(), "core-metrics-extractor", nil)
	require.NoError(t, err)

	initial := fwkdl.NewMetrics()
	initial.CacheBlockSize = 32
	initial.CacheNumBlocks = 2048
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels:       map[string]string{DefaultEngineTypeLabelKey: "sglang"},
		RankIndex:    1,
		RankByHeader: true,
	}, initial)

	dpRank := func(r string, v float64) *dto.Metric {
		return &dto.Metric{
			Label: []*dto.LabelPair{{Name: proto.String("dp_rank"), Value: proto.String(r)}},
			Gauge: &dto.Gauge{Value: ptr.To(v)},
		}
	}
	families := sourcemetrics.PrometheusMetricMap{
		"sglang:num_queue_reqs":   {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{dpRank("1", 3)}},
		"sglang:num_running_reqs": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{dpRank("1", 5)}},
		"sglang:token_usage":      {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{dpRank("1", 0.4)}},
		// Cache gauges only exist for dp_rank="0", not this endpoint's dp_rank="1".
		"sglang:page_size": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{dpRank("0", 16)}},
		"sglang:num_pages": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{dpRank("0", 1024)}},
	}

	err = ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload:  families,
		Endpoint: ep,
	})
	require.NoError(t, err)

	m := ep.GetMetrics()
	assert.Equal(t, 3, m.WaitingQueueSize)
	assert.Equal(t, 5, m.RunningRequestsSize)
	assert.Equal(t, 32, m.CacheBlockSize, "previous CacheBlockSize preserved on rank mismatch")
	assert.Equal(t, 2048, m.CacheNumBlocks, "previous CacheNumBlocks preserved on rank mismatch")
}

func TestMissingCacheInfoDoesNotEmitExtractErrors(t *testing.T) {
	body := `# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting 2
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running 6
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc 0.42
`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()

	p, err := buildPipeline(t, srv.URL, nil)
	require.NoError(t, err)

	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})
	initial := ep.GetMetrics().Clone()
	initial.CacheBlockSize = 16
	initial.CacheNumBlocks = 4096
	initial.CachePrefixMatchUnit = 64
	ep.UpdateMetrics(initial)

	beforeErrs := testutil.ToFloat64(eppmetrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(
		sourcemetrics.MetricsDataSourceType, MetricsExtractorType))

	require.NoError(t, p.source.Dispatch(t.Context(), ep))

	afterErrs := testutil.ToFloat64(eppmetrics.LlmdDataLayerExtractErrorsTotal.WithLabelValues(
		sourcemetrics.MetricsDataSourceType, MetricsExtractorType))
	assert.Equal(t, beforeErrs, afterErrs, "absent vllm:cache_config_info must keep extract_errors_total unchanged")

	m := ep.GetMetrics()
	assert.Equal(t, 2, m.WaitingQueueSize)
	assert.Equal(t, 6, m.RunningRequestsSize)
	assert.InDelta(t, 0.42, m.KVCacheUsagePercent, 0.001)
	assert.Equal(t, 16, m.CacheBlockSize, "previous CacheBlockSize preserved when cache_config_info is absent")
	assert.Equal(t, 4096, m.CacheNumBlocks, "previous CacheNumBlocks preserved when cache_config_info is absent")
	assert.Equal(t, 64, m.CachePrefixMatchUnit, "previous CachePrefixMatchUnit preserved when cache_config_info is absent")
}

func TestCacheInfoMalformedStillErrors(t *testing.T) {
	ext, err := newCoreMetricsExtractorPlugin(t.Context(), "core-metrics-extractor", nil)
	require.NoError(t, err)

	baseFamilies := func(cacheInfo *dto.MetricFamily) sourcemetrics.PrometheusMetricMap {
		return sourcemetrics.PrometheusMetricMap{
			"vllm:num_requests_waiting": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(1.0)}}}},
			"vllm:num_requests_running": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(2.0)}}}},
			"vllm:kv_cache_usage_perc":  {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.5)}}}},
			"vllm:cache_config_info":    cacheInfo,
		}
	}

	tests := []struct {
		name      string
		cacheInfo *dto.MetricFamily
		wantSub   string
	}{
		{
			name: "non_finite_gauge_value",
			cacheInfo: &dto.MetricFamily{
				Type:   dto.MetricType_GAUGE.Enum(),
				Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(math.NaN())}}},
			},
			wantSub: "non-finite",
		},
		{
			name: "unsupported_metric_type",
			cacheInfo: &dto.MetricFamily{
				Type:   dto.MetricType_HISTOGRAM.Enum(),
				Metric: []*dto.Metric{{Histogram: &dto.Histogram{SampleCount: proto.Uint64(1)}}},
			},
			wantSub: "unsupported metric type",
		},
		{
			name: "non_integer_block_size_label",
			cacheInfo: &dto.MetricFamily{
				Type: dto.MetricType_GAUGE.Enum(),
				Metric: []*dto.Metric{{
					Gauge: &dto.Gauge{Value: ptr.To(1.0)},
					Label: []*dto.LabelPair{
						{Name: proto.String(CacheConfigBlockSizeInfoMetricName), Value: proto.String("not-an-int")},
						{Name: proto.String(CacheConfigNumGPUBlocksMetricName), Value: proto.String("1024")},
					},
				}},
			},
			wantSub: "invalid syntax",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
				Labels: map[string]string{DefaultEngineTypeLabelKey: "vllm"},
			}, fwkdl.NewMetrics())
			err := ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload:  baseFamilies(tc.cacheInfo),
				Endpoint: ep,
			})
			require.Error(t, err)
			assert.NotErrorIs(t, err, errMetricNotFound)
			assert.Contains(t, err.Error(), tc.wantSub)
		})
	}
}

func TestSkippedOptionalMetricsLoggedOnceAtDefaultVerbosity(t *testing.T) {
	params := &modelServerExtractorParams{
		DefaultEngine: "sglang",
		EngineConfigs: []engineConfigParams{{
			Name:                      "sglang",
			QueuedRequestsSpec:        "sglang:num_queue_reqs",
			DeferredRequestsSpec:      "sglang:num_deferred_reqs",
			RunningRequestsSpec:       "sglang:num_running_reqs",
			KVUsageSpec:               "sglang:token_usage",
			CacheInfoSpec:             "sglang:cache_config_info",
			CacheBlockSizeSpec:        "sglang:page_size",
			CacheNumBlocksSpec:        "sglang:num_pages",
			CacheTotalTokensSpec:      "sglang:hicache_host_total_tokens",
			CacheOffloadDetectionSpec: "sglang:kv_offload_total_bytes_total",
			CustomMetrics: []customMetricConfigParams{{
				AttributeKey: "custom_opt_typo",
				MetricSpec:   `sglang:custom_queue{priority="typo"}`,
				Optional:     true,
			}},
		}},
	}
	ext, err := newCoreMetricsExtractorPlugin(t.Context(), "core-metrics-extractor", params)
	require.NoError(t, err)

	var mu sync.Mutex
	var lines []string
	logger := funcr.New(func(_, args string) {
		mu.Lock()
		lines = append(lines, args)
		mu.Unlock()
	}, funcr.Options{Verbosity: logutil.DEFAULT})
	ctx := log.IntoContext(t.Context(), logger)

	families := sourcemetrics.PrometheusMetricMap{
		"sglang:num_queue_reqs":   {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(1.0)}}}},
		"sglang:num_running_reqs": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(2.0)}}}},
		"sglang:token_usage":      {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.3)}}}},
		// Present family with wrong label value to verify label-mismatch reason is logged.
		"sglang:custom_queue": {
			Type: dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{
				Label: []*dto.LabelPair{{Name: proto.String("priority"), Value: proto.String("high")}},
				Gauge: &dto.Gauge{Value: ptr.To(7.0)},
			}},
		},
	}

	// Scrape concurrently across multiple goroutines and endpoints (including
	// one with nil metadata) to exercise concurrent LoadOrStore deduplication.
	ep1 := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "sglang"},
	}, fwkdl.NewMetrics())
	ep2 := fwkdl.NewEndpoint(nil, fwkdl.NewMetrics())

	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() {
			for range 5 {
				assert.NoError(t, ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: families, Endpoint: ep1}))
				assert.NoError(t, ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: families, Endpoint: ep2}))
			}
		})
	}
	wg.Wait()

	mu.Lock()
	captured := append([]string(nil), lines...)
	mu.Unlock()

	countMatching := func(substr string) int {
		n := 0
		for _, line := range captured {
			if strings.Contains(line, substr) {
				n++
			}
		}
		return n
	}

	assert.Equal(t, 7, len(captured), "expected exactly one DEFAULT-verbosity log per missing optional spec, got: %v", captured)
	assert.Equal(t, 1, countMatching(`"spec"="sglang:num_deferred_reqs"`))
	assert.Equal(t, 1, countMatching(`"spec"="sglang:cache_config_info"`))
	assert.Equal(t, 1, countMatching(`"spec"="sglang:page_size"`))
	assert.Equal(t, 1, countMatching(`"spec"="sglang:num_pages"`))
	assert.Equal(t, 1, countMatching(`"spec"="sglang:hicache_host_total_tokens"`))
	assert.Equal(t, 1, countMatching(`"spec"="sglang:kv_offload_total_bytes_total"`))
	assert.Equal(t, 1, countMatching(`"field"="custom_opt_typo"`))
	assert.Equal(t, 1, countMatching(`"spec"="sglang:custom_queue"`))

	// Subsequent scrapes must still log skipped optional metrics when TRACE verbosity is enabled.
	var traceLines []string
	traceLogger := funcr.New(func(_, args string) {
		mu.Lock()
		traceLines = append(traceLines, args)
		mu.Unlock()
	}, funcr.Options{Verbosity: logutil.TRACE})
	traceCtx := log.IntoContext(t.Context(), traceLogger)
	require.NoError(t, ext.Extract(traceCtx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: families, Endpoint: ep1}))

	mu.Lock()
	traceCaptured := append([]string(nil), traceLines...)
	mu.Unlock()
	skippedAtTrace := 0
	for _, line := range traceCaptured {
		if strings.Contains(line, `"msg"="Skipped optional metric"`) {
			skippedAtTrace++
		}
	}
	assert.Equal(t, 7, skippedAtTrace, "expected subsequent skips to log at TRACE verbosity, got: %v", traceCaptured)
}

func TestCacheOffloadDetectionZeroValueDoesNotLogSkipped(t *testing.T) {
	params := &modelServerExtractorParams{
		DefaultEngine: "vllm",
		EngineConfigs: []engineConfigParams{{
			Name:                      "vllm",
			QueuedRequestsSpec:        "vllm:num_requests_waiting",
			RunningRequestsSpec:       "vllm:num_requests_running",
			KVUsageSpec:               "vllm:kv_cache_usage_perc",
			CacheTotalTokensSpec:      "vllm:kv_offload_config_info",
			CacheTotalTokensLabelName: "cpu_kv_cache_size_typo",
			CacheOffloadDetectionSpec: "vllm:kv_offload_total_bytes_total",
		}},
	}
	ext, err := newCoreMetricsExtractorPlugin(t.Context(), "core-metrics-extractor", params)
	require.NoError(t, err)

	var mu sync.Mutex
	var lines []string
	logger := funcr.New(func(_, args string) {
		mu.Lock()
		lines = append(lines, args)
		mu.Unlock()
	}, funcr.Options{Verbosity: logutil.DEFAULT})
	ctx := log.IntoContext(t.Context(), logger)

	families := sourcemetrics.PrometheusMetricMap{
		"vllm:num_requests_waiting": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.0)}}}},
		"vllm:num_requests_running": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.0)}}}},
		"vllm:kv_cache_usage_perc":  {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.0)}}}},
		// Present family with a different label name than configured -> logs label mismatch once.
		"vllm:kv_offload_config_info": {
			Type: dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{
				Label: []*dto.LabelPair{{Name: proto.String("cpu_kv_cache_size_tokens"), Value: proto.String("10000")}},
				Gauge: &dto.Gauge{Value: ptr.To(1.0)},
			}},
		},
		// Present zero counter on startup -> valid series, must NOT log as skipped.
		"vllm:kv_offload_total_bytes_total": {Type: dto.MetricType_COUNTER.Enum(), Metric: []*dto.Metric{{Counter: &dto.Counter{Value: ptr.To(0.0)}}}},
	}
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "vllm"},
	}, fwkdl.NewMetrics())

	require.NoError(t, ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: families, Endpoint: ep}))
	assert.False(t, ep.GetMetrics().KvCacheOffloadDetected)

	mu.Lock()
	captured := append([]string(nil), lines...)
	mu.Unlock()
	require.Len(t, captured, 1, "only CacheTotalTokens label mismatch should log, got: %v", captured)
	assert.Contains(t, captured[0], `"field"="CacheTotalTokens"`)
	assert.Contains(t, captured[0], `cpu_kv_cache_size_typo`)

	// Verify healthy "None" label value on a matching label name does NOT log as skipped.
	paramsValidLabel := &modelServerExtractorParams{
		DefaultEngine: "vllm",
		EngineConfigs: []engineConfigParams{{
			Name:                      "vllm",
			QueuedRequestsSpec:        "vllm:num_requests_waiting",
			RunningRequestsSpec:       "vllm:num_requests_running",
			KVUsageSpec:               "vllm:kv_cache_usage_perc",
			CacheTotalTokensSpec:      "vllm:kv_offload_config_info",
			CacheTotalTokensLabelName: "cpu_kv_cache_size_tokens",
			CacheOffloadDetectionSpec: "vllm:kv_offload_total_bytes_total",
		}},
	}
	extValid, err := newCoreMetricsExtractorPlugin(t.Context(), "core-metrics-extractor", paramsValidLabel)
	require.NoError(t, err)
	familiesNone := sourcemetrics.PrometheusMetricMap{
		"vllm:num_requests_waiting": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.0)}}}},
		"vllm:num_requests_running": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.0)}}}},
		"vllm:kv_cache_usage_perc":  {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.0)}}}},
		"vllm:kv_offload_config_info": {
			Type: dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{
				Label: []*dto.LabelPair{{Name: proto.String("cpu_kv_cache_size_tokens"), Value: proto.String("None")}},
				Gauge: &dto.Gauge{Value: ptr.To(1.0)},
			}},
		},
		"vllm:kv_offload_total_bytes_total": {Type: dto.MetricType_COUNTER.Enum(), Metric: []*dto.Metric{{Counter: &dto.Counter{Value: ptr.To(0.0)}}}},
	}
	mu.Lock()
	lines = nil
	mu.Unlock()
	require.NoError(t, extValid.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: familiesNone, Endpoint: ep}))
	mu.Lock()
	afterNone := append([]string(nil), lines...)
	mu.Unlock()
	assert.Empty(t, afterNone, "present None/zero offload metrics must not log as skipped, got: %v", afterNone)
}
