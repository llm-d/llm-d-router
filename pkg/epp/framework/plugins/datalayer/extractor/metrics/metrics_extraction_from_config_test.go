/*
Copyright 2026 The Kubernetes Authors.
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

// TestMetricsExtractionFromConfig tests the full pipeline:
//
//  1. Instantiate data source and extractor via constructor functions.
//  2. Start an httptest.Server serving Prometheus metrics.
//  3. Poll the server and verify extracted endpoint metrics.
//
// These tests cover:
//   - Default configuration: all five vLLM metrics collected.
//   - LoRA disabled via engineConfigs (loraSpec: ""): no LoRA extraction, no error.
//   - Metric family absent from server: Poll returns an error containing the
//     family name (this is what the collector would log on first occurrence).
//   - "Not scraping metric" startup logging: factory succeeds and the extractor
//     silently skips the disabled spec during Poll.
//   - Multiple extractors: different extractors can extract different subsets from one source.

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	sourcehttp "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/http"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

// pipeline pairs a typed HTTPDataSource with its extractor. Tests assert
// against the dispatcher contract via Poll (which fans extract errors out
// through LlmdDataLayerExtractErrorsTotal, not the return value), and against
// the extractor's error logic by reaching into source/ext directly.
type pipeline struct {
	source *sourcehttp.HTTPDataSource[sourcemetrics.PrometheusMetricMap]
	ext    *Extractor
}

// Poll dispatches the source: fetches data and runs every bound extractor.
// Per the PollingDispatcher contract, per-extractor failures are recorded via
// LlmdDataLayerExtractErrorsTotal and do NOT surface as a returned error here.
func (p *pipeline) Poll(ctx context.Context, ep fwkdl.Endpoint) error {
	return p.source.Dispatch(ctx, ep)
}

// buildSource creates a typed HTTPDataSource[PrometheusMetricMap] pointing at
// the given server URL.
func buildSource(t *testing.T, serverURL string) *sourcehttp.HTTPDataSource[sourcemetrics.PrometheusMetricMap] {
	t.Helper()

	parsedURL, err := url.Parse(serverURL)
	require.NoError(t, err, "failed to parse server URL")

	source, err := sourcemetrics.NewHTTPMetricsDataSource(parsedURL.Scheme, parsedURL.Path, "metrics-data-source")
	require.NoError(t, err, "failed to create metrics data source")
	return source
}

// buildExtractor creates a CoreMetricsExtractor with the given params (nil = defaults).
func buildExtractor(t *testing.T, params *modelServerExtractorParams) *Extractor {
	t.Helper()
	ext, err := newCoreMetricsExtractorPlugin(context.Background(), "core-metrics-extractor", params)
	require.NoError(t, err, "failed to create extractor")
	return ext
}

// buildPipeline wires a MetricsDataSource and a CoreMetricsExtractor into a pipeline.
// params may be nil to use built-in defaults.
func buildPipeline(t *testing.T, serverURL string, params *modelServerExtractorParams) (*pipeline, error) {
	t.Helper()
	source := buildSource(t, serverURL)
	ext, err := newCoreMetricsExtractorPlugin(context.Background(), "core-metrics-extractor", params)
	if err != nil {
		return nil, err
	}
	if err := source.AppendExtractor(ext); err != nil {
		return nil, err
	}
	return &pipeline{source: source, ext: ext}, nil
}

// newEndpointAt creates a fwkdl.Endpoint with the given host (host:port) and optional labels.
func newEndpointAt(host string, labels map[string]string) fwkdl.Endpoint {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		MetricsHost: host,
		Labels:      labels,
	}, fwkdl.NewMetrics())
}

// mustHost is a test helper that parses a URL and returns the host:port portion.
func mustHost(t *testing.T, rawURL string) string {
	t.Helper()
	u, err := url.Parse(rawURL)
	require.NoError(t, err)
	return u.Host
}

// TestExtractorStampsPollScrapeTime checks that UpdateTime and the samples
// carry PollInput.ScrapeTime, the fetch time a shared scrape (sharedScrapeTTL)
// reports, not the time of the extraction.
func TestExtractorStampsPollScrapeTime(t *testing.T) {
	registry := NewMappingRegistry()
	mapping, err := NewMapping(WaitingMetric, RunningMetric, "", "", "")
	require.NoError(t, err)
	require.NoError(t, registry.Register(DefaultEngineType, mapping))
	ext, err := NewCoreMetricsExtractor(registry, "")
	require.NoError(t, err)

	ep := newEndpointAt("10.0.0.1:8000", nil)
	fetched := time.Unix(1_000_000, 0)
	payload := sourcemetrics.PrometheusMetricMap{WaitingMetric: gaugeFamily(7), RunningMetric: gaugeFamily(3)}
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: payload, Endpoint: ep, ScrapeTime: fetched,
	}))

	got := ep.GetMetrics()
	assert.Equal(t, 7, got.WaitingQueueSize)
	assert.True(t, got.UpdateTime.Equal(fetched), "UpdateTime %v, want the fetch time %v", got.UpdateTime, fetched)
	sample, ok := got.ScalarSample(fwkdl.ScalarFieldWaitingQueueSize)
	require.True(t, ok)
	assert.True(t, sample.ScrapeTime.Equal(fetched), "ScrapeTime %v, want %v", sample.ScrapeTime, fetched)
}

// TestMetricsExtractionDefaultConfig verifies that the default factory parameters
// collect all five vLLM metrics from a real (httptest) Prometheus endpoint.
func TestMetricsExtractionDefaultConfig(t *testing.T) {
	srv := createMockServer([]MetricMock{
		{Name: WaitingMetric, Value: 7},
		{Name: RunningMetric, Value: 3},
		{Name: KVCacheMetric, Value: 0.55},
		{
			Name:  LoRAMetric,
			Value: float64(time.Now().Unix()),
			Labels: map[string]string{
				LoraInfoRunningAdaptersMetricName: "adapter-a,adapter-b",
				LoraInfoWaitingAdaptersMetricName: "adapter-c",
				LoraInfoMaxAdaptersMetricName:     "4",
			},
		},
		{
			Name:  CacheConfigMetric,
			Value: 1,
			Labels: map[string]string{
				CacheConfigBlockSizeInfoMetricName: "16",
				CacheConfigNumGPUBlocksMetricName:  "512",
			},
		},
	})
	defer srv.Close()

	p, err := buildPipeline(t, srv.URL, nil)
	require.NoError(t, err)

	ctx := context.Background()
	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})

	require.NoError(t, p.Poll(ctx, ep))

	m := ep.GetMetrics()
	assert.Equal(t, 7, m.WaitingQueueSize, "WaitingQueueSize")
	assert.Equal(t, 3, m.RunningRequestsSize, "RunningRequestsSize")
	assert.InDelta(t, 0.55, m.KVCacheUsagePercent, 0.001, "KVCacheUsagePercent")
	assert.Equal(t, 4, m.MaxActiveModels, "MaxActiveModels")
	assert.Contains(t, m.ActiveModels, "adapter-a")
	assert.Contains(t, m.ActiveModels, "adapter-b")
	assert.Contains(t, m.WaitingModels, "adapter-c")
	assert.Equal(t, 16, m.CacheBlockSize, "CacheBlockSize")
	assert.Equal(t, 512, m.CacheNumBlocks, "CacheNumBlocks")
}

// TestMetricsExtractionCPUBackendVLLM verifies the RHAI-195 contract for a
// CPU-backed vLLM endpoint. CPU vLLM exposes the same scheduling metric names
// as GPU vLLM and currently retains the num_gpu_blocks label on
// vllm:cache_config_info even though those blocks are CPU-resident.
//
// The LoRA family is intentionally absent: a CPU deployment without LoRA
// adapters must still be scrapeable and usable by the EPP.
func TestMetricsExtractionCPUBackendVLLM(t *testing.T) {
	srv := createMockServer([]MetricMock{
		{Name: WaitingMetric, Value: 6},
		{Name: RunningMetric, Value: 2},
		{Name: KVCacheMetric, Value: 0.42},
		{
			Name:  CacheConfigMetric,
			Value: 1,
			Labels: map[string]string{
				CacheConfigBlockSizeInfoMetricName: "16",
				CacheConfigNumGPUBlocksMetricName:  "2048",
			},
		},
	})
	defer srv.Close()

	p, err := buildPipeline(t, srv.URL, nil)
	require.NoError(t, err)

	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
		// The extractor must not make a GPU-specific decision based on this
		// label; CPU and GPU vLLM use the same default metric mapping.
		"accelerator": "cpu",
	})

	data, err := p.source.Poll(context.Background(), ep)
	require.NoError(t, err)
	require.NoError(t, p.ext.Extract(context.Background(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload:  data,
		Endpoint: ep,
	}))

	m := ep.GetMetrics()
	assert.Equal(t, 6, m.WaitingQueueSize, "WaitingQueueSize")
	assert.Equal(t, 2, m.RunningRequestsSize, "RunningRequestsSize")
	assert.InDelta(t, 0.42, m.KVCacheUsagePercent, 0.001, "KVCacheUsagePercent")
	assert.Equal(t, 16, m.CacheBlockSize, "CacheBlockSize")
	assert.Equal(t, 2048, m.CacheNumBlocks, "CPU KV cache block count")
	assert.Empty(t, m.ActiveModels, "CPU vLLM without LoRA must have no active adapters")
}

// TestMetricsExtractionLoRADisabledViaConfig verifies the "disable a specific metric"
// pattern: with loraSpec: "", the extractor skips LoRA entirely — no extraction attempt,
// no error for the missing/present family, and ActiveModels stays at its zero value.
func TestMetricsExtractionLoRADisabledViaConfig(t *testing.T) {
	// Server serves LoRA metrics — but they should be silently ignored.
	srv := createMockServer([]MetricMock{
		{Name: WaitingMetric, Value: 5},
		{Name: RunningMetric, Value: 2},
		{Name: KVCacheMetric, Value: 0.3},
		{
			Name:  LoRAMetric,
			Value: float64(time.Now().Unix()),
			Labels: map[string]string{
				LoraInfoRunningAdaptersMetricName: "some-adapter",
				LoraInfoMaxAdaptersMetricName:     "2",
			},
		},
	})
	defer srv.Close()

	// Override only the vllm engine config — loraSpec is explicitly empty.
	// All other spec fields must be provided because engineConfigs is full-replacement
	// per engine name (not a field-level merge).
	params := &modelServerExtractorParams{
		EngineConfigs: []engineConfigParams{
			{
				Name:                "vllm",
				QueuedRequestsSpec:  "vllm:num_requests_waiting",
				RunningRequestsSpec: "vllm:num_requests_running",
				KVUsageSpec:         "vllm:kv_cache_usage_perc",
				LoRASpec:            "", // disabled
				CacheInfoSpec:       "",
			},
		},
	}

	p, err := buildPipeline(t, srv.URL, params)
	require.NoError(t, err)

	ctx := context.Background()
	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})

	require.NoError(t, p.Poll(ctx, ep))

	m := ep.GetMetrics()
	assert.Equal(t, 5, m.WaitingQueueSize)
	assert.Equal(t, 2, m.RunningRequestsSize)
	assert.InDelta(t, 0.3, m.KVCacheUsagePercent, 0.001)
	assert.Empty(t, m.ActiveModels, "ActiveModels should be empty when loraSpec is disabled")
	assert.Empty(t, m.WaitingModels)
	assert.Zero(t, m.MaxActiveModels)
}

// TestMetricsExtractionDeferredDroppedByEngineConfigOverride: an engineConfigs
// entry named vllm replaces the built-in config, so one without
// deferredRequestsSpec publishes no DeferredQueueSize.
func TestMetricsExtractionDeferredDroppedByEngineConfigOverride(t *testing.T) {
	srv := createMockServer([]MetricMock{
		{Name: WaitingMetric, Value: 5},
		{Name: "vllm:num_requests_kv_fetch_by_stage", Value: 2, Labels: map[string]string{"stage": "in_progress"}},
		{Name: RunningMetric, Value: 2},
		{Name: KVCacheMetric, Value: 0.3},
	})
	defer srv.Close()

	params := &modelServerExtractorParams{
		EngineConfigs: []engineConfigParams{
			{
				Name:                "vllm",
				QueuedRequestsSpec:  "vllm:num_requests_waiting",
				RunningRequestsSpec: "vllm:num_requests_running",
				KVUsageSpec:         "vllm:kv_cache_usage_perc",
			},
		},
	}

	p, err := buildPipeline(t, srv.URL, params)
	require.NoError(t, err)

	ctx := context.Background()
	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})

	require.NoError(t, p.Poll(ctx, ep))

	assert.Equal(t, 5, ep.GetMetrics().WaitingQueueSize)
	assertNoScalarMetric(t, ep, "DeferredQueueSize")
}

// TestMetricsExtractionMissingMetricFamilyReturnsError verifies the error-path behavior:
// when the server does not serve a required metric that the extractor is configured to
// collect, Poll returns an error whose message names the missing metric family.
//
// LoRA is excluded because vLLM only emits vllm:lora_requests_info once an adapter has
// been loaded, so the absent family is a legitimate "no adapters" signal rather than
// an error (#926). The LoRA-tolerance case is asserted by
// TestMetricsExtractionLoRAFamilyAbsentNoError.
func TestMetricsExtractionMissingMetricFamilyReturnsError(t *testing.T) {
	tests := []struct {
		name           string
		served         []MetricMock
		wantErrContain string
	}{
		{
			name:           "all metric families absent",
			served:         []MetricMock{},
			wantErrContain: "not found",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := createMockServer(tc.served)
			defer srv.Close()

			p, err := buildPipeline(t, srv.URL, nil)
			require.NoError(t, err)

			ctx := context.Background()
			ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
				DefaultEngineTypeLabelKey: "vllm",
			})

			// Drive Poll + Extract directly so the extractor's error surfaces.
			// The dispatcher contract intentionally swallows extractor errors
			// into LlmdDataLayerExtractErrorsTotal; this test asserts on the error
			// itself.
			data, err := p.source.Poll(ctx, ep)
			require.NoError(t, err, "fetch should succeed; we are testing the extractor's error path")
			pollErr := p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep})

			require.Error(t, pollErr, "expected error for missing metric family")
			assert.True(t, strings.Contains(pollErr.Error(), tc.wantErrContain),
				"error %q should contain %q", pollErr.Error(), tc.wantErrContain)
		})
	}
}

// TestMetricsExtractionLoRAFamilyAbsentNoError asserts the #926 fix end-to-end:
// when vLLM has loaded no LoRA adapters and therefore emits no
// vllm:lora_requests_info family, Extract returns no error and still populates
// the other (required) metrics. Before the fix the extractor would return an
// "lora_requests_info not found" error and the EPP would increment
// LlmdDataLayerExtractErrorsTotal on every poll of any vanilla deployment.
func TestMetricsExtractionLoRAFamilyAbsentNoError(t *testing.T) {
	srv := createMockServer([]MetricMock{
		{Name: WaitingMetric, Value: 4},
		{Name: RunningMetric, Value: 1},
		{Name: KVCacheMetric, Value: 0.2},
		{
			Name:  CacheConfigMetric,
			Value: 1,
			Labels: map[string]string{
				CacheConfigBlockSizeInfoMetricName: "16",
				CacheConfigNumGPUBlocksMetricName:  "512",
			},
		},
	})
	defer srv.Close()

	p, err := buildPipeline(t, srv.URL, nil)
	require.NoError(t, err)

	ctx := context.Background()
	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})

	data, err := p.source.Poll(ctx, ep)
	require.NoError(t, err)
	require.NoError(t, p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}),
		"missing optional LoRA family must not be an extraction error")

	m := ep.GetMetrics()
	assert.Equal(t, 4, m.WaitingQueueSize, "WaitingQueueSize")
	assert.Equal(t, 1, m.RunningRequestsSize, "RunningRequestsSize")
	assert.InDelta(t, 0.2, m.KVCacheUsagePercent, 0.001, "KVCacheUsagePercent")
}

// TestMetricsExtractionDisabledSpecNoError verifies that when all metric specs are
// disabled (empty strings), Extract does not return an error even when the server
// serves nothing. It calls Extract directly because Poll records extractor errors
// to LlmdDataLayerExtractErrorsTotal and returns nil.
func TestMetricsExtractionDisabledSpecNoError(t *testing.T) {
	srv := createMockServer([]MetricMock{})
	defer srv.Close()

	params := &modelServerExtractorParams{
		EngineConfigs: []engineConfigParams{
			{
				Name:                "vllm",
				QueuedRequestsSpec:  "",
				RunningRequestsSpec: "",
				KVUsageSpec:         "",
				LoRASpec:            "",
				CacheInfoSpec:       "",
			},
		},
	}

	p, err := buildPipeline(t, srv.URL, params)
	require.NoError(t, err)

	ctx := t.Context()
	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})

	data, err := p.source.Poll(ctx, ep)
	require.NoError(t, err)
	assert.NoError(t, p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}),
		"disabled specs must not be extracted, so absent metric families are not an error")
}

func TestMetricsExtractionCustomScalarFromConfig(t *testing.T) {
	const attributeKey = "custom.queue_depth"

	srv := createMockServer([]MetricMock{
		{
			Name:  "custom_queue_depth",
			Value: 42.5,
			Labels: map[string]string{
				"tier": "gold",
			},
		},
	})
	defer srv.Close()

	params := &modelServerExtractorParams{
		EngineConfigs: []engineConfigParams{
			{
				Name: "vllm",
				CustomMetrics: []customMetricConfigParams{
					{
						AttributeKey: attributeKey,
						MetricSpec:   "custom_queue_depth{tier=gold}",
					},
				},
			},
		},
	}

	p, err := buildPipeline(t, srv.URL, params)
	require.NoError(t, err)

	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})

	require.NoError(t, p.Poll(context.Background(), ep))

	got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey(attributeKey))
	require.True(t, ok, "custom scalar metric should be stored as an endpoint attribute")
	assert.InDelta(t, 42.5, float64(got), 0.001)
	assert.Zero(t, ep.GetMetrics().WaitingQueueSize)
	assert.Zero(t, ep.GetMetrics().RunningRequestsSize)
	assert.Zero(t, ep.GetMetrics().KVCacheUsagePercent)
}

func TestMetricsExtractionCustomCounterFromConfig(t *testing.T) {
	const attributeKey = "custom.total_requests"

	ext := buildExtractor(t, &modelServerExtractorParams{
		EngineConfigs: []engineConfigParams{
			{
				Name: "vllm",
				CustomMetrics: []customMetricConfigParams{
					{
						AttributeKey: attributeKey,
						MetricSpec:   "custom_total_requests",
					},
				},
			},
		},
	})

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "vllm"},
	}, nil)
	err := ext.Extract(context.Background(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Endpoint: ep,
		Payload: sourcemetrics.PrometheusMetricMap{
			"custom_total_requests": {
				Type: dto.MetricType_COUNTER.Enum(),
				Metric: []*dto.Metric{
					{Counter: &dto.Counter{Value: ptr.To(12.0)}},
				},
			},
		},
	})

	require.NoError(t, err)
	got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey(attributeKey))
	require.True(t, ok, "custom counter should be stored as an endpoint attribute")
	assert.InDelta(t, 12.0, float64(got), 0.001)
}

// TestMetricsExtractionServerError verifies that an HTTP error from the server propagates as a Poll error.
func TestMetricsExtractionServerError(t *testing.T) {
	srv := createMockServer([]MetricMock{})
	srv.Close() // close immediately — all requests will fail

	p, err := buildPipeline(t, srv.URL, nil)
	require.NoError(t, err)

	ctx := context.Background()
	ep := newEndpointAt(mustHost(t, srv.URL), nil)

	require.Error(t, p.Poll(ctx, ep), "expected error when server is unreachable")
}

// TestMetricsExtractionJoinedErrors verifies that when multiple metric families are absent,
// errors are joined and all family names are present in the message.
func TestMetricsExtractionJoinedErrors(t *testing.T) {
	srv := createMockServer([]MetricMock{
		{Name: WaitingMetric, Value: 9},
	})
	defer srv.Close()

	p, err := buildPipeline(t, srv.URL, nil)
	require.NoError(t, err)

	ctx := context.Background()
	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})

	// Drive Poll + Extract directly so the joined extractor errors surface.
	data, err := p.source.Poll(ctx, ep)
	require.NoError(t, err)
	pollErr := p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep})
	require.Error(t, pollErr)

	errMsg := pollErr.Error()
	assert.True(t, strings.Contains(errMsg, "num_requests_running") ||
		strings.Contains(errMsg, "kv_cache_usage_perc"),
		"error message should name at least one missing family: %s", errMsg)

	assert.Equal(t, 9, ep.GetMetrics().WaitingQueueSize)
}

// TestMetricsExtractionMultipleExtractors verifies that multiple extractors can each
// extract different subsets of metrics from the same data source output.
func TestMetricsExtractionMultipleExtractors(t *testing.T) {
	srv := createMockServer([]MetricMock{
		{Name: WaitingMetric, Value: 11},
		{Name: RunningMetric, Value: 5},
		{Name: KVCacheMetric, Value: 0.75},
		{
			Name:  LoRAMetric,
			Value: float64(time.Now().Unix()),
			Labels: map[string]string{
				LoraInfoRunningAdaptersMetricName: "adapter-x",
				LoraInfoMaxAdaptersMetricName:     "8",
			},
		},
	})
	defer srv.Close()

	// Each extractor gets its own source so Dispatch fires only its own extractor;
	// they share the same backing URL but isolated dispatchers preserve the
	// per-extractor test intent (no cross-firing).
	sourceA := buildSource(t, srv.URL)
	sourceB := buildSource(t, srv.URL)

	// Extractor A: queue + running only
	extA := buildExtractor(t, &modelServerExtractorParams{
		EngineConfigs: []engineConfigParams{
			{
				Name:                "vllm",
				QueuedRequestsSpec:  "vllm:num_requests_waiting",
				RunningRequestsSpec: "vllm:num_requests_running",
				KVUsageSpec:         "",
				LoRASpec:            "",
				CacheInfoSpec:       "",
			},
		},
	})

	// Extractor B: LoRA only
	extB := buildExtractor(t, &modelServerExtractorParams{
		EngineConfigs: []engineConfigParams{
			{
				Name:                "vllm",
				QueuedRequestsSpec:  "",
				RunningRequestsSpec: "",
				KVUsageSpec:         "",
				LoRASpec:            "vllm:lora_requests_info",
				CacheInfoSpec:       "",
			},
		},
	})

	ctx := context.Background()
	vllmLabels := map[string]string{DefaultEngineTypeLabelKey: "vllm"}

	epA := newEndpointAt(mustHost(t, srv.URL), vllmLabels)
	epB := newEndpointAt(mustHost(t, srv.URL), vllmLabels)

	require.NoError(t, sourceA.AppendExtractor(extA))
	require.NoError(t, sourceB.AppendExtractor(extB))
	pipeA := &pipeline{source: sourceA}
	pipeB := &pipeline{source: sourceB}

	require.NoError(t, pipeA.Poll(ctx, epA))
	require.NoError(t, pipeB.Poll(ctx, epB))

	mA := epA.GetMetrics()
	assert.Equal(t, 11, mA.WaitingQueueSize, "extractor A: WaitingQueueSize")
	assert.Equal(t, 5, mA.RunningRequestsSize, "extractor A: RunningRequestsSize")
	assert.Zero(t, mA.MaxActiveModels, "extractor A: LoRA should not be extracted")
	assert.Empty(t, mA.ActiveModels, "extractor A: ActiveModels should be empty")

	mB := epB.GetMetrics()
	assert.Zero(t, mB.WaitingQueueSize, "extractor B: queue should not be extracted")
	assert.Equal(t, 8, mB.MaxActiveModels, "extractor B: MaxActiveModels")
	assert.Contains(t, mB.ActiveModels, "adapter-x", "extractor B: ActiveModels")
}

// TestMetricsExtractionSGLangDefaultConfig verifies that the built-in SGLang
// engine config reads cache capacity from the dedicated sglang:page_size and
// sglang:num_pages gauges, and that a payload carrying no cache-config info
// gauge extracts without error.
func TestMetricsExtractionSGLangDefaultConfig(t *testing.T) {
	srv := createMockServer([]MetricMock{
		{Name: "sglang:num_queue_reqs", Value: 6},
		{Name: "sglang:num_running_reqs", Value: 2},
		{Name: "sglang:token_usage", Value: 0.42},
		{Name: "sglang:page_size", Value: 64},
		{Name: "sglang:num_pages", Value: 11147},
	})
	defer srv.Close()

	p, err := buildPipeline(t, srv.URL, nil)
	require.NoError(t, err)

	ctx := context.Background()
	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "sglang",
	})

	// Drive Poll + Extract directly: the dispatcher swallows extractor errors
	// into LlmdDataLayerExtractErrorsTotal, and a spurious per-scrape error is
	// part of what this test guards against.
	data, err := p.source.Poll(ctx, ep)
	require.NoError(t, err)
	require.NoError(t, p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}))

	m := ep.GetMetrics()
	assert.Equal(t, 6, m.WaitingQueueSize, "WaitingQueueSize")
	assert.Equal(t, 2, m.RunningRequestsSize, "RunningRequestsSize")
	assert.InDelta(t, 0.42, m.KVCacheUsagePercent, 0.001, "KVCacheUsagePercent")
	assert.Equal(t, 64, m.CacheBlockSize, "CacheBlockSize")
	assert.Equal(t, 11147, m.CacheNumBlocks, "CacheNumBlocks")
}

// vllmSchedulingExposition holds the vLLM families the built-in vllm engine
// config requires on every scrape.
const vllmSchedulingExposition = `# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen3-8B"} 1.0
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen3-8B"} 2.0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen3-8B"} 0.25
# TYPE vllm:cache_config_info gauge
vllm:cache_config_info{block_size="16",num_gpu_blocks="1024"} 1.0
`

// vllmNixlFailureExposition is the failure counter part of a vLLM /metrics
// response, as prometheus_client renders vLLM's NixlPromMetrics
// (vllm/distributed/kv_transfer/kv_connector/v1/nixl/stats.py).
const vllmNixlFailureExposition = `# HELP vllm:nixl_num_failed_transfers_total Number of failed NIXL KV Cache transfers.
# TYPE vllm:nixl_num_failed_transfers_total counter
vllm:nixl_num_failed_transfers_total{engine="0",model_name="Qwen/Qwen3-8B"} 44.0
# HELP vllm:nixl_num_failed_transfers_created Number of failed NIXL KV Cache transfers.
# TYPE vllm:nixl_num_failed_transfers_created gauge
vllm:nixl_num_failed_transfers_created{engine="0",model_name="Qwen/Qwen3-8B"} 1.790782437044518e+09
# HELP vllm:nixl_num_failed_notifications_total Number of failed NIXL KV Cache notifications.
# TYPE vllm:nixl_num_failed_notifications_total counter
vllm:nixl_num_failed_notifications_total{engine="0",model_name="Qwen/Qwen3-8B"} 22.0
# HELP vllm:nixl_num_failed_notifications_created Number of failed NIXL KV Cache notifications.
# TYPE vllm:nixl_num_failed_notifications_created gauge
vllm:nixl_num_failed_notifications_created{engine="0",model_name="Qwen/Qwen3-8B"} 1.790782437044527e+09
# HELP vllm:nixl_num_kv_expired_reqs_total Number of requests that had their KV expire. NOTE: This metric is tracked on the P instance.
# TYPE vllm:nixl_num_kv_expired_reqs_total counter
vllm:nixl_num_kv_expired_reqs_total{engine="0",model_name="Qwen/Qwen3-8B"} 0.0
# HELP vllm:nixl_num_kv_expired_reqs_created Number of requests that had their KV expire. NOTE: This metric is tracked on the P instance.
# TYPE vllm:nixl_num_kv_expired_reqs_created gauge
vllm:nixl_num_kv_expired_reqs_created{engine="0",model_name="Qwen/Qwen3-8B"} 1.790782437044533e+09
# HELP vllm:nixl_num_declined_expired_reads_total Number of NIXL KV cache reads declined after lease expiration.
# TYPE vllm:nixl_num_declined_expired_reads_total counter
vllm:nixl_num_declined_expired_reads_total{engine="0",model_name="Qwen/Qwen3-8B"} 3.0
`

// vllmNixlFailureSecondEngineExposition holds the counters of the engine in
// vllmNixlFailureExposition and of a second engine, as a data-parallel vLLM pod
// reports them.
const vllmNixlFailureSecondEngineExposition = `# TYPE vllm:nixl_num_failed_transfers_total counter
vllm:nixl_num_failed_transfers_total{engine="0",model_name="Qwen/Qwen3-8B"} 44.0
vllm:nixl_num_failed_transfers_total{engine="1",model_name="Qwen/Qwen3-8B"} 6.0
# TYPE vllm:nixl_num_failed_notifications_total counter
vllm:nixl_num_failed_notifications_total{engine="0",model_name="Qwen/Qwen3-8B"} 22.0
vllm:nixl_num_failed_notifications_total{engine="1",model_name="Qwen/Qwen3-8B"} 3.0
# TYPE vllm:nixl_num_kv_expired_reqs_total counter
vllm:nixl_num_kv_expired_reqs_total{engine="0",model_name="Qwen/Qwen3-8B"} 0.0
vllm:nixl_num_kv_expired_reqs_total{engine="1",model_name="Qwen/Qwen3-8B"} 5.0
# TYPE vllm:nixl_num_declined_expired_reads_total counter
vllm:nixl_num_declined_expired_reads_total{engine="0",model_name="Qwen/Qwen3-8B"} 3.0
vllm:nixl_num_declined_expired_reads_total{engine="1",model_name="Qwen/Qwen3-8B"} 4.0
`

const vllmNixlExpiredOnlyExposition = `# TYPE vllm:nixl_num_kv_expired_reqs_total counter
vllm:nixl_num_kv_expired_reqs_total{engine="0",model_name="Qwen/Qwen3-8B"} 2.0
`

// TestMetricsExtractionNixlFailureCounters verifies that the built-in vllm
// engine config stores the NIXL failure counters as endpoint attributes, and
// that a vLLM endpoint not reporting them extracts without error.
func TestMetricsExtractionNixlFailureCounters(t *testing.T) {
	tests := []struct {
		name       string
		exposition string
		want       map[string]float64
	}{
		{
			name:       "endpoint reporting the counters",
			exposition: vllmSchedulingExposition + vllmNixlFailureExposition,
			want: map[string]float64{
				attrmetrics.NixlFailedTransfersKey:     44,
				attrmetrics.NixlFailedNotificationsKey: 22,
				attrmetrics.NixlKVExpiredRequestsKey:   0,
				attrmetrics.NixlDeclinedReadsKey:       3,
			},
		},
		{
			name:       "endpoint_with_several_engines_reports_their_sum",
			exposition: vllmSchedulingExposition + vllmNixlFailureSecondEngineExposition,
			want: map[string]float64{
				attrmetrics.NixlFailedTransfersKey:     50,
				attrmetrics.NixlFailedNotificationsKey: 25,
				attrmetrics.NixlKVExpiredRequestsKey:   5,
				attrmetrics.NixlDeclinedReadsKey:       7,
			},
		},
		{
			name:       "declined_absent_when_expired_present",
			exposition: vllmSchedulingExposition + vllmNixlExpiredOnlyExposition,
			want: map[string]float64{
				attrmetrics.NixlKVExpiredRequestsKey: 2,
			},
		},
		{
			name:       "endpoint not reporting the counters",
			exposition: vllmSchedulingExposition,
		},
	}

	keys := []string{
		attrmetrics.NixlFailedTransfersKey,
		attrmetrics.NixlFailedNotificationsKey,
		attrmetrics.NixlKVExpiredRequestsKey,
		attrmetrics.NixlDeclinedReadsKey,
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := serveMetricsText(t, tt.exposition)

			p, err := buildPipeline(t, srv.URL, nil)
			require.NoError(t, err)

			ctx := context.Background()
			ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
				DefaultEngineTypeLabelKey: "vllm",
			})

			// Drive Poll + Extract directly: the dispatcher swallows extractor
			// errors into LlmdDataLayerExtractErrorsTotal.
			data, err := p.source.Poll(ctx, ep)
			require.NoError(t, err)
			require.NoError(t, p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}))

			assert.Equal(t, 1, ep.GetMetrics().WaitingQueueSize, "WaitingQueueSize")

			for _, key := range keys {
				got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey(key))
				want, wantOK := tt.want[key]
				require.Equal(t, wantOK, ok, "attribute %q presence", key)
				assert.InDelta(t, want, float64(got), 0.001, "attribute %q", key)
			}
		})
	}
}

// vllmTieringExposition is the tiering counter part of a vLLM /metrics
// response with a filesystem secondary tier. The tier="0:primary" series come
// first in the families that carry them, so a selector that fails to exclude
// them returns them.
const vllmTieringExposition = `# TYPE vllm:kv_offload_tiering_chunk_hits_total counter
vllm:kv_offload_tiering_chunk_hits_total{engine="0",model_name="Qwen/Qwen3-8B",tier="0:primary"} 900.0
vllm:kv_offload_tiering_chunk_hits_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 120.0
# TYPE vllm:kv_offload_tiering_chunk_queries_total counter
vllm:kv_offload_tiering_chunk_queries_total{engine="0",model_name="Qwen/Qwen3-8B",tier="0:primary"} 1000.0
vllm:kv_offload_tiering_chunk_queries_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 200.0
# TYPE vllm:kv_offload_tiering_read_bytes_total counter
vllm:kv_offload_tiering_read_bytes_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 4096.0
# TYPE vllm:kv_offload_tiering_read_time_total counter
vllm:kv_offload_tiering_read_time_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 2.5
# TYPE vllm:kv_offload_tiering_promotion_job_failures_total counter
vllm:kv_offload_tiering_promotion_job_failures_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 3.0
# TYPE vllm:kv_offload_tiering_promotion_allocation_failures_total counter
vllm:kv_offload_tiering_promotion_allocation_failures_total{engine="0",model_name="Qwen/Qwen3-8B"} 7.0
`

// vllmTieringPrimaryOnlyExposition is a scrape with the primary tier's lookup series and no series for any secondary tier
const vllmTieringPrimaryOnlyExposition = `# TYPE vllm:kv_offload_tiering_chunk_hits_total counter
vllm:kv_offload_tiering_chunk_hits_total{engine="0",model_name="Qwen/Qwen3-8B",tier="0:primary"} 900.0
# TYPE vllm:kv_offload_tiering_chunk_queries_total counter
vllm:kv_offload_tiering_chunk_queries_total{engine="0",model_name="Qwen/Qwen3-8B",tier="0:primary"} 1000.0
`

// vllmTieringDataParallelExposition is a scrape from a Pod that runs two
// engine ranks. Each rank reports the primary tier and one filesystem tier.
const vllmTieringDataParallelExposition = `# TYPE vllm:kv_offload_tiering_chunk_hits_total counter
vllm:kv_offload_tiering_chunk_hits_total{engine="0",model_name="Qwen/Qwen3-8B",tier="0:primary"} 900.0
vllm:kv_offload_tiering_chunk_hits_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 120.0
vllm:kv_offload_tiering_chunk_hits_total{engine="1",model_name="Qwen/Qwen3-8B",tier="0:primary"} 800.0
vllm:kv_offload_tiering_chunk_hits_total{engine="1",model_name="Qwen/Qwen3-8B",tier="1:fs"} 30.0
# TYPE vllm:kv_offload_tiering_chunk_queries_total counter
vllm:kv_offload_tiering_chunk_queries_total{engine="0",model_name="Qwen/Qwen3-8B",tier="0:primary"} 1000.0
vllm:kv_offload_tiering_chunk_queries_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 200.0
vllm:kv_offload_tiering_chunk_queries_total{engine="1",model_name="Qwen/Qwen3-8B",tier="0:primary"} 900.0
vllm:kv_offload_tiering_chunk_queries_total{engine="1",model_name="Qwen/Qwen3-8B",tier="1:fs"} 50.0
# TYPE vllm:kv_offload_tiering_read_bytes_total counter
vllm:kv_offload_tiering_read_bytes_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 4096.0
vllm:kv_offload_tiering_read_bytes_total{engine="1",model_name="Qwen/Qwen3-8B",tier="1:fs"} 1024.0
# TYPE vllm:kv_offload_tiering_read_time_total counter
vllm:kv_offload_tiering_read_time_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 2.5
vllm:kv_offload_tiering_read_time_total{engine="1",model_name="Qwen/Qwen3-8B",tier="1:fs"} 0.5
# TYPE vllm:kv_offload_tiering_promotion_job_failures_total counter
vllm:kv_offload_tiering_promotion_job_failures_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 3.0
vllm:kv_offload_tiering_promotion_job_failures_total{engine="1",model_name="Qwen/Qwen3-8B",tier="1:fs"} 1.0
# TYPE vllm:kv_offload_tiering_promotion_allocation_failures_total counter
vllm:kv_offload_tiering_promotion_allocation_failures_total{engine="0",model_name="Qwen/Qwen3-8B"} 7.0
vllm:kv_offload_tiering_promotion_allocation_failures_total{engine="1",model_name="Qwen/Qwen3-8B"} 2.0
`

// vllmTieringTwoTiersExposition is a scrape with a filesystem tier ("1:fs")
// and a peer-to-peer tier ("2:p2p"). The allocation failure counter has no tier.
const vllmTieringTwoTiersExposition = `# TYPE vllm:kv_offload_tiering_chunk_hits_total counter
vllm:kv_offload_tiering_chunk_hits_total{engine="0",model_name="Qwen/Qwen3-8B",tier="0:primary"} 900.0
vllm:kv_offload_tiering_chunk_hits_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 120.0
vllm:kv_offload_tiering_chunk_hits_total{engine="0",model_name="Qwen/Qwen3-8B",tier="2:p2p"} 80.0
# TYPE vllm:kv_offload_tiering_chunk_queries_total counter
vllm:kv_offload_tiering_chunk_queries_total{engine="0",model_name="Qwen/Qwen3-8B",tier="0:primary"} 1000.0
vllm:kv_offload_tiering_chunk_queries_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 200.0
vllm:kv_offload_tiering_chunk_queries_total{engine="0",model_name="Qwen/Qwen3-8B",tier="2:p2p"} 100.0
# TYPE vllm:kv_offload_tiering_read_bytes_total counter
vllm:kv_offload_tiering_read_bytes_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 4096.0
vllm:kv_offload_tiering_read_bytes_total{engine="0",model_name="Qwen/Qwen3-8B",tier="2:p2p"} 2048.0
# TYPE vllm:kv_offload_tiering_read_time_total counter
vllm:kv_offload_tiering_read_time_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 2.5
vllm:kv_offload_tiering_read_time_total{engine="0",model_name="Qwen/Qwen3-8B",tier="2:p2p"} 1.5
# TYPE vllm:kv_offload_tiering_promotion_job_failures_total counter
vllm:kv_offload_tiering_promotion_job_failures_total{engine="0",model_name="Qwen/Qwen3-8B",tier="1:fs"} 3.0
vllm:kv_offload_tiering_promotion_job_failures_total{engine="0",model_name="Qwen/Qwen3-8B",tier="2:p2p"} 2.0
# TYPE vllm:kv_offload_tiering_promotion_allocation_failures_total counter
vllm:kv_offload_tiering_promotion_allocation_failures_total{engine="0",model_name="Qwen/Qwen3-8B"} 7.0
`

// TestMetricsExtractionTieredOffloading verifies that the built-in vllm engine
// config stores the tiering counters of the secondary tiers as endpoint
// attributes, whatever label value vLLM gives a tier. It checks that the
// counters of all ranks and all secondary tiers are summed, that the primary
// tier's series are left out, that a non-finite value leaves only its own
// attribute unset, and that extraction succeeds when an endpoint reports
// nothing for a secondary tier.
func TestMetricsExtractionTieredOffloading(t *testing.T) {
	tests := []struct {
		name       string
		exposition string
		want       map[string]float64
	}{
		{
			name:       "filesystem secondary tier",
			exposition: vllmSchedulingExposition + vllmTieringExposition,
			want: map[string]float64{
				"tiering_chunk_hits":          120,
				"tiering_chunk_queries":       200,
				"tiering_read_bytes":          4096,
				"tiering_read_time":           2.5,
				"tiering_promotion_failures":  3,
				"tiering_allocation_failures": 7,
			},
		},
		{
			name:       "secondary tier under another label value",
			exposition: vllmSchedulingExposition + strings.ReplaceAll(vllmTieringExposition, "1:fs", "2:remote"),
			want: map[string]float64{
				"tiering_chunk_hits":          120,
				"tiering_chunk_queries":       200,
				"tiering_read_bytes":          4096,
				"tiering_read_time":           2.5,
				"tiering_promotion_failures":  3,
				"tiering_allocation_failures": 7,
			},
		},
		{
			name:       "engine ranks are summed",
			exposition: vllmSchedulingExposition + vllmTieringDataParallelExposition,
			want: map[string]float64{
				"tiering_chunk_hits":          150,
				"tiering_chunk_queries":       250,
				"tiering_read_bytes":          5120,
				"tiering_read_time":           3,
				"tiering_promotion_failures":  4,
				"tiering_allocation_failures": 9,
			},
		},
		{
			name:       "secondary tiers are summed",
			exposition: vllmSchedulingExposition + vllmTieringTwoTiersExposition,
			want: map[string]float64{
				"tiering_chunk_hits":          200,
				"tiering_chunk_queries":       300,
				"tiering_read_bytes":          6144,
				"tiering_read_time":           4,
				"tiering_promotion_failures":  5,
				"tiering_allocation_failures": 7,
			},
		},
		{
			name:       "non-finite value leaves only its attribute unset",
			exposition: vllmSchedulingExposition + strings.ReplaceAll(vllmTieringExposition, `tier="1:fs"} 120.0`, `tier="1:fs"} NaN`),
			want: map[string]float64{
				"tiering_chunk_queries":       200,
				"tiering_read_bytes":          4096,
				"tiering_read_time":           2.5,
				"tiering_promotion_failures":  3,
				"tiering_allocation_failures": 7,
			},
		},
		{
			name:       "only the primary tier reported",
			exposition: vllmSchedulingExposition + vllmTieringPrimaryOnlyExposition,
		},
		{
			name:       "endpoint without tiered offloading",
			exposition: vllmSchedulingExposition,
		},
	}

	keys := []string{
		"tiering_chunk_hits",
		"tiering_chunk_queries",
		"tiering_read_bytes",
		"tiering_read_time",
		"tiering_promotion_failures",
		"tiering_allocation_failures",
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := serveMetricsText(t, tt.exposition)

			p, err := buildPipeline(t, srv.URL, nil)
			require.NoError(t, err)

			ctx := context.Background()
			ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
				DefaultEngineTypeLabelKey: "vllm",
			})

			data, err := p.source.Poll(ctx, ep)
			require.NoError(t, err)
			require.NoError(t, p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}))

			for _, key := range keys {
				got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey(key))
				want, wantOK := tt.want[key]
				require.Equal(t, wantOK, ok, "attribute %q presence", key)
				assert.InDelta(t, want, float64(got), 0.001, "attribute %q", key)
			}
		})
	}
}

const vllmWebSocketExposition = `# TYPE vllm:websocket_connections_active gauge
vllm:websocket_connections_active 3.0
`

// TestMetricsExtractionActiveWebSockets verifies that the built-in vllm
// engine config stores the open WebSocket count as an endpoint attribute, and
// that a vLLM endpoint not reporting it extracts without error.
func TestMetricsExtractionActiveWebSockets(t *testing.T) {
	tests := []struct {
		name       string
		exposition string
		wantOK     bool
		want       float64
	}{
		{
			name:       "endpoint reporting the gauge",
			exposition: vllmSchedulingExposition + vllmWebSocketExposition,
			wantOK:     true,
			want:       3,
		},
		{
			name:       "endpoint not reporting the gauge",
			exposition: vllmSchedulingExposition,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := serveMetricsText(t, tt.exposition)

			p, err := buildPipeline(t, srv.URL, nil)
			require.NoError(t, err)

			ctx := context.Background()
			ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
				DefaultEngineTypeLabelKey: "vllm",
			})

			data, err := p.source.Poll(ctx, ep)
			require.NoError(t, err)
			require.NoError(t, p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}))

			got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ActiveWebSocketsDataKey)
			require.Equal(t, tt.wantOK, ok, "attribute presence")
			assert.InDelta(t, tt.want, float64(got), 0.001, "ActiveWebSockets")
		})
	}
}

// TestMetricsExtractionCustomMetricNegativeLabelMatcher verifies that a
// customMetrics selector can exclude one label value and select the same label
// value exactly.
func TestMetricsExtractionCustomMetricNegativeLabelMatcher(t *testing.T) {
	const primaryHits = `vllm:kv_offload_tiering_chunk_hits_total{tier="0:primary"}`
	const secondaryHits = `vllm:kv_offload_tiering_chunk_hits_total{tier!="0:primary"}`
	params := &modelServerExtractorParams{
		EngineConfigs: []engineConfigParams{{
			Name: "vllm",
			CustomMetrics: []customMetricConfigParams{
				{AttributeKey: "secondary_hits", MetricSpec: secondaryHits, Aggregation: metricAggregationSum, Optional: true},
				{AttributeKey: "primary_hits", MetricSpec: primaryHits},
			},
		}},
	}
	srv := serveMetricsText(t, vllmSchedulingExposition+vllmTieringExposition)

	p, err := buildPipeline(t, srv.URL, params)
	require.NoError(t, err)

	ctx := context.Background()
	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})
	data, err := p.source.Poll(ctx, ep)
	require.NoError(t, err)
	require.NoError(t, p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}))

	got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey("secondary_hits"))
	require.True(t, ok, "negative matcher should read the secondary tier")
	assert.InDelta(t, 120.0, float64(got), 0.001)

	got, ok = attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey("primary_hits"))
	require.True(t, ok, "exact matcher should read the primary tier")
	assert.InDelta(t, 900.0, float64(got), 0.001)
}

// TestMetricsExtractionTieredOffloadingStopsBeingReported verifies what an
// endpoint keeps when a tiering counter disappears from its scrape while the
// endpoint object stays registered: the attribute keeps its last value, and a
// later scrape reporting the counter overwrites it.
func TestMetricsExtractionTieredOffloadingStopsBeingReported(t *testing.T) {
	var exposition atomic.Pointer[string]
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		_, _ = w.Write([]byte(*exposition.Load()))
	}))
	t.Cleanup(srv.Close)

	p, err := buildPipeline(t, srv.URL, nil)
	require.NoError(t, err)

	ctx := context.Background()
	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})

	scrape := func(text string) float64 {
		t.Helper()
		exposition.Store(&text)
		data, err := p.source.Poll(ctx, ep)
		require.NoError(t, err)
		require.NoError(t, p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}))
		got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey("tiering_chunk_hits"))
		require.True(t, ok, "tiering_chunk_hits attribute should be present")
		return float64(got)
	}

	assert.InDelta(t, 120.0, scrape(vllmSchedulingExposition+vllmTieringExposition), 0.001, "reported value")
	assert.InDelta(t, 120.0, scrape(vllmSchedulingExposition), 0.001, "value after the counter stops being reported")
	restarted := strings.ReplaceAll(vllmTieringExposition, `tier="1:fs"} 120.0`, `tier="1:fs"} 5.0`)
	assert.InDelta(t, 5.0, scrape(vllmSchedulingExposition+restarted), 0.001, "value once the counter is reported again")
}

// TestMetricsExtractionNixlCounterStopsBeingReported verifies what an
// endpoint keeps when the NIXL counters disappear from its scrape while the
// endpoint object stays registered: the attribute keeps its last value, and a
// later scrape reporting the counter overwrites it.
func TestMetricsExtractionNixlCounterStopsBeingReported(t *testing.T) {
	var exposition atomic.Pointer[string]
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		_, _ = w.Write([]byte(*exposition.Load()))
	}))
	t.Cleanup(srv.Close)

	p, err := buildPipeline(t, srv.URL, nil)
	require.NoError(t, err)

	ctx := context.Background()
	ep := newEndpointAt(mustHost(t, srv.URL), map[string]string{
		DefaultEngineTypeLabelKey: "vllm",
	})

	scrape := func(text string) float64 {
		t.Helper()
		exposition.Store(&text)
		data, err := p.source.Poll(ctx, ep)
		require.NoError(t, err)
		require.NoError(t, p.ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}))
		got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.NixlFailedTransfersDataKey)
		require.True(t, ok, "NixlFailedTransfers attribute should be present")
		return float64(got)
	}

	assert.InDelta(t, 44.0, scrape(vllmSchedulingExposition+vllmNixlFailureExposition), 0.001, "reported value")
	assert.InDelta(t, 44.0, scrape(vllmSchedulingExposition), 0.001, "value after the counter stops being reported")
	restarted := strings.ReplaceAll(vllmNixlFailureExposition, " 44.0", " 0.0")
	assert.InDelta(t, 0.0, scrape(vllmSchedulingExposition+restarted), 0.001, "value once the counter is reported again")
}

// TestMetricsExtractionOptionalCustomMetric verifies that a custom metric
// marked optional is skipped when the endpoint does not report it, while a
// custom metric without the flag still fails the extraction.
func TestMetricsExtractionOptionalCustomMetric(t *testing.T) {
	const (
		presentKey = "custom.present"
		absentKey  = "custom.absent"
	)

	tests := []struct {
		name     string
		optional bool
		wantErr  bool
	}{
		{name: "optional and absent", optional: true},
		{name: "required and absent", wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params, err := json.Marshal(map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name": "vllm",
						"customMetrics": []map[string]any{
							{"attributeKey": absentKey, "metricSpec": "custom_absent", "optional": tt.optional},
							{"attributeKey": presentKey, "metricSpec": "custom_present"},
						},
					},
				},
			})
			require.NoError(t, err)

			plugin, err := CoreMetricsExtractorFactory("test", fwkplugin.StrictDecoder(params), nil)
			require.NoError(t, err)
			ext, ok := plugin.(*Extractor)
			require.True(t, ok)

			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
				Labels: map[string]string{DefaultEngineTypeLabelKey: "vllm"},
			}, nil)
			err = ext.Extract(context.Background(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Endpoint: ep,
				Payload: sourcemetrics.PrometheusMetricMap{
					"custom_present": {
						Type: dto.MetricType_GAUGE.Enum(),
						Metric: []*dto.Metric{
							{Gauge: &dto.Gauge{Value: ptr.To(7.0)}},
						},
					},
				},
			})

			if tt.wantErr {
				require.ErrorContains(t, err, "custom_absent")
			} else {
				require.NoError(t, err)
			}

			got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey(presentKey))
			require.True(t, ok, "reported custom metric should be stored")
			assert.InDelta(t, 7.0, float64(got), 0.001)

			_, ok = attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey(absentKey))
			assert.False(t, ok, "unreported custom metric should not be stored")
		})
	}
}

func TestMetricsExtractionCustomMetricLatestSeries(t *testing.T) {
	params, err := json.Marshal(map[string]any{
		"engineConfigs": []map[string]any{
			{
				"name": "vllm",
				"customMetrics": []map[string]any{
					{"attributeKey": "custom.latest", "metricSpec": "custom_multi"},
				},
			},
		},
	})
	require.NoError(t, err)

	plugin, err := CoreMetricsExtractorFactory("test", fwkplugin.StrictDecoder(params), nil)
	require.NoError(t, err)
	ext, ok := plugin.(*Extractor)
	require.True(t, ok)

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "vllm"},
	}, nil)
	err = ext.Extract(context.Background(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Endpoint: ep,
		Payload: sourcemetrics.PrometheusMetricMap{
			"custom_multi": {
				Type: dto.MetricType_GAUGE.Enum(),
				Metric: []*dto.Metric{
					{
						Label:       []*dto.LabelPair{{Name: ptr.To("engine"), Value: ptr.To("0")}},
						Gauge:       &dto.Gauge{Value: ptr.To(7.0)},
						TimestampMs: ptr.To(int64(100)),
					},
					{
						Label:       []*dto.LabelPair{{Name: ptr.To("engine"), Value: ptr.To("1")}},
						Gauge:       &dto.Gauge{Value: ptr.To(11.0)},
						TimestampMs: ptr.To(int64(200)),
					},
				},
			},
		},
	})
	require.NoError(t, err)

	got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey("custom.latest"))
	require.True(t, ok, "customMetrics entry without aggregation should read a series")
	assert.InDelta(t, 11.0, float64(got), 0.001, "customMetrics entry without aggregation should read the latest series")
}
