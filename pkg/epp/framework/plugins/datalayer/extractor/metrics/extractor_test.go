/*
Copyright 2025 The Kubernetes Authors.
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
	"context"
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
	"google.golang.org/protobuf/proto"
	"k8s.io/utils/ptr"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

const (
	// use hardcoded values - importing causes cycle
	defaultTotalQueuedRequestsMetric    = "vllm:num_requests_waiting"
	defaultTotalRunningRequestsMetric   = "vllm:num_requests_running"
	defaultKvCacheUsagePercentageMetric = "vllm:kv_cache_usage_perc"
	defaultLoraInfoMetric               = "vllm:lora_requests_info"
	defaultCacheInfoMetric              = "vllm:cache_config_info"
	customMetricsConfigKey              = "customMetrics"
)

func TestExtractorExtract(t *testing.T) {
	ctx := context.Background()

	if _, err := NewCoreMetricsExtractor(nil, ""); err == nil {
		t.Error("expected to fail to create extractor with nil registry")
	}

	registry := NewMappingRegistry()
	mapping, err := NewMapping(defaultTotalQueuedRequestsMetric, defaultTotalRunningRequestsMetric,
		defaultKvCacheUsagePercentageMetric, defaultLoraInfoMetric, defaultCacheInfoMetric)
	if err != nil {
		t.Fatalf("failed to create mapping: %v", err)
	}
	if err := registry.Register(DefaultEngineType, mapping); err != nil {
		t.Fatalf("failed to register mapping: %v", err)
	}

	extractor, err := NewCoreMetricsExtractor(registry, "")
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}

	if exType := extractor.TypedName().Type; exType == "" {
		t.Error("empty extractor type")
	}

	if exName := extractor.TypedName().Name; exName == "" {
		t.Error("empty extractor name")
	}

	ep := fwkdl.NewEndpoint(nil, nil)
	if ep == nil {
		t.Fatal("expected non-nil endpoint")
	}

	tests := []struct {
		name    string
		data    sourcemetrics.PrometheusMetricMap
		wantErr bool
		updated bool // whether metrics are expected to change
	}{
		{
			name:    "nil data",
			data:    nil,
			wantErr: true,
			updated: false,
		},
		{
			name:    "empty PrometheusMetricMap",
			data:    sourcemetrics.PrometheusMetricMap{},
			wantErr: true,  // errors when metrics are missing
			updated: false, // and also not updated...
		},
		{
			name: "single valid metric",
			data: sourcemetrics.PrometheusMetricMap{
				defaultTotalQueuedRequestsMetric: &dto.MetricFamily{
					Type: dto.MetricType_GAUGE.Enum(),
					Metric: []*dto.Metric{
						{
							Gauge: &dto.Gauge{Value: ptr.To(5.0)},
						},
					},
				},
			},
			wantErr: true, // missing metrics can return an error
			updated: true, // but should still update
		},
		{
			name: "multiple valid metrics",
			data: sourcemetrics.PrometheusMetricMap{
				defaultTotalQueuedRequestsMetric: &dto.MetricFamily{
					Type: dto.MetricType_GAUGE.Enum(),
					Metric: []*dto.Metric{
						{
							Gauge: &dto.Gauge{Value: ptr.To(5.0)},
						},
					},
				},
				defaultTotalRunningRequestsMetric: &dto.MetricFamily{
					Type: dto.MetricType_GAUGE.Enum(),
					Metric: []*dto.Metric{
						{
							Gauge: &dto.Gauge{Value: ptr.To(1.0)},
						},
					},
				},
				defaultKvCacheUsagePercentageMetric: &dto.MetricFamily{
					Type: dto.MetricType_GAUGE.Enum(),
					Metric: []*dto.Metric{
						{
							Gauge: &dto.Gauge{Value: ptr.To(0.5)},
						},
					},
				},
				defaultLoraInfoMetric: &dto.MetricFamily{
					Type: dto.MetricType_GAUGE.Enum(),
					Metric: []*dto.Metric{
						{
							Label: []*dto.LabelPair{
								{
									Name:  proto.String(LoraInfoRunningAdaptersMetricName),
									Value: proto.String("lora1"),
								},
								{
									Name:  proto.String(LoraInfoWaitingAdaptersMetricName),
									Value: proto.String("lora2"),
								},
								{
									Name:  proto.String(LoraInfoMaxAdaptersMetricName),
									Value: proto.String("1"),
								},
							},
						},
					},
				},
				defaultCacheInfoMetric: &dto.MetricFamily{
					Type: dto.MetricType_GAUGE.Enum(),
					Metric: []*dto.Metric{
						{
							Label: []*dto.LabelPair{
								{
									Name:  proto.String(CacheConfigBlockSizeInfoMetricName),
									Value: proto.String("16"),
								},
								{
									Name:  proto.String(CacheConfigNumGPUBlocksMetricName),
									Value: proto.String("1024"),
								},
							},
							Gauge: &dto.Gauge{Value: ptr.To(1.0)},
						},
					},
				},
			},
			wantErr: false,
			updated: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("Extract panicked: %v", r)
				}
			}()

			before := ep.GetMetrics().Clone()
			err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: tt.data, Endpoint: ep})
			after := ep.GetMetrics()

			if tt.wantErr && err == nil {
				t.Errorf("expected error but got nil")
			}
			if !tt.wantErr && err != nil {
				t.Errorf("unexpected error: %v", err)
			}

			if tt.updated {
				if diff := cmp.Diff(before, after); diff == "" {
					t.Errorf("expected metrics to be updated, but no change detected")
				}
			} else {
				if diff := cmp.Diff(before, after); diff != "" {
					t.Errorf("expected no metrics update, but got changes:\n%s", diff)
				}
			}
		})
	}
}

func TestExtractorMultiEngine(t *testing.T) {
	ctx := context.Background()

	registry := NewMappingRegistry()
	// Default mapping (vllm)
	mDef, _ := NewMapping("vllm:num_requests_waiting", "vllm:num_requests_running", "", "", "")
	_ = registry.Register(DefaultEngineType, mDef)
	// SGLang mapping
	mSgl, _ := NewMapping("sglang:num_queue_reqs", "sglang:num_running_reqs", "", "", "")
	_ = registry.Register("sglang", mSgl)

	extractor, _ := NewCoreMetricsExtractor(registry, "")

	// Sample metric data
	data := sourcemetrics.PrometheusMetricMap{
		"vllm:num_requests_waiting": &dto.MetricFamily{
			Type: dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{
				{
					Gauge: &dto.Gauge{Value: ptr.To(10.0)},
				},
			},
		},
		"sglang:num_queue_reqs": &dto.MetricFamily{
			Type: dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{
				{
					Gauge: &dto.Gauge{Value: ptr.To(20.0)},
				},
			},
		},
	}

	// Case 1: Engine = vllm (uses default)
	epVllm := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "vllm"},
	}, nil)
	_ = extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: epVllm})
	if epVllm.GetMetrics().WaitingQueueSize != 10 {
		t.Errorf("vllm: expected queue size 10, got %v", epVllm.GetMetrics().WaitingQueueSize)
	}

	// Case 2: Engine = sglang (uses specific)
	epSgl := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "sglang"},
	}, nil)
	_ = extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: epSgl})
	if epSgl.GetMetrics().WaitingQueueSize != 20 {
		t.Errorf("sglang: expected queue size 20, got %v", epSgl.GetMetrics().WaitingQueueSize)
	}
}

func TestBuiltinAtomEngine(t *testing.T) {
	ctx := context.Background()

	extractor, err := newCoreMetricsExtractorPlugin(ctx, "atom-test", &modelServerExtractorParams{
		DefaultEngine: "atom",
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	gauge := func(v float64) *dto.MetricFamily {
		return &dto.MetricFamily{
			Type: dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{
				{Gauge: &dto.Gauge{Value: ptr.To(v)}},
			},
		}
	}

	data := sourcemetrics.PrometheusMetricMap{
		"atom:requests_waiting":     gauge(7),
		"atom:requests_running":     gauge(3),
		"atom:kv_cache_usage_ratio": gauge(0.25),
	}

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "atom"},
	}, nil)

	if err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload:  data,
		Endpoint: ep,
	}); err != nil {
		t.Fatalf("extract: %v", err)
	}

	metrics := ep.GetMetrics()
	if metrics.WaitingQueueSize != 7 {
		t.Errorf("WaitingQueueSize = %v, want 7", metrics.WaitingQueueSize)
	}
	if metrics.RunningRequestsSize != 3 {
		t.Errorf("RunningRequestsSize = %v, want 3", metrics.RunningRequestsSize)
	}
	if metrics.KVCacheUsagePercent != 0.25 {
		t.Errorf("KVCacheUsagePercent = %v, want 0.25", metrics.KVCacheUsagePercent)
	}
}

func TestBuiltinVLLMOmniEngine(t *testing.T) {
	ctx := context.Background()

	extractor, err := newCoreMetricsExtractorPlugin(ctx, "vllm-omni-test", nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	gauge := func(v float64) *dto.MetricFamily {
		return &dto.MetricFamily{
			Type: dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{
				{Gauge: &dto.Gauge{Value: ptr.To(v)}},
			},
		}
	}
	stageGauge := func(stage string, v float64) *dto.Metric {
		return &dto.Metric{
			Label: []*dto.LabelPair{{Name: proto.String("stage"), Value: proto.String(stage)}},
			Gauge: &dto.Gauge{Value: ptr.To(v)},
		}
	}

	// No vllm:* families: this is the diffusion shape, where per-stage LLM
	// families are absent and only the pipeline gauges exist.
	data := sourcemetrics.PrometheusMetricMap{
		"vllm_omni:num_requests_waiting": gauge(5),
		"vllm_omni:num_requests_running": gauge(2),
		"vllm_omni:stage_waiting_requests": &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{stageGauge("0", 2), stageGauge("1", 3)},
		},
	}

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "vllm-omni"},
	}, nil)

	if err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload:  data,
		Endpoint: ep,
	}); err != nil {
		t.Fatalf("extract: %v", err)
	}

	metrics := ep.GetMetrics()
	if metrics.WaitingQueueSize != 5 {
		t.Errorf("WaitingQueueSize = %v, want 5", metrics.WaitingQueueSize)
	}
	if metrics.RunningRequestsSize != 2 {
		t.Errorf("RunningRequestsSize = %v, want 2", metrics.RunningRequestsSize)
	}
	if metrics.KVCacheUsagePercent != 0 {
		t.Errorf("KVCacheUsagePercent = %v, want 0", metrics.KVCacheUsagePercent)
	}
	waiting, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.VLLMOmniStageWaitingRequestsDataKey)
	if !ok {
		t.Error("expected the summed stage waiting attribute to be set")
	} else if float64(waiting) != 5.0 {
		t.Errorf("summed stage waiting = %v, want 5", waiting)
	}
}

func TestExtractorReadsEveryEngineOfDataParallelPod(t *testing.T) {
	ctx := context.Background()

	registry := NewMappingRegistry()
	mapping, err := NewMapping(defaultTotalQueuedRequestsMetric, defaultTotalRunningRequestsMetric,
		defaultKvCacheUsagePercentageMetric, "", "")
	if err != nil {
		t.Fatalf("failed to create mapping: %v", err)
	}
	if err := registry.Register(DefaultEngineType, mapping); err != nil {
		t.Fatalf("failed to register mapping: %v", err)
	}
	extractor, err := NewCoreMetricsExtractor(registry, "")
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}

	perEngine := func(values ...float64) *dto.MetricFamily {
		series := make([]*dto.Metric, 0, len(values))
		for i, v := range values {
			series = append(series, &dto.Metric{
				Label: []*dto.LabelPair{{Name: proto.String("engine"), Value: proto.String(strconv.Itoa(i))}},
				Gauge: &dto.Gauge{Value: ptr.To(v)},
			})
		}
		return &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum(), Metric: series}
	}

	fourEngines := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    perEngine(6, 10, 11, 7),
		defaultTotalRunningRequestsMetric:   perEngine(40, 38, 41, 37),
		defaultKvCacheUsagePercentageMetric: perEngine(0.52, 0.91, 0.78, 0.60),
	}

	tests := []struct {
		name string
		// previous, when set, is extracted first so the test can check which fields a failed scrape keeps.
		previous    sourcemetrics.PrometheusMetricMap
		data        sourcemetrics.PrometheusMetricMap
		wantErr     bool
		wantWaiting int
		wantRunning int
		wantKV      float64
	}{
		{
			name:        "four engines",
			data:        fourEngines,
			wantWaiting: 34,
			wantRunning: 156,
			wantKV:      0.91,
		},
		{
			name: "single engine",
			data: sourcemetrics.PrometheusMetricMap{
				defaultTotalQueuedRequestsMetric:    perEngine(6),
				defaultTotalRunningRequestsMetric:   perEngine(40),
				defaultKvCacheUsagePercentageMetric: perEngine(0.52),
			},
			wantWaiting: 6,
			wantRunning: 40,
			wantKV:      0.52,
		},
		{
			name:     "non-finite engine keeps the previous value",
			previous: fourEngines,
			data: sourcemetrics.PrometheusMetricMap{
				defaultTotalQueuedRequestsMetric:    perEngine(1, math.NaN(), 2, 3),
				defaultTotalRunningRequestsMetric:   perEngine(10, 20, 30, 40),
				defaultKvCacheUsagePercentageMetric: perEngine(0.1, 0.2, 0.3, 0.4),
			},
			wantErr:     true,
			wantWaiting: 34,
			wantRunning: 100,
			wantKV:      0.4,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, nil)
			if tt.previous != nil {
				if err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: tt.previous, Endpoint: ep}); err != nil {
					t.Fatalf("unexpected error on previous scrape: %v", err)
				}
			}
			err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: tt.data, Endpoint: ep})
			if gotErr := err != nil; gotErr != tt.wantErr {
				t.Fatalf("Extract error: want error %v, got %v", tt.wantErr, err)
			}
			got := ep.GetMetrics()
			if got.WaitingQueueSize != tt.wantWaiting {
				t.Errorf("WaitingQueueSize: want %d, got %d", tt.wantWaiting, got.WaitingQueueSize)
			}
			if got.RunningRequestsSize != tt.wantRunning {
				t.Errorf("RunningRequestsSize: want %d, got %d", tt.wantRunning, got.RunningRequestsSize)
			}
			if got.KVCacheUsagePercent != tt.wantKV {
				t.Errorf("KVCacheUsagePercent: want %v, got %v", tt.wantKV, got.KVCacheUsagePercent)
			}
			assertScalarMetric(t, ep, WaitingQueueSizeKey, float64(tt.wantWaiting))
			assertScalarMetric(t, ep, RunningRequestsSizeKey, float64(tt.wantRunning))
			assertScalarMetric(t, ep, KVCacheUsagePercentKey, tt.wantKV)
		})
	}
}

func TestExtractorReadsOwnEngineOfRankEndpoint(t *testing.T) {
	ctx := context.Background()
	extractor, err := newCoreMetricsExtractorPlugin(ctx, MetricsExtractorType, nil)
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}

	perEngine := func(values ...float64) *dto.MetricFamily {
		series := make([]*dto.Metric, 0, len(values))
		for i, v := range values {
			series = append(series, &dto.Metric{
				Label: []*dto.LabelPair{
					{Name: proto.String("engine"), Value: proto.String(strconv.Itoa(i))},
					{Name: proto.String("model_name"), Value: proto.String("m")},
				},
				Gauge: &dto.Gauge{Value: ptr.To(v)},
			})
		}
		return &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum(), Metric: series}
	}
	cacheInfo := func(numBlocks ...string) *dto.MetricFamily {
		series := make([]*dto.Metric, 0, len(numBlocks))
		for i, n := range numBlocks {
			series = append(series, &dto.Metric{
				Label: []*dto.LabelPair{
					{Name: proto.String("engine"), Value: proto.String(strconv.Itoa(i))},
					{Name: proto.String(CacheConfigBlockSizeInfoMetricName), Value: proto.String("16")},
					{Name: proto.String(CacheConfigNumGPUBlocksMetricName), Value: proto.String(n)},
				},
				Gauge: &dto.Gauge{Value: ptr.To(1.0)},
			})
		}
		return &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum(), Metric: series}
	}
	twoEngines := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    perEngine(6, 10),
		defaultTotalRunningRequestsMetric:   perEngine(40, 38),
		defaultKvCacheUsagePercentageMetric: perEngine(0.91, 0.52),
		defaultCacheInfoMetric:              cacheInfo("1000", "2000"),
	}

	tests := []struct {
		name        string
		meta        *fwkdl.EndpointMetadata
		wantWaiting int
		wantRunning int
		wantKV      float64
		wantBlocks  int
	}{
		{
			name:        "rank 0 endpoint reads engine 0",
			meta:        &fwkdl.EndpointMetadata{RankIndex: 0, RankByHeader: true},
			wantWaiting: 6,
			wantRunning: 40,
			wantKV:      0.91,
			wantBlocks:  1000,
		},
		{
			name:        "rank 1 endpoint reads engine 1",
			meta:        &fwkdl.EndpointMetadata{RankIndex: 1, RankByHeader: true},
			wantWaiting: 10,
			wantRunning: 38,
			wantKV:      0.52,
			wantBlocks:  2000,
		},
		{
			name:        "endpoint with one rank per port combines every engine",
			meta:        &fwkdl.EndpointMetadata{RankIndex: 1},
			wantWaiting: 16,
			wantRunning: 78,
			wantKV:      0.91,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ep := fwkdl.NewEndpoint(tt.meta, nil)
			if err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: twoEngines, Endpoint: ep}); err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			got := ep.GetMetrics()
			if got.WaitingQueueSize != tt.wantWaiting {
				t.Errorf("WaitingQueueSize: want %d, got %d", tt.wantWaiting, got.WaitingQueueSize)
			}
			if got.RunningRequestsSize != tt.wantRunning {
				t.Errorf("RunningRequestsSize: want %d, got %d", tt.wantRunning, got.RunningRequestsSize)
			}
			if got.KVCacheUsagePercent != tt.wantKV {
				t.Errorf("KVCacheUsagePercent: want %v, got %v", tt.wantKV, got.KVCacheUsagePercent)
			}
			if tt.wantBlocks != 0 && got.CacheNumBlocks != tt.wantBlocks {
				t.Errorf("CacheNumBlocks: want %d, got %d", tt.wantBlocks, got.CacheNumBlocks)
			}
		})
	}
	if got := len(twoEngines[defaultTotalQueuedRequestsMetric].GetMetric()); got != 2 {
		t.Errorf("Extract modified the scraped payload: %d series left, want 2", got)
	}
}

// In a data-parallel group spanning pods, a pod's engines carry global ranks.
func TestExtractorReadsGlobalEngineOfRankEndpoint(t *testing.T) {
	ctx := context.Background()
	extractor, err := newCoreMetricsExtractorPlugin(ctx, MetricsExtractorType, nil)
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}
	waiting := &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum()}
	for engine, v := range map[string]float64{"2": 6, "3": 10} {
		waiting.Metric = append(waiting.Metric, &dto.Metric{
			Label: []*dto.LabelPair{{Name: proto.String("engine"), Value: proto.String(engine)}},
			Gauge: &dto.Gauge{Value: ptr.To(v)},
		})
	}
	data := sourcemetrics.PrometheusMetricMap{defaultTotalQueuedRequestsMetric: waiting}

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{RankIndex: 3, RankByHeader: true}, nil)
	_ = extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep})
	if got := ep.GetMetrics().WaitingQueueSize; got != 10 {
		t.Errorf("WaitingQueueSize: want 10 (engine 3), got %d", got)
	}
}

// SGLang labels its per-rank series dp_rank.
func TestExtractorReadsOwnSGLangRank(t *testing.T) {
	ctx := context.Background()
	extractor, err := newCoreMetricsExtractorPlugin(ctx, MetricsExtractorType, nil)
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}
	queue := &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum()}
	for rank, v := range map[string]float64{"0": 6, "1": 10} {
		queue.Metric = append(queue.Metric, &dto.Metric{
			Label: []*dto.LabelPair{{Name: proto.String("dp_rank"), Value: proto.String(rank)}},
			Gauge: &dto.Gauge{Value: ptr.To(v)},
		})
	}
	data := sourcemetrics.PrometheusMetricMap{"sglang:num_queue_reqs": queue}

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels:       map[string]string{DefaultEngineTypeLabelKey: "sglang"},
		RankIndex:    1,
		RankByHeader: true,
	}, nil)
	_ = extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep})
	if got := ep.GetMetrics().WaitingQueueSize; got != 10 {
		t.Errorf("WaitingQueueSize: want 10 (dp_rank 1), got %d", got)
	}
}

// Multi-port pools that scrape one shared /metrics port (such as SGLang Rust server
// over gRPC with a metrics-data-source port override) set filterByRank to isolate
// each endpoint's dp_rank series even when RankByHeader is false.
func TestExtractorFilterByRankForMultiPortSharedMetrics(t *testing.T) {
	ctx := t.Context()

	plugin, err := CoreMetricsExtractorFactory(
		MetricsExtractorType,
		json.NewDecoder(strings.NewReader(`{"defaultEngine":"sglang","filterByRank":true}`)),
		nil,
	)
	if err != nil {
		t.Fatalf("CoreMetricsExtractorFactory(filterByRank=true): %v", err)
	}
	filteredExtractor, ok := plugin.(*Extractor)
	if !ok {
		t.Fatalf("factory returned %T, want *Extractor", plugin)
	}

	defaultExtractor, err := newCoreMetricsExtractorPlugin(ctx, MetricsExtractorType, &modelServerExtractorParams{
		DefaultEngine: "sglang",
	})
	if err != nil {
		t.Fatalf("newCoreMetricsExtractorPlugin(default): %v", err)
	}

	perRank := func(entries ...struct {
		rank  string
		value float64
	}) *dto.MetricFamily {
		series := make([]*dto.Metric, 0, len(entries))
		for _, e := range entries {
			series = append(series, &dto.Metric{
				Label: []*dto.LabelPair{
					{Name: proto.String("dp_rank"), Value: proto.String(e.rank)},
					{Name: proto.String("model_name"), Value: proto.String("m")},
				},
				Gauge: &dto.Gauge{Value: ptr.To(e.value)},
			})
		}
		return &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum(), Metric: series}
	}

	sharedScrape := sourcemetrics.PrometheusMetricMap{
		"sglang:num_queue_reqs": perRank(
			struct {
				rank  string
				value float64
			}{"0", 6},
			struct {
				rank  string
				value float64
			}{"1", 10},
		),
		"sglang:num_running_reqs": perRank(
			struct {
				rank  string
				value float64
			}{"0", 40},
			struct {
				rank  string
				value float64
			}{"1", 38},
		),
		"sglang:token_usage": perRank(
			struct {
				rank  string
				value float64
			}{"0", 0.91},
			struct {
				rank  string
				value float64
			}{"1", 0.52},
		),
		"sglang:page_size": &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(16.0)}}},
		},
		"sglang:num_pages": &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(2048.0)}}},
		},
	}

	tests := []struct {
		name        string
		extractor   *Extractor
		meta        *fwkdl.EndpointMetadata
		wantWaiting int
		wantRunning int
		wantKV      float64
		wantBlock   int
	}{
		{
			name:        "filterByRank isolates rank 0 on multi-port endpoint",
			extractor:   filteredExtractor,
			meta:        &fwkdl.EndpointMetadata{RankIndex: 0, RankByHeader: false},
			wantWaiting: 6,
			wantRunning: 40,
			wantKV:      0.91,
			wantBlock:   16,
		},
		{
			name:        "filterByRank isolates rank 1 on multi-port endpoint",
			extractor:   filteredExtractor,
			meta:        &fwkdl.EndpointMetadata{RankIndex: 1, RankByHeader: false},
			wantWaiting: 10,
			wantRunning: 38,
			wantKV:      0.52,
			wantBlock:   16,
		},
		{
			name:        "default filterByRank=false preserves pod aggregate on multi-port endpoint",
			extractor:   defaultExtractor,
			meta:        &fwkdl.EndpointMetadata{RankIndex: 1, RankByHeader: false},
			wantWaiting: 16,
			wantRunning: 78,
			wantKV:      0.91,
			wantBlock:   16,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ep := fwkdl.NewEndpoint(tt.meta, nil)
			if err := tt.extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload:  sharedScrape,
				Endpoint: ep,
			}); err != nil {
				t.Fatalf("Extract(): %v", err)
			}
			got := ep.GetMetrics()
			if got.WaitingQueueSize != tt.wantWaiting {
				t.Errorf("WaitingQueueSize = %d, want %d", got.WaitingQueueSize, tt.wantWaiting)
			}
			if got.RunningRequestsSize != tt.wantRunning {
				t.Errorf("RunningRequestsSize = %d, want %d", got.RunningRequestsSize, tt.wantRunning)
			}
			if got.KVCacheUsagePercent != tt.wantKV {
				t.Errorf("KVCacheUsagePercent = %v, want %v", got.KVCacheUsagePercent, tt.wantKV)
			}
			if got.CacheBlockSize != tt.wantBlock {
				t.Errorf("CacheBlockSize = %d, want %d", got.CacheBlockSize, tt.wantBlock)
			}
		})
	}

	if got := len(sharedScrape["sglang:num_queue_reqs"].GetMetric()); got != 2 {
		t.Errorf("Extract modified shared payload: %d series left, want 2", got)
	}

	t.Run("filterByRank isolates global rank on multi-node pod", func(t *testing.T) {
		globalScrape := sourcemetrics.PrometheusMetricMap{
			"sglang:num_queue_reqs": perRank(
				struct {
					rank  string
					value float64
				}{"2", 4},
				struct {
					rank  string
					value float64
				}{"3", 9},
			),
		}
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{RankIndex: 3, RankByHeader: false}, nil)
		_ = filteredExtractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload:  globalScrape,
			Endpoint: ep,
		})
		if got := ep.GetMetrics().WaitingQueueSize; got != 9 {
			t.Errorf("WaitingQueueSize = %d, want 9 (global dp_rank 3)", got)
		}
	})

	t.Run("filterByRank is a no-op for engines without rankLabelName", func(t *testing.T) {
		atomScrape := sourcemetrics.PrometheusMetricMap{
			"atom:requests_waiting":     gaugeFamily(7),
			"atom:requests_running":     gaugeFamily(3),
			"atom:kv_cache_usage_ratio": gaugeFamily(0.25),
		}
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			Labels:       map[string]string{DefaultEngineTypeLabelKey: "atom"},
			RankIndex:    1,
			RankByHeader: false,
		}, nil)
		if err := filteredExtractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload:  atomScrape,
			Endpoint: ep,
		}); err != nil {
			t.Fatalf("Extract(atom): %v", err)
		}
		if got := ep.GetMetrics().WaitingQueueSize; got != 7 {
			t.Errorf("WaitingQueueSize = %d, want 7", got)
		}
	})
}

func TestExtractorRankEndpointKeepsSeriesWithoutRankLabel(t *testing.T) {
	ctx := context.Background()
	extractor, err := newCoreMetricsExtractorPlugin(ctx, MetricsExtractorType, nil)
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}
	gauge := func(v float64) *dto.MetricFamily {
		return &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(v)}}}}
	}
	data := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    gauge(3),
		defaultTotalRunningRequestsMetric:   gauge(4),
		defaultKvCacheUsagePercentageMetric: gauge(0.5),
		defaultCacheInfoMetric:              gauge(1),
	}

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{RankIndex: 1, RankByHeader: true}, nil)
	if err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := ep.GetMetrics().WaitingQueueSize; got != 3 {
		t.Errorf("WaitingQueueSize: want 3, got %d", got)
	}
}

func TestExtractorRankEndpointMissingRankKeepsPreviousMetrics(t *testing.T) {
	ctx := t.Context()
	extractor, err := newCoreMetricsExtractorPlugin(ctx, MetricsExtractorType, nil)
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}
	labeledGauge := func(entries map[string]float64) *dto.MetricFamily {
		series := make([]*dto.Metric, 0, len(entries))
		for engine, v := range entries {
			series = append(series, &dto.Metric{
				Label: []*dto.LabelPair{{Name: proto.String("engine"), Value: proto.String(engine)}},
				Gauge: &dto.Gauge{Value: ptr.To(v)},
			})
		}
		return &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum(), Metric: series}
	}

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{RankIndex: 2, RankByHeader: true}, nil)
	initial := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    labeledGauge(map[string]float64{"0": 1, "2": 7}),
		defaultTotalRunningRequestsMetric:   labeledGauge(map[string]float64{"0": 2, "2": 12}),
		defaultKvCacheUsagePercentageMetric: labeledGauge(map[string]float64{"0": 0.1, "2": 0.42}),
	}
	_ = extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: initial, Endpoint: ep})

	missingRank := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    labeledGauge(map[string]float64{"0": 6, "1": 10}),
		defaultTotalRunningRequestsMetric:   labeledGauge(map[string]float64{"0": 40, "1": 38}),
		defaultKvCacheUsagePercentageMetric: labeledGauge(map[string]float64{"0": 0.91, "1": 0.52}),
	}
	if err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: missingRank, Endpoint: ep}); err == nil {
		t.Fatal("Extract error: want non-nil error when endpoint rank is absent from labeled families, got nil")
	}
	got := ep.GetMetrics()
	if got.WaitingQueueSize != 7 {
		t.Errorf("WaitingQueueSize: want 7, got %d", got.WaitingQueueSize)
	}
	if got.RunningRequestsSize != 12 {
		t.Errorf("RunningRequestsSize: want 12, got %d", got.RunningRequestsSize)
	}
	if got.KVCacheUsagePercent != 0.42 {
		t.Errorf("KVCacheUsagePercent: want 0.42, got %v", got.KVCacheUsagePercent)
	}
}

func TestRankFilterZeroAllocs(t *testing.T) {
	unlabeled := &dto.Metric{Gauge: &dto.Gauge{Value: ptr.To(1.0)}}
	rank0 := &dto.Metric{
		Label: []*dto.LabelPair{{Name: proto.String("engine"), Value: proto.String("0")}},
		Gauge: &dto.Gauge{Value: ptr.To(10.0)},
	}
	rank1 := &dto.Metric{
		Label: []*dto.LabelPair{{Name: proto.String("engine"), Value: proto.String("1")}},
		Gauge: &dto.Gauge{Value: ptr.To(20.0)},
	}
	families := sourcemetrics.PrometheusMetricMap{
		"two_ranks": {
			Name:   proto.String("two_ranks"),
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{rank0, rank1},
		},
		"unlabeled": {
			Name:   proto.String("unlabeled"),
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{unlabeled},
		},
	}

	twoRanksSpec := &Spec{Name: "two_ranks"}
	unlabeledSpec := &Spec{Name: "unlabeled"}
	loraSpec := &LoRASpec{Spec: twoRanksSpec}

	t.Run("zero_allocations_on_multi_rank_scrape", func(t *testing.T) {
		filter := rankFilter{label: "engine", value: "1"}
		var (
			aggVal     float64
			latest     *dto.Metric
			maxVal     int
			maxOK      bool
			detected   bool
			detectedOK bool
			loraLatest *dto.Metric
			unlabeledV float64
			err        error
		)
		allocs := testing.AllocsPerRun(50, func() {
			aggVal, err = twoRanksSpec.aggregateMetric(families, aggregateSum, filter)
			latest, _ = twoRanksSpec.getLatestMetric(families, filter)
			maxVal, maxOK, _ = twoRanksSpec.maxValueReason(families, "", filter)
			detected, detectedOK, _ = twoRanksSpec.hasPositiveValueReason(families, filter)
			loraLatest = loraSpec.getLatestMetric(families, filter)
			unlabeledV, _ = unlabeledSpec.aggregateMetric(families, aggregateSum, filter)
		})
		if err != nil {
			t.Fatalf("aggregateMetric: %v", err)
		}
		if allocs != 0 {
			t.Errorf("multi-rank readers allocs = %v, want 0", allocs)
		}
		if aggVal != 20 || extractValue(latest) != 20 || !maxOK || maxVal != 20 || !detected || !detectedOK || loraLatest != rank1 || unlabeledV != 1 {
			t.Errorf("unexpected filtered values: agg=%v latest=%v max=(%d,%v) pos=(%v,%v) lora=%v unlabeled=%v",
				aggVal, extractValue(latest), maxVal, maxOK, detected, detectedOK, loraLatest, unlabeledV)
		}
		if len(families["two_ranks"].GetMetric()) != 2 {
			t.Errorf("input MetricFamily mutated: got %d series, want 2", len(families["two_ranks"].GetMetric()))
		}
	})

	t.Run("matches_per_rank_and_keeps_unlabeled", func(t *testing.T) {
		for _, tc := range []struct {
			name     string
			filter   rankFilter
			wantVal  float64
			wantLora *dto.Metric
		}{
			{name: "keep_first", filter: rankFilter{label: "engine", value: "0"}, wantVal: 10, wantLora: rank0},
			{name: "keep_second", filter: rankFilter{label: "engine", value: "1"}, wantVal: 20, wantLora: rank1},
			{name: "disabled_filter", filter: rankFilter{}, wantVal: 30, wantLora: rank1},
		} {
			t.Run(tc.name, func(t *testing.T) {
				got, err := twoRanksSpec.aggregateMetric(families, aggregateSum, tc.filter)
				if err != nil {
					t.Fatalf("aggregateMetric: %v", err)
				}
				if got != tc.wantVal {
					t.Errorf("aggregateMetric = %v, want %v", got, tc.wantVal)
				}
				if gotLora := loraSpec.getLatestMetric(families, tc.filter); gotLora != tc.wantLora {
					t.Errorf("LoRASpec.getLatestMetric = %v, want %v", gotLora, tc.wantLora)
				}
				if gotUnlabeled, uerr := unlabeledSpec.aggregateMetric(families, aggregateSum, tc.filter); uerr != nil || gotUnlabeled != 1 {
					t.Errorf("unlabeled aggregateMetric = (%v, %v), want (1, nil)", gotUnlabeled, uerr)
				}
			})
		}
	})

	t.Run("missing_rank_drops_labeled_and_keeps_unlabeled", func(t *testing.T) {
		filter := rankFilter{label: "engine", value: "2"}
		if _, err := twoRanksSpec.aggregateMetric(families, aggregateSum, filter); err == nil {
			t.Fatal("aggregateMetric error = nil, want non-nil")
		}
		if _, err := twoRanksSpec.getLatestMetric(families, filter); err == nil {
			t.Fatal("getLatestMetric error = nil, want non-nil")
		}
		if _, ok, _ := twoRanksSpec.maxValueReason(families, "", filter); ok {
			t.Fatal("maxValueReason ok = true, want false")
		}
		if det, ok, _ := twoRanksSpec.hasPositiveValueReason(families, filter); det || !ok {
			t.Fatalf("hasPositiveValueReason = (%v, %v), want (false, true)", det, ok)
		}
		if gotLora := loraSpec.getLatestMetric(families, filter); gotLora != nil {
			t.Errorf("LoRASpec.getLatestMetric = %v, want nil", gotLora)
		}
		if gotUnlabeled, err := unlabeledSpec.aggregateMetric(families, aggregateSum, filter); err != nil || gotUnlabeled != 1 {
			t.Errorf("unlabeled aggregateMetric = (%v, %v), want (1, nil)", gotUnlabeled, err)
		}
	})
}

func TestBackwardCompatibility(t *testing.T) {
	ctx := context.Background()

	registry := NewMappingRegistry()
	// Default mapping (legacy behavior)
	mDef, _ := NewMapping("vllm:num_requests_waiting", "", "", "", "")
	_ = registry.Register(DefaultEngineType, mDef)

	extractor, _ := NewCoreMetricsExtractor(registry, "")

	data := sourcemetrics.PrometheusMetricMap{
		"vllm:num_requests_waiting": &dto.MetricFamily{
			Type: dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{
				{
					Gauge: &dto.Gauge{Value: ptr.To(100.0)},
				},
			},
		},
	}

	// Case 1: No labels at all
	epNone := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: nil}, nil)
	_ = extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: epNone})
	if epNone.GetMetrics().WaitingQueueSize != 100 {
		t.Errorf("no labels: expected 100, got %v", epNone.GetMetrics().WaitingQueueSize)
	}

	// Case 2: Different label key or unknown value
	epUnknown := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "unknown-engine"},
	}, nil)
	_ = extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: epUnknown})
	if epUnknown.GetMetrics().WaitingQueueSize != 100 {
		t.Errorf("unknown label: expected 100, got %v", epUnknown.GetMetrics().WaitingQueueSize)
	}
}

func TestCacheInfoLabelAliasing(t *testing.T) {
	ctx := context.Background()

	// An engine config aliases the cache-info label names when the engine
	// carries block size and block count under something other than
	// "block_size" and "num_gpu_blocks".
	registry := NewMappingRegistry()
	mapping, err := NewMappingFromConfig(MappingConfig{
		Queue:               "myengine:num_queue_reqs",
		Running:             "myengine:num_running_reqs",
		KVUsage:             "myengine:token_usage",
		CacheInfo:           "myengine:cache_config_info",
		CacheBlockSizeLabel: "page_size",
		CacheNumBlocksLabel: "num_pages",
	})
	if err != nil {
		t.Fatalf("failed to create mapping: %v", err)
	}
	if err := registry.Register(DefaultEngineType, mapping); err != nil {
		t.Fatalf("failed to register mapping: %v", err)
	}

	extractor, _ := NewCoreMetricsExtractor(registry, "")

	data := sourcemetrics.PrometheusMetricMap{
		"myengine:cache_config_info": &dto.MetricFamily{
			Type: dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{
				{
					Label: []*dto.LabelPair{
						{
							Name:  proto.String("page_size"),
							Value: proto.String("64"),
						},
						{
							Name:  proto.String("num_pages"),
							Value: proto.String("11147"),
						},
					},
					Gauge: &dto.Gauge{Value: ptr.To(1.0)},
				},
			},
		},
	}

	ep := fwkdl.NewEndpoint(nil, nil)
	_ = extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep})

	if ep.GetMetrics().CacheBlockSize != 64 {
		t.Errorf("expected CacheBlockSize 64, got %d", ep.GetMetrics().CacheBlockSize)
	}
	if ep.GetMetrics().CacheNumBlocks != 11147 {
		t.Errorf("expected CacheNumBlocks 11147, got %d", ep.GetMetrics().CacheNumBlocks)
	}
}

func TestDirectGaugeSpecExtraction(t *testing.T) {
	ctx := context.Background()

	// Triton exposes block size and num blocks as separate gauge values
	registry := NewMappingRegistry()
	mapping, err := NewMappingFromConfig(MappingConfig{
		Queue:          "nv_trt_llm_request_metrics{request_type=waiting}",
		Running:        "nv_trt_llm_request_metrics{request_type=scheduled}",
		KVUsage:        "nv_trt_llm_kv_cache_block_metrics{kv_cache_block_type=fraction}",
		CacheBlockSize: "nv_trt_llm_kv_cache_block_metrics{kv_cache_block_type=tokens_per}",
		CacheNumBlocks: "nv_trt_llm_kv_cache_block_metrics{kv_cache_block_type=max}",
	})
	if err != nil {
		t.Fatalf("failed to create mapping: %v", err)
	}
	if err := registry.Register(DefaultEngineType, mapping); err != nil {
		t.Fatalf("failed to register mapping: %v", err)
	}

	extractor, _ := NewCoreMetricsExtractor(registry, "")

	data := sourcemetrics.PrometheusMetricMap{
		"nv_trt_llm_kv_cache_block_metrics": &dto.MetricFamily{
			Type: dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{
				{
					Label: []*dto.LabelPair{
						{
							Name:  proto.String("kv_cache_block_type"),
							Value: proto.String("tokens_per"),
						},
					},
					Gauge: &dto.Gauge{Value: ptr.To(64.0)},
				},
				{
					Label: []*dto.LabelPair{
						{
							Name:  proto.String("kv_cache_block_type"),
							Value: proto.String("max"),
						},
					},
					Gauge: &dto.Gauge{Value: ptr.To(6239.0)},
				},
				{
					Label: []*dto.LabelPair{
						{
							Name:  proto.String("kv_cache_block_type"),
							Value: proto.String("fraction"),
						},
					},
					Gauge: &dto.Gauge{Value: ptr.To(0.42)},
				},
			},
		},
	}

	ep := fwkdl.NewEndpoint(nil, nil)
	_ = extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep})

	if ep.GetMetrics().CacheBlockSize != 64 {
		t.Errorf("expected CacheBlockSize 64, got %d", ep.GetMetrics().CacheBlockSize)
	}
	if ep.GetMetrics().CacheNumBlocks != 6239 {
		t.Errorf("expected CacheNumBlocks 6239, got %d", ep.GetMetrics().CacheNumBlocks)
	}
	if ep.GetMetrics().KVCacheUsagePercent != 0.42 {
		t.Errorf("expected KVCacheUsagePercent 0.42, got %f", ep.GetMetrics().KVCacheUsagePercent)
	}
}

func TestCoreMetricsExtractorFactoryDefaultEngine(t *testing.T) {
	tests := []struct {
		name         string
		params       map[string]any
		wantErr      bool
		errContains  string
		checkDefault string // engine name that should be default
	}{
		{
			name:         "no params uses vllm as default",
			params:       nil,
			wantErr:      false,
			checkDefault: "vllm",
		},
		{
			name: "defaultEngine sglang",
			params: map[string]any{
				"defaultEngine": "sglang",
			},
			wantErr:      false,
			checkDefault: "sglang",
		},
		{
			name: "defaultEngine atom",
			params: map[string]any{
				"defaultEngine": "atom",
			},
			wantErr:      false,
			checkDefault: "atom",
		},
		{
			name: "defaultEngine vllm explicit",
			params: map[string]any{
				"defaultEngine": "vllm",
			},
			wantErr:      false,
			checkDefault: "vllm",
		},
		{
			name: "defaultEngine trtllm-serve",
			params: map[string]any{
				"defaultEngine": "trtllm-serve",
			},
			wantErr:      false,
			checkDefault: "trtllm-serve",
		},
		{
			name: "defaultEngine not found",
			params: map[string]any{
				"defaultEngine": "unknown-engine",
			},
			wantErr:     true,
			errContains: "not found in engineConfigs",
		},
		{
			name: "engine config name is reserved default",
			params: map[string]any{
				"defaultEngine": "default",
				"engineConfigs": []map[string]any{
					{
						"name":               "default",
						"queuedRequestsSpec": "test:metric",
					},
				},
			},
			wantErr:     true,
			errContains: "reserved",
		},
		{
			name: "custom engineConfigs with defaultEngine",
			params: map[string]any{
				"defaultEngine": "custom",
				"engineConfigs": []map[string]any{
					{
						"name":               "custom",
						"queuedRequestsSpec": "test:metric",
					},
				},
			},
			wantErr:      false,
			checkDefault: "custom",
		},
		{
			name: "custom engineConfigs with custom metrics",
			params: map[string]any{
				"defaultEngine": "custom",
				"engineConfigs": []map[string]any{
					{
						"name": "custom",
						customMetricsConfigKey: []map[string]any{
							{
								"attributeKey": "custom.queue_depth",
								"metricSpec":   "custom_queue_depth{tier=gold}",
							},
						},
					},
				},
			},
			wantErr:      false,
			checkDefault: "custom",
		},
		{
			name: "customMetrics entry attributeKey is required",
			params: map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name": "custom",
						customMetricsConfigKey: []map[string]any{
							{
								"metricSpec": "custom_queue_depth",
							},
						},
					},
				},
			},
			wantErr:     true,
			errContains: "customMetrics entry attributeKey cannot be empty",
		},
		{
			name: "customMetrics entry metricSpec is required",
			params: map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name": "custom",
						customMetricsConfigKey: []map[string]any{
							{
								"attributeKey": "custom.queue_depth",
							},
						},
					},
				},
			},
			wantErr:     true,
			errContains: "customMetrics entry \"custom.queue_depth\" metricSpec cannot be empty",
		},
		{
			name: "customMetrics entry aggregation is unsupported",
			params: map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name": "custom",
						customMetricsConfigKey: []map[string]any{
							{
								"attributeKey": "custom.queue_depth",
								"metricSpec":   "custom_queue_depth",
								"aggregation":  "max",
							},
						},
					},
				},
			},
			wantErr:     true,
			errContains: `customMetrics entry "custom.queue_depth" has unsupported aggregation "max"; use "sum" or omit aggregation`,
		},
		{
			name: "attributeKey reject if duplicated in customMetrics",
			params: map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name": "custom",
						customMetricsConfigKey: []map[string]any{
							{
								"attributeKey": "shared.key",
								"metricSpec":   "tier_hits_total",
							},
							{
								"attributeKey": "shared.key",
								"metricSpec":   "custom_queue_depth",
							},
						},
					},
				},
			},
			wantErr:     true,
			errContains: `customMetrics entry attributeKey "shared.key" is duplicated`,
		},
		{
			name: "attributeKey reject if it uses the scalar sample key prefix",
			params: map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name": "custom",
						customMetricsConfigKey: []map[string]any{
							{
								"attributeKey": "ScalarSample:WaitingQueueSize",
								"metricSpec":   "custom_queue_depth",
							},
						},
					},
				},
			},
			wantErr:     true,
			errContains: `customMetrics entry attributeKey "ScalarSample:WaitingQueueSize" uses a prefix reserved for scalar sample keys`,
		},
		{
			name: "attributeKey reject if it uses the custom scalar sample key prefix",
			params: map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name": "custom",
						customMetricsConfigKey: []map[string]any{
							{
								"attributeKey": "CustomScalarSample:depth",
								"metricSpec":   "custom_queue_depth",
							},
						},
					},
				},
			},
			wantErr:     true,
			errContains: `customMetrics entry attributeKey "CustomScalarSample:depth" uses a prefix reserved for scalar sample keys`,
		},
		{
			name: "custom engineConfigs auto-appends vllm sglang trtllm-serve and triton-tensorrt-llm",
			params: map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name":               "custom-engine",
						"queuedRequestsSpec": "custom:waiting",
					},
				},
			},
			wantErr:      false,
			checkDefault: "vllm", // vllm is auto-appended and becomes default
		},
		{
			name: "defaultEngine triton-tensorrt-llm",
			params: map[string]any{
				"defaultEngine": "triton-tensorrt-llm",
			},
			wantErr:      false,
			checkDefault: "triton-tensorrt-llm",
		},
		{
			name: "custom engineConfigs with custom vllm preserves user config",
			params: map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name":               "vllm",
						"queuedRequestsSpec": "custom:vllm_waiting",
					},
				},
			},
			wantErr:      false,
			checkDefault: "vllm", // user's vllm config is used, sglang is auto-appended
		},
		{
			name: "empty engineConfigs uses defaults",
			params: map[string]any{
				"engineConfigs": []map[string]any{},
			},
			wantErr:      false,
			checkDefault: "vllm", // all built-in engines are auto-appended
		},
		{
			name: "defaultEngine triton with triton defined",
			params: map[string]any{
				"defaultEngine": "triton",
				"engineConfigs": []map[string]any{
					{
						"name":               "triton",
						"queuedRequestsSpec": "nv_trt_llm:waiting",
					},
				},
			},
			wantErr:      false,
			checkDefault: "triton", // triton is default, vllm/sglang/trtllm-serve auto-appended
		},
		{
			name: "both vllm and sglang custom defined",
			params: map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name":               "vllm",
						"queuedRequestsSpec": "custom:vllm_metric",
					},
					{
						"name":               "sglang",
						"queuedRequestsSpec": "custom:sglang_metric",
					},
				},
			},
			wantErr:      false,
			checkDefault: "vllm", // no auto-append, user's configs used
		},
		{
			name: "duplicate engine names",
			params: map[string]any{
				"engineConfigs": []map[string]any{
					{
						"name":               "vllm",
						"queuedRequestsSpec": "custom:metric1",
					},
					{
						"name":               "vllm",
						"queuedRequestsSpec": "custom:metric2",
					},
				},
			},
			wantErr:     true,
			errContains: "already exists",
		},
		{
			name: "empty engineLabelKey uses default",
			params: map[string]any{
				"engineLabelKey": "",
			},
			wantErr:      false,
			checkDefault: "vllm",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var params json.RawMessage
			if tt.params != nil {
				var err error
				params, err = json.Marshal(tt.params)
				if err != nil {
					t.Fatalf("failed to marshal params: %v", err)
				}
			}

			plugin, err := CoreMetricsExtractorFactory("test", fwkplugin.StrictDecoder(params), nil)

			if tt.wantErr {
				if err == nil {
					t.Error("expected error but got nil")
				} else if tt.errContains != "" && !strings.Contains(err.Error(), tt.errContains) {
					t.Errorf("error %q does not contain %q", err.Error(), tt.errContains)
				}
				return
			}

			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			if plugin == nil {
				t.Fatal("expected non-nil plugin")
			}

			// Verify the correct default is set
			if tt.checkDefault != "" {
				extractor, ok := plugin.(*Extractor)
				if !ok {
					t.Fatal("plugin is not an Extractor")
				}

				// Verify EngineLabelKey is defaulted correctly
				if extractor.engineLabelKey != DefaultEngineTypeLabelKey {
					t.Errorf("engineLabelKey = %q, want %q", extractor.engineLabelKey, DefaultEngineTypeLabelKey)
				}

				// Check that the default mapping exists and matches expected engine
				defaultMapping, found := extractor.registry.Get(DefaultEngineType)
				if !found {
					t.Fatal("default mapping not found in registry")
				}

				engineMapping, found := extractor.registry.Get(tt.checkDefault)
				if !found {
					t.Fatalf("mapping for %q not found in registry", tt.checkDefault)
				}

				// The default mapping should be the same as the expected engine's mapping
				if defaultMapping != engineMapping {
					t.Errorf("default mapping does not match %q engine mapping", tt.checkDefault)
				}
			}
		})
	}
}

func TestGetEngineTypeFromEndpoint(t *testing.T) {
	tests := []struct {
		name     string
		labels   map[string]string
		labelKey string
		want     string
	}{
		{
			name:     "new label key",
			labels:   map[string]string{DefaultEngineTypeLabelKey: "vllm"},
			labelKey: DefaultEngineTypeLabelKey,
			want:     "vllm",
		},
		{
			name:     "legacy GAIE label key is ignored",
			labels:   map[string]string{"inference.networking.k8s.io/engine-type": "sglang"},
			labelKey: DefaultEngineTypeLabelKey,
			want:     DefaultEngineType,
		},
		{
			name:     "no labels returns default",
			labels:   map[string]string{},
			labelKey: DefaultEngineTypeLabelKey,
			want:     DefaultEngineType,
		},
		{
			name:     "nil labels returns default",
			labels:   nil,
			labelKey: DefaultEngineTypeLabelKey,
			want:     DefaultEngineType,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Labels: tt.labels}, nil)
			got := getEngineTypeFromEndpoint(ep, tt.labelKey)
			if got != tt.want {
				t.Errorf("getEngineTypeFromEndpoint() = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestExtractorMetricFamiliesCoverEveryEngineSpec(t *testing.T) {
	ext, err := newCoreMetricsExtractorPlugin(context.Background(), "core", nil)
	if err != nil {
		t.Fatalf("new extractor: %v", err)
	}
	declared := map[string]bool{}
	for _, name := range ext.MetricFamilies() {
		declared[name] = true
	}
	for _, engine := range defaultEngineConfigs {
		raws := []string{
			engine.QueuedRequestsSpec, engine.DeferredRequestsSpec, engine.RunningRequestsSpec, engine.KVUsageSpec,
			engine.LoRASpec, engine.CacheInfoSpec, engine.CacheBlockSizeSpec, engine.CacheNumBlocksSpec,
			engine.CacheTotalTokensSpec, engine.CacheOffloadDetectionSpec,
		}
		for _, custom := range engine.CustomMetrics {
			raws = append(raws, custom.MetricSpec)
		}
		for _, raw := range raws {
			spec, err := parseStringToSpec(raw)
			if err != nil {
				t.Fatalf("engine %s spec %q: %v", engine.Name, raw, err)
			}
			if spec != nil && !declared[spec.Name] {
				t.Errorf("engine %s reads %s, which MetricFamilies does not declare", engine.Name, spec.Name)
			}
		}
	}
}

func TestExtractorProducesTieredOffloadingAttributes(t *testing.T) {
	tests := []struct {
		name   string
		params *modelServerExtractorParams
		want   []string
	}{
		{
			name: "6 built-in vllm config",
			want: []string{
				"tiering_chunk_hits",
				"tiering_chunk_queries",
				"tiering_read_bytes",
				"tiering_read_time",
				"tiering_promotion_failures",
				"tiering_allocation_failures",
			},
		},
		{
			name: "customized customMetrics",
			params: &modelServerExtractorParams{
				DefaultEngine: "custom",
				EngineConfigs: []engineConfigParams{{
					Name:               "custom",
					QueuedRequestsSpec: "custom:waiting",
					CustomMetrics: []customMetricConfigParams{
						{AttributeKey: "custom_tier_hits", MetricSpec: "custom:tier_hits_total", Aggregation: metricAggregationSum, Optional: true},
					},
				}},
			},
			want: []string{"custom_tier_hits"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ext, err := newCoreMetricsExtractorPlugin(context.Background(), "core", tt.params)
			if err != nil {
				t.Fatalf("new extractor: %v", err)
			}
			produced := ext.Produces()
			for _, key := range tt.want {
				if _, ok := produced[attrmetrics.ScalarMetricDataKey(key)]; !ok {
					t.Errorf("Produces() does not declare attribute %q", key)
				}
			}
		})
	}
}

func TestExtractorRejectsNonFiniteMetrics(t *testing.T) {
	ctx := context.Background()

	registry := NewMappingRegistry()
	mapping, err := NewMapping(
		defaultTotalQueuedRequestsMetric,
		defaultTotalRunningRequestsMetric,
		defaultKvCacheUsagePercentageMetric,
		"",
		"",
	)
	if err != nil {
		t.Fatalf("failed to create mapping: %v", err)
	}
	if err := registry.Register(DefaultEngineType, mapping); err != nil {
		t.Fatalf("failed to register mapping: %v", err)
	}
	extractor, err := NewCoreMetricsExtractor(registry, "")
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}

	ep := fwkdl.NewEndpoint(nil, nil)

	// Seed valid baseline metrics.
	validData := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric: &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(4.0)}}},
		},
		defaultTotalRunningRequestsMetric: &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(2.0)}}},
		},
		defaultKvCacheUsagePercentageMetric: &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.35)}}},
		},
	}
	if err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: validData, Endpoint: ep}); err != nil {
		t.Fatalf("unexpected baseline extract error: %v", err)
	}
	baseline := ep.GetMetrics().Clone()

	// Scrape where all gauges are non-finite (NaN / +Inf / -Inf): must error and keep baseline unchanged.
	nonFiniteData := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric: &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(math.NaN())}}},
		},
		defaultTotalRunningRequestsMetric: &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(math.Inf(1))}}},
		},
		defaultKvCacheUsagePercentageMetric: &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(math.Inf(-1))}}},
		},
	}
	if err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: nonFiniteData, Endpoint: ep}); err == nil {
		t.Fatal("expected error for non-finite metrics, got nil")
	}
	if diff := cmp.Diff(baseline, ep.GetMetrics()); diff != "" {
		t.Errorf("expected baseline metrics to be preserved when all samples are non-finite (-want +got):\n%s", diff)
	}
	assertScalarMetric(t, ep, WaitingQueueSizeKey, 4.0)
	assertScalarMetric(t, ep, RunningRequestsSizeKey, 2.0)
	assertScalarMetric(t, ep, KVCacheUsagePercentKey, 0.35)

	// Partial scrape: valid queue depth updates, while NaN KV cache usage preserves previous KV usage and returns error.
	partialData := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric: &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(7.0)}}},
		},
		defaultTotalRunningRequestsMetric: &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(2.0)}}},
		},
		defaultKvCacheUsagePercentageMetric: &dto.MetricFamily{
			Type:   dto.MetricType_GAUGE.Enum(),
			Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(math.NaN())}}},
		},
	}
	if err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: partialData, Endpoint: ep}); err == nil {
		t.Fatal("expected error when KV cache gauge is NaN, got nil")
	}
	afterPartial := ep.GetMetrics()
	if afterPartial.WaitingQueueSize != 7 {
		t.Errorf("WaitingQueueSize = %d, want 7", afterPartial.WaitingQueueSize)
	}
	if afterPartial.KVCacheUsagePercent != 0.35 {
		t.Errorf("KVCacheUsagePercent = %v, want 0.35", afterPartial.KVCacheUsagePercent)
	}
	assertScalarMetric(t, ep, WaitingQueueSizeKey, 7.0)
	assertScalarMetric(t, ep, RunningRequestsSizeKey, 2.0)
	assertScalarMetric(t, ep, KVCacheUsagePercentKey, 0.35)
}

func TestTieredOffloadingExtraction(t *testing.T) {
	ctx := context.Background()

	tieringCustomMetrics := []CustomMetric{
		{AttributeKey: "tiering_chunk_hits", Spec: mustSpec(t, "vllm:kv_offload_tiering_chunk_hits_total{tier=\"1:fs\"}"), Aggregation: metricAggregationSum, Optional: true},
		{AttributeKey: "tiering_chunk_queries", Spec: mustSpec(t, "vllm:kv_offload_tiering_chunk_queries_total{tier=\"1:fs\"}"), Aggregation: metricAggregationSum, Optional: true},
		{AttributeKey: "tiering_allocation_failures", Spec: mustSpec(t, "vllm:kv_offload_tiering_promotion_allocation_failures_total"), Aggregation: metricAggregationSum, Optional: true},
	}

	registry := NewMappingRegistry()
	mapping, err := NewMappingFromConfig(MappingConfig{
		Queue:         defaultTotalQueuedRequestsMetric,
		Running:       defaultTotalRunningRequestsMetric,
		CustomMetrics: tieringCustomMetrics,
	})
	if err != nil {
		t.Fatalf("failed to create mapping: %v", err)
	}
	if err := registry.Register(DefaultEngineType, mapping); err != nil {
		t.Fatalf("failed to register mapping: %v", err)
	}

	extractor, err := NewCoreMetricsExtractor(registry, "")
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}

	tierLabel := []*dto.LabelPair{{Name: proto.String("tier"), Value: proto.String("1:fs")}}

	t.Run("all tiering metrics present", func(t *testing.T) {
		ep := fwkdl.NewEndpoint(nil, nil)
		data := sourcemetrics.PrometheusMetricMap{
			defaultTotalQueuedRequestsMetric:  gaugeFamily(5),
			defaultTotalRunningRequestsMetric: gaugeFamily(1),
			"vllm:kv_offload_tiering_chunk_hits_total": &dto.MetricFamily{
				Type:   dto.MetricType_COUNTER.Enum(),
				Metric: []*dto.Metric{{Label: tierLabel, Counter: &dto.Counter{Value: ptr.To(100.0)}}},
			},
			"vllm:kv_offload_tiering_chunk_queries_total": &dto.MetricFamily{
				Type:   dto.MetricType_COUNTER.Enum(),
				Metric: []*dto.Metric{{Label: tierLabel, Counter: &dto.Counter{Value: ptr.To(200.0)}}},
			},
			"vllm:kv_offload_tiering_promotion_allocation_failures_total": &dto.MetricFamily{
				Type:   dto.MetricType_COUNTER.Enum(),
				Metric: []*dto.Metric{{Counter: &dto.Counter{Value: ptr.To(0.0)}}},
			},
		}

		err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep})
		if err != nil {
			t.Errorf("unexpected error: %v", err)
		}

		assertScalarMetric(t, ep, "tiering_chunk_hits", 100.0)
		assertScalarMetric(t, ep, "tiering_chunk_queries", 200.0)
		assertScalarMetric(t, ep, "tiering_allocation_failures", 0.0)
	})

	t.Run("no tiering metrics, non-tiering deployment", func(t *testing.T) {
		ep := fwkdl.NewEndpoint(nil, nil)
		data := sourcemetrics.PrometheusMetricMap{
			defaultTotalQueuedRequestsMetric:  gaugeFamily(5),
			defaultTotalRunningRequestsMetric: gaugeFamily(1),
		}

		err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep})
		if err != nil {
			t.Errorf("unexpected error on non-tiering deployment: %v", err)
		}

		assertNoScalarMetric(t, ep, "tiering_chunk_hits")
		assertNoScalarMetric(t, ep, "tiering_chunk_queries")
		assertNoScalarMetric(t, ep, "tiering_allocation_failures")
	})

	t.Run("partial tiering metrics, missing tiers left unset", func(t *testing.T) {
		ep := fwkdl.NewEndpoint(nil, nil)
		data := sourcemetrics.PrometheusMetricMap{
			defaultTotalQueuedRequestsMetric:  gaugeFamily(5),
			defaultTotalRunningRequestsMetric: gaugeFamily(1),
			"vllm:kv_offload_tiering_chunk_hits_total": &dto.MetricFamily{
				Type:   dto.MetricType_COUNTER.Enum(),
				Metric: []*dto.Metric{{Label: tierLabel, Counter: &dto.Counter{Value: ptr.To(50.0)}}},
			},
		}

		err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep})
		if err != nil {
			t.Errorf("unexpected error: %v", err)
		}

		assertScalarMetric(t, ep, "tiering_chunk_hits", 50.0)
		assertNoScalarMetric(t, ep, "tiering_chunk_queries")
		assertNoScalarMetric(t, ep, "tiering_allocation_failures")
	})
}

func mustSpec(t *testing.T, s string) *Spec {
	t.Helper()
	spec, err := parseStringToSpec(s)
	if err != nil {
		t.Fatalf("failed to parse spec %q: %v", s, err)
	}
	return spec
}

func gaugeFamily(value float64) *dto.MetricFamily {
	return &dto.MetricFamily{
		Type:   dto.MetricType_GAUGE.Enum(),
		Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(value)}}},
	}
}

func assertScalarMetric(t *testing.T, ep fwkdl.Endpoint, key string, want float64) {
	t.Helper()
	val, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey(key))
	if !ok {
		t.Errorf("expected attribute %q to be set", key)
		return
	}
	if float64(val) != want {
		t.Errorf("attribute %q = %v, want %v", key, val, want)
	}
}

func assertNoScalarMetric(t *testing.T, ep fwkdl.Endpoint, key string) {
	t.Helper()
	if _, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey(key)); ok {
		t.Errorf("expected attribute %q to not be set", key)
	}
}

func TestExtractorProducesBuiltinScalarAttributes(t *testing.T) {
	ext, err := newCoreMetricsExtractorPlugin(t.Context(), "core", nil)
	if err != nil {
		t.Fatalf("newCoreMetricsExtractorPlugin() unexpected error: %v", err)
	}
	produced := ext.Produces()
	for _, key := range []string{WaitingQueueSizeKey, attrmetrics.DeferredQueueSizeKey, RunningRequestsSizeKey, KVCacheUsagePercentKey} {
		dk := attrmetrics.ScalarMetricDataKey(key)
		got, ok := produced[dk]
		if !ok {
			t.Fatalf("Produces() does not declare built-in scalar attribute %q", key)
		}
		if _, ok := got.(attrmetrics.ScalarMetricValue); !ok {
			t.Errorf("Produces()[%v] has type %T, want attrmetrics.ScalarMetricValue", dk, got)
		}
	}
}

func TestExtractorPublishesBuiltinScalarAttributes(t *testing.T) {
	t.Run("unconfigured_spec_leaves_attribute_unset", func(t *testing.T) {
		registry := NewMappingRegistry()
		mapping, err := NewMapping(defaultTotalQueuedRequestsMetric, defaultTotalRunningRequestsMetric, "", "", "")
		if err != nil {
			t.Fatalf("NewMapping() unexpected error: %v", err)
		}
		if err := registry.Register(DefaultEngineType, mapping); err != nil {
			t.Fatalf("Register() unexpected error: %v", err)
		}
		extractor, err := NewCoreMetricsExtractor(registry, "")
		if err != nil {
			t.Fatalf("NewCoreMetricsExtractor() unexpected error: %v", err)
		}

		ep := fwkdl.NewEndpoint(nil, nil)
		data := sourcemetrics.PrometheusMetricMap{
			defaultTotalQueuedRequestsMetric:  gaugeFamily(3),
			defaultTotalRunningRequestsMetric: gaugeFamily(1),
		}
		if err := extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}); err != nil {
			t.Fatalf("Extract() unexpected error: %v", err)
		}
		assertScalarMetric(t, ep, WaitingQueueSizeKey, 3.0)
		assertScalarMetric(t, ep, RunningRequestsSizeKey, 1.0)
		assertNoScalarMetric(t, ep, KVCacheUsagePercentKey)
	})

	t.Run("customMetrics_with_same_attributeKey_exclusively_owns_attribute", func(t *testing.T) {
		registry := NewMappingRegistry()
		mapping, err := NewMappingFromConfig(MappingConfig{
			Queue:   defaultTotalQueuedRequestsMetric,
			Running: defaultTotalRunningRequestsMetric,
			KVUsage: defaultKvCacheUsagePercentageMetric,
			CustomMetrics: []CustomMetric{
				{AttributeKey: WaitingQueueSizeKey, Spec: mustSpec(t, "custom:override_queue")},
				{AttributeKey: RunningRequestsSizeKey, Spec: mustSpec(t, "custom:override_running"), Optional: true},
				{AttributeKey: KVCacheUsagePercentKey, Spec: mustSpec(t, "custom:override_kv")},
			},
		})
		if err != nil {
			t.Fatalf("NewMappingFromConfig() unexpected error: %v", err)
		}
		if err := registry.Register(DefaultEngineType, mapping); err != nil {
			t.Fatalf("Register() unexpected error: %v", err)
		}
		extractor, err := NewCoreMetricsExtractor(registry, "")
		if err != nil {
			t.Fatalf("NewCoreMetricsExtractor() unexpected error: %v", err)
		}

		ep := fwkdl.NewEndpoint(nil, nil)

		// Scrape 0: built-in metrics succeed while custom metrics are absent.
		// Legacy Metrics must update, while attributes stay unset because customMetrics owns them.
		initialMissingCustom := sourcemetrics.PrometheusMetricMap{
			defaultTotalQueuedRequestsMetric:    gaugeFamily(2),
			defaultTotalRunningRequestsMetric:   gaugeFamily(1),
			defaultKvCacheUsagePercentageMetric: gaugeFamily(0.15),
		}
		if err := extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: initialMissingCustom, Endpoint: ep}); err == nil {
			t.Fatal("Extract() expected error when required custom metrics are missing, got nil")
		}
		if got := ep.GetMetrics(); got.WaitingQueueSize != 2 || got.RunningRequestsSize != 1 || got.KVCacheUsagePercent != 0.15 {
			t.Errorf("GetMetrics() after scrape 0 = (%d, %d, %v), want (2, 1, 0.15)",
				got.WaitingQueueSize, got.RunningRequestsSize, got.KVCacheUsagePercent)
		}
		assertNoScalarMetric(t, ep, WaitingQueueSizeKey)
		assertNoScalarMetric(t, ep, RunningRequestsSizeKey)
		assertNoScalarMetric(t, ep, KVCacheUsagePercentKey)

		// Scrape 1: both built-in metrics and overriding custom metrics succeed.
		bothPresent := sourcemetrics.PrometheusMetricMap{
			defaultTotalQueuedRequestsMetric:    gaugeFamily(3),
			defaultTotalRunningRequestsMetric:   gaugeFamily(2),
			defaultKvCacheUsagePercentageMetric: gaugeFamily(0.25),
			"custom:override_queue":             gaugeFamily(9),
			"custom:override_running":           gaugeFamily(7),
			"custom:override_kv":                gaugeFamily(0.85),
		}
		if err := extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: bothPresent, Endpoint: ep}); err != nil {
			t.Fatalf("Extract() unexpected error on scrape 1: %v", err)
		}
		if got := ep.GetMetrics(); got.WaitingQueueSize != 3 || got.RunningRequestsSize != 2 || got.KVCacheUsagePercent != 0.25 {
			t.Errorf("GetMetrics() after scrape 1 = (%d, %d, %v), want (3, 2, 0.25)",
				got.WaitingQueueSize, got.RunningRequestsSize, got.KVCacheUsagePercent)
		}
		assertScalarMetric(t, ep, WaitingQueueSizeKey, 9.0)
		assertScalarMetric(t, ep, RunningRequestsSizeKey, 7.0)
		assertScalarMetric(t, ep, KVCacheUsagePercentKey, 0.85)

		// Scrape 2: built-in metrics advance while custom metrics fail (missing required,
		// missing optional, and non-finite NaN). Legacy Metrics must advance to the new
		// built-in values, while attributes retain the last-known custom values.
		customFailed := sourcemetrics.PrometheusMetricMap{
			defaultTotalQueuedRequestsMetric:    gaugeFamily(5),
			defaultTotalRunningRequestsMetric:   gaugeFamily(4),
			defaultKvCacheUsagePercentageMetric: gaugeFamily(0.50),
			"custom:override_kv":                gaugeFamily(math.NaN()),
		}
		if err := extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: customFailed, Endpoint: ep}); err == nil {
			t.Fatal("Extract() expected error when required custom metrics fail on scrape 2, got nil")
		}
		if got := ep.GetMetrics(); got.WaitingQueueSize != 5 || got.RunningRequestsSize != 4 || got.KVCacheUsagePercent != 0.50 {
			t.Errorf("GetMetrics() after scrape 2 = (%d, %d, %v), want (5, 4, 0.50)",
				got.WaitingQueueSize, got.RunningRequestsSize, got.KVCacheUsagePercent)
		}
		assertScalarMetric(t, ep, WaitingQueueSizeKey, 9.0)
		assertScalarMetric(t, ep, RunningRequestsSizeKey, 7.0)
		assertScalarMetric(t, ep, KVCacheUsagePercentKey, 0.85)
	})
}

// A customMetrics entry that lists a histogram's _sum series by its own name
// receives it as an untyped family (see extractValue).
func TestCustomMetricReadsUntypedSample(t *testing.T) {
	registry := NewMappingRegistry()
	mapping, err := NewMappingFromConfig(MappingConfig{
		Queue:   defaultTotalQueuedRequestsMetric,
		Running: defaultTotalRunningRequestsMetric,
		KVUsage: defaultKvCacheUsagePercentageMetric,
		CustomMetrics: []CustomMetric{
			{AttributeKey: "prefill_time_sum", Spec: mustSpec(t, "vllm:request_prefill_time_seconds_sum")},
		},
	})
	if err != nil {
		t.Fatalf("NewMappingFromConfig() unexpected error: %v", err)
	}
	if err := registry.Register(DefaultEngineType, mapping); err != nil {
		t.Fatalf("Register() unexpected error: %v", err)
	}
	extractor, err := NewCoreMetricsExtractor(registry, "")
	if err != nil {
		t.Fatalf("NewCoreMetricsExtractor() unexpected error: %v", err)
	}

	parser := expfmt.NewTextParser(model.LegacyValidation)
	families, err := parser.TextToMetricFamilies(strings.NewReader("vllm:request_prefill_time_seconds_sum{model_name=\"m\"} 12.5\n"))
	if err != nil {
		t.Fatalf("TextToMetricFamilies() unexpected error: %v", err)
	}
	if got := families["vllm:request_prefill_time_seconds_sum"].GetType(); got != dto.MetricType_UNTYPED {
		t.Fatalf("parsed family type = %v, want %v", got, dto.MetricType_UNTYPED)
	}
	families[defaultTotalQueuedRequestsMetric] = gaugeFamily(2)
	families[defaultTotalRunningRequestsMetric] = gaugeFamily(1)
	families[defaultKvCacheUsagePercentageMetric] = gaugeFamily(0.5)

	ep := fwkdl.NewEndpoint(nil, nil)
	if err := extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: families, Endpoint: ep}); err != nil {
		t.Fatalf("Extract() unexpected error: %v", err)
	}
	assertScalarMetric(t, ep, "prefill_time_sum", 12.5)
}

func TestCustomMetricRejectsNonScalarFamilies(t *testing.T) {
	for _, metricType := range []dto.MetricType{dto.MetricType_HISTOGRAM, dto.MetricType_SUMMARY} {
		for _, aggregation := range []metricAggregation{"", metricAggregationSum} {
			for _, optional := range []bool{false, true} {
				t.Run(metricType.String()+"/aggregation="+string(aggregation)+"/optional="+strconv.FormatBool(optional), func(t *testing.T) {
					registry := NewMappingRegistry()
					mapping, err := NewMappingFromConfig(MappingConfig{
						CustomMetrics: []CustomMetric{{
							AttributeKey: "latency",
							Spec:         mustSpec(t, "latency"),
							Aggregation:  aggregation,
							Optional:     optional,
						}},
					})
					if err != nil {
						t.Fatal(err)
					}
					if err := registry.Register(DefaultEngineType, mapping); err != nil {
						t.Fatal(err)
					}
					extractor, err := NewCoreMetricsExtractor(registry, "")
					if err != nil {
						t.Fatal(err)
					}

					parser := expfmt.NewTextParser(model.LegacyValidation)
					families, err := parser.TextToMetricFamilies(strings.NewReader(
						"# TYPE latency " + strings.ToLower(metricType.String()) + "\nlatency_sum 12.5\nlatency_count 2\n"))
					if err != nil {
						t.Fatal(err)
					}
					ep := fwkdl.NewEndpoint(nil, nil)
					input := fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: families, Endpoint: ep}
					for _, seeded := range []bool{false, true} {
						if seeded {
							ep.GetAttributes().Put(attrmetrics.ScalarMetricDataKey("latency"), attrmetrics.ScalarMetricValue(7))
						}
						err := extractor.Extract(t.Context(), input)
						if optional {
							if err != nil {
								t.Fatalf("optional metric: %v", err)
							}
						} else if err == nil || !strings.Contains(err.Error(), "unsupported metric type "+metricType.String()+" for \"latency\"") {
							t.Errorf("expected unsupported metric type error, got %v", err)
						}
						if seeded {
							assertScalarMetric(t, ep, "latency", 7)
						} else {
							assertNoScalarMetric(t, ep, "latency")
						}
					}
				})
			}
		}
	}
}

func TestCacheConfigEffectiveAttentionBlockSize(t *testing.T) {
	registry := NewMappingRegistry()
	mapping, err := NewMappingFromConfig(MappingConfig{
		CacheInfo: defaultCacheInfoMetric,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := registry.Register(DefaultEngineType, mapping); err != nil {
		t.Fatal(err)
	}
	extractor, err := NewCoreMetricsExtractor(registry, "")
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name              string
		labels            []*dto.LabelPair
		wantBlockSize     int
		wantEffectiveSize int
		wantEffective     int
	}{
		{
			name: "dcp_effective_attention_block_size",
			labels: []*dto.LabelPair{
				{Name: new("block_size"), Value: new("64")},
				{Name: new("effective_attention_block_size"), Value: new("256")},
				{Name: new("num_gpu_blocks"), Value: new("1024")},
			},
			wantBlockSize:     64,
			wantEffectiveSize: 256,
			wantEffective:     256,
		},
		{
			name: "effective_none_falls_back_to_block_size",
			labels: []*dto.LabelPair{
				{Name: new("block_size"), Value: new("64")},
				{Name: new("effective_attention_block_size"), Value: new("None")},
				{Name: new("num_gpu_blocks"), Value: new("1024")},
			},
			wantBlockSize:     64,
			wantEffectiveSize: 0,
			wantEffective:     64,
		},
		{
			name: "effective_omitted_falls_back_to_block_size",
			labels: []*dto.LabelPair{
				{Name: new("block_size"), Value: new("32")},
				{Name: new("num_gpu_blocks"), Value: new("512")},
			},
			wantBlockSize:     32,
			wantEffectiveSize: 0,
			wantEffective:     32,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ep := fwkdl.NewEndpoint(nil, nil)
			families := sourcemetrics.PrometheusMetricMap{
				defaultCacheInfoMetric: {
					Name: new(defaultCacheInfoMetric),
					Type: dto.MetricType_GAUGE.Enum(),
					Metric: []*dto.Metric{{
						Label: tc.labels,
						Gauge: &dto.Gauge{Value: new(1.0)},
					}},
				},
			}
			if err := extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload:  families,
				Endpoint: ep,
			}); err != nil {
				t.Fatalf("Extract() error: %v", err)
			}
			got := ep.GetMetrics()
			if got.CacheBlockSize != tc.wantBlockSize {
				t.Errorf("CacheBlockSize = %d, want %d", got.CacheBlockSize, tc.wantBlockSize)
			}
			if got.CacheEffectiveBlockSize != tc.wantEffectiveSize {
				t.Errorf("CacheEffectiveBlockSize = %d, want %d", got.CacheEffectiveBlockSize, tc.wantEffectiveSize)
			}
			if got.EffectiveCacheBlockSize() != tc.wantEffective {
				t.Errorf("EffectiveCacheBlockSize() = %d, want %d", got.EffectiveCacheBlockSize(), tc.wantEffective)
			}
		})
	}

	t.Run("invalid_effective_attention_block_size_returns_error", func(t *testing.T) {
		ep := fwkdl.NewEndpoint(nil, nil)
		families := sourcemetrics.PrometheusMetricMap{
			defaultCacheInfoMetric: {
				Name: new(defaultCacheInfoMetric),
				Type: dto.MetricType_GAUGE.Enum(),
				Metric: []*dto.Metric{{
					Label: []*dto.LabelPair{
						{Name: new("block_size"), Value: new("64")},
						{Name: new("effective_attention_block_size"), Value: new("not-a-number")},
					},
					Gauge: &dto.Gauge{Value: new(1.0)},
				}},
			},
		}
		err := extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload:  families,
			Endpoint: ep,
		})
		if err == nil {
			t.Fatal("expected parse error for invalid effective_attention_block_size")
		}
		if got := ep.GetMetrics().CacheEffectiveBlockSize; got != 0 {
			t.Errorf("CacheEffectiveBlockSize = %d, want 0", got)
		}
	})

	t.Run("subsequent_scrape_without_effective_resets_field", func(t *testing.T) {
		ep := fwkdl.NewEndpoint(nil, nil)
		withEffective := sourcemetrics.PrometheusMetricMap{
			defaultCacheInfoMetric: {
				Name: new(defaultCacheInfoMetric),
				Type: dto.MetricType_GAUGE.Enum(),
				Metric: []*dto.Metric{{
					Label: []*dto.LabelPair{
						{Name: new("block_size"), Value: new("64")},
						{Name: new("effective_attention_block_size"), Value: new("256")},
					},
					Gauge: &dto.Gauge{Value: new(1.0)},
				}},
			},
		}
		if err := extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload:  withEffective,
			Endpoint: ep,
		}); err != nil {
			t.Fatalf("first Extract() error: %v", err)
		}
		withoutEffective := sourcemetrics.PrometheusMetricMap{
			defaultCacheInfoMetric: {
				Name: new(defaultCacheInfoMetric),
				Type: dto.MetricType_GAUGE.Enum(),
				Metric: []*dto.Metric{{
					Label: []*dto.LabelPair{
						{Name: new("block_size"), Value: new("64")},
					},
					Gauge: &dto.Gauge{Value: new(1.0)},
				}},
			},
		}
		if err := extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload:  withoutEffective,
			Endpoint: ep,
		}); err != nil {
			t.Fatalf("second Extract() error: %v", err)
		}
		if got := ep.GetMetrics().CacheEffectiveBlockSize; got != 0 {
			t.Errorf("CacheEffectiveBlockSize = %d, want 0 after label disappears", got)
		}
	})
}
