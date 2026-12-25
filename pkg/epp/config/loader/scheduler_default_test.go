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

package loader

import (
	"math"
	"testing"
	"time"

	"github.com/google/uuid"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/endpointhealth"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/endpointattribute"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// TestScheduleDefaultProfileFilterWithPrefixAffinity runs the default scheduling
// profile end to end, built from the real default config: the endpoint health
// filter and the utilization detector filter candidates before the queue, KV
// cache, and prefix cache scorers run with the default weights. It pins the
// interaction between the filters and prefix affinity, which the per-plugin
// tests do not cover, and fails if a default weight changes or a filter is
// missing.
func TestScheduleDefaultProfileFilterWithPrefixAffinity(t *testing.T) {
	registerTestPlugins(t)
	// The config-loading tests register a mock saturation detector and only some
	// of the default scorers. Register the real factories the default config
	// names so the test exercises the shipped plugins.
	fwkplugin.Register(endpointhealth.EndpointHealthFilterType, fwkplugin.StabilityBeta, endpointhealth.Factory)
	fwkplugin.Register(utilization.UtilizationDetectorType, fwkplugin.StabilityStable, utilization.UtilizationDetectorFactory)
	fwkplugin.Register(endpointattribute.EndpointAttributeScorerType, fwkplugin.StabilityBeta, endpointattribute.EndpointAttributeScorerFactory)

	logger := logging.NewTestLogger()
	rawConfig, _, err := LoadRawConfig(nil, logger)
	require.NoError(t, err)
	cfg, err := InstantiateAndConfigure(rawConfig, testutils.NewTestHandle(t.Context()), logger)
	require.NoError(t, err)
	scheduler := scheduling.NewSchedulerWithConfig(cfg.SchedulerConfig)

	type endpointSpec struct {
		name       string
		queue      int
		kvCache    float64
		prefixFull bool
		pollsFail  bool
	}

	tests := []struct {
		name       string
		endpoints  []endpointSpec
		wantPicked string
		wantScores map[string]float64
	}{
		{
			// The full prefix match scores 3.0 and outweighs the queue advantage
			// (weight 2.0) of the idle endpoint while the queue is below the
			// default threshold of 5.
			name: "full prefix match wins below the queue threshold",
			endpoints: []endpointSpec{
				{name: "pod1", queue: 4, kvCache: 0.1, prefixFull: true},
				{name: "pod2", queue: 0, kvCache: 0.1},
			},
			wantPicked: "pod1",
			wantScores: map[string]float64{"pod1": 4.8, "pod2": 3.8},
		},
		{
			// pod1 is removed before scoring, so the queue scorer normalizes over
			// pod2 (queue 0) and pod3 (queue 2) only: pod3 scores 0, not the 0.6
			// it would score if the filtered endpoint still set the range.
			name: "at the queue threshold the prefix match is filtered before scoring",
			endpoints: []endpointSpec{
				{name: "pod1", queue: 5, kvCache: 0.1, prefixFull: true},
				{name: "pod2", queue: 0, kvCache: 0.1},
				{name: "pod3", queue: 2, kvCache: 0.1},
			},
			wantPicked: "pod2",
			wantScores: map[string]float64{"pod2": 3.8, "pod3": 1.8},
		},
		{
			// The default poll source is the metrics source of the same config, so
			// an endpoint whose scrapes fail is removed before scoring.
			name: "failing_metric_polls_filter_the_endpoint",
			endpoints: []endpointSpec{
				{name: "pod1", queue: 0, kvCache: 0.1, prefixFull: true, pollsFail: true},
				{name: "pod2", queue: 0, kvCache: 0.1},
			},
			wantPicked: "pod2",
			wantScores: map[string]float64{"pod2": 3.8},
		},
		{
			// Every endpoint is at or over the threshold, so the filter fails open
			// and all of them are scored and ranked as usual.
			name: "all endpoints over the threshold are kept and scored",
			endpoints: []endpointSpec{
				{name: "pod1", queue: 5, kvCache: 0.1, prefixFull: true},
				{name: "pod2", queue: 6, kvCache: 0.1},
			},
			wantPicked: "pod1",
			wantScores: map[string]float64{"pod1": 6.8, "pod2": 1.8},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			scrapedAt := time.Now()
			endpoints := make([]fwksched.Endpoint, 0, len(test.endpoints))
			for _, spec := range test.endpoints {
				endpoint := fwksched.NewEndpoint(
					&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: spec.name}},
					scrapedMetrics(&fwkdl.Metrics{
						WaitingQueueSize:    spec.queue,
						KVCacheUsagePercent: spec.kvCache,
						UpdateTime:          scrapedAt,
					}), nil)
				// The default load scorers read the attributes core-metrics-extractor
				// publishes alongside Metrics.
				endpoint.Put(attrmetrics.ScalarMetricDataKey(extractormetrics.WaitingQueueSizeKey),
					attrmetrics.ScalarMetricValue(float64(spec.queue)))
				endpoint.Put(attrmetrics.ScalarMetricDataKey(extractormetrics.KVCacheUsagePercentKey),
					attrmetrics.ScalarMetricValue(spec.kvCache))
				matchedBlocks := 0
				if spec.prefixFull {
					matchedBlocks = 10
				}
				endpoint.Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(matchedBlocks, 10, 1))
				if spec.pollsFail {
					endpoint.Put(fwkdl.PollStatusDataKey(sourcemetrics.MetricsDataSourceType),
						&fwkdl.PollStatus{ConsecutiveFailures: 3, FailingSince: scrapedAt.Add(-10 * time.Second)})
				}
				endpoints = append(endpoints, endpoint)
			}

			result, err := scheduler.Schedule(t.Context(), &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "any-model",
			}, endpoints)
			require.NoError(t, err)

			profileResult := result.ProfileResults["default"]
			require.NotNil(t, profileResult)
			require.Len(t, profileResult.TargetEndpoints, 1)
			assert.Equal(t, test.wantPicked, profileResult.TargetEndpoints[0].GetMetadata().ID.Name)

			gotScores := make(map[string]float64, len(profileResult.ScoredCandidates))
			for _, candidate := range profileResult.ScoredCandidates {
				gotScores[candidate.GetMetadata().ID.Name] = candidate.Score
			}
			require.Len(t, gotScores, len(test.wantScores))
			for name, want := range test.wantScores {
				assert.InDelta(t, want, gotScores[name], 1e-9, "score of %s", name)
			}
		})
	}
}

// TestScheduleDefaultProfileIgnoresMetricMissingFromLatestScrape runs the
// default scheduling profile on endpoints scraped by core-metrics-extractor. A
// load metric that the latest scrape of pod1 lacks must not be scored on the
// value of the previous one.
func TestScheduleDefaultProfileIgnoresMetricMissingFromLatestScrape(t *testing.T) {
	registerTestPlugins(t)
	fwkplugin.Register(endpointhealth.EndpointHealthFilterType, fwkplugin.StabilityBeta, endpointhealth.Factory)
	fwkplugin.Register(utilization.UtilizationDetectorType, fwkplugin.StabilityStable, utilization.UtilizationDetectorFactory)
	fwkplugin.Register(endpointattribute.EndpointAttributeScorerType, fwkplugin.StabilityBeta, endpointattribute.EndpointAttributeScorerFactory)

	logger := logging.NewTestLogger()
	rawConfig, _, err := LoadRawConfig(nil, logger)
	require.NoError(t, err)
	cfg, err := InstantiateAndConfigure(rawConfig, testutils.NewTestHandle(t.Context()), logger)
	require.NoError(t, err)
	scheduler := scheduling.NewSchedulerWithConfig(cfg.SchedulerConfig)

	rawExtractor, err := extractormetrics.CoreMetricsExtractorFactory(extractormetrics.MetricsExtractorType, nil, nil)
	require.NoError(t, err)
	extractor, ok := rawExtractor.(*extractormetrics.Extractor)
	require.True(t, ok)

	scrape := func(ep fwkdl.Endpoint, at time.Time, waiting, kvCache float64) error {
		payload := sourcemetrics.PrometheusMetricMap{}
		for name, value := range map[string]float64{
			"vllm:num_requests_waiting": waiting,
			"vllm:num_requests_running": 1,
			"vllm:kv_cache_usage_perc":  kvCache,
		} {
			payload[name] = &dto.MetricFamily{
				Type:   dto.MetricType_GAUGE.Enum(),
				Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(value)}}},
			}
		}
		return extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: payload, Endpoint: ep, ScrapeTime: at,
		})
	}
	newEndpoint := func(name string) *fwkdl.ModelServer {
		return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:     k8stypes.NamespacedName{Name: name},
			Labels: map[string]string{extractormetrics.DefaultEngineTypeLabelKey: "vllm"},
		}, nil)
	}

	tests := []struct {
		name          string
		latestWaiting float64
		latestKVCache float64
	}{
		{name: "waiting_queue", latestWaiting: math.NaN(), latestKVCache: 0},
		{name: "kv_cache_usage", latestWaiting: 0, latestKVCache: math.NaN()},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			first := time.Now()
			latest := first.Add(50 * time.Millisecond)
			pod1, pod2 := newEndpoint("pod1"), newEndpoint("pod2")
			require.NoError(t, scrape(pod1, first, 0, 0))
			require.Error(t, scrape(pod1, latest, test.latestWaiting, test.latestKVCache))
			require.NoError(t, scrape(pod2, latest, 0, 0.2))

			result, err := scheduler.Schedule(t.Context(), &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "any-model",
			}, []fwksched.Endpoint{
				fwksched.NewEndpointFromSnapshot(pod1.GetMetadata(), pod1.GetMetrics(), pod1.GetAttributes()),
				fwksched.NewEndpointFromSnapshot(pod2.GetMetadata(), pod2.GetMetrics(), pod2.GetAttributes()),
			})
			require.NoError(t, err)

			profileResult := result.ProfileResults["default"]
			require.NotNil(t, profileResult)
			require.Len(t, profileResult.TargetEndpoints, 1)
			assert.Equal(t, "pod2", profileResult.TargetEndpoints[0].GetMetadata().ID.Name)
			scores := make(map[string]float64, len(profileResult.ScoredCandidates))
			for _, candidate := range profileResult.ScoredCandidates {
				scores[candidate.GetMetadata().ID.Name] = candidate.Score
			}
			assert.InDelta(t, 2.0, scores["pod1"], 1e-9, "only the reported metric counts")
			assert.InDelta(t, 3.6, scores["pod2"], 1e-9)
		})
	}
}

// scrapedMetrics returns m as a scrape at m.UpdateTime that reported the queue, running requests and KV cache usage.
func scrapedMetrics(m *fwkdl.Metrics) *fwkdl.Metrics {
	samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", m.UpdateTime, 0)
	samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, float64(m.WaitingQueueSize))
	samples.Observe(fwkdl.ScalarFieldRunningRequestsSize, float64(m.RunningRequestsSize))
	samples.Observe(fwkdl.ScalarFieldKVCacheUsagePercent, m.KVCacheUsagePercent)
	m.ScalarSamples = samples.Result()
	return m
}
