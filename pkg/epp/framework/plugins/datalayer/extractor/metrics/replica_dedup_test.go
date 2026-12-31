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
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"testing"

	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

func TestAggregateSeriesReplicaDedup(t *testing.T) {
	spec, err := parseStringToSpec(`sglang:num_queue_reqs{priority=""}`)
	require.NoError(t, err)

	tests := []struct {
		name            string
		agg             aggregation
		rank            rankFilter
		dedupShardLabel string
		series          []*dto.Metric
		want            float64
	}{
		{
			name:            "dp_attention_whole_pod_sums_distinct_dp_shards_once",
			agg:             aggregateSum,
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"model_name": "m", "priority": "", "dp_rank": "0", "tp_rank": "0"}, 5, 0),
				makeMetric(map[string]string{"model_name": "m", "priority": "", "dp_rank": "0", "tp_rank": "1"}, 5, 0),
				makeMetric(map[string]string{"model_name": "m", "priority": "", "dp_rank": "1", "tp_rank": "2"}, 9, 0),
				makeMetric(map[string]string{"model_name": "m", "priority": "", "dp_rank": "1", "tp_rank": "3"}, 9, 0),
			},
			want: 14,
		},
		{
			name:            "dp_attention_rank1_preserves_nonzero_tp_rank",
			agg:             aggregateSum,
			rank:            rankFilter{label: "dp_rank", value: "1"},
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"model_name": "m", "priority": "", "dp_rank": "0", "tp_rank": "0"}, 5, 0),
				makeMetric(map[string]string{"model_name": "m", "priority": "", "dp_rank": "1", "tp_rank": "2"}, 9, 0),
				makeMetric(map[string]string{"model_name": "m", "priority": "", "dp_rank": "1", "tp_rank": "3"}, 9, 0),
			},
			want: 9,
		},
		{
			name:            "pp_rank_takes_priority_over_tp_rank",
			agg:             aggregateSum,
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "pp_rank": "1", "tp_rank": "0"}, 0, 0),
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "pp_rank": "0", "tp_rank": "1"}, 7, 0),
			},
			want: 7,
		},
		{
			name:            "tp_rank_breaks_tie_when_pp_rank_equal",
			agg:             aggregateSum,
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"dp_rank": "0", "pp_rank": "0", "tp_rank": "3", "moe_ep_rank": "0"}, 99, 0),
				makeMetric(map[string]string{"dp_rank": "0", "pp_rank": "0", "tp_rank": "1", "moe_ep_rank": "2"}, 11, 0),
			},
			want: 11,
		},
		{
			name:            "moe_ep_rank_breaks_tie_when_pp_and_tp_equal",
			agg:             aggregateSum,
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"dp_rank": "0", "pp_rank": "0", "tp_rank": "0", "moe_ep_rank": "2"}, 88, 0),
				makeMetric(map[string]string{"dp_rank": "0", "pp_rank": "0", "tp_rank": "0", "moe_ep_rank": "1"}, 13, 0),
			},
			want: 13,
		},
		{
			name:            "multi_digit_numeric_rank_beats_lexicographic",
			agg:             aggregateSum,
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "10"}, 99, 0),
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "2"}, 14, 0),
			},
			want: 14,
		},
		{
			name:            "negative_and_malformed_ranks_never_beat_zero",
			agg:             aggregateSum,
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "-1"}, 999, 0),
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "bad"}, 888, 0),
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "0"}, 6, 0),
			},
			want: 6,
		},
		{
			name:            "distinct_non_replica_labels_remain_summed",
			agg:             aggregateSum,
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"model_name": "a", "dp_rank": "0", "tp_rank": "0"}, 4, 0),
				makeMetric(map[string]string{"model_name": "a", "dp_rank": "0", "tp_rank": "1"}, 4, 0),
				makeMetric(map[string]string{"model_name": "b", "dp_rank": "0", "tp_rank": "0"}, 9, 0),
				makeMetric(map[string]string{"model_name": "b", "dp_rank": "0", "tp_rank": "1"}, 9, 0),
			},
			want: 13,
		},
		{
			name:            "aggregate_max_never_collapses_higher_rank_extreme",
			agg:             aggregateMax,
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "0"}, 0.40, 0),
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "1"}, 0.85, 0),
			},
			want: 0.85,
		},
		{
			name:            "unlabeled_attention_dp_shards_without_dp_rank_remain_summed",
			agg:             aggregateSum,
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"model_name": "m", "tp_rank": "0", "moe_ep_rank": "0"}, 5, 0),
				makeMetric(map[string]string{"model_name": "m", "tp_rank": "1", "moe_ep_rank": "1"}, 12, 0),
				makeMetric(map[string]string{"model_name": "m", "tp_rank": "2", "moe_ep_rank": "2"}, 8, 0),
				makeMetric(map[string]string{"model_name": "m", "tp_rank": "3", "moe_ep_rank": "3"}, 15, 0),
			},
			want: 40,
		},
		{
			name:            "unmatched_priority_series_does_not_trigger_dedup",
			agg:             aggregateSum,
			dedupShardLabel: "dp_rank",
			series: []*dto.Metric{
				makeMetric(map[string]string{"model_name": "m", "priority": "1", "dp_rank": "0", "tp_rank": "0"}, 99, 0),
				makeMetric(map[string]string{"model_name": "m", "priority": "", "tp_rank": "0"}, 5, 0),
				makeMetric(map[string]string{"model_name": "m", "priority": "", "tp_rank": "1"}, 12, 0),
			},
			want: 17,
		},
		{
			name:            "disabled_dedup_sums_all_series",
			agg:             aggregateSum,
			dedupShardLabel: "",
			series: []*dto.Metric{
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "0"}, 6, 0),
				makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "1"}, 6, 0),
			},
			want: 12,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fams := sourcemetrics.PrometheusMetricMap{
				"sglang:num_queue_reqs": makeMetricFamily("sglang:num_queue_reqs", tt.series...),
			}
			got, aggErr := spec.aggregateSeries(fams, tt.agg, tt.rank, tt.dedupShardLabel)
			require.NoError(t, aggErr)
			assert.InDelta(t, tt.want, got, 1e-9)
		})
	}
}

func TestAggregateSeriesReplicaDedupNonFiniteErrors(t *testing.T) {
	spec, err := parseStringToSpec(`sglang:num_queue_reqs{priority=""}`)
	require.NoError(t, err)
	fams := sourcemetrics.PrometheusMetricMap{
		"sglang:num_queue_reqs": makeMetricFamily("sglang:num_queue_reqs",
			makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "0"}, 4, 0),
			makeMetric(map[string]string{"model_name": "m", "dp_rank": "0", "tp_rank": "1"}, math.NaN(), 0),
		),
	}

	for _, agg := range []struct {
		name string
		agg  aggregation
	}{
		{name: "sum", agg: aggregateSum},
		{name: "max", agg: aggregateMax},
	} {
		t.Run(agg.name, func(t *testing.T) {
			_, aggErr := spec.aggregateSeries(fams, agg.agg, rankFilter{}, "dp_rank")
			require.Error(t, aggErr)
		})
	}
}

func TestAggregateSeriesSingleReplicaZeroAllocs(t *testing.T) {
	spec, err := parseStringToSpec(`sglang:num_queue_reqs{priority=""}`)
	require.NoError(t, err)
	fams := sourcemetrics.PrometheusMetricMap{
		"sglang:num_queue_reqs": makeMetricFamily("sglang:num_queue_reqs",
			makeMetric(map[string]string{"model_name": "m", "priority": "", "dp_rank": "0", "pp_rank": "0", "tp_rank": "0", "moe_ep_rank": "0"}, 8, 0),
			makeMetric(map[string]string{"model_name": "m", "priority": "10", "dp_rank": "0", "pp_rank": "0", "tp_rank": "0", "moe_ep_rank": "0"}, 3, 0),
		),
	}

	got, err := spec.aggregateSeries(fams, aggregateSum, rankFilter{}, "dp_rank")
	require.NoError(t, err)
	assert.Equal(t, 8.0, got)

	allocs := testing.AllocsPerRun(100, func() {
		v, aErr := spec.aggregateSeries(fams, aggregateSum, rankFilter{}, "dp_rank")
		if aErr != nil || v != 8 {
			t.Fatalf("unexpected result: v=%v err=%v", v, aErr)
		}
	})
	assert.Zero(t, allocs, "single matching series with replica labels should not allocate")
}

func TestSGLangAllSchedulersReplicaDedupEndToEnd(t *testing.T) {
	// Representative SGLang --enable-metrics-for-all-schedulers exposition
	// covering DP=2 x TP=2 x PP=2. pp_rank="1" precedes pp_rank="0" so the test
	// verifies order-independent stage-0 selection; token_usage places its
	// maximum on a higher tp_rank; hicache_l1_l2_transfer_bytes_total verifies
	// that customMetrics aggregation:sum continues to sum every series.
	const exposition = `
# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{dp_rank="0",engine_type="unified",model_name="m",moe_ep_rank="0",pp_rank="1",priority="",tp_rank="0"} 0.0
sglang:num_queue_reqs{dp_rank="0",engine_type="unified",model_name="m",moe_ep_rank="1",pp_rank="0",priority="",tp_rank="1"} 6.0
sglang:num_queue_reqs{dp_rank="0",engine_type="unified",model_name="m",moe_ep_rank="0",pp_rank="0",priority="",tp_rank="0"} 6.0
sglang:num_queue_reqs{dp_rank="0",engine_type="unified",model_name="m",moe_ep_rank="0",pp_rank="0",priority="0",tp_rank="0"} 6.0
sglang:num_queue_reqs{dp_rank="1",engine_type="unified",model_name="m",moe_ep_rank="2",pp_rank="1",priority="",tp_rank="2"} 0.0
sglang:num_queue_reqs{dp_rank="1",engine_type="unified",model_name="m",moe_ep_rank="3",pp_rank="0",priority="",tp_rank="3"} 10.0
sglang:num_queue_reqs{dp_rank="1",engine_type="unified",model_name="m",moe_ep_rank="2",pp_rank="0",priority="",tp_rank="2"} 10.0
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{dp_rank="0",engine_type="unified",model_name="m",moe_ep_rank="0",pp_rank="1",priority="",tp_rank="0"} 4.0
sglang:num_running_reqs{dp_rank="0",engine_type="unified",model_name="m",moe_ep_rank="1",pp_rank="0",priority="",tp_rank="1"} 4.0
sglang:num_running_reqs{dp_rank="0",engine_type="unified",model_name="m",moe_ep_rank="0",pp_rank="0",priority="",tp_rank="0"} 4.0
sglang:num_running_reqs{dp_rank="1",engine_type="unified",model_name="m",moe_ep_rank="3",pp_rank="0",priority="",tp_rank="3"} 7.0
sglang:num_running_reqs{dp_rank="1",engine_type="unified",model_name="m",moe_ep_rank="2",pp_rank="0",priority="",tp_rank="2"} 7.0
# TYPE sglang:token_usage gauge
sglang:token_usage{dp_rank="0",engine_type="unified",model_name="m",pp_rank="0",tp_rank="0"} 0.30
sglang:token_usage{dp_rank="0",engine_type="unified",model_name="m",pp_rank="0",tp_rank="1"} 0.45
sglang:token_usage{dp_rank="1",engine_type="unified",model_name="m",pp_rank="0",tp_rank="2"} 0.50
sglang:token_usage{dp_rank="1",engine_type="unified",model_name="m",pp_rank="0",tp_rank="3"} 0.75
# TYPE sglang:page_size gauge
sglang:page_size{dp_rank="0",engine_type="unified",model_name="m",pp_rank="0",tp_rank="0"} 64.0
sglang:page_size{dp_rank="1",engine_type="unified",model_name="m",pp_rank="0",tp_rank="2"} 64.0
# TYPE sglang:num_pages gauge
sglang:num_pages{dp_rank="0",engine_type="unified",model_name="m",pp_rank="0",tp_rank="0"} 4096.0
sglang:num_pages{dp_rank="1",engine_type="unified",model_name="m",pp_rank="0",tp_rank="2"} 4096.0
# TYPE sglang:hicache_host_total_tokens gauge
sglang:hicache_host_total_tokens{dp_rank="0",engine_type="unified",model_name="m",tp_rank="0"} 300000.0
sglang:hicache_host_total_tokens{dp_rank="1",engine_type="unified",model_name="m",tp_rank="3"} 400001.0
# TYPE sglang:hicache_l1_l2_transfer_bytes_total counter
sglang:hicache_l1_l2_transfer_bytes_total{dp_rank="0",engine_type="unified",model_name="m",pp_rank="0",tp_rank="0"} 100.0
sglang:hicache_l1_l2_transfer_bytes_total{dp_rank="0",engine_type="unified",model_name="m",pp_rank="0",tp_rank="1"} 250.0
sglang:hicache_l1_l2_transfer_bytes_total{dp_rank="1",engine_type="unified",model_name="m",pp_rank="0",tp_rank="2"} 300.0
sglang:hicache_l1_l2_transfer_bytes_total{dp_rank="1",engine_type="unified",model_name="m",pp_rank="0",tp_rank="3"} 450.0
`

	parser := expfmt.NewTextParser(model.LegacyValidation)
	families, err := parser.TextToMetricFamilies(strings.NewReader(exposition))
	require.NoError(t, err)

	t.Run("built_in_sglang_dedups_dp_labeled_replicas_and_keeps_max_extremes", func(t *testing.T) {
		params := json.NewDecoder(strings.NewReader(`{"defaultEngine": "sglang"}`))
		plugin, pErr := CoreMetricsExtractorFactory("test-sglang-dedup", params, nil)
		require.NoError(t, pErr)
		ext, ok := plugin.(*Extractor)
		require.True(t, ok)

		wholePod := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, fwkdl.NewMetrics())
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Endpoint: wholePod,
			Payload:  families,
		}))
		assert.Equal(t, 16, wholePod.GetMetrics().WaitingQueueSize)
		assert.Equal(t, 11, wholePod.GetMetrics().RunningRequestsSize)
		assert.InDelta(t, 0.75, wholePod.GetMetrics().KVCacheUsagePercent, 1e-9)
		assert.Equal(t, 4096, wholePod.GetMetrics().CacheNumBlocks)
		assert.Equal(t, 400001, wholePod.GetMetrics().KvCacheMaxTokenCapacity)

		rank1 := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{RankIndex: 1, RankByHeader: true}, fwkdl.NewMetrics())
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Endpoint: rank1,
			Payload:  families,
		}))
		assert.Equal(t, 10, rank1.GetMetrics().WaitingQueueSize)
		assert.Equal(t, 7, rank1.GetMetrics().RunningRequestsSize)
		assert.InDelta(t, 0.75, rank1.GetMetrics().KVCacheUsagePercent, 1e-9)
		assert.Equal(t, 400001, rank1.GetMetrics().KvCacheMaxTokenCapacity)
	})

	t.Run("built_in_sglang_preserves_unlabeled_attention_dp_shards", func(t *testing.T) {
		// Attention-DP build omitting dp_rank (sgl-project/sglang#47409): built-in
		// sglang requires dp_rank for dedup so all 4 distinct shards sum to 40.
		const attnDPNoLabel = `
# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{engine_type="unified",model_name="m",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 5.0
sglang:num_queue_reqs{engine_type="unified",model_name="m",moe_ep_rank="1",pp_rank="0",tp_rank="1"} 12.0
sglang:num_queue_reqs{engine_type="unified",model_name="m",moe_ep_rank="2",pp_rank="0",tp_rank="2"} 8.0
sglang:num_queue_reqs{engine_type="unified",model_name="m",moe_ep_rank="3",pp_rank="0",tp_rank="3"} 15.0
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{engine_type="unified",model_name="m",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 2.0
sglang:num_running_reqs{engine_type="unified",model_name="m",moe_ep_rank="1",pp_rank="0",tp_rank="1"} 3.0
# TYPE sglang:token_usage gauge
sglang:token_usage{engine_type="unified",model_name="m",tp_rank="0"} 0.20
sglang:token_usage{engine_type="unified",model_name="m",tp_rank="1"} 0.65
# TYPE sglang:page_size gauge
sglang:page_size{engine_type="unified",model_name="m",tp_rank="0"} 64.0
# TYPE sglang:num_pages gauge
sglang:num_pages{engine_type="unified",model_name="m",tp_rank="0"} 4096.0
`
		noDPFams, parseErr := parser.TextToMetricFamilies(strings.NewReader(attnDPNoLabel))
		require.NoError(t, parseErr)

		plugin, pErr := CoreMetricsExtractorFactory("test-sglang-attn-dp", json.NewDecoder(strings.NewReader(`{"defaultEngine": "sglang"}`)), nil)
		require.NoError(t, pErr)
		ext, ok := plugin.(*Extractor)
		require.True(t, ok)

		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, fwkdl.NewMetrics())
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Endpoint: ep,
			Payload:  noDPFams,
		}))
		assert.Equal(t, 40, ep.GetMetrics().WaitingQueueSize)
		assert.Equal(t, 5, ep.GetMetrics().RunningRequestsSize)
		assert.InDelta(t, 0.65, ep.GetMetrics().KVCacheUsagePercent, 1e-9)
	})

	t.Run("custom_metrics_sum_still_adds_every_matching_series", func(t *testing.T) {
		mapping, mErr := NewMappingFromConfig(MappingConfig{
			Queue:         `sglang:num_queue_reqs{priority=""}`,
			Running:       `sglang:num_running_reqs{priority=""}`,
			KVUsage:       "sglang:token_usage",
			RankLabel:     "dp_rank",
			dedupReplicas: true,
			CustomMetrics: []CustomMetric{
				{
					AttributeKey: "hicache_transfer_bytes",
					Spec:         &Spec{Name: "sglang:hicache_l1_l2_transfer_bytes_total"},
					Aggregation:  metricAggregationSum,
				},
			},
		})
		require.NoError(t, mErr)
		reg := NewMappingRegistry()
		require.NoError(t, reg.Register(DefaultEngineType, mapping))
		ext, eErr := NewCoreMetricsExtractor(reg, DefaultEngineTypeLabelKey)
		require.NoError(t, eErr)

		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, fwkdl.NewMetrics())
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Endpoint: ep,
			Payload:  families,
		}))
		assert.Equal(t, 16, ep.GetMetrics().WaitingQueueSize)
		rawAttr, found := ep.GetAttributes().Get(attrmetrics.ScalarMetricDataKey("hicache_transfer_bytes"))
		require.True(t, found)
		assert.Equal(t, attrmetrics.ScalarMetricValue(1100), rawAttr)
	})
}

func BenchmarkAggregateSeriesReplicaDedup(b *testing.B) {
	spec, err := parseStringToSpec(`sglang:num_queue_reqs{priority=""}`)
	if err != nil {
		b.Fatal(err)
	}

	singleFams := sourcemetrics.PrometheusMetricMap{
		"sglang:num_queue_reqs": makeMetricFamily("sglang:num_queue_reqs",
			makeMetric(map[string]string{"dp_rank": "0", "engine_type": "unified", "model_name": "m", "pp_rank": "0", "tp_rank": "0", "moe_ep_rank": "0", "priority": ""}, 6, 0),
		),
	}
	b.Run("single_replica", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, aErr := spec.aggregateSeries(singleFams, aggregateSum, rankFilter{}, "dp_rank"); aErr != nil {
				b.Fatal(aErr)
			}
		}
	})

	dp2tp4Series := make([]*dto.Metric, 0, 8)
	for dp := range 2 {
		for localTP := range 4 {
			tp := dp*4 + localTP
			dp2tp4Series = append(dp2tp4Series, makeMetric(map[string]string{
				"dp_rank": strconv.Itoa(dp), "engine_type": "unified", "model_name": "m", "pp_rank": "0", "tp_rank": strconv.Itoa(tp), "priority": "",
			}, float64(5+dp*3), 0))
		}
	}
	dp2tp4Fams := sourcemetrics.PrometheusMetricMap{
		"sglang:num_queue_reqs": makeMetricFamily("sglang:num_queue_reqs", dp2tp4Series...),
	}
	b.Run("dp2_tp4_all_schedulers", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, aErr := spec.aggregateSeries(dp2tp4Fams, aggregateSum, rankFilter{}, "dp_rank"); aErr != nil {
				b.Fatal(aErr)
			}
		}
	})
}
