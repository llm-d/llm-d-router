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

package tokenload

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"strings"
	"testing"
	"time"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/log/zap"
)

func TestKVCapacityConfigWiring(t *testing.T) {
	plugin, err := TokenLoadScorerFactory("load", json.NewDecoder(strings.NewReader(
		`{"kvCapacityShadow":{"reservedBlocks":1,"applyToRouting":true,"coldRerouteUsePredictedTTFT":true}}`)), nil)
	require.NoError(t, err)
	scorer := plugin.(*TokenLoadScorer)
	require.True(t, scorer.kvCapacityShadow.ApplyToRouting)
	require.True(t, scorer.kvCapacityShadow.ColdRerouteUsePredictedTTFT)
	require.Contains(t, scorer.Consumes().Required, tokenproducer.TokenizedPromptDataKey)
	for _, field := range []fwkdl.ScalarField{
		fwkdl.ScalarFieldKVCacheUsagePercent,
		fwkdl.ScalarFieldRunningRequestsSize,
		fwkdl.ScalarFieldWaitingQueueSize,
	} {
		require.Contains(t, scorer.Consumes().Required, attrmetrics.ScalarSampleDataKey(field))
	}
	for _, field := range []string{
		`"usageThreshold":0.8`, `"includePendingKV":true`,
		`"useActiveBlockShadow":true`, `"prefixMatchInfoProducerName":"precise"`,
		`"coldRerouteMaxAgeSeconds":15`, `"prefillThroughputTokensPerSecond":15928`,
		`"coldReroutePrefillModel":{"uncachedSeconds":1}`,
	} {
		_, err := TokenLoadScorerFactory("load", json.NewDecoder(strings.NewReader(
			`{"kvCapacityShadow":{`+field+`}}`)), nil)
		require.ErrorContains(t, err, "unknown field")
	}
	for _, field := range []string{`"reservedBlocks":-1`, `"safetyTokens":-1`} {
		_, err := TokenLoadScorerFactory("load", json.NewDecoder(strings.NewReader(
			`{"kvCapacityShadow":{`+field+`}}`)), nil)
		require.ErrorContains(t, err, "non-negative")
	}
	plugin, err = TokenLoadScorerFactory("load", json.NewDecoder(strings.NewReader(
		`{"kvCapacityShadow":{"applyToRouting":true,"coldRerouteUsePredictedTTFT":true}}`)), nil)
	require.NoError(t, err)
	require.Contains(t, plugin.(*TokenLoadScorer).Consumes().Optional, attrlatency.LatencyPredictionInfoDataKey)
	for _, invalid := range []string{
		`"coldRerouteUsePredictedTTFT":true`,
	} {
		_, err := TokenLoadScorerFactory("load", json.NewDecoder(strings.NewReader(
			`{"kvCapacityShadow":{`+invalid+`}}`)), nil)
		require.ErrorContains(t, err, "coldRerouteUsePredictedTTFT")
	}
}

func TestKVCapacityConfigurableMetricsStaleness(t *testing.T) {
	plugin, err := TokenLoadScorerFactory("load", json.NewDecoder(strings.NewReader(
		`{"kvCapacityShadow":{"reservedBlocks":1,"applyToRouting":true,"metricsStalenessThreshold":"1s"}}`)), nil)
	require.NoError(t, err)
	s := plugin.(*TokenLoadScorer)
	ep := capacityEndpoint(s, "busy", .7, 70, 0)
	idle := capacityEndpoint(s, "idle", 0, 0, 0)
	request := testKVRequest()
	endpoints := []fwksched.Endpoint{ep, idle}

	ep.GetMetrics().UpdateTime = time.Now().Add(-500 * time.Millisecond)
	require.Equal(t, []fwksched.Endpoint{idle}, s.Filter(context.Background(), request, endpoints))
	defaultScorer := newKVCapacityScorer()
	require.Equal(t, endpoints, defaultScorer.Filter(context.Background(), request, endpoints))
	ep.GetMetrics().UpdateTime = time.Now().Add(-2 * time.Second)
	require.Equal(t, endpoints, s.Filter(context.Background(), request, endpoints))
	ep.GetMetrics().UpdateTime = time.Now().Add(time.Second)
	require.Equal(t, endpoints, s.Filter(context.Background(), request, endpoints))

	for _, value := range []string{`"0s"`, `"-1s"`, `"invalid"`} {
		_, err := TokenLoadScorerFactory("load", json.NewDecoder(strings.NewReader(
			`{"kvCapacityShadow":{"metricsStalenessThreshold":`+value+`}}`)), nil)
		require.Error(t, err)
	}
}

func TestKVCapacityNamedLatencyPredictor(t *testing.T) {
	for _, test := range []struct {
		name    string
		config  string
		wantHot bool
	}{
		{"protection", `"coldRerouteUsePredictedTTFT":true`, true},
		{"logging-only", `"logPredictedTTFT":true`, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			plugin, err := TokenLoadScorerFactory("load", json.NewDecoder(strings.NewReader(
				`{"kvCapacityShadow":{"reservedBlocks":1,"applyToRouting":true,"latencyPredictionInfoProducerName":"custom-predictor",`+test.config+`}}`)), nil)
			require.NoError(t, err)
			s := plugin.(*TokenLoadScorer)
			key := attrlatency.LatencyPredictionInfoDataKey.WithNonEmptyProducerName("custom-predictor")
			require.Contains(t, s.Consumes().Optional, key)
			require.NotContains(t, s.Consumes().Optional, attrlatency.LatencyPredictionInfoDataKey)
			hot := capacityEndpoint(s, "hot", .4, 70, 0)
			cold := capacityEndpoint(s, "cold", 0, 0, 0)
			raw, _ := hot.Get(s.uncachedRequestTokensDataKey)
			shadow := raw.(*attrconcurrency.UncachedRequestTokens).ActiveBlockShadow
			shadow.CachedBlocks = 20
			shadow.TrackedRequests = 1
			shadow.OldestReservationAt = time.Now().Add(-time.Second)
			shadow.SoleRequestMaxOutputTokens = ptrInt64(1000)
			shadow.SoleRequestFirstStreamedEvents = 1
			shadow.SoleRequestStreamedEvents = 100
			shadow.SoleRequestFirstStreamedAt = time.Now().Add(-time.Second)
			shadow.SoleRequestLastStreamedAt = time.Now()
			hot.Put(s.uncachedRequestTokensDataKey, raw)
			hot.Put(attrlatency.LatencyPredictionInfoDataKey, attrlatency.NewLatencyPredictionInfo(false, false, 0, 0, 1000, 10, 0))
			require.Equal(t, "missing", s.observeKVCapacity(hot, testKVRequest()).PredictorTTFTStatus)
			hot.Put(key, attrlatency.NewLatencyPredictionInfo(false, false, 0, 0, 2000, 10, 0))
			cold.Put(key, attrlatency.NewLatencyPredictionInfo(false, false, 0, 0, 62000, 10, 0))
			endpoints := []fwksched.Endpoint{hot, cold}
			expected := endpoints[1:]
			if test.wantHot {
				expected = endpoints
			}
			var buf bytes.Buffer
			logger := logutil.NewLogger("test", zap.WriteTo(&buf), zap.Level(zapcore.Level(-logutil.DEFAULT)))
			require.Equal(t, expected, s.Filter(log.IntoContext(context.Background(), logger), testKVRequest(), endpoints))
			entry := readCapacityFilterLog(t, &buf)
			require.Equal(t, "available", entry.Candidates[0].Capacity.PredictorColdReroute.Status)
			require.True(t, *entry.Candidates[0].Capacity.PredictorColdReroute.WouldProtect)
		})
	}
}

type capacityFilterLogEntry struct {
	FailOpen   bool `json:"failOpen"`
	Candidates []struct {
		Excluded bool           `json:"excluded"`
		Capacity *kvCapacityLog `json:"kvCapacity"`
	} `json:"candidates"`
}

func readCapacityFilterLog(t *testing.T, buf *bytes.Buffer) capacityFilterLogEntry {
	t.Helper()
	var entry capacityFilterLogEntry
	require.NoError(t, json.Unmarshal(bytes.TrimSpace(buf.Bytes()), &entry))
	return entry
}

func newKVCapacityScorer() *TokenLoadScorer {
	return &TokenLoadScorer{
		queueThresholdTokens:         4194304,
		inFlightLoadDataKey:          attrconcurrency.InFlightLoadDataKey,
		uncachedRequestTokensDataKey: attrconcurrency.UncachedRequestTokensDataKey,
		kvCapacityShadow:             &KVCapacityShadowConfig{ReservedBlocks: 1, ApplyToRouting: true},
	}
}

func testKVRequest() *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{Body: &fwkrequest.InferenceRequestBody{
		TokenizedRequest: &fwkrequest.TokenizedRequest{
			Prompts: []fwkrequest.PromptTokens{{TokenIDs: make([]uint32, 640)}},
		},
	}}
}

func capacityEndpoint(s *TokenLoadScorer, name string, usage float64, active, shared int64) fwksched.Endpoint {
	now := time.Now()
	samples := fwkdl.NewScalarSampleUpdate(nil, "test", now, 0)
	samples.Observe(fwkdl.ScalarFieldKVCacheUsagePercent, usage)
	samples.Observe(fwkdl.ScalarFieldRunningRequestsSize, 0)
	samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, 0)
	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: types.NamespacedName{Name: name}, Labels: map[string]string{fwkplugins.EngineTypeLabelKey: "vllm"},
	},
		&fwkdl.Metrics{UpdateTime: now, CacheBlockSize: 16,
			CacheNumBlocks: 101, KVCacheUsagePercent: usage, ScalarSamples: samples.Result()}, nil)
	ep.Put(s.inFlightLoadDataKey, &attrconcurrency.InFlightLoad{})
	ep.Put(s.uncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{
		Tokens: 160,
		ActiveBlockShadow: &attrconcurrency.ActiveBlockShadow{
			BlockSizeTokens: 16, ActiveInputBlocks: active,
			RequestInputBlocks: 40, SharedInputBlocks: shared,
			AdditionalInputBlocks: 40 - shared,
		},
	})
	return ep
}

func TestKVCapacityRejectsMissingOrOldScalarSamples(t *testing.T) {
	fields := []struct {
		name  string
		field fwkdl.ScalarField
	}{
		{"kv_usage", fwkdl.ScalarFieldKVCacheUsagePercent},
		{"running", fwkdl.ScalarFieldRunningRequestsSize},
		{"waiting", fwkdl.ScalarFieldWaitingQueueSize},
	}
	states := []struct {
		name   string
		offset time.Duration
		reason string
	}{
		{"missing", 0, "missing_metric_sample"},
		{"stale", -time.Second, "stale_or_future_metric_sample"},
		{"future", time.Second, "stale_or_future_metric_sample"},
	}
	for _, field := range fields {
		for _, state := range states {
			t.Run(field.name+"_"+state.name, func(t *testing.T) {
				s := newKVCapacityScorer()
				ep := capacityEndpoint(s, "busy", .95, 95, 0)
				idle := capacityEndpoint(s, "idle", 0, 0, 0)
				now := time.Now()
				samples := fwkdl.NewScalarSampleUpdate(nil, "test", now, 0)
				for _, other := range fields {
					if other.field != field.field {
						sample, ok := ep.GetMetrics().ScalarSample(other.field)
						require.True(t, ok)
						samples.Observe(other.field, sample.Value)
					}
				}
				if state.name != "missing" {
					sample, ok := ep.GetMetrics().ScalarSample(field.field)
					require.True(t, ok)
					samples = fwkdl.NewScalarSampleUpdate(samples.Result(), "test", now.Add(state.offset), 0)
					samples.Observe(field.field, sample.Value)
				}
				ep.GetMetrics().ScalarSamples = samples.Result()
				ep.GetMetrics().UpdateTime = now

				capacity := s.observeKVCapacity(ep, testKVRequest())
				require.Equal(t, "unknown", capacity.ActiveBlockShadow.Classification)
				require.Equal(t, state.reason+":"+field.field.String(), capacity.ActiveBlockShadow.Reason)
				require.Equal(t, []fwksched.Endpoint{ep, idle},
					s.Filter(context.Background(), testKVRequest(), []fwksched.Endpoint{ep, idle}))
			})
		}
	}
}

func TestKVCapacityScalarSamplesUseConfiguredStaleness(t *testing.T) {
	s := newKVCapacityScorer()
	ep := capacityEndpoint(s, "busy", .95, 95, 0)
	samples := fwkdl.NewScalarSampleUpdate(nil, "test", time.Now().Add(-500*time.Millisecond), 0)
	samples.Observe(fwkdl.ScalarFieldKVCacheUsagePercent, .95)
	samples.Observe(fwkdl.ScalarFieldRunningRequestsSize, 0)
	samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, 0)
	ep.GetMetrics().ScalarSamples = samples.Result()

	require.Equal(t, "unknown", s.observeKVCapacity(ep, testKVRequest()).ActiveBlockShadow.Classification)
	s.kvCapacityShadow.MetricsStalenessThreshold = &metav1.Duration{Duration: time.Second}
	require.Equal(t, kvCapacityAtOrAboveThreshold, s.observeKVCapacity(ep, testKVRequest()).ActiveBlockShadow.Classification)
}

func TestKVCapacityBackendUsageDenominator(t *testing.T) {
	s := newKVCapacityScorer()
	s.kvCapacityShadow.ReservedBlocks = 21
	ep := capacityEndpoint(s, "busy", .75, 0, 24)
	idle := capacityEndpoint(s, "idle", 0, 0, 0)
	request := testKVRequest()

	capacity := s.observeKVCapacity(ep, request)
	require.InDelta(t, 75, capacity.EstimatedUsedBlocks, 1e-12)
	require.InDelta(t, 91.0/80, capacity.ActiveBlockShadow.ProjectedUsageEstimate, 1e-12)
	require.Equal(t, []fwksched.Endpoint{idle}, s.Filter(context.Background(), request, []fwksched.Endpoint{ep, idle}))
}

func TestKVCapacityRejectsOnlyNullBlock(t *testing.T) {
	s := newKVCapacityScorer()
	s.kvCapacityShadow.ReservedBlocks = 0
	ep := capacityEndpoint(s, "busy", 0, 0, 0)
	ep.GetMetrics().CacheNumBlocks = 1

	capacity := s.observeKVCapacity(ep, testKVRequest())
	require.Equal(t, "unknown", capacity.ActiveBlockShadow.Classification)
	require.Equal(t, "missing_or_invalid_capacity", capacity.ActiveBlockShadow.Reason)
}

func TestKVCapacityUnknownBackendRetainsCandidate(t *testing.T) {
	for _, test := range []struct {
		name   string
		engine string
	}{
		{name: "missing"},
		{name: "sglang", engine: "sglang"},
		{name: "other", engine: "other"},
	} {
		t.Run(test.name, func(t *testing.T) {
			s := newKVCapacityScorer()
			ep := capacityEndpoint(s, "unknown", .95, 95, 0)
			ep.GetMetadata().Labels[fwkplugins.EngineTypeLabelKey] = test.engine
			idle := capacityEndpoint(s, "idle", 0, 0, 0)

			capacity := s.observeKVCapacity(ep, testKVRequest())
			require.Equal(t, "unknown", capacity.ActiveBlockShadow.Classification)
			require.Equal(t, "unsupported_usage_metric_backend", capacity.ActiveBlockShadow.Reason)
			require.Equal(t, []fwksched.Endpoint{ep, idle},
				s.Filter(context.Background(), testKVRequest(), []fwksched.Endpoint{ep, idle}))
		})
	}
}

func TestActiveBlockCapacityRouting(t *testing.T) {
	for _, test := range []struct {
		name           string
		usage          float64
		active, shared int64
		safety         int
		expected       float64
		excluded       bool
	}{
		{"above-eighty-below-one", .55, 55, 0, 0, .95, false},
		{"exactly-one", .6, 60, 0, 0, 1, true},
		{"ledger-floor", .5, 65, 0, 0, 1.05, true},
		{"scrape-floor", .65, 50, 0, 0, 1.05, true},
		{"shared-input", .75, 75, 24, 0, .91, false},
		{"rounded-safety", .59, 59, 0, 1, 1, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			s := newKVCapacityScorer()
			s.kvCapacityShadow.SafetyTokens = test.safety
			ep := capacityEndpoint(s, "busy", test.usage, test.active, test.shared)
			idle := capacityEndpoint(s, "idle", 0, 0, 0)
			request := testKVRequest()
			capacity := s.observeKVCapacity(ep, request)
			require.InDelta(t, test.expected, capacity.ActiveBlockShadow.ProjectedUsageEstimate, 1e-12)
			require.Equal(t, float64(1), capacity.UsageThreshold)
			endpoints := []fwksched.Endpoint{ep, idle}
			expected := endpoints
			if test.excluded {
				expected = []fwksched.Endpoint{idle}
			}
			require.Equal(t, expected, s.Filter(context.Background(), request, endpoints))
			require.Equal(t, []fwksched.Endpoint{ep},
				s.Filter(context.Background(), request, []fwksched.Endpoint{ep}),
				"all-excluded candidates fail open")
		})
	}
}

func TestActiveBlockCapacityUnknownRetainsCandidate(t *testing.T) {
	for _, test := range []struct {
		name, reason string
		change       func(fwksched.Endpoint, *attrconcurrency.UncachedRequestTokens)
	}{
		{"missing", "missing_active_block_shadow", func(_ fwksched.Endpoint, u *attrconcurrency.UncachedRequestTokens) { u.ActiveBlockShadow = nil }},
		{"unknown", "unknown_inflight_requests", func(_ fwksched.Endpoint, u *attrconcurrency.UncachedRequestTokens) {
			u.ActiveBlockShadow.UnknownRequests = 1
		}},
		{"producer-reason", "missing_prompt_blocks", func(_ fwksched.Endpoint, u *attrconcurrency.UncachedRequestTokens) {
			u.ActiveBlockShadow.Reason = "missing_prompt_blocks"
		}},
		{"stale", "stale_or_future_metrics", func(ep fwksched.Endpoint, _ *attrconcurrency.UncachedRequestTokens) {
			ep.GetMetrics().UpdateTime = time.Now().Add(-time.Second)
		}},
		{"future", "stale_or_future_metrics", func(ep fwksched.Endpoint, _ *attrconcurrency.UncachedRequestTokens) {
			ep.GetMetrics().UpdateTime = time.Now().Add(time.Second)
		}},
		{"nan", "invalid_usage", func(ep fwksched.Endpoint, _ *attrconcurrency.UncachedRequestTokens) {
			ep.GetMetrics().KVCacheUsagePercent = math.NaN()
		}},
		{"capacity", "missing_or_invalid_capacity", func(ep fwksched.Endpoint, _ *attrconcurrency.UncachedRequestTokens) {
			ep.GetMetrics().CacheNumBlocks = 1
		}},
		{"block-size", "metrics_block_size_mismatch", func(ep fwksched.Endpoint, _ *attrconcurrency.UncachedRequestTokens) {
			ep.GetMetrics().CacheBlockSize = 32
		}},
		{"untracked", "untracked_backend_requests", func(ep fwksched.Endpoint, _ *attrconcurrency.UncachedRequestTokens) {
			ep.GetMetrics().RunningRequestsSize = 1
		}},
		{"zero-block-size", "invalid_active_block_shadow", func(_ fwksched.Endpoint, u *attrconcurrency.UncachedRequestTokens) {
			u.ActiveBlockShadow.BlockSizeTokens = 0
		}},
		{"wrong-request", "invalid_active_block_shadow", func(_ fwksched.Endpoint, u *attrconcurrency.UncachedRequestTokens) {
			u.ActiveBlockShadow.RequestInputBlocks++
		}},
		{"invalid-additional", "invalid_active_block_shadow", func(_ fwksched.Endpoint, u *attrconcurrency.UncachedRequestTokens) {
			u.ActiveBlockShadow.AdditionalInputBlocks--
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			s := newKVCapacityScorer()
			ep := capacityEndpoint(s, "unknown", .95, 95, 0)
			raw, _ := ep.Get(s.uncachedRequestTokensDataKey)
			impact := raw.(*attrconcurrency.UncachedRequestTokens)
			test.change(ep, impact)
			ep.Put(s.uncachedRequestTokensDataKey, impact)
			idle := capacityEndpoint(s, "idle", 0, 0, 0)
			request := testKVRequest()
			capacity := s.observeKVCapacity(ep, request)
			require.Equal(t, "unknown", capacity.ActiveBlockShadow.Classification)
			require.Equal(t, test.reason, capacity.ActiveBlockShadow.Reason)
			endpoints := []fwksched.Endpoint{ep, idle}
			require.Equal(t, endpoints, s.Filter(context.Background(), request, endpoints),
				"unknown must not fall back to U-only even at 95%% sampled usage")
			require.NotPanics(t, func() { _, err := json.Marshal(capacity); require.NoError(t, err) })
		})
	}
}

func TestActiveBlockCapacitySwitch(t *testing.T) {
	ctx := context.Background()
	s := newKVCapacityScorer()
	ep := capacityEndpoint(s, "busy", .7, 70, 0)
	idle := capacityEndpoint(s, "idle", 0, 0, 0)
	endpoints := []fwksched.Endpoint{ep, idle}
	request := testKVRequest()
	before := s.Score(ctx, request, endpoints)
	require.Equal(t, []fwksched.Endpoint{idle}, s.Filter(ctx, request, endpoints))
	s.kvCapacityShadow.ApplyToRouting = false
	require.Equal(t, endpoints, s.Filter(ctx, request, endpoints))
	require.Equal(t, before, s.Score(ctx, request, endpoints))
	s.kvCapacityShadow = nil
	require.Equal(t, endpoints, s.Filter(ctx, request, endpoints))
	require.Equal(t, before, s.Score(ctx, request, endpoints))
}

func TestActiveBlockCapacityRequestAndMissingMetrics(t *testing.T) {
	s := newKVCapacityScorer()
	ep := capacityEndpoint(s, "busy", .7, 70, 0)
	require.Equal(t, "missing_tokenized_prompt", s.observeKVCapacity(ep, nil).ActiveBlockShadow.Reason)
	unsupported := testKVRequest()
	unsupported.Body.TokenizedRequest.LegacyTranslated = true
	require.Equal(t, "unsupported_prompt", s.observeKVCapacity(ep, unsupported).ActiveBlockShadow.Reason)
	noMetrics := fwksched.NewEndpoint(ep.GetMetadata(), nil, nil)
	raw, _ := ep.Get(s.uncachedRequestTokensDataKey)
	noMetrics.Put(s.uncachedRequestTokensDataKey, raw)
	require.Equal(t, "missing_metrics", s.observeKVCapacity(noMetrics, testKVRequest()).ActiveBlockShadow.Reason)
	require.Equal(t, []fwksched.Endpoint{ep}, s.Filter(context.Background(), nil, []fwksched.Endpoint{ep}))
}

func TestActiveBlockCapacityDecisionLogs(t *testing.T) {
	s := newKVCapacityScorer()
	ep := capacityEndpoint(s, "busy", .7, 70, 0)
	unknown := capacityEndpoint(s, "unknown", .95, 95, 0)
	unknown.Put(s.uncachedRequestTokensDataKey, &attrconcurrency.UncachedRequestTokens{Tokens: 160})
	var buf bytes.Buffer
	logger := logutil.NewLogger("test", zap.WriteTo(&buf), zap.Level(zapcore.Level(-logutil.DEFAULT)))
	ctx := log.IntoContext(context.Background(), logger)
	require.Equal(t, []fwksched.Endpoint{unknown},
		s.Filter(ctx, testKVRequest(), []fwksched.Endpoint{ep, unknown}))
	entry := readCapacityFilterLog(t, &buf)
	require.NotContains(t, buf.String(), `"soleRequestFirstTokenAt"`)
	require.NotContains(t, buf.String(), `"projectedInputBlocks"`)
	require.False(t, entry.FailOpen)
	require.True(t, entry.Candidates[0].Excluded)
	require.False(t, entry.Candidates[1].Excluded)
	require.Equal(t, "missing_active_block_shadow", entry.Candidates[1].Capacity.ActiveBlockShadow.Reason)
	buf.Reset()
	require.Equal(t, []fwksched.Endpoint{ep}, s.Filter(ctx, testKVRequest(), []fwksched.Endpoint{ep}))
	entry = readCapacityFilterLog(t, &buf)
	require.True(t, entry.FailOpen)
}

func TestActiveBlockCapacityPredictorLogging(t *testing.T) {
	plugin, err := TokenLoadScorerFactory("load", json.NewDecoder(strings.NewReader(
		`{"kvCapacityShadow":{"applyToRouting":true,"logPredictedTTFT":true}}`)), nil)
	require.NoError(t, err)
	s := plugin.(*TokenLoadScorer)
	require.Contains(t, s.Consumes().Optional, attrlatency.LatencyPredictionInfoDataKey)

	for _, test := range []struct {
		name       string
		prediction *attrlatency.LatencyPredictionInfo
		status     string
		ttft       any
	}{
		{"available", attrlatency.NewLatencyPredictionInfo(false, false, 0, 0, 1234.5, 10, 0), "available", 1234.5},
		{"missing", nil, "missing", nil},
		{"invalid", attrlatency.NewLatencyPredictionInfo(true, true, 0, 0, math.NaN(), 0, 0), "invalid", nil},
	} {
		t.Run(test.name, func(t *testing.T) {
			hot := capacityEndpoint(s, "busy", .7, 70, 0)
			cold := capacityEndpoint(s, "idle", 0, 0, 0)
			if test.prediction != nil {
				hot.Put(attrlatency.LatencyPredictionInfoDataKey, test.prediction)
			}
			var buf bytes.Buffer
			logger := logutil.NewLogger("test", zap.WriteTo(&buf), zap.Level(zapcore.Level(-logutil.DEFAULT)))
			ctx := log.IntoContext(context.Background(), logger)
			require.Equal(t, []fwksched.Endpoint{cold}, s.Filter(ctx, testKVRequest(), []fwksched.Endpoint{hot, cold}))

			var entry struct {
				Candidates []struct {
					Capacity map[string]any `json:"kvCapacity"`
				} `json:"candidates"`
			}
			require.NoError(t, json.Unmarshal(bytes.TrimSpace(buf.Bytes()), &entry))
			require.Equal(t, test.status, entry.Candidates[0].Capacity["predictorTTFTStatus"])
			require.Equal(t, test.ttft, entry.Candidates[0].Capacity["predictorTTFTMs"])
			require.NotContains(t, entry.Candidates[0].Capacity, "predictorTPOTMs")
			require.NotContains(t, entry.Candidates[0].Capacity, "predictorTPOTStatus")
		})
	}

	defaultScorer := newKVCapacityScorer()
	require.NotContains(t, defaultScorer.Consumes().Optional, attrlatency.LatencyPredictionInfoDataKey)
	var buf bytes.Buffer
	logger := logutil.NewLogger("test", zap.WriteTo(&buf), zap.Level(zapcore.Level(-logutil.DEFAULT)))
	hot := capacityEndpoint(defaultScorer, "hot", .7, 70, 0)
	cold := capacityEndpoint(defaultScorer, "cold", 0, 0, 0)
	defaultScorer.Filter(log.IntoContext(context.Background(), logger), testKVRequest(), []fwksched.Endpoint{hot, cold})
	require.NotContains(t, buf.String(), "predictorColdReroute")
}

func TestPredictorColdRerouteShadow(t *testing.T) {
	// Defaults: 5s reservation age and 2s/62s hot/cold TTFT.
	for _, test := range []struct {
		name                  string
		age                   time.Duration
		hotTTFT, coldTTFT     *float64
		secondColdTTFT        *float64
		addSecondCold         bool
		missingReservation    bool
		missingOutputCap      bool
		missingHotPrediction  bool
		missingColdPrediction bool
		missingHotTPOT        bool
		missingStreamProgress bool
		trackedRequests       int64
		maxOutputTokens       int64
		streamedEvents        int64
		firstStreamAge        time.Duration
		invalidColdCache      bool
		status                string
		remainingTimePassed   bool
		remainingSeconds      *float64
	}{
		{name: "remaining-completion-exceeds-predicted-difference", coldTTFT: ptrFloat(3000)},
		{
			name: "reservation-age-30s-does-not-reduce-observed-remaining", age: 30 * time.Second,
			remainingTimePassed: true, remainingSeconds: ptrFloat(5.01),
		},
		{
			name: "reservation-age-120s-does-not-reduce-observed-remaining", age: 120 * time.Second,
			remainingTimePassed: true, remainingSeconds: ptrFloat(5.01),
		},
		{
			name: "observed-stream-rate-estimates-remaining-decode", coldTTFT: ptrFloat(7000),
			maxOutputTokens: 401, remainingSeconds: ptrFloat(1),
			streamedEvents: 301, firstStreamAge: 3 * time.Second, remainingTimePassed: true,
		},
		{name: "multiple-inflight-requests", trackedRequests: 2, status: "multiple_inflight_requests"},
		{name: "missing-output-cap", missingOutputCap: true, status: "missing_output_cap"},
		{
			name: "invalid-hot-tpot-is-ignored", missingHotTPOT: true,
			remainingTimePassed: true, remainingSeconds: ptrFloat(5.01),
		},
		{
			name: "missing-observed-stream-progress", missingStreamProgress: true,
			status: "insufficient_observed_stream_progress",
		},
		{name: "missing-alternative", missingColdPrediction: true, status: "alternative_prediction_missing"},
		{name: "missing-hot", missingHotPrediction: true, status: "hot_prediction_missing"},
		{name: "invalid-hot", hotTTFT: ptrFloat(math.NaN()), status: "hot_prediction_invalid"},
		{name: "invalid-alternative", coldTTFT: ptrFloat(math.Inf(1)), status: "alternative_prediction_invalid"},
		{name: "alternative-faster", coldTTFT: ptrFloat(0)},
		{name: "missing-reservation", missingReservation: true, status: "missing_reservation"},
		{name: "future-reservation", age: -time.Second, status: "future_reservation"},
		{
			name: "no-eligible-alternative", invalidColdCache: true, status: "no_eligible_alternative",
		},
		{
			name: "minimum-alternative", secondColdTTFT: ptrFloat(4000), addSecondCold: true,
		},
		{
			name: "missing-second-alternative", addSecondCold: true, status: "alternative_prediction_missing",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			if test.age == 0 {
				test.age = 5 * time.Second
			}
			if test.status == "" {
				test.status = "available"
			}
			if test.hotTTFT == nil && !test.missingHotPrediction {
				test.hotTTFT = ptrFloat(2000)
			}
			if test.coldTTFT == nil && !test.missingColdPrediction {
				test.coldTTFT = ptrFloat(62000)
			}
			s := newKVCapacityScorer()
			hot := capacityEndpoint(s, "hot", .4, 70, 0)
			cold := capacityEndpoint(s, "cold", 0, 0, 0)
			raw, _ := hot.Get(s.uncachedRequestTokensDataKey)
			shadow := raw.(*attrconcurrency.UncachedRequestTokens).ActiveBlockShadow
			shadow.CachedBlocks = 20
			shadow.TrackedRequests = test.trackedRequests
			if shadow.TrackedRequests == 0 {
				shadow.TrackedRequests = 1
			}
			shadow.OldestReservationAt = time.Now().Add(-test.age)
			now := time.Now()
			maxOutputTokens := test.maxOutputTokens
			if maxOutputTokens == 0 {
				maxOutputTokens = 1000
			}
			if !test.missingStreamProgress {
				streamedEvents := test.streamedEvents
				if streamedEvents == 0 {
					streamedEvents = 500
				}
				firstStreamAge := test.firstStreamAge
				if firstStreamAge == 0 {
					firstStreamAge = 5 * time.Second
				}
				shadow.SoleRequestFirstStreamedEvents = 1
				shadow.SoleRequestStreamedEvents = streamedEvents
				shadow.SoleRequestFirstStreamedAt = now.Add(-firstStreamAge)
				shadow.SoleRequestLastStreamedAt = now
			}
			if !test.missingOutputCap {
				shadow.SoleRequestMaxOutputTokens = ptrInt64(maxOutputTokens)
			}
			if test.missingReservation {
				shadow.OldestReservationAt = time.Time{}
			}
			hot.Put(s.uncachedRequestTokensDataKey, raw)
			if test.invalidColdCache {
				raw, _ := cold.Get(s.uncachedRequestTokensDataKey)
				raw.(*attrconcurrency.UncachedRequestTokens).ActiveBlockShadow.CachedBlocks = 41
				cold.Put(s.uncachedRequestTokensDataKey, raw)
			}
			if test.hotTTFT != nil {
				tpot := 10.0
				if test.missingHotTPOT {
					tpot = 0
				}
				hot.Put(attrlatency.LatencyPredictionInfoDataKey,
					attrlatency.NewLatencyPredictionInfo(false, false, 0, 0, *test.hotTTFT, tpot, 0))
			}
			if test.coldTTFT != nil {
				cold.Put(attrlatency.LatencyPredictionInfoDataKey,
					attrlatency.NewLatencyPredictionInfo(false, false, 0, 0, *test.coldTTFT, 10, 0))
			}
			endpoints := []fwksched.Endpoint{hot, cold}
			if test.addSecondCold {
				second := capacityEndpoint(s, "second-cold", 0, 0, 0)
				if test.secondColdTTFT != nil {
					second.Put(attrlatency.LatencyPredictionInfoDataKey,
						attrlatency.NewLatencyPredictionInfo(false, false, 0, 0, *test.secondColdTTFT, 10, 0))
				}
				endpoints = append(endpoints, second)
			}
			request := testKVRequest()
			original := s.Filter(context.Background(), request, endpoints)
			require.Equal(t, endpoints[1:], original)
			s.kvCapacityShadow.LogPredictedTTFT = true
			var buf bytes.Buffer
			logger := logutil.NewLogger("test", zap.WriteTo(&buf), zap.Level(zapcore.Level(-logutil.DEFAULT)))
			require.Equal(t, original, s.Filter(log.IntoContext(context.Background(), logger), request, endpoints))
			entry := readCapacityFilterLog(t, &buf)
			result := entry.Candidates[0].Capacity.PredictorColdReroute
			require.NotNil(t, result)
			require.Equal(t, test.status, result.Status)
			require.False(t, result.Applied)
			require.NotContains(t, buf.String(), `"originalProtected"`)

			s.kvCapacityShadow = &KVCapacityShadowConfig{
				ReservedBlocks: 1, ApplyToRouting: true, ColdRerouteUsePredictedTTFT: true,
			}
			expectedProtected := test.status == "available" && test.remainingTimePassed
			expectedEndpoints := endpoints[1:]
			if expectedProtected {
				expectedEndpoints = endpoints
			}
			buf.Reset()
			require.Equal(t, expectedEndpoints, s.Filter(log.IntoContext(context.Background(), logger), request, endpoints))
			entry = readCapacityFilterLog(t, &buf)
			actual := entry.Candidates[0].Capacity
			require.Equal(t, expectedProtected, actual.ColdRerouteProtected)
			require.NotNil(t, actual.PredictorColdReroute)
			require.True(t, actual.PredictorColdReroute.Applied)
			require.Equal(t, test.status, actual.PredictorColdReroute.Status)

			if test.missingReservation || test.status == "future_reservation" ||
				test.status == "multiple_inflight_requests" || test.status == "missing_output_cap" {
				require.Nil(t, result.ReservationAgeSeconds)
				require.Nil(t, result.WouldProtect)
				return
			}
			if test.status == "insufficient_observed_stream_progress" {
				require.NotNil(t, result.ReservationAgeSeconds)
				require.Nil(t, result.EstimatedRemainingCompletionSeconds)
				require.Nil(t, result.WouldProtect)
				return
			}
			require.NotNil(t, result.ReservationAgeSeconds)
			if test.status == "available" {
				require.NotNil(t, result.TTFTDifferenceSeconds)
				require.NotNil(t, result.EstimatedRemainingCompletionSeconds)
				require.NotNil(t, result.ObservedStreamEventTPOTMs)
				require.NotNil(t, result.RemainingTimeComparisonPassed)
				require.NotNil(t, result.WouldProtect)
				require.Equal(t, test.remainingTimePassed, *result.RemainingTimeComparisonPassed)
				require.Equal(t, test.remainingTimePassed, *result.WouldProtect)
				if test.remainingSeconds != nil {
					require.InDelta(t, *test.remainingSeconds, *result.EstimatedRemainingCompletionSeconds, 0.02)
				}
				if test.addSecondCold {
					require.InDelta(t, 2, *result.TTFTDifferenceSeconds, 1e-9)
				}
			} else {
				require.Nil(t, result.WouldProtect)
			}
		})
	}
}

func TestPredictorColdRerouteInclusiveRemainingTimeComparison(t *testing.T) {
	s := newKVCapacityScorer()
	s.kvCapacityShadow.ColdRerouteUsePredictedTTFT = true
	hotTTFT, coldTTFT := 2000.0, 2000.0
	hot := &kvCapacityLog{
		ReservationAgeSeconds: 1, PredictorTTFTStatus: "available", PredictorTTFTMs: &hotTTFT,
		BlockSizeTokens: 16, UsableBlocks: 100,
		ActiveBlockShadow: &activeBlockCapacityLog{ActiveBlockShadow: &attrconcurrency.ActiveBlockShadow{
			TrackedRequests: 1, OldestReservationAt: time.Now().Add(-time.Second),
			RequestInputBlocks: 40, SoleRequestMaxOutputTokens: ptrInt64(101),
			SoleRequestFirstStreamedEvents: 1, SoleRequestStreamedEvents: 101,
			SoleRequestFirstStreamedAt: time.Now().Add(-10 * time.Second),
			SoleRequestLastStreamedAt:  time.Now(),
		}},
	}
	cold := &kvCapacityLog{
		PredictorTTFTStatus: "available", PredictorTTFTMs: &coldTTFT, BlockSizeTokens: 16,
		ActiveBlockShadow: &activeBlockCapacityLog{
			Classification:    kvCapacityBelowThreshold,
			ActiveBlockShadow: &attrconcurrency.ActiveBlockShadow{RequestInputBlocks: 40},
		},
	}
	result := s.predictorColdRerouteDecision(hot, []*kvCapacityLog{hot, cold})
	require.Equal(t, "available", result.Status)
	require.Equal(t, 0.0, *result.EstimatedRemainingCompletionSeconds)
	require.Equal(t, 0.0, *result.TTFTDifferenceSeconds)
	require.True(t, *result.RemainingTimeComparisonPassed)
	require.True(t, *result.WouldProtect)
	require.True(t, s.protectColdReroute(hot, []*kvCapacityLog{hot, cold}))
}

func ptrFloat(value float64) *float64 {
	return &value
}

func ptrInt64(value int64) *int64 {
	return &value
}
