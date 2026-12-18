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

package tokendelay_test

import (
	"encoding/json"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/tokendelay"
)

type epSpec struct {
	name            string
	producerName    string
	labels          map[string]string
	qTokens         int64
	inflightReqs    int64
	uTokens         int64
	runningReqs     int
	waitingReqs     int
	kvUsage         float64
	blockSize       int
	numBlocks       int
	kvMaxTokens     int
	unupdatedMetric bool
	nilMetrics      bool
	nilMetadata     bool
	omitAttrs       bool
}

func newTestEndpoint(t testing.TB, spec epSpec) fwksched.Endpoint {
	t.Helper()

	var md *fwkdl.EndpointMetadata
	if !spec.nilMetadata {
		md = &fwkdl.EndpointMetadata{
			ID:     types.NamespacedName{Namespace: "default", Name: spec.name},
			Labels: spec.labels,
		}
	}

	var metrics *fwkdl.Metrics
	if !spec.nilMetrics {
		metrics = &fwkdl.Metrics{
			RunningRequestsSize:     spec.runningReqs,
			WaitingQueueSize:        spec.waitingReqs,
			KVCacheUsagePercent:     spec.kvUsage,
			CacheBlockSize:          spec.blockSize,
			CacheNumBlocks:          spec.numBlocks,
			KvCacheMaxTokenCapacity: spec.kvMaxTokens,
		}
		if !spec.unupdatedMetric {
			metrics.UpdateTime = time.Unix(1, 0)
		}
	}

	ep := fwksched.NewEndpoint(md, metrics, nil)
	if !spec.omitAttrs {
		ep.Put(
			attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(spec.producerName),
			&attrconcurrency.InFlightLoad{Tokens: spec.qTokens, Requests: spec.inflightReqs},
		)
		ep.Put(
			attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName(spec.producerName),
			&attrconcurrency.UncachedRequestTokens{Tokens: spec.uTokens},
		)
	}
	return ep
}

func newPromptRequest(t testing.TB, promptTokens int) *fwksched.InferenceRequest {
	t.Helper()
	ids := make([]uint32, promptTokens)
	return &fwksched.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{ids}),
		},
	}
}

func TestFactoryAndDependencies(t *testing.T) {
	t.Parallel()

	t.Run("nil_params_defaults_producer_and_max_num_seqs_label", func(t *testing.T) {
		t.Parallel()

		p, err := tokendelay.TokenDelayScorerFactory("default-delay", nil, nil)
		require.NoError(t, err)

		scorer, ok := p.(*tokendelay.TokenDelayScorer)
		require.True(t, ok)
		assert.Equal(t, fwkplugin.TypedName{Type: tokendelay.TokenDelayScorerType, Name: "default-delay"}, scorer.TypedName())
		assert.Equal(t, fwksched.Distribution, scorer.Category())

		deps := scorer.Consumes()
		assert.Contains(t, deps.Required, attrconcurrency.InFlightLoadDataKey)
		assert.Contains(t, deps.Required, attrconcurrency.UncachedRequestTokensDataKey)
		assert.Contains(t, deps.Required, attrmetrics.ScalarMetricDataKey(extractormetrics.KVCacheUsagePercentKey))
		assert.Contains(t, deps.Required, attrmetrics.ScalarMetricDataKey(extractormetrics.RunningRequestsSizeKey))
		assert.Contains(t, deps.Required, attrmetrics.ScalarMetricDataKey(extractormetrics.WaitingQueueSizeKey))
		assert.Contains(t, deps.Optional, tokenproducer.TokenizedPromptDataKey)

		req := newPromptRequest(t, 3200)
		// Auto-activates when endpoints expose DefaultMaxNumSeqsLabel.
		epFull := newTestEndpoint(t, epSpec{name: "labeled-full", labels: map[string]string{tokendelay.DefaultMaxNumSeqsLabel: "16"}, uTokens: 1, runningReqs: 16, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
		epBusy := newTestEndpoint(t, epSpec{name: "labeled-busy", labels: map[string]string{tokendelay.DefaultMaxNumSeqsLabel: "16"}, uTokens: 3200, runningReqs: 12, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
		labeledScores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epFull, epBusy})
		assert.InDelta(t, 1.0, labeledScores[epBusy], 1e-9)
		assert.Less(t, labeledScores[epFull], 0.01)

		// Safe zero-guess no-op when endpoints omit the label and maxNumSeqs is 0.
		epUnlabeledWarm := newTestEndpoint(t, epSpec{name: "unlabeled-warm", uTokens: 1, runningReqs: 16, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
		epUnlabeledCold := newTestEndpoint(t, epSpec{name: "unlabeled-cold", uTokens: 3200, runningReqs: 12, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
		unlabeledScores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epUnlabeledWarm, epUnlabeledCold})
		noSlotScorer := tokendelay.NewTokenDelayScorer("no-slot", tokendelay.Config{})
		assert.NotContains(t, noSlotScorer.Consumes().Required, attrmetrics.ScalarMetricDataKey(extractormetrics.WaitingQueueSizeKey))
		baselineScores := noSlotScorer.Score(t.Context(), req, []fwksched.Endpoint{epUnlabeledWarm, epUnlabeledCold})
		assert.InDelta(t, baselineScores[epUnlabeledWarm], unlabeledScores[epUnlabeledWarm], 1e-12)
		assert.InDelta(t, baselineScores[epUnlabeledCold], unlabeledScores[epUnlabeledCold], 1e-12)
		assert.InDelta(t, 1.0, unlabeledScores[epUnlabeledWarm], 1e-9)
	})

	t.Run("explicit_empty_or_null_max_num_seqs_label_disables_slot_lookup", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			body string
		}{
			{name: "empty_string", body: `{"maxNumSeqsLabel":""}`},
			{name: "json_null", body: `{"maxNumSeqsLabel":null}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				p, err := tokendelay.TokenDelayScorerFactory("disabled-label", fwkplugin.StrictDecoder(json.RawMessage(tc.body)), nil)
				require.NoError(t, err)

				scorer := p.(*tokendelay.TokenDelayScorer)
				deps := scorer.Consumes()
				assert.NotContains(t, deps.Required, attrmetrics.ScalarMetricDataKey(extractormetrics.WaitingQueueSizeKey))

				req := newPromptRequest(t, 3200)
				epWarm := newTestEndpoint(t, epSpec{name: "warm", labels: map[string]string{tokendelay.DefaultMaxNumSeqsLabel: "16"}, uTokens: 1, runningReqs: 16, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
				epCold := newTestEndpoint(t, epSpec{name: "cold", labels: map[string]string{tokendelay.DefaultMaxNumSeqsLabel: "16"}, uTokens: 3200, runningReqs: 12, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
				scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epWarm, epCold})
				assert.InDelta(t, 1.0, scores[epWarm], 1e-9)
				assert.Less(t, scores[epCold], 0.2)
			})
		}
	})

	t.Run("empty_decoder_and_default_config_match_factory_defaults", func(t *testing.T) {
		t.Parallel()

		for _, tc := range []struct {
			name string
			raw  json.RawMessage
		}{
			{name: "empty_bytes", raw: json.RawMessage("")},
			{name: "nil_raw", raw: nil},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				p, err := tokendelay.TokenDelayScorerFactory("empty-decoder", fwkplugin.StrictDecoder(tc.raw), nil)
				require.NoError(t, err)
				assert.Equal(t, tokendelay.Config{MaxNumSeqsLabel: tokendelay.DefaultMaxNumSeqsLabel}, tokendelay.DefaultConfig())

				fromEmpty := p.(*tokendelay.TokenDelayScorer)
				fromDefault := tokendelay.NewTokenDelayScorer("from-default", tokendelay.DefaultConfig())

				req := newPromptRequest(t, 3200)
				epFull := newTestEndpoint(t, epSpec{name: "full", labels: map[string]string{tokendelay.DefaultMaxNumSeqsLabel: "16"}, uTokens: 1, runningReqs: 16, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
				epBusy := newTestEndpoint(t, epSpec{name: "busy", labels: map[string]string{tokendelay.DefaultMaxNumSeqsLabel: "16"}, uTokens: 3200, runningReqs: 12, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
				sEmpty := fromEmpty.Score(t.Context(), req, []fwksched.Endpoint{epFull, epBusy})
				sDefault := fromDefault.Score(t.Context(), req, []fwksched.Endpoint{epFull, epBusy})
				assert.InDelta(t, sDefault[epFull], sEmpty[epFull], 1e-12)
				assert.InDelta(t, sDefault[epBusy], sEmpty[epBusy], 1e-12)
				assert.InDelta(t, 1.0, sDefault[epBusy], 1e-9)
			})
		}
	})

	t.Run("custom_max_num_seqs_label_overrides_default", func(t *testing.T) {
		t.Parallel()

		p, err := tokendelay.TokenDelayScorerFactory("custom-label", fwkplugin.StrictDecoder(json.RawMessage(`{"maxNumSeqsLabel":"custom.io/max-seqs"}`)), nil)
		require.NoError(t, err)

		scorer := p.(*tokendelay.TokenDelayScorer)
		req := newPromptRequest(t, 3200)
		epCustomFull := newTestEndpoint(t, epSpec{name: "custom-full", labels: map[string]string{"custom.io/max-seqs": "16"}, uTokens: 1, runningReqs: 16, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
		epDefaultIgnored := newTestEndpoint(t, epSpec{name: "default-ignored", labels: map[string]string{tokendelay.DefaultMaxNumSeqsLabel: "16"}, uTokens: 3200, runningReqs: 16, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epCustomFull, epDefaultIgnored})
		assert.InDelta(t, 1.0, scores[epDefaultIgnored], 1e-9)
		assert.Less(t, scores[epCustomFull], 0.01)
	})

	t.Run("max_num_seqs_preserves_default_label_override", func(t *testing.T) {
		t.Parallel()

		p, err := tokendelay.TokenDelayScorerFactory("slot-delay", fwkplugin.StrictDecoder(json.RawMessage(`{"maxNumSeqs":16}`)), nil)
		require.NoError(t, err)

		scorer := p.(*tokendelay.TokenDelayScorer)
		deps := scorer.Consumes()
		assert.Contains(t, deps.Required, attrmetrics.ScalarMetricDataKey(extractormetrics.WaitingQueueSizeKey))

		req := newPromptRequest(t, 2200)
		epFallback := newTestEndpoint(t, epSpec{name: "fallback", uTokens: 200, runningReqs: 16, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epOverride := newTestEndpoint(t, epSpec{name: "override", labels: map[string]string{tokendelay.DefaultMaxNumSeqsLabel: "64"}, uTokens: 2200, runningReqs: 16, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epFallback, epOverride})
		assert.InDelta(t, 1.0, scores[epOverride], 1e-9)
		assert.Less(t, scores[epFallback], 0.05)
	})

	t.Run("custom_producer_name_scopes_dependencies_and_scoring", func(t *testing.T) {
		t.Parallel()

		p, err := tokendelay.TokenDelayScorerFactory("custom-delay", fwkplugin.StrictDecoder(json.RawMessage(`{"inFlightLoadProducerName":"my-inflight"}`)), nil)
		require.NoError(t, err)

		scorer := p.(*tokendelay.TokenDelayScorer)
		deps := scorer.Consumes()
		assert.Contains(t, deps.Required, attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName("my-inflight"))
		assert.Contains(t, deps.Required, attrconcurrency.UncachedRequestTokensDataKey.WithNonEmptyProducerName("my-inflight"))

		epA := newTestEndpoint(t, epSpec{name: "a", producerName: "my-inflight", qTokens: 20000, uTokens: 4000, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epB := newTestEndpoint(t, epSpec{name: "b", producerName: "my-inflight", qTokens: 0, uTokens: 4000, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), newPromptRequest(t, 4000), []fwksched.Endpoint{epA, epB})
		assert.InDelta(t, 1.0, scores[epB], 1e-9)
		assert.Less(t, scores[epA], 0.5)
	})

	t.Run("invalid_config_rejected", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name string
			body string
		}{
			{name: "malformed_json", body: `{invalid`},
			{name: "unknown_field", body: `{"maxNumSeq":16}`},
			{name: "negative_max_num_seqs", body: `{"maxNumSeqs":-1}`},
			{name: "throughput_map_without_label", body: `{"peakPrefillThroughputByLabel":{"h200":26000}}`},
			{name: "zero_throughput_weight", body: `{"peakPrefillThroughputLabel":"sku","peakPrefillThroughputByLabel":{"h200":0}}`},
			{name: "negative_throughput_weight", body: `{"peakPrefillThroughputLabel":"sku","peakPrefillThroughputByLabel":{"h200":-5}}`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				_, err := tokendelay.TokenDelayScorerFactory("bad", fwkplugin.StrictDecoder(json.RawMessage(tc.body)), nil)
				require.Error(t, err)
			})
		}
	})
}

func TestScoreFourRegimes(t *testing.T) {
	t.Parallel()

	// Matches the worked 4-regime table in README.md (12k cached prefix + 1.2k suffix, 400k KV).
	scorer := tokendelay.NewTokenDelayScorer("token-delay", tokendelay.Config{})
	req := newPromptRequest(t, 13200)

	tests := []struct {
		name           string
		epA            epSpec
		epB            epSpec
		wantWinnerIdx  int
		wantLoserScore float64
	}{
		{
			name:           "idle_cluster_prefers_warm_prefix",
			epA:            epSpec{name: "warm", uTokens: 1200, kvUsage: 0.10, blockSize: 16, numBlocks: 25000},
			epB:            epSpec{name: "cold", uTokens: 13200, kvUsage: 0.10, blockSize: 16, numBlocks: 25000},
			wantWinnerIdx:  0,
			wantLoserScore: 0.5455,
		},
		{
			name:           "localized_hotspot_sheds_to_idle_cold_peer",
			epA:            epSpec{name: "warm-hot", qTokens: 20000, uTokens: 1200, runningReqs: 30, kvUsage: 0.95, blockSize: 16, numBlocks: 25000},
			epB:            epSpec{name: "cold-idle", qTokens: 0, uTokens: 13200, runningReqs: 0, kvUsage: 0.10, blockSize: 16, numBlocks: 25000},
			wantWinnerIdx:  1,
			wantLoserScore: 0.1080,
		},
		{
			name:           "symmetric_high_kv_preserves_warm_cache_hit",
			epA:            epSpec{name: "warm-busy", qTokens: 15000, uTokens: 1200, runningReqs: 25, kvUsage: 0.85, blockSize: 16, numBlocks: 25000},
			epB:            epSpec{name: "cold-busy", qTokens: 0, uTokens: 13200, runningReqs: 25, kvUsage: 0.85, blockSize: 16, numBlocks: 25000},
			wantWinnerIdx:  0,
			wantLoserScore: 0.1486,
		},
		{
			name:           "recovery_wave_shifts_to_fresh_replacement",
			epA:            epSpec{name: "survivor", qTokens: 10000, uTokens: 1200, runningReqs: 30, kvUsage: 0.95, blockSize: 16, numBlocks: 25000},
			epB:            epSpec{name: "fresh", qTokens: 0, uTokens: 13200, runningReqs: 0, kvUsage: 0.0, blockSize: 16, numBlocks: 25000},
			wantWinnerIdx:  1,
			wantLoserScore: 0.1126,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			eps := []fwksched.Endpoint{
				newTestEndpoint(t, tc.epA),
				newTestEndpoint(t, tc.epB),
			}
			scores := scorer.Score(t.Context(), req, eps)
			winner := eps[tc.wantWinnerIdx]
			loser := eps[1-tc.wantWinnerIdx]

			assert.InDelta(t, 1.0, scores[winner], 1e-9)
			assert.InDelta(t, tc.wantLoserScore, scores[loser], 1e-3)
			assert.Greater(t, scores[winner], scores[loser])
		})
	}
}

func TestScoreDiscreteSlotBarrier(t *testing.T) {
	t.Parallel()

	t.Run("full_16_slot_warm_hit_yields_to_busy_non_full_cold_peer", func(t *testing.T) {
		t.Parallel()
		scorer := tokendelay.NewTokenDelayScorer("slot-delay", tokendelay.Config{MaxNumSeqs: 16})
		req := newPromptRequest(t, 3200)

		epFull := newTestEndpoint(t, epSpec{name: "full-warm", uTokens: 1, runningReqs: 16, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
		epBusy := newTestEndpoint(t, epSpec{name: "busy-cold", uTokens: 3200, runningReqs: 12, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epFull, epBusy})

		assert.InDelta(t, 1.0, scores[epBusy], 1e-9)
		assert.Less(t, scores[epFull], 0.01)
	})

	t.Run("inflight_requests_trigger_slot_barrier_before_scrape_catches_up", func(t *testing.T) {
		t.Parallel()
		scorer := tokendelay.NewTokenDelayScorer("slot-delay", tokendelay.Config{MaxNumSeqs: 16})
		req := newPromptRequest(t, 3200)

		// Scraped running/waiting are still 0, but EPP already has 16 in-flight requests booked.
		epBurstFull := newTestEndpoint(t, epSpec{name: "burst-full", uTokens: 1, inflightReqs: 16, runningReqs: 0, waitingReqs: 0, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
		epPeer := newTestEndpoint(t, epSpec{name: "peer", uTokens: 3200, inflightReqs: 4, runningReqs: 4, kvUsage: 0.05, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epBurstFull, epPeer})

		assert.InDelta(t, 1.0, scores[epPeer], 1e-9)
		assert.Less(t, scores[epBurstFull], 0.01)
	})

	t.Run("unsaturated_64_slot_endpoint_preserves_warm_locality_and_final_slot_ramps", func(t *testing.T) {
		t.Parallel()
		scorer := tokendelay.NewTokenDelayScorer("slot-64", tokendelay.Config{MaxNumSeqs: 64})
		req := newPromptRequest(t, 4000)

		rate := math.Log(1000.0)
		// At 62/64 (2 free slots), lambda_slot = (1 - 0.001) / ln(1000) ~ 0.1446 so warm locality beats a cold idle peer.
		epWarm62 := newTestEndpoint(t, epSpec{name: "warm-62", uTokens: 10, runningReqs: 62, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epColdIdle := newTestEndpoint(t, epSpec{name: "cold-idle", uTokens: 4000, runningReqs: 0, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		s62 := scorer.Score(t.Context(), req, []fwksched.Endpoint{epWarm62, epColdIdle})
		wantWarm62 := 63.0*10.0 + (0.999/rate)*4000.0
		assert.InDelta(t, 1.0, s62[epWarm62], 1e-9)
		assert.InDelta(t, (wantWarm62+4000.0)/(4000.0+4000.0), s62[epColdIdle], 1e-9)

		// At 63/64 (final free slot), lambda_slot = 999 / ln(1000) ~ 144.62 sheds to the idle peer to absorb scrape-interval bursts.
		epWarm63 := newTestEndpoint(t, epSpec{name: "warm-63", uTokens: 10, runningReqs: 63, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		s63 := scorer.Score(t.Context(), req, []fwksched.Endpoint{epWarm63, epColdIdle})
		wantWarm63 := 64.0*10.0 + (999.0/rate)*4000.0
		assert.InDelta(t, 1.0, s63[epColdIdle], 1e-9)
		assert.InDelta(t, (4000.0+4000.0)/(wantWarm63+4000.0), s63[epWarm63], 1e-9)
	})

	t.Run("overdue_slot_queue_ordering_is_strictly_monotonic_and_overflow_safe", func(t *testing.T) {
		t.Parallel()
		scorer := tokendelay.NewTokenDelayScorer("slot-delay", tokendelay.Config{MaxNumSeqs: 16})
		req := newPromptRequest(t, 2200)

		ep16 := newTestEndpoint(t, epSpec{name: "ep-16", uTokens: 200, runningReqs: 16, waitingReqs: 0, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		ep18 := newTestEndpoint(t, epSpec{name: "ep-18", uTokens: 200, runningReqs: 16, waitingReqs: 2, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epExtreme := newTestEndpoint(t, epSpec{name: "ep-extreme", uTokens: 200, inflightReqs: math.MaxInt64, runningReqs: 16, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epExtreme, ep18, ep16})

		rate := math.Log(1000.0)
		want16 := 17.0*200.0 + 1000.0*(1.0+rate*0.5)*2200.0
		want18 := 17.0*200.0 + 1000.0*(1.0+rate*2.5)*2200.0
		assert.InDelta(t, 1.0, scores[ep16], 1e-9)
		assert.InDelta(t, (want16+2200.0)/(want18+2200.0), scores[ep18], 1e-9)
		assert.Less(t, scores[ep18], scores[ep16])
		assert.Less(t, scores[epExtreme], scores[ep18])
		assert.Greater(t, scores[epExtreme], 0.0)
		assert.False(t, math.IsNaN(scores[epExtreme]) || math.IsInf(scores[epExtreme], 0))
	})

	t.Run("per_endpoint_max_num_seqs_label_overrides_default", func(t *testing.T) {
		t.Parallel()
		scorer := tokendelay.NewTokenDelayScorer("slot-label", tokendelay.Config{
			MaxNumSeqs:      16,
			MaxNumSeqsLabel: tokendelay.DefaultMaxNumSeqsLabel,
		})
		req := newPromptRequest(t, 2200)

		// Both have 16 running requests, but epBig declares 64 slots via label and epSmall falls back to 16.
		epSmall := newTestEndpoint(t, epSpec{name: "small", labels: map[string]string{tokendelay.DefaultMaxNumSeqsLabel: "bad"}, uTokens: 200, runningReqs: 16, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epBig := newTestEndpoint(t, epSpec{name: "big", labels: map[string]string{tokendelay.DefaultMaxNumSeqsLabel: "64"}, uTokens: 2200, runningReqs: 16, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epSmall, epBig})

		assert.InDelta(t, 1.0, scores[epBig], 1e-9)
		assert.Less(t, scores[epSmall], 0.05)
	})
}

func TestScoreStaticComputeScaling(t *testing.T) {
	t.Parallel()

	t.Run("faster_sku_beats_slower_sku_under_equal_token_load", func(t *testing.T) {
		t.Parallel()
		scorer := tokendelay.NewTokenDelayScorer("hetero-sku", tokendelay.Config{
			PeakPrefillThroughputLabel: "cloud.google.com/gke-accelerator",
			PeakPrefillThroughputByLabel: map[string]float64{
				"nvidia-tesla-a100": 13031,
				"nvidia-h200-141gb": 26062,
			},
		})
		req := newPromptRequest(t, 4000)

		epA100 := newTestEndpoint(t, epSpec{name: "a100", labels: map[string]string{"cloud.google.com/gke-accelerator": "nvidia-tesla-a100"}, qTokens: 4000, uTokens: 4000, runningReqs: 4, kvUsage: 0.20, blockSize: 16, numBlocks: 8361})
		epH200 := newTestEndpoint(t, epSpec{name: "h200", labels: map[string]string{"cloud.google.com/gke-accelerator": "nvidia-h200-141gb"}, qTokens: 4000, uTokens: 4000, runningReqs: 4, kvUsage: 0.20, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epA100, epH200})

		assert.InDelta(t, 1.0, scores[epH200], 1e-9)
		assert.Less(t, scores[epA100], 0.65)
	})

	t.Run("unmapped_sku_falls_back_to_slowest_tier_and_is_scale_invariant", func(t *testing.T) {
		t.Parallel()
		req := newPromptRequest(t, 4000)

		rawScorer := tokendelay.NewTokenDelayScorer("raw-tps", tokendelay.Config{
			PeakPrefillThroughputLabel: "cloud.google.com/gke-accelerator",
			PeakPrefillThroughputByLabel: map[string]float64{
				"nvidia-tesla-a100": 13031,
				"nvidia-h100-80gb":  37832,
			},
		})
		scaledScorer := tokendelay.NewTokenDelayScorer("scaled-tps", tokendelay.Config{
			PeakPrefillThroughputLabel: "cloud.google.com/gke-accelerator",
			PeakPrefillThroughputByLabel: map[string]float64{
				"nvidia-tesla-a100": 1.3031,
				"nvidia-h100-80gb":  3.7832,
			},
		})

		epA100 := newTestEndpoint(t, epSpec{name: "a100", labels: map[string]string{"cloud.google.com/gke-accelerator": "nvidia-tesla-a100"}, qTokens: 4000, uTokens: 4000, runningReqs: 4, kvUsage: 0.20, blockSize: 16, numBlocks: 8361})
		epH100 := newTestEndpoint(t, epSpec{name: "h100", labels: map[string]string{"cloud.google.com/gke-accelerator": "nvidia-h100-80gb"}, qTokens: 4000, uTokens: 4000, runningReqs: 4, kvUsage: 0.20, blockSize: 16, numBlocks: 25000})
		epUnknown := newTestEndpoint(t, epSpec{name: "unknown", labels: map[string]string{"cloud.google.com/gke-accelerator": "nvidia-b200"}, qTokens: 4000, uTokens: 4000, runningReqs: 4, kvUsage: 0.20, blockSize: 16, numBlocks: 8361})

		rawScores := rawScorer.Score(t.Context(), req, []fwksched.Endpoint{epA100, epH100, epUnknown})
		scaledScores := scaledScorer.Score(t.Context(), req, []fwksched.Endpoint{epA100, epH100, epUnknown})

		assert.InDelta(t, 1.0, rawScores[epH100], 1e-9)
		assert.InDelta(t, rawScores[epA100], rawScores[epUnknown], 1e-12)
		assert.Greater(t, rawScores[epUnknown], 0.3)
		for _, ep := range []fwksched.Endpoint{epA100, epH100, epUnknown} {
			assert.InDelta(t, rawScores[ep], scaledScores[ep], 1e-12)
		}
	})

	t.Run("unmapped_numeric_tier_does_not_parse_as_raw_float_when_map_is_configured", func(t *testing.T) {
		t.Parallel()
		req := newPromptRequest(t, 4000)

		scorer := tokendelay.NewTokenDelayScorer("tier-map", tokendelay.Config{
			PeakPrefillThroughputLabel: "gpu-tier",
			PeakPrefillThroughputByLabel: map[string]float64{
				"2": 13031,
				"3": 37832,
			},
		})
		epTier2 := newTestEndpoint(t, epSpec{name: "tier2", labels: map[string]string{"gpu-tier": "2"}, qTokens: 4000, uTokens: 4000, runningReqs: 4, kvUsage: 0.20, blockSize: 16, numBlocks: 8361})
		epTier3 := newTestEndpoint(t, epSpec{name: "tier3", labels: map[string]string{"gpu-tier": "3"}, qTokens: 4000, uTokens: 4000, runningReqs: 4, kvUsage: 0.20, blockSize: 16, numBlocks: 25000})
		epUnmappedNumeric := newTestEndpoint(t, epSpec{name: "tier1", labels: map[string]string{"gpu-tier": "1"}, qTokens: 4000, uTokens: 4000, runningReqs: 4, kvUsage: 0.20, blockSize: 16, numBlocks: 8361})

		scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epTier2, epTier3, epUnmappedNumeric})
		assert.InDelta(t, 1.0, scores[epTier3], 1e-9)
		assert.InDelta(t, scores[epTier2], scores[epUnmappedNumeric], 1e-12)
		assert.Greater(t, scores[epUnmappedNumeric], 0.3)
	})

	t.Run("numeric_label_fallback_and_non_finite_guards", func(t *testing.T) {
		t.Parallel()
		scorer := tokendelay.NewTokenDelayScorer("numeric-tps", tokendelay.Config{
			PeakPrefillThroughputLabel: "llm-d.ai/peak-prefill-tps",
		})
		req := newPromptRequest(t, 4000)

		epFast := newTestEndpoint(t, epSpec{name: "fast", labels: map[string]string{"llm-d.ai/peak-prefill-tps": "2.0"}, uTokens: 4000, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epSlow := newTestEndpoint(t, epSpec{name: "slow", labels: map[string]string{"llm-d.ai/peak-prefill-tps": "1.0"}, uTokens: 4000, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epBad := newTestEndpoint(t, epSpec{name: "bad", labels: map[string]string{"llm-d.ai/peak-prefill-tps": "not-a-float"}, uTokens: 4000, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epInf := newTestEndpoint(t, epSpec{name: "inf", labels: map[string]string{"llm-d.ai/peak-prefill-tps": "Inf"}, uTokens: 4000, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epNaN := newTestEndpoint(t, epSpec{name: "nan", labels: map[string]string{"llm-d.ai/peak-prefill-tps": "NaN"}, uTokens: 4000, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epNeg := newTestEndpoint(t, epSpec{name: "neg", labels: map[string]string{"llm-d.ai/peak-prefill-tps": "-2.0"}, uTokens: 4000, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epNoMeta := newTestEndpoint(t, epSpec{nilMetadata: true, uTokens: 4000, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})
		epEmptyLabel := newTestEndpoint(t, epSpec{name: "empty", uTokens: 4000, kvUsage: 0.10, blockSize: 16, numBlocks: 25000})

		all := []fwksched.Endpoint{epFast, epSlow, epBad, epInf, epNaN, epNeg, epNoMeta, epEmptyLabel}
		scores := scorer.Score(t.Context(), req, all)
		assert.InDelta(t, 1.0, scores[epFast], 1e-9)
		assert.Less(t, scores[epSlow], scores[epFast])
		for _, ep := range []fwksched.Endpoint{epBad, epInf, epNaN, epNeg, epNoMeta, epEmptyLabel} {
			assert.InDelta(t, scores[epSlow], scores[ep], 1e-9)
		}
	})

	t.Run("caller_throughput_map_mutation_is_isolated", func(t *testing.T) {
		t.Parallel()
		byLabel := map[string]float64{"slow": 1.0, "fast": 4.0}
		scorer := tokendelay.NewTokenDelayScorer("cloned-map", tokendelay.Config{
			PeakPrefillThroughputLabel:   "sku",
			PeakPrefillThroughputByLabel: byLabel,
		})
		byLabel["slow"] = 100.0
		delete(byLabel, "fast")

		epSlow := newTestEndpoint(t, epSpec{name: "slow", labels: map[string]string{"sku": "slow"}, uTokens: 4000, kvUsage: 0.0, blockSize: 16, numBlocks: 25000})
		epFast := newTestEndpoint(t, epSpec{name: "fast", labels: map[string]string{"sku": "fast"}, uTokens: 4000, kvUsage: 0.0, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), newPromptRequest(t, 4000), []fwksched.Endpoint{epSlow, epFast})
		assert.InDelta(t, 1.0, scores[epFast], 1e-9)
		assert.InDelta(t, (4000.0+4000.0)/(16000.0+4000.0), scores[epSlow], 1e-9)
	})

	t.Run("configured_throughput_label_with_no_matches_weights_equally", func(t *testing.T) {
		t.Parallel()
		scorer := tokendelay.NewTokenDelayScorer("unmatched-all", tokendelay.Config{
			PeakPrefillThroughputLabel:   "sku",
			PeakPrefillThroughputByLabel: map[string]float64{"h100": 3.0},
		})
		epA := newTestEndpoint(t, epSpec{name: "a", labels: map[string]string{"sku": "other"}, uTokens: 2000, kvUsage: 0.0, blockSize: 16, numBlocks: 25000})
		epB := newTestEndpoint(t, epSpec{name: "b", uTokens: 2000, kvUsage: 0.0, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), newPromptRequest(t, 2000), []fwksched.Endpoint{epA, epB})
		assert.InDelta(t, 1.0, scores[epA], 1e-9)
		assert.InDelta(t, 1.0, scores[epB], 1e-9)
	})
}

func TestScoreHeterogeneousGPUs(t *testing.T) {
	t.Parallel()

	scorer := tokendelay.NewTokenDelayScorer("token-delay", tokendelay.Config{})
	req := newPromptRequest(t, 8633)

	t.Run("unsaturated_larger_gpu_beats_full_smaller_gpu", func(t *testing.T) {
		t.Parallel()
		for _, h200N := range []int{16, 48} {
			ep40Full := newTestEndpoint(t, epSpec{name: "a100-40-full", uTokens: 8633, runningReqs: 16, kvUsage: 1.00, blockSize: 16, numBlocks: 8361})
			epH200Free := newTestEndpoint(t, epSpec{name: "h200-free", uTokens: 8633, runningReqs: h200N, kvUsage: 0.95, blockSize: 16, numBlocks: 25000})
			scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{ep40Full, epH200Free})
			assert.Greater(t, scores[epH200Free], scores[ep40Full], "h200 n=%d", h200N)
		}

		ep40Full := newTestEndpoint(t, epSpec{name: "a100-40-full", uTokens: 8633, runningReqs: 16, kvUsage: 1.00, blockSize: 16, numBlocks: 8361})
		ep80Free := newTestEndpoint(t, epSpec{name: "a100-80-free", uTokens: 8633, runningReqs: 32, kvUsage: 0.955, blockSize: 16, numBlocks: 16722})
		s4080 := scorer.Score(t.Context(), req, []fwksched.Endpoint{ep40Full, ep80Free})
		assert.Greater(t, s4080[ep80Free], s4080[ep40Full])
	})

	t.Run("equally_saturated_heterogeneous_peers_preserve_warm_hits", func(t *testing.T) {
		t.Parallel()
		epH200Warm := newTestEndpoint(t, epSpec{name: "h200-warm", uTokens: 1233, runningReqs: 48, kvUsage: 0.99, blockSize: 16, numBlocks: 25000})
		ep40Cold := newTestEndpoint(t, epSpec{name: "a100-cold", uTokens: 8633, runningReqs: 16, kvUsage: 0.99, blockSize: 16, numBlocks: 8361})
		sb1 := scorer.Score(t.Context(), req, []fwksched.Endpoint{epH200Warm, ep40Cold})
		assert.Greater(t, sb1[epH200Warm], sb1[ep40Cold])

		ep40Warm := newTestEndpoint(t, epSpec{name: "a100-warm", uTokens: 1233, runningReqs: 16, kvUsage: 0.99, blockSize: 16, numBlocks: 8361})
		epH200Cold := newTestEndpoint(t, epSpec{name: "h200-cold", uTokens: 8633, runningReqs: 48, kvUsage: 0.99, blockSize: 16, numBlocks: 25000})
		sb2 := scorer.Score(t.Context(), req, []fwksched.Endpoint{ep40Warm, epH200Cold})
		assert.Greater(t, sb2[ep40Warm], sb2[epH200Cold])
	})
}

func TestScoreScrapeJitterAndShortPrompts(t *testing.T) {
	t.Parallel()

	scorer := tokendelay.NewTokenDelayScorer("token-delay", tokendelay.Config{})

	t.Run("long_prompt_scrape_jitter_preserves_warm_prefix", func(t *testing.T) {
		t.Parallel()
		reqLong := newPromptRequest(t, 8633)
		for _, pair := range [][2]float64{{0.995, 0.93}, {0.9988, 0.95}, {1.00, 0.94}} {
			epWarm := newTestEndpoint(t, epSpec{name: "warm", uTokens: 1233, runningReqs: 25, kvUsage: pair[0], blockSize: 16, numBlocks: 8361})
			epCold := newTestEndpoint(t, epSpec{name: "cold", uTokens: 8633, runningReqs: 25, kvUsage: pair[1], blockSize: 16, numBlocks: 8361})
			scores := scorer.Score(t.Context(), reqLong, []fwksched.Endpoint{epWarm, epCold})
			assert.InDelta(t, 1.0, scores[epWarm], 1e-9, "long warm=%.4f cold=%.4f", pair[0], pair[1])
			assert.Less(t, scores[epCold], 0.5, "long warm=%.4f cold=%.4f", pair[0], pair[1])
		}
	})

	t.Run("short_prompt_scrape_jitter_preserves_warm_prefix", func(t *testing.T) {
		t.Parallel()
		reqShort := newPromptRequest(t, 128)
		for _, tc := range []struct {
			wKV, cKV float64
			wU       int64
		}{
			{0.999, 0.960, 16},
			{0.995, 0.980, 16},
			{0.995, 0.980, 64},
		} {
			epWarm := newTestEndpoint(t, epSpec{name: "short-warm", uTokens: tc.wU, runningReqs: 16, kvUsage: tc.wKV, blockSize: 16, numBlocks: 8361})
			epCold := newTestEndpoint(t, epSpec{name: "short-cold", uTokens: 128, runningReqs: 16, kvUsage: tc.cKV, blockSize: 16, numBlocks: 8361})
			scores := scorer.Score(t.Context(), reqShort, []fwksched.Endpoint{epWarm, epCold})
			assert.Greater(t, scores[epWarm], scores[epCold], "short wKV=%.3f cKV=%.3f wU=%d", tc.wKV, tc.cKV, tc.wU)
		}
	})

	t.Run("long_packed_endpoint_rejects_short_chat_over_idle_peer", func(t *testing.T) {
		t.Parallel()
		req := newPromptRequest(t, 128)
		ep99 := newTestEndpoint(t, epSpec{name: "ep-99", uTokens: 128, runningReqs: 1, kvUsage: 0.99, blockSize: 16, numBlocks: 8361})
		ep50 := newTestEndpoint(t, epSpec{name: "ep-50", uTokens: 128, runningReqs: 1, kvUsage: 0.50, blockSize: 16, numBlocks: 8361})
		ep05 := newTestEndpoint(t, epSpec{name: "ep-05", uTokens: 128, runningReqs: 10, kvUsage: 0.05, blockSize: 16, numBlocks: 8361})
		scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{ep99, ep50, ep05})
		assert.Less(t, scores[ep99], scores[ep50])
		assert.Less(t, scores[ep99], scores[ep05])
	})
}

func TestScoreMonotonicityAndBounds(t *testing.T) {
	t.Parallel()

	scorer := tokendelay.NewTokenDelayScorer("token-delay", tokendelay.Config{})
	req := newPromptRequest(t, 8000)

	t.Run("monotonic_across_kv_usage_sizes_and_concurrency", func(t *testing.T) {
		t.Parallel()
		epRef := newTestEndpoint(t, epSpec{name: "ref", uTokens: 1200, runningReqs: 8, kvUsage: 0.50, blockSize: 16, numBlocks: 8361})
		for _, numBlk := range []int{8361, 16722, 25000} {
			for _, nRun := range []int{0, 1, 2, 8, 16, 48} {
				prevScore := 2.0
				for step := 0; step <= 50; step++ {
					kv := float64(step) / 50.0
					epTest := newTestEndpoint(t, epSpec{name: "test", uTokens: 1200, runningReqs: nRun, kvUsage: kv, blockSize: 16, numBlocks: numBlk})
					scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epRef, epTest})
					s := scores[epTest]
					assert.False(t, math.IsNaN(s) || math.IsInf(s, 0), "blk=%d n=%d kv=%.2f", numBlk, nRun, kv)
					assert.Greater(t, s, 0.0, "blk=%d n=%d kv=%.2f", numBlk, nRun, kv)
					assert.LessOrEqual(t, s, prevScore+1e-12, "blk=%d n=%d kv=%.2f", numBlk, nRun, kv)
					prevScore = s
				}
			}
		}
	})

	t.Run("out_of_range_kv_usage_clamps_to_unit_interval", func(t *testing.T) {
		t.Parallel()
		epOver := newTestEndpoint(t, epSpec{name: "over", uTokens: 8000, runningReqs: 16, kvUsage: 1.15, blockSize: 16, numBlocks: 8361})
		epFull := newTestEndpoint(t, epSpec{name: "full", uTokens: 8000, runningReqs: 16, kvUsage: 1.00, blockSize: 16, numBlocks: 8361})
		so := scorer.Score(t.Context(), req, []fwksched.Endpoint{epOver, epFull})
		assert.InDelta(t, so[epOver], so[epFull], 1e-12)

		epNeg := newTestEndpoint(t, epSpec{name: "neg", uTokens: 8000, runningReqs: 16, kvUsage: -0.25, blockSize: 16, numBlocks: 8361})
		epZero := newTestEndpoint(t, epSpec{name: "zero", uTokens: 8000, runningReqs: 16, kvUsage: 0.0, blockSize: 16, numBlocks: 8361})
		sz := scorer.Score(t.Context(), req, []fwksched.Endpoint{epNeg, epZero})
		assert.InDelta(t, sz[epNeg], sz[epZero], 1e-12)
	})

	t.Run("prompt_larger_than_kv_capacity_stays_finite", func(t *testing.T) {
		t.Parallel()
		epA := newTestEndpoint(t, epSpec{name: "warm", uTokens: 500, kvUsage: 0.80, blockSize: 16, numBlocks: 512})
		epB := newTestEndpoint(t, epSpec{name: "cold", uTokens: 20000, kvUsage: 0.80, blockSize: 16, numBlocks: 512})
		scores := scorer.Score(t.Context(), newPromptRequest(t, 20000), []fwksched.Endpoint{epA, epB})
		assert.InDelta(t, 1.0, scores[epA], 1e-9)
		assert.Less(t, scores[epB], 1.0)
		assert.False(t, math.IsNaN(scores[epB]) || math.IsInf(scores[epB], 0))
	})
}

func TestScoreCoreInvariants(t *testing.T) {
	t.Parallel()

	scorer := tokendelay.NewTokenDelayScorer("token-delay", tokendelay.Config{})

	t.Run("waiting_requests_do_not_inflate_decode_stall", func(t *testing.T) {
		t.Parallel()
		epA := newTestEndpoint(t, epSpec{name: "a", qTokens: 5000, inflightReqs: 400, uTokens: 1000, runningReqs: 10, kvUsage: 0.50, blockSize: 16, numBlocks: 25000})
		epB := newTestEndpoint(t, epSpec{name: "b", qTokens: 5000, inflightReqs: 10, uTokens: 1000, runningReqs: 10, kvUsage: 0.50, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), newPromptRequest(t, 1000), []fwksched.Endpoint{epA, epB})
		assert.InDelta(t, scores[epA], scores[epB], 1e-9)
	})

	t.Run("full_prompt_hit_still_deflects_off_saturated_kv", func(t *testing.T) {
		t.Parallel()
		epFull := newTestEndpoint(t, epSpec{name: "full", uTokens: 0, kvUsage: 0.99, blockSize: 16, numBlocks: 25000})
		epFree := newTestEndpoint(t, epSpec{name: "free", uTokens: 0, kvUsage: 0.20, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), newPromptRequest(t, 4096), []fwksched.Endpoint{epFull, epFree})
		assert.InDelta(t, 1.0, scores[epFree], 1e-9)
		assert.Less(t, scores[epFull], 0.9)
	})

	t.Run("saturated_outlier_does_not_compress_healthy_peers", func(t *testing.T) {
		t.Parallel()
		epBest := newTestEndpoint(t, epSpec{name: "best", qTokens: 0, uTokens: 1000, kvUsage: 0.20, blockSize: 16, numBlocks: 25000})
		epBusy := newTestEndpoint(t, epSpec{name: "busy", qTokens: 10000, uTokens: 1000, kvUsage: 0.20, blockSize: 16, numBlocks: 25000})
		epOOM := newTestEndpoint(t, epSpec{name: "oom", qTokens: 0, uTokens: 1000, kvUsage: 1.0, blockSize: 16, numBlocks: 25000})
		req := newPromptRequest(t, 4000)

		scoresTwo := scorer.Score(t.Context(), req, []fwksched.Endpoint{epBest, epBusy})
		scoresThree := scorer.Score(t.Context(), req, []fwksched.Endpoint{epBest, epBusy, epOOM})

		assert.InDelta(t, scoresTwo[epBest], scoresThree[epBest], 1e-9)
		assert.InDelta(t, scoresTwo[epBusy], scoresThree[epBusy], 1e-9)
		assert.Less(t, scoresThree[epOOM], 0.01)
		assert.False(t, math.IsNaN(scoresThree[epOOM]) || math.IsInf(scoresThree[epOOM], 0))
	})

	t.Run("saturated_warm_drains_to_recovering_peer", func(t *testing.T) {
		t.Parallel()
		req := newPromptRequest(t, 8633)
		for _, coldKV := range []float64{0.0, 0.05, 0.30, 0.50} {
			epWarm := newTestEndpoint(t, epSpec{name: "warm-sat", uTokens: 1233, runningReqs: 25, kvUsage: 0.99, blockSize: 16, numBlocks: 8361})
			epFresh := newTestEndpoint(t, epSpec{name: "fresh", uTokens: 8633, runningReqs: 5, kvUsage: coldKV, blockSize: 16, numBlocks: 8361})
			scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epWarm, epFresh})
			assert.InDelta(t, 1.0, scores[epFresh], 1e-9, "coldKV=%.2f", coldKV)
			assert.Less(t, scores[epWarm], scores[epFresh], "coldKV=%.2f", coldKV)
		}
	})

	t.Run("prompt_scale_prevents_idle_score_cliff", func(t *testing.T) {
		t.Parallel()
		epA := newTestEndpoint(t, epSpec{name: "a", qTokens: 0, uTokens: 0, kvUsage: 0.0, blockSize: 16, numBlocks: 25000})
		epB := newTestEndpoint(t, epSpec{name: "b", qTokens: 100, uTokens: 0, kvUsage: 0.0, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), newPromptRequest(t, 10000), []fwksched.Endpoint{epA, epB})
		assert.InDelta(t, 1.0, scores[epA], 1e-9)
		assert.Greater(t, scores[epB], 0.98)
	})

	t.Run("full_kv_saturation_hits_exact_1000x_ceiling", func(t *testing.T) {
		t.Parallel()
		// L_idle = 400; L_full = (1 + 16 + 1000) * 400 = 406800; m = 4000.
		epIdle := newTestEndpoint(t, epSpec{name: "idle", uTokens: 400, runningReqs: 0, kvUsage: 0.0, blockSize: 16, numBlocks: 8361})
		epFull := newTestEndpoint(t, epSpec{name: "full", uTokens: 400, runningReqs: 16, kvUsage: 1.0, blockSize: 16, numBlocks: 8361})
		scores := scorer.Score(t.Context(), newPromptRequest(t, 4000), []fwksched.Endpoint{epIdle, epFull})
		assert.InDelta(t, 1.0, scores[epIdle], 1e-9)
		assert.InDelta(t, (400.0+4000.0)/(406800.0+4000.0), scores[epFull], 1e-9)
	})

	t.Run("uncached_tokens_exceeding_prompt_tokens_sets_prompt_scale", func(t *testing.T) {
		t.Parallel()
		// promptTokens=1000 < maxUncached=5000, so promptScale must be 5000 (not 1000).
		epWarm := newTestEndpoint(t, epSpec{name: "warm", uTokens: 1000, kvUsage: 0.0, blockSize: 16, numBlocks: 25000})
		epCold := newTestEndpoint(t, epSpec{name: "cold", uTokens: 5000, kvUsage: 0.0, blockSize: 16, numBlocks: 25000})
		scores := scorer.Score(t.Context(), newPromptRequest(t, 1000), []fwksched.Endpoint{epWarm, epCold})
		assert.InDelta(t, 1.0, scores[epWarm], 1e-9)
		assert.InDelta(t, (1000.0+5000.0)/(5000.0+5000.0), scores[epCold], 1e-9)
	})
}

func TestScoreFallbacksAndDefensiveInputs(t *testing.T) {
	t.Parallel()

	scorer := tokendelay.NewTokenDelayScorer("token-delay", tokendelay.Config{})

	t.Run("capacity_fallbacks_and_non_finite_kv_usage", func(t *testing.T) {
		t.Parallel()
		epOffload := newTestEndpoint(t, epSpec{name: "offload", uTokens: 4000, runningReqs: 4, kvUsage: 0.95, kvMaxTokens: 20000})
		epNoCap95 := newTestEndpoint(t, epSpec{name: "nocap-95", uTokens: 4000, runningReqs: 4, kvUsage: 0.95})
		epNoCapIdle := newTestEndpoint(t, epSpec{name: "nocap-idle", uTokens: 4000, kvUsage: 0.0})
		epNoCapFull := newTestEndpoint(t, epSpec{name: "nocap-full", uTokens: 4000, kvUsage: 1.0})
		epNaN := newTestEndpoint(t, epSpec{name: "nan", uTokens: 4000, kvUsage: math.NaN(), blockSize: 16, numBlocks: 8361})
		epPosInf := newTestEndpoint(t, epSpec{name: "pos-inf", uTokens: 4000, kvUsage: math.Inf(1), blockSize: 16, numBlocks: 8361})
		epNegInf := newTestEndpoint(t, epSpec{name: "neg-inf", uTokens: 4000, kvUsage: math.Inf(-1), blockSize: 16, numBlocks: 8361})
		epUnupdated := newTestEndpoint(t, epSpec{name: "unupdated", qTokens: 2000, uTokens: 4000, unupdatedMetric: true})
		epNilMetrics := newTestEndpoint(t, epSpec{name: "nil-metrics", qTokens: 2000, uTokens: 4000, nilMetrics: true})

		all := []fwksched.Endpoint{epOffload, epNoCap95, epNoCapIdle, epNoCapFull, epNaN, epPosInf, epNegInf, epUnupdated, epNilMetrics}
		scores := scorer.Score(t.Context(), newPromptRequest(t, 16000), all)
		for _, ep := range all {
			assert.Greater(t, scores[ep], 0.0)
			assert.LessOrEqual(t, scores[ep], 1.0)
			assert.False(t, math.IsNaN(scores[ep]) || math.IsInf(scores[ep], 0))
		}
		assert.InDelta(t, 1.0, scores[epNoCapIdle], 1e-9)
		assert.InDelta(t, scores[epNoCapIdle], scores[epNaN], 1e-9)
		assert.InDelta(t, scores[epNoCapIdle], scores[epNegInf], 1e-9)
		assert.InDelta(t, scores[epNoCapFull], scores[epPosInf], 1e-9)
		assert.InDelta(t, scores[epUnupdated], scores[epNilMetrics], 1e-9)
		// KvCacheMaxTokenCapacity uses finite runway + uTokens jump, charging more than the capacity-free margin at identical kvUsage.
		assert.Less(t, scores[epOffload], scores[epNoCap95]*0.7)
		assert.Greater(t, scores[epUnupdated], scores[epNoCap95])
		assert.Greater(t, scores[epOffload], scores[epNoCapFull])
	})

	t.Run("empty_nil_and_missing_attributes", func(t *testing.T) {
		t.Parallel()
		assert.Empty(t, scorer.Score(t.Context(), nil, nil))
		assert.Empty(t, scorer.Score(t.Context(), nil, []fwksched.Endpoint{nil}))

		epMissing := newTestEndpoint(t, epSpec{name: "missing", omitAttrs: true, kvUsage: 0.25, blockSize: 16, numBlocks: 25000})
		epTypedNil := newTestEndpoint(t, epSpec{name: "typed-nil", omitAttrs: true, kvUsage: 0.25, blockSize: 16, numBlocks: 25000})
		var nilLoad *attrconcurrency.InFlightLoad
		var nilUncached *attrconcurrency.UncachedRequestTokens
		epTypedNil.Put(attrconcurrency.InFlightLoadDataKey, nilLoad)
		epTypedNil.Put(attrconcurrency.UncachedRequestTokensDataKey, nilUncached)

		scores := scorer.Score(t.Context(), nil, []fwksched.Endpoint{nil, epMissing, epTypedNil})
		assert.Len(t, scores, 2)
		assert.InDelta(t, 1.0, scores[epMissing], 1e-9)
		assert.InDelta(t, 1.0, scores[epTypedNil], 1e-9)
	})

	t.Run("debug_logging_emits_fields_and_handles_nil_metadata", func(t *testing.T) {
		t.Parallel()
		var lines []string
		logger := funcr.New(func(_, args string) {
			lines = append(lines, args)
		}, funcr.Options{Verbosity: int(logutil.DEBUG)})
		ctx := log.IntoContext(t.Context(), logger)

		epNamed := newTestEndpoint(t, epSpec{name: "ep-1", qTokens: 1000, uTokens: 500, runningReqs: 4, kvUsage: 0.60, blockSize: 16, numBlocks: 8361})
		epNoMeta := newTestEndpoint(t, epSpec{nilMetadata: true, qTokens: 0, uTokens: 500, unupdatedMetric: true})
		scores := scorer.Score(ctx, newPromptRequest(t, 2000), []fwksched.Endpoint{epNamed, epNoMeta})

		assert.Len(t, scores, 2)
		require.Len(t, lines, 2)
		assert.Contains(t, lines[0], "TokenDelayScorer scoring")
		assert.Contains(t, lines[0], "default/ep-1")
		assert.Contains(t, lines[0], `"metricsUpdated"=true`)
		assert.Contains(t, lines[0], `"nTotal"=4`)
		assert.Contains(t, lines[0], `"maxSeqs"=0`)
		assert.Contains(t, lines[0], `"promptScale"=2000`)
		assert.Contains(t, lines[0], "lambdaKV")
		assert.Contains(t, lines[0], "lambdaSlot")
		assert.Contains(t, lines[1], `"endpoint"=""`)
		assert.Contains(t, lines[1], `"metricsUpdated"=false`)
	})
}

func FuzzTokenDelayScorerScore(f *testing.F) {
	f.Add(int64(0), int64(1200), 10, 0.50, 16, 8361, int64(5000), int64(8000), 25, 0.95, 16, 25000, 8000, 16)
	f.Add(int64(-100), int64(-50), -5, -0.5, 0, 0, int64(100000), int64(0), 0, 1.5, 16, 1, 0, 0)
	f.Add(int64(0), int64(16), 1, 0.999, 16, 8361, int64(0), int64(128), 16, 0.96, 16, 8361, 128, 64)

	f.Fuzz(func(t *testing.T,
		qA, uA int64, nA int, kvA float64, blkA, numBlkA int,
		qB, uB int64, nB int, kvB float64, blkB, numBlkB int,
		promptLen, maxSeqs int,
	) {
		promptLen = max(0, min(promptLen, 4096))
		maxSeqs = max(0, min(maxSeqs, 256))
		req := newPromptRequest(t, promptLen)
		scorer := tokendelay.NewTokenDelayScorer("fuzz-delay", tokendelay.Config{MaxNumSeqs: maxSeqs})

		epA := newTestEndpoint(t, epSpec{name: "a", qTokens: qA, uTokens: uA, runningReqs: nA, kvUsage: kvA, blockSize: blkA, numBlocks: numBlkA})
		epB := newTestEndpoint(t, epSpec{name: "b", qTokens: qB, uTokens: uB, runningReqs: nB, kvUsage: kvB, blockSize: blkB, numBlocks: numBlkB})

		scores := scorer.Score(t.Context(), req, []fwksched.Endpoint{epA, epB})
		require.Len(t, scores, 2)

		sA, sB := scores[epA], scores[epB]
		for name, s := range map[string]float64{"a": sA, "b": sB} {
			if math.IsNaN(s) || math.IsInf(s, 0) || s <= 0.0 || s > 1.0 {
				t.Fatalf("endpoint %s produced out-of-range score %v", name, s)
			}
		}
		if max(sA, sB) < 1.0-1e-9 {
			t.Fatalf("expected lowest-cost endpoint to score 1.0, got a=%v b=%v", sA, sB)
		}

		if !math.IsNaN(kvA) && kvA >= 0.0 && kvA < 1.0 {
			higherKV := min(1.0, kvA+0.05)
			epAHi := newTestEndpoint(t, epSpec{name: "a-hi", qTokens: qA, uTokens: uA, runningReqs: nA, kvUsage: higherKV, blockSize: blkA, numBlocks: numBlkA})
			scoresHi := scorer.Score(t.Context(), req, []fwksched.Endpoint{epAHi, epB})
			if scoresHi[epAHi] > sA+1e-9 {
				t.Fatalf("monotonicity violation: kv %.6f -> %.6f raised score %v -> %v", kvA, higherKV, sA, scoresHi[epAHi])
			}
		}
	})
}

func BenchmarkTokenDelayScorerScore(b *testing.B) {
	scorer := tokendelay.NewTokenDelayScorer("bench-delay", tokendelay.Config{MaxNumSeqs: 64})
	req := newPromptRequest(b, 8192)
	ctx := b.Context()

	for _, count := range []int{8, 64} {
		b.Run(fmt.Sprintf("endpoints_%d", count), func(b *testing.B) {
			eps := make([]fwksched.Endpoint, count)
			for i := range count {
				eps[i] = newTestEndpoint(b, epSpec{
					name:        fmt.Sprintf("ep-%d", i),
					qTokens:     int64(i * 512),
					uTokens:     int64(1024 + (i%4)*1024),
					runningReqs: 4 + i%24,
					kvUsage:     0.20 + 0.75*float64(i)/float64(count),
					blockSize:   16,
					numBlocks:   25000,
				})
			}

			b.ReportAllocs()
			for b.Loop() {
				_ = scorer.Score(ctx, req, eps)
			}
		})
	}
}
