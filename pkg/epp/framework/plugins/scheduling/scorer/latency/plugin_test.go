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

package latency

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrlatency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/latency"
)

func makeLatencyScorerEndpoint(name string, kvCache float64, queueSize, runningReqs int) fwksched.Endpoint {
	return fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name}},
		scraped(fwkdl.Metrics{
			KVCacheUsagePercent: kvCache,
			WaitingQueueSize:    queueSize,
			RunningRequestsSize: runningReqs,
		}, []fwkdl.ScalarField{
			fwkdl.ScalarFieldWaitingQueueSize,
			fwkdl.ScalarFieldRunningRequestsSize,
			fwkdl.ScalarFieldKVCacheUsagePercent,
		}, nil),
		nil,
	)
}

// scraped returns m as left by two scrapes: the latest one reported the latest
// fields, and the one before it reported the older fields.
func scraped(m fwkdl.Metrics, latest, older []fwkdl.ScalarField) *fwkdl.Metrics {
	values := map[fwkdl.ScalarField]float64{
		fwkdl.ScalarFieldWaitingQueueSize:    float64(m.WaitingQueueSize),
		fwkdl.ScalarFieldRunningRequestsSize: float64(m.RunningRequestsSize),
		fwkdl.ScalarFieldKVCacheUsagePercent: m.KVCacheUsagePercent,
	}
	m.UpdateTime = time.Now()
	previous := fwkdl.NewScalarSampleUpdate(nil, "vllm", m.UpdateTime.Add(-time.Second), 0)
	for _, field := range older {
		previous.Observe(field, values[field])
	}
	current := fwkdl.NewScalarSampleUpdate(previous.Result(), "vllm", m.UpdateTime, 0)
	for _, field := range latest {
		current.Observe(field, values[field])
	}
	m.ScalarSamples = current.Result()
	return &m
}

func setLatencyPrediction(ep fwksched.Endpoint, ttftValid, tpotValid bool, ttftHeadroom, tpotHeadroom, ttft, tpot float64) {
	ep.Put(attrlatency.LatencyPredictionInfoDataKey,
		attrlatency.NewLatencyPredictionInfo(ttftValid, tpotValid, ttftHeadroom, tpotHeadroom, ttft, tpot, 0))
}

// noExploreConfig returns default config for deterministic tests.
func noExploreConfig() Config {
	return DefaultConfig
}

func TestScorePositiveHeadroom(t *testing.T) {
	scorer := NewPlugin(noExploreConfig())

	ep1 := makeLatencyScorerEndpoint("pod1", 0.3, 0, 5)
	ep2 := makeLatencyScorerEndpoint("pod2", 0.5, 0, 8)

	// pod1: lots of headroom, pod2: less headroom. Both positive.
	setLatencyPrediction(ep1, true, true, 100, 20, 50, 10)
	setLatencyPrediction(ep2, true, true, 30, 5, 120, 25)

	endpoints := []fwksched.Endpoint{ep1, ep2}
	scores := scorer.Score(context.Background(), nil, endpoints)

	s1, s2 := scores[ep1], scores[ep2]

	// Both should have non-zero scores (positive tier selected).
	if s1 == 0 || s2 == 0 {
		t.Fatalf("positive endpoints should have non-zero scores: pod1=%f, pod2=%f", s1, s2)
	}

	t.Logf("pod1 score=%f, pod2 score=%f", s1, s2)
}

func TestScoreNegativeOnly(t *testing.T) {
	scorer := NewPlugin(noExploreConfig())

	ep1 := makeLatencyScorerEndpoint("pod1", 0.5, 0, 5)
	ep2 := makeLatencyScorerEndpoint("pod2", 0.6, 0, 8)

	// Both negative headroom — only negative tier available.
	setLatencyPrediction(ep1, false, false, -10, -5, 110, 35)
	setLatencyPrediction(ep2, false, false, -100, -30, 200, 60)

	endpoints := []fwksched.Endpoint{ep1, ep2}
	scores := scorer.Score(context.Background(), nil, endpoints)

	s1, s2 := scores[ep1], scores[ep2]

	// Both should have non-zero scores.
	if s1 == 0 || s2 == 0 {
		t.Fatalf("negative endpoints should have non-zero scores: pod1=%f, pod2=%f", s1, s2)
	}

	// pod1 has less violation → should score higher.
	if s1 <= s2 {
		t.Errorf("pod1 (less violation) should score higher: pod1=%f, pod2=%f", s1, s2)
	}

	t.Logf("pod1 score=%f, pod2 score=%f", s1, s2)
}

func TestScoreTierSplit(t *testing.T) {
	// The scorer expects upstream filters to have separated tiers.
	// Test with only positive endpoints (typical after tier filter selects positive).
	scorer := NewPlugin(noExploreConfig())

	ep1 := makeLatencyScorerEndpoint("ep1", 0.3, 0, 5)
	ep2 := makeLatencyScorerEndpoint("ep2", 0.5, 0, 8)

	setLatencyPrediction(ep1, true, true, 10, 2, 90, 28)
	setLatencyPrediction(ep2, true, true, 50, 10, 50, 20)

	endpoints := []fwksched.Endpoint{ep1, ep2}
	scores := scorer.Score(context.Background(), nil, endpoints)

	s1, s2 := scores[ep1], scores[ep2]

	// Both should be scored.
	if s1 == 0 {
		t.Errorf("ep1 should have non-zero score: %f", s1)
	}
	if s2 == 0 {
		t.Errorf("ep2 should have non-zero score: %f", s2)
	}

	// ep1 has less headroom (10 vs 50), so with "least" strategy it should score higher.
	if s1 <= s2 {
		t.Errorf("ep1 (less headroom) should score higher with 'least' strategy: ep1=%f, ep2=%f", s1, s2)
	}

	t.Logf("ep1 score=%f, ep2 score=%f", s1, s2)
}

func TestScoreIdlePodPreference(t *testing.T) {
	scorer := NewPlugin(noExploreConfig())

	epBusy := makeLatencyScorerEndpoint("busy", 0.5, 0, 5)
	epIdle := makeLatencyScorerEndpoint("idle", 0.5, 0, 0) // 0 running requests

	// Same predictions — both negative, same deficit.
	// Use dispatch count for idle detection (matches EPP internal queue).
	epBusy.Put(attrlatency.LatencyPredictionInfoDataKey,
		attrlatency.NewLatencyPredictionInfo(false, false, -50, -10, 150, 40, 5))
	epIdle.Put(attrlatency.LatencyPredictionInfoDataKey,
		attrlatency.NewLatencyPredictionInfo(false, false, -50, -10, 150, 40, 0))

	endpoints := []fwksched.Endpoint{epBusy, epIdle}
	scores := scorer.Score(context.Background(), nil, endpoints)

	sBusy, sIdle := scores[epBusy], scores[epIdle]

	// Idle pod should be strictly preferred (selected tier, busy excluded).
	if sIdle == 0 {
		t.Errorf("idle pod should have non-zero score: %f", sIdle)
	}
	if sBusy != 0 {
		t.Errorf("busy pod should have zero score when idle pods available: %f", sBusy)
	}

	t.Logf("busy score=%f, idle score=%f", sBusy, sIdle)
}

func TestScoreHierarchicalBuckets(t *testing.T) {
	scorer := NewPlugin(noExploreConfig())

	// All negative, all busy — hierarchical buckets apply.
	epBothNeg := makeLatencyScorerEndpoint("both-neg", 0.5, 0, 5)
	epTTFTNeg := makeLatencyScorerEndpoint("ttft-neg", 0.4, 0, 3)
	epTPOTNeg := makeLatencyScorerEndpoint("tpot-neg", 0.6, 0, 4)

	setLatencyPrediction(epBothNeg, false, false, -50, -10, 150, 40) // both negative
	setLatencyPrediction(epTTFTNeg, false, true, -30, 5, 130, 25)    // only TTFT negative
	setLatencyPrediction(epTPOTNeg, true, false, 10, -8, 90, 38)     // only TPOT negative

	endpoints := []fwksched.Endpoint{epBothNeg, epTTFTNeg, epTPOTNeg}
	scores := scorer.Score(context.Background(), nil, endpoints)

	// All should have non-zero scores (they're all in the negative tier).
	for _, ep := range endpoints {
		if scores[ep] == 0 {
			t.Errorf("%s should have non-zero score", ep.GetMetadata().ID.Name)
		}
	}

	t.Logf("both-neg=%f, ttft-neg=%f, tpot-neg=%f",
		scores[epBothNeg], scores[epTTFTNeg], scores[epTPOTNeg])
}

func TestScoreCompositeFallback(t *testing.T) {
	scorer := NewPlugin(noExploreConfig())

	// No predictions set — should use composite scoring.
	ep1 := makeLatencyScorerEndpoint("pod1", 0.2, 0, 3)
	ep2 := makeLatencyScorerEndpoint("pod2", 0.8, 5, 10)

	endpoints := []fwksched.Endpoint{ep1, ep2}
	scores := scorer.Score(context.Background(), nil, endpoints)

	s1, s2 := scores[ep1], scores[ep2]

	// pod1 has better composite metrics → should score higher.
	if s1 <= s2 {
		t.Errorf("pod1 (lower KV, no queue) should score higher: pod1=%f, pod2=%f", s1, s2)
	}

	t.Logf("pod1 score=%f, pod2 score=%f", s1, s2)
}

func TestScoreCompositeFallbackOmitsUnwrittenMetrics(t *testing.T) {
	for _, tc := range []struct {
		name    string
		metrics *fwkdl.Metrics
	}{
		{name: "never-scraped", metrics: &fwkdl.Metrics{}},
		{name: "unwritten-queue", metrics: &fwkdl.Metrics{WaitingQueueSize: 100}},
		{name: "nil-metrics"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			scorer := NewPlugin(noExploreConfig())
			busy := makeLatencyScorerEndpoint("busy", 0.5, 10, 5)
			idle := makeLatencyScorerEndpoint("idle", 0, 0, 0)
			unwritten := fwksched.NewEndpoint(
				&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "unwritten"}},
				tc.metrics,
				nil,
			)

			scores := scorer.Score(context.Background(), nil, []fwksched.Endpoint{busy, idle, unwritten})
			if _, ok := scores[unwritten]; ok {
				t.Errorf("endpoint with unwritten metrics should be unscored, got %f", scores[unwritten])
			}
			if len(scores) != 2 {
				t.Errorf("expected two scored endpoints, got %d", len(scores))
			}
			if scores[busy] != 0.17 || scores[idle] != 0.67 {
				t.Errorf("written metrics should keep their scores: busy=%f, idle=%f", scores[busy], scores[idle])
			}

			scores = scorer.Score(context.Background(), nil, []fwksched.Endpoint{unwritten})
			if len(scores) != 0 {
				t.Errorf("expected no scores when all metrics are unwritten, got %v", scores)
			}
		})
	}
}

func TestScorePredictionWithoutMetrics(t *testing.T) {
	scorer := NewPlugin(noExploreConfig())
	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod"}},
		nil,
		nil,
	)
	setLatencyPrediction(ep, true, true, 100, 20, 50, 10)

	scores := scorer.Score(context.Background(), nil, []fwksched.Endpoint{ep})
	if scores[ep] <= 0 {
		t.Errorf("endpoint with a prediction should be scored without metrics, got %f", scores[ep])
	}
}

func TestScoreConstantHeadroomPreservesDisabledWeights(t *testing.T) {
	for _, strategy := range []HeadroomSelectionStrategy{StrategyLeast, StrategyMost} {
		t.Run(string(strategy), func(t *testing.T) {
			for _, tc := range []struct {
				name       string
				ttftWeight float64
				tpotWeight float64
				ttft       [2]float64
				tpot       [2]float64
				wantEqual  bool
			}{
				{
					name: "TPOT disabled", ttftWeight: 1, tpotWeight: 0,
					ttft: [2]float64{10, 10}, tpot: [2]float64{5, 20}, wantEqual: true,
				},
				{
					name: "TTFT disabled", ttftWeight: 0, tpotWeight: 1,
					ttft: [2]float64{10, 30}, tpot: [2]float64{5, 5}, wantEqual: true,
				},
				{
					name: "TPOT enabled", ttftWeight: 0.8, tpotWeight: 0.2,
					ttft: [2]float64{10, 10}, tpot: [2]float64{5, 20},
				},
				{
					name: "TTFT enabled", ttftWeight: 0.8, tpotWeight: 0.2,
					ttft: [2]float64{10, 30}, tpot: [2]float64{5, 5},
				},
				{
					name: "TPOT positive below normalized precision", ttftWeight: 1e308, tpotWeight: 1e-308,
					ttft: [2]float64{10, 10}, tpot: [2]float64{5, 20},
				},
				{
					name: "TTFT positive below normalized precision", ttftWeight: 1e-308, tpotWeight: 1e308,
					ttft: [2]float64{10, 30}, tpot: [2]float64{5, 5},
				},
			} {
				t.Run(tc.name, func(t *testing.T) {
					cfg := DefaultConfig
					cfg.TTFTWeight, cfg.TPOTWeight = tc.ttftWeight, tc.tpotWeight
					cfg.HeadroomSelectionStrategy = strategy
					scorer := NewPlugin(cfg)
					endpoints := []fwksched.Endpoint{
						makeLatencyScorerEndpoint("pod1", 0.5, 0, 1),
						makeLatencyScorerEndpoint("pod2", 0.5, 0, 1),
					}
					for i, ep := range endpoints {
						setLatencyPrediction(ep, true, true, tc.ttft[i], tc.tpot[i], 0, 0)
					}
					scores := scorer.Score(context.Background(), nil, endpoints)
					equal := scores[endpoints[0]] == scores[endpoints[1]]
					if equal != tc.wantEqual {
						t.Fatalf("scores = (%v, %v), want equal = %v",
							scores[endpoints[0]], scores[endpoints[1]], tc.wantEqual)
					}
					if !tc.wantEqual {
						wantFirstHigher := strategy == StrategyLeast
						if (scores[endpoints[0]] > scores[endpoints[1]]) != wantFirstHigher {
							t.Fatalf("scores = (%v, %v), want first higher = %v",
								scores[endpoints[0]], scores[endpoints[1]], wantFirstHigher)
						}
					}
				})
			}
		})
	}
}

// Note: EpsilonExploreNeg (tier selection) is now handled by the
// slo-headroom-tier-filter, not the scorer. See filter tests.

func TestScoreHeadroomWithinUnitInterval(t *testing.T) {
	for _, strategy := range []HeadroomSelectionStrategy{StrategyLeast, StrategyMost} {
		t.Run(string(strategy), func(t *testing.T) {
			cfg := DefaultConfig
			cfg.TTFTWeight, cfg.TPOTWeight = 1, 0
			cfg.HeadroomSelectionStrategy = strategy
			scorer := NewPlugin(cfg)

			// The best endpoint and one 0.005 behind it on the normalized headroom.
			ttft := []float64{10, 10.5, 110}
			if strategy == StrategyMost {
				ttft = []float64{110, 109.5, 10}
			}
			endpoints := make([]fwksched.Endpoint, len(ttft))
			for i, headroom := range ttft {
				endpoints[i] = makeLatencyScorerEndpoint(string(rune('a'+i)), 0.5, 0, 1)
				setLatencyPrediction(endpoints[i], true, true, headroom, 5, 0, 0)
			}
			scores := scorer.Score(context.Background(), nil, endpoints)

			for _, ep := range endpoints {
				if s := scores[ep]; s < 0 || s > 1 {
					t.Errorf("score of %s = %f, want it in [0, 1]", ep.GetMetadata().ID.Name, s)
				}
			}
			if best, next := scores[endpoints[0]], scores[endpoints[1]]; best <= next {
				t.Errorf("best endpoint should outscore the runner-up: best=%f, runner-up=%f", best, next)
			}
		})
	}
}

func TestFactoryValidatesConfig(t *testing.T) {
	valid := []string{
		`{}`,
		`{"headroomSelectionStrategy": "most"}`,
		`{"headroomSelectionStrategy": "least", "ttftWeight": 1, "tpotWeight": 0}`,
		`{"compositeKVWeight": 0, "compositeQueueWeight": 2, "compositePrefixWeight": 0}`,
	}
	for _, raw := range valid {
		if _, err := Factory("latency", json.NewDecoder(strings.NewReader(raw)), nil); err != nil {
			t.Errorf("Factory(%s) returned error %v, want nil", raw, err)
		}
	}

	invalid := []string{
		`{"headroomSelectionStrategy": "Most"}`,
		`{"headroomSelectionStrategy": "fastest"}`,
		`{"ttftWeight": -1}`,
		`{"tpotWeight": -0.5}`,
		`{"compositeKVWeight": -1}`,
		`{"compositeQueueWeight": -1}`,
		`{"compositePrefixWeight": -1}`,
	}
	for _, raw := range invalid {
		if _, err := Factory("latency", json.NewDecoder(strings.NewReader(raw)), nil); err == nil {
			t.Errorf("Factory(%s) returned nil error, want an invalid-parameter error", raw)
		}
	}
}

func TestScoreEndpointWithoutPredictionDoesNotOutscorePredicted(t *testing.T) {
	scorer := NewPlugin(noExploreConfig()) // default strategy: "least"

	epTight := makeLatencyScorerEndpoint("tight", 0.3, 0, 5)
	epLoose := makeLatencyScorerEndpoint("loose", 0.3, 0, 5)
	epNoPred := makeLatencyScorerEndpoint("no-prediction", 0.3, 0, 5)

	setLatencyPrediction(epTight, true, true, 10, 2, 90, 18)
	setLatencyPrediction(epLoose, true, true, 100, 20, 50, 10)
	// epNoPred has no LatencyPredictionInfo attribute.

	scores := scorer.Score(context.Background(), nil, []fwksched.Endpoint{epTight, epLoose, epNoPred})

	if scores[epNoPred] != 0 {
		t.Errorf("endpoint without a prediction should score 0 when others have positive headroom: tight=%f loose=%f no-prediction=%f",
			scores[epTight], scores[epLoose], scores[epNoPred])
	}
	if scores[epTight] <= scores[epLoose] {
		t.Errorf("least strategy should prefer the tighter headroom: tight=%f loose=%f", scores[epTight], scores[epLoose])
	}
}

func TestScoreEndpointWithoutPredictionDoesNotOutscoreNegative(t *testing.T) {
	tests := []struct {
		name                       string
		ttftHeadroom, tpotHeadroom float64
	}{
		{name: "tpot only negative", ttftHeadroom: 10, tpotHeadroom: -8},
		{name: "ttft only negative", ttftHeadroom: -10, tpotHeadroom: 8},
		{name: "both negative", ttftHeadroom: -10, tpotHeadroom: -8},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			scorer := NewPlugin(noExploreConfig())

			epNeg := makeLatencyScorerEndpoint("negative", 0.3, 0, 5)
			epNoPred := makeLatencyScorerEndpoint("no-prediction", 0.3, 0, 5)

			// One dispatched request skips the idle preference, so scoring reaches deficit bucketing.
			epNeg.Put(attrlatency.LatencyPredictionInfoDataKey,
				attrlatency.NewLatencyPredictionInfo(tt.ttftHeadroom >= 0, tt.tpotHeadroom >= 0,
					tt.ttftHeadroom, tt.tpotHeadroom, 90, 38, 1))
			// epNoPred has no LatencyPredictionInfo attribute.

			scores := scorer.Score(context.Background(), nil, []fwksched.Endpoint{epNeg, epNoPred})

			if scores[epNoPred] != 0 || scores[epNeg] == 0 {
				t.Errorf("endpoint without a prediction should score below an endpoint with a known deficit: negative=%f no-prediction=%f",
					scores[epNeg], scores[epNoPred])
			}
		})
	}
}

func TestScoreNegativeTierPreservesHeadroomSign(t *testing.T) {
	tests := []struct {
		name                     string
		dispatchedA, dispatchedB int
		ttftA, tpotA             float64
		ttftB, tpotB             float64
		wantExactBounds          bool
	}{
		{
			name:        "idle_mixed_sign_ttft",
			dispatchedA: 0, dispatchedB: 0,
			ttftA: 380, tpotA: -6,
			ttftB: -110, tpotB: -6,
		},
		{
			name:        "idle_mixed_sign_tpot",
			dispatchedA: 0, dispatchedB: 0,
			ttftA: -45, tpotA: 24,
			ttftB: -45, tpotB: -8,
		},
		{
			name:        "busy_neg_tpot_only_dominance",
			dispatchedA: 3, dispatchedB: 7,
			ttftA: 390, tpotA: -5,
			ttftB: 30, tpotB: -48,
		},
		{
			name:        "busy_neg_ttft_only_margin",
			dispatchedA: 3, dispatchedB: 7,
			ttftA: -25, tpotA: 18,
			ttftB: -25, tpotB: 2,
		},
		{
			name:        "busy_both_neg_smallest_deficit",
			dispatchedA: 3, dispatchedB: 7,
			ttftA: -12, tpotA: -4,
			ttftB: -110, tpotB: -32,
			wantExactBounds: true,
		},
	}

	for _, strategy := range []HeadroomSelectionStrategy{StrategyLeast, StrategyMost} {
		for _, tt := range tests {
			t.Run(string(strategy)+"_"+tt.name, func(t *testing.T) {
				cfg := DefaultConfig
				cfg.HeadroomSelectionStrategy = strategy
				scorer := NewPlugin(cfg)

				epA := makeLatencyScorerEndpoint("better", 0.3, 0, tt.dispatchedA)
				epB := makeLatencyScorerEndpoint("worse", 0.7, 4, tt.dispatchedB)
				epA.Put(attrlatency.LatencyPredictionInfoDataKey,
					attrlatency.NewLatencyPredictionInfo(tt.ttftA >= 0, tt.tpotA >= 0, tt.ttftA, tt.tpotA, 100, 45, tt.dispatchedA))
				epB.Put(attrlatency.LatencyPredictionInfoDataKey,
					attrlatency.NewLatencyPredictionInfo(tt.ttftB >= 0, tt.tpotB >= 0, tt.ttftB, tt.tpotB, 500, 88, tt.dispatchedB))

				scores := scorer.Score(context.Background(), nil, []fwksched.Endpoint{epA, epB})
				if scores[epA] <= scores[epB] {
					t.Errorf("better endpoint (%g, %g) should outscore worse endpoint (%g, %g): better=%f worse=%f",
						tt.ttftA, tt.tpotA, tt.ttftB, tt.tpotB, scores[epA], scores[epB])
				}
				if tt.wantExactBounds {
					if scores[epA] != 1.0 {
						t.Errorf("better endpoint score = %f, want 1.0", scores[epA])
					}
					if scores[epB] != 1.0/float64(wMax+1) {
						t.Errorf("worse endpoint score = %f, want %f", scores[epB], 1.0/float64(wMax+1))
					}
				}
			})
		}
	}
}

func TestScoreCompositeFallbackMissingMetrics(t *testing.T) {
	const (
		queue   = fwkdl.ScalarFieldWaitingQueueSize
		running = fwkdl.ScalarFieldRunningRequestsSize
		kv      = fwkdl.ScalarFieldKVCacheUsagePercent
	)
	for _, tc := range []struct {
		name    string
		metrics fwkdl.Metrics
		latest  []fwkdl.ScalarField
		older   []fwkdl.ScalarField
		want    float64
	}{
		{name: "no_samples", want: 0},
		{name: "missing_queue_and_kv", metrics: fwkdl.Metrics{RunningRequestsSize: 12}, latest: []fwkdl.ScalarField{running}, want: 0},
		{name: "missing_queue", metrics: fwkdl.Metrics{KVCacheUsagePercent: 0.2}, latest: []fwkdl.ScalarField{kv}, want: 0.27},
		{name: "missing_kv", metrics: fwkdl.Metrics{WaitingQueueSize: 2}, latest: []fwkdl.ScalarField{queue}, want: 0.25},
		{name: "stale_queue", metrics: fwkdl.Metrics{WaitingQueueSize: 50, KVCacheUsagePercent: 0.2}, latest: []fwkdl.ScalarField{kv}, older: []fwkdl.ScalarField{queue}, want: 0.27},
		{name: "stale_kv", metrics: fwkdl.Metrics{WaitingQueueSize: 2, KVCacheUsagePercent: 0.2}, latest: []fwkdl.ScalarField{queue}, older: []fwkdl.ScalarField{kv}, want: 0.25},
		{name: "reported_zeros", latest: []fwkdl.ScalarField{queue, kv}, want: 0.67},
	} {
		t.Run(tc.name, func(t *testing.T) {
			healthy := makeLatencyScorerEndpoint("healthy", 0.2, 2, 3)
			busy := makeLatencyScorerEndpoint("busy", 0.8, 8, 10)
			candidate := fwksched.NewEndpoint(
				&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "candidate"}},
				scraped(tc.metrics, tc.latest, tc.older),
				nil,
			)

			scores := NewPlugin(noExploreConfig()).Score(t.Context(), nil, []fwksched.Endpoint{healthy, busy, candidate})
			if got, ok := scores[candidate]; !ok || got != tc.want {
				t.Errorf("candidate score = %f (scored: %t), want %f", got, ok, tc.want)
			}
			if scores[healthy] != 0.52 || scores[busy] != 0.07 {
				t.Errorf("other endpoints should keep their scores: healthy=%f, busy=%f", scores[healthy], scores[busy])
			}
		})
	}
}
