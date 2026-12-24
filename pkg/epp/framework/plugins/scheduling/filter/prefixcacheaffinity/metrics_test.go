/*
Copyright 2026 The Kubernetes Authors.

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

package prefixcacheaffinity

import (
	"context"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestRegisterMetrics(t *testing.T) {
	resetMetrics()
	t.Cleanup(resetMetrics)

	registry := prometheus.NewRegistry()
	require.NoError(t, registerMetrics(registry))
	require.NoError(t, registerMetrics(registry), "re-registering the same collector is tolerated")
	require.NoError(t, registerMetrics(nil), "a nil registerer is a no-op")
}

// Each Filter branch records exactly one decision outcome, so the counter labels
// distinguish an affinity-driven route from one where load reopened the set,
// and with pairing on stores that outcome on the request for PreRequest.
func TestFilterRecordsDecisionOutcome(t *testing.T) {
	tests := []struct {
		name    string
		config  Config
		input   []fwksched.Endpoint
		outcome string
	}{
		{
			name:   "single candidate is not applicable",
			config: Config{AffinityThreshold: 0.80},
			input:  []fwksched.Endpoint{makeEndpoint("a", 90, 10, 0, -1)},
			// A single candidate has no set to narrow.
			outcome: outcomeNotApplicable,
		},
		{
			name:    "disabled threshold is not applicable",
			config:  Config{AffinityThreshold: 0},
			input:   []fwksched.Endpoint{makeEndpoint("a", 90, 10, 0, -1), makeEndpoint("b", 10, 10, 0, -1)},
			outcome: outcomeNotApplicable,
		},
		{
			name:    "exploration skip",
			config:  Config{AffinityThreshold: 0.80, ExplorationProbability: 1.0},
			input:   []fwksched.Endpoint{makeEndpoint("a", 90, 100, 0, -1), makeEndpoint("b", 10, 50, 0, -1)},
			outcome: outcomeExploration,
		},
		{
			name:    "no endpoint meets the threshold",
			config:  Config{AffinityThreshold: 0.80},
			input:   []fwksched.Endpoint{makeEndpoint("a", 10, 10, 0, -1), makeEndpoint("b", 20, 20, 0, -1)},
			outcome: OutcomeNoMatch,
		},
		{
			name:    "sticky set kept",
			config:  Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 5000, TTFTSource: TTFTSourceLatencyPredictor},
			input:   []fwksched.Endpoint{makeEndpoint("a", 90, 100, 0, -1), makeEndpoint("b", 85, 120, 0, -1), makeEndpoint("c", 10, 50, 0, -1)},
			outcome: OutcomeSticky,
		},
		{
			name:    "load gate reopens the set",
			config:  Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor},
			input:   []fwksched.Endpoint{makeEndpoint("a", 90, 500, 0, -1), makeEndpoint("b", 10, 50, 0, -1)},
			outcome: OutcomeLoadOverride,
		},
		{
			name:   "cold_target_guard_keeps_the_sticky_set",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor, MaxColdKVCacheUsage: 0.85},
			input: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, 500, 0, -1, 0.96),
				makeEndpointWithKV("b", 10, 50, 0, -1, 0.90),
			},
			// Without the guard, b's 450 ms lead would break stickiness.
			outcome: outcomeColdTargetGuard,
		},
		{
			name:   "congested_cold_targets_within_the_penalty_stay_sticky",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor, MaxColdKVCacheUsage: 0.85},
			input: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, 500, 0, -1, 0.96),
				makeEndpointWithKV("b", 10, 450, 0, -1, 0.90),
			},
			outcome: OutcomeSticky,
		},
		{
			name:   "congested_cold_targets_without_a_signal_stay_sticky",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor, MaxColdKVCacheUsage: 0.85},
			input: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, 500, 0, -1, 0.96),
				makeEndpointWithKV("b", 10, -1, 0, -1, 0.90),
			},
			outcome: OutcomeSticky,
		},
		{
			name:   "congested_cold_targets_without_sticky_signal_stay_sticky",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor, MaxColdKVCacheUsage: 0.85},
			input: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, -1, 0, -1, 0.96),
				makeEndpointWithKV("b", 10, 50, 0, -1, 0.90),
			},
			outcome: OutcomeSticky,
		},
		{
			name: "cold_target_guard_with_estimated_ttft_and_zero_peak_throughput",
			config: Config{
				AffinityThreshold:         0.80,
				MaxTTFTPenaltyMs:          0,
				MaxTTFTRelativePenalty:    0.75,
				CacheSavingsPenaltyFactor: 0.5,
				DecodeExternalityFactor:   0.75,
				TTFTSource:                TTFTSourceEstimatedTTFT,
				PeakPrefillThroughput:     0,
				MaxColdKVCacheUsage:       0.85,
			},
			input: []fwksched.Endpoint{
				makeEstimatedEndpointWithKV("a", 99, 400.0, 18.0, 16, 0.5),
				makeEstimatedEndpointWithKV("b", 0, 41.0, 41.0, 15, 0.90),
			},
			outcome: outcomeColdTargetGuard,
		},
		{
			name: "congested_cold_targets_blocked_by_pairwise_gate_stay_sticky",
			config: Config{
				AffinityThreshold:         0.80,
				MaxTTFTPenaltyMs:          0,
				MaxTTFTRelativePenalty:    0.75,
				CacheSavingsPenaltyFactor: 0.5,
				DecodeExternalityFactor:   0.75,
				TTFTSource:                TTFTSourceEstimatedTTFT,
				PeakPrefillThroughput:     0,
				MaxColdKVCacheUsage:       0.85,
			},
			input: []fwksched.Endpoint{
				makeEstimatedEndpointWithKV("a", 99, 160.0, 18.0, 16, 0.5),
				makeEstimatedEndpointWithKV("b", 0, 75.0, 41.0, 15, 0.90),
			},
			outcome: OutcomeSticky,
		},
		{
			name: "congested_cold_targets_without_estimated_ttft_signal_stay_sticky",
			config: Config{
				AffinityThreshold:         0.80,
				MaxTTFTPenaltyMs:          0,
				MaxTTFTRelativePenalty:    0.75,
				CacheSavingsPenaltyFactor: 0.5,
				DecodeExternalityFactor:   0.75,
				TTFTSource:                TTFTSourceEstimatedTTFT,
				PeakPrefillThroughput:     0,
				MaxColdKVCacheUsage:       0.85,
			},
			input: []fwksched.Endpoint{
				makeEstimatedEndpointWithKV("a", 99, 400.0, 18.0, 16, 0.5),
				makeEstimatedEndpointWithKV("b", 0, -1, 0, 0, 0.90),
			},
			outcome: OutcomeSticky,
		},
		{
			name:    "missing signal returns all endpoints",
			config:  Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor},
			input:   []fwksched.Endpoint{makeEndpoint("a", 90, -1, 0, -1), makeEndpoint("b", 10, 50, 0, -1)},
			outcome: outcomeMissingSignal,
		},
	}

	allOutcomes := []string{OutcomeSticky, OutcomeNoMatch, OutcomeLoadOverride, outcomeColdTargetGuard, outcomeExploration, outcomeNotApplicable, outcomeMissingSignal}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			resetMetrics()
			t.Cleanup(resetMetrics)

			config := test.config
			config.P2PSourceProducerName = "p2p"
			p := newTestPlugin(config)
			request := &fwksched.InferenceRequest{RequestID: "req", Headers: map[string]string{}}
			p.Filter(context.Background(), request, test.input)

			for _, outcome := range allOutcomes {
				want := float64(0)
				if outcome == test.outcome {
					want = 1
				}
				got := testutil.ToFloat64(filterDecisions.WithLabelValues("test", outcome))
				assert.Equalf(t, want, got, "outcome %q", outcome)
			}
			stored, ok := fwksched.ReadRequestAttribute[affinityOutcome](request, p.outcomeDataKey)
			require.True(t, ok, "outcome stored on the request")
			assert.Equal(t, affinityOutcome(test.outcome), stored)
		})
	}
}
