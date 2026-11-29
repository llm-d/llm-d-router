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

package prefixcacheaffinity

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// filterSpanAttrs runs the filter with an in-memory span recorder as the global
// tracer provider and returns the attributes of its span.
func filterSpanAttrs(t *testing.T, p *Plugin, endpoints []fwksched.Endpoint) map[attribute.Key]attribute.Value {
	t.Helper()
	recorder := tracetest.NewSpanRecorder()
	origTP := otel.GetTracerProvider()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)))
	t.Cleanup(func() { otel.SetTracerProvider(origTP) })

	p.Filter(t.Context(), nil, endpoints)

	spans := recorder.Ended()
	require.Len(t, spans, 1)
	require.Equal(t, "filter_prefix_cache_affinity", spans[0].Name())
	attrs := make(map[attribute.Key]attribute.Value)
	for _, kv := range spans[0].Attributes() {
		attrs[kv.Key] = kv.Value
	}
	return attrs
}

func TestFilterSpanRecordsTTFTEstimates(t *testing.T) {
	predictor := Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor}
	throughput := Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 1000, TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000}

	tests := []struct {
		name          string
		config        Config
		endpoints     []fwksched.Endpoint
		wantDecision  string
		wantSticky    float64
		wantNonSticky float64
	}{
		{
			name:   "load_override_records_the_best_estimate_on_each_side",
			config: predictor,
			endpoints: []fwksched.Endpoint{
				makeEndpoint("a", 90, 700, 0, -1),
				makeEndpoint("b", 85, 500, 0, -1),
				makeEndpoint("c", 10, 80, 0, -1),
				makeEndpoint("d", 20, 50, 0, -1),
			},
			wantDecision:  OutcomeLoadOverride,
			wantSticky:    500,
			wantNonSticky: 50,
		},
		{
			name:   "sticky_within_the_penalty_records_both_estimates",
			config: throughput,
			endpoints: []fwksched.Endpoint{
				makeEndpoint("a", 90, -1, 500, -1),
				makeEndpoint("b", 10, -1, 50, -1),
			},
			wantDecision:  OutcomeSticky,
			wantSticky:    500,
			wantNonSticky: 50,
		},
		{
			name:   "load_override_skips_cold_endpoints_above_the_kv_cache_ceiling",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor, MaxColdKVCacheUsage: 0.85},
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, 500, 0, -1, 0.5),
				makeEndpointWithKV("c", 10, 80, 0, -1, 0.5),
				makeEndpointWithKV("d", 10, 50, 0, -1, 0.9),
			},
			wantDecision:  OutcomeLoadOverride,
			wantSticky:    500,
			wantNonSticky: 80,
		},
		{
			name:   "cold_target_guard_records_the_best_of_all_cold_endpoints",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor, MaxColdKVCacheUsage: 0.85},
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, 500, 0, -1, 0.5),
				makeEndpointWithKV("c", 10, 80, 0, -1, 0.9),
				makeEndpointWithKV("d", 10, 50, 0, -1, 0.95),
			},
			wantDecision:  outcomeColdTargetGuard,
			wantSticky:    500,
			wantNonSticky: 50,
		},
		{
			name:   "sticky_with_every_cold_endpoint_above_the_ceiling_records_both_estimates",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 1000, TTFTSource: TTFTSourceLatencyPredictor, MaxColdKVCacheUsage: 0.85},
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, 500, 0, -1, 0.5),
				makeEndpointWithKV("d", 10, 50, 0, -1, 0.95),
			},
			wantDecision:  OutcomeSticky,
			wantSticky:    500,
			wantNonSticky: 50,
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
			endpoints: []fwksched.Endpoint{
				makeEstimatedEndpointWithKV("a", 99, 400.0, 18.0, 16, 0.5),
				makeEstimatedEndpointWithKV("cold", 0, 41.0, 41.0, 15, 0.90),
			},
			wantDecision:  outcomeColdTargetGuard,
			wantSticky:    400,
			wantNonSticky: 41,
		},
		{
			name: "estimated_ttft_cold_ceiling_with_blocked_pairwise_gate_records_sticky",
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
			endpoints: []fwksched.Endpoint{
				makeEstimatedEndpointWithKV("a", 99, 160.0, 18.0, 16, 0.5),
				makeEstimatedEndpointWithKV("cold", 0, 75.0, 41.0, 15, 0.90),
			},
			wantDecision:  OutcomeSticky,
			wantSticky:    160,
			wantNonSticky: 75,
		},
		{
			name: "scalar_relative_penalty_blocks_cold_target_guard_under_symmetric_saturation",
			config: Config{
				AffinityThreshold:      0.80,
				MaxTTFTPenaltyMs:       50,
				MaxTTFTRelativePenalty: 0.50,
				TTFTSource:             TTFTSourceLatencyPredictor,
				MaxColdKVCacheUsage:    0.85,
			},
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 95, 2906, 0, -1, 0.5),
				makeEndpointWithKV("cold", 0, 2853, 0, -1, 0.90),
			},
			wantDecision:  OutcomeSticky,
			wantSticky:    2906,
			wantNonSticky: 2853,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			attrs := filterSpanAttrs(t, newTestPlugin(tt.config), tt.endpoints)
			assert.Equal(t, tt.wantDecision, attrs[semconv.LLMDEPPFilterDecisionKey].AsString())
			assert.Equal(t, tt.wantSticky, attrs[semconv.LLMDEPPFilterStickyTTFTMsKey].AsFloat64())
			assert.Equal(t, tt.wantNonSticky, attrs[semconv.LLMDEPPFilterNonStickyTTFTMsKey].AsFloat64())
			assert.Equal(t, tt.wantSticky-tt.wantNonSticky, attrs[semconv.LLMDEPPFilterTTFTPenaltyMsKey].AsFloat64())
		})
	}
}

func TestFilterSpanOmitsTTFTEstimatesWithoutPenalty(t *testing.T) {
	tests := []struct {
		name         string
		config       Config
		endpoints    []fwksched.Endpoint
		wantDecision string
	}{
		{
			name:   "missing_non_sticky_signal",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor},
			endpoints: []fwksched.Endpoint{
				makeEndpoint("a", 90, 5000, 0, -1),
				makeEndpoint("b", 10, -1, 0, -1),
			},
			wantDecision: outcomeMissingSignal,
		},
		{
			name:   "every_cold_endpoint_above_the_ceiling_without_a_non_sticky_signal",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor, MaxColdKVCacheUsage: 0.85},
			endpoints: []fwksched.Endpoint{
				makeEndpointWithKV("a", 90, 5000, 0, -1, 0.5),
				makeEndpointWithKV("b", 10, -1, 0, -1, 0.95),
			},
			wantDecision: OutcomeSticky,
		},
		{
			name:   "load_gate_disabled",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 0, TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000},
			endpoints: []fwksched.Endpoint{
				makeEndpoint("a", 90, -1, 5000, -1),
				makeEndpoint("b", 10, -1, 50, -1),
			},
			wantDecision: OutcomeSticky,
		},
		{
			name:   "no_non_sticky_endpoints",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor},
			endpoints: []fwksched.Endpoint{
				makeEndpoint("a", 90, 500, 0, -1),
				makeEndpoint("b", 85, 50, 0, -1),
			},
			wantDecision: OutcomeSticky,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			attrs := filterSpanAttrs(t, newTestPlugin(tt.config), tt.endpoints)
			assert.Equal(t, tt.wantDecision, attrs[semconv.LLMDEPPFilterDecisionKey].AsString())
			assert.NotContains(t, attrs, semconv.LLMDEPPFilterStickyTTFTMsKey)
			assert.NotContains(t, attrs, semconv.LLMDEPPFilterNonStickyTTFTMsKey)
			assert.NotContains(t, attrs, semconv.LLMDEPPFilterTTFTPenaltyMsKey)
		})
	}
}
