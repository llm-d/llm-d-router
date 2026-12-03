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
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

const (
	stickyTTFTKey    = attribute.Key("llm_d.epp.filter.sticky_ttft_ms")
	nonStickyTTFTKey = attribute.Key("llm_d.epp.filter.non_sticky_ttft_ms")
	penaltyKey       = attribute.Key("llm_d.epp.filter.ttft_penalty_ms")
	decisionKey      = attribute.Key("llm_d.epp.filter.decision")
)

// filterSpanAttrs runs the filter with an in-memory span recorder as the global
// tracer provider and returns the attributes of its span.
func filterSpanAttrs(t *testing.T, p *Plugin, endpoints []fwksched.Endpoint) map[attribute.Key]attribute.Value {
	t.Helper()
	recorder := tracetest.NewSpanRecorder()
	origTP := otel.GetTracerProvider()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)))
	t.Cleanup(func() { otel.SetTracerProvider(origTP) })

	p.Filter(context.Background(), nil, endpoints)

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
			name:   "load override records the best estimate on each side",
			config: predictor,
			endpoints: []fwksched.Endpoint{
				makeEndpoint("a", 90, 700, 0, -1),
				makeEndpoint("b", 85, 500, 0, -1),
				makeEndpoint("c", 10, 80, 0, -1),
				makeEndpoint("d", 20, 50, 0, -1),
			},
			wantDecision:  outcomeLoadOverride,
			wantSticky:    500,
			wantNonSticky: 50,
		},
		{
			name:   "sticky within the penalty records both estimates",
			config: throughput,
			endpoints: []fwksched.Endpoint{
				makeEndpoint("a", 90, -1, 500, -1),
				makeEndpoint("b", 10, -1, 50, -1),
			},
			wantDecision:  outcomeSticky,
			wantSticky:    500,
			wantNonSticky: 50,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			attrs := filterSpanAttrs(t, newTestPlugin(tt.config), tt.endpoints)
			assert.Equal(t, tt.wantDecision, attrs[decisionKey].AsString())
			assert.Equal(t, tt.wantSticky, attrs[stickyTTFTKey].AsFloat64())
			assert.Equal(t, tt.wantNonSticky, attrs[nonStickyTTFTKey].AsFloat64())
			assert.Equal(t, tt.wantSticky-tt.wantNonSticky, attrs[penaltyKey].AsFloat64())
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
			name:   "missing non-sticky signal",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor},
			endpoints: []fwksched.Endpoint{
				makeEndpoint("a", 90, 5000, 0, -1),
				makeEndpoint("b", 10, -1, 0, -1),
			},
			wantDecision: outcomeMissingSignal,
		},
		{
			name:   "load gate disabled",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 0, TTFTSource: TTFTSourcePrefillThroughput, PeakPrefillThroughput: 1000},
			endpoints: []fwksched.Endpoint{
				makeEndpoint("a", 90, -1, 5000, -1),
				makeEndpoint("b", 10, -1, 50, -1),
			},
			wantDecision: outcomeSticky,
		},
		{
			name:   "no non-sticky endpoints",
			config: Config{AffinityThreshold: 0.80, MaxTTFTPenaltyMs: 100, TTFTSource: TTFTSourceLatencyPredictor},
			endpoints: []fwksched.Endpoint{
				makeEndpoint("a", 90, 500, 0, -1),
				makeEndpoint("b", 85, 50, 0, -1),
			},
			wantDecision: outcomeSticky,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			attrs := filterSpanAttrs(t, newTestPlugin(tt.config), tt.endpoints)
			assert.Equal(t, tt.wantDecision, attrs[decisionKey].AsString())
			assert.NotContains(t, attrs, stickyTTFTKey)
			assert.NotContains(t, attrs, nonStickyTTFTKey)
			assert.NotContains(t, attrs, penaltyKey)
		})
	}
}
