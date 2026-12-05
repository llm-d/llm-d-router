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

package datalayer

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// mockScreener is a Screener that consumes the given keys.
type mockScreener struct {
	name     string
	consumes map[fwkplugin.DataKey]any
	optional map[fwkplugin.DataKey]any
}

func (m *mockScreener) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "screener"}
}

func (m *mockScreener) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: m.consumes, Optional: m.optional}
}

func (m *mockScreener) Screen(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	return endpoints
}

// mockResponseHeaderScreener is a Screener that also implements
// ResponseHeaderProcessor, which places it in the request control layer
// unless screeners are ordered first.
type mockResponseHeaderScreener struct {
	mockScreener
}

func (m *mockResponseHeaderScreener) ResponseHeader(context.Context, *fwksched.InferenceRequest, *fwkrh.Response, *fwkdl.EndpointMetadata) {
}

func TestResolveDataProducerPhases(t *testing.T) {
	tokens := fwkplugin.NewDataKey("tokens", "mock")
	prefix := fwkplugin.NewDataKey("prefix", "mock")
	load := fwkplugin.NewDataKey("load", "mock")
	latency := fwkplugin.NewDataKey("latency", "mock")

	tokenizer := &mockDataProducerP{name: "tokenizer", produces: map[fwkplugin.DataKey]any{tokens: nil}}
	prefixCache := &mockDataProducerP{name: "prefix", produces: map[fwkplugin.DataKey]any{prefix: nil},
		consumes: map[fwkplugin.DataKey]any{tokens: nil}}
	inflight := &mockDataProducerP{name: "inflight", produces: map[fwkplugin.DataKey]any{load: nil}}
	predictor := &mockDataProducerP{name: "predictor", produces: map[fwkplugin.DataKey]any{latency: nil},
		consumes: map[fwkplugin.DataKey]any{tokens: nil}}

	tests := []struct {
		name     string
		plugins  []fwkplugin.Plugin
		explicit map[string]fwkrh.DataProducerPhase
		want     map[string]fwkrh.DataProducerPhase
	}{
		{
			name:    "no screener consumes producer data",
			plugins: []fwkplugin.Plugin{tokenizer, prefixCache, inflight, &mockScreener{name: "s"}},
			want: map[string]fwkrh.DataProducerPhase{
				"tokenizer": fwkrh.DataProducerPhaseScheduling,
				"prefix":    fwkrh.DataProducerPhaseScheduling,
				"inflight":  fwkrh.DataProducerPhaseScheduling,
			},
		},
		{
			name: "screener requirement promotes the producer and its inputs",
			plugins: []fwkplugin.Plugin{tokenizer, prefixCache, inflight, predictor,
				&mockScreener{name: "s", consumes: map[fwkplugin.DataKey]any{prefix: nil}}},
			want: map[string]fwkrh.DataProducerPhase{
				"tokenizer": fwkrh.DataProducerPhaseRequestHandling,
				"prefix":    fwkrh.DataProducerPhaseRequestHandling,
				"inflight":  fwkrh.DataProducerPhaseScheduling,
				"predictor": fwkrh.DataProducerPhaseScheduling,
			},
		},
		{
			name: "optional screener dependency promotes",
			plugins: []fwkplugin.Plugin{inflight,
				&mockScreener{name: "s", optional: map[fwkplugin.DataKey]any{load: nil}}},
			want: map[string]fwkrh.DataProducerPhase{"inflight": fwkrh.DataProducerPhaseRequestHandling},
		},
		{
			name: "screener implementing ResponseHeaderProcessor promotes",
			plugins: []fwkplugin.Plugin{inflight,
				&mockResponseHeaderScreener{mockScreener{name: "s", consumes: map[fwkplugin.DataKey]any{load: nil}}}},
			want: map[string]fwkrh.DataProducerPhase{"inflight": fwkrh.DataProducerPhaseRequestHandling},
		},
		{
			name:     "explicit RequestHandling producer promotes its inputs",
			plugins:  []fwkplugin.Plugin{tokenizer, prefixCache},
			explicit: map[string]fwkrh.DataProducerPhase{"prefix": fwkrh.DataProducerPhaseRequestHandling},
			want: map[string]fwkrh.DataProducerPhase{
				"tokenizer": fwkrh.DataProducerPhaseRequestHandling,
				"prefix":    fwkrh.DataProducerPhaseRequestHandling,
			},
		},
		{
			name:     "explicit RequestHandling without consumers",
			plugins:  []fwkplugin.Plugin{inflight},
			explicit: map[string]fwkrh.DataProducerPhase{"inflight": fwkrh.DataProducerPhaseRequestHandling},
			want:     map[string]fwkrh.DataProducerPhase{"inflight": fwkrh.DataProducerPhaseRequestHandling},
		},
		{
			name: "explicit Scheduling is not overridden",
			plugins: []fwkplugin.Plugin{tokenizer, prefixCache,
				&mockScreener{name: "s", consumes: map[fwkplugin.DataKey]any{prefix: nil}}},
			explicit: map[string]fwkrh.DataProducerPhase{"prefix": fwkrh.DataProducerPhaseScheduling},
			want: map[string]fwkrh.DataProducerPhase{
				"tokenizer": fwkrh.DataProducerPhaseScheduling,
				"prefix":    fwkrh.DataProducerPhaseScheduling,
			},
		},
		{
			name:     "explicit entry for a non-producer is ignored",
			plugins:  []fwkplugin.Plugin{inflight, &mockScreener{name: "s"}},
			explicit: map[string]fwkrh.DataProducerPhase{"s": fwkrh.DataProducerPhaseRequestHandling},
			want:     map[string]fwkrh.DataProducerPhase{"inflight": fwkrh.DataProducerPhaseScheduling},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, ResolveDataProducerPhases(tt.plugins, tt.explicit))
		})
	}
}

func TestValidateAndOrderDataDependenciesProducerPhases(t *testing.T) {
	tokens := fwkplugin.NewDataKey("tokens", "mock")
	prefix := fwkplugin.NewDataKey("prefix", "mock")
	tokenizer := &mockDataProducerP{name: "tokenizer", produces: map[fwkplugin.DataKey]any{tokens: nil}}
	prefixCache := &mockDataProducerP{name: "prefix", produces: map[fwkplugin.DataKey]any{prefix: nil},
		consumes: map[fwkplugin.DataKey]any{tokens: nil}}
	screener := &mockScreener{name: "s", consumes: map[fwkplugin.DataKey]any{prefix: nil}}
	responseHeaderScreener := &mockResponseHeaderScreener{mockScreener{name: "rh", consumes: map[fwkplugin.DataKey]any{prefix: nil}}}
	requestHandling := map[string]fwkrh.DataProducerPhase{
		"tokenizer": fwkrh.DataProducerPhaseRequestHandling,
		"prefix":    fwkrh.DataProducerPhaseRequestHandling,
	}

	t.Run("screener consumes RequestHandling producers", func(t *testing.T) {
		ordered, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{screener, prefixCache, tokenizer},
			WithDataProducerPhases(requestHandling))
		require.NoError(t, err)
		assert.Equal(t, []string{"tokenizer/mock", "prefix/mock", "s/screener"}, ordered)
	})

	t.Run("screener consuming a Scheduling producer fails with a hint", func(t *testing.T) {
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{screener, prefixCache, tokenizer})
		assert.ErrorContains(t, err, "producer prefix/mock needs to be executed before consumer s/screener")
		assert.ErrorContains(t, err, "run the producer in the RequestHandling phase")
	})

	t.Run("screener implementing ResponseHeaderProcessor is ordered as a screener", func(t *testing.T) {
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{responseHeaderScreener, prefixCache, tokenizer})
		assert.ErrorContains(t, err, "needs to be executed before consumer rh/screener")

		_, err = ValidateAndOrderDataDependencies([]fwkplugin.Plugin{responseHeaderScreener, prefixCache, tokenizer},
			WithDataProducerPhases(requestHandling))
		assert.NoError(t, err)
	})

	t.Run("RequestHandling producer consuming a Scheduling producer fails", func(t *testing.T) {
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{prefixCache, tokenizer},
			WithDataProducerPhases(map[string]fwkrh.DataProducerPhase{"prefix": fwkrh.DataProducerPhaseRequestHandling}))
		assert.ErrorContains(t, err, "producer tokenizer/mock needs to be executed before consumer prefix/mock")
		assert.ErrorContains(t, err, "run the producer in the RequestHandling phase")
	})

	t.Run("resolved phases validate", func(t *testing.T) {
		plugins := []fwkplugin.Plugin{screener, prefixCache, tokenizer}
		_, err := ValidateAndOrderDataDependencies(plugins, WithDataProducerPhases(ResolveDataProducerPhases(plugins, nil)))
		assert.NoError(t, err)
	})
}

// mockPreAdmissionProducer is a DataProducer that answers the
// DataProducerPhasePreAdmission capability gate.
type mockPreAdmissionProducer struct {
	mockDataProducerP
	supports bool
}

func (m *mockPreAdmissionProducer) SupportsPreAdmission() bool { return m.supports }

// mockHeaderDataProducer publishes its attribute from RequestHeader and is a
// DataProducer whose Produce has nothing left to do, like a session tracker.
type mockHeaderDataProducer struct {
	mockDataProducerP
}

func (m *mockHeaderDataProducer) RequestHeader(context.Context, *fwksched.InferenceRequest) error {
	return nil
}

var (
	_ fwkrh.PreAdmissionCapable    = &mockPreAdmissionProducer{}
	_ fwkrh.DataProducer           = &mockHeaderDataProducer{}
	_ fwkrh.RequestHeaderProcessor = &mockHeaderDataProducer{}
)

// mockConsumerOrderingPolicy is an OrderingPolicy that consumes the given keys.
type mockConsumerOrderingPolicy struct {
	fwkfcmocks.MockOrderingPolicy
	consumes map[fwkplugin.DataKey]any
}

func (m *mockConsumerOrderingPolicy) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: m.consumes}
}

func TestResolveDataProducerPhasesPreAdmission(t *testing.T) {
	tokens := fwkplugin.NewDataKey("tokens", "mock")
	class := fwkplugin.NewDataKey("class", "mock")
	load := fwkplugin.NewDataKey("load", "mock")

	tokenizer := &mockDataProducerP{name: "tokenizer", produces: map[fwkplugin.DataKey]any{tokens: nil}}
	classifier := &mockDataProducerP{name: "classifier", produces: map[fwkplugin.DataKey]any{class: nil},
		consumes: map[fwkplugin.DataKey]any{tokens: nil}}
	inflight := &mockDataProducerP{name: "inflight", produces: map[fwkplugin.DataKey]any{load: nil}}
	// A producer that publishes from RequestHeader, as the session-state
	// producer does for the program-aware fairness policy.
	headerProducer := &mockHeaderDataProducer{mockDataProducerP{name: "session", produces: map[fwkplugin.DataKey]any{class: nil}}}

	fairnessOnClass := func() *MockConsumerFairnessPolicy {
		return &MockConsumerFairnessPolicy{consumes: map[fwkplugin.DataKey]any{class: nil}}
	}

	tests := []struct {
		name     string
		plugins  []fwkplugin.Plugin
		explicit map[string]fwkrh.DataProducerPhase
		want     map[string]fwkrh.DataProducerPhase
	}{
		{
			name:    "fairness policy requirement promotes the producer and its inputs",
			plugins: []fwkplugin.Plugin{tokenizer, classifier, inflight, fairnessOnClass()},
			want: map[string]fwkrh.DataProducerPhase{
				"tokenizer":  fwkrh.DataProducerPhasePreAdmission,
				"classifier": fwkrh.DataProducerPhasePreAdmission,
				"inflight":   fwkrh.DataProducerPhaseScheduling,
			},
		},
		{
			name: "optional fairness policy dependency promotes",
			plugins: []fwkplugin.Plugin{inflight,
				&MockConsumerFairnessPolicy{optional: map[fwkplugin.DataKey]any{load: nil}}},
			want: map[string]fwkrh.DataProducerPhase{"inflight": fwkrh.DataProducerPhasePreAdmission},
		},
		{
			name: "ordering policy requirement promotes",
			plugins: []fwkplugin.Plugin{inflight,
				&mockConsumerOrderingPolicy{consumes: map[fwkplugin.DataKey]any{load: nil}}},
			want: map[string]fwkrh.DataProducerPhase{"inflight": fwkrh.DataProducerPhasePreAdmission},
		},
		{
			name: "a producer both phases consume runs in the earlier one",
			plugins: []fwkplugin.Plugin{tokenizer, classifier, fairnessOnClass(),
				&mockScreener{name: "s", consumes: map[fwkplugin.DataKey]any{tokens: nil}}},
			want: map[string]fwkrh.DataProducerPhase{
				"tokenizer":  fwkrh.DataProducerPhasePreAdmission,
				"classifier": fwkrh.DataProducerPhasePreAdmission,
			},
		},
		{
			name:     "explicit PreAdmission producer promotes its inputs",
			plugins:  []fwkplugin.Plugin{tokenizer, classifier},
			explicit: map[string]fwkrh.DataProducerPhase{"classifier": fwkrh.DataProducerPhasePreAdmission},
			want: map[string]fwkrh.DataProducerPhase{
				"tokenizer":  fwkrh.DataProducerPhasePreAdmission,
				"classifier": fwkrh.DataProducerPhasePreAdmission,
			},
		},
		{
			name:     "explicit RequestHandling is not overridden by a fairness policy",
			plugins:  []fwkplugin.Plugin{classifier, tokenizer, fairnessOnClass()},
			explicit: map[string]fwkrh.DataProducerPhase{"classifier": fwkrh.DataProducerPhaseRequestHandling},
			want: map[string]fwkrh.DataProducerPhase{
				"classifier": fwkrh.DataProducerPhaseRequestHandling,
				"tokenizer":  fwkrh.DataProducerPhaseRequestHandling,
			},
		},
		{
			name:    "a producer that is also a RequestHeaderProcessor is not promoted",
			plugins: []fwkplugin.Plugin{headerProducer, fairnessOnClass()},
			want:    map[string]fwkrh.DataProducerPhase{"session": fwkrh.DataProducerPhaseScheduling},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, ResolveDataProducerPhases(tt.plugins, tt.explicit))
		})
	}
}

func TestValidatePreAdmissionProducers(t *testing.T) {
	class := fwkplugin.NewDataKey("class", "mock")
	preAdmission := map[string]fwkrh.DataProducerPhase{"classifier": fwkrh.DataProducerPhasePreAdmission}

	t.Run("a capable producer serves a fairness policy", func(t *testing.T) {
		classifier := &mockPreAdmissionProducer{
			mockDataProducerP{name: "classifier", produces: map[fwkplugin.DataKey]any{class: nil}}, true}
		fairness := &MockConsumerFairnessPolicy{
			MockFairnessPolicy: fwkfcmocks.MockFairnessPolicy{TypedNameV: fwkplugin.TypedName{Name: "fairness", Type: "mock-fairness"}},
			consumes:           map[fwkplugin.DataKey]any{class: nil},
		}
		plugins := []fwkplugin.Plugin{fairness, classifier}
		ordered, err := ValidateAndOrderDataDependencies(plugins,
			WithDataProducerPhases(ResolveDataProducerPhases(plugins, nil)))
		require.NoError(t, err)
		assert.Equal(t, []string{"classifier/mock", "fairness/mock-fairness"}, ordered)
	})

	t.Run("a producer that does not implement the capability is rejected", func(t *testing.T) {
		classifier := &mockDataProducerP{name: "classifier", produces: map[fwkplugin.DataKey]any{class: nil}}
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{classifier},
			WithDataProducerPhases(preAdmission))
		require.ErrorIs(t, err, ErrPreAdmissionUnsupported)
		assert.ErrorContains(t, err, "classifier/mock")
	})

	t.Run("a producer that reports false is rejected", func(t *testing.T) {
		classifier := &mockPreAdmissionProducer{
			mockDataProducerP{name: "classifier", produces: map[fwkplugin.DataKey]any{class: nil}}, false}
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{classifier},
			WithDataProducerPhases(preAdmission))
		require.ErrorIs(t, err, ErrPreAdmissionUnsupported)
	})

	t.Run("a producer declaring a key bound before admission is rejected", func(t *testing.T) {
		// The Director binds all three before the phase runs, so a value a
		// pre-admission producer wrote under them would never be read.
		for _, denied := range []fwkplugin.DataKey{fwkrh.PriorityKey, fwkrh.TenantKey, fwkrh.ResolvedBandKey} {
			classifier := &mockPreAdmissionProducer{
				mockDataProducerP{name: "classifier", produces: map[fwkplugin.DataKey]any{class: nil, denied: nil}}, true}
			_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{classifier},
				WithDataProducerPhases(preAdmission))
			require.ErrorIsf(t, err, ErrPreAdmissionDeniedKey, "key %s", denied)
			assert.ErrorContains(t, err, denied.String())
		}
	})

	t.Run("a capable producer that also processes request headers is rejected", func(t *testing.T) {
		// RequestHeaderProcessor keeps the producer in RequestHeaderLayer
		// whatever its phase, so the DAG would model it a phase earlier than
		// its Produce runs.
		classifier := &mockCapableHeaderProducer{
			mockHeaderDataProducer: mockHeaderDataProducer{
				mockDataProducerP{name: "classifier", produces: map[fwkplugin.DataKey]any{class: nil}}},
		}
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{classifier},
			WithDataProducerPhases(preAdmission))
		require.ErrorIs(t, err, ErrPreAdmissionHeaderProducer)
		assert.ErrorContains(t, err, "classifier/mock")
		// Both ways out are named: a plugin keeping RequestHeader drops the
		// phase, one migrating into the phase drops RequestHeader.
		assert.ErrorContains(t, err, "keep publishing from RequestHeader")
		assert.ErrorContains(t, err, "drop RequestHeader and publish only from Produce")
	})

	t.Run("a fairness policy consuming a Scheduling producer fails with a hint", func(t *testing.T) {
		classifier := &mockPreAdmissionProducer{
			mockDataProducerP{name: "classifier", produces: map[fwkplugin.DataKey]any{class: nil}}, true}
		fairness := &MockConsumerFairnessPolicy{consumes: map[fwkplugin.DataKey]any{class: nil}}
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{fairness, classifier},
			WithDataProducerPhases(map[string]fwkrh.DataProducerPhase{"classifier": fwkrh.DataProducerPhaseScheduling}))
		assert.ErrorContains(t, err, "producer classifier/mock needs to be executed before consumer")
		assert.ErrorContains(t, err, "run the producer in the PreAdmission phase")
	})
}

// mockCapableHeaderProducer opts into DataProducerPhasePreAdmission while also
// processing request headers, the combination the phase cannot honor.
type mockCapableHeaderProducer struct {
	mockHeaderDataProducer
}

func (m *mockCapableHeaderProducer) SupportsPreAdmission() bool { return true }

var (
	_ fwkrh.PreAdmissionCapable    = &mockCapableHeaderProducer{}
	_ fwkrh.RequestHeaderProcessor = &mockCapableHeaderProducer{}
)

// TestResolveDataProducerPhasesPreAdmissionTransitive verifies that promotion
// into DataProducerPhasePreAdmission follows a producer chain of any length,
// not only the producer a flow control plugin names.
func TestResolveDataProducerPhasesPreAdmissionTransitive(t *testing.T) {
	keys := []fwkplugin.DataKey{
		fwkplugin.NewDataKey("tokens", "mock"),
		fwkplugin.NewDataKey("prefix", "mock"),
		fwkplugin.NewDataKey("class", "mock"),
	}
	capable := func(name string, produces fwkplugin.DataKey, consumes ...fwkplugin.DataKey) *mockPreAdmissionProducer {
		deps := map[fwkplugin.DataKey]any{}
		for _, key := range consumes {
			deps[key] = nil
		}
		return &mockPreAdmissionProducer{
			mockDataProducerP{name: name, produces: map[fwkplugin.DataKey]any{produces: nil}, consumes: deps}, true}
	}
	tokenizer := capable("tokenizer", keys[0])
	prefix := capable("prefix", keys[1], keys[0])
	classifier := capable("classifier", keys[2], keys[1])
	fairness := &MockConsumerFairnessPolicy{
		MockFairnessPolicy: fwkfcmocks.MockFairnessPolicy{TypedNameV: fwkplugin.TypedName{Name: "fairness", Type: "mock-fairness"}},
		consumes:           map[fwkplugin.DataKey]any{keys[2]: nil},
	}

	plugins := []fwkplugin.Plugin{tokenizer, prefix, classifier, fairness}
	phases := ResolveDataProducerPhases(plugins, nil)
	assert.Equal(t, map[string]fwkrh.DataProducerPhase{
		"tokenizer":  fwkrh.DataProducerPhasePreAdmission,
		"prefix":     fwkrh.DataProducerPhasePreAdmission,
		"classifier": fwkrh.DataProducerPhasePreAdmission,
	}, phases)

	// Producers of one phase still run in dependency order, not by name.
	ordered, err := ValidateAndOrderDataDependencies(plugins, WithDataProducerPhases(phases))
	require.NoError(t, err)
	assert.Equal(t, []string{"tokenizer/mock", "prefix/mock", "classifier/mock", "fairness/mock-fairness"}, ordered)
}

// TestValidatePreAdmissionProducerCycle verifies that a dependency cycle among
// producers a flow control plugin reaches is still rejected at startup.
func TestValidatePreAdmissionProducerCycle(t *testing.T) {
	k1 := fwkplugin.NewDataKey("k1", "mock")
	k2 := fwkplugin.NewDataKey("k2", "mock")
	first := &mockPreAdmissionProducer{
		mockDataProducerP{name: "first", produces: map[fwkplugin.DataKey]any{k1: nil},
			consumes: map[fwkplugin.DataKey]any{k2: nil}}, true}
	second := &mockPreAdmissionProducer{
		mockDataProducerP{name: "second", produces: map[fwkplugin.DataKey]any{k2: nil},
			consumes: map[fwkplugin.DataKey]any{k1: nil}}, true}
	fairness := &MockConsumerFairnessPolicy{consumes: map[fwkplugin.DataKey]any{k1: nil}}

	plugins := []fwkplugin.Plugin{first, second, fairness}
	_, err := ValidateAndOrderDataDependencies(plugins,
		WithDataProducerPhases(ResolveDataProducerPhases(plugins, nil)))
	assert.ErrorContains(t, err, "cycle detected")
}
