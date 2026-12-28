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

package datalayer

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"strings"
	"testing"

	"github.com/go-logr/logr/funcr"
	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/util"
)

var mockProducedDataKey = fwkplugin.NewDataKey("mockProducedData", "mock")

type mockDataProducerP struct {
	name       string
	pluginType string
	produces   map[fwkplugin.DataKey]any
	consumes   map[fwkplugin.DataKey]any
	optional   map[fwkplugin.DataKey]any
}

type mockProducedDataType struct {
	value int
}

func (m *mockProducedDataType) Clone() fwkdl.Cloneable {
	return &mockProducedDataType{value: m.value}
}

func (m *mockDataProducerP) TypedName() fwkplugin.TypedName {
	t := m.pluginType
	if t == "" {
		t = "mock"
	}
	return fwkplugin.TypedName{Name: m.name, Type: t}
}

func (m *mockDataProducerP) Produces() map[fwkplugin.DataKey]any {
	return m.produces
}

func (m *mockDataProducerP) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: m.consumes, Optional: m.optional}
}

func TestOptionalDataDependencyOrder(t *testing.T) {
	key := fwkplugin.NewDataKey("prefixMatch", "cache")
	cache := &mockDataProducerP{name: "cache", produces: map[fwkplugin.DataKey]any{key: int(0)}}
	load := &mockDataProducerP{name: "load", optional: map[fwkplugin.DataKey]any{key: int(0)}}

	t.Run("configured producer precedes optional consumer", func(t *testing.T) {
		dag, err := buildDAG(
			map[string]fwkplugin.ProducerPlugin{"cache/mock": cache, "load/mock": load},
			map[string]fwkplugin.ConsumerPlugin{"load/mock": load}, nil)
		assert.NoError(t, err)
		assert.Equal(t, []string{"cache/mock"}, dag["load/mock"])
		ordered, err := util.TopologicalSort(dag)
		assert.NoError(t, err)
		assert.Equal(t, []string{"cache/mock", "load/mock"}, ordered)
	})

	t.Run("absent optional producer allows fallback", func(t *testing.T) {
		ordered, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{load})
		assert.NoError(t, err)
		assert.Equal(t, []string{"load/mock"}, ordered)

		handle := fwkplugin.NewEppHandle(context.Background(), func() []k8stypes.NamespacedName { return nil })
		handle.AddPlugin(load.TypedName().Name, load)
		factory := fwkplugin.FactoryFunc(func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
			t.Error("optional dependency must not instantiate its default producer")
			return cache, nil
		})
		err = CreateMissingDataProducers(context.Background(), map[string]string{key.String(): "cache"},
			map[string]fwkplugin.FactoryFunc{"cache": factory}, handle)
		assert.NoError(t, err)
		assert.Len(t, handle.GetAllPlugins(), 1)
	})

	t.Run("optional dependency type must match", func(t *testing.T) {
		wrong := &mockDataProducerP{name: "wrong", optional: map[fwkplugin.DataKey]any{key: string("")}}
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{cache, wrong})
		assert.ErrorContains(t, err, "but the producer declared type")
	})

	t.Run("nil consumer witness accepts any produced type", func(t *testing.T) {
		untyped := &mockDataProducerP{name: "untyped", optional: map[fwkplugin.DataKey]any{key: nil}}
		ordered, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{cache, untyped})
		assert.NoError(t, err)
		assert.Equal(t, []string{"cache/mock", "untyped/mock"}, ordered)
	})

	t.Run("optional dependency respects execution layers", func(t *testing.T) {
		consumer := &MockConsumerFairnessPolicy{optional: map[fwkplugin.DataKey]any{key: int(0)}}
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{cache, consumer})
		assert.ErrorContains(t, err, "invalid plugin layer execution order")
	})

	t.Run("optional cycle is rejected", func(t *testing.T) {
		other := fwkplugin.NewDataKey("load", "load")
		first := &mockDataProducerP{name: "first", produces: map[fwkplugin.DataKey]any{key: nil}, optional: map[fwkplugin.DataKey]any{other: nil}}
		second := &mockDataProducerP{name: "second", produces: map[fwkplugin.DataKey]any{other: nil}, consumes: map[fwkplugin.DataKey]any{key: nil}}
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{first, second})
		assert.ErrorContains(t, err, "cycle detected")
	})
}

func (m *mockDataProducerP) Produce(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	endpoints[0].Put(mockProducedDataKey, &mockProducedDataType{value: 42})
	return nil
}

// typedMockPlugin is a DataProducer whose TypedName.Type can be set explicitly,
// allowing tests to simulate a plugin whose registry type is already present.
type typedMockPlugin struct {
	typeName string
	produces map[fwkplugin.DataKey]any
}

func (m *typedMockPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.typeName, Type: m.typeName}
}

func (m *typedMockPlugin) Produces() map[fwkplugin.DataKey]any { return m.produces }
func (m *typedMockPlugin) Produce(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) error {
	return nil
}

type MockConsumerFairnessPolicy struct {
	fwkfcmocks.MockFairnessPolicy
	consumes map[fwkplugin.DataKey]any
	optional map[fwkplugin.DataKey]any
}

func (m *MockConsumerFairnessPolicy) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: m.consumes, Optional: m.optional}
}

type MockSchedulingPlugin struct {
	fwksched.Scorer
	consumes map[fwkplugin.DataKey]any
}

func (m *MockSchedulingPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: "MockSchedulingPlugin", Type: "mock"}
}

func (m *MockSchedulingPlugin) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: m.consumes}
}

// mockRequestHeaderProducer publishes a request attribute from RequestHeader,
// before flow control.
type mockRequestHeaderProducer struct {
	name                 string
	produces             map[fwkplugin.DataKey]any
	consumes             map[fwkplugin.DataKey]any
	optionalInPreRequest map[fwkplugin.DataKey]any
}

func (m *mockRequestHeaderProducer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "mock-request-header"}
}

func (m *mockRequestHeaderProducer) Produces() map[fwkplugin.DataKey]any { return m.produces }

func (m *mockRequestHeaderProducer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: m.consumes, OptionalInPreRequest: m.optionalInPreRequest}
}

func (m *mockRequestHeaderProducer) RequestHeader(context.Context, *fwksched.InferenceRequest) error {
	return nil
}

// mockRequestHeaderRecorder publishes its attribute from RequestHeader and also
// records later lifecycle events, like a session tracker.
type mockRequestHeaderRecorder struct {
	mockRequestHeaderProducer
}

func (m *mockRequestHeaderRecorder) PreRequest(context.Context, *fwksched.InferenceRequest, *fwksched.SchedulingResult) error {
	return nil
}

var (
	_ fwkrh.RequestHeaderProcessor = &mockRequestHeaderProducer{}
	_ fwkrh.RequestHeaderProcessor = &mockRequestHeaderRecorder{}
	_ fwkrh.PreRequest             = &mockRequestHeaderRecorder{}
)

func TestValidatePluginExecutionOrder(t *testing.T) {
	dkA := fwkplugin.NewDataKey("keyA", "mock")
	// Request control plugin that produces data.
	pluginA := &mockDataProducerP{name: "A", produces: map[fwkplugin.DataKey]any{dkA: nil}}
	// Flow control plugin.
	consumerFairnessPolicyPlugin := MockConsumerFairnessPolicy{consumes: map[fwkplugin.DataKey]any{dkA: nil}}
	// Scheduling plugin.
	consumerSchedulingPlugin := MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{dkA: nil}}
	if _, ok := any(pluginA).(fwkrh.DataProducer); !ok {
		t.Fatalf("pluginA should implement DataProducer")
	}
	headerProducer := &mockRequestHeaderProducer{name: "header", produces: map[fwkplugin.DataKey]any{dkA: nil}}
	headerRecorder := &mockRequestHeaderRecorder{mockRequestHeaderProducer{name: "recorder", produces: map[fwkplugin.DataKey]any{dkA: nil}}}
	consumerHeaderRecorder := &mockRequestHeaderRecorder{mockRequestHeaderProducer{name: "consumer-recorder", consumes: map[fwkplugin.DataKey]any{dkA: nil}}}

	testCases := []struct {
		name        string
		plugins     []fwkplugin.Plugin
		expectedErr string
	}{
		{
			name:        "Plugins with no dependencies",
			plugins:     []fwkplugin.Plugin{pluginA},
			expectedErr: "",
		},
		{
			name:        "FC depends on a request control plugin (invalid layer execution order)",
			plugins:     []fwkplugin.Plugin{pluginA, &consumerFairnessPolicyPlugin},
			expectedErr: "invalid plugin layer execution order",
		},
		{
			name:        "Scheduling plugin depends on a request control plugin",
			plugins:     []fwkplugin.Plugin{pluginA, &consumerSchedulingPlugin},
			expectedErr: "",
		},
		{
			name:        "FC depends on a request header plugin",
			plugins:     []fwkplugin.Plugin{headerProducer, &consumerFairnessPolicyPlugin},
			expectedErr: "",
		},
		{
			name:        "FC depends on a request header plugin that also implements PreRequest",
			plugins:     []fwkplugin.Plugin{headerRecorder, &consumerFairnessPolicyPlugin},
			expectedErr: "",
		},
		{
			name:        "Request header plugin with PreRequest depends on a request control plugin (invalid layer execution order)",
			plugins:     []fwkplugin.Plugin{pluginA, consumerHeaderRecorder},
			expectedErr: "invalid plugin layer execution order",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ValidateAndOrderDataDependencies(tc.plugins)
			if tc.expectedErr != "" {
				assert.Error(t, err)
				assert.Contains(t, err.Error(), tc.expectedErr)
				return
			}
			assert.NoError(t, err)
		})
	}
}

// TestOptionalInPreRequestOrder checks that a key read only in PreRequest may
// come from a plugin that runs after RequestHeader, and that this relaxes the
// layer check for that key alone.
func TestOptionalInPreRequestOrder(t *testing.T) {
	keyA := fwkplugin.NewDataKey("keyA", "mock")
	keyB := fwkplugin.NewDataKey("keyB", "mock")
	keySched := fwkplugin.NewDataKey("keySched", "mock")
	producer := &mockDataProducerP{name: "A", produces: map[fwkplugin.DataKey]any{keyA: 0, keyB: 0}}

	t.Run("runs_after_the_producer", func(t *testing.T) {
		consumer := &mockRequestHeaderRecorder{mockRequestHeaderProducer{
			name: "recorder", optionalInPreRequest: map[fwkplugin.DataKey]any{keyA: 0, keySched: 0},
		}}
		order, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{consumer, producer})
		require.NoError(t, err)
		require.Equal(t, []string{producer.TypedName().String(), consumer.TypedName().String()}, order)
	})

	for _, tc := range []struct {
		name     string
		consumer fwkplugin.Plugin
		wantErr  string
	}{
		{
			// The producer publishes both keys, so the allowed one must not hide the other.
			name: "another_key_of_the_same_producer_is_read_earlier",
			consumer: &mockRequestHeaderRecorder{mockRequestHeaderProducer{
				name:                 "recorder",
				consumes:             map[fwkplugin.DataKey]any{keyB: 0},
				optionalInPreRequest: map[fwkplugin.DataKey]any{keyA: 0},
			}},
			wantErr: "invalid plugin layer execution order",
		},
		{
			name: "key_is_also_read_earlier",
			consumer: &mockRequestHeaderRecorder{mockRequestHeaderProducer{
				name:                 "recorder",
				consumes:             map[fwkplugin.DataKey]any{keyA: 0},
				optionalInPreRequest: map[fwkplugin.DataKey]any{keyA: 0},
			}},
			wantErr: "invalid plugin layer execution order",
		},
		{
			name: "type_mismatch",
			consumer: &mockRequestHeaderRecorder{mockRequestHeaderProducer{
				name: "recorder", optionalInPreRequest: map[fwkplugin.DataKey]any{keyA: ""},
			}},
			wantErr: "with type string, but the producer declared type int",
		},
		{
			name: "consumer_without_pre_request",
			consumer: &mockRequestHeaderProducer{
				name: "header", optionalInPreRequest: map[fwkplugin.DataKey]any{keyA: 0},
			},
			wantErr: "does not implement PreRequest",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Map iteration order picks the key that is checked first.
			for range 20 {
				_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{producer, tc.consumer})
				require.ErrorContains(t, err, tc.wantErr)
			}
		})
	}
}

func TestDAGAndTopologicalOrder(t *testing.T) {
	dkA := fwkplugin.NewDataKey("keyA", "mock")
	dkB := fwkplugin.NewDataKey("keyB", "mock")
	dkX := fwkplugin.NewDataKey("keyX", "mock")
	dkY := fwkplugin.NewDataKey("keyY", "mock")
	dkZ := fwkplugin.NewDataKey("keyZ", "mock")
	dkP := fwkplugin.NewDataKey("keyP", "mock")

	pluginA := &mockDataProducerP{name: "A", produces: map[fwkplugin.DataKey]any{dkA: nil}}
	pluginB := &mockDataProducerP{name: "B", consumes: map[fwkplugin.DataKey]any{dkA: nil}, produces: map[fwkplugin.DataKey]any{dkB: nil}}
	pluginC := &mockDataProducerP{name: "C", consumes: map[fwkplugin.DataKey]any{dkB: nil}}
	pluginD := &mockDataProducerP{name: "D", consumes: map[fwkplugin.DataKey]any{dkA: nil}}
	pluginE := &mockDataProducerP{name: "E"} // No dependencies

	// Cycle plugins
	pluginX := &mockDataProducerP{name: "X", produces: map[fwkplugin.DataKey]any{dkX: nil}, consumes: map[fwkplugin.DataKey]any{dkY: nil}}
	pluginY := &mockDataProducerP{name: "Y", produces: map[fwkplugin.DataKey]any{dkY: nil}, consumes: map[fwkplugin.DataKey]any{dkX: nil}}

	// Data type mismatch plugin.
	pluginZ1 := &mockDataProducerP{name: "Z1", produces: map[fwkplugin.DataKey]any{dkZ: int(0)}}
	pluginZ2 := &mockDataProducerP{name: "Z2", consumes: map[fwkplugin.DataKey]any{dkZ: string("")}}

	// Same type different pointers.
	pluginP1 := &mockDataProducerP{name: "P1", produces: map[fwkplugin.DataKey]any{dkP: &mockProducedDataType{}}}
	pluginP2 := &mockDataProducerP{name: "P2", consumes: map[fwkplugin.DataKey]any{dkP: &mockProducedDataType{}}}

	testCases := []struct {
		name        string
		plugins     []fwkrh.DataProducer
		expectedDAG map[string][]string
		expectedErr string
	}{
		{
			name:        "No plugins",
			plugins:     []fwkrh.DataProducer{},
			expectedDAG: map[string][]string{},
			expectedErr: "",
		},
		{
			name:    "Plugins with no dependencies",
			plugins: []fwkrh.DataProducer{pluginA, pluginE},
			expectedDAG: map[string][]string{
				"A/mock": {},
				"E/mock": {},
			},
			expectedErr: "",
		},
		{
			name:    "Simple linear dependency (C -> B -> A)",
			plugins: []fwkrh.DataProducer{pluginA, pluginB, pluginC},
			expectedDAG: map[string][]string{
				"A/mock": {},
				"B/mock": {"A/mock"},
				"C/mock": {"B/mock"},
			},
			expectedErr: "",
		},
		{
			name:    "DAG with multiple dependencies (B -> A, D -> A, E independent)",
			plugins: []fwkrh.DataProducer{pluginA, pluginB, pluginD, pluginE},
			expectedDAG: map[string][]string{
				"A/mock": {},
				"B/mock": {"A/mock"},
				"D/mock": {"A/mock"},
				"E/mock": {},
			},
			expectedErr: "",
		},
		{
			name:        "Graph with a cycle (X -> Y, Y -> X)",
			plugins:     []fwkrh.DataProducer{pluginX, pluginY},
			expectedDAG: nil,
			expectedErr: "cycle detected",
		},
		{
			name:        "Data type mismatch between produced and consumed data",
			plugins:     []fwkrh.DataProducer{pluginZ1, pluginZ2},
			expectedDAG: nil,
			expectedErr: "data type mismatch between produced and consumed data",
		},
		{
			name:    "Same type different pointers (should succeed)",
			plugins: []fwkrh.DataProducer{pluginP1, pluginP2},
			expectedDAG: map[string][]string{
				"P1/mock": {},
				"P2/mock": {"P1/mock"},
			},
			expectedErr: "",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			producers := make(map[string]fwkplugin.ProducerPlugin)
			consumers := make(map[string]fwkplugin.ConsumerPlugin)
			for _, p := range tc.plugins {
				if pp, ok := p.(fwkplugin.ProducerPlugin); ok {
					producers[p.TypedName().String()] = pp
				}
				if cp, ok := p.(fwkplugin.ConsumerPlugin); ok {
					consumers[p.TypedName().String()] = cp
				}
			}
			dag, err := buildDAG(producers, consumers, nil)
			if err != nil {
				if tc.expectedErr != "" {
					assert.Error(t, err)
					assert.Contains(t, err.Error(), tc.expectedErr)
					return
				}
				assert.NoError(t, err)
			}
			orderedPlugins, err := util.TopologicalSort(dag)

			if tc.expectedErr != "" {
				assert.Error(t, err)
				assert.Contains(t, err.Error(), tc.expectedErr)
				return
			}
			assert.NoError(t, err)

			// Normalize the slices in the maps for consistent comparison
			normalizedDAG := make(map[string][]string)
			maps.Copy(normalizedDAG, dag)
			normalizedExpectedDAG := make(map[string][]string)
			maps.Copy(normalizedExpectedDAG, tc.expectedDAG)

			if diff := cmp.Diff(normalizedExpectedDAG, normalizedDAG); diff != "" {
				t.Errorf("dataProducerGraph() mismatch (-want +got):\n%s", diff)
			}

			assertTopologicalOrder(t, dag, orderedPlugins)
		})
	}
}

func TestCreateMissingDataProducers(t *testing.T) {
	producerTypeA := "producer-a"
	producerTypeB := "producer-b"
	nonProducerType := "non-producer"
	failingType := "failing"

	keyA := fwkplugin.NewDataKey("keyA", producerTypeA)
	keyB := fwkplugin.NewDataKey("keyB", producerTypeB)
	keyAFailing := fwkplugin.NewDataKey("keyA", failingType)
	keyANonProducer := fwkplugin.NewDataKey("keyA", nonProducerType)

	// A DataProducer that produces keyA.
	producerAFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{name: name, produces: map[fwkplugin.DataKey]any{keyA: nil}}, nil
	})

	// A DataProducer that produces keyB.
	producerBFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{name: name, produces: map[fwkplugin.DataKey]any{keyB: nil}}, nil
	})

	// A non-ProducerPlugin registry entry (e.g. a scheduling scorer).
	nonProducerFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyA: nil}}, nil
	})

	// A factory that always fails.
	failingFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return nil, errors.New("requires params")
	})

	testCases := []struct {
		name                    string
		existingPlugins         []fwkplugin.Plugin
		defaultProducerRegistry map[string]string
		factoryRegistry         map[string]fwkplugin.FactoryFunc
		wantTypes               []string // TypedName.Type of expected auto-created producers
		wantErr                 bool
	}{
		{
			name: "creates producer for missing consumed key",
			existingPlugins: []fwkplugin.Plugin{
				&MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyA: nil}},
			},
			defaultProducerRegistry: map[string]string{keyA.String(): producerTypeA},
			factoryRegistry:         map[string]fwkplugin.FactoryFunc{producerTypeA: producerAFactory},
			wantTypes:               []string{producerTypeA},
		},
		{
			name: "no missing keys - nothing created",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{name: "existing-a", produces: map[fwkplugin.DataKey]any{keyA: nil}},
				&MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyA: nil}},
			},
			factoryRegistry: map[string]fwkplugin.FactoryFunc{producerTypeA: producerAFactory},
			wantTypes:       nil,
		},
		{
			name: "producer already present by type - not duplicated",
			existingPlugins: []fwkplugin.Plugin{
				// Simulate a plugin whose type matches the registry key.
				&typedMockPlugin{typeName: producerTypeA, produces: map[fwkplugin.DataKey]any{keyA: nil}},
				&MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyA: nil}},
			},
			factoryRegistry: map[string]fwkplugin.FactoryFunc{producerTypeA: producerAFactory},
			wantTypes:       nil,
		},
		{
			name: "failing factory returns error",
			existingPlugins: []fwkplugin.Plugin{
				&MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyAFailing: nil}},
			},
			defaultProducerRegistry: map[string]string{keyAFailing.String(): failingType},
			factoryRegistry:         map[string]fwkplugin.FactoryFunc{failingType: failingFactory},
			wantErr:                 true,
		},
		{
			name: "non-ProducerPlugin registry entry is invalid",
			existingPlugins: []fwkplugin.Plugin{
				&MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyANonProducer: nil}},
			},
			defaultProducerRegistry: map[string]string{keyANonProducer.String(): nonProducerType},
			factoryRegistry:         map[string]fwkplugin.FactoryFunc{nonProducerType: nonProducerFactory},
			wantErr:                 true,
		},
		{
			name: "only relevant producer is created among multiple registry entries",
			existingPlugins: []fwkplugin.Plugin{
				&MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyA: nil}},
			},
			defaultProducerRegistry: map[string]string{keyA.String(): producerTypeA},
			factoryRegistry: map[string]fwkplugin.FactoryFunc{
				producerTypeA: producerAFactory,
				producerTypeB: producerBFactory,
			},
			wantTypes: []string{producerTypeA},
		},
		{
			name: "poll status of a configured polling source is produced",
			existingPlugins: []fwkplugin.Plugin{
				NewPollStatusProducer(&Config{Sources: []DataSourceConfig{{Plugin: &toggleSource{}}}}),
				&MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{fwkdl.PollStatusDataKey("toggle"): nil}},
			},
			wantTypes: nil,
		},
		{
			name: "poll status of a polling source missing from the data layer config is missing",
			existingPlugins: []fwkplugin.Plugin{
				&toggleSource{},
				NewPollStatusProducer(&Config{}),
				&MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{fwkdl.PollStatusDataKey("toggle"): nil}},
			},
			wantErr: true,
		},
		{
			name:            "no consumers - nothing created",
			existingPlugins: []fwkplugin.Plugin{},
			factoryRegistry: map[string]fwkplugin.FactoryFunc{producerTypeA: producerAFactory},
			wantTypes:       nil,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			handle := fwkplugin.NewEppHandle(context.Background(), func() []k8stypes.NamespacedName { return nil })
			for _, p := range tc.existingPlugins {
				handle.AddPlugin(p.TypedName().Name, p)
			}

			err := CreateMissingDataProducers(context.Background(), tc.defaultProducerRegistry, tc.factoryRegistry, handle)

			if tc.wantErr {
				assert.Error(t, err)
				return
			}
			assert.NoError(t, err)

			// The auto-created plugin is named after its registry type (the pluginType
			// passed to the factory), so we compare by name.
			var gotNames []string
			for _, p := range handle.GetAllPlugins() {
				isExisting := false
				for _, ep := range tc.existingPlugins {
					if ep.TypedName() == p.TypedName() {
						isExisting = true
						break
					}
				}
				if !isExisting {
					gotNames = append(gotNames, p.TypedName().Name)
				}
			}

			assert.ElementsMatch(t, tc.wantTypes, gotNames)
		})
	}
}

// TestCreateMissingDataProducers_Transitive verifies that a producer auto-created
// to satisfy one consumer, which itself declares a Required dependency, triggers
// creation of that second producer in the same call (transitive resolution).
func TestCreateMissingDataProducers_Transitive(t *testing.T) {
	typeOuter := "producer-outer"
	typeInner := "producer-inner"
	keyOuter := fwkplugin.NewDataKey("keyOuter", typeOuter)
	keyInner := fwkplugin.NewDataKey("keyInner", typeInner)

	// producer-outer produces keyOuter and itself requires keyInner.
	outerFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{
			name:     name,
			produces: map[fwkplugin.DataKey]any{keyOuter: nil},
			consumes: map[fwkplugin.DataKey]any{keyInner: nil},
		}, nil
	})
	// producer-inner produces keyInner with no further dependencies.
	innerFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{name: name, produces: map[fwkplugin.DataKey]any{keyInner: nil}}, nil
	})

	handle := fwkplugin.NewEppHandle(context.Background(), func() []k8stypes.NamespacedName { return nil })
	// Only a consumer of keyOuter is configured; neither producer is present.
	handle.AddPlugin("consumer", &MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyOuter: nil}})

	err := CreateMissingDataProducers(context.Background(),
		map[string]string{keyOuter.String(): typeOuter, keyInner.String(): typeInner},
		map[string]fwkplugin.FactoryFunc{typeOuter: outerFactory, typeInner: innerFactory},
		handle)
	assert.NoError(t, err)

	assert.NotNil(t, handle.Plugin(typeOuter), "directly-needed producer should be auto-created")
	assert.NotNil(t, handle.Plugin(typeInner), "transitive dependency should be auto-created in the same call")
}

// TestCreateMissingDataProducers_UnresolvedRequiredKey verifies that a Required key which
// resolution cannot satisfy is reported, both when the default producer's name is already
// taken by a plugin that does not produce the key, and when the factory registers its
// plugin under a name other than the one it was asked for.
func TestCreateMissingDataProducers_UnresolvedRequiredKey(t *testing.T) {
	const (
		producerType  = "producer-a"
		consumerName  = "MockSchedulingPlugin"
		otherKeyName  = "keyOther"
		otherProducer = "elsewhere"
	)
	keyA := fwkplugin.NewDataKey("keyA", producerType)
	keyOther := fwkplugin.NewDataKey(otherKeyName, producerType)

	// A factory that ignores the name it is given, so the plugin is registered under
	// a name the resolution loop does not look up.
	misnamedFactory := fwkplugin.FactoryFunc(func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{name: otherProducer, produces: map[fwkplugin.DataKey]any{keyOther: nil}}, nil
	})

	testCases := []struct {
		name            string
		existingPlugins []fwkplugin.Plugin
		factoryRegistry map[string]fwkplugin.FactoryFunc
	}{
		{
			name: "default producer name is taken by a plugin that does not produce the key",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{name: producerType, produces: map[fwkplugin.DataKey]any{keyOther: nil}},
			},
			factoryRegistry: map[string]fwkplugin.FactoryFunc{},
		},
		{
			name:            "factory registers the producer under a different name",
			factoryRegistry: map[string]fwkplugin.FactoryFunc{producerType: misnamedFactory},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			handle := fwkplugin.NewEppHandle(context.Background(), func() []k8stypes.NamespacedName { return nil })
			handle.AddPlugin(consumerName, &MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyA: nil}})
			for _, p := range tc.existingPlugins {
				handle.AddPlugin(p.TypedName().Name, p)
			}

			err := CreateMissingDataProducers(context.Background(),
				map[string]string{keyA.String(): producerType}, tc.factoryRegistry, handle)

			assert.ErrorIs(t, err, ErrUnresolvedDataKeys)
			assert.ErrorContains(t, err, keyA.String())
			assert.ErrorContains(t, err, consumerName)
			assert.ErrorContains(t, err, producerType)
		})
	}
}

// TestCreateMissingDataProducers_MutualDefaults verifies that default producers which
// require each other are both created without looping, and that the cycle they form is
// reported by ValidateAndOrderDataDependencies.
func TestCreateMissingDataProducers_MutualDefaults(t *testing.T) {
	const (
		typeFirst  = "producer-first"
		typeSecond = "producer-second"
	)
	keyFirst := fwkplugin.NewDataKey("keyFirst", typeFirst)
	keySecond := fwkplugin.NewDataKey("keySecond", typeSecond)

	firstFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{
			name:     name,
			produces: map[fwkplugin.DataKey]any{keyFirst: nil},
			consumes: map[fwkplugin.DataKey]any{keySecond: nil},
		}, nil
	})
	secondFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{
			name:     name,
			produces: map[fwkplugin.DataKey]any{keySecond: nil},
			consumes: map[fwkplugin.DataKey]any{keyFirst: nil},
		}, nil
	})

	handle := fwkplugin.NewEppHandle(context.Background(), func() []k8stypes.NamespacedName { return nil })
	handle.AddPlugin("consumer", &MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyFirst: nil}})

	err := CreateMissingDataProducers(context.Background(),
		map[string]string{keyFirst.String(): typeFirst, keySecond.String(): typeSecond},
		map[string]fwkplugin.FactoryFunc{typeFirst: firstFactory, typeSecond: secondFactory},
		handle)
	assert.NoError(t, err)
	assert.NotNil(t, handle.Plugin(typeFirst))
	assert.NotNil(t, handle.Plugin(typeSecond))

	_, err = ValidateAndOrderDataDependencies(handle.GetAllPlugins())
	assert.ErrorContains(t, err, "cycle detected")
}

// mockMayConsumerPlugin is a plugin that only optionally consumes certain data keys.
type mockMayConsumerPlugin struct {
	name             string
	optionalConsumes map[fwkplugin.DataKey]any
}

func (m *mockMayConsumerPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "mock"}
}

func (m *mockMayConsumerPlugin) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Optional: m.optionalConsumes}
}

// mockMixedConsumerPlugin is a plugin that has both required Consumes and optional OptionalConsumes.
// This models a real plugin like prefix cache scorer — requires prefix-match data,
// but optionally uses tokenized input and falls back to raw text if unavailable.
type mockMixedConsumerPlugin struct {
	name             string
	consumes         map[fwkplugin.DataKey]any
	optionalConsumes map[fwkplugin.DataKey]any
}

func (m *mockMixedConsumerPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Name: m.name, Type: "mock"}
}

func (m *mockMixedConsumerPlugin) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{Required: m.consumes, Optional: m.optionalConsumes}
}

func TestCreateMissingDataProducers_MayConsume(t *testing.T) {
	producerTypeA := "producer-a"
	keyA := fwkplugin.NewDataKey("keyA", producerTypeA)

	producerAFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{name: name, produces: map[fwkplugin.DataKey]any{keyA: nil}}, nil
	})

	testCases := []struct {
		name            string
		existingPlugins []fwkplugin.Plugin
		factoryRegistry map[string]fwkplugin.FactoryFunc
		wantErr         bool
	}{
		{
			name: "OptionalConsumes key with no producer — warning only, no error",
			existingPlugins: []fwkplugin.Plugin{
				&mockMayConsumerPlugin{
					name:             "optional-consumer",
					optionalConsumes: map[fwkplugin.DataKey]any{keyA: nil},
				},
			},
			factoryRegistry: map[string]fwkplugin.FactoryFunc{},
			wantErr:         false, // must NOT error
		},
		{
			name: "OptionalConsumes key with a producer present — no warning, no error",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{name: "producer", produces: map[fwkplugin.DataKey]any{keyA: nil}},
				&mockMayConsumerPlugin{
					name:             "optional-consumer",
					optionalConsumes: map[fwkplugin.DataKey]any{keyA: nil},
				},
			},
			factoryRegistry: map[string]fwkplugin.FactoryFunc{producerTypeA: producerAFactory},
			wantErr:         false,
		},
		{
			// Models the real prefix cache scorer — it requires prefix-match data (Consumes)
			// but optionally uses tokenized input (OptionalConsumes), falling back to raw text.
			// The required key has a producer. The optional key does not.
			// Result: no error. Warning logged for the missing optional key.
			name: "plugin with both Consumes and OptionalConsumes — required key has producer, optional does not",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{name: "required-producer", produces: map[fwkplugin.DataKey]any{keyA: nil}},
				&mockMixedConsumerPlugin{
					name:             "prefix-cache-scorer",
					consumes:         map[fwkplugin.DataKey]any{keyA: nil},
					optionalConsumes: map[fwkplugin.DataKey]any{fwkplugin.NewDataKey("tokenized-input", "tokenizer"): nil},
				},
			},
			factoryRegistry: map[string]fwkplugin.FactoryFunc{},
			wantErr:         false,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			handle := fwkplugin.NewEppHandle(context.Background(), func() []k8stypes.NamespacedName { return nil })
			for _, p := range tc.existingPlugins {
				handle.AddPlugin(p.TypedName().Name, p)
			}

			err := CreateMissingDataProducers(context.Background(), map[string]string{}, tc.factoryRegistry, handle)

			if tc.wantErr {
				assert.Error(t, err)
				return
			}
			assert.NoError(t, err)
		})
	}
}

// TestCreateMissingDataProducers_UnproducedOptionalKey verifies that the warning for an
// unproduced optional key names the registered producers of the same data type.
func TestCreateMissingDataProducers_UnproducedOptionalKey(t *testing.T) {
	const (
		typeA      = "producer-a"
		typeB      = "producer-b"
		noProducer = "Warning: optional data key has no producer"
	)
	keyA := fwkplugin.NewDataKey("keyA", typeA)
	keyB := fwkplugin.NewDataKey("keyB", typeB)
	consumer := &mockMayConsumerPlugin{name: "consumer", optionalConsumes: map[fwkplugin.DataKey]any{keyA: nil}}

	testCases := []struct {
		name            string
		existingPlugins []fwkplugin.Plugin
		wantFields      string
	}{
		{
			name: "same_type_producers_under_other_names_are_named",
			existingPlugins: []fwkplugin.Plugin{
				consumer,
				&mockDataProducerP{name: "second", pluginType: typeB, produces: map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("second"): nil}},
				&mockDataProducerP{name: "first", pluginType: typeA, produces: map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("first"): nil}},
			},
			wantFields: `"plugin"="consumer" "dataKey"="keyA/producer-a" "producersOfDataType"=["first/producer-a" "second/producer-b"]`,
		},
		{
			name: "producer_of_another_data_type_is_not_named",
			existingPlugins: []fwkplugin.Plugin{
				consumer,
				&mockDataProducerP{name: "other", pluginType: typeB, produces: map[fwkplugin.DataKey]any{keyB.WithNonEmptyProducerName("other"): nil}},
			},
			wantFields: `"plugin"="consumer" "dataKey"="keyA/producer-a"`,
		},
		{
			name: "key_read_only_in_pre_request",
			existingPlugins: []fwkplugin.Plugin{
				&mockRequestHeaderRecorder{mockRequestHeaderProducer{name: "recorder", optionalInPreRequest: map[fwkplugin.DataKey]any{keyA: nil}}},
			},
			wantFields: `"plugin"="recorder" "dataKey"="keyA/producer-a"`,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var logs []string
			logger := funcr.New(func(_, args string) { logs = append(logs, args) }, funcr.Options{})
			ctx := log.IntoContext(context.Background(), logger)
			handle := fwkplugin.NewEppHandle(ctx, func() []k8stypes.NamespacedName { return nil })
			for _, p := range tc.existingPlugins {
				handle.AddPlugin(p.TypedName().Name, p)
			}

			err := CreateMissingDataProducers(ctx, map[string]string{}, map[string]fwkplugin.FactoryFunc{}, handle)
			assert.NoError(t, err)

			var got []string
			for _, line := range logs {
				if strings.Contains(line, noProducer) {
					_, fields, _ := strings.Cut(line, `"plugin"=`)
					got = append(got, `"plugin"=`+fields)
				}
			}
			assert.Equal(t, []string{tc.wantFields}, got)
		})
	}
}

// TestCreateMissingDataProducers_NoDefaultProducerHint verifies that ErrNoDefaultProducer
// names registered producers of the same data type when a required key has no default.
func TestCreateMissingDataProducers_NoDefaultProducerHint(t *testing.T) {
	t.Parallel()
	const (
		typeA = "producer-a"
		typeB = "producer-b"
	)
	keyA := fwkplugin.NewDataKey("keyA", typeA)
	keyB := fwkplugin.NewDataKey("keyB", typeB)
	autoKey := keyA.WithNonEmptyProducerName("auto")
	missingKey := keyA.WithNonEmptyProducerName("missing")
	consumer := &mockMixedConsumerPlugin{name: "consumer", consumes: map[fwkplugin.DataKey]any{missingKey: nil}}
	factories := map[string]fwkplugin.FactoryFunc{
		"auto": func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
			return &mockDataProducerP{
				name:       name,
				pluginType: typeA,
				produces:   map[fwkplugin.DataKey]any{autoKey: nil},
			}, nil
		},
	}

	testCases := []struct {
		name             string
		existingPlugins  []fwkplugin.Plugin
		defaultProducers map[string]string
		wantErrMsg       string
	}{
		{
			name: "same_type_producers_are_named",
			existingPlugins: []fwkplugin.Plugin{
				consumer,
				&mockDataProducerP{name: "second", pluginType: typeB, produces: map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("second"): nil}},
				&mockDataProducerP{name: "first", pluginType: typeA, produces: map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("first"): nil}},
			},
			wantErrMsg: "no default producer found for missing data key keyA/missing, consumed by consumer; registered producers of the same data type: first/producer-a, second/producer-b",
		},
		{
			name: "other_data_type_producer_is_not_named",
			existingPlugins: []fwkplugin.Plugin{
				consumer,
				&mockDataProducerP{name: "other", pluginType: typeB, produces: map[fwkplugin.DataKey]any{keyB.WithNonEmptyProducerName("other"): nil}},
			},
			wantErrMsg: "no default producer found for missing data key keyA/missing, consumed by consumer",
		},
		{
			name: "multiple_missing_keys_report_first_sorted",
			existingPlugins: []fwkplugin.Plugin{
				&mockMixedConsumerPlugin{
					name: "consumer",
					consumes: map[fwkplugin.DataKey]any{
						keyB.WithNonEmptyProducerName("missing"): nil,
						keyA.WithNonEmptyProducerName("zeta"):    nil,
						keyA.WithNonEmptyProducerName("middle"):  nil,
						keyA.WithNonEmptyProducerName("alpha"):   nil,
					},
				},
			},
			wantErrMsg: "no default producer found for missing data key keyA/alpha, consumed by consumer",
		},
		{
			name: "same_round_auto_created_default_producer_is_named",
			existingPlugins: []fwkplugin.Plugin{
				consumer,
				&mockMixedConsumerPlugin{name: "default-consumer", consumes: map[fwkplugin.DataKey]any{autoKey: nil}},
			},
			defaultProducers: map[string]string{autoKey.String(): "auto"},
			wantErrMsg:       "no default producer found for missing data key keyA/missing, consumed by consumer; registered producers of the same data type: auto/producer-a",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			handle := fwkplugin.NewEppHandle(ctx, func() []k8stypes.NamespacedName { return nil })
			for _, p := range tc.existingPlugins {
				handle.AddPlugin(p.TypedName().Name, p)
			}

			err := CreateMissingDataProducers(ctx, tc.defaultProducers, factories, handle)
			assert.ErrorIs(t, err, ErrNoDefaultProducer)
			assert.EqualError(t, err, tc.wantErrMsg)
		})
	}
}

// TestCreateMissingDataProducers_UnconsumedConfiguredProducer verifies that a configured
// producer whose data key is read by no other plugin is reported when a consumer of the
// same data type falls back to an auto-created default producer.
func TestCreateMissingDataProducers_UnconsumedConfiguredProducer(t *testing.T) {
	const (
		typeA          = "producer-a"
		typeB          = "producer-b"
		unconsumedLine = "Warning: configured producer's data key has no consumer"
	)
	keyA := fwkplugin.NewDataKey("keyA", typeA)
	keyA2 := fwkplugin.NewDataKey("keyA2", typeA)
	keyB := fwkplugin.NewDataKey("keyB", typeB)

	defaultAFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{name: name, pluginType: typeA, produces: map[fwkplugin.DataKey]any{keyA: nil, keyA2: nil}}, nil
	})
	// A default producer that also reads the configured producer's key.
	readingDefaultAFactory := fwkplugin.FactoryFunc(func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{
			name:       name,
			pluginType: typeA,
			produces:   map[fwkplugin.DataKey]any{keyA: nil, keyA2: nil},
			optional:   map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("custom"): nil},
		}, nil
	})
	consumerOf := func(name string, keys ...fwkplugin.DataKey) *mockMixedConsumerPlugin {
		required := map[fwkplugin.DataKey]any{}
		for _, k := range keys {
			required[k] = nil
		}
		return &mockMixedConsumerPlugin{name: name, consumes: required}
	}

	type warning struct {
		producer string
		dataKey  string
	}
	testCases := []struct {
		name            string
		existingPlugins []fwkplugin.Plugin
		defaultFactory  fwkplugin.FactoryFunc
		wantWarnings    []warning
		wantErr         error
	}{
		{
			name: "same-type producer under a custom name is reported",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{name: "custom", pluginType: typeA, produces: map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("custom"): nil}},
				consumerOf("consumer", keyA),
			},
			wantWarnings: []warning{{producer: "custom/" + typeA, dataKey: "keyA/custom"}},
		},
		{
			name: "a key the producer consumes itself does not count",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{
					name:       "custom",
					pluginType: typeA,
					produces:   map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("custom"): nil},
					optional:   map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("custom"): nil},
				},
				consumerOf("consumer", keyA),
			},
			wantWarnings: []warning{{producer: "custom/" + typeA, dataKey: "keyA/custom"}},
		},
		{
			name: "each unread key served by the same default producer is reported",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{
					name:       "custom",
					pluginType: typeA,
					produces: map[fwkplugin.DataKey]any{
						keyA.WithNonEmptyProducerName("custom"):  nil,
						keyA2.WithNonEmptyProducerName("custom"): nil,
					},
				},
				consumerOf("consumer", keyA, keyA2),
			},
			wantWarnings: []warning{
				{producer: "custom/" + typeA, dataKey: "keyA/custom"},
				{producer: "custom/" + typeA, dataKey: "keyA2/custom"},
			},
		},
		{
			name: "producer of another type emitting the same data type is reported",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{name: "custom-b", pluginType: typeB, produces: map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("custom-b"): nil}},
				consumerOf("consumer", keyA),
			},
			wantWarnings: []warning{{producer: "custom-b/" + typeB, dataKey: "keyA/custom-b"}},
		},
		{
			name: "only the unread key of a multi-key producer is reported",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{
					name:       "custom",
					pluginType: typeA,
					produces: map[fwkplugin.DataKey]any{
						keyA.WithNonEmptyProducerName("custom"): nil,
						keyB.WithNonEmptyProducerName("custom"): nil,
					},
				},
				consumerOf("consumer", keyA),
				consumerOf("custom-consumer", keyB.WithNonEmptyProducerName("custom")),
			},
			wantWarnings: []warning{{producer: "custom/" + typeA, dataKey: "keyA/custom"}},
		},
		{
			name: "configured producer read by another consumer is not reported",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{name: "custom", pluginType: typeA, produces: map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("custom"): nil}},
				consumerOf("consumer", keyA),
				consumerOf("custom-consumer", keyA.WithNonEmptyProducerName("custom")),
			},
		},
		{
			name: "configured producer read by the auto-created producer is not reported",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{name: "custom", pluginType: typeA, produces: map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("custom"): nil}},
				consumerOf("consumer", keyA),
			},
			defaultFactory: readingDefaultAFactory,
		},
		{
			name: "unread producer is not reported when nothing is auto-created",
			existingPlugins: []fwkplugin.Plugin{
				&mockDataProducerP{name: "custom", pluginType: typeA, produces: map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("custom"): nil}},
			},
		},
		{
			name: "producer of an unrelated data type is not reported",
			existingPlugins: []fwkplugin.Plugin{
				NewPollStatusProducer(&Config{}),
				&mockDataProducerP{name: "custom", pluginType: typeA, produces: map[fwkplugin.DataKey]any{keyB.WithNonEmptyProducerName("custom"): nil}},
				consumerOf("consumer", keyA),
			},
		},
		{
			name: "nothing is reported when a required key stays unresolved",
			existingPlugins: []fwkplugin.Plugin{
				// Takes the default producer's name without producing its key.
				&mockDataProducerP{name: typeA, pluginType: typeA, produces: map[fwkplugin.DataKey]any{keyB: nil}},
				&mockDataProducerP{name: "custom", pluginType: typeA, produces: map[fwkplugin.DataKey]any{keyA.WithNonEmptyProducerName("custom"): nil}},
				consumerOf("consumer", keyA),
			},
			wantErr: ErrUnresolvedDataKeys,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var logs []string
			logger := funcr.New(func(_, args string) { logs = append(logs, args) }, funcr.Options{})
			ctx := log.IntoContext(context.Background(), logger)
			handle := fwkplugin.NewEppHandle(ctx, func() []k8stypes.NamespacedName { return nil })
			for _, p := range tc.existingPlugins {
				handle.AddPlugin(p.TypedName().Name, p)
			}
			factory := tc.defaultFactory
			if factory == nil {
				factory = defaultAFactory
			}

			err := CreateMissingDataProducers(ctx,
				map[string]string{keyA.String(): typeA, keyA2.String(): typeA},
				map[string]fwkplugin.FactoryFunc{typeA: factory},
				handle)
			if tc.wantErr != nil {
				assert.ErrorIs(t, err, tc.wantErr)
			} else {
				assert.NoError(t, err)
			}

			var got []string
			for _, line := range logs {
				if strings.Contains(line, unconsumedLine) {
					_, fields, _ := strings.Cut(line, `"producer"=`)
					got = append(got, `"producer"=`+fields)
				}
			}
			var want []string
			for _, w := range tc.wantWarnings {
				want = append(want, fmt.Sprintf(`"producer"=%q "dataKey"=%q "defaultProducer"=%q "consumer"=%q`,
					w.producer, w.dataKey, typeA, "consumer"))
			}
			assert.ElementsMatch(t, want, got)
		})
	}
}

func assertTopologicalOrder(t *testing.T, dag map[string][]string, ordered []string) {
	t.Helper()
	positions := make(map[string]int)
	for i, p := range ordered {
		positions[p] = i
	}

	for node, dependencies := range dag {
		for _, dep := range dependencies {
			assert.Less(t, positions[dep], positions[node], "Dependency %s should come before %s", dep, node)
		}
	}
}

func TestCreateMissingDataProducers_AlphaStabilityBlocked(t *testing.T) {
	alphaProducerType := "alpha-producer-type"
	fwkplugin.Register(alphaProducerType, fwkplugin.StabilityAlpha, func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return &mockDataProducerP{name: name, pluginType: alphaProducerType, produces: map[fwkplugin.DataKey]any{fwkplugin.NewDataKey("alphaKey", alphaProducerType): nil}}, nil
	})

	keyAlpha := fwkplugin.NewDataKey("alphaKey", alphaProducerType)
	handle := fwkplugin.NewEppHandle(context.Background(), func() []k8stypes.NamespacedName { return nil })
	handle.AddPlugin("consumer", &MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{keyAlpha: nil}})

	err := CreateMissingDataProducers(context.Background(),
		map[string]string{keyAlpha.String(): alphaProducerType},
		fwkplugin.Registry,
		handle)
	assert.NoError(t, err)

	// 1. Without allowExperimentalPlugins -> should fail validation
	err = fwkplugin.ValidatePluginStability(handle, false)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "has Alpha stability level, but command line flag --allow-experimental-plugins is not set")

	// 2. With allowExperimentalPlugins -> should succeed
	err = fwkplugin.ValidatePluginStability(handle, true)
	assert.NoError(t, err)
}

func TestCreateMissingDataProducers_PassesNonNilDecoder(t *testing.T) {
	const producerType = "default-decoder-check-producer"
	key := fwkplugin.NewDataKey("decoderCheckKey", producerType)
	called := false
	factories := map[string]fwkplugin.FactoryFunc{
		producerType: func(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
			called = true
			if parameters == nil {
				t.Error("default producer factory received nil decoder")
			} else {
				var cfg struct {
					Enabled bool `json:"enabled"`
				}
				if err := parameters.Decode(&cfg); err != nil {
					return nil, err
				}
			}
			return &mockDataProducerP{
				name:       name,
				pluginType: producerType,
				produces:   map[fwkplugin.DataKey]any{key: nil},
			}, nil
		},
	}

	handle := fwkplugin.NewEppHandle(t.Context(), func() []k8stypes.NamespacedName { return nil })
	handle.AddPlugin("consumer", &MockSchedulingPlugin{consumes: map[fwkplugin.DataKey]any{key: nil}})

	err := CreateMissingDataProducers(t.Context(), map[string]string{key.String(): producerType}, factories, handle)
	assert.NoError(t, err)
	assert.True(t, called)
}

// TestValidateAndOrder_RegistryChecks exercises the registry layer added in
// the typed-attribute-slots change: ValidateAndOrderDataDependencies now
// builds a *Registry from producer declarations and rejects consumers that
// reference unknown DataKeys or declare a value type that does not match
// the producer's declaration. These are the "existence" and "type"
// halves of the value-safety check, complementing PR 2190's key-safety
// check (which constrains WHO may claim a key).
func TestValidateAndOrder_RegistryChecks(t *testing.T) {
	dkProduced := fwkplugin.NewDataKey("produced", "mock")
	dkStranger := fwkplugin.NewDataKey("stranger", "mock")
	dkMismatch := fwkplugin.NewDataKey("mismatch", "mock")

	producer := &mockDataProducerP{
		name: "producer",
		produces: map[fwkplugin.DataKey]any{
			dkProduced: &mockProducedDataType{},
			dkMismatch: &mockProducedDataType{},
		},
	}

	tests := []struct {
		name     string
		consumer fwkplugin.Plugin
		wantErr  string
	}{
		{
			name: "consumer references produced key with matching type",
			consumer: &mockDataProducerP{
				name:     "good-consumer",
				consumes: map[fwkplugin.DataKey]any{dkProduced: &mockProducedDataType{}},
			},
		},
		{
			name: "consumer references a key no producer owns",
			consumer: &mockDataProducerP{
				name:     "missing-consumer",
				consumes: map[fwkplugin.DataKey]any{dkStranger: &mockProducedDataType{}},
			},
			wantErr: "not produced by any registered plugin",
		},
		{
			name: "consumer declares the wrong value type for a produced key",
			consumer: &mockDataProducerP{
				name:     "wrong-type-consumer",
				consumes: map[fwkplugin.DataKey]any{dkMismatch: string("")},
			},
			wantErr: "type",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			plugins := []fwkplugin.Plugin{producer, tc.consumer}
			_, err := ValidateAndOrderDataDependencies(plugins)
			if tc.wantErr == "" {
				assert.NoError(t, err)
				return
			}
			assert.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}
}

func TestValidateAndOrder_Level2AttributeChecks(t *testing.T) {
	dk := fwkplugin.NewDataKey("TokenizedPrompt", "token-producer")

	producerVLLM := &mockDataProducerP{
		name: "token-producer",
		produces: map[fwkplugin.DataKey]any{
			dk: fwkplugin.ProducedData{
				Type:       &mockProducedDataType{},
				Attributes: map[string]string{"backend": "vllm"},
			},
		},
	}
	producerEstimate := &mockDataProducerP{
		name: "token-producer",
		produces: map[fwkplugin.DataKey]any{
			dk: fwkplugin.ProducedData{
				Type:       &mockProducedDataType{},
				Attributes: map[string]string{"backend": "estimate"},
			},
		},
	}

	preciseConsumer := &mockDataProducerP{
		name: "precise-prefix-cache-producer",
		consumes: map[fwkplugin.DataKey]any{
			dk: fwkplugin.ConsumedData{
				Type:    &mockProducedDataType{},
				Matches: fwkplugin.MatchKeyValues(map[string]string{"backend": "vllm"}),
			},
		},
	}
	approxConsumer := &mockDataProducerP{
		name: "approx-prefix-cache-producer",
		consumes: map[fwkplugin.DataKey]any{
			dk: &mockProducedDataType{},
		},
	}

	t.Run("precise consumer with vllm producer succeeds and orders producer before consumer", func(t *testing.T) {
		ordered, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{preciseConsumer, producerVLLM})
		assert.NoError(t, err)
		assert.Equal(t, []string{"token-producer/mock", "precise-prefix-cache-producer/mock"}, ordered)
	})

	t.Run("precise consumer with estimate producer fails Level-2 attribute check", func(t *testing.T) {
		_, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{preciseConsumer, producerEstimate})
		assert.Error(t, err)
		assert.Contains(t, err.Error(), `producer attribute "backend"="estimate" does not match required "vllm"`)
	})

	t.Run("approx consumer (no Level-2 matcher) accepts estimate producer", func(t *testing.T) {
		ordered, err := ValidateAndOrderDataDependencies([]fwkplugin.Plugin{approxConsumer, producerEstimate})
		assert.NoError(t, err)
		assert.Equal(t, []string{"token-producer/mock", "approx-prefix-cache-producer/mock"}, ordered)
	})
}
