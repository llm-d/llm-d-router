/*
Copyright 2025 The llm-d Authors.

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

package plugin

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"k8s.io/apimachinery/pkg/types"
)

// snapshotRegistries captures the current state of the package-level registries
// so a test can restore them and avoid polluting other tests.
func snapshotRegistries(t *testing.T) {
	t.Helper()
	origRegistry := make(map[string]FactoryFunc, len(Registry))
	for k, v := range Registry {
		origRegistry[k] = v
	}
	origMetadata := make(map[string]PluginMetadata, len(RegistryMetadata))
	for k, v := range RegistryMetadata {
		origMetadata[k] = v
	}
	origDefaults := make(map[string]string, len(DefaultProducerRegistry))
	for k, v := range DefaultProducerRegistry {
		origDefaults[k] = v
	}
	origDependencies := make(map[string]ConfigParserFunc, len(PluginsWithPluginDependencies))
	for k, v := range PluginsWithPluginDependencies {
		origDependencies[k] = v
	}
	t.Cleanup(func() {
		Registry = origRegistry
		RegistryMetadata = origMetadata
		DefaultProducerRegistry = origDefaults
		PluginsWithPluginDependencies = origDependencies
	})
}

func dummyFactory(name string, parameters *json.Decoder, handle Handle) (Plugin, error) {
	return &basePlugin{name: TypedName{Type: "dummy", Name: name}}, nil
}

func TestRegister(t *testing.T) {
	snapshotRegistries(t)

	Register("my-plugin-type", StabilityStable, dummyFactory)

	factory, ok := Registry["my-plugin-type"]
	assert.True(t, ok)
	assert.NotNil(t, factory)
	assert.Equal(t, StabilityStable, GetPluginStability("my-plugin-type"))

	p, err := factory("instance-a", nil, nil)
	assert.NoError(t, err)
	assert.Equal(t, "instance-a/dummy", p.TypedName().String())
}

func TestRegisterWithStability(t *testing.T) {
	snapshotRegistries(t)

	Register("alpha-plugin", StabilityAlpha, dummyFactory)
	Register("beta-plugin", StabilityBeta, dummyFactory)

	assert.Equal(t, StabilityAlpha, GetPluginStability("alpha-plugin"))
	assert.Equal(t, StabilityBeta, GetPluginStability("beta-plugin"))
	assert.Equal(t, StabilityStable, GetPluginStability("unregistered-plugin"))
}

func TestRegister_Overwrites(t *testing.T) {
	snapshotRegistries(t)

	Register("dup-type", StabilityStable, dummyFactory)

	var sentinel Plugin = &basePlugin{name: TypedName{Type: "sentinel", Name: "sentinel"}}
	Register("dup-type", StabilityStable, func(name string, parameters *json.Decoder, handle Handle) (Plugin, error) {
		return sentinel, nil
	})

	p, err := Registry["dup-type"]("ignored", nil, nil)
	assert.NoError(t, err)
	assert.Same(t, sentinel, p)
}

func TestRegisterAsDefaultProducer(t *testing.T) {
	snapshotRegistries(t)

	key := NewDataKey("metric.cache", "default-scraper")

	RegisterAsDefaultProducer("cache-scraper", StabilityStable, dummyFactory, key)

	_, ok := Registry["cache-scraper"]
	assert.True(t, ok, "factory should be registered")
	assert.Equal(t, StabilityStable, GetPluginStability("cache-scraper"))

	pluginType, ok := DefaultProducerRegistry[key.String()]
	assert.True(t, ok, "default producer should be recorded")
	assert.Equal(t, "cache-scraper", pluginType)
}

func TestRegisterAsDefaultProducer_OverwritesDefault(t *testing.T) {
	snapshotRegistries(t)

	key := NewDataKey("metric.queue", "scraper-v1")

	RegisterAsDefaultProducer("scraper-v1", StabilityStable, dummyFactory, key)
	RegisterAsDefaultProducer("scraper-v2", StabilityBeta, dummyFactory, key)

	assert.Equal(t, "scraper-v2", DefaultProducerRegistry[key.String()])
	_, ok := Registry["scraper-v1"]
	assert.True(t, ok, "v1 factory should still be registered")
	_, ok = Registry["scraper-v2"]
	assert.True(t, ok)
	assert.Equal(t, StabilityBeta, GetPluginStability("scraper-v2"))
}

func TestRegistry_IsolatedBetweenTests(t *testing.T) {
	snapshotRegistries(t)

	const key = "isolation-marker"
	_, exists := Registry[key]
	assert.False(t, exists, "previous test must not have leaked into Registry")
	Register(key, StabilityStable, dummyFactory)
	_, exists = Registry[key]
	assert.True(t, exists)
}

func TestRegisterDeprecated(t *testing.T) {
	snapshotRegistries(t)

	RegisterDeprecated("old-plugin", StabilityBeta, dummyFactory, "v0.9.0", "v0.11.0", "new-plugin")

	meta, ok := RegistryMetadata["old-plugin"]
	assert.True(t, ok)
	assert.True(t, meta.Deprecated)
	assert.Equal(t, "v0.9.0", meta.DeprecatedIn)
	assert.Equal(t, "v0.11.0", meta.ScheduledRemovalIn)
	assert.Equal(t, "new-plugin", meta.ReplacementType)
	assert.Equal(t, StabilityBeta, meta.Stability)
}

func TestRegisterKubernetesDiscovery(t *testing.T) {
	snapshotRegistries(t)

	RegisterKubernetesDiscovery("k8s-discovery", StabilityAlpha, dummyFactory)
	Register("cluster-free-discovery", StabilityBeta, dummyFactory)

	_, ok := Registry["k8s-discovery"]
	assert.True(t, ok, "factory should be registered")
	assert.Equal(t, StabilityAlpha, GetPluginStability("k8s-discovery"))
	assert.True(t, IsKubernetesDiscovery("k8s-discovery"))
	assert.False(t, IsKubernetesDiscovery("cluster-free-discovery"))
	assert.False(t, IsKubernetesDiscovery("unregistered-plugin"))

	// The other registration helpers keep the mark, whatever order they run in.
	Register("k8s-discovery", StabilityBeta, dummyFactory)
	assert.True(t, IsKubernetesDiscovery("k8s-discovery"), "Register cleared the mark")
	assert.Equal(t, StabilityBeta, GetPluginStability("k8s-discovery"), "Register did not update the stability")
	RegisterWithPluginDependencies("k8s-discovery", StabilityBeta, dummyFactory, nil)
	assert.True(t, IsKubernetesDiscovery("k8s-discovery"), "RegisterWithPluginDependencies cleared the mark")
	RegisterDeprecated("k8s-discovery", StabilityBeta, dummyFactory, "v1.2", "v1.4", "")
	assert.True(t, IsKubernetesDiscovery("k8s-discovery"), "RegisterDeprecated cleared the mark")
	assert.True(t, RegistryMetadata["k8s-discovery"].Deprecated)

	// Marking a deprecated type keeps its deprecation.
	RegisterDeprecated("old-k8s-discovery", StabilityBeta, dummyFactory, "v1.2", "v1.4", "k8s-discovery")
	RegisterKubernetesDiscovery("old-k8s-discovery", StabilityBeta, dummyFactory)
	assert.True(t, IsKubernetesDiscovery("old-k8s-discovery"))
	assert.True(t, RegistryMetadata["old-k8s-discovery"].Deprecated, "RegisterKubernetesDiscovery cleared the deprecation")
}

func TestRegisterRebuildable(t *testing.T) {
	snapshotRegistries(t)

	RegisterRebuildable("stateless-filter", StabilityAlpha, dummyFactory)
	Register("stateful-filter", StabilityBeta, dummyFactory)

	_, ok := Registry["stateless-filter"]
	assert.True(t, ok, "factory should be registered")
	assert.Equal(t, StabilityAlpha, GetPluginStability("stateless-filter"))
	assert.True(t, IsRebuildable("stateless-filter"))
	assert.False(t, IsRebuildable("stateful-filter"))
	assert.False(t, IsRebuildable("unregistered-plugin"))

	RegisterDeprecated("stateless-filter", StabilityAlpha, dummyFactory, "v1.2", "v1.4", "")
	assert.True(t, IsRebuildable("stateless-filter"), "RegisterDeprecated cleared the mark")
}

func TestValidatePluginStability(t *testing.T) {
	snapshotRegistries(t)

	Register("alpha-plugin", StabilityAlpha, dummyFactory)
	Register("stable-plugin", StabilityStable, dummyFactory)

	handle := NewEppHandle(context.Background(), func() []types.NamespacedName { return nil })
	handle.AddPlugin("alpha-1", &basePlugin{name: TypedName{Type: "alpha-plugin", Name: "alpha-1"}})
	handle.AddPlugin("stable-1", &basePlugin{name: TypedName{Type: "stable-plugin", Name: "stable-1"}})

	err := ValidatePluginStability(handle, false)
	assert.Error(t, err)
	assert.Contains(t, err.Error(), "has Alpha stability level, but command line flag --allow-experimental-plugins is not set")

	err = ValidatePluginStability(handle, true)
	assert.NoError(t, err)
}

func TestStrictDecoder_EmptyAndValid(t *testing.T) {
	type sampleParams struct {
		Name  string `json:"name"`
		Count int    `json:"count"`
	}

	tests := []struct {
		name string
		raw  json.RawMessage
		want sampleParams
	}{
		{
			name: "nil_raw_decodes_empty_object",
			raw:  nil,
			want: sampleParams{Name: "default", Count: 7},
		},
		{
			name: "empty_slice_decodes_empty_object",
			raw:  json.RawMessage{},
			want: sampleParams{Name: "default", Count: 7},
		},
		{
			name: "whitespace_only_decodes_empty_object",
			raw:  json.RawMessage(" \t\n "),
			want: sampleParams{Name: "default", Count: 7},
		},
		{
			name: "json_null_preserves_defaults",
			raw:  json.RawMessage("null"),
			want: sampleParams{Name: "default", Count: 7},
		},
		{
			name: "padded_json_null_preserves_defaults",
			raw:  json.RawMessage(" null "),
			want: sampleParams{Name: "default", Count: 7},
		},
		{
			name: "valid_json_populates_fields",
			raw:  json.RawMessage(`{"name":"custom","count":3}`),
			want: sampleParams{Name: "custom", Count: 3},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dec := StrictDecoder(tt.raw)
			if !assert.NotNil(t, dec) {
				return
			}
			got := sampleParams{Name: "default", Count: 7}
			assert.NoError(t, dec.Decode(&got))
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestStrictDecoder_Errors(t *testing.T) {
	type sampleParams struct {
		Name string `json:"name"`
	}

	tests := []struct {
		name string
		raw  json.RawMessage
	}{
		{
			name: "unknown_field_rejected",
			raw:  json.RawMessage(`{"unknown":1}`),
		},
		{
			name: "malformed_json_rejected",
			raw:  json.RawMessage(`{bad`),
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dec := StrictDecoder(tt.raw)
			if !assert.NotNil(t, dec) {
				return
			}
			var got sampleParams
			assert.Error(t, dec.Decode(&got))
		})
	}
}
