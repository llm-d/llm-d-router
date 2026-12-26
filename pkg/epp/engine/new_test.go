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

package engine

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/common"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fcregistry "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
)

func fileDiscoveryConfigYAML(endpointsPath string) string {
	return fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - name: file-disc
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: file-disc
`, endpointsPath)
}

func testConfig(mutate func(*Config)) Config {
	cfg := DefaultConfig()
	if mutate != nil {
		mutate(&cfg)
	}
	return cfg
}

func TestNew_FileDiscoveryAndObjectives(t *testing.T) {
	ctx := t.Context()
	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))
	objectivesPath := writeObjectivesFile(t, "objectives:\n  - name: interactive\n    priority: 10\n  - name: batch\n    priority: -1\n")

	eng, err := New(ctx, testConfig(func(c *Config) {
		c.ConfigText = fileDiscoveryConfigYAML(endpointsPath)
		c.ObjectivesFile = objectivesPath
		c.PoolNamespace = "models"
	}), nil, WithLogger(logr.Discard()))
	require.NoError(t, err)
	require.Equal(t, RunModeNonK8s, eng.RunMode())
	assert.Equal(t, types.NamespacedName{Namespace: "models", Name: "epp"}, eng.GKNN().NamespacedName)
	require.NotNil(t, eng.Datastore())
	require.NotNil(t, eng.dlRuntime)
	require.NotNil(t, eng.PluginHandle())
	require.Same(t, ctx, eng.PluginHandle().Context())
	require.NotNil(t, eng.sessionDeps.ParserRegistry)
	require.NotNil(t, eng.EndpointDiscovery())
	assert.Nil(t, eng.ReloadableScheduler())

	// Objectives are loaded and their priority bands are provisioned synchronously.
	require.Equal(t, int32(10), *eng.Datastore().ObjectiveGet("interactive").Spec.Priority)
	require.Equal(t, int32(-1), *eng.Datastore().ObjectiveGet("batch").Spec.Priority)
	registry, ok := eng.priorityBandControlPlane.(*fcregistry.FlowRegistry)
	require.True(t, ok)
	require.Subset(t, registry.AllOrderedPriorityLevels(), []int{10, -1})

	// Non-K8s readiness excludes the datalayer runtime and gates on discovery.
	for _, checker := range eng.readinessCheckers {
		assert.False(t, checker == eng.dlRuntime)
	}
	require.ErrorContains(t, eng.Ready(), "file-disc")
	assert.NotNil(t, eng.NewSession(ctx))

	engDisabled, err := New(ctx, testConfig(func(c *Config) {
		c.ConfigText = fileDiscoveryConfigYAML(endpointsPath)
		c.FeatureGates = []string{"flowControl=false"}
		c.ObjectivesFile = objectivesPath
		c.PoolNamespace = "models"
	}), WithLogger(logr.Discard()))
	require.NoError(t, err)
	require.Equal(t, int32(10), *engDisabled.Datastore().ObjectiveGet("interactive").Spec.Priority)
	require.Equal(t, int32(-1), *engDisabled.Datastore().ObjectiveGet("batch").Spec.Priority)
	assert.Nil(t, engDisabled.priorityBandControlPlane)
	engDisabled.startCrossReplica()
}

func TestNew_WithSpanKind(t *testing.T) {
	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))
	for _, tc := range []struct {
		name string
		opts []Option
		want trace.SpanKind
	}{
		{name: "default_is_server", want: trace.SpanKindServer},
		{name: "internal", opts: []Option{WithSpanKind(trace.SpanKindInternal)}, want: trace.SpanKindInternal},
	} {
		t.Run(tc.name, func(t *testing.T) {
			recorder := tracetest.NewSpanRecorder()
			previousProvider := otel.GetTracerProvider()
			provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
			otel.SetTracerProvider(provider)
			t.Cleanup(func() { otel.SetTracerProvider(previousProvider); _ = provider.Shutdown(context.Background()) })

			ctx := t.Context()
			eng, err := New(ctx, testConfig(func(c *Config) {
				c.ConfigText = fileDiscoveryConfigYAML(endpointsPath)
				c.FeatureGates = []string{"flowControl=false"}
			}), append(tc.opts, WithLogger(logr.Discard()))...)
			require.NoError(t, err)

			sess := eng.NewSession(ctx)
			_, err = sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:  http.MethodPost,
				Path:    reqcommon.PathCompletions,
				Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions, "content-type": "application/json"},
				HasBody: true,
			})
			require.NoError(t, err)
			// With no endpoints the request is rejected after both spans start.
			_, _ = sess.OnRequestBody(ctx, []byte(`{"model":"m","prompt":"p"}`), nil)
			sess.Close(ctx)

			kinds := map[string]trace.SpanKind{}
			for _, span := range recorder.Ended() {
				kinds[span.Name()] = span.SpanKind()
			}
			assert.Equal(t, tc.want, kinds["request"])
			assert.Equal(t, tc.want, kinds["request_orchestration"])
		})
	}
}

func TestNew_WithEndpointDiscovery(t *testing.T) {
	t.Run("plain_discovery", func(t *testing.T) {
		ctx := t.Context()
		ready := make(chan struct{})
		disc := &stubDiscovery{name: fwkplugin.TypedName{Type: "stub", Name: "stub-disc"}, ready: ready}
		objectivesPath := writeObjectivesFile(t, "objectives:\n  - name: hi\n    priority: 5\n")

		eng, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.FeatureGates = []string{"flowControl"}
			c.ObjectivesFile = objectivesPath
			c.PoolNamespace = "ns"
			c.PoolName = "my-pool"
		}), WithEndpointDiscovery(disc), WithLogger(logr.Discard()))
		require.NoError(t, err)
		assert.Equal(t, RunModeNonK8s, eng.RunMode())
		assert.Same(t, disc, eng.EndpointDiscovery())
		assert.Same(t, disc, eng.PluginHandle().Plugin("stub-disc"))
		assert.Equal(t, types.NamespacedName{Namespace: "ns", Name: "my-pool"}, eng.GKNN().NamespacedName)

		registry, ok := eng.priorityBandControlPlane.(*fcregistry.FlowRegistry)
		require.True(t, ok)
		require.Subset(t, registry.AllOrderedPriorityLevels(), []int{5})

		require.ErrorContains(t, eng.Ready(), "stub-disc")
		close(ready)
		require.NoError(t, eng.Ready())
	})

	t.Run("kubernetes_discovery_uses_pool_gknn", func(t *testing.T) {
		ctx := t.Context()
		gknn := common.GKNN{
			NamespacedName: types.NamespacedName{Namespace: "test-ns", Name: "pool-a"},
			GroupKind:      schema.GroupKind{Group: "inference.networking.k8s.io", Kind: "InferencePool"},
		}
		k8sDisc := NewKubernetesDiscoveryForGKNN(DiscoverySourceEndpointSelector, gknn)
		eng, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.PoolName = "pool-a"
			c.EndpointSelector = labels.Everything()
			c.EndpointTargetPorts = []int{8000}
		}), WithEndpointDiscovery(k8sDisc), WithLogger(logr.Discard()))
		require.NoError(t, err)
		assert.Equal(t, RunModeK8s, eng.RunMode())
		assert.Equal(t, gknn, eng.GKNN())
		assert.True(t, eng.Datastore().PoolHasSynced())

		var hasRuntimeChecker bool
		for _, checker := range eng.readinessCheckers {
			if checker == eng.dlRuntime {
				hasRuntimeChecker = true
				break
			}
		}
		assert.True(t, hasRuntimeChecker)
	})

	t.Run("inference_pool_rejects_objectives_file", func(t *testing.T) {
		cfg := testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.PoolName = "pool"
			c.ObjectivesFile = writeObjectivesFile(t, "objectives: []\n")
		})
		disc, err := NewKubernetesDiscovery(&cfg)
		require.NoError(t, err)
		_, err = New(t.Context(), cfg, WithEndpointDiscovery(disc))
		require.ErrorIs(t, err, errUnsupportedObjectivesFile)
	})
}

func TestNew_KubernetesDiscoveryFromConfig(t *testing.T) {
	t.Run("pool_name", func(t *testing.T) {
		ctx := t.Context()
		eng, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.PoolName = "vllm"
			c.PoolNamespace = "prod"
		}), WithLogger(logr.Discard()))
		require.NoError(t, err)
		assert.Equal(t, RunModeK8s, eng.RunMode())
		assert.Equal(t, types.NamespacedName{Namespace: "prod", Name: "vllm"}, eng.GKNN().NamespacedName)
		assert.False(t, eng.Datastore().PoolHasSynced())
	})

	t.Run("endpoint_selector", func(t *testing.T) {
		ctx := t.Context()
		eng, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.FeatureGates = []string{"flowControl"}
			c.ObjectivesFile = writeObjectivesFile(t, "objectives:\n  - name: interactive\n    priority: 80\n")
			c.PoolNamespace = "prod"
			c.PodName = "epp-7d9f8b6c5-x2k4p"
			c.EndpointSelector = labels.SelectorFromSet(labels.Set{"app": "vllm"})
			c.EndpointTargetPorts = []int{8000}
		}), WithLogger(logr.Discard()))
		require.NoError(t, err)
		assert.Equal(t, RunModeK8s, eng.RunMode())
		assert.Equal(t, types.NamespacedName{Namespace: "prod", Name: "epp"}, eng.GKNN().NamespacedName)
		assert.True(t, eng.Datastore().PoolHasSynced())
		objective := eng.Datastore().ObjectiveGet("interactive")
		require.NotNil(t, objective)
		require.Equal(t, int32(80), *objective.Spec.Priority)
		registry, ok := eng.priorityBandControlPlane.(*fcregistry.FlowRegistry)
		require.True(t, ok)
		require.Contains(t, registry.AllOrderedPriorityLevels(), 80)
	})

	t.Run("k8s_plugin_without_notification_source_rejected", func(t *testing.T) {
		const pluginType = "test-engine-k8s-disc-no-source"
		fwkplugin.RegisterKubernetesDiscovery(pluginType, fwkplugin.StabilityAlpha,
			func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
				return &stubDiscovery{name: fwkplugin.TypedName{Type: pluginType, Name: "disc"}, ready: make(chan struct{})}, nil
			})
		t.Cleanup(func() {
			delete(fwkplugin.Registry, pluginType)
			delete(fwkplugin.RegistryMetadata, pluginType)
		})

		cfgText := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: disc
    type: %s
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
  - name: metrics-source
    type: metrics-data-source
  - name: metrics-extractor
    type: core-metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  injectDefaults: false
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
  discovery:
    endpoints:
      pluginRef: disc
`, pluginType)
		_, err := New(t.Context(), testConfig(func(c *Config) {
			c.ConfigText = cfgText
			c.PoolName = "epp"
			c.AllowExperimentalPlugins = true
		}), WithLogger(logr.Discard()))
		require.ErrorContains(t, err, "registers no notification source")
	})
}

func TestNew_WithRawConfigAndDecisionRecorder(t *testing.T) {
	ctx := t.Context()
	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))
	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(cfgPath, []byte(fileDiscoveryConfigYAML(endpointsPath)), 0o600))

	cfg := testConfig(func(c *Config) {
		c.ConfigFile = cfgPath
		c.WatchConfigFile = true
		c.PoolNamespace = "models"
	})
	loaded, err := LoadRawConfig(ctx, &cfg)
	require.NoError(t, err)
	require.NoError(t, os.Remove(cfgPath))

	recorder := decisionhistory.NewRecorder(4, 2)
	eng, err := New(ctx, cfg,
		WithRawConfig(loaded),
		WithDecisionRecorder(recorder),
		WithLogger(logr.Discard()),
	)
	require.NoError(t, err)
	require.NotNil(t, eng.ReloadableScheduler())

	ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "models", Name: "pod-1"}}, nil, nil)
	_, err = eng.ReloadableScheduler().Schedule(ctx, &fwksched.InferenceRequest{}, []fwksched.Endpoint{ep})
	require.NoError(t, err)
	require.Len(t, recorder.Snapshot(), 1)

	handler, ok := eng.AdminHandlers()[SchedulingDecisionsDebugPath]
	require.True(t, ok)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, SchedulingDecisionsDebugPath, nil))
	require.Equal(t, http.StatusOK, rec.Code)
}

func TestNew_ValidationErrors(t *testing.T) {
	ctx := t.Context()
	cfgPath := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(cfgPath, []byte(minimalConfigYAML), 0o644))

	t.Run("conflicting_config_sources_with_raw_config", func(t *testing.T) {
		loaded, err := LoadRawConfig(ctx, &Config{ConfigText: minimalConfigYAML})
		require.NoError(t, err)
		_, err = New(ctx, testConfig(func(c *Config) {
			c.ConfigFile = cfgPath
			c.ConfigText = minimalConfigYAML
		}), WithRawConfig(loaded))
		require.ErrorContains(t, err, "config-file")
	})

	t.Run("nil_raw_config", func(t *testing.T) {
		_, err := New(ctx, testConfig(func(c *Config) { c.PoolName = "epp" }), WithRawConfig(&RawConfigResult{}))
		require.ErrorContains(t, err, "raw configuration must not be nil")
	})

	t.Run("pool_name_and_endpoint_selector", func(t *testing.T) {
		_, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.PoolName = "epp"
			c.EndpointSelector = labels.Everything()
			c.EndpointTargetPorts = []int{8000}
		}))
		require.ErrorContains(t, err, "cannot both be set")
	})

	t.Run("duplicate_injected_discovery_name", func(t *testing.T) {
		dup := &stubDiscovery{name: fwkplugin.TypedName{Type: "stub", Name: "random-picker"}}
		_, err := New(ctx, testConfig(func(c *Config) { c.ConfigText = minimalConfigYAML }), WithEndpointDiscovery(dup))
		require.ErrorContains(t, err, `duplicate plugin name "random-picker"`)
	})

	t.Run("missing_objectives_file", func(t *testing.T) {
		disc := &stubDiscovery{name: fwkplugin.TypedName{Type: "stub", Name: "stub-disc"}}
		_, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.ObjectivesFile = filepath.Join(t.TempDir(), "missing.yaml")
		}), WithEndpointDiscovery(disc))
		require.ErrorIs(t, err, os.ErrNotExist)
	})

	t.Run("flow_control_p2p_syncer_with_file_discovery", func(t *testing.T) {
		endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
		require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))
		cfgText := strings.Replace(fileDiscoveryConfigYAML(endpointsPath), "  - name: random-picker\n",
			"  - name: p2p\n    type: p2p-syncer\n    parameters:\n      port: \"9010\"\n  - name: random-picker\n", 1) +
			"flowControl:\n  crossReplica:\n    syncerPluginRef: p2p\n"
		_, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = cfgText
			c.AllowExperimentalPlugins = true
		}), WithLogger(logr.Discard()))
		require.ErrorContains(t, err, `cross-replica syncer "p2p" consumes the peer set, but dataLayer.discovery.peers is not configured`)
	})

	t.Run("alpha_plugin_blocked_by_default", func(t *testing.T) {
		const alphaType = "test-engine-alpha-blocked"
		fwkplugin.Register(alphaType, fwkplugin.StabilityAlpha,
			func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
				return &stubDiscovery{name: fwkplugin.TypedName{Type: alphaType, Name: name}}, nil
			})
		t.Cleanup(func() {
			delete(fwkplugin.Registry, alphaType)
			delete(fwkplugin.RegistryMetadata, alphaType)
		})
		cfgText := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: alpha
    type: %s
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
`, alphaType)
		_, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = cfgText
			c.PoolName = "epp"
		}))
		require.ErrorContains(t, err, "plugin stability validation failed")
	})

	t.Run("unselected_k8s_discovery_plugin_rejected_even_when_injected", func(t *testing.T) {
		const k8sType = "test-engine-unselected-k8s"
		fwkplugin.RegisterKubernetesDiscovery(k8sType, fwkplugin.StabilityBeta,
			func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
				return &stubDiscovery{name: fwkplugin.TypedName{Type: k8sType, Name: "unused"}}, nil
			})
		t.Cleanup(func() {
			delete(fwkplugin.Registry, k8sType)
			delete(fwkplugin.RegistryMetadata, k8sType)
		})
		cfgText := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: unused
    type: %s
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
`, k8sType)
		disc := &stubDiscovery{name: fwkplugin.TypedName{Type: "stub", Name: "stub-disc"}}
		_, err := New(ctx, testConfig(func(c *Config) { c.ConfigText = cfgText }), WithEndpointDiscovery(disc))
		require.ErrorContains(t, err, `plugin "unused"`)
	})

	t.Run("injected_k8s_discovery_without_interface_rejected", func(t *testing.T) {
		const k8sType = "test-engine-injected-k8s-no-iface"
		fwkplugin.RegisterKubernetesDiscovery(k8sType, fwkplugin.StabilityBeta,
			func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
				return &stubDiscovery{name: fwkplugin.TypedName{Type: k8sType, Name: "k8s-disc"}}, nil
			})
		t.Cleanup(func() {
			delete(fwkplugin.Registry, k8sType)
			delete(fwkplugin.RegistryMetadata, k8sType)
		})
		disc := &stubDiscovery{name: fwkplugin.TypedName{Type: k8sType, Name: "k8s-disc"}}
		_, err := New(ctx, testConfig(func(c *Config) { c.ConfigText = minimalConfigYAML }), WithEndpointDiscovery(disc))
		require.ErrorContains(t, err, "requires KubernetesDiscovery")
	})

	t.Run("injected_discovery_with_selected_k8s_plugin_rejected", func(t *testing.T) {
		const k8sType = "test-engine-selected-k8s-with-injected"
		fwkplugin.RegisterKubernetesDiscovery(k8sType, fwkplugin.StabilityBeta,
			func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
				return &stubDiscovery{name: fwkplugin.TypedName{Type: k8sType, Name: "selected"}}, nil
			})
		t.Cleanup(func() {
			delete(fwkplugin.Registry, k8sType)
			delete(fwkplugin.RegistryMetadata, k8sType)
		})
		cfgText := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: selected
    type: %s
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: selected
`, k8sType)
		gknn := common.GKNN{
			NamespacedName: types.NamespacedName{Namespace: "test-ns", Name: "pool-a"},
			GroupKind:      schema.GroupKind{Group: "inference.networking.k8s.io", Kind: "InferencePool"},
		}
		k8sDisc := NewKubernetesDiscoveryForGKNN(DiscoverySourcePoolName, gknn)
		_, err := New(ctx, testConfig(func(c *Config) { c.ConfigText = cfgText }), WithEndpointDiscovery(k8sDisc))
		require.ErrorContains(t, err, "cannot use WithEndpointDiscovery")
	})

	t.Run("invalid_endpoint_target_port", func(t *testing.T) {
		_, err := New(ctx, testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.PoolNamespace = "test-ns"
			c.PodName = "test-pool-0"
			c.EndpointSelector = labels.Everything()
			c.EndpointTargetPorts = []int{0}
		}))
		require.ErrorContains(t, err, "invalid port number 0")
	})
}

func TestNewEndpointPoolFromOptions(t *testing.T) {
	sel := labels.SelectorFromSet(labels.Set{"app": "vllm"})
	pool, err := NewEndpointPoolFromOptions("ns", "pool", sel, []int{8000})
	require.NoError(t, err)
	assert.Equal(t, "ns", pool.Namespace)
	assert.Equal(t, "pool", pool.Name)
	assert.Equal(t, sel, pool.Selector)
	assert.Equal(t, []int{8000}, pool.TargetPorts)

	_, err = NewEndpointPoolFromOptions("ns", "pool", sel, []int{1, 65535})
	require.NoError(t, err)
	_, err = NewEndpointPoolFromOptions("ns", "pool", sel, []int{1, 2, 3, 4, 5, 6, 7, 8})
	require.NoError(t, err)

	_, err = NewEndpointPoolFromOptions("", "pool", sel, []int{8000})
	require.ErrorContains(t, err, "namespace")
	_, err = NewEndpointPoolFromOptions("ns", "", sel, []int{8000})
	require.ErrorContains(t, err, "name")
	_, err = NewEndpointPoolFromOptions("ns", "pool", nil, []int{8000})
	require.ErrorContains(t, err, "endpoint selector")
	_, err = NewEndpointPoolFromOptions("ns", "pool", sel, nil)
	require.ErrorContains(t, err, "length from 1 to 8")
	_, err = NewEndpointPoolFromOptions("ns", "pool", sel, []int{1, 2, 3, 4, 5, 6, 7, 8, 9})
	require.ErrorContains(t, err, "length from 1 to 8")
	_, err = NewEndpointPoolFromOptions("ns", "pool", sel, []int{-1})
	require.ErrorContains(t, err, "invalid port number -1")
	_, err = NewEndpointPoolFromOptions("ns", "pool", sel, []int{0})
	require.ErrorContains(t, err, "invalid port number 0")
	_, err = NewEndpointPoolFromOptions("ns", "pool", sel, []int{65536})
	require.ErrorContains(t, err, "invalid port number 65536")
}
