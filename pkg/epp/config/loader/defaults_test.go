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

package loader

import (
	"context"
	"encoding/json"
	"slices"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/composite"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	inflightloadconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload/constants"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// mockFilterDetector implements both SaturationDetector and Filter, like the real utilization-detector.
type mockFilterDetector struct{ mockPlugin }

var (
	_ fwksched.Filter = &mockFilterDetector{}
)

func (m *mockFilterDetector) Saturation(_ context.Context, _ []fwkdl.Endpoint) float64 { return 0 }
func (m *mockFilterDetector) Filter(_ context.Context, _ *fwksched.InferenceRequest, eps []fwksched.Endpoint) []fwksched.Endpoint {
	return eps
}

// metricsPlugins returns an allPlugins map with mock stubs for both default metrics plugins.
// Providing them prevents ensureDataLayer from calling registerDefaultPlugin (which needs the
// global factory registry). The function still injects the DataLayer.Sources entries.
func metricsPlugins(handle fwkplugin.Handle) map[string]fwkplugin.Plugin {
	handle.AddPlugin(sourcemetrics.MetricsDataSourceType, &mockPlugin{t: fwkplugin.TypedName{Type: sourcemetrics.MetricsDataSourceType, Name: sourcemetrics.MetricsDataSourceType}})
	handle.AddPlugin(extractormetrics.MetricsExtractorType, &mockPlugin{t: fwkplugin.TypedName{Type: extractormetrics.MetricsExtractorType, Name: extractormetrics.MetricsExtractorType}})
	return handle.GetAllPluginsWithNames()
}

func TestEnsureDataLayer(t *testing.T) {
	// Not parallel: shares helpers with configloader_test.go that depend on global state.

	t.Run("nil DataLayer injects metrics defaults", func(t *testing.T) {
		cfg := &configapiv1.EndpointPickerConfig{}
		handle := testutils.NewTestHandle(context.Background())

		err := ensureDataLayer(cfg, handle, metricsPlugins(handle))

		require.NoError(t, err)
		require.NotNil(t, cfg.DataLayer)
		require.Len(t, cfg.DataLayer.Sources, 1)
		require.Equal(t, sourcemetrics.MetricsDataSourceType, cfg.DataLayer.Sources[0].PluginRef)
		require.Len(t, cfg.DataLayer.Sources[0].Extractors, 1)
		require.Equal(t, extractormetrics.MetricsExtractorType, cfg.DataLayer.Sources[0].Extractors[0].PluginRef)
	})

	t.Run("empty DataLayer {} injects metrics defaults (regression: was no-op)", func(t *testing.T) {
		cfg := &configapiv1.EndpointPickerConfig{
			DataLayer: &configapiv1.DataLayerConfig{},
		}
		handle := testutils.NewTestHandle(context.Background())

		err := ensureDataLayer(cfg, handle, metricsPlugins(handle))

		require.NoError(t, err)
		require.Len(t, cfg.DataLayer.Sources, 1)
		require.Equal(t, sourcemetrics.MetricsDataSourceType, cfg.DataLayer.Sources[0].PluginRef)
	})

	t.Run("non-metrics source gets metrics injected too (additive)", func(t *testing.T) {
		cfg := &configapiv1.EndpointPickerConfig{
			DataLayer: &configapiv1.DataLayerConfig{
				Sources: []configapiv1.DataLayerSource{
					{PluginRef: "k8s-notification-source"},
				},
			},
		}
		handle := testutils.NewTestHandle(context.Background())

		err := ensureDataLayer(cfg, handle, metricsPlugins(handle))

		require.NoError(t, err)
		require.Len(t, cfg.DataLayer.Sources, 2)
		refs := []string{cfg.DataLayer.Sources[0].PluginRef, cfg.DataLayer.Sources[1].PluginRef}
		require.Contains(t, refs, "k8s-notification-source")
		require.Contains(t, refs, sourcemetrics.MetricsDataSourceType)
	})

	t.Run("source of another type does not suppress injection", func(t *testing.T) {
		cfg := &configapiv1.EndpointPickerConfig{
			DataLayer: &configapiv1.DataLayerConfig{
				Sources: []configapiv1.DataLayerSource{
					{PluginRef: "dcgmSource"},
				},
			},
		}
		handle := testutils.NewTestHandle(context.Background())
		allPlugins := metricsPlugins(handle)
		handle.AddPlugin("dcgmSource", &mockPlugin{t: fwkplugin.TypedName{Type: "dcgm-data-source", Name: "dcgmSource"}})

		err := ensureDataLayer(cfg, handle, allPlugins)

		require.NoError(t, err)
		require.Len(t, cfg.DataLayer.Sources, 2)
	})

	t.Run("existing metrics-data-source is not double-injected", func(t *testing.T) {
		cfg := &configapiv1.EndpointPickerConfig{
			DataLayer: &configapiv1.DataLayerConfig{
				Sources: []configapiv1.DataLayerSource{
					{PluginRef: sourcemetrics.MetricsDataSourceType},
				},
			},
		}
		handle := testutils.NewTestHandle(context.Background())

		err := ensureDataLayer(cfg, handle, metricsPlugins(handle))

		require.NoError(t, err)
		require.Len(t, cfg.DataLayer.Sources, 1, "no duplicate metrics source")
	})

	t.Run("metrics source under a custom instance name is not double-injected", func(t *testing.T) {
		cfg := &configapiv1.EndpointPickerConfig{
			DataLayer: &configapiv1.DataLayerConfig{
				Sources: []configapiv1.DataLayerSource{
					{
						PluginRef:  "metricsSource",
						Extractors: []configapiv1.DataLayerExtractor{{PluginRef: "customMetricsExtractor"}},
					},
				},
			},
		}
		handle := testutils.NewTestHandle(context.Background())
		handle.AddPlugin("metricsSource", &mockPlugin{t: fwkplugin.TypedName{Type: sourcemetrics.MetricsDataSourceType, Name: "metricsSource"}})
		handle.AddPlugin("customMetricsExtractor", &mockPlugin{t: fwkplugin.TypedName{Type: extractormetrics.MetricsExtractorType, Name: "customMetricsExtractor"}})

		err := ensureDataLayer(cfg, handle, handle.GetAllPluginsWithNames())

		require.NoError(t, err)
		require.Len(t, cfg.DataLayer.Sources, 1, "no duplicate metrics source")
		require.Equal(t, "metricsSource", cfg.DataLayer.Sources[0].PluginRef)
		require.Len(t, cfg.DataLayer.Sources[0].Extractors, 1, "no duplicate metrics extractor")
		require.Equal(t, "customMetricsExtractor", cfg.DataLayer.Sources[0].Extractors[0].PluginRef)
	})

	t.Run("multi-cluster metrics source gets no pod metrics source", func(t *testing.T) {
		cfg := &configapiv1.EndpointPickerConfig{
			DataLayer: &configapiv1.DataLayerConfig{
				Sources: []configapiv1.DataLayerSource{
					{
						PluginRef:  "metrics-source",
						Extractors: []configapiv1.DataLayerExtractor{{PluginRef: "metrics-extractor"}},
					},
				},
			},
		}
		handle := testutils.NewTestHandle(context.Background())
		handle.AddPlugin("metrics-source", &mockPlugin{t: fwkplugin.TypedName{Type: sourcemetrics.MultiClusterMetricsDataSourceType, Name: "metrics-source"}})
		handle.AddPlugin("metrics-extractor", &mockPlugin{t: fwkplugin.TypedName{Type: extractormetrics.MultiClusterMetricsExtractorType, Name: "metrics-extractor"}})

		err := ensureDataLayer(cfg, handle, handle.GetAllPluginsWithNames())

		require.NoError(t, err)
		require.Len(t, cfg.DataLayer.Sources, 1, "the pod metrics source must not be injected next to the multi-cluster one")
		require.Equal(t, "metrics-source", cfg.DataLayer.Sources[0].PluginRef)
		require.Nil(t, handle.Plugin(sourcemetrics.MetricsDataSourceType))
	})

	t.Run("injectDefaults: false suppresses injection", func(t *testing.T) {
		cfg := &configapiv1.EndpointPickerConfig{
			DataLayer: &configapiv1.DataLayerConfig{
				InjectDefaults: ptr.To(false),
			},
		}
		handle := testutils.NewTestHandle(context.Background())

		err := ensureDataLayer(cfg, handle, metricsPlugins(handle))

		require.NoError(t, err)
		require.Empty(t, cfg.DataLayer.Sources)
	})

}

func TestEnsureSaturationDetector_InjectsFilter(t *testing.T) {
	t.Run("detector implementing Filter is injected into profiles", func(t *testing.T) {
		w := 2.0
		cfg := &configapiv1.EndpointPickerConfig{
			SchedulingProfiles: []configapiv1.SchedulingProfile{
				{Name: "default", Plugins: []configapiv1.SchedulingPlugin{{PluginRef: "scorer", Weight: &w}}},
			},
		}
		handle := testutils.NewTestHandle(context.Background())

		detectorName := "my-detector"
		detector := &mockFilterDetector{mockPlugin{t: fwkplugin.TypedName{Type: detectorName, Name: detectorName}}}
		handle.AddPlugin(detectorName, detector)

		allPlugins := handle.GetAllPluginsWithNames()
		cfg.FlowControl = &configapiv1.FlowControlConfig{
			SaturationDetector: &configapiv1.SaturationDetectorConfig{PluginRef: detectorName},
		}

		err := ensureSaturationDetector(cfg, handle, allPlugins)

		require.NoError(t, err)
		require.Len(t, cfg.SchedulingProfiles[0].Plugins, 2)
		require.Equal(t, detectorName, cfg.SchedulingProfiles[0].Plugins[1].PluginRef)
	})

	t.Run("detector not implementing Filter is not injected", func(t *testing.T) {
		w := 2.0
		cfg := &configapiv1.EndpointPickerConfig{
			SchedulingProfiles: []configapiv1.SchedulingProfile{
				{Name: "default", Plugins: []configapiv1.SchedulingPlugin{{PluginRef: "scorer", Weight: &w}}},
			},
		}
		handle := testutils.NewTestHandle(context.Background())

		detectorName := "plain-detector"
		detector := &mockSaturationDetector{mockPlugin{t: fwkplugin.TypedName{Type: detectorName, Name: detectorName}}}
		handle.AddPlugin(detectorName, detector)

		allPlugins := handle.GetAllPluginsWithNames()
		cfg.FlowControl = &configapiv1.FlowControlConfig{
			SaturationDetector: &configapiv1.SaturationDetectorConfig{PluginRef: detectorName},
		}

		err := ensureSaturationDetector(cfg, handle, allPlugins)

		require.NoError(t, err)
		require.Len(t, cfg.SchedulingProfiles[0].Plugins, 1, "non-filter detector should not be injected")
	})

	t.Run("detector already in profile is not duplicated", func(t *testing.T) {
		detectorName := "my-detector"
		cfg := &configapiv1.EndpointPickerConfig{
			SchedulingProfiles: []configapiv1.SchedulingProfile{
				{Name: "default", Plugins: []configapiv1.SchedulingPlugin{
					{PluginRef: detectorName},
					{PluginRef: "picker"},
				}},
			},
		}
		handle := testutils.NewTestHandle(context.Background())

		detector := &mockFilterDetector{mockPlugin{t: fwkplugin.TypedName{Type: detectorName, Name: detectorName}}}
		handle.AddPlugin(detectorName, detector)

		allPlugins := handle.GetAllPluginsWithNames()
		cfg.FlowControl = &configapiv1.FlowControlConfig{
			SaturationDetector: &configapiv1.SaturationDetectorConfig{PluginRef: detectorName},
		}

		err := ensureSaturationDetector(cfg, handle, allPlugins)

		require.NoError(t, err)
		require.Len(t, cfg.SchedulingProfiles[0].Plugins, 2, "already present, no duplicate")
	})
}

func TestRegisterDefaultPluginPassesNonNilDecoder(t *testing.T) {
	const pluginType = "test-default-strict-decoder"
	fwkplugin.Register(pluginType, fwkplugin.StabilityStable, func(name string, parameters *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		require.NotNil(t, parameters, "default plugin factory must receive a non-nil decoder")
		var cfg struct {
			Flag bool `json:"flag"`
		}
		if err := parameters.Decode(&cfg); err != nil {
			return nil, err
		}
		return &mockPlugin{t: fwkplugin.TypedName{Type: pluginType, Name: name}}, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, pluginType)
		delete(fwkplugin.RegistryMetadata, pluginType)
	})

	cfg := &configapiv1.EndpointPickerConfig{}
	handle := testutils.NewTestHandle(t.Context())
	require.NoError(t, registerDefaultPlugin(cfg, handle, pluginType))
	require.NotNil(t, handle.Plugin(pluginType))
}

// utilizationDetector returns a utilization-detector that reads InFlightLoad from the named
// producer, or from the default producer when producerName is empty.
func utilizationDetector(name, producerName string) fwkplugin.Plugin {
	return utilization.NewDetector(name, utilization.Config{InFlightLoadProducerName: producerName}, logr.Discard())
}

// useRealInFlightLoadPlugins makes the loader default to the production utilization-detector and
// inflight-load-producer, whose data keys ensureInFlightLoadProducer matches.
func useRealInFlightLoadPlugins(t *testing.T) {
	t.Helper()
	registerTestPlugins(t)
	useRealFactories(t, map[string]fwkplugin.FactoryFunc{
		utilization.UtilizationDetectorType:            utilization.UtilizationDetectorFactory,
		inflightloadconstants.InFlightLoadProducerType: inflightload.InFlightLoadProducerFactory,
	})
}

// addInFlightLoadProducers configures an inflight-load-producer under each name.
func addInFlightLoadProducers(t *testing.T, handle fwkplugin.Handle, names []string) {
	t.Helper()
	for _, name := range names {
		p, err := inflightload.InFlightLoadProducerFactory(name, nil, handle)
		require.NoError(t, err)
		handle.AddPlugin(name, p)
	}
}

func TestEnsureSaturationDetector_InFlightLoadProducer(t *testing.T) {
	useRealInFlightLoadPlugins(t)
	const producer = inflightloadconstants.InFlightLoadProducerType
	flowControlOn := configapiv1.FeatureGates{flowcontrol.FeatureGate}

	tests := []struct {
		name         string
		featureGates configapiv1.FeatureGates
		// configured detectors; the default utilization-detector is registered when detectorRef is empty
		detectors []fwkplugin.Plugin
		// names of the configured inflight-load-producers
		producers   []string
		detectorRef string
		// reload passes registerDefaults false, as BuildSchedulerForReload does
		reload bool
		// whether the loader adds the default producer
		wantProducer bool
	}{
		{
			name:         "default_utilization_detector",
			featureGates: flowControlOn,
			wantProducer: true,
		},
		{
			name:         "utilization_detector_with_another_name",
			featureGates: flowControlOn,
			detectors:    []fwkplugin.Plugin{utilizationDetector("waiting-queue", "")},
			detectorRef:  "waiting-queue",
			wantProducer: true,
		},
		{
			name:         "flow_control_enabled_with_an_explicit_value",
			featureGates: configapiv1.FeatureGates{flowcontrol.FeatureGate + "=true"},
			wantProducer: true,
		},
		{
			// The detector reads the default producer, not "load".
			name:         "only_producer_has_a_name_the_detector_does_not_read",
			featureGates: flowControlOn,
			producers:    []string{"load"},
			wantProducer: true,
		},
		{
			name:         "flow_control_off",
			wantProducer: false,
		},
		{
			name:         "later_entry_turns_flow_control_off",
			featureGates: configapiv1.FeatureGates{flowcontrol.FeatureGate, flowcontrol.FeatureGate + "=false"},
			wantProducer: false,
		},
		{
			name:         "default_producer_already_configured",
			featureGates: flowControlOn,
			producers:    []string{producer},
			wantProducer: false,
		},
		{
			name:         "detector_reads_a_configured_named_producer",
			featureGates: flowControlOn,
			detectors:    []fwkplugin.Plugin{utilizationDetector("waiting-queue", "load")},
			producers:    []string{"load"},
			detectorRef:  "waiting-queue",
			wantProducer: false,
		},
		{
			name:         "another_detector",
			featureGates: flowControlOn,
			detectors: []fwkplugin.Plugin{&mockSaturationDetector{mockPlugin{t: fwkplugin.TypedName{
				Name: "concurrency", Type: "concurrency-detector"}}}},
			detectorRef:  "concurrency",
			wantProducer: false,
		},
		{
			name:         "reload_registers_no_producer",
			featureGates: flowControlOn,
			detectors:    []fwkplugin.Plugin{utilizationDetector(utilization.UtilizationDetectorType, "")},
			reload:       true,
			wantProducer: false,
		},
		{
			// Without defaults to register the gates are not read, so a value that does not parse
			// is no error.
			name:         "reload_does_not_read_the_feature_gates",
			featureGates: configapiv1.FeatureGates{flowcontrol.FeatureGate + "=maybe"},
			detectors:    []fwkplugin.Plugin{utilizationDetector(utilization.UtilizationDetectorType, "")},
			reload:       true,
			wantProducer: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handle := testutils.NewTestHandle(t.Context())
			for _, p := range tt.detectors {
				handle.AddPlugin(p.TypedName().Name, p)
			}
			addInFlightLoadProducers(t, handle, tt.producers)
			cfg := &configapiv1.EndpointPickerConfig{FeatureGates: tt.featureGates}
			if tt.detectorRef != "" {
				cfg.FlowControl = &configapiv1.FlowControlConfig{
					SaturationDetector: &configapiv1.SaturationDetectorConfig{PluginRef: tt.detectorRef},
				}
			}

			require.NoError(t, ensureSaturationDetectorWithRegistration(cfg, handle, handle.GetAllPluginsWithNames(), !tt.reload))

			require.Equal(t, tt.wantProducer, slices.ContainsFunc(cfg.Plugins, func(s configapiv1.PluginSpec) bool {
				return s.Name == producer && s.Type == producer
			}))
			require.Equal(t, tt.wantProducer || slices.Contains(tt.producers, producer),
				isProduced(handle, attrconcurrency.InFlightLoadDataKey))
		})
	}
}

func TestEnsureSaturationDetector_InFlightLoadProducerForCompositeDetector(t *testing.T) {
	useRealInFlightLoadPlugins(t)

	tests := []struct {
		name string
		// detectors of a max-saturation-detector named "inner", built first when set
		inner []string
		// detectors of the max-saturation-detector "pool" that flow control gates on
		pool         []string
		wantProducer bool
	}{
		{
			name:         "utilization_detector_child",
			pool:         []string{"concurrency", "queue"},
			wantProducer: true,
		},
		{
			name:         "utilization_detector_child_of_a_nested_composite",
			inner:        []string{"queue"},
			pool:         []string{"concurrency", "inner"},
			wantProducer: true,
		},
		{
			// The second child finds the producer registered for the first.
			name:         "two_utilization_detector_children",
			pool:         []string{"queue", "kv"},
			wantProducer: true,
		},
		{
			// "queue" is configured, but flow control does not gate on it.
			name:         "no_utilization_detector_child",
			pool:         []string{"concurrency"},
			wantProducer: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handle := testutils.NewTestHandle(t.Context())
			handle.AddPlugin("queue", utilizationDetector("queue", ""))
			handle.AddPlugin("kv", utilizationDetector("kv", ""))
			handle.AddPlugin("concurrency", &mockSaturationDetector{mockPlugin{t: fwkplugin.TypedName{
				Name: "concurrency", Type: "concurrency-detector"}}})
			addComposite(t, handle, "inner", tt.inner)
			addComposite(t, handle, "pool", tt.pool)
			cfg := &configapiv1.EndpointPickerConfig{
				FeatureGates: configapiv1.FeatureGates{flowcontrol.FeatureGate},
				FlowControl: &configapiv1.FlowControlConfig{
					SaturationDetector: &configapiv1.SaturationDetectorConfig{PluginRef: "pool"},
				},
			}

			require.NoError(t, ensureSaturationDetector(cfg, handle, handle.GetAllPluginsWithNames()))

			_, registered := handle.GetAllPluginsWithNames()[inflightloadconstants.InFlightLoadProducerType]
			require.Equal(t, tt.wantProducer, registered)
		})
	}
}

// addComposite configures a max-saturation-detector over the named detectors, or nothing when
// there are none.
func addComposite(t *testing.T, handle fwkplugin.Handle, name string, detectors []string) {
	t.Helper()
	if detectors == nil {
		return
	}
	raw, err := json.Marshal(map[string][]string{"detectors": detectors})
	require.NoError(t, err)
	p, err := composite.MaxSaturationDetectorFactory(name, fwkplugin.StrictDecoder(raw), handle)
	require.NoError(t, err)
	handle.AddPlugin(name, p)
}

// A utilization-detector that flow control gates on and that reads a producer the configuration
// does not define fails the load, since its scrape-lag credit would stay off.
func TestEnsureSaturationDetector_InFlightLoadProducerMissing(t *testing.T) {
	useRealInFlightLoadPlugins(t)
	const producer = inflightloadconstants.InFlightLoadProducerType

	tests := []struct {
		name string
		// the utilization-detector "queue" reads this producer
		reads string
		// names of the configured inflight-load-producers
		producers []string
		// a plugin of another type configured under this name
		other string
		// flow control gates on a max-saturation-detector over "queue" instead of on "queue"
		composite bool
	}{
		{
			name:  "detector_names_a_producer_that_is_not_configured",
			reads: "foo",
		},
		{
			// The default producer is not what the detector reads.
			name:      "detector_names_a_producer_while_the_default_is_configured",
			reads:     "foo",
			producers: []string{producer},
		},
		{
			name:  "named_plugin_is_not_a_producer",
			reads: "foo",
			other: "foo",
		},
		{
			name:  "default_producer_name_held_by_a_plugin_of_another_type",
			other: producer,
		},
		{
			name:      "composite_child_names_a_producer_that_is_not_configured",
			reads:     "foo",
			composite: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handle := testutils.NewTestHandle(t.Context())
			handle.AddPlugin("queue", utilizationDetector("queue", tt.reads))
			addInFlightLoadProducers(t, handle, tt.producers)
			if tt.other != "" {
				handle.AddPlugin(tt.other, &mockPlugin{t: fwkplugin.TypedName{Name: tt.other, Type: "token-producer"}})
			}
			detectorRef := "queue"
			if tt.composite {
				detectorRef = "pool"
				addComposite(t, handle, detectorRef, []string{"queue"})
			}
			cfg := &configapiv1.EndpointPickerConfig{
				FeatureGates: configapiv1.FeatureGates{flowcontrol.FeatureGate},
				FlowControl: &configapiv1.FlowControlConfig{
					SaturationDetector: &configapiv1.SaturationDetectorConfig{PluginRef: detectorRef},
				},
			}

			err := ensureSaturationDetector(cfg, handle, handle.GetAllPluginsWithNames())

			require.ErrorContains(t, err, "queue")
			require.Empty(t, cfg.Plugins)
		})
	}
}
