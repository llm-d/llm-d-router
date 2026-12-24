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

package loader

import (
	"fmt"

	"k8s.io/apimachinery/pkg/api/resource"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/bandselection/crossbandfairness"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/usagelimits/softreflectiveceiling"
)

// buildFlowControlConfig resolves all flow-control policy plugins
// and returns the Config.
func buildFlowControlConfig(
	apiConfig *configapiv1.FlowControlConfig,
	handle fwkplugin.Handle,
) (*flowcontrol.Config, error) {
	defaults, err := buildPriorityBandPolicyDefaults(handle)
	if err != nil {
		return nil, fmt.Errorf("failed to resolve default flow-control policies: %w", err)
	}

	registryConfig, err := buildRegistryConfig(apiConfig, defaults, handle)
	if err != nil {
		return nil, fmt.Errorf("failed to create registry config: %w", err)
	}

	ctrlCfg, err := controller.NewConfigFromAPI(apiConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to create controller config: %w", err)
	}

	usageLimitRef := registry.DefaultUsageLimitPolicyRef
	if apiConfig != nil && apiConfig.UsageLimitPolicyPluginRef != "" {
		usageLimitRef = apiConfig.UsageLimitPolicyPluginRef
	}
	usageLimitPolicy, err := resolvePlugin[fwkfc.UsageLimitPolicy](handle, usageLimitRef)
	if err != nil {
		return nil, fmt.Errorf("failed to resolve usage limit policy: %w", err)
	}

	bandSelectionRef := registry.DefaultBandSelectionPolicyRef
	if apiConfig != nil && apiConfig.BandSelectionPolicyPluginRef != "" {
		bandSelectionRef = apiConfig.BandSelectionPolicyPluginRef
	}
	bandSelectionPolicy, err := resolvePlugin[fwkfc.BandSelectionPolicy](handle, bandSelectionRef)
	if err != nil {
		return nil, fmt.Errorf("failed to resolve band selection policy: %w", err)
	}
	if err := checkPolicyCompatibility(usageLimitPolicy, bandSelectionPolicy); err != nil {
		return nil, err
	}

	cfg := flowcontrol.NewConfig(ctrlCfg, registryConfig, usageLimitPolicy, bandSelectionPolicy)
	if apiConfig != nil && apiConfig.DecodeOnlyAdmission != nil {
		// The detector is resolved, and a missing one reported, with the rest of the configuration.
		var detector fwkfc.SaturationDetector
		if apiConfig.SaturationDetector != nil {
			detector, _ = resolvePlugin[fwkfc.SaturationDetector](handle, apiConfig.SaturationDetector.PluginRef)
		}
		cfg.DecodeOnlyAdmission, err = buildDecodeOnlyAdmission(apiConfig.DecodeOnlyAdmission, handle, detector, usageLimitPolicy)
		if err != nil {
			return nil, err
		}
	}
	if apiConfig != nil && apiConfig.CrossReplica != nil {
		cfg.CrossReplica, err = buildFlowControlCrossReplica(apiConfig.CrossReplica, handle)
		if err != nil {
			return nil, err
		}
	}
	return cfg, nil
}

// checkPolicyCompatibility rejects usage limit and band selection policies that cannot be combined.
//
// soft-reflective-ceiling-policy spreads the dispatch opportunities of a gated band across ticks by
// duty-cycling its ceiling, and cross-band-fairness-policy spreads opportunities across bands by
// virtual time. Run together, each sees the other's spreading as load it must spread again, and
// neither delivers the share it was configured for.
func checkPolicyCompatibility(usageLimitPolicy fwkfc.UsageLimitPolicy, bandSelectionPolicy fwkfc.BandSelectionPolicy) error {
	if usageLimitPolicy.TypedName().Type == softreflectiveceiling.PolicyType &&
		bandSelectionPolicy.TypedName().Type == crossbandfairness.PolicyType {
		return fmt.Errorf("flowControl: usage limit policy %q cannot be combined with band selection policy %q: "+
			"both spread dispatch opportunities over time; choose one",
			softreflectiveceiling.PolicyType, crossbandfairness.PolicyType)
	}
	return nil
}

func buildFlowControlCrossReplica(raw *configapiv1.CrossReplicaConfig, handle fwkplugin.Handle) (controller.CrossReplicaConfig, error) {
	var cfg controller.CrossReplicaConfig
	if ref := raw.SyncerPluginRef; ref != "" {
		syncer, err := resolvePlugin[fwkdl.CrossReplicaSyncer](handle, ref)
		if err != nil {
			return cfg, fmt.Errorf("failed to resolve flowControl.crossReplica syncer: %w", err)
		}
		cfg.Syncer = syncer
	}
	if raw.SyncInterval != nil {
		cfg.SyncInterval = raw.SyncInterval.Duration
	}
	if timeout := raw.PublishTimeout; timeout != nil {
		if timeout.Duration <= 0 {
			return cfg, fmt.Errorf("flowControl.crossReplica.publishTimeout must be positive, got %s", timeout.Duration)
		}
		cfg.PublishTimeout = timeout.Duration
	}
	return cfg, nil
}

func buildPriorityBandPolicyDefaults(handle fwkplugin.Handle) (registry.PriorityBandPolicyDefaults, error) {
	orderingPolicy, err := resolvePlugin[fwkfc.OrderingPolicy](handle, registry.DefaultOrderingPolicyRef)
	if err != nil {
		return registry.PriorityBandPolicyDefaults{}, err
	}
	fairnessPolicy, err := resolvePlugin[fwkfc.FairnessPolicy](handle, registry.DefaultFairnessPolicyRef)
	if err != nil {
		return registry.PriorityBandPolicyDefaults{}, err
	}

	return registry.PriorityBandPolicyDefaults{
		OrderingPolicy: orderingPolicy,
		FairnessPolicy: fairnessPolicy,
	}, nil
}

// buildRegistryConfig translates the API flow-control configuration into a
// registry.Config, resolving per-band policy overrides via the handle.
func buildRegistryConfig(
	apiConfig *configapiv1.FlowControlConfig,
	defaults registry.PriorityBandPolicyDefaults,
	handle fwkplugin.Handle,
) (*registry.Config, error) {
	declared := declaredPriorityBands(handle)
	if apiConfig == nil {
		return registry.NewConfig(defaults, declared...)
	}

	opts := make([]registry.ConfigOption, 0, len(apiConfig.PriorityBands)+len(declared)+3)

	maxBytes, err := resolveQuantity(apiConfig.MaxBytes, "global MaxBytes")
	if err != nil {
		return nil, err
	}
	if maxBytes > 0 {
		opts = append(opts, registry.WithMaxBytes(maxBytes))
	}

	maxRequests, err := resolveQuantity(apiConfig.MaxRequests, "global MaxRequests")
	if err != nil {
		return nil, err
	}
	if maxRequests > 0 {
		opts = append(opts, registry.WithMaxRequests(maxRequests))
	}

	if apiConfig.DefaultPriorityBand != nil {
		pb, err := buildPriorityBand(defaults, handle, apiConfig.DefaultPriorityBand, "default priority band")
		if err != nil {
			return nil, err
		}
		opts = append(opts, registry.WithDefaultPriorityBand(pb))
	}

	if apiConfig.DefaultNegativePriorityBand != nil {
		pb, err := buildPriorityBand(defaults, handle, apiConfig.DefaultNegativePriorityBand, "default negative priority band")
		if err != nil {
			return nil, err
		}
		opts = append(opts, registry.WithDefaultNegativePriorityBand(pb))
	}

	for i := range apiConfig.PriorityBands {
		band := &apiConfig.PriorityBands[i]
		label := fmt.Sprintf("priority band %d", band.Priority)
		pb, err := buildPriorityBand(defaults, handle, band, label)
		if err != nil {
			return nil, err
		}
		opts = append(opts, registry.WithPriorityBand(pb))
	}
	opts = append(opts, declared...)

	return registry.NewConfig(defaults, opts...)
}

// declaredPriorityBands returns a template band option for each priority a plugin declares through
// requesthandling.PriorityDeclarer. Nothing else provisions a band for such a priority, so without
// one its requests would fall back to priority 0.
func declaredPriorityBands(handle fwkplugin.Handle) []registry.ConfigOption {
	var opts []registry.ConfigOption
	for _, p := range handle.GetAllPlugins() {
		if declarer, ok := p.(fwkrh.PriorityDeclarer); ok {
			for _, priority := range declarer.DeclaredPriorities() {
				opts = append(opts, registry.WithTemplatePriorityBand(priority))
			}
		}
	}
	return opts
}

// buildPriorityBand translates a single API PriorityBandConfig into a registry.PriorityBandConfig,
// resolving any per-band policy overrides via the handle. The label is used in error messages
// (e.g., "default priority band", "priority band 5").
func buildPriorityBand(
	defaults registry.PriorityBandPolicyDefaults,
	handle fwkplugin.Handle,
	band *configapiv1.PriorityBandConfig,
	label string,
) (*registry.PriorityBandConfig, error) {
	bandOpts := make([]registry.PriorityBandConfigOption, 0, 7)

	if band.DefaultRequestTTL != nil {
		bandOpts = append(bandOpts, registry.WithBandDefaultRequestTTL(band.DefaultRequestTTL.Duration))
	}

	maxBytes, err := resolveQuantity(band.MaxBytes, label+" MaxBytes")
	if err != nil {
		return nil, err
	}
	if maxBytes > 0 {
		bandOpts = append(bandOpts, registry.WithBandMaxBytes(maxBytes))
	}

	maxRequests, err := resolveQuantity(band.MaxRequests, label+" MaxRequests")
	if err != nil {
		return nil, err
	}
	if maxRequests > 0 {
		bandOpts = append(bandOpts, registry.WithBandMaxRequests(maxRequests))
	}

	maxBytesPerFlow, err := resolveQuantity(band.MaxBytesPerFlow, label+" MaxBytesPerFlow")
	if err != nil {
		return nil, err
	}
	bandOpts = append(bandOpts, registry.WithBandMaxBytesPerFlow(maxBytesPerFlow))

	maxRequestsPerFlow, err := resolveQuantity(band.MaxRequestsPerFlow, label+" MaxRequestsPerFlow")
	if err != nil {
		return nil, err
	}
	bandOpts = append(bandOpts, registry.WithBandMaxRequestsPerFlow(maxRequestsPerFlow))

	if band.OrderingPolicyRef != "" {
		policy, err := resolvePlugin[fwkfc.OrderingPolicy](handle, band.OrderingPolicyRef)
		if err != nil {
			return nil, err
		}
		bandOpts = append(bandOpts, registry.WithOrderingPolicy(policy))
	}
	if band.FairnessPolicyRef != "" {
		policy, err := resolvePlugin[fwkfc.FairnessPolicy](handle, band.FairnessPolicyRef)
		if err != nil {
			return nil, err
		}
		bandOpts = append(bandOpts, registry.WithFairnessPolicy(policy))
	}

	pb, err := registry.NewPriorityBandConfig(band.Priority, defaults, bandOpts...)
	if err != nil {
		return nil, fmt.Errorf("failed to create %s config: %w", label, err)
	}
	return pb, nil
}

func resolveQuantity(q *resource.Quantity, fieldName string) (uint64, error) {
	if q == nil {
		return 0, nil
	}
	v := q.Value()
	if v < 0 {
		return 0, fmt.Errorf("%s must be non-negative, got %d", fieldName, v)
	}
	return uint64(v), nil
}

// resolvePlugin looks up a plugin by name in the handle and asserts its type.
func resolvePlugin[T fwkplugin.Plugin](handle fwkplugin.Handle, ref string) (T, error) {
	var zero T
	v := handle.Plugin(ref)
	if v == nil {
		return zero, fmt.Errorf("plugin %q not found", ref)
	}
	typed, ok := v.(T)
	if !ok {
		return zero, fmt.Errorf("plugin %q does not implement %T (actual type: %T)", ref, zero, v)
	}
	return typed, nil
}
