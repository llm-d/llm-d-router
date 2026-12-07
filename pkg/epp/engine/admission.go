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
	"fmt"
	"time"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/epp/config"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fccontroller "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/controller"
	fceviction "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fcregistry "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/registry"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	evictfiltering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/filtering"
	evictordering "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/eviction/ordering"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

const (
	// evictionEngineReclaimBudget covers the engine-side abort and KV garbage-collection time
	// between a revoked request's stream termination and the freed capacity appearing in scraped
	// metrics.
	evictionEngineReclaimBudget = 250 * time.Millisecond
	// evictionLeadingSensorGrace covers scheduling jitter for sensors whose gauge updates in the
	// same event chain as the confirmation (a few dispatch ticks).
	evictionLeadingSensorGrace = 10 * time.Millisecond

	evictionOrderingInterfaceName = "flowcontrol.EvictionOrderingPolicy"
	evictionFilterInterfaceName   = "flowcontrol.EvictionFilterPolicy"
)

func initAdmissionControl(
	ctx context.Context,
	refreshMetricsInterval time.Duration,
	metricsStalenessThreshold time.Duration,
	requestBodyMemoryLimit int64,
	eppConfig *config.Config,
	handle fwkplugin.Handle,
	allowExperimentalPlugins bool,
	endpointCandidates contracts.EndpointCandidates,
	poolName string,
	crossReplicaScope string,
	logger logr.Logger,
) (requestcontrol.AdmissionController, contracts.PriorityBandControlPlane, *fceviction.RequestEvictor, func(), error) {
	if eppConfig.FlowControlConfig == nil {
		logger.Info("Flow Control layer is disabled via the flowControl feature gate, using legacy admission control")
		return requestcontrol.NewLegacyAdmissionController(eppConfig.SaturationDetector, endpointCandidates),
			nil,
			nil,
			nil,
			nil
	}
	logger.Info("Initializing Flow Control layer")
	if eppConfig.FlowControlConfig.Registry.MaxBytes == 0 {
		if maxBytes := deriveFlowControlMaxBytes(requestBodyMemoryLimit); maxBytes > 0 {
			eppConfig.FlowControlConfig.Registry.MaxBytes = maxBytes
			logger.Info("Flow control maxBytes is unset, using half of request-body-memory-limit", "maxBytes", maxBytes)
		}
	}
	registry := fcregistry.NewFlowRegistry(eppConfig.FlowControlConfig.Registry, logger)
	// Provision the sheddable band before the server accepts traffic. Subsequent
	// objective reconciliation keeps it in the desired set.
	registry.ApplyDesiredPriorities(map[int]struct{}{metadata.SheddableAdmissionPriority: {}})

	deps := fccontroller.Deps{
		Registry:               registry,
		SaturationDetector:     eppConfig.SaturationDetector,
		EndpointCandidates:     endpointCandidates,
		UsageLimitPolicy:       eppConfig.FlowControlConfig.UsageLimitPolicy,
		BandSelectionPolicy:    eppConfig.FlowControlConfig.BandSelectionPolicy,
		CrossReplica:           eppConfig.FlowControlConfig.CrossReplica,
		DeferCrossReplicaStart: true,
	}
	deps.CrossReplica.Scope = crossReplicaScope

	var requestEvictor *fceviction.RequestEvictor
	if eppConfig.FlowControlConfig.Controller.EnableEviction {
		var err error
		requestEvictor, err = buildRequestEvictor(handle, allowExperimentalPlugins)
		if err != nil {
			return nil, nil, nil, nil, fmt.Errorf("failed to build eviction plumbing: %w", err)
		}
		deps.InFlightEvictor = requestEvictor
		grace := deriveEvictionConfirmationGrace(eppConfig.SaturationDetector, refreshMetricsInterval, metricsStalenessThreshold)
		eppConfig.FlowControlConfig.Controller.EvictionConfirmationGrace = grace
		logger.Info("In-flight eviction plumbing initialized",
			"filter", evictfiltering.SheddableFilterType,
			"ordering", evictordering.PriorityThenTimeOrderingType,
			"confirmationGrace", grace)
	}

	fc := fccontroller.NewFlowController(ctx, poolName, eppConfig.FlowControlConfig.Controller, deps)
	return requestcontrol.NewFlowControlAdmissionController(fc, poolName, endpointCandidates),
		registry,
		requestEvictor,
		fc.StartCrossReplicaPublisher,
		nil
}

// deriveEvictionConfirmationGrace computes the reclamation pacing grace from the paired saturation
// detector's confirmation-to-visibility lag. The grace is a property of the sensor, not a
// preference, so it is derived rather than configured.
func deriveEvictionConfirmationGrace(detector fwkfc.SaturationDetector, refreshMetricsInterval, metricsStalenessThreshold time.Duration) time.Duration {
	if detector != nil && detector.TypedName().Type == concurrency.ConcurrencyDetectorType {
		// The concurrency detector's counters decrement when the stream terminates: the gauge leads
		// physical reclamation, and only dispatch-loop jitter separates confirmation from visibility.
		return evictionLeadingSensorGrace
	}
	// Scraped sensors (utilization detector, or any custom detector, conservatively): the freed
	// capacity is visible only after the engine reclaims it and the next non-stale scrape lands.
	// A detector that implements MetricsStalenessReporter states its staleness window. For any
	// other detector the window is unknown, so the grace uses metricsStalenessThreshold.
	// The grace takes the larger of the two, so raising the detector's threshold above the
	// configured value lengthens the grace and the default is unchanged.
	staleness := metricsStalenessThreshold
	if d, ok := detector.(fwkfc.MetricsStalenessReporter); ok {
		staleness = max(staleness, d.MetricsStalenessThreshold())
	}
	return refreshMetricsInterval + staleness + evictionEngineReclaimBudget
}

// deriveFlowControlMaxBytes returns the global flow-control byte limit used when
// flowControl.maxBytes is unset: half of the request-body budget. Queued requests keep their
// bodies charged to that budget, so flow control rejects at this limit, with a Retry-After hint,
// before the budget turns requests away at intake. The other half is left for bodies that are
// being read or are in flight.
func deriveFlowControlMaxBytes(requestBodyMemoryLimit int64) uint64 {
	if requestBodyMemoryLimit <= 0 {
		return 0
	}
	// A limit of 1, which DefaultRequestBodyMemoryLimit returns for a tiny
	// GOMEMLIMIT, would halve to 0 and leave maxBytes unlimited.
	return max(uint64(requestBodyMemoryLimit)/2, 1)
}

// ensureEvictionPlugins registers the default eviction policy plugins on handle
// when in-flight eviction is enabled, so ValidatePluginStability covers them
// for every engine caller and --validate-config.
func ensureEvictionPlugins(handle fwkplugin.Handle, cfg *config.Config) error {
	if cfg.FlowControlConfig == nil || cfg.FlowControlConfig.Controller == nil || !cfg.FlowControlConfig.Controller.EnableEviction {
		return nil
	}
	if _, err := resolveEvictionPlugin[fwkfc.EvictionOrderingPolicy](
		handle, evictordering.PriorityThenTimeOrderingType, evictionOrderingInterfaceName, true,
	); err != nil {
		return err
	}
	_, err := resolveEvictionPlugin[fwkfc.EvictionFilterPolicy](
		handle, evictfiltering.SheddableFilterType, evictionFilterInterfaceName, true,
	)
	return err
}

// resolveEvictionPlugin returns an existing plugin in handle whose
// TypedName().Type matches pluginType, or instantiates one from
// fwkplugin.Registry. When addToHandle is true and handle is non-nil, a newly
// instantiated plugin is added under a collision-free name so
// ValidatePluginStability enforces --allow-experimental-plugins without
// overwriting an unrelated user plugin sharing pluginType as its name.
func resolveEvictionPlugin[T fwkplugin.Plugin](handle fwkplugin.Handle, pluginType, ifaceName string, addToHandle bool) (T, error) {
	var zero T
	var p fwkplugin.Plugin
	if handle != nil {
		if exact := handle.Plugin(pluginType); exact != nil && exact.TypedName().Type == pluginType {
			p = exact
		} else {
			for _, candidate := range handle.GetAllPlugins() {
				if candidate.TypedName().Type == pluginType && (p == nil || candidate.TypedName().Name < p.TypedName().Name) {
					p = candidate
				}
			}
		}
	}

	var name string
	created := false
	if p == nil {
		factory, ok := fwkplugin.Registry[pluginType]
		if !ok {
			return zero, fmt.Errorf("eviction plugin type %q is not registered", pluginType)
		}
		name = pluginType
		if handle != nil && handle.Plugin(name) != nil {
			for i := 1; ; i++ {
				candidate := fmt.Sprintf("%s-default-%d", pluginType, i)
				if handle.Plugin(candidate) == nil {
					name = candidate
					break
				}
			}
		}
		var err error
		p, err = factory(name, fwkplugin.StrictDecoder(nil), handle)
		if err != nil {
			return zero, fmt.Errorf("failed to create eviction plugin %q: %w", pluginType, err)
		}
		created = true
	} else {
		name = p.TypedName().Name
	}

	typed, ok := p.(T)
	if !ok {
		return zero, fmt.Errorf("eviction plugin %q (type %q) does not implement %s (actual type: %T)", name, pluginType, ifaceName, p)
	}
	if created && addToHandle && handle != nil {
		handle.AddPlugin(name, typed)
	}
	return typed, nil
}

// buildRequestEvictor assembles the in-flight eviction plumbing: the victim filter and ordering
// policies, the ImmediateResponse eviction mechanism, and the tracking queue that ties them
// together.
func buildRequestEvictor(handle fwkplugin.Handle, allowExperimentalPlugins bool) (*fceviction.RequestEvictor, error) {
	orderingPlugin, err := resolveEvictionPlugin[fwkfc.EvictionOrderingPolicy](
		handle, evictordering.PriorityThenTimeOrderingType, evictionOrderingInterfaceName, false,
	)
	if err != nil {
		return nil, fmt.Errorf("failed to create eviction ordering policy: %w", err)
	}
	filterPlugin, err := resolveEvictionPlugin[fwkfc.EvictionFilterPolicy](
		handle, evictfiltering.SheddableFilterType, evictionFilterInterfaceName, false,
	)
	if err != nil {
		return nil, fmt.Errorf("failed to create eviction filter policy: %w", err)
	}
	evictHandle := fwkplugin.NewEppHandle(context.Background(), nil)
	evictHandle.AddPlugin(evictordering.PriorityThenTimeOrderingType, orderingPlugin)
	evictHandle.AddPlugin(evictfiltering.SheddableFilterType, filterPlugin)
	if err := fwkplugin.ValidatePluginStability(evictHandle, allowExperimentalPlugins); err != nil {
		return nil, err
	}
	return fceviction.NewRequestEvictor(
		orderingPlugin,
		filterPlugin,
		fceviction.NewImmediateResponseEvictor(),
	), nil
}
