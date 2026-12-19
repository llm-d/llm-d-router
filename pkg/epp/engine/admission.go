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
	"sigs.k8s.io/controller-runtime/pkg/log"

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
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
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
)

// InitAdmissionControl builds the request admission controller, gated by
// flowControlEnabled. When enabled it constructs the FlowRegistry,
// FlowController, and optional RequestEvictor. Otherwise it returns the legacy
// saturation-only controller. poolName is the resolved pool name that labels
// flow control metrics and admission records.
func InitAdmissionControl(
	ctx context.Context,
	cfg *Config,
	flowControlEnabled bool,
	eppConfig *config.Config,
	endpointCandidates contracts.EndpointCandidates,
	poolName string,
	crossReplicaScope string,
) (requestcontrol.AdmissionController, contracts.PriorityBandControlPlane, *fceviction.RequestEvictor) {
	return initAdmissionControl(ctx, cfg.RefreshMetricsInterval, cfg.MetricsStalenessThreshold,
		flowControlEnabled, eppConfig, endpointCandidates, poolName, crossReplicaScope, log.FromContext(ctx))
}

func initAdmissionControl(
	ctx context.Context,
	refreshMetricsInterval time.Duration,
	metricsStalenessThreshold time.Duration,
	flowControlEnabled bool,
	eppConfig *config.Config,
	endpointCandidates contracts.EndpointCandidates,
	poolName string,
	crossReplicaScope string,
	logger logr.Logger,
) (requestcontrol.AdmissionController, contracts.PriorityBandControlPlane, *fceviction.RequestEvictor) {
	if !flowControlEnabled {
		logger.Info("Flow Control layer is disabled via the flowControl feature gate, using legacy admission control")
		return requestcontrol.NewLegacyAdmissionController(eppConfig.SaturationDetector, endpointCandidates),
			nil,
			nil
	}
	logger.Info("Initializing Flow Control layer")
	registry := fcregistry.NewFlowRegistry(eppConfig.FlowControlConfig.Registry, logger)

	deps := fccontroller.Deps{
		Registry:            registry,
		SaturationDetector:  eppConfig.SaturationDetector,
		EndpointCandidates:  endpointCandidates,
		UsageLimitPolicy:    eppConfig.FlowControlConfig.UsageLimitPolicy,
		BandSelectionPolicy: eppConfig.FlowControlConfig.BandSelectionPolicy,
		CrossReplica:        eppConfig.FlowControlConfig.CrossReplica,
	}
	deps.CrossReplica.Scope = crossReplicaScope

	var requestEvictor *fceviction.RequestEvictor
	if eppConfig.FlowControlConfig.Controller.EnableEviction {
		var err error
		requestEvictor, err = buildRequestEvictor()
		if err != nil {
			logger.Error(err, "Failed to build eviction plumbing; in-flight eviction disabled")
		} else {
			deps.InFlightEvictor = requestEvictor
			grace := deriveEvictionConfirmationGrace(eppConfig.SaturationDetector, refreshMetricsInterval, metricsStalenessThreshold)
			eppConfig.FlowControlConfig.Controller.EvictionConfirmationGrace = grace
			logger.Info("In-flight eviction plumbing initialized",
				"filter", evictfiltering.SheddableFilterType,
				"ordering", evictordering.PriorityThenTimeOrderingType,
				"confirmationGrace", grace)
		}
	}

	fc := fccontroller.NewFlowController(ctx, poolName, eppConfig.FlowControlConfig.Controller, deps)
	return requestcontrol.NewFlowControlAdmissionController(fc, poolName, endpointCandidates),
		registry,
		requestEvictor
}

// deriveEvictionConfirmationGrace computes the reclamation pacing grace from the paired saturation
// detector's confirmation-to-visibility lag. The grace is a property of the sensor, not a
// preference, so it is derived rather than configured (see docs/flow-control-eviction.md).
func deriveEvictionConfirmationGrace(detector fwkfc.SaturationDetector, refreshMetricsInterval, metricsStalenessThreshold time.Duration) time.Duration {
	if detector != nil && detector.TypedName().Type == concurrency.ConcurrencyDetectorType {
		// The concurrency detector's counters decrement when the stream terminates: the gauge leads
		// physical reclamation, and only dispatch-loop jitter separates confirmation from visibility.
		return evictionLeadingSensorGrace
	}
	// Scraped sensors (utilization detector, or any custom detector, conservatively): the freed
	// capacity is visible only after the engine reclaims it and the next non-stale scrape lands.
	// The utilization detector's staleness window is its metricsStalenessThreshold parameter. For
	// any other detector the window is unknown, so the grace uses metricsStalenessThreshold.
	// The grace takes the larger of the two, so raising the detector's threshold above the
	// configured value lengthens the grace and the default is unchanged.
	staleness := metricsStalenessThreshold
	if d, ok := detector.(*utilization.Detector); ok {
		staleness = max(staleness, d.MetricsStalenessThreshold())
	}
	return refreshMetricsInterval + staleness + evictionEngineReclaimBudget
}

// buildRequestEvictor assembles the in-flight eviction plumbing: the victim filter and ordering
// policies, the ImmediateResponse eviction mechanism, and the tracking queue that ties them
// together. See docs/flow-control-eviction.md.
func buildRequestEvictor() (*fceviction.RequestEvictor, error) {
	orderingPlugin, err := evictordering.PriorityThenTimeOrderingFactory(evictordering.PriorityThenTimeOrderingType, fwkplugin.StrictDecoder(nil), nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create eviction ordering policy: %w", err)
	}
	filterPlugin, err := evictfiltering.SheddableFilterFactory(evictfiltering.SheddableFilterType, fwkplugin.StrictDecoder(nil), nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create eviction filter policy: %w", err)
	}
	return fceviction.NewRequestEvictor(
		orderingPlugin.(fwkfc.EvictionOrderingPolicy),
		filterPlugin.(fwkfc.EvictionFilterPolicy),
		fceviction.NewImmediateResponseEvictor(),
	), nil
}
