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
// Package composite implements a saturation detector that combines the signals of other
// saturation detector plugins. The pool saturation it reports is the maximum across its
// children, so flow control gates dispatch on whichever independent load signal (for
// example in-flight concurrency or scraped queue depth) is the most constrained.
//
// The composite deliberately does not implement the scheduling Filter extension point:
// the config loader only auto-injects a gating detector into scheduling profiles when it
// implements Filter, so per-endpoint filtering stays with the child detectors, which are
// listed in the profiles explicitly.
package composite

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	// MaxSaturationDetectorType is the unique identifier for this plugin.
	MaxSaturationDetectorType = "max-saturation-detector"
)

// parameters is the external configuration schema for the composite detector.
type parameters struct {
	// Detectors names the child saturation detector plugins to combine. Each entry must
	// reference a plugin that implements flowcontrol.SaturationDetector. The pluginRef tag
	// makes the config loader instantiate the children before this plugin.
	Detectors []string `json:"detectors" pluginRef:""`
	// Stages optionally restricts children to pipeline stages, keyed by the child's entry in
	// Detectors. A child without an entry is evaluated for every stage, and every child is
	// evaluated when the endpoints are not partitioned by stage.
	Stages map[string][]string `json:"stages,omitempty"`
	// RequiredStages optionally lists the stages the pool cannot serve requests without
	// (flowcontrol.RequiredStagesDetector).
	RequiredStages []string `json:"requiredStages,omitempty"`
}

// MaxSaturationDetectorConfigParser parses the detector parameters. It is registered with
// the plugin registry so the config loader can order plugin instantiation by the detectors
// references.
func MaxSaturationDetectorConfigParser(rawParameters *json.Decoder, _ fwkplugin.Handle) (any, error) {
	var cfg parameters
	if rawParameters != nil {
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to unmarshal max saturation detector config: %w", err)
		}
	}
	if len(cfg.Detectors) == 0 {
		return nil, errors.New("max saturation detector requires at least one entry in detectors")
	}
	for childName, stages := range cfg.Stages {
		if !slices.Contains(cfg.Detectors, childName) {
			return nil, fmt.Errorf("stages entry %s is not listed in detectors", childName)
		}
		if len(stages) == 0 {
			return nil, fmt.Errorf("stages entry %s must name at least one stage", childName)
		}
		for _, stage := range stages {
			if stage != flowcontrol.SaturationStagePrefill && stage != flowcontrol.SaturationStageDecode {
				return nil, fmt.Errorf("stages entry %s has unsupported stage %q", childName, stage)
			}
		}
	}
	for _, stage := range cfg.RequiredStages {
		if stage != flowcontrol.SaturationStagePrefill && stage != flowcontrol.SaturationStageDecode {
			return nil, fmt.Errorf("requiredStages has unsupported stage %q", stage)
		}
	}
	return cfg, nil
}

// MaxSaturationDetectorFactory instantiates the detector plugin using the provided JSON parameters.
func MaxSaturationDetectorFactory(
	name string,
	params *json.Decoder,
	handle fwkplugin.Handle,
) (fwkplugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	rawCfg, err := MaxSaturationDetectorConfigParser(params, handle)
	if err != nil {
		return nil, err
	}
	cfg := rawCfg.(parameters)

	children := make([]flowcontrol.SaturationDetector, 0, len(cfg.Detectors))
	childStages := make([][]string, 0, len(cfg.Detectors))
	seen := make(map[string]struct{}, len(cfg.Detectors))
	for _, childName := range cfg.Detectors {
		if _, dup := seen[childName]; dup {
			return nil, fmt.Errorf("duplicate entry in detectors: %s", childName)
		}
		seen[childName] = struct{}{}

		p := handle.Plugin(childName)
		if p == nil {
			return nil, fmt.Errorf("detectors plugin not found: %s", childName)
		}
		child, ok := p.(flowcontrol.SaturationDetector)
		if !ok {
			return nil, fmt.Errorf("plugin %s does not implement flowcontrol.SaturationDetector", childName)
		}
		children = append(children, child)
		childStages = append(childStages, cfg.Stages[childName])
	}

	d := newDetector(name, cfg.Detectors, children, childStages, log.FromContext(handle.Context()))
	d.requiredStages = cfg.RequiredStages
	var reporters []flowcontrol.EndpointCapacityReporter
	for _, child := range children {
		if reporter, ok := child.(flowcontrol.EndpointCapacityReporter); ok {
			reporters = append(reporters, reporter)
		}
	}
	if len(reporters) > 0 {
		return &capacityReportingDetector{detector: d, reporters: reporters}, nil
	}
	return d, nil
}

// The composite deliberately does not implement fwkplugin.ConsumerPlugin. Its children are
// themselves plugins in the configuration, so the framework already validates and orders their
// data dependencies directly; re-declaring the union here would additionally subject those keys
// to the data graph's layer-order check, which places a plugin implementing no scheduling or
// requesthandling interface before every producer and rejects the configuration.
var (
	_ flowcontrol.SaturationDetector         = &detector{}
	_ flowcontrol.DispatchReservationTracker = &detector{}
	_ flowcontrol.PeerDemandConsumer         = &detector{}
	_ flowcontrol.ReservationBoundedDetector = &detector{}
	_ flowcontrol.RequiredStagesDetector     = &detector{}
	_ flowcontrol.MetricsStalenessReporter   = &detector{}
	_ flowcontrol.EndpointCapacityReporter   = &capacityReportingDetector{}
)

// detector combines child saturation detectors, reporting the maximum of their signals.
type detector struct {
	typedName fwkplugin.TypedName
	children  []flowcontrol.SaturationDetector
	// childLabels are the metric label values for the per-child saturation gauge,
	// index-aligned with children: the reference name from the configuration.
	childLabels []string
	// childStages are the stages each child is evaluated for, index-aligned with children;
	// nil means every stage.
	childStages    [][]string
	requiredStages []string
}

// newDetector creates a new instance of the composite max saturation detector.
// childNames and childStages must be index-aligned with children.
func newDetector(
	name string,
	childNames []string,
	children []flowcontrol.SaturationDetector,
	childStages [][]string,
	logger logr.Logger,
) *detector {
	typedName := fwkplugin.TypedName{
		Type: MaxSaturationDetectorType,
		Name: name,
	}

	logger.WithName(typedName.String()).V(logutil.DEFAULT).Info("Creating new MaxSaturationDetector",
		"detectors", childNames, "stages", childStages)

	return &detector{
		typedName:   typedName,
		children:    children,
		childLabels: childNames,
		childStages: childStages,
	}
}

// TypedName returns the type and name tuple of this plugin instance.
func (d *detector) TypedName() fwkplugin.TypedName {
	return d.typedName
}

// ChildDetectors returns the child detectors. A caller that reads endpoint
// attributes on behalf of this detector forwards each child's Consumes
// declarations. This plugin does not implement ConsumerPlugin, so those
// declarations are not visible on it.
func (d *detector) ChildDetectors() []flowcontrol.SaturationDetector {
	children := make([]flowcontrol.SaturationDetector, len(d.children))
	copy(children, d.children)
	return children
}

// RequiredStages implements flowcontrol.RequiredStagesDetector. A child that declares required
// stages, such as a nested composite, contributes them.
func (d *detector) RequiredStages() []string {
	stages := slices.Clone(d.requiredStages)
	for _, child := range d.children {
		if required, ok := child.(flowcontrol.RequiredStagesDetector); ok {
			stages = append(stages, required.RequiredStages()...)
		}
	}
	return stages
}

// MetricsStalenessThreshold implements flowcontrol.MetricsStalenessReporter with the largest
// threshold of the children that report one, or zero when none does.
func (d *detector) MetricsStalenessThreshold() time.Duration {
	var threshold time.Duration
	for _, child := range d.children {
		if reporter, ok := child.(flowcontrol.MetricsStalenessReporter); ok {
			threshold = max(threshold, reporter.MetricsStalenessThreshold())
		}
	}
	return threshold
}

// Saturation returns the maximum saturation reported by the child detectors for the given
// candidate endpoints, so the pool gates as saturated when any single signal is exhausted.
// Each child's value is also exported through the per-detector saturation gauge, labeled by
// the stage named in ctx, letting operators tell which signal is driving the combined value.
// Children scoped to other stages are skipped; a stage with no child in scope reports 0 and
// does not gate dispatch.
func (d *detector) Saturation(ctx context.Context, endpoints []datalayer.Endpoint) float64 {
	stage := flowcontrol.SaturationStageFromContext(ctx)
	var maxSat float64
	evaluated := false
	for i, child := range d.children {
		if stage != "" && d.childStages[i] != nil && !slices.Contains(d.childStages[i], stage) {
			continue
		}
		sat := child.Saturation(ctx, endpoints)
		metrics.RecordFlowControlDetectorSaturation(d.childLabels[i], stage, sat)
		if !evaluated || sat > maxSat {
			maxSat = sat
		}
		evaluated = true
	}
	return maxSat
}

// ReserveDispatch forwards a flow-control dispatch reservation to every child that tracks
// reservations. Flow control finds reservation trackers by asserting on the configured detector,
// so a composite that did not forward would leave its children blind to dispatched requests
// until the in-flight load producer publishes them.
func (d *detector) ReserveDispatch(requestID string) bool {
	reserved := false
	for _, child := range d.children {
		if tracker, ok := child.(flowcontrol.DispatchReservationTracker); ok && tracker.ReserveDispatch(requestID) {
			reserved = true
		}
	}
	return reserved
}

// SetPeerDemand forwards the peer view to every child that reads it, for the same reason ReserveDispatch forwards.
func (d *detector) SetPeerDemand(peers flowcontrol.PeerDemand) {
	for _, child := range d.children {
		if consumer, ok := child.(flowcontrol.PeerDemandConsumer); ok {
			consumer.SetPeerDemand(peers)
		}
	}
}

// ReleaseDispatch forwards the release to every child that tracks reservations.
func (d *detector) ReleaseDispatch(requestID string) bool {
	released := false
	for _, child := range d.children {
		if tracker, ok := child.(flowcontrol.DispatchReservationTracker); ok && tracker.ReleaseDispatch(requestID) {
			released = true
		}
	}
	return released
}

// ReservationsBoundSaturation is true when at least one child is configured and every child's
// reservations bound its Saturation, since the composite reports the largest child signal.
func (d *detector) ReservationsBoundSaturation() bool {
	if len(d.children) == 0 {
		return false
	}
	for _, child := range d.children {
		bounded, ok := child.(flowcontrol.ReservationBoundedDetector)
		if !ok || !bounded.ReservationsBoundSaturation() {
			return false
		}
	}
	return true
}

// capacityReportingDetector is a composite with at least one child that reports endpoint capacity.
// It is a separate type because flow control publishes pool capacity whenever the configured
// detector implements flowcontrol.EndpointCapacityReporter, and a composite whose children report
// none must leave unset queue limits at their static defaults.
type capacityReportingDetector struct {
	*detector
	reporters []flowcontrol.EndpointCapacityReporter
}

// EndpointCapacity implements flowcontrol.EndpointCapacityReporter. For each unit it returns the
// breakdown of the reporting child with the smallest nonzero total, the first one on a tie, since the
// composite saturates when its most constrained child does. A child whose total is zero, such as
// one that evaluates no request limit, does not bound the unit. Stages are ignored: flow control
// samples capacity for the whole pool.
func (d *capacityReportingDetector) EndpointCapacity(endpoints []datalayer.Endpoint) (map[flowcontrol.CapacitySource]int64, map[flowcontrol.CapacitySource]int64) {
	var requests, tokens map[flowcontrol.CapacitySource]int64
	for _, reporter := range d.reporters {
		childRequests, childTokens := reporter.EndpointCapacity(endpoints)
		requests = smallerCapacity(requests, childRequests)
		tokens = smallerCapacity(tokens, childTokens)
	}
	return requests, tokens
}

// smallerCapacity returns the breakdown with the smaller nonzero total, preferring current on a tie.
func smallerCapacity(current, candidate map[flowcontrol.CapacitySource]int64) map[flowcontrol.CapacitySource]int64 {
	if current == nil {
		return candidate
	}
	candidateTotal := capacityTotal(candidate)
	if candidateTotal == 0 {
		return current
	}
	if currentTotal := capacityTotal(current); currentTotal == 0 || candidateTotal < currentTotal {
		return candidate
	}
	return current
}

func capacityTotal(bySource map[flowcontrol.CapacitySource]int64) int64 {
	var total int64
	for _, capacity := range bySource {
		total += capacity
	}
	return total
}
