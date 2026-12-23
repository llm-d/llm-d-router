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
	"sync"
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
	_ flowcontrol.StageHoldTracker           = &detector{}
	_ flowcontrol.MetricsStalenessReporter   = &detector{}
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
	// transitionMu keeps Saturation out of a WithLoadTransition call. The children's own locks stay
	// unused, so a child that two nested composites share cannot deadlock.
	transitionMu sync.RWMutex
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
	d.transitionMu.RLock()
	defer d.transitionMu.RUnlock()
	stage := flowcontrol.SaturationStageFromContext(ctx)
	var maxSat float64
	evaluated := false
	for i, child := range d.children {
		if !d.inScope(i, stage) {
			continue
		}
		sat := child.Saturation(ctx, endpoints)
		// The gauge keeps the value that gates new requests.
		if !flowcontrol.StageHoldsExcluded(ctx) {
			metrics.RecordFlowControlDetectorSaturation(d.childLabels[i], stage, sat)
		}
		if !evaluated || sat > maxSat {
			maxSat = sat
		}
		evaluated = true
	}
	return maxSat
}

// inScope reports whether the i-th child is evaluated for the stage.
func (d *detector) inScope(i int, stage string) bool {
	return stage == "" || d.childStages[i] == nil || slices.Contains(d.childStages[i], stage)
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

// holdTrackers returns the children that are evaluated for the stage and can count holds.
func (d *detector) holdTrackers(stage string) []flowcontrol.StageHoldTracker {
	var trackers []flowcontrol.StageHoldTracker
	for i, child := range d.children {
		if tracker, ok := child.(flowcontrol.StageHoldTracker); ok && d.inScope(i, stage) {
			trackers = append(trackers, tracker)
		}
	}
	return trackers
}

// SetRunAheadLimit sets the limit on the children in scope for the stage. One child that counts
// holds is enough, because the composite reports the largest child signal and that child reaches 1.0
// at the limit.
func (d *detector) SetRunAheadLimit(stage string, limit int64) error {
	counted := false
	err := fmt.Errorf("%s has no detector for the %s stage that counts holds", d.typedName, stage)
	for _, tracker := range d.holdTrackers(stage) {
		if childErr := tracker.SetRunAheadLimit(stage, limit); childErr != nil {
			err = errors.Join(err, childErr)
			continue
		}
		counted = true
	}
	if counted {
		return nil
	}
	return err
}

// AcquireHold forwards the hold to the children in scope for the stage. A child scoped to another
// stage would count it there.
func (d *detector) AcquireHold(requestID, stage string) bool {
	acquired := false
	for _, tracker := range d.holdTrackers(stage) {
		if tracker.AcquireHold(requestID, stage) {
			acquired = true
		}
	}
	return acquired
}

// ReleaseHold forwards the release to the children that AcquireHold reaches.
func (d *detector) ReleaseHold(requestID, stage string) bool {
	released := false
	for _, tracker := range d.holdTrackers(stage) {
		if tracker.ReleaseHold(requestID, stage) {
			released = true
		}
	}
	return released
}

// WithLoadTransition implements flowcontrol.StageHoldTracker.
func (d *detector) WithLoadTransition(fn func()) {
	d.transitionMu.Lock()
	defer d.transitionMu.Unlock()
	fn()
}

// StageChildDetectors returns the children evaluated by Saturation for stage.
func (d *detector) StageChildDetectors(stage string) (children []flowcontrol.SaturationDetector) {
	for i, child := range d.children {
		if d.inScope(i, stage) {
			children = append(children, child)
		}
	}
	return children
}
