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

package internal

import (
	"context"
	"errors"
	"fmt"
	"runtime/debug"

	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	usageLimitPolicyExtensionPoint    = "UsageLimitPolicy"
	bandSelectionPolicyExtensionPoint = "BandSelectionPolicy"
)

const (
	panicBitSaturation uint8 = 1 << iota
	panicBitCapacity
	panicBitUsageLimit
	panicBitBandRank
	panicBitBandRecord
)

// errFairnessPolicyPanicked signals that callFairnessPick already recorded a
// panic so dispatchStep skips the band without logging a second error per tick.
var errFairnessPolicyPanicked = errors.New("fairness policy panicked")

func logPolicyPanic(logger logr.Logger, r any, extensionPoint string, name fwkplugin.TypedName) {
	logger.Error(fmt.Errorf("%v", r), "Plugin panicked",
		"extensionPoint", extensionPoint, "plugin", name, "stack", string(debug.Stack()))
}

// recordCyclePolicyPanic increments plugin_panics_total on every panic and logs
// one stack trace per consecutive panicking episode so a failing dispatch-cycle
// policy does not flood logs on every 1 ms tick.
func (p *Processor) recordCyclePolicyPanic(r any, bit uint8, extensionPoint string, plg fwkplugin.Plugin) {
	name := plg.TypedName()
	metrics.RecordPluginPanic(extensionPoint, name.Type, name.Name)
	if p.panickedPolicies&bit == 0 {
		p.panickedPolicies |= bit
		logPolicyPanic(p.logger, r, extensionPoint, name)
	}
}

func (p *Processor) recordRequestPolicyPanic(r any, extensionPoint string, plg fwkplugin.Plugin) {
	name := plg.TypedName()
	metrics.RecordPluginPanic(extensionPoint, name.Type, name.Name)
	logPolicyPanic(p.logger, r, extensionPoint, name)
}

func (p *Processor) callSaturation(ctx context.Context, endpoints []fwkdl.Endpoint) (sat float64, ok bool) {
	defer func() {
		if r := recover(); r != nil {
			p.recordCyclePolicyPanic(r, panicBitSaturation, contracts.SaturationDetectorExtensionPoint, p.saturationDetector)
		}
	}()
	return p.saturationDetector.Saturation(ctx, endpoints), true
}

func (p *Processor) callEndpointCapacity(
	reporter flowcontrol.EndpointCapacityReporter,
	pool []fwkdl.Endpoint,
) (requests, tokens map[flowcontrol.CapacitySource]int64, ok bool) {
	defer func() {
		if r := recover(); r != nil {
			p.recordCyclePolicyPanic(r, panicBitCapacity, contracts.SaturationDetectorExtensionPoint, p.saturationDetector)
		}
	}()
	requests, tokens = reporter.EndpointCapacity(pool)
	p.panickedPolicies &^= panicBitCapacity
	return requests, tokens, true
}

func (p *Processor) callComputeLimit(
	ctx context.Context,
	saturation float64,
	priorities []int,
	ceilings []float64,
) (ok bool) {
	defer func() {
		if r := recover(); r != nil {
			p.recordCyclePolicyPanic(r, panicBitUsageLimit, usageLimitPolicyExtensionPoint, p.usageLimitPolicy)
		}
	}()
	p.usageLimitPolicy.ComputeLimit(ctx, saturation, priorities, ceilings)
	p.panickedPolicies &^= panicBitUsageLimit
	return true
}

func (p *Processor) callBandRank(
	ctx context.Context,
	params flowcontrol.BandSelectionParameters,
	order []int,
) (ok bool) {
	defer func() {
		if r := recover(); r != nil {
			p.recordCyclePolicyPanic(r, panicBitBandRank, bandSelectionPolicyExtensionPoint, p.bandSelectionPolicy)
		}
	}()
	p.bandSelectionPolicy.Rank(ctx, params, order)
	p.panickedPolicies &^= panicBitBandRank
	return true
}

func (p *Processor) callBandRecordDispatch(ctx context.Context, priority int) {
	defer func() {
		if r := recover(); r != nil {
			p.recordCyclePolicyPanic(r, panicBitBandRecord, bandSelectionPolicyExtensionPoint, p.bandSelectionPolicy)
		}
	}()
	p.bandSelectionPolicy.RecordDispatch(ctx, priority)
	p.panickedPolicies &^= panicBitBandRecord
}

func (p *Processor) callFairnessPick(
	ctx context.Context,
	policy flowcontrol.FairnessPolicy,
	flowGroup flowcontrol.PriorityBandAccessor,
) (queue flowcontrol.FlowQueueAccessor, err error) {
	defer func() {
		if r := recover(); r != nil {
			name := policy.TypedName()
			priority := flowGroup.Priority()
			metrics.RecordPluginPanic(contracts.FairnessPolicyExtensionPoint, name.Type, name.Name)
			if p.fairnessPanicked == nil {
				p.fairnessPanicked = make(map[int]struct{})
			}
			if _, seen := p.fairnessPanicked[priority]; !seen {
				p.fairnessPanicked[priority] = struct{}{}
				logPolicyPanic(p.logger, r, contracts.FairnessPolicyExtensionPoint, name)
			}
			queue = nil
			err = errFairnessPolicyPanicked
		}
	}()
	queue, err = policy.Pick(ctx, flowGroup)
	if len(p.fairnessPanicked) > 0 {
		delete(p.fairnessPanicked, flowGroup.Priority())
	}
	return queue, err
}

func (p *Processor) callReserveDispatch(
	tracker flowcontrol.DispatchReservationTracker,
	requestID string,
) (reserved, ok bool) {
	defer func() {
		if r := recover(); r != nil {
			p.recordRequestPolicyPanic(r, contracts.SaturationDetectorExtensionPoint, p.saturationDetector)
		}
	}()
	return tracker.ReserveDispatch(requestID), true
}

func (p *Processor) callReleaseDispatch(tracker flowcontrol.DispatchReservationTracker, requestID string) {
	CallReleaseDispatch(p.logger, p.saturationDetector, tracker, requestID)
}

// CallReleaseDispatch invokes ReleaseDispatch and recovers panics, logging the
// stack and incrementing plugin_panics_total.
func CallReleaseDispatch(
	logger logr.Logger,
	detector flowcontrol.SaturationDetector,
	tracker flowcontrol.DispatchReservationTracker,
	requestID string,
) {
	defer func() {
		if r := recover(); r != nil {
			name := detector.TypedName()
			metrics.RecordPluginPanic(contracts.SaturationDetectorExtensionPoint, name.Type, name.Name)
			logPolicyPanic(logger, r, contracts.SaturationDetectorExtensionPoint, name)
		}
	}()
	tracker.ReleaseDispatch(requestID)
}
