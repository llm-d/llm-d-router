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

// Dependencies are declared per (plugin, extension point) rather than per
// plugin. A plugin that implements several extension points writes and reads
// different keys from each, at different points of the request lifecycle, so
// one node per plugin collapses stages that the ordering, the phase promotion
// and the runtime scope all have to tell apart.

package datalayer

import (
	"fmt"
	"slices"
	"strings"

	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// Stages of one request, in execution order. A dependency is valid when the
// producing stage is not after the consuming stage.
const (
	extractorStage = iota
	requestHeaderStage
	flowControlStage
	requestHandlingProducerStage
	screenerStage
	schedulingProducerStage
	admissionStage
	schedulingStage
	preRequestStage
	responseReceivedStage
	responseStreamingStage
	responseCompleteStage

	// unknownStage is the stage of a plugin that implements no extension point
	// this package knows. It sorts before every other stage, as an extractor
	// does, so an unrecognized plugin does not invalidate a dependency.
	unknownStage = -1
)

// extractorExtensionPoint names the background extraction an Extractor
// performs, outside the request path and ahead of every request-path extension
// point. No plugin declares it: it is the answer for a plugin that implements
// no extension point this package knows.
const extractorExtensionPoint = "Extractor"

// extensionPointStages maps each declarable extension point to its stage.
// DataProducer is absent: its stage depends on the phase the producer resolved
// to, which stageOf reads from the resolved phases.
var extensionPointStages = map[string]int{
	extractorExtensionPoint:                         extractorStage,
	fwkrh.RequestHeaderExtensionPoint:               requestHeaderStage,
	fwkfc.FlowControlExtensionPoint:                 flowControlStage,
	fwkrh.RequestHandlingDataProducerExtensionPoint: requestHandlingProducerStage,
	fwkrh.ScreenerExtensionPoint:                    screenerStage,
	fwkrh.AdmissionExtensionPoint:                   admissionStage,
	fwksched.ProfilePickerExtensionPoint:            schedulingStage,
	fwksched.FilterExtensionPoint:                   schedulingStage,
	fwksched.ScorerExtensionPoint:                   schedulingStage,
	fwksched.PickerExtensionPoint:                   schedulingStage,
	fwksched.ProcessProfilesResultsExtensionPoint:   schedulingStage,
	fwkrh.PreRequestExtensionPoint:                  preRequestStage,
	fwkrh.ResponseReceivedExtensionPoint:            responseReceivedStage,
	fwkrh.ResponseStreamingExtensionPoint:           responseStreamingStage,
	fwkrh.ResponseCompleteExtensionPoint:            responseCompleteStage,
}

// orderingExtensionPoint returns the extension point whose order a plugin list
// takes. ResponseComplete and ResponseStreaming share one list in the
// request-handling Config, so one answer covers both; every other extension
// point orders its own list.
func orderingExtensionPoint(extensionPoint string) string {
	if extensionPoint == fwkrh.ResponseCompleteExtensionPoint {
		return fwkrh.ResponseStreamingExtensionPoint
	}
	return extensionPoint
}

// responseExtensionPoints are the extension points whose plugins stay stably
// sorted. Which direction a response dependency runs in is undecided: a
// producer there may release state that a consumer read earlier in the
// request, so an edge does not say which of the two goes first. Their stages
// are still checked and their scope is still confined; only the ordering is
// withheld. Keyed by the ordering extension point, so ResponseComplete is
// covered through the list it shares with ResponseStreaming.
var responseExtensionPoints = map[string]struct{}{
	fwkrh.ResponseReceivedExtensionPoint:  {},
	fwkrh.ResponseStreamingExtensionPoint: {},
}

// knownExtensionPoint reports whether name is an extension point a plugin may
// declare.
func knownExtensionPoint(name string) bool {
	if name == fwkrh.DataProducerExtensionPoint {
		return true
	}
	_, ok := extensionPointStages[name]
	return ok
}

// stageOf returns the stage of an extension point. A DataProducer's stage
// follows the phase its plugin resolved to, so the same declaration describes a
// producer that runs before screeners and one that runs after them.
func stageOf(extensionPoint, pluginName string, producerPhases map[string]fwkrh.DataProducerPhase) int {
	if extensionPoint == fwkrh.DataProducerExtensionPoint {
		if producerPhases[pluginName] == fwkrh.DataProducerPhaseRequestHandling {
			return requestHandlingProducerStage
		}
		return schedulingProducerStage
	}
	if stage, ok := extensionPointStages[extensionPoint]; ok {
		return stage
	}
	return unknownStage
}

// earliestStage returns the stage of the first extension point to run among
// those given, and unknownStage for none.
func earliestStage(extensionPoints []string, pluginName string, producerPhases map[string]fwkrh.DataProducerPhase) int {
	earliest := unknownStage
	for i, ep := range extensionPoints {
		stage := stageOf(ep, pluginName, producerPhases)
		if i == 0 || stage < earliest {
			earliest = stage
		}
	}
	return earliest
}

// implementedExtensionPoints returns the extension points p implements, in
// stage order. A plugin that implements none is treated as an extractor: it
// reaches endpoint attributes outside the request path, ahead of every
// extension point that could read them.
//
// A DataProducer reports DataProducerExtensionPoint whichever phase it runs in,
// so one declaration covers both; stageOf resolves the phase.
func implementedExtensionPoints(p plugin.Plugin) []string {
	var points []string
	if _, ok := p.(fwkrh.RequestHeaderProcessor); ok {
		points = append(points, fwkrh.RequestHeaderExtensionPoint)
	}
	if _, ok := p.(fwkfc.FairnessPolicy); ok {
		points = append(points, fwkfc.FlowControlExtensionPoint)
	} else if _, ok := p.(fwkfc.OrderingPolicy); ok {
		points = append(points, fwkfc.FlowControlExtensionPoint)
	}
	if _, ok := p.(fwkrh.DataProducer); ok {
		points = append(points, fwkrh.DataProducerExtensionPoint)
	}
	if _, ok := p.(fwkrh.Screener); ok {
		points = append(points, fwkrh.ScreenerExtensionPoint)
	}
	if _, ok := p.(fwkrh.Admitter); ok {
		points = append(points, fwkrh.AdmissionExtensionPoint)
	}
	if _, ok := p.(fwksched.ProfileHandler); ok {
		points = append(points, fwksched.ProfilePickerExtensionPoint, fwksched.ProcessProfilesResultsExtensionPoint)
	}
	if _, ok := p.(fwksched.Filter); ok {
		points = append(points, fwksched.FilterExtensionPoint)
	}
	if _, ok := p.(fwksched.Scorer); ok {
		points = append(points, fwksched.ScorerExtensionPoint)
	}
	if _, ok := p.(fwksched.Picker); ok {
		points = append(points, fwksched.PickerExtensionPoint)
	}
	if _, ok := p.(fwkrh.PreRequest); ok {
		points = append(points, fwkrh.PreRequestExtensionPoint)
	}
	if _, ok := p.(fwkrh.ResponseHeaderProcessor); ok {
		points = append(points, fwkrh.ResponseReceivedExtensionPoint)
	}
	if _, ok := p.(fwkrh.ResponseBodyProcessor); ok {
		// The capability is the method's answer, not the interface: a processor
		// that implements it and returns false still runs on every chunk.
		if eos, ok := p.(fwkrh.ResponseBodyEndOfStreamOnly); ok && eos.ResponseBodyEndOfStreamOnly() {
			points = append(points, fwkrh.ResponseCompleteExtensionPoint)
		} else {
			points = append(points, fwkrh.ResponseStreamingExtensionPoint)
		}
	}
	if len(points) == 0 {
		return []string{extractorExtensionPoint}
	}
	return points
}

// declaredExtensionPoints resolves the extension points of one declared key.
// An explicit declaration is used as written; an empty one resolves to every
// extension point the plugin implements, which is its sole one for a
// single-hook plugin.
func declaredExtensionPoints(declared, implemented []string) []string {
	if len(declared) > 0 {
		return declared
	}
	return implemented
}

// validateDeclaredExtensionPoints rejects a declaration naming an extension
// point that does not exist or that the plugin does not implement. Both are
// wiring mistakes that would otherwise resolve to a stage the plugin never
// reaches, silently relaxing the ordering the declaration was meant to state.
func validateDeclaredExtensionPoints(typedName plugin.TypedName, key plugin.DataKey, kind string,
	declared, implemented []string) error {
	for _, ep := range declared {
		if !knownExtensionPoint(ep) {
			return fmt.Errorf("plugin %q declares %s data key %q at unknown extension point %q",
				typedName.String(), kind, key.String(), ep)
		}
		if !slices.Contains(implemented, ep) {
			return fmt.Errorf("plugin %q declares %s data key %q at extension point %q, which it does not implement (implements %v)",
				typedName.String(), kind, key.String(), ep, implemented)
		}
	}
	return nil
}

// keyExtensionPoints holds, per data key, the extension points that write or
// read it, resolved from the declaration and the plugin's implemented hooks.
type keyExtensionPoints struct {
	produces map[plugin.DataKey][]string
	consumes map[plugin.DataKey][]string
	// implemented is every extension point the plugin implements, in stage
	// order, whatever its keys declare.
	implemented []string
}

// sortedDataKeys returns the keys of declarations in name order. Map iteration
// order is random, so a plugin carrying two invalid declarations would
// otherwise report either of them.
func sortedDataKeys(declarations map[plugin.DataKey]any) []plugin.DataKey {
	keys := make([]plugin.DataKey, 0, len(declarations))
	for key := range declarations {
		keys = append(keys, key)
	}
	slices.SortFunc(keys, func(a, b plugin.DataKey) int { return strings.Compare(a.String(), b.String()) })
	return keys
}

// resolveKeyExtensionPoints resolves the extension points of every key a
// plugin declares, and validates the explicit declarations. Required is
// resolved before Optional, and each in key order, so the same declaration is
// reported every run.
func resolveKeyExtensionPoints(p plugin.Plugin) (keyExtensionPoints, error) {
	implemented := implementedExtensionPoints(p)
	resolved := keyExtensionPoints{
		produces:    map[plugin.DataKey][]string{},
		consumes:    map[plugin.DataKey][]string{},
		implemented: implemented,
	}
	typedName := p.TypedName()

	if producer, ok := p.(plugin.ProducerPlugin); ok {
		produces := producer.Produces()
		for _, key := range sortedDataKeys(produces) {
			declared := plugin.DataExtensionPoints(produces[key])
			if err := validateDeclaredExtensionPoints(typedName, key, "produced", declared, implemented); err != nil {
				return keyExtensionPoints{}, err
			}
			resolved.produces[key] = declaredExtensionPoints(declared, implemented)
		}
	}
	if consumer, ok := p.(plugin.ConsumerPlugin); ok {
		deps := consumer.Consumes()
		for _, keys := range []map[plugin.DataKey]any{deps.Required, deps.Optional} {
			for _, key := range sortedDataKeys(keys) {
				declared := plugin.DataExtensionPoints(keys[key])
				if err := validateDeclaredExtensionPoints(typedName, key, "consumed", declared, implemented); err != nil {
					return keyExtensionPoints{}, err
				}
				// A key declared both Required and Optional is read where
				// Required says: the Optional declaration is still validated,
				// and adds nothing over the read that already has to happen.
				if _, resolvedAlready := resolved.consumes[key]; resolvedAlready {
					continue
				}
				resolved.consumes[key] = declaredExtensionPoints(declared, implemented)
			}
		}
	}
	return resolved, nil
}
