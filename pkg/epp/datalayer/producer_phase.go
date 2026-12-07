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

package datalayer

import (
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

// ResolveDataProducerPhases assigns every DataProducer among plugins to a
// phase and returns the phases keyed by plugin name. A producer listed in
// explicit keeps that phase.
//
// Any other producer runs in DataProducerPhasePreAdmission when a plugin of the
// flow control layer, or a producer already in that phase, consumes a key it
// produces, Required or Optional, directly or through other producers; in
// DataProducerPhaseRequestHandling when a screener or a RequestHandling
// producer consumes such a key; and in DataProducerPhaseScheduling otherwise. A
// producer reached from both gets the earlier phase.
//
// A producer that also implements RequestHeaderProcessor is never promoted to
// DataProducerPhasePreAdmission: RequestHeader runs ahead of the phase and
// already publishes its attributes before flow control.
//
// An explicit phase is never overridden; a consumer that then reads the
// producer's key too early fails ValidateAndOrderDataDependencies.
func ResolveDataProducerPhases(plugins []plugin.Plugin, explicit map[string]fwkrh.DataProducerPhase) map[string]fwkrh.DataProducerPhase {
	producersByKey := map[plugin.DataKey][]fwkrh.DataProducer{}
	var producers []fwkrh.DataProducer
	for _, p := range plugins {
		producer, ok := p.(fwkrh.DataProducer)
		if !ok {
			continue
		}
		producers = append(producers, producer)
		for key := range producer.Produces() {
			producersByKey[key] = append(producersByKey[key], producer)
		}
	}

	phases := make(map[string]fwkrh.DataProducerPhase, len(producers))
	for _, producer := range producers {
		if phase, ok := explicit[producer.TypedName().Name]; ok {
			phases[producer.TypedName().Name] = phase
		}
	}

	// Earliest phase first, so a producer whose key two phases consume is
	// assigned to the one that runs sooner.
	promoteProducers(plugins, producers, producersByKey, phases, fwkrh.DataProducerPhasePreAdmission)
	promoteProducers(plugins, producers, producersByKey, phases, fwkrh.DataProducerPhaseRequestHandling)

	for _, producer := range producers {
		if _, assigned := phases[producer.TypedName().Name]; !assigned {
			phases[producer.TypedName().Name] = fwkrh.DataProducerPhaseScheduling
		}
	}
	return phases
}

// promoteProducers assigns phase to every producer, still without one, whose
// key a plugin running in phase consumes directly or through other producers.
func promoteProducers(plugins []plugin.Plugin, producers []fwkrh.DataProducer,
	producersByKey map[plugin.DataKey][]fwkrh.DataProducer,
	phases map[string]fwkrh.DataProducerPhase, phase fwkrh.DataProducerPhase) {
	var pending []plugin.Plugin
	for _, p := range plugins {
		if consumesBefore(p, phase) {
			pending = append(pending, p)
		}
	}
	for _, producer := range producers {
		if phases[producer.TypedName().Name] == phase {
			pending = append(pending, producer)
		}
	}
	for len(pending) > 0 {
		next := pending[len(pending)-1]
		pending = pending[:len(pending)-1]
		consumer, ok := next.(plugin.ConsumerPlugin)
		if !ok {
			continue
		}
		deps := consumer.Consumes()
		for _, keys := range []map[plugin.DataKey]any{deps.Required, deps.Optional} {
			for key := range keys {
				for _, producer := range producersByKey[key] {
					name := producer.TypedName().Name
					if _, assigned := phases[name]; assigned {
						continue
					}
					if !promotable(producer, phase) {
						continue
					}
					phases[name] = phase
					pending = append(pending, producer)
				}
			}
		}
	}
}

// consumesBefore reports whether a plugin reads its data in the stage that
// phase feeds, which makes it a seed for promoting the producers it consumes.
// The two interfaces named for DataProducerPhasePreAdmission are the ones
// pluginToLayerExecutionOrder places in FlowControlLayer.
func consumesBefore(p plugin.Plugin, phase fwkrh.DataProducerPhase) bool {
	switch phase {
	case fwkrh.DataProducerPhasePreAdmission:
		if _, ok := p.(fwkfc.FairnessPolicy); ok {
			return true
		}
		_, ok := p.(fwkfc.OrderingPolicy)
		return ok
	case fwkrh.DataProducerPhaseRequestHandling:
		_, ok := p.(fwkrh.Screener)
		return ok
	default:
		return false
	}
}

// promotable reports whether a producer may be moved into phase.
func promotable(producer fwkrh.DataProducer, phase fwkrh.DataProducerPhase) bool {
	if phase != fwkrh.DataProducerPhasePreAdmission {
		return true
	}
	_, isHeaderProcessor := producer.(fwkrh.RequestHeaderProcessor)
	return !isHeaderProcessor
}
