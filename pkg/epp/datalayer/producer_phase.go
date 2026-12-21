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
	"slices"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

// ResolveDataProducerPhases assigns every DataProducer among plugins to a
// phase and returns the phases keyed by plugin name. A producer listed in
// explicit keeps that phase.
//
// Any other producer runs in DataProducerPhaseRequestHandling when it writes a
// key at its DataProducer extension point that a screener reads at Screen, or
// that a RequestHandling producer reads at its own Produce, directly or
// through other producers. It runs in DataProducerPhaseScheduling otherwise.
//
// Both sides are read per extension point, so a key a producer writes only in
// PreRequest, or that a consumer reads only in PreRequest, leaves the producer
// where it is. PreRequest runs after scheduling, so nothing it exchanges can
// require a producer to run before the screeners.
//
// An explicit DataProducerPhaseScheduling is never overridden; a screener that
// consumes such a producer's key fails ValidateAndOrderDataDependencies.
func ResolveDataProducerPhases(plugins []plugin.Plugin, explicit map[string]fwkrh.DataProducerPhase) map[string]fwkrh.DataProducerPhase {
	resolved := make(map[string]keyExtensionPoints, len(plugins))
	for _, p := range plugins {
		// A declaration this rejects is reported by
		// ValidateAndOrderDataDependencies, which names the plugin and the key.
		// Resolving what it can here keeps phase assignment from depending on
		// the order the two run in.
		points, err := resolveKeyExtensionPoints(p)
		if err != nil {
			points = keyExtensionPoints{
				produces:    map[plugin.DataKey][]string{},
				consumes:    map[plugin.DataKey][]string{},
				implemented: implementedExtensionPoints(p),
			}
		}
		resolved[p.TypedName().String()] = points
	}

	// Producers of each key, by the key they write at their Produce hook. A key
	// a producer writes from another hook cannot be what makes it run early.
	producersByProducedKey := map[plugin.DataKey][]fwkrh.DataProducer{}
	var producers []fwkrh.DataProducer
	for _, p := range plugins {
		producer, ok := p.(fwkrh.DataProducer)
		if !ok {
			continue
		}
		producers = append(producers, producer)
		produces := resolved[p.TypedName().String()].produces
		for key, points := range produces {
			if slices.Contains(points, fwkrh.DataProducerExtensionPoint) {
				producersByProducedKey[key] = append(producersByProducedKey[key], producer)
			}
		}
	}

	phases := make(map[string]fwkrh.DataProducerPhase, len(producers))
	for _, producer := range producers {
		if phase, ok := explicit[producer.TypedName().Name]; ok {
			phases[producer.TypedName().Name] = phase
		}
	}

	// A pending entry is a consumer whose reads at readAt can pull a producer
	// into the RequestHandling phase.
	type pending struct {
		plugin plugin.Plugin
		readAt string
	}
	var queue []pending
	for _, p := range plugins {
		if _, ok := p.(fwkrh.Screener); ok {
			queue = append(queue, pending{plugin: p, readAt: fwkrh.ScreenerExtensionPoint})
		}
	}
	for _, producer := range producers {
		if phases[producer.TypedName().Name] == fwkrh.DataProducerPhaseRequestHandling {
			queue = append(queue, pending{plugin: producer, readAt: fwkrh.DataProducerExtensionPoint})
		}
	}
	for len(queue) > 0 {
		next := queue[len(queue)-1]
		queue = queue[:len(queue)-1]
		if _, ok := next.plugin.(plugin.ConsumerPlugin); !ok {
			continue
		}
		for key, points := range resolved[next.plugin.TypedName().String()].consumes {
			if !slices.Contains(points, next.readAt) {
				continue
			}
			for _, producer := range producersByProducedKey[key] {
				name := producer.TypedName().Name
				if _, assigned := phases[name]; assigned {
					continue
				}
				phases[name] = fwkrh.DataProducerPhaseRequestHandling
				queue = append(queue, pending{plugin: producer, readAt: fwkrh.DataProducerExtensionPoint})
			}
		}
	}

	for _, producer := range producers {
		if _, assigned := phases[producer.TypedName().Name]; !assigned {
			phases[producer.TypedName().Name] = fwkrh.DataProducerPhaseScheduling
		}
	}
	return phases
}
