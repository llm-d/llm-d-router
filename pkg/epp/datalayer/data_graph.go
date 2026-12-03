/*
Copyright 2025 The Kubernetes Authors.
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
	"context"
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"

	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/util"
)

// ValidateOption configures ValidateAndOrderDataDependencies.
type ValidateOption func(*validateOptions)

type validateOptions struct {
	producerPhases map[string]fwkrh.DataProducerPhase
}

// WithDataProducerPhases places each DataProducer, keyed by plugin name, in
// its phase. A DataProducer absent from phases runs in
// DataProducerPhaseScheduling.
func WithDataProducerPhases(phases map[string]fwkrh.DataProducerPhase) ValidateOption {
	return func(o *validateOptions) {
		o.producerPhases = phases
	}
}

// ValidateAndOrderDataDependencies validates that the data dependencies among the given plugins are acyclic
// and returns a topologically sorted order of plugin names based on their data dependencies.
// Further, it validates that the plugins are ordered in a way that respects the layer execution order.
func ValidateAndOrderDataDependencies(plugins []plugin.Plugin, opts ...ValidateOption) ([]string, error) {
	var options validateOptions
	for _, opt := range opts {
		opt(&options)
	}
	pluginMap := make(map[string]plugin.Plugin)
	for _, p := range plugins {
		pluginMap[p.TypedName().String()] = p
	}
	producers := make(map[string]plugin.ProducerPlugin)
	consumers := make(map[string]plugin.ConsumerPlugin)
	for name, p := range pluginMap {
		if producer, ok := p.(plugin.ProducerPlugin); ok {
			producers[name] = producer
		}
		if consumer, ok := p.(plugin.ConsumerPlugin); ok {
			consumers[name] = consumer
		}
	}
	// Build the attribute registry from producer declarations, then check
	// every consumer against it. This is the value-safety complement to PR
	// 2190's key-safety: it catches typos in consumed DataKeys and value-
	// type mismatches between producer and consumer declarations before
	// the DAG is built. Run before buildDAG so its errors surface first.
	reg, err := fwkdl.BuildRegistry(plugins)
	if err != nil {
		return nil, err
	}
	for _, consumer := range consumers {
		if err := reg.ValidateConsumer(consumer); err != nil {
			return nil, err
		}
	}
	if err := validatePreAdmissionProducers(plugins, options.producerPhases); err != nil {
		return nil, err
	}
	dag, err := buildDAG(producers, consumers, options.producerPhases)
	if err != nil {
		return nil, err
	}
	// Topologically sort the DAG to determine the order of plugin execution.
	pluginNames, err := util.TopologicalSort(dag)
	if err != nil {
		return nil, err
	}

	return pluginNames, nil
}

// preAdmissionDeniedKeys hold the priority and tenant that flow control uses.
// The Director copies them onto the request from the attributes a
// RequestHeaderProcessor produced, before a DataProducerPhasePreAdmission
// producer runs, so a value such a producer published under one of them would
// never be read. The resolved band arrives the same way, from a plugin that is
// not a DataProducer.
var preAdmissionDeniedKeys = []plugin.DataKey{fwkrh.PriorityKey, fwkrh.TenantKey}

// validatePreAdmissionProducers rejects a producer resolved into
// DataProducerPhasePreAdmission that has not opted into the phase, that also
// processes request headers, or that declares a key the phase cannot honor.
func validatePreAdmissionProducers(plugins []plugin.Plugin, phases map[string]fwkrh.DataProducerPhase) error {
	for _, p := range plugins {
		producer, ok := p.(fwkrh.DataProducer)
		if !ok || phases[producer.TypedName().Name] != fwkrh.DataProducerPhasePreAdmission {
			continue
		}
		// pluginToLayerExecutionOrder places a RequestHeaderProcessor in
		// RequestHeaderLayer whatever its phase, so the DAG would let another
		// RequestHeaderProcessor consume a key this one writes a phase later.
		// ResolveDataProducerPhases never promotes such a producer here, which
		// leaves an explicitly configured phase as the only way in.
		if _, ok := producer.(fwkrh.RequestHeaderProcessor); ok {
			return fmt.Errorf("%w: DataProducer %s; either drop the %s phase from its configuration entry and keep publishing from RequestHeader, which already runs before flow control, or drop RequestHeader and publish only from Produce",
				ErrPreAdmissionHeaderProducer, producer.TypedName().String(), fwkrh.DataProducerPhasePreAdmission)
		}
		capable, ok := producer.(fwkrh.PreAdmissionCapable)
		if !ok || !capable.SupportsPreAdmission() {
			return fmt.Errorf("%w: DataProducer %s", ErrPreAdmissionUnsupported, producer.TypedName().String())
		}
		for _, denied := range preAdmissionDeniedKeys {
			if _, ok := producer.Produces()[denied]; ok {
				return fmt.Errorf("%w: DataProducer %s produces %s", ErrPreAdmissionDeniedKey,
					producer.TypedName().String(), denied.String())
			}
		}
	}
	return nil
}

// CreateMissingDataProducers inspects the configured plugins, finds data keys
// that are consumed (Required) but not produced, and auto-instantiates the
// default DataProducer for each using nil parameters. Resolution is transitive:
// a producer created here may itself consume keys with registered defaults, so
// creation repeats until no required key is missing.
//
// Each round instantiates at least one default producer this call has not tried
// before, so the number of rounds is bounded by the number of distinct producers
// in defaultProducerRegistry. If a round resolves nothing while Required keys are
// still unproduced, the function returns ErrUnresolvedDataKeys naming those keys.
//
// Dependency cycles between the resulting plugins are rejected by
// ValidateAndOrderDataDependencies, which topologically sorts the full plugin set
// after this call. A cycle among default producers resolves here and fails there.
//
// defaultProducerRegistry maps a data key to its default producer type;
// factoryRegistry maps a plugin type to its factory function.
func CreateMissingDataProducers(ctx context.Context, defaultProducerRegistry map[string]string, factoryRegistry map[string]plugin.FactoryFunc, handle plugin.Handle) error {
	logger := log.FromContext(ctx)

	// Default producers this call has already instantiated. handle.Plugin() alone is
	// not a sufficient guard: a factory may register its plugin under a name other
	// than the registry type it was asked for, leaving the lookup below nil and the
	// same producer created on every round.
	attempted := make(map[string]bool)

	configured := handle.GetAllPlugins()
	defaulted := make(map[string]defaultedKey)

	for {
		producedKeys := producedKeySet(handle)

		// Build the set of keys that are consumed but not yet produced.
		missingKeys := make(map[string]string)
		for _, p := range handle.GetAllPlugins() {
			if consumer, ok := p.(plugin.ConsumerPlugin); ok {
				for key := range consumer.Consumes().Required {
					if !producedKeys[key.String()] {
						missingKeys[key.String()] = consumer.TypedName().Name
					}
				}
			}
		}
		if len(missingKeys) == 0 {
			break
		}

		created := 0
		for key, consumerName := range missingKeys {
			defaultProducerNameOrType, ok := defaultProducerRegistry[key]
			if !ok {
				return fmt.Errorf("%w %v, consumed by %v", ErrNoDefaultProducer, key, consumerName)
			}
			defaulted[key] = defaultedKey{producer: defaultProducerNameOrType, consumer: consumerName}
			if handle.Plugin(defaultProducerNameOrType) != nil || attempted[defaultProducerNameOrType] {
				// Already created. This can happen when a producer produces multiple data keys.
				continue
			}
			attempted[defaultProducerNameOrType] = true
			factory, ok := factoryRegistry[defaultProducerNameOrType]
			if !ok {
				return fmt.Errorf("factory not found for default producer: %v, this is required by datakey: %v, which is consumed by: %v", defaultProducerNameOrType, key, consumerName)
			}
			// pass nil params as this is default instantiation.
			plg, err := factory(defaultProducerNameOrType, nil, handle)
			if err != nil {
				return fmt.Errorf("failed to instantiate data producer %q: %w, this is required by datakey: %v, which is consumed by: %v", defaultProducerNameOrType, err, key, consumerName)
			}
			if _, ok := plg.(plugin.ProducerPlugin); !ok {
				return fmt.Errorf("auto-created default entry %q is not a ProducerPlugin, this is required by datakey: %v, which is consumed by: %v", defaultProducerNameOrType, key, consumerName)
			}
			handle.AddPlugin(plg.TypedName().Name, plg)
			logger.Info("auto-created default producer",
				"producer", plg.TypedName().String(),
				"dataKey", key,
				"consumer", consumerName)
			created++
		}
		// Nothing was created while required keys remain: every default still needed is
		// already registered or was tried earlier in this call, so further rounds would
		// repeat this one.
		if created == 0 {
			unresolved := make([]string, 0, len(missingKeys))
			for key, consumerName := range missingKeys {
				unresolved = append(unresolved, fmt.Sprintf("%v (required by %v, default producer %q)",
					key, consumerName, defaultProducerRegistry[key]))
			}
			slices.Sort(unresolved) // map iteration order is random; keep the message stable
			return fmt.Errorf("%w: %v", ErrUnresolvedDataKeys, strings.Join(unresolved, "; "))
		}
	}

	// Warn about optional keys that still lack a producer — no error.
	producedKeys := producedKeySet(handle)
	for _, p := range handle.GetAllPlugins() {
		if consumer, ok := p.(plugin.ConsumerPlugin); ok {
			for key := range consumer.Consumes().Optional {
				if !producedKeys[key.String()] {
					logger.Info("Warning: optional data key has no producer, plugin will use fallback",
						"plugin", p.TypedName().Name, "dataKey", key.String())
				}
			}
		}
	}

	// Warn about configured producers whose key no other plugin reads while a consumer of
	// the same data type reads an auto-created default. A default key's producer name is
	// its registry type, so the configured key with that producer name equals the default
	// key only when the data types match.
	for _, p := range configured {
		producer, ok := p.(plugin.ProducerPlugin)
		if !ok {
			continue
		}
		for key := range producer.Produces() {
			if consumedByOther(handle, p, key) {
				continue
			}
			for defaultKey, d := range defaulted {
				if key.WithNonEmptyProducerName(d.producer).String() == defaultKey {
					logger.Info("Warning: configured producer's data key has no consumer, a consumer of the same data type reads an auto-created default producer",
						"producer", p.TypedName().String(), "dataKey", key.String(),
						"defaultProducer", d.producer, "consumer", d.consumer)
				}
			}
		}
	}

	return nil
}

// defaultedKey records the default producer that serves a missing data key and a consumer of that key.
type defaultedKey struct {
	producer string
	consumer string
}

// consumedByOther reports whether a plugin other than p declares key as Required or Optional.
func consumedByOther(handle plugin.Handle, p plugin.Plugin, key plugin.DataKey) bool {
	for _, other := range handle.GetAllPlugins() {
		if other.TypedName() == p.TypedName() {
			continue
		}
		if consumer, ok := other.(plugin.ConsumerPlugin); ok {
			deps := consumer.Consumes()
			if _, ok := deps.Required[key]; ok {
				return true
			}
			if _, ok := deps.Optional[key]; ok {
				return true
			}
		}
	}
	return false
}

// producedKeySet returns the set of data-key strings produced by the plugins
// currently registered on the handle.
func producedKeySet(handle plugin.Handle) map[string]bool {
	producedKeys := make(map[string]bool)
	for _, p := range handle.GetAllPlugins() {
		if producer, ok := p.(plugin.ProducerPlugin); ok {
			for key := range producer.Produces() {
				producedKeys[key.String()] = true
			}
		}
	}
	return producedKeys
}

// Define constants for layer execution order. Lower value means earlier execution.
const (
	// RequestHeaderLayer holds RequestHeaderProcessors, which run after request
	// assembly and before flow control admission.
	RequestHeaderLayer = 0
	// PreAdmissionProducerLayer holds DataProducers in DataProducerPhasePreAdmission,
	// which run after RequestHeaderProcessors and before flow control admission.
	PreAdmissionProducerLayer = 1
	FlowControlLayer          = 2
	// RequestHandlingProducerLayer holds DataProducers in DataProducerPhaseRequestHandling.
	RequestHandlingProducerLayer = 3
	// ScreenerLayer holds screeners, which run between the RequestHandling and
	// Scheduling DataProducer phases.
	ScreenerLayer       = 4
	RequestControlLayer = 5
	SchedulingLayer     = 6
	DefaultLayer        = -1 // For plugins that don't fit into a known layer
)

func pluginToLayerExecutionOrder(plugin plugin.Plugin, producerPhases map[string]fwkrh.DataProducerPhase) int {
	// A RequestHeaderProcessor publishes its attributes before flow control,
	// ahead of any later extension point it also implements.
	if _, ok := plugin.(fwkrh.RequestHeaderProcessor); ok {
		return RequestHeaderLayer
	}

	// Flow control plugins
	if _, ok := plugin.(fwkfc.FairnessPolicy); ok {
		return FlowControlLayer
	}
	if _, ok := plugin.(fwkfc.OrderingPolicy); ok {
		return FlowControlLayer
	}

	// Request control plugins
	if _, ok := plugin.(fwkrh.DataProducer); ok {
		switch producerPhases[plugin.TypedName().Name] {
		case fwkrh.DataProducerPhasePreAdmission:
			return PreAdmissionProducerLayer
		case fwkrh.DataProducerPhaseRequestHandling:
			return RequestHandlingProducerLayer
		}
		return RequestControlLayer
	}
	// A screener reads data in Screen, ahead of any other request control
	// extension point it implements.
	if _, ok := plugin.(fwkrh.Screener); ok {
		return ScreenerLayer
	}
	if _, ok := plugin.(fwkrh.Admitter); ok {
		return RequestControlLayer
	}
	if _, ok := plugin.(fwkrh.PreRequest); ok {
		return RequestControlLayer
	}
	if _, ok := plugin.(fwkrh.ResponseHeaderProcessor); ok {
		return RequestControlLayer
	}

	// Scheduling plugins
	if _, ok := plugin.(fwksched.ProfileHandler); ok {
		return SchedulingLayer
	}
	if _, ok := plugin.(fwksched.Filter); ok {
		return SchedulingLayer
	}
	if _, ok := plugin.(fwksched.Scorer); ok {
		return SchedulingLayer
	}
	if _, ok := plugin.(fwksched.Picker); ok {
		return SchedulingLayer
	}

	// If the plugin doesn't match any known layer, return -1.
	return DefaultLayer
}

// buildDAG builds a dependency graph among data preparation plugins based on their
// produced and consumed data keys.
func buildDAG(producers map[string]plugin.ProducerPlugin, consumers map[string]plugin.ConsumerPlugin,
	producerPhases map[string]fwkrh.DataProducerPhase) (map[string][]string, error) {
	dag := make(map[string][]string)
	// Create dependency graph as a DAG.
	for _, producer := range producers {
		dag[producer.TypedName().String()] = []string{}
	}
	for _, consumer := range consumers {
		dag[consumer.TypedName().String()] = []string{}
	}
	for pName, producer := range producers {
		for cName, consumer := range consumers {
			if pName == cName {
				continue
			}
			dependencies := consumer.Consumes()
			if producer.Produces() != nil {
				for producedKey, producedData := range producer.Produces() {
					consumedData, ok := dependencies.Required[producedKey]
					if !ok {
						consumedData, ok = dependencies.Optional[producedKey]
					}
					if ok {
						// Check types are same. A nil witness declares no type, matching the
						// datalayer Registry, so a consumer that accepts several value types
						// (e.g. any string kind) can still depend on a typed producer.
						producedType := plugin.UnwrapDataType(producedData)
						consumedType := plugin.UnwrapDataType(consumedData)
						if producedType != nil && consumedType != nil && reflect.TypeOf(producedType) != reflect.TypeOf(consumedType) {
							return nil, errors.New("data type mismatch between produced and consumed data for key: " + producedKey.String())
						}
						producerLayer := pluginToLayerExecutionOrder(producer, producerPhases)
						consumerLayer := pluginToLayerExecutionOrder(consumer, producerPhases)
						if producerLayer > consumerLayer {
							msg := "invalid plugin layer execution order: producer " + pName + " needs to be executed before consumer " + cName
							if _, ok := producer.(fwkrh.DataProducer); ok {
								switch consumerLayer {
								case PreAdmissionProducerLayer, FlowControlLayer:
									msg += "; run the producer in the " + string(fwkrh.DataProducerPhasePreAdmission) + " phase"
								case RequestHandlingProducerLayer, ScreenerLayer:
									msg += "; run the producer in the " + string(fwkrh.DataProducerPhaseRequestHandling) + " phase"
								}
							}
							return nil, errors.New(msg)
						}
						// Consumer depends on producer, so add an edge from consumer to producer.
						dag[cName] = append(dag[cName], pName)
						break
					}
				}
			}
		}
	}
	return dag, nil
}
