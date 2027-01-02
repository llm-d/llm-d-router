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
	"maps"
	"reflect"
	"slices"
	"strings"

	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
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
//
// The order covers every extension point at once. Prefer
// ValidateAndOrderByExtensionPoint, which orders each extension point's own
// plugin list and is what the request-handling Config is reordered from.
func ValidateAndOrderDataDependencies(plugins []plugin.Plugin, opts ...ValidateOption) ([]string, error) {
	graph, err := newDependencyGraph(plugins, opts...)
	if err != nil {
		return nil, err
	}
	// Topologically sort the DAG to determine the order of plugin execution.
	return graph.flatOrder()
}

// ValidateAndOrderByExtensionPoint validates the data dependencies among the
// given plugins and returns, per extension point, the order its plugins run
// in. A plugin appears in the order of every extension point, so one order can
// be applied to a list holding plugins that declare nothing.
//
// Each extension point is sorted over its own edges alone, so a producer runs
// before the consumers that read its keys at that extension point, and a key
// exchanged between two different hooks constrains neither order.
//
// ResponseReceived, ResponseStreaming and ResponseComplete are absent from the
// result. Their plugins stay stably sorted, by name, until the ordering
// direction of a response dependency is decided; their stages and their scope
// are checked either way.
func ValidateAndOrderByExtensionPoint(plugins []plugin.Plugin, opts ...ValidateOption) (map[string][]string, error) {
	graph, err := newDependencyGraph(plugins, opts...)
	if err != nil {
		return nil, err
	}

	byPoint := map[string][]dependencyEdge{}
	for _, edge := range graph.edges {
		if edge.extensionPoint == "" {
			continue // a cross-hook dependency constrains no single extension point
		}
		point := orderingExtensionPoint(edge.extensionPoint)
		byPoint[point] = append(byPoint[point], edge)
	}
	points := make([]string, 0, len(byPoint))
	for point := range byPoint {
		points = append(points, point)
	}
	slices.Sort(points) // map iteration order is random; report the same cycle every run

	orders := make(map[string][]string, len(byPoint))
	for _, point := range points {
		if _, isResponse := responseExtensionPoints[point]; isResponse {
			continue
		}
		order, err := graph.order(byPoint[point])
		if err != nil {
			return nil, fmt.Errorf("extension point %q: %w", point, err)
		}
		orders[point] = order
	}
	return orders, nil
}

// dependencyGraph is the validated dependency state of one plugin set.
type dependencyGraph struct {
	producers map[string]plugin.ProducerPlugin
	consumers map[string]plugin.ConsumerPlugin
	edges     []dependencyEdge
}

// flatOrder returns one order over the edges of every extension point.
func (g *dependencyGraph) flatOrder() ([]string, error) {
	return g.order(g.edges)
}

// order topologically sorts the given edges over every plugin of the graph.
func (g *dependencyGraph) order(edges []dependencyEdge) ([]string, error) {
	dag := newDAGNodes(g.producers, g.consumers)
	g.addEdges(dag, edges)
	return util.TopologicalSort(dag)
}

// addEdges adds one edge from each consumer to each producer it depends on.
func (g *dependencyGraph) addEdges(dag map[string][]string, edges []dependencyEdge) {
	for _, edge := range edges {
		if !slices.Contains(dag[edge.consumer], edge.producer) {
			dag[edge.consumer] = append(dag[edge.consumer], edge.producer)
		}
	}
}

// newDependencyGraph runs every startup check over the plugins and resolves
// their dependency edges.
func newDependencyGraph(plugins []plugin.Plugin, opts ...ValidateOption) (*dependencyGraph, error) {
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
	// the DAG is built. Run before the graph so its errors surface first.
	reg, err := fwkdl.BuildRegistry(plugins)
	if err != nil {
		return nil, err
	}
	for _, consumer := range consumers {
		if err := reg.ValidateConsumer(consumer); err != nil {
			return nil, err
		}
	}

	resolved, err := resolveAllKeyExtensionPoints(pluginMap)
	if err != nil {
		return nil, err
	}
	edges, err := buildDependencyEdges(producers, consumers, resolved, options.producerPhases)
	if err != nil {
		return nil, err
	}
	return &dependencyGraph{producers: producers, consumers: consumers, edges: edges}, nil
}

// resolveAllKeyExtensionPoints resolves each plugin's declarations, reporting
// the first plugin, by name, whose declaration names an extension point that
// does not exist or that it does not implement.
func resolveAllKeyExtensionPoints(pluginMap map[string]plugin.Plugin) (map[string]keyExtensionPoints, error) {
	names := make([]string, 0, len(pluginMap))
	for name := range pluginMap {
		names = append(names, name)
	}
	slices.Sort(names) // map iteration order is random; report the same plugin every run

	resolved := make(map[string]keyExtensionPoints, len(pluginMap))
	for _, name := range names {
		points, err := resolveKeyExtensionPoints(pluginMap[name])
		if err != nil {
			return nil, err
		}
		resolved[name] = points
	}
	return resolved, nil
}

// CreateMissingDataProducers inspects the configured plugins, finds data keys
// that are consumed (Required) but not produced, and auto-instantiates the
// default DataProducer for each with empty parameters. Resolution is transitive:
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

	type missingRequiredKey struct {
		key          plugin.DataKey
		consumerName string
	}

	for {
		producedKeys := producedKeySet(handle)

		// Build the set of keys that are consumed but not yet produced.
		missingKeys := make(map[string]missingRequiredKey)
		for _, p := range handle.GetAllPlugins() {
			if consumer, ok := p.(plugin.ConsumerPlugin); ok {
				for key := range consumer.Consumes().Required {
					if !producedKeys[key.String()] {
						missingKeys[key.String()] = missingRequiredKey{key: key, consumerName: consumer.TypedName().Name}
					}
				}
			}
		}
		if len(missingKeys) == 0 {
			break
		}

		created := 0
		for _, key := range slices.Sorted(maps.Keys(missingKeys)) {
			missing := missingKeys[key]
			consumerName := missing.consumerName
			defaultProducerNameOrType, ok := defaultProducerRegistry[key]
			if !ok {
				return fmt.Errorf("%w %v, consumed by %v%s", ErrNoDefaultProducer, key, consumerName,
					sameTypeProducerHint(handle, missing.key))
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
			// Pass an empty-object decoder for default instantiation.
			plg, err := factory(defaultProducerNameOrType, plugin.StrictDecoder(nil), handle)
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
			for key, missing := range missingKeys {
				unresolved = append(unresolved, fmt.Sprintf("%v (required by %v, default producer %q)",
					key, missing.consumerName, defaultProducerRegistry[key]))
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
					kv := []any{"plugin", p.TypedName().Name, "dataKey", key.String()}
					// A producer of the same data type under another name usually means the
					// consumer's producer name parameter is unset or names the wrong plugin.
					if producers := producersOfDataType(handle, key); len(producers) > 0 {
						kv = append(kv, "producersOfDataType", producers)
					}
					logger.Info("Warning: optional data key has no producer, plugin will use fallback", kv...)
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

// sameTypeProducerHint formats an error suffix naming registered producers
// that publish key's data type under their own plugin name.
func sameTypeProducerHint(handle plugin.Handle, key plugin.DataKey) string {
	producers := producersOfDataType(handle, key)
	if len(producers) == 0 {
		return ""
	}
	return "; registered producers of the same data type: " + strings.Join(producers, ", ")
}

// producersOfDataType returns, sorted, the registered producers that publish key's data
// type under their own plugin name.
func producersOfDataType(handle plugin.Handle, key plugin.DataKey) []string {
	var producers []string
	for _, p := range handle.GetAllPlugins() {
		producer, ok := p.(plugin.ProducerPlugin)
		if !ok {
			continue
		}
		if _, ok := producer.Produces()[key.WithNonEmptyProducerName(p.TypedName().Name)]; ok {
			producers = append(producers, p.TypedName().String())
		}
	}
	slices.Sort(producers)
	return producers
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

// Layers of plugin execution order, lower value meaning earlier execution.
//
// Deprecated: ordering is resolved per extension point from each plugin's own
// declarations, so nothing reads these. They may be removed after two minor
// releases.
const (
	// RequestHeaderLayer holds RequestHeaderProcessors, which run after request
	// assembly and before flow control admission.
	//
	// Deprecated: ordering no longer reads this.
	RequestHeaderLayer = 0
	// Deprecated: ordering no longer reads this.
	FlowControlLayer = 1
	// RequestHandlingProducerLayer holds DataProducers in DataProducerPhaseRequestHandling.
	//
	// Deprecated: ordering no longer reads this.
	RequestHandlingProducerLayer = 2
	// ScreenerLayer holds screeners, which run between the two DataProducer phases.
	//
	// Deprecated: ordering no longer reads this.
	ScreenerLayer = 3
	// Deprecated: ordering no longer reads this.
	RequestControlLayer = 4
	// Deprecated: ordering no longer reads this.
	SchedulingLayer = 5
	// DefaultLayer is for plugins that don't fit into a known layer.
	//
	// Deprecated: ordering no longer reads this.
	DefaultLayer = -1
)

// dependencyEdge is one resolved dependency between a producer and a consumer
// of the same data key. extensionPoint names the point both sides use, and is
// empty for a dependency whose two sides use different ones: that edge belongs
// to the flat order, which describes the whole request sequence, but to no
// single extension point's order.
type dependencyEdge struct {
	consumer       string
	producer       string
	extensionPoint string
}

// buildDependencyEdges validates every dependency among the plugins and returns
// its edges: one untagged edge per dependency, and one tagged with each
// extension point both sides use.
//
// A dependency is valid when the earliest stage that writes the key is not
// after the earliest stage that reads it. The untagged edge carries the
// dependency into the flat order, which describes the whole request sequence,
// so a key exchanged across two hooks still orders the pair there and a cycle
// across hooks is still reported. A tagged edge is added only where a producing
// and a consuming extension point coincide, so that same key does not order
// either hook's own plugin list.
func buildDependencyEdges(producers map[string]plugin.ProducerPlugin, consumers map[string]plugin.ConsumerPlugin,
	resolved map[string]keyExtensionPoints, producerPhases map[string]fwkrh.DataProducerPhase) ([]dependencyEdge, error) {
	producerNames := make([]string, 0, len(producers))
	for name := range producers {
		producerNames = append(producerNames, name)
	}
	slices.Sort(producerNames) // map iteration order is random; keep errors and edges stable
	consumerNames := make([]string, 0, len(consumers))
	for name := range consumers {
		consumerNames = append(consumerNames, name)
	}
	slices.Sort(consumerNames)

	var edges []dependencyEdge
	for _, pName := range producerNames {
		producer := producers[pName]
		produces := producer.Produces()
		if produces == nil {
			continue
		}
		producedKeys := sortedDataKeys(produces)

		for _, cName := range consumerNames {
			if pName == cName {
				continue
			}
			consumer := consumers[cName]
			dependencies := consumer.Consumes()
			for _, producedKey := range producedKeys {
				consumedData, ok := dependencies.Required[producedKey]
				if !ok {
					consumedData, ok = dependencies.Optional[producedKey]
				}
				if !ok {
					continue
				}
				// Check types are same. A nil witness declares no type, matching the
				// datalayer Registry, so a consumer that accepts several value types
				// (e.g. any string kind) can still depend on a typed producer.
				producedType := plugin.UnwrapDataType(produces[producedKey])
				consumedType := plugin.UnwrapDataType(consumedData)
				if producedType != nil && consumedType != nil && reflect.TypeOf(producedType) != reflect.TypeOf(consumedType) {
					return nil, errors.New("data type mismatch between produced and consumed data for key: " + producedKey.String())
				}

				prodPoints := resolved[pName].produces[producedKey]
				consPoints := resolved[cName].consumes[producedKey]
				// Phases are keyed by the plugin's name, while the graph is keyed
				// by its typed name.
				prodStage := earliestStage(prodPoints, producer.TypedName().Name, producerPhases)
				consStage := earliestStage(consPoints, consumer.TypedName().Name, producerPhases)
				if prodStage > consStage {
					msg := fmt.Sprintf("invalid plugin layer execution order: producer %s needs to be executed before consumer %s; it writes data key %s at %v and the consumer reads it at %v",
						pName, cName, producedKey.String(), prodPoints, consPoints)
					if prodStage == schedulingProducerStage &&
						(consStage == requestHandlingProducerStage || consStage == screenerStage) {
						msg += "; run the producer in the " + string(fwkrh.DataProducerPhaseRequestHandling) + " phase"
					}
					return nil, errors.New(msg)
				}

				// The flat order keeps the dependency whatever hooks the two
				// sides use: an extractor still runs before the scorer that
				// reads its attributes, though they share no extension point.
				edges = append(edges, dependencyEdge{consumer: cName, producer: pName})
				for _, ep := range prodPoints {
					if !slices.Contains(consPoints, ep) {
						continue
					}
					edges = append(edges, dependencyEdge{consumer: cName, producer: pName, extensionPoint: ep})
				}
			}
		}
	}
	return edges, nil
}

// buildDAG returns the dependency graph over every extension point, with an
// edge from each consumer to every producer whose keys it reads, whether or
// not the two sides share an extension point. It resolves each plugin's
// extension points from its own declarations; a declaration it cannot resolve
// is reported as an error.
func buildDAG(producers map[string]plugin.ProducerPlugin, consumers map[string]plugin.ConsumerPlugin,
	producerPhases map[string]fwkrh.DataProducerPhase) (map[string][]string, error) {
	pluginMap := make(map[string]plugin.Plugin, len(producers)+len(consumers))
	for name, p := range producers {
		pluginMap[name] = p
	}
	for name, p := range consumers {
		pluginMap[name] = p
	}
	resolved, err := resolveAllKeyExtensionPoints(pluginMap)
	if err != nil {
		return nil, err
	}
	edges, err := buildDependencyEdges(producers, consumers, resolved, producerPhases)
	if err != nil {
		return nil, err
	}
	graph := &dependencyGraph{producers: producers, consumers: consumers, edges: edges}
	dag := newDAGNodes(producers, consumers)
	graph.addEdges(dag, edges)
	return dag, nil
}

// newDAGNodes returns a graph holding every producer and consumer as a node
// with no edges, so a plugin with no dependency still appears in the order.
func newDAGNodes(producers map[string]plugin.ProducerPlugin, consumers map[string]plugin.ConsumerPlugin) map[string][]string {
	dag := make(map[string][]string, len(producers)+len(consumers))
	for name := range producers {
		dag[name] = []string{}
	}
	for name := range consumers {
		dag[name] = []string{}
	}
	return dag
}
