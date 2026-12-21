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

package requestcontrol

import (
	"errors"
	"fmt"
	"sort"
	"strings"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

// NewConfig creates a new Config object and returns its pointer.
func NewConfig() *Config {
	return &Config{
		requestHeaderPlugins:         []fwkrh.RequestHeaderProcessor{},
		responders:                   []fwkrh.Responder{},
		screeners:                    []fwkrh.Screener{},
		admissionPlugins:             []fwkrh.Admitter{},
		requestHandlingDataProducers: []fwkrh.DataProducer{},
		dataProducerPlugins:          []fwkrh.DataProducer{},
		preRequestPlugins:            []fwkrh.PreRequest{},
		responseReceivedPlugins:      []fwkrh.ResponseHeaderProcessor{},
		responseStreamingPlugins:     []fwkrh.ResponseBodyProcessor{},
	}
}

// Config provides a configuration for the requestcontrol plugins.
type Config struct {
	requestHeaderPlugins         []fwkrh.RequestHeaderProcessor
	responders                   []fwkrh.Responder
	screeners                    []fwkrh.Screener
	admissionPlugins             []fwkrh.Admitter
	requestHandlingDataProducers []fwkrh.DataProducer
	dataProducerPlugins          []fwkrh.DataProducer
	preRequestPlugins            []fwkrh.PreRequest
	responseReceivedPlugins      []fwkrh.ResponseHeaderProcessor
	responseStreamingPlugins     []fwkrh.ResponseBodyProcessor
	perChunkResponseStreamingIdx []int

	// propagatePriority gates whether the director injects the resolved priority
	// into the outbound request body. Off by default so the body is untouched.
	propagatePriority bool

	// composeFairnessIDs gates whether the director composes the fairness-ID
	// header with the agent identity into "<tenant>/<session>". Off by default:
	// the fairness-ID header keys the flow on its own.
	composeFairnessIDs bool

	// requestStreamUsage gates whether the director asks for usage in a
	// streamed response whose client did not. Off by default so the body is
	// untouched.
	requestStreamUsage bool

	// bodyFieldsSanitizationPolicy controls how the director handles
	// caller-supplied router-owned body fields: "strip" (default), "reject",
	// or "trustCaller".
	bodyFieldsSanitizationPolicy reqcommon.BodyFieldsSanitizationPolicy

	// trustedCallerAuth verifies per-request HMAC signatures from trusted
	// internal callers such as the Coordinator. Nil when unconfigured.
	trustedCallerAuth *reqcommon.TrustedCallerAuth
}

// WithPropagatePriority enables or disables injecting the resolved request
// priority into the outbound request body.
func (c *Config) WithPropagatePriority(propagatePriority bool) *Config {
	c.propagatePriority = propagatePriority
	return c
}

// ComposeFairnessIDs reports whether the director composes the fairness-ID header
// with the agent identity into "<tenant>/<session>".
func (c *Config) ComposeFairnessIDs() bool {
	return c.composeFairnessIDs
}

// WithComposeFairnessIDs enables or disables composing the fairness-ID header
// with the agent identity into "<tenant>/<session>".
func (c *Config) WithComposeFairnessIDs(composeFairnessIDs bool) *Config {
	c.composeFairnessIDs = composeFairnessIDs
	return c
}

// WithRequestStreamUsage enables or disables asking for usage in a streamed
// response whose client did not.
func (c *Config) WithRequestStreamUsage(requestStreamUsage bool) *Config {
	c.requestStreamUsage = requestStreamUsage
	return c
}

// BodyFieldsSanitizationPolicy returns the effective body-field sanitization
// policy ("strip" when unset).
func (c *Config) BodyFieldsSanitizationPolicy() reqcommon.BodyFieldsSanitizationPolicy {
	return c.bodyFieldsSanitizationPolicy.Effective()
}

// WithBodyFieldsSanitizationPolicy sets how the director handles
// caller-supplied router-owned body fields.
func (c *Config) WithBodyFieldsSanitizationPolicy(policy reqcommon.BodyFieldsSanitizationPolicy) *Config {
	c.bodyFieldsSanitizationPolicy = policy
	return c
}

// TrustedCallerAuth returns the verifier for x-llm-d-trusted-caller-auth
// headers, or nil when unconfigured.
func (c *Config) TrustedCallerAuth() *reqcommon.TrustedCallerAuth {
	return c.trustedCallerAuth
}

// WithTrustedCallerAuth configures per-request HMAC verification for trusted
// internal callers.
func (c *Config) WithTrustedCallerAuth(auth *reqcommon.TrustedCallerAuth) *Config {
	c.trustedCallerAuth = auth
	return c
}

// WithRequestHeaderPlugins sets the given plugins as the RequestHeaderProcessor plugins.
func (c *Config) WithRequestHeaderPlugins(plugins ...fwkrh.RequestHeaderProcessor) *Config {
	c.requestHeaderPlugins = plugins
	return c
}

// Validate rejects a configuration in which more than one RequestHeaderProcessor
// declares the same request-override key in Produces(). The Director copies the
// value of PriorityKey and TenantKey onto the request after every processor runs,
// so with two producers the last processor in execution order wins and reordering
// the plugins silently changes the result. Failing at config load makes that an
// explicit error instead.
//
// Call Validate after OrderPlugins so the processors named in an error are listed
// in the order they actually run.
func (c *Config) Validate() error {
	var errs []error
	for _, override := range []struct {
		label string
		key   plugin.DataKey
	}{
		{"requesthandling.PriorityKey", fwkrh.PriorityKey},
		{"requesthandling.TenantKey", fwkrh.TenantKey},
	} {
		if producers := requestHeaderProducers(c.requestHeaderPlugins, override.key); len(producers) > 1 {
			errs = append(errs, fmt.Errorf(
				"%s is declared in Produces() by more than one RequestHeaderProcessor (%s); at most one may produce it",
				override.label, strings.Join(producers, ", ")))
		}
	}
	return errors.Join(errs...)
}

// requestHeaderProducers returns the names of the RequestHeaderProcessor plugins
// that declare key in Produces(), in the order the processors run.
func requestHeaderProducers(processors []fwkrh.RequestHeaderProcessor, key plugin.DataKey) []string {
	var producers []string
	for _, processor := range processors {
		producer, ok := processor.(plugin.ProducerPlugin)
		if !ok {
			continue
		}
		if _, ok := producer.Produces()[key]; ok {
			producers = append(producers, processor.TypedName().String())
		}
	}
	return producers
}

// Responders returns the plugins that may answer a request instead of routing it. The
// ext-proc server offers each request to them before endpoint selection.
func (c *Config) Responders() []fwkrh.Responder {
	return c.responders
}

// WithResponders sets the given plugins as the Responder plugins.
func (c *Config) WithResponders(plugins ...fwkrh.Responder) *Config {
	c.responders = plugins
	return c
}

// WithScreeners sets the screeners that narrow candidates after RequestHandling data
// production and before Scheduling data production and scheduling.
func (c *Config) WithScreeners(screeners ...fwkrh.Screener) *Config {
	c.screeners = screeners
	return c
}

// WithPreRequestPlugins sets the given plugins as the PreRequest plugins.
// If the Config has PreRequest plugins already, this call replaces the existing plugins with the given ones.
func (c *Config) WithPreRequestPlugins(plugins ...fwkrh.PreRequest) *Config {
	c.preRequestPlugins = plugins
	return c
}

// WithResponseReceivedPlugins sets the given plugins as the ResponseReceived plugins.
// If the Config has ResponseReceived plugins already, this call replaces the existing plugins with the given ones.
func (c *Config) WithResponseReceivedPlugins(plugins ...fwkrh.ResponseHeaderProcessor) *Config {
	c.responseReceivedPlugins = plugins
	return c
}

// WithResponseStreamingPlugins sets the given plugins as the ResponseStreaming plugins.
// If the Config has ResponseStreaming plugins already, this call replaces the existing plugins with the given ones.
func (c *Config) WithResponseStreamingPlugins(plugins ...fwkrh.ResponseBodyProcessor) *Config {
	c.responseStreamingPlugins = plugins
	c.refreshResponseStreamingMode()
	return c
}

func isResponseBodyEndOfStreamOnly(p fwkrh.ResponseBodyProcessor) bool {
	if p == nil {
		return true
	}
	eosOnly, ok := p.(fwkrh.ResponseBodyEndOfStreamOnly)
	return ok && eosOnly.ResponseBodyEndOfStreamOnly()
}

func (c *Config) refreshResponseStreamingMode() {
	c.perChunkResponseStreamingIdx = nil
	for i, p := range c.responseStreamingPlugins {
		if !isResponseBodyEndOfStreamOnly(p) {
			c.perChunkResponseStreamingIdx = append(c.perChunkResponseStreamingIdx, i)
		}
	}
}

// WithDataProducerPlugins sets the given plugins as the DataProducer plugins
// that run in fwkrh.DataProducerPhaseScheduling.
func (c *Config) WithDataProducerPlugins(plugins ...fwkrh.DataProducer) *Config {
	c.dataProducerPlugins = plugins
	return c
}

// WithRequestHandlingDataProducers sets the given plugins as the DataProducer
// plugins that run in fwkrh.DataProducerPhaseRequestHandling.
func (c *Config) WithRequestHandlingDataProducers(plugins ...fwkrh.DataProducer) *Config {
	c.requestHandlingDataProducers = plugins
	return c
}

// ApplyDataProducerPhases moves every DataProducer whose phase, keyed by
// plugin name, is fwkrh.DataProducerPhaseRequestHandling from the Scheduling phase
// to the RequestHandling phase. Call it after AddPlugins and before OrderPlugins.
func (c *Config) ApplyDataProducerPhases(phases map[string]fwkrh.DataProducerPhase) {
	scheduling := make([]fwkrh.DataProducer, 0, len(c.dataProducerPlugins))
	for _, p := range c.dataProducerPlugins {
		if phases[p.TypedName().Name] == fwkrh.DataProducerPhaseRequestHandling {
			c.requestHandlingDataProducers = append(c.requestHandlingDataProducers, p)
			continue
		}
		scheduling = append(scheduling, p)
	}
	c.dataProducerPlugins = scheduling
}

// WithAdmissionPlugins sets the given plugins as the Admit plugins.
func (c *Config) WithAdmissionPlugins(plugins ...fwkrh.Admitter) *Config {
	c.admissionPlugins = plugins
	return c
}

// AddPlugins adds the given plugins to the Config.
// The type of each plugin is checked and added to the corresponding list of plugins in the Config.
// If a plugin implements multiple plugin interfaces, it will be added to each corresponding list.
func (c *Config) AddPlugins(pluginObjects ...plugin.Plugin) {
	for _, plugin := range pluginObjects {
		if requestHeaderProcessor, ok := plugin.(fwkrh.RequestHeaderProcessor); ok {
			c.requestHeaderPlugins = append(c.requestHeaderPlugins, requestHeaderProcessor)
		}
		if responder, ok := plugin.(fwkrh.Responder); ok {
			c.responders = append(c.responders, responder)
		}
		if screener, ok := plugin.(fwkrh.Screener); ok {
			c.screeners = append(c.screeners, screener)
		}
		if preRequestPlugin, ok := plugin.(fwkrh.PreRequest); ok {
			c.preRequestPlugins = append(c.preRequestPlugins, preRequestPlugin)
		}
		if responseReceivedPlugin, ok := plugin.(fwkrh.ResponseHeaderProcessor); ok {
			c.responseReceivedPlugins = append(c.responseReceivedPlugins, responseReceivedPlugin)
		}
		if responseStreamingPlugin, ok := plugin.(fwkrh.ResponseBodyProcessor); ok {
			idx := len(c.responseStreamingPlugins)
			c.responseStreamingPlugins = append(c.responseStreamingPlugins, responseStreamingPlugin)
			if !isResponseBodyEndOfStreamOnly(responseStreamingPlugin) {
				c.perChunkResponseStreamingIdx = append(c.perChunkResponseStreamingIdx, idx)
			}
		}
		if dataProducerPlugin, ok := plugin.(fwkrh.DataProducer); ok {
			c.dataProducerPlugins = append(c.dataProducerPlugins, dataProducerPlugin)
		}
		if admissionPlugin, ok := plugin.(fwkrh.Admitter); ok {
			c.admissionPlugins = append(c.admissionPlugins, admissionPlugin)
		}
	}
}

// OrderPlugins reorders every extension point in the Config to the given sorted
// plugin names, so that a plugin runs after the plugins whose data it consumes.
// The names come from the data-dependency DAG, which only ranks producers and
// consumers; plugins it does not rank keep running, ordered by name after the
// ranked ones.
func (c *Config) OrderPlugins(sortedPluginNames []string) {
	rank := make(map[string]int, len(sortedPluginNames))
	for i, name := range sortedPluginNames {
		rank[name] = i
	}

	c.requestHeaderPlugins = orderByName(c.requestHeaderPlugins, rank)
	c.screeners = orderByName(c.screeners, rank)
	c.admissionPlugins = orderByName(c.admissionPlugins, rank)
	c.requestHandlingDataProducers = orderByName(c.requestHandlingDataProducers, rank)
	c.dataProducerPlugins = orderByName(c.dataProducerPlugins, rank)
	c.preRequestPlugins = orderByName(c.preRequestPlugins, rank)
	c.responders = orderByName(c.responders, rank)
	c.responseReceivedPlugins = orderByName(c.responseReceivedPlugins, rank)
	c.responseStreamingPlugins = orderByName(c.responseStreamingPlugins, rank)
	c.refreshResponseStreamingMode()
}

// OrderPluginsByExtensionPoint reorders each extension point in the Config to
// its own sorted plugin names, so that a plugin runs after the plugins whose
// data it consumes at that extension point. Names come from
// datalayer.ValidateAndOrderByExtensionPoint. An extension point with no entry
// keeps its plugins ordered by name.
//
// Both DataProducer phases take the DataProducer order: a producer declares one
// hook and the phase decides which list it lands in. The response lists take no
// order: ValidateAndOrderByExtensionPoint withholds one for the response
// extension points, leaving them sorted by name.
func (c *Config) OrderPluginsByExtensionPoint(orders map[string][]string) {
	rankFor := func(extensionPoint string) map[string]int {
		names := orders[extensionPoint]
		rank := make(map[string]int, len(names))
		for i, name := range names {
			rank[name] = i
		}
		return rank
	}

	c.requestHeaderPlugins = orderByName(c.requestHeaderPlugins, rankFor(fwkrh.RequestHeaderExtensionPoint))
	c.screeners = orderByName(c.screeners, rankFor(fwkrh.ScreenerExtensionPoint))
	c.admissionPlugins = orderByName(c.admissionPlugins, rankFor(fwkrh.AdmissionExtensionPoint))
	producerRank := rankFor(fwkrh.DataProducerExtensionPoint)
	c.requestHandlingDataProducers = orderByName(c.requestHandlingDataProducers, producerRank)
	c.dataProducerPlugins = orderByName(c.dataProducerPlugins, producerRank)
	c.preRequestPlugins = orderByName(c.preRequestPlugins, rankFor(fwkrh.PreRequestExtensionPoint))
	c.responders = orderByName(c.responders, nil)
	c.responseReceivedPlugins = orderByName(c.responseReceivedPlugins, nil)
	c.responseStreamingPlugins = orderByName(c.responseStreamingPlugins, nil)
	c.refreshResponseStreamingMode()
}

// orderByName returns the plugins ordered by their rank, followed by the unranked
// ones sorted by name. Sorting the unranked plugins rather than keeping their
// original order matters: they reach the Config through a map iteration, so their
// incoming order differs between runs.
func orderByName[T plugin.Plugin](plugins []T, rank map[string]int) []T {
	ordered := make([]T, len(plugins))
	copy(ordered, plugins)

	sort.SliceStable(ordered, func(i, j int) bool {
		iName, jName := ordered[i].TypedName().String(), ordered[j].TypedName().String()
		iRank, iRanked := rank[iName]
		jRank, jRanked := rank[jName]
		if iRanked != jRanked {
			return iRanked
		}
		if !iRanked {
			return iName < jName
		}
		return iRank < jRank
	})

	return ordered
}
