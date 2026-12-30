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

package celfilter

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/google/cel-go/cel"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// compile-time type assertion
var (
	_ fwksched.Filter          = &Plugin{}
	_ fwkplugin.ConsumerPlugin = &Plugin{}
)

// Plugin filters candidate endpoints by a CEL expression.
type Plugin struct {
	typedName fwkplugin.TypedName
	// guard is the request-scope program, evaluated once per request. It is nil when the
	// instance declares no guard, and every request matches then.
	guard cel.Program
	// predicate is the endpoint-scope program, evaluated once per candidate.
	predicate cel.Program
	// onError is the action taken on an evaluation error: pass keeps the endpoint, fail
	// drops it.
	onError string
	// fallbackOnEmpty returns the unfiltered candidates when every endpoint was dropped.
	fallbackOnEmpty bool
	// attributes are the request-store attributes the expression may read.
	attributes []attributeSpec
}

// Factory defines the factory function for the cel-filter plugin. The expression and the guard
// are compiled and type-checked here, so a configuration error fails the plugin's construction
// rather than a request.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	params := parameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' filter - %w", PluginType, err)
		}
	}
	p, err := NewPlugin(name, params)
	if err != nil {
		return nil, err
	}
	if handle != nil {
		if err := registerMetrics(handle.Metrics()); err != nil {
			return nil, err
		}
	}
	return p, nil
}

// NewPlugin validates the parameters and returns the filter.
func NewPlugin(name string, params parameters) (*Plugin, error) {
	if name == "" {
		name = PluginType
	}
	if err := params.validate(); err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", PluginType, name, err)
	}

	guardEnv, err := newEnvironment(false, params.Attributes)
	if err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", PluginType, name, err)
	}
	predicateEnv, err := newEnvironment(true, params.Attributes)
	if err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", PluginType, name, err)
	}

	p := &Plugin{
		typedName:       fwkplugin.TypedName{Type: PluginType, Name: name},
		onError:         params.OnError,
		fallbackOnEmpty: params.FallbackOnEmpty,
		attributes:      params.Attributes,
	}
	if params.When != "" {
		program, err := guardEnv.compile(params.When, "when", params.MaxEvalCost)
		if err != nil {
			return nil, fmt.Errorf("%s plugin %q: %w", PluginType, name, err)
		}
		p.guard = program
	}
	program, err := predicateEnv.compile(params.Expression, "expression", params.MaxEvalCost)
	if err != nil {
		return nil, fmt.Errorf("%s plugin %q: %w", PluginType, name, err)
	}
	p.predicate = program
	return p, nil
}

// TypedName returns the type and name of the plugin.
func (p *Plugin) TypedName() fwkplugin.TypedName {
	return p.typedName
}

// Consumes returns the request-store attributes the expression reads. Each attribute joins the
// dependencies with the type witness its declared type produces, so the framework fails startup
// when the producer declares a different type.
func (p *Plugin) Consumes() fwkplugin.DataDependencies {
	if len(p.attributes) == 0 {
		return fwkplugin.DataDependencies{}
	}
	required := make(map[fwkplugin.DataKey]any, len(p.attributes))
	for _, a := range p.attributes {
		required[fwkplugin.NewDataKey(a.Key, "")] = a.witness()
	}
	return fwkplugin.DataDependencies{Required: required}
}

// Filter keeps the endpoints the expression evaluates to true for. The guard, when the instance
// declares one, is evaluated once for the request: a guard that is false keeps every candidate
// unchanged. An evaluation error takes the action the instance declares: pass keeps the endpoint,
// fail drops it. When every endpoint was dropped and the instance falls back on an empty result,
// the original candidates are returned.
func (p *Plugin) Filter(ctx context.Context, request *fwksched.InferenceRequest,
	endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	if len(endpoints) == 0 {
		return endpoints
	}
	activation := newActivation(request, p.attributes)

	if p.guard != nil {
		match, err := evaluate(p.guard, activation)
		if err != nil {
			p.countError()
			log.FromContext(ctx).Error(err, "CEL filter guard failed", "filter", p.typedName.Name)
			if p.onError == onErrorPass {
				return endpoints
			}
			return p.fallback(endpoints)
		}
		if !match {
			return endpoints
		}
	}

	filtered := make([]fwksched.Endpoint, 0, len(endpoints))
	var firstErr error
	for _, endpoint := range endpoints {
		activation.endpoint = endpoint
		keep, err := evaluate(p.predicate, activation)
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			p.countError()
			if p.onError == onErrorFail {
				continue
			}
			keep = true
		}
		if keep {
			filtered = append(filtered, endpoint)
		}
	}
	if firstErr != nil {
		log.FromContext(ctx).Error(firstErr, "CEL filter evaluation failed", "filter", p.typedName.Name)
	}

	if len(filtered) == 0 && p.fallbackOnEmpty {
		return endpoints
	}
	return filtered
}

// fallback returns the candidates when the instance falls back on an empty result, and an empty
// slice otherwise.
func (p *Plugin) fallback(endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	if p.fallbackOnEmpty {
		return endpoints
	}
	return []fwksched.Endpoint{}
}

// countError counts an evaluation error and, when the error was passed through, the fail-open.
func (p *Plugin) countError() {
	evalErrors.WithLabelValues(p.typedName.Name, p.onError).Inc()
	if p.onError == onErrorPass {
		failOpens.WithLabelValues(p.typedName.Name).Inc()
	}
}

// evaluate runs a compiled program and returns its bool result.
func evaluate(program cel.Program, activation *activation) (bool, error) {
	out, _, err := program.Eval(activation)
	if err != nil {
		return false, err
	}
	value, ok := out.Value().(bool)
	if !ok {
		return false, fmt.Errorf("expression returned %v, not a bool", out.Type())
	}
	return value, nil
}
