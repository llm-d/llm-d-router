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
	"errors"
	"fmt"
	"regexp"
)

const (
	// PluginType is the type of the CEL filter plugin.
	PluginType = "cel-filter"

	// onErrorPass keeps an endpoint whose expression failed to evaluate.
	onErrorPass = "pass"
	// onErrorFail drops an endpoint whose expression failed to evaluate.
	onErrorFail = "fail"

	// defaultMaxEvalCost is the compile-time cost ceiling of an expression when the
	// configuration sets none.
	defaultMaxEvalCost = 10000
)

// The CEL types an attribute may declare.
const (
	typeString = "string"
	typeInt    = "int"
	typeDouble = "double"
	typeBool   = "bool"
)

// identifier matches a CEL identifier, the name a variable may carry.
var identifier = regexp.MustCompile(`^[a-zA-Z_][a-zA-Z0-9_]*$`)

// attributeSpec declares one request-store attribute an expression may read.
type attributeSpec struct {
	// Name is the field name the expression reads the attribute under, in the request
	// namespace: an attribute named "qosClass" is read as request.qosClass.
	Name string `json:"name"`
	// Key is the data-type component of the request-store DataKey the attribute is read
	// from. The producer name is empty, following request-priority and request-tenant.
	Key string `json:"key"`
	// Type is the CEL type of the attribute: string, int, double or bool.
	Type string `json:"type"`
}

// parameters are the plugin parameters.
type parameters struct {
	// When is the request-scope guard, evaluated once per request. An absent guard matches
	// every request. A guard that evaluates to false keeps every candidate unchanged.
	When string `json:"when"`
	// Expression is the endpoint-scope predicate, evaluated once per candidate. It must
	// evaluate to a bool: true keeps the endpoint, false drops it.
	Expression string `json:"expression"`
	// OnError is the action taken on an evaluation error, at either scope: "pass" keeps
	// the endpoint, "fail" drops it. Default "pass".
	OnError string `json:"onError"`
	// FallbackOnEmpty returns the unfiltered candidates when every endpoint was dropped,
	// so the request can still be routed somewhere. Default false.
	FallbackOnEmpty bool `json:"fallbackOnEmpty"`
	// MaxEvalCost is the compile-time cost ceiling of an expression. Default 10000. The cost
	// of an expression is an unsigned count, so a negative ceiling is a schema error.
	MaxEvalCost uint64 `json:"maxEvalCost"`
	// Attributes are the request-store attributes the expression may read.
	Attributes []attributeSpec `json:"attributes"`
}

// validate checks the parameters and applies the defaults. It returns the error a
// configuration error is reported with.
func (p *parameters) validate() error {
	if p.Expression == "" {
		return errors.New("cel filter requires a non-empty expression")
	}
	switch p.OnError {
	case "":
		p.OnError = onErrorPass
	case onErrorPass, onErrorFail:
	default:
		return fmt.Errorf("cel filter onError must be %q or %q, got %q", onErrorPass, onErrorFail, p.OnError)
	}
	if p.MaxEvalCost == 0 {
		p.MaxEvalCost = defaultMaxEvalCost
	}

	coreNames := map[string]struct{}{}
	for _, v := range requestVariables {
		coreNames[v.name] = struct{}{}
	}
	attributeNames := map[string]struct{}{}
	for i, a := range p.Attributes {
		if !identifier.MatchString(a.Name) {
			return fmt.Errorf("cel filter attributes[%d]: name %q is not a valid identifier", i, a.Name)
		}
		if _, dup := coreNames[a.Name]; dup {
			return fmt.Errorf("cel filter attributes[%d]: name %q collides with a core variable", i, a.Name)
		}
		if _, dup := attributeNames[a.Name]; dup {
			return fmt.Errorf("cel filter attributes[%d]: name %q is declared twice", i, a.Name)
		}
		attributeNames[a.Name] = struct{}{}
		if a.Key == "" {
			return fmt.Errorf("cel filter attributes[%d]: key must not be empty", i)
		}
		switch a.Type {
		case typeString, typeInt, typeDouble, typeBool:
		default:
			return fmt.Errorf("cel filter attributes[%d]: type must be one of %q, %q, %q, %q, got %q",
				i, typeString, typeInt, typeDouble, typeBool, a.Type)
		}
	}
	return nil
}

// witness returns the Go value the attribute's declared type produces, the type witness the
// framework compares a producer's declaration against. The framework compares the types exactly,
// so the witness is the Go type a producer of such an attribute declares: the request-store
// integers are Go ints.
func (a attributeSpec) witness() any {
	switch a.Type {
	case typeString:
		return ""
	case typeInt:
		return int(0)
	case typeDouble:
		return float64(0)
	case typeBool:
		return false
	default:
		return nil
	}
}
