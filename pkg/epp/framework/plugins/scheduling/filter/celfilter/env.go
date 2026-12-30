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

	"github.com/google/cel-go/cel"
	"github.com/google/cel-go/checker"
	celast "github.com/google/cel-go/common/ast"
	"github.com/google/cel-go/common/env"
)

// The namespaces an expression reads its variables under.
const (
	namespaceRequest  = "request"
	namespaceEndpoint = "endpoint"
)

// variable is one core variable: the name an expression reads it under in its namespace, and its
// CEL type.
type variable struct {
	name    string
	celType *cel.Type
}

// requestVariables are the core request-scope variables. The package README is the reference for
// their sources and their values when absent.
var requestVariables = []variable{
	{name: "headers", celType: cel.MapType(cel.StringType, cel.StringType)},
	{name: "targetModel", celType: cel.StringType},
	{name: "maxOutputTokens", celType: cel.IntType},
	{name: "requestSizeBytes", celType: cel.IntType},
	{name: "fairnessID", celType: cel.StringType},
	{name: "priority", celType: cel.IntType},
}

// endpointVariables are the core endpoint-scope variables.
var endpointVariables = []variable{
	{name: "labels", celType: cel.MapType(cel.StringType, cel.StringType)},
	{name: "kvCacheUsage", celType: cel.DoubleType},
	{name: "waitingQueueSize", celType: cel.IntType},
	{name: "runningRequests", celType: cel.IntType},
	{name: "metricsAgeSeconds", celType: cel.IntType},
}

// excludedFunctions are the standard library functions an expression may not call. The endpoint
// metrics carry an age in seconds, so a timestamp or a duration has nothing to compare, and the
// clock would make a predicate change its verdict over time.
var excludedFunctions = []*env.Function{
	{Name: "timestamp"},
	{Name: "duration"},
	{Name: "now"},
}

// internalName returns the name the environment declares a variable under. A CEL identifier
// cannot contain a dot, so the namespace and the variable name are joined into one.
func internalName(namespace, name string) string {
	return "__" + namespace + "_" + name
}

// celTypeOf returns the CEL type an attribute's declared type maps to.
func celTypeOf(declared string) *cel.Type {
	switch declared {
	case typeString:
		return cel.StringType
	case typeInt:
		return cel.IntType
	case typeDouble:
		return cel.DoubleType
	case typeBool:
		return cel.BoolType
	default:
		return nil
	}
}

// costEstimator reports no size estimates, so the compiler's own bounds apply: the lower bound is
// the work the expression always does, and the upper bound covers the values whose size is
// unknown at compile time.
type costEstimator struct{}

// EstimateSize returns no size estimate.
func (costEstimator) EstimateSize(checker.AstNode) *checker.SizeEstimate { return nil }

// EstimateCallCost returns no cost estimate.
func (costEstimator) EstimateCallCost(string, string, *checker.AstNode, []checker.AstNode) *checker.CallEstimate {
	return nil
}

// environment is the CEL environment an expression is compiled in, together with the mapping from
// the names an expression uses to the variables the environment declares.
type environment struct {
	env    *cel.Env
	fields map[string]string
	// endpointScoped reports whether the environment declares the endpoint-scope variables.
	endpointScoped bool
}

// newEnvironment builds the environment for one scope. The request scope declares the core
// request variables and the attributes; the endpoint scope declares those and the core endpoint
// variables.
func newEnvironment(endpointScoped bool, attributes []attributeSpec) (*environment, error) {
	opts := []cel.EnvOption{
		cel.StdLib(cel.StdLibSubset(&env.LibrarySubset{ExcludeFunctions: excludedFunctions})),
	}
	fields := map[string]string{}
	declare := func(namespace string, vars []variable) {
		for _, v := range vars {
			internal := internalName(namespace, v.name)
			opts = append(opts, cel.Variable(internal, v.celType))
			fields[namespace+"."+v.name] = internal
		}
	}
	declare(namespaceRequest, requestVariables)
	if endpointScoped {
		declare(namespaceEndpoint, endpointVariables)
	}
	for _, a := range attributes {
		internal := internalName(namespaceRequest, a.Name)
		opts = append(opts, cel.Variable(internal, celTypeOf(a.Type)))
		fields[namespaceRequest+"."+a.Name] = internal
	}

	celEnv, err := cel.NewCustomEnv(opts...)
	if err != nil {
		return nil, err
	}
	return &environment{env: celEnv, fields: fields, endpointScoped: endpointScoped}, nil
}

// compile parses an expression, rewrites the namespace field selections into the typed variables
// the environment declares, and checks the result. An expression that is not a bool, or whose
// estimated cost is above maxCost, is rejected.
func (e *environment) compile(src, label string, maxCost uint64) (cel.Program, error) {
	parsed, issues := e.env.Parse(src)
	if issues != nil && issues.Err() != nil {
		return nil, fmt.Errorf("%s: %w", label, issues.Err())
	}
	if err := e.rewrite(parsed.NativeRep().Expr()); err != nil {
		return nil, fmt.Errorf("%s: %w", label, err)
	}
	checked, issues := e.env.Check(parsed)
	if issues != nil && issues.Err() != nil {
		return nil, fmt.Errorf("%s: %w", label, issues.Err())
	}
	if !checked.OutputType().IsExactType(cel.BoolType) {
		return nil, fmt.Errorf("%s: must evaluate to a bool, got %s", label, checked.OutputType())
	}
	estimate, err := e.env.EstimateCost(checked, costEstimator{})
	if err != nil {
		return nil, fmt.Errorf("%s: %w", label, err)
	}
	if estimate.Min > maxCost {
		return nil, fmt.Errorf("%s: estimated cost %d exceeds maxEvalCost %d", label, estimate.Min, maxCost)
	}
	program, err := e.env.Program(checked)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", label, err)
	}
	return program, nil
}

// rewrite replaces every namespace field selection with the variable the environment declares
// for it, so the checker sees a typed variable rather than a map lookup. A selection of a name the
// environment does not declare is an error.
func (e *environment) rewrite(root celast.Expr) error {
	factory := celast.NewExprFactory()
	var rewriteErr error
	celast.PostOrderVisit(root, celast.NewExprVisitor(func(node celast.Expr) {
		if rewriteErr != nil {
			return
		}
		if node.Kind() != celast.SelectKind {
			return
		}
		selection := node.AsSelect()
		operand := selection.Operand()
		if operand.Kind() != celast.IdentKind {
			return
		}
		namespace := operand.AsIdent()
		if namespace != namespaceRequest && namespace != namespaceEndpoint {
			return
		}
		name := namespace + "." + selection.FieldName()
		if selection.IsTestOnly() {
			rewriteErr = errors.New("has() tests the presence of a field, not a map key: " +
				"test a key with the 'in' operator, as in 'x-team' in request.headers")
			return
		}
		if namespace == namespaceEndpoint && !e.endpointScoped {
			rewriteErr = fmt.Errorf("the request-scope guard may not read endpoint variables (%q)", name)
			return
		}
		internal, ok := e.fields[name]
		if !ok {
			rewriteErr = fmt.Errorf("unknown variable %q", name)
			return
		}
		node.SetKindCase(factory.NewIdent(node.ID(), internal))
	}))
	return rewriteErr
}
