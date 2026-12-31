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
	"math"
	"strings"
	"time"

	"github.com/google/cel-go/common/types"
	"github.com/google/cel-go/common/types/ref"
	"github.com/google/cel-go/common/types/traits"
	"github.com/google/cel-go/interpreter"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// The names the environment declares the core variables under.
var (
	varRequestHeaders         = internalName(namespaceRequest, "headers")
	varRequestTargetModel     = internalName(namespaceRequest, "targetModel")
	varRequestMaxOutputTokens = internalName(namespaceRequest, "maxOutputTokens")
	varRequestRequestSize     = internalName(namespaceRequest, "requestSizeBytes")
	varRequestFairnessID      = internalName(namespaceRequest, "fairnessID")
	varRequestPriority        = internalName(namespaceRequest, "priority")

	varEndpointLabels           = internalName(namespaceEndpoint, "labels")
	varEndpointKVCacheUsage     = internalName(namespaceEndpoint, "kvCacheUsage")
	varEndpointWaitingQueueSize = internalName(namespaceEndpoint, "waitingQueueSize")
	varEndpointRunningRequests  = internalName(namespaceEndpoint, "runningRequests")
	varEndpointMetricsAge       = internalName(namespaceEndpoint, "metricsAgeSeconds")
)

// mapVariables are the rewritten variables that hold a map, so a presence test on one of them
// is a test for a map key.
var mapVariables = map[string]struct{}{
	varRequestHeaders: {},
	varEndpointLabels: {},
}

// isMapVariable reports whether a rewritten variable holds a map.
func isMapVariable(name string) bool {
	_, ok := mapVariables[name]
	return ok
}

// stringMap is a CEL map of strings that reads a missing key as the empty string, so an
// expression that tests a header or a label the endpoint does not carry reads a value instead of
// failing.
type stringMap struct {
	traits.Mapper
}

// Find returns the value at key, or the empty string when the key is absent.
func (m stringMap) Find(key ref.Val) (ref.Val, bool) {
	if value, found := m.Mapper.Find(key); found {
		return value, true
	}
	if _, ok := key.(types.String); ok {
		return types.String(""), true
	}
	return nil, false
}

// newStringMap returns a CEL map over a Go string map.
func newStringMap(values map[string]string) traits.Mapper {
	return stringMap{Mapper: types.NewStringStringMap(types.DefaultTypeAdapter, values)}
}

// lowercasedHeaders returns the request headers with lowercased keys. The request's own map is
// returned when every key is already lowercase.
func lowercasedHeaders(headers map[string]string) map[string]string {
	needsCopy := false
	for key := range headers {
		if key != strings.ToLower(key) {
			needsCopy = true
			break
		}
	}
	if !needsCopy {
		return headers
	}
	out := make(map[string]string, len(headers))
	for key, value := range headers {
		out[strings.ToLower(key)] = value
	}
	return out
}

// activation resolves the variables an expression reads from a request and, for the
// endpoint-scope predicate, from one endpoint.
type activation struct {
	request  *fwksched.InferenceRequest
	endpoint fwksched.Endpoint
	// headers is built when an expression reads the headers, and reused by the
	// per-endpoint evaluations.
	headers traits.Mapper
	attrs   map[string]any
}

// newActivation builds the activation for a request. The attribute values are resolved once, so
// the per-endpoint evaluations reuse them.
func newActivation(request *fwksched.InferenceRequest, attributes []attributeSpec) *activation {
	act := &activation{request: request}
	if len(attributes) > 0 {
		act.attrs = make(map[string]any, len(attributes))
		for _, a := range attributes {
			act.attrs[internalName(namespaceRequest, a.Name)] = readAttribute(request, a)
		}
	}
	return act
}

// readAttribute reads an attribute from the request's attribute store. An attribute that was not
// written resolves to the zero value of its declared type.
func readAttribute(request *fwksched.InferenceRequest, a attributeSpec) any {
	if request == nil {
		return nil
	}
	key := fwkplugin.NewDataKey(a.Key, "")
	switch a.Type {
	case typeString:
		value, _ := fwksched.ReadRequestAttribute[string](request, key)
		return value
	case typeInt:
		value, _ := fwksched.ReadRequestAttribute[int](request, key)
		return int64(value)
	case typeDouble:
		value, _ := fwksched.ReadRequestAttribute[float64](request, key)
		return value
	case typeBool:
		value, _ := fwksched.ReadRequestAttribute[bool](request, key)
		return value
	default:
		return nil
	}
}

// ResolveName returns the value of a variable the expression reads.
func (a *activation) ResolveName(name string) (any, bool) {
	if value, ok := a.attrs[name]; ok {
		return value, true
	}
	switch name {
	case varRequestHeaders:
		if a.headers == nil {
			var headers map[string]string
			if a.request != nil {
				headers = a.request.Headers
			}
			a.headers = newStringMap(lowercasedHeaders(headers))
		}
		return a.headers, true
	case varRequestTargetModel:
		if a.request == nil {
			return "", true
		}
		return a.request.TargetModel, true
	case varRequestMaxOutputTokens:
		return a.maxOutputTokens(), true
	case varRequestRequestSize:
		if a.request == nil {
			return int64(0), true
		}
		return int64(a.request.RequestSizeBytes), true
	case varRequestFairnessID:
		if a.request == nil {
			return "", true
		}
		return a.request.FairnessID, true
	case varRequestPriority:
		if a.request == nil {
			return int64(0), true
		}
		return int64(a.request.Objectives.Priority), true
	case varEndpointLabels:
		return a.labels(), true
	case varEndpointKVCacheUsage:
		metrics := a.metrics()
		if metrics == nil {
			return float64(0), true
		}
		return metrics.KVCacheUsagePercent, true
	case varEndpointWaitingQueueSize:
		metrics := a.metrics()
		if metrics == nil {
			return int64(0), true
		}
		return int64(metrics.WaitingQueueSize), true
	case varEndpointRunningRequests:
		metrics := a.metrics()
		if metrics == nil {
			return int64(0), true
		}
		return int64(metrics.RunningRequestsSize), true
	case varEndpointMetricsAge:
		return a.metricsAgeSeconds(), true
	default:
		return nil, false
	}
}

// Parent returns the parent activation. The cel-filter activation has none.
func (a *activation) Parent() interpreter.Activation { return nil }

// maxOutputTokens returns the request's output-token cap, or zero when it sets none.
func (a *activation) maxOutputTokens() int64 {
	if a.request == nil || a.request.Body == nil || a.request.Body.MaxOutputTokens == nil {
		return 0
	}
	return *a.request.Body.MaxOutputTokens
}

// labels returns the endpoint's labels.
func (a *activation) labels() traits.Mapper {
	if a.endpoint == nil {
		return newStringMap(nil)
	}
	metadata := a.endpoint.GetMetadata()
	if metadata == nil {
		return newStringMap(nil)
	}
	return newStringMap(metadata.Labels)
}

// metrics returns the endpoint's metrics snapshot, or nil when it has none.
func (a *activation) metrics() *fwkdl.Metrics {
	if a.endpoint == nil {
		return nil
	}
	return a.endpoint.GetMetrics()
}

// metricsAgeSeconds returns the age in seconds of the endpoint's metrics snapshot. An endpoint
// that was never scraped reports the maximum int64, so a predicate that pairs a metric with an
// age rejects it.
func (a *activation) metricsAgeSeconds() int64 {
	metrics := a.metrics()
	if metrics == nil || metrics.UpdateTime.IsZero() {
		return math.MaxInt64
	}
	return int64(time.Since(metrics.UpdateTime).Seconds())
}
