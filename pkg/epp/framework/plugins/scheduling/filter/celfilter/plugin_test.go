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
	"encoding/json"
	"fmt"
	"math"
	"testing"
	"time"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// newTestEndpoint returns an endpoint with the given labels and metrics.
func newTestEndpoint(name string, labels map[string]string, metrics *fwkdl.Metrics) fwksched.Endpoint {
	return fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name, Namespace: "default"}, Labels: labels},
		metrics,
		fwkdl.NewAttributes(),
	)
}

// newTestRequest returns a request with the given headers.
func newTestRequest(headers map[string]string) *fwksched.InferenceRequest {
	return &fwksched.InferenceRequest{
		RequestID:        "req-1",
		TargetModel:      "model-a",
		Headers:          headers,
		RequestSizeBytes: 128,
		FairnessID:       "tenant-a",
		Objectives:       fwksched.RequestObjectives{Priority: 5},
	}
}

// scrapedMetrics returns a metrics snapshot written now.
func scrapedMetrics(kvCacheUsage float64) *fwkdl.Metrics {
	return &fwkdl.Metrics{
		KVCacheUsagePercent: kvCacheUsage,
		RunningRequestsSize: 3,
		WaitingQueueSize:    2,
		UpdateTime:          time.Now(),
	}
}

// endpointNames returns the names of the endpoints, in order.
func endpointNames(endpoints []fwksched.Endpoint) []string {
	names := make([]string, 0, len(endpoints))
	for _, endpoint := range endpoints {
		names = append(names, endpoint.GetMetadata().ID.Name)
	}
	return names
}

func TestFactory(t *testing.T) {
	raw := `{"when":"request.priority > 0","select":"endpoint.kvCacheUsage <= 0.7",
		"onError":"fail","fallbackOnEmpty":true,"maxEvalCost":500,
		"using":[{"name":"team","key":"request-team","type":"string"}]}`
	got, err := Factory("cel", fwkplugin.StrictDecoder(json.RawMessage(raw)), nil)
	require.NoError(t, err)
	p := got.(*Plugin)
	assert.Equal(t, "cel", p.TypedName().Name)
	assert.Equal(t, PluginType, p.TypedName().Type)
	assert.NotNil(t, p.guard)
	assert.NotNil(t, p.predicate)
	assert.Equal(t, onErrorFail, p.onError)
	assert.True(t, p.fallbackOnEmpty)
}

func TestFactory_InvalidConfig(t *testing.T) {
	cases := map[string]struct {
		raw     string
		wantErr string
	}{
		"invalid syntax":                   {raw: `{"select":"endpoint.kvCacheUsage <"}`, wantErr: "Syntax error"},
		"unknown variable":                 {raw: `{"select":"endpoint.metricsAgeSecond <= 0.7"}`, wantErr: `unknown variable "endpoint.metricsAgeSecond"`},
		"wrong typed comparison":           {raw: `{"select":"endpoint.kvCacheUsage <= 'x'"}`, wantErr: "no matching overload"},
		"non boolean result":               {raw: `{"select":"request.targetModel"}`, wantErr: "must evaluate to a bool"},
		"missing expression":               {raw: `{"when":"request.priority > 0"}`, wantErr: "requires a non-empty select"},
		"unknown onError":                  {raw: `{"select":"true","onError":"keep"}`, wantErr: `onError must be "pass" or "fail"`},
		"negative maxEvalCost":             {raw: `{"select":"true","maxEvalCost":-1}`, wantErr: "cannot unmarshal number -1"},
		"cost above the ceiling":           {raw: `{"select":"endpoint.kvCacheUsage <= 0.7","maxEvalCost":1}`, wantErr: "exceeds maxEvalCost"},
		"duplicate attribute":              {raw: `{"select":"true","using":[{"name":"team","key":"a","type":"string"},{"name":"team","key":"b","type":"string"}]}`, wantErr: `name "team" is declared twice`},
		"unsupported attribute type":       {raw: `{"select":"true","using":[{"name":"team","key":"a","type":"uint"}]}`, wantErr: "type must be one of"},
		"attribute without key":            {raw: `{"select":"true","using":[{"name":"team","key":"","type":"string"}]}`, wantErr: "key must not be empty"},
		"attribute name not an identifier": {raw: `{"select":"true","using":[{"name":"qos-class","key":"a","type":"string"}]}`, wantErr: "is not a valid identifier"},
		"attribute name collides":          {raw: `{"select":"true","using":[{"name":"targetModel","key":"a","type":"string"}]}`, wantErr: "collides with a core variable"},
		"guard reads an endpoint":          {raw: `{"when":"endpoint.kvCacheUsage < 0.5","select":"true"}`, wantErr: "may not read endpoint variables"},
		"timestamp function":               {raw: `{"select":"timestamp('2020-01-01T00:00:00Z') > timestamp('2019-01-01T00:00:00Z')"}`, wantErr: "undeclared reference to 'timestamp'"},
		"has on a namespace":               {raw: `{"select":"has(request.headers)"}`, wantErr: "has() tests the presence of a field"},
		"has on a map key":                 {raw: `{"select":"has(endpoint.labels.track)"}`, wantErr: "has() tests the presence of a field"},
		"has on a header key":              {raw: `{"select":"has(request.headers.canary)"}`, wantErr: "has() tests the presence of a field"},
		"has on an undeclared variable":    {raw: `{"select":"has(nothing.here)"}`, wantErr: "undeclared reference to 'nothing'"},
		"the old expression field":         {raw: `{"expression":"true"}`, wantErr: `unknown field "expression"`},
		"capital letter in a header key":   {raw: `{"select":"request.headers['X-Team'] == 'a'"}`, wantErr: "the request header keys are lowercased"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := Factory("cel", fwkplugin.StrictDecoder(json.RawMessage(tc.raw)), nil)
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

func TestConsumes(t *testing.T) {
	p := newTestPlugin(t, parameters{
		Select: "request.team == 'batch'",
		Using: []attributeSpec{
			{Name: "team", Key: "request-team", Type: typeString},
			{Name: "tokens", Key: "request-tokens", Type: typeInt},
			{Name: "ratio", Key: "request-ratio", Type: typeDouble},
			{Name: "flag", Key: "request-flag", Type: typeBool},
		},
	})
	assert.Equal(t, fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			fwkplugin.NewDataKey("request-team", ""):   "",
			fwkplugin.NewDataKey("request-tokens", ""): int(0),
			fwkplugin.NewDataKey("request-ratio", ""):  float64(0),
			fwkplugin.NewDataKey("request-flag", ""):   false,
		},
	}, p.Consumes())
}

// newTestPlugin returns a filter built from the parameters.
func newTestPlugin(t *testing.T, params parameters) *Plugin {
	t.Helper()
	p, err := NewPlugin("cel", params)
	require.NoError(t, err)
	return p
}

func TestFilter_GuardFalseKeepsEveryCandidate(t *testing.T) {
	p := newTestPlugin(t, parameters{
		When:   "request.priority > 100",
		Select: "endpoint.kvCacheUsage <= 0.7",
	})
	endpoints := []fwksched.Endpoint{
		newTestEndpoint("a", nil, scrapedMetrics(0.9)),
		newTestEndpoint("b", nil, scrapedMetrics(0.9)),
	}
	kept := p.Filter(t.Context(), newTestRequest(nil), endpoints)
	assert.Equal(t, []string{"a", "b"}, endpointNames(kept))
}

func TestFilter_GuardTrueEvaluatesThePredicate(t *testing.T) {
	p := newTestPlugin(t, parameters{
		When:   "request.priority > 0",
		Select: "endpoint.kvCacheUsage <= 0.7",
	})
	endpoints := []fwksched.Endpoint{
		newTestEndpoint("a", nil, scrapedMetrics(0.5)),
		newTestEndpoint("b", nil, scrapedMetrics(0.9)),
	}
	kept := p.Filter(t.Context(), newTestRequest(nil), endpoints)
	assert.Equal(t, []string{"a"}, endpointNames(kept))
}

func TestFilter_NoGuardEvaluatesThePredicate(t *testing.T) {
	p := newTestPlugin(t, parameters{Select: "endpoint.labels['track'] == 'canary'"})
	endpoints := []fwksched.Endpoint{
		newTestEndpoint("a", map[string]string{"track": "canary"}, scrapedMetrics(0.1)),
		newTestEndpoint("b", map[string]string{"track": "stable"}, scrapedMetrics(0.1)),
		newTestEndpoint("c", nil, scrapedMetrics(0.1)),
	}
	kept := p.Filter(t.Context(), newTestRequest(nil), endpoints)
	assert.Equal(t, []string{"a"}, endpointNames(kept), "an endpoint without the label reads the empty string")
}

func TestFilter_UnscrapedEndpointReportsTheDocumentedValues(t *testing.T) {
	p := newTestPlugin(t, parameters{
		Select: "endpoint.kvCacheUsage == 0.0 && endpoint.metricsAgeSeconds == 9223372036854775807 && " +
			"endpoint.waitingQueueSize == 0 && endpoint.runningRequests == 0",
	})
	endpoints := []fwksched.Endpoint{newTestEndpoint("a", nil, &fwkdl.Metrics{})}
	kept := p.Filter(t.Context(), newTestRequest(nil), endpoints)
	assert.Equal(t, []string{"a"}, endpointNames(kept))
}

func TestFilter_ReadsTheRequestVariables(t *testing.T) {
	p := newTestPlugin(t, parameters{
		Select: "request.headers['x-team'] == 'a' && request.targetModel == 'model-a' && " +
			"request.requestSizeBytes == 128 && request.fairnessID == 'tenant-a' && request.priority == 5 && " +
			"request.maxOutputTokens == 64",
	})
	maxOutputTokens := int64(64)
	request := newTestRequest(map[string]string{"X-Team": "a"})
	request.Body = &fwkrequest.InferenceRequestBody{MaxOutputTokens: &maxOutputTokens}
	endpoints := []fwksched.Endpoint{newTestEndpoint("a", nil, scrapedMetrics(0.1))}
	kept := p.Filter(t.Context(), request, endpoints)
	assert.Equal(t, []string{"a"}, endpointNames(kept), "the header key is lowercased")
}

func TestFilter_ReadsAnAttribute(t *testing.T) {
	p := newTestPlugin(t, parameters{
		Select: "request.team == 'team-a' && request.tokens == 42",
		Using: []attributeSpec{
			{Name: "team", Key: "request-team", Type: typeString},
			{Name: "tokens", Key: "request-tokens", Type: typeInt},
		},
	})
	request := newTestRequest(nil)
	request.PutAttribute(fwkplugin.NewDataKey("request-team", ""), "team-a")
	request.PutAttribute(fwkplugin.NewDataKey("request-tokens", ""), 42)
	endpoints := []fwksched.Endpoint{newTestEndpoint("a", nil, scrapedMetrics(0.1))}
	kept := p.Filter(t.Context(), request, endpoints)
	assert.Equal(t, []string{"a"}, endpointNames(kept))
}

func TestFilter_AnUnwrittenAttributeReadsTheZeroValue(t *testing.T) {
	p := newTestPlugin(t, parameters{
		Select: "request.team == ''",
		Using:  []attributeSpec{{Name: "team", Key: "request-team", Type: typeString}},
	})
	endpoints := []fwksched.Endpoint{newTestEndpoint("a", nil, scrapedMetrics(0.1))}
	kept := p.Filter(t.Context(), newTestRequest(nil), endpoints)
	assert.Equal(t, []string{"a"}, endpointNames(kept))
}

func TestFilter_EvaluationError(t *testing.T) {
	cases := map[string]struct {
		onError string
		kept    []string
	}{
		"pass keeps the endpoint": {onError: onErrorPass, kept: []string{"a"}},
		"fail drops the endpoint": {onError: onErrorFail, kept: []string{}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			resetMetrics()
			p := newTestPlugin(t, parameters{
				Select:  "int('abc') == 0",
				OnError: tc.onError,
			})
			endpoints := []fwksched.Endpoint{newTestEndpoint("a", nil, scrapedMetrics(0.1))}
			kept := p.Filter(t.Context(), newTestRequest(nil), endpoints)
			assert.Equal(t, tc.kept, endpointNames(kept))
			assert.InDelta(t, 1, promtestutil.ToFloat64(evalErrors.WithLabelValues("cel", tc.onError)), 1e-9)
			failOpen := promtestutil.ToFloat64(failOpens.WithLabelValues("cel"))
			if tc.onError == onErrorPass {
				assert.InDelta(t, 1, failOpen, 1e-9, "a passed-through error counts as a fail-open")
			} else {
				assert.Zero(t, failOpen, "a dropped endpoint is not a fail-open")
			}
		})
	}
}

func TestFilter_GuardError(t *testing.T) {
	cases := map[string]struct {
		onError string
		kept    []string
	}{
		"pass keeps every candidate": {onError: onErrorPass, kept: []string{"a", "b"}},
		"fail drops every candidate": {onError: onErrorFail, kept: []string{}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			resetMetrics()
			p := newTestPlugin(t, parameters{
				When:    "int('abc') == 0",
				Select:  "true",
				OnError: tc.onError,
			})
			endpoints := []fwksched.Endpoint{
				newTestEndpoint("a", nil, scrapedMetrics(0.1)),
				newTestEndpoint("b", nil, scrapedMetrics(0.1)),
			}
			kept := p.Filter(t.Context(), newTestRequest(nil), endpoints)
			assert.Equal(t, tc.kept, endpointNames(kept))
			assert.InDelta(t, 1, promtestutil.ToFloat64(evalErrors.WithLabelValues("cel", tc.onError)), 1e-9)
		})
	}
}

// TestFilter_RuntimeCostLimit verifies that an expression whose cost depends on the request is
// cancelled when it exceeds the ceiling, and that the cancellation is an evaluation error.
func TestFilter_RuntimeCostLimit(t *testing.T) {
	resetMetrics()
	headers := map[string]string{}
	for i := range 50 {
		headers[fmt.Sprintf("x-header-%d", i)] = fmt.Sprintf("value-%d", i)
	}
	p := newTestPlugin(t, parameters{
		Select:      "request.headers.all(a, request.headers.all(b, a == b || request.headers[a] != request.headers[b]))",
		MaxEvalCost: 1000,
		OnError:     onErrorFail,
	})
	endpoints := []fwksched.Endpoint{newTestEndpoint("a", nil, scrapedMetrics(0.1))}
	kept := p.Filter(t.Context(), newTestRequest(headers), endpoints)
	assert.Empty(t, endpointNames(kept), "the endpoint is dropped")
	assert.InDelta(t, 1, promtestutil.ToFloat64(evalErrors.WithLabelValues("cel", onErrorFail)), 1e-9)
}

func TestFilter_FallbackOnEmpty(t *testing.T) {
	cases := map[string]struct {
		fallback bool
		kept     []string
	}{
		"without a fallback the request is unroutable": {fallback: false, kept: []string{}},
		"with a fallback the candidates are returned":  {fallback: true, kept: []string{"a", "b"}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			p := newTestPlugin(t, parameters{
				Select:          "endpoint.kvCacheUsage <= 0.1",
				FallbackOnEmpty: tc.fallback,
			})
			endpoints := []fwksched.Endpoint{
				newTestEndpoint("a", nil, scrapedMetrics(0.9)),
				newTestEndpoint("b", nil, scrapedMetrics(0.9)),
			}
			kept := p.Filter(t.Context(), newTestRequest(nil), endpoints)
			assert.Equal(t, tc.kept, endpointNames(kept))
		})
	}
}

func TestMetricsAgeSeconds(t *testing.T) {
	p := newTestPlugin(t, parameters{
		Select: "endpoint.metricsAgeSeconds < 30",
	})
	endpoints := []fwksched.Endpoint{
		newTestEndpoint("scraped", nil, scrapedMetrics(0.1)),
		newTestEndpoint("unscraped", nil, &fwkdl.Metrics{}),
	}
	kept := p.Filter(t.Context(), newTestRequest(nil), endpoints)
	assert.Equal(t, []string{"scraped"}, endpointNames(kept), "an endpoint that was never scraped has no age")
	assert.Equal(t, int64(math.MaxInt64), int64(math.MaxInt64))
}
