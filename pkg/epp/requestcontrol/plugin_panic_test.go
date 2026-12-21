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

package requestcontrol

import (
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// panicPlugin implements the director's hooks, counts the calls per extension
// point, and panics in the hook named by panicIn.
type panicPlugin struct {
	name    string
	panicIn string
	calls   map[string]int
}

func newPanicPlugin(name, panicIn string) *panicPlugin {
	p := &panicPlugin{name: name, panicIn: panicIn, calls: map[string]int{}}
	datalayer.RegisterScopeSpecs([]fwkplugin.Plugin{p})
	return p
}

func (p *panicPlugin) hook(extensionPoint string) {
	p.calls[extensionPoint]++
	if p.panicIn == extensionPoint {
		panic("boom")
	}
}

func (p *panicPlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "panic", Name: p.name}
}

func (p *panicPlugin) RequestHeader(context.Context, *fwksched.InferenceRequest) error {
	p.hook(fwkrh.RequestHeaderExtensionPoint)
	return nil
}

func (p *panicPlugin) Screen(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	p.hook(fwkrh.ScreenerExtensionPoint)
	return endpoints
}

func (p *panicPlugin) Admit(context.Context, *fwksched.InferenceRequest, []fwksched.Endpoint) error {
	p.hook(fwkrh.AdmissionExtensionPoint)
	return nil
}

func (p *panicPlugin) PreRequest(context.Context, *fwksched.InferenceRequest, *fwksched.SchedulingResult) error {
	p.hook(fwkrh.PreRequestExtensionPoint)
	return nil
}

func (p *panicPlugin) RequestAbandoned(context.Context, *fwksched.InferenceRequest) {
	p.hook(fwkrh.RequestAbandonedExtensionPoint)
}

func (p *panicPlugin) ResponseHeader(context.Context, *fwksched.InferenceRequest, *fwkrh.Response, *fwkdl.EndpointMetadata) {
	p.hook(fwkrh.ResponseReceivedExtensionPoint)
}

func (p *panicPlugin) ResponseBody(context.Context, *fwksched.InferenceRequest, *fwkrh.Response, *fwkdl.EndpointMetadata) {
	p.hook(fwkrh.ResponseStreamingExtensionPoint)
}

// requirePluginPanics compares plugin_panics_total of the plugin "boom", by
// extension point.
func requirePluginPanics(t *testing.T, want map[string]float64) {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	got := map[string]float64{}
	for _, family := range families {
		if family.GetName() != "llm_d_epp_plugin_panics_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			labels := map[string]string{}
			for _, label := range metric.GetLabel() {
				labels[label.GetName()] = label.GetValue()
			}
			require.Equal(t, "panic/boom", labels["plugin_type"]+"/"+labels["plugin_name"])
			got[labels["extension_point"]] = metric.GetCounter().GetValue()
		}
	}
	require.Equal(t, want, got)
}

func handlePanicTestRequest(ctx context.Context, t *testing.T, director *Director) error {
	t.Helper()
	reqCtx, request := requestHandlingTestRequest(t, "plugin-panic")
	parsed, err := reqCtx.Parser.ParseRequest(ctx, request.RawBody, request.Headers)
	require.NoError(t, err)
	_, err = director.HandleRequest(ctx, reqCtx, parsed.Body)
	return err
}

// A hook that decides on the request fails it when it panics, and the director
// serves the next one.
func TestDirector_PluginPanicFailsRequest(t *testing.T) {
	metrics.Register()
	// In the order in which the director calls them.
	tests := []struct{ name, extensionPoint string }{
		{name: "request_header", extensionPoint: fwkrh.RequestHeaderExtensionPoint},
		{name: "screener", extensionPoint: fwkrh.ScreenerExtensionPoint},
		{name: "admission", extensionPoint: fwkrh.AdmissionExtensionPoint},
		{name: "pre_request", extensionPoint: fwkrh.PreRequestExtensionPoint},
	}
	for i, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			extensionPoint := tc.extensionPoint
			plugin := newPanicPlugin("boom", extensionPoint)
			director, ctx := newSinglePodDirectorWith(t, &mockScheduler{scheduleResults: singlePodSchedulingResult()}, NewConfig().
				WithRequestHeaderPlugins(plugin).WithScreeners(plugin).WithAdmissionPlugins(plugin).WithPreRequestPlugins(plugin))

			var e errcommon.Error
			require.ErrorAs(t, handlePanicTestRequest(ctx, t, director), &e)
			assert.Equal(t, errcommon.Internal, e.Code)
			assert.Equal(t, extensionPoint+" plugin boom/panic panicked", e.Msg)
			requirePluginPanics(t, map[string]float64{extensionPoint: 1})
			for j, hook := range tests {
				want := 1
				if j > i {
					want = 0
				}
				assert.Equal(t, want, plugin.calls[hook.extensionPoint], hook.name)
			}
			assert.Equal(t, 1, plugin.calls[fwkrh.RequestAbandonedExtensionPoint])

			plugin.panicIn = ""
			require.NoError(t, handlePanicTestRequest(ctx, t, director))
		})
	}
}

// A plugin that panics while it releases a request's state must not keep the
// others from releasing theirs, or change the request's own error.
func TestDirector_RequestAbandonedPanic(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	boom, other := newPanicPlugin("boom", fwkrh.RequestAbandonedExtensionPoint), newPanicPlugin("other", "")
	denied := errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "shed"}
	director, ctx := newSinglePodDirectorWith(t, &mockScheduler{}, NewConfig().
		WithRequestHeaderPlugins(boom, other).WithAdmissionPlugins(newMockAdmissionPlugin("deny", denied)))

	require.Equal(t, denied, handlePanicTestRequest(ctx, t, director))
	assert.Equal(t, 1, other.calls[fwkrh.RequestAbandonedExtensionPoint])
	requirePluginPanics(t, map[string]float64{fwkrh.RequestAbandonedExtensionPoint: 1})
}

type immediateHeaderPanicPlugin struct{ *panicPlugin }

func (p immediateHeaderPanicPlugin) ImmediateResponseHeader(_ context.Context, _ *fwksched.InferenceRequest,
	headers map[string]string, _ *fwkdl.EndpointMetadata) {
	p.hook(fwkrh.ResponseReceivedExtensionPoint)
	headers["x-stamped-by"] = p.name
}

// A plugin that panics while it stamps the headers of an error response, here
// the one for a panic in PreRequest, changes neither the error nor the headers
// of the other plugins.
func TestDirector_ImmediateResponseHeaderPanic(t *testing.T) {
	metrics.Register()
	metrics.Reset()
	boom, other := newPanicPlugin("boom", fwkrh.ResponseReceivedExtensionPoint), newPanicPlugin("other", "")
	director, ctx := newSinglePodDirectorWith(t, &mockScheduler{scheduleResults: singlePodSchedulingResult()}, NewConfig().
		WithPreRequestPlugins(newPanicPlugin("boom", fwkrh.PreRequestExtensionPoint)).
		WithResponseReceivedPlugins(immediateHeaderPanicPlugin{boom}, immediateHeaderPanicPlugin{other}))

	var e errcommon.Error
	require.ErrorAs(t, handlePanicTestRequest(ctx, t, director), &e)
	assert.Equal(t, errcommon.Internal, e.Code)
	assert.Equal(t, "PreRequest plugin boom/panic panicked", e.Msg)
	assert.Equal(t, map[string]string{"x-stamped-by": "other"}, e.Headers)
	requirePluginPanics(t, map[string]float64{fwkrh.PreRequestExtensionPoint: 1, fwkrh.ResponseReceivedExtensionPoint: 1})
}

// The response hooks have no error to return: the response goes on, the other
// plugins run, and the plugin that panicked is called again, also at the end of
// the stream, where plugins release what they hold for the request.
func TestDirector_ResponsePluginPanic(t *testing.T) {
	metrics.Register()
	const chunks = 3
	for _, tc := range []struct {
		name, extensionPoint string
		wantCalls            int
	}{
		{name: "response_header", extensionPoint: fwkrh.ResponseReceivedExtensionPoint, wantCalls: 1},
		{name: "response_body", extensionPoint: fwkrh.ResponseStreamingExtensionPoint, wantCalls: chunks + 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			metrics.Reset()
			extensionPoint, wantCalls := tc.extensionPoint, tc.wantCalls
			boom, other := newPanicPlugin("boom", extensionPoint), newPanicPlugin("other", "")
			director := NewDirectorWithConfig(nil, &mockScheduler{}, nil, nil, NewConfig().
				WithResponseReceivedPlugins(boom, other).WithResponseStreamingPlugins(boom, other), "")
			logs := &strings.Builder{}
			ctx := log.IntoContext(t.Context(), logutil.NewTestLoggerWithWriter(logs))

			reqCtx := newResponseBodyTestRequestContext("plugin-panic")
			director.HandleResponseHeader(ctx, reqCtx)
			for range chunks {
				director.HandleResponseBody(ctx, reqCtx, false)
			}
			director.HandleResponseBody(ctx, reqCtx, true)

			assert.Equal(t, wantCalls, boom.calls[extensionPoint])
			assert.Equal(t, boom.calls, other.calls)
			requirePluginPanics(t, map[string]float64{extensionPoint: float64(wantCalls)})
			assert.Equal(t, 1, strings.Count(logs.String(), "Plugin panicked"), "logged once per response")
			assert.Contains(t, logs.String(), `"stack": "goroutine `)
		})
	}
}
