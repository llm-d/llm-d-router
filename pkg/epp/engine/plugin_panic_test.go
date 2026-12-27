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

package engine

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

type panicResponder struct{}

func (*panicResponder) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "resp", Name: "boom"}
}

func (*panicResponder) Respond(context.Context, *fwkrh.RequestLine, []fwkdl.Endpoint) (*fwkrh.LocalResponse, error) {
	panic("secret-responder")
}

type panicSessionParser struct {
	panicReq     bool
	panicResp    bool
	panicSalvage bool
	panicDecode  bool
	panicClaims  bool
}

func (*panicSessionParser) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "parser", Name: "boom"}
}

func (p *panicSessionParser) Claims() fwkrh.Claims {
	if p.panicClaims {
		panic("secret-claims")
	}
	return fwkrh.Claims{}
}

func (p *panicSessionParser) ParseRequest(context.Context, []byte, map[string]string) (*fwkrh.ParseResult, error) {
	if p.panicReq {
		panic("secret-parse-req")
	}
	return &fwkrh.ParseResult{Body: &fwkrequest.InferenceRequestBody{Model: "m"}}, nil
}

func (p *panicSessionParser) ParseResponse(context.Context, []byte, map[string]string, bool) (*fwkrh.ParsedResponse, error) {
	if p.panicResp {
		panic("secret-parse-resp")
	}
	return &fwkrh.ParsedResponse{}, nil
}

func (p *panicSessionParser) SSEUsageSalvage() (string, func([]byte) *fwkrequest.Usage) {
	if p.panicSalvage {
		panic("secret-salvage")
	}
	return "usage", func([]byte) *fwkrequest.Usage {
		if p.panicDecode {
			panic("secret-decode")
		}
		return &fwkrequest.Usage{PromptTokens: 3}
	}
}

type countingResponseDirector struct {
	mockRequestDirector
	responseBodyCalls int
}

func (d *countingResponseDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, _ bool) *requestcontrol.RequestContext {
	d.responseBodyCalls++
	return reqCtx
}

func resetEnginePanicMetrics(t *testing.T) {
	t.Helper()
	metrics.Register()
	metrics.Reset()
	t.Cleanup(metrics.Reset)
}

func TestSession_ResponderPanicFailsInternal(t *testing.T) {
	resetEnginePanicMetrics(t)
	later := &stubResponder{response: &fwkrh.LocalResponse{StatusCode: http.StatusOK}}
	logs := &strings.Builder{}
	ctx := log.IntoContext(t.Context(), logutil.NewTestLoggerWithWriter(logs))
	sess := NewSession(ctx, SessionDeps{
		Datastore:      &stubRequestDatastore{},
		Director:       &mockRequestDirector{},
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{&panicSessionParser{}}, logr.Discard()),
		Responders:     []fwkrh.Responder{&panicResponder{}, later},
	})
	defer sess.Close(ctx)

	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Headers: map[string]string{":method": http.MethodGet, ":path": "/v1/models"},
	})
	var e errcommon.Error
	require.ErrorAs(t, err, &e)
	assert.Equal(t, errcommon.Internal, e.Code)
	assert.Equal(t, "Responder plugin boom/resp panicked", e.Msg)
	assert.Zero(t, later.calls, "later responder must not run after panic")
	assert.Contains(t, logs.String(), "Plugin panicked")
	require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="Responder",plugin_name="boom",plugin_type="resp"} 1
`), "llm_d_epp_plugin_panics_total"))
}

func TestSession_ParseRequestPanicFailsInternalAndServesNext(t *testing.T) {
	resetEnginePanicMetrics(t)
	parser := &panicSessionParser{panicReq: true}
	deps := SessionDeps{
		Datastore:      &stubRequestDatastore{},
		Director:       &mockRequestDirector{},
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{parser}, logr.Discard()),
	}
	ctx := logutil.NewTestLoggerIntoContext(t.Context())
	headers := map[string]string{":method": http.MethodPost, ":path": "/v1/chat/completions"}

	sess := NewSession(ctx, deps)
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{Headers: headers, HasBody: true})
	require.NoError(t, err)
	_, err = sess.OnRequestBody(ctx, []byte(`{"model":"m"}`), nil)
	sess.Close(ctx)

	var e errcommon.Error
	require.ErrorAs(t, err, &e)
	assert.Equal(t, errcommon.Internal, e.Code, "parser panic must return 500, not 400")
	assert.Equal(t, "RequestParsing plugin boom/parser panicked", e.Msg)

	parser.panicReq = false
	next := NewSession(ctx, deps)
	_, err = next.OnRequestHeaders(ctx, RequestHeadersInput{Headers: headers, HasBody: true})
	require.NoError(t, err)
	_, err = next.OnRequestBody(ctx, []byte(`{"model":"m"}`), nil)
	next.Close(ctx)
	require.NoError(t, err)
	require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="RequestParsing",plugin_name="boom",plugin_type="parser"} 1
`), "llm_d_epp_plugin_panics_total"))

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var internalErrors float64
	for _, f := range families {
		if f.GetName() != "llm_d_epp_request_error_total" {
			continue
		}
		for _, m := range f.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "error_code" && l.GetValue() == errcommon.Internal {
					internalErrors += m.GetCounter().GetValue()
				}
			}
		}
	}
	assert.Equal(t, float64(1), internalErrors)
}

func TestSession_ParseResponsePanicContinuesAndLogsOnce(t *testing.T) {
	resetEnginePanicMetrics(t)
	parser := &panicSessionParser{panicResp: true}
	dir := &countingResponseDirector{}
	logs := &strings.Builder{}
	ctx := log.IntoContext(t.Context(), logutil.NewTestLoggerWithWriter(logs))
	sess := NewSession(ctx, SessionDeps{
		Datastore:      &stubRequestDatastore{},
		Director:       dir,
		ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{parser}, logr.Discard()),
	})
	defer sess.Close(ctx)
	sess.Parser = parser
	sess.ModelServerStreaming = true
	sess.Response.Headers = map[string]string{"content-type": "text/event-stream"}

	sess.OnResponseBodyChunk(ctx, []byte("data: 1\n\n"), false)
	sess.OnResponseBodyChunk(ctx, []byte("data: 2\n\n"), false)
	sess.OnResponseBodyChunk(ctx, []byte("data: 3\n\n"), true)

	assert.Equal(t, 3, dir.responseBodyCalls, "response body plugins still run on every chunk")
	assert.Equal(t, 1, strings.Count(logs.String(), "Plugin panicked"), "logs once per response")
	require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="ResponseParsing",plugin_name="boom",plugin_type="parser"} 3
`), "llm_d_epp_plugin_panics_total"))
}

func TestSession_SSEUsageSalvagerPanicsRecover(t *testing.T) {
	t.Run("setup_panic", func(t *testing.T) {
		resetEnginePanicMetrics(t)
		parser := &panicSessionParser{panicSalvage: true}
		ctx := logutil.NewTestLoggerIntoContext(t.Context())
		sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
		defer sess.Close(ctx)
		sess.Parser = parser

		salvageDroppedSSELine(ctx, sess, []byte(`data: {"usage":{"prompt_tokens":1}}`), false)
		salvageDroppedSSELine(ctx, sess, []byte("\n"), true)
		assert.Nil(t, sess.salvagedUsage)
		assert.True(t, sess.responseParserPanicked)
		require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="ResponseParsing",plugin_name="boom",plugin_type="parser"} 1
`), "llm_d_epp_plugin_panics_total"))
	})

	t.Run("decode_panic", func(t *testing.T) {
		resetEnginePanicMetrics(t)
		parser := &panicSessionParser{panicDecode: true}
		ctx := logutil.NewTestLoggerIntoContext(t.Context())
		sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
		defer sess.Close(ctx)
		sess.Parser = parser

		salvageDroppedSSELine(ctx, sess, []byte(`data: {"usage":{"prompt_tokens":1}}`), true)
		assert.Nil(t, sess.salvagedUsage)
		assert.True(t, sess.responseParserPanicked)
		require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="ResponseParsing",plugin_name="boom",plugin_type="parser"} 1
`), "llm_d_epp_plugin_panics_total"))
	})
}

type panicReadinessChecker struct{}

func (*panicReadinessChecker) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "ready", Name: "boom"}
}

func (*panicReadinessChecker) CheckReady() error { panic("secret-ready") }

type panicDiscovery struct {
	fwkdl.EndpointDiscovery
}

func (*panicDiscovery) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "disc", Name: "boom"}
}

func (*panicDiscovery) Ready() <-chan struct{} { panic("secret-disc") }

func TestEngine_ReadinessAndLivenessPanicsRecover(t *testing.T) {
	pool := datalayer.NewEndpointPool("default", "pool")
	pool.AppProtocol = v1.AppProtocolHTTP
	synced := datastore.NewDatastore(t.Context(), nil).WithEndpointPool(pool)

	t.Run("check_ready_panic", func(t *testing.T) {
		resetEnginePanicMetrics(t)
		logs := &strings.Builder{}
		eng := NewWithDependencies(Dependencies{
			Datastore:         synced,
			Director:          &mockRequestDirector{},
			ParserRegistry:    parsing.NewParserRegistry([]fwkrh.Parser{&panicSessionParser{}}, logr.Discard()),
			ReadinessCheckers: []fwkplugin.ReadinessChecker{&panicReadinessChecker{}},
			Logger:            logutil.NewTestLoggerWithWriter(logs),
		})

		err := eng.Ready()
		require.ErrorContains(t, err, "ReadinessChecker plugin boom/ready panicked")
		assert.NotContains(t, err.Error(), "secret-ready")
		assert.Contains(t, logs.String(), "Plugin panicked")
		require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="ReadinessChecker",plugin_name="boom",plugin_type="ready"} 1
`), "llm_d_epp_plugin_panics_total"))
	})

	t.Run("claims_panic", func(t *testing.T) {
		resetEnginePanicMetrics(t)
		logs := &strings.Builder{}
		parser := &panicSessionParser{}
		eng := NewWithDependencies(Dependencies{
			Datastore:      synced,
			Director:       &mockRequestDirector{},
			ParserRegistry: parsing.NewParserRegistry([]fwkrh.Parser{parser}, logr.Discard()),
			Logger:         logutil.NewTestLoggerWithWriter(logs),
		})
		parser.panicClaims = true

		assert.ErrorIs(t, eng.CheckLiveness(), errProtocolUnsupported)
		assert.Contains(t, logs.String(), "Plugin panicked")
		require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="RequestParsing",plugin_name="boom",plugin_type="parser"} 1
`), "llm_d_epp_plugin_panics_total"))
	})

	t.Run("endpoints_api_ready_panic", func(t *testing.T) {
		resetEnginePanicMetrics(t)
		ready := EndpointsAPIReady(synced, &panicDiscovery{}, true)
		assert.False(t, ready())
		require.NoError(t, testutil.GatherAndCompare(ctrlmetrics.Registry, strings.NewReader(`
# HELP llm_d_epp_plugin_panics_total [ALPHA] Total number of plugin panics recovered, by extension point, plugin type and plugin name.
# TYPE llm_d_epp_plugin_panics_total counter
llm_d_epp_plugin_panics_total{extension_point="ReadinessChecker",plugin_name="boom",plugin_type="disc"} 1
`), "llm_d_epp_plugin_panics_total"))
	})
}
