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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/propagation"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/util/sets"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

// correlationDeps enables the response headers under test.
func correlationDeps(traceparent bool) SessionDeps {
	return SessionDeps{
		Datastore:                 &stubRequestDatastore{},
		Director:                  &mockRequestDirector{},
		ParserRegistry:            newTestParserRegistry(),
		RequestIDResponseHeader:   true,
		TraceparentResponseHeader: traceparent,
	}
}

// sampledSpan returns a session span whose context a client can be pointed at.
func sampledSpan(t *testing.T) trace.Span {
	t.Helper()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample()))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, span := provider.Tracer("test").Start(context.Background(), "request")
	t.Cleanup(func() { span.End() })
	return span
}

func TestCorrelationHeaders_Options(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name            string
		requestID       bool
		traceparent     bool
		withSpan        bool
		clientID        string
		eppID           string
		wantRequestID   string
		wantTraceparent bool
	}{
		{name: "both_disabled", clientID: "req-1", eppID: "epp-1"},
		{name: "request_id_only", requestID: true, clientID: "req-1", eppID: "epp-1", wantRequestID: "req-1"},
		{
			name: "invalid_client_id_returns_the_epp_id", requestID: true,
			clientID: "bad id <script>", eppID: "epp-1", wantRequestID: "epp-1",
		},
		{name: "no_id_resolved_yet", requestID: true},
		{
			name: "traceparent_needs_a_span", requestID: true, traceparent: true,
			clientID: "req-1", eppID: "epp-1", wantRequestID: "req-1",
		},
		{
			name: "both_enabled", requestID: true, traceparent: true, withSpan: true,
			clientID: "req-1", eppID: "epp-1", wantRequestID: "req-1", wantTraceparent: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := NewSession(t.Context(), SessionDeps{
				RequestIDResponseHeader:   tt.requestID,
				TraceparentResponseHeader: tt.traceparent,
			})
			s.Request.ID = tt.eppID
			s.xRequestID = tt.clientID
			if tt.withSpan {
				s.span = sampledSpan(t)
			}

			requestID, traceparent := s.CorrelationHeaders()
			assert.Equal(t, tt.wantRequestID, requestID)
			if !tt.wantTraceparent {
				assert.Empty(t, traceparent)
				return
			}
			assert.Equal(t, formatTraceparent(s.span.SpanContext()), traceparent)
		})
	}
}

// The model server may set its own x-request-id. The EPP's resolved value is the
// one the client correlates against, and the client must receive exactly one,
// whatever case the upstream header arrived in.
func TestBuildResponseHeaderMutations_ReturnsOneRequestID(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name            string
		enabled         bool
		inbound         map[string]string
		upstreamKey     string
		wantRequestID   string
		wantUpstreamKey bool
	}{
		{name: "no_upstream_value", enabled: true, wantRequestID: "req-1"},
		{name: "replaces_the_upstream_value", enabled: true, upstreamKey: reqcommon.RequestIDHeaderKey, wantRequestID: "req-1"},
		{name: "replaces_a_mixed_case_upstream_value", enabled: true, upstreamKey: "X-Request-Id", wantRequestID: "req-1"},
		{
			// Envoy's snapshot carries the value the model server sent, so the copy
			// loop skips the header and only the correlation value re-adds it.
			name: "replaces_a_value_already_on_the_response", enabled: true,
			inbound:     map[string]string{reqcommon.RequestIDHeaderKey: "req-from-backend"},
			upstreamKey: reqcommon.RequestIDHeaderKey, wantRequestID: "req-1",
		},
		{
			// A response plugin that re-spells the header leaves a value the copy
			// loop cannot match against the snapshot.
			name: "replaces_a_mixed_case_value_beside_the_snapshot", enabled: true,
			inbound:     map[string]string{reqcommon.RequestIDHeaderKey: "req-from-backend"},
			upstreamKey: "X-Request-Id", wantRequestID: "req-1",
		},
		{
			name: "disabled_passes_the_upstream_value_through", upstreamKey: reqcommon.RequestIDHeaderKey,
			wantRequestID: "req-from-backend", wantUpstreamKey: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := NewSession(t.Context(), SessionDeps{RequestIDResponseHeader: tt.enabled})
			s.xRequestID = "req-1"
			s.Response = &s.resp
			s.Response.Headers = map[string]string{"x-model": "m"}
			if tt.upstreamKey != "" {
				s.Response.Headers[tt.upstreamKey] = "req-from-backend"
			}

			mutations := s.buildResponseHeaderMutations(tt.inbound, sets.New[string](), "", nil)

			assert.Equal(t, "m", mutations.Set["x-model"], "the EPP's own headers are untouched")
			assert.Equal(t, tt.wantRequestID, mutations.Set[reqcommon.RequestIDHeaderKey])
			if !tt.wantUpstreamKey && tt.upstreamKey != reqcommon.RequestIDHeaderKey {
				assert.NotContains(t, mutations.Set, tt.upstreamKey, "client must receive exactly one x-request-id")
			}
		})
	}
}

// A request the EPP answers itself is the one a user reports, so the reply
// carries the same correlation headers as a routed response.
func TestLocalReplies_CarryCorrelationHeaders(t *testing.T) {
	t.Parallel()

	t.Run("responder_answer", func(t *testing.T) {
		t.Parallel()
		own := map[string]string{
			reqcommon.HeaderContentType:    reqcommon.ContentTypeJSON,
			reqcommon.RequestIDHeaderKey:   "req-from-responder",
			reqcommon.TraceparentHeaderKey: "00-from-responder",
		}
		responder := &stubResponder{response: &fwkrh.LocalResponse{StatusCode: http.StatusOK, Headers: own}}
		deps := correlationDeps(true)
		deps.Responders = []fwkrh.Responder{responder}

		// The test binary installs no tracer provider, so the session's span names
		// a trace only when the request arrives under a parent.
		ctx := trace.ContextWithSpanContext(t.Context(), sampledSpan(t).SpanContext())
		sess := NewSession(ctx, deps)
		defer sess.Close(ctx)

		action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method: http.MethodGet,
			Path:   reqcommon.PathModels,
			Headers: map[string]string{
				":method": http.MethodGet, ":path": reqcommon.PathModels,
				reqcommon.RequestIDHeaderKey: "req-from-client",
			},
		})
		require.NoError(t, err)
		require.NotNil(t, action.Decision)
		require.NotNil(t, action.Decision.LocalReply)

		headers := action.Decision.LocalReply.Headers
		assert.Equal(t, "req-from-client", headers[reqcommon.RequestIDHeaderKey])
		traceparent := headers[reqcommon.TraceparentHeaderKey]
		require.NotEmpty(t, traceparent)
		assert.Equal(t, formatTraceparent(sess.span.SpanContext()), traceparent, "the responder's trace value is replaced")
		assert.Equal(t, reqcommon.ContentTypeJSON, headers[reqcommon.HeaderContentType], "the responder's own headers are kept")
		assert.Equal(t, "req-from-responder", own[reqcommon.RequestIDHeaderKey], "the responder's map is not written to")
	})

	t.Run("evicted_request", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, correlationDeps(true))
		sess.xRequestID = "req-evicted"
		sess.span = sampledSpan(t)
		sess.evicted = true

		reply := sess.EvictionReply()
		require.NotNil(t, reply)
		assert.Equal(t, "req-evicted", reply.Headers[reqcommon.RequestIDHeaderKey])
		assert.Equal(t, formatTraceparent(sess.span.SpanContext()), reply.Headers[reqcommon.TraceparentHeaderKey])
		assert.Equal(t, reqcommon.ContentTypeJSON, reply.Headers[reqcommon.HeaderContentType])
		assert.Contains(t, string(reply.Body), "request_id: req-evicted")
	})

	t.Run("epp_answered_request", func(t *testing.T) {
		t.Parallel()
		deps := correlationDeps(false)
		deps.Director = &hookDirector{onRequest: func(_ context.Context, reqCtx *requestcontrol.RequestContext) {
			reqCtx.AnswerStatus = http.StatusNoContent
		}}

		ctx := t.Context()
		sess := NewSession(ctx, deps)
		defer sess.Close(ctx)

		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method: http.MethodPost,
			Path:   reqcommon.PathCompletions,
			Headers: map[string]string{
				":method": http.MethodPost, ":path": reqcommon.PathCompletions,
				reqcommon.RequestIDHeaderKey: "req-answered",
			},
			HasBody: true,
		})
		require.NoError(t, err)

		decision, err := sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
		require.NoError(t, err)
		require.Equal(t, DecisionLocalReply, decision.Kind)
		require.NotNil(t, decision.LocalReply)
		assert.Equal(t, http.StatusNoContent, decision.LocalReply.StatusCode)
		assert.Equal(t, "req-answered", decision.LocalReply.Headers[reqcommon.RequestIDHeaderKey])
	})
}

// A reply built before the request ID is resolved has nothing to correlate and
// must not gain an empty header.
func TestWithCorrelationHeaders_NothingToAdd(t *testing.T) {
	t.Parallel()

	s := NewSession(t.Context(), SessionDeps{})
	assert.Nil(t, s.withCorrelationHeaders(nil))

	own := map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON}
	assert.Equal(t, own, s.withCorrelationHeaders(own))

	enabled := NewSession(t.Context(), SessionDeps{RequestIDResponseHeader: true})
	assert.Nil(t, enabled.withCorrelationHeaders(nil), "no resolved request ID is no header")
}

// formatTraceparent stands in for an Inject call on the W3C propagator, so it
// has to render exactly what that propagator writes, including which flag bits
// survive: masking the sampled bit alone would drop the random-trace-ID flag.
func TestFormatTraceparentMatchesW3CPropagator(t *testing.T) {
	t.Parallel()

	traceID, err := trace.TraceIDFromHex("4bf92f3577b34da6a3ce929d0e0e4736")
	require.NoError(t, err)
	spanID, err := trace.SpanIDFromHex("00f067aa0b0902b7")
	require.NoError(t, err)

	for _, tt := range []struct {
		name  string
		flags trace.TraceFlags
	}{
		{name: "no_flags"},
		{name: "sampled", flags: trace.FlagsSampled},
		{name: "random_trace_id", flags: trace.FlagsRandom},
		{name: "sampled_and_random", flags: trace.FlagsSampled | trace.FlagsRandom},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			sc := trace.NewSpanContext(trace.SpanContextConfig{
				TraceID:    traceID,
				SpanID:     spanID,
				TraceFlags: tt.flags,
			})
			carrier := propagation.MapCarrier{}
			propagation.TraceContext{}.Inject(trace.ContextWithSpanContext(context.Background(), sc), carrier)

			require.Equal(t, carrier.Get(reqcommon.TraceparentHeaderKey), formatTraceparent(sc))
		})
	}
}

// With tracing disabled the span context is not valid, so there is no trace to
// point the client at and the header is omitted rather than returned empty.
func TestFormatTraceparentEmptyWithoutAValidSpanContext(t *testing.T) {
	t.Parallel()
	assert.Empty(t, formatTraceparent(trace.SpanContext{}))

	provider := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.NeverSample()))
	t.Cleanup(func() { require.NoError(t, provider.Shutdown(context.Background())) })
	_, span := provider.Tracer("test").Start(context.Background(), "request")
	defer span.End()
	assert.NotEmpty(t, formatTraceparent(span.SpanContext()), "an unsampled span still names its trace")
}
