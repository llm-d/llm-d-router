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

package engine

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/http"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/baggage"
	otelcodes "go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

type stubRequestDatastore struct {
	endpoints []fwkdl.Endpoint
}

func (d *stubRequestDatastore) PoolGet() (*datalayer.EndpointPool, error) {
	return &datalayer.EndpointPool{}, nil
}

func (d *stubRequestDatastore) PodList(_ func(fwkdl.Endpoint) bool) []fwkdl.Endpoint {
	return d.endpoints
}

type stubResponder struct {
	response *fwkrh.LocalResponse
	err      error
	calls    int
}

func (*stubResponder) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "test-responder", Name: "test-responder"}
}

func (r *stubResponder) Respond(_ context.Context, _ *fwkrh.RequestLine, _ []fwkdl.Endpoint) (*fwkrh.LocalResponse, error) {
	r.calls++
	return r.response, r.err
}

type mockRequestDirector struct {
	noopDirector
	endpoint *fwkdl.EndpointMetadata
	rank     string
}

func defaultSessionEndpoint() *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{Address: "1.2.3.4", Port: "80"}
}

func (m *mockRequestDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	ep := defaultSessionEndpoint()
	reqCtx.TargetEndpoint = net.JoinHostPort(ep.GetIPAddress(), ep.GetPort())
	if m.rank != "" {
		reqCtx.Request.Headers[routing.DataParallelRankHeader] = m.rank
	}
	return reqCtx, nil
}

func (m *mockRequestDirector) GetRandomEndpoint() *fwkdl.EndpointMetadata {
	if m.endpoint != nil {
		return m.endpoint
	}
	return defaultSessionEndpoint()
}

type emptyPoolSessionDirector struct {
	noopDirector
}

func (*emptyPoolSessionDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	return reqCtx, errcommon.Error{
		Code:    errcommon.ServiceUnavailable,
		Msg:     "no pods available in datastore",
		Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
	}
}

type schedulingSessionDirector struct {
	noopDirector
	handleRequestCalls int
	handleRequestBody  *fwkrequest.InferenceRequestBody
}

func (d *schedulingSessionDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.handleRequestCalls++
	d.handleRequestBody = body
	ep := defaultSessionEndpoint()
	reqCtx.TargetEndpoint = net.JoinHostPort(ep.GetIPAddress(), ep.GetPort())
	return reqCtx, nil
}

func grpcSessionRegistry(t *testing.T) *parsing.ParserRegistry {
	t.Helper()
	registry := parsing.NewParserRegistry([]fwkrh.Parser{
		vllminference.NewVllmInferenceParser(), anthropic.NewAnthropicParser(), passthrough.NewPassthroughParser(),
	}, logr.Discard())
	methods, err := reqcommon.NewGRPCMethodAllowlist([]string{"/vllm.Control/GetModelInfo"})
	require.NoError(t, err)
	registry.SetGRPCMethodAllowlist(methods)
	return registry
}

// clientControlHeaders are the input control and output injection names,
// aliases included, left unset on an unsampled request.
var clientControlHeaders = sets.List(request.InputControlHeaders.
	Union(request.OutputInjectionHeaders).
	Difference(sets.New(
		metadata.DestinationEndpointKey,
		tracing.FairnessIDHandoffHeader,
		tracing.FairnessSourceHandoffHeader,
	)))

func TestSessionOnRequestHeaders_NormalizationAndControlAliases(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name          string
		headers       map[string]string
		wantHeaders   map[string]string
		wantAbsent    []string
		wantObjective string
		wantTarget    string
	}{
		{
			name: "prefers_new_control_headers_over_old_aliases",
			headers: map[string]string{
				metadata.OldObjectiveKey:        "old-objective",
				metadata.ObjectiveKey:           "new-objective",
				metadata.OldModelNameRewriteKey: "old-model",
				metadata.ModelNameRewriteKey:    "new-model",
			},
			wantObjective: "new-objective",
			wantTarget:    "new-model",
		},
		{
			name: "falls_back_to_old_aliases_when_new_headers_empty",
			headers: map[string]string{
				metadata.ObjectiveKey:           "",
				metadata.OldObjectiveKey:        "old-objective",
				metadata.ModelNameRewriteKey:    "",
				metadata.OldModelNameRewriteKey: "old-model",
			},
			wantObjective: "old-objective",
			wantTarget:    "old-model",
		},
		{
			name: "preserves_caller_auth_header_on_ingress",
			headers: map[string]string{
				reqcommon.TrustedCallerAuthHeaderKey: "v1=1764878400.deadbeef",
			},
			wantHeaders: map[string]string{
				reqcommon.TrustedCallerAuthHeaderKey: "v1=1764878400.deadbeef",
			},
		},
		{
			name: "drops_client_supplied_internal_routing_headers",
			headers: map[string]string{
				routing.PrefillEndpointHeader:         "10.0.0.1:9090",
				routing.EncoderEndpointsHeader:        "10.0.0.2:9090",
				routing.DataParallelEndpointHeader:    "10.0.0.3:9090",
				routing.KVCachePrefillHeader:          "10.0.0.1:7777",
				routing.KVCacheSourceHeader:           "10.0.0.4:7777",
				routing.LegacyKVCacheSourceHeaders[0]: "10.0.0.4:8000",
				routing.LegacyKVCacheSourceHeaders[1]: "10.0.0.4:8000",
				"x-test":                              "val",
			},
			wantHeaders: map[string]string{"x-test": "val"},
			wantAbsent: []string{
				routing.PrefillEndpointHeader,
				routing.EncoderEndpointsHeader,
				routing.DataParallelEndpointHeader,
				routing.KVCachePrefillHeader,
				routing.KVCacheSourceHeader,
				routing.LegacyKVCacheSourceHeaders[0],
				routing.LegacyKVCacheSourceHeaders[1],
			},
		},
		{
			name: "drops_client_sglang_override_headers",
			headers: map[string]string{
				reqcommon.SGLangOverrideBootstrapHostHeaderKey:       "10.0.0.9",
				reqcommon.SGLangOverrideBootstrapPortHeaderKey:       "8998",
				reqcommon.SGLangOverrideBootstrapRoomHeaderKey:       "42",
				reqcommon.SGLangOverrideRoutedDPRankHeaderKey:        "2",
				reqcommon.SGLangOverrideDisaggPrefillDPRankHeaderKey: "3",
				"x-test":                     "val",
				reqcommon.RequestIDHeaderKey: "req-1",
			},
			wantHeaders: map[string]string{"x-test": "val", reqcommon.RequestIDHeaderKey: "req-1"},
			wantAbsent:  reqcommon.SGLangOverrideHeaderKeys,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
			defer sess.Close(ctx)

			action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:  http.MethodPost,
				Path:    reqcommon.PathCompletions,
				Headers: tc.headers,
				HasBody: true,
			})
			require.NoError(t, err)
			require.True(t, action.NeedBody)
			assert.Equal(t, tc.wantObjective, sess.ObjectiveKey)
			assert.Equal(t, tc.wantTarget, sess.TargetModelName)
			for k, v := range tc.wantHeaders {
				assert.Equal(t, v, sess.Request.Headers[k])
			}
			for _, k := range tc.wantAbsent {
				assert.NotContains(t, sess.Request.Headers, k)
			}
		})
	}
}

func TestSessionOnRequestHeaders_DuplicateCallRejected(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
	defer sess.Close(ctx)

	assert.Equal(t, logr.Discard(), sess.Logger())

	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    reqcommon.PathCompletions,
		Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions},
		HasBody: true,
	})
	require.NoError(t, err)

	_, err = sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    reqcommon.PathCompletions,
		HasBody: true,
	})
	var epErr errcommon.Error
	require.ErrorAs(t, err, &epErr)
	assert.Equal(t, errcommon.BadRequest, epErr.Code)
}

func TestSessionOnRequestHeaders_Responders(t *testing.T) {
	t.Parallel()

	t.Run("answers_get", func(t *testing.T) {
		t.Parallel()
		responder := &stubResponder{response: &fwkrh.LocalResponse{
			StatusCode: http.StatusOK,
			Headers:    map[string]string{"content-type": "application/json"},
			Body:       []byte(`{"object":"list"}`),
		}}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Datastore:  &stubRequestDatastore{},
			Director:   &mockRequestDirector{},
			Responders: []fwkrh.Responder{responder},
		})
		defer sess.Close(ctx)

		action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodGet,
			Path:    reqcommon.PathModels,
			Headers: map[string]string{":method": http.MethodGet, ":path": reqcommon.PathModels},
		})
		require.NoError(t, err)
		assert.Equal(t, 1, responder.calls)
		require.False(t, action.NeedBody)
		require.NotNil(t, action.Decision)
		assert.Equal(t, DecisionLocalReply, action.Decision.Kind)
		require.NotNil(t, action.Decision.LocalReply)
		assert.Equal(t, http.StatusOK, action.Decision.LocalReply.StatusCode)
		assert.Equal(t, map[string]string{"content-type": "application/json"}, action.Decision.LocalReply.Headers)
		assert.Equal(t, []byte(`{"object":"list"}`), action.Decision.LocalReply.Body)
	})

	t.Run("defaults_zero_status_and_handles_nil_datastore", func(t *testing.T) {
		t.Parallel()
		responder := &stubResponder{response: &fwkrh.LocalResponse{}}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Director:   &mockRequestDirector{},
			Responders: []fwkrh.Responder{responder},
		})
		defer sess.Close(ctx)

		action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodGet,
			Path:    reqcommon.PathModels,
			Headers: map[string]string{":method": http.MethodGet, ":path": reqcommon.PathModels},
		})
		require.NoError(t, err)
		assert.Equal(t, 1, responder.calls)
		require.NotNil(t, action.Decision)
		assert.Equal(t, DecisionLocalReply, action.Decision.Kind)
		assert.Equal(t, http.StatusOK, action.Decision.LocalReply.StatusCode)
	})

	t.Run("returns_responder_error", func(t *testing.T) {
		t.Parallel()
		responder := &stubResponder{err: errcommon.Error{
			Code: errcommon.ServiceUnavailable,
			Msg:  "model data unavailable",
		}}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Datastore:  &stubRequestDatastore{},
			Director:   &mockRequestDirector{},
			Responders: []fwkrh.Responder{responder},
		})
		defer sess.Close(ctx)

		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodGet,
			Path:    reqcommon.PathModels,
			Headers: map[string]string{":method": http.MethodGet, ":path": reqcommon.PathModels},
		})
		require.Error(t, err)
		assert.Equal(t, errcommon.ServiceUnavailable, errcommon.CanonicalCode(err))
		assert.Equal(t, 1, responder.calls)
	})

	t.Run("declining_responder_falls_back_to_random_endpoint", func(t *testing.T) {
		t.Parallel()
		responder := &stubResponder{}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Datastore:  &stubRequestDatastore{},
			Director:   &mockRequestDirector{},
			Responders: []fwkrh.Responder{responder},
		})
		defer sess.Close(ctx)

		action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodGet,
			Path:    reqcommon.PathModels,
			Headers: map[string]string{":method": http.MethodGet, ":path": reqcommon.PathModels},
		})
		require.NoError(t, err)
		assert.Equal(t, 1, responder.calls)
		require.NotNil(t, action.Decision)
		assert.Equal(t, DecisionRoute, action.Decision.Kind)
		assert.Equal(t, "1.2.3.4:80", action.Decision.HeaderMutations.Set[metadata.DestinationEndpointKey])
	})

	t.Run("does_not_offer_post_to_responder", func(t *testing.T) {
		t.Parallel()
		responder := &stubResponder{response: &fwkrh.LocalResponse{StatusCode: http.StatusOK}}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Datastore:  &stubRequestDatastore{},
			Director:   &mockRequestDirector{},
			Responders: []fwkrh.Responder{responder},
		})
		defer sess.Close(ctx)

		action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodPost,
			Path:    reqcommon.PathModels,
			Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathModels},
		})
		require.NoError(t, err)
		assert.Zero(t, responder.calls)
		require.NotNil(t, action.Decision)
		assert.Equal(t, DecisionRoute, action.Decision.Kind)
	})

	t.Run("answers_models_get_with_te_trailers", func(t *testing.T) {
		t.Parallel()
		responder := &stubResponder{response: &fwkrh.LocalResponse{
			StatusCode: http.StatusOK,
			Headers:    map[string]string{"content-type": "application/json"},
			Body:       []byte(`{"object":"list"}`),
		}}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Datastore:      &stubRequestDatastore{},
			Director:       &mockRequestDirector{},
			ParserRegistry: grpcSessionRegistry(t),
			Responders:     []fwkrh.Responder{responder},
		})
		defer sess.Close(ctx)

		action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method: http.MethodGet,
			Path:   reqcommon.PathModels,
			Headers: map[string]string{
				":method": http.MethodGet,
				":path":   reqcommon.PathModels,
				"te":      "trailers",
			},
		})
		require.NoError(t, err)
		assert.Equal(t, 1, responder.calls)
		require.NotNil(t, action.Decision)
		assert.Equal(t, DecisionLocalReply, action.Decision.Kind)
		assert.Equal(t, http.StatusOK, action.Decision.LocalReply.StatusCode)
	})
}

func TestSessionBuildRequestHeaderMutations_InjectsTraceContext(t *testing.T) {
	prevProvider := otel.GetTracerProvider()
	prevProp := otel.GetTextMapPropagator()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample()))
	otel.SetTracerProvider(provider)
	tracing.InitTextMapPropagator()
	t.Cleanup(func() {
		otel.SetTracerProvider(prevProvider)
		otel.SetTextMapPropagator(prevProp)
		_ = provider.Shutdown(context.Background())
	})

	const clientTraceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
	ctx, span := tracing.Tracer("test").Start(context.Background(), "request", trace.WithSpanKind(trace.SpanKindServer))
	defer span.End()

	sess := NewSession(ctx, SessionDeps{})
	sess.TargetEndpoint = "1.2.3.4:8080"
	sess.Request.Headers = map[string]string{
		"traceparent": clientTraceparent,
		"x-user-data": "important",
	}

	mut := sess.buildRequestHeaderMutations(ctx, nil, nil)
	gotHeaders := make(map[string]string, len(mut.Set))
	traceparentCount := 0
	for k, v := range mut.Set {
		lk := strings.ToLower(k)
		gotHeaders[lk] = v
		if lk == "traceparent" {
			traceparentCount++
		}
	}

	traceparent := gotHeaders["traceparent"]
	require.NotEmpty(t, traceparent)
	require.Equal(t, 1, traceparentCount)
	require.Contains(t, traceparent, span.SpanContext().TraceID().String())
	require.NotContains(t, traceparent, "0af7651916cd43dd8448eb211c80319c")
	assert.Equal(t, "important", gotHeaders["x-user-data"])
}

func TestSessionBuildRequestHeaderMutations_Sanitization(t *testing.T) {
	t.Parallel()
	sess := NewSession(t.Context(), SessionDeps{})
	sess.TargetEndpoint = "1.2.3.4:8080"
	sess.RequestSize = 123
	sess.Request.Headers = map[string]string{
		"x-user-data":                   "important",
		metadata.ObjectiveKey:           "sensitive-objective-id",
		metadata.OldObjectiveKey:        "old-sensitive-objective-id",
		metadata.DestinationEndpointKey: "1.1.1.1:666",
		"content-length":                "99999",
		"traceparent":                   "00-deadbeefdeadbeefdeadbeefdeadbeef-deadbeefdeadbeef-01",
	}

	mut := sess.buildRequestHeaderMutations(t.Context(), nil, nil)

	assert.Contains(t, mut.Set, "x-user-data")
	assert.NotContains(t, mut.Set, metadata.ObjectiveKey)
	assert.NotContains(t, mut.Set, metadata.OldObjectiveKey)
	assert.Equal(t, "1.2.3.4:8080", mut.Set[metadata.DestinationEndpointKey])
	assert.Equal(t, "123", mut.Set["Content-Length"])
	assert.NotContains(t, mut.Set, "traceparent")
}

func TestSessionBuildRequestHeaderMutations_HubForwardsInputControlHeaders(t *testing.T) {
	t.Parallel()

	client := map[string]string{
		"x-user-data":                         "important",
		metadata.ObjectiveKey:                 "premium",
		metadata.FlowFairnessIDKey:            "tenant-a",
		metadata.InferenceTTLHeaderKey:        "30s",
		reqcommon.RevisionDecisionIDHeaderKey: "rev-7",
		reqcommon.UnsanitizedBodyHeaderKey:    "true",
		reqcommon.TrustedCallerAuthHeaderKey:  "v1=1764878400.deadbeef",
		metadata.DestinationEndpointKey:       "1.1.1.1:666",
	}
	inputControl := []string{
		metadata.ObjectiveKey,
		metadata.FlowFairnessIDKey,
		metadata.InferenceTTLHeaderKey,
		reqcommon.RevisionDecisionIDHeaderKey,
		reqcommon.UnsanitizedBodyHeaderKey,
	}
	mutate := func(forward bool, resolvedTenant string) (map[string]string, []string) {
		sess := NewSession(t.Context(), SessionDeps{ForwardInputControlHeaders: forward})
		sess.TargetEndpoint = "1.2.3.4:8080"
		sess.Request.Headers = maps.Clone(client)
		sess.SchedulingRequest = &fwksched.InferenceRequest{FairnessID: resolvedTenant}
		mut := sess.buildRequestHeaderMutations(t.Context(), nil, nil)
		set := make(map[string]string, len(mut.Set))
		for k, v := range mut.Set {
			lk := strings.ToLower(k)
			_, dup := set[lk]
			assert.False(t, dup, "%s set twice", lk)
			set[lk] = v
		}
		return set, mut.Remove
	}

	t.Run("model_server_epp_strips_input_control_headers", func(t *testing.T) {
		t.Parallel()
		set, removed := mutate(false, "tenant-a")
		assert.Equal(t, "important", set["x-user-data"])
		assert.Equal(t, "1.2.3.4:8080", set[metadata.DestinationEndpointKey])
		for _, key := range inputControl {
			assert.NotContains(t, set, key)
			assert.Contains(t, removed, key)
		}
		assert.NotContains(t, set, reqcommon.TrustedCallerAuthHeaderKey)
		assert.Contains(t, removed, reqcommon.TrustedCallerAuthHeaderKey)
	})

	t.Run("hub_forwards_every_input_control_header", func(t *testing.T) {
		t.Parallel()
		set, removed := mutate(true, "tenant-a")
		assert.Equal(t, "important", set["x-user-data"])
		assert.Equal(t, "1.2.3.4:8080", set[metadata.DestinationEndpointKey])
		for _, key := range inputControl {
			assert.Equal(t, client[key], set[key], "hub forwards %s", key)
			assert.NotContains(t, removed, key)
		}
		assert.NotContains(t, set, reqcommon.TrustedCallerAuthHeaderKey)
		assert.Contains(t, removed, reqcommon.TrustedCallerAuthHeaderKey)
	})

	t.Run("hub_forwards_client_tenant_not_resolved", func(t *testing.T) {
		t.Parallel()
		set, _ := mutate(true, "tenant-a/agent-42")
		assert.Equal(t, "tenant-a", set[metadata.FlowFairnessIDKey])
	})
}

func TestSessionBuildRequestHeaderMutations_AttributionHandoff(t *testing.T) {
	t.Parallel()

	spanContext := func(flags trace.TraceFlags) trace.SpanContext {
		return trace.NewSpanContext(trace.SpanContextConfig{
			TraceID:    trace.TraceID{1},
			SpanID:     trace.SpanID{1},
			TraceFlags: flags,
		})
	}
	handoff := []string{tracing.FairnessIDHandoffHeader, tracing.FairnessSourceHandoffHeader}

	tests := []struct {
		name        string
		sampled     bool
		attributed  bool
		wantHandoff bool
	}{
		{name: "sampled_trace_hands_off_identity", sampled: true, attributed: true, wantHandoff: true},
		{name: "unsampled_trace_removes_client_copies", sampled: false, attributed: true},
		{name: "no_resolved_identity_removes_client_copies", sampled: true, attributed: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			flags := trace.TraceFlags(0)
			if tc.sampled {
				flags = trace.FlagsSampled
			}
			ctx := trace.ContextWithSpanContext(t.Context(), spanContext(flags))
			if tc.attributed {
				ctx = tracing.BeginRequestAttribution(ctx, "")
				tracing.SetRequestAttribution(ctx, "agent-7", tracing.AttributionSourceAgentIdentity)
			}
			sess := NewSession(ctx, SessionDeps{})
			sess.TargetEndpoint = "1.2.3.4:8080"
			sess.Request.Headers = map[string]string{
				tracing.FairnessIDHandoffHeader:     "forged",
				tracing.FairnessSourceHandoffHeader: tracing.AttributionSourceHeader,
			}

			mut := sess.buildRequestHeaderMutations(ctx, nil, nil)
			if tc.wantHandoff {
				assert.Equal(t, "agent-7", mut.Set[tracing.FairnessIDHandoffHeader])
				assert.Equal(t, tracing.AttributionSourceAgentIdentity, mut.Set[tracing.FairnessSourceHandoffHeader])
				assert.NotContains(t, mut.Remove, tracing.FairnessIDHandoffHeader)
				assert.NotContains(t, mut.Remove, tracing.FairnessSourceHandoffHeader)
				return
			}
			for _, h := range handoff {
				assert.NotContains(t, mut.Set, h)
				assert.Contains(t, mut.Remove, h)
			}
		})
	}
}

func TestSessionBuildRequestDynamicMetadata_MergeAndEndpointScores(t *testing.T) {
	t.Parallel()

	t.Run("merges_existing_response_dynamic_metadata", func(t *testing.T) {
		t.Parallel()
		sess := NewSession(t.Context(), SessionDeps{})
		sess.TargetEndpoint = "1.2.3.4:8080"
		sess.Response.DynamicMetadata = &structpb.Struct{
			Fields: map[string]*structpb.Value{
				"existing_namespace": {
					Kind: &structpb.Value_StructValue{
						StructValue: &structpb.Struct{
							Fields: map[string]*structpb.Value{
								"existing_key": {Kind: &structpb.Value_StringValue{StringValue: "existing_value"}},
							},
						},
					},
				},
			},
		}

		dynMeta := sess.buildRequestDynamicMetadata()
		existingNS, ok := dynMeta.Fields["existing_namespace"]
		require.True(t, ok)
		existingKey, ok := existingNS.GetStructValue().Fields["existing_key"]
		require.True(t, ok)
		assert.Equal(t, "existing_value", existingKey.GetStringValue())

		endpointNS, ok := dynMeta.Fields[metadata.DestinationEndpointNamespace]
		require.True(t, ok)
		endpointKey, ok := endpointNS.GetStructValue().Fields[metadata.DestinationEndpointKey]
		require.True(t, ok)
		assert.Equal(t, "1.2.3.4:8080", endpointKey.GetStringValue())
	})

	scores := map[string]float64{
		"1.2.3.4:8080": 0.91,
		"5.6.7.8:8080": 0.74,
	}
	scoreTests := []struct {
		name               string
		emitEndpointScores bool
		targetScores       map[string]float64
		wantScores         map[string]float64
	}{
		{name: "enabled_with_scores", emitEndpointScores: true, targetScores: scores, wantScores: scores},
		{name: "enabled_without_scores", emitEndpointScores: true},
		{name: "disabled_with_scores", targetScores: scores},
	}

	for _, tc := range scoreTests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			sess := NewSession(t.Context(), SessionDeps{EmitEndpointScores: tc.emitEndpointScores})
			sess.TargetEndpoint = "1.2.3.4:8080,5.6.7.8:8080"
			sess.TargetEndpointScores = tc.targetScores

			dynMeta := sess.buildRequestDynamicMetadata()
			endpointNS, ok := dynMeta.Fields[metadata.DestinationEndpointNamespace]
			require.True(t, ok)
			endpointKey, ok := endpointNS.GetStructValue().Fields[metadata.DestinationEndpointKey]
			require.True(t, ok)
			assert.Equal(t, "1.2.3.4:8080,5.6.7.8:8080", endpointKey.GetStringValue())

			scoresVal, ok := endpointNS.GetStructValue().Fields[metadata.DestinationEndpointScoresKey]
			if tc.wantScores == nil {
				assert.False(t, ok)
				return
			}
			require.True(t, ok)
			gotScores := make(map[string]float64, len(scoresVal.GetStructValue().Fields))
			for ep, score := range scoresVal.GetStructValue().Fields {
				gotScores[ep] = score.GetNumberValue()
			}
			assert.Equal(t, tc.wantScores, gotScores)
		})
	}
}

func TestSessionBuildRequestHeaderMutations_RemovesUnsetRoutingHeaders(t *testing.T) {
	t.Parallel()

	canonical := []string{
		routing.PrefillEndpointHeader,
		routing.KVCachePrefillHeader,
		routing.KVCacheSourceHeader,
		routing.LegacyKVCacheSourceHeaders[0],
		routing.LegacyKVCacheSourceHeaders[1],
		routing.DataParallelRankSpaceHeader,
		routing.PrefillDataParallelRankHeader,
		routing.PrefillDataParallelRankSpaceHeader,
		routing.EncoderEndpointsHeader,
		routing.DataParallelEndpointHeader,
		routing.EndpointPinHeader,
	}
	allRoutingHeaders := make([]string, 0, 2*len(canonical))
	for _, h := range canonical {
		allRoutingHeaders = append(allRoutingHeaders, routing.HeaderNames(h)...)
	}

	tests := []struct {
		name        string
		headers     map[string]string
		wantSet     map[string]string
		wantRemoved []string
	}{
		{
			name:        "decode_only_removes_every_routing_header",
			headers:     map[string]string{},
			wantRemoved: allRoutingHeaders,
		},
		{
			name: "prefill_selected_sets_both_spellings",
			headers: map[string]string{
				routing.PrefillEndpointHeader:       "10.0.0.1:8000",
				routing.LegacyPrefillEndpointHeader: "10.0.0.1:8000",
			},
			wantSet: map[string]string{
				routing.PrefillEndpointHeader:       "10.0.0.1:8000",
				routing.LegacyPrefillEndpointHeader: "10.0.0.1:8000",
			},
			wantRemoved: []string{
				routing.DataParallelRankSpaceHeader,
				routing.PrefillDataParallelRankHeader,
				routing.PrefillDataParallelRankSpaceHeader,
				routing.EncoderEndpointsHeader,
				routing.LegacyEncoderEndpointsHeader,
				routing.DataParallelEndpointHeader,
				routing.KVCachePrefillHeader,
				routing.KVCacheSourceHeader,
				routing.LegacyKVCacheSourceHeaders[0],
				routing.LegacyKVCacheSourceHeaders[1],
				routing.EndpointPinHeader,
			},
		},
		{
			name: "prefill_rank_set_with_prefill_target",
			headers: map[string]string{
				routing.PrefillEndpointHeader:         "10.0.0.1:8000",
				routing.LegacyPrefillEndpointHeader:   "10.0.0.1:8000",
				routing.PrefillDataParallelRankHeader: "1",

				routing.PrefillDataParallelRankSpaceHeader: string(routing.DataParallelRankSpaceGlobal),
			},
			wantSet: map[string]string{
				routing.PrefillEndpointHeader:         "10.0.0.1:8000",
				routing.LegacyPrefillEndpointHeader:   "10.0.0.1:8000",
				routing.PrefillDataParallelRankHeader: "1",

				routing.PrefillDataParallelRankSpaceHeader: string(routing.DataParallelRankSpaceGlobal),
			},
			wantRemoved: []string{
				routing.DataParallelRankSpaceHeader,
				routing.EncoderEndpointsHeader,
				routing.LegacyEncoderEndpointsHeader,
				routing.DataParallelEndpointHeader,
				routing.KVCachePrefillHeader,
				routing.KVCacheSourceHeader,
				routing.LegacyKVCacheSourceHeaders[0],
				routing.LegacyKVCacheSourceHeaders[1],
				routing.EndpointPinHeader,
			},
		},
		{
			name:    "legacy_spelling_only_strips_canonical",
			headers: map[string]string{routing.LegacyPrefillEndpointHeader: "10.0.0.1:8000"},
			wantSet: map[string]string{routing.LegacyPrefillEndpointHeader: "10.0.0.1:8000"},
			wantRemoved: []string{
				routing.PrefillEndpointHeader,
				routing.DataParallelRankSpaceHeader,
				routing.PrefillDataParallelRankHeader,
				routing.PrefillDataParallelRankSpaceHeader,
				routing.EncoderEndpointsHeader,
				routing.LegacyEncoderEndpointsHeader,
				routing.DataParallelEndpointHeader,
				routing.KVCachePrefillHeader,
				routing.KVCacheSourceHeader,
				routing.LegacyKVCacheSourceHeaders[0],
				routing.LegacyKVCacheSourceHeaders[1],
				routing.EndpointPinHeader,
			},
		},
		{
			name:        "client_pin_removed_and_not_set",
			headers:     map[string]string{routing.EndpointPinHeader: "10.0.0.1:8000"},
			wantRemoved: allRoutingHeaders,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			sess := NewSession(t.Context(), SessionDeps{})
			sess.TargetEndpoint = "1.2.3.4:8080"
			sess.Request.Headers = tc.headers

			mut := sess.buildRequestHeaderMutations(t.Context(), nil, nil)
			for k, v := range tc.wantSet {
				assert.Equal(t, v, mut.Set[k])
			}
			wantRemoved := slices.Concat(tc.wantRemoved, clientControlHeaders,
				[]string{tracing.FairnessIDHandoffHeader, tracing.FairnessSourceHandoffHeader},
				sets.List(request.CallerAuthHeaders),
				sets.List(request.TracePropagationHeaders),
				reqcommon.SGLangOverrideHeaderKeys)
			assert.ElementsMatch(t, wantRemoved, mut.Remove)
		})
	}
}

func TestSessionBuildRequestHeaderMutations_RegeneratedInternalRoutingHeaders(t *testing.T) {
	t.Parallel()
	for prefix, key := range map[string]string{
		"rank_space_":         routing.DataParallelRankSpaceHeader,
		"prefill_rank_space_": routing.PrefillDataParallelRankSpaceHeader,
	} {
		for _, tc := range []struct{ name, inbound, regenerated string }{
			{"equal_inbound_regenerated", "global", "global"},
			{"different_inbound_regenerated", "local", "global"},
			{"absent_inbound_regenerated", "", "local"},
			{"equal_inbound_not_regenerated", "global", ""},
		} {
			t.Run(prefix+tc.name, func(t *testing.T) {
				sess := NewSession(t.Context(), SessionDeps{})
				defer sess.Close(t.Context())
				sess.TargetEndpoint = "1.2.3.4:8080"
				sess.Request.Headers = rankSpaceHeaders(key, tc.regenerated)
				mut := sess.buildRequestHeaderMutations(t.Context(), rankSpaceHeaders(key, tc.inbound), nil)
				assertFoldHeader(t, mut, key, tc.regenerated, tc.regenerated == "")
			})
		}
	}
}

func TestSessionBuildRequestHeaderMutations_RemovesClientSGLangOverrideHeaders(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		method      string
		path        string
		hasBody     bool
		isWebSocket bool
		hubMode     bool
	}{
		{
			name:    "scheduled_default",
			method:  http.MethodPost,
			path:    reqcommon.PathChatCompletions,
			hasBody: true,
		},
		{
			name:    "scheduled_hub_mode",
			method:  http.MethodPost,
			path:    reqcommon.PathChatCompletions,
			hasBody: true,
			hubMode: true,
		},
		{
			name:   "bodyless",
			method: http.MethodGet,
			path:   reqcommon.PathModels,
		},
		{
			name:        "websocket_upgrade",
			method:      http.MethodGet,
			path:        "/v1/realtime?model=m",
			isWebSocket: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{
				Director:                   &mockRequestDirector{},
				ForwardInputControlHeaders: tc.hubMode,
			})
			defer sess.Close(ctx)

			headers := map[string]string{
				":method": tc.method,
				":path":   tc.path,
				"x-test":  "val",
			}
			for _, name := range reqcommon.SGLangOverrideHeaderKeys {
				headers[name] = "2"
			}
			if tc.isWebSocket {
				headers["connection"] = "Upgrade"
				headers["upgrade"] = "websocket"
			}

			action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:      tc.method,
				Path:        tc.path,
				Headers:     headers,
				HasBody:     tc.hasBody,
				IsWebSocket: tc.isWebSocket,
			})
			require.NoError(t, err)

			var mut HeaderMutations
			if tc.hasBody {
				require.True(t, action.NeedBody)
				sess.TargetEndpoint = "10.0.0.1:8000"
				sess.RequestSize = 128
				mut = sess.buildRequestHeaderMutations(ctx, sess.inboundReqHeaders, sess.inboundReqDuplicates)
			} else {
				require.NotNil(t, action.Decision)
				mut = action.Decision.HeaderMutations
			}

			for _, name := range reqcommon.SGLangOverrideHeaderKeys {
				assert.Contains(t, mut.Remove, name)
				assert.NotContains(t, mut.Set, name)
			}
			assert.NotContains(t, mut.Remove, "x-test")
			assert.NotContains(t, mut.Set, "x-test")
		})
	}
}

func TestSessionBuildRequestHeaderMutations_RemovesClientControlHeaders(t *testing.T) {
	t.Parallel()

	headers := map[string]string{metadata.DestinationEndpointKey: "9.9.9.9:1"}
	for _, h := range clientControlHeaders {
		headers[h] = "client-value"
	}
	sess := NewSession(t.Context(), SessionDeps{})
	sess.TargetEndpoint = "1.2.3.4:8080"
	sess.Request.Headers = headers

	mut := sess.buildRequestHeaderMutations(t.Context(), nil, nil)
	for _, h := range clientControlHeaders {
		assert.Contains(t, mut.Remove, h)
		assert.NotContains(t, mut.Set, h)
	}
	assert.Equal(t, "1.2.3.4:8080", mut.Set[metadata.DestinationEndpointKey])
	assert.NotContains(t, mut.Remove, metadata.DestinationEndpointKey)
}

func TestSessionBuildRequestHeaderMutations_RemovesDeletedClientHeaders(t *testing.T) {
	t.Parallel()

	baseRemoved := (&Session{deps: &SessionDeps{}}).buildRequestHeaderMutations(t.Context(), nil, nil).Remove

	tests := []struct {
		name        string
		deleted     []string
		wantRemoved []string
	}{
		{
			name:        "no_header_deleted",
			wantRemoved: baseRemoved,
		},
		{
			name:        "deleted_client_header_removed",
			deleted:     []string{"x-llm-d-lane"},
			wantRemoved: slices.Concat(baseRemoved, []string{"x-llm-d-lane"}),
		},
		{
			name:        "deleted_system_owned_not_added",
			deleted:     []string{metadata.DestinationEndpointKey, "content-length"},
			wantRemoved: baseRemoved,
		},
		{
			name:        "deleted_pseudo_header_or_host_not_removed",
			deleted:     []string{":authority", "host"},
			wantRemoved: baseRemoved,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
			defer sess.Close(ctx)

			inbound := map[string]string{
				"x-llm-d-lane":                  "client-chosen-lane",
				"x-keep":                        "kept",
				metadata.DestinationEndpointKey: "9.9.9.9:1",
				"content-length":                "42",
				":authority":                    "gw.example.com",
				"host":                          "gw.example.com",
				reqcommon.RequestIDHeaderKey:    "req-1",
			}
			_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Headers: inbound,
				HasBody: true,
			})
			require.NoError(t, err)
			for _, h := range tc.deleted {
				delete(sess.Request.Headers, h)
			}
			sess.TargetEndpoint = "1.2.3.4:8080"

			mut := sess.buildRequestHeaderMutations(ctx, sess.inboundReqHeaders, sess.inboundReqDuplicates)
			assert.NotContains(t, mut.Set, "x-keep")
			assert.NotContains(t, mut.Remove, "x-keep")
			assert.Equal(t, "1.2.3.4:8080", mut.Set[metadata.DestinationEndpointKey])
			for _, h := range tc.deleted {
				if h != metadata.DestinationEndpointKey {
					assert.NotContains(t, mut.Set, h)
				}
			}
			assert.ElementsMatch(t, tc.wantRemoved, mut.Remove)
		})
	}
}

func canonicalRankCases() map[string]*fwkdl.EndpointMetadata {
	return map[string]*fwkdl.EndpointMetadata{
		"global_ranked_endpoint":      {RankIndex: 3, RankByHeader: true, RankSpace: routing.DataParallelRankSpaceGlobal},
		"empty_space_ranked_endpoint": {RankIndex: 3, RankByHeader: true},
		"unranked_endpoint":           {},
	}
}

func TestSessionFallbackToRandomEndpoint(t *testing.T) {
	t.Parallel()

	t.Run("ipv4_and_ipv6_endpoints", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name               string
			endpoint           *fwkdl.EndpointMetadata
			wantTargetEndpoint string
		}{
			{
				name:               "ipv4_endpoint",
				endpoint:           &fwkdl.EndpointMetadata{Address: "1.2.3.4", Port: "80"},
				wantTargetEndpoint: "1.2.3.4:80",
			},
			{
				name:               "ipv6_endpoint",
				endpoint:           &fwkdl.EndpointMetadata{Address: "fd99:0:0:8::bec5", Port: "8000"},
				wantTargetEndpoint: "[fd99:0:0:8::bec5]:8000",
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				ctx := t.Context()
				sess := NewSession(ctx, SessionDeps{
					Director: &mockRequestDirector{endpoint: tc.endpoint},
				})
				defer sess.Close(ctx)

				action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
					Method:  http.MethodGet,
					Path:    reqcommon.PathModels,
					Headers: map[string]string{":method": http.MethodGet, ":path": reqcommon.PathModels},
				})
				require.NoError(t, err)
				require.False(t, action.NeedBody)
				require.NotNil(t, action.Decision)
				assert.Equal(t, DecisionRoute, action.Decision.Kind)
				assert.Equal(t, tc.wantTargetEndpoint, sess.TargetEndpoint)
				assert.Equal(t, tc.wantTargetEndpoint, action.Decision.HeaderMutations.Set[metadata.DestinationEndpointKey])
				require.Len(t, action.Decision.Targets, 1)
				assert.Equal(t, tc.wantTargetEndpoint, action.Decision.Targets[0].HostPort)
				assert.Same(t, tc.endpoint, action.Decision.Targets[0].Metadata)
			})
		}
	})

	t.Run("without_endpoints", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: &emptyPoolSessionDirector{}})
		defer sess.Close(ctx)

		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodGet,
			Path:    reqcommon.PathModels,
			Headers: map[string]string{":method": http.MethodGet, ":path": reqcommon.PathModels},
		})
		var epErr errcommon.Error
		require.ErrorAs(t, err, &epErr)
		assert.Equal(t, errcommon.ServiceUnavailable, epErr.Code)
		assert.Equal(t, string(errcommon.RequestDroppedReasonNoEndpoints), epErr.Headers[errcommon.RequestDroppedReasonHeaderKey])
	})

	key := routing.DataParallelRankSpaceHeader
	rankEP := func(rank int, byHeader bool, space routing.DataParallelRankSpace) *fwkdl.EndpointMetadata {
		return &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000", RankIndex: rank, RankByHeader: byHeader, RankSpace: space}
	}
	t.Run("data_parallel_rank_header", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name     string
			endpoint *fwkdl.EndpointMetadata
			wantRank string
			wantSet  bool

			inboundSpace, wantSpace string
		}{
			{"rank_by_header_global_rank_space", rankEP(3, true, routing.DataParallelRankSpaceGlobal), "3", true, "", "global"},
			{"rank_by_header_local_rank_space", rankEP(1, true, routing.DataParallelRankSpaceLocal), "1", true, "", "local"},
			{"rank_by_header_global_matching_inbound", rankEP(3, true, routing.DataParallelRankSpaceGlobal), "3", true, "global", "global"},
			{"rank_by_header_global_different_inbound", rankEP(3, true, routing.DataParallelRankSpaceGlobal), "3", true, "local", "global"},
			{"rank_by_header_local_matching_inbound", rankEP(1, true, routing.DataParallelRankSpaceLocal), "1", true, "local", "local"},
			{"rank_by_header_local_different_inbound", rankEP(1, true, routing.DataParallelRankSpaceLocal), "1", true, "global", "local"},
			{"rank_by_header_empty_rank_space", rankEP(3, true, ""), "3", true, "global", ""},
			{"without_marker_leaves_rank_unset", &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8001", RankIndex: 1}, "", false, "local", ""},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				ctx := t.Context()
				sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{endpoint: tc.endpoint}})
				defer sess.Close(ctx)

				headers := map[string]string{":method": http.MethodGet, ":path": reqcommon.PathModels}
				maps.Copy(headers, rankSpaceHeaders(key, tc.inboundSpace))
				action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
					Method:  http.MethodGet,
					Path:    reqcommon.PathModels,
					Headers: headers,
				})
				require.NoError(t, err)
				require.NotNil(t, action.Decision)
				gotRank, found := action.Decision.HeaderMutations.Set[routing.DataParallelRankHeader]
				assert.Equal(t, tc.wantSet, found)
				gotOverride, overrideFound := action.Decision.HeaderMutations.Set[reqcommon.SGLangOverrideRoutedDPRankHeaderKey]
				assert.Equal(t, tc.wantSet, overrideFound)
				if tc.wantSet {
					assert.Equal(t, tc.wantRank, gotRank)
					assert.Equal(t, tc.wantRank, gotOverride)
				}
				assertFoldHeader(t, action.Decision.HeaderMutations, key, tc.wantSpace, tc.wantSpace == "")
			})
		}
	})

	t.Run("canonical_rank_space_header_cleaned", func(t *testing.T) {
		t.Parallel()
		for name, tc := range canonicalRankCases() {
			t.Run(name, func(t *testing.T) {
				ctx := t.Context()
				ep := rankEP(tc.RankIndex, tc.RankByHeader, tc.RankSpace)
				sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{endpoint: ep}})
				defer sess.Close(ctx)
				sess.Request.Headers = map[string]string{http.CanonicalHeaderKey(key): "local"}
				decision, err := sess.fallbackToRandomEndpoint(ctx)
				require.NoError(t, err)
				assertFoldHeader(t, decision.HeaderMutations, key, string(tc.RankSpace), tc.RankSpace == "")
			})
		}
	})
}

func TestSessionOnRequestHeaders_OmitRoutingTargets(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		webSocket bool
	}{
		{name: "bodyless"},
		{name: "websocket", webSocket: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
			defer sess.Close(ctx)

			action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:             http.MethodGet,
				IsWebSocket:        tc.webSocket,
				OmitRoutingTargets: true,
			})
			require.NoError(t, err)
			require.False(t, action.NeedBody)
			require.NotNil(t, action.Decision)
			assert.Nil(t, action.Decision.Targets)
			assert.Equal(t, "1.2.3.4:80", action.Decision.HeaderMutations.Set[metadata.DestinationEndpointKey])
			assert.Equal(t, tc.webSocket, action.Decision.SkipResponseProcessing)
		})
	}
}

func TestSessionOnRequestHeaders_Allowlists(t *testing.T) {
	t.Parallel()

	t.Run("accepts_client_http_paths", func(t *testing.T) {
		t.Parallel()
		registry := parsing.NewParserRegistry([]fwkrh.Parser{
			anthropic.NewAnthropicParser(), passthrough.NewPassthroughParser(),
		}, logr.Discard())
		paths, err := reqcommon.NewHTTPPathAllowlist([]string{"/v1/example"})
		require.NoError(t, err)
		registry.SetHTTPPathAllowlist(paths)

		for _, path := range []string{"/provider/v1/messages", "/v1/videos/job/content", "/v1/example?model=m"} {
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}, ParserRegistry: registry})
			_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:  http.MethodPost,
				Path:    path,
				Headers: map[string]string{":method": http.MethodPost, ":path": path},
				HasBody: true,
			})
			sess.Close(ctx)
			require.NoError(t, err, "path %q", path)
		}
	})

	t.Run("rejects_disallowed_http_path", func(t *testing.T) {
		t.Parallel()
		for _, tt := range []struct {
			name        string
			path        string
			endOfStream bool
			upgrade     bool
		}{
			{name: "unknown", path: "/v1/unknown"},
			{name: "bodyless", path: "/health_generate", endOfStream: true},
			{name: "non_client", path: "/metrics"},
			{name: "upgrade", path: "/operator", upgrade: true},
			{name: "invalid_prefix", path: "/../v1/messages"},
			{name: "extra_video_segment", path: "/v1/videos/job/other"},
		} {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()
				registry := parsing.NewParserRegistry([]fwkrh.Parser{
					anthropic.NewAnthropicParser(), passthrough.NewPassthroughParser(),
				}, logr.Discard())
				ctx := t.Context()
				sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}, ParserRegistry: registry})
				defer sess.Close(ctx)

				_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
					Method:      http.MethodGet,
					Path:        tt.path,
					Headers:     map[string]string{":method": http.MethodGet, ":path": tt.path},
					HasBody:     !tt.endOfStream,
					IsWebSocket: tt.upgrade,
				})
				require.Equal(t, errcommon.Forbidden, errcommon.CanonicalCode(err))
				require.Empty(t, sess.TargetEndpoint)
			})
		}
	})

	t.Run("rejects_disallowed_grpc_method", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name        string
			path        string
			contentType string
			te          string
			endOfStream bool
		}{
			{name: "control_method", path: "/vllm.Control/Shutdown", contentType: "application/grpc"},
			{name: "control_method_with_proto_subtype", path: "/vllm.Control/LoadLora", contentType: "application/grpc+proto"},
			{name: "control_method_without_a_body", path: "/vllm.Control/Shutdown", contentType: "application/grpc", endOfStream: true},
			{name: "control_method_with_a_query", path: "/vllm.Control/Shutdown?x=1", contentType: "application/grpc"},
			{name: "unknown_service", path: "/sglang.api.v1.SglangService/Abort", contentType: "application/grpc"},
			{name: "te_trailers_without_content_type", path: "/vllm.Control/Shutdown", te: "trailers"},
			{name: "te_trailers_with_text_plain", path: "/vllm.Control/Shutdown", contentType: "text/plain", te: "trailers"},
			{name: "te_trailers_with_json", path: "/vllm.Control/Shutdown", contentType: "application/json", te: "trailers"},
			{name: "te_trailers_with_grpc_web", path: "/vllm.Control/Shutdown", contentType: "application/grpc-web", te: "trailers"},
			{name: "te_trailers_in_multi_token_header", path: "/vllm.Control/Shutdown", contentType: "text/plain", te: "gzip, TRAILERS;q=1"},
			{name: "te_trailers_with_query", path: "/vllm.Control/Shutdown?x=1", te: "trailers"},
			{name: "prefixed_control_method_with_te_trailers", path: "/openai/vllm.Control/Shutdown", contentType: "text/plain", te: "trailers"},
			{name: "unqualified_path_with_grpc_content_type", path: "/v1/models", contentType: "application/grpc"},
			{name: "http_parser_claim_with_grpc_content_type", path: "/v1/messages", contentType: "application/grpc"},
			{name: "non_literal_path_with_grpc_content_type", path: "/../v1/messages", contentType: "application/grpc", endOfStream: true},
			{name: "non_literal_path_with_te_trailers", path: "/../a.v1/messages", te: "trailers", endOfStream: true},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()
				ctx := t.Context()
				sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}, ParserRegistry: grpcSessionRegistry(t)})
				defer sess.Close(ctx)

				headers := map[string]string{":method": http.MethodPost, ":path": tt.path}
				if tt.contentType != "" {
					headers["content-type"] = tt.contentType
				}
				if tt.te != "" {
					headers["te"] = tt.te
				}
				_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
					Method:  http.MethodPost,
					Path:    tt.path,
					Headers: headers,
					HasBody: !tt.endOfStream,
				})
				assert.Equal(t, errcommon.Forbidden, errcommon.CanonicalCode(err))
				assert.Empty(t, sess.TargetEndpoint)
			})
		}

		t.Run("nil_parser_registry_fails_closed", func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
			defer sess.Close(ctx)

			_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:  http.MethodPost,
				Path:    "/vllm.Control/Shutdown",
				Headers: map[string]string{":method": http.MethodPost, ":path": "/vllm.Control/Shutdown", "content-type": "application/grpc"},
				HasBody: true,
			})
			assert.Equal(t, errcommon.Forbidden, errcommon.CanonicalCode(err))
			assert.Empty(t, sess.TargetEndpoint)
		})
	})

	t.Run("accepts_allowed_grpc_method", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name        string
			path        string
			contentType string
			te          string
		}{
			{name: "method_that_a_parser_claims", path: "/vllm.Inference/GenerateStream", contentType: "application/grpc"},
			{name: "prefixed_method_with_te_trailers", path: "/proxy/vllm.Inference/GenerateStream", te: "trailers"},
			{name: "health_check", path: "/grpc.health.v1.Health/Check", contentType: "application/grpc"},
			{name: "health_check_with_te_trailers_only", path: "/grpc.health.v1.Health/Check", te: "trailers"},
			{name: "configured_method", path: "/vllm.Control/GetModelInfo", contentType: "application/grpc"},
			{name: "http_path_without_a_parser", path: "/v1/models", contentType: "application/json"},
			{name: "http_request_with_non_trailers_te", path: "/v1/models", contentType: "application/json", te: "gzip"},
			{name: "http_models_with_te_trailers", path: "/v1/models", te: "trailers"},
			{name: "prefixed_http_models_with_te_trailers", path: "/openai/v1/models", te: "trailers"},
			{name: "http_model_id_with_dot_and_te_trailers", path: "/v1/models/gpt-4.1", te: "trailers"},
			{name: "http_embeddings_with_te_trailers", path: "/v1/embeddings", contentType: "application/json", te: "trailers"},
			{name: "http_request_without_a_content_type", path: "/health", contentType: ""},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				t.Parallel()
				ctx := t.Context()
				sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}, ParserRegistry: grpcSessionRegistry(t)})
				defer sess.Close(ctx)

				headers := map[string]string{
					":method": http.MethodPost, ":path": tt.path, "content-type": tt.contentType,
				}
				if tt.te != "" {
					headers["te"] = tt.te
				}
				_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
					Method:  http.MethodPost,
					Path:    tt.path,
					Headers: headers,
					HasBody: true,
				})
				require.NoError(t, err)
				assert.Equal(t, tt.path, sess.Request.Headers[":path"])
			})
		}
	})
}

func TestSessionOnRequestHeaders_WebSocketUpgrade(t *testing.T) {
	t.Parallel()

	t.Run("rejects_non_get", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
		defer sess.Close(ctx)

		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:      http.MethodPost,
			Headers:     map[string]string{":method": http.MethodPost, "connection": "Upgrade", "upgrade": "websocket"},
			HasBody:     true,
			IsWebSocket: true,
		})
		assert.Equal(t, errcommon.BadRequest, errcommon.CanonicalCode(err))
		assert.Empty(t, sess.TargetEndpoint)
	})

	t.Run("routes_through_director", func(t *testing.T) {
		t.Parallel()
		director := &schedulingSessionDirector{}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: director})
		defer sess.Close(ctx)

		action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:      http.MethodGet,
			Headers:     map[string]string{":method": http.MethodGet, "connection": "Upgrade", "upgrade": "websocket"},
			HasBody:     true,
			IsWebSocket: true,
		})
		require.NoError(t, err)
		assert.False(t, action.NeedBody)
		require.NotNil(t, action.Decision)
		assert.Equal(t, DecisionRoute, action.Decision.Kind)
		assert.True(t, action.Decision.SkipResponseProcessing)
		assert.Equal(t, "1.2.3.4:80", sess.TargetEndpoint)
		assert.Equal(t, 1, director.handleRequestCalls)
		assert.Nil(t, sess.inboundReqHeaders)
	})

	t.Run("resolves_model_from_path_query", func(t *testing.T) {
		t.Parallel()
		director := &schedulingSessionDirector{}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: director})
		defer sess.Close(ctx)

		path := "/v1/realtime?model=Qwen%2FQwen3-Omni-30B-A3B-Instruct&duplex=1"
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:      http.MethodGet,
			Path:        path,
			Headers:     map[string]string{":method": http.MethodGet, ":path": path, "connection": "Upgrade", "upgrade": "websocket"},
			HasBody:     true,
			IsWebSocket: true,
		})
		require.NoError(t, err)
		require.NotNil(t, director.handleRequestBody)
		assert.Equal(t, "Qwen/Qwen3-Omni-30B-A3B-Instruct", director.handleRequestBody.Model)
	})

	t.Run("keeps_rewrite_target_out_of_incoming_model", func(t *testing.T) {
		t.Parallel()
		director := &schedulingSessionDirector{}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: director})
		defer sess.Close(ctx)

		path := "/v1/realtime?model=client-facing-model&duplex=1"
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method: http.MethodGet,
			Path:   path,
			Headers: map[string]string{
				":method":                    http.MethodGet,
				":path":                      path,
				metadata.ModelNameRewriteKey: "rewrite-target-model",
				"connection":                 "Upgrade",
				"upgrade":                    "websocket",
			},
			HasBody:     true,
			IsWebSocket: true,
		})
		require.NoError(t, err)
		require.NotNil(t, director.handleRequestBody)
		assert.Equal(t, "client-facing-model", director.handleRequestBody.Model)
		assert.Equal(t, "rewrite-target-model", sess.TargetModelName)
	})

	t.Run("without_endpoints_propagates_dropped_reason", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: &emptyPoolSessionDirector{}})
		defer sess.Close(ctx)

		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:      http.MethodGet,
			Headers:     map[string]string{":method": http.MethodGet, "connection": "Upgrade", "upgrade": "websocket"},
			HasBody:     true,
			IsWebSocket: true,
		})
		require.Error(t, err)
		assert.Equal(t, errcommon.ServiceUnavailable, errcommon.CanonicalCode(err))
		assert.Empty(t, sess.TargetEndpoint)
		var typed errcommon.Error
		require.ErrorAs(t, err, &typed)
		assert.Equal(t, string(errcommon.RequestDroppedReasonNoEndpoints), typed.Headers[errcommon.RequestDroppedReasonHeaderKey])
	})

	t.Run("with_end_of_stream_still_schedules", func(t *testing.T) {
		t.Parallel()
		director := &schedulingSessionDirector{}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: director})
		defer sess.Close(ctx)

		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:      http.MethodGet,
			Headers:     map[string]string{":method": http.MethodGet, "connection": "Upgrade", "upgrade": "websocket"},
			HasBody:     false,
			IsWebSocket: true,
		})
		require.NoError(t, err)
		assert.Equal(t, 1, director.handleRequestCalls)
		assert.Equal(t, "1.2.3.4:80", sess.TargetEndpoint)
	})

	t.Run("invalid_path_returns_empty_model", func(t *testing.T) {
		t.Parallel()
		sess := NewSession(t.Context(), SessionDeps{})
		sess.Request.Headers = map[string]string{":path": "://bad-url"}
		assert.Empty(t, sess.websocketUpgradeModel())
	})
}

func TestSessionBuildRequestHeaderMutations_EmitsOnlyChangedHeaders(t *testing.T) {
	t.Parallel()

	t.Run("unchanged_not_echoed_added_and_modified_set", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
		defer sess.Close(ctx)

		inbound := map[string]string{
			":method":                    "POST",
			":path":                      "/v1/chat/completions",
			"authorization":              "Bearer secret-token",
			"x-unchanged":                "keep-me",
			"x-modified":                 "before",
			"x-deleted":                  "drop-me",
			reqcommon.RequestIDHeaderKey: "client-req-id",
			metadata.ObjectiveKey:        "prod",
		}
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{Headers: inbound, HasBody: true})
		require.NoError(t, err)

		sess.TargetEndpoint = "10.0.0.1:8000"
		sess.RequestSize = 128
		sess.Request.Headers["x-modified"] = "after"
		sess.Request.Headers["x-added"] = "new-value"
		delete(sess.Request.Headers, "x-deleted")

		mut := sess.buildRequestHeaderMutations(ctx, sess.inboundReqHeaders, sess.inboundReqDuplicates)
		assert.Equal(t, map[string]string{
			metadata.DestinationEndpointKey: "10.0.0.1:8000",
			"Content-Length":                "128",
			"x-modified":                    "after",
			"x-added":                       "new-value",
		}, mut.Set)
		assert.Contains(t, mut.Remove, "x-deleted")
		assert.Contains(t, mut.Remove, metadata.ObjectiveKey)
		assert.NotContains(t, mut.Remove, "x-unchanged")
		assert.NotContains(t, mut.Remove, "authorization")
		assert.NotContains(t, mut.Remove, reqcommon.RequestIDHeaderKey)
	})

	t.Run("hub_mode_unchanged_and_modified_input_control", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Director:                   &mockRequestDirector{},
			ForwardInputControlHeaders: true,
		})
		defer sess.Close(ctx)

		inbound := map[string]string{
			"x-user-data":                   "important",
			metadata.ObjectiveKey:           "premium",
			metadata.FlowFairnessIDKey:      "tenant-a",
			metadata.InferenceTTLHeaderKey:  "30s",
			metadata.DestinationEndpointKey: "9.9.9.9:1",
			reqcommon.RequestIDHeaderKey:    "req-hub",
		}
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{Headers: inbound, HasBody: true})
		require.NoError(t, err)

		sess.TargetEndpoint = "10.0.0.2:8000"
		sess.Request.Headers[metadata.FlowFairnessIDKey] = "tenant-b"
		delete(sess.Request.Headers, metadata.InferenceTTLHeaderKey)

		mut := sess.buildRequestHeaderMutations(ctx, sess.inboundReqHeaders, sess.inboundReqDuplicates)
		assert.Equal(t, map[string]string{
			metadata.DestinationEndpointKey: "10.0.0.2:8000",
			metadata.FlowFairnessIDKey:      "tenant-b",
		}, mut.Set)
		assert.NotContains(t, mut.Remove, metadata.ObjectiveKey)
		assert.NotContains(t, mut.Remove, metadata.FlowFairnessIDKey)
		assert.Contains(t, mut.Remove, metadata.InferenceTTLHeaderKey)
		assert.NotContains(t, mut.Remove, "x-user-data")
	})

	t.Run("duplicate_inbound_header_reemitted", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
		defer sess.Close(ctx)

		inbound := map[string]string{
			routing.DataParallelRankHeader: "1",
			"x-unique":                     "stay",
			reqcommon.RequestIDHeaderKey:   "req-dup",
		}
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Headers:    inbound,
			Duplicates: sets.New(routing.DataParallelRankHeader),
			HasBody:    true,
		})
		require.NoError(t, err)
		sess.TargetEndpoint = "10.0.0.3:8000"
		sess.Request.Headers[routing.DataParallelRankHeader] = "1"

		mut := sess.buildRequestHeaderMutations(ctx, sess.inboundReqHeaders, sess.inboundReqDuplicates)
		assert.Equal(t, "1", mut.Set[routing.DataParallelRankHeader])
		assert.NotContains(t, mut.Set, "x-unique")
	})

	t.Run("synthesized_pseudo_headers_not_emitted_unless_rewritten", func(t *testing.T) {
		t.Parallel()
		t.Run("unchanged_with_body", func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			sess := NewSession(ctx, SessionDeps{
				Director:       &hookDirector{},
				ParserRegistry: newTestParserRegistry(),
			})
			defer sess.Close(ctx)

			inbound := map[string]string{
				reqcommon.HeaderContentType:  reqcommon.ContentTypeJSON,
				reqcommon.RequestIDHeaderKey: "req-synth",
			}
			action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:  http.MethodPost,
				Path:    reqcommon.PathCompletions,
				Headers: inbound,
				HasBody: true,
			})
			require.NoError(t, err)
			require.True(t, action.NeedBody)
			assert.Equal(t, http.MethodPost, sess.Request.Headers[":method"])
			assert.Equal(t, reqcommon.PathCompletions, sess.Request.Headers[":path"])

			decision, err := sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
			require.NoError(t, err)
			assert.NotContains(t, decision.HeaderMutations.Set, ":method")
			assert.NotContains(t, decision.HeaderMutations.Set, ":path")
			assert.NotContains(t, decision.HeaderMutations.Remove, ":method")
			assert.NotContains(t, decision.HeaderMutations.Remove, ":path")
			assert.Equal(t, map[string]string{
				reqcommon.HeaderContentType:  reqcommon.ContentTypeJSON,
				reqcommon.RequestIDHeaderKey: "req-synth",
			}, inbound)
		})

		t.Run("rewritten_pseudo_headers_emitted", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name       string
				rewriteKey string
				rewriteVal string
				absentKey  string
			}{
				{name: "path", rewriteKey: ":path", rewriteVal: reqcommon.PathChatCompletions, absentKey: ":method"},
				{name: "method", rewriteKey: ":method", rewriteVal: http.MethodPut, absentKey: ":path"},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					ctx := t.Context()
					director := &hookDirector{
						onRequest: func(_ context.Context, reqCtx *requestcontrol.RequestContext) {
							reqCtx.Request.Headers[tc.rewriteKey] = tc.rewriteVal
						},
					}
					sess := NewSession(ctx, SessionDeps{
						Director:       director,
						ParserRegistry: newTestParserRegistry(),
					})
					defer sess.Close(ctx)

					_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
						Method:  http.MethodPost,
						Path:    reqcommon.PathCompletions,
						Headers: map[string]string{reqcommon.RequestIDHeaderKey: "req-rewrite"},
						HasBody: true,
					})
					require.NoError(t, err)

					decision, err := sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
					require.NoError(t, err)
					assert.Equal(t, tc.rewriteVal, decision.HeaderMutations.Set[tc.rewriteKey])
					assert.NotContains(t, decision.HeaderMutations.Set, tc.absentKey)
				})
			}
		})

		t.Run("bodyless_and_websocket", func(t *testing.T) {
			t.Parallel()
			for _, tc := range []struct {
				name        string
				path        string
				isWebSocket bool
			}{
				{name: "bodyless_nil_headers", path: reqcommon.PathModels},
				{name: "websocket_upgrade", path: "/v1/realtime?model=m", isWebSocket: true},
			} {
				t.Run(tc.name, func(t *testing.T) {
					t.Parallel()
					ctx := t.Context()
					sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
					defer sess.Close(ctx)

					action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
						Method:      http.MethodGet,
						Path:        tc.path,
						IsWebSocket: tc.isWebSocket,
					})
					require.NoError(t, err)
					require.NotNil(t, action.Decision)
					assert.NotContains(t, action.Decision.HeaderMutations.Set, ":method")
					assert.NotContains(t, action.Decision.HeaderMutations.Set, ":path")
				})
			}
		})
	})

	t.Run("hub_mode_bodyless_and_websocket_clears_inbound_snapshot", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name        string
			forward     bool
			isWebSocket bool
		}{
			{name: "bodyless_hub_mode", forward: true},
			{name: "bodyless_non_hub_mode", forward: false},
			{name: "websocket_hub_mode", forward: true, isWebSocket: true},
			{name: "websocket_non_hub_mode", forward: false, isWebSocket: true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				ctx := t.Context()
				sess := NewSession(ctx, SessionDeps{
					Director:                   &mockRequestDirector{},
					ForwardInputControlHeaders: tc.forward,
				})
				defer sess.Close(ctx)

				headers := map[string]string{
					":method":                            http.MethodGet,
					metadata.ObjectiveKey:                "premium",
					reqcommon.TrustedCallerAuthHeaderKey: "secret-hop-token",
				}
				if tc.isWebSocket {
					headers["connection"] = "Upgrade"
					headers["upgrade"] = "websocket"
				}
				action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
					Method:      http.MethodGet,
					Headers:     headers,
					HasBody:     tc.isWebSocket,
					IsWebSocket: tc.isWebSocket,
				})
				require.NoError(t, err)
				require.NotNil(t, action.Decision)
				if tc.forward {
					assert.NotContains(t, action.Decision.HeaderMutations.Remove, metadata.ObjectiveKey)
				} else {
					assert.Contains(t, action.Decision.HeaderMutations.Remove, metadata.ObjectiveKey)
				}
				assert.Contains(t, action.Decision.HeaderMutations.Remove, reqcommon.TrustedCallerAuthHeaderKey)
				assert.Nil(t, sess.inboundReqHeaders)
			})
		}
	})
}

func buildBenchSessionRequestHeaders(total int) map[string]string {
	headers := map[string]string{
		":method":                    "POST",
		":path":                      "/v1/chat/completions",
		":scheme":                    "https",
		":authority":                 "api.llm-d.internal",
		"host":                       "api.llm-d.internal",
		"content-type":               "application/json",
		"content-length":             "512",
		"authorization":              "Bearer " + strings.Repeat("eyJhbGciOiJSUzI1NiJ9.", 12),
		"user-agent":                 "openai-python/1.68.2",
		"accept":                     "application/json",
		"connection":                 "keep-alive",
		reqcommon.RequestIDHeaderKey: "req-bench-0123456789abcdef",
		metadata.ObjectiveKey:        "chat-prod",
		metadata.FlowFairnessIDKey:   "tenant-acme",
	}
	for i := 0; len(headers) < total; i++ {
		headers[fmt.Sprintf("x-client-header-%02d", i)] = fmt.Sprintf("client-value-%02d", i)
	}
	return headers
}

func TestSessionBuildRequestHeaderMutations_ConstantAllocsForUnchangedHeaders(t *testing.T) {
	ctx := log.IntoContext(t.Context(), logr.Discard())
	measure := func(count int) float64 {
		sess := NewSession(ctx, SessionDeps{Director: &noopDirector{}})
		defer sess.Close(ctx)
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodPost,
			Path:    reqcommon.PathChatCompletions,
			Headers: buildBenchSessionRequestHeaders(count),
			HasBody: true,
		})
		require.NoError(t, err)
		sess.TargetEndpoint = "10.0.0.1:8000"
		sess.RequestSize = 512
		return testing.AllocsPerRun(50, func() {
			_ = sess.buildRequestHeaderMutations(ctx, sess.inboundReqHeaders, sess.inboundReqDuplicates)
		})
	}

	allocs20 := measure(20)
	allocs50 := measure(50)
	assert.Equal(t, allocs20, allocs50,
		"unchanged headers must not scale mutation allocations (20 headers: %.1f, 50 headers: %.1f)",
		allocs20, allocs50)
}

func TestSession_BaggageAttributesAndSpanRecording(t *testing.T) {
	prevProvider := otel.GetTracerProvider()
	prevProp := otel.GetTextMapPropagator()
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	otel.SetTracerProvider(provider)
	tracing.InitTextMapPropagator()
	t.Cleanup(func() {
		otel.SetTracerProvider(prevProvider)
		otel.SetTextMapPropagator(prevProp)
		_ = provider.Shutdown(context.Background())
	})

	// Percent-encoded multi-byte UTF-8 rune straddling MaxBaggageAttributeValueLen
	// must be truncated on a rune boundary.
	longValue := strings.Repeat("a", MaxBaggageAttributeValueLen-1) + "%C3%A9"
	bagHeader := fmt.Sprintf("tenant.id=acme,long.key=%s,ignored.key=drop", longValue)

	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{
		Director:         &mockRequestDirector{},
		TraceBaggageKeys: []string{"tenant.id", "missing.key", "long.key"},
	})
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method: http.MethodPost,
		Path:   reqcommon.PathCompletions,
		Headers: map[string]string{
			":method": http.MethodPost,
			":path":   reqcommon.PathCompletions,
			"baggage": bagHeader,
		},
		HasBody: true,
	})
	require.NoError(t, err)
	sess.RecordError(errors.New("boom"))
	sess.Close(ctx)

	ended := recorder.Ended()
	require.Len(t, ended, 1)
	assert.Equal(t, otelcodes.Error, ended[0].Status().Code)
	attrs := attribute.NewSet(ended[0].Attributes()...)
	tenant, ok := attrs.Value("tenant.id")
	require.True(t, ok)
	assert.Equal(t, "acme", tenant.AsString())
	truncated, ok := attrs.Value("long.key")
	require.True(t, ok)
	assert.Equal(t, strings.Repeat("a", MaxBaggageAttributeValueLen-1), truncated.AsString())
	_, hasMissing := attrs.Value("missing.key")
	assert.False(t, hasMissing)
	_, hasIgnored := attrs.Value("ignored.key")
	assert.False(t, hasIgnored)

	// TraceHeaders path extracts multi-line baggage directly.
	recorder.Reset()
	sess2 := NewSession(ctx, SessionDeps{
		Director:         &mockRequestDirector{},
		TraceBaggageKeys: []string{"k1", "k2"},
	})
	traceHdrs := http.Header{}
	traceHdrs.Add("baggage", "k1=v1")
	traceHdrs.Add("baggage", "k2=v2")
	_, err = sess2.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:       http.MethodPost,
		Path:         reqcommon.PathCompletions,
		Headers:      map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions},
		TraceHeaders: traceHdrs,
		HasBody:      true,
	})
	require.NoError(t, err)
	sess2.Close(ctx)
	ended = recorder.Ended()
	require.Len(t, ended, 1)
	attrs = attribute.NewSet(ended[0].Attributes()...)
	k1, ok := attrs.Value("k1")
	require.True(t, ok)
	assert.Equal(t, "v1", k1.AsString())
	k2, ok := attrs.Value("k2")
	require.True(t, ok)
	assert.Equal(t, "v2", k2.AsString())

	// Direct check for empty keys.
	m, err := baggage.NewMember("k1", "v1")
	require.NoError(t, err)
	bag, err := baggage.New(m)
	require.NoError(t, err)
	assert.Nil(t, baggageAttributes(baggage.ContextWithBaggage(ctx, bag), nil))
}

func TestSessionOnRequestBody_LifecycleAndErrors(t *testing.T) {
	t.Parallel()

	t.Run("parser_resolve_error", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Director:       &noopDirector{},
			ParserRegistry: parsing.NewParserRegistry(nil, logr.Discard()),
		})
		defer sess.Close(ctx)
		_, err := sess.OnRequestBody(ctx, []byte(`{}`), nil)
		assert.Equal(t, errcommon.BadRequest, errcommon.CanonicalCode(err))
	})

	t.Run("parse_error_with_tool_calling_field_error", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Director:                    &noopDirector{},
			ParserRegistry:              newTestParserRegistry(),
			ToolCallingTelemetryEnabled: true,
		})
		defer sess.Close(ctx)
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodPost,
			Path:    reqcommon.PathChatCompletions,
			Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathChatCompletions},
			HasBody: true,
		})
		require.NoError(t, err)

		invalidTools := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":"bad"}`)
		_, err = sess.OnRequestBodyWithBaseline(sess.CallContext(), invalidTools, invalidTools, nil)
		assert.Equal(t, errcommon.BadRequest, errcommon.CanonicalCode(err))
	})

	t.Run("director_error_records_span_and_error", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Director:                    &emptyPoolSessionDirector{},
			ParserRegistry:              newTestParserRegistry(),
			ToolCallingTelemetryEnabled: true,
		})
		defer sess.Close(ctx)
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodPost,
			Path:    reqcommon.PathChatCompletions,
			Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathChatCompletions},
			HasBody: true,
		})
		require.NoError(t, err)

		body := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[]}`)
		_, err = sess.OnRequestBodyWithBaseline(sess.CallContext(), body, body, nil)
		assert.Equal(t, errcommon.ServiceUnavailable, errcommon.CanonicalCode(err))
	})

	t.Run("has_answer_local_reply_and_mark_answered", func(t *testing.T) {
		t.Parallel()
		var gotCause fwkrh.TerminationCause
		answerHeaders := map[string]string{"x-llm-d-disagg-revision": "rev-b"}
		director := &hookDirector{
			onRequest: func(_ context.Context, reqCtx *requestcontrol.RequestContext) {
				reqCtx.AnswerStatus = http.StatusPreconditionFailed
				reqCtx.AnswerReason = "cache_miss"
				reqCtx.AnswerHeaders = answerHeaders
			},
			onResponseBody: func(_ context.Context, reqCtx *requestcontrol.RequestContext, _ bool) {
				gotCause = reqCtx.TerminationCause
			},
		}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Director:                director,
			ParserRegistry:          newTestParserRegistry(),
			RequestIDResponseHeader: true,
		})
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodPost,
			Path:    reqcommon.PathCompletions,
			Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions, reqcommon.RequestIDHeaderKey: "req-answer-1"},
			HasBody: true,
		})
		require.NoError(t, err)

		decision, err := sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
		require.NoError(t, err)
		assert.Equal(t, DecisionLocalReply, decision.Kind)
		require.NotNil(t, decision.LocalReply)
		assert.Equal(t, http.StatusPreconditionFailed, decision.LocalReply.StatusCode)
		assert.Equal(t, codes.FailedPrecondition, decision.LocalReply.GRPCCode)
		assert.Equal(t, "rev-b", decision.LocalReply.Headers["x-llm-d-disagg-revision"])
		assert.Equal(t, "req-answer-1", decision.LocalReply.Headers[reqcommon.RequestIDHeaderKey])
		assert.NotContains(t, answerHeaders, reqcommon.RequestIDHeaderKey, "AnswerHeaders map must not be mutated")

		sess.MarkAnswered()
		sess.Close(ctx)
		assert.Equal(t, fwkrh.TerminationCauseAnswered, gotCause)
	})

	t.Run("mutated_body_and_mark_request_sent_releases_body", func(t *testing.T) {
		t.Parallel()
		director := &hookDirector{
			onRequest: func(_ context.Context, reqCtx *requestcontrol.RequestContext) {
				reqCtx.IncomingModelName = "orig"
				reqCtx.TargetModelName = "rewritten"
				reqCtx.Request.RawBody = []byte(`{"model":"rewritten","prompt":"hi"}`)
				reqCtx.SchedulingRequest = &fwksched.InferenceRequest{
					FairnessID: "tenant-1",
					Body:       &fwkrequest.InferenceRequestBody{Model: "orig", Stream: true},
				}
			},
		}
		ctx := t.Context()
		sess := NewSession(ctx, SessionDeps{
			Director:                    director,
			ParserRegistry:              newTestParserRegistry(),
			ToolCallingTelemetryEnabled: true,
		})
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodPost,
			Path:    reqcommon.PathChatCompletions,
			Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathChatCompletions},
			HasBody: true,
		})
		require.NoError(t, err)

		origBody := []byte(`{"model":"orig","messages":[{"role":"user","content":"hi"}],"tools":[]}`)
		decision, err := sess.OnRequestBodyWithBaseline(sess.CallContext(), origBody, origBody, nil)
		require.NoError(t, err)
		assert.Equal(t, `{"model":"rewritten","prompt":"hi"}`, string(decision.MutatedBody))
		assert.True(t, sess.ModelServerStreaming)

		sess.MarkRequestSent()
		assert.Nil(t, sess.Request.RawBody)
		assert.NotNil(t, sess.runningRequestsGauge)

		sess.Close(ctx)
	})
}

func TestSessionRequestOutcome(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		sess        Session
		err         error
		ctxErr      error
		wantOutcome string
		wantReason  string
		wantOK      bool
	}{
		{
			name:   "no_body_received",
			sess:   Session{},
			wantOK: false,
		},
		{
			name:   "response_processing_skipped",
			sess:   Session{bodyReceived: true, responseProcessingSkipped: true},
			wantOK: false,
		},
		{
			name:        "evicted",
			sess:        Session{bodyReceived: true, evicted: true, requestDroppedReason: errcommon.RequestDroppedReasonEvicted},
			wantOutcome: OutcomeEvicted,
			wantReason:  string(errcommon.RequestDroppedReasonEvicted),
			wantOK:      true,
		},
		{
			name: "error_with_context_cancelled_dropped_reason",
			sess: Session{bodyReceived: true},
			err: errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonContextCancelled)},
			},
			wantOutcome: OutcomeCancelled,
			wantReason:  string(errcommon.RequestDroppedReasonContextCancelled),
			wantOK:      true,
		},
		{
			name: "error_with_other_dropped_reason",
			sess: Session{bodyReceived: true},
			err: errcommon.Error{
				Code:    errcommon.ServiceUnavailable,
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
			},
			wantOutcome: OutcomeRejected,
			wantReason:  string(errcommon.RequestDroppedReasonNoEndpoints),
			wantOK:      true,
		},
		{
			name:        "generic_error",
			sess:        Session{bodyReceived: true},
			err:         errcommon.Error{Code: errcommon.BadRequest, Msg: "bad"},
			wantOutcome: OutcomeFailed,
			wantReason:  errcommon.BadRequest,
			wantOK:      true,
		},
		{
			name:        "response_status_code",
			sess:        Session{bodyReceived: true, responseStatusCode: errcommon.ModelServerError},
			wantOutcome: OutcomeFailed,
			wantReason:  errcommon.ModelServerError,
			wantOK:      true,
		},
		{
			name: "answered_deferred",
			sess: Session{
				bodyReceived:   true,
				answered:       true,
				RequestContext: requestcontrol.RequestContext{AnswerReason: "cache_miss"},
			},
			wantOutcome: OutcomeDeferred,
			wantReason:  "cache_miss",
			wantOK:      true,
		},
		{
			name: "response_complete_with_error_termination",
			sess: Session{
				bodyReceived:     true,
				responseComplete: true,
				RequestContext:   requestcontrol.RequestContext{TerminationCause: fwkrh.TerminationCauseError},
			},
			wantOutcome: OutcomeFailed,
			wantReason:  errcommon.ModelServerError,
			wantOK:      true,
		},
		{
			name:        "response_complete_success",
			sess:        Session{bodyReceived: true, responseComplete: true},
			wantOutcome: OutcomeCompleted,
			wantOK:      true,
		},
		{
			name:        "context_cancelled",
			sess:        Session{bodyReceived: true},
			ctxErr:      context.Canceled,
			wantOutcome: OutcomeCancelled,
			wantOK:      true,
		},
		{
			name:        "unknown_failure",
			sess:        Session{bodyReceived: true},
			wantOutcome: OutcomeFailed,
			wantReason:  errcommon.Unknown,
			wantOK:      true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			outcome, reason, ok := tc.sess.requestOutcome(tc.err, tc.ctxErr)
			assert.Equal(t, tc.wantOK, ok)
			assert.Equal(t, tc.wantOutcome, outcome)
			assert.Equal(t, tc.wantReason, reason)
		})
	}
}

type dynamicUncomparableTracerProvider struct {
	trace.TracerProvider
	extra any
}

func TestSessionTracer_DynamicUncomparableProvider(t *testing.T) {
	prevProvider := otel.GetTracerProvider()
	sessionTracerCache.Store(nil)
	t.Cleanup(func() {
		otel.SetTracerProvider(prevProvider)
		sessionTracerCache.Store(nil)
	})

	uncomparable := dynamicUncomparableTracerProvider{
		TracerProvider: noop.NewTracerProvider(),
		extra:          []int{1, 2},
	}
	// Static type is comparable, while the dynamic value is not.
	require.True(t, reflect.TypeOf(uncomparable).Comparable())
	require.False(t, reflect.ValueOf(uncomparable).Comparable())

	otel.SetTracerProvider(uncomparable)

	// First request against a dynamically uncomparable provider must not panic or cache.
	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{Director: &mockRequestDirector{}})
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method: http.MethodPost,
		Path:   reqcommon.PathCompletions,
		Headers: map[string]string{
			":method": http.MethodPost,
			":path":   reqcommon.PathCompletions,
		},
		HasBody: true,
	})
	require.NoError(t, err)
	sess.Close(ctx)
	assert.Nil(t, sessionTracerCache.Load(), "dynamically uncomparable provider must not be cached")

	// Switching from a cached comparable instance of the same wrapper type to
	// an uncomparable instance must also not panic.
	comparable := dynamicUncomparableTracerProvider{
		TracerProvider: noop.NewTracerProvider(),
		extra:          1,
	}
	otel.SetTracerProvider(comparable)
	require.NotNil(t, sessionTracer())
	require.NotNil(t, sessionTracerCache.Load())

	otel.SetTracerProvider(uncomparable)
	assert.NotPanics(t, func() {
		require.NotNil(t, sessionTracer())
	})
}

func TestSession_PropagatesPreTokenizedPromptToDirector(t *testing.T) {
	t.Parallel()
	want := &reqcommon.PromptTokens{
		TokenIDs: []uint32{1, 10, 20},
		MultiModalFeatures: []reqcommon.MultiModalFeature{{
			Modality: reqcommon.ModalityImage,
			Hash:     "img-1",
			Offset:   1,
			Length:   1,
		}},
	}
	var got *reqcommon.PromptTokens
	dir := &hookDirector{
		onRequest: func(ctx context.Context, _ *requestcontrol.RequestContext) {
			got = reqcommon.PreTokenizedPromptFromContext(ctx)
		},
	}

	ctx := reqcommon.WithPreTokenizedPrompt(t.Context(), want)
	sess := NewSession(ctx, SessionDeps{
		Director:       dir,
		ParserRegistry: newTestParserRegistry(),
	})
	defer sess.Close(ctx)

	action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method: http.MethodPost,
		Path:   reqcommon.PathChatCompletions,
		Headers: map[string]string{
			":method": http.MethodPost,
			":path":   reqcommon.PathChatCompletions,
		},
		HasBody: true,
	})
	require.NoError(t, err)
	require.True(t, action.NeedBody)

	_, err = sess.OnRequestBody(ctx, []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`), nil)
	require.NoError(t, err)
	assert.Same(t, want, got)
}

func BenchmarkSessionBuildRequestHeaderMutations(b *testing.B) {
	ctx := log.IntoContext(context.Background(), logr.Discard())
	for _, count := range []int{20, 50} {
		b.Run("unchanged/"+strconv.Itoa(count)+"headers", func(b *testing.B) {
			sess := NewSession(ctx, SessionDeps{Director: &noopDirector{}})
			defer sess.Close(ctx)
			if _, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:  http.MethodPost,
				Path:    reqcommon.PathChatCompletions,
				Headers: buildBenchSessionRequestHeaders(count),
				HasBody: true,
			}); err != nil {
				b.Fatal(err)
			}
			sess.TargetEndpoint = "10.0.0.1:8000"
			sess.RequestSize = 512
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				_ = sess.buildRequestHeaderMutations(ctx, sess.inboundReqHeaders, sess.inboundReqDuplicates)
			}
		})
	}
}

func BenchmarkSessionBuildRequestDynamicMetadata(b *testing.B) {
	ctx := log.IntoContext(context.Background(), logr.Discard())
	for _, bm := range []struct {
		name   string
		scores int
		// responseFields is the number of dynamic metadata fields a
		// request-phase plugin set, which are merged into the result.
		responseFields int
	}{
		{name: "0scores"},
		{name: "4scores", scores: 4},
		{name: "16scores", scores: 16},
		{name: "0scores_4responseFields", responseFields: 4},
	} {
		b.Run(bm.name, func(b *testing.B) {
			sess := NewSession(ctx, SessionDeps{Director: &noopDirector{}, EmitEndpointScores: true})
			defer sess.Close(ctx)
			sess.TargetEndpoint = "10.0.0.1:8000"
			if bm.scores > 0 {
				sess.TargetEndpointScores = make(map[string]float64, bm.scores)
				for i := range bm.scores {
					sess.TargetEndpointScores[fmt.Sprintf("10.0.0.%d:8000", i+1)] = float64(i) / float64(bm.scores)
				}
			}
			if bm.responseFields > 0 {
				fields := make(map[string]*structpb.Value, bm.responseFields)
				for i := range bm.responseFields {
					fields[fmt.Sprintf("plugin.namespace.%d", i)] = structpb.NewStringValue("value")
				}
				sess.Response.DynamicMetadata = &structpb.Struct{Fields: fields}
			}
			b.ReportAllocs()
			b.ResetTimer()
			for b.Loop() {
				_ = sess.buildRequestDynamicMetadata()
			}
		})
	}
}
