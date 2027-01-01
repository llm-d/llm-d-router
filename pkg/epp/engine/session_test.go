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
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/codes"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/models"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/modelhealth"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/endpointhealth"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

type noopDirector struct{}

func (*noopDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	return reqCtx, nil
}

func (*noopDirector) HandleResponseHeader(_ context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	return reqCtx
}

func (*noopDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, _ bool) *requestcontrol.RequestContext {
	return reqCtx
}

func (*noopDirector) GetRandomEndpoint() *fwkdl.EndpointMetadata { return nil }

type hookDirector struct {
	noopDirector
	onRequest        func(ctx context.Context, reqCtx *requestcontrol.RequestContext)
	onResponseHeader func(ctx context.Context, reqCtx *requestcontrol.RequestContext)
	onResponseBody   func(ctx context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool)
}

func (d *hookDirector) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	reqCtx.TargetPod = &fwkdl.EndpointMetadata{}
	reqCtx.TargetEndpoint = "10.0.0.1:8000"
	if d.onRequest != nil {
		d.onRequest(ctx, reqCtx)
	}
	return reqCtx, nil
}

func (d *hookDirector) HandleResponseHeader(ctx context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	if d.onResponseHeader != nil {
		d.onResponseHeader(ctx, reqCtx)
	}
	return reqCtx
}

func (d *hookDirector) HandleResponseBody(ctx context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	if d.onResponseBody != nil {
		d.onResponseBody(ctx, reqCtx, endOfStream)
	}
	return reqCtx
}

type countingEvictionLookup struct {
	EvictionLookup
	deregisterCalls atomic.Int32
}

func (c *countingEvictionLookup) Deregister(requestID string) {
	c.deregisterCalls.Add(1)
	c.EvictionLookup.Deregister(requestID)
}

func newTestParserRegistry() *parsing.ParserRegistry {
	return parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
}

func TestSessionEviction_BindBeforeAndAfterEvict(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		bindFirst bool
	}{
		{name: "bind_before_evict", bindFirst: true},
		{name: "bind_after_evict", bindFirst: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			registry := eviction.NewEvictionRegistry()
			evictor := eviction.NewImmediateResponseEvictor()
			evictor.SetRegistry(registry)

			var item *fwkfc.EvictionItem
			var directorDone <-chan struct{}
			var gotCause fwkrh.TerminationCause
			director := &hookDirector{
				onRequest: func(dCtx context.Context, reqCtx *requestcontrol.RequestContext) {
					directorDone = dCtx.Done()
					ch := make(chan struct{})
					registry.Register(reqCtx.Request.ID, ch)
					item = &fwkfc.EvictionItem{RequestID: reqCtx.Request.ID, EvictCh: ch}
					if !tc.bindFirst {
						_ = evictor.Evict(ctx, item)
					}
				},
				onResponseBody: func(_ context.Context, reqCtx *requestcontrol.RequestContext, _ bool) {
					gotCause = reqCtx.TerminationCause
				},
			}

			sess := NewSession(ctx, SessionDeps{
				Director:       director,
				ParserRegistry: newTestParserRegistry(),
				EvictionLookup: registry,
			})
			var earlyContext context.Context
			if tc.bindFirst {
				earlyContext = sess.Context()
			}

			action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
				Method:  http.MethodPost,
				Path:    reqcommon.PathCompletions,
				Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions, reqcommon.RequestIDHeaderKey: "req-1"},
				HasBody: true,
			})
			require.NoError(t, err)
			require.True(t, action.NeedBody)

			decision, err := sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
			require.NoError(t, err)
			require.Equal(t, DecisionRoute, decision.Kind)
			require.NotNil(t, item)

			if tc.bindFirst {
				assert.Nil(t, sess.EvictionReply())
				require.NoError(t, evictor.Evict(ctx, item))
				require.ErrorIs(t, context.Cause(earlyContext), errEvicted)
			}

			select {
			case <-sess.Context().Done():
			default:
				t.Fatal("expected session context to be cancelled on eviction")
			}
			// Eviction must not cancel the parent-derived context passed to Director.HandleRequest.
			select {
			case <-directorDone:
				t.Fatal("expected director context to remain open on eviction")
			default:
			}

			reply := sess.EvictionReply()
			require.NotNil(t, reply)
			assert.Equal(t, http.StatusTooManyRequests, reply.StatusCode)
			assert.Equal(t, codes.ResourceExhausted, reply.GRPCCode)
			assert.Equal(t, reqcommon.ContentTypeJSON, reply.Headers[reqcommon.HeaderContentType])
			assert.Equal(t, string(errcommon.RequestDroppedReasonEvicted), reply.Headers[errcommon.RequestDroppedReasonHeaderKey])
			assert.Contains(t, string(reply.Body), "request_id: req-1")

			sess.Close(ctx)
			assert.Equal(t, fwkrh.TerminationCauseEvicted, gotCause)
		})
	}
}

func TestSessionEvictionReply_NilWhenNotEvictedOrComplete(t *testing.T) {
	t.Parallel()

	t.Run("parent_cancel_is_not_eviction", func(t *testing.T) {
		t.Parallel()
		parentCtx, cancel := context.WithCancel(t.Context())
		sess := NewSession(parentCtx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestParserRegistry()})
		cancel()
		<-sess.Context().Done()
		assert.Nil(t, sess.EvictionReply())
		sess.Close(parentCtx)
	})

	t.Run("eviction_after_response_complete", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		registry := eviction.NewEvictionRegistry()
		evictor := eviction.NewImmediateResponseEvictor()
		evictor.SetRegistry(registry)

		var item *fwkfc.EvictionItem
		director := &hookDirector{
			onRequest: func(_ context.Context, reqCtx *requestcontrol.RequestContext) {
				ch := make(chan struct{})
				registry.Register(reqCtx.Request.ID, ch)
				item = &fwkfc.EvictionItem{RequestID: reqCtx.Request.ID, EvictCh: ch}
			},
		}
		sess := NewSession(ctx, SessionDeps{
			Director:       director,
			ParserRegistry: newTestParserRegistry(),
			EvictionLookup: registry,
		})
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodPost,
			Path:    reqcommon.PathCompletions,
			Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions},
			HasBody: true,
		})
		require.NoError(t, err)
		_, err = sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
		require.NoError(t, err)

		sess.OnResponseHeaders(ctx, ResponseHeadersInput{StatusCode: http.StatusOK})
		sess.OnResponseBodyChunk(ctx, []byte(`{"choices":[]}`), true)
		require.True(t, sess.ResponseComplete())

		require.NoError(t, evictor.Evict(ctx, item))
		<-sess.Context().Done()
		assert.Nil(t, sess.EvictionReply())
		sess.Close(ctx)
	})

	t.Run("eviction_after_skipped_response_dispatch", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		registry := eviction.NewEvictionRegistry()
		evictor := eviction.NewImmediateResponseEvictor()
		evictor.SetRegistry(registry)
		lookup := &countingEvictionLookup{EvictionLookup: registry}

		var item *fwkfc.EvictionItem
		var gotCause fwkrh.TerminationCause
		var sawSkip bool
		director := &hookDirector{
			onRequest: func(_ context.Context, reqCtx *requestcontrol.RequestContext) {
				sawSkip = reqCtx.SkipResponseProcessing
				ch := make(chan struct{})
				registry.Register(reqCtx.Request.ID, ch)
				item = &fwkfc.EvictionItem{RequestID: reqCtx.Request.ID, EvictCh: ch}
			},
			onResponseBody: func(_ context.Context, reqCtx *requestcontrol.RequestContext, _ bool) {
				gotCause = reqCtx.TerminationCause
			},
		}
		sess := NewSession(ctx, SessionDeps{
			Director:       director,
			ParserRegistry: newTestParserRegistry(),
			EvictionLookup: lookup,
		})
		path := reqcommon.PathCompletions + "/render"
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:  http.MethodPost,
			Path:    path,
			HasBody: true,
		})
		require.NoError(t, err)
		decision, err := sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
		require.NoError(t, err)
		require.True(t, decision.SkipResponseProcessing)
		assert.True(t, sawSkip)
		require.NotNil(t, item)
		assert.Equal(t, int32(1), lookup.deregisterCalls.Load())

		require.NoError(t, evictor.Evict(ctx, item))
		// OnRequestBody skips BindCancel, so eviction leaves the session context open.
		assert.NoError(t, sess.Context().Err())
		assert.Nil(t, sess.EvictionReply())
		assert.False(t, sess.evicted)
		assert.Empty(t, sess.responseStatusCode)

		sess.Close(ctx)
		assert.Equal(t, fwkrh.TerminationCauseNotObserved, gotCause)
		assert.Empty(t, sess.responseStatusCode)
		// Close skips Deregister because evictionBound stays false.
		assert.Equal(t, int32(1), lookup.deregisterCalls.Load())
	})

	t.Run("eviction_with_cancelled_context_when_response_skipped", func(t *testing.T) {
		t.Parallel()
		ctx := t.Context()
		var gotCause fwkrh.TerminationCause
		sess := NewSession(ctx, SessionDeps{
			Director: &hookDirector{
				onResponseBody: func(_ context.Context, reqCtx *requestcontrol.RequestContext, _ bool) {
					gotCause = reqCtx.TerminationCause
				},
			},
			EvictionLookup: eviction.NewEvictionRegistry(),
		})
		// No normal session lifecycle combines responseProcessingSkipped with
		// errEvicted. Set unexported fields to pin the defensive guard in
		// EvictionReply.
		sess.TargetPod = &fwkdl.EndpointMetadata{}
		sess.responseProcessingSkipped = true
		sess.ensureEvictionContext()
		sess.cancelOnEviction()

		assert.Nil(t, sess.EvictionReply())
		assert.False(t, sess.evicted)
		assert.Empty(t, sess.responseStatusCode)

		sess.Close(ctx)
		assert.Equal(t, fwkrh.TerminationCauseNotObserved, gotCause)
		assert.Empty(t, sess.responseStatusCode)
	})
}

func TestSessionClose_IdempotentAndCancelsContext(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	registry := &countingEvictionLookup{EvictionLookup: eviction.NewEvictionRegistry()}
	var cleanupCalls atomic.Int32
	director := &hookDirector{
		onResponseBody: func(_ context.Context, _ *requestcontrol.RequestContext, endOfStream bool) {
			if endOfStream {
				cleanupCalls.Add(1)
			}
		},
	}

	sess := NewSession(ctx, SessionDeps{
		Director:       director,
		ParserRegistry: newTestParserRegistry(),
		EvictionLookup: registry,
	})
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    reqcommon.PathCompletions,
		Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions},
		HasBody: true,
	})
	require.NoError(t, err)
	_, err = sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
	require.NoError(t, err)

	sess.Close(ctx)
	select {
	case <-sess.Context().Done():
	default:
		t.Fatal("expected Close to cancel session context")
	}
	sess.Close(ctx)

	assert.Equal(t, int32(1), cleanupCalls.Load())
	assert.Equal(t, int32(1), registry.deregisterCalls.Load())
}

func TestSessionOnResponseHeaders_ServedEndpointAndBodyMode(t *testing.T) {
	t.Parallel()

	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{Director: &noopDirector{}})
	sess.IncomingModelName = "client-model"
	sess.TargetModelName = "backend-model"

	action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
		StatusCode:     http.StatusOK,
		Headers:        map[string]string{"content-type": reqcommon.MediaTypeEventStream},
		ServedEndpoint: "10.0.0.2:8000",
	})
	assert.Equal(t, BodyModeStream, action.BodyMode)
	assert.True(t, action.LengthChanges)
	assert.Equal(t, "200", sess.Response.Headers[":status"])
	lb := sess.Request.Metadata[metadata.DestinationEndpointNamespace].(map[string]any)
	assert.Equal(t, "10.0.0.2:8000", lb[metadata.DestinationEndpointServedKey])

	// Writing ServedEndpoint must not mutate the caller's metadata maps.
	callerLB := map[string]any{"existing": "keep"}
	callerMeta := map[string]any{metadata.DestinationEndpointNamespace: callerLB}
	sess.OnResponseHeaders(ctx, ResponseHeadersInput{
		StatusCode:     http.StatusOK,
		ServedEndpoint: "10.0.0.4:8000",
		Metadata:       callerMeta,
	})
	assert.Equal(t, map[string]any{"existing": "keep"}, callerLB)
	lb = sess.Request.Metadata[metadata.DestinationEndpointNamespace].(map[string]any)
	assert.Equal(t, "10.0.0.4:8000", lb[metadata.DestinationEndpointServedKey])
	assert.Equal(t, "keep", lb["existing"])

	// Existing served endpoint metadata takes precedence over ServedEndpoint.
	sess.OnResponseHeaders(ctx, ResponseHeadersInput{
		StatusCode:     http.StatusOK,
		ServedEndpoint: "10.0.0.9:8000",
		Metadata: map[string]any{
			metadata.DestinationEndpointNamespace: map[string]any{
				metadata.DestinationEndpointServedKey: "10.0.0.3:8000",
			},
		},
	})
	lb = sess.Request.Metadata[metadata.DestinationEndpointNamespace].(map[string]any)
	assert.Equal(t, "10.0.0.3:8000", lb[metadata.DestinationEndpointServedKey])
}

func TestSessionTerminationCause(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		evicted  bool
		answered bool
		skipped  bool
		ctxErr   error
		want     fwkrh.TerminationCause
	}{
		{name: "answered", answered: true, ctxErr: context.Canceled, want: fwkrh.TerminationCauseAnswered},
		{name: "evicted_outranks_cancel", evicted: true, ctxErr: context.Canceled, want: fwkrh.TerminationCauseEvicted},
		{name: "client_disconnect", ctxErr: context.Canceled, want: fwkrh.TerminationCauseClientDisconnect},
		{name: "error", want: fwkrh.TerminationCauseError},
		{name: "skipped", skipped: true, want: fwkrh.TerminationCauseNotObserved},
		{name: "skipped_with_cancel", skipped: true, ctxErr: context.Canceled, want: fwkrh.TerminationCauseNotObserved},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := &Session{deps: &SessionDeps{}, evicted: tt.evicted, answered: tt.answered, responseProcessingSkipped: tt.skipped}
			assert.Equal(t, tt.want, s.terminationCause(tt.ctxErr))
		})
	}
}

func TestSessionSetGRPCStatusError(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		grpcStatus string
		presetCode string
		wantCode   string
		wantCause  fwkrh.TerminationCause
	}{
		{name: "unavailable", grpcStatus: "14", wantCode: errcommon.ModelServerError, wantCause: fwkrh.TerminationCauseError},
		{name: "invalid_argument", grpcStatus: "3", wantCode: errcommon.ModelServerClientError, wantCause: fwkrh.TerminationCauseError},
		{name: "preset_kept", grpcStatus: "14", presetCode: errcommon.ModelServerClientError, wantCode: errcommon.ModelServerClientError, wantCause: fwkrh.TerminationCauseError},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := &Session{deps: &SessionDeps{}, responseStatusCode: tt.presetCode}
			s.setGRPCStatusError(tt.grpcStatus)
			assert.Equal(t, tt.wantCode, s.responseStatusCode)
			assert.Equal(t, tt.wantCause, s.TerminationCause)
		})
	}
}

func TestSessionRequestOutcome_Evicted(t *testing.T) {
	t.Parallel()
	s := &Session{
		deps:                 &SessionDeps{},
		bodyReceived:         true,
		evicted:              true,
		requestDroppedReason: errcommon.RequestDroppedReasonEvictedPriority,
	}
	outcome, reason, ok := s.requestOutcome(nil, nil)
	require.True(t, ok)
	assert.Equal(t, OutcomeEvicted, outcome)
	assert.Equal(t, string(errcommon.RequestDroppedReasonEvictedPriority), reason)
}

func TestSessionEvictionReply_RequestIDHandling(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name     string
		eppID    string
		clientID string
		wantBody string
	}{
		{
			name:     "no_request_id",
			wantBody: `{"error":{"message":"request evicted by flow control","type":"rate_limit_error","code":429}}`,
		},
		{
			name:     "valid_client_id",
			clientID: "req-1",
			wantBody: `{"error":{"message":"request evicted by flow control (request_id: req-1)","type":"rate_limit_error","code":429}}`,
		},
		{
			name:     "invalid_client_id_uses_epp_id",
			eppID:    "epp-1",
			clientID: "bad id <script>",
			wantBody: `{"error":{"message":"request evicted by flow control (request_id: epp-1)","type":"rate_limit_error","code":429}}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			s := NewSession(t.Context(), SessionDeps{})
			s.Request.ID = tt.eppID
			s.xRequestID = tt.clientID
			s.evicted = true
			reply := s.EvictionReply()
			require.NotNil(t, reply)
			assert.Equal(t, http.StatusTooManyRequests, reply.StatusCode)
			assert.Equal(t, tt.wantBody, string(reply.Body))
			assert.Equal(t, map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON}, reply.Headers)
		})
	}
}

func TestSession_SingleChunkLeavesITLObserverNil(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{
		Director:       &noopDirector{},
		ParserRegistry: newTestParserRegistry(),
	})
	sess.ModelServerStreaming = true
	sess.Request.Headers = map[string]string{":path": reqcommon.PathChatCompletions}
	sess.Response.Headers = map[string]string{reqcommon.HeaderContentType: reqcommon.MediaTypeEventStream}
	sess.handleResponseBody(ctx, []byte("data: [DONE]\n\n"), true)
	assert.Nil(t, sess.itlObserver)
}

func TestSession_WithoutEvictionReusesParentContext(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{})
	assert.Equal(t, ctx, sess.Context())
	assert.Nil(t, sess.cancelCause)
	sess.Close(ctx)
}

func TestRejectedSessionDefersEvictionContext(t *testing.T) {
	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{
		Director:       &emptyPoolSessionDirector{},
		ParserRegistry: newTestParserRegistry(),
		EvictionLookup: eviction.NewEvictionRegistry(),
	})
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: reqcommon.PathCompletions, HasBody: true})
	require.NoError(t, err)
	_, err = sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
	require.Equal(t, errcommon.ServiceUnavailable, errcommon.CanonicalCode(err))
	sess.Close(ctx)
	require.Nil(t, sess.cancelCause, "a rejected request never binds an eviction callback")
	require.ErrorIs(t, sess.Context().Err(), context.Canceled)
	require.NoError(t, ctx.Err())
}

func TestSessionEvictionReply_CompleteWithNilRequest(t *testing.T) {
	t.Parallel()
	sess := NewSession(t.Context(), SessionDeps{})
	sess.Request = nil
	sess.evicted = true
	sess.responseComplete = true
	assert.Nil(t, sess.EvictionReply())
}

func TestSessionRoutingDecision_MultipleTargets(t *testing.T) {
	t.Parallel()

	primary := &fwkdl.EndpointMetadata{Address: "10.0.0.2", Port: "8000"}
	fallback := &fwkdl.EndpointMetadata{Address: "2001:db8::3", Port: "8000"}
	prefill := &fwkdl.EndpointMetadata{Address: "10.0.0.9", Port: "8001"}
	primaryEP := fwksched.NewEndpoint(primary, nil, nil)
	fallbackEP := fwksched.NewEndpoint(fallback, nil, nil)
	const joined = "10.0.0.2:8000,[2001:db8::3]:8000"

	director := &hookDirector{
		onRequest: func(_ context.Context, reqCtx *requestcontrol.RequestContext) {
			reqCtx.TargetPod = primaryEP.GetMetadata()
			reqCtx.TargetEndpoint = joined
			reqCtx.SchedulingRequest = &fwksched.InferenceRequest{
				SchedulingResult: &fwksched.SchedulingResult{
					PrimaryProfileName: "decode",
					ProfileResults: map[string]*fwksched.ProfileRunResult{
						"decode": {
							TargetEndpoints: []fwksched.Endpoint{
								primaryEP, nil, fwksched.NewEndpoint(nil, nil, nil), fallbackEP,
							},
						},
						"prefill": {
							TargetEndpoints: []fwksched.Endpoint{
								fwksched.NewEndpoint(prefill, nil, nil),
							},
						},
					},
				},
			}
		},
	}

	ctx := t.Context()
	sess := NewSession(ctx, SessionDeps{
		Director:       director,
		ParserRegistry: newTestParserRegistry(),
	})
	defer sess.Close(ctx)

	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    reqcommon.PathCompletions,
		Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions},
		HasBody: true,
	})
	require.NoError(t, err)

	decision, err := sess.OnRequestBody(ctx, []byte(`{"model":"m","prompt":"hi"}`), nil)
	require.NoError(t, err)

	require.Len(t, decision.Targets, 2)
	assert.Equal(t, "10.0.0.2:8000", decision.Targets[0].HostPort)
	assert.Same(t, primaryEP.GetMetadata(), decision.Targets[0].Metadata)
	assert.Equal(t, "[2001:db8::3]:8000", decision.Targets[1].HostPort)
	assert.Same(t, fallbackEP.GetMetadata(), decision.Targets[1].Metadata)
	assert.Equal(t, joined, decision.HeaderMutations.Set[metadata.DestinationEndpointKey])
	lbMeta := decision.DynamicMetadata.GetFields()[metadata.DestinationEndpointNamespace].GetStructValue()
	require.NotNil(t, lbMeta)
	assert.Equal(t, joined, lbMeta.GetFields()[metadata.DestinationEndpointKey].GetStringValue())
}

func gatherCounter(t *testing.T, name string, labels map[string]string) float64 {
	t.Helper()
	val, _ := gatherMetric(t, name, labels)
	return val
}

func TestSessionClose_EvictionSkippedResponseRemainsNotObserved(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	registry := eviction.NewEvictionRegistry()
	evictor := eviction.NewImmediateResponseEvictor()
	evictor.SetRegistry(registry)
	lookup := &countingEvictionLookup{EvictionLookup: registry}

	var gotCause fwkrh.TerminationCause
	director := &hookDirector{
		onRequest: func(_ context.Context, reqCtx *requestcontrol.RequestContext) {
			ch := make(chan struct{})
			registry.Register(reqCtx.Request.ID, ch)
			_ = evictor.Evict(ctx, &fwkfc.EvictionItem{RequestID: reqCtx.Request.ID, EvictCh: ch})
		},
		onResponseBody: func(_ context.Context, reqCtx *requestcontrol.RequestContext, _ bool) {
			gotCause = reqCtx.TerminationCause
		},
	}

	sess := NewSession(ctx, SessionDeps{
		Director:       director,
		ParserRegistry: newTestParserRegistry(),
		EvictionLookup: lookup,
	})
	path := reqcommon.PathCompletions + "/render"
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    path,
		Headers: map[string]string{":method": http.MethodPost, ":path": path},
		HasBody: true,
	})
	require.NoError(t, err)

	decision, err := sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"m","prompt":"hi"}`), nil)
	require.NoError(t, err)
	require.True(t, decision.SkipResponseProcessing)
	assert.NoError(t, sess.Context().Err())
	assert.Nil(t, sess.EvictionReply())

	sess.Close(ctx)
	assert.Equal(t, fwkrh.TerminationCauseNotObserved, gotCause)
	assert.Empty(t, sess.responseStatusCode)
	assert.Equal(t, int32(1), lookup.deregisterCalls.Load())
}

func TestSessionClose_EvictionWithoutReplySetsResourceExhausted(t *testing.T) {
	metrics.Register()
	ctx := t.Context()
	const model = "evict-close-no-reply"

	errLabels := map[string]string{"model_name": model, "error_code": errcommon.ResourceExhausted}
	outcomeLabels := map[string]string{"model_name": model, "outcome": OutcomeEvicted}
	beforeErr := gatherCounter(t, "llm_d_epp_request_error_total", errLabels)
	beforeOutcome := gatherCounter(t, "llm_d_epp_request_outcome_total", outcomeLabels)

	registry := eviction.NewEvictionRegistry()
	evictor := eviction.NewImmediateResponseEvictor()
	evictor.SetRegistry(registry)

	var item *fwkfc.EvictionItem
	var gotCause fwkrh.TerminationCause
	director := &hookDirector{
		onRequest: func(_ context.Context, reqCtx *requestcontrol.RequestContext) {
			reqCtx.IncomingModelName = model
			reqCtx.TargetModelName = model
			ch := make(chan struct{})
			registry.Register(reqCtx.Request.ID, ch)
			item = &fwkfc.EvictionItem{RequestID: reqCtx.Request.ID, EvictCh: ch}
		},
		onResponseBody: func(_ context.Context, reqCtx *requestcontrol.RequestContext, _ bool) {
			gotCause = reqCtx.TerminationCause
		},
	}

	sess := NewSession(ctx, SessionDeps{
		Director:       director,
		ParserRegistry: newTestParserRegistry(),
		EvictionLookup: registry,
	})
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    reqcommon.PathCompletions,
		Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions},
		HasBody: true,
	})
	require.NoError(t, err)
	_, err = sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"`+model+`","prompt":"hi"}`), nil)
	require.NoError(t, err)
	require.NoError(t, evictor.Evict(ctx, item))

	sess.Close(ctx)
	assert.Equal(t, fwkrh.TerminationCauseEvicted, gotCause)
	assert.Equal(t, errcommon.ResourceExhausted, sess.responseStatusCode)
	assert.Equal(t, errcommon.RequestDroppedReasonEvicted, sess.requestDroppedReason)
	assert.Equal(t, beforeErr+1, gatherCounter(t, "llm_d_epp_request_error_total", errLabels))
	assert.Equal(t, beforeOutcome+1, gatherCounter(t, "llm_d_epp_request_outcome_total", outcomeLabels))
}

func TestBuildRequestHeaderMutations_MixedCaseSetHeaderNotRemoved(t *testing.T) {
	t.Parallel()
	sess := NewSession(t.Context(), SessionDeps{})
	sess.TargetEndpoint = "10.0.0.1:8000"
	sess.RequestSize = 128
	sess.Request.Headers = map[string]string{
		"X-Prefiller-Host-Port": "10.0.0.9:8000",
		"X-Custom":              "v2",
	}
	inbound := map[string]string{
		"x-custom": "v1",
	}

	mut := sess.buildRequestHeaderMutations(t.Context(), inbound, nil)
	assert.Equal(t, "10.0.0.9:8000", mut.Set["X-Prefiller-Host-Port"])
	assert.Equal(t, "128", mut.Set["Content-Length"])
	assert.Equal(t, "v2", mut.Set["X-Custom"])
	assert.NotContains(t, mut.Remove, "x-prefiller-host-port")
	assert.NotContains(t, mut.Remove, "x-custom")
}

type cloningDirector struct{}

func (*cloningDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	cloned := *reqCtx
	cloned.TargetEndpoint = "10.0.0.42:8000"
	cloned.TargetModelName = "cloned-model"
	return &cloned, nil
}

func (*cloningDirector) HandleResponseHeader(_ context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	cloned := *reqCtx
	headers := make(map[string]string, len(reqCtx.Response.Headers)+1)
	for k, v := range reqCtx.Response.Headers {
		headers[k] = v
	}
	headers["x-cloned-response"] = "yes"
	respCopy := *reqCtx.Response
	respCopy.Headers = headers
	cloned.Response = &respCopy
	return &cloned
}

func (*cloningDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	cloned := *reqCtx
	if endOfStream {
		cloned.TargetModelName = "cloned-final-model"
	}
	return &cloned
}

func (*cloningDirector) GetRandomEndpoint() *fwkdl.EndpointMetadata { return nil }

func TestSession_DirectorReturningNewRequestContext(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	sess := NewSession(ctx, SessionDeps{
		Director:       &cloningDirector{},
		ParserRegistry: newTestParserRegistry(),
	})
	action, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:  http.MethodPost,
		Path:    reqcommon.PathCompletions,
		Headers: map[string]string{":method": http.MethodPost, ":path": reqcommon.PathCompletions},
		HasBody: true,
	})
	require.NoError(t, err)
	require.True(t, action.NeedBody)

	decision, err := sess.OnRequestBody(sess.CallContext(), []byte(`{"model":"orig","prompt":"hi"}`), nil)
	require.NoError(t, err)
	require.Len(t, decision.Targets, 1)
	assert.Equal(t, "10.0.0.42:8000", decision.Targets[0].HostPort)
	assert.Equal(t, "cloned-model", sess.TargetModelName)

	respAction := sess.OnResponseHeaders(sess.CallContext(), ResponseHeadersInput{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{":status": "200", "content-type": "application/json"},
	})
	assert.Equal(t, "yes", respAction.Mutations.Set["x-cloned-response"])

	sess.OnResponseBodyChunk(sess.CallContext(), []byte(`{"id":"1"}`), true)
	assert.Equal(t, "cloned-final-model", sess.TargetModelName)
}

func TestSessionCallContext_Propagation(t *testing.T) {
	type markerKey struct{}
	prevProvider := otel.GetTracerProvider()
	sessionTracerCache.Store(nil)
	tp := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample()))
	otel.SetTracerProvider(tp)
	t.Cleanup(func() {
		_ = tp.Shutdown(context.Background())
		otel.SetTracerProvider(prevProvider)
		sessionTracerCache.Store(nil)
	})

	type observedContext struct {
		marker      string
		spanCtx     trace.SpanContext
		attrID      string
		attrSource  string
		hasAttr     bool
		loggedReqID bool
	}

	newCase := func(t *testing.T) (context.Context, context.Context, trace.SpanContext, func(context.Context) []observedContext) {
		t.Helper()
		var loggedReqID atomic.Bool
		baseLogger := funcr.New(func(_, args string) {
			if strings.Contains(args, "req-ctx-1") {
				loggedReqID.Store(true)
			}
		}, funcr.Options{})
		origCtx := log.IntoContext(t.Context(), baseLogger)

		var observed []observedContext
		record := func(ctx context.Context) {
			marker, _ := ctx.Value(markerKey{}).(string)
			attrID, attrSource, hasAttr := tracing.RequestAttribution(ctx)
			loggedReqID.Store(false)
			log.FromContext(ctx).Info("probe")
			observed = append(observed, observedContext{
				marker:      marker,
				spanCtx:     trace.SpanFromContext(ctx).SpanContext(),
				attrID:      attrID,
				attrSource:  attrSource,
				hasAttr:     hasAttr,
				loggedReqID: loggedReqID.Load(),
			})
		}

		director := &hookDirector{
			onRequest: func(ctx context.Context, _ *requestcontrol.RequestContext) {
				tracing.SetRequestAttribution(ctx, "tenant-ctx", tracing.AttributionSourceHeader)
				record(ctx)
			},
			onResponseHeader: func(ctx context.Context, _ *requestcontrol.RequestContext) {
				record(ctx)
			},
			onResponseBody: func(ctx context.Context, _ *requestcontrol.RequestContext, _ bool) {
				record(ctx)
			},
		}
		sess := NewSession(origCtx, SessionDeps{
			Director:       director,
			ParserRegistry: newTestParserRegistry(),
		})
		t.Cleanup(func() { sess.Close(origCtx) })
		assert.Nil(t, sess.CallContext())

		_, err := sess.OnRequestHeaders(origCtx, RequestHeadersInput{
			Method:  http.MethodPost,
			Path:    reqcommon.PathCompletions,
			Headers: map[string]string{reqcommon.RequestIDHeaderKey: "req-ctx-1"},
			HasBody: true,
		})
		require.NoError(t, err)
		callCtx := sess.CallContext()
		require.NotNil(t, callCtx)
		sessionSpan := trace.SpanFromContext(callCtx).SpanContext()
		require.True(t, sessionSpan.IsValid())

		run := func(passCtx context.Context) []observedContext {
			t.Helper()
			_, err := sess.OnRequestBody(passCtx, []byte(`{"model":"m","prompt":"hi"}`), nil)
			require.NoError(t, err)
			sess.OnResponseHeaders(passCtx, ResponseHeadersInput{StatusCode: http.StatusOK})
			sess.OnResponseBodyChunk(passCtx, []byte(`{"choices":[]}`), true)
			require.Len(t, observed, 3)
			return observed
		}
		return origCtx, callCtx, sessionSpan, run
	}

	assertInherited := func(t *testing.T, observed []observedContext, sessionSpan trace.SpanContext, wantMarker string) {
		t.Helper()
		for _, got := range observed {
			assert.Equal(t, wantMarker, got.marker)
			assert.True(t, got.spanCtx.Equal(sessionSpan))
			assert.True(t, got.hasAttr)
			assert.Equal(t, "tenant-ctx", got.attrID)
			assert.Equal(t, tracing.AttributionSourceHeader, got.attrSource)
			assert.True(t, got.loggedReqID)
		}
	}

	t.Run("original_context", func(t *testing.T) {
		origCtx, _, sessionSpan, run := newCase(t)
		assertInherited(t, run(origCtx), sessionSpan, "")
	})

	t.Run("nil_context", func(t *testing.T) {
		_, _, sessionSpan, run := newCase(t)
		assertInherited(t, run(nil), sessionSpan, "")
	})

	t.Run("child_of_call_context", func(t *testing.T) {
		_, callCtx, sessionSpan, run := newCase(t)
		assertInherited(t, run(context.WithValue(callCtx, markerKey{}, "v")), sessionSpan, "v")
	})

	t.Run("child_of_original_context", func(t *testing.T) {
		origCtx, _, sessionSpan, run := newCase(t)
		for _, got := range run(context.WithValue(origCtx, markerKey{}, "v")) {
			assert.Equal(t, "v", got.marker)
			assert.False(t, got.spanCtx.Equal(sessionSpan))
			assert.False(t, got.hasAttr)
			assert.Empty(t, got.attrID)
			assert.Empty(t, got.attrSource)
			assert.False(t, got.loggedReqID)
		}
	})
}

// A Session is allocated for every request. Past 1,024 bytes the allocator
// rounds it up to the 1,152-byte size class.
func TestSessionSize(t *testing.T) {
	if got := unsafe.Sizeof(Session{}); got > 1024 {
		t.Errorf("Session is %d bytes, want at most 1024: a larger Session costs every request 128 more bytes. "+
			"Move rarely used fields behind a pointer, or raise this limit on purpose.", got)
	}
}

func TestModelHealthBusinessOutput(t *testing.T) {
	plugin, err := modelhealth.Factory(t.Name(), nil, fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry())))
	require.NoError(t, err)
	monitor := plugin.(*modelhealth.Monitor)
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: fwkdl.ID{Name: "worker"}, Address: "127.0.0.1", Port: "8000"}, nil)
	ep.GetAttributes().Put(attrmodels.ModelsAttributeKey, attrmodels.ModelDataCollection{{ID: "m"}})
	require.NoError(t, monitor.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	key := modelhealth.InferenceHealthDataKey.WithNonEmptyProducerName(t.Name())
	filter, err := endpointhealth.Factory("health-filter", nil, nil)
	require.NoError(t, err)
	director := requestcontrol.NewDirectorWithConfig(nil, nil, nil, nil, requestcontrol.NewConfig().WithResponseStreamingPlugins(filter.(*endpointhealth.EndpointHealthFilter), monitor), "")
	for _, tc := range []struct {
		body, served string
		status       int
		up           bool
	}{
		{`{}`, "127.0.0.1:8000", 200, false},
		{`{"usage":{"completion_tokens":1}}`, "127.0.0.2:8000", 200, false},
		{`{"usage":{"completion_tokens":1}}`, "127.0.0.1:8000", 500, false},
		{`{"usage":{"completion_tokens":1}}`, "", 200, true},
		{`{"usage":{"completion_tokens":1}}`, "127.0.0.1:8000", 200, true},
	} {
		req := NewSession(t.Context(), SessionDeps{Director: director})
		req.TargetPod, req.RequestReceivedTimestamp = ep.GetMetadata(), time.Now()
		req.SchedulingRequest = &fwksched.InferenceRequest{TargetModel: "m"}
		req.Parser = openai.NewOpenAIParser()
		req.OnResponseHeaders(t.Context(), ResponseHeadersInput{StatusCode: tc.status, ServedEndpoint: tc.served})
		req.OnResponseBodyChunk(t.Context(), []byte(tc.body), true)
		h, ok := fwkdl.ReadAttribute[*modelhealth.InferenceHealth](ep.GetAttributes(), key)
		require.True(t, ok)
		require.Equal(t, tc.up, h.Known)
		require.Equal(t, tc.up, h.Up)
		require.Equal(t, tc.up, !h.ObservedAt.Before(req.RequestReceivedTimestamp))
	}
}
