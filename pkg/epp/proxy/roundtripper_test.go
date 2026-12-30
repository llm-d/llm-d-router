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

package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/baggage"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/codes"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/headerprofile"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

const (
	chatPath   = "/v1/chat/completions"
	grpcPath   = "/test.Inference/Generate"
	opaquePath = "/opaque"
	wsPath     = "/ws"
	trustToken = "process-token"
)

var chatBody = []byte(`{"model":"client-model","messages":[{"role":"user","content":"hi"}]}`)

// director routes every call to pod and records what the session reports.
type director struct {
	pod           *fwkdl.EndpointMetadata
	answer        int
	answerHeaders map[string]string
	err           error
	incoming      string
	target        string
	set           map[string]string
	respSet       map[string]string
	drop          string
	waitQueue     bool
	evictions     *eviction.EvictionRegistry

	mu              sync.Mutex
	trusted         bool
	headers         map[string]string
	response        map[string]string
	rawBody         []byte
	onRequestHook   func()
	item            *fwkfc.EvictionItem
	queueDone       bool
	ends            int
	cause           fwkrh.TerminationCause
	respHeaders     map[string]string
	grpcStatus      string
	usage           fwkrequest.Usage
	streamedEvents  int
	streamErrStatus int
	responseSize    int
	firstTokenAt    time.Time
	completedAt     time.Time
	traceID         string
	baggage         string

	onResponseHeader func(context.Context, *requestcontrol.RequestContext)
}

func (d *director) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, _ *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.mu.Lock()
	d.trusted = reqCtx.TrustedCaller
	d.headers = maps.Clone(reqCtx.Request.Headers)
	d.rawBody = reqCtx.Request.RawBody
	hook := d.onRequestHook
	d.traceID = trace.SpanContextFromContext(ctx).TraceID().String()
	d.baggage = baggage.FromContext(ctx).Member("tenant").Value()
	d.mu.Unlock()
	if hook != nil {
		hook()
	}
	if d.waitQueue {
		<-ctx.Done()
		d.mu.Lock()
		d.queueDone = true
		d.mu.Unlock()
		return reqCtx, errcommon.Error{
			Code:    errcommon.ServiceUnavailable,
			Msg:     "queue wait cancelled",
			Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonContextCancelled)},
		}
	}
	if d.err != nil {
		return reqCtx, d.err
	}
	reqCtx.TargetPod = d.pod
	reqCtx.TargetEndpoint = net.JoinHostPort(d.pod.Address, d.pod.Port)
	reqCtx.AnswerStatus = d.answer
	reqCtx.AnswerHeaders = d.answerHeaders
	reqCtx.IncomingModelName = d.incoming
	reqCtx.TargetModelName = d.target
	reqCtx.FlowControlAdmitted = true
	reqCtx.FlowControlQueueDuration = 7 * time.Millisecond
	for k, v := range d.set {
		reqCtx.Request.Headers[k] = v
	}
	delete(reqCtx.Request.Headers, d.drop)
	if d.evictions != nil {
		ch := make(chan struct{})
		d.evictions.Register(reqCtx.Request.ID, ch)
		d.mu.Lock()
		d.item = &fwkfc.EvictionItem{RequestID: reqCtx.Request.ID, EvictCh: ch}
		d.mu.Unlock()
	}
	return reqCtx, nil
}

func (d *director) HandleResponseHeader(ctx context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.response = maps.Clone(reqCtx.Response.Headers)
	maps.Copy(reqCtx.Response.Headers, d.respSet)
	if d.onResponseHeader != nil {
		d.onResponseHeader(ctx, reqCtx)
	}
	return reqCtx
}

func (d *director) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	if endOfStream {
		d.mu.Lock()
		d.ends++
		d.cause = reqCtx.TerminationCause
		d.respHeaders = maps.Clone(reqCtx.Response.Headers)
		d.grpcStatus = reqCtx.ResponseGRPCStatus
		d.usage = reqCtx.Usage
		d.streamedEvents = reqCtx.StreamedEvents
		d.streamErrStatus = reqCtx.ResponseStreamErrorStatus
		d.responseSize = reqCtx.ResponseSize
		d.firstTokenAt = reqCtx.FirstTokenTimestamp
		d.completedAt = reqCtx.ResponseCompleteTimestamp
		d.mu.Unlock()
	}
	return reqCtx
}

func (d *director) GetRandomEndpoint() *fwkdl.EndpointMetadata {
	return d.pod
}

// ended returns the number of end-of-response calls and the last termination cause.
func (d *director) ended() (int, fwkrh.TerminationCause) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.ends, d.cause
}

func (d *director) evict(t *testing.T) {
	t.Helper()
	d.mu.Lock()
	item := d.item
	d.mu.Unlock()
	require.NotNil(t, item, "the request was not scheduled")
	evictor := eviction.NewImmediateResponseEvictor()
	evictor.SetRegistry(d.evictions)
	require.NoError(t, evictor.Evict(t.Context(), item))
}

type modelsResponder struct{}

func (modelsResponder) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "models", Name: "models"}
}

func (modelsResponder) Respond(_ context.Context, line *fwkrh.RequestLine, _ []fwkdl.Endpoint) (*fwkrh.LocalResponse, error) {
	if line.Path != "/v1/models" {
		return nil, nil //nolint:nilnil
	}
	return &fwkrh.LocalResponse{Headers: map[string]string{"content-type": "application/json"}, Body: []byte(`{"data":[]}`)}, nil
}

func newRegistry(t testing.TB) *parsing.ParserRegistry {
	t.Helper()
	r := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), passthrough.NewPassthroughParser()}, logr.Discard())
	methods, err := reqcommon.NewGRPCMethodAllowlist([]string{grpcPath})
	require.NoError(t, err)
	r.SetGRPCMethodAllowlist(methods)
	paths, err := reqcommon.NewHTTPPathAllowlist([]string{opaquePath, wsPath})
	require.NoError(t, err)
	r.SetHTTPPathAllowlist(paths)
	return r
}

func newEngine(t testing.TB, d *director, cfg engine.Config) *engine.Engine {
	t.Helper()
	deps := engine.Dependencies{
		Config:         cfg,
		Director:       d,
		ParserRegistry: newRegistry(t),
		Responders:     []fwkrh.Responder{modelsResponder{}},
	}
	if d.evictions != nil {
		deps.EvictionLookup = d.evictions
	}
	return engine.NewWithDependencies(deps)
}

func podEndpoint(t *testing.T, addr string) *fwkdl.EndpointMetadata {
	t.Helper()
	host, port, err := net.SplitHostPort(addr)
	require.NoError(t, err)
	return &fwkdl.EndpointMetadata{Address: host, Port: port}
}

func newH2CServer(t *testing.T, h http.Handler) *httptest.Server {
	t.Helper()
	srv := httptest.NewUnstartedServer(h)
	srv.Config.Protocols = new(http.Protocols)
	srv.Config.Protocols.SetHTTP1(true)
	srv.Config.Protocols.SetUnencryptedHTTP2(true)
	srv.Start()
	t.Cleanup(srv.Close)
	return srv
}

func h2cTransport(t *testing.T) *http.Transport {
	t.Helper()
	tr := &http.Transport{Protocols: new(http.Protocols)}
	tr.Protocols.SetUnencryptedHTTP2(true)
	t.Cleanup(tr.CloseIdleConnections)
	return tr
}

func newRequest(ctx context.Context, t *testing.T, method, path string, body []byte) *http.Request {
	t.Helper()
	var r io.Reader
	if body != nil {
		r = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, "http://epp.local"+path, r)
	require.NoError(t, err)
	req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	return req
}

func newGRPCRequest(ctx context.Context, t *testing.T) *http.Request {
	t.Helper()
	req := newRequest(ctx, t, http.MethodPost, grpcPath, []byte{0, 0, 0, 0, 1, 'x'})
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	req.Header.Set("TE", "trailers")
	return req
}

// countingTransport fails every call and counts them.
type countingTransport struct{ calls atomic.Int32 }

func (c *countingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	c.calls.Add(1)
	if req.Body != nil {
		_ = req.Body.Close()
	}
	return nil, errors.New("pod transport must not be called")
}

func TestRoundTrip_LocalReplies(t *testing.T) {
	t.Parallel()
	saturated := errcommon.Error{
		Code:    errcommon.ResourceExhausted,
		Msg:     "saturated",
		Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
	}
	noEndpoints := errcommon.Error{
		Code:    errcommon.ServiceUnavailable,
		Msg:     "no endpoints",
		Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
	}
	const revisionHeader = "x-llm-d-disagg-revision"
	condDecodeDeny := errcommon.Error{
		Code:    errcommon.PreconditionFailed,
		Msg:     "conditional-decode request received but no gate plugin is configured",
		Headers: map[string]string{revisionHeader: "rev-b"},
	}
	tests := []struct {
		name          string
		grpc          bool
		models        bool
		answer        int
		answerHeaders map[string]string
		err           error
		wantStatus    int
		wantGRPC      codes.Code
		wantDropped   errcommon.RequestDroppedReason
		wantRevision  string
		wantBody      string
	}{
		{name: "models_get_http", models: true, wantStatus: http.StatusOK, wantBody: `{"data":[]}`},
		{name: "gate_miss_http", answer: http.StatusNoContent, answerHeaders: map[string]string{revisionHeader: "rev-b"}, wantStatus: http.StatusNoContent, wantRevision: "rev-b"},
		{name: "unclaimed_http", answer: http.StatusPreconditionFailed, wantStatus: http.StatusPreconditionFailed},
		{name: "gate_miss_grpc", grpc: true, answer: http.StatusNoContent, answerHeaders: map[string]string{revisionHeader: "rev-b"}, wantStatus: http.StatusOK, wantGRPC: codes.FailedPrecondition, wantRevision: "rev-b"},
		{name: "unclaimed_grpc", grpc: true, answer: http.StatusPreconditionFailed, wantStatus: http.StatusOK, wantGRPC: codes.FailedPrecondition},
		{name: "cond_decode_deny_http", err: condDecodeDeny, wantStatus: http.StatusPreconditionFailed, wantRevision: "rev-b"},
		{name: "cond_decode_deny_grpc", grpc: true, err: condDecodeDeny, wantStatus: http.StatusOK, wantGRPC: codes.FailedPrecondition, wantRevision: "rev-b"},
		{name: "saturated_http", err: saturated, wantStatus: http.StatusTooManyRequests, wantDropped: errcommon.RequestDroppedReasonSaturated},
		{name: "saturated_grpc", grpc: true, err: saturated, wantStatus: http.StatusOK, wantGRPC: codes.ResourceExhausted, wantDropped: errcommon.RequestDroppedReasonSaturated},
		{name: "no_endpoints_http", err: noEndpoints, wantStatus: http.StatusServiceUnavailable, wantDropped: errcommon.RequestDroppedReasonNoEndpoints},
		{name: "no_endpoints_grpc", grpc: true, err: noEndpoints, wantStatus: http.StatusOK, wantGRPC: codes.Unavailable, wantDropped: errcommon.RequestDroppedReasonNoEndpoints},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, answer: tc.answer, answerHeaders: tc.answerHeaders, err: tc.err}
			pods := &countingTransport{}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: pods})

			var req *http.Request
			switch {
			case tc.grpc:
				req = newGRPCRequest(t.Context(), t)
			case tc.models:
				req = newRequest(t.Context(), t, http.MethodGet, "/v1/models", nil)
			default:
				req = newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			}
			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())

			assert.Equal(t, tc.wantStatus, resp.StatusCode)
			assert.Same(t, req, resp.Request)
			assert.Zero(t, pods.calls.Load())
			assert.Equal(t, string(tc.wantDropped), resp.Header.Get(errcommon.RequestDroppedReasonHeaderKey))
			assert.Equal(t, tc.wantRevision, resp.Header.Get(revisionHeader))
			if tc.grpc {
				assert.Equal(t, grpcframe.MediaType, resp.Header.Get(reqcommon.HeaderContentType))
				assert.Equal(t, strconv.Itoa(int(tc.wantGRPC)), resp.Header.Get(grpcframe.HeaderStatus))
				assert.Empty(t, body)
				return
			}
			assert.Empty(t, resp.Header.Get(grpcframe.HeaderStatus))
			if tc.wantBody != "" {
				assert.Equal(t, tc.wantBody, string(body))
			}
		})
	}
}

func TestRoundTrip_DialError(t *testing.T) {
	t.Parallel()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := ln.Addr().String()
	require.NoError(t, ln.Close())

	tests := []struct {
		name      string
		grpc      bool
		websocket bool
		// wantHeaders are the response headers the plugins see at end of stream.
		wantHeaders map[string]string
		wantCause   fwkrh.TerminationCause
	}{
		{name: "http_returns_error", wantHeaders: map[string]string{reqcommon.PseudoHeaderStatus: "503"}, wantCause: fwkrh.TerminationCauseError},
		{name: "grpc_returns_unavailable", grpc: true, wantHeaders: map[string]string{reqcommon.PseudoHeaderStatus: "503"}, wantCause: fwkrh.TerminationCauseError},
		{name: "skipped_response_stays_unobserved", websocket: true, wantCause: fwkrh.TerminationCauseNotObserved},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := &director{pod: podEndpoint(t, addr)}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})
			req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			switch {
			case tc.grpc:
				req = newGRPCRequest(t.Context(), t)
			case tc.websocket:
				req = newRequest(t.Context(), t, http.MethodGet, wsPath+"?model=m", nil)
				req.Header.Set("Upgrade", "websocket")
				req.Header.Set("Connection", "Upgrade")
			}
			resp, err := rt.RoundTrip(req)
			if resp != nil {
				require.NoError(t, resp.Body.Close())
			}

			ends, cause := d.ended()
			assert.Equal(t, 1, ends)
			assert.Equal(t, tc.wantCause, cause)
			assert.Equal(t, tc.wantHeaders, d.respHeaders)
			if !tc.grpc {
				var opErr *net.OpError
				require.ErrorAs(t, err, &opErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, http.StatusOK, resp.StatusCode)
			assert.Equal(t, strconv.Itoa(int(codes.Unavailable)), resp.Header.Get(grpcframe.HeaderStatus))
			assert.Same(t, req, resp.Request)
		})
	}
}

func TestRoundTrip_HeaderConversionAndMutations(t *testing.T) {
	t.Parallel()
	var got http.Header
	var gotHost string
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Clone()
		gotHost = r.Host
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(routing.FailedStageHeader, "prefill")
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		_, _ = io.WriteString(w, `{"model":"m","choices":[]}`)
	}))
	t.Cleanup(pod.Close)

	d := &director{
		pod:  podEndpoint(t, pod.Listener.Addr().String()),
		set:  map[string]string{"x-added": "by-plugin"},
		drop: "x-drop",
	}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
	req := newRequest(t.Context(), t, http.MethodPost, chatPath+"?api-version=1", chatBody)
	req.Header.Add("X-Repeated", "first")
	req.Header.Add("X-Repeated", "last")
	req.Header.Set("X-Drop", "client")
	req.Header.Set("X-Keep", "client")

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	_, err = io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	d.mu.Lock()
	seen, seenResponse := d.headers, d.response
	d.mu.Unlock()
	assert.Equal(t, "last", seen["x-repeated"])
	assert.Equal(t, strconv.Itoa(len(chatBody)), seen["content-length"])
	assert.Equal(t, http.MethodPost, seen[":method"])
	assert.Equal(t, chatPath+"?api-version=1", seen[":path"])
	assert.NotContains(t, seen, "X-Keep")

	assert.Equal(t, "by-plugin", got.Get("X-Added"))
	assert.Empty(t, got.Values("X-Drop"))
	assert.Equal(t, []string{"client"}, got.Values("X-Keep"))
	assert.Empty(t, got.Get(metadata.DestinationEndpointKey))
	assert.Equal(t, pod.Listener.Addr().String(), gotHost)

	assert.Empty(t, resp.Header.Get(routing.FailedStageHeader))
	assert.NotEmpty(t, seenResponse[reqcommon.HeaderEnvoyUpstreamServiceTime])
	assert.Empty(t, resp.Header.Get(reqcommon.HeaderEnvoyUpstreamServiceTime))
	assert.Equal(t, "7", resp.Header.Get(metadata.FlowQueueDurationHeaderKey))
	assert.Same(t, req, resp.Request)
}

func TestRoundTrip_CallerTrust(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name        string
		header      string
		token       string
		wantTrusted bool
	}{
		{name: "signed", header: trustToken, token: trustToken, wantTrusted: true},
		{name: "unsigned", token: trustToken},
		{name: "wrong_token", header: "forged", token: trustToken},
		{name: "no_token_configured", header: trustToken},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var forwarded []string
			pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				forwarded = r.Header.Values(reqcommon.TrustedCallerAuthHeaderKey)
				_, _ = io.WriteString(w, `{}`)
			}))
			t.Cleanup(pod.Close)
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{TrustToken: tc.token})
			req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			if tc.header != "" {
				req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, tc.header)
			}

			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			_, _ = io.ReadAll(resp.Body)
			require.NoError(t, resp.Body.Close())

			d.mu.Lock()
			assert.Equal(t, tc.wantTrusted, d.trusted)
			d.mu.Unlock()
			assert.Empty(t, forwarded)
		})
	}
}

func TestRoundTrip_HeaderTimeoutCoversQueueWait(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, waitQueue: true}
		pods := &countingTransport{}
		const timeout = 30 * time.Second
		rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: pods, HeaderTimeout: timeout})

		start := time.Now()
		resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)) //nolint:bodyclose // a timeout returns no response

		require.ErrorIs(t, err, ErrResponseHeaderTimeout)
		assert.Nil(t, resp)
		assert.Equal(t, timeout, time.Since(start))
		assert.Zero(t, pods.calls.Load())
		d.mu.Lock()
		assert.True(t, d.queueDone)
		d.mu.Unlock()
	})
}

func TestRoundTrip_HeaderTimeoutCoversStalledUpload(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
		pods := &countingTransport{}
		const timeout = 30 * time.Second
		eng := newEngine(t, d, engine.Config{RequestBodyMemoryLimit: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pods, HeaderTimeout: timeout})
		pr, pw := io.Pipe()
		req := newRequest(t.Context(), t, http.MethodPost, chatPath, nil)
		req.Body, req.ContentLength = pr, -1
		go func() { _, _ = pw.Write(chatBody[:10]) }()

		start := time.Now()
		resp, err := rt.RoundTrip(req) //nolint:bodyclose // a timeout returns no response

		require.ErrorIs(t, err, ErrResponseHeaderTimeout)
		assert.Nil(t, resp)
		assert.Equal(t, timeout, time.Since(start))
		assert.Zero(t, pods.calls.Load())
		synctest.Wait()
		assert.Zero(t, eng.RequestBodyBudget().UsedBytes(), "the stalled read releases its reservation")
		_, err = pw.Write([]byte("x"))
		require.ErrorIs(t, err, io.ErrClosedPipe, "the request body is closed")
		assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
	})
}

// blockingTransport holds every call until its context ends.
type blockingTransport struct{}

func (blockingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	<-req.Context().Done()
	return nil, req.Context().Err()
}

func TestRoundTrip_HeaderTimeoutWaitingOnPod(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
		const timeout = 30 * time.Second
		rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: blockingTransport{}, HeaderTimeout: timeout})

		start := time.Now()
		resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)) //nolint:bodyclose // a timeout returns no response

		require.ErrorIs(t, err, ErrResponseHeaderTimeout)
		var timeoutErr interface{ Timeout() bool }
		require.ErrorAs(t, err, &timeoutErr)
		assert.True(t, timeoutErr.Timeout(), "a caller recognizes the timeout as it does the one of net/http")
		assert.Nil(t, resp)
		assert.Equal(t, timeout, time.Since(start))
		ends, cause := d.ended()
		assert.Equal(t, 1, ends)
		assert.Equal(t, fwkrh.TerminationCauseError, cause, "a hung pod is not a client disconnect")
		assert.Empty(t, d.respHeaders, "the timeout also covers the queue wait, so it is not the pod's 503")
	})
}

func TestRoundTrip_CallerCancelWaitingOnPod(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
		rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: blockingTransport{}})
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		defer cancel()

		resp, err := rt.RoundTrip(newRequest(ctx, t, http.MethodPost, chatPath, chatBody)) //nolint:bodyclose // a cancelled call returns no response

		require.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Nil(t, resp)
		ends, cause := d.ended()
		assert.Equal(t, 1, ends)
		assert.Equal(t, fwkrh.TerminationCauseClientDisconnect, cause)
		assert.Empty(t, d.respHeaders, "a caller that left does not count against the pod")
	})
}

// TestRoundTrip_TraceHeaders sets the global propagator, so it does not run in parallel.
func TestRoundTrip_TraceHeaders(t *testing.T) {
	prev := otel.GetTextMapPropagator()
	otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(propagation.TraceContext{}, propagation.Baggage{}))
	t.Cleanup(func() { otel.SetTextMapPropagator(prev) })

	const wireTraceID, stepTraceID = "4bf92f3577b34da6a3ce929d0e0e4736", "0af7651916cd43dd8448eb211c80319c"
	stepSpan := trace.NewSpanContext(trace.SpanContextConfig{
		TraceID:    trace.TraceID{0x0a, 0xf7, 0x65, 0x19, 0x16, 0xcd, 0x43, 0xdd, 0x84, 0x48, 0xeb, 0x21, 0x1c, 0x80, 0x31, 0x9c},
		SpanID:     trace.SpanID{1},
		TraceFlags: trace.FlagsSampled,
	})
	tests := []struct {
		name        string
		ctxSpan     bool
		wantTraceID string
	}{
		{name: "wire_headers", wantTraceID: wireTraceID},
		{name: "context_span_wins", ctxSpan: true, wantTraceID: stepTraceID},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				_, _ = io.WriteString(w, `{}`)
			}))
			t.Cleanup(pod.Close)
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
			ctx := t.Context()
			if tc.ctxSpan {
				ctx = trace.ContextWithSpanContext(ctx, stepSpan)
			}
			req := newRequest(ctx, t, http.MethodPost, chatPath, chatBody)
			req.Header.Set("Traceparent", "00-"+wireTraceID+"-00f067aa0cc902b7-01")
			req.Header.Set("Baggage", "tenant=acme")

			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			_, _ = io.ReadAll(resp.Body)
			require.NoError(t, resp.Body.Close())

			d.mu.Lock()
			defer d.mu.Unlock()
			assert.Equal(t, tc.wantTraceID, d.traceID)
			assert.Equal(t, "acme", d.baggage)
		})
	}
}

func TestRoundTrip_RequestBodyLimits(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name          string
		cfg           engine.Config
		unknownLength bool
		segments      [][]byte
		wantStatus    int
	}{
		{name: "declared_length_over_size_limit", cfg: engine.Config{MaxRequestBodySize: 16}, wantStatus: http.StatusRequestEntityTooLarge},
		{name: "unknown_length_over_size_limit", cfg: engine.Config{MaxRequestBodySize: 16}, unknownLength: true, wantStatus: http.StatusRequestEntityTooLarge},
		{name: "declared_length_over_budget", cfg: engine.Config{MaxRequestBodySize: 1 << 10, RequestBodyMemoryLimit: 16}, wantStatus: http.StatusTooManyRequests},
		{name: "unknown_length_over_budget", cfg: engine.Config{MaxRequestBodySize: 1 << 10, RequestBodyMemoryLimit: 16}, unknownLength: true, wantStatus: http.StatusTooManyRequests},
		{name: "single_segment_over_size_limit", cfg: engine.Config{MaxRequestBodySize: 16}, segments: [][]byte{chatBody}, wantStatus: http.StatusRequestEntityTooLarge},
		{name: "multi_segment_over_size_limit", cfg: engine.Config{MaxRequestBodySize: 16}, segments: [][]byte{chatBody[:16], chatBody[16:]}, wantStatus: http.StatusRequestEntityTooLarge},
		{name: "single_segment_over_budget", cfg: engine.Config{MaxRequestBodySize: 1 << 10, RequestBodyMemoryLimit: 16}, segments: [][]byte{chatBody}, wantStatus: http.StatusTooManyRequests},
		{name: "multi_segment_over_budget", cfg: engine.Config{MaxRequestBodySize: 1 << 10, RequestBodyMemoryLimit: 16}, segments: [][]byte{chatBody[:16], chatBody[16:]}, wantStatus: http.StatusTooManyRequests},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
			pods := &countingTransport{}
			eng := newEngine(t, d, tc.cfg)
			rt := NewRoundTripper(eng, Config{PodTransport: pods})
			req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			if tc.unknownLength {
				// One byte per read, so the budget holds a partial reservation at the rejection.
				req.Body = io.NopCloser(iotest.OneByteReader(bytes.NewReader(chatBody)))
				req.ContentLength, req.GetBody = -1, nil
			}
			if tc.segments != nil {
				reqcommon.SetInProcessSegmentedBody(req, tc.segments)
			}

			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())

			assert.Equal(t, tc.wantStatus, resp.StatusCode)
			assert.Zero(t, pods.calls.Load())
			if budget := eng.RequestBodyBudget(); budget != nil {
				assert.Zero(t, budget.UsedBytes())
			}
		})
	}
}

func TestRoundTrip_EvictionBeforeResponseHeaders(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		grpc bool
	}{
		{name: "http_429"},
		{name: "grpc_resource_exhausted", grpc: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			arrived := make(chan struct{})
			podCancelled := make(chan struct{})
			pod := newH2CServer(t, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				close(arrived)
				<-r.Context().Done()
				close(podCancelled)
			}))
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String()), evictions: eviction.NewEvictionRegistry()}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})
			req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			if tc.grpc {
				req = newGRPCRequest(t.Context(), t)
			}

			type result struct {
				resp *http.Response
				err  error
			}
			done := make(chan result, 1)
			go func() {
				resp, err := rt.RoundTrip(req) //nolint:bodyclose // closed after the result is received
				done <- result{resp, err}
			}()
			<-arrived
			d.evict(t)
			res := <-done
			<-podCancelled

			require.NoError(t, res.err)
			require.NoError(t, res.resp.Body.Close())
			assert.Equal(t, string(errcommon.RequestDroppedReasonEvicted), res.resp.Header.Get(errcommon.RequestDroppedReasonHeaderKey))
			if tc.grpc {
				assert.Equal(t, http.StatusOK, res.resp.StatusCode)
				assert.Equal(t, strconv.Itoa(int(codes.ResourceExhausted)), res.resp.Header.Get(grpcframe.HeaderStatus))
			} else {
				assert.Equal(t, http.StatusTooManyRequests, res.resp.StatusCode)
			}
			_, cause := d.ended()
			assert.Equal(t, fwkrh.TerminationCauseEvicted, cause)
			assert.Empty(t, d.respHeaders, "an evicted request does not count against the pod")
		})
	}
}

func TestReadBody_BufferCapacity(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name          string
		size          int
		maxBodySize   int
		contentLength int64
		wantCap       int
	}{
		{name: "declared_length", size: 3 << 20, contentLength: 3 << 20, wantCap: 3 << 20},
		{name: "unknown_length_fills_buffer", size: 2 << 20, contentLength: -1, wantCap: 2 << 20},
		{name: "unknown_length_at_size_limit", size: 3 << 20, maxBodySize: 3 << 20, contentLength: -1, wantCap: 3<<20 + 1},
		{name: "zero_length_fills_buffer", size: 2 << 20, contentLength: 0, wantCap: 2 << 20},
		{name: "zero_length_at_size_limit", size: 3 << 20, maxBodySize: 3 << 20, contentLength: 0, wantCap: 3<<20 + 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			eng := engine.NewWithDependencies(engine.Dependencies{Config: engine.Config{MaxRequestBodySize: tc.maxBodySize}})
			data := make([]byte, tc.size)
			for i := range data {
				data[i] = byte(i % 251)
			}
			req := &http.Request{Body: io.NopCloser(bytes.NewReader(data)), ContentLength: tc.contentLength}

			r := readBody(t.Context(), eng, req)
			require.NoError(t, r.engineErr)
			require.NoError(t, r.readErr)

			assert.Len(t, r.body, tc.size)
			assert.True(t, bytes.Equal(data, r.body), "body contents differ")
			assert.Equal(t, tc.wantCap, cap(r.body))
		})
	}
}

type singleReadEOFBody struct {
	data []byte
	done bool
}

func (b *singleReadEOFBody) Read(p []byte) (int, error) {
	if b.done {
		return 0, io.EOF
	}
	b.done = true
	return copy(p, b.data), io.EOF
}

func (*singleReadEOFBody) Close() error { return nil }

func TestReadBody_LazyProbeAllocation(t *testing.T) {
	eng := engine.NewWithDependencies(engine.Dependencies{})
	data := bytes.Repeat([]byte("x"), 4<<10)
	body := &singleReadEOFBody{data: data}
	req := http.Request{Body: body, ContentLength: int64(len(data))}
	ctx := t.Context()

	var got bodyRead
	allocs := testing.AllocsPerRun(100, func() {
		body.done = false
		got = readBody(ctx, eng, &req)
	})
	require.NoError(t, got.engineErr)
	require.NoError(t, got.readErr)
	require.Len(t, got.body, len(data))
	assert.Equal(t, 1.0, allocs)

	// Three probe reads (at 0, readChunk, and 2*readChunk) share one 1-byte
	// slice alongside the readChunk and 2*readChunk buffer allocations.
	chunked := bytes.Repeat([]byte("x"), 2*readChunk)
	br := bytes.NewReader(chunked)
	chunkReq := http.Request{Body: io.NopCloser(br), ContentLength: -1}
	reuseAllocs := testing.AllocsPerRun(100, func() {
		br.Reset(chunked)
		got = readBody(ctx, eng, &chunkReq)
	})
	require.NoError(t, got.engineErr)
	require.NoError(t, got.readErr)
	require.Len(t, got.body, len(chunked))
	assert.Equal(t, 3.0, reuseAllocs)
}

func TestReadBody_DeclaredLengthOverSizeLimit(t *testing.T) {
	t.Parallel()
	const limit = 2 << 20
	eng := engine.NewWithDependencies(engine.Dependencies{Config: engine.Config{MaxRequestBodySize: limit}})
	req := &http.Request{Body: io.NopCloser(bytes.NewReader(bytes.Repeat([]byte("x"), 3<<20))), ContentLength: 3 << 20}

	r := readBody(t.Context(), eng, req)
	var engineErr errcommon.Error
	require.ErrorAs(t, r.engineErr, &engineErr)
	assert.Equal(t, errcommon.PayloadTooLarge, engineErr.Code)
	assert.Equal(t, limit+1, cap(r.body))
}

func BenchmarkReadBody(b *testing.B) {
	for _, tc := range []struct {
		name          string
		size          int
		unknownLength bool
	}{
		{name: "declared_16mib", size: 16 << 20},
		{name: "declared_64mib", size: 64 << 20},
		{name: "unknown_64mib", size: 64 << 20, unknownLength: true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			eng := engine.NewWithDependencies(engine.Dependencies{Config: engine.Config{MaxRequestBodySize: 128 << 20, RequestBodyMemoryLimit: 256 << 20}})
			data := bytes.Repeat([]byte("x"), tc.size)
			b.ReportAllocs()
			for b.Loop() {
				req := &http.Request{Body: io.NopCloser(bytes.NewReader(data)), ContentLength: int64(tc.size)}
				if tc.unknownLength {
					req.ContentLength = -1
				}
				r := readBody(b.Context(), eng, req)
				if r.engineErr != nil || r.readErr != nil || len(r.body) != tc.size {
					b.Fatalf("readBody: %v %v %d", r.engineErr, r.readErr, len(r.body))
				}
				eng.RequestBodyBudget().Release(r.reserved)
			}
		})
	}
}

type podFunc func(*http.Request) (*http.Response, error)

func (f podFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestRoundTrip_SingleSegmentZeroCopyUnderBudget(t *testing.T) {
	t.Parallel()
	payload := append(append([]byte(`{"model":"m","messages":[{"role":"user","content":"`), bytes.Repeat([]byte("a"), 8192)...), []byte(`"}]}`)...)
	var gotBody []byte
	var gotCL int64
	budgetAtUpstream := int64(-1)
	var eng *engine.Engine
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		budgetAtUpstream = eng.RequestBodyBudget().UsedBytes()
		gotCL = r.ContentLength
		gotBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[]}`))
	}))
	defer pod.Close()

	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	eng = newEngine(t, d, engine.Config{
		MaxRequestBodySize:     len(payload),
		RequestBodyMemoryLimit: int64(len(payload)),
	})
	budgetDuringHandle := int64(-1)
	d.onRequestHook = func() {
		budgetDuringHandle = eng.RequestBodyBudget().UsedBytes()
	}

	rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport})
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://gateway"+chatPath, nil)
	require.NoError(t, err)
	reqcommon.SetInProcessSegmentedBody(req, [][]byte{payload})

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	_, err = io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, int64(len(payload)), gotCL)
	require.Equal(t, payload, gotBody)
	require.Equal(t, int64(len(payload)), budgetDuringHandle, "single-segment body must reserve its length during parse")
	require.Zero(t, budgetAtUpstream, "reservation must be released before the upstream send")
	require.Zero(t, eng.RequestBodyBudget().UsedBytes())
	d.mu.Lock()
	raw := d.rawBody
	d.mu.Unlock()
	require.Len(t, raw, len(payload))
	require.Same(t, &payload[0], &raw[0], "single-segment body must reach the director without a copy")
	_, unread := reqcommon.SegmentedBody(req)
	require.True(t, unread, "the proxy must not read the original body")
}

func TestRoundTrip_MultiSegmentJoinsUnderBudgetAndReplaysSegments(t *testing.T) {
	t.Parallel()
	var gotBody []byte
	var gotCL int64
	budgetAtUpstream := int64(-1)
	var eng *engine.Engine
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		budgetAtUpstream = eng.RequestBodyBudget().UsedBytes()
		gotCL = r.ContentLength
		gotBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[]}`))
	}))
	defer pod.Close()

	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	eng = newEngine(t, d, engine.Config{
		MaxRequestBodySize:     1 << 20,
		RequestBodyMemoryLimit: 1 << 20,
	})
	budgetDuringHandle := int64(-1)
	d.onRequestHook = func() {
		budgetDuringHandle = eng.RequestBodyBudget().UsedBytes()
	}

	rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport})
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://gateway"+chatPath, nil)
	require.NoError(t, err)
	total := reqcommon.SetInProcessSegmentedBody(req, [][]byte{chatBody[:24], chatBody[24:]})

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	_, err = io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, total, gotCL)
	require.Equal(t, chatBody, gotBody)
	require.Equal(t, total, budgetDuringHandle, "joined multi-segment body must reserve its length during parse")
	require.Zero(t, budgetAtUpstream, "reservation must be released before the upstream send")
	require.Zero(t, eng.RequestBodyBudget().UsedBytes())
	_, unread := reqcommon.SegmentedBody(req)
	require.True(t, unread, "the proxy must not re-read the original segments")
}

func TestRoundTrip_SegmentedBodyCanceledCaller(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		segs [][]byte
	}{
		{name: "single_segment", segs: [][]byte{chatBody}},
		{name: "multi_segment", segs: [][]byte{chatBody[:24], chatBody[24:]}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
			pods := &countingTransport{}
			eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 10, RequestBodyMemoryLimit: int64(len(chatBody))})
			rt := NewRoundTripper(eng, Config{PodTransport: pods})
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, nil)
			require.NoError(t, err)
			reqcommon.SetInProcessSegmentedBody(req, tc.segs)

			resp, err := rt.RoundTrip(req)
			if resp != nil {
				_ = resp.Body.Close()
			}
			require.ErrorIs(t, err, context.Canceled)
			d.mu.Lock()
			raw := d.rawBody
			d.mu.Unlock()
			require.Nil(t, raw, "a canceled call must not reach the director")
			require.Zero(t, pods.calls.Load())
			require.Zero(t, eng.RequestBodyBudget().UsedBytes())
		})
	}
}

func TestLoadSegmentedBody_SingleNonEmptySegmentInPlace(t *testing.T) {
	t.Parallel()
	eng := engine.NewWithDependencies(engine.Dependencies{Config: engine.Config{MaxRequestBodySize: 1 << 10}})
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://gateway"+chatPath, reqcommon.NewSegmentsReader([][]byte{nil, chatBody}))
	require.NoError(t, err)
	req.ContentLength = int64(len(chatBody))
	segs, ok := reqcommon.SegmentedBody(req)
	require.True(t, ok)

	c := &call{rt: NewRoundTripper(eng, Config{}), req: req}
	require.NoError(t, c.loadSegmentedBody(segs))
	require.Len(t, c.body, len(chatBody))
	require.Same(t, &chatBody[0], &c.body[0], "the only non-empty segment must be used without a copy")
}

func TestLoadSegmentedBody_BudgetExhaustedAfterHeaderCheck(t *testing.T) {
	t.Parallel()
	eng := engine.NewWithDependencies(engine.Dependencies{Config: engine.Config{
		MaxRequestBodySize:     1 << 10,
		RequestBodyMemoryLimit: int64(len(chatBody)),
	}})
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://gateway"+chatPath, nil)
	require.NoError(t, err)
	reqcommon.SetInProcessSegmentedBody(req, [][]byte{chatBody})
	require.NoError(t, eng.CheckRequestBodyHeaderLimits(map[string]string{"content-length": strconv.Itoa(len(chatBody))}))
	budget := eng.RequestBodyBudget()
	require.True(t, budget.TryReserve(1), "another call reserves one byte after the header check")
	defer budget.Release(1)
	segs, ok := reqcommon.SegmentedBody(req)
	require.True(t, ok)

	c := &call{rt: NewRoundTripper(eng, Config{}), req: req}
	err = c.loadSegmentedBody(segs)

	var got errcommon.Error
	require.ErrorAs(t, err, &got)
	require.Equal(t, errcommon.ResourceExhausted, got.Code)
	require.Zero(t, c.reserved)
	require.Nil(t, c.body)
	require.Equal(t, int64(1), budget.UsedBytes(), "the other call's reservation must remain")
}

func BenchmarkRoundTrip_SegmentedBody(b *testing.B) {
	for _, tc := range []struct {
		name  string
		size  int
		split bool
	}{
		{name: "single_64kib", size: 64 << 10},
		{name: "single_16mib", size: 16 << 20},
		{name: "multi_64kib", size: 64 << 10, split: true},
		{name: "multi_16mib", size: 16 << 20, split: true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			payload := append(append([]byte(`{"model":"m","messages":[{"role":"user","content":"`), bytes.Repeat([]byte("a"), tc.size)...), []byte(`"}]}`)...)
			segs := [][]byte{payload}
			if tc.split {
				segs = [][]byte{payload[:len(payload)/2], payload[len(payload)/2:]}
			}
			pod := podFunc(func(r *http.Request) (*http.Response, error) {
				_, _ = io.Copy(io.Discard, r.Body)
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"application/json"}},
					Body:       io.NopCloser(bytes.NewReader([]byte(`{"choices":[]}`))),
				}, nil
			})
			d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
			eng := newEngine(b, d, engine.Config{MaxRequestBodySize: 64 << 20, RequestBodyMemoryLimit: 256 << 20})
			rt := NewRoundTripper(eng, Config{PodTransport: pod})
			b.SetBytes(int64(len(payload)))
			b.ReportAllocs()
			for b.Loop() {
				req, err := http.NewRequestWithContext(b.Context(), http.MethodPost, "http://gateway"+chatPath, nil)
				if err != nil {
					b.Fatal(err)
				}
				reqcommon.SetInProcessSegmentedBody(req, segs)
				resp, err := rt.RoundTrip(req)
				if err != nil {
					b.Fatal(err)
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				_ = resp.Body.Close()
				if resp.StatusCode != http.StatusOK {
					b.Fatalf("status = %d", resp.StatusCode)
				}
			}
		})
	}
}

// Response metadata may repeat a name. Every value reaches the client unless a
// plugin replaced the header.
func TestRoundTrip_RepeatedResponseHeaders(t *testing.T) {
	t.Parallel()
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header()["X-Repeated"] = []string{"first", "last"}
		w.Header()["Set-Cookie"] = []string{"a=1", "b=2"}
		w.Header()["X-Added"] = []string{"first", "last"}
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.Header().Set("Grpc-Status", "14")
	}))
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String()), respSet: map[string]string{"x-added": "by-plugin"}}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})

	resp, err := rt.RoundTrip(newGRPCRequest(t.Context(), t))
	require.NoError(t, err)
	_, _ = io.Copy(io.Discard, resp.Body)
	require.NoError(t, resp.Body.Close())

	assert.Equal(t, []string{"first", "last"}, resp.Header.Values("X-Repeated"))
	assert.Equal(t, []string{"a=1", "b=2"}, resp.Header.Values("Set-Cookie"))
	assert.Equal(t, []string{"by-plugin"}, resp.Header.Values("X-Added"))
}

func TestRoundTrip_PrefillDataParallelRankSpaceResponse(t *testing.T) {
	t.Parallel()
	key := routing.PrefillDataParallelRankSpaceHeader
	mixed := map[string]string{http.CanonicalHeaderKey(key): "local", strings.ToUpper(key): "global"}
	handler := headerprofile.NewHeaderProfileHandler("", "default").WithReportPrefillEndpoint(true)
	localFirst, globalFirst := []string{"local", "global"}, []string{"global", "local"}
	for _, tc := range []struct {
		name, primary string
		space         routing.DataParallelRankSpace
		upstream      []string
		earlier       map[string]string
		want          []string
	}{
		{"global_upstream_local_then_global", "prefill", routing.DataParallelRankSpaceGlobal, localFirst, nil, []string{"global"}},
		{"global_upstream_global_then_local", "prefill", routing.DataParallelRankSpaceGlobal, globalFirst, nil, []string{"global"}},
		{"empty_upstream_local", "prefill", "", []string{"local"}, nil, nil},
		{"empty_earlier_writer_mixed_case", "prefill", "", nil, mixed, nil},
		{"global_earlier_writer_mixed_case", "prefill", routing.DataParallelRankSpaceGlobal, nil, mixed, []string{"global"}},
		{"decode_profile_repeated_local_then_global", "decode", routing.DataParallelRankSpaceGlobal, localFirst, nil, localFirst},
		{"decode_profile_repeated_global_then_local", "decode", routing.DataParallelRankSpaceGlobal, globalFirst, nil, globalFirst},
		{"no_plugin_repeated_local_then_global", "", routing.DataParallelRankSpaceGlobal, localFirst, nil, localFirst},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header()["Set-Cookie"] = []string{"a=1", "b=2"}
				w.Header()[http.CanonicalHeaderKey(key)] = tc.upstream
				w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				w.Header().Set("Grpc-Status", "0")
			}))
			addr := pod.Listener.Addr().String()
			ep := podEndpoint(t, addr)
			ep.RankIndex, ep.RankByHeader, ep.RankSpace = 3, true, tc.space
			d := &director{pod: ep, respSet: tc.earlier}
			if tc.primary != "" {
				d.onResponseHeader = func(ctx context.Context, rc *requestcontrol.RequestContext) {
					result := &fwksched.SchedulingResult{PrimaryProfileName: tc.primary, PrefillProfileName: "prefill"}
					resp := &fwkrh.Response{Headers: rc.Response.Headers, ReqMetadata: rc.Request.Metadata}
					handler.ResponseHeader(ctx, &fwksched.InferenceRequest{SchedulingResult: result}, resp, rc.TargetPod)
				}
			}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})
			resp, err := rt.RoundTrip(newGRPCRequest(t.Context(), t))
			require.NoError(t, err)
			_, _ = io.Copy(io.Discard, resp.Body)
			require.NoError(t, resp.Body.Close())
			var endpoint, rank []string
			if tc.primary == "prefill" {
				endpoint, rank = []string{addr}, []string{"3"}
			}
			assert.Equal(t, []string{"a=1", "b=2"}, resp.Header.Values("Set-Cookie"))
			assert.Equal(t, endpoint, resp.Header.Values(routing.PrefillEndpointHeader))
			assert.Equal(t, rank, resp.Header.Values(routing.PrefillDataParallelRankHeader))
			assert.Equal(t, tc.want, resp.Header.Values(key))
		})
	}
}

// oneReadBody returns all of data and io.EOF from its first Read.
type oneReadBody struct {
	data []byte
	read bool
}

func (b *oneReadBody) Read(p []byte) (int, error) {
	if b.read {
		return 0, io.EOF
	}
	b.read = true
	return copy(p, b.data), io.EOF
}

func (b *oneReadBody) Close() error { return nil }

// pausedBody returns first from its first Read; a later Read blocks for pause
// and then reports io.EOF.
type pausedBody struct {
	first []byte
	pause time.Duration
	reads int
}

func (b *pausedBody) Read(p []byte) (int, error) {
	b.reads++
	if b.reads == 1 {
		return copy(p, b.first), nil
	}
	time.Sleep(b.pause)
	return 0, io.EOF
}

func (b *pausedBody) Close() error { return nil }

func TestRoundTripper_SSEResponseObserver(t *testing.T) {
	t.Run("prompt_token_parity_reverse_proxy_with_unterminated_tail", func(t *testing.T) {
		// Final usage line has no trailing newline so usage.NewResponseWriter buffers
		// it until Close() triggers obs.Flush(), then finalize() flushes to client.
		stream := "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
			`data: {"id":"1","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":35}}}`

		pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, stream)
		}))
		defer pod.Close()

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport, TrustToken: trustToken})

		obs := usage.NewSSEResponseObserver()
		ctx := usage.WithSSEResponseObserver(t.Context(), obs)
		targetURL, err := url.Parse("http://gateway")
		require.NoError(t, err)
		rp := &httputil.ReverseProxy{
			Rewrite: func(pr *httputil.ProxyRequest) {
				pr.SetURL(targetURL)
			},
			Transport: rt,
		}

		rec := httptest.NewRecorder()
		prefillCached := 90
		rw, finalize := usage.NewResponseWriter(rec, usage.Options{
			CachedTokens: &prefillCached,
			SSEObserver:  obs,
		}, true)

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

		rp.ServeHTTP(rw, req)
		require.NoError(t, finalize())

		require.Contains(t, rec.Body.String(), `"cached_tokens":90`)
		d.mu.Lock()
		defer d.mu.Unlock()
		require.Equal(t, 1, d.ends)
		require.Equal(t, 2, d.streamedEvents)
		require.Equal(t, 100, d.usage.PromptTokens)
		require.Equal(t, 20, d.usage.CompletionTokens)
		require.Equal(t, 120, d.usage.TotalTokens)
		require.NotNil(t, d.usage.PromptTokenDetails)
		require.Equal(t, 35, d.usage.PromptTokenDetails.CachedTokens, "EPP must observe pre-rewrite worker cached tokens")
		require.Equal(t, len(stream), d.responseSize)
		require.False(t, d.firstTokenAt.IsZero())
		require.False(t, d.completedAt.IsZero())
	})

	t.Run("force_stream_scanner_breaks_on_done_and_drains_on_close", func(t *testing.T) {
		stream := "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n" +
			"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":8,\"total_tokens\":48}}\n\n" +
			"data: [DONE]\n\n"

		pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			// Write [DONE] and trailing newline in separate flushes so scanner stops
			// before EOF and Close() drains the trailing whitespace.
			idx := strings.Index(stream, "[DONE]\n") + len("[DONE]\n")
			_, _ = io.WriteString(w, stream[:idx])
			if flusher != nil {
				flusher.Flush()
			}
			_, _ = io.WriteString(w, stream[idx:])
		}))
		defer pod.Close()

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport, TrustToken: trustToken})

		obs := usage.NewSSEResponseObserver()
		ctx := usage.WithSSEResponseObserver(t.Context(), obs)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

		resp, err := rt.RoundTrip(req)
		require.NoError(t, err)
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			payload, ok := reqcommon.SSEDataPayload(scanner.Bytes())
			if !ok {
				continue
			}
			payload = bytes.TrimSpace(payload)
			if len(payload) == 0 {
				continue
			}
			if reqcommon.SSEIsDone(payload) {
				break
			}
			obs.RecordDataEvent()
			var frame map[string]any
			require.NoError(t, json.Unmarshal(payload, &frame))
			if block, ok := frame["usage"].(map[string]any); ok {
				obs.RecordUsageBlock(block, "", "")
			}
		}
		require.NoError(t, resp.Body.Close())

		d.mu.Lock()
		defer d.mu.Unlock()
		require.Equal(t, 1, d.ends)
		require.Empty(t, d.cause, "natural completion leaves TerminationCause empty")
		require.Equal(t, 2, d.streamedEvents)
		require.Equal(t, 40, d.usage.PromptTokens)
		require.Equal(t, 8, d.usage.CompletionTokens)
		require.Equal(t, 48, d.usage.TotalTokens)
	})

	t.Run("force_stream_early_close_on_mid_stream_error_syncs_status", func(t *testing.T) {
		// The handler holds [DONE] until the caller stopped scanning, so the
		// caller reads the error frame without io.EOF.
		release := make(chan struct{})
		pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, "data: {\"error\":{\"code\":503,\"message\":\"overloaded\"}}\n\n")
			w.(http.Flusher).Flush()
			<-release
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		}))
		defer pod.Close()

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport, TrustToken: trustToken})

		obs := usage.NewSSEResponseObserver()
		ctx := usage.WithSSEResponseObserver(t.Context(), obs)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

		resp, err := rt.RoundTrip(req)
		require.NoError(t, err)
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			payload, ok := reqcommon.SSEDataPayload(scanner.Bytes())
			if !ok {
				continue
			}
			obs.RecordDataEvent()
			if status := reqcommon.SSEPayloadErrorStatus(payload); status != 0 {
				obs.RecordStreamError(status)
				obs.MarkAborted()
				break
			}
		}
		close(release)
		require.NoError(t, resp.Body.Close())

		d.mu.Lock()
		defer d.mu.Unlock()
		require.Equal(t, 1, d.ends)
		require.Equal(t, fwkrh.TerminationCauseClientDisconnect, d.cause)
		require.Equal(t, 503, d.streamErrStatus)
		require.Equal(t, 1, d.streamedEvents)
	})

	t.Run("coalesced_eof_then_aborted_scan_is_not_completed", func(t *testing.T) {
		// One upstream read returns every frame and io.EOF; the caller stops
		// after the first frame, so the usage frame is never recorded.
		stream := "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n" +
			"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":8,\"total_tokens\":48}}\n\n" +
			"data: [DONE]\n\n"
		pod := podFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
				Body:       &oneReadBody{data: []byte(stream)},
			}, nil
		})
		d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pod, TrustToken: trustToken})

		obs := usage.NewSSEResponseObserver()
		ctx := usage.WithSSEResponseObserver(t.Context(), obs)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

		resp, err := rt.RoundTrip(req)
		require.NoError(t, err)
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			if _, ok := reqcommon.SSEDataPayload(scanner.Bytes()); ok {
				obs.RecordDataEvent()
				obs.MarkAborted()
				break
			}
		}
		require.NoError(t, resp.Body.Close())

		d.mu.Lock()
		defer d.mu.Unlock()
		require.Equal(t, 1, d.ends)
		require.Equal(t, fwkrh.TerminationCauseClientDisconnect, d.cause)
		require.True(t, d.completedAt.IsZero(), "an aborted scan must not record a natural completion")
		require.Equal(t, 1, d.streamedEvents)
		require.Zero(t, d.usage.PromptTokens)
	})

	t.Run("aborted_scan_closes_without_drain", func(t *testing.T) {
		// The upstream pauses after the first frame; an aborted scan must not
		// wait for the rest of the stream on Close.
		synctest.Test(t, func(t *testing.T) {
			body := &pausedBody{
				first: []byte("data: {\"error\":{\"code\":503,\"message\":\"overloaded\"}}\n\n"),
				pause: 2 * drainTimeout,
			}
			pod := podFunc(func(*http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
					Body:       body,
				}, nil
			})
			d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
			eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
			rt := NewRoundTripper(eng, Config{PodTransport: pod, TrustToken: trustToken})

			obs := usage.NewSSEResponseObserver()
			ctx := usage.WithSSEResponseObserver(t.Context(), obs)
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
			require.NoError(t, err)
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			buf := make([]byte, 4096)
			n, err := resp.Body.Read(buf)
			require.NoError(t, err)
			payload, ok := reqcommon.SSEDataPayload(bytes.TrimSpace(buf[:n]))
			require.True(t, ok)
			obs.RecordDataEvent()
			obs.RecordStreamError(reqcommon.SSEPayloadErrorStatus(payload))
			obs.MarkAborted()

			start := time.Now()
			require.NoError(t, resp.Body.Close())
			require.Zero(t, time.Since(start), "Close must not wait for the paused upstream")
			require.Equal(t, 1, body.reads)

			d.mu.Lock()
			defer d.mu.Unlock()
			require.Equal(t, 1, d.ends)
			require.Equal(t, fwkrh.TerminationCauseClientDisconnect, d.cause)
			require.Equal(t, 503, d.streamErrStatus)
		})
	})

	t.Run("finish_on_close_records_upstream_eof_time", func(t *testing.T) {
		// The fake clock of synctest makes the sleep before Close instant.
		synctest.Test(t, func(t *testing.T) {
			stream := "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n" +
				"data: [DONE]\n\n"
			pod := podFunc(func(*http.Request) (*http.Response, error) {
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
					Body:       &oneReadBody{data: []byte(stream)},
				}, nil
			})
			d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
			eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
			rt := NewRoundTripper(eng, Config{PodTransport: pod, TrustToken: trustToken})

			obs := usage.NewSSEResponseObserver()
			ctx := usage.WithSSEResponseObserver(t.Context(), obs)
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
			require.NoError(t, err)
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			_, err = io.ReadAll(resp.Body)
			require.NoError(t, err)
			obs.RecordDataEvent()
			time.Sleep(20 * time.Millisecond)
			closeAt := time.Now()
			require.NoError(t, resp.Body.Close())

			d.mu.Lock()
			defer d.mu.Unlock()
			require.Equal(t, 1, d.ends)
			require.Empty(t, d.cause)
			require.False(t, d.completedAt.IsZero())
			require.True(t, d.completedAt.Before(closeAt), "completion is recorded at upstream EOF, not at Close")
		})
	})

	t.Run("normal_streaming_decode_without_observer_keeps_epp_parsing", func(t *testing.T) {
		stream := "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
			"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":77,\"completion_tokens\":11,\"total_tokens\":88,\"prompt_tokens_details\":{\"cached_tokens\":22}}}\n\n" +
			"data: [DONE]\n\n"

		pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, stream)
		}))
		defer pod.Close()

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport, TrustToken: trustToken})

		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

		resp, err := rt.RoundTrip(req)
		require.NoError(t, err)
		_, err = io.ReadAll(resp.Body)
		require.NoError(t, err)
		require.NoError(t, resp.Body.Close())

		d.mu.Lock()
		defer d.mu.Unlock()
		require.Equal(t, 1, d.ends)
		require.Equal(t, 2, d.streamedEvents)
		require.Equal(t, 77, d.usage.PromptTokens)
		require.Equal(t, 11, d.usage.CompletionTokens)
		require.Equal(t, 88, d.usage.TotalTokens)
		require.NotNil(t, d.usage.PromptTokenDetails)
		require.Equal(t, 22, d.usage.PromptTokenDetails.CachedTokens)
	})
}
