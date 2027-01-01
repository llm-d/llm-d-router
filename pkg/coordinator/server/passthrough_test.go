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

package server

import (
	"cmp"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// captured records what an upstream test gateway saw so tests can assert on
// method, path, raw request URI, query, headers, body, and call count.
type captured struct {
	mu         sync.Mutex
	hits       int
	method     string
	path       string
	requestURI string
	query      string
	headers    http.Header
	body       []byte
}

func (c *captured) get() (string, string, string, http.Header, []byte) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.method, c.path, c.query, c.headers.Clone(), append([]byte(nil), c.body...)
}

func (c *captured) lastRequest() (int, string, string, []byte) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.hits, c.method, c.requestURI, append([]byte(nil), c.body...)
}

// newCapturingUpstream returns an httptest.Server that records the incoming
// request and replies with the given status and body.
func newCapturingUpstream(t *testing.T, status int, respBody string) (*httptest.Server, *captured) {
	t.Helper()
	c := &captured{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatalf("upstream read body: %v", err)
		}
		c.mu.Lock()
		c.hits++
		c.method = r.Method
		c.path = r.URL.Path
		c.requestURI = r.RequestURI
		c.query = r.URL.RawQuery
		c.headers = r.Header.Clone()
		c.body = body
		c.mu.Unlock()
		w.WriteHeader(status)
		_, _ = w.Write([]byte(respBody))
	}))
	t.Cleanup(srv.Close)
	return srv, c
}

func doPassthrough(t *testing.T, srv *Server, req *http.Request) *httptest.ResponseRecorder {
	t.Helper()
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, req)
	return rec
}

func TestPassthrough_ForwardsUnregisteredGET(t *testing.T) {
	// /v1/models is a GET that the coordinator does not register; the passthrough
	// must forward it verbatim to the gateway with x-llm-d-epp-profile: decode.
	upstream, cap := newCapturingUpstream(t, http.StatusOK, `{"data":[]}`)
	srv := newTestServerWithGateway(nil, upstream.URL)

	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := doPassthrough(t, srv, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d body=%q", rec.Code, rec.Body.String())
	}
	if rec.Body.String() != `{"data":[]}` {
		t.Fatalf("unexpected response body: %q", rec.Body.String())
	}
	method, path, _, headers, _ := cap.get()
	if method != http.MethodGet {
		t.Fatalf("upstream method: got %q want GET", method)
	}
	if path != "/v1/models" {
		t.Fatalf("upstream path: got %q want /v1/models", path)
	}
	if got := headers.Get(reqcommon.EPPProfileHeaderKey); got != gateway.PhaseDecode {
		t.Fatalf("upstream %s: got %q want %q", reqcommon.EPPProfileHeaderKey, got, gateway.PhaseDecode)
	}
}

func TestPassthrough_KeepsGatewayAddressPathPrefix(t *testing.T) {
	upstream, cap := newCapturingUpstream(t, http.StatusOK, `{"data":[]}`)
	srv := newTestServerWithGateway(nil, upstream.URL+"/llm")

	rec := doPassthrough(t, srv, httptest.NewRequest(http.MethodGet, "/v1/models?limit=1", nil))

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d body=%q", rec.Code, rec.Body.String())
	}
	_, path, query, _, _ := cap.get()
	if path != "/llm/v1/models" {
		t.Fatalf("upstream path: got %q want /llm/v1/models", path)
	}
	if query != "limit=1" {
		t.Fatalf("upstream query: got %q want limit=1", query)
	}
}

func TestPassthrough_PreservesMethodBodyAndQuery(t *testing.T) {
	// POST with a body and a query string must reach the gateway unchanged.
	upstream, cap := newCapturingUpstream(t, http.StatusAccepted, "ok")
	srv := newTestServerWithGateway(nil, upstream.URL)

	body := `{"prompt":"hi"}`
	req := httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens?beta=true", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := doPassthrough(t, srv, req)

	if rec.Code != http.StatusAccepted {
		t.Fatalf("expected 202, got %d", rec.Code)
	}
	method, path, query, headers, gotBody := cap.get()
	if method != http.MethodPost {
		t.Fatalf("method: got %q want POST", method)
	}
	if path != "/v1/messages/count_tokens" {
		t.Fatalf("path: got %q want /v1/messages/count_tokens", path)
	}
	if query != "beta=true" {
		t.Fatalf("query: got %q want %q", query, "beta=true")
	}
	if string(gotBody) != body {
		t.Fatalf("body: got %q want %q", string(gotBody), body)
	}
	if got := headers.Get("Content-Type"); got != "application/json" {
		t.Fatalf("content-type: got %q want application/json", got)
	}
}

func TestPassthrough_MaliciousRequestIDReplaced(t *testing.T) {
	// A request id with disallowed characters must be replaced before it reaches
	// the gateway, matching handleInference's sanitization.
	upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
	srv := newTestServerWithGateway(nil, upstream.URL)

	malicious := "evil\r\nInjected: value"
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set(reqcommon.RequestIDHeaderKey, malicious)
	doPassthrough(t, srv, req)

	_, _, _, headers, _ := cap.get()
	upstreamID := headers.Get(reqcommon.RequestIDHeaderKey)
	if upstreamID == "" || upstreamID == malicious {
		t.Fatalf("malicious request_id must not reach the gateway: got %q", upstreamID)
	}
	if strings.ContainsAny(upstreamID, "\r\n ") {
		t.Fatalf("replacement request_id must not contain CR/LF/space: got %q", upstreamID)
	}
}

func TestPassthrough_ValidRequestIDPreserved(t *testing.T) {
	// A well-formed client request id must survive intact so upstream logs can
	// correlate with the client trace.
	upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
	srv := newTestServerWithGateway(nil, upstream.URL)

	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set(reqcommon.RequestIDHeaderKey, "req-abc-123")
	doPassthrough(t, srv, req)

	_, _, _, headers, _ := cap.get()
	if got := headers.Get(reqcommon.RequestIDHeaderKey); got != "req-abc-123" {
		t.Fatalf("request_id: got %q want %q", got, "req-abc-123")
	}
}

func TestPassthrough_DropsClientEndpointPin(t *testing.T) {
	// EPP schedules a request only on the endpoint x-llm-d-pin-host-port names, so a
	// client must not reach EPP with one through the passthrough.
	upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
	srv := newTestServerWithGateway(nil, upstream.URL)

	req := httptest.NewRequest(http.MethodPost, "/v1/messages/count_tokens", strings.NewReader(`{}`))
	req.Header.Set(routing.EndpointPinHeader, "10.0.3.7:8000")
	req.Header.Set("X-Keep", "kept")
	doPassthrough(t, srv, req)

	_, _, _, headers, _ := cap.get()
	if got := headers.Values(routing.EndpointPinHeader); len(got) != 0 {
		t.Fatalf("client %s reached the gateway: %q", routing.EndpointPinHeader, got)
	}
	if got := headers.Get("X-Keep"); got != "kept" {
		t.Fatalf("X-Keep: got %q want %q, other client headers must still be forwarded", got, "kept")
	}
}

func TestPassthrough_StripsClientSuppliedInternalHeaders(t *testing.T) {
	// Client-supplied internal routing headers must not reach EPP.
	upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
	srv := newTestServerWithGateway(nil, upstream.URL)

	req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", strings.NewReader(`{}`))
	req.Header.Set(reqcommon.PeerTopologyHeaderKey, "host=attacker,zone=evil")
	req.Header.Set(reqcommon.RevisionDecisionIDHeaderKey, "shared-by-everyone")
	req.Header.Set(reqcommon.EPPVersionHeaderKey, "canary")
	req.Header.Add(reqcommon.DisaggregatedRevisionHeaderKey, "revision-a")
	req.Header.Add(reqcommon.DisaggregatedRevisionHeaderKey, "revision-b")
	req.Header.Set(reqcommon.UnsanitizedBodyHeaderKey, "false")
	req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, "v1=1764878400.deadbeef")
	req.Header.Set("X-Keep", "kept")
	doPassthrough(t, srv, req)

	_, _, _, headers, _ := cap.get()
	for _, name := range []string{
		reqcommon.PeerTopologyHeaderKey,
		reqcommon.RevisionDecisionIDHeaderKey,
		reqcommon.EPPVersionHeaderKey,
		reqcommon.DisaggregatedRevisionHeaderKey,
		reqcommon.TrustedCallerAuthHeaderKey,
	} {
		if got := headers.Values(name); len(got) != 0 {
			t.Fatalf("client %s reached the gateway: %q", name, got)
		}
	}
	if got := headers.Values(reqcommon.UnsanitizedBodyHeaderKey); len(got) != 1 || got[0] != "true" {
		t.Fatalf("%s = %q, want [\"true\"]", reqcommon.UnsanitizedBodyHeaderKey, got)
	}
	if got := headers.Get("X-Keep"); got != "kept" {
		t.Fatalf("X-Keep: got %q want %q, other client headers must still be forwarded", got, "kept")
	}
}

func TestPassthrough_TrustCallerOmitsUnsanitizedBodyHeader(t *testing.T) {
	upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
	gw := gateway.NewWithTransport(&http.Transport{}, upstream.URL)
	srv, err := New(config.ServerConfig{BodyFieldsSanitizationPolicy: reqcommon.BodyFieldsSanitizationPolicyTrustCaller}, pipeline.New(nil), gw)
	if err != nil {
		t.Fatalf("New(): %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", strings.NewReader(`{}`))
	req.Header.Set(reqcommon.UnsanitizedBodyHeaderKey, "true")
	doPassthrough(t, srv, req)

	_, _, _, headers, _ := cap.get()
	if got := headers.Values(reqcommon.UnsanitizedBodyHeaderKey); len(got) != 0 {
		t.Fatalf("%s = %q, want empty under trustCaller", reqcommon.UnsanitizedBodyHeaderKey, got)
	}
}

func TestPassthrough_NeverSignsEvenWhenGatewayAuthConfigured(t *testing.T) {
	auth, err := reqcommon.NewTrustedCallerAuth([][]byte{[]byte("test-shared-secret-key-000000001")}, 0)
	if err != nil {
		t.Fatalf("NewTrustedCallerAuth: %v", err)
	}
	upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
	gw := gateway.NewWithTransport(&http.Transport{}, upstream.URL, gateway.WithTrustedCallerAuth(auth))
	srv, err := New(config.ServerConfig{}, pipeline.New(nil), gw)
	if err != nil {
		t.Fatalf("New(): %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", strings.NewReader(`{"model":"m","kv_transfer_params":{"do_remote_prefill":true}}`))
	req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, "v1=1764878400.forged")
	doPassthrough(t, srv, req)

	_, _, _, headers, _ := cap.get()
	if got := headers.Values(reqcommon.TrustedCallerAuthHeaderKey); len(got) != 0 {
		t.Fatalf("passthrough must not emit %s, got %q", reqcommon.TrustedCallerAuthHeaderKey, got)
	}
}

func TestPassthrough_StripsUpstreamSuppliedInternalHeaders(t *testing.T) {
	// topology-stamp-handler on the decode profile stamps the serving pod's
	// topology on the response; it is meaningful only between phases and must
	// not reach the client, as on the decode proxy.
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set(reqcommon.PeerTopologyHeaderKey, "host=node12,rack=r7")
		w.Header().Set(reqcommon.DisaggregatedRevisionHeaderKey, "revision-a")
		w.Header().Set("X-Keep", "kept")
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(upstream.Close)
	srv := newTestServerWithGateway(nil, upstream.URL)

	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := doPassthrough(t, srv, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if got := rec.Header().Values(reqcommon.PeerTopologyHeaderKey); len(got) != 0 {
		t.Fatalf("upstream %s reached the client: %q", reqcommon.PeerTopologyHeaderKey, got)
	}
	if got := rec.Header().Get(reqcommon.DisaggregatedRevisionHeaderKey); got != "revision-a" {
		t.Fatalf("upstream revision: got %q want %q", got, "revision-a")
	}
	if got := rec.Header().Get("X-Keep"); got != "kept" {
		t.Fatalf("X-Keep: got %q want %q, other response headers must still be forwarded", got, "kept")
	}
}

func TestPassthrough_TransportErrorReturns502(t *testing.T) {
	// Point at a closed listener: the transport fails and the passthrough must
	// answer 502 rather than surface a raw error to the client.
	upstream := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	closedURL := upstream.URL
	upstream.Close() // close before serving so subsequent dials get ECONNREFUSED

	for name, gatewayPath := range map[string]string{"no_gateway_path": "", "gateway_path_prefix": "/llm"} {
		t.Run(name, func(t *testing.T) {
			srv := newTestServerWithGateway(nil, closedURL+gatewayPath)
			req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
			req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
			rec := doPassthrough(t, srv, req)

			if rec.Code != http.StatusBadGateway {
				t.Fatalf("expected 502 on transport error, got %d", rec.Code)
			}
			require.JSONEq(t, `{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`, rec.Body.String())
		})
	}
}

func TestPassthrough_ProxyErrorResponses(t *testing.T) {
	gwURL, err := url.Parse("http://gw:80")
	require.NoError(t, err)
	for _, tc := range []struct {
		path      string
		openAI    bool
		anthropic bool
	}{
		{path: reqcommon.PathChatCompletions, openAI: true},
		{path: reqcommon.PathCompletions, openAI: true},
		{path: reqcommon.PathResponses, openAI: true},
		{path: reqcommon.PathConversations, openAI: true},
		{path: reqcommon.PathModels, openAI: true},
		{path: reqcommon.PathEmbeddings, openAI: true},
		{path: reqcommon.PathAudioSpeech, openAI: true},
		{path: reqcommon.PathImagesGenerations, openAI: true},
		{path: reqcommon.PathImagesEdits, openAI: true},
		{path: reqcommon.PathAudioGenerate, openAI: true},
		{path: reqcommon.PathVideos, openAI: true},
		{path: reqcommon.PathVideosSync, openAI: true},
		{path: reqcommon.PathMessages, anthropic: true},
		{path: reqcommon.PathVLLMGenerate},
		{path: reqcommon.PathSGLangGenerate},
		{path: "/tokenize"},
		{path: "/detokenize"},
		{path: "/pooling"},
		{path: "/unknown"},
		{path: "/v1/unknown"},
		{path: "/v1/models-extra"},
		{path: reqcommon.PathChatCompletions + "/render", openAI: true},
	} {
		t.Run(tc.path, func(t *testing.T) {
			for _, failure := range []struct {
				name              string
				err               error
				wantStatus        int
				wantBody          string
				wantAnthropicBody string
			}{
				{
					name:              "connection failure",
					err:               errors.New("connection refused at private gateway"),
					wantStatus:        http.StatusBadGateway,
					wantBody:          `{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`,
					wantAnthropicBody: `{"type":"error","error":{"type":"api_error","message":"internal error (request_id: req-1)"}}`,
				},
				{
					name:              "response header timeout",
					err:               backendTimeoutErr{},
					wantStatus:        http.StatusBadGateway,
					wantBody:          `{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`,
					wantAnthropicBody: `{"type":"error","error":{"type":"api_error","message":"internal error (request_id: req-1)"}}`,
				},
				{
					name:              "body too large",
					err:               &http.MaxBytesError{Limit: config.BytesPerMB},
					wantStatus:        http.StatusRequestEntityTooLarge,
					wantBody:          `{"error":{"message":"request body too large","type":"invalid_request_error","code":413}}`,
					wantAnthropicBody: `{"type":"error","error":{"type":"request_too_large","message":"request body too large"}}`,
				},
			} {
				t.Run(failure.name, func(t *testing.T) {
					proxy := newPassthroughProxy(logr.Discard(), gwURL, http.DefaultTransport, "req-1", http.MethodPost, tc.path, true)
					rec := httptest.NewRecorder()
					req := httptest.NewRequest(http.MethodPost, tc.path, nil)

					proxy.ErrorHandler(rec, req, failure.err)

					require.Equal(t, failure.wantStatus, rec.Code)
					if !tc.openAI && !tc.anthropic {
						require.Empty(t, rec.Body.String())
						require.Empty(t, rec.Header().Get(reqcommon.HeaderContentType))
						require.Empty(t, rec.Header().Get(reqcommon.HeaderContentTypeOptions))
						return
					}
					require.Equal(t, reqcommon.ContentTypeJSON, rec.Header().Get(reqcommon.HeaderContentType))
					require.Equal(t, reqcommon.ContentTypeOptionsNoSniff, rec.Header().Get(reqcommon.HeaderContentTypeOptions))
					wantBody := failure.wantBody
					if tc.anthropic {
						wantBody = failure.wantAnthropicBody
					}
					require.JSONEq(t, wantBody, rec.Body.String())
				})
			}
		})
	}
}

func TestPassthrough_GRPCProxyErrorResponses(t *testing.T) {
	gwURL, err := url.Parse("http://gw:80")
	require.NoError(t, err)
	for _, tc := range []struct {
		name           string
		err            error
		wantGRPCStatus string
	}{
		{
			name:           "connection failure",
			err:            errors.New("connection refused"),
			wantGRPCStatus: "14",
		},
		{
			name:           "body too large",
			err:            &http.MaxBytesError{Limit: config.BytesPerMB},
			wantGRPCStatus: "8",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			proxy := newPassthroughProxy(logr.Discard(), gwURL, http.DefaultTransport, "req-1", http.MethodPost, "/sglang.api.v1.SglangService/HealthCheck", true)
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, "/sglang.api.v1.SglangService/HealthCheck", nil)
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)

			proxy.ErrorHandler(rec, req, tc.err)

			require.Equal(t, http.StatusOK, rec.Code)
			require.Equal(t, grpcframe.MediaType, rec.Header().Get(reqcommon.HeaderContentType))
			require.Equal(t, tc.wantGRPCStatus, rec.Header().Get(grpcframe.HeaderStatus))
		})
	}
}

func TestPassthrough_RejectsGRPCMethodOutsideAllowlist(t *testing.T) {
	tests := []struct {
		name         string
		path         string
		contentTypes []string
		teValues     []string
	}{
		{name: "vllm_control_method", path: "/vllm.Control/Shutdown", contentTypes: []string{grpcframe.MediaType}},
		{name: "sglang_abort", path: "/sglang.api.v1.SglangService/Abort", contentTypes: []string{grpcframe.MediaType}},
		{name: "proto_subtype", path: "/vllm.Control/LoadLora", contentTypes: []string{grpcframe.MediaType + "+proto"}},
		{name: "method_that_only_another_deployment_lists", path: "/vllm.Control/ListLoras", contentTypes: []string{grpcframe.MediaType}},
		{name: "duplicate_content_type_headers", path: "/vllm.Control/Shutdown", contentTypes: []string{"text/plain", grpcframe.MediaType}},
		{name: "te_trailers_without_content_type", path: "/vllm.Control/Shutdown", teValues: []string{"trailers"}},
		{name: "te_trailers_with_text_plain", path: "/vllm.Control/Shutdown", contentTypes: []string{"text/plain"}, teValues: []string{"trailers"}},
		{name: "te_trailers_with_json", path: "/vllm.Control/Shutdown", contentTypes: []string{"application/json"}, teValues: []string{"trailers"}},
		{name: "te_trailers_with_grpc_web", path: "/vllm.Control/Shutdown", contentTypes: []string{"application/grpc-web"}, teValues: []string{"trailers"}},
		{name: "duplicate_te_headers", path: "/vllm.Control/Shutdown", contentTypes: []string{"text/plain"}, teValues: []string{"gzip", "trailers"}},
		{name: "prefixed_control_method_with_te_trailers", path: "/openai/vllm.Control/Shutdown", contentTypes: []string{"text/plain"}, teValues: []string{"trailers"}},
		{name: "unqualified_path_with_grpc_content_type", path: reqcommon.PathModels, contentTypes: []string{grpcframe.MediaType}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
			gw := gateway.NewWithTransport(&http.Transport{}, upstream.URL)
			srv, err := New(config.ServerConfig{GRPCAllowedMethods: []string{"/vllm.Control/GetModelInfo"}}, pipeline.New(nil), gw)
			require.NoError(t, err)

			req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader("\x00\x00\x00\x00\x00"))
			for _, ct := range tt.contentTypes {
				req.Header.Add(reqcommon.HeaderContentType, ct)
			}
			for _, te := range tt.teValues {
				req.Header.Add(grpcframe.HeaderTE, te)
			}
			rec := doPassthrough(t, srv, req)

			require.Equal(t, http.StatusOK, rec.Code)
			require.Equal(t, "7", rec.Header().Get(grpcframe.HeaderStatus))
			method, _, _, _, _ := cap.get()
			require.Empty(t, method, "the gateway must not see the request")
		})
	}
}

// newH2CPathRecorder returns a cleartext HTTP/2 server, which is how the
// passthrough reaches the gateway for a gRPC request, and the path it received.
func newH2CPathRecorder(t *testing.T) (*httptest.Server, func() string) {
	t.Helper()
	var mu sync.Mutex
	var path string
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		mu.Lock()
		path = r.URL.Path
		mu.Unlock()
	}))
	srv.Config.Protocols = new(http.Protocols)
	srv.Config.Protocols.SetUnencryptedHTTP2(true)
	srv.Start()
	t.Cleanup(srv.Close)
	return srv, func() string {
		mu.Lock()
		defer mu.Unlock()
		return path
	}
}

func TestPassthrough_ForwardsAllowedGRPCMethod(t *testing.T) {
	tests := []struct {
		name     string
		path     string
		wantPath string
	}{
		{name: "health_check", path: "/grpc.health.v1.Health/Check", wantPath: "/grpc.health.v1.Health/Check"},
		{name: "sglang_health_check", path: "/sglang.api.v1.SglangService/HealthCheck", wantPath: "/sglang.api.v1.SglangService/HealthCheck"},
		{name: "configured_method", path: "/vllm.Control/GetModelInfo", wantPath: "/vllm.Control/GetModelInfo"},
		{name: "repeated_slash_merged", path: "//grpc.health.v1.Health/Check", wantPath: "/grpc.health.v1.Health/Check"},
		{name: "dot_segment_resolved", path: "/x/../grpc.health.v1.Health/Check", wantPath: "/grpc.health.v1.Health/Check"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstream, receivedPath := newH2CPathRecorder(t)
			gw := gateway.NewWithTransport(&http.Transport{}, upstream.URL)
			srv, err := New(config.ServerConfig{GRPCAllowedMethods: []string{"/vllm.Control/GetModelInfo"}}, pipeline.New(nil), gw)
			require.NoError(t, err)

			req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader("\x00\x00\x00\x00\x00"))
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			doPassthrough(t, srv, req)

			require.Equal(t, tt.wantPath, receivedPath())
		})
	}
}

func TestPassthrough_HTTPAllowedPaths(t *testing.T) {
	upstream, capture := newCapturingUpstream(t, http.StatusOK, "")
	gw := gateway.NewWithTransport(&http.Transport{}, upstream.URL)
	_, err := New(config.ServerConfig{HTTPAllowedPaths: []string{"/v1/*"}}, pipeline.New(nil), gw)
	require.Error(t, err)
	srv, err := New(config.ServerConfig{HTTPAllowedPaths: []string{"/v1/example"}}, pipeline.New(nil), gw)
	require.NoError(t, err)
	req := httptest.NewRequest(http.MethodGet, "/v1/example?model=m", nil)
	rec := doPassthrough(t, srv, req)
	require.Equal(t, http.StatusOK, rec.Code)
	_, path, query, _, _ := capture.get()
	require.Equal(t, "/v1/example", path)
	require.Equal(t, "model=m", query)
}

func TestPassthrough_RejectsUnlistedHTTPPaths(t *testing.T) {
	for _, tt := range []struct {
		name string
		path string
	}{
		{name: "method_like_path", path: "/vllm.Control/Shutdown"},
		{name: "probe", path: "/health_generate"},
		{name: "unknown_path", path: "/v1/unknown"},
		{name: "unknown_video_action", path: "/v1/videos/example/unknown"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			upstream, capture := newCapturingUpstream(t, http.StatusOK, "")
			srv := newTestServerWithGateway(nil, upstream.URL)
			req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader("{}"))
			req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
			rec := doPassthrough(t, srv, req)
			require.Equal(t, http.StatusForbidden, rec.Code)
			require.Empty(t, rec.Header().Get(grpcframe.HeaderStatus))
			_, gotPath, _, _, _ := capture.get()
			require.Empty(t, gotPath)
		})
	}
}

func TestPassthrough_ForwardsHTTPRequestsWithTETrailers(t *testing.T) {
	tests := []struct {
		name        string
		method      string
		path        string
		contentType string
		body        string
	}{
		{name: "get_models", method: http.MethodGet, path: reqcommon.PathModels},
		{name: "get_model_by_id_with_dot", method: http.MethodGet, path: "/v1/models/gpt-4.1"},
		{name: "post_embeddings", method: http.MethodPost, path: reqcommon.PathEmbeddings, contentType: reqcommon.ContentTypeJSON, body: `{"model":"m","input":"hi"}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstream, cap := newCapturingUpstream(t, http.StatusOK, `{"ok":true}`)
			srv := newTestServerWithGateway(nil, upstream.URL)

			var body io.Reader
			if tt.body != "" {
				body = strings.NewReader(tt.body)
			}
			req := httptest.NewRequest(tt.method, tt.path, body)
			if tt.contentType != "" {
				req.Header.Set(reqcommon.HeaderContentType, tt.contentType)
			}
			req.Header.Set(grpcframe.HeaderTE, "trailers")

			rec := doPassthrough(t, srv, req)

			require.Equal(t, http.StatusOK, rec.Code)
			require.Empty(t, rec.Header().Get(grpcframe.HeaderStatus))
			require.Equal(t, `{"ok":true}`, rec.Body.String())
			gotMethod, gotPath, _, _, _ := cap.get()
			require.Equal(t, tt.method, gotMethod)
			require.Equal(t, tt.path, gotPath)
		})
	}
}

func TestPassthrough_HTTPErrorEnvelopeWithTETrailers(t *testing.T) {
	gwURL, err := url.Parse("http://gw:80")
	require.NoError(t, err)
	proxy := newPassthroughProxy(logr.Discard(), gwURL, http.DefaultTransport, "req-1", http.MethodPost, reqcommon.PathEmbeddings, true)
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathEmbeddings, nil)
	req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	req.Header.Set(grpcframe.HeaderTE, "trailers")

	proxy.ErrorHandler(rec, req, errors.New("connection refused"))

	require.Equal(t, http.StatusBadGateway, rec.Code)
	require.Empty(t, rec.Header().Get(grpcframe.HeaderStatus))
	require.Equal(t, reqcommon.ContentTypeJSON, rec.Header().Get(reqcommon.HeaderContentType))
	require.JSONEq(t, `{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`, rec.Body.String())
}

func TestNewRejectsMalformedGRPCAllowedMethod(t *testing.T) {
	gw := gateway.NewWithTransport(&http.Transport{}, "http://gw:80")
	_, err := New(config.ServerConfig{GRPCAllowedMethods: []string{"vllm.Control/GetModelInfo"}}, pipeline.New(nil), gw)
	require.ErrorContains(t, err, "grpc_allowed_methods")
}

func TestPassthrough_UpstreamErrorsAreForwarded(t *testing.T) {
	for _, path := range []string{reqcommon.PathModels, "/v1/messages/count_tokens"} {
		t.Run(path, func(t *testing.T) {
			const body = `{"upstream_error":"preserve this response"}`
			upstream, _ := newCapturingUpstream(t, http.StatusBadGateway, body)
			srv := newTestServerWithGateway(nil, upstream.URL)
			req := httptest.NewRequest(http.MethodPost, path, nil)

			rec := doPassthrough(t, srv, req)

			require.Equal(t, http.StatusBadGateway, rec.Code)
			require.Equal(t, body, rec.Body.String())
		})
	}
}

// An empty 5xx from the gateway (an ext_proc failure reply) on a route with an
// error envelope is answered 502 in that envelope, carrying the request id.
func TestPassthrough_EmptyUpstream5xxAnswersAPIError(t *testing.T) {
	for _, tc := range []struct {
		name        string
		flush       bool
		gatewayPath string
	}{
		{name: "content_length_zero"},
		{name: "chunked_empty", flush: true},
		{name: "gateway_path_prefix", gatewayPath: "/llm"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(http.StatusInternalServerError)
				if tc.flush {
					w.(http.Flusher).Flush()
				}
			}))
			t.Cleanup(upstream.Close)
			srv := newTestServerWithGateway(nil, upstream.URL+tc.gatewayPath)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathEmbeddings, strings.NewReader(`{"model":"m"}`))
			req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")

			rec := doPassthrough(t, srv, req)

			require.Equal(t, http.StatusBadGateway, rec.Code)
			require.Equal(t, reqcommon.ContentTypeJSON, rec.Header().Get(reqcommon.HeaderContentType))
			require.JSONEq(t, `{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`, rec.Body.String())
		})
	}
}

// A route without an error envelope keeps the empty 5xx: a bare 502 would carry
// no more than the upstream reply.
func TestPassthrough_EmptyUpstream5xxWithoutEnvelopeIsForwarded(t *testing.T) {
	for _, tc := range []struct {
		name string
		path string
	}{
		{name: "sglang_generate", path: reqcommon.PathSGLangGenerate},
		{name: "files", path: "/v1/files"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream, _ := newCapturingUpstream(t, http.StatusInternalServerError, "")
			srv := newTestServerWithGateway(nil, upstream.URL)
			req := httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(`{}`))

			rec := doPassthrough(t, srv, req)

			require.Equal(t, http.StatusInternalServerError, rec.Code)
			require.Empty(t, rec.Body.String())
		})
	}
}

func TestPassthrough_StreamsChunksAsTheyArrive(t *testing.T) {
	// Upstream writes two chunks with an explicit Flush() between them. The
	// upstream sets an explicit Content-Length and a non-SSE Content-Type so
	// httputil.ReverseProxy's auto-flush for text/event-stream and unknown
	// (chunked) content lengths does not paper over a missing FlushInterval: -1
	// on the coordinator's proxy.
	const body = "chunk1chunk2"
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		flusher, ok := w.(http.Flusher)
		if !ok {
			t.Fatal("upstream ResponseWriter is not a Flusher")
		}
		w.Header().Set("Content-Type", "application/octet-stream")
		w.Header().Set("Content-Length", strconv.Itoa(len(body)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("chunk1"))
		flusher.Flush()
		_, _ = w.Write([]byte("chunk2"))
		flusher.Flush()
	}))
	defer upstream.Close()

	srv := newTestServerWithGateway(nil, upstream.URL)
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := doPassthrough(t, srv, req)

	if !rec.Flushed {
		t.Fatal("expected passthrough to flush downstream; FlushInterval: -1 regression?")
	}
	if got := rec.Body.String(); got != body {
		t.Fatalf("body: got %q want %q", got, body)
	}
}

type passthroughRoundTripFunc func(*http.Request) (*http.Response, error)

func (f passthroughRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func TestPassthrough_BufferPoolAvoids32KBAllocPerRequest(t *testing.T) {
	transport := passthroughRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     make(http.Header),
			Body:       io.NopCloser(strings.NewReader(`{"data":[]}`)),
			Request:    r,
		}, nil
	})
	gwURL, err := url.Parse("http://gw")
	require.NoError(t, err)
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	get := func() {
		rec := httptest.NewRecorder()
		proxy := newPassthroughProxy(logr.Discard(), gwURL, transport, "req-1", http.MethodGet, "/v1/models", false)
		proxy.ServeHTTP(rec, req)
		require.Equal(t, `{"data":[]}`, rec.Body.String())
	}
	// Warm the pool before measuring.
	get()

	const requests = 100
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for range requests {
		get()
	}
	runtime.ReadMemStats(&after)

	allocBytesPerRequest := (after.TotalAlloc - before.TotalAlloc) / requests
	require.Less(t, allocBytesPerRequest, uint64(frontendBufferSize),
		"passthrough must not allocate a 32 KB copy buffer per request")
}

type syncWaitBody struct {
	io.ReadCloser
}

func (b syncWaitBody) Read(p []byte) (int, error) {
	synctest.Wait()
	return b.ReadCloser.Read(p)
}

func TestPassthrough_GRPCFlushBehavior(t *testing.T) {
	for _, tc := range []struct {
		name          string
		contentLength int64
		grpcStatus    string
		wantFlushed   bool
	}{
		{
			name:          "trailers_only_not_flushed",
			contentLength: 0,
			grpcStatus:    "14",
			wantFlushed:   false,
		},
		{
			name:          "streaming_flushed",
			contentLength: -1,
			wantFlushed:   true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				gw := gateway.NewWithRoundTripper(passthroughRoundTripFunc(func(r *http.Request) (*http.Response, error) {
					h := make(http.Header)
					h.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
					if tc.grpcStatus != "" {
						h.Set(grpcframe.HeaderStatus, tc.grpcStatus)
					}
					return &http.Response{
						StatusCode:    http.StatusOK,
						Header:        h,
						Body:          syncWaitBody{http.NoBody},
						ContentLength: tc.contentLength,
						Request:       r,
					}, nil
				}), "http://gw")
				srv, err := New(config.ServerConfig{GRPCAllowedMethods: []string{vllmpb.Inference_Generate_FullMethodName}}, pipeline.New(nil), gw)
				require.NoError(t, err)

				req := httptest.NewRequest(http.MethodPost, vllmpb.Inference_Generate_FullMethodName, nil)
				req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				rec := doPassthrough(t, srv, req)

				require.Equal(t, tc.wantFlushed, rec.Flushed)
			})
		})
	}
}

// logCaptureSink is a logr.LogSink that records every Info and Error call.
// Tests use it to assert which log level a code path takes.
type logCaptureSink struct {
	infos  []capturedLog
	errors []capturedLog
}

type capturedLog struct {
	level int
	msg   string
	err   error
}

func (s *logCaptureSink) Init(_ logr.RuntimeInfo) {}
func (s *logCaptureSink) Enabled(_ int) bool      { return true }
func (s *logCaptureSink) Info(level int, msg string, _ ...any) {
	s.infos = append(s.infos, capturedLog{level: level, msg: msg})
}
func (s *logCaptureSink) Error(err error, msg string, _ ...any) {
	s.errors = append(s.errors, capturedLog{msg: msg, err: err})
}
func (s *logCaptureSink) WithValues(_ ...any) logr.LogSink { return s }
func (s *logCaptureSink) WithName(_ string) logr.LogSink   { return s }

// backendTimeoutErr fakes net/http's errTimeout: a transport-level timeout
// whose Is method matches context.DeadlineExceeded even though the client's
// request context is not done. The ErrorHandler must not misclassify it as
// a client cancellation.
type backendTimeoutErr struct{}

func (backendTimeoutErr) Error() string     { return "net/http: timeout awaiting response headers" }
func (backendTimeoutErr) Is(err error) bool { return err == context.DeadlineExceeded }

func TestPassthrough_ClientCancelNotLoggedAsError(t *testing.T) {
	// Classification is driven by the request context's state, not by the
	// error argument: a request whose context is done is a client-side
	// lifecycle event (disconnect or client deadline), anything else is a
	// backend fault. A transport-level timeout whose Is method matches
	// context.DeadlineExceeded (net/http's errTimeout, fired by
	// ResponseHeaderTimeout) must stay in the error log.
	gwURL, err := url.Parse("http://gw:80")
	if err != nil {
		t.Fatalf("parse gateway URL: %v", err)
	}

	pastDeadline := time.Now().Add(-time.Second)

	cases := []struct {
		name          string
		reqCtx        func() (context.Context, context.CancelFunc)
		err           error
		wantErrorLogs int
	}{
		{
			name: "client cancelled",
			reqCtx: func() (context.Context, context.CancelFunc) {
				ctx, cancel := context.WithCancel(context.Background())
				cancel()
				return ctx, func() {}
			},
			err:           errors.New("connection reset by peer"),
			wantErrorLogs: 0,
		},
		{
			name: "client deadline exceeded",
			reqCtx: func() (context.Context, context.CancelFunc) {
				return context.WithDeadline(context.Background(), pastDeadline)
			},
			err:           errors.New("connection reset by peer"),
			wantErrorLogs: 0,
		},
		{
			name: "backend response header timeout stays an error",
			reqCtx: func() (context.Context, context.CancelFunc) {
				return context.Background(), func() {}
			},
			err:           backendTimeoutErr{},
			wantErrorLogs: 1,
		},
		{
			name: "transport failure",
			reqCtx: func() (context.Context, context.CancelFunc) {
				return context.Background(), func() {}
			},
			err:           errors.New("boom"),
			wantErrorLogs: 1,
		},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			sink := &logCaptureSink{}
			proxy := newPassthroughProxy(logr.New(sink), gwURL, http.DefaultTransport, "req-1", http.MethodPost, reqcommon.PathModels, true)

			ctx, cancel := tt.reqCtx()
			defer cancel()
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodGet, "/v1/models", nil).WithContext(ctx)
			proxy.ErrorHandler(rec, req, tt.err)

			if rec.Code != http.StatusBadGateway {
				t.Fatalf("status: got %d want 502", rec.Code)
			}
			if got := len(sink.errors); got != tt.wantErrorLogs {
				t.Fatalf("Error-level logs: got %d (%v), want %d", got, sink.errors, tt.wantErrorLogs)
			}
		})
	}
}

func TestPassthrough_BodyOverConfiguredCapMapsTo413(t *testing.T) {
	// A body larger than server.max_request_body_size (in MB) must be rejected
	// on the passthrough path with 413, matching the cap the inference path
	// enforces. Use a 1 MB cap and send 1 MB + 1 byte to trigger the limit.
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// The passthrough will tear the outbound body mid-stream when the cap
		// trips; discard whatever fragment arrives without asserting on the
		// read error.
		_, _ = io.Copy(io.Discard, r.Body)
		w.WriteHeader(http.StatusOK)
	}))
	defer upstream.Close()

	oversize := strings.Repeat("x", config.BytesPerMB+1)
	for name, gatewayPath := range map[string]string{"no_gateway_path": "", "gateway_path_prefix": "/llm"} {
		t.Run(name, func(t *testing.T) {
			p := pipeline.New([]pipeline.Step{stubStep{name: "stub"}})
			gw := gateway.NewWithTransport(&http.Transport{}, upstream.URL+gatewayPath)
			srv, err := New(config.ServerConfig{MaxRequestBodySize: 1}, p, gw)
			if err != nil {
				t.Fatalf("New: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, "/v1/models", strings.NewReader(oversize))
			rec := doPassthrough(t, srv, req)

			if rec.Code != http.StatusRequestEntityTooLarge {
				t.Fatalf("expected 413 for oversize passthrough body, got %d", rec.Code)
			}
			require.JSONEq(t, `{"error":{"message":"request body too large","type":"invalid_request_error","code":413}}`, rec.Body.String())
		})
	}
}

func TestPassthrough_RegisteredPathsBypass(t *testing.T) {
	// A registered path must not reach the passthrough. Point the gateway at a
	// handler that fails the test if hit, then POST a known route.
	upstream := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		t.Errorf("registered path %s reached the passthrough gateway", r.URL.Path)
	}))
	defer upstream.Close()

	srv := newTestServerWithGateway(nil, upstream.URL)
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m"}`))
	rec := doPassthrough(t, srv, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("registered path expected 200, got %d", rec.Code)
	}
}

func TestPassthrough_ConnectionHeaderCannotStripStampedHeaders(t *testing.T) {
	upstream, cap := newCapturingUpstream(t, http.StatusOK, `{"data":[]}`)
	srv := newTestServerWithGateway(nil, upstream.URL)

	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)

	req.Header.Add("Connection", "x-llm-d-epp-profile, x-request-id, x-hop-only")
	req.Header.Set("X-Hop-Only", "drop-me")

	req.Header.Set("Forwarded", "for=10.0.0.1;proto=https;host=api.example.com")
	req.Header.Set("X-Forwarded-For", "10.0.0.1")
	req.Header.Set("X-Forwarded-Host", "api.example.com")
	req.Header.Set("X-Forwarded-Proto", "https")

	req.Header.Set("X-Request-Id", "evil\r\nInjected: 1")
	req.Header.Set("X-Keep", "kept")

	rec := doPassthrough(t, srv, req)

	require.Equal(t, http.StatusOK, rec.Code)

	_, _, _, headers, _ := cap.get()
	require.Equal(t, gateway.PhaseDecode, headers.Get(reqcommon.EPPProfileHeaderKey))

	requestID := headers.Get(reqcommon.RequestIDHeaderKey)
	require.NotEmpty(t, requestID)
	require.NotContains(t, requestID, "evil")

	require.Equal(t, "for=10.0.0.1;proto=https;host=api.example.com", headers.Get("Forwarded"))
	require.Equal(t, "10.0.0.1", headers.Get("X-Forwarded-For"))
	require.Equal(t, "api.example.com", headers.Get("X-Forwarded-Host"))
	require.Equal(t, "https", headers.Get("X-Forwarded-Proto"))

	require.Empty(t, headers.Values("X-Hop-Only"))
	require.Equal(t, "kept", headers.Get("X-Keep"))
}

func TestPassthrough_ConnectionHeaderDropsNominatedForwardingHeadersAndKeepsValidRequestID(t *testing.T) {
	upstream, cap := newCapturingUpstream(t, http.StatusOK, `{"data":[]}`)
	srv := newTestServerWithGateway(nil, upstream.URL)

	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)

	req.Header.Set("Connection", "forwarded, x-forwarded-for, x-forwarded-host, x-forwarded-proto, x-llm-d-epp-profile, x-request-id")
	req.Header.Set("Forwarded", "for=10.0.0.1;proto=https")
	req.Header.Set("X-Forwarded-For", "10.0.0.1")
	req.Header.Set("X-Forwarded-Host", "api.example.com")
	req.Header.Set("X-Forwarded-Proto", "https")
	req.Header.Set("X-Request-Id", "req-valid-123")
	req.Header.Set("X-Keep", "kept")

	rec := doPassthrough(t, srv, req)

	require.Equal(t, http.StatusOK, rec.Code)

	_, _, _, headers, _ := cap.get()

	require.Equal(t, gateway.PhaseDecode, headers.Get(reqcommon.EPPProfileHeaderKey))
	require.Equal(t, "req-valid-123", headers.Get(reqcommon.RequestIDHeaderKey))

	for _, dropped := range []string{
		"Forwarded",
		"X-Forwarded-For",
		"X-Forwarded-Host",
		"X-Forwarded-Proto",
	} {
		require.Empty(t, headers.Values(dropped))
	}

	require.Equal(t, "kept", headers.Get("X-Keep"))
}

func TestPassthrough_DataParallelRank(t *testing.T) {
	gwURL, err := url.Parse(stubGatewayURL)
	require.NoError(t, err)
	for _, tc := range []struct {
		name                string
		markUnsanitizedBody bool
		contentType         string
		want                string
	}{
		{"http", true, reqcommon.ContentTypeJSON, ""},
		{"trusted_http", false, reqcommon.ContentTypeJSON, "3"},
		{"grpc", true, grpcframe.MediaType, "3"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathEmbeddings, nil)
			req.Header.Set(reqcommon.HeaderContentType, tc.contentType)
			req.Header.Set(routing.DataParallelRankHeader, "3")
			out := req.Clone(t.Context())
			proxy := newPassthroughProxy(logr.Discard(), gwURL, http.DefaultTransport, "req-1", req.Method, req.URL.Path, tc.markUnsanitizedBody)
			proxy.Rewrite(&httputil.ProxyRequest{In: req, Out: out})
			require.Equal(t, tc.want, out.Header.Get(routing.DataParallelRankHeader))
		})
	}
}

// With RealIP, the client's X-Forwarded-For replaces the peer address, so the
// passthrough adds no hop. Without it, the passthrough appends the TCP peer.
func TestPassthrough_RealIPOption(t *testing.T) {
	tests := []struct {
		name    string
		opts    []Option
		wantXFF string
	}{
		{name: "default_trusts_forwarded_headers", wantXFF: "10.0.0.1"},
		{name: "enabled", opts: []Option{WithRealIP(true)}, wantXFF: "10.0.0.1"},
		{name: "disabled_appends_peer", opts: []Option{WithRealIP(false)}, wantXFF: "10.0.0.1, 192.0.2.1"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstream, cap := newCapturingUpstream(t, http.StatusOK, `{"data":[]}`)
			p := pipeline.New([]pipeline.Step{stubStep{name: "stub"}})
			srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(&http.Transport{}, upstream.URL), tt.opts...)
			require.NoError(t, err)

			req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
			req.Header.Set("X-Forwarded-For", "10.0.0.1")
			rec := doPassthrough(t, srv, req)

			require.Equal(t, http.StatusOK, rec.Code)
			_, _, _, headers, _ := cap.get()
			require.Equal(t, tt.wantXFF, headers.Get("X-Forwarded-For"))
		})
	}
}

// An HTTP path with an encoded separator is answered with a redirect to the
// decoded, cleaned path and never reaches the gateway.
func TestPassthrough_RedirectsEncodedSeparators(t *testing.T) {
	tests := []struct {
		name         string
		path         string
		wantLocation string
	}{
		{name: "encoded_slash", path: "/v1/videos/example%2Fcontent", wantLocation: "/v1/videos/example/content"},
		{name: "lowercase_encoded_slash", path: "/v1%2fmodels", wantLocation: "/v1/models"},
		{name: "encoded_backslash", path: "/v1/videos/example%5Ccontent", wantLocation: "/v1/videos/example/content"},
		{name: "query_kept", path: "/v1%2Fmodels?limit=1", wantLocation: "/v1/models?limit=1"},
		{name: "dot_segments_resolved", path: "/v1/models/..%2F..%2Fadmin", wantLocation: "/admin"},
		{name: "no_open_redirect_single_encoded_slash", path: "/%2Fevil.example/x", wantLocation: "/evil.example/x"},
		{name: "no_open_redirect", path: "/%2F%2Fevil.example/x", wantLocation: "/evil.example/x"},
		{name: "trailing_slash_kept", path: "/v1%2Fmodels/", wantLocation: "/v1/models/"},
		{name: "literal_backslash", path: `/v1\models`, wantLocation: "/v1/models"},
		{name: "no_open_redirect_single_encoded_backslash", path: "/%5Cevil.example/x", wantLocation: "/evil.example/x"},
		{name: "no_open_redirect_single_literal_backslash", path: `/\evil.example/x`, wantLocation: "/evil.example/x"},
		{name: "encoded_backslash_no_open_redirect", path: "/%5C%5Cevil.example/x", wantLocation: "/evil.example/x"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstream, capture := newCapturingUpstream(t, http.StatusOK, "")
			srv := newTestServerWithGateway(nil, upstream.URL)
			req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader("{}"))
			req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
			rec := doPassthrough(t, srv, req)

			require.Equal(t, http.StatusTemporaryRedirect, rec.Code)
			require.Equal(t, tt.wantLocation, rec.Header().Get("Location"))
			_, gotPath, _, _, _ := capture.get()
			require.Empty(t, gotPath)
		})
	}
}

// gRPC clients do not follow redirects, so a gRPC path with an encoded
// separator is not redirected, and the method allowlist rejects it even when
// the decoded path is a listed method.
func TestPassthrough_GRPCEncodedSeparatorIsDenied(t *testing.T) {
	for _, tt := range []struct {
		name string
		path string
	}{
		{name: "unlisted_method", path: "/vllm.Control%2FShutdown"},
		{name: "listed_method", path: "/grpc.health.v1.Health%2FCheck"},
		{name: "listed_method_literal_backslash", path: `/grpc.health.v1.Health\Check`},
	} {
		t.Run(tt.name, func(t *testing.T) {
			upstream, capture := newCapturingUpstream(t, http.StatusOK, "")
			srv := newTestServerWithGateway(nil, upstream.URL)
			req := httptest.NewRequest(http.MethodPost, tt.path, strings.NewReader("\x00\x00\x00\x00\x00"))
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			rec := doPassthrough(t, srv, req)

			require.Equal(t, http.StatusOK, rec.Code)
			require.Empty(t, rec.Header().Get("Location"))
			require.Equal(t, "7", rec.Header().Get(grpcframe.HeaderStatus))
			method, _, _, _, _ := capture.get()
			require.Empty(t, method, "the gateway must not see the request")
		})
	}
}

func TestPassthrough_LiteralHTTPAllowedPaths(t *testing.T) {
	allowed := []string{
		"/v1/items(42)",
		"/v1/run!",
		"/v1/it's",
		"/v1/normal",
		"/v1/m:a",
		"/v1/m+v",
		"/v1/m$1",
		"/v1/abc@x",
		"/v1/abc&d",
	}

	tests := []struct {
		name           string
		method         string // empty means GET
		gatewayPrefix  string
		target         string
		wantStatus     int
		wantHits       int
		wantRequestURI string
	}{
		{name: "parentheses", target: "/v1/items(42)", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/items(42)"},
		{name: "parentheses_with_query", target: "/v1/items(42)?a=1", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/items(42)?a=1"},
		{name: "parentheses_with_gateway_prefix", gatewayPrefix: "/llm", target: "/v1/items(42)", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/llm/v1/items(42)"},
		{name: "parentheses_double_slash", target: "/v1//items(42)", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/items(42)"},
		{name: "exclamation", target: "/v1/run!", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/run!"},
		{name: "exclamation_dot_segment", target: "/v1/./run!", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/run!"},
		{name: "punctuation_removed_by_dot_segment", target: "/v1/!/../normal", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/normal"},
		{name: "apostrophe", target: "/v1/it's", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/it's"},
		{name: "plain_literal", target: "/v1/normal", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/normal"},
		{name: "colon_literal", target: "/v1/m:a", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/m:a"},
		{name: "plus_literal", target: "/v1/m+v", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/m+v"},
		{name: "dollar_literal", target: "/v1/m$1", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/m$1"},
		{name: "at_literal", target: "/v1/abc@x", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/abc@x"},
		{name: "ampersand_literal", target: "/v1/abc&d", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/abc&d"},
		{name: "responses_render_slash", method: http.MethodPost, target: "/v1/responses/render/", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/responses/render/"},
		{name: "responses_compact_slash", method: http.MethodPost, target: "/v1/responses/compact/", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/responses/compact/"},
		{name: "responses_input_tokens_slash", method: http.MethodPost, target: "/v1/responses/input_tokens/", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/responses/input_tokens/"},
		{name: "responses_id_slash_rejected", method: http.MethodPost, target: "/v1/responses/resp-1/", wantStatus: http.StatusForbidden, wantHits: 0},
		{name: "percent_encoded_unreserved_normalized", target: "/v1/mod%65ls", wantStatus: http.StatusOK, wantHits: 1, wantRequestURI: "/v1/models"},
		{name: "percent_encoded_parentheses_rejected", target: "/v1/items%2842%29", wantStatus: http.StatusForbidden, wantHits: 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstream, capture := newCapturingUpstream(t, http.StatusOK, "")

			gw := gateway.NewWithTransport(&http.Transport{}, upstream.URL+tt.gatewayPrefix)
			srv, err := New(config.ServerConfig{HTTPAllowedPaths: allowed}, pipeline.New([]pipeline.Step{stubStep{name: "decode"}}), gw)
			require.NoError(t, err)

			frontend := httptest.NewServer(srv.httpServer.Handler)
			t.Cleanup(frontend.Close)

			req, err := http.NewRequestWithContext(t.Context(), cmp.Or(tt.method, http.MethodGet), frontend.URL+tt.target, nil)
			require.NoError(t, err)
			client := frontend.Client()
			client.CheckRedirect = reqcommon.RejectRedirect
			resp, err := client.Do(req)
			require.NoError(t, err)
			t.Cleanup(func() { _ = resp.Body.Close() })
			_, err = io.ReadAll(resp.Body)
			require.NoError(t, err)

			hits, _, gotURI, _ := capture.lastRequest()
			require.Equal(t, tt.wantStatus, resp.StatusCode)
			require.Equal(t, tt.wantHits, hits)
			require.Equal(t, tt.wantRequestURI, gotURI)
		})
	}
}

func TestPassthrough_RedirectsEncodedSeparatorPOST(t *testing.T) {
	const (
		payload      = `{"input":"hi"}`
		target       = "/v1%2fembeddings?x=1"
		wantLocation = "/v1/embeddings?x=1"
	)

	t.Run("replayable_body", func(t *testing.T) {
		upstream, capture := newCapturingUpstream(t, http.StatusOK, "")
		srv := newTestServerWithGateway(nil, upstream.URL)
		frontend := httptest.NewServer(srv.httpServer.Handler)
		t.Cleanup(frontend.Close)

		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, frontend.URL+target, strings.NewReader(payload))
		require.NoError(t, err)
		req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)

		resp, err := frontend.Client().Do(req)
		require.NoError(t, err)
		t.Cleanup(func() { _ = resp.Body.Close() })
		_, err = io.ReadAll(resp.Body)
		require.NoError(t, err)

		require.Equal(t, http.StatusOK, resp.StatusCode)
		require.NotNil(t, resp.Request.Response)
		require.Equal(t, http.StatusTemporaryRedirect, resp.Request.Response.StatusCode)
		require.Equal(t, wantLocation, resp.Request.Response.Header.Get("Location"))
		hits, method, gotURI, gotBody := capture.lastRequest()
		require.Equal(t, 1, hits)
		require.Equal(t, http.MethodPost, method)
		require.Equal(t, wantLocation, gotURI)
		require.Equal(t, payload, string(gotBody))
	})

	t.Run("non_replayable_body", func(t *testing.T) {
		upstream, capture := newCapturingUpstream(t, http.StatusOK, "")
		srv := newTestServerWithGateway(nil, upstream.URL)
		frontend := httptest.NewServer(srv.httpServer.Handler)
		t.Cleanup(frontend.Close)

		body := io.NopCloser(strings.NewReader(payload))
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, frontend.URL+target, body)
		require.NoError(t, err)
		req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)

		resp, err := frontend.Client().Do(req)
		require.NoError(t, err)
		t.Cleanup(func() { _ = resp.Body.Close() })
		_, err = io.ReadAll(resp.Body)
		require.NoError(t, err)

		// Go returns the 307 without an error when GetBody is nil.
		require.Equal(t, http.StatusTemporaryRedirect, resp.StatusCode)
		require.Equal(t, wantLocation, resp.Header.Get("Location"))
		hits, _, _, _ := capture.lastRequest()
		require.Zero(t, hits)
	})
}

func TestCleanPassthroughPath(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   string
		want string
	}{
		{name: "empty", in: "", want: ""},
		{name: "root", in: "/", want: "/"},
		{name: "double_root", in: "//", want: "/"},
		{name: "clean", in: "/v1/models", want: "/v1/models"},
		{name: "clean_trailing_slash", in: "/v1/models/", want: "/v1/models/"},
		{name: "double_slash_trailing", in: "/v1//models/", want: "/v1/models/"},
		{name: "dot_segment_trailing", in: "/v1/./models/", want: "/v1/models/"},
		{name: "double_trailing_slash", in: "/v1/models//", want: "/v1/models/"},
		{name: "relative", in: "v1/models/", want: "v1/models/"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, cleanPassthroughPath(tc.in))
		})
	}

	for _, tc := range []struct {
		name string
		in   string
	}{
		{name: "zero_allocs_clean_path", in: "/v1/models"},
		{name: "zero_allocs_clean_trailing_slash", in: "/v1/models/"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			require.Zero(t, testing.AllocsPerRun(100, func() {
				benchCleanedPath = cleanPassthroughPath(tc.in)
			}))
		})
	}
}

var benchCleanedPath string

func BenchmarkCleanPassthroughPath(b *testing.B) {
	for _, tc := range []struct {
		name string
		in   string
	}{
		{name: "no_trailing_slash", in: "/v1/models"},
		{name: "trailing_slash", in: "/v1/models/"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				benchCleanedPath = cleanPassthroughPath(tc.in)
			}
			if benchCleanedPath != tc.in {
				b.Fatalf("got %q want %q", benchCleanedPath, tc.in)
			}
		})
	}
}

// A path below a known API path answers the coordinator's own errors in that
// API's envelope, and an empty 5xx from the gateway there becomes a 502. A path
// that shares only a prefix, without a "/" boundary, keeps the bare status.
func TestPassthrough_ErrorsBelowAPIPathUseItsEnvelope(t *testing.T) {
	const (
		anthropic502 = `{"type":"error","error":{"type":"api_error","message":"internal error (request_id: req-1)"}}`
		anthropic413 = `{"type":"error","error":{"type":"request_too_large","message":"request body too large"}}`
		openAI502    = `{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`
		openAI413    = `{"error":{"message":"request body too large","type":"invalid_request_error","code":413}}`
	)
	transportErr := gateway.NewWithRoundTripper(passthroughRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Body != nil {
			_ = r.Body.Close()
		}
		return nil, errors.New("connection refused")
	}), "http://gateway.invalid")
	discard := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(discard.Close)
	tooLarge := gateway.NewWithTransport(&http.Transport{}, discard.URL)
	empty500Server, _ := newCapturingUpstream(t, http.StatusInternalServerError, "")
	empty500 := gateway.NewWithTransport(&http.Transport{}, empty500Server.URL)
	empty503Server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Retry-After", "30")
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	t.Cleanup(empty503Server.Close)
	empty503 := gateway.NewWithTransport(&http.Transport{}, empty503Server.URL)
	// A custom transport need not set Response.Request.
	empty503NoRequest := gateway.NewWithRoundTripper(passthroughRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Body != nil {
			_ = r.Body.Close()
		}
		return &http.Response{StatusCode: http.StatusServiceUnavailable, Header: http.Header{"Retry-After": {"30"}}, Body: http.NoBody}, nil
	}), "http://gateway.invalid")
	largeBody := strings.Repeat("x", config.BytesPerMB+1)

	for _, tc := range []struct {
		name           string
		method         string
		path           string
		gw             *gateway.Client
		body           string
		wantStatus     int
		wantBody       string
		wantRetryAfter string
	}{
		{name: "messages_count_tokens_transport_error", method: http.MethodPost, path: "/v1/messages/count_tokens", gw: transportErr, body: `{}`, wantStatus: http.StatusBadGateway, wantBody: anthropic502},
		{name: "messages_count_tokens_body_too_large", method: http.MethodPost, path: "/v1/messages/count_tokens", gw: tooLarge, body: largeBody, wantStatus: http.StatusRequestEntityTooLarge, wantBody: anthropic413},
		{name: "messages_count_tokens_empty_upstream_500", method: http.MethodPost, path: "/v1/messages/count_tokens", gw: empty500, body: `{}`, wantStatus: http.StatusBadGateway, wantBody: anthropic502},
		{name: "messages_batch_transport_error", method: http.MethodPost, path: "/v1/messages/batches/abc", gw: transportErr, body: `{}`, wantStatus: http.StatusBadGateway, wantBody: anthropic502},
		{name: "messages_subpath_naming_another_api_transport_error", method: http.MethodPost, path: "/v1/messages/custom/v1/responses", gw: transportErr, body: `{}`, wantStatus: http.StatusBadGateway, wantBody: anthropic502},
		{name: "responses_compact_transport_error", method: http.MethodPost, path: "/v1/responses/compact", gw: transportErr, body: `{}`, wantStatus: http.StatusBadGateway, wantBody: openAI502},
		{name: "responses_compact_body_too_large", method: http.MethodPost, path: "/v1/responses/compact", gw: tooLarge, body: largeBody, wantStatus: http.StatusRequestEntityTooLarge, wantBody: openAI413},
		{name: "models_subpath_head_empty_upstream_503", method: http.MethodHead, path: "/v1/models/abc", gw: empty503, wantStatus: http.StatusServiceUnavailable, wantRetryAfter: "30"},
		{name: "models_subpath_head_empty_503_without_response_request", method: http.MethodHead, path: "/v1/models/abc", gw: empty503NoRequest, wantStatus: http.StatusServiceUnavailable, wantRetryAfter: "30"},
		{name: "models_subpath_get_empty_503_without_response_request", method: http.MethodGet, path: "/v1/models/abc", gw: empty503NoRequest, wantStatus: http.StatusBadGateway, wantBody: openAI502},
		{name: "messages_prefix_without_boundary_transport_error", method: http.MethodPost, path: "/v1/messagesX", gw: transportErr, body: `{}`, wantStatus: http.StatusBadGateway},
		{name: "messages_prefix_without_boundary_empty_upstream_500", method: http.MethodPost, path: "/v1/messagesX", gw: empty500, body: `{}`, wantStatus: http.StatusInternalServerError},
		{name: "models_prefix_without_boundary_body_too_large", method: http.MethodPost, path: "/v1/models-extra", gw: tooLarge, body: largeBody, wantStatus: http.StatusRequestEntityTooLarge},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// The prefix-only and nested paths are not built-in client routes;
			// allow them so the request reaches the proxy instead of the 403.
			cfg := config.ServerConfig{MaxRequestBodySize: 1, HTTPAllowedPaths: []string{"/v1/messagesX", "/v1/models-extra", "/v1/messages/custom/v1/responses"}}
			srv, err := New(cfg, pipeline.New([]pipeline.Step{stubStep{name: "stub"}}), tc.gw)
			require.NoError(t, err)
			req := httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body))
			req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")

			rec := doPassthrough(t, srv, req)

			require.Equal(t, tc.wantStatus, rec.Code)
			require.Equal(t, tc.wantRetryAfter, rec.Header().Get("Retry-After"))
			if tc.wantBody == "" {
				require.Empty(t, rec.Body.String())
				require.Empty(t, rec.Header().Get(reqcommon.HeaderContentType))
				return
			}
			require.Equal(t, reqcommon.ContentTypeJSON, rec.Header().Get(reqcommon.HeaderContentType))
			require.JSONEq(t, tc.wantBody, rec.Body.String())
		})
	}
}
