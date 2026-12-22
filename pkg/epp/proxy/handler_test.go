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
	"encoding/base64"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"testing/iotest"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/protoadapt"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

func newEngineWithGRPCMethods(t *testing.T, d *director, cfg engine.Config, grpcMethods ...string) *engine.Engine {
	t.Helper()
	r := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), passthrough.NewPassthroughParser()}, logr.Discard())
	methods, err := reqcommon.NewGRPCMethodAllowlist(grpcMethods)
	require.NoError(t, err)
	r.SetGRPCMethodAllowlist(methods)
	paths, err := reqcommon.NewHTTPPathAllowlist([]string{opaquePath, wsPath})
	require.NoError(t, err)
	r.SetHTTPPathAllowlist(paths)
	deps := engine.Dependencies{
		Config:         cfg,
		Director:       d,
		ParserRegistry: r,
		Responders:     []fwkrh.Responder{modelsResponder{}},
	}
	if d.evictions != nil {
		deps.EvictionLookup = d.evictions
	}
	return engine.NewWithDependencies(deps)
}

func encodeStatusDetailsBin(t *testing.T, code codes.Code, msg string, detail proto.Message) string {
	t.Helper()
	st, err := status.New(code, msg).WithDetails(protoadapt.MessageV1Of(detail))
	require.NoError(t, err)
	raw, err := proto.Marshal(st.Proto())
	require.NoError(t, err)
	return base64.RawStdEncoding.EncodeToString(raw)
}

func TestHandler_HealthAndReadiness(t *testing.T) {
	t.Parallel()
	var ready atomic.Bool
	d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: &countingTransport{}})
	h := NewHandler(rt, HandlerConfig{
		Logger: logr.Discard(),
		ReadinessCheck: func() error {
			if !ready.Load() {
				return errors.New("not synced")
			}
			return nil
		},
	})

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	assert.Equal(t, http.StatusOK, rec.Code)
	assert.Equal(t, "ok", rec.Body.String())

	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	assert.Equal(t, http.StatusServiceUnavailable, rec.Code)
	assert.Equal(t, "not ready", rec.Body.String())

	ready.Store(true)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	assert.Equal(t, http.StatusOK, rec.Code)
	assert.Equal(t, "ok", rec.Body.String())

	// Standalone HealthHandler and ReadyHandler work when built-in routes are disabled.
	disabled := NewHandler(rt, HandlerConfig{
		Logger:             logr.Discard(),
		DisableProbeRoutes: true,
		ReadinessCheck:     func() error { return errors.New("draining") },
	})
	rec = httptest.NewRecorder()
	disabled.HealthHandler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	assert.Equal(t, http.StatusOK, rec.Code)

	rec = httptest.NewRecorder()
	disabled.ReadyHandler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	assert.Equal(t, http.StatusServiceUnavailable, rec.Code)
}

func TestHandler_DefaultReadinessUsesEngine(t *testing.T) {
	t.Parallel()
	d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
	// Engine constructed without a datastore reports not ready.
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: &countingTransport{}})
	h := NewHandler(rt, HandlerConfig{Logger: logr.Discard()})

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
	assert.Equal(t, http.StatusServiceUnavailable, rec.Code)
}

func TestHandler_HTTPJSONAndSSEStreaming(t *testing.T) {
	t.Parallel()
	chunk1Sent := make(chan struct{})
	sendChunk2 := make(chan struct{})

	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(reqcommon.PeerTopologyHeaderKey, "host=node1,rack=r2")
		w.Header().Set(reqcommon.DisaggregatedRevisionHeaderKey, "rev-1")
		w.Header().Set("X-Pod-Header", "visible")
		if strings.Contains(r.URL.RawQuery, "stream=true") {
			w.Header().Set(reqcommon.HeaderContentType, reqcommon.MediaTypeEventStream)
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
			w.(http.Flusher).Flush()
			close(chunk1Sent)
			<-sendChunk2
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			w.(http.Flusher).Flush()
			return
		}
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		_, _ = io.WriteString(w, `{"model":"m","choices":[]}`)
	}))
	t.Cleanup(pod.Close)

	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{EnableRequestIDResponseHeader: true}), Config{})
	srv := httptest.NewServer(NewHandler(rt, HandlerConfig{Logger: logr.Discard()}))
	t.Cleanup(srv.Close)

	// Non-streaming JSON request.
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+chatPath, bytes.NewReader(chatBody))
	require.NoError(t, err)
	req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	req.Header.Set(reqcommon.RequestIDHeaderKey, "req-json-1")
	resp, err := srv.Client().Do(req)
	require.NoError(t, err)
	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	assert.Equal(t, http.StatusOK, resp.StatusCode)
	assert.JSONEq(t, `{"model":"m","choices":[]}`, string(body))
	assert.Equal(t, "visible", resp.Header.Get("X-Pod-Header"))
	assert.Equal(t, "rev-1", resp.Header.Get(reqcommon.DisaggregatedRevisionHeaderKey))
	assert.Equal(t, "req-json-1", resp.Header.Get(reqcommon.RequestIDHeaderKey))
	assert.Empty(t, resp.Header.Get(reqcommon.PeerTopologyHeaderKey))

	// Streaming SSE request: first chunk must arrive before the pod writes the second chunk.
	streamReq, err := http.NewRequestWithContext(t.Context(), http.MethodPost, srv.URL+chatPath+"?stream=true", bytes.NewReader(chatBody))
	require.NoError(t, err)
	streamReq.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	streamResp, err := srv.Client().Do(streamReq)
	require.NoError(t, err)
	defer func() { _ = streamResp.Body.Close() }()

	assert.Equal(t, http.StatusOK, streamResp.StatusCode)
	assert.Equal(t, reqcommon.MediaTypeEventStream, streamResp.Header.Get(reqcommon.HeaderContentType))
	assert.Empty(t, streamResp.Header.Get(reqcommon.PeerTopologyHeaderKey))

	<-chunk1Sent
	reader := bufio.NewReader(streamResp.Body)
	line1, err := reader.ReadString('\n')
	require.NoError(t, err)
	assert.Equal(t, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n", line1)

	close(sendChunk2)
	rest, err := io.ReadAll(reader)
	require.NoError(t, err)
	assert.Equal(t, "\ndata: [DONE]\n\n", string(rest))
}

func TestHandler_UntrustedHeaderScrubbing(t *testing.T) {
	t.Parallel()
	var podHeaders http.Header
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		podHeaders = r.Header.Clone()
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		_, _ = io.WriteString(w, `{"model":"m","choices":[]}`)
	}))
	t.Cleanup(pod.Close)

	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{TrustToken: trustToken})
	h := NewHandler(rt, HandlerConfig{
		Logger:        logr.Discard(),
		ProfileHeader: "decode",
	})

	req := httptest.NewRequest(http.MethodPost, chatPath, bytes.NewReader(chatBody))
	req.RemoteAddr = "198.51.100.7:43210"
	req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)
	req.Header.Set(reqcommon.TrustedRoutingAuthHeaderKey, "v1=0.forged")
	req.Header.Set(reqcommon.DisaggregatedRevisionHeaderKey, "forged-rev")
	req.Header.Set(reqcommon.RenderFingerprintHeaderKey, "forged-fp")
	req.Header.Set(reqcommon.EPPProfileHeaderKey, "prefill")
	req.Header.Set(reqcommon.UnsanitizedBodyHeaderKey, "false")
	req.Header.Set(reqcommon.PeerTopologyHeaderKey, "host=evil")
	req.Header.Set(reqcommon.RevisionDecisionIDHeaderKey, "forged-decision")
	req.Header.Set(routing.EndpointPinHeader, "10.9.9.9:8000")
	req.Header.Set(routing.PreferHeader, routing.PreferIfAvailable)
	req.Header.Set(routing.DataParallelRankHeader, "3")
	req.Header.Set(reqcommon.RequestIDHeaderKey, "bad\r\nid")
	req.Header.Set("Connection", "x-request-id, x-llm-d-epp-profile, x-llm-d-unsanitized-body, x-hop-only")
	req.Header.Set("X-Hop-Only", "drop")
	req.Header.Set("X-Forwarded-For", "10.0.0.1")
	req.Header.Set("X-Keep", "kept")

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	d.mu.Lock()
	seen := d.headers
	trusted := d.trusted
	d.mu.Unlock()

	// Forged TrustToken was scrubbed before RoundTripper checked it.
	assert.False(t, trusted)
	assert.Equal(t, "decode", seen[reqcommon.EPPProfileHeaderKey])
	assert.Equal(t, "true", seen[reqcommon.UnsanitizedBodyHeaderKey])
	assert.True(t, reqcommon.ValidRequestID(seen[reqcommon.RequestIDHeaderKey]))
	assert.NotEqual(t, "bad\r\nid", seen[reqcommon.RequestIDHeaderKey])
	assert.Equal(t, "10.0.0.1, 198.51.100.7", seen["x-forwarded-for"])
	assert.Equal(t, "kept", seen["x-keep"])

	for _, stripped := range []string{
		reqcommon.TrustedCallerAuthHeaderKey,
		reqcommon.TrustedRoutingAuthHeaderKey,
		reqcommon.DisaggregatedRevisionHeaderKey,
		reqcommon.RenderFingerprintHeaderKey,
		reqcommon.PeerTopologyHeaderKey,
		reqcommon.RevisionDecisionIDHeaderKey,
		routing.EndpointPinHeader,
		routing.PreferHeader,
		routing.DataParallelRankHeader,
		"x-hop-only",
	} {
		assert.NotContains(t, seen, stripped, "header %s must not reach engine", stripped)
		assert.Empty(t, podHeaders.Values(stripped), "header %s must not reach pod", stripped)
	}
}

func TestHandler_ProfileHeaderOptionalAndTrustClientIP(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name          string
		profileHeader string
		trustClientIP bool
		wantProfile   string
		wantXFF       string
	}{
		{
			name:          "empty_profile_and_untrusted_ip",
			profileHeader: "",
			trustClientIP: false,
			wantProfile:   "",
			wantXFF:       "10.0.0.1, 192.0.2.1",
		},
		{
			name:          "custom_profile_and_trusted_ip",
			profileHeader: "decode",
			trustClientIP: true,
			wantProfile:   "decode",
			wantXFF:       "10.0.0.1",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				_, _ = io.WriteString(w, `{}`)
			}))
			t.Cleanup(pod.Close)

			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
			h := NewHandler(rt, HandlerConfig{
				Logger:        logr.Discard(),
				ProfileHeader: tc.profileHeader,
				TrustClientIP: tc.trustClientIP,
			})

			req := httptest.NewRequest(http.MethodPost, chatPath, bytes.NewReader(chatBody))
			req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
			req.Header.Set(reqcommon.EPPProfileHeaderKey, "forged-profile")
			req.Header.Set("X-Forwarded-For", "10.0.0.1")

			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			require.Equal(t, http.StatusOK, rec.Code)

			d.mu.Lock()
			seen := d.headers
			d.mu.Unlock()
			assert.Equal(t, tc.wantProfile, seen[reqcommon.EPPProfileHeaderKey])
			assert.Equal(t, tc.wantXFF, seen["x-forwarded-for"])
		})
	}
}

func TestHandler_DataParallelRankPreservedForGRPC(t *testing.T) {
	t.Parallel()
	var gotRank string
	pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotRank = r.Header.Get(routing.DataParallelRankHeader)
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		w.Header().Set(grpcframe.HeaderStatus, grpcframe.StatusOK)
		w.WriteHeader(http.StatusOK)
	}))

	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})
	h := NewHandler(rt, HandlerConfig{Logger: logr.Discard()})

	req := httptest.NewRequest(http.MethodPost, grpcPath, bytes.NewReader([]byte{0, 0, 0, 0, 1, 'x'}))
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	req.Header.Set("TE", "trailers")
	req.Header.Set(routing.DataParallelRankHeader, "3")

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	assert.Equal(t, "3", gotRank)
}

func TestHandler_EncodedPathSeparatorRejected(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name         string
		path         string
		wantLocation string
	}{
		{name: "encoded_slash", path: "/v1%2Fchat/completions", wantLocation: "/v1/chat/completions"},
		{name: "lowercase_encoded_slash", path: "/v1%2fmodels", wantLocation: "/v1/models"},
		{name: "encoded_backslash", path: "/v1/videos/example%5Ccontent", wantLocation: "/v1/videos/example/content"},
		{name: "literal_backslash", path: `/v1\models`, wantLocation: "/v1/models"},
		{name: "query_preserved", path: "/v1%2Fmodels?limit=1", wantLocation: "/v1/models?limit=1"},
		{name: "no_open_redirect", path: "/%2F%2Fevil.example/x", wantLocation: "/evil.example/x"},
		{name: "dot_segments_resolved", path: "/v1/models/..%2F..%2Fadmin", wantLocation: "/admin"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
			pods := &countingTransport{}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: pods})
			h := NewHandler(rt, HandlerConfig{Logger: logr.Discard()})

			req := httptest.NewRequest(http.MethodPost, tc.path, bytes.NewReader(chatBody))
			req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)

			assert.Equal(t, http.StatusTemporaryRedirect, rec.Code)
			assert.Equal(t, tc.wantLocation, rec.Header().Get("Location"))
			assert.Zero(t, pods.calls.Load())
		})
	}
}

func TestHandler_GRPCEncodedPathSeparatorDenied(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name string
		path string
	}{
		{name: "encoded_slash", path: "/grpc.health.v1.Health%2FCheck"},
		{name: "literal_backslash", path: `/grpc.health.v1.Health\Check`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
			pods := &countingTransport{}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: pods})
			h := NewHandler(rt, HandlerConfig{Logger: logr.Discard()})

			req := httptest.NewRequest(http.MethodPost, tc.path, bytes.NewReader([]byte{0, 0, 0, 0, 0}))
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)

			assert.Equal(t, http.StatusOK, rec.Code)
			assert.Empty(t, rec.Header().Get("Location"))
			assert.Equal(t, strconv.Itoa(int(codes.PermissionDenied)), rec.Header().Get(grpcframe.HeaderStatus))
			assert.Zero(t, pods.calls.Load())
		})
	}
}

func TestHandler_PathCanonicalizationAndAllowlists(t *testing.T) {
	t.Parallel()
	var gotPath string
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		_, _ = io.Copy(io.Discard, r.Body)
		_, _ = io.WriteString(w, `{}`)
	}))
	t.Cleanup(pod.Close)

	httpList, err := reqcommon.NewHTTPPathAllowlist(nil)
	require.NoError(t, err)
	grpcList, err := reqcommon.NewGRPCMethodAllowlist([]string{grpcPath})
	require.NoError(t, err)

	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
	h := NewHandler(rt, HandlerConfig{
		Logger:             logr.Discard(),
		HTTPAllowedPaths:   &httpList,
		GRPCAllowedMethods: &grpcList,
	})

	// Repeated slashes and dot segments are cleaned before allowlist and pod.
	req := httptest.NewRequest(http.MethodPost, "//v1/./chat/completions", bytes.NewReader(chatBody))
	req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	assert.Equal(t, chatPath, gotPath)

	// Unlisted HTTP path is rejected with 403.
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/admin/secret", nil))
	assert.Equal(t, http.StatusForbidden, rec.Code)

	// Unlisted gRPC method is rejected with PERMISSION_DENIED.
	grpcReq := httptest.NewRequest(http.MethodPost, "/vllm.Control/Shutdown", bytes.NewReader([]byte{0, 0, 0, 0, 0}))
	grpcReq.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, grpcReq)
	assert.Equal(t, http.StatusOK, rec.Code)
	assert.Equal(t, strconv.Itoa(int(codes.PermissionDenied)), rec.Header().Get(grpcframe.HeaderStatus))
}

// TestHandler_LiveH2CGRPC verifies live grpc-go clients over h2c against
// Handler: 50 trailers-only UNAVAILABLE calls (both synthetic RoundTripper
// replies and upstream trailers-only with status details), real trailers after
// frames, and an OK streaming call.
func TestHandler_LiveH2CGRPC(t *testing.T) {
	t.Parallel()
	const method = vllmpb.Inference_Generate_FullMethodName

	t.Run("fifty_trailers_only_unavailable_from_roundtripper", func(t *testing.T) {
		t.Parallel()
		// Unreachable pod triggers RoundTripper's synthetic trailers-only UNAVAILABLE.
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		deadAddr := ln.Addr().String()
		require.NoError(t, ln.Close())

		d := &director{pod: podEndpoint(t, deadAddr)}
		rt := NewRoundTripper(newEngineWithGRPCMethods(t, d, engine.Config{}, method), Config{PodTransport: h2cTransport(t)})
		srv := grpctest.NewH2CServer(t, NewHandler(rt, HandlerConfig{Logger: logr.Discard()}))
		conn := grpctest.Dial(t, srv.Listener.Addr().String())

		const total = 50
		var unavailableCount, internalCount int
		for range total {
			stream, err := conn.NewStream(t.Context(), &grpc.StreamDesc{ServerStreams: true}, method)
			require.NoError(t, err)
			require.NoError(t, stream.SendMsg(&vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}}))
			require.NoError(t, stream.CloseSend())

			err = stream.RecvMsg(&vllmpb.GenerateResponse{})
			st, ok := status.FromError(err)
			require.True(t, ok)
			switch st.Code() {
			case codes.Unavailable:
				unavailableCount++
			case codes.Internal:
				internalCount++
			}
		}
		assert.Equal(t, total, unavailableCount)
		assert.Zero(t, internalCount)
	})

	t.Run("fifty_trailers_only_unavailable_from_upstream_with_details", func(t *testing.T) {
		t.Parallel()
		encodedDetails := encodeStatusDetailsBin(t, codes.Unavailable, "worker unavailable", &vllmpb.TokenIds{Ids: []uint32{503}})
		pod := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.Header().Set(grpcframe.HeaderStatus, strconv.Itoa(int(codes.Unavailable)))
			w.Header().Set(grpcframe.HeaderMessage, grpcframe.EncodeStatusMessage("worker unavailable"))
			w.Header().Set(grpcframe.HeaderStatusDetailsBin, encodedDetails)
			w.Header().Set("X-Custom-Meta", "kept")
			w.Header().Set(reqcommon.PeerTopologyHeaderKey, "host=secret")
			w.WriteHeader(http.StatusOK)
		}))

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		rt := NewRoundTripper(newEngineWithGRPCMethods(t, d, engine.Config{}, method), Config{PodTransport: h2cTransport(t)})
		srv := grpctest.NewH2CServer(t, NewHandler(rt, HandlerConfig{Logger: logr.Discard()}))
		conn := grpctest.Dial(t, srv.Listener.Addr().String())

		const total = 50
		var unavailableCount, internalCount int
		for range total {
			stream, err := conn.NewStream(t.Context(), &grpc.StreamDesc{ServerStreams: true}, method)
			require.NoError(t, err)
			require.NoError(t, stream.SendMsg(&vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}}))
			require.NoError(t, stream.CloseSend())

			hdr, err := stream.Header()
			require.NoError(t, err)
			assert.Empty(t, hdr)

			err = stream.RecvMsg(&vllmpb.GenerateResponse{})
			st, ok := status.FromError(err)
			require.True(t, ok)
			switch st.Code() {
			case codes.Unavailable:
				unavailableCount++
			case codes.Internal:
				internalCount++
			}
			assert.Equal(t, "worker unavailable", st.Message())
			assert.Equal(t, []string{"kept"}, stream.Trailer().Get("x-custom-meta"))
			assert.Empty(t, stream.Trailer().Get(reqcommon.PeerTopologyHeaderKey))

			rawDetails := st.Proto().GetDetails()
			require.Len(t, rawDetails, 1)
			var gotDetail vllmpb.TokenIds
			require.NoError(t, rawDetails[0].UnmarshalTo(&gotDetail))
			assert.Equal(t, []uint32{503}, gotDetail.GetIds())
		}
		assert.Equal(t, total, unavailableCount)
		assert.Zero(t, internalCount)
	})

	t.Run("real_trailers_after_frames", func(t *testing.T) {
		t.Parallel()
		pod := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.Header().Set("X-Initial-Meta", "present")
			w.WriteHeader(http.StatusOK)
			frame, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{TokenIds: []uint32{1, 2}},
			})
			if err != nil {
				return
			}
			_, _ = w.Write(frame)
			w.(http.Flusher).Flush()
			grpctest.WriteStatusTrailer(w, codes.ResourceExhausted, "kv cache full")
			w.Header().Set(http.TrailerPrefix+"x-trailer-meta", "tail")
		}))

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		rt := NewRoundTripper(newEngineWithGRPCMethods(t, d, engine.Config{}, method), Config{PodTransport: h2cTransport(t)})
		srv := grpctest.NewH2CServer(t, NewHandler(rt, HandlerConfig{Logger: logr.Discard()}))
		conn := grpctest.Dial(t, srv.Listener.Addr().String())

		stream, err := conn.NewStream(t.Context(), &grpc.StreamDesc{ServerStreams: true}, method)
		require.NoError(t, err)
		require.NoError(t, stream.SendMsg(&vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}}))
		require.NoError(t, stream.CloseSend())

		hdr, err := stream.Header()
		require.NoError(t, err)
		assert.Equal(t, []string{"present"}, hdr.Get("x-initial-meta"))

		var msg vllmpb.GenerateResponse
		require.NoError(t, stream.RecvMsg(&msg))
		assert.Equal(t, []uint32{1, 2}, msg.GetOutputs().GetTokenIds())

		err = stream.RecvMsg(&vllmpb.GenerateResponse{})
		st, ok := status.FromError(err)
		require.True(t, ok)
		assert.Equal(t, codes.ResourceExhausted, st.Code())
		assert.Equal(t, "kv cache full", st.Message())
		assert.Equal(t, []string{"tail"}, stream.Trailer().Get("x-trailer-meta"))
	})

	t.Run("ok_streaming_call", func(t *testing.T) {
		t.Parallel()
		pod := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.WriteHeader(http.StatusOK)
			for _, id := range []uint32{10, 20} {
				frame, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
					Outputs: &vllmpb.SequenceOutput{TokenIds: []uint32{id}},
				})
				if err != nil {
					return
				}
				_, _ = w.Write(frame)
				w.(http.Flusher).Flush()
			}
			grpctest.WriteStatusTrailer(w, codes.OK, "")
		}))

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		rt := NewRoundTripper(newEngineWithGRPCMethods(t, d, engine.Config{}, method), Config{PodTransport: h2cTransport(t)})
		srv := grpctest.NewH2CServer(t, NewHandler(rt, HandlerConfig{Logger: logr.Discard()}))
		conn := grpctest.Dial(t, srv.Listener.Addr().String())

		stream, err := conn.NewStream(t.Context(), &grpc.StreamDesc{ServerStreams: true}, method)
		require.NoError(t, err)
		require.NoError(t, stream.SendMsg(&vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}}))
		require.NoError(t, stream.CloseSend())

		var got []uint32
		for {
			var msg vllmpb.GenerateResponse
			err := stream.RecvMsg(&msg)
			if errors.Is(err, io.EOF) {
				break
			}
			require.NoError(t, err)
			got = append(got, msg.GetOutputs().GetTokenIds()...)
		}
		assert.Equal(t, []uint32{10, 20}, got)
	})

	t.Run("header_status_with_body_moves_to_trailers", func(t *testing.T) {
		t.Parallel()
		// A malformed upstream that sends grpc-status in initial headers AND body
		// bytes still delivers the status as HTTP/2 trailers so grpc-go gets
		// Unavailable instead of Internal.
		pod := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			w.Header().Set(grpcframe.HeaderStatus, strconv.Itoa(int(codes.Unavailable)))
			w.Header().Set(grpcframe.HeaderMessage, grpcframe.EncodeStatusMessage("partial failure"))
			w.WriteHeader(http.StatusOK)
			frame, err := grpcframe.MarshalProto(&vllmpb.GenerateResponse{
				Outputs: &vllmpb.SequenceOutput{TokenIds: []uint32{7}},
			})
			if err != nil {
				return
			}
			_, _ = w.Write(frame)
		}))

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		rt := NewRoundTripper(newEngineWithGRPCMethods(t, d, engine.Config{}, method), Config{PodTransport: h2cTransport(t)})
		srv := grpctest.NewH2CServer(t, NewHandler(rt, HandlerConfig{Logger: logr.Discard()}))
		conn := grpctest.Dial(t, srv.Listener.Addr().String())

		stream, err := conn.NewStream(t.Context(), &grpc.StreamDesc{ServerStreams: true}, method)
		require.NoError(t, err)
		require.NoError(t, stream.SendMsg(&vllmpb.GenerateRequest{Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"}}))
		require.NoError(t, stream.CloseSend())

		var msg vllmpb.GenerateResponse
		require.NoError(t, stream.RecvMsg(&msg))
		assert.Equal(t, []uint32{7}, msg.GetOutputs().GetTokenIds())

		err = stream.RecvMsg(&vllmpb.GenerateResponse{})
		st, ok := status.FromError(err)
		require.True(t, ok)
		assert.Equal(t, codes.Unavailable, st.Code())
		assert.Equal(t, "partial failure", st.Message())
	})
}

func TestHandler_BodyTooLarge(t *testing.T) {
	t.Parallel()
	oversize := bytes.Repeat([]byte("a"), 128)
	tests := []struct {
		name          string
		path          string
		grpc          bool
		unknownLength bool
		handlerCap    int64
		engineCap     int
	}{
		{name: "http_declared_length", path: chatPath, handlerCap: 32},
		{name: "http_unknown_length", path: chatPath, unknownLength: true, handlerCap: 32},
		{name: "http_engine_cap_fallback", path: chatPath, unknownLength: true, engineCap: 32},
		{name: "grpc_declared_length", path: grpcPath, grpc: true, handlerCap: 32},
		{name: "grpc_unknown_length", path: grpcPath, grpc: true, unknownLength: true, handlerCap: 32},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			pod := newH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.WriteHeader(http.StatusOK)
			}))
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{MaxRequestBodySize: tc.engineCap}), Config{PodTransport: h2cTransport(t)})
			h := NewHandler(rt, HandlerConfig{
				Logger:              logr.Discard(),
				MaxRequestBodyBytes: tc.handlerCap,
			})

			var body io.Reader = bytes.NewReader(oversize)
			if tc.unknownLength {
				body = iotest.OneByteReader(bytes.NewReader(oversize))
			}
			req := httptest.NewRequest(http.MethodPost, tc.path, body)
			if tc.unknownLength {
				req.ContentLength = -1
			}
			if tc.grpc {
				req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				req.Header.Set("TE", "trailers")
			} else {
				req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
			}

			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)

			if tc.grpc {
				assert.Equal(t, http.StatusOK, rec.Code)
				assert.Equal(t, strconv.Itoa(int(codes.ResourceExhausted)), rec.Header().Get(grpcframe.HeaderStatus))
				return
			}
			assert.Equal(t, http.StatusRequestEntityTooLarge, rec.Code)
		})
	}
}

func TestHandler_WebSocketUpgrade(t *testing.T) {
	t.Parallel()
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		conn, brw, err := w.(http.Hijacker).Hijack()
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		_, _ = brw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nX-Pod-Upgrade: ok\r\n\r\n")
		_ = brw.Flush()
		line, err := brw.ReadString('\n')
		if err != nil {
			return
		}
		_, _ = brw.WriteString("echo:" + line)
		_ = brw.Flush()
	}))
	t.Cleanup(pod.Close)

	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String()), evictions: eviction.NewEvictionRegistry()}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
	proxySrv := httptest.NewServer(NewHandler(rt, HandlerConfig{Logger: logr.Discard()}))
	t.Cleanup(proxySrv.Close)

	conn, err := net.Dial("tcp", proxySrv.Listener.Addr().String())
	require.NoError(t, err)
	defer func() { _ = conn.Close() }()

	_, err = io.WriteString(conn, "GET "+wsPath+"?model=m HTTP/1.1\r\nHost: "+proxySrv.Listener.Addr().String()+"\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\r\n")
	require.NoError(t, err)

	br := bufio.NewReader(conn)
	resp, err := http.ReadResponse(br, nil)
	require.NoError(t, err)
	assert.Equal(t, http.StatusSwitchingProtocols, resp.StatusCode)
	assert.Equal(t, "websocket", resp.Header.Get("Upgrade"))
	assert.Equal(t, "ok", resp.Header.Get("X-Pod-Upgrade"))

	_, err = io.WriteString(conn, "hello\n")
	require.NoError(t, err)
	line, err := br.ReadString('\n')
	require.NoError(t, err)
	assert.Equal(t, "echo:hello\n", line)

	require.NoError(t, conn.Close())
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		ends, cause := d.ended()
		assert.Equal(c, 1, ends)
		assert.Equal(c, fwkrh.TerminationCauseNotObserved, cause)
	}, 5e9, 5e6)
}

func TestHandler_RoundTripErrors(t *testing.T) {
	t.Parallel()
	t.Run("http_dial_error_returns_502_envelope", func(t *testing.T) {
		t.Parallel()
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		deadAddr := ln.Addr().String()
		require.NoError(t, ln.Close())

		d := &director{pod: podEndpoint(t, deadAddr)}
		rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
		h := NewHandler(rt, HandlerConfig{Logger: logr.Discard()})

		req := httptest.NewRequest(http.MethodPost, chatPath, bytes.NewReader(chatBody))
		req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		req.Header.Set(reqcommon.RequestIDHeaderKey, "req-err-1")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		assert.Equal(t, http.StatusBadGateway, rec.Code)
		assert.Contains(t, rec.Body.String(), "req-err-1")
	})

	t.Run("client_cancel_not_logged_as_error", func(t *testing.T) {
		t.Parallel()
		var errLogs atomic.Int32
		sink := &countingErrorSink{errors: &errLogs}
		d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, err: errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "cancelled"}}
		rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: &countingTransport{}})
		h := NewHandler(rt, HandlerConfig{Logger: logr.New(sink)})

		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		req := httptest.NewRequest(http.MethodPost, chatPath, bytes.NewReader(chatBody)).WithContext(ctx)
		req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		assert.Zero(t, errLogs.Load())
	})
}

type countingErrorSink struct {
	errors *atomic.Int32
}

func (*countingErrorSink) Init(logr.RuntimeInfo)            {}
func (*countingErrorSink) Enabled(int) bool                 { return true }
func (*countingErrorSink) Info(int, string, ...any)         {}
func (s *countingErrorSink) Error(error, string, ...any)    { s.errors.Add(1) }
func (s *countingErrorSink) WithValues(...any) logr.LogSink { return s }
func (s *countingErrorSink) WithName(string) logr.LogSink   { return s }

// staticPodTransport returns a pre-baked JSON response without socket I/O so
// the benchmark isolates proxy.Handler vs httputil.ReverseProxy overhead.
type staticPodTransport struct {
	body []byte
}

func (s *staticPodTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		_, _ = io.Copy(io.Discard, req.Body)
		_ = req.Body.Close()
	}
	h := make(http.Header, 2)
	h.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	h.Set("X-Pod-Id", "pod-0")
	return &http.Response{
		Status:        "200 OK",
		StatusCode:    http.StatusOK,
		Proto:         "HTTP/1.1",
		ProtoMajor:    1,
		ProtoMinor:    1,
		Header:        h,
		Body:          io.NopCloser(bytes.NewReader(s.body)),
		ContentLength: int64(len(s.body)),
		Request:       req,
	}, nil
}

type discardResponseWriter struct {
	header http.Header
	code   int
}

func (w *discardResponseWriter) Header() http.Header        { return w.header }
func (w *discardResponseWriter) WriteHeader(statusCode int) { w.code = statusCode }
func (*discardResponseWriter) Write(p []byte) (int, error)  { return len(p), nil }
func (*discardResponseWriter) Flush()                       {}

func newBenchEngine(b *testing.B) *engine.Engine {
	b.Helper()
	r := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), passthrough.NewPassthroughParser()}, logr.Discard())
	d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
	return engine.NewWithDependencies(engine.Dependencies{
		Director:       d,
		ParserRegistry: r,
		Logger:         logr.Discard(),
	})
}

func BenchmarkHandler_vs_ReverseProxy(b *testing.B) {
	respBody := []byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"client-model","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}]}`)
	rt := NewRoundTripper(newBenchEngine(b), Config{PodTransport: &staticPodTransport{body: respBody}})

	baseHeader := make(http.Header, 6)
	baseHeader.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	baseHeader.Set(reqcommon.RequestIDHeaderKey, "req-bench-12345")
	baseHeader.Set("Authorization", "Bearer <SECRET>")
	baseHeader.Set("User-Agent", "bench-client/1.0")
	baseHeader.Set("X-Forwarded-For", "10.0.0.1")

	reqURL, err := url.Parse("http://epp.local" + chatPath)
	if err != nil {
		b.Fatal(err)
	}

	b.Run("direct_handler", func(b *testing.B) {
		h := NewHandler(rt, HandlerConfig{
			Logger:        logr.Discard(),
			ProfileHeader: "decode",
		})
		b.ReportAllocs()
		for b.Loop() {
			req := &http.Request{
				Method:        http.MethodPost,
				URL:           reqURL,
				Proto:         "HTTP/1.1",
				ProtoMajor:    1,
				ProtoMinor:    1,
				Header:        baseHeader,
				Body:          io.NopCloser(bytes.NewReader(chatBody)),
				ContentLength: int64(len(chatBody)),
				RemoteAddr:    "192.0.2.1:1234",
			}
			w := &discardResponseWriter{header: make(http.Header, 8)}
			h.ServeHTTP(w, req)
			if w.code != http.StatusOK {
				b.Fatalf("status = %d, want 200", w.code)
			}
		}
	})

	b.Run("reverse_proxy_roundtrip", func(b *testing.B) {
		target, err := url.Parse("http://epp.local")
		if err != nil {
			b.Fatal(err)
		}
		rp := &httputil.ReverseProxy{
			Rewrite: func(pr *httputil.ProxyRequest) {
				pr.SetURL(target)
				pr.Out.Header.Set(reqcommon.EPPProfileHeaderKey, "decode")
				pr.Out.Header.Set(reqcommon.UnsanitizedBodyHeaderKey, "true")
			},
			Transport:     rt,
			FlushInterval: -1,
		}
		b.ReportAllocs()
		for b.Loop() {
			req := &http.Request{
				Method:        http.MethodPost,
				URL:           reqURL,
				Proto:         "HTTP/1.1",
				ProtoMajor:    1,
				ProtoMinor:    1,
				Header:        baseHeader,
				Body:          io.NopCloser(bytes.NewReader(chatBody)),
				ContentLength: int64(len(chatBody)),
				RemoteAddr:    "192.0.2.1:1234",
			}
			w := &discardResponseWriter{header: make(http.Header, 8)}
			rp.ServeHTTP(w, req)
			if w.code != http.StatusOK {
				b.Fatalf("status = %d, want 200", w.code)
			}
		}
	})
}
