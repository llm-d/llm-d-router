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
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"net/textproto"
	"strings"
	"testing"
	"time"

	"github.com/go-chi/chi/v5"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// auxRouteStep is a stub step that registers an auxiliary route.
type auxRouteStep struct {
	stubStep
	registered bool
	gotID      string
}

func (s *auxRouteStep) RegisterRoutes(r chi.Router) {
	s.registered = true
	r.Get("/v1/requests/{id}", func(w http.ResponseWriter, r *http.Request) {
		s.gotID = chi.URLParam(r, "id")
		w.WriteHeader(http.StatusOK)
	})
}

func TestServerRegistersStepRoutes(t *testing.T) {
	step := &auxRouteStep{stubStep: stubStep{name: "aux"}}
	p := pipeline.New([]pipeline.Step{stubStep{name: "plain"}, step})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(nil, stubGatewayURL))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if !step.registered {
		t.Fatal("RegisterRoutes was not called on the implementing step")
	}

	req := httptest.NewRequest(http.MethodGet, "/v1/requests/abc-123", nil)
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 from step route, got %d", rec.Code)
	}
	if step.gotID != "abc-123" {
		t.Fatalf("expected path param in handler, got %q", step.gotID)
	}

	// The built-in routes are untouched.
	req = httptest.NewRequest(http.MethodGet, "/healthz", nil)
	rec = httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 from /healthz, got %d", rec.Code)
	}
}

// TestServerRouteDispatch asserts where each method and path is dispatched.
// wantPath is the path the pipeline or the gateway receives.
func TestServerRouteDispatch(t *testing.T) {
	const (
		served      = "served"
		passthrough = "passthrough"
		local       = "local"
		denied      = "denied"
	)
	tests := []struct {
		method   string
		path     string
		want     string
		wantPath string
	}{
		{http.MethodPost, "/v1/chat/completions", served, "/v1/chat/completions"},
		{http.MethodPost, "/v1/completions", served, "/v1/completions"},
		{http.MethodPost, "/inference/v1/generate", served, "/inference/v1/generate"},
		{http.MethodPost, "/v1/responses", served, "/v1/responses"},
		{http.MethodPost, "/v1/chat/completions/", served, "/v1/chat/completions"},
		{http.MethodPost, "/v1/completions/", served, "/v1/completions"},
		{http.MethodPost, "/inference/v1/generate/", served, "/inference/v1/generate"},
		{http.MethodPost, "/v1/responses/", served, "/v1/responses"},
		{http.MethodPost, "/v1/messages", served, "/v1/messages"},
		{http.MethodPost, "/v1/messages/", served, "/v1/messages"},
		{http.MethodPost, "//v1/chat/completions", served, "/v1/chat/completions"},
		{http.MethodPost, "/v1/chat//completions", served, "/v1/chat/completions"},
		{http.MethodPost, "/v1/messages/.", served, "/v1/messages"},
		{http.MethodPost, "/v1/chat%2Fcompletions", served, "/v1/chat/completions"},
		{http.MethodPost, "/v1/messages%2F", served, "/v1/messages"},
		{http.MethodPost, "/sglang.api.v1.SglangService/Generate", served, "/sglang.api.v1.SglangService/Generate"},
		{http.MethodPost, "/sglang.api.v1.SglangService/Generate/", served, "/sglang.api.v1.SglangService/Generate"},
		{http.MethodPost, "/sglang.api.v1.SglangService%2FGenerate", served, "/sglang.api.v1.SglangService/Generate"},
		{http.MethodPost, "/vllm.Inference/Generate", served, "/vllm.Inference/Generate"},
		{http.MethodPost, "/vllm.Inference/Generate/", served, "/vllm.Inference/Generate"},
		{http.MethodPost, "/vllm.Inference%2FGenerate", served, "/vllm.Inference/Generate"},
		{http.MethodPost, "/vllm.Inference/GenerateStream", served, "/vllm.Inference/GenerateStream"},
		{http.MethodPost, "/vllm.Inference/GenerateStream/", served, "/vllm.Inference/GenerateStream"},
		{http.MethodPost, "/vllm.Inference%2FGenerateStream", served, "/vllm.Inference/GenerateStream"},

		{http.MethodPost, "/sglang.api.v1.SglangService/HealthCheck", denied, ""},
		{http.MethodPost, "/vllm.Control/GetServerInfo", denied, ""},
		{http.MethodPut, "/generate", passthrough, "/generate"},
		{http.MethodPost, "/generate", passthrough, "/generate"},
		{http.MethodPost, "/generate/", passthrough, "/generate/"},
		{http.MethodPost, "/v1/chat/completions/render", passthrough, "/v1/chat/completions/render"},
		{http.MethodPost, "/v1/completions/render", passthrough, "/v1/completions/render"},
		{http.MethodPost, "/v1/messages/count_tokens", passthrough, "/v1/messages/count_tokens"},
		{http.MethodPost, "/v1/messages/batches", passthrough, "/v1/messages/batches"},
		{http.MethodGet, "/v1/messages/batches/mb_123/results", passthrough, "/v1/messages/batches/mb_123/results"},
		{http.MethodPost, "/v1/responses/input_tokens", passthrough, "/v1/responses/input_tokens"},
		{http.MethodPost, "/v1/responses/compact", passthrough, "/v1/responses/compact"},
		{http.MethodPost, "/v1/responses/resp_123/cancel", passthrough, "/v1/responses/resp_123/cancel"},
		{http.MethodGet, "/v1/responses/resp_123", passthrough, "/v1/responses/resp_123"},
		{http.MethodDelete, "/v1/responses/resp_123", passthrough, "/v1/responses/resp_123"},
		{http.MethodGet, "/v1/responses/resp_123/input_items", passthrough, "/v1/responses/resp_123/input_items"},
		{http.MethodPost, "/v1/conversations", passthrough, "/v1/conversations"},
		{http.MethodGet, "/v1/conversations/conv_1", passthrough, "/v1/conversations/conv_1"},
		{http.MethodDelete, "/v1/conversations/conv_1", passthrough, "/v1/conversations/conv_1"},
		{http.MethodPost, "/v1/conversations/conv_1/items", passthrough, "/v1/conversations/conv_1/items"},
		{http.MethodGet, "/v1/conversations/conv_1/items/item_1", passthrough, "/v1/conversations/conv_1/items/item_1"},
		{http.MethodDelete, "/v1/conversations/conv_1/items/item_1", passthrough, "/v1/conversations/conv_1/items/item_1"},
		{http.MethodGet, "/v1/chat/completions/chatcmpl_123", passthrough, "/v1/chat/completions/chatcmpl_123"},
		{http.MethodPost, "/v1/chat/completions/chatcmpl_123", passthrough, "/v1/chat/completions/chatcmpl_123"},
		{http.MethodDelete, "/v1/chat/completions/chatcmpl_123", passthrough, "/v1/chat/completions/chatcmpl_123"},
		{http.MethodGet, "/v1/chat/completions/chatcmpl_123/messages", passthrough, "/v1/chat/completions/chatcmpl_123/messages"},
		{http.MethodPost, "/v1/embeddings", passthrough, "/v1/embeddings"},
		{http.MethodPost, "/v1/files", passthrough, "/v1/files"},
		{http.MethodGet, "/v1/files/file_1", passthrough, "/v1/files/file_1"},
		{http.MethodPatch, "/v1/files/file_1", passthrough, "/v1/files/file_1"},
		{http.MethodGet, "/v1/models", passthrough, "/v1/models"},
		{http.MethodGet, "/health", passthrough, "/health"},
		{http.MethodGet, "/v1/requests/req_1", passthrough, "/v1/requests/req_1"},

		{http.MethodGet, "/v1/chat/completions/", passthrough, "/v1/chat/completions/"},
		{http.MethodGet, "//v1/models", passthrough, "/v1/models"},
		{http.MethodGet, "/v1/./models", passthrough, "/v1/models"},
		{http.MethodGet, "/v1/files/../models", passthrough, "/v1/models"},
		{http.MethodGet, "/v1/files//file_1", passthrough, "/v1/files/file_1"},
		{http.MethodGet, "/v1/mod%65ls", passthrough, "/v1/models"},

		{http.MethodGet, "/healthz", local, ""},
		{http.MethodGet, "/readyz", local, ""},
	}
	for _, tt := range tests {
		t.Run(tt.method+" "+tt.path, func(t *testing.T) {
			upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
			var pipelinePath string
			step := stubStep{name: "record", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
				pipelinePath = rc.OriginalPath
				return nil
			}}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, upstream.URL))
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			var reqBody io.Reader = strings.NewReader(`{"model":"m"}`)
			if strings.Contains(tt.path, "SglangService") || strings.Contains(tt.path, "vllm.") {
				reqBody = bytes.NewReader(make([]byte, grpcframe.HeaderLen))
			}
			req := httptest.NewRequest(tt.method, tt.path, reqBody)

			rec := doPassthrough(t, srv, req)

			_, upstreamPath, _, _, _ := cap.get()
			switch tt.want {
			case served:
				if pipelinePath != tt.wantPath || upstreamPath != "" {
					t.Fatalf("pipeline path %q, gateway path %q; want pipeline path %q only", pipelinePath, upstreamPath, tt.wantPath)
				}
			case passthrough:
				if upstreamPath != tt.wantPath || pipelinePath != "" {
					t.Fatalf("gateway path %q, pipeline path %q; want gateway path %q only", upstreamPath, pipelinePath, tt.wantPath)
				}
			case denied:
				if rec.Code != http.StatusForbidden || pipelinePath != "" || upstreamPath != "" {
					t.Fatalf("got %d, pipeline path %q, gateway path %q; want 403 with neither reached", rec.Code, pipelinePath, upstreamPath)
				}
			case local:
				if rec.Code != http.StatusOK || pipelinePath != "" || upstreamPath != "" {
					t.Fatalf("got %d, pipeline path %q, gateway path %q; want 200 with neither reached", rec.Code, pipelinePath, upstreamPath)
				}
			}
		})
	}
}

// TestServerRouteMethodNotAllowed asserts the 405 a registered route answers
// for any other method, before the request reaches the pipeline or the gateway.
func TestServerRouteMethodNotAllowed(t *testing.T) {
	tests := []struct {
		method    string
		path      string
		wantAllow string
	}{
		{http.MethodGet, "/v1/chat/completions", http.MethodPost},
		{http.MethodDelete, "/v1/completions", http.MethodPost},
		{http.MethodHead, "/inference/v1/generate", http.MethodPost},
		{http.MethodPut, "/inference/v1/generate", http.MethodPost},
		{http.MethodOptions, "/v1/chat/completions", http.MethodPost},
		{http.MethodGet, "/v1/responses", http.MethodPost},
		{http.MethodHead, "/v1/messages", http.MethodPost},
		{http.MethodGet, "/sglang.api.v1.SglangService/Generate", http.MethodPost},
		{http.MethodGet, "/vllm.Inference/Generate", http.MethodPost},
		{http.MethodGet, "/vllm.Inference/GenerateStream", http.MethodPost},
		{http.MethodPost, "/healthz", http.MethodGet},
		{http.MethodHead, "/readyz", http.MethodGet},
		{"PROPFIND", "/v1/files", ""},
	}
	for _, tt := range tests {
		t.Run(tt.method+" "+tt.path, func(t *testing.T) {
			upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
			reached := false
			step := stubStep{name: "record", fn: func(context.Context, *pipeline.RequestContext) error {
				reached = true
				return nil
			}}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, upstream.URL))
			if err != nil {
				t.Fatalf("New: %v", err)
			}

			rec := doPassthrough(t, srv, httptest.NewRequest(tt.method, tt.path, nil))

			if rec.Code != http.StatusMethodNotAllowed || rec.Header().Get("Allow") != tt.wantAllow {
				t.Fatalf("got %d with Allow %q, want 405 with Allow %s", rec.Code, rec.Header().Get("Allow"), tt.wantAllow)
			}
			if _, upstreamPath, _, _, _ := cap.get(); reached || upstreamPath != "" {
				t.Fatalf("pipeline reached %v, gateway path %q; want neither", reached, upstreamPath)
			}
		})
	}
}

// TestCanonicalizeInferencePath asserts which requests the middleware rewrites
// and that the caller's request is left as sent.
func TestCanonicalizeInferencePath(t *testing.T) {
	routes := chi.NewRouter()
	routes.Post("/v1/responses", func(http.ResponseWriter, *http.Request) {})
	routes.Post(sglangapiv1.SglangService_Generate_FullMethodName, func(http.ResponseWriter, *http.Request) {})
	routes.Post(vllmpb.Inference_Generate_FullMethodName, func(http.ResponseWriter, *http.Request) {})
	routes.Post(vllmpb.Inference_GenerateStream_FullMethodName, func(http.ResponseWriter, *http.Request) {})
	routes.Post("/v1/requests/{id}/cancel", func(http.ResponseWriter, *http.Request) {})
	tests := []struct {
		name        string
		method      string
		target      string
		wantPath    string
		wantRawPath string
	}{
		{name: "trailing slash", method: http.MethodPost, target: "/v1/responses/?x=1", wantPath: "/v1/responses"},
		{name: "encoded slash", method: http.MethodPost, target: "/v1/responses%2F", wantPath: "/v1/responses"},
		{name: "exact path", method: http.MethodPost, target: "/v1/responses", wantPath: "/v1/responses"},
		{name: "sglang grpc generate trailing slash", method: http.MethodPost, target: "/sglang.api.v1.SglangService/Generate/", wantPath: "/sglang.api.v1.SglangService/Generate"},
		{name: "sglang grpc healthcheck unserved", method: http.MethodPost, target: "/sglang.api.v1.SglangService/HealthCheck/", wantPath: "/sglang.api.v1.SglangService/HealthCheck/"},
		{name: "vllm grpc generate trailing slash", method: http.MethodPost, target: "/vllm.Inference/Generate/", wantPath: "/vllm.Inference/Generate"},
		{name: "vllm grpc generate stream trailing slash", method: http.MethodPost, target: "/vllm.Inference/GenerateStream/", wantPath: "/vllm.Inference/GenerateStream"},
		{name: "vllm grpc control unserved", method: http.MethodPost, target: "/vllm.Control/GetServerInfo/", wantPath: "/vllm.Control/GetServerInfo/"},
		{name: "other method", method: http.MethodGet, target: "/v1/responses/", wantPath: "/v1/responses/"},
		{name: "unserved path", method: http.MethodPost, target: "/generate/", wantPath: "/generate/"},
		{name: "step route", method: http.MethodPost, target: "/v1/requests/abc/cancel/", wantPath: "/v1/requests/abc/cancel/"},
		{name: "sub-resource", method: http.MethodPost, target: "/v1/responses/compact/", wantPath: "/v1/responses/compact/"},
		{name: "unserved escaped path", method: http.MethodPost, target: "/v1/files/a%2Fb", wantPath: "/v1/files/a/b", wantRawPath: "/v1/files/a%2Fb"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got *http.Request
			h := canonicalizeInferencePath(routes)(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) { got = r }))
			req := httptest.NewRequest(tt.method, tt.target, nil)
			origPath, origRawPath := req.URL.Path, req.URL.RawPath

			h.ServeHTTP(httptest.NewRecorder(), req)

			if got.URL.Path != tt.wantPath || got.URL.RawPath != tt.wantRawPath {
				t.Errorf("next saw (Path %q, RawPath %q), want (%q, %q)", got.URL.Path, got.URL.RawPath, tt.wantPath, tt.wantRawPath)
			}
			if req.URL.Path != origPath || req.URL.RawPath != origRawPath {
				t.Errorf("caller's request was modified to (Path %q, RawPath %q)", req.URL.Path, req.URL.RawPath)
			}
			if got.URL.RawQuery != req.URL.RawQuery {
				t.Errorf("query = %q, want %q", got.URL.RawQuery, req.URL.RawQuery)
			}
		})
	}
}

// TestServerRejectsStatefulResponsesFieldsOnEveryServedForm asserts the
// stateful-field guard runs on every form of PathResponses that is served.
func TestServerRejectsStatefulResponsesFieldsOnEveryServedForm(t *testing.T) {
	const body = `{"model":"m","input":"hi","previous_response_id":"resp-123"}`
	for _, path := range []string{"/v1/responses", "/v1/responses/", "//v1/responses", "/v1/./responses", "/v1//responses/", "/v1%2Fresponses", "/v1/responses%2F"} {
		t.Run(path, func(t *testing.T) {
			upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
			reached := false
			step := stubStep{name: "record", fn: func(context.Context, *pipeline.RequestContext) error {
				reached = true
				return nil
			}}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, upstream.URL))
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))

			rec := doPassthrough(t, srv, req)

			if rec.Code != http.StatusBadRequest || !strings.Contains(rec.Body.String(), reqcommon.FieldPreviousResponseID) {
				t.Fatalf("got %d %q, want 400 naming %s", rec.Code, rec.Body.String(), reqcommon.FieldPreviousResponseID)
			}
			if _, upstreamPath, _, _, _ := cap.get(); reached || upstreamPath != "" {
				t.Fatalf("pipeline reached %v, gateway path %q; want neither", reached, upstreamPath)
			}
		})
	}
}

func TestServerDrain_InFlightResponse(t *testing.T) {
	tests := []struct {
		name       string
		earlyHints bool
		respond    func(http.ResponseWriter) error
		wantStatus int
		wantBody   string
	}{
		{
			name: "explicit headers",
			respond: func(w http.ResponseWriter) error {
				w.WriteHeader(http.StatusCreated)
				_, err := w.Write([]byte("done"))
				return err
			},
			wantStatus: http.StatusCreated,
			wantBody:   "done",
		},
		{
			name: "implicit headers",
			respond: func(w http.ResponseWriter) error {
				_, err := w.Write([]byte("done"))
				return err
			},
			wantStatus: http.StatusOK,
			wantBody:   "done",
		},
		{
			name: "flush",
			respond: func(w http.ResponseWriter) error {
				return http.NewResponseController(w).Flush()
			},
			wantStatus: http.StatusOK,
		},
		{
			name:       "empty response",
			wantStatus: http.StatusOK,
		},
		{
			name:       "informational headers",
			earlyHints: true,
			respond: func(w http.ResponseWriter) error {
				w.WriteHeader(http.StatusCreated)
				return nil
			},
			wantStatus: http.StatusCreated,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var srv *Server
			step := stubStep{name: "respond", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
				if err := http.NewResponseController(rc.ResponseWriter).SetWriteDeadline(time.Time{}); err != nil {
					return err
				}
				if tt.earlyHints {
					rc.ResponseWriter.WriteHeader(http.StatusEarlyHints)
				}
				srv.StartDrain()
				if tt.respond != nil {
					return tt.respond(rc.ResponseWriter)
				}
				return nil
			}}
			var err error
			srv, err = New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(nil, stubGatewayURL))
			if err != nil {
				t.Fatal(err)
			}
			ts := httptest.NewServer(srv.httpServer.Handler)
			defer ts.Close()

			resp, err := ts.Client().Post(ts.URL+reqcommon.PathChatCompletions, "application/json", strings.NewReader(`{"model":"m","stream":false}`))
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatal(err)
			}
			if resp.StatusCode != tt.wantStatus || string(body) != tt.wantBody {
				t.Fatalf("response = %d %q, want %d %q", resp.StatusCode, body, tt.wantStatus, tt.wantBody)
			}
			if !resp.Close {
				t.Fatal("response completed during drain must close its connection")
			}
		})
	}
}

func TestCloseWhenDraining_CommittedResponse(t *testing.T) {
	srv := &Server{}
	rec := httptest.NewRecorder()
	handler := srv.closeWhenDraining(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		srv.StartDrain()
		if _, err := w.Write([]byte("done")); err != nil {
			t.Error(err)
		}
	}))
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if got := rec.Header().Get("Connection"); got != "" {
		t.Fatalf("committed response header changed to Connection: %s", got)
	}
	if rec.Body.String() != "done" {
		t.Fatalf("body = %q, want done", rec.Body.String())
	}
}

func TestCloseWhenDraining_SwitchingProtocols(t *testing.T) {
	srv := &Server{}
	srv.StartDrain()
	rec := httptest.NewRecorder()
	handler := srv.closeWhenDraining(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Connection", "Upgrade")
		w.WriteHeader(http.StatusSwitchingProtocols)
	}))
	handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusSwitchingProtocols {
		t.Fatalf("status = %d, want %d", rec.Code, http.StatusSwitchingProtocols)
	}
	if got := rec.Header().Get("Connection"); got != "Upgrade" {
		t.Fatalf("Connection = %q, want Upgrade", got)
	}
}

func TestServerDrain_HTTP2InformationalResponse(t *testing.T) {
	for _, tt := range []struct {
		name   string
		status int
	}{
		{name: "continue", status: http.StatusContinue},
		{name: "early hints", status: http.StatusEarlyHints},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var srv *Server
			step := stubStep{name: "respond", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
				srv.StartDrain()
				rc.ResponseWriter.WriteHeader(tt.status)
				rc.ResponseWriter.WriteHeader(http.StatusCreated)
				_, err := rc.ResponseWriter.Write([]byte("done"))
				return err
			}}
			var err error
			srv, err = New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(nil, stubGatewayURL))
			if err != nil {
				t.Fatal(err)
			}
			ts := httptest.NewUnstartedServer(srv.httpServer.Handler)
			ts.EnableHTTP2 = true
			ts.StartTLS()
			defer ts.Close()

			var gotStatus int
			var gotConnection string
			trace := &httptrace.ClientTrace{
				Got1xxResponse: func(status int, header textproto.MIMEHeader) error {
					gotStatus = status
					gotConnection = header.Get("Connection")
					return nil
				},
			}
			ctx := httptrace.WithClientTrace(t.Context(), trace)
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m","stream":false}`))
			if err != nil {
				t.Fatal(err)
			}
			resp, err := ts.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatal(err)
			}
			if resp.ProtoMajor != 2 || resp.StatusCode != http.StatusCreated || string(body) != "done" {
				t.Fatalf("response = %s %d %q, want HTTP/2 201 done", resp.Proto, resp.StatusCode, body)
			}
			if gotStatus != tt.status || gotConnection != "" {
				t.Fatalf("informational response = %d with Connection %q, want %d without Connection", gotStatus, gotConnection, tt.status)
			}
		})
	}
}

// With no steps, the inference paths reach the passthrough after path
// cleaning.
func TestServerNoStepsPassesInferenceThrough(t *testing.T) {
	tests := []struct {
		name     string
		method   string
		path     string
		wantPath string
	}{
		{"chat_completions", http.MethodPost, "/v1/chat/completions", "/v1/chat/completions"},
		{"completions", http.MethodPost, "/v1/completions", "/v1/completions"},
		{"responses", http.MethodPost, "/v1/responses", "/v1/responses"},
		{"messages", http.MethodPost, "/v1/messages", "/v1/messages"},
		{"vllm_generate", http.MethodPost, "/inference/v1/generate", "/inference/v1/generate"},
		{"trailing_slash_kept", http.MethodPost, "/v1/chat/completions/", "/v1/chat/completions/"},
		{"repeated_slash_merged", http.MethodPost, "//v1/chat/completions", "/v1/chat/completions"},
		{"models", http.MethodGet, "/v1/models", "/v1/models"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
			srv, err := New(config.ServerConfig{}, pipeline.New(nil), gateway.NewWithTransport(&http.Transport{}, upstream.URL))
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			rec := doPassthrough(t, srv, httptest.NewRequest(tt.method, tt.path, strings.NewReader(`{"model":"m"}`)))

			if _, got, _, _, _ := cap.get(); rec.Code != http.StatusOK || got != tt.wantPath {
				t.Fatalf("got %d, gateway path %q; want 200 and gateway path %q", rec.Code, got, tt.wantPath)
			}
		})
	}
}

// With no steps, a gRPC inference method is not served locally: the
// passthrough forwards it when server.grpc_allowed_methods lists it and denies
// it otherwise.
func TestServerNoStepsPassesGRPCInferenceThrough(t *testing.T) {
	methods := make([]string, 0, len(grpcRoutes))
	for _, gr := range grpcRoutes {
		methods = append(methods, gr.path)
	}
	tests := []struct {
		name    string
		allowed []string
	}{
		{name: "listed_methods_forwarded", allowed: methods},
		{name: "unlisted_methods_denied"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			upstream, receivedPath := newH2CPathRecorder(t)
			srv, err := New(config.ServerConfig{GRPCAllowedMethods: tt.allowed}, pipeline.New(nil), gateway.NewWithTransport(&http.Transport{}, upstream.URL))
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			for _, method := range methods {
				req := httptest.NewRequest(http.MethodPost, method, strings.NewReader("\x00\x00\x00\x00\x00"))
				req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
				rec := doPassthrough(t, srv, req)

				wantPath, wantStatus := method, ""
				if tt.allowed == nil {
					wantPath, wantStatus = "", "7"
				}
				if got := receivedPath(); got != wantPath || rec.Header().Get(grpcframe.HeaderStatus) != wantStatus {
					t.Fatalf("%s: gateway path %q, grpc-status %q; want %q, %q", method, got, rec.Header().Get(grpcframe.HeaderStatus), wantPath, wantStatus)
				}
			}
		})
	}
}

// With no steps, the probes stay local.
func TestServerNoStepsServesProbesLocally(t *testing.T) {
	for _, tt := range []struct {
		name string
		path string
	}{
		{name: "healthz", path: pathHealthz},
		{name: "readyz", path: pathReadyz},
	} {
		t.Run(tt.name, func(t *testing.T) {
			upstream, cap := newCapturingUpstream(t, http.StatusOK, "")
			srv, err := New(config.ServerConfig{}, pipeline.New(nil), gateway.NewWithTransport(&http.Transport{}, upstream.URL))
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			rec := doPassthrough(t, srv, httptest.NewRequest(http.MethodGet, tt.path, nil))
			if _, got, _, _, _ := cap.get(); rec.Code != http.StatusOK || got != "" {
				t.Fatalf("got %d, gateway path %q; want 200 served locally", rec.Code, got)
			}
		})
	}
}

func TestServerReadinessChecks(t *testing.T) {
	errNotReady := errors.New("engine not ready")
	tests := []struct {
		name     string
		checks   []func() error
		draining bool
		want     int
		wantBody string
	}{
		{name: "no_checks", want: http.StatusOK, wantBody: "ok"},
		{name: "nil_check_ignored", checks: []func() error{nil}, want: http.StatusOK, wantBody: "ok"},
		{name: "passing_check", checks: []func() error{func() error { return nil }}, want: http.StatusOK, wantBody: "ok"},
		{name: "failing_check", checks: []func() error{func() error { return errNotReady }}, want: http.StatusServiceUnavailable, wantBody: "not ready"},
		{name: "second_check_fails", checks: []func() error{func() error { return nil }, func() error { return errNotReady }}, want: http.StatusServiceUnavailable, wantBody: "not ready"},
		{name: "drain_checked_first", checks: []func() error{func() error { return errNotReady }}, draining: true, want: http.StatusServiceUnavailable, wantBody: "draining"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var opts []Option
			for _, check := range tt.checks {
				opts = append(opts, WithReadinessCheck(check))
			}
			srv, err := New(config.ServerConfig{}, pipeline.New(nil), gateway.NewWithTransport(nil, stubGatewayURL), opts...)
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			if tt.draining {
				srv.StartDrain()
			}
			rec := doPassthrough(t, srv, httptest.NewRequest(http.MethodGet, pathReadyz, nil))
			if rec.Code != tt.want || rec.Body.String() != tt.wantBody {
				t.Fatalf("/readyz = %d %q, want %d %q", rec.Code, rec.Body.String(), tt.want, tt.wantBody)
			}
		})
	}
}

func TestServerRejectsLoopbackWithGRPCWorkers(t *testing.T) {
	cfg := config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: "127.0.0.1:30000",
		CallbackAddr: "127.0.0.1:8081",
	}}
	_, err := New(cfg, pipeline.New(nil), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL), WithWorkerProtocol(config.WorkerProtocolGRPC))
	if err == nil || !strings.Contains(err.Error(), "SGLang loopback requires pipeline.worker_protocol") {
		t.Fatalf("New with Loopback and gRPC workers returned %v", err)
	}
}

func TestServerLoopbackDispatch(t *testing.T) {
	for _, tt := range []struct {
		name     string
		path     string
		body     string
		forwards bool
	}{
		{"chat", reqcommon.PathChatCompletions, `{"prompt_token_ids":[1]}`, true},
		{"text_completions", reqcommon.PathCompletions, `{"prompt":"hello"}`, true},
		{"chat_text", reqcommon.PathChatCompletions, `{"messages":[{"role":"user","content":"hello"}]}`, true},
		{"chat_image", reqcommon.PathChatCompletions, `{"messages":[{"role":"user","content":[{"image_url":"https://example.org/i"}]}]}`, false},
		{"batched_text_completions", reqcommon.PathCompletions, `{"prompt":["hello","world"]}`, true},
		{"missing_completions_prompt", reqcommon.PathCompletions, `{}`, true},
		{"messages", reqcommon.PathMessages, `{"messages":[]}`, true},
		{"responses", reqcommon.PathResponses, `{"input":"hello"}`, true},
		{"token_completions", reqcommon.PathCompletions, `{"prompt":[1]}`, false},
		{"batch_token_completions", reqcommon.PathCompletions, `{"prompt":[[1,2],[3]]}`, false},
		{"sglang_generate", reqcommon.PathSGLangGenerate, `{"input_ids":[1]}`, false},
		{"vllm_generate", reqcommon.PathVLLMGenerate, `{"model":"m","token_ids":[1]}`, false},
		{"sglang_grpc_generate", sglangapiv1.SglangService_Generate_FullMethodName, string(grpctest.Frame(t, &sglangapiv1.GenerateRequest{})), false},
		{"vllm_grpc_generate", vllmpb.Inference_Generate_FullMethodName, string(grpctest.Frame(t, &vllmpb.GenerateRequest{})), false},
		{"vllm_grpc_generate_stream", vllmpb.Inference_GenerateStream_FullMethodName, string(grpctest.Frame(t, &vllmpb.GenerateRequest{})), false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			upstream, capture := newCapturingUpstream(t, http.StatusCreated, "from sidecar")
			var directPath string
			step := stubStep{name: "record", fn: func(_ context.Context, req *pipeline.RequestContext) error {
				directPath = req.OriginalPath
				return nil
			}}
			cfg := config.ServerConfig{
				Loopback: config.FrontendLoopbackConfig{
					Engine:       config.LoopbackEngineSGLang,
					FrontendAddr: upstream.Listener.Addr().String(),
					CallbackAddr: "127.0.0.1:8081",
				},
			}
			srv, err := New(cfg, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(nil, stubGatewayURL))
			if err != nil {
				t.Fatalf("New: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, tt.path+"?test=1", strings.NewReader(tt.body))
			req.Header.Set(reqcommon.RequestIDHeaderKey, "invalid request ID")
			req.Header.Set(reqcommon.EPPProfileHeaderKey, "client-profile")
			req.Header.Set("Connection", "X-Test")
			req.Header.Set("X-Test", "client-hop")
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)
			method, path, query, headers, body := capture.get()

			if !tt.forwards {
				if method != "" || directPath != tt.path {
					t.Fatalf("sidecar method = %q, direct path = %q, want direct dispatch to %q", method, directPath, tt.path)
				}
				return
			}
			if directPath != "" || rec.Code != http.StatusCreated || rec.Body.String() != "from sidecar" {
				t.Fatalf("direct path = %q, response = %d %q", directPath, rec.Code, rec.Body.String())
			}
			if method != http.MethodPost || path != tt.path || query != "test=1" {
				t.Errorf("sidecar request = %s %s?%s", method, path, query)
			}
			if !reqcommon.ValidRequestID(headers.Get(reqcommon.RequestIDHeaderKey)) {
				t.Error("sidecar did not receive a valid request ID")
			}
			for _, key := range []string{reqcommon.EPPProfileHeaderKey, "X-Test"} {
				if headers.Get(key) != "" {
					t.Errorf("sidecar received %s", key)
				}
			}
			wantBody := tt.body
			if tt.name == "chat" {
				wantBody = "{}"
			}
			if string(body) != wantBody {
				t.Errorf("sidecar body = %s, want %s", body, wantBody)
			}
		})
	}
}

func TestServerLoopbackRejectsStatefulResponses(t *testing.T) {
	upstream, capture := newCapturingUpstream(t, http.StatusOK, "")
	cfg := config.ServerConfig{
		Loopback: config.FrontendLoopbackConfig{
			Engine:       config.LoopbackEngineSGLang,
			FrontendAddr: upstream.Listener.Addr().String(),
			CallbackAddr: "127.0.0.1:8081",
		},
	}
	srv, err := New(cfg, pipeline.New([]pipeline.Step{stubStep{name: "decode"}}), gateway.NewWithTransport(nil, stubGatewayURL))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(`{"previous_response_id":"resp_1"}`))
	srv.httpServer.Handler.ServeHTTP(rec, req)
	method, _, _, _, _ := capture.get()
	if rec.Code != http.StatusBadRequest || method != "" {
		t.Fatalf("status = %d, sidecar method = %q, want local 400", rec.Code, method)
	}
}
