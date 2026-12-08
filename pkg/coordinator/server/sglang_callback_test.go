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
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

func TestSGLangCallbackRoutes(t *testing.T) {
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/model_info":
			_, _ = io.WriteString(w, `{"served_model_name":"worker-model","kv_events":{"publisher":"zmq"}}`)
		case "/health_generate":
			w.WriteHeader(http.StatusOK)
		default:
			t.Errorf("unexpected gateway request %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	t.Cleanup(worker.Close)

	var generated *pipeline.RequestContext
	step := stubStep{name: "generate", fn: func(_ context.Context, req *pipeline.RequestContext) error {
		generated = req
		req.ResponseWriter.WriteHeader(http.StatusCreated)
		return nil
	}}
	srv, err := New(config.ServerConfig{SGLRouterAddr: "127.0.0.1:30000", CallbackListenAddr: "127.0.0.1:0"},
		pipeline.New([]pipeline.Step{step}), gateway.New(config.GatewayConfig{Address: worker.URL}))
	require.NoError(t, err)

	for _, tc := range []struct {
		name, method, path, body string
		status                   int
		response                 string
	}{
		{"generate", http.MethodPost, "/generate", `{"input_ids":[1,2],"bootstrap_host":"example.invalid"}`, http.StatusCreated, ""},
		{"server_info", http.MethodGet, "/server_info", "", http.StatusOK, `{"served_model_name":"worker-model"}`},
		{"model_info", http.MethodGet, "/model_info", "", http.StatusOK, `{"served_model_name":"worker-model"}`},
		{"health", http.MethodGet, "/health", "", http.StatusOK, ""},
		{"health_generate", http.MethodGet, "/health_generate", "", http.StatusOK, ""},
		{"abort_unknown", http.MethodPost, "/abort_request", `{"rid":"unknown"}`, http.StatusOK, ""},
		{"abort_missing_id", http.MethodPost, "/abort_request", `{}`, http.StatusBadRequest, ""},
		{"abort_invalid_json", http.MethodPost, "/abort_request", `{"rid":`, http.StatusBadRequest, ""},
		{"generate_wrong_method", http.MethodGet, "/generate", "", http.StatusMethodNotAllowed, ""},
		{"chat", http.MethodPost, "/v1/chat/completions", `{"messages":[]}`, http.StatusNotFound, ""},
		{"completions", http.MethodPost, "/v1/completions", `{"prompt":"hello"}`, http.StatusNotFound, ""},
		{"responses", http.MethodPost, "/v1/responses", `{"input":"hello"}`, http.StatusNotFound, ""},
		{"messages", http.MethodPost, "/v1/messages", `{"messages":[]}`, http.StatusNotFound, ""},
		{"unknown_path", http.MethodGet, "/v1/models", "", http.StatusNotFound, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			srv.callbackServer.Handler.ServeHTTP(rec, httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body)))
			require.Equal(t, tc.status, rec.Code)
			if tc.response != "" {
				require.JSONEq(t, tc.response, rec.Body.String())
			}
		})
	}
	require.NotNil(t, generated)
	require.Equal(t, reqcommon.PathSGLangGenerate, generated.OriginalPath)
	require.JSONEq(t, `{"input_ids":[1,2]}`, string(generated.OriginalBody))
}

func TestSGLangCallbackAbortsWorkerStreams(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()

	requestContext := make(chan context.Context, 1)
	workerCancelled := make(chan string, 2)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			RID           string `json:"rid"`
			InputIDs      []int  `json:"input_ids"`
			BootstrapHost string `json:"bootstrap_host"`
			Stream        bool   `json:"stream"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.RID != "job-1" || len(body.InputIDs) != 2 {
			t.Errorf("worker received unexpected generate body: %+v, error %v", body, err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
		switch phase {
		case gateway.PhasePrefill:
			if body.BootstrapHost != "127.0.0.1" || !body.Stream {
				t.Errorf("invalid prefill body: %+v", body)
			}
			w.Header().Set(routing.PrefillEndpointHeader, "192.0.2.1:30000")
		case gateway.PhaseDecode:
			if body.BootstrapHost != "192.0.2.1" || !body.Stream {
				t.Errorf("invalid decode body: %+v", body)
			}
		default:
			t.Errorf("unexpected worker phase %q", phase)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {}\n\n")
		if err := http.NewResponseController(w).Flush(); err != nil {
			t.Errorf("flushing worker stream: %v", err)
			return
		}
		select {
		case <-r.Context().Done():
			workerCancelled <- phase
		case <-ctx.Done():
		}
	}))
	t.Cleanup(worker.Close)

	gw := gateway.New(config.GatewayConfig{Address: worker.URL})
	params := map[string]any{steps.ParamKVConnector: kv.SGLang}
	prefill, err := steps.NewPrefillStep(gw, params)
	require.NoError(t, err)
	decode, err := steps.NewDecodeStep(gw, params)
	require.NoError(t, err)
	capture := stubStep{name: "capture", fn: func(ctx context.Context, _ *pipeline.RequestContext) error {
		requestContext <- ctx
		return nil
	}}
	srv, err := New(config.ServerConfig{SGLRouterAddr: "127.0.0.1:30000", CallbackListenAddr: "127.0.0.1:0"},
		pipeline.New([]pipeline.Step{capture, prefill, decode}), gw)
	require.NoError(t, err)
	callback := httptest.NewServer(srv.callbackServer.Handler)
	t.Cleanup(callback.Close)

	textReq, err := http.NewRequestWithContext(ctx, http.MethodPost, callback.URL+reqcommon.PathChatCompletions,
		strings.NewReader(`{"messages":[]}`))
	require.NoError(t, err)
	textResp, err := callback.Client().Do(textReq)
	require.NoError(t, err)
	textResp.Body.Close()
	require.Equal(t, http.StatusNotFound, textResp.StatusCode)

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, callback.URL+"/generate",
		strings.NewReader(`{"rid":"job-1","input_ids":[1,2],"stream":true}`))
	require.NoError(t, err)
	resp, err := callback.Client().Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)
	var active context.Context
	select {
	case active = <-requestContext:
	case <-ctx.Done():
		t.Fatal("callback did not start the pipeline")
	}

	for _, rid := range []string{"job", "job-1"} {
		abort, err := http.NewRequestWithContext(ctx, http.MethodPost, callback.URL+"/abort_request", strings.NewReader(`{"rid":"`+rid+`"}`))
		require.NoError(t, err)
		abortResp, err := callback.Client().Do(abort)
		require.NoError(t, err)
		abortResp.Body.Close()
		require.Equal(t, http.StatusOK, abortResp.StatusCode)
		if rid == "job" {
			require.NoError(t, active.Err(), "an abort must match the entire RID")
		}
	}
	var phases []string
	for range 2 {
		select {
		case phase := <-workerCancelled:
			phases = append(phases, phase)
		case <-ctx.Done():
			t.Fatal("abort did not cancel both worker streams")
		}
	}
	require.ElementsMatch(t, []string{gateway.PhasePrefill, gateway.PhaseDecode}, phases)
}

func TestSGLangCallbackStaysOpenDuringPublicShutdown(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	lc := net.ListenConfig{}
	public, err := lc.Listen(ctx, "tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	defer public.Close()
	callback, err := lc.Listen(ctx, "tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	defer callback.Close()

	sidecarEntered := make(chan struct{})
	sendCallback := make(chan struct{})
	sidecar := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(sidecarEntered)
		select {
		case <-sendCallback:
		case <-r.Context().Done():
			return
		}
		req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, "http://"+callback.Addr().String()+"/generate",
			strings.NewReader(`{"input_ids":[1,2]}`))
		if err != nil {
			t.Errorf("creating callback request: %v", err)
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Errorf("calling back during drain: %v", err)
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		defer resp.Body.Close()
		w.WriteHeader(resp.StatusCode)
		_, _ = io.Copy(w, resp.Body)
	}))
	t.Cleanup(sidecar.Close)

	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/generate" {
			t.Errorf("unexpected worker request %s %s", r.Method, r.URL.Path)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		_, _ = io.WriteString(w, `{"text":"generated"}`)
	}))
	t.Cleanup(worker.Close)

	gw := gateway.New(config.GatewayConfig{Address: worker.URL})
	decode, err := steps.NewDecodeStep(gw, nil)
	require.NoError(t, err)
	srv, err := New(config.ServerConfig{SGLRouterAddr: sidecar.Listener.Addr().String(), CallbackListenAddr: callback.Addr().String()},
		pipeline.New([]pipeline.Step{decode}), gw)
	require.NoError(t, err)
	serveDone := make(chan error, 1)
	go func() { serveDone <- srv.serveListeners(ctx, public, callback) }()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://"+public.Addr().String()+reqcommon.PathChatCompletions,
		strings.NewReader(`{"messages":[]}`))
	require.NoError(t, err)
	type result struct {
		status int
		body   []byte
		err    error
	}
	response := make(chan result, 1)
	go func() {
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			response <- result{err: err}
			return
		}
		defer resp.Body.Close()
		body, err := io.ReadAll(resp.Body)
		response <- result{status: resp.StatusCode, body: body, err: err}
	}()

	select {
	case <-sidecarEntered:
	case <-ctx.Done():
		t.Fatal("public request did not reach the sidecar")
	}
	srv.StartDrain()
	shutdownDone := make(chan error, 1)
	go func() { shutdownDone <- srv.Shutdown(ctx) }()
	select {
	case err := <-serveDone:
		require.ErrorIs(t, err, http.ErrServerClosed)
	case <-ctx.Done():
		t.Fatal("public listener did not close")
	}
	close(sendCallback)
	select {
	case got := <-response:
		require.NoError(t, got.err)
		require.Equal(t, http.StatusOK, got.status)
		require.JSONEq(t, `{"text":"generated"}`, string(got.body))
	case <-ctx.Done():
		t.Fatal("public request did not finish")
	}
	select {
	case err := <-shutdownDone:
		require.NoError(t, err)
	case <-ctx.Done():
		t.Fatal("shutdown did not finish")
	}

	conn, err := (&net.Dialer{}).DialContext(ctx, "tcp4", callback.Addr().String())
	if conn != nil {
		_ = conn.Close()
	}
	require.Error(t, err)
}
