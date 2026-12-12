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
	srv, err := New(config.ServerConfig{Loopback: config.LoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: "127.0.0.1:30000",
		CallbackAddr: "127.0.0.1:0",
	}},
		pipeline.New([]pipeline.Step{step}), gateway.New(config.GatewayConfig{Address: worker.URL}))
	require.NoError(t, err)

	for _, tc := range []struct {
		name, method, path, body string
		status                   int
		response                 string
	}{
		{"generate", http.MethodPost, "/generate", `{"input_ids":[1,2],"bootstrap_host":"example.invalid","routed_dp_rank":9}`, http.StatusCreated, ""},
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
			BootstrapPort int    `json:"bootstrap_port"`
			BootstrapRoom *int64 `json:"bootstrap_room"`
			RoutedDPRank  *int   `json:"routed_dp_rank"`
			Stream        bool   `json:"stream"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.RID != "job-1" || len(body.InputIDs) != 2 {
			t.Errorf("worker received unexpected generate body: %+v, error %v", body, err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if body.BootstrapPort == 0 || body.BootstrapRoom == nil || body.RoutedDPRank != nil {
			t.Errorf("invalid worker routing fields: %+v", body)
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
	srv, err := New(config.ServerConfig{Loopback: config.LoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: "127.0.0.1:30000",
		CallbackAddr: "127.0.0.1:0",
	}},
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

	generateCtx, cancelGenerate := context.WithCancel(t.Context())
	defer cancelGenerate()
	req, err := http.NewRequestWithContext(generateCtx, http.MethodPost, callback.URL+"/generate",
		strings.NewReader(`{"rid":"job-1","input_ids":[1,2],"routed_dp_rank":9,"stream":true}`))
	require.NoError(t, err)
	type generateResult struct {
		status int
		err    error
	}
	generated := make(chan generateResult, 1)
	go func() {
		resp, err := callback.Client().Do(req)
		if err != nil {
			generated <- generateResult{err: err}
			return
		}
		defer resp.Body.Close()
		generated <- generateResult{status: resp.StatusCode}
		// Keep the client stream open while the test checks the abort.
		<-generateCtx.Done()
	}()
	select {
	case got := <-generated:
		require.NoError(t, got.err)
		require.Equal(t, http.StatusOK, got.status)
	case <-ctx.Done():
		t.Fatal("generate did not send response headers")
	}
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

func TestSGLangTokenArrayCompletionsHandOffToDecode(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	prefillRoom := make(chan int64, 1)
	finishPrefill := make(chan struct{})
	type connectionKey struct{}
	prefillConnection := make(chan net.Conn, 1)
	probeConnection := make(chan net.Conn, 1)
	worker := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			probeConnection <- r.Context().Value(connectionKey{}).(net.Conn)
			w.WriteHeader(http.StatusOK)
			return
		}
		var body struct {
			InputIDs      []int  `json:"input_ids"`
			Prompt        []int  `json:"prompt"`
			BootstrapHost string `json:"bootstrap_host"`
			BootstrapPort int    `json:"bootstrap_port"`
			BootstrapRoom *int64 `json:"bootstrap_room"`
			Stream        bool   `json:"stream"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.BootstrapRoom == nil || body.BootstrapPort == 0 {
			t.Errorf("invalid worker request: %+v, error %v", body, err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		switch phase := r.Header.Get(reqcommon.EPPProfileHeaderKey); phase {
		case gateway.PhasePrefill:
			if r.URL.Path != reqcommon.PathSGLangGenerate || len(body.InputIDs) != 2 || !body.Stream || body.BootstrapHost != "127.0.0.1" {
				t.Errorf("invalid prefill request to %s: %+v", r.URL.Path, body)
			}
			prefillRoom <- *body.BootstrapRoom
			prefillConnection <- r.Context().Value(connectionKey{}).(net.Conn)
			w.Header().Set(routing.PrefillEndpointHeader, "192.0.2.1:30000")
			w.Header().Set("Content-Type", "text/event-stream")
			if err := http.NewResponseController(w).Flush(); err != nil {
				t.Errorf("flushing prefill headers: %v", err)
				return
			}
			select {
			case <-finishPrefill:
				_, _ = io.WriteString(w, "data: [DONE]\n\n")
			case <-r.Context().Done():
			case <-ctx.Done():
			}
		case gateway.PhaseDecode:
			if r.URL.Path != reqcommon.PathCompletions || len(body.Prompt) != 2 || body.Stream || body.BootstrapHost != "192.0.2.1" {
				t.Errorf("invalid decode request to %s: %+v", r.URL.Path, body)
			}
			select {
			case room := <-prefillRoom:
				if *body.BootstrapRoom != room {
					t.Errorf("decode used bootstrap room %d, want %d", *body.BootstrapRoom, room)
				}
			case <-ctx.Done():
				return
			}
			w.Header().Set("Connection", "close")
			_, _ = io.WriteString(w, `{"choices":[{"text":"generated"}]}`)
		default:
			t.Errorf("unexpected worker phase %q", phase)
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	worker.Config.ConnContext = func(ctx context.Context, conn net.Conn) context.Context {
		return context.WithValue(ctx, connectionKey{}, conn)
	}
	worker.Start()
	t.Cleanup(worker.Close)

	gw := gateway.New(config.GatewayConfig{Address: worker.URL})
	params := map[string]any{steps.ParamKVConnector: kv.SGLang}
	prefill, err := steps.NewPrefillStep(gw, params)
	require.NoError(t, err)
	decode, err := steps.NewDecodeStep(gw, params)
	require.NoError(t, err)
	var prefillStream *pipeline.SGLangPrefillStream
	capturePrefill := stubStep{name: "capture-prefill", fn: func(_ context.Context, req *pipeline.RequestContext) error {
		prefillStream = req.SGLangHTTPPrefillStream
		return nil
	}}
	srv, err := New(config.ServerConfig{Loopback: config.LoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: "127.0.0.1:30000",
		CallbackAddr: "127.0.0.1:0",
	}}, pipeline.New([]pipeline.Step{prefill, capturePrefill, decode}), gw)
	require.NoError(t, err)
	requestCtx, cancelRequest := context.WithCancel(ctx)
	defer cancelRequest()
	req := httptest.NewRequestWithContext(requestCtx, http.MethodPost, reqcommon.PathCompletions,
		strings.NewReader(`{"prompt":[1,2]}`))
	resp := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(resp, req)
	require.Equal(t, http.StatusOK, resp.Code)
	require.JSONEq(t, `{"choices":[{"text":"generated"}]}`, resp.Body.String())

	cancelRequest()
	close(finishPrefill)
	require.NotNil(t, prefillStream)
	select {
	case <-prefillStream.Done():
	case <-ctx.Done():
		t.Fatal("prefill did not finish")
	}
	probe, err := gw.Request(ctx, http.MethodGet, pathSGLangHealth, nil, nil)
	require.NoError(t, err)
	require.NoError(t, probe.Body.Close())
	require.Same(t, <-prefillConnection, <-probeConnection, "gateway must reuse the drained prefill connection")
}

func TestSGLangCallbackPrefillStreamFailureCancelsDecode(t *testing.T) {
	for _, tc := range []struct {
		name          string
		sseError      bool
		decodeHeaders bool
	}{
		{name: "truncated_prefill"},
		{name: "prefill_error_event", sseError: true},
		{name: "prefill_error_after_decode_headers", sseError: true, decodeHeaders: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			testSGLangCallbackPrefillStreamFailure(t, tc.sseError, tc.decodeHeaders)
		})
	}
}

func testSGLangCallbackPrefillStreamFailure(t *testing.T, sseError, decodeHeaders bool) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	decodeStarted := make(chan struct{})
	failPrefill := make(chan struct{})
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
		case gateway.PhasePrefill:
			w.Header().Set(routing.PrefillEndpointHeader, "192.0.2.1:30000")
			w.Header().Set("Content-Type", "text/event-stream")
			if !sseError {
				w.Header().Set("Content-Length", "100")
			}
			w.WriteHeader(http.StatusOK)
			if err := http.NewResponseController(w).Flush(); err != nil {
				t.Errorf("flushing prefill headers: %v", err)
				return
			}
			select {
			case <-failPrefill:
				if sseError {
					_, _ = io.WriteString(w, "data: {\"error\":{\"message\":\"prefill failed\"}}\n\ndata: [DONE]\n\n")
				}
			case <-ctx.Done():
			}
		case gateway.PhaseDecode:
			if decodeHeaders {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {}\n\n")
				if err := http.NewResponseController(w).Flush(); err != nil {
					t.Errorf("flushing decode headers: %v", err)
				}
			}
			close(decodeStarted)
			<-ctx.Done()
		default:
			t.Error("unexpected worker phase")
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	t.Cleanup(worker.Close)

	gw := gateway.New(config.GatewayConfig{Address: worker.URL})
	params := map[string]any{steps.ParamKVConnector: kv.SGLang}
	prefill, err := steps.NewPrefillStep(gw, params)
	require.NoError(t, err)
	decode, err := steps.NewDecodeStep(gw, params)
	require.NoError(t, err)
	srv, err := New(config.ServerConfig{Loopback: config.LoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: "127.0.0.1:30000",
		CallbackAddr: "127.0.0.1:0",
	}},
		pipeline.New([]pipeline.Step{prefill, decode}), gw)
	require.NoError(t, err)
	callback := httptest.NewServer(srv.callbackServer.Handler)
	t.Cleanup(callback.Close)

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, callback.URL+reqcommon.PathSGLangGenerate,
		strings.NewReader(`{"input_ids":[1,2]}`))
	require.NoError(t, err)
	if !decodeHeaders {
		go func() {
			select {
			case <-decodeStarted:
				close(failPrefill)
			case <-ctx.Done():
			}
		}()
	}
	resp, err := callback.Client().Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	if decodeHeaders {
		require.Equal(t, http.StatusOK, resp.StatusCode)
		close(failPrefill)
		body, err := io.ReadAll(resp.Body)
		require.ErrorIs(t, err, io.ErrUnexpectedEOF)
		require.Contains(t, string(body), "data: {}")
		return
	}
	require.Equal(t, http.StatusBadGateway, resp.StatusCode)
	require.NoError(t, ctx.Err())
	select {
	case <-failPrefill:
	default:
		t.Fatal("callback failed before the prefill worker interrupted decode")
	}
}

func TestServePreservesCallbackListenerError(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	lc := net.ListenConfig{}
	public, err := lc.Listen(ctx, "tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	defer public.Close()
	callback, err := lc.Listen(ctx, "tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	require.NoError(t, callback.Close())

	srv, err := New(config.ServerConfig{Loopback: config.LoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: "127.0.0.1:30000",
		CallbackAddr: callback.Addr().String(),
	}}, pipeline.New(nil), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)
	result := make(chan error, 1)
	go func() { result <- srv.serveWithCallback(ctx, public, callback) }()
	select {
	case err := <-result:
		require.ErrorIs(t, err, net.ErrClosed)
		require.ErrorContains(t, err, "callback listener")
	case <-ctx.Done():
		t.Fatal("callback listener failure did not stop Serve")
	}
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
	callbackAddr := callback.Addr().String()
	require.NoError(t, callback.Close())

	sidecarEntered := make(chan struct{})
	sendCallback := make(chan struct{})
	sidecar := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(sidecarEntered)
		select {
		case <-sendCallback:
		case <-ctx.Done():
			return
		}
		req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, "http://"+callbackAddr+"/generate",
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
	srv, err := New(config.ServerConfig{Loopback: config.LoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: sidecar.Listener.Addr().String(),
		CallbackAddr: callbackAddr,
	}},
		pipeline.New([]pipeline.Step{decode}), gw)
	require.NoError(t, err)
	serveDone := make(chan error, 1)
	defer srv.callbackServer.Close()
	go func() { serveDone <- srv.Serve(ctx, public) }()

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
	publicClosed := make(chan struct{})
	srv.httpServer.RegisterOnShutdown(func() { close(publicClosed) })
	shutdownDone := make(chan error, 1)
	go func() { shutdownDone <- srv.Shutdown(ctx) }()
	select {
	case <-publicClosed:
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

	select {
	case err := <-serveDone:
		require.ErrorIs(t, err, http.ErrServerClosed)
	case <-ctx.Done():
		t.Fatal("listeners did not stop")
	}

	conn, err := (&net.Dialer{}).DialContext(ctx, "tcp4", callbackAddr)
	if conn != nil {
		_ = conn.Close()
	}
	require.Error(t, err)
}
