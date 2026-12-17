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
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

func TestSGLangCallbackRoutes(t *testing.T) {
	settings := `{
 "served_model_name":"frontend","incremental_streaming_output":false,"supports_inline_system":true,
 "allow_auto_truncate":true,"completion_template":"template","context_length":4096,
 "default_chat_template_kwargs":{"thinking":true},"enable_cache_report":true,
 "supports_mistral_common_thinking":true,"reasoning_parser":"parser","return_input_ids":true,
 "return_output_ids":true,"sampling_defaults":"model","stream_response_default_include_usage":true,
 "tokenizer_metrics_custom_labels_header":"x-labels","tokenizer_metrics_allowed_custom_labels":["tenant"],
 "tool_call_parser":"tools"}`
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/server_info":
			_, _ = io.WriteString(w, strings.TrimSuffix(settings, "}")+`,"kv_events":{},"disaggregation_mode":"decode","enable_http2":true,"grpc_port":1234,"dp_size":8}`)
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

	reg := newMetricsRegistry(t)
	var generated *pipeline.RequestContext
	step := stubStep{name: "generate", fn: func(_ context.Context, req *pipeline.RequestContext) error {
		generated = req
		req.ResponseWriter.WriteHeader(http.StatusCreated)
		return nil
	}}
	srv, err := New(config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: "127.0.0.1:30000",
		CallbackAddr: "127.0.0.1:8081",
	}},
		pipeline.New([]pipeline.Step{step}), gateway.New(config.GatewayConfig{Address: worker.URL}))
	require.NoError(t, err)

	for _, tc := range []struct {
		name, method, path, body string
		status                   int
		response                 string
	}{
		{"generate", http.MethodPost, "/generate", `{"input_ids":[1,2],"bootstrap_host":"example.invalid"}`, http.StatusCreated, ""},
		{"server_info", http.MethodGet, "/server_info", "", http.StatusOK, settings},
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
	require.Zero(t, histogramCount(t, reg, "llm_d_coordinator_request_duration_seconds", nil))
	require.Zero(t, histogramCount(t, reg, "llm_d_coordinator_orchestration_overhead_seconds", nil))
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
			Stream        bool   `json:"stream"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil || body.RID != "job-1" || len(body.InputIDs) != 2 {
			t.Errorf("worker received unexpected generate body: %+v, error %v", body, err)
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if body.BootstrapPort == 0 || body.BootstrapRoom == nil {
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
	steps.EnableLoopback([]pipeline.Step{prefill})
	decode, err := steps.NewDecodeStep(gw, params)
	require.NoError(t, err)
	capture := stubStep{name: "capture", fn: func(ctx context.Context, _ *pipeline.RequestContext) error {
		requestContext <- ctx
		return nil
	}}
	srv, err := New(config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: "127.0.0.1:30000",
		CallbackAddr: "127.0.0.1:8081",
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
		strings.NewReader(`{"rid":"job-1","input_ids":[1,2],"stream":true}`))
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
	steps.EnableLoopback([]pipeline.Step{prefill})
	decode, err := steps.NewDecodeStep(gw, params)
	require.NoError(t, err)
	var prefillStream *pipeline.SGLangPrefillStream
	capturePrefill := stubStep{name: "capture-prefill", fn: func(_ context.Context, req *pipeline.RequestContext) error {
		prefillStream = req.SGLangHTTPPrefillStream
		return nil
	}}
	srv, err := New(config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: "127.0.0.1:30000",
		CallbackAddr: "127.0.0.1:8081",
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
		name, event   string
		status        int
		decodeHeaders bool
	}{
		{"truncated_prefill", "", 502, false},
		{"prefill_error_event", `{"error":{"message":"prefill failed"}}`, 502, false},
		{"prefill_error_after_decode_headers", `{"error":{"message":"prefill failed"}}`, 200, true},
		{"bad_request", `{"error":{"code":400}}`, 400, false},
		{"unprocessable", `{"error":{"code":422}}`, 422, false},
		{"unavailable", `{"error":{"code":503}}`, 502, false},
		{"abort_400", `{"meta_info":{"finish_reason":{"type":"abort","status_code":400}}}`, 400, false},
		{"abort_503", `{"meta_info":{"finish_reason":{"type":"abort","status_code":503}}}`, 502, false},
		{"abort_400_after_headers", `{"meta_info":{"finish_reason":{"type":"abort","status_code":400}}}`, 200, true},
		{"abort_503_after_headers", `{"meta_info":{"finish_reason":{"type":"abort","status_code":503}}}`, 200, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			testSGLangCallbackPrefillStreamFailure(t, tc.event, tc.status, tc.decodeHeaders)
		})
	}
}

func testSGLangCallbackPrefillStreamFailure(t *testing.T, event string, status int, decodeHeaders bool) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	decodeStarted := make(chan struct{})
	decodeCancelled := make(chan struct{})
	failPrefill := make(chan struct{})
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get(reqcommon.EPPProfileHeaderKey) {
		case gateway.PhasePrefill:
			w.Header().Set(routing.PrefillEndpointHeader, "192.0.2.1:30000")
			w.Header().Set("Content-Type", "text/event-stream")
			if event == "" {
				w.Header().Set("Content-Length", "100")
			}
			w.WriteHeader(http.StatusOK)
			if err := http.NewResponseController(w).Flush(); err != nil {
				t.Errorf("flushing prefill headers: %v", err)
				return
			}
			select {
			case <-failPrefill:
				if event != "" {
					_, _ = io.WriteString(w, "data: "+event+"\n\ndata: [DONE]\n\n")
				}
			case <-ctx.Done():
			}
		case gateway.PhaseDecode:
			_, _ = io.Copy(io.Discard, r.Body)
			if decodeHeaders {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, "data: {}\n\n")
				if err := http.NewResponseController(w).Flush(); err != nil {
					t.Errorf("flushing decode headers: %v", err)
				}
			}
			close(decodeStarted)
			select {
			case <-r.Context().Done():
				close(decodeCancelled)
			case <-ctx.Done():
			}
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
	steps.EnableLoopback([]pipeline.Step{prefill})
	decode, err := steps.NewDecodeStep(gw, params)
	require.NoError(t, err)
	srv, err := New(config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: "127.0.0.1:30000",
		CallbackAddr: "127.0.0.1:8081",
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
	require.Equal(t, status, resp.StatusCode)
	if decodeHeaders {
		close(failPrefill)
		body, err := io.ReadAll(resp.Body)
		require.ErrorIs(t, err, io.ErrUnexpectedEOF)
		require.Contains(t, string(body), "data: {}")
	}

	select {
	case <-decodeCancelled:
	case <-ctx.Done():
		t.Fatal("decode request was not cancelled")
	}
	require.NoError(t, ctx.Err())
	select {
	case <-failPrefill:
	default:
		t.Fatal("callback failed before the prefill worker interrupted decode")
	}
}

func TestServeRejectsBoundFrontendAddress(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	public, err := (&net.ListenConfig{}).Listen(ctx, "tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	defer public.Close()
	cfg := config.ServerConfig{ListenAddr: "127.0.0.1:0", Loopback: config.FrontendLoopbackConfig{
		Engine: config.LoopbackEngineSGLang, FrontendAddr: public.Addr().String(), CallbackAddr: "127.0.0.1:8081",
	}}
	srv, err := New(cfg, pipeline.New(nil), gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)
	result := make(chan error, 1)
	go func() { result <- srv.Serve(ctx, public) }()
	select {
	case err := <-result:
		require.ErrorContains(t, err, "server.listen_addr")
	case <-ctx.Done():
		t.Fatal("Serve did not reject the bound frontend address")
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

	srv, err := New(config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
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
		require.ErrorContains(t, err, "generation callback")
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

	paths := make(chan string, 1)
	step := stubStep{name: "generate", fn: func(_ context.Context, req *pipeline.RequestContext) error {
		paths <- req.OriginalPath
		_, err := io.WriteString(req.ResponseWriter, `{"text":"generated"}`)
		return err
	}}
	srv, err := New(config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
		Engine:       config.LoopbackEngineSGLang,
		FrontendAddr: sidecar.Listener.Addr().String(),
		CallbackAddr: callbackAddr,
	}},
		pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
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
		require.Equal(t, reqcommon.PathSGLangGenerate, <-paths)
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

func TestSGLangCallbackInvalidRID(t *testing.T) {
	for _, tc := range []struct{ name, body string }{
		{"numeric", `{"input_ids":[1],"rid":1}`},
		{"numeric_array", `{"input_ids":[1],"rid":[1]}`},
		{"mixed_array", `{"input_ids":[1],"rid":["a",1]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			called := false
			step := stubStep{name: "generate", fn: func(context.Context, *pipeline.RequestContext) error {
				called = true
				return nil
			}}
			srv := newTestServer(nil)
			srv.pipeline = pipeline.New([]pipeline.Step{step})
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathSGLangGenerate, strings.NewReader(tc.body))
			srv.sglangCallbackHandler(nil).ServeHTTP(rec, req)
			require.Equal(t, http.StatusBadRequest, rec.Code)
			require.False(t, called)
		})
	}
}

func TestSGLangCallbackSharedRIDAndAbortAll(t *testing.T) {
	var wg sync.WaitGroup
	defer wg.Wait()
	started := make(chan context.Context, 1)
	step := stubStep{name: "generate", fn: func(ctx context.Context, _ *pipeline.RequestContext) error {
		started <- ctx
		<-ctx.Done()
		return ctx.Err()
	}}
	srv := newTestServer(nil)
	srv.pipeline = pipeline.New([]pipeline.Step{step})
	handler := srv.sglangCallbackHandler(nil)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	var responses []*httptest.ResponseRecorder
	start := func(body string) context.Context {
		t.Helper()
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathSGLangGenerate, strings.NewReader(body))
		rec := httptest.NewRecorder()
		responses = append(responses, rec)
		wg.Go(func() { handler.ServeHTTP(rec, req) })
		select {
		case active := <-started:
			return active
		case <-ctx.Done():
			t.Fatal("generate did not start")
			return nil
		}
	}
	abort := func(body string) {
		t.Helper()
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, pathSGLangAbort, strings.NewReader(body)))
		require.Equal(t, http.StatusOK, rec.Code)
	}
	first := start(`{"input_ids":[1],"rid":["shared","other"]}`)
	second := start(`{"input_ids":[2],"rid":"shared"}`)
	anonymous := start(`{"input_ids":[3]}`)
	abort(`{"rid":"shared"}`)
	require.ErrorIs(t, first.Err(), context.Canceled)
	require.ErrorIs(t, second.Err(), context.Canceled)
	require.NoError(t, anonymous.Err())
	abort(`{"abort_all":true}`)
	require.ErrorIs(t, anonymous.Err(), context.Canceled)
	wg.Wait()
	for _, rec := range responses {
		require.Equal(t, http.StatusRequestTimeout, rec.Code)
	}
}

type statusRecorder struct {
	*httptest.ResponseRecorder
	statuses []int
}

func (w *statusRecorder) WriteHeader(status int) {
	w.statuses = append(w.statuses, status)
	w.ResponseRecorder.WriteHeader(status)
}

func TestSGLangCallbackPromotesSharedRID(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	started := make(chan struct{}, 1)
	finish := make(chan struct{})
	step := stubStep{name: "generate", fn: func(ctx context.Context, req *pipeline.RequestContext) error {
		req.ResponseWriter.WriteHeader(http.StatusOK)
		started <- struct{}{}
		if req.Model == "first" {
			select {
			case <-finish:
				return nil
			case <-ctx.Done():
			}
		}
		<-ctx.Done()
		return ctx.Err()
	}}
	srv := newTestServer(nil)
	srv.pipeline = pipeline.New([]pipeline.Step{step})
	c := &sglangCallback{server: srv, all: make(map[*sglangCallbackRequest]struct{}), byRID: make(map[string]ridBucket)}
	start := func(model string) func() {
		t.Helper()
		rec := &statusRecorder{ResponseRecorder: httptest.NewRecorder()}
		w := newCountingResponseWriter(rec)
		req := &pipeline.RequestContext{Model: model, ResponseWriter: w, Body: map[string]any{sglangRID: []any{"a", "a"}}}
		done := make(chan error, 1)
		go func() { done <- c.execute(ctx, w, req) }()
		select {
		case <-started:
		case <-ctx.Done():
			t.Fatal("generate did not start")
		}
		return func() {
			t.Helper()
			select {
			case err := <-done:
				require.NoError(t, err)
				require.Equal(t, []int{http.StatusOK}, rec.statuses)
				require.Empty(t, rec.Body.String())
			case <-ctx.Done():
				t.Fatal("generate did not finish")
			}
		}
	}
	bucket := func() ridBucket {
		c.mu.Lock()
		defer c.mu.Unlock()
		return c.byRID["a"]
	}
	abort := func() {
		t.Helper()
		rec := httptest.NewRecorder()
		c.abort(rec, httptest.NewRequest(http.MethodPost, pathSGLangAbort, strings.NewReader(`{"rid":"a"}`)))
		require.Equal(t, http.StatusOK, rec.Code)
	}
	first := start("first")
	second := start("second")
	shared := bucket()
	require.Len(t, shared.rest, 1)
	survivor := shared.rest[0]
	close(finish)
	first()
	require.Same(t, survivor, bucket().first)
	require.Empty(t, bucket().rest)
	abort()
	second()
	require.Empty(t, c.byRID)
	reused := start("reused")
	abort()
	reused()
	require.Empty(t, c.byRID)
	require.Empty(t, c.all)
}

func TestSGLangGeneratePublicMetrics(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		public     bool
	}{
		{"callback_over_limit", `{"input_ids":[1,2,3]}`, false},
		{"callback_named_over_limit", `{"model":"m","input_ids":[1,2,3]}`, false},
		{"public_over_limit", `{"model":"m","input_ids":[1,2,3]}`, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			for _, model := range []string{"", "m"} {
				coordmetrics.IncRequestRunning(model)
				coordmetrics.DecRequestRunning(model)
			}
			running := func(model string) float64 {
				return promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": model}))
			}
			var unknown, named float64
			var count int
			step := stubStep{name: "generate", fn: func(_ context.Context, req *pipeline.RequestContext) error {
				unknown, named = running(coordmetrics.ModelUnknown), running("m")
				value, _ := reqcommon.FieldValue(req.Body, reqcommon.FieldInputIDs)
				ids, _ := value.([]any)
				count = len(ids)
				if count > 2 {
					return pipeline.ErrBadRequest
				}
				return nil
			}}
			srv, err := New(config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
				Engine: config.LoopbackEngineSGLang, FrontendAddr: "127.0.0.1:30000", CallbackAddr: "127.0.0.1:8081",
			}}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, err)
			handler := srv.callbackServer.Handler
			if tc.public {
				handler = srv.httpServer.Handler
			}
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathSGLangGenerate, strings.NewReader(tc.body)))
			require.Equal(t, http.StatusBadRequest, rec.Code)
			require.Equal(t, 3, count)
			require.Zero(t, unknown)
			require.Zero(t, running(coordmetrics.ModelUnknown))
			require.Zero(t, running("m"))
			if !tc.public {
				require.Zero(t, named)
				require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_request_error_total"))
				return
			}
			require.Equal(t, 1.0, named)
			labels := map[string]string{"model_name": "m", "error_code": coordmetrics.ErrorCodeBadRequest}
			require.Equal(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", labels)))
		})
	}
}

type sglangWorkerTransport struct {
	paths  []string
	phases []string
	bodies []map[string]any
}

func (w *sglangWorkerTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	defer r.Body.Close()
	var body map[string]any
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		return nil, err
	}
	phase := r.Header.Get(reqcommon.EPPProfileHeaderKey)
	w.paths = append(w.paths, r.URL.Path)
	w.phases = append(w.phases, phase)
	w.bodies = append(w.bodies, body)
	rec := httptest.NewRecorder()
	switch {
	case phase == gateway.PhasePrefill && r.URL.Path == reqcommon.PathCompletions:
		_, _ = io.WriteString(rec, `{"kv_transfer_params":{"bootstrap_room":42}}`)
	case phase == gateway.PhasePrefill:
		rec.Header().Set(routing.PrefillEndpointHeader, "192.0.2.1:30000")
		rec.Header().Set(routing.PrefillDataParallelRankHeader, "2")
		rec.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(rec, "data: [DONE]\n\n")
	default:
		_, _ = io.WriteString(rec, `{"text":"ok"}`)
	}
	return rec.Result(), nil
}

func newSGLangCompletionsServer(t *testing.T) (*Server, *sglangWorkerTransport) {
	t.Helper()
	worker := &sglangWorkerTransport{}
	transport := &http.Transport{}
	transport.RegisterProtocol("http", worker)
	gw := gateway.NewWithTransport(transport, stubGatewayURL)
	cfg := &config.Config{Server: config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
		Engine: config.LoopbackEngineSGLang, FrontendAddr: "127.0.0.1:30000", CallbackAddr: "127.0.0.1:8081",
	}}, Pipeline: config.PipelineConfig{KVConnector: kv.SGLang, Steps: []config.StepConfig{
		{Type: steps.PrefillStepName}, {Type: steps.DecodeStepName},
	}}}
	p, err := builder.Build(cfg, gw)
	require.NoError(t, err)
	srv, err := New(cfg.Server, p, gw)
	require.NoError(t, err)

	return srv, worker
}

func TestSGLangCompletionsParallelChoices(t *testing.T) {
	srv, worker := newSGLangCompletionsServer(t)
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathCompletions, strings.NewReader(`{"prompt":[1,2],"n":2}`))
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, req)
	require.Equal(t, http.StatusBadRequest, rec.Code)
	require.Empty(t, worker.paths)
}

func TestSGLangCompletionsMinimum(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		minimum    float64
	}{
		{"absent", `{"prompt":[1]}`, 0},
		{"zero", `{"prompt":[1],"min_tokens":0,"sampling_params":{"min_new_tokens":2}}`, 0},
		{"one", `{"prompt":[1],"min_tokens":1}`, 1},
		{"two", `{"prompt":[1],"min_tokens":2}`, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, worker := newSGLangCompletionsServer(t)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathCompletions, strings.NewReader(tc.body))
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.Len(t, worker.bodies, 2)
			sampling := worker.bodies[0]["sampling_params"].(map[string]any)
			require.Equal(t, tc.minimum, sampling["min_new_tokens"])
			require.Equal(t, float64(1), sampling["temperature"])
			var original map[string]any
			require.NoError(t, json.Unmarshal([]byte(tc.body), &original))
			require.Equal(t, original["min_tokens"], worker.bodies[1]["min_tokens"])
		})
	}
}

func TestSGLangCompletionsWithLoopback(t *testing.T) {
	srv, worker := newSGLangCompletionsServer(t)
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathCompletions, strings.NewReader(`{
		"prompt":[[1,2],[3]], "n":1, "max_tokens":4, "temperature":0.4, "top_p":0.8, "seed":42, "stop":["end"], "regex":"[a-z]+", "logprobs":3,
		"sampling_params":{"max_new_tokens":12,"min_new_tokens":2,"top_k":7,"temperature":0},
		"bootstrap_host":"client","bootstrap_room":-1,"bootstrap_port":-1
	}`))
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, req)
	require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
	require.Equal(t, []string{gateway.PhasePrefill, gateway.PhaseDecode}, worker.phases)
	require.Equal(t, []string{reqcommon.PathSGLangGenerate, reqcommon.PathCompletions}, worker.paths)

	tokens := []any{[]any{float64(1), float64(2)}, []any{float64(3)}}
	prefill, decode := worker.bodies[0], worker.bodies[1]
	require.Equal(t, tokens, prefill["input_ids"])
	require.Equal(t, true, prefill["stream"])
	require.Equal(t, tokens, decode["prompt"])
	require.Equal(t, "192.0.2.1", decode["bootstrap_host"])
	require.Contains(t, decode, "bootstrap_port")
	require.IsType(t, float64(0), prefill["bootstrap_room"])
	require.NotEqual(t, float64(-1), prefill["bootstrap_room"])
	require.Equal(t, prefill["bootstrap_room"], decode["bootstrap_room"])
	require.Equal(t, "127.0.0.1", prefill["bootstrap_host"])
	require.NotEqual(t, float64(-1), prefill["bootstrap_port"])
	require.Equal(t, prefill["bootstrap_port"], decode["bootstrap_port"])
	require.Equal(t, map[string]any{
		"min_new_tokens": float64(1), "n": float64(1), "min_p": float64(0),
		"frequency_penalty": float64(0), "presence_penalty": float64(0), "repetition_penalty": float64(1),
		"ignore_eos": false, "skip_special_tokens": true, "no_stop_trim": false,
		"stop_token_ids": nil, "stop_regex": nil, "json_schema": nil, "ebnf": nil, "logit_bias": nil, "custom_params": nil,
		"max_new_tokens": float64(1), "top_k": float64(-1), "temperature": 0.4, "top_p": 0.8,
		"sampling_seed": float64(42), "stop": []any{"end"}, "regex": "[a-z]+",
	}, prefill["sampling_params"])
	require.Equal(t, true, prefill["return_logprob"])
	require.Equal(t, float64(3), prefill["top_logprobs_num"])
	require.Equal(t, float64(42), decode["seed"])
	require.Equal(t, "[a-z]+", decode["regex"])
	require.Equal(t, 0.4, decode["temperature"])
	require.Equal(t, float64(4), decode["max_tokens"])
	require.Equal(t, map[string]any{"temperature": float64(0), "max_new_tokens": float64(12), "min_new_tokens": float64(2), "top_k": float64(7)}, decode["sampling_params"])
	require.Equal(t, float64(2), decode["disagg_prefill_dp_rank"])
	require.NotContains(t, decode, reqcommon.FieldKVTransferParams)
}

func TestSGLangCompletionsGrammar(t *testing.T) {
	for _, tc := range []struct {
		name, field, key, want string
	}{
		{"ebnf", `"ebnf":"root ::= 'a'"`, "ebnf", "root ::= 'a'"},
		{"json_schema", `"json_schema":"{}"`, "json_schema", "{}"},
		{"json_object", `"response_format":{"type":"json_object"}`, "json_schema", `{"type":"object"}`},
		{"response_schema", `"response_format":{"type":"json_schema","json_schema":{"name":"test","schema":{"type":"string"}}}`, "json_schema", `{"type":"string"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			worker := &sglangWorkerTransport{}
			transport := &http.Transport{}
			transport.RegisterProtocol("http", worker)
			step, err := steps.NewPrefillStep(gateway.NewWithTransport(transport, stubGatewayURL), map[string]any{steps.ParamKVConnector: kv.SGLang})
			require.NoError(t, err)
			steps.EnableLoopback([]pipeline.Step{step})
			body, err := decodeRequestBody([]byte(`{"prompt":[1],` + tc.field + `}`))
			require.NoError(t, err)
			req := &pipeline.RequestContext{OriginalPath: reqcommon.PathCompletions, Body: body}
			require.NoError(t, step.Execute(t.Context(), req))
			t.Cleanup(req.SGLangHTTPPrefillStream.Close)
			require.Subset(t, worker.bodies[0]["sampling_params"], map[string]any{"max_new_tokens": float64(1), tc.key: tc.want})
		})
	}
}

func TestSGLangCompletionsWithoutLoopback(t *testing.T) {
	for _, tc := range []struct {
		name   string
		prompt any
	}{
		{"text", "hello"},
		{"tokens", []any{float64(1), float64(2)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			worker := &sglangWorkerTransport{}
			transport := &http.Transport{}
			transport.RegisterProtocol("http", worker)
			gw := gateway.NewWithTransport(transport, stubGatewayURL)
			cfg := &config.Config{Pipeline: config.PipelineConfig{KVConnector: kv.SGLang, Steps: []config.StepConfig{
				{Type: steps.PrefillStepName}, {Type: steps.DecodeStepName},
			}}}
			p, err := builder.Build(cfg, gw)
			require.NoError(t, err)
			srv, err := New(cfg.Server, p, gw)
			require.NoError(t, err)
			body, err := json.Marshal(map[string]any{"model": "m", "prompt": tc.prompt, "max_tokens": 8})
			require.NoError(t, err)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathCompletions, strings.NewReader(string(body)))
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.Equal(t, []string{reqcommon.PathCompletions, reqcommon.PathCompletions}, worker.paths)
			require.Equal(t, []string{gateway.PhasePrefill, gateway.PhaseDecode}, worker.phases)
			for _, b := range worker.bodies {
				require.Equal(t, tc.prompt, b["prompt"])
				require.NotContains(t, b, "bootstrap_room")
				require.NotContains(t, b, "bootstrap_port")
				require.NotContains(t, b, "bootstrap_host")
				require.NotContains(t, b, "disagg_prefill_dp_rank")
			}
			prefill := worker.bodies[0]
			require.Equal(t, float64(1), prefill["max_tokens"])
			params := prefill[reqcommon.FieldKVTransferParams]
			require.Contains(t, params, "bootstrap_room")
			require.Contains(t, params, "bootstrap_port")
			require.Equal(t, map[string]any{"bootstrap_room": float64(42)}, worker.bodies[1][reqcommon.FieldKVTransferParams])
		})
	}
}

func TestSGLangGenerateAdmission(t *testing.T) {
	reg := newMetricsRegistry(t)
	for _, tc := range []struct {
		name, body    string
		public        bool
		limit, status int
	}{
		{"callback_over_limit", `{"input_ids":[1,2,3]}`, false, 2, 400},
		{"public_over_limit", `{"input_ids":[1,2,3]}`, true, 2, 400},
		{"empty", `{"input_ids":[]}`, false, 2, 400},
		{"null_text", `{"model":"m","text":null,"input_ids":[1]}`, false, 2, 200},
		{"unlimited_empty", `{"model":"m","input_ids":[]}`, false, 0, 200},
		{"unlimited_text", `{"model":"m","text":"hello"}`, false, 0, 200},
		{"unlimited_batch", `{"model":"m","input_ids":[[1],[2,3]]}`, false, 0, 200},
		{"unlimited", `{"model":"m","input_ids":[1,2,3]}`, false, 0, 200},
		{"batch", `{"input_ids":[[1,2,3]]}`, false, 2, 400},
		{"text", `{"text":"hello"}`, false, 2, 400},
		{"mixed_text", `{"text":"hello","input_ids":[1]}`, false, 2, 400},
		{"embeddings", `{"input_embeds":[[1]],"input_ids":[1]}`, false, 2, 400},
		{"callback_at_limit", `{"model":"m","input_ids":[1,2]}`, false, 2, 200},
		{"public_at_limit", `{"model":"m","input_ids":[1,2]}`, true, 2, 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			worker := &sglangWorkerTransport{}
			transport := &http.Transport{}
			transport.RegisterProtocol("http", worker)
			gw := gateway.NewWithTransport(transport, stubGatewayURL)
			cfg := &config.Config{Server: config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
				Engine: config.LoopbackEngineSGLang, FrontendAddr: "127.0.0.1:30000", CallbackAddr: "127.0.0.1:8081",
			}}, Pipeline: config.PipelineConfig{KVConnector: kv.SGLang, Steps: []config.StepConfig{
				{Type: steps.RenderStepName, Params: map[string]any{"max_total_tokens": tc.limit, "address": stubGatewayURL}},
				{Type: steps.PrefillStepName}, {Type: steps.DecodeStepName},
			}}}
			p, err := builder.Build(cfg, gw)
			require.NoError(t, err)
			srv, err := New(cfg.Server, p, gw)
			require.NoError(t, err)
			handler := srv.callbackServer.Handler
			if tc.public {
				handler = srv.httpServer.Handler
			}
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathSGLangGenerate, strings.NewReader(tc.body))
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)
			require.Equal(t, tc.status, rec.Code, rec.Body.String())
			if tc.status == 400 {
				require.Empty(t, worker.phases)
				return
			}
			require.Equal(t, []string{gateway.PhasePrefill, gateway.PhaseDecode}, worker.phases)
			require.Equal(t, "127.0.0.1", worker.bodies[0]["bootstrap_host"])
			require.Equal(t, "192.0.2.1", worker.bodies[1]["bootstrap_host"])
			require.Equal(t, float64(2), worker.bodies[1]["disagg_prefill_dp_rank"])
		})
	}
	require.Equal(t, uint64(6), histogramCount(t, reg, "llm_d_coordinator_request_input_tokens", map[string]string{"model_name": "m"}))
	require.Equal(t, 11.0, histogramSum(t, reg, "llm_d_coordinator_request_input_tokens", map[string]string{"model_name": "m"}))
}

type probeErrorTransport struct {
	*strings.Reader
	closed bool
}

func (w *probeErrorTransport) RoundTrip(*http.Request) (*http.Response, error) {
	return &http.Response{StatusCode: http.StatusInternalServerError, Body: w}, nil
}

func (w *probeErrorTransport) Close() error {
	w.closed = true
	return nil
}

func TestSGLangCallbackProbeDrainAtTrace(t *testing.T) {
	worker := &probeErrorTransport{Reader: strings.NewReader(strings.Repeat("x", 8192))}
	transport := &http.Transport{}
	transport.RegisterProtocol("http", worker)
	srv, err := New(config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
		Engine: config.LoopbackEngineSGLang, FrontendAddr: "127.0.0.1:30000", CallbackAddr: "127.0.0.1:8081",
	}}, pipeline.New(nil), gateway.NewWithTransport(transport, stubGatewayURL))
	require.NoError(t, err)

	ctx := log.IntoContext(t.Context(), funcr.NewJSON(func(string) {}, funcr.Options{Verbosity: logging.TRACE}))
	rec := httptest.NewRecorder()
	srv.callbackServer.Handler.ServeHTTP(rec, httptest.NewRequestWithContext(ctx, http.MethodGet, "/model_info", nil))
	require.Equal(t, http.StatusBadGateway, rec.Code)
	require.Equal(t, 4096, int(worker.Size())-worker.Len())
	require.True(t, worker.closed)
}

func TestSGLangCallbackStalledWorker(t *testing.T) {
	for _, tc := range []struct {
		name, path   string
		status, want int
	}{
		{"metadata_decode", "/server_info", http.StatusOK, http.StatusBadGateway},
		{"metadata_error", "/model_info", http.StatusInternalServerError, http.StatusBadGateway},
		{"health_error", "/health_generate", http.StatusInternalServerError, http.StatusServiceUnavailable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			flushed := make(chan struct{})
			worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
				w.(http.Flusher).Flush()
				close(flushed)
				<-r.Context().Done()
			}))
			defer worker.Close()

			srv, err := New(config.ServerConfig{ReadTimeout: 200 * time.Millisecond, Loopback: config.FrontendLoopbackConfig{
				Engine: config.LoopbackEngineSGLang, FrontendAddr: "127.0.0.1:30000", CallbackAddr: "127.0.0.1:8081",
			}}, pipeline.New(nil), gateway.New(config.GatewayConfig{Address: worker.URL}))
			require.NoError(t, err)
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()
			rec := httptest.NewRecorder()
			srv.callbackServer.Handler.ServeHTTP(rec, httptest.NewRequestWithContext(ctx, http.MethodGet, tc.path, nil))
			require.NoError(t, ctx.Err())
			select {
			case <-flushed:
			default:
				t.Fatal("worker did not flush headers")
			}
			require.Equal(t, tc.want, rec.Code)
		})
	}
}

func TestSGLangCallbackServerInfoSettings(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		status     int
	}{
		{"empty", "{}", http.StatusBadGateway},
		{"null", "null", http.StatusBadGateway},
		{"missing_streaming_mode", `{"served_model_name":"worker"}`, http.StatusBadGateway},
		{"null_streaming_mode", `{"incremental_streaming_output":null}`, http.StatusBadGateway},
		{"minimal", `{"incremental_streaming_output":true}`, http.StatusOK},
	} {
		t.Run(tc.name, func(t *testing.T) {
			worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = io.WriteString(w, tc.body)
			}))
			defer worker.Close()
			srv, err := New(config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
				Engine: config.LoopbackEngineSGLang, FrontendAddr: "127.0.0.1:30000", CallbackAddr: "127.0.0.1:8081",
			}}, pipeline.New(nil), gateway.New(config.GatewayConfig{Address: worker.URL}))
			require.NoError(t, err)
			rec := httptest.NewRecorder()
			srv.callbackServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/server_info", nil))
			require.Equal(t, tc.status, rec.Code)
		})
	}
}
