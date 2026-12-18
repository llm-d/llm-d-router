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
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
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
		{"server_info", http.MethodGet, "/server_info", "", http.StatusOK, `{"incremental_streaming_output":false}`},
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
			if tc.status == http.StatusOK {
				require.JSONEq(t, tc.body, rec.Body.String())
			}
		})
	}
}
