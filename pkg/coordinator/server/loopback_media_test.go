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
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

const (
	stubImageURL         = "https://images.example.com/cat.png"
	tinyPNGDataURI       = "data:image/png;base64,iVBORw0KGgo="
	chatImageURLBody     = `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"what is this"},{"type":"image_url","image_url":{"url":"` + stubImageURL + `"}}]}]}`
	chatImageDataURIBody = `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"` + tinyPNGDataURI + `"}}]}]}`

	stepDurationMetric = "llm_d_coordinator_step_duration_seconds"
	stepErrorsMetric   = "llm_d_coordinator_step_errors_total"
	requestErrorMetric = "llm_d_coordinator_request_error_total"
)

var imageOnly = []string{string(reqcommon.ModalityImage)}

// inlineStep stands in for replace-media-urls. It rewrites stubImageURL to
// tinyPNGDataURI wherever the body carries it. With err set it fails instead;
// with cancel set it cancels the client request and fails with the context
// error; with unencodable set it adds a body field that cannot be encoded. With
// started set it reports the call there and waits for release first, as a
// download from a slow media host does.
type inlineStep struct {
	calls       atomic.Int32
	err         error
	cancel      context.CancelFunc
	unencodable bool
	started     chan<- struct{}
	release     <-chan struct{}
}

func (s *inlineStep) Name() string { return steps.ReplaceMediaURLsStepName }

func (s *inlineStep) Execute(ctx context.Context, rc *pipeline.RequestContext) error {
	s.calls.Add(1)
	if s.started != nil {
		s.started <- struct{}{}
		select {
		case <-s.release:
		case <-ctx.Done():
			return fmt.Errorf("downloading media: %w", ctx.Err())
		}
	}
	if s.cancel != nil {
		s.cancel()
		return fmt.Errorf("downloading media: %w", ctx.Err())
	}
	if s.err != nil {
		return s.err
	}
	raw, err := reqcommon.MarshalRequestBody(rc.Body)
	if err != nil {
		return err
	}
	var body map[string]any
	if err := json.Unmarshal(bytes.ReplaceAll(raw, []byte(stubImageURL), []byte(tinyPNGDataURI)), &body); err != nil {
		return err
	}
	if s.unencodable {
		body["unencodable"] = math.Inf(1)
	}
	rc.Body = body
	return nil
}

// newMediaLoopbackServer builds a vLLM loopback server with
// server.loopback.forward_media set to forward. Its pipeline is rmu followed by
// callback. When forward_media is set and stub is not nil, the server runs stub
// before the forward in place of rmu.
func newMediaLoopbackServer(t *testing.T, frontend string, forward []string, rmu, stub, callback pipeline.Step) *Server {
	t.Helper()
	cfg := loopbackConfig(frontend)
	cfg.Loopback.ForwardMedia = forward
	srv, err := New(cfg, pipeline.New([]pipeline.Step{rmu, callback}), gateway.New(config.GatewayConfig{Address: stubGatewayURL}), WithWorkerProtocol(config.WorkerProtocolGRPC))
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = srv.httpServer.Close()
		_ = srv.callbackServer.Close()
	})
	if stub != nil && srv.mediaPrefetch != nil {
		srv.mediaPrefetch = stub
	}
	return srv
}

func buildReplaceMediaURLs(t *testing.T, params map[string]any) pipeline.Step {
	t.Helper()
	step, err := pipeline.Build(steps.ReplaceMediaURLsStepName, nil, params)
	require.NoError(t, err)
	return step
}

// An image-only request on any text route is forwarded with its URLs inlined.
func TestLoopbackMediaForwardsInlinedImage(t *testing.T) {
	for _, tc := range []struct {
		name, path, body string
	}{
		{"chat_completions", reqcommon.PathChatCompletions, chatImageURLBody},
		{"responses", reqcommon.PathResponses, `{"model":"m","input":[{"role":"user","content":[{"type":"input_text","text":"what is this"},{"type":"input_image","image_url":"` + stubImageURL + `"}]}]}`},
		{"messages", reqcommon.PathMessages, `{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[{"type":"text","text":"what is this"},{"type":"image","source":{"type":"url","url":"` + stubImageURL + `"}}]}]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			frontend, capture := newCapturingUpstream(t, http.StatusOK, "frontend")
			callback := &capturingStep{}
			stub := &inlineStep{}
			srv := newMediaLoopbackServer(t, frontend.Listener.Addr().String(), imageOnly, buildReplaceMediaURLs(t, nil), stub, callback)
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))

			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.Equal(t, int32(1), stub.calls.Load())
			require.Nil(t, callback.captured, "callback pipeline must not run")
			_, _, _, _, got := capture.get()
			require.JSONEq(t, strings.ReplaceAll(tc.body, stubImageURL, tinyPNGDataURI), string(got))
			require.NotContains(t, string(got), stubImageURL)
		})
	}
}

// A request without media is forwarded byte for byte, with or without
// forward_media, and runs no prefetch.
func TestLoopbackMediaForwardsTextVerbatim(t *testing.T) {
	const textBody = `{"messages":[{"role":"user","content":"hi"}]}`
	for _, tc := range []struct {
		name    string
		forward []string
	}{
		{"without_forward_media", nil},
		{"with_forward_media", imageOnly},
	} {
		t.Run(tc.name, func(t *testing.T) {
			frontend, capture := newCapturingUpstream(t, http.StatusOK, "frontend")
			callback := &capturingStep{}
			stub := &inlineStep{}
			srv := newMediaLoopbackServer(t, frontend.Listener.Addr().String(), tc.forward, buildReplaceMediaURLs(t, nil), stub, callback)
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(textBody)))

			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.Zero(t, stub.calls.Load())
			require.Nil(t, callback.captured)
			_, _, _, _, got := capture.get()
			require.Equal(t, textBody, string(got))
		})
	}
}

// Media requests whose modalities forward_media does not all list, and
// token-array prompts, enter the pipeline directly. The bodies carry inline
// media only, so the pipeline's real replace-media-urls step fetches nothing.
func TestLoopbackMediaUsesPipeline(t *testing.T) {
	const (
		imagePart = `{"type":"image_url","image_url":{"url":"` + tinyPNGDataURI + `"}}`
		videoPart = `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}`
		audioPart = `{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}`
	)
	chat := func(parts ...string) string {
		return `{"model":"m","messages":[{"role":"user","content":[` + strings.Join(parts, ",") + `]}]}`
	}
	for _, tc := range []struct {
		name       string
		forward    []string
		path, body string
	}{
		{"image_without_forward_media", nil, reqcommon.PathChatCompletions, chatImageDataURIBody},
		{"audio", imageOnly, reqcommon.PathResponses, `{"input":[{"role":"user","content":[` + audioPart + `]}]}`},
		{"video", imageOnly, reqcommon.PathChatCompletions, chat(videoPart)},
		{"image_and_audio", imageOnly, reqcommon.PathChatCompletions, chat(imagePart, audioPart)},
		{"image_and_video", imageOnly, reqcommon.PathChatCompletions, chat(imagePart, videoPart)},
		{"tokens", imageOnly, reqcommon.PathCompletions, `{"prompt":[1,2]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			frontend, capture := newCapturingUpstream(t, http.StatusOK, "frontend")
			callback := &capturingStep{}
			stub := &inlineStep{}
			srv := newMediaLoopbackServer(t, frontend.Listener.Addr().String(), tc.forward, buildReplaceMediaURLs(t, nil), stub, callback)
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(tc.body)))

			require.Zero(t, stub.calls.Load())
			method, _, _, _, _ := capture.get()
			require.Empty(t, method, "frontend must not be called")
			require.NotNil(t, callback.captured, "pipeline must run: %s", rec.Body.String())
		})
	}
}

func TestNew_RejectsInvalidForwardMedia(t *testing.T) {
	gw := gateway.New(config.GatewayConfig{Address: stubGatewayURL})
	rmu := buildReplaceMediaURLs(t, nil)
	decode := stubStep{name: "decode"}
	for _, tc := range []struct {
		name, engine, protocol string
		forward                []string
		steps                  []pipeline.Step
		wantErr                string
	}{
		{"sglang", config.LoopbackEngineSGLang, config.WorkerProtocolHTTP, imageOnly, []pipeline.Step{rmu, decode}, `requires server.loopback.engine "vllm"`},
		{"video", config.LoopbackEngineVLLM, config.WorkerProtocolGRPC, []string{"video"}, []pipeline.Step{rmu, decode}, `supports only "image"`},
		{"duplicate", config.LoopbackEngineVLLM, config.WorkerProtocolGRPC, []string{"image", "image"}, []pipeline.Step{rmu, decode}, "twice"},
		{"no_replace_media_urls", config.LoopbackEngineVLLM, config.WorkerProtocolGRPC, imageOnly, []pipeline.Step{decode}, steps.ReplaceMediaURLsStepName},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := loopbackConfig("127.0.0.1:8000")
			cfg.Loopback.Engine = tc.engine
			cfg.Loopback.ForwardMedia = tc.forward
			_, err := New(cfg, pipeline.New(tc.steps), gw, WithWorkerProtocol(tc.protocol))
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
	// forward_media alone, without the rest of server.loopback, is rejected too.
	_, err := New(config.ServerConfig{Loopback: config.FrontendLoopbackConfig{ForwardMedia: imageOnly}}, pipeline.New([]pipeline.Step{rmu, decode}), gw, WithWorkerProtocol(config.WorkerProtocolGRPC))
	require.ErrorContains(t, err, "server.loopback.engine")
}

// serveMediaRequest sends a chat request with request ID req-1 to srv.
func serveMediaRequest(srv *Server, body string) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
	req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
	srv.httpServer.Handler.ServeHTTP(rec, req)
	return rec
}

// A real replace-media-urls step rejects bad media before the frontend sees
// the request, with a 400 that echoes no URL, and request_error_total and
// step_errors_total samples.
func TestLoopbackMediaPrefetchRejects(t *testing.T) {
	bigDataURI := "data:image/png;base64," + strings.Repeat("A", 2*config.BytesPerMB)
	chatWithURL := func(url string) string {
		return `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"` + url + `"}}]}]}`
	}
	for _, tc := range []struct {
		name   string
		params map[string]any
		body   string
	}{
		{"domain_not_allowed", map[string]any{"allowed_domains": []any{"images.example.com"}}, chatWithURL("https://evil.example.org/cat.png")},
		// The SSRF guard blocks loopback, link-local and private addresses.
		{"blocked_address", nil, chatWithURL("http://169.254.169.254/latest/meta-data")},
		{"scheme_not_allowed", nil, chatWithURL("file:///etc/passwd")},
		{"mime_not_allowed", nil, chatWithURL("data:text/html;base64,PGgxPmhpPC9oMT4=")},
		{"data_uri_over_size_limit", map[string]any{"max_image_download_size": 1}, chatWithURL(bigDataURI)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			frontend, capture := newCapturingUpstream(t, http.StatusOK, "frontend")
			callback := &capturingStep{}
			srv := newMediaLoopbackServer(t, frontend.Listener.Addr().String(), imageOnly, buildReplaceMediaURLs(t, tc.params), nil, callback)
			rec := serveMediaRequest(srv, tc.body)

			require.Equal(t, http.StatusBadRequest, rec.Code, rec.Body.String())
			require.Contains(t, rec.Body.String(), reqcommon.WithRequestID(mediaPrefetchMessage, "req-1"))
			require.NotContains(t, rec.Body.String(), "example.org")
			require.NotContains(t, rec.Body.String(), "169.254")
			require.NotContains(t, rec.Body.String(), "/etc/passwd")
			method, _, _, _, _ := capture.get()
			require.Empty(t, method, "frontend must not be called")
			require.Nil(t, callback.captured, "callback pipeline must not run")
			require.InDelta(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, requestErrorMetric,
				map[string]string{"model_name": "m", "error_code": coordmetrics.ErrorCodeBadRequest})), 1e-9)
			require.InDelta(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, stepErrorsMetric,
				map[string]string{"step": steps.ReplaceMediaURLsStepName, "error_code": coordmetrics.ErrorCodeBadRequest})), 1e-9)
		})
	}
}

// A failed fetch or a body that cannot be re-encoded is answered before the
// frontend sees the request, with no URL or media-host response echoed, and
// the prefetch is observed as a step.
func TestLoopbackMediaPrefetchFailures(t *testing.T) {
	for _, tc := range []struct {
		name       string
		stub       *inlineStep
		wantStatus int
		wantMsg    string
		wantCode   string
	}{
		{
			name:       "media_host_4xx",
			stub:       &inlineStep{err: &pipeline.UpstreamError{Step: steps.ReplaceMediaURLsStepName, StatusCode: http.StatusNotFound, Body: `{"error":{"message":"no such object"}}`}},
			wantStatus: http.StatusBadRequest, wantMsg: reqcommon.WithRequestID(mediaPrefetchMessage, "req-1"), wantCode: coordmetrics.ErrorCodeUpstream4xx,
		},
		{
			name:       "media_host_5xx",
			stub:       &inlineStep{err: &pipeline.UpstreamError{Step: steps.ReplaceMediaURLsStepName, StatusCode: http.StatusServiceUnavailable}},
			wantStatus: http.StatusBadGateway, wantMsg: reqcommon.WithRequestID(mediaPrefetchMessage, "req-1"), wantCode: coordmetrics.ErrorCodeUpstream5xx,
		},
		{
			name:       "download_timeout",
			stub:       &inlineStep{err: errors.New("Client.Timeout exceeded while awaiting headers")},
			wantStatus: http.StatusBadGateway, wantMsg: reqcommon.WithRequestID(mediaPrefetchMessage, "req-1"), wantCode: coordmetrics.ErrorCodeUpstreamTransport,
		},
		{
			name:       "re_encode_failure",
			stub:       &inlineStep{unencodable: true},
			wantStatus: http.StatusInternalServerError, wantMsg: reqcommon.InternalErrorMessage("req-1"), wantCode: coordmetrics.ErrorCodeInternal,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			frontend, capture := newCapturingUpstream(t, http.StatusOK, "frontend")
			callback := &capturingStep{}
			srv := newMediaLoopbackServer(t, frontend.Listener.Addr().String(), imageOnly, buildReplaceMediaURLs(t, nil), tc.stub, callback)
			rec := serveMediaRequest(srv, chatImageURLBody)

			require.Equal(t, tc.wantStatus, rec.Code, rec.Body.String())
			require.Contains(t, rec.Body.String(), tc.wantMsg)
			require.NotContains(t, rec.Body.String(), "images.example.com")
			require.NotContains(t, rec.Body.String(), "no such object")
			method, _, _, _, _ := capture.get()
			require.Empty(t, method, "frontend must not be called")
			require.Nil(t, callback.captured, "callback pipeline must not run")
			require.InDelta(t, 1.0, promtestutil.ToFloat64(mustCounter(t, reg, requestErrorMetric,
				map[string]string{"model_name": "m", "error_code": tc.wantCode})), 1e-9)
			require.Equal(t, uint64(1), metricstest.HistogramCount(t, reg, stepDurationMetric,
				map[string]string{"step": steps.ReplaceMediaURLsStepName}))
		})
	}
}

// A client that leaves during the prefetch gets no response and is not
// counted as an error.
func TestLoopbackMediaPrefetchClientCancel(t *testing.T) {
	reg := newMetricsRegistry(t)
	frontend, capture := newCapturingUpstream(t, http.StatusOK, "frontend")
	ctx, cancel := context.WithCancel(t.Context())
	stub := &inlineStep{cancel: cancel}
	srv := newMediaLoopbackServer(t, frontend.Listener.Addr().String(), imageOnly, buildReplaceMediaURLs(t, nil), stub, &capturingStep{})
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(chatImageURLBody)))

	require.Equal(t, int32(1), stub.calls.Load())
	require.Empty(t, rec.Body.String())
	method, _, _, _, _ := capture.get()
	require.Empty(t, method, "frontend must not be called")
	for _, name := range []string{requestErrorMetric, stepErrorsMetric} {
		n, err := promtestutil.GatherAndCount(reg, name)
		require.NoError(t, err)
		require.Zero(t, n, name)
	}
}

// A data URI needs no download: the real step validates it and the frontend
// receives it unchanged.
func TestLoopbackMediaPrefetchKeepsDataURI(t *testing.T) {
	frontend, capture := newCapturingUpstream(t, http.StatusOK, "frontend")
	srv := newMediaLoopbackServer(t, frontend.Listener.Addr().String(), imageOnly, buildReplaceMediaURLs(t, nil), nil, &capturingStep{})
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(chatImageDataURIBody)))
	require.Equal(t, http.StatusOK, rec.Code)
	_, _, _, _, got := capture.get()
	require.JSONEq(t, chatImageDataURIBody, string(got))
}

// replace-media-urls skips the vLLM generation callback, so a request records
// a replace-media-urls step_duration_seconds sample only for the prefetch
// before the forward. The callback pipeline still observes its other steps.
func TestLoopbackMediaStepRecordedOnlyForPrefetch(t *testing.T) {
	frame := grpctest.Frame(t, &vllmpb.GenerateRequest{Model: "m"})
	for _, tc := range []struct {
		name        string
		forward     []string
		body        string
		wantSamples uint64
	}{
		{"text_without_forward_media", nil, `{"messages":[{"role":"user","content":"hi"}]}`, 0},
		{"image_with_forward_media", imageOnly, chatImageURLBody, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			callback := &capturingStep{}
			var srv *Server
			frontend := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				req := httptest.NewRequestWithContext(r.Context(), http.MethodPost, vllmpb.Inference_GenerateStream_FullMethodName, bytes.NewReader(frame))
				srv.callbackServer.Handler.ServeHTTP(httptest.NewRecorder(), req)
			}))
			t.Cleanup(frontend.Close)
			srv = newMediaLoopbackServer(t, frontend.Listener.Addr().String(), tc.forward, buildReplaceMediaURLs(t, nil), &inlineStep{}, callback)
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(tc.body)))

			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			require.NotNil(t, callback.captured, "generation callback must run the pipeline")
			require.Equal(t, tc.wantSamples, metricstest.HistogramCount(t, reg, stepDurationMetric,
				map[string]string{"step": steps.ReplaceMediaURLsStepName}))
			require.Equal(t, uint64(1), metricstest.HistogramCount(t, reg, stepDurationMetric,
				map[string]string{"step": callback.Name()}))
		})
	}
}

// The media of a request is fetched before the request takes its
// server.loopback.max_inflight slot, so a download that has not finished
// leaves the slot to other requests.
func TestLoopbackMediaPrefetchHoldsNoRenderSlot(t *testing.T) {
	reg := newMetricsRegistry(t)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	frontend, _ := newCapturingUpstream(t, http.StatusOK, "frontend")
	started, release := make(chan struct{}, 1), make(chan struct{})
	cfg := loopbackConfig(frontend.Listener.Addr().String())
	cfg.Loopback.ForwardMedia = imageOnly
	cfg.Loopback.MaxInflight = 1
	srv, err := New(cfg, pipeline.New([]pipeline.Step{buildReplaceMediaURLs(t, nil), &capturingStep{}}),
		gateway.New(config.GatewayConfig{Address: stubGatewayURL}), WithWorkerProtocol(config.WorkerProtocolGRPC))
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = srv.httpServer.Close()
		_ = srv.callbackServer.Close()
	})
	srv.mediaPrefetch = &inlineStep{started: started, release: release}

	image := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		rec := httptest.NewRecorder()
		srv.httpServer.Handler.ServeHTTP(rec, httptest.NewRequestWithContext(ctx, http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(chatImageURLBody)))
		image <- rec
	}()
	waitLoopback(ctx, t, started)
	require.Equal(t, http.StatusOK, waitLoopback(ctx, t, serveChatRequest(ctx, srv)).Code, "a text request gets the free slot")

	close(release)
	require.Equal(t, http.StatusOK, waitLoopback(ctx, t, image).Code)
	requireRenderInflight(t, reg, 0)
}
