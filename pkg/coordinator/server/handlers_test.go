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
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"testing"
	"testing/iotest"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"
	promtestutil "github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"
	ctrl "sigs.k8s.io/controller-runtime"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

type stubStep struct {
	name string
	err  error
	// fn, when non-nil, takes precedence over err. Tests use it to observe
	// state (e.g. gauge labels) at pipeline-execution time.
	fn func(context.Context, *pipeline.RequestContext) error
}

func (s stubStep) Name() string { return s.name }

func (s stubStep) Execute(ctx context.Context, rc *pipeline.RequestContext) error {
	if s.fn != nil {
		return s.fn(ctx, rc)
	}
	return s.err
}

// stubGatewayURL is a placeholder used by tests that never actually issue a
// passthrough request. A real value only matters in passthrough_test.go.
const stubGatewayURL = "http://gateway-stub.invalid"

type captureRevisionDecisionStep struct {
	requestID          string
	revisionDecisionID string
}

func (s *captureRevisionDecisionStep) Name() string { return "capture-revision-decision" }

func (s *captureRevisionDecisionStep) Execute(_ context.Context, reqCtx *pipeline.RequestContext) error {
	s.requestID = reqCtx.RequestID
	s.revisionDecisionID = reqCtx.RevisionDecisionID
	return nil
}

// capturingStep records the RequestContext it saw, for assertions on what the
// handler populated before the pipeline ran.
type capturingStep struct {
	captured *pipeline.RequestContext
}

func (s *capturingStep) Name() string { return "capture" }

func (s *capturingStep) Execute(_ context.Context, rc *pipeline.RequestContext) error {
	s.captured = rc
	return nil
}

func newTestServer(stepErr error) *Server {
	return newTestServerWithGateway(stepErr, stubGatewayURL)
}

func newTestServerWithGateway(stepErr error, gatewayURL string) *Server {
	p := pipeline.New([]pipeline.Step{stubStep{name: "stub", err: stepErr}})
	// A default *http.Transport{} is safe here: the passthrough handler needs a
	// non-typed-nil RoundTripper so httputil.ReverseProxy dials the test server.
	gw := gateway.NewWithTransport(&http.Transport{}, gatewayURL)
	srv, err := New(config.ServerConfig{}, p, gw)
	if err != nil {
		panic(err) // default config is always valid
	}
	return srv
}

func postInference(t *testing.T, srv *Server) *httptest.ResponseRecorder {
	t.Helper()
	return postInferenceWithRequestID(t, srv, "")
}

func postInferenceWithRequestID(t *testing.T, srv *Server, requestID string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	if requestID != "" {
		req.Header.Set(reqcommon.RequestIDHeaderKey, requestID)
	}
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)
	return rec
}

// A rejection carries the generated request id when the client sends none or
// an invalid one, never the client's value.
func TestHandleInference_RejectionCarriesGeneratedRequestID(t *testing.T) {
	for _, tc := range []struct {
		name      string
		requestID string
	}{
		{name: "missing"},
		{name: "invalid", requestID: "bad id!"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{bad`))
			if tc.requestID != "" {
				req.Header.Set(reqcommon.RequestIDHeaderKey, tc.requestID)
			}
			rec := httptest.NewRecorder()

			newTestServer(nil).handleInference(rec, req)

			require.Equal(t, http.StatusBadRequest, rec.Code)
			var envelope struct {
				Error struct {
					Message string `json:"message"`
				} `json:"error"`
			}
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &envelope), rec.Body.String())
			require.Regexp(t, `^invalid JSON body \(request_id: [0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\)$`, envelope.Error.Message)
		})
	}
}

func TestHandleInference_ClientErrorMapsTo400(t *testing.T) {
	// A step that wraps ErrBadRequest signals invalid client input; the handler
	// must surface 400, not 502.
	stepErr := fmt.Errorf("render: prompt must be a string: %w", pipeline.ErrBadRequest)
	rec := postInference(t, newTestServer(stepErr))
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for client error, got %d", rec.Code)
	}
}

func TestHandleInference_UnclassifiedErrorMapsTo502(t *testing.T) {
	// A plain step error (no ErrBadRequest, no UpstreamError) stays 502.
	stepErr := errors.New("prefill: connect: connection refused")
	rec := postInference(t, newTestServer(stepErr))
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("expected 502 for unclassified error, got %d", rec.Code)
	}
}

func TestHandleInference_Upstream4xxIsForwarded(t *testing.T) {
	// An upstream 4xx means the request was the root cause; forward the status.
	stepErr := fmt.Errorf("wrapped: %w", &pipeline.UpstreamError{Step: "render", StatusCode: http.StatusUnprocessableEntity, Body: "bad tokens"})
	rec := postInference(t, newTestServer(stepErr))
	if rec.Code != http.StatusUnprocessableEntity {
		t.Fatalf("expected upstream 422 to be forwarded, got %d", rec.Code)
	}
	if strings.Contains(rec.Body.String(), "bad tokens") {
		t.Fatalf("upstream body must not leak to the client: %q", rec.Body.String())
	}
	if !strings.Contains(rec.Body.String(), "render") {
		t.Fatalf("client message should name the step: %q", rec.Body.String())
	}
}

func TestHandleInference_Upstream4xxForwardsErrorMessage(t *testing.T) {
	// The client gets the upstream's error message in the envelope of its own API.
	const vllmBody = `{"error":{"message":"'tools.0.function.parameters' must be a JSON Schema object","type":"BadRequestError","param":null,"code":400}}`
	for _, tc := range []struct {
		name string
		path string
		want string
	}{
		{"chat completions", "/v1/chat/completions",
			`{"error":{"message":"'tools.0.function.parameters' must be a JSON Schema object (request_id: req-1)","type":"invalid_request_error","code":400}}`},
		{"messages", "/v1/messages",
			`{"type":"error","error":{"type":"invalid_request_error","message":"'tools.0.function.parameters' must be a JSON Schema object (request_id: req-1)"}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			stepErr := fmt.Errorf("render: %w", &pipeline.UpstreamError{Step: "render", StatusCode: http.StatusBadRequest, Body: vllmBody})
			req := httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(`{"model":"m"}`))
			req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
			rec := httptest.NewRecorder()
			newTestServer(stepErr).handleInference(rec, req)
			if rec.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want 400", rec.Code)
			}
			require.JSONEq(t, tc.want, rec.Body.String())
		})
	}
}

func TestHandleInference_UpstreamRejectionCarriesOneRequestID(t *testing.T) {
	// An EPP rejection on a gateway leg already ends with the coordinator's
	// request ID, which the leg sends as x-request-id.
	const eppBody = `{"error":{"message":"request timed out in queue: request TTL expired (request_id: req-1)","type":"rate_limit_error","code":429}}`
	stepErr := fmt.Errorf("prefill: %w", &pipeline.UpstreamError{Step: "prefill", StatusCode: http.StatusTooManyRequests, Body: eppBody})
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
	rec := httptest.NewRecorder()
	newTestServer(stepErr).handleInference(rec, req)
	require.Equal(t, http.StatusTooManyRequests, rec.Code)
	require.JSONEq(t, eppBody, rec.Body.String())
}

func TestHandleInference_Upstream5xxDoesNotForwardErrorMessage(t *testing.T) {
	// A 5xx is a gateway fault, so its message stays in the log.
	stepErr := fmt.Errorf("wrapped: %w", &pipeline.UpstreamError{Step: "prefill", StatusCode: http.StatusInternalServerError,
		Body: `{"error":{"message":"CUDA error: an illegal memory access","type":"InternalServerError","code":500}}`})
	rec := postInference(t, newTestServer(stepErr))
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("status = %d, want 502", rec.Code)
	}
	if strings.Contains(rec.Body.String(), "CUDA") {
		t.Fatalf("upstream 5xx message must not reach the client: %q", rec.Body.String())
	}
}

func TestHandleInference_Upstream5xxMapsTo502(t *testing.T) {
	// An upstream 5xx is a gateway fault, not the client's; report 502.
	stepErr := fmt.Errorf("wrapped: %w", &pipeline.UpstreamError{Step: "prefill", StatusCode: http.StatusInternalServerError, Body: "down"})
	rec := postInference(t, newTestServer(stepErr))
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("expected 502 for upstream 5xx, got %d", rec.Code)
	}
}

func TestHandleInference_ServiceUnavailableMapsTo503(t *testing.T) {
	tests := []struct {
		name    string
		stepErr error
		want    string
	}{
		{
			name: "unreachable",
			stepErr: fmt.Errorf("render request failed: %w: %w: dial tcp: connection refused",
				pipeline.ErrServiceUnavailable, &pipeline.UpstreamError{Step: "render"}),
			want: `{"error":{"message":"render service unavailable (request_id: req-1)","type":"server_error","code":503}}`,
		},
		{
			name: "answered_503",
			stepErr: fmt.Errorf("wrapped: %w",
				&pipeline.UpstreamError{Step: "encode", StatusCode: http.StatusServiceUnavailable, Body: "10.0.0.7 is draining"}),
			want: `{"error":{"message":"encode service unavailable (request_id: req-1)","type":"server_error","code":503}}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := postInferenceWithRequestID(t, newTestServer(tt.stepErr), "req-1")
			require.Equal(t, http.StatusServiceUnavailable, rec.Code)
			require.JSONEq(t, tt.want, rec.Body.String())
		})
	}
}

func TestHandleInference_SuccessMapsTo200(t *testing.T) {
	rec := postInference(t, newTestServer(nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on success, got %d", rec.Code)
	}
}

func TestHandleInferenceGeneratesCoordinatorRevisionDecisionID(t *testing.T) {
	step := &captureRevisionDecisionStep{}
	gw := gateway.NewWithTransport(&http.Transport{}, stubGatewayURL)
	srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gw)
	if err != nil {
		t.Fatal(err)
	}
	const clientRequestID = "client-request-id"
	rec := postInferenceWithRequestID(t, srv, clientRequestID)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if step.requestID != clientRequestID {
		t.Fatalf("request ID = %q, want %q", step.requestID, clientRequestID)
	}
	if step.revisionDecisionID == "" || step.revisionDecisionID == clientRequestID {
		t.Fatalf("revision decision ID = %q, want an independent coordinator value", step.revisionDecisionID)
	}
	if _, err := uuid.Parse(step.revisionDecisionID); err != nil {
		t.Fatalf("revision decision ID %q is not a UUID: %v", step.revisionDecisionID, err)
	}
}

func TestHandleInference_NullBodyMapsTo400(t *testing.T) {
	// JSON `null` unmarshals to a nil map without error; reject it before steps
	// write to the body and panic.
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("null"))
	rec := httptest.NewRecorder()
	newTestServer(nil).handleInference(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for null body, got %d", rec.Code)
	}
}

func TestHandleInference_InvalidJSONReturnsOpenAIError(t *testing.T) {
	for _, path := range []string{
		reqcommon.PathChatCompletions,
		reqcommon.PathCompletions,
		reqcommon.PathResponses,
		reqcommon.PathVLLMGenerate,
	} {
		t.Run(path, func(t *testing.T) {
			for _, tc := range []struct {
				name string
				body string
			}{
				{name: "empty", body: ""},
				{name: "truncated", body: `{"model":"m","messages":[`},
				{name: "unescaped quotes", body: `{"model":"m","messages":[{"role":"user","content":"say "hello""}]}`},
				{name: "null", body: "null"},
				{name: "array", body: "[]"},
				{name: "string", body: `"hello"`},
			} {
				t.Run(tc.name, func(t *testing.T) {
					reached := false
					p := pipeline.New([]pipeline.Step{stubStep{name: "stub", fn: func(_ context.Context, _ *pipeline.RequestContext) error {
						reached = true
						return nil
					}}})
					srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
					require.NoError(t, err)

					req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(tc.body))
					req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
					req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
					rec := httptest.NewRecorder()
					srv.httpServer.Handler.ServeHTTP(rec, req)

					require.Equal(t, http.StatusBadRequest, rec.Code)
					require.False(t, reached, "invalid request must not reach the pipeline")
					require.Equal(t, reqcommon.ContentTypeJSON, rec.Header().Get(reqcommon.HeaderContentType))
					require.Equal(t, "nosniff", rec.Header().Get("X-Content-Type-Options"))
					require.JSONEq(t, `{"error":{"message":"invalid JSON body (request_id: req-1)","type":"invalid_request_error","code":400}}`, rec.Body.String())
				})
			}
		})
	}
}

// TestHandleInference_RejectionsUseAPIEnvelope covers every rejection the
// handler writes itself: the body read failure, the size cap, the Responses
// stateful-field check and the pipeline error path share the envelope the
// invalid-JSON rejection uses, with the error type the EPP carries for the
// same status. A /v1/messages rejection uses the Anthropic envelope, which
// carries no code field.
func TestHandleInference_RejectionsUseAPIEnvelope(t *testing.T) {
	type rejection struct {
		name       string
		cfg        config.ServerConfig
		stepErr    error
		path       string
		body       io.Reader
		wantStatus int
		wantType   string
		wantMsg    string
	}
	cases := []rejection{
		{
			name:       "body read failure",
			path:       reqcommon.PathChatCompletions,
			body:       iotest.ErrReader(errors.New("connection reset")),
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
			wantMsg:    "failed to read request body (request_id: req-1)",
		},
		{
			name:       "body too large",
			cfg:        config.ServerConfig{MaxRequestBodySize: 1},
			path:       reqcommon.PathChatCompletions,
			body:       strings.NewReader(`{"model":"m","pad":"` + strings.Repeat("x", int(config.BytesPerMB)) + `"}`),
			wantStatus: http.StatusRequestEntityTooLarge,
			wantType:   "invalid_request_error",
			wantMsg:    "request body too large (request_id: req-1)",
		},
		{
			name:       "stateful responses field",
			path:       reqcommon.PathResponses,
			body:       strings.NewReader(`{"model":"m","input":"hi","previous_response_id":"resp_1"}`),
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
			wantMsg:    reqcommon.RejectStatefulResponsesFields(map[string]any{"previous_response_id": "resp_1"}).Error() + " (request_id: req-1)",
		},
		{
			name:       "pipeline client error",
			stepErr:    fmt.Errorf("render: prompt must be a string: %w", pipeline.ErrBadRequest),
			path:       reqcommon.PathChatCompletions,
			body:       strings.NewReader(`{"model":"m"}`),
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
		},
		{
			name:       "upstream 4xx forwarded",
			stepErr:    fmt.Errorf("wrapped: %w", &pipeline.UpstreamError{Step: "render", StatusCode: http.StatusUnprocessableEntity, Body: "bad tokens"}),
			path:       reqcommon.PathChatCompletions,
			body:       strings.NewReader(`{"model":"m"}`),
			wantStatus: http.StatusUnprocessableEntity,
			wantType:   "invalid_request_error",
		},
		{
			name:       "unclassified pipeline error",
			stepErr:    errors.New("prefill: connect: connection refused"),
			path:       reqcommon.PathChatCompletions,
			body:       strings.NewReader(`{"model":"m"}`),
			wantStatus: http.StatusBadGateway,
			wantType:   "server_error",
		},
		{
			name:       "messages invalid JSON",
			path:       reqcommon.PathMessages,
			body:       strings.NewReader(`{bad`),
			wantStatus: http.StatusBadRequest,
			wantType:   "invalid_request_error",
			wantMsg:    "invalid JSON body (request_id: req-1)",
		},
		{
			name:       "messages unclassified pipeline error",
			stepErr:    errors.New("prefill: connect: connection refused"),
			path:       reqcommon.PathMessages,
			body:       strings.NewReader(`{"model":"m"}`),
			wantStatus: http.StatusBadGateway,
			wantType:   "api_error",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := pipeline.New([]pipeline.Step{stubStep{name: "stub", err: tc.stepErr}})
			srv, err := New(tc.cfg, p, gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, err)

			req := httptest.NewRequest(http.MethodPost, tc.path, tc.body)
			req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
			req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)

			require.Equal(t, tc.wantStatus, rec.Code)
			require.Contains(t, rec.Header().Get(reqcommon.HeaderContentType), reqcommon.ContentTypeJSON)
			require.Equal(t, reqcommon.ContentTypeOptionsNoSniff, rec.Header().Get(reqcommon.HeaderContentTypeOptions))

			var envelope struct {
				Type  string `json:"type"`
				Error struct {
					Message string `json:"message"`
					Type    string `json:"type"`
					Code    int    `json:"code"`
				} `json:"error"`
			}
			require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &envelope), rec.Body.String())
			if tc.path == reqcommon.PathMessages {
				require.Equal(t, "error", envelope.Type)
				require.NotContains(t, rec.Body.String(), `"code"`)
			} else {
				require.Equal(t, tc.wantStatus, envelope.Error.Code)
			}
			require.Equal(t, tc.wantType, envelope.Error.Type)
			if tc.wantMsg != "" {
				require.Equal(t, tc.wantMsg, envelope.Error.Message)
			} else {
				require.NotEmpty(t, envelope.Error.Message)
			}
		})
	}
}

func TestHandleInference_ResponsesRejectsStatefulFields(t *testing.T) {
	// Locks in that the handler refuses a Responses request depending on state
	// it does not keep, before the pipeline sees the body; see
	// reqcommon.RejectStatefulResponsesFields for the field list.
	for _, tc := range []struct {
		name string
		body string
	}{
		{name: "previous_response_id", body: `{"model":"m","input":"hi","previous_response_id":"resp-123"}`},
		{name: "conversation", body: `{"model":"m","input":"hi","conversation":"conv-1"}`},
		{name: "background", body: `{"model":"m","input":"hi","background":true}`},
		{name: "file_id", body: `{"model":"m","input":[{"role":"user","content":[{"type":"input_image","file_id":"file-1"}]}]}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reached := false
			p := pipeline.New([]pipeline.Step{stubStep{name: "stub", fn: func(_ context.Context, _ *pipeline.RequestContext) error {
				reached = true
				return nil
			}}})
			srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			if err != nil {
				t.Fatalf("New: %v", err)
			}

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(tc.body))
			rec := httptest.NewRecorder()
			srv.handleInference(rec, req)

			if rec.Code != http.StatusBadRequest {
				t.Fatalf("expected 400, got %d", rec.Code)
			}
			if reached {
				t.Error("expected the pipeline not to run for a rejected request")
			}
		})
	}
}

func TestHandleInference_ResponsesAcceptsStatelessRequest(t *testing.T) {
	// store and background:false carry no state the router has to resolve, so
	// they reach the pipeline unchanged alongside the rest of the body.
	var seenBody map[string]any
	p := pipeline.New([]pipeline.Step{stubStep{name: "stub", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		seenBody = rc.Body
		return nil
	}}})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	body := `{"model":"m","input":"hi","store":true,"background":false}`
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathResponses, strings.NewReader(body))
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	if got, _ := seenBody["store"].(json.RawMessage); string(got) != "true" {
		t.Errorf("expected store to pass through, got %s", got)
	}
	if got, _ := seenBody["input"].(json.RawMessage); string(got) != `"hi"` {
		t.Errorf("expected unrelated fields to survive, got input=%s", got)
	}
}

func TestHandleInference_ResponsesRejectionScopedToPath(t *testing.T) {
	// The rejection must not run for other paths: a chat-completions client is
	// free to send its own store/previous_response_id/background fields (even
	// if meaningless there) without the coordinator refusing the request.
	var seenBody map[string]any
	p := pipeline.New([]pipeline.Step{stubStep{name: "stub", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		seenBody = rc.Body
		return nil
	}}})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	body := `{"model":"m","previous_response_id":"resp-123","conversation":"conv-1","store":true,"background":true}`
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
	for _, field := range []string{"previous_response_id", "conversation", "store", "background"} {
		if _, ok := seenBody[field]; !ok {
			t.Errorf("expected %q to survive on a non-responses path", field)
		}
	}
}

func TestHandleInference_BodyKeepsNestedKeyOrder(t *testing.T) {
	// Steps build every upstream request by marshaling reqCtx.Body. Top-level
	// keys are sorted here so the whole body must round-trip byte-for-byte.
	body := `{"messages":[{"role":"user","content":"Hi"}],"model":"m",` +
		`"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"zebra":{},"apple":{},"mango":{}}}}}]}`
	var forwarded []byte
	step := stubStep{name: "capture", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		var err error
		forwarded, err = reqcommon.MarshalRequestBody(rc.Body)
		return err
	}}
	srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200", rec.Code)
	}
	if string(forwarded) != body {
		t.Fatalf("forwarded body changed:\n got: %s\nwant: %s", forwarded, body)
	}
}

func TestHandleInference_SanitizationPreservesUntouchedRawFields(t *testing.T) {
	body := `{"kv_transfer_params":{"do_remote_prefill":true},` +
		`"messages":[{"role":"user","content":"<b>a&b</b>"}],` +
		`"model":"m","seed":9007199254740993,` +
		`"tools":{"zebra":{},"apple":{}}}`
	want := `{"messages":[{"role":"user","content":"<b>a&b</b>"}],` +
		`"model":"m","seed":9007199254740993,` +
		`"tools":{"zebra":{},"apple":{}}}`
	var origBody []byte
	var marshaled []byte
	step := stubStep{name: "capture", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		origBody = append([]byte(nil), rc.OriginalBody...)
		var err error
		marshaled, err = reqcommon.MarshalRequestBody(rc.Body)
		return err
	}}
	srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)
	require.Equal(t, want, string(origBody))
	require.Equal(t, want, string(marshaled))
}

func TestDecodeRequestBody(t *testing.T) {
	tools := `[{"type":"function","function":{"parameters":{"properties":{"b":{},"a":{}}}}}]`
	parsed, err := decodeRequestBody([]byte(`{"model":"m","stream":true,"prompt":"hi","token_ids":[1],` +
		`"sampling_params":{"max_tokens":5},"features":{},"tools":` + tools + `}`))
	require.NoError(t, err)
	require.Equal(t, map[string]any{
		"model":           "m",
		"stream":          true,
		"prompt":          "hi",
		"token_ids":       []uint32{1},
		"sampling_params": map[string]any{"max_tokens": 5.0},
		"features":        map[string]any{},
		"tools":           json.RawMessage(tools),
	}, parsed)

	for _, body := range []string{`[1,2]`, `null`, `"text"`} {
		_, err := decodeRequestBody([]byte(body))
		require.Error(t, err, "body %s", body)
	}
}

func TestDecodeRequestBody_PreservesLargeIntegers(t *testing.T) {
	body := `{"model":"m","response_format":{"json_schema":{"schema":{"enum":[9007199254740993]}}},"seed":9007199254740993}`
	parsed, err := decodeRequestBody([]byte(body))
	require.NoError(t, err)
	out, err := reqcommon.MarshalRequestBody(parsed)
	require.NoError(t, err)
	require.Equal(t, body, string(out))
}

func TestHandleInference_BodyOverConfiguredCapMapsTo413(t *testing.T) {
	// A body larger than server.max_request_body_size (in MB) is rejected before parsing.
	// Use a 1 MB cap and send 1 MB + 1 byte to trigger the limit.
	p := pipeline.New([]pipeline.Step{stubStep{name: "stub"}})
	srv, err := New(config.ServerConfig{MaxRequestBodySize: 1}, p, gateway.NewWithTransport(nil, stubGatewayURL))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	oversize := strings.Repeat("x", config.BytesPerMB+1)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(oversize))
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413 for oversize body, got %d", rec.Code)
	}
}

func TestNew_RejectsNegativeMaxRequestBodySize(t *testing.T) {
	p := pipeline.New([]pipeline.Step{stubStep{name: "stub"}})
	if _, err := New(config.ServerConfig{MaxRequestBodySize: -1}, p, gateway.NewWithTransport(nil, stubGatewayURL)); err == nil {
		t.Fatal("expected error for negative MaxRequestBodySize")
	}
}

func TestNew_RejectsOverflowMaxRequestBodySize(t *testing.T) {
	// MaxInt64 would cause maxRequestBodySize+1 to overflow to a negative
	// io.LimitReader limit, making it return immediate EOF.
	p := pipeline.New([]pipeline.Step{stubStep{name: "stub"}})
	if _, err := New(config.ServerConfig{MaxRequestBodySize: math.MaxInt64}, p, gateway.NewWithTransport(nil, stubGatewayURL)); err == nil {
		t.Fatal("expected error for MaxRequestBodySize > MaxInt64-1")
	}
}

func TestNew_RejectsNilGatewayClient(t *testing.T) {
	p := pipeline.New([]pipeline.Step{stubStep{name: "stub"}})
	if _, err := New(config.ServerConfig{}, p, nil); err == nil {
		t.Fatal("expected error for nil gateway client")
	}
}

func TestNew_RejectsGatewayURLWithoutHost(t *testing.T) {
	p := pipeline.New([]pipeline.Step{stubStep{name: "stub"}})
	if _, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(nil, "not-a-url")); err == nil {
		t.Fatal("expected error for gateway URL without a host")
	}
}

func TestNew_RejectsUnparsableGatewayURL(t *testing.T) {
	p := pipeline.New([]pipeline.Step{stubStep{name: "stub"}})
	if _, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(nil, "http://gw:notaport")); err == nil {
		t.Fatal("expected error for unparsable gateway URL")
	}
}

func TestHandleInference_StreamRequested(t *testing.T) {
	for _, tc := range []struct {
		name      string
		body      string
		stream    bool
		wantError bool
	}{
		{name: "absent", body: `{"model":"m"}`},
		{name: "null", body: `{"model":"m","stream":null}`},
		{name: "true", body: `{"model":"m","stream":true}`, stream: true},
		{name: "false", body: `{"model":"m","stream":false}`},
		{name: "string", body: `{"model":"m","stream":"true"}`, wantError: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			step := &capturingStep{}
			p := pipeline.New([]pipeline.Step{step})
			srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, err)
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(tc.body))
			req.Header.Set(reqcommon.RequestIDHeaderKey, "req-1")
			rec := httptest.NewRecorder()

			srv.handleInference(rec, req)

			if tc.wantError {
				require.Equal(t, http.StatusBadRequest, rec.Code)
				require.Nil(t, step.captured, "invalid stream must not reach the pipeline")
				require.JSONEq(t, `{"error":{"message":"stream must be a boolean (request_id: req-1)","type":"invalid_request_error","code":400}}`, rec.Body.String())
				return
			}
			require.Equal(t, http.StatusOK, rec.Code)
			require.NotNil(t, step.captured)
			require.Equal(t, tc.stream, step.captured.Stream)
		})
	}
}

func TestHandleInference_ValidRequestIDIsReflected(t *testing.T) {
	// A well-formed client request ID is echoed in the error response.
	stepErr := fmt.Errorf("render: %w", pipeline.ErrBadRequest)
	rec := postInferenceWithRequestID(t, newTestServer(stepErr), "req-abc-123")
	if !strings.Contains(rec.Body.String(), "req-abc-123") {
		t.Fatalf("expected valid request_id in response, got %q", rec.Body.String())
	}
}

func TestHandleInference_MaliciousRequestIDIsRejected(t *testing.T) {
	// A request ID with disallowed characters must not be reflected into the
	// error response; the handler substitutes a generated one.
	stepErr := fmt.Errorf("render: %w", pipeline.ErrBadRequest)
	malicious := "evil\r\nInjected: header value with spaces"
	rec := postInferenceWithRequestID(t, newTestServer(stepErr), malicious)
	if strings.Contains(rec.Body.String(), malicious) || strings.Contains(rec.Body.String(), "Injected") {
		t.Fatalf("malicious request_id must not leak to the client: %q", rec.Body.String())
	}
}

func TestHandleInference_OverlongRequestIDIsRejected(t *testing.T) {
	// A request ID over the length cap is replaced with a generated one.
	stepErr := fmt.Errorf("render: %w", pipeline.ErrBadRequest)
	overlong := strings.Repeat("a", 129)
	rec := postInferenceWithRequestID(t, newTestServer(stepErr), overlong)
	if strings.Contains(rec.Body.String(), overlong) {
		t.Fatalf("overlong request_id must not leak to the client: %q", rec.Body.String())
	}
}

func TestHandleInference_StripsClientSuppliedInternalHeaders(t *testing.T) {
	// x-llm-d-peer-topology, epp-profile and Prefer are headers the coordinator
	// alone injects (copied from the prefill response, set to select a profile,
	// or set on the conditional-decode probe); a client-supplied value must
	// never survive into OriginalHeaders, since a later step trusts it as
	// coordinator-generated and EPP can answer a client Prefer: if-available without forwarding it.
	step := &capturingStep{}
	p := pipeline.New([]pipeline.Step{step})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	req.Header.Set(reqcommon.PeerTopologyHeaderKey, "host=attacker,zone=evil")
	req.Header.Set(reqcommon.EPPProfileHeaderKey, "decode")
	req.Header.Set(reqcommon.EPPVersionHeaderKey, "canary")
	req.Header.Set("Prefer", "if-available")
	req.Header.Set("x-user-data", "keep-me")
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)

	if step.captured == nil {
		t.Fatal("pipeline step did not run")
	}
	if got := step.captured.OriginalHeaders.Get(reqcommon.PeerTopologyHeaderKey); got != "" {
		t.Fatalf("client-supplied x-llm-d-peer-topology must be stripped, got %q", got)
	}
	if got := step.captured.OriginalHeaders.Get(reqcommon.EPPProfileHeaderKey); got != "" {
		t.Fatalf("client-supplied epp-profile must be stripped, got %q", got)
	}
	if got := step.captured.OriginalHeaders.Get(reqcommon.EPPVersionHeaderKey); got != "" {
		t.Fatalf("client-supplied %s must be stripped, got %q", reqcommon.EPPVersionHeaderKey, got)
	}
	if got := step.captured.OriginalHeaders.Get("Prefer"); got != "" {
		t.Fatalf("client-supplied Prefer must be stripped, got %q", got)
	}
	if got := step.captured.OriginalHeaders.Get("x-user-data"); got != "keep-me" {
		t.Fatalf("unrelated headers must pass through, got %q", got)
	}
}

func TestHandleInference_StripsConnectionNominatedHeaders(t *testing.T) {
	step := &capturingStep{}
	p := pipeline.New([]pipeline.Step{step})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	req.Header.Set("Connection", "x-hop-secret, keep-alive")
	req.Header.Set("Proxy-Connection", "keep-alive")
	req.Header.Set("X-Hop-Secret", "secret")
	req.Header.Set("X-Keep", "keep-me")

	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)

	require.NotNil(t, step.captured)
	for _, dropped := range []string{"Connection", "Proxy-Connection", "X-Hop-Secret"} {
		require.Empty(t, step.captured.OriginalHeaders.Values(dropped))
	}
	require.Equal(t, "keep-me", step.captured.OriginalHeaders.Get("X-Keep"))
}

func TestServeGRPC_StripsConnectionNominatedHeaders(t *testing.T) {
	step := &capturingStep{}
	p := pipeline.New([]pipeline.Step{step})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)

	// 5-byte uncompressed empty gRPC message frame.
	req := httptest.NewRequest(http.MethodPost, "/vllm.Inference/Generate", bytes.NewReader([]byte{0, 0, 0, 0, 0}))
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	req.Header.Set("Connection", "x-hop-secret, keep-alive")
	req.Header.Set("Proxy-Connection", "keep-alive")
	req.Header.Set("X-Hop-Secret", "secret")
	req.Header.Set("X-Keep", "keep-me")

	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, req)

	require.NotNil(t, step.captured)
	for _, dropped := range []string{"Connection", "Proxy-Connection", "X-Hop-Secret"} {
		require.Empty(t, step.captured.OriginalHeaders.Values(dropped))
	}
	require.Equal(t, "keep-me", step.captured.OriginalHeaders.Get("X-Keep"))
}

// handlerLog captures the request-scoped handler logger, which hangs off the
// process-wide controller-runtime logger. That logger is fulfilled once per
// process, so the capture is installed once and tests read it by position.
var handlerLog struct {
	once  sync.Once
	mu    sync.Mutex
	lines []string
}

func handlerLogLines(t *testing.T, run func()) []string {
	t.Helper()
	handlerLog.once.Do(func() {
		ctrl.SetLogger(funcr.New(func(_, args string) {
			handlerLog.mu.Lock()
			defer handlerLog.mu.Unlock()
			handlerLog.lines = append(handlerLog.lines, args)
		}, funcr.Options{Verbosity: logutil.DEFAULT}))
	})
	handlerLog.mu.Lock()
	start := len(handlerLog.lines)
	handlerLog.mu.Unlock()
	run()
	handlerLog.mu.Lock()
	defer handlerLog.mu.Unlock()
	return append([]string(nil), handlerLog.lines[start:]...)
}

// The drop is logged by presence only: the value carries a host, a port and a
// request id, so none of it may reach the log.
func TestHandleInference_DropsClientKVTransferParams(t *testing.T) {
	const dropped = "dropped client-supplied fields"
	const host = "10.9.9.9"
	cases := map[string]struct {
		body     string
		wantDrop bool
	}{
		"client block": {body: `{"model":"m","messages":[],"kv_transfer_params":{"remote_prefiller":` +
			`{"kv_request_id":"x","remote_host":"` + host + `","remote_port":7777}}}`, wantDrop: true},
		"no block": {body: `{"model":"m","messages":[]}`},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			step := &capturingStep{}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			if err != nil {
				t.Fatalf("New: %v", err)
			}
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(tc.body))
			lines := handlerLogLines(t, func() { srv.handleInference(httptest.NewRecorder(), req) })

			if step.captured == nil {
				t.Fatal("pipeline step did not run")
			}
			if _, ok := step.captured.Body[reqcommon.FieldKVTransferParams]; ok {
				t.Fatalf("client-supplied kv_transfer_params must be dropped, body: %v", step.captured.Body)
			}
			for _, field := range []string{"model", "messages"} {
				if _, ok := step.captured.Body[field]; !ok {
					t.Fatalf("%s must be kept, body: %v", field, step.captured.Body)
				}
			}
			var drops int
			for _, line := range lines {
				if strings.Contains(line, dropped) {
					drops++
				}
				if strings.Contains(line, host) {
					t.Fatalf("log line carries the client value: %s", line)
				}
			}
			if want := map[bool]int{true: 1, false: 0}[tc.wantDrop]; drops != want {
				t.Fatalf("%d drop lines, want %d: %v", drops, want, lines)
			}
		})
	}
}

func TestRoutesRegistered(t *testing.T) {
	// Assert 200 to prove the path reaches its handler (stub step + handleHealth
	// both leave the recorder at its default 200).
	const inferenceBody = `{"model":"m","token_ids":[1,2,3]}`
	tests := []struct {
		name   string
		method string
		path   string
		body   string
	}{
		{"chat completions", http.MethodPost, reqcommon.PathChatCompletions, inferenceBody},
		{"completions", http.MethodPost, reqcommon.PathCompletions, inferenceBody},
		{"responses", http.MethodPost, reqcommon.PathResponses, inferenceBody},
		{"messages", http.MethodPost, reqcommon.PathMessages, inferenceBody},
		{"generate", http.MethodPost, reqcommon.PathVLLMGenerate, inferenceBody},
		{"healthz", http.MethodGet, "/healthz", ""},
		{"readyz", http.MethodGet, "/readyz", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := newTestServer(nil)
			req := httptest.NewRequest(tt.method, tt.path, strings.NewReader(tt.body))
			rec := httptest.NewRecorder()
			srv.httpServer.Handler.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("route %s %s expected 200, got HTTP %d", tt.method, tt.path, rec.Code)
			}
		})
	}
}

// newMetricsRegistry wires the coordinator's metric vectors onto a fresh
// registry so a test can inspect their state end-to-end via the same package-
// level vectors the handler mutates. Reset clears the vectors' state so
// concurrent tests do not see each other's increments.
func newMetricsRegistry(t *testing.T) *prometheus.Registry {
	return metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)
}

func TestHandleInference_SuccessRecordsRequestFamily(t *testing.T) {
	reg := newMetricsRegistry(t)

	rec := postInference(t, newTestServer(nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}

	require.InDelta(t, 1.0,
		promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_total", map[string]string{"model_name": "m"})),
		1e-9,
	)
	require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_request_error_total"), "no errors expected on the success path")
	if hc := histogramCount(t, reg, "llm_d_coordinator_request_duration_seconds", map[string]string{"model_name": "m"}); hc != 1 {
		t.Fatalf("expected 1 request_duration_seconds observation, got %d", hc)
	}
	if hc := histogramCount(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": "m"}); hc != 1 {
		t.Fatalf("expected 1 request_size_bytes observation, got %d", hc)
	}
}

func TestHandleInference_UpstreamErrorRecordsErrorCode(t *testing.T) {
	reg := newMetricsRegistry(t)

	stepErr := fmt.Errorf("wrapped: %w", &pipeline.UpstreamError{Step: "prefill", StatusCode: http.StatusInternalServerError, Body: "down"})
	rec := postInference(t, newTestServer(stepErr))
	if rec.Code != http.StatusBadGateway {
		t.Fatalf("expected 502, got %d", rec.Code)
	}

	require.InDelta(t, 1.0,
		promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", map[string]string{"model_name": "m", "error_code": coordmetrics.ErrorCodeUpstream5xx})),
		1e-9,
	)
}

func TestHandleInference_StreamedUpstreamErrorClassifiedAndNotOverwritten(t *testing.T) {
	reg := newMetricsRegistry(t)

	// stubStep writes a streamed response body first, then returns an
	// UpstreamStreamedError. The handler must classify it for
	// request_error_total but must not call http.Error on top of the bytes
	// already on the wire.
	const streamedBody = "streamed 500 body from decode worker"
	step := stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		rc.ResponseWriter.WriteHeader(http.StatusInternalServerError)
		_, _ = rc.ResponseWriter.Write([]byte(streamedBody))
		return &pipeline.UpstreamStreamedError{Step: "decode", StatusCode: http.StatusInternalServerError}
	}}
	p := pipeline.New([]pipeline.Step{step})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	rec := postInference(t, srv)
	require.Equal(t, http.StatusInternalServerError, rec.Code, "streamed status must survive: no http.Error overwrite")
	require.Equal(t, streamedBody, rec.Body.String(), "streamed body must survive: no http.Error overwrite")

	require.InDelta(t, 1.0,
		promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", map[string]string{"model_name": "m", "error_code": coordmetrics.ErrorCodeUpstream5xx})),
		1e-9, "streamed upstream 5xx must classify as upstream_5xx in request_error_total",
	)
}

func TestHandleInference_StepWrittenErrorClassifiedAndNotOverwritten(t *testing.T) {
	reg := newMetricsRegistry(t)

	const stepBody = `{"error":{"message":"unknown mode"}}`
	step := stubStep{name: "async-broker", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		rc.ResponseWriter.WriteHeader(http.StatusBadRequest)
		_, _ = rc.ResponseWriter.Write([]byte(stepBody))
		return &pipeline.ResponseWrittenError{Step: "async-broker", StatusCode: http.StatusBadRequest, Cause: pipeline.ErrBadRequest}
	}}
	p := pipeline.New([]pipeline.Step{step})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	rec := postInference(t, srv)
	require.Equal(t, http.StatusBadRequest, rec.Code, "step status must survive: no http.Error overwrite")
	require.Equal(t, stepBody, rec.Body.String(), "step body must survive: no http.Error overwrite")

	require.InDelta(t, 1.0,
		promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", map[string]string{"model_name": "m", "error_code": coordmetrics.ErrorCodeBadRequest})),
		1e-9,
	)
}

// A step returns after the client's request context ended; only the context
// error itself goes uncounted.
func TestHandleInference_AbortedRequestAccounting(t *testing.T) {
	cases := []struct {
		name       string
		returns    error  // error the step returns; nil returns the context error
		wantCode   string // request_error_total{wantCode}; "" counts nothing
		wantStatus int    // status written; 0 writes nothing
	}{
		{name: "step returns the context error"},
		{
			name:     "decode streamed a 500 before the client left",
			returns:  &pipeline.UpstreamStreamedError{Step: "decode", StatusCode: http.StatusInternalServerError},
			wantCode: coordmetrics.ErrorCodeUpstream5xx,
		},
		{
			name:       "upstream answered 503 before the client left",
			returns:    &pipeline.UpstreamError{Step: "decode", StatusCode: http.StatusServiceUnavailable},
			wantCode:   coordmetrics.ErrorCodeUpstream5xx,
			wantStatus: http.StatusServiceUnavailable,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			step := stubStep{name: "decode", fn: func(ctx context.Context, _ *pipeline.RequestContext) error {
				cancel()
				if tc.returns != nil {
					return tc.returns
				}
				return ctx.Err()
			}}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(nil, stubGatewayURL))
			require.NoError(t, err)

			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"m"}`)).WithContext(ctx)
			rec := httptest.NewRecorder()
			srv.handleInference(rec, req)

			if tc.wantStatus == 0 {
				require.Empty(t, rec.Body.String())
			} else {
				require.Equal(t, tc.wantStatus, rec.Code)
			}
			if tc.wantCode == "" {
				require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_request_error_total"))
				require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_step_errors_total"))
			} else {
				require.InDelta(t, 1.0,
					promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", map[string]string{"model_name": "m", "error_code": tc.wantCode})),
					1e-9,
				)
				require.Equal(t, 1, seriesCount(t, reg, "llm_d_coordinator_step_errors_total"))
			}
			require.InDelta(t, 1.0,
				promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_total", map[string]string{"model_name": "m"})),
				1e-9,
			)
			require.InDelta(t, 0.0,
				promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": "m"})),
				1e-9,
			)
		})
	}
}

func TestHandleInference_PipelineDoneRecordsNoError(t *testing.T) {
	reg := newMetricsRegistry(t)

	step := stubStep{name: "async-broker", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		rc.ResponseWriter.WriteHeader(http.StatusAccepted)
		return pipeline.ErrPipelineDone
	}}
	p := pipeline.New([]pipeline.Step{step})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	rec := postInference(t, srv)
	require.Equal(t, http.StatusAccepted, rec.Code)
	require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_request_error_total"))
	require.Zero(t, seriesCount(t, reg, "llm_d_coordinator_step_errors_total"))
}

func TestHandleInference_PipelinePanicRecordsErrorAndPropagates(t *testing.T) {
	reg := newMetricsRegistry(t)

	panicky := stubStep{name: "prefill", fn: func(_ context.Context, _ *pipeline.RequestContext) error {
		panic("boom")
	}}
	p := pipeline.New([]pipeline.Step{panicky})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	defer func() {
		r := recover()
		require.NotNil(t, r, "pipeline panic must propagate out of handleInference so chi Recoverer at the server edge can answer 500")

		require.InDelta(t, 1.0,
			promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", map[string]string{"model_name": "m", "error_code": coordmetrics.ErrorCodeInternal})),
			1e-9, "request_error_total must record the panic under error_code=internal",
		)
		require.InDelta(t, 1.0,
			promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_total", map[string]string{"model_name": "m"})),
			1e-9, "request_total must still fire on panic so error-rate ratios stay meaningful",
		)
		require.InDelta(t, 0.0,
			promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": "m"})),
			1e-9, "request_running must be balanced back to 0 after a panic",
		)
	}()

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)
}

func TestHandleInference_MalformedBodyRecordsBadRequestWithUnknownModel(t *testing.T) {
	reg := newMetricsRegistry(t)

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("not-json"))
	rec := httptest.NewRecorder()
	newTestServer(nil).handleInference(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for malformed body, got %d", rec.Code)
	}

	// Malformed pre-parse: model attributes to "unknown".
	require.InDelta(t, 1.0,
		promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_total", map[string]string{"model_name": coordmetrics.ModelUnknown})),
		1e-9,
	)
	require.InDelta(t, 1.0,
		promtestutil.ToFloat64(mustCounter(t, reg, "llm_d_coordinator_request_error_total", map[string]string{"model_name": coordmetrics.ModelUnknown, "error_code": coordmetrics.ErrorCodeBadRequest})),
		1e-9,
	)
	// request_size_bytes covers the malformed branch under the unknown label.
	if hc := histogramCount(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": coordmetrics.ModelUnknown}); hc != 1 {
		t.Fatalf("expected 1 request_size_bytes observation on invalid-JSON path, got %d", hc)
	}
}

func TestHandleInference_NullBodyRecordsRequestSize(t *testing.T) {
	// JSON null returns nil parsed; the size histogram must still be observed
	// under the unknown label so the family is consistent across early returns.
	reg := newMetricsRegistry(t)

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("null"))
	rec := httptest.NewRecorder()
	newTestServer(nil).handleInference(rec, req)
	require.Equal(t, http.StatusBadRequest, rec.Code)

	if hc := histogramCount(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": coordmetrics.ModelUnknown}); hc != 1 {
		t.Fatalf("expected 1 request_size_bytes observation on null-body path, got %d", hc)
	}
}

// erroringReader returns some bytes and then fails, so a test can drive the
// body read error branch without racing on connection resets.
type erroringReader struct {
	prefix []byte
	pos    int
}

func (e *erroringReader) Read(p []byte) (int, error) {
	if e.pos < len(e.prefix) {
		n := copy(p, e.prefix[e.pos:])
		e.pos += n
		return n, nil
	}
	return 0, io.ErrUnexpectedEOF
}

func TestHandleInference_ReadErrorRecordsPartialRequestSize(t *testing.T) {
	// A partial-read failure must still observe the size histogram; the value
	// recorded is what was read before the error, not the promised size.
	reg := newMetricsRegistry(t)

	partial := []byte(`{"mod`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", &erroringReader{prefix: partial})
	rec := httptest.NewRecorder()
	newTestServer(nil).handleInference(rec, req)
	require.Equal(t, http.StatusBadRequest, rec.Code)

	if hc := histogramCount(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": coordmetrics.ModelUnknown}); hc != 1 {
		t.Fatalf("expected 1 request_size_bytes observation on read-error path, got %d", hc)
	}
	if hs := histogramSum(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": coordmetrics.ModelUnknown}); hs != float64(len(partial)) {
		t.Fatalf("expected partial-read length %d recorded on read-error path, got %v", len(partial), hs)
	}
}

// blockingReader gates the first Read call on unblock, so a test can catch
// the handler mid-io.ReadAll and inspect the in-flight gauge before the JSON
// parse has run.
type blockingReader struct {
	once    sync.Once
	started chan struct{}
	unblock chan struct{}
	body    io.Reader
}

func (b *blockingReader) Read(p []byte) (int, error) {
	b.once.Do(func() {
		close(b.started)
		<-b.unblock
	})
	return b.body.Read(p)
}

func TestHandleInference_PreparseWorkIsCountedAsInflight(t *testing.T) {
	reg := newMetricsRegistry(t)

	br := &blockingReader{
		started: make(chan struct{}),
		unblock: make(chan struct{}),
		body:    strings.NewReader(`{"model":"m"}`),
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", br)
	rec := httptest.NewRecorder()

	done := make(chan struct{})
	go func() {
		newTestServer(nil).handleInference(rec, req)
		close(done)
	}()

	// Wait until the handler is inside io.ReadAll before observing. The gauge
	// must already reflect the request under the "unknown" label; the JSON
	// has not been parsed yet, so no other label is possible.
	<-br.started
	require.InDelta(t, 1.0,
		promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": coordmetrics.ModelUnknown})),
		1e-9, "gauge must be 1 during pre-parse under the unknown label",
	)

	close(br.unblock)
	<-done

	require.InDelta(t, 0.0,
		promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": coordmetrics.ModelUnknown})),
		1e-9, "unknown label must balance to 0 after the label was swapped and the handler returned",
	)
	require.InDelta(t, 0.0,
		promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": "m"})),
		1e-9, "parsed model label must balance to 0 after the handler returned",
	)
}

func TestHandleInference_OversizeBodyBalancesGauge(t *testing.T) {
	reg := newMetricsRegistry(t)

	p := pipeline.New([]pipeline.Step{stubStep{name: "stub"}})
	srv, err := New(config.ServerConfig{MaxRequestBodySize: 1}, p, gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	oversize := strings.Repeat("x", config.BytesPerMB+1)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(oversize))
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)
	require.Equal(t, http.StatusRequestEntityTooLarge, rec.Code)

	// The 413 path must touch request_running: mustRequestRunningGauge fails
	// if the series is absent, so an omitted Inc on the pre-parse path is
	// caught as a hard failure and cannot be read as a legitimate 0.
	require.InDelta(t, 0.0,
		promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": coordmetrics.ModelUnknown})),
		1e-9, "gauge must be back at 0 for the unknown label after 413",
	)
	// request_size_bytes covers the 413 branch under the unknown label.
	if hc := histogramCount(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": coordmetrics.ModelUnknown}); hc != 1 {
		t.Fatalf("expected 1 request_size_bytes observation on 413 path, got %d", hc)
	}
}

func TestHandleInference_ParsedModelSwapsLabel(t *testing.T) {
	reg := newMetricsRegistry(t)

	var (
		unknownDuring float64
		parsedDuring  float64
	)
	observer := stubStep{
		name: "observe",
		fn: func(_ context.Context, _ *pipeline.RequestContext) error {
			unknownDuring = promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": coordmetrics.ModelUnknown}))
			parsedDuring = promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": "m"}))
			return nil
		},
	}
	p := pipeline.New([]pipeline.Step{observer})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	rec := postInference(t, srv)
	require.Equal(t, http.StatusOK, rec.Code)

	require.InDelta(t, 0.0, unknownDuring, 1e-9, "unknown must be 0 during pipeline: the entry Inc was swapped out on parse")
	require.InDelta(t, 1.0, parsedDuring, 1e-9, "parsed model must be 1 during pipeline: the entry Inc was swapped to this label on parse")

	require.InDelta(t, 0.0,
		promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": coordmetrics.ModelUnknown})),
		1e-9,
	)
	require.InDelta(t, 0.0,
		promtestutil.ToFloat64(mustRequestRunningGauge(t, reg, map[string]string{"model_name": "m"})),
		1e-9,
	)
}

// mustRequestRunningGauge finds the request_running gauge series matching all
// of labels in reg. A missing series fails the test, so an untouched series
// cannot be mistaken for a legitimate 0 by promtestutil.ToFloat64.
func mustRequestRunningGauge(t *testing.T, reg *prometheus.Registry, labels map[string]string) prometheus.Gauge {
	t.Helper()
	return mustGauge(t, reg, "llm_d_coordinator_request_running", labels)
}

func mustGauge(t *testing.T, reg *prometheus.Registry, name string, labels map[string]string) prometheus.Gauge {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != name {
			continue
		}
		for _, m := range mf.GetMetric() {
			if labelsMatch(m.GetLabel(), labels) {
				g := prometheus.NewGauge(prometheus.GaugeOpts{Name: "shadow"})
				g.Set(m.GetGauge().GetValue())
				return g
			}
		}
	}
	t.Fatalf("gauge %s%v not present", name, labels)
	return nil
}

// mustCounter looks up the counter series matching all of labels from reg. The
// series must exist; a missing series is a test failure so promtestutil.ToFloat64
// cannot silently see zero from an absent series.
func mustCounter(t *testing.T, reg *prometheus.Registry, name string, labels map[string]string) prometheus.Counter {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != name {
			continue
		}
		for _, m := range mf.GetMetric() {
			if !labelsMatch(m.GetLabel(), labels) {
				continue
			}
			c := prometheus.NewCounter(prometheus.CounterOpts{Name: "shadow"})
			c.Add(m.GetCounter().GetValue())
			return c
		}
	}
	t.Fatalf("counter %s%v not present", name, labels)
	return nil
}

func histogramCount(t *testing.T, reg *prometheus.Registry, name string, labels map[string]string) uint64 {
	return metricstest.HistogramCount(t, reg, name, labels)
}

func histogramSum(t *testing.T, reg *prometheus.Registry, name string, labels map[string]string) float64 {
	return metricstest.HistogramSum(t, reg, name, labels)
}

// seriesCount returns the number of series (label-set combinations) that the
// metric family with the given name currently carries. Zero means the vector
// has never been observed under any label combination.
func seriesCount(t *testing.T, reg *prometheus.Registry, name string) int {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() == name {
			return len(mf.GetMetric())
		}
	}
	return 0
}

func labelsMatch(actual []*dto.LabelPair, want map[string]string) bool {
	if want == nil {
		return true
	}
	got := map[string]string{}
	for _, l := range actual {
		got[l.GetName()] = l.GetValue()
	}
	for k, v := range want {
		if got[k] != v {
			return false
		}
	}
	return true
}

func TestRoutesRegistered_MethodMismatchReturns405(t *testing.T) {
	// A registered route with the wrong method must return 405, not fall
	// through to the passthrough. Chi's default MethodNotAllowed handler
	// produces this; the coordinator does not override it.
	srv := newTestServer(nil)
	req := httptest.NewRequest(http.MethodGet, reqcommon.PathChatCompletions, nil)
	rec := httptest.NewRecorder()
	srv.httpServer.Handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("expected 405 for GET on POST-only %s, got %d", reqcommon.PathChatCompletions, rec.Code)
	}
}

func TestHandleInference_RecordsOrchestrationOverheadAndResponseBytes(t *testing.T) {
	reg := newMetricsRegistry(t)
	rec := postInference(t, newTestServer(nil))
	require.Equal(t, http.StatusOK, rec.Code)

	if hc := histogramCount(t, reg, "llm_d_coordinator_orchestration_overhead_seconds", map[string]string{"route": coordmetrics.RouteChatCompletions}); hc != 1 {
		t.Fatalf("expected 1 orchestration_overhead_seconds observation, got %d", hc)
	}
	if hc := histogramCount(t, reg, "llm_d_coordinator_response_size_bytes", map[string]string{"stream": coordmetrics.StreamFalse}); hc != 1 {
		t.Fatalf("expected 1 response_size_bytes observation, got %d", hc)
	}
	if hs := histogramSum(t, reg, "llm_d_coordinator_response_size_bytes", map[string]string{"stream": coordmetrics.StreamFalse}); hs != 0 {
		t.Fatalf("expected 0 response bytes on a silent success path, got %v", hs)
	}
}

// TestHandleInference_ParseDurationIsNotInflatedByPipelineTime guards the
// parse-phase measurement: ParseDuration must be recorded before the
// pipeline runs and must cover only body read + JSON unmarshal. A regression
// that defers the capture to handler exit (after the pipeline) would leave
// RequestContext.ParseDuration at 0 during pipeline execution and drive
// orchestration_overhead_seconds to zero by absorbing step time into the
// parse term.
func TestHandleInference_ParseDurationIsNotInflatedByPipelineTime(t *testing.T) {
	var capturedParseDuration time.Duration
	const stepSleep = 50 * time.Millisecond
	step := stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		capturedParseDuration = rc.ParseDuration
		time.Sleep(stepSleep)
		return nil
	}}
	p := pipeline.New([]pipeline.Step{step})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	// A padded body (~64 KiB of JSON string) makes parse time comfortably
	// measurable so the > 0 assertion cannot flake on coarse clocks.
	bigPad := strings.Repeat("x", 64*1024)
	body := `{"model":"m","pad":"` + bigPad + `"}`
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(body))
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)
	require.Equal(t, http.StatusOK, rec.Code)

	require.Greater(t, capturedParseDuration, time.Duration(0),
		"ParseDuration must be set before the pipeline runs, got 0")
	require.Less(t, capturedParseDuration, stepSleep,
		"ParseDuration must not absorb pipeline execution time")
}

func TestHandleInference_ResponseBytesCountsStreamedAndErrorBodies(t *testing.T) {
	reg := newMetricsRegistry(t)
	const streamedBody = "partial streamed body"
	step := stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		_, _ = rc.ResponseWriter.Write([]byte(streamedBody))
		return &pipeline.UpstreamStreamedError{Step: "decode", StatusCode: http.StatusInternalServerError}
	}}
	p := pipeline.New([]pipeline.Step{step})
	srv, err := New(config.ServerConfig{}, p, gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m","stream":true}`))
	rec := httptest.NewRecorder()
	srv.handleInference(rec, req)
	require.Equal(t, streamedBody, rec.Body.String())

	if hc := histogramCount(t, reg, "llm_d_coordinator_response_size_bytes", map[string]string{"stream": coordmetrics.StreamTrue}); hc != 1 {
		t.Fatalf("expected 1 streaming response_size_bytes observation, got %d", hc)
	}
	if hs := histogramSum(t, reg, "llm_d_coordinator_response_size_bytes", map[string]string{"stream": coordmetrics.StreamTrue}); hs != float64(len(streamedBody)) {
		t.Fatalf("expected streamed length %d, got %v", len(streamedBody), hs)
	}
}

func TestHandleInference_ErrorPathRecordsResponseBytes(t *testing.T) {
	reg := newMetricsRegistry(t)
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathCompletions, strings.NewReader("not-json"))
	rec := httptest.NewRecorder()
	newTestServer(nil).handleInference(rec, req)
	require.Equal(t, http.StatusBadRequest, rec.Code)

	if hc := histogramCount(t, reg, "llm_d_coordinator_orchestration_overhead_seconds", map[string]string{"route": coordmetrics.RouteCompletions}); hc != 1 {
		t.Fatalf("expected 1 orchestration_overhead_seconds observation on completions, got %d", hc)
	}
	if hc := histogramCount(t, reg, "llm_d_coordinator_response_size_bytes", map[string]string{"stream": coordmetrics.StreamFalse}); hc != 1 {
		t.Fatalf("expected 1 response_size_bytes observation on parse error, got %d", hc)
	}
	if hs := histogramSum(t, reg, "llm_d_coordinator_response_size_bytes", map[string]string{"stream": coordmetrics.StreamFalse}); hs <= 0 {
		t.Fatalf("expected error body bytes > 0, got %v", hs)
	}
}

// The first chunk is written 2s after the request arrives and the stream ends
// 3s later, so the sums separate the first chunk from the end of the stream.
func TestHandleInference_StreamedRequestRecordsTTFTAtFirstChunk(t *testing.T) {
	step := stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		time.Sleep(2 * time.Second)
		_, _ = rc.ResponseWriter.Write([]byte("data: first\n\n"))
		time.Sleep(3 * time.Second)
		_, _ = rc.ResponseWriter.Write([]byte("data: [DONE]\n\n"))
		return nil
	}}
	srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	synctest.Test(t, func(t *testing.T) {
		reg := newMetricsRegistry(t)
		req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m","stream":true}`))
		srv.handleInference(httptest.NewRecorder(), req)

		labels := map[string]string{"model_name": "m"}
		require.Equal(t, uint64(1), histogramCount(t, reg, "llm_d_coordinator_request_ttft_seconds", labels))
		require.InDelta(t, 2.0, histogramSum(t, reg, "llm_d_coordinator_request_ttft_seconds", labels), 1e-9)
		require.InDelta(t, 5.0, histogramSum(t, reg, "llm_d_coordinator_request_duration_seconds", labels), 1e-9)
	})
}

// ntpotStep answers a request after d, reporting outputTokens when it is
// non-negative. A negative count stands for a response that reported none.
func ntpotStep(d time.Duration, outputTokens int) stubStep {
	return stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		time.Sleep(d)
		if outputTokens >= 0 {
			n := outputTokens
			rc.OutputTokens = &n
		}
		_, _ = rc.ResponseWriter.Write([]byte(`{"id":"x"}`))
		return nil
	}}
}

func TestHandleInference_RecordsNTPOT(t *testing.T) {
	tests := []struct {
		name         string
		body         string
		elapsed      time.Duration
		outputTokens int
		wantCount    uint64
		wantSum      float64
	}{
		{name: "non_streaming", body: `{"model":"m"}`, elapsed: 10 * time.Second, outputTokens: 5, wantCount: 1, wantSum: 2.0},
		{name: "streaming", body: `{"model":"m","stream":true}`, elapsed: 10 * time.Second, outputTokens: 5, wantCount: 1, wantSum: 2.0},
		{name: "one_output_token", body: `{"model":"m"}`, elapsed: 3 * time.Second, outputTokens: 1, wantCount: 1, wantSum: 3.0},
		{name: "many_output_tokens", body: `{"model":"m"}`, elapsed: 8 * time.Second, outputTokens: 400, wantCount: 1, wantSum: 0.02},
		// A request that generated nothing has no per-token latency, and a
		// response that reported no count has nothing to divide by.
		{name: "zero_output_tokens", body: `{"model":"m"}`, elapsed: 10 * time.Second, outputTokens: 0},
		{name: "missing_usage", body: `{"model":"m"}`, elapsed: 10 * time.Second, outputTokens: -1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			step := ntpotStep(tc.elapsed, tc.outputTokens)
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(nil, stubGatewayURL))
			require.NoError(t, err)

			synctest.Test(t, func(t *testing.T) {
				reg := newMetricsRegistry(t)
				req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(tc.body))
				srv.handleInference(httptest.NewRecorder(), req)

				labels := map[string]string{"model_name": "m"}
				const name = "llm_d_coordinator_request_ntpot_seconds"
				if tc.wantCount == 0 {
					metricstest.RequireHistogramAbsent(t, reg, name, labels)
					// The request itself is still timed.
					require.Equal(t, uint64(1), histogramCount(t, reg, "llm_d_coordinator_request_duration_seconds", labels))
					return
				}
				require.Equal(t, tc.wantCount, histogramCount(t, reg, name, labels))
				require.InDelta(t, tc.wantSum, histogramSum(t, reg, name, labels), 1e-9)
				require.Equal(t, 1, seriesCount(t, reg, name), "one series, labelled like request_duration_seconds")
			})
		})
	}
}

// A step that fails after reporting a count still ends one client request, so
// the observation is made once and from the client's own elapsed time.
func TestHandleInference_RecordsNTPOTOnceForAFailedRequest(t *testing.T) {
	step := stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		time.Sleep(4 * time.Second)
		n := 2
		rc.OutputTokens = &n
		return errors.New("decode: connection reset")
	}}
	srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	synctest.Test(t, func(t *testing.T) {
		reg := newMetricsRegistry(t)
		req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m"}`))
		srv.handleInference(httptest.NewRecorder(), req)

		labels := map[string]string{"model_name": "m"}
		require.Equal(t, uint64(1), histogramCount(t, reg, "llm_d_coordinator_request_ntpot_seconds", labels))
		require.InDelta(t, 2.0, histogramSum(t, reg, "llm_d_coordinator_request_ntpot_seconds", labels), 1e-9)
	})
}

// A client that goes away mid-generation is not measured, even once the
// response has reported a running count: the latency covers the whole request
// while that count stops where the client left. The request is still timed.
func TestHandleInference_RecordsNoNTPOTWhenTheClientCancels(t *testing.T) {
	clientCtx, cancel := context.WithCancel(context.Background())
	step := stubStep{name: "decode", fn: func(ctx context.Context, rc *pipeline.RequestContext) error {
		n := 4
		rc.OutputTokens = &n
		// The client leaves after that running count reached the boundary and
		// before the response's final frame.
		cancel()
		return ctx.Err()
	}}
	srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(nil, stubGatewayURL))
	require.NoError(t, err)

	reg := newMetricsRegistry(t)
	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(`{"model":"m","stream":true}`)).WithContext(clientCtx)
	srv.handleInference(httptest.NewRecorder(), req)

	labels := map[string]string{"model_name": "m"}
	metricstest.RequireHistogramAbsent(t, reg, "llm_d_coordinator_request_ntpot_seconds", labels)
	require.Equal(t, uint64(1), histogramCount(t, reg, "llm_d_coordinator_request_duration_seconds", labels))
}

func TestHandleInference_RecordsNoTTFT(t *testing.T) {
	tests := []struct {
		name         string
		requestBody  string
		status       int
		responseBody string
	}{
		{name: "non_streamed_request", requestBody: `{"model":"m"}`, status: http.StatusOK, responseBody: `{"choices":[]}`},
		{name: "streamed_request_answered_with_an_error", requestBody: `{"model":"m","stream":true}`, status: http.StatusServiceUnavailable, responseBody: `{"error":{}}`},
		{name: "streamed_request_without_body_bytes", requestBody: `{"model":"m","stream":true}`, status: http.StatusOK, responseBody: ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			step := stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
				rc.ResponseWriter.WriteHeader(tc.status)
				_, _ = rc.ResponseWriter.Write([]byte(tc.responseBody))
				return nil
			}}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(nil, stubGatewayURL))
			require.NoError(t, err)

			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, strings.NewReader(tc.requestBody))
			rec := httptest.NewRecorder()
			srv.handleInference(rec, req)
			require.Equal(t, tc.status, rec.Code)

			metricstest.RequireHistogramAbsent(t, reg, "llm_d_coordinator_request_ttft_seconds", nil)
		})
	}
}

// SglangService/Generate streams its response on the wire whatever the request
// asks, so its TTFT follows the request's stream field.
func TestServeGRPC_RecordsTTFTForClientStreams(t *testing.T) {
	tests := []struct {
		name       string
		path       string
		request    proto.Message
		wantSeries int
	}{
		{name: "vllm_generate_stream", path: vllmpb.Inference_GenerateStream_FullMethodName,
			request: &vllmpb.GenerateRequest{}, wantSeries: 1},
		{name: "vllm_generate", path: vllmpb.Inference_Generate_FullMethodName,
			request: &vllmpb.GenerateRequest{}},
		{name: "sglang_generate_with_stream", path: sglangapiv1.SglangService_Generate_FullMethodName,
			request: &sglangapiv1.GenerateRequest{Stream: proto.Bool(true)}, wantSeries: 1},
		{name: "sglang_generate_without_stream", path: sglangapiv1.SglangService_Generate_FullMethodName,
			request: &sglangapiv1.GenerateRequest{Stream: proto.Bool(false)}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			step := stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
				_, _ = rc.ResponseWriter.Write([]byte{0, 0, 0, 0, 0})
				return nil
			}}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, err)
			body, err := grpcframe.MarshalProto(tc.request)
			require.NoError(t, err)

			req := httptest.NewRequest(http.MethodPost, tc.path, bytes.NewReader(body))
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), req)

			require.Equal(t, tc.wantSeries, seriesCount(t, reg, "llm_d_coordinator_request_ttft_seconds"))
		})
	}
}

// The gRPC ingress observes the metric on the same boundary as the HTTP one,
// for both engines and whether or not the client streams.
func TestServeGRPC_RecordsNTPOT(t *testing.T) {
	tests := []struct {
		name         string
		path         string
		request      proto.Message
		outputTokens int
		wantSeries   int
	}{
		{name: "vllm_generate_stream", path: vllmpb.Inference_GenerateStream_FullMethodName,
			request: &vllmpb.GenerateRequest{}, outputTokens: 4, wantSeries: 1},
		{name: "vllm_generate_unary", path: vllmpb.Inference_Generate_FullMethodName,
			request: &vllmpb.GenerateRequest{}, outputTokens: 4, wantSeries: 1},
		{name: "sglang_generate", path: sglangapiv1.SglangService_Generate_FullMethodName,
			request: &sglangapiv1.GenerateRequest{Stream: proto.Bool(true)}, outputTokens: 4, wantSeries: 1},
		{name: "no_reported_count", path: vllmpb.Inference_GenerateStream_FullMethodName,
			request: &vllmpb.GenerateRequest{}, outputTokens: -1},
		{name: "zero_reported_count", path: vllmpb.Inference_GenerateStream_FullMethodName,
			request: &vllmpb.GenerateRequest{}, outputTokens: 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			reg := newMetricsRegistry(t)
			step := stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
				if tc.outputTokens >= 0 {
					n := tc.outputTokens
					rc.OutputTokens = &n
				}
				_, _ = rc.ResponseWriter.Write([]byte{0, 0, 0, 0, 0})
				return nil
			}}
			srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
			require.NoError(t, err)
			body, err := grpcframe.MarshalProto(tc.request)
			require.NoError(t, err)

			req := httptest.NewRequest(http.MethodPost, tc.path, bytes.NewReader(body))
			req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), req)

			const name = "llm_d_coordinator_request_ntpot_seconds"
			require.Equal(t, tc.wantSeries, seriesCount(t, reg, name))
			if tc.wantSeries > 0 {
				require.Equal(t, uint64(1), histogramCount(t, reg, name, nil), "one observation per client request")
			}
		})
	}
}

// The gRPC ingress drops the observation on the same terms as the HTTP one: a
// frame's running count reached the boundary, and the client left before the
// stream finished.
func TestServeGRPC_RecordsNoNTPOTWhenTheClientCancels(t *testing.T) {
	reg := newMetricsRegistry(t)
	clientCtx, cancel := context.WithCancel(context.Background())
	step := stubStep{name: "decode", fn: func(ctx context.Context, rc *pipeline.RequestContext) error {
		n := 4
		rc.OutputTokens = &n
		cancel()
		return ctx.Err()
	}}
	srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)
	body, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{})
	require.NoError(t, err)

	req := httptest.NewRequest(http.MethodPost, vllmpb.Inference_GenerateStream_FullMethodName, bytes.NewReader(body)).WithContext(clientCtx)
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), req)

	metricstest.RequireHistogramAbsent(t, reg, "llm_d_coordinator_request_ntpot_seconds", nil)
	require.Equal(t, uint64(1), histogramCount(t, reg, "llm_d_coordinator_request_duration_seconds", nil))
}

// An upstream failure with the client still connected is measured: the count
// the response reported covers the whole stream.
func TestServeGRPC_RecordsNTPOTForAFailedRequest(t *testing.T) {
	reg := newMetricsRegistry(t)
	step := stubStep{name: "decode", fn: func(_ context.Context, rc *pipeline.RequestContext) error {
		n := 2
		rc.OutputTokens = &n
		return errors.New("decode: connection reset")
	}}
	srv, err := New(config.ServerConfig{}, pipeline.New([]pipeline.Step{step}), gateway.NewWithTransport(&http.Transport{}, stubGatewayURL))
	require.NoError(t, err)
	body, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{})
	require.NoError(t, err)

	req := httptest.NewRequest(http.MethodPost, vllmpb.Inference_GenerateStream_FullMethodName, bytes.NewReader(body))
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	srv.httpServer.Handler.ServeHTTP(httptest.NewRecorder(), req)

	require.Equal(t, uint64(1), histogramCount(t, reg, "llm_d_coordinator_request_ntpot_seconds", nil))
}

func TestInferenceRoute(t *testing.T) {
	require.Equal(t, coordmetrics.RouteChatCompletions, inferenceRoute(reqcommon.PathChatCompletions))
	require.Equal(t, coordmetrics.RouteCompletions, inferenceRoute(reqcommon.PathCompletions))
	require.Equal(t, coordmetrics.RouteResponses, inferenceRoute(reqcommon.PathResponses))
	require.Equal(t, coordmetrics.RouteMessages, inferenceRoute(reqcommon.PathMessages))
	require.Equal(t, coordmetrics.RouteGenerate, inferenceRoute(reqcommon.PathVLLMGenerate))
	require.Equal(t, coordmetrics.RouteUnknown, inferenceRoute("/other"))
}

func TestClassifyGRPCPipelineError_Upstream4xxMessage(t *testing.T) {
	const vllmBody = `{"error":{"message":"prompt is too long","type":"BadRequestError","code":400}}`
	code, msg := classifyGRPCPipelineError(
		&pipeline.UpstreamError{Step: "render", StatusCode: http.StatusBadRequest, Body: vllmBody}, "req-1")
	if code != codes.InvalidArgument || msg != "prompt is too long (request_id: req-1)" {
		t.Fatalf("got (%v, %q), want (InvalidArgument, %q)", code, msg, "prompt is too long (request_id: req-1)")
	}
	code, msg = classifyGRPCPipelineError(
		&pipeline.UpstreamError{Step: "render", StatusCode: http.StatusBadRequest, Body: "plain"}, "req-1")
	if code != codes.InvalidArgument || msg != "render rejected the request: HTTP 400 (request_id: req-1)" {
		t.Fatalf("plain body: got (%v, %q)", code, msg)
	}
}

type chunkedReader struct {
	data      []byte
	chunkSize int
}

func (r *chunkedReader) Read(p []byte) (int, error) {
	if len(r.data) == 0 {
		return 0, io.EOF
	}
	n := min(len(p), r.chunkSize, len(r.data))
	copy(p, r.data[:n])
	r.data = r.data[n:]
	return n, nil
}

type stallBodyReader struct {
	blocked chan struct{}
	done    chan struct{}
}

func (r *stallBodyReader) Read(_ []byte) (int, error) {
	if r.blocked != nil {
		close(r.blocked)
		r.blocked = nil
	}
	<-r.done
	return 0, io.ErrClosedPipe
}

func TestReadRequestBody(t *testing.T) {
	body64K := bytes.Repeat([]byte("a"), 64*1024)
	body1M := bytes.Repeat([]byte("b"), config.BytesPerMB)
	bodyOver1M := bytes.Repeat([]byte("c"), 2*config.BytesPerMB+17)

	tests := []struct {
		name          string
		reader        func() io.Reader
		contentLength int64
		maxBytes      int64
		want          []byte
		wantCap       int
		wantErr       error
	}{
		{
			name:          "known_length_within_initial_cap",
			reader:        func() io.Reader { return bytes.NewReader(body64K) },
			contentLength: int64(len(body64K)),
			maxBytes:      4 * config.BytesPerMB,
			want:          body64K,
			wantCap:       len(body64K) + 1,
		},
		{
			name:          "known_length_exact_1mb_boundary",
			reader:        func() io.Reader { return bytes.NewReader(body1M) },
			contentLength: int64(len(body1M)),
			maxBytes:      4 * config.BytesPerMB,
			want:          body1M,
			wantCap:       len(body1M) + 1,
		},
		{
			name:          "known_length_across_small_read_chunks",
			reader:        func() io.Reader { return &chunkedReader{data: body64K, chunkSize: 137} },
			contentLength: int64(len(body64K)),
			maxBytes:      4 * config.BytesPerMB,
			want:          body64K,
			wantCap:       len(body64K) + 1,
		},
		{
			name:          "known_length_larger_than_initial_cap_grows_to_exact_size",
			reader:        func() io.Reader { return bytes.NewReader(bodyOver1M) },
			contentLength: int64(len(bodyOver1M)),
			maxBytes:      4 * config.BytesPerMB,
			want:          bodyOver1M,
			wantCap:       len(bodyOver1M) + 1,
		},
		{
			name:          "known_length_at_exact_max_limit",
			reader:        func() io.Reader { return bytes.NewReader(body64K) },
			contentLength: int64(len(body64K)),
			maxBytes:      int64(len(body64K)),
			want:          body64K,
			wantCap:       len(body64K) + 1,
		},
		{
			name:          "unknown_length_within_limit",
			reader:        func() io.Reader { return bytes.NewReader(body64K) },
			contentLength: -1,
			maxBytes:      4 * config.BytesPerMB,
			want:          body64K,
		},
		{
			name:          "unknown_length_over_limit_stops_at_limit_plus_one",
			reader:        func() io.Reader { return bytes.NewReader(bytes.Repeat([]byte("x"), 200)) },
			contentLength: -1,
			maxBytes:      100,
			want:          bytes.Repeat([]byte("x"), 101),
		},
		{
			name:          "zero_length_empty_body",
			reader:        func() io.Reader { return bytes.NewReader(nil) },
			contentLength: 0,
			maxBytes:      100,
			want:          []byte{},
		},
		{
			name:          "zero_length_with_non_empty_body_still_reads_body",
			reader:        func() io.Reader { return strings.NewReader(`{"model":"m"}`) },
			contentLength: 0,
			maxBytes:      100,
			want:          []byte(`{"model":"m"}`),
		},
		{
			name:          "declared_length_over_max_limit_reads_limit_plus_one",
			reader:        func() io.Reader { return bytes.NewReader(bytes.Repeat([]byte("x"), 200)) },
			contentLength: 200,
			maxBytes:      100,
			want:          bytes.Repeat([]byte("x"), 101),
		},
		{
			name:          "body_longer_than_declared_length_within_limit",
			reader:        func() io.Reader { return bytes.NewReader(bytes.Repeat([]byte("d"), 256)) },
			contentLength: 10,
			maxBytes:      1024,
			want:          bytes.Repeat([]byte("d"), 256),
		},
		{
			name:          "body_longer_than_declared_length_over_limit_stops_at_limit_plus_one",
			reader:        func() io.Reader { return bytes.NewReader(bytes.Repeat([]byte("d"), 200)) },
			contentLength: 10,
			maxBytes:      100,
			want:          bytes.Repeat([]byte("d"), 101),
		},
		{
			name:          "body_shorter_than_declared_length_before_eof",
			reader:        func() io.Reader { return bytes.NewReader([]byte("short")) },
			contentLength: 100,
			maxBytes:      1024,
			want:          []byte("short"),
		},
		{
			name:          "partial_read_error_returns_bytes_read_before_error",
			reader:        func() io.Reader { return &erroringReader{prefix: []byte(`{"mod`)} },
			contentLength: 100,
			maxBytes:      1024,
			want:          []byte(`{"mod`),
			wantErr:       io.ErrUnexpectedEOF,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := readRequestBody(tc.reader(), tc.contentLength, tc.maxBytes)
			if tc.wantErr != nil {
				require.ErrorIs(t, err, tc.wantErr)
			} else {
				require.NoError(t, err)
			}
			require.Equal(t, tc.want, got)
			if tc.wantCap > 0 {
				require.Equal(t, tc.wantCap, cap(got))
			}
		})
	}
}

func TestReadRequestBody_SingleAllocWithinInitialCap(t *testing.T) {
	for _, tc := range []struct {
		name string
		size int
	}{
		{name: "64kb", size: 64 * 1024},
		{name: "1mb", size: config.BytesPerMB},
	} {
		t.Run(tc.name, func(t *testing.T) {
			payload := bytes.Repeat([]byte("a"), tc.size)
			var r bytes.Reader
			maxBytes := int64(4 * config.BytesPerMB)
			allocs := testing.AllocsPerRun(20, func() {
				r.Reset(payload)
				got, err := readRequestBody(&r, int64(len(payload)), maxBytes)
				if err != nil || len(got) != len(payload) {
					t.Fatalf("unexpected result: len=%d err=%v", len(got), err)
				}
			})
			require.Equal(t, 1.0, allocs, "known-length body within initial cap must allocate once")
		})
	}
}

func TestReadRequestBody_DoesNotPreallocateDeclaredSize(t *testing.T) {
	const declared = 64 * config.BytesPerMB
	done := make(chan struct{})
	defer close(done)
	blocked := make(chan struct{})

	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	go func() {
		_, _ = readRequestBody(&stallBodyReader{blocked: blocked, done: done}, declared, declared)
	}()

	select {
	case <-blocked:
	case <-time.After(5 * time.Second):
		t.Fatal("readRequestBody did not block on body read")
	}
	runtime.ReadMemStats(&after)
	grew := int64(after.HeapAlloc) - int64(before.HeapAlloc)
	require.Less(t, grew, int64(readBodyInitialCap)*2, "stalled upload must not reserve the declared %d bytes", declared)
}

func TestHandleInference_KnownContentLengthReadErrorRecordsPartialRequestSize(t *testing.T) {
	reg := newMetricsRegistry(t)

	partial := []byte(`{"mod`)
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", &erroringReader{prefix: partial})
	req.ContentLength = 100
	rec := httptest.NewRecorder()
	newTestServer(nil).handleInference(rec, req)
	require.Equal(t, http.StatusBadRequest, rec.Code)

	require.Equal(t, uint64(1), histogramCount(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": coordmetrics.ModelUnknown}))
	require.InDelta(t, float64(len(partial)), histogramSum(t, reg, "llm_d_coordinator_request_size_bytes", map[string]string{"model_name": coordmetrics.ModelUnknown}), 1e-9)
}
