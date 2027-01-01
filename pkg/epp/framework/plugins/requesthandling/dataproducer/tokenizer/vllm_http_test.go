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

package tokenizer

import (
	"bufio"
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.opentelemetry.io/contrib/instrumentation/net/http/otelhttp"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/propagation"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	tokenizerTypes "github.com/llm-d/llm-d-router/pkg/kvcache/tokenization/types"
	"github.com/llm-d/llm-d-router/test/utils"
)

func newHTTPRenderer(t *testing.T, srv *httptest.Server) *vllmHTTPRenderer {
	t.Helper()
	r, err := newVLLMHTTPRenderer(&vllmConfig{URL: srv.URL})
	require.NoError(t, err)
	return r
}

func TestVLLMHTTPRenderer_TimeoutBudgets(t *testing.T) {
	for _, tc := range []struct {
		name                      string
		cfg                       vllmConfig
		completions, conversation time.Duration
		parent                    time.Duration
	}{
		{"defaults", vllmConfig{}, 5 * time.Second, 30 * time.Second, 0},
		{"short budget", vllmConfig{Timeout: "5s", MMTimeout: "5s"}, 5 * time.Second, 5 * time.Second, 0},
		{"timeout exceeds mmTimeout", vllmConfig{Timeout: "45s", MMTimeout: "30s"}, 45 * time.Second, 45 * time.Second, 0},
		{"parent deadline", vllmConfig{}, 5 * time.Second, 30 * time.Second, 2 * time.Second},
	} {
		for _, req := range []struct {
			path, raw string
		}{
			{completionsRenderPath, `{"model":"m","prompt":"text"}`},
			{chatRenderPath, `{"model":"m","messages":[{"role":"user","content":"text"}]}`},
			{chatRenderPath, `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/image.png"}}]}]}`},
			{messagesRenderPath, `{"model":"m","messages":[{"role":"user","content":"text"}]}`},
			{messagesRenderPath, `{"model":"m","messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://example.com/image.png"}}]}]}`},
		} {
			t.Run(tc.name+req.path, func(t *testing.T) {
				r, err := newVLLMHTTPRenderer(&tc.cfg)
				require.NoError(t, err)
				ctx := context.Background()
				if tc.parent > 0 {
					var cancel context.CancelFunc
					ctx, cancel = context.WithTimeout(ctx, tc.parent)
					defer cancel()
				}
				want := tc.conversation
				if req.path == completionsRenderPath {
					want = tc.completions
				}
				start := time.Now()
				called := false
				r.client.Transport = roundTripperFunc(func(request *http.Request) (*http.Response, error) {
					called = true
					deadline, ok := request.Context().Deadline()
					require.True(t, ok)
					if parentDeadline, ok := ctx.Deadline(); ok {
						require.Equal(t, parentDeadline, deadline)
					} else {
						require.False(t, deadline.Before(start.Add(want)))
						require.False(t, deadline.After(time.Now().Add(want)))
					}
					body, err := io.ReadAll(request.Body)
					require.NoError(t, err)
					require.Equal(t, req.raw, string(body))
					response := `{"token_ids":[1]}`
					if req.path == completionsRenderPath {
						response = "[" + response + "]"
					}
					return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(response)), Header: make(http.Header)}, nil
				})
				switch req.path {
				case completionsRenderPath:
					_, _, err = r.Render(ctx, fwkrequest.RawPayload(req.raw))
				case chatRenderPath:
					_, _, err = r.RenderChat(ctx, fwkrequest.RawPayload(req.raw))
				case messagesRenderPath:
					_, _, err = r.RenderMessages(ctx, fwkrequest.RawPayload(req.raw))
				}
				require.NoError(t, err)
				require.True(t, called)
			})
		}
	}
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// httpFixture mimics vLLM's /render endpoints and captures request bodies
// and Authorization headers.
func httpFixture(t *testing.T, completionsResp []renderResponse, chatResp renderResponse) (*httptest.Server, *httpCaptured) {
	t.Helper()
	cap := &httpCaptured{}
	mux := http.NewServeMux()
	mux.HandleFunc(completionsRenderPath, func(w http.ResponseWriter, r *http.Request) {
		cap.completions, _ = io.ReadAll(r.Body)
		cap.completionsAuth = r.Header.Get("Authorization")
		_ = json.NewEncoder(w).Encode(completionsResp)
	})
	mux.HandleFunc(chatRenderPath, func(w http.ResponseWriter, r *http.Request) {
		cap.chat, _ = io.ReadAll(r.Body)
		cap.chatAuth = r.Header.Get("Authorization")
		_ = json.NewEncoder(w).Encode(chatResp)
	})
	return httptest.NewServer(mux), cap
}

type httpCaptured struct {
	completions, chat         []byte
	completionsAuth, chatAuth string
}

func TestVLLMHTTPRenderer_Render(t *testing.T) {
	srv, cap := httpFixture(t,
		[]renderResponse{{TokenIDs: []uint32{1, 2, 3}}}, renderResponse{})
	defer srv.Close()

	r := newHTTPRenderer(t, srv)
	allTokenIDs, offsets, err := r.Render(context.Background(), fwkrequest.PayloadMap{"prompt": "hello"})
	require.NoError(t, err)
	assert.Equal(t, [][]uint32{{1, 2, 3}}, allTokenIDs)
	assert.Nil(t, offsets)

	var sent map[string]any
	require.NoError(t, json.Unmarshal(cap.completions, &sent))
	assert.NotContains(t, sent, "model")
	assert.Equal(t, "hello", sent["prompt"])
}

func TestProduce_CompletionsVLLMHTTPUsesRawPayload(t *testing.T) {
	srv, cap := httpFixture(t,
		[]renderResponse{{TokenIDs: []uint32{4, 5}}}, renderResponse{})
	defer srv.Close()

	req := &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			Completions: &fwkrequest.CompletionsRequest{
				Prompt: fwkrequest.Prompt{Raw: "hello"},
			},
			Payload: fwkrequest.PayloadMap{
				"prompt":      "hello",
				"dummy_field": "kept",
			},
		},
	}

	p := newTestPlugin(newHTTPRenderer(t, srv))
	require.NoError(t, p.Produce(context.Background(), req, nil))
	require.NotNil(t, req.Body.TokenizedRequest)
	assert.Equal(t, []uint32{4, 5}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)

	var sent map[string]any
	require.NoError(t, json.Unmarshal(cap.completions, &sent))
	assert.Equal(t, "kept", sent["dummy_field"])
	assert.NotContains(t, sent, "model")
}

// TestVLLMHTTPRenderer_RenderChat_Multimodal covers the chat endpoint: the raw
// payload is forwarded directly and multimodal features are converted from wire
// format to kvcache map shape.
func TestVLLMHTTPRenderer_RenderChat_Multimodal(t *testing.T) {
	srv, cap := httpFixture(t, nil, renderResponse{
		TokenIDs: []uint32{1, 2, 3, 4, 5},
		Features: &renderMMFeatures{
			MMHashes: map[string][]string{"image": {"abc123"}},
			MMPlaceholders: map[string][]renderPlaceholder{
				"image": {{Offset: 2, Length: 3}},
			},
		},
	})
	defer srv.Close()

	r := newHTTPRenderer(t, srv)
	payload := fwkrequest.PayloadMap{
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,xx"}},
					map[string]any{"type": "text", "text": "describe"},
				},
			},
		},
		"add_generation_prompt": true,
	}
	tokenIDs, mm, err := r.RenderChat(context.Background(), payload)
	require.NoError(t, err)
	assert.Equal(t, []uint32{1, 2, 3, 4, 5}, tokenIDs)
	require.NotNil(t, mm)
	assert.Equal(t, []string{"abc123"}, mm.MMHashes["image"])
	require.Len(t, mm.MMPlaceholders["image"], 1)
	assert.Equal(t, 2, mm.MMPlaceholders["image"][0].Offset)
	assert.Equal(t, 3, mm.MMPlaceholders["image"][0].Length)

	var sent map[string]any
	require.NoError(t, json.Unmarshal(cap.chat, &sent))
	assert.NotContains(t, sent, "model")
	assert.Equal(t, true, sent["add_generation_prompt"])
	msgs, ok := sent["messages"].([]any)
	require.True(t, ok)
	require.Len(t, msgs, 1)
	parts, ok := msgs[0].(map[string]any)["content"].([]any)
	require.True(t, ok, "structured content must be forwarded as an array of parts")
	require.Len(t, parts, 2)
	assert.Equal(t, "image_url", parts[0].(map[string]any)["type"])
	assert.Equal(t, "text", parts[1].(map[string]any)["type"])
}

func TestVLLMHTTPRenderer_RenderChat_ForwardsMMContentBlocks(t *testing.T) {
	srv, cap := httpFixture(t, nil, renderResponse{TokenIDs: []uint32{6, 7}})
	defer srv.Close()

	payload := fwkrequest.PayloadMap{
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{
						"type":        "input_audio",
						"input_audio": map[string]any{"data": "AAAA", "format": "wav"},
					},
					map[string]any{
						"type":      "video_url",
						"video_url": map[string]any{"url": "https://example.test/video.mp4"},
					},
				},
			},
		},
	}

	r := newHTTPRenderer(t, srv)
	tokenIDs, _, err := r.RenderChat(context.Background(), payload)
	require.NoError(t, err)
	assert.Equal(t, []uint32{6, 7}, tokenIDs)

	var sent map[string]any
	require.NoError(t, json.Unmarshal(cap.chat, &sent))
	msgs, ok := sent["messages"].([]any)
	require.True(t, ok)
	require.Len(t, msgs, 1)
	parts, ok := msgs[0].(map[string]any)["content"].([]any)
	require.True(t, ok)
	require.Len(t, parts, 2)

	audio, ok := parts[0].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "input_audio", audio["type"])
	inputAudio, ok := audio["input_audio"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "wav", inputAudio["format"])

	video, ok := parts[1].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "video_url", video["type"])
	videoURL, ok := video["video_url"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "https://example.test/video.mp4", videoURL["url"])
}

func TestProduce_ChatCompletionsVLLMHTTPUsesRawPayload(t *testing.T) {
	srv, cap := httpFixture(t, nil, renderResponse{TokenIDs: []uint32{9, 10}})
	defer srv.Close()

	req := &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hi"}}}),
			Payload: fwkrequest.PayloadMap{
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
				"model":    "caller-supplied-model",
				"dummy":    "kept",
				"reasoning": map[string]any{
					"effort": "high",
				},
			},
		},
	}

	p := newTestPlugin(newHTTPRenderer(t, srv))
	require.NoError(t, p.Produce(context.Background(), req, nil))
	require.NotNil(t, req.Body.TokenizedRequest)
	assert.Equal(t, []uint32{9, 10}, req.Body.TokenizedRequest.Prompts[0].TokenIDs)

	var sent map[string]any
	require.NoError(t, json.Unmarshal(cap.chat, &sent))
	assert.Equal(t, "kept", sent["dummy"])
	assert.Equal(t, map[string]any{"effort": "high"}, sent["reasoning"])
	assert.Equal(t, "caller-supplied-model", sent["model"])
}

func TestProduce_VLLMHTTPForwardsAuthorization(t *testing.T) {
	t.Setenv(reqcommon.VLLMAPIKeyEnvVar, "warmup-secret")
	srv, cap := httpFixture(t,
		[]renderResponse{{TokenIDs: []uint32{1}}}, renderResponse{TokenIDs: []uint32{2}})
	defer srv.Close()

	p := newTestPlugin(newHTTPRenderer(t, srv))

	authReq := func() *scheduling.InferenceRequest {
		return &scheduling.InferenceRequest{
			Headers: map[string]string{"authorization": "Bearer secret-token"},
			Body: &fwkrequest.InferenceRequestBody{
				RawBody:         []byte(`{"messages":[{"role":"user","content":"hi"}]}`),
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hi"}}}),
			},
		}
	}

	require.NoError(t, p.Produce(context.Background(), authReq(), nil))
	assert.Equal(t, "Bearer secret-token", cap.chatAuth)

	completions := authReq()
	completions.Body = &fwkrequest.InferenceRequestBody{
		RawBody:     []byte(`{"prompt":"hello"}`),
		Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: "hello"}},
	}
	require.NoError(t, p.Produce(context.Background(), completions, nil))
	assert.Equal(t, "Bearer secret-token", cap.completionsAuth)

	cap.chatAuth = ""
	require.NoError(t, p.Produce(context.Background(), &scheduling.InferenceRequest{
		Body: &fwkrequest.InferenceRequestBody{
			RawBody:         []byte(`{"messages":[{"role":"user","content":"hi"}]}`),
			ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: "hi"}}}),
		},
	}, nil))
	assert.Empty(t, cap.chatAuth, "request without Authorization must not send one")
}

func TestRenderBackend_WarmupStopsOnAuthRejection(t *testing.T) {
	for _, tc := range []struct {
		name       string
		status     int
		wantsRetry bool
	}{
		{name: "401 gives up", status: http.StatusUnauthorized},
		{name: "403 gives up", status: http.StatusForbidden},
		{name: "503 retries", status: http.StatusServiceUnavailable, wantsRetry: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				calls++
				w.WriteHeader(tc.status)
			}))
			defer srv.Close()

			ctx, cancel := context.WithTimeout(context.Background(), warmupRetryInterval/2)
			defer cancel()
			renderBackend{tk: newHTTPRenderer(t, srv)}.warmup(ctx)

			assert.Equal(t, 1, calls)
			if tc.wantsRetry {
				assert.ErrorIs(t, ctx.Err(), context.DeadlineExceeded, "non-auth failure must keep retrying until ctx ends")
			} else {
				assert.NoError(t, ctx.Err(), "auth failure must return before the retry interval")
			}
		})
	}
}

func TestRenderBackend_WarmupUsesAPIKeyEnv(t *testing.T) {
	srv, cap := httpFixture(t,
		[]renderResponse{{TokenIDs: []uint32{1}}}, renderResponse{TokenIDs: []uint32{2}})
	defer srv.Close()

	t.Setenv(reqcommon.VLLMAPIKeyEnvVar, "warmup-secret")
	r := newHTTPRenderer(t, srv)

	ctx, cancel := context.WithTimeout(context.Background(), warmupRetryInterval/2)
	defer cancel()
	renderBackend{tk: r, warmupAuth: reqcommon.VLLMAPIKeyAuthorization()}.warmup(ctx) // wired as in NewPlugin

	assert.Equal(t, "Bearer warmup-secret", cap.chatAuth)
	assert.NoError(t, ctx.Err(), "warmup must succeed and return before the retry interval")
}

func TestVLLMHTTPRenderer_RenderMultiPrompt(t *testing.T) {
	srv, _ := httpFixture(t,
		[]renderResponse{
			{TokenIDs: []uint32{1, 2, 3}},
			{TokenIDs: []uint32{4, 5}},
		}, renderResponse{})
	defer srv.Close()

	r := newHTTPRenderer(t, srv)
	allTokenIDs, offsets, err := r.Render(context.Background(), fwkrequest.PayloadMap{"prompt": []string{"alpha", "beta"}})
	require.NoError(t, err)
	assert.Equal(t, [][]uint32{{1, 2, 3}, {4, 5}}, allTokenIDs)
	assert.Nil(t, offsets)
}

func TestVLLMHTTPRenderer_HTTPError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer srv.Close()

	r := newHTTPRenderer(t, srv)
	_, _, err := r.Render(context.Background(), fwkrequest.PayloadMap{"prompt": "x"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "500")
}

func TestVLLMHTTPRenderer_DecodeErrorClassification(t *testing.T) {
	for _, tc := range []struct {
		cause  error
		result string
		reason string
	}{
		{context.DeadlineExceeded, renderResultTimeout, renderReasonTimeout},
		{context.Canceled, renderResultCanceled, ""},
		{io.EOF, renderResultError, renderReasonDecode},
		{io.ErrUnexpectedEOF, renderResultError, renderReasonDecode},
	} {
		t.Run(tc.cause.Error(), func(t *testing.T) {
			renderer := &vllmHTTPRenderer{
				client: &http.Client{Transport: roundTripperFunc(func(*http.Request) (*http.Response, error) {
					return &http.Response{StatusCode: http.StatusOK, Body: failingRenderBody{err: tc.cause}}, nil
				})},
			}
			var out renderResponse
			retryable, err := renderer.postJSONAttempt(t.Context(), defaultHTTPRenderURL, chatRenderPath, []byte(`{}`), &out)
			require.ErrorIs(t, err, errRenderDecode)
			require.ErrorIs(t, err, tc.cause)
			assert.Equal(t, tc.cause == io.EOF || tc.cause == io.ErrUnexpectedEOF || tc.cause == context.DeadlineExceeded, retryable)
			result, reason := classifyRenderError(err)
			assert.Equal(t, tc.result, result)
			assert.Equal(t, tc.reason, reason)
			assert.Equal(t, errRenderDecode.Error(), err.Error())
		})
	}
}

func TestPluginFactory_RejectsBothBackends(t *testing.T) {
	params := `{
		"modelName": "m",
		"estimate": {},
		"vllm": {"url": "http://localhost:8000"}
	}`
	handle := plugin.NewEppHandle(utils.NewTestContext(t), nil)
	p, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(params)), handle)
	require.Error(t, err)
	assert.Nil(t, p)
	assert.Contains(t, err.Error(), "only one of")
}

// The plugin has no UDS backend, so a config still carrying its parameter is
// rejected by strict decoding rather than silently ignored.
func TestPluginFactory_RejectsUDSTokenizerConfig(t *testing.T) {
	params := `{
		"modelName": "m",
		"udsTokenizerConfig": {"socketFile": "/tmp/foo.sock"}
	}`
	handle := plugin.NewEppHandle(utils.NewTestContext(t), nil)
	p, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(params)), handle)
	require.Error(t, err)
	assert.Nil(t, p)
	assert.Contains(t, err.Error(), `unknown field "udsTokenizerConfig"`)
}

func TestPluginFactory_HTTPBackend_BadTimeout(t *testing.T) {
	params := `{
		"modelName": "m",
		"vllm": {"timeout": "nope"}
	}`
	handle := plugin.NewEppHandle(utils.NewTestContext(t), nil)
	p, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(params)), handle)
	require.Error(t, err)
	assert.Nil(t, p)
	assert.Contains(t, err.Error(), "invalid 'timeout'")
}

func TestPluginFactory_HTTPBackend_RejectsNonPositiveTimeouts(t *testing.T) {
	tests := []struct {
		name    string
		vllm    string
		wantErr string
	}{
		{name: "rejects_zero_timeout", vllm: `{"timeout": "0s"}`, wantErr: "invalid 'timeout'"},
		{name: "rejects_negative_timeout", vllm: `{"timeout": "-1s"}`, wantErr: "invalid 'timeout'"},
		{name: "rejects_zero_mm_timeout", vllm: `{"mmTimeout": "0s"}`, wantErr: "invalid 'mmTimeout'"},
		{name: "rejects_negative_mm_timeout", vllm: `{"mmTimeout": "-5s"}`, wantErr: "invalid 'mmTimeout'"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params := `{"modelName": "m", "vllm": ` + tt.vllm + `}`
			handle := plugin.NewEppHandle(t.Context(), nil)
			p, err := PluginFactory("test", plugin.StrictDecoder(json.RawMessage(params)), handle)
			require.Error(t, err)
			assert.Nil(t, p)
			assert.Contains(t, err.Error(), tt.wantErr)
			assert.Contains(t, err.Error(), "must be a positive duration")
		})
	}
}

// The render transport must inject W3C trace context so the vLLM pod shares
// the same trace id as the EPP request.
func TestVLLMHTTPRenderer_RenderPropagatesTraceContext(t *testing.T) {
	prevProp := otel.GetTextMapPropagator()
	otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(propagation.TraceContext{}, propagation.Baggage{}))
	t.Cleanup(func() { otel.SetTextMapPropagator(prevProp) })

	var gotTraceparent string
	done := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotTraceparent = r.Header.Get("traceparent")
		close(done)
		_ = json.NewEncoder(w).Encode([]renderResponse{{TokenIDs: []uint32{1}}})
	}))
	defer srv.Close()

	r := newHTTPRenderer(t, srv)

	traceID, err := trace.TraceIDFromHex("0123456789abcdef0123456789abcdef")
	require.NoError(t, err)
	spanID, err := trace.SpanIDFromHex("0123456789abcdef")
	require.NoError(t, err)
	sc := trace.NewSpanContext(trace.SpanContextConfig{
		TraceID:    traceID,
		SpanID:     spanID,
		TraceFlags: trace.FlagsSampled,
		Remote:     true,
	})
	ctx := trace.ContextWithSpanContext(context.Background(), sc)

	_, _, err = r.Render(ctx, fwkrequest.PayloadMap{"prompt": "hello"})
	require.NoError(t, err)
	<-done

	if gotTraceparent == "" {
		t.Fatal("expected traceparent header to be injected into outbound render request, got none")
	}
	if !strings.Contains(gotTraceparent, traceID.String()) {
		t.Fatalf("expected outbound traceparent to carry trace ID %s, got %q", traceID, gotTraceparent)
	}
}

func TestVLLMHTTPRenderer_TLSInsecureSkipVerify(t *testing.T) {
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode([]renderResponse{{TokenIDs: []uint32{1, 2}}})
	}))
	defer srv.Close()

	r, err := newVLLMHTTPRenderer(&vllmConfig{
		URL:                srv.URL,
		InsecureSkipVerify: true,
	})
	require.NoError(t, err)

	tokenIDs, _, err := r.Render(context.Background(), fwkrequest.PayloadMap{"prompt": "hello"})
	require.NoError(t, err)
	assert.Equal(t, [][]uint32{{1, 2}}, tokenIDs)
}

func TestVLLMHTTPRenderer_TLSWithCACert(t *testing.T) {
	srv := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode([]renderResponse{{TokenIDs: []uint32{3, 4}}})
	}))
	defer srv.Close()

	caFile := filepath.Join(t.TempDir(), "ca.pem")
	require.NoError(t, os.WriteFile(caFile, encodeCertPEM(srv.Certificate()), 0o600))

	r, err := newVLLMHTTPRenderer(&vllmConfig{
		URL:        srv.URL,
		CACertPath: caFile,
	})
	require.NoError(t, err)

	tokenIDs, _, err := r.Render(context.Background(), fwkrequest.PayloadMap{"prompt": "hello"})
	require.NoError(t, err)
	assert.Equal(t, [][]uint32{{3, 4}}, tokenIDs)
}

func TestVLLMHTTPRenderer_TLSWithMTLS(t *testing.T) {
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode([]renderResponse{{TokenIDs: []uint32{5, 6}}})
	}))
	srv.TLS = &tls.Config{
		ClientAuth: tls.RequireAnyClientCert,
	}
	srv.StartTLS()
	defer srv.Close()

	dir := t.TempDir()
	clientCert, clientKey := generateTestCert(t, dir)

	r, err := newVLLMHTTPRenderer(&vllmConfig{
		URL:                srv.URL,
		InsecureSkipVerify: true,
		ClientCertPath:     clientCert,
		ClientKeyPath:      clientKey,
	})
	require.NoError(t, err)

	tokenIDs, _, err := r.Render(context.Background(), fwkrequest.PayloadMap{"prompt": "hello"})
	require.NoError(t, err)
	assert.Equal(t, [][]uint32{{5, 6}}, tokenIDs)
}

func TestVLLMHTTPRenderer_TLSBadCACertPath(t *testing.T) {
	_, err := newVLLMHTTPRenderer(&vllmConfig{
		URL:        "https://localhost:9999",
		CACertPath: "/nonexistent/ca.pem",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "reading render CA cert")
}

func TestVLLMHTTPRenderer_TLSBadClientCert(t *testing.T) {
	_, err := newVLLMHTTPRenderer(&vllmConfig{
		URL:            "https://localhost:9999",
		ClientCertPath: "/nonexistent/client.pem",
		ClientKeyPath:  "/nonexistent/client.key",
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "loading render client cert")
}

// encodeCertPEM encodes an x509 certificate as PEM.
func encodeCertPEM(cert *x509.Certificate) []byte {
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: cert.Raw})
}

// generateTestCert creates a self-signed cert/key pair for mTLS testing.
func generateTestCert(t *testing.T, dir string) (certPath, keyPath string) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	require.NoError(t, err)

	template := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		NotBefore:    time.Now(),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageClientAuth},
	}
	certDER, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
	require.NoError(t, err)

	certPath = filepath.Join(dir, "client.pem")
	require.NoError(t, os.WriteFile(certPath, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: certDER}), 0o600))

	keyDER, err := x509.MarshalECPrivateKey(key)
	require.NoError(t, err)
	keyPath = filepath.Join(dir, "client.key")
	require.NoError(t, os.WriteFile(keyPath, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}), 0o600))
	return certPath, keyPath
}

// TestBuildChatRenderRequest_MessageFields asserts the wire shape of rebuilt
// messages: tool_calls and reasoning ride along, tool messages carry
// tool_call_id, and content is omitted when absent.
func TestBuildChatRenderRequest_MessageFields(t *testing.T) {
	req := &tokenizerTypes.RenderChatRequest{
		Conversation: []tokenizerTypes.Conversation{
			{Role: "assistant", Content: nil, Reasoning: "hmm", ToolCalls: []any{map[string]any{
				"id":   "t1",
				"type": "function",
				"function": map[string]any{
					"name":      "run",
					"arguments": `{"cmd": "ls"}`,
				},
			}}},
			{Role: "tool", ToolCallID: "t1", Content: &tokenizerTypes.Content{Raw: "out"}},
		},
	}

	data, err := json.Marshal(buildChatRenderRequest(req))
	require.NoError(t, err)

	var msgs []map[string]any
	require.NoError(t, json.Unmarshal(data, &struct {
		Messages *[]map[string]any `json:"messages"`
	}{&msgs}))
	require.Len(t, msgs, 2)

	assert.NotContains(t, msgs[0], "content", "assistant with only tool_calls omits content")
	assert.Equal(t, "hmm", msgs[0]["reasoning"])
	assert.Equal(t, []any{map[string]any{
		"id":   "t1",
		"type": "function",
		"function": map[string]any{
			"name":      "run",
			"arguments": `{"cmd": "ls"}`,
		},
	}}, msgs[0]["tool_calls"])

	assert.Equal(t, "tool", msgs[1]["role"])
	assert.Equal(t, "t1", msgs[1]["tool_call_id"])
	assert.Equal(t, "out", msgs[1]["content"])
}

// TestBuildChatRenderRequest_AudioBlocks asserts the render fallback path
// preserves audio_url and input_audio parts so non-PayloadMap callers
// (e.g. Vertex AI gRPC) still reach vLLM with audio intact.
func TestBuildChatRenderRequest_AudioBlocks(t *testing.T) {
	req := &tokenizerTypes.RenderChatRequest{
		Conversation: []tokenizerTypes.Conversation{
			{Role: "user", Content: &tokenizerTypes.Content{Structured: []tokenizerTypes.ContentBlock{
				{Type: "text", Text: "transcribe this"},
				{Type: "audio_url", AudioURL: tokenizerTypes.AudioURLBlock{URL: "https://example.test/speech.wav"}},
				{Type: "input_audio", InputAudio: tokenizerTypes.AudioBlock{Data: "AAAA", Format: "wav"}},
			}}},
		},
	}

	data, err := json.Marshal(buildChatRenderRequest(req))
	require.NoError(t, err)

	var msgs []map[string]any
	require.NoError(t, json.Unmarshal(data, &struct {
		Messages *[]map[string]any `json:"messages"`
	}{&msgs}))
	require.Len(t, msgs, 1)
	parts, ok := msgs[0]["content"].([]any)
	require.True(t, ok, "structured content must be forwarded as an array of parts")
	require.Len(t, parts, 3)

	assert.Equal(t, "text", parts[0].(map[string]any)["type"])

	audioURL, ok := parts[1].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "audio_url", audioURL["type"])
	require.Equal(t, map[string]any{"url": "https://example.test/speech.wav"}, audioURL["audio_url"])

	inputAudio, ok := parts[2].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "input_audio", inputAudio["type"])
	require.Equal(t, map[string]any{"data": "AAAA", "format": "wav"}, inputAudio["input_audio"])
}

func BenchmarkHTTPRenderToolTelemetry(b *testing.B) {
	originalPropagator := otel.GetTextMapPropagator()
	otel.SetTextMapPropagator(propagation.TraceContext{})
	b.Cleanup(func() { otel.SetTextMapPropagator(originalPropagator) })
	for _, recording := range []bool{false, true} {
		b.Run(fmt.Sprintf("tracing_%t", recording), func(b *testing.B) {
			originalProvider := otel.GetTracerProvider()
			var provider trace.TracerProvider = noop.NewTracerProvider()
			if recording {
				tp := sdktrace.NewTracerProvider(sdktrace.WithSampler(sdktrace.AlwaysSample()))
				provider = tp
				b.Cleanup(func() { _ = tp.Shutdown(context.Background()) })
			}
			otel.SetTracerProvider(provider)
			b.Cleanup(func() { otel.SetTracerProvider(originalProvider) })
			tracer := provider.Tracer("benchmark")
			for _, size := range []int{1024, 1024 * 1024} {
				for _, tools := range []bool{false, true} {
					fields := ""
					if tools {
						fields = `,"tools":[{"type":"function","function":{"name":"benchmark_tool","parameters":{"type":"object"}}}],"tool_choice":"auto"`
					}
					body := fwkrequest.RawPayload(fmt.Sprintf(`{"model":"benchmark","messages":[{"role":"user","content":"%s"}],"max_tokens":64%s}`, strings.Repeat("x", size), fields))
					for _, transformed := range []bool{false, true} {
						for _, observed := range []bool{false, true} {
							b.Run(fmt.Sprintf("bytes_%d/tools_%t/transformed_%t/observed_%t", size, tools, transformed, observed), func(b *testing.B) {
								renderer, err := newVLLMHTTPRenderer(&vllmConfig{PrefillOnly: transformed, OmitMMKwargs: transformed})
								if err != nil {
									b.Fatal(err)
								}
								renderer.pluginName = "benchmark"
								renderer.client.Transport = otelhttp.NewTransport(&renderTraceTransport{base: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
									_, err := io.Copy(io.Discard, req.Body)
									_ = req.Body.Close()
									if err != nil {
										return nil, err
									}
									return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(`{"token_ids":[1]}`))}, nil
								})})
								baseCtx := context.Background()
								if !observed {
									baseCtx = withUnobservedRender(baseCtx)
								}
								b.ReportAllocs()
								b.SetBytes(int64(len(body)))
								b.ResetTimer()
								for range b.N {
									ctx, span := tracer.Start(baseCtx, "tokenize")
									start := time.Now()
									var out renderResponse
									err := renderer.postJSON(ctx, chatRenderPath, body, time.Second, &out)
									if !observed {
										// Retain existing render metrics in the observation-disabled baseline.
										renderer.observeRender(context.Background(), chatRenderPath, time.Second, time.Since(start), err)
									}
									span.End()
									if err != nil || len(out.TokenIDs) != 1 {
										b.Fatalf("render failed: %v", err)
									}
								}
							})
						}
					}
				}
			}
		})
	}
}

// Route-specific span names make render calls identifiable in traces.
func TestVLLMHTTPRenderer_RenderSpanName(t *testing.T) {
	prevTP := otel.GetTracerProvider()
	exporter := tracetest.NewInMemoryExporter()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter))
	otel.SetTracerProvider(tp)
	t.Cleanup(func() {
		otel.SetTracerProvider(prevTP)
		_ = tp.Shutdown(context.Background())
	})

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`[{"token_ids":[1]}]`))
	}))
	defer srv.Close()

	// The transport resolves its tracer from the global provider at
	// construction, so the renderer must be built after the swap above.
	r := newHTTPRenderer(t, srv)

	ctx, span := tp.Tracer("test").Start(context.Background(), "parent")
	_, _, err := r.Render(ctx, fwkrequest.PayloadMap{"prompt": "hello"})
	span.End()
	require.NoError(t, err)

	var clientSpans []tracetest.SpanStub
	for _, s := range exporter.GetSpans() {
		if s.SpanKind == trace.SpanKindClient {
			clientSpans = append(clientSpans, s)
		}
	}
	require.NotEmpty(t, clientSpans, "expected a client span for the render call")
	for _, s := range clientSpans {
		assert.Equal(t, "tokenize_render /v1/completions/render", s.Name)
	}
}

// TestVLLMHTTPRenderer_RustStandaloneRenderer verifies compatibility with the
// response shapes produced by the standalone Rust renderer (`vllm-rs render`).
// The Rust renderer returns {"token_ids": [...]} without multimodal features.
func TestVLLMHTTPRenderer_RustStandaloneRenderer(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc(chatRenderPath, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"token_ids":[101, 2054, 2003, 1037, 3231, 102]}`))
	})
	mux.HandleFunc(completionsRenderPath, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`[{"token_ids":[101, 2054, 2003, 1037, 3231, 102]}]`))
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	r := newHTTPRenderer(t, srv)

	chatTokens, features, err := r.RenderChat(context.Background(), fwkrequest.PayloadMap{
		"messages": []any{map[string]any{"role": "user", "content": "hello world"}},
	})
	require.NoError(t, err)
	assert.Equal(t, []uint32{101, 2054, 2003, 1037, 3231, 102}, chatTokens)
	assert.Nil(t, features)

	compTokens, offsets, err := r.Render(context.Background(), fwkrequest.PayloadMap{
		"prompt": "hello world",
	})
	require.NoError(t, err)
	assert.Equal(t, [][]uint32{{101, 2054, 2003, 1037, 3231, 102}}, compTokens)
	assert.Nil(t, offsets)
}

// Render responses decode as json.Unmarshal decodes them, including after a pooled buffer
// held a longer response.
func TestVLLMHTTPRenderer_RenderChatResponseBodies(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
	}{
		{"compact", `{"request_id":"a","token_ids":[1,2,3],"model":"m"}`},
		{"spaced", `{"token_ids": [4, 5, 6]}`},
		{"empty_ids", `{"token_ids":[]}`},
		{"null_ids", `{"token_ids":null}`},
		{"missing_ids", `{"model":"m"}`},
		{"key_inside_string", `{"request_id":"\"token_ids\":[1,2,3,4,5]","token_ids":[7]}`},
		{"features", `{"token_ids":[9,9],"features":{"mm_hashes":{"image":["h"]},"mm_placeholders":{"image":[{"offset":0,"length":2}]}}}`},
		{"long", string(renderResponseBody(4096))},
		{"short_after_long", "{\"token_ids\":[8]}\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var want struct {
				TokenIDs []uint32          `json:"token_ids"`
				Features *renderMMFeatures `json:"features"`
			}
			require.NoError(t, json.Unmarshal([]byte(tc.body), &want))
			renderer := &vllmHTTPRenderer{
				endpointPicker: fixedEndpointPicker(defaultHTTPRenderURL),
				client: &http.Client{Transport: roundTripperFunc(func(*http.Request) (*http.Response, error) {
					return &http.Response{StatusCode: http.StatusOK, ContentLength: int64(len(tc.body)), Body: io.NopCloser(strings.NewReader(tc.body))}, nil
				})},
			}
			ids, features, err := renderer.RenderChat(t.Context(), fwkrequest.RawPayload(`{"messages":[]}`))
			require.NoError(t, err)
			assert.Equal(t, want.TokenIDs, ids)
			assert.Equal(t, toKVCacheMM(want.Features), features)
		})
	}
}

// renderResponseBody builds a vLLM render response for a prompt of n tokens,
// with token IDs spread over a 150K vocabulary.
func renderResponseBody(n int) []byte {
	var b strings.Builder
	b.WriteString(`{"request_id":"chatcmpl-benchmark","token_ids":[`)
	for i := range n {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.Itoa(i * 7919 % 150000))
	}
	b.WriteString(`],"features":null,"sampling_params":{"n":1,"temperature":1.0,"max_tokens":1,"detokenize":true},"model":"benchmark","stream":false,"cache_salt":null}`)
	return []byte(b.String())
}

func BenchmarkVLLMHTTPRendererResponseDecode(b *testing.B) {
	for _, tokens := range []int{8 << 10, 32 << 10, 128 << 10, 500_000} {
		b.Run(fmt.Sprintf("tokens_%d", tokens), func(b *testing.B) {
			body := renderResponseBody(tokens)
			renderer := &vllmHTTPRenderer{
				endpointPicker: fixedEndpointPicker(defaultHTTPRenderURL),
				client: &http.Client{Transport: roundTripperFunc(func(*http.Request) (*http.Response, error) {
					return &http.Response{StatusCode: http.StatusOK, ContentLength: int64(len(body)), Body: io.NopCloser(bytes.NewReader(body))}, nil
				})},
			}
			payload := fwkrequest.RawPayload(`{"model":"benchmark","messages":[{"role":"user","content":"hi"}]}`)
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			for b.Loop() {
				ids, _, err := renderer.RenderChat(context.Background(), payload)
				if err != nil || len(ids) != tokens {
					b.Fatalf("render: %d tokens, %v", len(ids), err)
				}
			}
		})
	}
}

// keepAliveClosingServer answers the first render request on each connection
// and keeps the connection open. It reads a second request on that connection
// and closes it without answering, as a server does when its keep-alive
// timeout fires while the client reuses the connection.
func keepAliveClosingServer(t *testing.T) (url string, conns *atomic.Int32) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	conns = &atomic.Int32{}
	var wg sync.WaitGroup
	var mu sync.Mutex
	var open []net.Conn
	t.Cleanup(func() {
		_ = ln.Close()
		mu.Lock()
		for _, c := range open {
			_ = c.Close()
		}
		mu.Unlock()
		wg.Wait()
	})
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			conns.Add(1)
			mu.Lock()
			open = append(open, conn)
			mu.Unlock()
			wg.Add(1)
			go func() {
				defer wg.Done()
				defer conn.Close()
				reader := bufio.NewReader(conn)
				for i := 0; ; i++ {
					req, err := http.ReadRequest(reader)
					if err != nil {
						return
					}
					_, _ = io.Copy(io.Discard, req.Body)
					if i > 0 {
						return
					}
					body := `[{"token_ids":[1,2,3]}]`
					_, _ = fmt.Fprintf(conn, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", len(body), body)
				}
			}()
		}
	}()
	return "http://" + ln.Addr().String(), conns
}

func TestVLLMHTTPRenderer_ResendsWhenServerClosesReusedConnection(t *testing.T) {
	url, conns := keepAliveClosingServer(t)
	r, err := newVLLMHTTPRenderer(&vllmConfig{URL: url})
	require.NoError(t, err)

	for i := range 2 {
		allTokenIDs, _, err := r.Render(context.Background(), fwkrequest.PayloadMap{"prompt": "hello"})
		require.NoError(t, err, "request %d", i+1)
		assert.Equal(t, [][]uint32{{1, 2, 3}}, allTokenIDs)
	}
	assert.Equal(t, int32(2), conns.Load(), "the second request is resent on a new connection")
}

func TestNewRenderTransport_IdleTimeoutBelowVLLMKeepAlive(t *testing.T) {
	transport, err := newRenderTransport(&vllmConfig{})
	require.NoError(t, err)
	assert.Positive(t, transport.IdleConnTimeout)
	assert.Less(t, transport.IdleConnTimeout, 5*time.Second)
}

func TestVLLMHTTPRendererRejectsRedirect(t *testing.T) {
	target := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("unexpected request to redirect target")
	}))
	defer target.Close()
	source := httptest.NewServer(http.RedirectHandler(target.URL, http.StatusTemporaryRedirect))
	defer source.Close()

	renderer := newHTTPRenderer(t, source)
	_, _, err := renderer.RenderChat(t.Context(), fwkrequest.RawPayload(`{"model":"m","messages":[]}`))
	var statusErr *renderStatusError
	require.ErrorAs(t, err, &statusErr)
	require.Equal(t, http.StatusTemporaryRedirect, statusErr.StatusCode)

	probe := httptest.NewServer(http.RedirectHandler(target.URL, http.StatusFound))
	defer probe.Close()
	_, err = readModelLimit(t.Context(), renderer.client, probe.URL, "m")
	require.ErrorContains(t, err, "HTTP 302")
}
