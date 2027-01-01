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

package steps

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/metrics/metricstest"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const (
	testChatCompletionsPath  = reqcommon.PathChatCompletions
	testModelName            = "test-model"
	testImageHash            = "hash-a"
	testImageJPEGContentType = "image/jpeg"
)

func TestConditionalDecodeStep_CacheHit(t *testing.T) {
	var receivedPath string
	var receivedBody map[string]any
	var receivedPreferHeader string
	var receivedPhaseHeader string

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		receivedPath = r.URL.Path
		receivedPreferHeader = r.Header.Get("Prefer")
		receivedPhaseHeader = r.Header.Get(reqcommon.EPPProfileHeaderKey)
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &receivedBody)

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{
				{"message": map[string]any{"role": "assistant", "content": "cached response"}},
			},
		})
	}))
	defer srv.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: srv.URL})
	step, err := NewConditionalDecodeStep(gwClient, nil)
	if err != nil {
		t.Fatal(err)
	}

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-1",
		OriginalPath:   testChatCompletionsPath,
		Body:           map[string]any{"model": testModelName, "stream": false, "messages": []any{}},
		TokenIDs:       []uint32{1, 2345, 6789},
		ResponseWriter: recorder,
	}

	err = step.Execute(context.Background(), reqCtx)
	if !errors.Is(err, pipeline.ErrPipelineDone) {
		t.Fatalf("expected ErrPipelineDone, got %v", err)
	}

	if receivedPath != testChatCompletionsPath {
		t.Fatalf("expected path %s, got %s", testChatCompletionsPath, receivedPath)
	}
	if receivedPhaseHeader != gateway.PhaseDecode {
		t.Fatalf("expected x-llm-d-epp-profile: %s, got %q", gateway.PhaseDecode, receivedPhaseHeader)
	}
	if receivedBody["model"] != testModelName {
		t.Fatalf("expected model %s in request body, got %v", testModelName, receivedBody["model"])
	}
	if receivedPreferHeader != "if-available" {
		t.Fatalf("expected Prefer: if-available header, got %q", receivedPreferHeader)
	}

	// Verify no tokens field (dead field, never consumed downstream)
	if _, ok := receivedBody["tokens"]; ok {
		t.Fatal("chat/completions conditional-decode request should not have a tokens field")
	}

	result := recorder.Result()
	if result.StatusCode != http.StatusOK {
		t.Fatalf("expected 200, got %d", result.StatusCode)
	}

	respBody, _ := io.ReadAll(result.Body)
	if !strings.Contains(string(respBody), "cached response") {
		t.Fatalf("expected 'cached response' in body, got: %s", string(respBody))
	}
}

// Generate forwards the body as-is because it already carries token_ids.
func TestConditionalDecodeStep_GenerateFormat_PassesBodyThrough(t *testing.T) {
	var receivedBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &receivedBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: srv.URL}), nil)
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-1",
		OriginalPath:   reqcommon.PathVLLMGenerate,
		Body:           map[string]any{"model": testModelName, "token_ids": []int{1, 2345}},
		TokenIDs:       []uint32{1, 2345},
		ResponseWriter: httptest.NewRecorder(),
	}

	err = step.Execute(context.Background(), reqCtx)
	if !errors.Is(err, pipeline.ErrPipelineDone) {
		t.Fatalf("expected ErrPipelineDone, got %v", err)
	}
	if _, ok := receivedBody["tokens"]; ok {
		t.Fatalf("expected no tokens field, got %v", receivedBody["tokens"])
	}
	if _, ok := receivedBody["prompt"]; ok {
		t.Fatalf("expected no prompt field, got %v", receivedBody["prompt"])
	}
	if tokenIDs, _ := receivedBody["token_ids"].([]any); len(tokenIDs) != 2 {
		t.Fatalf("expected client token_ids to pass through, got %v", receivedBody["token_ids"])
	}
}

// Responses, like chat completions, forwards the client's body as-is.
func TestConditionalDecodeStep_ResponsesFormat_PassesBodyThrough(t *testing.T) {
	var receivedBody map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != reqcommon.PathResponses {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &receivedBody)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"output": []map[string]any{}})
	}))
	defer srv.Close()

	step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: srv.URL}), nil)
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-responses",
		OriginalPath:   reqcommon.PathResponses,
		Body:           map[string]any{"model": testModelName, "input": "hello"},
		TokenIDs:       []uint32{1, 2345, 6789},
		ResponseWriter: httptest.NewRecorder(),
	}

	err = step.Execute(context.Background(), reqCtx)
	if !errors.Is(err, pipeline.ErrPipelineDone) {
		t.Fatalf("expected ErrPipelineDone, got %v", err)
	}
	if _, ok := receivedBody["tokens"]; ok {
		t.Fatalf("expected no tokens field, got %v", receivedBody["tokens"])
	}
	if receivedBody["input"] != "hello" {
		t.Fatalf("expected client input to pass through, got %v", receivedBody["input"])
	}
}

func TestConditionalDecodeStep_MessagesFormat_PassesBodyThrough(t *testing.T) {
	var receivedBody map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != reqcommon.PathMessages {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &receivedBody)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{"type": "message", "content": []map[string]any{}})
	}))
	defer srv.Close()

	step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: srv.URL}), nil)
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:    "req-messages",
		OriginalPath: reqcommon.PathMessages,
		Body: map[string]any{
			"model":      testModelName,
			"max_tokens": 10,
			"messages":   []any{map[string]any{"role": "user", "content": "hello"}},
		},
		TokenIDs:       []uint32{1, 2345, 6789},
		ResponseWriter: httptest.NewRecorder(),
	}

	err = step.Execute(context.Background(), reqCtx)
	if !errors.Is(err, pipeline.ErrPipelineDone) {
		t.Fatalf("expected ErrPipelineDone, got %v", err)
	}
	if _, ok := receivedBody["prompt"]; ok {
		t.Fatalf("expected no prompt field, got %v", receivedBody["prompt"])
	}
	if receivedBody["max_tokens"] != float64(10) {
		t.Fatalf("expected the client's Messages body to pass through, got %v", receivedBody)
	}
}

// Completions rewrites prompt to the rendered token IDs when render supplied
// them, mirroring decode's TestDecodeStep_CompletionsFormat_RewritesPromptAndTopLevelKV
// coverage for the analogous branch in conditional_decode.go's prepareBody.
func TestConditionalDecodeStep_CompletionsFormat_RewritesPrompt(t *testing.T) {
	var receivedBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(body, &receivedBody)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{}`))
	}))
	defer srv.Close()

	step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: srv.URL}), nil)
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-1",
		OriginalPath:   reqcommon.PathCompletions,
		Body:           map[string]any{"model": testModelName, "prompt": "Hello"},
		TokenIDs:       []uint32{1, 2345},
		ResponseWriter: httptest.NewRecorder(),
	}

	err = step.Execute(context.Background(), reqCtx)
	if !errors.Is(err, pipeline.ErrPipelineDone) {
		t.Fatalf("expected ErrPipelineDone, got %v", err)
	}
	if tokenIDs, _ := receivedBody["prompt"].([]any); len(tokenIDs) != 2 {
		t.Fatalf("expected prompt rewritten to rendered token_ids, got %v", receivedBody["prompt"])
	}
}

func TestConditionalDecodeStep_CompletionsPrompt_CacheHitWireJSON(t *testing.T) {
	for _, tc := range wireCompletionsPromptCases() {
		t.Run(tc.name, func(t *testing.T) {
			var receivedBody map[string]any
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, _ := io.ReadAll(r.Body)
				if err := json.Unmarshal(raw, &receivedBody); err != nil {
					t.Errorf("unmarshal request body: %v", err)
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{}`))
			}))
			defer srv.Close()

			step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: srv.URL}), nil)
			require.NoError(t, err)

			body := map[string]any{"model": testModelName, reqcommon.FieldPrompt: tc.prompt}
			maps.Copy(body, tc.extra)
			reqCtx := &pipeline.RequestContext{
				RequestID:      "req-compl-hit",
				OriginalPath:   reqcommon.PathCompletions,
				Body:           body,
				TokenIDs:       tc.tokens,
				ResponseWriter: httptest.NewRecorder(),
			}

			err = step.Execute(t.Context(), reqCtx)
			require.ErrorIs(t, err, pipeline.ErrPipelineDone)
			require.Equal(t, tc.prompt, reqCtx.Body[reqcommon.FieldPrompt], "conditional-decode must not mutate reqCtx.Body")
			if tc.wantForward {
				want := make([]any, len(tc.tokens))
				for i, tok := range tc.tokens {
					want[i] = float64(tok)
				}
				require.Equal(t, want, receivedBody[reqcommon.FieldPrompt])
				return
			}
			require.Equal(t, tc.prompt, receivedBody[reqcommon.FieldPrompt])
		})
	}
}

func TestConditionalDecodeStep_CompletionsPrompt_CacheMissPreservesPrompt(t *testing.T) {
	var receivedBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, &receivedBody); err != nil {
			t.Errorf("unmarshal request body: %v", err)
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer srv.Close()

	step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: srv.URL}), nil)
	require.NoError(t, err)

	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-compl-miss",
		OriginalPath:   reqcommon.PathCompletions,
		Body:           map[string]any{"model": testModelName, reqcommon.FieldPrompt: "Hello", reqcommon.FieldEcho: true},
		TokenIDs:       []uint32{1, 2345},
		ResponseWriter: httptest.NewRecorder(),
	}

	require.NoError(t, step.Execute(t.Context(), reqCtx))
	require.Equal(t, "Hello", reqCtx.Body[reqcommon.FieldPrompt], "conditional-decode must not mutate reqCtx.Body")
	require.Equal(t, "Hello", receivedBody[reqcommon.FieldPrompt])
}

func TestConditionalDecodeStep_CompletionsPrompt_MalformedRawFieldPreservesPrompt(t *testing.T) {
	for _, tc := range completionsPromptCases() {
		if !tc.invalidWireJSON {
			continue
		}
		t.Run(tc.name, func(t *testing.T) {
			step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: "http://unused"}), nil)
			require.NoError(t, err)

			body := map[string]any{"model": testModelName, reqcommon.FieldPrompt: tc.prompt}
			maps.Copy(body, tc.extra)
			reqCtx := &pipeline.RequestContext{
				OriginalPath: reqcommon.PathCompletions,
				Body:         body,
				TokenIDs:     tc.tokens,
			}

			prepared, err := step.(*ConditionalDecodeStep).prepareBody(reqCtx)
			require.NoError(t, err)
			require.Equal(t, tc.prompt, prepared[reqcommon.FieldPrompt])
			require.Equal(t, tc.prompt, reqCtx.Body[reqcommon.FieldPrompt])
		})
	}
}

// TestConditionalDecodeStep_UnreachableFormat_ReturnsError verifies that a
// request path for a format prepareBody's switch does not handle explicitly
// (APITypeSGLangGenerate) fails through its default case, reporting an error
// instead of forwarding an unprepared body.
func TestConditionalDecodeStep_UnreachableFormat_ReturnsError(t *testing.T) {
	step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{}), nil)
	if err != nil {
		t.Fatal(err)
	}

	reqCtx := &pipeline.RequestContext{
		OriginalPath: reqcommon.PathSGLangGenerate,
		Body:         map[string]any{"model": testModelName},
	}
	if _, err := step.(*ConditionalDecodeStep).prepareBody(reqCtx); err == nil {
		t.Fatal("expected an error for an unreachable request format")
	}
}

// With forward_prompt_token_ids set, chat-shaped probes carry the rendered IDs
// in kv_transfer_params.prompt_token_ids; multimodal, unrendered and
// non-chat requests, and probes with the parameter unset, carry none.
func TestConditionalDecodeStep_PromptTokenIDsInKVParams(t *testing.T) {
	for _, tc := range promptTokenIDsCases() {
		t.Run(tc.name, func(t *testing.T) {
			step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: "http://unused"}), tc.params)
			require.NoError(t, err)
			reqCtx := &pipeline.RequestContext{
				OriginalPath:      tc.path,
				TokenIDs:          tc.tokens,
				MultimodalEntries: tc.entries,
				Body:              map[string]any{"model": testModelName},
			}
			maps.Copy(reqCtx.Body, tc.extra)
			body, err := step.(*ConditionalDecodeStep).prepareBody(reqCtx)
			require.NoError(t, err)
			kvParams, _ := body[reqcommon.FieldKVTransferParams].(map[string]any)
			got, ok := kvParams[reqcommon.FieldPromptTokenIDs]
			require.Equal(t, tc.want, ok, "prompt_token_ids present (body %v)", body)
			if tc.want {
				require.Equal(t, tc.tokens, got)
			}
			_, onClientBody := reqCtx.Body[reqcommon.FieldKVTransferParams]
			require.False(t, onClientBody, "prepareBody must not write to reqCtx.Body")
		})
	}
}

func TestConditionalDecodeStep_ForwardPromptTokenIDs_RejectsNonBool(t *testing.T) {
	_, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: "http://unused"}), map[string]any{ParamForwardPromptTokenIDs: "yes"})
	require.Error(t, err)
}

func TestConditionalDecodeStep_CacheHit_Streaming(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(200)
		flusher := w.(http.Flusher)

		events := []string{
			`data: {"choices":[{"delta":{"content":"Hello"}}]}`,
			`data: {"choices":[{"delta":{"content":" world"}}]}`,
			`data: [DONE]`,
		}
		for _, event := range events {
			fmt.Fprintf(w, "%s\n\n", event)
			flusher.Flush()
		}
	}))
	defer srv.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: srv.URL})
	step, _ := NewConditionalDecodeStep(gwClient, nil)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-1",
		OriginalPath:   testChatCompletionsPath,
		Body:           map[string]any{"model": "test", "stream": true},
		ResponseWriter: recorder,
	}

	err := step.Execute(context.Background(), reqCtx)
	if !errors.Is(err, pipeline.ErrPipelineDone) {
		t.Fatalf("expected ErrPipelineDone, got %v", err)
	}

	result := recorder.Result()
	if result.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("expected text/event-stream, got %s", result.Header.Get("Content-Type"))
	}

	respBody, _ := io.ReadAll(result.Body)
	body := string(respBody)
	if !strings.Contains(body, `"content":"Hello"`) {
		t.Fatalf("expected Hello event, got: %s", body)
	}
	if !strings.Contains(body, "[DONE]") {
		t.Fatalf("expected [DONE] event, got: %s", body)
	}
}

// forEachMissStatus runs test once for each status the step handles as a cache
// miss.
func forEachMissStatus(t *testing.T, test func(t *testing.T, status int)) {
	t.Helper()
	for _, status := range []int{http.StatusNoContent, http.StatusPreconditionFailed} {
		t.Run(strconv.Itoa(status), func(t *testing.T) { test(t, status) })
	}
}

// A miss continues the pipeline, writes nothing and counts as deferred. The
// gate answers 204; 412 is the answer of an EPP without a gate plugin, which
// the step logs as a warning.
func TestConditionalDecodeStep_CacheMiss(t *testing.T) {
	for _, tc := range []struct {
		name        string
		status      int
		body        string
		wantWarning bool
	}{
		{name: "204 from the gate", status: http.StatusNoContent},
		{name: "412 with a body", status: http.StatusPreconditionFailed, body: "no cache available", wantWarning: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(tc.status)
				if tc.body != "" {
					_, _ = w.Write([]byte(tc.body))
				}
			}))
			defer srv.Close()

			reg := metricstest.NewRegistry(t, coordmetrics.Register, coordmetrics.Reset)

			gwClient := gateway.New(config.GatewayConfig{Address: srv.URL})
			step, _ := NewConditionalDecodeStep(gwClient, nil)

			recorder := httptest.NewRecorder()
			reqCtx := &pipeline.RequestContext{
				RequestID:      "req-1",
				OriginalPath:   testChatCompletionsPath,
				Body:           map[string]any{"model": "test"},
				ResponseWriter: recorder,
			}

			capture, records := captureLogger(logutil.DEFAULT)

			err := step.Execute(log.IntoContext(context.Background(), capture), reqCtx)
			if err != nil {
				t.Fatalf("expected nil error on cache miss, got %v", err)
			}

			result := recorder.Result()
			if result.StatusCode != http.StatusOK {
				t.Fatalf("expected recorder default 200 (nothing written), got %d", result.StatusCode)
			}
			respBody, _ := io.ReadAll(result.Body)
			if len(respBody) != 0 {
				t.Fatalf("expected empty response body on cache miss, got: %s", string(respBody))
			}
			wantWarnings := 0
			if tc.wantWarning {
				wantWarnings = 1
			}
			require.Equal(t, 1, countRecords(records(), "cache miss", fmt.Sprintf(`"status"=%d`, tc.status)),
				"one log line for a miss, with the status as a field: %v", records())
			require.Equal(t, wantWarnings, countRecords(records(), "cache miss", "warning: "), "log lines: %v", records())
			require.InDelta(t, 1.0, probeCount(t, reg, coordmetrics.ProbeResultDeferred), 1e-9)
			for _, other := range []string{coordmetrics.ProbeResultServed, coordmetrics.ProbeResultError} {
				require.InDelta(t, 0.0, probeCount(t, reg, other), 1e-9, "a miss must not count as %q", other)
			}
		})
	}
}

// The revision on a deferred probe pins the parallel encode requests, so they
// need no coordination of their own.
func TestConditionalDecodeStep_CacheMissPinsParallelEncodeRevision(t *testing.T) {
	forEachMissStatus(t, func(t *testing.T, status int) {
		var mu sync.Mutex
		var revisions []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get(routing.PreferHeader) != "" {
				w.Header().Set(reqcommon.DisaggregatedRevisionHeaderKey, "revision-a")
				w.WriteHeader(status)
				return
			}
			mu.Lock()
			revisions = append(revisions, r.Header.Get(reqcommon.DisaggregatedRevisionHeaderKey))
			mu.Unlock()
			_ = json.NewEncoder(w).Encode(map[string]any{"ec_transfer_params": map[string]any{}})
		}))
		defer srv.Close()

		client := gateway.New(config.GatewayConfig{Address: srv.URL})
		probe, err := NewConditionalDecodeStep(client, nil)
		require.NoError(t, err)
		encode, err := NewEncodeStep(client, map[string]any{config.ParamWorkerFormat: config.WorkerFormatTokens})
		require.NoError(t, err)
		p, err := pipeline.NewWithForwardResponseHeaders([]pipeline.Step{probe, encode},
			[]string{reqcommon.DisaggregatedRevisionHeaderKey})
		require.NoError(t, err)

		require.NoError(t, p.Execute(t.Context(), &pipeline.RequestContext{
			OriginalPath:   reqcommon.PathChatCompletions,
			Body:           map[string]any{"model": testModelName},
			Model:          testModelName,
			TokenIDs:       []uint32{1, 32000, 32000},
			ResponseWriter: httptest.NewRecorder(),
			MultimodalEntries: []pipeline.MultimodalEntry{
				{Modality: reqcommon.ModalityImage, Hash: "h1", KwargsData: "dDE=", Placeholder: pipeline.PlaceholderRange{Offset: 1, Length: 1}},
				{Modality: reqcommon.ModalityImage, Hash: "h2", KwargsData: "dDI=", Placeholder: pipeline.PlaceholderRange{Offset: 2, Length: 1}},
			},
		}))
		require.Equal(t, []string{"revision-a", "revision-a"}, revisions)
	})
}

func TestConditionalDecodeStep_ServerError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte("internal error"))
	}))
	defer srv.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()

	gwClient := gateway.New(config.GatewayConfig{Address: srv.URL})
	step, _ := NewConditionalDecodeStep(gwClient, nil)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-1",
		OriginalPath:   testChatCompletionsPath,
		Body:           map[string]any{"model": "test"},
		ResponseWriter: recorder,
	}

	err := step.Execute(context.Background(), reqCtx)
	var streamed *pipeline.UpstreamStreamedError
	if !errors.As(err, &streamed) {
		t.Fatalf("expected *pipeline.UpstreamStreamedError, got %T (%v)", err, err)
	}
	if streamed.StatusCode != http.StatusInternalServerError {
		t.Fatalf("expected StatusCode=500 on the streamed error, got %d", streamed.StatusCode)
	}

	result := recorder.Result()
	if result.StatusCode != http.StatusInternalServerError {
		t.Fatalf("expected 500 forwarded, got %d", result.StatusCode)
	}

	respBody, _ := io.ReadAll(result.Body)
	if !strings.Contains(string(respBody), "internal error") {
		t.Fatalf("expected error body forwarded, got: %s", string(respBody))
	}

	// A 5xx worker response must attribute to error, not served: the response
	// was forwarded, but the outcome is not a hit.
	require.InDelta(t, 1.0,
		probeCount(t, reg, coordmetrics.ProbeResultError), 1e-9,
		"probe counter must record the 5xx under result=error",
	)
	require.InDelta(t, 0.0,
		probeCount(t, reg, coordmetrics.ProbeResultServed), 1e-9,
		"served label must not be incremented for a 5xx worker response",
	)
}

// An empty 5xx from the gateway is answered 502 with the request id and is
// recorded as a worker error, not a transport error.
func TestConditionalDecodeStep_EmptyServerError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()

	step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: srv.URL}), nil)
	require.NoError(t, err)
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-1",
		OriginalPath:   testChatCompletionsPath,
		Body:           map[string]any{"model": "test"},
		ResponseWriter: recorder,
	}

	err = step.Execute(t.Context(), reqCtx)
	var streamed *pipeline.UpstreamStreamedError
	require.ErrorAs(t, err, &streamed)
	require.Equal(t, http.StatusInternalServerError, streamed.StatusCode)
	require.Equal(t, http.StatusBadGateway, recorder.Code)
	require.JSONEq(t, `{"error":{"message":"internal error (request_id: req-1)","type":"server_error","code":502}}`, recorder.Body.String())
	require.InDelta(t, 1.0, probeCount(t, reg, coordmetrics.ProbeResultError), 1e-9)
	require.InDelta(t, 0.0, probeCount(t, reg, coordmetrics.ProbeResultTransportError), 1e-9)
}

// A 5xx whose body read fails is counted once, as the worker error the probe
// hook recorded when the status arrived.
func TestConditionalDecodeStep_ServerErrorBodyReadFailureCountsOnce(t *testing.T) {
	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()

	// The reply declares a body and the connection closes before any of it.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		conn, _, err := w.(http.Hijacker).Hijack()
		if err != nil {
			return
		}
		_, _ = conn.Write([]byte("HTTP/1.1 500 Internal Server Error\r\nContent-Length: 10\r\n\r\n"))
		_ = conn.Close()
	}))
	defer srv.Close()

	step, err := NewConditionalDecodeStep(gateway.New(config.GatewayConfig{Address: srv.URL}), nil)
	require.NoError(t, err)
	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-1",
		OriginalPath:   testChatCompletionsPath,
		Body:           map[string]any{"model": "test"},
		ResponseWriter: recorder,
	}

	err = step.Execute(t.Context(), reqCtx)
	var streamed *pipeline.UpstreamStreamedError
	require.ErrorAs(t, err, &streamed)
	require.Equal(t, http.StatusBadGateway, recorder.Code)
	require.InDelta(t, 1.0, probeCount(t, reg, coordmetrics.ProbeResultError), 1e-9)
	require.InDelta(t, 0.0, probeCount(t, reg, coordmetrics.ProbeResultTransportError), 1e-9)
}

// TestConditionalDecodeStep_TransportError checks that a round-trip failure
// (no response received) lands on the probe counter under
// result="transport_error" and not under any of the response-based buckets.
// The upstream gateway URL points at a listener that was closed before the
// step runs, so the round trip fails at TCP connect and never reaches
// ModifyResponse.
func TestConditionalDecodeStep_TransportError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	srvURL := srv.URL
	srv.Close()

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()

	gwClient := gateway.New(config.GatewayConfig{Address: srvURL})
	step, err := NewConditionalDecodeStep(gwClient, nil)
	require.NoError(t, err)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-1",
		OriginalPath:   testChatCompletionsPath,
		Body:           map[string]any{"model": testModelName},
		ResponseWriter: recorder,
	}

	err = step.Execute(context.Background(), reqCtx)
	var streamed *pipeline.UpstreamStreamedError
	if !errors.As(err, &streamed) {
		t.Fatalf("expected *pipeline.UpstreamStreamedError, got %T (%v)", err, err)
	}
	if streamed.Cause == nil {
		t.Fatalf("expected Cause set on the streamed error, got nil")
	}
	if got := recorder.Result().StatusCode; got != http.StatusBadGateway {
		t.Fatalf("expected 502 forwarded, got %d", got)
	}

	require.InDelta(t, 1.0,
		probeCount(t, reg, coordmetrics.ProbeResultTransportError), 1e-9,
		"transport_error must count round-trip failures",
	)
	for _, other := range []string{
		coordmetrics.ProbeResultServed,
		coordmetrics.ProbeResultDeferred,
		coordmetrics.ProbeResultError,
	} {
		require.InDelta(t, 0.0,
			probeCount(t, reg, other), 1e-9,
			"response-based bucket %q must not increment on transport failure", other,
		)
	}
}

// The client leaves while the worker is silent: the context error, not
// ErrPipelineDone, and no probe result.
func TestConditionalDecodeStep_ClientCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	// The worker never answers; release lets srv.Close finish.
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		cancel()
		<-release
	}))
	defer srv.Close()
	defer close(release)

	reg := prometheus.NewRegistry()
	require.NoError(t, coordmetrics.Register(reg))
	coordmetrics.Reset()

	gwClient := gateway.New(config.GatewayConfig{Address: srv.URL})
	step, err := NewConditionalDecodeStep(gwClient, nil)
	require.NoError(t, err)

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-1",
		OriginalPath:   testChatCompletionsPath,
		Body:           map[string]any{"model": testModelName},
		ResponseWriter: recorder,
	}

	err = step.Execute(ctx, reqCtx)
	require.ErrorIs(t, err, context.Canceled, "a cancelled probe must not read as a cache hit")
	for _, result := range []string{
		coordmetrics.ProbeResultServed,
		coordmetrics.ProbeResultDeferred,
		coordmetrics.ProbeResultError,
		coordmetrics.ProbeResultTransportError,
	} {
		require.InDelta(t, 0.0, probeCount(t, reg, result), 1e-9, "no probe result for %q on client cancel", result)
	}
}

// TestConditionalDecodeStep_NilClientTransport builds a step around a
// gateway.Client whose Transport() returns nil. gateway.NewWithTransport
// documents that as valid and leaves the default-transport fallback to
// http.Client; the timedRoundTripper wrapper must reproduce the same fallback
// so the step does not panic.
func TestConditionalDecodeStep_NilClientTransport(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"role": "assistant", "content": "ok"}}},
		})
	}))
	defer srv.Close()

	gwClient := gateway.NewWithTransport(nil, srv.URL)
	step, err := NewConditionalDecodeStep(gwClient, nil)
	if err != nil {
		t.Fatal(err)
	}

	recorder := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-1",
		OriginalPath:   testChatCompletionsPath,
		Body:           map[string]any{"model": testModelName},
		ResponseWriter: recorder,
	}

	if err := step.Execute(context.Background(), reqCtx); !errors.Is(err, pipeline.ErrPipelineDone) {
		t.Fatalf("expected ErrPipelineDone on cache hit, got %v", err)
	}
	if got := recorder.Result().StatusCode; got != http.StatusOK {
		t.Fatalf("expected 200, got %d", got)
	}
}

// probeCount reads conditional_decode_probes_total for the given result label.
// Absent series is 0.
func probeCount(t *testing.T, reg *prometheus.Registry, result string) float64 {
	t.Helper()
	mfs, err := reg.Gather()
	require.NoError(t, err)
	for _, mf := range mfs {
		if mf.GetName() != "llm_d_coordinator_conditional_decode_probes_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "result" && l.GetValue() == result {
					return m.GetCounter().GetValue()
				}
			}
		}
	}
	return 0
}
