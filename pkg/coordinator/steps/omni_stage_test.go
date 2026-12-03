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
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// capturedRun records what the fake /v1/run server saw for one call.
type capturedRun struct {
	profile string
	body    runRequest
}

// newRunServer returns an httptest server that decodes each /v1/run call,
// records the profile header and body, and replies with respond(body).
func newRunServer(t *testing.T, mu *sync.Mutex, calls *[]capturedRun, respond func(runRequest) runResponse) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != omniRunPath {
			t.Errorf("unexpected path %q, want %q", r.URL.Path, omniRunPath)
			http.Error(w, "unexpected path", http.StatusNotFound)
			return
		}
		var req runRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode run request: %v", err)
			http.Error(w, "bad body", http.StatusBadRequest)
			return
		}
		mu.Lock()
		*calls = append(*calls, capturedRun{profile: r.Header.Get(reqcommon.EPPProfileHeaderKey), body: req})
		mu.Unlock()
		_ = json.NewEncoder(w).Encode(respond(req))
	}))
}

func intPtr(i int) *int       { return &i }
func strPtr(s string) *string { return &s }

// TestOmniStage_Chain runs three stages in sequence and asserts the handoff
// threads through, the per-stage profile header is set, stage 0 sends the body,
// and the terminal stage ends the pipeline and writes its output.
func TestOmniStage_Chain(t *testing.T) {
	var mu sync.Mutex
	var calls []capturedRun

	gwServer := newRunServer(t, &mu, &calls, func(req runRequest) runResponse {
		switch req.StageID {
		case 0:
			return runResponse{StageID: intPtr(1), StageInput: strPtr("handoff-0to1")}
		case 1:
			return runResponse{StageID: intPtr(2), StageInput: strPtr("handoff-1to2")}
		default:
			return runResponse{Output: strPtr("final-audio")}
		}
	})
	defer gwServer.Close()

	gwClient := gateway.New(config.GatewayConfig{Address: gwServer.URL})
	rec := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{
		RequestID:      "req-omni",
		OriginalPath:   reqcommon.PathChatCompletions,
		Body:           map[string]any{"model": "qwen3-omni", "messages": []any{}},
		ResponseWriter: rec,
	}

	stages := []struct {
		id      int
		profile string
	}{{0, "thinker"}, {1, "talker"}, {2, "code2wav"}}

	var lastErr error
	for _, st := range stages {
		step, err := NewOmniStageStep(gwClient, map[string]any{"stage_id": st.id, "profile": st.profile})
		if err != nil {
			t.Fatalf("NewOmniStageStep(%d): %v", st.id, err)
		}
		lastErr = step.Execute(context.Background(), reqCtx)
		if st.id < 2 && lastErr != nil {
			t.Fatalf("stage %d: unexpected error: %v", st.id, lastErr)
		}
	}

	// Terminal stage signals a successful early exit.
	if !errors.Is(lastErr, pipeline.ErrPipelineDone) {
		t.Fatalf("terminal stage error = %v, want ErrPipelineDone", lastErr)
	}

	// Profiles were set per stage, in order.
	wantProfiles := []string{"thinker", "talker", "code2wav"}
	if len(calls) != 3 {
		t.Fatalf("got %d calls, want 3", len(calls))
	}
	for i, want := range wantProfiles {
		if calls[i].profile != want {
			t.Errorf("call %d profile = %q, want %q", i, calls[i].profile, want)
		}
		if calls[i].body.StageID != i {
			t.Errorf("call %d stage_id = %d, want %d", i, calls[i].body.StageID, i)
		}
	}

	// Stage 0 sent the request body (an object); later stages sent the handoff.
	if _, ok := calls[0].body.StageInput.(map[string]any); !ok {
		t.Errorf("stage 0 stage_input = %T, want object (request body)", calls[0].body.StageInput)
	}
	if calls[1].body.StageInput != "handoff-0to1" {
		t.Errorf("stage 1 stage_input = %v, want handoff-0to1", calls[1].body.StageInput)
	}
	if calls[2].body.StageInput != "handoff-1to2" {
		t.Errorf("stage 2 stage_input = %v, want handoff-1to2", calls[2].body.StageInput)
	}

	// Terminal output reached the client.
	if got := rec.Body.String(); got != "final-audio" {
		t.Errorf("terminal body = %q, want %q", got, "final-audio")
	}
}

// TestOmniStage_TextOnlyTerminalAtStage0 covers a request whose only stage is
// stage 0 (for example a text-only reply): stage 0 returns an output and the
// pipeline ends immediately.
func TestOmniStage_TextOnlyTerminalAtStage0(t *testing.T) {
	var mu sync.Mutex
	var calls []capturedRun
	gwServer := newRunServer(t, &mu, &calls, func(runRequest) runResponse {
		return runResponse{Output: strPtr("text-answer")}
	})
	defer gwServer.Close()

	step, err := NewOmniStageStep(gateway.New(config.GatewayConfig{Address: gwServer.URL}),
		map[string]any{"stage_id": 0, "profile": "thinker"})
	if err != nil {
		t.Fatalf("NewOmniStageStep: %v", err)
	}
	rec := httptest.NewRecorder()
	reqCtx := &pipeline.RequestContext{RequestID: "req-text", Body: map[string]any{}, ResponseWriter: rec}

	if err := step.Execute(context.Background(), reqCtx); !errors.Is(err, pipeline.ErrPipelineDone) {
		t.Fatalf("Execute error = %v, want ErrPipelineDone", err)
	}
	if rec.Body.String() != "text-answer" {
		t.Errorf("body = %q, want text-answer", rec.Body.String())
	}
}

// TestOmniStage_UpstreamError maps a non-200 /v1/run to a pipeline.UpstreamError
// so the server classifies it like any other upstream failure.
func TestOmniStage_UpstreamError(t *testing.T) {
	gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer gwServer.Close()

	step, _ := NewOmniStageStep(gateway.New(config.GatewayConfig{Address: gwServer.URL}),
		map[string]any{"stage_id": 0, "profile": "thinker"})
	reqCtx := &pipeline.RequestContext{RequestID: "req-err", Body: map[string]any{}}

	err := step.Execute(context.Background(), reqCtx)
	var upErr *pipeline.UpstreamError
	if !errors.As(err, &upErr) {
		t.Fatalf("error = %v, want *pipeline.UpstreamError", err)
	}
	if upErr.StatusCode != http.StatusInternalServerError {
		t.Errorf("status = %d, want 500", upErr.StatusCode)
	}
}

// TestOmniStage_WrongNextStageID rejects a response whose next stage_id is not
// this stage + 1, so a wrongly routed pipeline fails loudly instead of silently
// sending a stage the wrong input.
func TestOmniStage_WrongNextStageID(t *testing.T) {
	var mu sync.Mutex
	var calls []capturedRun
	gwServer := newRunServer(t, &mu, &calls, func(runRequest) runResponse {
		return runResponse{StageID: intPtr(5), StageInput: strPtr("x")}
	})
	defer gwServer.Close()

	step, _ := NewOmniStageStep(gateway.New(config.GatewayConfig{Address: gwServer.URL}),
		map[string]any{"stage_id": 0, "profile": "thinker"})
	reqCtx := &pipeline.RequestContext{RequestID: "req-wrongstage", Body: map[string]any{}}

	if err := step.Execute(context.Background(), reqCtx); err == nil {
		t.Fatal("expected an error for a mismatched next stage_id, got nil")
	}
}

// TestOmniStage_MissingHandoff rejects a downstream stage with no upstream
// stage_input on the context (an earlier omni-stage step is missing).
func TestOmniStage_MissingHandoff(t *testing.T) {
	step, _ := NewOmniStageStep(gateway.New(config.GatewayConfig{Address: "http://unused"}),
		map[string]any{"stage_id": 1, "profile": "talker"})
	reqCtx := &pipeline.RequestContext{RequestID: "req-nohandoff", Body: map[string]any{}}

	if err := step.Execute(context.Background(), reqCtx); err == nil {
		t.Fatal("expected an error when stage 1 has no upstream stage_input, got nil")
	}
}

// TestNewOmniStageStep_Validation covers required-param validation.
func TestNewOmniStageStep_Validation(t *testing.T) {
	gw := gateway.New(config.GatewayConfig{Address: "http://unused"})
	cases := []struct {
		name   string
		params map[string]any
	}{
		{"missing stage_id", map[string]any{"profile": "thinker"}},
		{"missing profile", map[string]any{"stage_id": 0}},
		{"negative stage_id", map[string]any{"stage_id": -1, "profile": "thinker"}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if _, err := NewOmniStageStep(gw, c.params); err == nil {
				t.Fatalf("expected error for %s", c.name)
			}
		})
	}
	if _, err := NewOmniStageStep(nil, map[string]any{"stage_id": 0, "profile": "thinker"}); err == nil {
		t.Fatal("expected error for nil gateway client")
	}
}

// TestOmniStage_ThreadsHandoff asserts a non-terminal call stores the returned
// stage_input on the context for the next step and returns nil (continue).
func TestOmniStage_ThreadsHandoff(t *testing.T) {
	var mu sync.Mutex
	var calls []capturedRun
	gwServer := newRunServer(t, &mu, &calls, func(runRequest) runResponse {
		return runResponse{StageID: intPtr(1), StageInput: strPtr("handoff-token")}
	})
	defer gwServer.Close()

	step, _ := NewOmniStageStep(gateway.New(config.GatewayConfig{Address: gwServer.URL}),
		map[string]any{"stage_id": 0, "profile": "thinker"})
	reqCtx := &pipeline.RequestContext{RequestID: "req-thread", Body: map[string]any{}}

	if err := step.Execute(context.Background(), reqCtx); err != nil {
		t.Fatalf("Execute error = %v, want nil (continue)", err)
	}
	if reqCtx.OmniStageInput != "handoff-token" {
		t.Errorf("OmniStageInput = %q, want %q", reqCtx.OmniStageInput, "handoff-token")
	}
}

// TestOmniStage_MalformedResponse returns an error (not a panic) when /v1/run
// replies 200 with a body that is not valid JSON.
func TestOmniStage_MalformedResponse(t *testing.T) {
	gwServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("not json"))
	}))
	defer gwServer.Close()

	step, _ := NewOmniStageStep(gateway.New(config.GatewayConfig{Address: gwServer.URL}),
		map[string]any{"stage_id": 0, "profile": "thinker"})
	reqCtx := &pipeline.RequestContext{RequestID: "req-badjson", Body: map[string]any{}}

	if err := step.Execute(context.Background(), reqCtx); err == nil {
		t.Fatal("expected a decode error for a non-JSON response, got nil")
	}
}

// TestOmniStage_TerminalWithoutWriter treats a terminal stage reached with no
// ResponseWriter as a coordinator bug (error), not a silent success.
func TestOmniStage_TerminalWithoutWriter(t *testing.T) {
	var mu sync.Mutex
	var calls []capturedRun
	gwServer := newRunServer(t, &mu, &calls, func(runRequest) runResponse {
		return runResponse{Output: strPtr("final")}
	})
	defer gwServer.Close()

	step, _ := NewOmniStageStep(gateway.New(config.GatewayConfig{Address: gwServer.URL}),
		map[string]any{"stage_id": 0, "profile": "thinker"})
	reqCtx := &pipeline.RequestContext{RequestID: "req-nowriter", Body: map[string]any{}} // no ResponseWriter

	err := step.Execute(context.Background(), reqCtx)
	if err == nil || errors.Is(err, pipeline.ErrPipelineDone) {
		t.Fatalf("Execute error = %v, want a non-ErrPipelineDone error", err)
	}
}

// TestOmniStage_RegisteredInBuilder confirms the init() registration so the
// pipeline builder can construct the step by type name.
func TestOmniStage_RegisteredInBuilder(t *testing.T) {
	gw := gateway.New(config.GatewayConfig{Address: "http://unused"})
	step, err := pipeline.Build(OmniStageStepName, gw, map[string]any{"stage_id": 0, "profile": "thinker"})
	if err != nil {
		t.Fatalf("pipeline.Build(%q): %v", OmniStageStepName, err)
	}
	if step.Name() != OmniStageStepName {
		t.Errorf("Name() = %q, want %q", step.Name(), OmniStageStepName)
	}
}
