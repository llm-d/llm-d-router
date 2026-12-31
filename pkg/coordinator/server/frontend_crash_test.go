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
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

const frontendCrashChunk = "data: start\n\n"

func TestVLLMFrontendCrashCancelsWorkerStream(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	cancelled := make(chan string, 1)
	token := grpctest.Frame(t, &vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{Text: "a", NumTokens: 1}})
	worker := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
			grpctest.WriteFrames(t, w, grpctest.DefaultVLLMResponse())
			return
		}
		w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		_, _ = w.Write(token)
		holdWorkerStream(ctx, w, r, cancelled)
	}))

	crash := make(chan struct{})
	var callbackAddr string
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		conn, err := grpc.NewClient(callbackAddr, grpc.WithTransportCredentials(insecure.NewCredentials()))
		if err != nil {
			t.Errorf("dialing the callback listener: %v", err)
			return
		}
		defer conn.Close()
		stream, err := vllmpb.NewInferenceClient(conn).GenerateStream(ctx, &vllmpb.GenerateRequest{
			Model: "m", Prompt: &vllmpb.GenerateRequest_Text{Text: "hi"},
		})
		if err == nil {
			_, err = stream.Recv()
		}
		if err != nil {
			t.Errorf("generation callback: %v", err)
			return
		}
		streamUntilCrash(ctx, w, crash, func() { _ = conn.Close() })
	}))
	t.Cleanup(frontend.Close)

	srv := newFrontendCrashServer(t, config.LoopbackEngineVLLM, config.WorkerProtocolGRPC, kv.SharedStorage,
		frontend.Listener.Addr().String(), worker.URL)
	callbackAddr = grpctest.NewH2CServer(t, srv.callbackServer.Handler).Listener.Addr().String()

	requireFrontendCrashCleanup(ctx, t, srv, crash, cancelled, gateway.PhaseDecode)
}

func TestSGLangFrontendCrashCancelsWorkerStreams(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	cancelled := make(chan string, 2)
	const workerEvent = "data: {}\n\n"
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if r.Header.Get(reqcommon.EPPProfileHeaderKey) == gateway.PhasePrefill {
			w.Header().Set(routing.PrefillEndpointHeader, "192.0.2.1:30000")
		}
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.MediaTypeEventStream)
		_, _ = io.WriteString(w, workerEvent)
		holdWorkerStream(ctx, w, r, cancelled)
	}))
	t.Cleanup(worker.Close)

	crash := make(chan struct{})
	var callbackURL string
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		callbackCtx, dropCallback := context.WithCancel(ctx)
		defer dropCallback()
		req, err := http.NewRequestWithContext(callbackCtx, http.MethodPost, callbackURL+reqcommon.PathSGLangGenerate,
			strings.NewReader(`{"rid":"job-1","input_ids":[1,2],"stream":true}`))
		if err != nil {
			t.Errorf("building the generation callback: %v", err)
			return
		}
		req.Header.Set(reqcommon.RequestIDHeaderKey, r.Header.Get(reqcommon.RequestIDHeaderKey))
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Errorf("generation callback: %v", err)
			return
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Errorf("generation callback status = %d, want %d", resp.StatusCode, http.StatusOK)
			return
		}
		event := make([]byte, len(workerEvent))
		if _, err := io.ReadFull(resp.Body, event); err != nil || string(event) != workerEvent {
			t.Errorf("generation callback event = %q, error %v, want %q", event, err, workerEvent)
			return
		}
		streamUntilCrash(ctx, w, crash, dropCallback)
	}))
	t.Cleanup(frontend.Close)

	srv := newFrontendCrashServer(t, config.LoopbackEngineSGLang, config.WorkerProtocolHTTP, kv.SGLang,
		frontend.Listener.Addr().String(), worker.URL)
	callback := httptest.NewServer(srv.callbackServer.Handler)
	t.Cleanup(callback.Close)
	callbackURL = callback.URL

	requireFrontendCrashCleanup(ctx, t, srv, crash, cancelled, gateway.PhasePrefill, gateway.PhaseDecode)
}

func newFrontendCrashServer(t *testing.T, engine, workerProtocol, kvConnector, frontendAddr, workerURL string) *Server {
	t.Helper()
	cfg := &config.Config{
		Server: config.ServerConfig{Loopback: config.FrontendLoopbackConfig{
			Engine: engine, FrontendAddr: frontendAddr, CallbackAddr: "127.0.0.1:8081",
		}},
		Pipeline: config.PipelineConfig{
			WorkerProtocol: workerProtocol,
			KVConnector:    kvConnector,
			Steps:          []config.StepConfig{{Type: steps.PrefillStepName}, {Type: steps.DecodeStepName}},
		},
	}
	gw := gateway.New(config.GatewayConfig{Address: workerURL})
	p, err := builder.Build(cfg, gw)
	require.NoError(t, err)
	srv, err := New(cfg.Server, p, gw, WithWorkerProtocol(workerProtocol))
	require.NoError(t, err)
	return srv
}

func holdWorkerStream(ctx context.Context, w http.ResponseWriter, r *http.Request, cancelled chan<- string) {
	_ = http.NewResponseController(w).Flush()
	select {
	case <-r.Context().Done():
		cancelled <- r.Header.Get(reqcommon.EPPProfileHeaderKey)
	case <-ctx.Done():
	}
}

func streamUntilCrash(ctx context.Context, w http.ResponseWriter, crash <-chan struct{}, dropCallback func()) {
	w.Header().Set(reqcommon.HeaderContentType, reqcommon.MediaTypeEventStream)
	_, _ = io.WriteString(w, frontendCrashChunk)
	_ = http.NewResponseController(w).Flush()
	select {
	case <-crash:
	case <-ctx.Done():
	}
	dropCallback()
	panic(http.ErrAbortHandler)
}

func requireFrontendCrashCleanup(ctx context.Context, t *testing.T, srv *Server, crash chan<- struct{}, cancelled <-chan string, wantPhases ...string) {
	t.Helper()
	public := httptest.NewServer(srv.httpServer.Handler)
	t.Cleanup(public.Close)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, public.URL+reqcommon.PathChatCompletions,
		strings.NewReader(`{"model":"m","messages":[],"stream":true}`))
	require.NoError(t, err)
	resp, err := public.Client().Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)
	chunk := make([]byte, len(frontendCrashChunk))
	_, err = io.ReadFull(resp.Body, chunk)
	require.NoError(t, err)
	require.Equal(t, frontendCrashChunk, string(chunk))
	require.Empty(t, cancelled, "worker stream cancelled before the crash")

	close(crash)

	_, err = io.ReadAll(resp.Body)
	require.ErrorIs(t, err, io.ErrUnexpectedEOF)
	var phases []string
	for range wantPhases {
		select {
		case phase := <-cancelled:
			phases = append(phases, phase)
		case <-ctx.Done():
			t.Fatalf("cancelled worker streams = %v, want %v", phases, wantPhases)
		}
	}
	require.ElementsMatch(t, wantPhases, phases)
}
