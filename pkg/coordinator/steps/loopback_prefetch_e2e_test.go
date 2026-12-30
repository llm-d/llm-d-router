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

package steps_test

import (
	"context"
	"encoding/base64"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/server"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

// failStep is the callback pipeline. A request forwarded to the frontend must
// not reach it.
type failStep struct{ calls atomic.Int32 }

func (s *failStep) Name() string { return "decode" }

func (s *failStep) Execute(context.Context, *pipeline.RequestContext) error {
	s.calls.Add(1)
	return nil
}

func freeLoopbackAddr(t *testing.T) string {
	t.Helper()
	l, err := net.Listen("tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	addr := l.Addr().String()
	require.NoError(t, l.Close())
	return addr
}

// TestLoopbackMediaPrefetchEndToEnd runs a vLLM loopback coordinator on real
// listeners with server.loopback.forward_media: [image]. A client sends a
// chat request naming an external image URL. The fake frontend must receive a
// data URI only, and the URL must be fetched exactly once, by the coordinator.
func TestLoopbackMediaPrefetchEndToEnd(t *testing.T) {
	imageBytes := []byte("\x89PNG\r\n\x1a\nfake-png-payload")
	var imageHits atomic.Int32
	images := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		imageHits.Add(1)
		w.Header().Set("Content-Type", "image/png")
		_, _ = w.Write(imageBytes)
	}))
	t.Cleanup(images.Close)

	var (
		mu           sync.Mutex
		frontendBody []byte
	)
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		frontendBody = body
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"a cat"}}]}`))
	}))
	t.Cleanup(frontend.Close)

	pre, err := pipeline.Build(steps.ReplaceMediaURLsStepName, nil, map[string]any{
		"download_timeout": "5s",
		"allowed_domains":  []any{"127.0.0.1"},
	})
	require.NoError(t, err)
	steps.AllowLoopbackDownloads(pre)

	callback := &failStep{}
	// replace-media-urls sits in pipeline.steps; forward_media runs it before
	// the forward.
	p := pipeline.New([]pipeline.Step{pre, callback})
	cfg := config.ServerConfig{
		ListenAddr:  "127.0.0.1:0",
		MetricsPort: -1,
		ReadTimeout: 10 * time.Second,
		Loopback: config.FrontendLoopbackConfig{
			Engine:       config.LoopbackEngineVLLM,
			FrontendAddr: frontend.Listener.Addr().String(),
			CallbackAddr: freeLoopbackAddr(t),
			ForwardMedia: []string{string(reqcommon.ModalityImage)},
		},
	}
	srv, err := server.New(cfg, p, gateway.New(config.GatewayConfig{Address: "http://127.0.0.1:1"}),
		server.WithWorkerProtocol(config.WorkerProtocolGRPC))
	require.NoError(t, err)

	public, err := net.Listen("tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- srv.Serve(ctx, public) }()
	t.Cleanup(func() {
		cancel()
		shutdownCtx, stop := context.WithTimeout(context.Background(), 5*time.Second)
		defer stop()
		_ = srv.Shutdown(shutdownCtx)
		<-done
	})

	imageURL := images.URL + "/cat.png"
	body := `{"model":"m","messages":[{"role":"user","content":[` +
		`{"type":"text","text":"compare"},` +
		`{"type":"image_url","image_url":{"url":"` + imageURL + `"}}]}]}`
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://"+public.Addr().String()+reqcommon.PathChatCompletions, strings.NewReader(body))
	require.NoError(t, err)
	resp, err := http.DefaultClient.Do(req)
	require.NoError(t, err)
	respBody, _ := io.ReadAll(resp.Body)
	require.NoError(t, resp.Body.Close())
	require.Equal(t, http.StatusOK, resp.StatusCode, string(respBody))
	require.Contains(t, string(respBody), "a cat")

	mu.Lock()
	got := string(frontendBody)
	mu.Unlock()
	wantURI := "data:image/png;base64," + base64.StdEncoding.EncodeToString(imageBytes)
	require.Equal(t, 1, strings.Count(got, wantURI), "frontend body: %s", got)
	require.Contains(t, got, `"text":"compare"`)
	require.NotContains(t, got, images.URL, "frontend must not see the external URL")
	require.Equal(t, int32(1), imageHits.Load())
	require.Zero(t, callback.calls.Load())
}
