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

package proxy

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/codes"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func TestConcurrentPDStreamingPrefillFailureBeforeResponseCommit(t *testing.T) {
	for _, connector := range []string{constants.KVConnectorSGLang, constants.KVConnectorMooncake} {
		t.Run(connector, func(t *testing.T) {
			decodeHeadersSent := make(chan struct{})
			prefill := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				select {
				case <-decodeHeadersSent:
				case <-r.Context().Done():
					return
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusServiceUnavailable)
				_, _ = w.Write([]byte(`{"object":"error","message":"prefill overloaded","code":503}`))
			}))
			defer prefill.Close()

			decode := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Content-Type", "text/event-stream")
				w.WriteHeader(http.StatusOK)
				w.(http.Flusher).Flush()
				close(decodeHeadersSent)
				<-r.Context().Done()
			}))
			defer decode.Close()

			prefillURL, err := url.Parse(prefill.URL)
			require.NoError(t, err)
			decodeURL, err := url.Parse(decode.URL)
			require.NoError(t, err)

			s := NewProxy(Config{Port: "0", DecoderURL: decodeURL})
			s.logger = log.Log
			s.decoderProxy = s.createDecoderProxyHandler(decodeURL, false)
			sidecar := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				s.runConcurrentPD(w, withContextLogger(s, r), body, body, prefillURL.Host, connector, true, nil, nil, pdResponsePassthrough)
			}))
			defer sidecar.Close()

			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			req, err := http.NewRequestWithContext(ctx, http.MethodPost,
				sidecar.URL+reqcommon.PathChatCompletions,
				strings.NewReader(`{"model":"m","messages":[],"stream":true}`))
			require.NoError(t, err)
			resp, err := sidecar.Client().Do(req)
			require.NoError(t, err)
			defer resp.Body.Close()
			got, readErr := io.ReadAll(resp.Body)
			require.NoError(t, readErr)
			require.Equal(t, http.StatusServiceUnavailable, resp.StatusCode)
			require.Contains(t, string(got), "prefill overloaded")
		})
	}
}

func TestConcurrentPDStreamingBufferedDecodeWriteFailure(t *testing.T) {
	const prefillHost = "prefill:8000"
	spans := recordSpans(t)
	before := snapshotStageMetrics(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	ctx, summary := withRequestSummary(ctx)
	decodeBuffered := make(chan struct{})

	s := NewProxy(Config{Port: "0", DecoderURL: &url.URL{Host: "decode:8000"}})
	s.logger = log.Log
	s.prefillerProxies.Add(prefillHost, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-decodeBuffered:
			w.WriteHeader(http.StatusOK)
		case <-r.Context().Done():
		}
	}))
	s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, err := io.WriteString(w, "data: first token\n\n")
		close(decodeBuffered)
		require.NoError(t, err)
	})

	req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil).WithContext(ctx)
	body := []byte(`{"model":"m","stream":true}`)
	s.runConcurrentPD(errWriter{}, req, body, body, prefillHost, constants.KVConnectorSGLang, true, nil, nil, pdResponsePassthrough)

	require.Equal(t, routing.StageDecode, summary.failedStageMarker())
	require.Equal(t, stageMetrics{prefillCount: 1, decodeCount: 1, decodeErrors: 1}, snapshotStageMetrics(t).delta(before))
	decodeSpan := newSpanTree(t, spans.Ended()).span(t, "decode")
	require.Equal(t, codes.Error, decodeSpan.Status().Code)
}

func TestConcurrentPDStreamingOutcomes(t *testing.T) {
	oldGrace := concurrentPrefillGrace
	concurrentPrefillGrace = 25 * time.Millisecond
	t.Cleanup(func() { concurrentPrefillGrace = oldGrace })

	const (
		prefillHost = "prefill:8000"
		token       = "data: first token\n\n"
	)

	for _, tc := range []struct {
		name     string
		status   int
		stage    string
		contains string
	}{
		{"prefill succeeds", http.StatusOK, routing.StageNonePrefilled, token},
		{"decode fails immediately", http.StatusBadGateway, "", "decode failed"},
		{"prefill times out", http.StatusGatewayTimeout, routing.StagePrefill, "before stream commit deadline"},
		{"prefill panics", http.StatusBadGateway, routing.StagePrefill, ""},
		{"prefill aborts", http.StatusBadGateway, routing.StagePrefill, ""},
		{"client disconnects", http.StatusOK, "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			ctx, summary := withRequestSummary(ctx)
			decodeStarted := make(chan struct{})
			prefillStarted := make(chan struct{})
			prefillExited := make(chan struct{})
			wait := func(ctx context.Context, ready <-chan struct{}) {
				select {
				case <-ready:
				case <-ctx.Done():
				}
			}

			s := NewProxy(Config{Port: "0", DecoderURL: &url.URL{Host: "decode:8000"}})
			s.logger = log.Log
			s.prefillerProxies.Add(prefillHost, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				close(prefillStarted)
				defer close(prefillExited)
				switch tc.name {
				case "prefill succeeds":
					wait(r.Context(), decodeStarted)
					w.WriteHeader(http.StatusOK)
				case "prefill panics":
					wait(r.Context(), decodeStarted)
					panic("prefill panic")
				case "prefill aborts":
					wait(r.Context(), decodeStarted)
					panic(http.ErrAbortHandler)
				default:
					<-r.Context().Done()
					// A late prefill response must not commit buffered SSE.
					w.WriteHeader(http.StatusOK)
				}
			}))
			s.decoderProxy = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				wait(r.Context(), prefillStarted)
				if tc.name == "decode fails immediately" {
					http.Error(w, "decode failed", http.StatusBadGateway)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, token)
				w.(http.Flusher).Flush()
				close(decodeStarted)
				switch tc.name {
				case "prefill panics", "prefill aborts":
					<-r.Context().Done()
					panic(http.ErrAbortHandler)
				case "client disconnects":
					cancel()
				}
			})

			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, reqcommon.PathChatCompletions, nil).WithContext(ctx)
			body := []byte(`{"model":"m","stream":true}`)
			s.runConcurrentPD(stampFailedStage(rec, summary), req, body, body,
				prefillHost, constants.KVConnectorSGLang, true, nil, nil, pdResponsePassthrough)
			select {
			case <-prefillExited:
			case <-time.After(time.Second):
				t.Fatal("prefill did not exit")
			}

			require.Equal(t, tc.status, rec.Code)
			if tc.stage != "" {
				require.Equal(t, tc.stage, rec.Header().Get(routing.FailedStageHeader))
			}
			if tc.contains != "" {
				require.Contains(t, rec.Body.String(), tc.contains)
			}
			if tc.status >= http.StatusBadRequest {
				require.NotContains(t, rec.Body.String(), token)
			}
			if tc.name == "prefill times out" {
				require.Contains(t, rec.Header().Get("Content-Type"), "application/json")
			}
			if tc.name == "client disconnects" {
				require.False(t, rec.Flushed)
				require.Empty(t, rec.Body.String())
				require.Empty(t, rec.Header().Get(routing.FailedStageHeader))
			}
		})
	}
}
