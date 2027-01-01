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

package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// pdCall is a prefill or decode call that a fake pod received.
type pdCall struct {
	phase     string
	requestID string
}

// startPDWorker starts a fake pod that serves prefill and decode, and passes
// the first call of the failing phase to fail.
func startPDWorker(t *testing.T, failing string, fail http.HandlerFunc) (string, <-chan pdCall) {
	t.Helper()
	calls := make(chan pdCall, 8)
	var failed atomic.Bool
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		var body struct {
			KVTransferParams map[string]any `json:"kv_transfer_params"`
		}
		assert.NoError(t, json.NewDecoder(r.Body).Decode(&body))
		phase, reply := "decode", `{"id":"cmpl-1","choices":[{"index":0,"text":"ok","finish_reason":"stop"}]}`
		if body.KVTransferParams[reqcommon.FieldDoRemoteDecode] == true {
			phase, reply = "prefill", `{"kv_transfer_params":{"remote_block_ids":[1],"remote_host":"192.0.2.1"}}`
		}
		calls <- pdCall{phase: phase, requestID: r.Header.Get(reqcommon.RequestIDHeaderKey)}
		if phase == failing && failed.CompareAndSwap(false, true) {
			fail(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, reply)
	}))
	t.Cleanup(worker.Close)
	return writeEndpoints(t, worker.Listener.Addr().String()), calls
}

// TestRunRouter_StepReruns runs prefill and decode over HTTP against a pod that
// fails one call before its response headers.
func TestRunRouter_StepReruns(t *testing.T) {
	// The pod closes the connection of the call, as a pod that restarts does.
	drop := func(w http.ResponseWriter, _ *http.Request) {
		conn, _, err := http.NewResponseController(w).Hijack()
		if assert.NoError(t, err) {
			_ = conn.Close()
		}
	}
	stall := func(_ http.ResponseWriter, r *http.Request) { <-r.Context().Done() }
	for _, tc := range []struct {
		name       string
		failing    string
		fail       http.HandlerFunc
		maxReruns  string
		timeout    string
		wantStatus int
		wantPhases []string
	}{
		{name: "prefill_dropped", failing: "prefill", fail: drop, maxReruns: "1", timeout: "60s", wantStatus: http.StatusOK, wantPhases: []string{"prefill", "prefill", "decode"}},
		{name: "decode_dropped", failing: "decode", fail: drop, maxReruns: "1", timeout: "60s", wantStatus: http.StatusOK, wantPhases: []string{"prefill", "decode", "prefill", "decode"}},
		{name: "reruns_disabled", failing: "decode", fail: drop, maxReruns: "0", timeout: "60s", wantStatus: http.StatusBadGateway, wantPhases: []string{"prefill", "decode"}},
		{name: "prefill_header_timeout", failing: "prefill", fail: stall, maxReruns: "1", timeout: "1s", wantStatus: http.StatusBadGateway, wantPhases: []string{"prefill"}},
		{name: "decode_header_timeout", failing: "decode", fail: stall, maxReruns: "1", timeout: "1s", wantStatus: http.StatusBadGateway, wantPhases: []string{"prefill", "decode"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			endpoints, calls := startPDWorker(t, tc.failing, tc.fail)
			cfg, err := loadConfig(writeConfig(t, `
server:
  secure_serving: false
  metrics_port: 0
  shutdown_timeout: 5s
backend:
  timeout: `+tc.timeout+`
pipeline:
  kv_connector: kv-nixl
  max_step_reruns: `+tc.maxReruns+`
  steps:
    - type: prefill
    - type: decode
epp:
  pool_name: pool
  allow_experimental_plugins: true
  config_text: |
`+indent(eppConfigText(endpoints))+"\n"))
			require.NoError(t, err)
			url, stop := startRouter(t, cfg)

			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url+"/v1/completions", strings.NewReader(`{"model":"m","prompt":"hi","max_tokens":1}`))
			require.NoError(t, err)
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set(reqcommon.RequestIDHeaderKey, "request-1")
			resp, err := noKeepAlive.Do(req)
			require.NoError(t, err)
			body, err := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			require.NoError(t, err)
			require.NoError(t, stop())

			assert.Equal(t, tc.wantStatus, resp.StatusCode, string(body))
			if tc.wantStatus == http.StatusOK {
				assert.Contains(t, string(body), `"text":"ok"`)
			}
			require.Len(t, calls, len(tc.wantPhases))
			for _, phase := range tc.wantPhases {
				assert.Equal(t, pdCall{phase: phase, requestID: "request-1"}, <-calls)
			}
		})
	}
}
