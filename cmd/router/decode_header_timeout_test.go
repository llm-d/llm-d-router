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
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// healthFilter ejects a pod after one request that waited 1s without body bytes.
const healthFilter = `  - name: health
    type: endpoint-health-filter
    parameters:
      pollFailureThreshold: 0
      responseFailureThreshold: 0
      stallDuration: 1s
      stallMinRequests: 1
`

// TestRunRouter_DecodeHeaderTimeout runs streaming decodes against two pods, one
// of which accepts requests and never sends response headers. The first request
// it gets ends after decode_header_timeout, and endpoint-health-filter counts
// that wait and ejects the pod, so every later request is served.
func TestRunRouter_DecodeHeaderTimeout(t *testing.T) {
	var hungCalls atomic.Int32
	pod := func(serve http.HandlerFunc) string {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			// The engine also scrapes the pod's /metrics.
			if r.Method != http.MethodPost {
				http.NotFound(w, r)
				return
			}
			_, _ = io.Copy(io.Discard, r.Body)
			serve(w, r)
		}))
		t.Cleanup(srv.Close)
		host, port, err := net.SplitHostPort(srv.Listener.Addr().String())
		require.NoError(t, err)
		return fmt.Sprintf("    address: %q\n    port: %q\n", host, port)
	}
	hung := pod(func(_ http.ResponseWriter, r *http.Request) {
		hungCalls.Add(1)
		<-r.Context().Done()
	})
	healthy := pod(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"text\":\"ok\"}]}\n\ndata: [DONE]\n\n")
	})
	endpoints := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpoints, []byte("endpoints:\n  - name: hung\n"+hung+"  - name: healthy\n"+healthy), 0o600))
	epp := strings.Replace(eppConfigText(endpoints, healthFilter),
		"      - pluginRef: random-picker\n", "      - pluginRef: health\n      - pluginRef: random-picker\n", 1)
	cfg, err := loadConfig(writeConfig(t, `
server:
  secure_serving: false
  metrics_port: 0
backend:
  timeout: 10s
pipeline:
  kv_connector: kv-none
  decode_header_timeout: 1500ms
  steps:
    - type: decode
epp:
  pool_name: pool
  config_text: |
`+indent(epp)+"\n"))
	require.NoError(t, err)
	url, stop := startRouter(t, cfg)

	send := func() int {
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url+"/v1/completions",
			strings.NewReader(`{"model":"m","prompt":"hi","stream":true}`))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		resp, err := noKeepAlive.Do(req)
		require.NoError(t, err)
		_, err = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		require.NoError(t, err)
		return resp.StatusCode
	}
	// The picker is random, so the hung pod gets one of the first requests.
	start, status := time.Now(), http.StatusOK
	for i := 0; i < 100 && status == http.StatusOK; i++ {
		status = send()
	}
	require.Equal(t, http.StatusGatewayTimeout, status)
	assert.Less(t, time.Since(start), 10*time.Second, "backend.timeout ended the wait")
	for range 20 {
		assert.Equal(t, http.StatusOK, send())
	}
	assert.Equal(t, int32(1), hungCalls.Load())
	require.NoError(t, stop())
}
