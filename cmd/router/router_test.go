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
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// workerCall is what the fake worker pod received.
type workerCall struct {
	path       string
	callerAuth string
	body       string
}

// startWorker starts a fake worker pod and writes the file-discovery
// endpoints file that points at it. Only POST calls are recorded: the engine
// also scrapes the pod's /metrics.
func startWorker(t *testing.T) (string, <-chan workerCall) {
	t.Helper()
	calls := make(chan workerCall, 4)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		body, _ := io.ReadAll(r.Body)
		calls <- workerCall{path: r.URL.Path, callerAuth: r.Header.Get(reqcommon.TrustedCallerAuthHeaderKey), body: string(body)}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"cmpl-1","object":"text_completion","model":"m","choices":[{"index":0,"text":"ok","finish_reason":"stop"}]}`)
	}))
	t.Cleanup(worker.Close)
	host, port, err := net.SplitHostPort(worker.Listener.Addr().String())
	require.NoError(t, err)
	path := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(path, fmt.Appendf(nil, "endpoints:\n  - name: worker-0\n    address: %q\n    port: %q\n", host, port), 0o600))
	return path, calls
}

func eppConfigText(endpointsPath string) string {
	return fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: file-disc
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: file-disc
`, endpointsPath)
}

// indent prefixes every line of s with n spaces.
func indent(s string, n int) string {
	pad := strings.Repeat(" ", n)
	return pad + strings.ReplaceAll(strings.TrimRight(s, "\n"), "\n", "\n"+pad)
}

func TestRunRouter_FileDiscovery(t *testing.T) {
	for _, tc := range []struct {
		name     string
		pipeline string
		// wantKVTransfer: the worker call carries the kv_transfer_params the
		// pipeline writes, which the engine keeps only for a trusted caller.
		wantKVTransfer bool
	}{
		{name: "passthrough", pipeline: "pipeline:\n  steps: []\n"},
		{name: "decode_step", pipeline: "pipeline:\n  kv_connector: kv-none\n  steps:\n    - type: decode\n", wantKVTransfer: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			endpoints, calls := startWorker(t)
			cfg, err := loadConfig(writeConfig(t, `
server:
  secure_serving: false
  metrics_port: 0
  shutdown_timeout: 5s
`+tc.pipeline+`
epp:
  pool_name: pool
  config_text: |
`+indent(eppConfigText(endpoints), 4)+"\n"))
			require.NoError(t, err)

			lis, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			url := "http://" + lis.Addr().String()
			ctx, cancel := context.WithCancel(t.Context())
			done := make(chan error, 1)
			go func() { done <- runRouter(ctx, cfg, lis) }()
			// A pooled client can leave a connection with no request, which
			// holds Shutdown for 5s.
			client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}

			require.EventuallyWithT(t, func(c *assert.CollectT) {
				resp, err := client.Get(url + "/readyz")
				if !assert.NoError(c, err) {
					return
				}
				_ = resp.Body.Close()
				assert.Equal(c, http.StatusOK, resp.StatusCode)
			}, 10*time.Second, 20*time.Millisecond)

			resp, err := client.Post(url+"/v1/completions", "application/json", strings.NewReader(`{"model":"m","prompt":"hi","max_tokens":1}`))
			require.NoError(t, err)
			body, err := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			require.NoError(t, err)
			require.Equal(t, http.StatusOK, resp.StatusCode, string(body))
			assert.Contains(t, string(body), "cmpl-1")

			call := <-calls
			assert.Equal(t, "/v1/completions", call.path)
			assert.Contains(t, call.body, `"prompt":"hi"`)
			assert.Empty(t, call.callerAuth, "the trust token must not reach the worker")
			assert.Equal(t, tc.wantKVTransfer, strings.Contains(call.body, `"kv_transfer_params"`), call.body)

			cancel()
			select {
			case err := <-done:
				require.NoError(t, err)
			case <-time.After(10 * time.Second):
				t.Fatal("runRouter did not return after cancel")
			}
		})
	}
}
