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
	"errors"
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
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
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
	return writeEndpoints(t, worker.Listener.Addr().String()), calls
}

// writeEndpoints writes a file-discovery endpoints file with one pod at addr.
func writeEndpoints(t *testing.T, addr string) string {
	t.Helper()
	host, port, err := net.SplitHostPort(addr)
	require.NoError(t, err)
	path := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(path, fmt.Appendf(nil, "endpoints:\n  - name: worker-0\n    address: %q\n    port: %q\n", host, port), 0o600))
	return path
}

// startRouter runs runRouter on an ephemeral port until /readyz answers 200.
// stop cancels it and returns its error.
func startRouter(t *testing.T, cfg *routerConfig) (url string, stop func() error) {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	url = "http://" + lis.Addr().String()
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- runRouter(ctx, cfg, lis) }()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Equal(c, http.StatusOK, readyzStatus(url))
	}, 10*time.Second, 20*time.Millisecond)
	return url, func() error {
		cancel()
		select {
		case err := <-done:
			return err
		case <-time.After(10 * time.Second):
			return errors.New("runRouter did not return after cancel")
		}
	}
}

// rolloutScreener filters on the revision header without revision gating, so
// the unlabeled file-discovery pod stays a candidate when the request names no
// revision.
const rolloutScreener = `  - name: rollout
    type: disaggregatedset-rollout-screener
    parameters:
      scope:
        labelSelector: ""
      revisionGating:
        mode: disabled
`

// eppConfigText is a file-discovery EPP config. plugins are extra plugin
// list entries.
func eppConfigText(endpointsPath string, plugins ...string) string {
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
%sschedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: file-disc
`, endpointsPath, strings.Join(plugins, ""))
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
		plugins  []string
		// revision is a client x-llm-d-disagg-revision naming no pod's
		// revision. The request still succeeds when the pipeline drops it.
		revision string
		// wantKVTransfer: the worker call carries the kv_transfer_params the
		// pipeline writes, which the engine keeps only for a trusted caller.
		wantKVTransfer bool
	}{
		{name: "passthrough", pipeline: "pipeline:\n  steps: []\n"},
		{name: "decode_step", pipeline: "pipeline:\n  kv_connector: kv-none\n  steps:\n    - type: decode\n", wantKVTransfer: true},
		{
			name:           "decode_step_drops_client_revision",
			pipeline:       "pipeline:\n  kv_connector: kv-none\n  steps:\n    - type: decode\n",
			plugins:        []string{rolloutScreener},
			revision:       "no-such-revision",
			wantKVTransfer: true,
		},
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
  allow_experimental_plugins: true
  config_text: |
`+indent(eppConfigText(endpoints, tc.plugins...), 4)+"\n"))
			require.NoError(t, err)
			url, stop := startRouter(t, cfg)

			// A client kv_transfer_params never reaches the worker: the engine
			// strips it on passthrough, and the decode step replaces it.
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url+"/v1/completions", strings.NewReader(`{"model":"m","prompt":"hi","max_tokens":1,"kv_transfer_params":{"remote_host":"client-host"}}`))
			require.NoError(t, err)
			req.Header.Set("Content-Type", "application/json")
			if tc.revision != "" {
				req.Header.Set(reqcommon.DisaggregatedRevisionHeaderKey, tc.revision)
			}
			resp, err := noKeepAlive.Do(req)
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
			assert.NotContains(t, call.body, "client-host")
			require.NoError(t, stop())
		})
	}
}

// With no steps, server.New registers no gRPC routes, so a generate RPC
// reaches the worker only if runRouter adds it to the passthrough allowlist.
// The engine accepts the method because the vllm.Inference parser claims it.
func TestRunRouter_GRPCPassthrough(t *testing.T) {
	worker := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{
		Respond: func(call grpctest.VLLMCall) ([]*vllmpb.GenerateResponse, error) {
			if call.Request.GetRequestId() == "unavailable" {
				return nil, status.Error(codes.Unavailable, "draining")
			}
			return []*vllmpb.GenerateResponse{grpctest.DefaultVLLMResponse()}, nil
		},
	})
	eppText := eppConfigText(writeEndpoints(t, worker.Addr()), "  - type: vllminference-parser\n") +
		"requestHandler:\n  parsers:\n    - pluginRef: vllminference-parser\n"
	cfg, err := loadConfig(writeConfig(t, `
server:
  secure_serving: false
  metrics_port: 0
  shutdown_timeout: 5s
pipeline:
  steps: []
epp:
  pool_name: pool
  config_text: |
`+indent(eppText, 4)+"\n"))
	require.NoError(t, err)
	url, stop := startRouter(t, cfg)

	conn := grpctest.Dial(t, strings.TrimPrefix(url, "http://"))
	client := vllmpb.NewInferenceClient(conn)
	request := func(id string) error {
		_, err := client.Generate(t.Context(), &vllmpb.GenerateRequest{
			RequestId: id,
			Model:     "m",
			Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
		})
		return err
	}
	require.NoError(t, request("r1"))
	call, ok := worker.LastCall()
	require.True(t, ok)
	assert.Equal(t, vllmpb.Inference_Generate_FullMethodName, call.Path)

	// A trailers-only status keeps its code. Losing it fails some calls, not all.
	for range 20 {
		require.Equal(t, codes.Unavailable, status.Code(request("unavailable")))
	}

	_ = conn.Close()
	require.NoError(t, stop())
}

func TestRunRouter_StartupErrors(t *testing.T) {
	const decodePipeline = "pipeline:\n  kv_connector: kv-none\n  steps:\n    - type: decode\n"
	customRevision := strings.Replace(rolloutScreener, "        mode: disabled\n", "        mode: disabled\n        revisionHeaderName: x-revision\n", 1)
	for _, tc := range []struct {
		name     string
		server   string
		pipeline string
		epp      string
		plugins  []string
		want     string
	}{
		{
			name:     "revision_header_dropped_from_forward_list",
			pipeline: "pipeline:\n  kv_connector: kv-none\n  forward_response_headers: [x-other]\n  steps:\n    - type: decode\n",
			plugins:  []string{rolloutScreener},
			want:     reqcommon.DisaggregatedRevisionHeaderKey,
		},
		{
			name:     "custom_revision_header_not_forwarded",
			pipeline: decodePipeline,
			plugins:  []string{customRevision},
			want:     "x-revision",
		},
		{
			name:     "decision_history_with_file_discovery",
			pipeline: decodePipeline,
			epp:      "  scheduling_decisions_history: 10\n",
			want:     "epp.scheduling_decisions_history",
		},
		{
			name:     "metrics_cert_dir_with_file_discovery",
			server:   "  metrics_cert_dir: /etc/router/metrics\n",
			pipeline: decodePipeline,
			want:     "server.metrics_cert_dir",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			endpoints, _ := startWorker(t)
			cfg, err := loadConfig(writeConfig(t, `
server:
  secure_serving: false
  metrics_port: 0
`+tc.server+tc.pipeline+`
epp:
  pool_name: pool
  allow_experimental_plugins: true
`+tc.epp+`  config_text: |
`+indent(eppConfigText(endpoints, tc.plugins...), 4)+"\n"))
			require.NoError(t, err)
			lis, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			t.Cleanup(func() { _ = lis.Close() })
			// Bounds a router that starts serving instead of failing.
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			require.ErrorContains(t, runRouter(ctx, cfg, lis), tc.want)
		})
	}
}
