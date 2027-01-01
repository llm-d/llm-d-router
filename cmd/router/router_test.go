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
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	localsyncer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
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

// writeEndpoints writes a file-discovery endpoints file with one pod at each
// of addrs.
func writeEndpoints(t *testing.T, addrs ...string) string {
	t.Helper()
	text := []byte("endpoints:\n")
	for i, addr := range addrs {
		host, port, err := net.SplitHostPort(addr)
		require.NoError(t, err)
		text = fmt.Appendf(text, "  - name: worker-%d\n    address: %q\n    port: %q\n", i, host, port)
	}
	path := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(path, text, 0o600))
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

// indent prefixes every line of s with four spaces.
func indent(s string) string {
	const pad = "    "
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
`+indent(eppConfigText(endpoints, tc.plugins...))+"\n"))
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

type drainTestSyncer struct {
	*localsyncer.LocalSyncer
	serving context.Context
	closed  atomic.Int32
	bounded atomic.Bool
}

func (s *drainTestSyncer) Close(ctx context.Context) {
	_, deadline := ctx.Deadline()
	s.bounded.Store(deadline && ctx.Err() == nil && s.serving.Err() == nil)
	s.closed.Add(1)
}

func TestRunRouter_ClosesSyncerAfterDrain(t *testing.T) {
	const syncerType = "router-drain-syncer"
	syncer := &drainTestSyncer{}
	fwkplugin.Register(syncerType, fwkplugin.StabilityBeta, func(name string, _ *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
		syncer.LocalSyncer = localsyncer.NewLocalSyncer(name, "test-replica")
		syncer.serving = handle.Context()
		return syncer, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, syncerType)
		delete(fwkplugin.RegistryMetadata, syncerType)
	})

	blocked, release := context.WithCancel(t.Context())
	defer release()
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[]}\n\n")
		_ = http.NewResponseController(w).Flush()
		<-blocked.Done()
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(worker.Close)
	endpoints := writeEndpoints(t, worker.Listener.Addr().String())
	eppText := eppConfigText(endpoints, "  - type: "+syncerType+"\n") +
		"  crossReplica:\n    syncerPluginRef: " + syncerType + "\n"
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
`+indent(eppText)+"\n"))
	require.NoError(t, err)
	url, stop := startRouter(t, cfg)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url+"/v1/completions", strings.NewReader(`{"model":"m","prompt":"hi","stream":true}`))
	require.NoError(t, err)
	req.Header.Set("Content-Type", "application/json")
	resp, err := noKeepAlive.Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)

	stopped := make(chan error, 1)
	go func() { stopped <- stop() }()
	// Shutdown closes the listener before waiting for the in-flight request.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Zero(c, readyzStatus(url))
	}, 3*time.Second, 10*time.Millisecond)
	assert.Zero(t, syncer.closed.Load())
	release()
	body, err := io.ReadAll(resp.Body)
	require.NoError(t, err)
	assert.Contains(t, string(body), "data: [DONE]")
	require.NoError(t, <-stopped)
	require.Equal(t, int32(1), syncer.closed.Load())
	require.True(t, syncer.bounded.Load())
	require.ErrorIs(t, syncer.serving.Err(), context.Canceled)
}

// TestRunRouter_RetryAvoidsUnreachablePod sends requests to a pool where one
// of the two pods refuses connections. A retry with the x-request-id of a
// request that failed on that pod is served by the other one.
func TestRunRouter_RetryAvoidsUnreachablePod(t *testing.T) {
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"cmpl-1","object":"text_completion","model":"m","choices":[{"index":0,"text":"ok","finish_reason":"stop"}]}`)
	}))
	t.Cleanup(worker.Close)
	closed, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	require.NoError(t, closed.Close())

	eppText := strings.Replace(eppConfigText(writeEndpoints(t, worker.Listener.Addr().String(), closed.Addr().String()), `  - name: retry
    type: retry-avoidance-filter
    parameters:
      sources:
        - header: x-request-id
`), "      - pluginRef: random-picker\n", "      - pluginRef: retry\n      - pluginRef: random-picker\n", 1)
	cfg, err := loadConfig(writeConfig(t, `
server:
  secure_serving: false
  metrics_port: 0
  shutdown_timeout: 5s
pipeline:
  steps: []
epp:
  pool_name: pool
  allow_experimental_plugins: true
  config_text: |
`+indent(eppText)+"\n"))
	require.NoError(t, err)
	url, stop := startRouter(t, cfg)

	send := func(id string) int {
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url+"/v1/completions", strings.NewReader(`{"model":"m","prompt":"hi","max_tokens":1}`))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.RequestIDHeaderKey, id)
		resp, err := noKeepAlive.Do(req)
		require.NoError(t, err)
		_ = resp.Body.Close()
		return resp.StatusCode
	}
	failed := 0
	for i := range 40 {
		id := fmt.Sprintf("request-%d", i)
		if send(id) == http.StatusOK {
			continue
		}
		failed++
		assert.Equal(t, http.StatusOK, send(id), "%s was retried on the pod that refused it", id)
	}
	assert.NotZero(t, failed, "no request reached the closed port")
	require.NoError(t, stop())
}

// The router verifies the worker against the backend CA, authenticates with
// the backend client certificate, and picks up a certificate rotated on disk
// without a restart.
func TestRunRouter_BackendClientCert(t *testing.T) {
	v1, err := clientCertV1()
	require.NoError(t, err)
	v2, err := clientCertV2()
	require.NoError(t, err)
	dir := t.TempDir()
	certPath, keyPath := filepath.Join(dir, "tls.crt"), filepath.Join(dir, "tls.key")
	writeClientCert(t, v1, certPath, keyPath)

	// The worker answers with the common name of the client certificate.
	worker := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"id":"cmpl-1","object":"text_completion","model":"m","choices":[{"index":0,"text":%q,"finish_reason":"stop"}]}`,
			r.TLS.PeerCertificates[0].Subject.CommonName)
	}))
	worker.TLS = &tls.Config{ClientAuth: tls.RequireAnyClientCert}
	worker.StartTLS()
	t.Cleanup(worker.Close)

	cfg, err := loadConfig(writeConfig(t, fmt.Sprintf(`
server:
  secure_serving: false
  metrics_port: 0
  shutdown_timeout: 5s
pipeline:
  steps: []
backend:
  scheme: https
  ca_cert_path: %q
  client_cert_path: %q
  client_key_path: %q
epp:
  pool_name: pool
  allow_experimental_plugins: true
  config_text: |
`, writePEM(t, worker.Certificate().Raw), certPath, keyPath)+indent(eppConfigText(writeEndpoints(t, worker.Listener.Addr().String())))+"\n"))
	require.NoError(t, err)
	url, stop := startRouter(t, cfg)

	completion := func() (string, error) {
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url+"/v1/completions", strings.NewReader(`{"model":"m","prompt":"hi","max_tokens":1}`))
		if err != nil {
			return "", err
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := noKeepAlive.Do(req)
		if err != nil {
			return "", err
		}
		defer resp.Body.Close()
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			return "", err
		}
		if resp.StatusCode != http.StatusOK {
			return "", fmt.Errorf("status %d: %s", resp.StatusCode, body)
		}
		return string(body), nil
	}
	body, err := completion()
	require.NoError(t, err)
	require.Contains(t, body, "client-v1")

	// The watcher also polls the files, so a write that lands before its
	// watch is added is still read.
	writeClientCert(t, v2, certPath, keyPath)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		body, err := completion()
		if assert.NoError(c, err) {
			assert.Contains(c, body, "client-v2")
		}
	}, 15*time.Second, 50*time.Millisecond)
	require.NoError(t, stop())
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
`+indent(eppText)+"\n"))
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

// A text request goes to the frontend and not to a pod. The token request the
// frontend sends to the callback listener goes through the pipeline and the
// engine to the pod.
func TestRunRouter_Loopback(t *testing.T) {
	const chat = `{"model":"m","messages":[{"role":"user","content":"hi"}]}`
	port, err := fwknet.GetFreePort()
	require.NoError(t, err)
	callback := net.JoinHostPort("127.0.0.1", strconv.Itoa(port))
	worker := grpctest.NewVLLMUpstream(t, grpctest.VLLMUpstreamOptions{})
	client := vllmpb.NewInferenceClient(grpctest.Dial(t, callback))
	calls := make(chan workerCall, 1)
	frontend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet { // readiness
			return
		}
		body, _ := io.ReadAll(r.Body)
		calls <- workerCall{path: r.URL.Path, callerAuth: r.Header.Get(reqcommon.TrustedCallerAuthHeaderKey), body: string(body)}
		resp, err := client.Generate(r.Context(), &vllmpb.GenerateRequest{
			Model:  "m",
			Prompt: &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{11, 22}}},
		})
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		_, _ = io.WriteString(w, "frontend: "+resp.GetOutputs().GetText())
	}))
	t.Cleanup(frontend.Close)

	eppText := eppConfigText(writeEndpoints(t, worker.Addr()), "  - type: vllminference-parser\n") +
		"requestHandler:\n  parsers:\n    - pluginRef: vllminference-parser\n"
	cfg, err := loadConfig(writeConfig(t, `
server:
  secure_serving: false
  metrics_port: 0
  shutdown_timeout: 5s
  loopback:
    engine: vllm
    frontend_addr: `+frontend.Listener.Addr().String()+`
    callback_addr: `+callback+`
pipeline:
  kv_connector: kv-none
  worker_protocol: grpc
  steps:
    - type: decode
epp:
  pool_name: pool
  config_text: |
`+indent(eppText)+"\n"))
	require.NoError(t, err)
	url, stop := startRouter(t, cfg)
	resp, err := noKeepAlive.Post(url+reqcommon.PathChatCompletions, reqcommon.ContentTypeJSON, strings.NewReader(chat))
	require.NoError(t, err)
	body, err := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	require.NoError(t, err)
	require.NoError(t, stop())

	assert.Equal(t, http.StatusOK, resp.StatusCode)
	assert.Equal(t, "frontend: ok", string(body))
	assert.Equal(t, workerCall{path: reqcommon.PathChatCompletions, body: chat}, <-calls)
	require.Len(t, worker.Calls(), 1)
	assert.Equal(t, []uint32{11, 22}, worker.Calls()[0].Request.GetTokenIds().GetIds())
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
			name:     "scheduling_capture_with_file_discovery",
			pipeline: decodePipeline,
			epp:      "  enable_scheduling_capture: true\n",
			want:     "epp.enable_scheduling_capture",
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
`+indent(eppConfigText(endpoints, tc.plugins...))+"\n"))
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

// buildManager runs newManager for a router with Kubernetes discovery and
// returns the metrics server options it built. A static REST mapper stands in
// for the API server. server adds keys to the server block, and engineOpts
// adds options to the engine.
func buildManager(t *testing.T, server string, engineOpts ...engine.Option) (metricsserver.Options, error) {
	t.Helper()
	cfg, err := loadConfig(writeConfig(t, "server:\n  metrics_port: 9090\n"+server+`epp:
  pool_name: pool
  pool_namespace: ns
  endpoint_selector: app=vllm
  endpoint_target_ports: [8000]
  config_text: |
    apiVersion: llm-d.ai/v1
    kind: EndpointPickerConfig
    plugins:
      - type: random-picker
    schedulingProfiles:
      - name: default
        plugins:
          - pluginRef: random-picker
`))
	require.NoError(t, err)
	loaded, err := engine.LoadRawConfig(t.Context(), &cfg.engine)
	require.NoError(t, err)
	disc, err := engine.NewKubernetesDiscovery(&cfg.engine)
	require.NoError(t, err)
	eng, err := engine.New(t.Context(), cfg.engine,
		append([]engine.Option{engine.WithRawConfig(loaded), engine.WithEndpointDiscovery(disc)}, engineOpts...)...)
	require.NoError(t, err)

	mapper := meta.NewDefaultRESTMapper([]schema.GroupVersion{corev1.SchemeGroupVersion})
	mapper.Add(corev1.SchemeGroupVersion.WithKind("Pod"), meta.RESTScopeNamespace)
	var opts metricsserver.Options
	_, err = newManager(&rest.Config{Host: "http://127.0.0.1"}, cfg, eng, disc, false, func(o *ctrl.Options) {
		skipNameValidation := true
		o.Controller.SkipNameValidation = &skipNameValidation
		o.MapperProvider = func(*rest.Config, *http.Client) (meta.RESTMapper, error) { return mapper, nil }
		// The manager adds the admin handlers to this map.
		if o.Metrics.ExtraHandlers == nil {
			o.Metrics.ExtraHandlers = map[string]http.Handler{}
		}
		opts = o.Metrics
	})
	return opts, err
}

// startMetricsServer serves opts on a loopback port and returns its address.
// The auth filter rejects a request without a token before any API call, so
// the rest config host is never dialed.
func startMetricsServer(t *testing.T, opts metricsserver.Options) string {
	t.Helper()
	opts.BindAddress = "127.0.0.1:0"
	srv, err := metricsserver.NewServer(opts, &rest.Config{Host: "https://127.0.0.1:1"}, &http.Client{})
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- srv.Start(ctx) }()
	t.Cleanup(func() {
		cancel()
		<-done
	})
	withAddr, ok := srv.(interface{ GetBindAddr() string })
	require.True(t, ok)
	require.Eventually(t, func() bool { return withAddr.GetBindAddr() != "" }, 10*time.Second, 10*time.Millisecond)
	return withAddr.GetBindAddr()
}

func TestNewManager_MetricsAuth(t *testing.T) {
	for _, tc := range []struct {
		name   string
		server string
		want   int
	}{
		{name: "auth_by_default", want: http.StatusUnauthorized},
		{name: "auth_off", server: "  metrics_endpoint_auth: false\n", want: http.StatusOK},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts, err := buildManager(t, tc.server, engine.WithCaptureRecorder(&capture.Recorder{}))
			require.NoError(t, err)
			addr := startMetricsServer(t, opts)
			for _, path := range []string{"/metrics", engine.PluginStateDebugPath, engine.SchedulingCaptureStatusPath} {
				resp, err := noKeepAlive.Get("http://" + addr + path)
				require.NoError(t, err)
				_ = resp.Body.Close()
				assert.Equal(t, tc.want, resp.StatusCode, path)
			}
		})
	}
}

// Without the files, controller-runtime would serve a self-signed certificate.
func TestNewManager_MetricsCertDirWithoutFiles(t *testing.T) {
	_, err := buildManager(t, "  metrics_cert_dir: "+t.TempDir()+"\n")
	require.ErrorIs(t, err, os.ErrNotExist)
	require.ErrorContains(t, err, "server.metrics_cert_dir")
}
