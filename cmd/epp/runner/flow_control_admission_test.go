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

package runner

import (
	"bytes"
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

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	coordconfig "github.com/llm-d/llm-d-router/pkg/coordinator/config"
	coordgateway "github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline/builder"
	coordserver "github.com/llm-d/llm-d-router/pkg/coordinator/server"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	fwknet "github.com/llm-d/llm-d-router/test/framework/net"
)

// admissions returns how many requests left the flow-control queue for a worker.
func admissions(t *testing.T) uint64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var dispatched uint64
	for _, family := range families {
		if family.GetName() != "llm_d_epp_flow_control_request_queue_duration_seconds" {
			continue
		}
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "outcome" && label.GetValue() == "Dispatched" {
					dispatched += metric.GetHistogram().GetSampleCount()
				}
			}
		}
	}
	return dispatched
}

// startAdmissionEPP runs a standalone EPP in front of worker and returns its
// ext_proc address.
func startAdmissionEPP(t *testing.T, worker *httptest.Server, flowControl bool) string {
	t.Helper()
	plugin, discovery := drainTestFileDiscoveryConfig(t, worker)
	opts := newDrainTestOptions(worker)
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl=%t
plugins:
- type: random-picker
- type: concurrency-detector
%sschedulingProfiles:
- name: default
  plugins:
  - pluginRef: random-picker
flowControl:
  saturationDetector:
    pluginRef: concurrency-detector
dataLayer:
%s`, flowControl, plugin, discovery)
	listener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(t.Context())
	startFileDiscoveryDrainTest(ctx, t, opts, listener)
	t.Cleanup(cancel)
	return listener.Addr().String()
}

// startAdmissionGateway plays Envoy: every request is one ext_proc stream, and
// goes to the pod that the EPP names.
func startAdmissionGateway(t *testing.T, epp string) *httptest.Server {
	t.Helper()
	conn, err := grpc.NewClient(epp, grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })
	pick := func(r *http.Request, body []byte) (string, error) {
		ctx, cancel := context.WithTimeout(r.Context(), 10*time.Second)
		defer cancel()
		stream, err := extProcPb.NewExternalProcessorClient(conn).Process(ctx, grpc.WaitForReady(true))
		if err != nil {
			return "", err
		}
		headers := map[string]string{":path": r.URL.Path, ":method": r.Method}
		for name := range r.Header {
			headers[strings.ToLower(name)] = r.Header.Get(name)
		}
		for _, message := range fwkepp.ReqRaw(headers, string(body)) {
			if err := stream.Send(message); err != nil {
				return "", err
			}
		}
		response, err := stream.Recv()
		if err != nil {
			return "", err
		}
		for _, header := range response.GetRequestHeaders().GetResponse().GetHeaderMutation().GetSetHeaders() {
			if header.GetHeader().GetKey() == metadata.DestinationEndpointKey {
				return string(header.GetHeader().GetRawValue()), nil
			}
		}
		return "", fmt.Errorf("the EPP named no pod: %v", response)
	}
	gateway := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		pod, err := pick(r, body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		call, _ := http.NewRequestWithContext(r.Context(), r.Method, "http://"+pod+r.URL.Path, bytes.NewReader(body))
		call.Header = r.Header.Clone()
		resp, err := http.DefaultClient.Do(call)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		defer resp.Body.Close()
		w.Header().Set("Content-Type", resp.Header.Get("Content-Type"))
		w.WriteHeader(resp.StatusCode)
		_, _ = io.Copy(w, resp.Body)
	}))
	t.Cleanup(gateway.Close)
	return gateway
}

// startAdmissionCoordinator runs a standalone Coordinator that sends its worker
// calls to gateway.
func startAdmissionCoordinator(t *testing.T, gateway, pipeline string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "coordinator.yaml")
	require.NoError(t, os.WriteFile(path, []byte("server:\n  secure_serving: false\ngateway:\n  address: "+gateway+"\n"+pipeline), 0o600))
	cfg, err := coordconfig.Load(path)
	require.NoError(t, err)
	client := coordgateway.New(cfg.Gateway)
	steps, err := builder.Build(cfg, client)
	require.NoError(t, err)
	srv, err := coordserver.New(cfg.Server, steps, client, coordserver.WithWorkerProtocol(cfg.Pipeline.WorkerProtocol))
	require.NoError(t, err)
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	done := make(chan error, 1)
	go func() { done <- srv.Serve(t.Context(), listener) }()
	t.Cleanup(func() {
		require.NoError(t, srv.Shutdown(context.Background()))
		require.ErrorIs(t, <-done, http.ErrServerClosed)
		require.NoError(t, steps.Close())
	})
	return "http://" + listener.Addr().String()
}

// A standalone EPP admits every request that passes the gateway on its own. The
// standalone Coordinator sends each step through it, so a request with a prefill
// step enters the flow-control queue twice. Without the gate no call enters it.
func TestStandaloneEPP_FlowControlAdmissionsPerRequest(t *testing.T) {
	const (
		passthrough   = "pipeline:\n  steps: []\n"
		decode        = "pipeline:\n  kv_connector: kv-none\n  steps:\n    - type: decode\n"
		prefillDecode = "pipeline:\n  kv_connector: kv-nixl\n  steps:\n    - type: prefill\n    - type: decode\n"
		// The worker is the render service too. That call does not pass the EPP.
		tokenizeOnce = "pipeline:\n  kv_connector: kv-nixl\n  steps:\n    - type: render\n      params:\n        address: WORKER\n    - type: prefill\n    - type: decode\n"
	)
	for _, tc := range []struct {
		name string
		// Empty: the client talks to the gateway.
		pipeline    string
		workerCalls int
		admissions  uint64
		gateOff     bool
	}{
		{name: "epp", workerCalls: 1, admissions: 1},
		{name: "coordinator_passthrough", pipeline: passthrough, workerCalls: 1, admissions: 1},
		{name: "coordinator_decode", pipeline: decode, workerCalls: 1, admissions: 1},
		{name: "coordinator_prefill_decode", pipeline: prefillDecode, workerCalls: 2, admissions: 2},
		{name: "coordinator_tokenize_once", pipeline: tokenizeOnce, workerCalls: 3, admissions: 2},
		{name: "coordinator_prefill_decode_gate_off", pipeline: prefillDecode, workerCalls: 2, gateOff: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := make(chan string, 4)
			worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost {
					http.NotFound(w, r)
					return
				}
				_, _ = io.Copy(io.Discard, r.Body)
				calls <- r.URL.Path
				w.Header().Set("Content-Type", "application/json")
				if strings.HasSuffix(r.URL.Path, "/render") {
					_, _ = io.WriteString(w, `[{"token_ids":[1,2]}]`)
					return
				}
				_, _ = io.WriteString(w, `{"id":"cmpl-1","object":"text_completion","model":"m","choices":[{"index":0,"text":"ok","finish_reason":"stop"}],"kv_transfer_params":{"do_remote_prefill":true,"remote_engine_id":"e","remote_block_ids":[1],"remote_host":"h","remote_port":1}}`)
			}))
			t.Cleanup(worker.Close)
			url := startAdmissionGateway(t, startAdmissionEPP(t, worker, !tc.gateOff)).URL
			if tc.pipeline != "" {
				url = startAdmissionCoordinator(t, url, strings.ReplaceAll(tc.pipeline, "WORKER", worker.URL))
			}

			before := admissions(t)
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url+"/v1/completions", strings.NewReader(`{"model":"m","prompt":"hi","max_tokens":1}`))
			require.NoError(t, err)
			req.Header.Set("Content-Type", "application/json")
			resp, err := http.DefaultClient.Do(req)
			require.NoError(t, err)
			body, err := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			require.NoError(t, err)
			require.Equal(t, http.StatusOK, resp.StatusCode, string(body))

			require.Len(t, calls, tc.workerCalls)
			require.Equal(t, tc.admissions, admissions(t)-before)
		})
	}
}
