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
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
)

// flowControlGate turns on flow control with a detector that sees a free pool.
const flowControlGate = `featureGates:
  - flowControl
flowControl:
  saturationDetector:
    pluginRef: concurrency
`

const concurrencyDetector = `  - name: concurrency
    type: concurrency-detector
`

// admissions returns how many calls left the flow-control queue for a worker.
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

// The linked router admits each worker call on its own: a request with a prefill
// leg enters the flow-control queue twice. Without the gate no call enters it.
func TestRunRouter_FlowControlAdmissionsPerRequest(t *testing.T) {
	const (
		passthrough   = "pipeline:\n  steps: []\n"
		decode        = "pipeline:\n  kv_connector: kv-none\n  steps:\n    - type: decode\n"
		prefillDecode = "pipeline:\n  kv_connector: kv-nixl\n  steps:\n    - type: prefill\n    - type: decode\n"
		// The worker is the render service too. That call does not pass the EPP.
		tokenizeOnce = "pipeline:\n  kv_connector: kv-nixl\n  steps:\n    - type: render\n      params:\n        address: WORKER\n    - type: prefill\n    - type: decode\n"
	)
	for _, tc := range []struct {
		name, pipeline string
		workerCalls    int
		admissions     uint64
		gateOff        bool
	}{
		{name: "passthrough", pipeline: passthrough, workerCalls: 1, admissions: 1},
		{name: "decode", pipeline: decode, workerCalls: 1, admissions: 1},
		{name: "prefill_decode", pipeline: prefillDecode, workerCalls: 2, admissions: 2},
		{name: "tokenize_once", pipeline: tokenizeOnce, workerCalls: 3, admissions: 2},
		{name: "prefill_decode_gate_off", pipeline: prefillDecode, workerCalls: 2, gateOff: true},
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
			epp := eppConfigText(writeEndpoints(t, worker.Listener.Addr().String()), concurrencyDetector)
			if !tc.gateOff {
				epp += flowControlGate
			}
			cfg, err := loadConfig(writeConfig(t, "server:\n  secure_serving: false\n  metrics_port: 0\n  shutdown_timeout: 5s\n"+strings.ReplaceAll(tc.pipeline, "WORKER", worker.URL)+
				"epp:\n  pool_name: pool\n  allow_experimental_plugins: true\n  config_text: |\n"+indent(epp)+"\n"))
			require.NoError(t, err)
			url, stop := startRouter(t, cfg)

			before := admissions(t)
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url+"/v1/completions", strings.NewReader(`{"model":"m","prompt":"hi","max_tokens":1}`))
			require.NoError(t, err)
			req.Header.Set("Content-Type", "application/json")
			resp, err := noKeepAlive.Do(req)
			require.NoError(t, err)
			body, err := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			require.NoError(t, err)
			require.Equal(t, http.StatusOK, resp.StatusCode, string(body))
			require.NoError(t, stop())

			require.Len(t, calls, tc.workerCalls)
			require.Equal(t, tc.admissions, admissions(t)-before)
		})
	}
}
