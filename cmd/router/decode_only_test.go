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
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
)

// doaWorker is a fake worker pod. A prefill pod holds every call until release is closed and answers with the
// kv_transfer_params decode needs; a decode pod answers at once.
type doaWorker struct {
	prefill  bool
	release  chan struct{}
	calls    atomic.Int64
	inflight atomic.Int64
}

func (w *doaWorker) start(t *testing.T) string {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(rw, r)
			return
		}
		_, _ = io.Copy(io.Discard, r.Body)
		w.calls.Add(1)
		w.inflight.Add(1)
		defer w.inflight.Add(-1)
		resp := map[string]any{
			"id": "cmpl-1", "object": "text_completion", "model": "m",
			"choices": []any{map[string]any{"index": 0, "text": "ok", "finish_reason": "length"}},
		}
		if w.prefill {
			select {
			case <-w.release:
			case <-r.Context().Done():
				return
			}
			resp["kv_transfer_params"] = map[string]any{"remote_block_ids": []int{1}, "remote_engine_id": "prefill",
				"remote_host": "127.0.0.1", "remote_port": 1, "do_remote_prefill": true, "do_remote_decode": false}
		}
		rw.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(rw).Encode(resp)
	}))
	t.Cleanup(srv.Close)
	return srv.Listener.Addr().String()
}

// gaugeSums sums, per metric name, the gauges that describe in-flight or queued work: what a request holds while
// the router handles it and must give back once it ends.
func gaugeSums(t *testing.T) map[string]float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	sums := map[string]float64{}
	for _, f := range families {
		name := f.GetName()
		if !strings.HasSuffix(name, "flow_control_queue_size") && !strings.HasSuffix(name, "flow_control_queue_bytes") &&
			!strings.HasSuffix(name, "flow_control_local_inflight_requests") && !strings.HasSuffix(name, "inflight_requests") &&
			!strings.HasSuffix(name, "inflight_tokens") && !strings.HasSuffix(name, "request_body_buffered_bytes") &&
			!strings.HasSuffix(name, "extproc_streams_inflight") {
			continue
		}
		for _, m := range f.GetMetric() {
			if g := m.GetGauge(); g != nil {
				sums[name] += g.GetValue()
			}
		}
	}
	return sums
}

// While a held prefill saturates the prefill stage, short conditional-decode probes are admitted on decode capacity
// and served; a long prompt still waits for prefill, is answered as a cache miss and runs prefill then decode once
// prefill frees. Afterwards every in-flight and queue gauge of the real flow controller, saturation detectors and
// in-flight load producer is back where it started, so neither the served probes nor the miss path leak accounting.
func TestRunRouter_DecodeOnlyProbesUnderPrefillSaturation(t *testing.T) {
	prefill := &doaWorker{prefill: true, release: make(chan struct{})}
	decode := &doaWorker{}
	var endpoints strings.Builder
	endpoints.WriteString("endpoints:\n")
	for _, pod := range []struct{ name, role, addr string }{
		{"doa-prefill-0", "prefill", prefill.start(t)},
		{"doa-decode-0", "decode", decode.start(t)},
	} {
		host, port, err := net.SplitHostPort(pod.addr)
		require.NoError(t, err)
		fmt.Fprintf(&endpoints, "  - name: %s\n    address: %q\n    port: %q\n    labels:\n      llm-d.ai/role: %s\n",
			pod.name, host, port, pod.role)
	}
	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte(endpoints.String()), 0o600))

	epp := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates: [flowControl]
plugins:
  - name: file-disc
    type: file-discovery
    parameters:
      path: %q
      watchFile: false
  - type: token-producer
    parameters:
      backend: passthrough
  - type: approx-prefix-cache-producer
    parameters:
      blockSizeTokens: 16
      autoTune: false
  - type: inflight-load-producer
  - type: prefill-filter
  - type: decode-filter
  - type: max-score-picker
  - type: header-profile-handler
    parameters:
      prefillProfile: prefill
  - type: prefix-based-pd-decider
    parameters:
      nonCachedTokens: 64
  - name: prefill-concurrency
    type: concurrency-detector
    parameters:
      maxConcurrency: 1
  - name: decode-concurrency
    type: concurrency-detector
    parameters:
      maxConcurrency: 64
  - name: pd-saturation
    type: max-saturation-detector
    parameters:
      detectors: [prefill-concurrency, decode-concurrency]
      stages:
        prefill-concurrency: [prefill]
        decode-concurrency: [decode]
schedulingProfiles:
  - name: prefill
    plugins:
      - pluginRef: prefill-filter
      - pluginRef: max-score-picker
  - name: decode
    plugins:
      - pluginRef: decode-filter
      - pluginRef: max-score-picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: file-disc
flowControl:
  defaultRequestTTL: 60s
  saturationDetector:
    pluginRef: pd-saturation
  decodeOnlyAdmission:
    shortPromptTokens: 16
`, endpointsPath)
	cfg, err := loadConfig(writeConfig(t, `log_level: 0
server:
  secure_serving: false
  metrics_port: 0
  shutdown_timeout: 5s
pipeline:
  kv_connector: kv-nixl
  steps:
    - type: render
      params:
        address: "http://127.0.0.1:1"
    - type: conditional-decode
      params:
        prompt_token_parity: "off"
    - type: prefill
    - type: decode
      params:
        prompt_token_parity: "off"
epp:
  pool_name: doa-pool
  allow_experimental_plugins: true
  config_text: |
`+indent(epp)+"\n"))
	require.NoError(t, err)

	baseline := gaugeSums(t)
	servedBefore := decodeOnlyServed(t)
	url, stop := startRouter(t, cfg)
	defer func() { require.NoError(t, stop()) }()

	client := &http.Client{Timeout: 30 * time.Second}
	defer client.CloseIdleConnections()
	var next atomic.Uint32
	send := func(tokens int) int {
		prompt := make([]uint32, tokens)
		for i := range prompt {
			prompt[i] = next.Add(1) // Distinct tokens: no prompt shares a cached prefix.
		}
		body, err := json.Marshal(map[string]any{"model": "m", "prompt": prompt, "max_tokens": 4})
		if !assert.NoError(t, err) {
			return 0
		}
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url+"/v1/completions", bytes.NewReader(body))
		if !assert.NoError(t, err) {
			return 0
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if !assert.NoError(t, err) {
			return 0
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		return resp.StatusCode
	}

	var wg sync.WaitGroup
	statuses := make(chan int, 64)
	// A long prompt is a cache miss: its prefill call takes the only prefill slot and holds it.
	wg.Go(func() { statuses <- send(200) })
	require.Eventually(t, func() bool { return prefill.inflight.Load() == 1 }, 10*time.Second, 10*time.Millisecond)

	// Short probes need only decode: they are served while prefill stays saturated.
	const short = 16
	var shortWG sync.WaitGroup
	for range short {
		shortWG.Go(func() { assert.Equal(t, http.StatusOK, send(8)) })
	}
	shortWG.Wait()
	assert.Equal(t, int64(1), prefill.calls.Load(), "the short probes never reached prefill")

	// A second long prompt waits for prefill, then takes the miss path once prefill frees.
	wg.Go(func() { statuses <- send(200) })
	time.Sleep(200 * time.Millisecond)
	assert.Equal(t, int64(1), prefill.calls.Load(), "the long probe waits while prefill is saturated")
	close(prefill.release)
	wg.Wait()
	close(statuses)
	for status := range statuses {
		assert.Equal(t, http.StatusOK, status)
	}
	assert.Equal(t, int64(2), prefill.calls.Load())
	assert.Equal(t, int64(short+2), decode.calls.Load(), "every request ends on decode")
	assert.Equal(t, float64(short), decodeOnlyServed(t)-servedBefore)

	// The dispatch loop refreshes the detector gauges at least every 100 ms while idle.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		now := gaugeSums(t)
		for name, v := range now {
			assert.InDelta(c, baseline[name], v, 1e-9, "%s did not return to its baseline", name)
		}
	}, 10*time.Second, 50*time.Millisecond)
}

// decodeOnlyServed returns the short-class probes counted as served so far.
func decodeOnlyServed(t *testing.T) float64 {
	t.Helper()
	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	var served float64
	for _, f := range families {
		if !strings.HasSuffix(f.GetName(), "flow_control_decode_only_requests_total") {
			continue
		}
		for _, m := range f.GetMetric() {
			var class, outcome string
			for _, l := range m.GetLabel() {
				switch l.GetName() {
				case "class":
					class = l.GetValue()
				case "outcome":
					outcome = l.GetValue()
				}
			}
			if class == "short" && outcome == "served" {
				served += m.GetCounter().GetValue()
			}
		}
	}
	return served
}
