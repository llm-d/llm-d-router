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
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/saturationdetector/utilization"
)

type measuredDetector interface {
	fwkfc.SaturationDetector
	fwkfc.StageHoldTracker
	fwkfc.ReservationBoundedDetector
	fwkfc.EndpointCapacityReporter
	fwkfc.PeerDemandConsumer
	fwksched.Filter
	fwkplugin.ConsumerPlugin
}

type burstResult struct {
	p50, p99                 time.Duration
	twice, expired, rejected int
	peak, ahead              int64
}

type observedDetector struct {
	measuredDetector
	handle      fwkplugin.Handle
	mu          sync.Mutex
	holds       map[string]bool
	pending     map[string]bool
	admitted    map[string]int
	decodeID    string
	decodeEps   []fwkdl.Endpoint
	peak, ahead int64
	decodeEOS   chan struct{}
	transfers   [][2]int64
}

func (d *observedDetector) AcquireHold(id, stage string) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	if !d.measuredDetector.AcquireHold(id, stage) {
		return false
	}
	d.holds[id] = true
	return true
}

func (d *observedDetector) ReleaseHold(id, stage string) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	if !d.measuredDetector.ReleaseHold(id, stage) {
		return false
	}
	delete(d.holds, id)
	return true
}

func (d *observedDetector) held() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.holds)
}

func (d *observedDetector) ReserveDispatch(id string) bool {
	if !d.measuredDetector.ReserveDispatch(id) {
		return false
	}
	d.mu.Lock()
	d.pending[id] = true
	d.mu.Unlock()
	return true
}

func (d *observedDetector) Filter(ctx context.Context, r *fwksched.InferenceRequest, eps []fwksched.Endpoint) []fwksched.Endpoint {
	d.mu.Lock()
	if d.pending[r.RequestID] {
		d.admitted[r.Headers[reqcommon.RequestIDHeaderKey]]++
		delete(d.pending, r.RequestID)
	}
	d.mu.Unlock()
	return d.measuredDetector.Filter(ctx, r, eps)
}

func (d *observedDetector) Saturation(ctx context.Context, eps []fwkdl.Endpoint) float64 {
	if fwkfc.SaturationStageFromContext(ctx) == fwkfc.SaturationStageDecode && len(eps) > 0 {
		d.mu.Lock()
		d.decodeID = eps[0].GetMetadata().ID.String()
		d.decodeEps = slices.Clone(eps)
		d.mu.Unlock()
		d.WithLoadTransition(func() {})
	}
	return d.measuredDetector.Saturation(ctx, eps)
}

func (d *observedDetector) decodeSaturation(ctx context.Context) float64 {
	d.mu.Lock()
	eps := slices.Clone(d.decodeEps)
	d.mu.Unlock()
	return d.measuredDetector.Saturation(ctx, eps)
}

func (d *observedDetector) WithLoadTransition(fn func()) {
	d.measuredDetector.WithLoadTransition(func() {
		fn()
		d.mu.Lock()
		defer d.mu.Unlock()
		held := int64(len(d.holds))
		reader := d.handle.Plugin("inflight-load-producer").(fwkdl.LocalInFlightLoadReader)
		live, _ := reader.LocalInFlightLoad(d.decodeID)
		if d.decodeEOS != nil {
			charge := [2]int64{live, held}
			if len(d.transfers) > 0 || live+held > 0 {
				d.transfers = append(d.transfers, charge)
			}
		}
		d.peak = max(d.peak, live+held)
		d.ahead = max(d.ahead, held)
	})
}

func TestRunAhead_4208(t *testing.T) {
	t.Log("Median per-burst latencies and event counts across three bursts, maximum observed load")
	t.Log("scenario | mode | p50_ttft | p99_ttft | queued_twice | lease_expiry | http_429 | max_dec_plus_ahead | max_ahead")
	for _, scenario := range []struct {
		name       string
		prefill, n int
		decode     time.Duration
	}{
		{"prefill", 2, 12, 30 * time.Millisecond},
		{"decode", 8, 16, 80 * time.Millisecond},
	} {
		limits := []int{-1, 0, 2}
		var samples [3][3]burstResult
		for trial := range 3 {
			for j := range limits {
				i := (trial + j) % len(limits)
				limit := limits[i]
				r := runBurst(t, scenario.prefill, scenario.n, limit, scenario.decode)
				samples[i][trial] = r
				if limit >= 0 {
					require.Zero(t, r.twice)
					require.Zero(t, r.expired)
					require.Zero(t, r.rejected)
					require.Positive(t, r.peak)
					require.LessOrEqual(t, r.peak, int64(8+limit))
				} else if scenario.prefill == 2 {
					require.Positive(t, r.twice)
					require.Positive(t, r.expired)
				}
			}
		}
		var rows [3]burstResult
		for i, limit := range limits {
			a, b, c := samples[i][0], samples[i][1], samples[i][2]
			r := burstResult{
				p50: medianOfThree(a.p50, b.p50, c.p50), p99: medianOfThree(a.p99, b.p99, c.p99),
				twice: medianOfThree(a.twice, b.twice, c.twice), expired: medianOfThree(a.expired, b.expired, c.expired),
				rejected: medianOfThree(a.rejected, b.rejected, c.rejected),
				peak:     max(a.peak, b.peak, c.peak), ahead: max(a.ahead, b.ahead, c.ahead),
			}
			rows[i] = r
			mode := strconv.Itoa(limit)
			if limit < 0 {
				mode = "unscoped"
			}
			t.Logf("%s | %s | %s | %s | %d | %d | %d | %d | %d", scenario.name, mode, r.p50.Round(time.Microsecond), r.p99.Round(time.Microsecond), r.twice, r.expired, r.rejected, r.peak, r.ahead)
		}
		if scenario.prefill == 2 {
			require.Positive(t, rows[0].twice)
			require.Positive(t, rows[0].expired)
			require.Less(t, rows[1].p99, rows[0].p99)
			require.Less(t, rows[2].p99, rows[0].p99)
		} else {
			require.Positive(t, rows[2].ahead)
			require.Greater(t, rows[2].peak, int64(8))
			require.Less(t, rows[2].p50, rows[1].p50)
			require.Less(t, rows[2].p99, rows[1].p99)
		}
	}
}

func medianOfThree[T ~int | ~int64](a, b, c T) T {
	return max(min(a, b), min(max(a, b), c))
}

func runBurst(t *testing.T, prefill, n, limit int, decode time.Duration) burstResult {
	t.Helper()
	var mu sync.Mutex
	leases := map[string]time.Time{}
	expired := 0
	var endpoints strings.Builder
	endpoints.WriteString("endpoints:\n")
	for _, role := range []string{"prefill", "decode"} {
		worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				http.NotFound(w, r)
				return
			}
			_, _ = io.Copy(io.Discard, r.Body)
			id := r.Header.Get(reqcommon.RequestIDHeaderKey)
			w.Header().Set("Content-Type", "application/json")
			if role == "prefill" {
				<-time.After(40 * time.Millisecond)
				mu.Lock()
				leases[id] = time.Now().Add(60 * time.Millisecond)
				mu.Unlock()
				w.Header().Set("x-llm-d-prefiller-host-port", r.Host)
				_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
				return
			}
			mu.Lock()
			expiry, found := leases[id]
			delete(leases, id)
			stale := time.Now().After(expiry)
			if stale {
				expired++
			}
			mu.Unlock()
			if !found {
				http.Error(w, "unknown lease "+id, 500)
				return
			}
			text := "OK"
			if stale {
				text = "STALE_KV"
			}
			<-time.After(decode)
			_, _ = fmt.Fprintf(w, `{"id":"cmpl-1","object":"text_completion","model":"m","choices":[{"index":0,"text":%q,"finish_reason":"stop"}]}`, text)
		}))
		defer worker.Close()
		host, port, err := net.SplitHostPort(worker.Listener.Addr().String())
		require.NoError(t, err)
		fmt.Fprintf(&endpoints, "  - name: %s\n    address: %q\n    port: %q\n    labels: {llm-d.ai/role: %s}\n", role, host, port, role)
	}
	url, stop, observed := startRunAheadRouter(t, endpoints.String(), prefill, limit, false)
	var wg sync.WaitGroup
	durations := make([]time.Duration, n)
	codes := make([]int, n)
	bodies := make([]string, n)
	start := make(chan struct{})
	for i := range n {
		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, url+"/v1/completions", strings.NewReader(`{"model":"m","prompt":"hi","max_tokens":1}`))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.RequestIDHeaderKey, fmt.Sprintf("burst-%d", i))
		wg.Go(func() {
			<-start
			// Six decodes occupy the pool when ten more requests arrive.
			// Staggering the burst makes the last two slots free later than
			// the first six, so run-ahead affects the last completion too.
			if prefill == 8 && i >= 6 {
				<-time.After(50 * time.Millisecond)
			}
			begin := time.Now()
			resp, err := noKeepAlive.Do(req)
			if err != nil {
				bodies[i] = err.Error()
				return
			}
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			durations[i] = time.Since(begin)
			if err != nil {
				bodies[i] = err.Error()
				return
			}
			codes[i] = resp.StatusCode
			bodies[i] = string(body)
		})
	}
	close(start)
	wg.Wait()
	require.NoError(t, stop())
	mu.Lock()
	defer mu.Unlock()
	observed.mu.Lock()
	defer observed.mu.Unlock()
	result := burstResult{expired: expired, peak: observed.peak, ahead: observed.ahead}
	for i, code := range codes {
		if code == 429 {
			result.rejected++
			continue
		}
		require.Equal(t, 200, code, bodies[i])
		require.True(t, strings.Contains(bodies[i], "OK") || strings.Contains(bodies[i], "STALE_KV"), bodies[i])
	}
	require.Len(t, observed.admitted, n)
	for _, count := range observed.admitted {
		if count >= 2 {
			result.twice++
		}
	}
	completed := durations[:0]
	for i, code := range codes {
		if code == http.StatusOK {
			completed = append(completed, durations[i])
		}
	}
	require.NotEmpty(t, completed)
	slices.Sort(completed)
	size := len(completed)
	result.p50 = (completed[(size-1)/2] + completed[size/2]) / 2
	result.p99 = completed[size-1]
	return result
}

func TestScopePipelineSelection(t *testing.T) {
	for _, names := range [][]string{nil, {"decode"}, {"render", "decode"}, {"prefill"}} {
		stages := make([]config.StepConfig, 0, len(names))
		for _, name := range names {
			stages = append(stages, config.StepConfig{Type: name})
		}
		require.False(t, hasPreDecodeWorkerStage(stages))
	}
	for _, name := range []string{"encode", "prefill", "conditional-decode", "omni-stage"} {
		require.True(t, hasPreDecodeWorkerStage([]config.StepConfig{{Type: name}, {Type: "decode"}}))
	}
	eng := new(engine.Engine)
	ctx, scope := eng.OpenRequestScope(t.Context())
	require.Nil(t, scope)
	require.Same(t, t.Context(), ctx)
}

func startRunAheadRouter(t *testing.T, endpoints string, prefill, limit int, sglang bool, replay ...replayOptions) (string, func() error, *observedDetector) {
	t.Helper()
	pipeline, parsers, plugin := "kv-nixl\n  max_step_reruns: 1", "", ""
	if sglang {
		pipeline = "kv-sglang\n  max_step_reruns: 1"
		parsers = "requestHandler:\n      parsers: [{pluginRef: sglanggrpc-parser}]\n    "
		plugin = "- type: sglanggrpc-parser\n    "
	}
	path := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(path, []byte(endpoints), 0600))
	detectorRef := "concurrency-detector"
	var flowControlExtras []string
	if limit >= 0 {
		flowControlExtras = append(flowControlExtras, fmt.Sprintf("runAheadLimit: %d", limit))
	}
	if len(replay) > 0 && replay[0].noEndpointTTL != "" {
		flowControlExtras = append(flowControlExtras, "noEndpointRequestTTL: "+replay[0].noEndpointTTL)
	}
	setting := strings.Join(flowControlExtras, "\n      ")
	if len(replay) > 0 && replay[0].composite {
		detectorRef = "max-saturation-detector"
		plugin += `- type: max-saturation-detector
      parameters: {detectors: [concurrency-detector]}
    `
	}
	if len(replay) > 0 && replay[0].prefixAdmitter {
		plugin += `- type: prefix-cache-aware-admitter
      parameters: {saturationDetectorRef: concurrency-detector, shedThreshold: 1, minHitRatio: 1, minUncachedTokens: 32, sheddablePriorityBelow: 1}
    - type: approx-prefix-cache-producer
      parameters: {autoTune: false, lruCapacityPerServer: 1}
    `
	}
	cfg, err := loadConfig(writeConfig(t, fmt.Sprintf(`
server:
  secure_serving: false
  metrics_port: 0
  shutdown_timeout: 5s
pipeline:
  kv_connector: %s
  steps:
  - type: prefill
  - type: decode
epp:
  pool_name: pool
  allow_experimental_plugins: true
  config_text: |
    apiVersion: llm-d.ai/v1
    kind: EndpointPickerConfig
    featureGates: [flowControl]
    flowControl:
      # Keep the largest burst in the queue even after live capacity is published.
      maxRequests: "16"
      priorityBands: [{priority: 0, maxRequests: "16"}]
      saturationDetector: {pluginRef: %s}
      %s
    %splugins:
    %s- type: file-discovery
      parameters: {path: %q, watchFile: false}
    - type: header-profile-handler
      parameters: {prefillProfile: prefill}
    - type: random-picker
    - type: prefill-filter
    - type: decode-filter
    - type: concurrency-detector
      parameters:
        maxConcurrency: 8
        headroom: 0
        failOpen: %t
        endpointOverrides:
        - matchLabels: {llm-d.ai/role: prefill}
          maxConcurrency: %d
    schedulingProfiles:
    - name: prefill
      plugins:
      - pluginRef: prefill-filter
      - pluginRef: random-picker
    - name: decode
      plugins:
      - pluginRef: decode-filter
      - pluginRef: random-picker
    dataLayer:
      discovery:
        endpoints: {pluginRef: file-discovery}
`, pipeline, detectorRef, setting, parsers, plugin, path, prefill == 2, prefill)))
	require.NoError(t, err)
	engine.RegisterInTreePlugins()
	orig := fwkplugin.Registry[concurrency.ConcurrencyDetectorType]
	restore := func() { fwkplugin.Registry[concurrency.ConcurrencyDetectorType] = orig }
	t.Cleanup(restore)
	observed := &observedDetector{holds: map[string]bool{}, pending: map[string]bool{}, admitted: map[string]int{}}
	fwkplugin.Registry[concurrency.ConcurrencyDetectorType] = func(name string, params *json.Decoder, h fwkplugin.Handle) (fwkplugin.Plugin, error) {
		p, err := orig(name, params, h)
		if err != nil {
			return nil, err
		}
		observed.measuredDetector = p.(measuredDetector)
		observed.handle = h
		if sglang {
			observed.decodeEOS = make(chan struct{}, 2)
			return &sglangObserver{observed}, nil
		}
		if len(replay) > 0 && replay[0].probe {
			return &forwardProbe{observed}, nil
		}
		return observed, nil
	}
	if len(replay) > 0 && (replay[0].force || replay[0].probe) {
		pipeline := &cfg.coordinator.Pipeline
		pipeline.MaxStepReruns = 0
		pipeline.ForceStream = replay[0].force
		pipeline.ForceStreamDelivery = "buffered"
		if replay[0].probe {
			pipeline.Steps = append([]config.StepConfig{{Type: "conditional-decode"}}, pipeline.Steps...)
		}
	}
	url, stop := startRouterWithScopes(t, cfg, true)
	restore()

	return url, stop, observed
}

type sglangObserver struct{ *observedDetector }

func (o *sglangObserver) ResponseBody(_ context.Context, _ *fwksched.InferenceRequest, resp *fwkrh.Response, target *fwkdl.EndpointMetadata) {
	if resp.EndOfStream && target.ID.Name == "decode" {
		o.decodeEOS <- struct{}{}
	}
}

func TestRunAhead_SGLangRetryablePrefillRerun(t *testing.T) {
	checkSGLangRerun(t, "peer_cancel")
}

func TestRunAhead_SGLangRetryableDecodeRerun(t *testing.T) {
	checkSGLangRerun(t, "decode_error")
}

func TestRunAhead_SGLangEmptyEOFPrefillRerun(t *testing.T) {
	checkSGLangRerun(t, "empty_eof")
}

func checkSGLangRerun(t *testing.T, scenario string) {
	t.Helper()
	code := uint32(http.StatusBadGateway)
	if scenario != "peer_cancel" {
		code = http.StatusInternalServerError
	}
	failure := grpctest.Frame(t, &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Error{
		Error: &sglangapiv1.GenerateStreamError{Error: &sglangapiv1.ErrorBody{Code: code, Message: "kv transfer aborted", Retryable: proto.Bool(true)}},
	}})
	success := grpctest.Frame(t, &sglangapiv1.GenerateStreamItem{Item: &sglangapiv1.GenerateStreamItem_Frame{
		Frame: &sglangapiv1.GenerateResponse{Text: "succeeded", MetaInfo: &sglangapiv1.GenerateMetaInfo{PromptTokens: 3, FinishReason: &sglangapiv1.FinishReason{Kind: &sglangapiv1.FinishReason_Stop{Stop: &sglangapiv1.FinishStop{}}}}},
	}})
	for _, tc := range []struct {
		name  string
		limit int
	}{{"nil", -1}, {"zero", 0}, {"two", 2}} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			var prefills, decodes atomic.Int32
			var detector atomic.Pointer[observedDetector]
			waiting := make(chan struct{})
			canceled := make(chan struct{})
			var endpoints strings.Builder
			endpoints.WriteString("endpoints:\n")
			for _, role := range []string{"prefill", "decode"} {
				worker := grpctest.NewH2CServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.Method != http.MethodPost {
						http.NotFound(w, r)
						return
					}
					_, _ = io.Copy(io.Discard, r.Body)
					w.Header().Set(reqcommon.HeaderContentType, grpcframe.MediaType)
					w.Header().Set("Trailer", grpcframe.HeaderStatus)
					frame := success
					if role == "prefill" {
						attempt := prefills.Add(1)
						w.Header().Set(routing.PrefillEndpointHeader, r.Host)
						w.WriteHeader(http.StatusOK)
						_ = http.NewResponseController(w).Flush()
						if attempt == 1 && scenario != "decode_error" {
							// For an empty reply, wait until EPP actually processes decode EOS.
							var ready <-chan struct{} = waiting
							if scenario == "empty_eof" {
								ready = detector.Load().decodeEOS
							}
							select {
							case <-ready:
							case <-ctx.Done():
								return
							}
							frame = failure
						}
					} else if decodes.Add(1) == 1 {
						switch scenario {
						case "decode_error":
							frame = failure
						case "empty_eof":
							w.WriteHeader(http.StatusOK)
							_ = http.NewResponseController(w).Flush()
							w.Header().Set(grpcframe.HeaderStatus, grpcframe.StatusOK)
							return
						default:
							close(waiting)
							select {
							case <-r.Context().Done():
								close(canceled)
							case <-ctx.Done():
							}
							return
						}
					}
					_, _ = w.Write(frame)
					w.Header().Set(grpcframe.HeaderStatus, grpcframe.StatusOK)
				}))
				host, port, err := net.SplitHostPort(worker.Listener.Addr().String())
				require.NoError(t, err)
				fmt.Fprintf(&endpoints, "  - name: %s\n    address: %q\n    port: %q\n    labels: {llm-d.ai/role: %s}\n", role, host, port, role)
			}
			url, stop, observed := startRunAheadRouter(t, endpoints.String(), 8, tc.limit, true)
			detector.Store(observed)
			defer func() { require.NoError(t, stop()) }()
			conn := grpctest.Dial(t, strings.TrimPrefix(url, "http://"))
			stream, err := sglangapiv1.NewSglangServiceClient(conn).Generate(ctx, &sglangapiv1.GenerateRequest{
				InputIds: &sglangapiv1.TokenIdsOrList{Value: &sglangapiv1.TokenIdsOrList_One{One: &sglangapiv1.TokenIds{Ids: []int64{1, 2, 3}}}}, Stream: proto.Bool(true),
			})
			require.NoError(t, err)
			item, err := stream.Recv()
			require.NoError(t, err, "prefills=%d decodes=%d", prefills.Load(), decodes.Load())
			require.Equal(t, "succeeded", item.GetFrame().GetText())
			_, err = stream.Recv()
			require.ErrorIs(t, err, io.EOF)
			if scenario == "peer_cancel" {
				select {
				case <-canceled:
				case <-ctx.Done():
					t.Fatal("first decode was not canceled")
				}
			}
			require.EqualValues(t, 2, prefills.Load())
			require.EqualValues(t, 2, decodes.Load())
			reader := observed.handle.Plugin("inflight-load-producer").(fwkdl.LocalInFlightLoadReader)
			require.Eventually(t, func() bool {
				p, _ := reader.LocalInFlightLoad("default/prefill")
				d, _ := reader.LocalInFlightLoad("default/decode")
				return p == 0 && d == 0 && observed.held() == 0
			}, time.Second, time.Millisecond)
			observed.mu.Lock()
			defer observed.mu.Unlock()
			var admissions int
			for _, n := range observed.admitted {
				admissions += n
			}
			if tc.limit >= 0 {
				require.Equal(t, 1, admissions)
				// Each pair records live decode requests and holds after a load transition.
				require.Equal(t, [][2]int64{{0, 1}, {1, 0}, {0, 1}, {1, 0}, {0, 0}}, slices.Compact(observed.transfers))
			} else {
				require.Equal(t, 4, admissions)
				require.Zero(t, observed.ahead)
			}
		})
	}
}

func runAheadWorkers(t *testing.T, prefill http.HandlerFunc, decode ...http.HandlerFunc) string {
	t.Helper()
	var endpoints strings.Builder
	endpoints.WriteString("endpoints:\n")
	for _, role := range []string{"prefill", "decode"} {
		worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				http.NotFound(w, r)
				return
			}
			if role == "decode" && len(decode) > 0 {
				decode[0](w, r)
				return
			}
			_, _ = io.Copy(io.Discard, r.Body)
			w.Header().Set("Content-Type", "application/json")
			if role == "prefill" {
				w.Header().Set(routing.PrefillEndpointHeader, r.Host)
				prefill(w, r)
				return
			}
			_, _ = io.WriteString(w, `{"id":"cmpl-1","object":"text_completion","model":"m","choices":[{"index":0,"text":"OK","finish_reason":"stop"}]}`)
		}))
		t.Cleanup(worker.Close)
		host, port, err := net.SplitHostPort(worker.Listener.Addr().String())
		require.NoError(t, err)
		fmt.Fprintf(&endpoints, "  - name: %s\n    address: %q\n    port: %q\n    labels: {llm-d.ai/role: %s}\n", role, host, port, role)
	}
	return endpoints.String()
}

func submitCompletion(ctx context.Context, t *testing.T, url, id string) <-chan error {
	t.Helper()
	return submitCompletionWithPrompt(ctx, t, url, id, "hi")
}

func submitCompletionWithPrompt(ctx context.Context, t *testing.T, url, id, prompt string) <-chan error {
	t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url+"/v1/completions", strings.NewReader(fmt.Sprintf(`{"model":"m","prompt":%q,"max_tokens":1}`, prompt)))
	require.NoError(t, err)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(reqcommon.RequestIDHeaderKey, id)
	done := make(chan error, 1)
	go func() {
		resp, err := noKeepAlive.Do(req)
		if err == nil {
			defer resp.Body.Close()
			var body []byte
			body, err = io.ReadAll(resp.Body)
			if err == nil && (resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "OK")) {
				err = fmt.Errorf("request %s returned %d: %s", id, resp.StatusCode, body)
			}
		}
		done <- err
	}()
	return done
}

func TestRunAhead_HTTPPrefillAbortRerun(t *testing.T) {
	var attempts atomic.Int32
	var detector atomic.Pointer[observedDetector]
	holds := make(chan int, 2)
	endpoints := runAheadWorkers(t, func(w http.ResponseWriter, _ *http.Request) {
		holds <- detector.Load().held()
		if attempts.Add(1) == 1 {
			_, _ = io.WriteString(w, `{"choices":[{"index":0,"text":"","finish_reason":"abort"}]}`)
			return
		}
		_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
	})
	url, stop, observed := startRunAheadRouter(t, endpoints, 8, 0, false)
	detector.Store(observed)
	defer func() { require.NoError(t, stop()) }()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	require.NoError(t, <-submitCompletion(ctx, t, url, "rerun"))
	require.EqualValues(t, 2, attempts.Load())
	require.Equal(t, 1, <-holds)
	require.Equal(t, 1, <-holds)
	require.Zero(t, observed.held())
	observed.mu.Lock()
	defer observed.mu.Unlock()
	require.Equal(t, map[string]int{"rerun": 1}, observed.admitted)
}

type observedUtilization struct {
	*utilization.Detector
	saturated atomic.Bool
	ticks     chan struct{}
	mu        sync.Mutex
	pending   map[string]bool
	admitted  map[string]int
}

func (d *observedUtilization) Saturation(ctx context.Context, eps []fwkdl.Endpoint) float64 {
	fresh := make([]fwkdl.Endpoint, len(eps))
	for i, ep := range eps {
		m := &fwkdl.Metrics{UpdateTime: time.Now()}
		if fwkfc.SaturationStageFromContext(ctx) == fwkfc.SaturationStagePrefill && d.saturated.Load() {
			m.WaitingQueueSize = 1
		}
		fresh[i] = fwkdl.NewEndpoint(ep.GetMetadata(), m)
	}
	sat := d.Detector.Saturation(ctx, fresh)
	if sat >= 1 {
		select {
		case d.ticks <- struct{}{}:
		default:
		}
	}
	return sat
}

func (d *observedUtilization) ReserveDispatch(id string) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.pending[id] = true
	return true
}

func (d *observedUtilization) ReleaseDispatch(id string) bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	ok := d.pending[id]
	delete(d.pending, id)
	return ok
}

func (d *observedUtilization) Filter(ctx context.Context, r *fwksched.InferenceRequest, eps []fwksched.Endpoint) []fwksched.Endpoint {
	d.mu.Lock()
	if d.pending[r.RequestID] {
		d.admitted[r.Headers[reqcommon.RequestIDHeaderKey]]++
		delete(d.pending, r.RequestID)
	}
	d.mu.Unlock()
	return d.Detector.Filter(ctx, r, eps)
}

func (d *observedUtilization) waitQueued(ctx context.Context, t *testing.T, want float64) {
	t.Helper()
	for {
		select {
		case <-ctx.Done():
			t.Fatalf("waiting for %v queued requests: %v", want, ctx.Err())
		case <-d.ticks:
		}
		families, err := ctrlmetrics.Registry.Gather()
		require.NoError(t, err)
		var queued float64
		for _, family := range families {
			if family.GetName() != "llm_d_epp_flow_control_queue_size" {
				continue
			}
			for _, m := range family.GetMetric() {
				for _, label := range m.GetLabel() {
					if label.GetName() == "inference_pool" && label.GetValue() == "bypass" {
						queued += m.GetGauge().GetValue()
					}
				}
			}
		}
		if queued == want {
			return
		}
	}
}

func TestRunAhead_UtilizationBypass(t *testing.T) {
	t.Run("utilization_nil_limit", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		d := &observedUtilization{pending: map[string]bool{}, admitted: map[string]int{}, ticks: make(chan struct{}, 1)}
		arrived := make(chan string, 3)
		first, second := make(chan struct{}), make(chan struct{})
		endpoints := runAheadWorkers(t, func(w http.ResponseWriter, r *http.Request) {
			id := r.Header.Get(reqcommon.RequestIDHeaderKey)
			if id == "second" {
				d.saturated.Store(true)
				defer d.saturated.Store(false)
			}
			arrived <- id
			if gate := map[string]chan struct{}{"first": first, "second": second}[id]; gate != nil {
				select {
				case <-ctx.Done():
					return
				case <-gate:
				}
			}
			_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
		})
		path := filepath.Join(t.TempDir(), "endpoints.yaml")
		require.NoError(t, os.WriteFile(path, []byte(endpoints), 0600))
		cfg, err := loadConfig(writeConfig(t, fmt.Sprintf(`
server:
  secure_serving: false
  metrics_port: 0
  shutdown_timeout: 5s
pipeline:
  kv_connector: kv-nixl
  steps: [{type: prefill}, {type: decode}]
epp:
  pool_name: bypass
  allow_experimental_plugins: true
  config_text: |
    apiVersion: llm-d.ai/v1
    kind: EndpointPickerConfig
    featureGates: [flowControl]
    flowControl:
      maxRequests: "4"
      priorityBands: [{priority: 0, maxRequests: "4"}]
      saturationDetector: {pluginRef: utilization-detector}
    plugins:
    - type: file-discovery
      parameters: {path: %q, watchFile: false}
    - type: header-profile-handler
      parameters: {prefillProfile: prefill}
    - type: random-picker
    - type: prefill-filter
    - type: decode-filter
    - type: utilization-detector
      parameters: {queueDepthThreshold: 1}
    schedulingProfiles:
    - name: prefill
      plugins: [{pluginRef: prefill-filter}, {pluginRef: random-picker}]
    - name: decode
      plugins: [{pluginRef: decode-filter}, {pluginRef: random-picker}]
    dataLayer:
      discovery:
        endpoints: {pluginRef: file-discovery}
`, path)))
		require.NoError(t, err)
		engine.RegisterInTreePlugins()
		key := utilization.UtilizationDetectorType
		orig := fwkplugin.Registry[key]
		t.Cleanup(func() { fwkplugin.Registry[key] = orig })
		fwkplugin.Registry[key] = func(name string, params *json.Decoder, h fwkplugin.Handle) (fwkplugin.Plugin, error) {
			p, err := orig(name, params, h)
			if err != nil {
				return nil, err
			}
			d.Detector = p.(*utilization.Detector)
			return d, nil
		}
		url, stop := startRouterWithScopes(t, cfg, true)
		defer func() { cancel(); require.NoError(t, stop()) }()
		start := func(id string) <-chan error {
			done := submitCompletion(ctx, t, url, id)
			select {
			case got := <-arrived:
				require.Equal(t, id, got)
			case err := <-done:
				t.Fatalf("%s completed before prefill: %v", id, err)
			}
			return done
		}
		one, two := start("first"), start("second")
		three := submitCompletion(ctx, t, url, "third")
		d.waitQueued(ctx, t, 1)
		close(first)
		d.waitQueued(ctx, t, 2)
		require.Empty(t, arrived)
		close(second)
		require.NoError(t, <-one)
		require.NoError(t, <-two)
		require.NoError(t, <-three)
		decodeCtx := fwkfc.WithSaturationStage(ctx, fwkfc.SaturationStageDecode)
		now := time.Now()
		idle := []fwkdl.Endpoint{fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{UpdateTime: now})}
		loaded := []fwkdl.Endpoint{fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{UpdateTime: now, WaitingQueueSize: 1})}
		require.Equal(t, d.Detector.Saturation(decodeCtx, idle), d.Detector.Saturation(fwkfc.WithoutStageHolds(decodeCtx), idle))
		require.Zero(t, d.Detector.Saturation(fwkfc.WithoutStageHolds(decodeCtx), idle))
		require.Equal(t, d.Detector.Saturation(decodeCtx, loaded), d.Detector.Saturation(fwkfc.WithoutStageHolds(decodeCtx), loaded))
		require.InDelta(t, 1.0, d.Detector.Saturation(fwkfc.WithoutStageHolds(decodeCtx), loaded), 1e-9)
		d.mu.Lock()
		defer d.mu.Unlock()
		require.Equal(t, map[string]int{"first": 2, "second": 2, "third": 2}, d.admitted)
	})

	t.Run("concurrency_nil_limit", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		eps := runAheadWorkers(t, func(w http.ResponseWriter, _ *http.Request) {
			_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
		})
		url, stop, observed := startRunAheadRouter(t, eps, 8, -1, false)
		defer func() { cancel(); require.NoError(t, stop()) }()
		require.NoError(t, <-submitCompletion(ctx, t, url, "nil-limit"))
		require.Zero(t, observed.held())
		observed.mu.Lock()
		defer observed.mu.Unlock()
		require.Zero(t, observed.ahead)
		require.Equal(t, map[string]int{"nil-limit": 2}, observed.admitted)
	})
}

func TestRunAhead_NoDecodeEndpoints(t *testing.T) {
	for _, tc := range []struct {
		name      string
		limit     int
		composite bool
		wantCalls int32
	}{
		{name: "limit_0_concurrency", limit: 0, wantCalls: 0},
		{name: "limit_2_concurrency", limit: 2, wantCalls: 0},
		{name: "limit_0_composite", limit: 0, composite: true, wantCalls: 0},
		{name: "limit_2_composite", limit: 2, composite: true, wantCalls: 0},
		{name: "nil_limit_unchanged", limit: -1, wantCalls: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			eps := runAheadWorkers(t, func(w http.ResponseWriter, _ *http.Request) {
				calls.Add(1)
				_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
			})
			var found bool
			eps, _, found = strings.Cut(eps, "  - name: decode")
			require.True(t, found)
			url, stop, obs := startRunAheadRouter(t, eps, 8, tc.limit, false, replayOptions{
				composite:     tc.composite,
				noEndpointTTL: "100ms",
			})
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			err := <-submitCompletion(ctx, t, url, "no-decode")
			require.NoError(t, stop())
			require.ErrorContains(t, err, "returned 503:")
			require.Equal(t, tc.wantCalls, calls.Load())
			require.Zero(t, obs.held())
			if tc.limit >= 0 {
				obs.mu.Lock()
				defer obs.mu.Unlock()
				require.Zero(t, obs.peak)
				require.Zero(t, obs.ahead)
			}
		})
	}
}

type replayOptions struct {
	force, probe, prefixAdmitter, composite bool
	noEndpointTTL                           string
}
type forwardProbe struct{ *observedDetector }

func (*forwardProbe) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{fwkrh.ConditionalDecodeHandledAttributeKey: fwkrh.ConditionalDecodeForward}
}

func (*forwardProbe) PreRequest(_ context.Context, r *fwksched.InferenceRequest, _ *fwksched.SchedulingResult) error {
	if routing.IsConditionalDecode(r.Headers) {
		fwkrh.PutConditionalDecodeDecision(r, fwkrh.ConditionalDecodeForward)
		if decision, _ := r.GetAttribute(fwkrh.ConditionalDecodeHandledAttributeKey); decision != fwkrh.ConditionalDecodeForward {
			return fmt.Errorf("conditional probe decision = %v", decision)
		}
	}
	return nil
}

func TestRunAhead_DecodeFallback(t *testing.T) {
	for _, tc := range []struct {
		name       string
		status     int
		wantForced int
	}{
		{"forward_204", 204, 0}, {"forward_412", 412, 0}, {"force_stream", 0, 1}, {"forced_probe_miss", 204, 2},
	} {
		for _, mode := range []struct {
			name              string
			limit, admissions int
		}{{"nil", -1, 3}, {"zero", 0, 1}, {"two", 2, 1}} {
			t.Run(tc.name+"_"+mode.name, func(t *testing.T) {
				var prefill, decode, forced atomic.Int32
				eps := runAheadWorkers(t, func(w http.ResponseWriter, _ *http.Request) {
					prefill.Add(1)
					_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
				}, func(w http.ResponseWriter, r *http.Request) {
					var body struct {
						Stream bool `json:"stream"`
					}
					if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
						t.Error(err)
					}
					if body.Stream {
						forced.Add(1)
					}
					if decode.Add(1) == 1 {
						if tc.status != 0 {
							w.WriteHeader(tc.status)
							return
						}
						w.Header().Set("Content-Type", "text/event-stream")
						_, _ = io.WriteString(w, "data: bad-json\n\n")
						return
					}
					reply := `{"id":"cmpl-1","object":"text_completion","model":"m","choices":[{"index":0,"text":"OK","finish_reason":"stop"}]}`
					if body.Stream {
						w.Header().Set("Content-Type", "text/event-stream")
						_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", reply)
						return
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, reply)
				})
				url, stop, d := startRunAheadRouter(t, eps, 8, mode.limit, false, replayOptions{force: tc.wantForced > 0, probe: tc.status != 0})
				ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
				defer cancel()
				err := <-submitCompletion(ctx, t, url, "replay")
				require.NoError(t, stop())
				require.NoError(t, err)
				require.EqualValues(t, 1, prefill.Load())
				require.EqualValues(t, 2, decode.Load())
				require.EqualValues(t, tc.wantForced, forced.Load())
				require.Zero(t, d.held())
				d.mu.Lock()
				defer d.mu.Unlock()
				require.Equal(t, mode.admissions, d.admitted["replay"])
			})
		}
	}
}

func TestRunAhead_WithoutStageHolds(t *testing.T) {
	t.Run("limit_0", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		var prefillArrived atomic.Int32
		allHeld := make(chan struct{})
		releasePrefill := make(chan struct{})
		eps := runAheadWorkers(t, func(w http.ResponseWriter, _ *http.Request) {
			if prefillArrived.Add(1) == 8 {
				close(allHeld)
			}
			select {
			case <-releasePrefill:
			case <-ctx.Done():
				return
			}
			_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
		})
		url, stop, observed := startRunAheadRouter(t, eps, 8, 0, false)
		defer func() { cancel(); require.NoError(t, stop()) }()
		done := make([]<-chan error, 8)
		for i := range done {
			done[i] = submitCompletion(ctx, t, url, fmt.Sprintf("lim0-%d", i))
		}
		select {
		case <-allHeld:
		case <-ctx.Done():
			t.Fatalf("only %d/8 requests reached prefill: %v", prefillArrived.Load(), ctx.Err())
		}
		decodeCtx := fwkfc.WithSaturationStage(ctx, fwkfc.SaturationStageDecode)
		require.Equal(t, 8, observed.held())
		require.InDelta(t, 1.0, observed.decodeSaturation(decodeCtx), 1e-9)
		require.Zero(t, observed.decodeSaturation(fwkfc.WithoutStageHolds(decodeCtx)))

		close(releasePrefill)
		for _, ch := range done {
			require.NoError(t, <-ch)
		}
		require.Zero(t, observed.held())
		require.Zero(t, observed.decodeSaturation(decodeCtx))
		require.Zero(t, observed.decodeSaturation(fwkfc.WithoutStageHolds(decodeCtx)))
		observed.mu.Lock()
		defer observed.mu.Unlock()
		require.Len(t, observed.admitted, 8)
		for id, n := range observed.admitted {
			require.Equal(t, 1, n, id)
		}
	})

	t.Run("limit_2", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		var prefillSeq, decodeArrived atomic.Int32
		phase1Prefill := make(chan struct{}, 2)
		phase2Prefill := make(chan struct{}, 2)
		sixDecoding := make(chan struct{})
		eightDecoding := make(chan struct{})
		releasePrefill1 := make(chan struct{})
		releasePrefill2 := make(chan struct{})
		releaseDecode := make(chan struct{})
		eps := runAheadWorkers(t, func(w http.ResponseWriter, _ *http.Request) {
			switch seq := prefillSeq.Add(1); {
			case seq <= 6:
			case seq <= 8:
				phase1Prefill <- struct{}{}
				select {
				case <-releasePrefill1:
				case <-ctx.Done():
					return
				}
			default:
				phase2Prefill <- struct{}{}
				select {
				case <-releasePrefill2:
				case <-ctx.Done():
					return
				}
			}
			_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
		}, func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			switch n := decodeArrived.Add(1); n {
			case 6:
				close(sixDecoding)
			case 8:
				close(eightDecoding)
			}
			select {
			case <-releaseDecode:
			case <-ctx.Done():
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"cmpl-1","object":"text_completion","model":"m","choices":[{"index":0,"text":"OK","finish_reason":"stop"}]}`)
		})
		url, stop, observed := startRunAheadRouter(t, eps, 10, 2, false)
		defer func() { cancel(); require.NoError(t, stop()) }()
		done := make([]<-chan error, 10)
		for i := range 8 {
			done[i] = submitCompletion(ctx, t, url, fmt.Sprintf("lim2-%d", i))
		}
		select {
		case <-sixDecoding:
		case <-ctx.Done():
			t.Fatalf("only %d/6 requests entered decode: %v", decodeArrived.Load(), ctx.Err())
		}
		for range 2 {
			select {
			case <-phase1Prefill:
			case <-ctx.Done():
				t.Fatalf("waiting for phase 1 prefill holds: %v", ctx.Err())
			}
		}
		decodeCtx := fwkfc.WithSaturationStage(ctx, fwkfc.SaturationStageDecode)
		require.Equal(t, 2, observed.held())
		require.InDelta(t, 0.8, observed.decodeSaturation(decodeCtx), 1e-9)
		require.InDelta(t, 0.75, observed.decodeSaturation(fwkfc.WithoutStageHolds(decodeCtx)), 1e-9)

		close(releasePrefill1)
		select {
		case <-eightDecoding:
		case <-ctx.Done():
			t.Fatalf("only %d/8 requests entered decode: %v", decodeArrived.Load(), ctx.Err())
		}
		for i := 8; i < 10; i++ {
			done[i] = submitCompletion(ctx, t, url, fmt.Sprintf("lim2-%d", i))
		}
		for range 2 {
			select {
			case <-phase2Prefill:
			case <-ctx.Done():
				t.Fatalf("waiting for phase 2 prefill holds: %v", ctx.Err())
			}
		}
		require.Equal(t, 2, observed.held())
		require.InDelta(t, 1.0, observed.decodeSaturation(decodeCtx), 1e-9)
		require.InDelta(t, 1.0, observed.decodeSaturation(fwkfc.WithoutStageHolds(decodeCtx)), 1e-9)

		close(releaseDecode)
		close(releasePrefill2)
		for _, ch := range done {
			require.NoError(t, <-ch)
		}
		require.Zero(t, observed.held())
		require.Zero(t, observed.decodeSaturation(decodeCtx))
		require.Zero(t, observed.decodeSaturation(fwkfc.WithoutStageHolds(decodeCtx)))
		observed.mu.Lock()
		defer observed.mu.Unlock()
		require.Len(t, observed.admitted, 10)
		for id, n := range observed.admitted {
			require.Equal(t, 1, n, id)
		}
	})

	t.Run("limit_2_prefix_admitter", func(t *testing.T) {
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		var prefillSeq, decodeArrived atomic.Int32
		prefill9Arrived := make(chan struct{})
		prefill10Arrived := make(chan struct{})
		eightDecoding := make(chan struct{})
		ninthDecode := make(chan struct{})
		releasePrefill9 := make(chan struct{})
		releasePrefill10 := make(chan struct{})
		releaseDecode := make(chan struct{})
		eps := runAheadWorkers(t, func(w http.ResponseWriter, r *http.Request) {
			switch prefillSeq.Add(1) {
			case 9:
				close(prefill9Arrived)
				select {
				case <-releasePrefill9:
				case <-ctx.Done():
					return
				}
			case 10:
				close(prefill10Arrived)
				select {
				case <-releasePrefill10:
				case <-ctx.Done():
					return
				}
			}
			_, _ = io.WriteString(w, `{"kv_transfer_params":{"remote_block_ids":[1]}}`)
		}, func(w http.ResponseWriter, r *http.Request) {
			_, _ = io.Copy(io.Discard, r.Body)
			switch decodeArrived.Add(1) {
			case 8:
				close(eightDecoding)
			case 9:
				close(ninthDecode)
			}
			select {
			case <-releaseDecode:
			case <-ctx.Done():
				return
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"cmpl-1","object":"text_completion","model":"m","choices":[{"index":0,"text":"OK","finish_reason":"stop"}]}`)
		})
		url, stop, observed := startRunAheadRouter(t, eps, 10, 2, false, replayOptions{prefixAdmitter: true})
		defer func() { cancel(); require.NoError(t, stop()) }()
		done := make([]<-chan error, 10)
		for i := range 8 {
			done[i] = submitCompletion(ctx, t, url, fmt.Sprintf("lim2-busy-%d", i))
		}
		select {
		case <-eightDecoding:
		case <-ctx.Done():
			t.Fatalf("only %d/8 requests entered decode: %v", decodeArrived.Load(), ctx.Err())
		}
		done[8] = submitCompletionWithPrompt(ctx, t, url, "lim2-cold-8", strings.Repeat("cold distinct prefix ", 256))
		select {
		case <-prefill9Arrived:
		case err := <-done[8]:
			t.Fatalf("cold prefill 9 denied: %v", err)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
		done[9] = submitCompletion(ctx, t, url, "lim2-small-9")
		select {
		case <-prefill10Arrived:
		case err := <-done[9]:
			t.Fatalf("small prefill 10 denied: %v", err)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
		decodeCtx := fwkfc.WithSaturationStage(ctx, fwkfc.SaturationStageDecode)
		require.Equal(t, 2, observed.held())
		require.InDelta(t, 1.0, observed.decodeSaturation(decodeCtx), 1e-9)
		require.InDelta(t, 1.0, observed.decodeSaturation(fwkfc.WithoutStageHolds(decodeCtx)), 1e-9)

		close(releasePrefill9)
		select {
		case <-ninthDecode:
		case err := <-done[8]:
			t.Fatalf("cold continuation 9 denied before decode: %v", err)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}

		close(releasePrefill10)
		close(releaseDecode)
		for _, ch := range done {
			require.NoError(t, <-ch)
		}
		require.Zero(t, observed.held())
		require.Zero(t, observed.decodeSaturation(decodeCtx))
		require.Zero(t, observed.decodeSaturation(fwkfc.WithoutStageHolds(decodeCtx)))
		observed.mu.Lock()
		defer observed.mu.Unlock()
		require.Len(t, observed.admitted, 10)
		for id, n := range observed.admitted {
			require.Equal(t, 1, n, id)
		}
	})
}
