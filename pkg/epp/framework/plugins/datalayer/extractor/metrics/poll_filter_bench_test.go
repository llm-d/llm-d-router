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

package metrics_test

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sync/atomic"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
)

// benchWarmupPolls moves connection set-up and first-poll costs out of the timed window.
const benchWarmupPolls = 10

// benchCountingWriter counts the response bytes the server writes.
type benchCountingWriter struct {
	http.ResponseWriter
	n *atomic.Int64
}

func (w benchCountingWriter) Write(p []byte) (int, error) {
	w.n.Add(int64(len(p)))
	return w.ResponseWriter.Write(p)
}

// Bucket layouts copied from the engines: vLLM's latency and token-count histograms.
var (
	benchLatencyBuckets = []float64{0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1, 2.5, 5, 7.5, 10, 20, 40, 80, 160, 640, 2560}
	benchLengthBuckets  = []float64{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 32768, 65536, 131072}
)

// benchRegistry builds a registry shaped like an engine's /metrics: gauges, counters and
// histograms, each labelled with engine and model_name. Names listed in gauges, counters and
// histograms are registered with realistic values.
func benchRegistry(b *testing.B, gauges, counters []string, latency, length []string) *prometheus.Registry {
	b.Helper()
	reg := prometheus.NewRegistry()
	labels := prometheus.Labels{"engine": "0", "model_name": "meta-llama/Llama-3.1-8B-Instruct"}
	keys := []string{"engine", "model_name"}
	for _, n := range gauges {
		g := prometheus.NewGaugeVec(prometheus.GaugeOpts{Name: n}, keys)
		g.With(labels).Set(3)
		reg.MustRegister(g)
	}
	for _, n := range counters {
		c := prometheus.NewCounterVec(prometheus.CounterOpts{Name: n}, keys)
		c.With(labels).Add(12345)
		reg.MustRegister(c)
	}
	for i, n := range append(append([]string{}, latency...), length...) {
		buckets := benchLatencyBuckets
		if i >= len(latency) {
			buckets = benchLengthBuckets
		}
		h := prometheus.NewHistogramVec(prometheus.HistogramOpts{Name: n, Buckets: buckets}, keys)
		o := h.With(labels)
		for _, v := range buckets {
			o.Observe(v / 2)
		}
		reg.MustRegister(h)
	}
	return reg
}

// BenchmarkMetricsPollFilter measures one metrics poll with extraction for one endpoint, with
// filterByQueryParam off and on, against a real client_golang promhttp handler.
//
// Accounting: one operation is one HTTPDataSource.Dispatch, the call the collector makes per
// tick. It covers building the request, the loopback HTTP round trip, the server rendering its
// registry through promhttp (which applies name[] itself), parsing the text exposition and
// running the core extractor. "resp-B/op" is the body the server wrote per operation, counted
// by wrapping the handler, with response compression disabled so it is the uncompressed
// exposition size an engine reports. The benchmark fails if any poll triggers the unfiltered retry, so
// the filtered rows never include two requests per operation.
//
// The registries hold engine-sized sets of families: the vLLM one reaches about 40 KB
// unfiltered across 39 families, the SGLang one is smaller. Values are static, so the
// server-side cost is rendering and not metric updates.
//
// The vllm-ignoring rows model vLLM builds that ignore name[] (vllm-project/vllm#53140): the
// warm-up polls detect it, so each measured "on" poll is one unfiltered request, the same as
// "off", and the benchmark fails if any is filtered. Loopback hides network transfer time, so
// ns/op understates the saving on a real network; resp-B/op is the transport-independent
// figure. Allocation counts are process-wide and include the server.
func BenchmarkMetricsPollFilter(b *testing.B) {
	vllmGauges := []string{
		"vllm:num_requests_waiting", "vllm:num_requests_running", "vllm:kv_cache_usage_perc",
		"vllm:lora_requests_info", "vllm:cache_config_info", "vllm:kv_offload_config_info",
		"vllm:num_preemptions_total_gauge", "vllm:prefix_cache_hit_rate", "vllm:cpu_cache_usage_perc",
		"vllm:gpu_cache_usage_perc", "vllm:engine_sleep_state", "vllm:spec_decode_accept_rate",
	}
	vllmCounters := []string{
		"vllm:kv_offload_total_bytes_total", "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
		"vllm:num_preemptions_total", "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
		"vllm:request_success_total", "vllm:corrupted_requests_total", "vllm:external_prefix_cache_hits_total",
		"vllm:external_prefix_cache_queries_total", "vllm:spec_decode_num_drafts_total",
		"vllm:spec_decode_num_draft_tokens_total", "vllm:spec_decode_num_accepted_tokens_total",
	}
	vllmLatency := []string{
		"vllm:time_to_first_token_seconds", "vllm:inter_token_latency_seconds",
		"vllm:request_time_per_output_token_seconds", "vllm:e2e_request_latency_seconds",
		"vllm:request_queue_time_seconds", "vllm:request_inference_time_seconds",
		"vllm:request_prefill_time_seconds", "vllm:request_decode_time_seconds",
	}
	vllmLength := []string{
		"vllm:iteration_tokens_total", "vllm:request_prompt_tokens", "vllm:request_generation_tokens",
		"vllm:request_max_num_generation_tokens", "vllm:request_params_n", "vllm:request_params_max_tokens",
	}
	sglangGauges := []string{
		"sglang:num_queue_reqs", "sglang:num_running_reqs", "sglang:token_usage", "sglang:page_size",
		"sglang:num_pages", "sglang:hicache_host_total_tokens", "sglang:gen_throughput",
		"sglang:cache_hit_rate", "sglang:num_used_tokens", "sglang:utilization",
	}
	sglangCounters := []string{"sglang:prompt_tokens_total", "sglang:generation_tokens_total", "sglang:num_requests_total"}
	sglangLatency := []string{
		"sglang:time_to_first_token_seconds", "sglang:inter_token_latency_seconds",
		"sglang:e2e_request_latency_seconds", "sglang:queue_time_seconds",
	}

	vllmReg := benchRegistry(b, vllmGauges, vllmCounters, vllmLatency, vllmLength)
	engines := []struct {
		name, engine string
		reg          *prometheus.Registry
		// ignoresNames serves the full body whatever name[] asks for.
		ignoresNames bool
	}{
		{"vllm", "vllm", vllmReg, false},
		{"vllm-ignoring", "vllm", vllmReg, true},
		{"sglang", "sglang", benchRegistry(b, sglangGauges, sglangCounters, sglangLatency, nil), false},
	}
	filters := []struct {
		name, sourceParams string
		filtered           bool
	}{
		{"off", `{"filterByQueryParam":false}`, false},
		{"on", `{}`, true},
	}
	for _, e := range engines {
		for _, f := range filters {
			b.Run(fmt.Sprintf("engine=%s/filter=%s", e.name, f.name), func(b *testing.B) {
				var written, requests, filtered atomic.Int64
				h := promhttp.HandlerFor(e.reg, promhttp.HandlerOpts{DisableCompression: true})
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					requests.Add(1)
					if r.URL.Query().Has("name[]") {
						filtered.Add(1)
					}
					if e.ignoresNames {
						r.URL.RawQuery = ""
					}
					h.ServeHTTP(benchCountingWriter{w, &written}, r)
				}))
				b.Cleanup(srv.Close)
				u, err := url.Parse(srv.URL)
				require.NoError(b, err)

				src, _ := newPipeline(b, f.sourceParams, "")
				ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
					MetricsHost: u.Host,
					Labels:      map[string]string{metrics.DefaultEngineTypeLabelKey: e.engine},
				}, nil)
				ctx := context.Background()
				for range benchWarmupPolls {
					require.NoError(b, src.Dispatch(ctx, ep))
				}
				wantFiltered := int64(0)
				switch {
				case f.filtered && e.ignoresNames:
					// The first poll detects the ignored filter; the memo skips it afterwards.
					wantFiltered = 1
				case f.filtered:
					wantFiltered = benchWarmupPolls
				}
				require.Equal(b, int64(benchWarmupPolls), requests.Load(), "warm-up requests")
				require.Equal(b, wantFiltered, filtered.Load(), "warm-up filtered requests")
				m := ep.GetMetrics()
				require.NotZero(b, m.WaitingQueueSize, "extracted queue")
				require.NotZero(b, m.RunningRequestsSize, "extracted running")
				require.NotZero(b, m.KVCacheUsagePercent, "extracted KV usage")
				written.Store(0)
				requests.Store(0)
				filtered.Store(0)

				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					if err := src.Dispatch(ctx, ep); err != nil {
						b.Fatal(err)
					}
				}
				b.StopTimer()
				if got := requests.Load(); got != int64(b.N) {
					b.Fatalf("%d requests for %d polls: the unfiltered retry ran", got, b.N)
				}
				// A server that ignores name[] is detected during warm-up, so measured polls go unfiltered.
				wantFiltered = 0
				if f.filtered && !e.ignoresNames {
					wantFiltered = int64(b.N)
				}
				if got := filtered.Load(); got != wantFiltered {
					b.Fatalf("%d filtered requests for %d polls, want %d", got, b.N, wantFiltered)
				}
				b.ReportMetric(float64(written.Load())/float64(b.N), "resp-B/op")
			})
		}
	}
}
