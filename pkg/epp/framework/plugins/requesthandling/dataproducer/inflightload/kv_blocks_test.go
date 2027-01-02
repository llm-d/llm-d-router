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

package inflightload

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// kvPrompt returns length token ids: the first shared of them depend on group only, the rest on id.
func kvPrompt(group, id, shared, length int) []uint32 {
	ids := make([]uint32, length)
	for i := range ids {
		if i < shared {
			ids[i] = uint32(1000 + group)
		} else {
			ids[i] = uint32(5000 + id)
		}
	}
	return ids
}

func kvRequest(id string, prompts ...[]uint32) *fwksched.InferenceRequest {
	tokenized := &fwkrequest.TokenizedRequest{}
	for _, p := range prompts {
		tokenized.Prompts = append(tokenized.Prompts, fwkrequest.PromptTokens{TokenIDs: p})
	}
	return &fwksched.InferenceRequest{
		RequestID:   id,
		TargetModel: "m",
		Body:        &fwkrequest.InferenceRequestBody{TokenizedRequest: tokenized},
	}
}

// withChoices makes r a chat completion with n choices.
func withChoices(r *fwksched.InferenceRequest, n int) *fwksched.InferenceRequest {
	r.Headers = map[string]string{":path": "/v1/chat/completions"}
	r.Body.Payload = fwkrequest.PayloadMap{"n": float64(n)}
	return r
}

// withScale makes the token ids of r estimates that stand for scale engine tokens each.
func withScale(r *fwksched.InferenceRequest, scale float64) *fwksched.InferenceRequest {
	r.Body.TokenizedRequest.PromptTokenScale = scale
	return r
}

func TestKVBlocksRequest(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name        string
		blockSize   int
		request     *fwksched.InferenceRequest
		recomputed  bool
		output      int64
		wantShared  []int64 // blocks per prompt
		wantPrivate int64
	}{
		{name: "the_chunk_of_the_last_prompt_token_is_private", blockSize: 64, request: kvRequest("r", kvPrompt(0, 0, 0, 128)), wantShared: []int64{1}, wantPrivate: 1},
		{name: "a_partial_block_holds_the_first_output_tokens", blockSize: 64, request: kvRequest("r", kvPrompt(0, 0, 0, 160)), output: 32, wantShared: []int64{2}, wantPrivate: 1},
		{name: "one_token_more_takes_a_block_more", blockSize: 64, request: kvRequest("r", kvPrompt(0, 0, 0, 160)), output: 33, wantShared: []int64{2}, wantPrivate: 2},
		{name: "a_prompt_shorter_than_a_block", blockSize: 64, request: kvRequest("r", kvPrompt(0, 0, 0, 3)), output: 1, wantShared: []int64{0}, wantPrivate: 1},
		{name: "one_hash_covers_four_16_token_blocks", blockSize: 16, request: kvRequest("r", kvPrompt(0, 0, 0, 17600)), output: 512, wantShared: []int64{1096}, wantPrivate: 36},
		{name: "one_hash_covers_64_one_token_pages", blockSize: 1, request: kvRequest("r", kvPrompt(0, 0, 0, 200)), output: 10, wantShared: []int64{192}, wantPrivate: 18},
		{name: "a_block_larger_than_the_minimum", blockSize: 128, request: kvRequest("r", kvPrompt(0, 0, 0, 300)), output: 10, wantShared: []int64{2}, wantPrivate: 1},
		{name: "a_block_that_does_not_divide_the_minimum", blockSize: 48, request: kvRequest("r", kvPrompt(0, 0, 0, 200)), wantShared: []int64{4}, wantPrivate: 1},
		{name: "a_recomputed_prompt_shares_nothing", blockSize: 16, request: kvRequest("r", kvPrompt(0, 0, 0, 17600)), recomputed: true, wantShared: []int64{0}, wantPrivate: 1100},
		{name: "a_request_without_a_tokenized_prompt_holds_its_output", blockSize: 16, request: kvRequest("r"), output: 17, wantPrivate: 2},
		{name: "estimated_token_ids_count_by_their_scale", blockSize: 16, request: withScale(kvRequest("r", kvPrompt(0, 0, 0, 17600)), 0.5), output: 16, wantShared: []int64{548}, wantPrivate: 3},
		{name: "each_choice_holds_its_tail_and_its_share_of_the_output", blockSize: 64, request: withChoices(kvRequest("r", kvPrompt(0, 0, 0, 160)), 3), output: 96, wantShared: []int64{2}, wantPrivate: 3},
		{name: "the_output_of_a_choice_rounds_up", blockSize: 64, request: withChoices(kvRequest("r", kvPrompt(0, 0, 0, 160)), 3), output: 97, wantShared: []int64{2}, wantPrivate: 6},
		{name: "more_choices_than_the_estimator_counts", blockSize: 16, request: withChoices(kvRequest("r", kvPrompt(0, 0, 0, 16)), 2*maxEstimatedChoices), wantShared: []int64{0}, wantPrivate: maxEstimatedChoices},
		{name: "each_prompt_of_a_batch_rounds_up_on_its_own", blockSize: 64, request: kvRequest("r", kvPrompt(0, 0, 0, 160), kvPrompt(0, 1, 0, 100)), output: 60, wantShared: []int64{2, 1}, wantPrivate: 3},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			r := newKVBlocksRequest(t.Context(), tc.request, tc.blockSize, tc.recomputed)
			var shared []int64
			for _, prompt := range r.shared {
				shared = append(shared, int64(len(prompt))*r.chunkTokens/int64(tc.blockSize))
			}
			require.Equal(t, tc.wantShared, shared)
			r.output.Store(tc.output)
			require.Equal(t, tc.wantPrivate, r.private())
		})
	}
}

// kvBlocksBed is a producer with kvBlocks set and the registry its metric is read from.
type kvBlocksBed struct {
	p        *InFlightLoadProducer
	registry *prometheus.Registry
}

func newKVBlocksBed(t *testing.T, params string) *kvBlocksBed {
	t.Helper()
	registry := prometheus.NewRegistry()
	plugin, err := InFlightLoadProducerFactory("load", fwkplugin.StrictDecoder(json.RawMessage(params)),
		fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(registry)))
	require.NoError(t, err)
	return &kvBlocksBed{p: plugin.(*InFlightLoadProducer), registry: registry}
}

// pod adds an endpoint to the pool.
func (b *kvBlocksBed) pod(t *testing.T, name string, metrics *datalayer.Metrics, labels map[string]string) datalayer.Endpoint {
	t.Helper()
	ep := datalayer.NewEndpoint(&datalayer.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: name}, Labels: labels}, metrics)
	require.NoError(t, b.p.Extract(t.Context(), datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))
	return ep
}

// start dispatches r to ep under profile; the primary profile is "default".
func (b *kvBlocksBed) start(t *testing.T, r *fwksched.InferenceRequest, ep datalayer.Endpoint, profile string) {
	t.Helper()
	r.SchedulingResult = &fwksched.SchedulingResult{PrimaryProfileName: "default", ProfileResults: map[string]*fwksched.ProfileRunResult{
		profile: {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())}},
	}}
	require.NoError(t, b.p.PreRequest(t.Context(), r, r.SchedulingResult))
}

// blocks returns llm_d_epp_inflight_kv_blocks of an endpoint, and false when it has no such series.
func (b *kvBlocksBed) blocks(t *testing.T, endpoint, source string) (float64, bool) {
	t.Helper()
	families, err := b.registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() != "llm_d_epp_inflight_kv_blocks" {
			continue
		}
		for _, metric := range family.GetMetric() {
			labels := map[string]string{}
			for _, l := range metric.GetLabel() {
				labels[l.GetName()] = l.GetValue()
			}
			if labels["endpoint_name"] == endpoint && labels["source"] == source {
				require.Equal(t, "default", labels["namespace"])
				require.Equal(t, "load", labels["producer_name"])
				return metric.GetGauge().GetValue(), true
			}
		}
	}
	return 0, false
}

func (b *kvBlocksBed) requireBlocks(t *testing.T, endpoint string, want float64) {
	t.Helper()
	got, ok := b.blocks(t, endpoint, "router")
	require.True(t, ok, "endpoint %s has no series", endpoint)
	require.Equal(t, want, got)
}

func vllm16() *datalayer.Metrics { return &datalayer.Metrics{CacheBlockSize: 16, CacheNumBlocks: 5120} }

// Two requests share a 16,000-token prefix. Its blocks count once, until the second of the
// requests ends, whichever that is.
func TestInFlightLoadProducer_KVBlocksCountsSharedBlocksUntilTheLastRequestEnds(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ name, first, last string }{
		{name: "the_earlier_request_ends_first", first: "a", last: "b"},
		{name: "the_later_request_ends_first", first: "b", last: "a"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			bed := newKVBlocksBed(t, `{"kvBlocks":true}`)
			ep := bed.pod(t, "e", vllm16(), nil)
			bed.requireBlocks(t, "e", 0)
			requests := map[string]*fwksched.InferenceRequest{
				"a": kvRequest("a", kvPrompt(1, 1, 16000, 17600)),
				"b": kvRequest("b", kvPrompt(1, 2, 16000, 17600)),
			}
			bed.start(t, requests["a"], ep, "default")
			bed.requireBlocks(t, "e", 1100)
			bed.start(t, requests["b"], ep, "default")
			bed.requireBlocks(t, "e", 1100+100)
			bed.p.ResponseBody(t.Context(), requests[tc.first], &fwkrh.Response{EndOfStream: true}, nil)
			bed.requireBlocks(t, "e", 1100)
			bed.p.ResponseBody(t.Context(), requests[tc.last], &fwkrh.Response{EndOfStream: true}, nil)
			bed.requireBlocks(t, "e", 0)
		})
	}
}

func TestInFlightLoadProducer_KVBlocksGrowWithTheStreamedOutput(t *testing.T) {
	t.Parallel()
	bed := newKVBlocksBed(t, `{"kvBlocks":true}`)
	ep := bed.pod(t, "e", vllm16(), nil)
	r := withChoices(kvRequest("r", kvPrompt(0, 0, 0, 17600)), 2)
	bed.start(t, r, ep, "default")
	// The prompt is 1,096 shared blocks, and each choice holds the last 64 tokens in 4 of its own.
	bed.requireBlocks(t, "e", 1096+2*4)
	// 32 events are 16 tokens for each choice.
	bed.p.ResponseBody(t.Context(), r, &fwkrh.Response{StartOfStream: true, StreamedEvents: 32}, nil)
	bed.requireBlocks(t, "e", 1096+2*5)
	// Reported usage takes precedence over the event count.
	bed.p.ResponseBody(t.Context(), r, &fwkrh.Response{StreamedEvents: 40, Usage: fwkrequest.Usage{CompletionTokens: 34}}, nil)
	bed.requireBlocks(t, "e", 1096+2*6)
	state, err := bed.p.DumpState()
	require.NoError(t, err)
	require.Contains(t, string(state), `"kvBlocks":1108`)
	bed.p.ResponseBody(t.Context(), r, &fwkrh.Response{EndOfStream: true, Usage: fwkrequest.Usage{CompletionTokens: 64}}, nil)
	bed.requireBlocks(t, "e", 0)
}

// Two prompts of one request share a 16,000-token prefix, which the engine stores once.
func TestInFlightLoadProducer_KVBlocksCountsAPrefixSharedInABatchOnce(t *testing.T) {
	t.Parallel()
	bed := newKVBlocksBed(t, `{"kvBlocks":true}`)
	ep := bed.pod(t, "e", vllm16(), nil)
	bed.start(t, kvRequest("r", kvPrompt(1, 1, 16000, 16001), kvPrompt(1, 2, 16000, 16001)), ep, "default")
	bed.requireBlocks(t, "e", 1000+2)
}

// vLLM computes the whole prompt of a request with prompt logprobs, in blocks of its own, although
// a running request holds the same prompt.
func TestInFlightLoadProducer_KVBlocksOfAPromptTheEngineRecomputes(t *testing.T) {
	t.Parallel()
	bed := newKVBlocksBed(t, `{"kvBlocks":true}`)
	prompt := kvPrompt(0, 0, 0, 17600)
	withLogprobs := func(id string) *fwksched.InferenceRequest {
		r := kvRequest(id, prompt)
		r.Body.Completions = &fwkrequest.CompletionsRequest{}
		r.Body.Payload = fwkrequest.PayloadMap{"prompt_logprobs": 1}
		return r
	}
	for _, tc := range []struct {
		engine string
		want   float64
	}{
		{engine: "vllm", want: 2 * 1100},
		{engine: "sglang", want: 1100 + 4},
	} {
		ep := bed.pod(t, tc.engine, vllm16(), map[string]string{fwkplugins.EngineTypeLabelKey: tc.engine})
		bed.start(t, kvRequest("first-on-"+tc.engine, prompt), ep, "default")
		bed.start(t, withLogprobs("second-on-"+tc.engine), ep, "default")
		bed.requireBlocks(t, tc.engine, tc.want)
	}
}

func TestInFlightLoadProducer_KVBlocksRedispatch(t *testing.T) {
	t.Parallel()
	bed := newKVBlocksBed(t, `{"kvBlocks":true}`)
	first, second := bed.pod(t, "first", vllm16(), nil), bed.pod(t, "second", &datalayer.Metrics{CacheBlockSize: 128, CacheNumBlocks: 640}, nil)
	r := kvRequest("r", kvPrompt(0, 0, 0, 17600))
	bed.start(t, r, first, "default")
	bed.start(t, r, first, "default")
	bed.requireBlocks(t, "first", 1100)
	// The request keeps its blocks on the first endpoint until it ends. The second endpoint counts
	// it in blocks of 128 tokens.
	bed.start(t, r, second, "default")
	bed.requireBlocks(t, "first", 1100)
	bed.requireBlocks(t, "second", 138)
	bed.p.ResponseBody(t.Context(), r, &fwkrh.Response{EndOfStream: true}, nil)
	bed.requireBlocks(t, "first", 0)
	bed.requireBlocks(t, "second", 0)
}

func TestInFlightLoadProducer_KVBlocksUntrackedRequests(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name       string
		params     string
		metrics    *datalayer.Metrics
		role       string
		profile    string
		wantSeries bool
	}{
		{name: "disabled", params: `{}`, metrics: vllm16(), profile: "default"},
		{name: "endpoint_without_a_block_size", params: `{"kvBlocks":true}`, metrics: &datalayer.Metrics{CacheNumBlocks: 5120}, profile: "default"},
		{name: "prefill_endpoint", params: `{"kvBlocks":true}`, metrics: vllm16(), role: bylabel.RolePrefill, profile: "default", wantSeries: true},
		{name: "secondary_profile", params: `{"kvBlocks":true}`, metrics: vllm16(), profile: "prefill", wantSeries: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			bed := newKVBlocksBed(t, tc.params)
			ep := bed.pod(t, "e", tc.metrics, map[string]string{bylabel.RoleLabel: tc.role})
			r := kvRequest("r", kvPrompt(0, 0, 0, 17600))
			bed.start(t, r, ep, tc.profile)
			require.EqualValues(t, 1, bed.p.GetRequests("default/e"))
			got, ok := bed.blocks(t, "e", "router")
			require.Equal(t, tc.wantSeries, ok)
			require.Zero(t, got)
			_, err := fwkplugin.ReadPluginStateKey[*kvBlocksEntry](bed.p.PluginState, "r", kvBlocksKey("default/e"))
			require.Error(t, err)
		})
	}
}

// The engine's usage counts when the latest scrape reported it.
func TestInFlightLoadProducer_KVBlocksReportsTheEngineUsage(t *testing.T) {
	t.Parallel()
	scrape := time.Now()
	samples := datalayer.NewScalarSampleUpdate(nil, "test", scrape, 0)
	samples.Observe(datalayer.ScalarFieldKVCacheUsagePercent, 0.2501)
	usage := samples.Result()
	tests := []struct {
		name       string
		metrics    *datalayer.Metrics
		want       float64
		wantSeries bool
	}{
		{name: "usage_in_the_latest_scrape", metrics: &datalayer.Metrics{CacheBlockSize: 16, CacheNumBlocks: 5120, UpdateTime: scrape, ScalarSamples: usage}, want: 1281, wantSeries: true},
		{name: "usage_missing_from_the_latest_scrape", metrics: &datalayer.Metrics{CacheBlockSize: 16, CacheNumBlocks: 5120, UpdateTime: scrape.Add(time.Second), ScalarSamples: usage}},
		{name: "usage_never_scraped", metrics: &datalayer.Metrics{CacheBlockSize: 16, CacheNumBlocks: 5120}},
		{name: "no_block_count", metrics: &datalayer.Metrics{CacheBlockSize: 16, UpdateTime: scrape, ScalarSamples: usage}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			bed := newKVBlocksBed(t, `{"kvBlocks":true}`)
			bed.pod(t, "e", tc.metrics, nil)
			got, ok := bed.blocks(t, "e", "engine")
			require.Equal(t, tc.wantSeries, ok)
			require.Equal(t, tc.want, got)
			bed.requireBlocks(t, "e", 0)
		})
	}
}

// A pod that returns under the same name starts empty, and the old pod's request does not take
// blocks from it when it ends. The other pods keep their counts.
func TestInFlightLoadProducer_KVBlocksOfAReplacedPod(t *testing.T) {
	t.Parallel()
	bed := newKVBlocksBed(t, `{"kvBlocks":true}`)
	ep := bed.pod(t, "e", vllm16(), nil)
	r := kvRequest("r", kvPrompt(0, 0, 0, 17600))
	bed.start(t, r, ep, "default")
	bed.requireBlocks(t, "e", 1100)
	bed.start(t, kvRequest("elsewhere", kvPrompt(0, 0, 0, 64)), bed.pod(t, "other", vllm16(), nil), "default")
	require.NoError(t, bed.p.Extract(t.Context(), datalayer.EndpointEvent{Type: datalayer.EventDelete, Endpoint: ep}))
	_, ok := bed.blocks(t, "e", "router")
	require.False(t, ok)
	bed.requireBlocks(t, "other", 4)
	require.Len(t, bed.p.kvBlocks.counts, 1)
	again := bed.pod(t, "e", vllm16(), nil)
	bed.requireBlocks(t, "e", 0)
	bed.start(t, kvRequest("new", kvPrompt(0, 0, 0, 64)), again, "default")
	bed.p.ResponseBody(t.Context(), r, &fwkrh.Response{EndOfStream: true}, nil)
	bed.requireBlocks(t, "e", 4)
}

// An engine restarted with another block size starts an empty count. The requests scheduled on the
// metrics of the engine before it add nothing to that count, also when they are dispatched after a
// request of the new engine, and take nothing from it when they end.
func TestInFlightLoadProducer_KVBlocksAfterTheBlockSizeChanges(t *testing.T) {
	t.Parallel()
	bed := newKVBlocksBed(t, `{"kvBlocks":true}`)
	ep := bed.pod(t, "e", &datalayer.Metrics{CacheBlockSize: 64, CacheNumBlocks: 1280}, nil)
	before := kvRequest("before", kvPrompt(1, 1, 16000, 17600))
	bed.start(t, before, ep, "default")
	bed.requireBlocks(t, "e", 275)
	scheduledBefore := datalayer.NewEndpoint(ep.GetMetadata(), ep.GetMetrics())
	ep.UpdateMetrics(vllm16())
	bed.requireBlocks(t, "e", 0)
	after := kvRequest("after", kvPrompt(1, 2, 16000, 17600))
	bed.start(t, after, ep, "default")
	bed.requireBlocks(t, "e", 1100)
	late := kvRequest("late", kvPrompt(1, 3, 16000, 17600))
	bed.start(t, late, scheduledBefore, "default")
	bed.requireBlocks(t, "e", 1100)
	state, err := bed.p.DumpState()
	require.NoError(t, err)
	require.Contains(t, string(state), `"kvBlocks":1100`)
	for _, r := range []*fwksched.InferenceRequest{before, late} {
		bed.p.ResponseBody(t.Context(), r, &fwkrh.Response{EndOfStream: true}, nil)
		bed.requireBlocks(t, "e", 1100)
	}
	bed.p.ResponseBody(t.Context(), after, &fwkrh.Response{EndOfStream: true}, nil)
	bed.requireBlocks(t, "e", 0)
}

// Two requests hold the same 250 chunks of 64 token ids, and the prompt token scale is calibrated
// from 1 to 0.7 between them. The chunks count the 45 tokens each of the later request, also after
// it ends.
func TestInFlightLoadProducer_KVBlocksOfChunksHeldAtTwoScales(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name, first, last string
		want              float64
	}{
		// 274 chunks of 45 tokens are 771 blocks, and the last 64 ids are 45 tokens in 3 blocks.
		{name: "the_earlier_request_ends_first", first: "uncalibrated", last: "calibrated", want: 771 + 3},
		// 250 chunks of 45 tokens and 24 of 64 are 800 blocks.
		{name: "the_later_request_ends_first", first: "calibrated", last: "uncalibrated", want: 800 + 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			bed := newKVBlocksBed(t, `{"kvBlocks":true}`)
			ep := bed.pod(t, "e", vllm16(), nil)
			requests := map[string]*fwksched.InferenceRequest{
				"uncalibrated": withScale(kvRequest("uncalibrated", kvPrompt(1, 1, 16000, 17600)), 1),
				"calibrated":   withScale(kvRequest("calibrated", kvPrompt(1, 2, 16000, 17600)), 0.7),
			}
			bed.start(t, requests["uncalibrated"], ep, "default")
			bed.requireBlocks(t, "e", 1100)
			bed.start(t, requests["calibrated"], ep, "default")
			// 274 chunks of 45 tokens and the 24 of 64 that only the earlier request holds.
			bed.requireBlocks(t, "e", 867+4+3)
			bed.p.ResponseBody(t.Context(), requests[tc.first], &fwkrh.Response{EndOfStream: true}, nil)
			bed.requireBlocks(t, "e", tc.want)
			bed.p.ResponseBody(t.Context(), requests[tc.last], &fwkrh.Response{EndOfStream: true}, nil)
			bed.requireBlocks(t, "e", 0)
		})
	}
}

// Requests start, stream and end on one endpoint while Prometheus scrapes it.
func TestInFlightLoadProducer_KVBlocksConcurrentWithScrapes(t *testing.T) {
	t.Parallel()
	bed := newKVBlocksBed(t, `{"kvBlocks":true}`)
	ep := bed.pod(t, "e", vllm16(), nil)
	target := fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
	var failed atomic.Int64
	var wg sync.WaitGroup
	for worker := range 8 {
		wg.Go(func() {
			for i := range 100 {
				r := kvRequest(fmt.Sprintf("r-%d-%d", worker, i), kvPrompt(i%2, 100*worker+i, 640, 800))
				r.SchedulingResult = &fwksched.SchedulingResult{PrimaryProfileName: "default", ProfileResults: map[string]*fwksched.ProfileRunResult{
					"default": {TargetEndpoints: []fwksched.Endpoint{target}},
				}}
				if bed.p.PreRequest(t.Context(), r, r.SchedulingResult) != nil {
					failed.Add(1)
				}
				bed.p.ResponseBody(t.Context(), r, &fwkrh.Response{StartOfStream: true, StreamedEvents: 20}, nil)
				bed.p.ResponseBody(t.Context(), r, &fwkrh.Response{EndOfStream: true}, nil)
			}
		})
	}
	for range 50 {
		_, err := bed.registry.Gather()
		require.NoError(t, err)
	}
	wg.Wait()
	require.Zero(t, failed.Load())
	bed.requireBlocks(t, "e", 0)
	require.Empty(t, bed.p.kvBlocks.counts[kvBlocksCount{endpointID: "default/e", blockSize: 16}].chunks)
}

// Compare the count with sets of (prompt prefix) chunks kept by a plain model, over random
// arrivals, prompt token scales, output and ends.
func TestKVBlocksMatchesSetModel(t *testing.T) {
	t.Parallel()
	const size, chunkBlocks = 16, 4
	rng := rand.New(rand.NewSource(5760))
	tracker := newKVBlocksTracker()
	type live struct {
		entry     *kvBlocksEntry
		chunks    []string
		tails     []int64
		sequences int
		output    int64
	}
	var running []live
	// The engine tokens of a chunk at the scale of the request dispatched last.
	chunkTokens := map[string]int64{}
	check := func(step int) {
		held := map[string]struct{}{}
		var private, shared int64
		for _, l := range running {
			for _, c := range l.chunks {
				held[c] = struct{}{}
			}
			perSequence := (l.output + int64(l.sequences) - 1) / int64(l.sequences)
			for _, tail := range l.tails {
				private += int64(l.sequences/len(l.tails)) * ((tail + perSequence + size - 1) / size)
			}
		}
		for c := range held {
			shared += chunkTokens[c]
		}
		require.Equal(t, private+(shared+size-1)/size, tracker.blocks("e", size), "step %d", step)
	}
	for step := range 400 {
		// With few requests in flight, a batch often brings the first use of a prefix.
		for len(running) > rng.Intn(5) {
			i := rng.Intn(len(running))
			running[i].entry.OnEvicted("", "")
			running = append(running[:i], running[i+1:]...)
		}
		for i := range running {
			running[i].output += int64(rng.Intn(40))
			running[i].entry.request.output.Store(running[i].output)
		}
		check(step)
		choices := 1 + rng.Intn(3)
		scale := []float64{1, 0.7, 1.3}[rng.Intn(3)]
		l := live{}
		prompts := make([][]uint32, 1+rng.Intn(3))
		for i := range prompts {
			length := 1 + rng.Intn(640)
			prompts[i] = kvPrompt(rng.Intn(3), 3*step+i, rng.Intn(length+1), length)
			full := (length - 1) / (chunkBlocks * size)
			for c := range full {
				raw, _ := json.Marshal(prompts[i][:(c+1)*chunkBlocks*size])
				l.chunks = append(l.chunks, string(raw))
				chunkTokens[string(raw)] = int64(math.Round(chunkBlocks * size * scale))
			}
			l.tails = append(l.tails, int64(math.Round(float64(length-full*chunkBlocks*size)*scale)))
		}
		l.sequences = choices * len(prompts)
		request := withScale(withChoices(kvRequest("r", prompts...), choices), scale)
		request.Headers = map[string]string{":path": "/v1/completions"}
		request.Body.Completions = &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Strings: make([]string, len(prompts))}}
		l.entry = tracker.add("e", newKVBlocksRequest(t.Context(), request, size, false))
		running = append(running, l)
		check(step)
	}
	for _, l := range running {
		l.entry.OnEvicted("", "")
	}
	require.Zero(t, tracker.blocks("e", size))
	require.Empty(t, tracker.counts[kvBlocksCount{endpointID: "e", blockSize: size}].chunks)
}

// BenchmarkKVBlocks is the cost kvBlocks adds to a request with a 17,600-token prompt: counting and
// releasing it at dispatch and at the end, and recording the output on a response chunk.
func BenchmarkKVBlocks(b *testing.B) {
	request := kvRequest("r", kvPrompt(1, 1, 16000, 17600))
	b.Run("dispatch_and_end", func(b *testing.B) {
		tracker := newKVBlocksTracker()
		tracker.add("e", newKVBlocksRequest(b.Context(), kvRequest("held", kvPrompt(1, 2, 16000, 17600)), 16, false))
		b.ReportAllocs()
		for b.Loop() {
			tracker.add("e", newKVBlocksRequest(b.Context(), request, 16, false)).OnEvicted("", "")
		}
	})
	for _, tc := range []struct{ name, params string }{
		{name: "response_chunk_without_kv_blocks", params: `{}`},
		{name: "response_chunk_with_kv_blocks", params: `{"kvBlocks":true}`},
	} {
		b.Run(tc.name, func(b *testing.B) {
			plugin, err := InFlightLoadProducerFactory("load", fwkplugin.StrictDecoder(json.RawMessage(tc.params)),
				fwkplugin.NewEppHandle(b.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry())))
			require.NoError(b, err)
			p := plugin.(*InFlightLoadProducer)
			ep := datalayer.NewEndpoint(&datalayer.EndpointMetadata{ID: types.NamespacedName{Namespace: "default", Name: "e"}}, vllm16())
			request.SchedulingResult = &fwksched.SchedulingResult{PrimaryProfileName: "default", ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())}},
			}}
			require.NoError(b, p.PreRequest(b.Context(), request, request.SchedulingResult))
			chunk := &fwkrh.Response{StreamedEvents: 100}
			b.ReportAllocs()
			for b.Loop() {
				p.ResponseBody(b.Context(), request, chunk, nil)
			}
		})
	}
}
