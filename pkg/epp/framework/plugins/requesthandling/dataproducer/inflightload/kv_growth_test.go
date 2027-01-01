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
	"bytes"
	"context"
	"encoding/json"
	"slices"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"
	"k8s.io/utils/ptr"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

type kvGrowthTestRequest struct {
	held, outputCap, sequences, output int64
}

func TestKVGrowthProjected(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name            string
		maxOutputTokens int64
		requests        []kvGrowthTestRequest
		want            int64
	}{
		{name: "no_requests", maxOutputTokens: 100, want: 0},
		{name: "own_limit_below_configured", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{held: 40, outputCap: 30}}, want: 30},
		{name: "configured_limit_without_own", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{held: 40}}, want: 100},
		{name: "own_limit_above_configured", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{held: 40, outputCap: 500}}, want: 100},
		// The two batches of #4369: 16 sequences decode 128 tokens (2,048), then the 8 that stop free
		// their prompts, of 960 or 64 tokens, while the other 8 decode to 1,024.
		{
			name: "long_prompts_end_first", maxOutputTokens: 1024,
			requests: slices.Concat(slices.Repeat([]kvGrowthTestRequest{{held: 960, outputCap: 128}}, 8), slices.Repeat([]kvGrowthTestRequest{{held: 64}}, 8)),
			want:     2048,
		},
		{
			name: "short_prompts_end_first", maxOutputTokens: 1024,
			requests: slices.Concat(slices.Repeat([]kvGrowthTestRequest{{held: 64, outputCap: 128}}, 8), slices.Repeat([]kvGrowthTestRequest{{held: 960}}, 8)),
			want:     1024*8 - 64*8,
		},
		{name: "requests_ending_together", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{held: 500, outputCap: 50}, {held: 500, outputCap: 50}}, want: 100},
		// 60 of 100 generated: 40 left, and the request frees its prompt and the 60.
		{name: "progress_shortens_remaining", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{held: 10, output: 60}, {held: 0, outputCap: 70}}, want: 80},
		// The first request ends after 40 more tokens and frees its prompt and the 60 it generated
		// by then, while the other two decode to 100: 2*100 - 70.
		{name: "ended_request_frees_generated_tokens", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{held: 10, output: 60}, {}, {}}, want: 130},
		{name: "sequences_grow_together", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{held: 10, outputCap: 10, sequences: 3, output: 15}}, want: 15},
		// The three sequences stop growing after 10 tokens, and the other request decodes to 100.
		{name: "sequences_end_with_their_request", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{outputCap: 10, sequences: 3}, {}}, want: 100},
		// The request at its cap keeps its 1000 tokens rather than freeing them.
		{name: "request_at_cap_keeps_tokens", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{held: 1000, outputCap: 10, output: 10}, {held: 0}}, want: 100},
		// The three sequences end first, after 10 tokens each, though their request has more tokens
		// left than the other: 10 * 4.
		{name: "requests_ordered_by_tokens_left_per_sequence", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{outputCap: 10, sequences: 3}, {outputCap: 20}}, want: 40},
		// 3 sequences that generated 1,040 tokens have 677 1/3 left each.
		{name: "uneven_sequences_keep_whole_tokens", maxOutputTokens: 1024, requests: []kvGrowthTestRequest{{sequences: 3, output: 1040}}, want: 2032},
		// 29 tokens are left over 7 sequences, and 29.0 / 7 * 7 is above 29.
		{name: "sequence_count_divided_last", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{sequences: 7, output: 671}}, want: 29},
		// The fourth sequence decodes 677 1/3 tokens by then: 2032 * 4 / 3, rounded up.
		{name: "fractional_tokens_round_up", maxOutputTokens: 1024, requests: []kvGrowthTestRequest{{sequences: 3, output: 1040}, {}}, want: 2710},
		{name: "projection_capped_at_2_pow_62", maxOutputTokens: 100, requests: []kvGrowthTestRequest{{sequences: 1 << 62}}, want: 1 << 62},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			tracker := newKVGrowthTracker(tc.maxOutputTokens)
			for _, r := range tc.requests {
				tracker.add("ep", r.held, r.outputCap, r.sequences).request.output.Store(r.output)
			}
			require.Equal(t, tc.want, tracker.projected("ep", time.Now()))
		})
	}
}

func TestRequestedSequences(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		request *fwksched.InferenceRequest
		want    int64
	}{
		{
			name: "chat_choices",
			request: &fwksched.InferenceRequest{
				Headers: map[string]string{":path": "/v1/chat/completions"},
				Body:    &fwkrequest.InferenceRequestBody{Payload: fwkrequest.PayloadMap{"n": float64(3)}},
			},
			want: 3,
		},
		{
			name: "completions_prompts_and_choices",
			request: &fwksched.InferenceRequest{
				Headers: map[string]string{":path": "/v1/completions"},
				Body: &fwkrequest.InferenceRequestBody{
					Payload:     fwkrequest.PayloadMap{"n": float64(2)},
					Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Strings: []string{"a", "b", "c"}}},
				},
			},
			want: 6,
		},
		{
			name: "completions_token_id_prompts",
			request: &fwksched.InferenceRequest{
				Headers: map[string]string{":path": "/v1/completions"},
				Body: &fwkrequest.InferenceRequestBody{
					Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{{1, 2}, {3}}}},
				},
			},
			want: 2,
		},
		{
			// The SGLang parser keeps sampling_params undecoded.
			name: "sglang_generate_counts_one_sequence",
			request: &fwksched.InferenceRequest{
				Headers: map[string]string{":path": "/generate"},
				Body:    &fwkrequest.InferenceRequestBody{Payload: fwkrequest.PayloadMap{"sampling_params": json.RawMessage(`{"n":4}`)}},
			},
			want: 1,
		},
		{
			name: "generate_choices_in_sampling_params",
			request: &fwksched.InferenceRequest{
				Headers: map[string]string{":path": "/inference/v1/generate"},
				Body:    &fwkrequest.InferenceRequestBody{Payload: fwkrequest.PayloadMap{"sampling_params": map[string]any{"n": float64(4)}}},
			},
			want: 4,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			require.Equal(t, tc.want, requestedSequences(tc.request))
		})
	}
}

func makeKVGrowthRequest(requestID string, inputTokens int, maxOutputTokens int64) *fwksched.InferenceRequest {
	req := makeTokenRequest(requestID, inputTokens)
	req.Body.MaxOutputTokens = ptr.To(maxOutputTokens)
	return req
}

// makeKVGrowthSchedulingResult places the request on ep under profile; the primary profile is decode.
func makeKVGrowthSchedulingResult(ep datalayer.Endpoint, profile string) *fwksched.SchedulingResult {
	return &fwksched.SchedulingResult{
		PrimaryProfileName: "decode",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			profile: {TargetEndpoints: []fwksched.Endpoint{fwksched.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())}},
		},
	}
}

func TestInFlightLoadProducer_KVGrowthLifecycle(t *testing.T) {
	t.Parallel()

	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer func() {
			cancel()
			synctest.Wait()
		}()

		p := newEngineLoadTestProducer(ctx, t, Config{KVGrowthMaxOutputTokens: 100})
		ep := newModelServerWithRole("decode-ep", bylabel.RoleDecode)
		require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))

		long := makeKVGrowthRequest("req-long", 1000, 10)
		short := makeKVGrowthRequest("req-short", 10, 10)
		other := makeKVGrowthRequest("req-other", 0, 100)
		long.SchedulingResult = makeKVGrowthSchedulingResult(ep, "decode")
		require.NoError(t, p.PreRequest(ctx, long, long.SchedulingResult))
		require.Equal(t, int64(10), readInFlightLoad(t, ep, p.dk).KVGrowthTokens)
		other.SchedulingResult = makeKVGrowthSchedulingResult(ep, "decode")
		require.NoError(t, p.PreRequest(ctx, other, other.SchedulingResult))
		require.Equal(t, int64(20), readInFlightLoad(t, ep, p.dk).KVGrowthTokens)
		payload, err := p.DumpState()
		require.NoError(t, err)
		var state inFlightLoadState
		require.NoError(t, json.Unmarshal(payload, &state))
		require.Equal(t, int64(20), state.Endpoints[0].KVGrowthTokens)

		p.ResponseBody(ctx, long, &fwkrh.Response{EndOfStream: true}, nil)
		short.SchedulingResult = makeKVGrowthSchedulingResult(ep, "decode")
		require.NoError(t, p.PreRequest(ctx, short, short.SchedulingResult))
		require.Equal(t, int64(90), readInFlightLoad(t, ep, p.dk).KVGrowthTokens)

		// Stream progress is read once the projection is 100 ms old.
		p.ResponseBody(ctx, other, &fwkrh.Response{StartOfStream: true, StreamedEvents: 50}, nil)
		time.Sleep(99 * time.Millisecond)
		require.Equal(t, int64(90), readInFlightLoad(t, ep, p.dk).KVGrowthTokens)
		time.Sleep(time.Millisecond)
		require.Equal(t, int64(40), readInFlightLoad(t, ep, p.dk).KVGrowthTokens)
		// Reported usage takes precedence over the event count.
		p.ResponseBody(ctx, other, &fwkrh.Response{StreamedEvents: 62, Usage: fwkrequest.Usage{CompletionTokens: 60}}, nil)
		time.Sleep(100 * time.Millisecond)
		require.Equal(t, int64(30), readInFlightLoad(t, ep, p.dk).KVGrowthTokens)

		p.ResponseBody(ctx, short, &fwkrh.Response{EndOfStream: true}, nil)
		p.ResponseBody(ctx, other, &fwkrh.Response{EndOfStream: true}, nil)
		require.Zero(t, readInFlightLoad(t, ep, p.dk).KVGrowthTokens)
	})
}

func TestInFlightLoadProducer_KVGrowthRedispatchReleasesBothEndpoints(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name       string
		redispatch string
	}{
		{name: "other_endpoint", redispatch: "second"},
		{name: "same_endpoint", redispatch: "first"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			p := newEngineLoadTestProducer(ctx, t, Config{KVGrowthMaxOutputTokens: 100})
			first := newModelServerWithRole("first", bylabel.RoleDecode)
			target := newModelServerWithRole(tc.redispatch, bylabel.RoleDecode)
			req := makeKVGrowthRequest("req", 10, 30)
			require.NoError(t, p.PreRequest(ctx, req, makeKVGrowthSchedulingResult(first, "decode")))
			req.SchedulingResult = makeKVGrowthSchedulingResult(target, "decode")
			require.NoError(t, p.PreRequest(ctx, req, req.SchedulingResult))
			require.EqualValues(t, 30, p.kvGrowthTokens(first.GetMetadata().ID.String(), time.Now()))
			require.EqualValues(t, 30, p.kvGrowthTokens(target.GetMetadata().ID.String(), time.Now()))

			p.ResponseBody(ctx, req, &fwkrh.Response{EndOfStream: true}, nil)
			require.Zero(t, p.kvGrowthTokens(first.GetMetadata().ID.String(), time.Now()))
			require.Zero(t, p.kvGrowthTokens(target.GetMetadata().ID.String(), time.Now()))
		})
	}
}

func TestInFlightLoadProducer_KVGrowthCountsChoicesAndUncachedPrompt(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	p := newEngineLoadTestProducer(ctx, t, Config{KVGrowthMaxOutputTokens: 100})
	ep := newModelServerWithRole("ep", bylabel.RoleDecode)
	require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))
	// The endpoint has cached 3 of the 4 blocks of each 16-token prompt, so a request holds 4 tokens.
	ep.GetAttributes().Put(attrprefix.PrefixCacheMatchInfoDataKey, attrprefix.NewPrefixCacheMatchInfo(3, 4, 4))

	choices := makeKVGrowthRequest("req-choices", 16, 10)
	choices.Headers = map[string]string{":path": "/v1/chat/completions"}
	choices.Body.Payload = fwkrequest.PayloadMap{"n": float64(3)}
	require.NoError(t, p.PreRequest(ctx, choices, makeKVGrowthSchedulingResult(ep, "decode")))
	require.Equal(t, int64(30), readInFlightLoad(t, ep, p.dk).KVGrowthTokens)

	// The three choices end after 10 tokens and free the 4 prompt tokens: 100 - 4.
	single := makeKVGrowthRequest("req-single", 16, 100)
	require.NoError(t, p.PreRequest(ctx, single, makeKVGrowthSchedulingResult(ep, "decode")))
	require.Equal(t, int64(96), readInFlightLoad(t, ep, p.dk).KVGrowthTokens)
}

func TestInFlightLoadProducer_KVGrowthUntrackedRequests(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name    string
		cfg     Config
		role    string
		profile string
		request *fwksched.InferenceRequest
	}{
		{name: "disabled", role: bylabel.RoleDecode, profile: "decode", request: makeKVGrowthRequest("req", 10, 10)},
		{name: "prefill_endpoint", cfg: Config{KVGrowthMaxOutputTokens: 100}, role: bylabel.RolePrefill, profile: "decode", request: makeKVGrowthRequest("req", 10, 10)},
		{name: "secondary_profile", cfg: Config{KVGrowthMaxOutputTokens: 100}, role: bylabel.RoleDecode, profile: "prefill", request: makeKVGrowthRequest("req", 10, 10)},
		{
			name: "embeddings", cfg: Config{KVGrowthMaxOutputTokens: 100}, role: bylabel.RoleDecode, profile: "decode",
			request: &fwksched.InferenceRequest{RequestID: "req", Body: &fwkrequest.InferenceRequestBody{Embeddings: &fwkrequest.EmbeddingsRequest{}}},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := t.Context()
			p := newEngineLoadTestProducer(ctx, t, tc.cfg)
			ep := newModelServerWithRole("ep", tc.role)
			require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventAddOrUpdate, Endpoint: ep}))
			require.NoError(t, p.PreRequest(ctx, tc.request, makeKVGrowthSchedulingResult(ep, tc.profile)))
			require.Equal(t, int64(1), readInFlightLoad(t, ep, p.dk).Requests)
			require.Zero(t, readInFlightLoad(t, ep, p.dk).KVGrowthTokens)
		})
	}
}

func TestInFlightLoadProducer_KVGrowthCrossReplica(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	p := newEngineLoadTestProducer(ctx, t, Config{KVGrowthMaxOutputTokens: 100})
	ep := newModelServerWithRole("ep", bylabel.RoleDecode)
	req := makeKVGrowthRequest("req", 10, 30)
	require.NoError(t, p.PreRequest(ctx, req, makeKVGrowthSchedulingResult(ep, "decode")))

	spec := p.CrossReplicaState()
	aggregate := spec.Aggregate([]any{spec.Read(ep.GetMetadata().ID.String()), &attrconcurrency.InFlightLoad{KVGrowthTokens: 70}})
	require.Equal(t, int64(100), aggregate.(*attrconcurrency.InFlightLoad).KVGrowthTokens)

	held := spec.MarkHeld(&attrconcurrency.InFlightLoad{Requests: 2, KVGrowthTokens: 70})
	require.Equal(t,
		&attrconcurrency.InFlightLoad{Requests: 3, KVGrowthTokens: 100, PeerLoadHeld: true, HeldRequests: 2, HeldKVGrowthTokens: 70},
		spec.Aggregate([]any{&attrconcurrency.InFlightLoad{Requests: 1, KVGrowthTokens: 30}, held}))

	require.NoError(t, p.Extract(ctx, datalayer.EndpointEvent{Type: datalayer.EventDelete, Endpoint: ep}))
	require.Zero(t, spec.Read(ep.GetMetadata().ID.String()).(*attrconcurrency.InFlightLoad).KVGrowthTokens)

	// A replica without kvGrowthMaxOutputTokens keeps the value at zero while a peer reports one.
	disabled := newEngineLoadTestProducer(ctx, t, Config{}).CrossReplicaState()
	aggregate = disabled.Aggregate([]any{disabled.Read(ep.GetMetadata().ID.String()), &attrconcurrency.InFlightLoad{Requests: 1, KVGrowthTokens: 70}})
	require.Equal(t, int64(1), aggregate.(*attrconcurrency.InFlightLoad).Requests)
	require.Zero(t, aggregate.(*attrconcurrency.InFlightLoad).KVGrowthTokens)
}

func TestInFlightLoadProducer_KVGrowthConfigInvalid(t *testing.T) {
	t.Parallel()
	raw, err := json.Marshal(Config{KVGrowthMaxOutputTokens: -1})
	require.NoError(t, err)
	_, err = InFlightLoadProducerFactory("inflight-load-producer", json.NewDecoder(bytes.NewReader(raw)), testutils.NewTestHandle(t.Context()))
	require.Error(t, err)
}
