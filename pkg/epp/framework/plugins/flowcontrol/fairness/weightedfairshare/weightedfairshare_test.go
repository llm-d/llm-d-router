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

package weightedfairshare

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkfcmocks "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol/mocks"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

var _ fwkplugin.Plugin = &weightedFairShare{}

// newPolicy builds a policy through the factory from a JSON parameters blob ("" for defaults).
func newPolicy(t *testing.T, params string) *weightedFairShare {
	t.Helper()
	var dec *json.Decoder
	if params != "" {
		dec = json.NewDecoder(bytes.NewReader([]byte(params)))
	}
	p, err := WeightedFairShareFairnessPolicyFactory("test", dec, nil)
	require.NoError(t, err)
	return p.(*weightedFairShare)
}

// queue is a one-request queue for flow id at the given priority.
func queue(id string, priority int, enqueued time.Time, headers map[string]string) flowcontrol.FlowQueueAccessor {
	key := flowcontrol.FlowKey{ID: id, Priority: priority}
	return &fwkfcmocks.MockFlowQueueAccessor{
		LenV:     1,
		FlowKeyV: key,
		PeekV: &fwkfcmocks.MockQueueItemAccessor{
			EnqueueTimeV: enqueued,
			OriginalRequestV: &fwkfcmocks.MockFlowControlRequest{
				FlowKeyV:          key,
				InferenceRequestV: &fwksched.InferenceRequest{FairnessID: id, Headers: headers},
			},
		},
	}
}

// band is the priority band of its queues (priority 0 when there are none), holding them.
func band(queues ...flowcontrol.FlowQueueAccessor) *fwkfcmocks.MockPriorityBandAccessor {
	priority := 0
	if len(queues) > 0 {
		priority = queues[0].FlowKey().Priority
	}
	return &fwkfcmocks.MockPriorityBandAccessor{
		PriorityV: priority,
		IterateQueuesFunc: func(cb func(flowcontrol.FlowQueueAccessor) bool) {
			for _, q := range queues {
				if !cb(q) {
					return
				}
			}
		},
	}
}

// complete reports a finished request for flow id, as the model server's usage block would.
func complete(p *weightedFairShare, id string, priority, promptTokens, completionTokens int) {
	req := &fwksched.InferenceRequest{FairnessID: id, Objectives: fwksched.RequestObjectives{Priority: priority}}
	resp := &fwkrh.Response{EndOfStream: true}
	resp.Usage.PromptTokens = promptTokens
	resp.Usage.CompletionTokens = completionTokens
	p.ResponseBody(context.Background(), req, resp, nil)
}

// pickAndComplete runs n dispatches, completing each picked request with 100 prompt tokens,
// and returns how many times each flow was picked.
func pickAndComplete(t *testing.T, p *weightedFairShare, b flowcontrol.PriorityBandAccessor, n int) map[string]int {
	t.Helper()
	served := map[string]int{}
	for range n {
		got, err := p.Pick(context.Background(), b)
		require.NoError(t, err)
		require.NotNil(t, got)
		served[got.FlowKey().ID]++
		complete(p, got.FlowKey().ID, 0, 100, 0)
	}
	return served
}

func virtualService(p *weightedFairShare, id string) float64 {
	return p.stateFor(flowcontrol.FlowKey{ID: id}).virtualService
}

func TestConfig_Defaults(t *testing.T) {
	cfg := newPolicy(t, "").cfg

	assert.Equal(t, 1.0, cfg.DefaultFlowWeight)
	assert.Equal(t, []float64{0, 1, 2}, []float64{cfg.CostPerRequest, cfg.CostPerInputToken, cfg.CostPerOutputToken})
}

func TestConfig_RejectsInvalid(t *testing.T) {
	for name, params := range map[string]string{
		"negative idle TTL":    `{"idleTtlSeconds":-1}`,
		"zero sweep interval":  `{"sweepSeconds":0}`,
		"negative cost":        `{"costPerOutputToken":-1}`,
		"all-zero cost":        `{"costPerRequest":0,"costPerInputToken":0,"costPerOutputToken":0}`,
		"zero flow weight":     `{"flowWeights":{"team-a":0}}`,
		"negative flow weight": `{"flowWeights":{"team-a":-3}}`,
		"zero default weight":  `{"defaultFlowWeight":0}`,
		"estimate without TTL": `{"chargeEstimateAtDispatch":true,"estimateTtlSeconds":0}`,
	} {
		t.Run(name, func(t *testing.T) {
			_, err := WeightedFairShareFairnessPolicyFactory("x", json.NewDecoder(bytes.NewReader([]byte(params))), nil)
			require.Error(t, err)
		})
	}
}

// A nonzero sweepSeconds or idleTtlSeconds must convert to a positive duration. A zero
// idleTtlSeconds turns pruning off.
func TestConfig_Seconds(t *testing.T) {
	for params, wantErr := range map[string]string{
		`{"idleTtlSeconds":0}`:     "",
		`{"sweepSeconds":1e-9}`:    "",
		`{"sweepSeconds":1e-10}`:   "sweepSeconds 1e-10 is too small to represent as a duration",
		`{"sweepSeconds":1e10}`:    "sweepSeconds 1e+10 exceeds the representable duration",
		`{"idleTtlSeconds":1e-10}`: "idleTtlSeconds 1e-10 is too small to represent as a duration",
		`{"idleTtlSeconds":1e10}`:  "idleTtlSeconds 1e+10 exceeds the representable duration",
	} {
		t.Run(params, func(t *testing.T) {
			_, err := WeightedFairShareFairnessPolicyFactory("x", json.NewDecoder(bytes.NewReader([]byte(params))), nil)
			if wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.ErrorContains(t, err, wantErr)
		})
	}
}

func TestConfig_StoredDurations(t *testing.T) {
	p := newPolicy(t, `{"sweepSeconds":0.5,"idleTtlSeconds":2}`)
	assert.Equal(t, 500*time.Millisecond, p.sweep)
	assert.Equal(t, 2*time.Second, p.idleTTL)

	p = newPolicy(t, `{"idleTtlSeconds":0}`)
	assert.Zero(t, p.idleTTL)
}

// The cost of a completed request is costPerRequest + costPerInputToken*prompt +
// costPerOutputToken*completion. At weight 1 the flow's virtual service equals that cost.
func TestCost(t *testing.T) {
	for name, tc := range map[string]struct {
		params             string
		prompt, completion int
		want               float64
	}{
		"default 0/1/2":      {"", 100, 10, 120},
		"output tokens only": {`{"costPerInputToken":0,"costPerOutputToken":1}`, 100000, 250, 250},
		"flat per request":   {`{"costPerRequest":1,"costPerInputToken":0,"costPerOutputToken":0}`, 100000, 5000, 1},
		"blend of all three": {`{"costPerRequest":50,"costPerInputToken":0.5,"costPerOutputToken":3}`, 200, 10, 180},
	} {
		t.Run(name, func(t *testing.T) {
			p := newPolicy(t, tc.params)
			complete(p, "alpha", 0, tc.prompt, tc.completion)
			assert.InDelta(t, tc.want, virtualService(p, "alpha"), 1e-9)
		})
	}
}

func TestResponseBody_StreamedEventsFallback(t *testing.T) {
	for name, tc := range map[string]struct {
		params                     string
		prompt, completion, events int
		want                       float64
	}{
		"missing usage":                    {"", 0, 0, 35, 70},
		"preserves prompt usage":           {"", 100, 0, 25, 150},
		"reported output takes precedence": {"", 100, 40, 45, 180},
		"no streamed events":               {"", 100, 0, 0, 100},
		"no usage or events":               {"", 0, 0, 0, 0},
		"configured costs and weight": {
			`{"costPerRequest":10,"costPerInputToken":0.5,"costPerOutputToken":3,"flowWeights":{"alpha":2}}`,
			100, 0, 20, 60,
		},
		"output cost disabled": {`{"costPerOutputToken":0}`, 100, 0, 35, 100},
	} {
		t.Run(name, func(t *testing.T) {
			p := newPolicy(t, tc.params)
			req := &fwksched.InferenceRequest{FairnessID: "alpha"}
			resp := &fwkrh.Response{StreamedEvents: tc.events}
			resp.Usage.PromptTokens = tc.prompt
			resp.Usage.CompletionTokens = tc.completion

			p.ResponseBody(context.Background(), req, resp, nil)
			assert.Zero(t, virtualService(p, "alpha"))

			resp.EndOfStream = true
			p.ResponseBody(context.Background(), req, resp, nil)
			assert.InDelta(t, tc.want, virtualService(p, "alpha"), 1e-9)
		})
	}
}

// tokenizedBody is a request body whose token producer counted n prompt tokens.
func tokenizedBody(n int) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{
		TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{make([]uint32, n)}),
	}
}

// A stream without usage is charged its prompt from the token producer's count.
func TestResponseBody_TokenizedPromptFallback(t *testing.T) {
	for name, tc := range map[string]struct {
		params                        string
		prompt, events, tokenizedSize int
		want                          float64
	}{
		"missing usage":                    {"", 0, 35, 100, 170},
		"reported prompt takes precedence": {"", 100, 25, 80, 150},
		"no streamed events":               {"", 0, 0, 100, 0},
		"no token producer":                {"", 0, 35, 0, 70},
		"configured costs and weight": {
			`{"costPerRequest":10,"costPerInputToken":0.5,"costPerOutputToken":3,"flowWeights":{"alpha":2}}`,
			0, 20, 100, 60,
		},
		"input cost disabled": {`{"costPerInputToken":0,"costPerOutputToken":1}`, 0, 35, 100, 35},
	} {
		t.Run(name, func(t *testing.T) {
			p := newPolicy(t, tc.params)
			req := &fwksched.InferenceRequest{FairnessID: "alpha"}
			if tc.tokenizedSize > 0 {
				req.Body = tokenizedBody(tc.tokenizedSize)
			}
			resp := &fwkrh.Response{EndOfStream: true, StreamedEvents: tc.events}
			resp.Usage.PromptTokens = tc.prompt

			p.ResponseBody(context.Background(), req, resp, nil)
			assert.InDelta(t, tc.want, virtualService(p, "alpha"), 1e-9)
		})
	}
}

// A response that reports neither usage nor events is charged from its observed size at
// BytesPerToken (4) bytes per token, with the prompt taken from the tokenized prompt, else from the
// request size. An error response is charged only costPerRequest.
func TestResponseBody_ByteSizeFallback(t *testing.T) {
	const perRequest = `{"costPerRequest":5}`
	for name, tc := range map[string]struct {
		params        string
		prompt        int
		completion    int
		events        int
		requestBytes  int
		tokenized     int
		responseBytes int
		headers       map[string]string
		cause         fwkrh.TerminationCause
		want          float64
	}{
		"passthrough_json_default_cost":                {requestBytes: 400, responseBytes: 800, want: 500},
		"tiny_non_empty_body_floors_to_one_token":      {requestBytes: 2, responseBytes: 3, want: 3},
		"prefers_tokenized_prompt_over_request_bytes":  {requestBytes: 400, tokenized: 30, responseBytes: 800, want: 430},
		"reported_prompt_only_skips_byte_fallback":     {prompt: 100, requestBytes: 400, responseBytes: 800, want: 100},
		"reported_completion_skips_byte_fallback":      {completion: 40, requestBytes: 400, responseBytes: 800, want: 80},
		"streamed_events_take_precedence_over_bytes":   {events: 25, requestBytes: 400, responseBytes: 800, want: 50},
		"empty_response_body_charges_only_per_request": {params: perRequest, requestBytes: 400, want: 5},
		"http_client_error_not_charged": {
			params: perRequest, requestBytes: 400, responseBytes: 800, headers: map[string]string{":status": "404"}, want: 5,
		},
		"http_server_error_bare_status_not_charged": {
			params: perRequest, requestBytes: 400, responseBytes: 800, headers: map[string]string{"status": "500"}, want: 5,
		},
		"http_redirect_not_charged": {
			params: perRequest, requestBytes: 400, responseBytes: 800, headers: map[string]string{":status": "302"}, want: 5,
		},
		"http_informational_status_not_charged": {
			responseBytes: 200, headers: map[string]string{":status": "100"}, want: 0,
		},
		"http_invalid_status_not_charged": {
			params: perRequest, requestBytes: 400, responseBytes: 800, headers: map[string]string{":status": "oops"}, want: 5,
		},
		"grpc_ok_status_charged": {
			params: perRequest, requestBytes: 400, responseBytes: 800,
			headers: map[string]string{":status": "200", "grpc-status": "0"}, want: 505,
		},
		"grpc_error_status_not_charged": {
			params: perRequest, requestBytes: 400, responseBytes: 800,
			headers: map[string]string{":status": "200", "grpc-status": "13"}, want: 5,
		},
		"client_disconnect_with_partial_bytes_charged": {
			responseBytes: 200, headers: map[string]string{":status": "200"}, cause: fwkrh.TerminationCauseClientDisconnect, want: 100,
		},
		"negative_prompt_tokens_clamped_to_zero": {prompt: -10, responseBytes: 8, want: 4},
		"configured_costs_and_weight": {
			params:       `{"costPerRequest":10,"costPerInputToken":0.5,"costPerOutputToken":3,"flowWeights":{"alpha":2}}`,
			requestBytes: 400, responseBytes: 80, want: 60,
		},
		"zero_request_size_charges_output_only": {responseBytes: 800, want: 400},
	} {
		t.Run(name, func(t *testing.T) {
			p := newPolicy(t, tc.params)
			req := &fwksched.InferenceRequest{FairnessID: "alpha", RequestSizeBytes: tc.requestBytes}
			if tc.tokenized > 0 {
				req.Body = tokenizedBody(tc.tokenized)
			}
			resp := &fwkrh.Response{StreamedEvents: tc.events, ResponseSizeBytes: tc.responseBytes, Headers: tc.headers, TerminationCause: tc.cause}
			resp.Usage.PromptTokens = tc.prompt
			resp.Usage.CompletionTokens = tc.completion

			p.ResponseBody(t.Context(), req, resp, nil)
			assert.Zero(t, virtualService(p, "alpha"), "a response that has not ended is not charged")

			resp.EndOfStream = true
			p.ResponseBody(t.Context(), req, resp, nil)
			assert.InDelta(t, tc.want, virtualService(p, "alpha"), 1e-9)
		})
	}
}

// A flow whose streams report no usage pays the same as one that reports it, given the same
// prompt and output sizes, so leaving out stream_options.include_usage does not raise its share.
func TestResponseBody_MissingUsageChargedLikeReportedUsage(t *testing.T) {
	const promptTokens, completionTokens, requests = 290, 20, 5
	p := newPolicy(t, "")
	for range requests {
		complete(p, "honest", 0, promptTokens, completionTokens)

		req := &fwksched.InferenceRequest{FairnessID: "no-usage", Body: tokenizedBody(promptTokens)}
		p.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: true, StreamedEvents: completionTokens}, nil)
	}

	assert.InDelta(t, float64(requests*(promptTokens+2*completionTokens)), virtualService(p, "honest"), 1e-9)
	assert.InDelta(t, virtualService(p, "honest"), virtualService(p, "no-usage"), 1e-9)
}

// Weights come from flowWeights by fairness ID, unlisted IDs take defaultFlowWeight, and
// nothing on the request changes them.
func TestWeight_FromConfigOnly(t *testing.T) {
	p := newPolicy(t, `{"flowWeights":{"team-a":7,"team-b":3},"defaultFlowWeight":2}`)

	assert.Equal(t, 7.0, p.weightFor(flowcontrol.FlowKey{ID: "team-a"}))
	assert.Equal(t, 3.0, p.weightFor(flowcontrol.FlowKey{ID: "team-b"}))
	assert.Equal(t, 2.0, p.weightFor(flowcontrol.FlowKey{ID: "unlisted"}))
	assert.Equal(t, 7.0, p.weightFor(flowcontrol.FlowKey{ID: "team-a", Priority: -10}), "weight does not depend on priority")

	forged := map[string]string{"x-llm-d-inference-fairness-weight": "999"}
	_, err := p.Pick(context.Background(), band(queue("team-a", 0, time.Now(), forged)))
	require.NoError(t, err)
	assert.Equal(t, 7.0, testutil.ToFloat64(p.weightGauge.WithLabelValues("team-a", "0")))
}

// Completed cost is divided by weight: 400 tokens at weight 4 is virtual service 100, and the
// gauge publishes it.
func TestResponseBody_PublishesVirtualService(t *testing.T) {
	p := newPolicy(t, `{"flowWeights":{"alpha":4},"costPerOutputToken":0}`)

	complete(p, "alpha", 3, 400, 0)

	assert.InDelta(t, 100.0, testutil.ToFloat64(p.vserviceGauge.WithLabelValues("alpha", "3")), 1e-9)
}

// alpha (weight 3, cost 300) is at 100 and beta (weight 1, cost 150) at 150, so alpha is picked
// even though its raw cost is higher.
func TestPick_SmallestVirtualServiceWins(t *testing.T) {
	p := newPolicy(t, `{"flowWeights":{"alpha":3,"beta":1}}`)
	complete(p, "alpha", 0, 300, 0)
	complete(p, "beta", 0, 150, 0)
	now := time.Now()

	got, err := p.Pick(context.Background(), band(queue("alpha", 0, now, nil), queue("beta", 0, now, nil)))

	require.NoError(t, err)
	assert.Equal(t, "alpha", got.FlowKey().ID)
}

// Among flows with the same virtual service, the one whose head request waited longest wins.
// A flow further ahead loses even if it waited longer still.
func TestPick_HeadWaitOnlyBreaksTies(t *testing.T) {
	p := newPolicy(t, "")
	complete(p, "ahead", 0, 200, 0)
	complete(p, "tied-new", 0, 100, 0)
	complete(p, "tied-old", 0, 100, 0)
	now := time.Now()

	got, err := p.Pick(context.Background(), band(
		queue("ahead", 0, now.Add(-time.Hour), nil),
		queue("tied-new", 0, now, nil),
		queue("tied-old", 0, now.Add(-time.Minute), nil)))

	require.NoError(t, err)
	assert.Equal(t, "tied-old", got.FlowKey().ID)
}

// With equal-cost requests, picks split 4:2:1 for weights 4:2:1.
func TestPick_ConvergesToWeightRatio(t *testing.T) {
	p := newPolicy(t, `{"flowWeights":{"big":4,"mid":2,"small":1}}`)
	now := time.Now()
	b := band(queue("big", 0, now, nil), queue("mid", 0, now, nil), queue("small", 0, now, nil))

	served := pickAndComplete(t, p, b, 700)

	assert.InDelta(t, 400, served["big"], 2)
	assert.InDelta(t, 200, served["mid"], 2)
	assert.InDelta(t, 100, served["small"], 2)
}

// A flow whose responses carry no parsed usage, as on a passthrough route, shares the band evenly
// with a flow that reports usage for the same prompt and output sizes. Charging it nothing would
// give it every pick.
func TestPick_PassthroughFlowSharesBandWithParsedFlow(t *testing.T) {
	const rounds, promptTokens, completionTokens = 50, 100, 20
	p := newPolicy(t, "")
	now := time.Now()
	b := band(
		queue("passthrough", 0, now.Add(-2*time.Second), nil),
		queue("parsed", 0, now.Add(-time.Second), nil))

	served := map[string]int{}
	for range rounds {
		got, err := p.Pick(t.Context(), b)
		require.NoError(t, err)
		require.NotNil(t, got)
		id := got.FlowKey().ID
		served[id]++

		if id == "passthrough" {
			req := &fwksched.InferenceRequest{
				FairnessID:       id,
				RequestSizeBytes: promptTokens * fwkrequest.BytesPerToken,
			}
			resp := &fwkrh.Response{EndOfStream: true, ResponseSizeBytes: completionTokens * fwkrequest.BytesPerToken}
			p.ResponseBody(t.Context(), req, resp, nil)
		} else {
			complete(p, id, 0, promptTokens, completionTokens)
		}
	}

	assert.Equal(t, map[string]int{"passthrough": rounds / 2, "parsed": rounds / 2}, served)
}

// "busy" is served alone for 100 requests. A flow that then joins (new, or idle since early on)
// starts at the band's minimum virtual service instead of far behind, so it shares the next 20
// picks evenly rather than taking all of them.
func TestPick_JoiningFlowDoesNotBurst(t *testing.T) {
	for name, idleEarlier := range map[string]bool{"new flow": false, "flow returning from idle": true} {
		t.Run(name, func(t *testing.T) {
			p := newPolicy(t, "")
			now := time.Now()
			if idleEarlier {
				complete(p, "joiner", 0, 100, 0)
			}
			pickAndComplete(t, p, band(queue("busy", 0, now, nil)), 100)

			served := pickAndComplete(t, p, band(queue("busy", 0, now, nil), queue("joiner", 0, now, nil)), 20)

			assert.InDelta(t, 10, served["joiner"], 1, "served: %v", served)
		})
	}
}

// The registry calls NewState each time it provisions a band, and a band that was removed while
// idle is provisioned again when its priority comes back. Flows keep their virtual service until
// the idle TTL, so the floor must survive too: a flow that joins the re-provisioned band starts
// level with "busy" instead of taking every pick until it catches up.
func TestPick_JoiningFlowDoesNotBurstAfterBandReprovisioned(t *testing.T) {
	p := newPolicy(t, "")
	now := time.Now()
	first := band(queue("busy", 0, now, nil))
	first.PolicyStateV = p.NewState(context.Background())
	pickAndComplete(t, p, first, 100)

	reprovisioned := band(queue("busy", 0, now, nil), queue("joiner", 0, now, nil))
	reprovisioned.PolicyStateV = p.NewState(context.Background())
	served := pickAndComplete(t, p, reprovisioned, 20)

	assert.InDelta(t, 10, served["joiner"], 1, "served: %v", served)
}

// Each priority has its own floor, so serving band 0 does not raise a new flow in band 10.
func TestPick_FloorIsPerPriority(t *testing.T) {
	p := newPolicy(t, "")
	now := time.Now()
	pickAndComplete(t, p, band(queue("busy", 0, now, nil)), 100)

	_, err := p.Pick(context.Background(), band(queue("joiner", 10, now, nil)))

	require.NoError(t, err)
	assert.Zero(t, p.stateFor(flowcontrol.FlowKey{ID: "joiner", Priority: 10}).virtualService)
}

// When Pick raises a joining flow, the gauge shows the raised value before any of the
// flow's requests complete.
func TestPick_PublishesRaise(t *testing.T) {
	p := newPolicy(t, "")
	now := time.Now()
	pickAndComplete(t, p, band(queue("busy", 0, now, nil)), 10)

	_, err := p.Pick(context.Background(), band(queue("busy", 0, now, nil), queue("joiner", 0, now, nil)))

	require.NoError(t, err)
	floor := p.floorFor(0).virtualService
	assert.InDelta(t, floor, testutil.ToFloat64(p.vserviceGauge.WithLabelValues("joiner", "0")), 1e-9)
	assert.Positive(t, floor)
}

// Raising a flow to the minimum never lowers one that is ahead of it.
func TestCatchUp_NeverLowers(t *testing.T) {
	s := &flowState{}
	s.charge(900, time.Now())

	vs, raised := s.catchUp(100, time.Now())
	assert.InDelta(t, 900.0, vs, 1e-9)
	assert.False(t, raised)
}

// A tenant's flows at different priorities have separate virtual service, so heavy use in band 0
// does not count against it in band 10.
func TestPick_BandsAreSeparate(t *testing.T) {
	p := newPolicy(t, "")
	complete(p, "tenant", 0, 500, 0)
	complete(p, "other", 10, 100, 0)
	now := time.Now()

	got, err := p.Pick(context.Background(), band(queue("tenant", 10, now, nil), queue("other", 10, now, nil)))

	require.NoError(t, err)
	assert.Equal(t, "tenant", got.FlowKey().ID)
}

func TestPick_NoCandidates(t *testing.T) {
	p := newPolicy(t, "")

	got, err := p.Pick(context.Background(), nil)
	require.NoError(t, err)
	assert.Nil(t, got, "nil band")

	empty := &fwkfcmocks.MockFlowQueueAccessor{LenV: 0, FlowKeyV: flowcontrol.FlowKey{ID: "drained"}}
	got, err = p.Pick(context.Background(), band(empty))
	require.NoError(t, err)
	assert.Nil(t, got, "empty queue")
}

// Flows untouched for longer than idleTtlSeconds are dropped.
func TestPrune_DropsIdleFlows(t *testing.T) {
	p := newPolicy(t, `{"idleTtlSeconds":100}`)
	later := time.Now().Add(150 * time.Second)
	complete(p, "stale", 0, 10, 0)
	complete(p, "fresh", 0, 10, 0)
	_, _ = p.stateFor(flowcontrol.FlowKey{ID: "fresh"}).catchUp(0, later)

	p.prune(later)

	_, staleOK := p.state.Load(flowcontrol.FlowKey{ID: "stale"})
	_, freshOK := p.state.Load(flowcontrol.FlowKey{ID: "fresh"})
	assert.False(t, staleOK)
	assert.True(t, freshOK)
}

// One instance per priority band is normal, so two instances must register their collectors in
// one registry without colliding.
func TestTwoInstances_ShareARegistry(t *testing.T) {
	handle := fwkplugin.NewEppHandle(context.Background(),
		func() []types.NamespacedName { return nil }, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))

	_, err := WeightedFairShareFairnessPolicyFactory("band-a", nil, handle)
	require.NoError(t, err)
	_, err = WeightedFairShareFairnessPolicyFactory("band-b", nil, handle)
	require.NoError(t, err)
}

const estimateParams = `{"chargeEstimateAtDispatch":true,"estimateTtlSeconds":60}`

// requestQueue is a one-request queue whose head carries a request ID and a tokenized prompt.
func requestQueue(id, requestID string, promptTokens int, enqueued time.Time) flowcontrol.FlowQueueAccessor {
	key := flowcontrol.FlowKey{ID: id}
	return &fwkfcmocks.MockFlowQueueAccessor{
		LenV:     1,
		FlowKeyV: key,
		PeekV: &fwkfcmocks.MockQueueItemAccessor{
			EnqueueTimeV: enqueued,
			OriginalRequestV: &fwkfcmocks.MockFlowControlRequest{
				FlowKeyV: key,
				InferenceRequestV: &fwksched.InferenceRequest{
					FairnessID: id, RequestID: requestID, Body: tokenizedBody(promptTokens),
				},
			},
		},
	}
}

// completeRequest reports the end of stream of request requestID in flow "alpha".
func completeRequest(p *weightedFairShare, requestID string, promptTokens, completionTokens int) {
	endRequest(p, requestID, fwkrh.TerminationCauseNatural, promptTokens, completionTokens)
}

// endRequest ends a request with the given cause and reported token counts.
func endRequest(p *weightedFairShare, requestID string, cause fwkrh.TerminationCause, promptTokens, completionTokens int) {
	req := &fwksched.InferenceRequest{FairnessID: "alpha", RequestID: requestID}
	resp := &fwkrh.Response{EndOfStream: true, TerminationCause: cause}
	resp.Usage.PromptTokens = promptTokens
	resp.Usage.CompletionTokens = completionTokens
	p.ResponseBody(context.Background(), req, resp, nil)
}

// Pick charges the prompt plus the prior output estimate; completion leaves the actual cost.
func TestEstimate_ChargedAtPickAndSettledAtCompletion(t *testing.T) {
	p := newPolicy(t, estimateParams)

	_, err := p.Pick(context.Background(), band(requestQueue("alpha", "r1", 100, time.Now())))
	require.NoError(t, err)
	assert.Equal(t, 100.0+2*priorOutputTokens, virtualService(p, "alpha"))

	completeRequest(p, "r1", 100, 50)
	assert.Equal(t, 200.0, virtualService(p, "alpha"))
}

// The output estimate follows the flow's completed requests.
func TestEstimate_UsesMeanCompletedOutput(t *testing.T) {
	p := newPolicy(t, estimateParams)
	_, _ = p.Pick(context.Background(), band(requestQueue("alpha", "r1", 0, time.Now())))
	completeRequest(p, "r1", 0, 10)
	_, _ = p.Pick(context.Background(), band(requestQueue("alpha", "r2", 0, time.Now())))
	completeRequest(p, "r2", 0, 30)
	before := virtualService(p, "alpha")

	_, _ = p.Pick(context.Background(), band(requestQueue("alpha", "r3", 0, time.Now())))

	assert.Equal(t, 2*20.0, virtualService(p, "alpha")-before)
}

// With requests in flight and none completed, the flow just served loses the next Pick.
func TestEstimate_InFlightDispatchCountsAgainstTheFlow(t *testing.T) {
	now := time.Now()
	for name, tc := range map[string]struct {
		params string
		want   string
	}{
		"estimate_on":  {params: estimateParams, want: "light"},
		"estimate_off": {params: `{}`, want: "heavy"},
	} {
		t.Run(name, func(t *testing.T) {
			p := newPolicy(t, tc.params)
			heavy := requestQueue("heavy", "h1", 100, now.Add(-time.Second))
			b := band(heavy, requestQueue("light", "l1", 100, now))
			first, err := p.Pick(context.Background(), b)
			require.NoError(t, err)
			require.Equal(t, "heavy", first.FlowKey().ID)
			heavy.(*fwkfcmocks.MockFlowQueueAccessor).PeekV.(*fwkfcmocks.MockQueueItemAccessor).
				OriginalRequestV.(*fwkfcmocks.MockFlowControlRequest).InferenceRequestV.RequestID = "h2"

			second, err := p.Pick(context.Background(), b)

			require.NoError(t, err)
			assert.Equal(t, tc.want, second.FlowKey().ID)
		})
	}
}

// A request served by another band than its own priority is settled in the band that served it.
func TestEstimate_SettledInTheServedBand(t *testing.T) {
	p := newPolicy(t, estimateParams)
	_, _ = p.Pick(context.Background(), band(requestQueue("alpha", "r1", 0, time.Now())))

	req := &fwksched.InferenceRequest{
		FairnessID: "alpha", RequestID: "r1", Objectives: fwksched.RequestObjectives{Priority: 10},
	}
	resp := &fwkrh.Response{EndOfStream: true}
	resp.Usage.CompletionTokens = 30
	p.ResponseBody(context.Background(), req, resp, nil)

	assert.Equal(t, 60.0, virtualService(p, "alpha"))
	_, charged := p.state.Load(flowcontrol.FlowKey{ID: "alpha", Priority: 10})
	assert.False(t, charged)

	_, _ = p.Pick(context.Background(), band(requestQueue("alpha", "r2", 0, time.Now())))
	assert.Equal(t, 120.0, virtualService(p, "alpha"), "the estimate follows the output of r1")
}

// A request picked again before dispatch is charged once.
func TestEstimate_RepeatedPickChargesOnce(t *testing.T) {
	p := newPolicy(t, estimateParams)
	b := band(requestQueue("alpha", "r1", 100, time.Now()))

	_, _ = p.Pick(context.Background(), b)
	_, _ = p.Pick(context.Background(), b)

	assert.Equal(t, 100.0+2*priorOutputTokens, virtualService(p, "alpha"))
}

// A request cut before any output is charged its prompt, unless the model server refused it.
func TestEstimate_CutRequestPaysItsPrompt(t *testing.T) {
	ok := map[string]string{":status": "200"}
	tests := map[string]struct {
		cause   fwkrh.TerminationCause
		headers map[string]string
		expired bool
		want    float64
	}{
		"disconnect":                     {cause: fwkrh.TerminationCauseClientDisconnect, want: 6000},
		"disconnect after the TTL":       {cause: fwkrh.TerminationCauseClientDisconnect, expired: true, want: 6000},
		"disconnect from an error":       {cause: fwkrh.TerminationCauseClientDisconnect, headers: map[string]string{":status": "503"}},
		"evicted":                        {cause: fwkrh.TerminationCauseEvicted, want: 6000},
		"not observed":                   {cause: fwkrh.TerminationCauseNotObserved, want: 6000},
		"error after headers":            {cause: fwkrh.TerminationCauseError, headers: ok, want: 6000},
		"error before headers":           {cause: fwkrh.TerminationCauseError, want: 6000},
		"error with a refusal":           {cause: fwkrh.TerminationCauseError, headers: map[string]string{":status": "429"}},
		"error with a gRPC refusal":      {cause: fwkrh.TerminationCauseError, headers: map[string]string{":status": "200", "grpc-status": "8"}},
		"natural end without any output": {cause: fwkrh.TerminationCauseNatural, headers: ok},
		"answered by the EPP":            {cause: fwkrh.TerminationCauseAnswered},
	}
	for name, tc := range tests {
		t.Run(name, func(t *testing.T) {
			p := newPolicy(t, estimateParams)
			now := time.Now()
			_, err := p.Pick(context.Background(), band(requestQueue("alpha", "r1", 6000, now)))
			require.NoError(t, err)
			if tc.expired {
				p.maybeExpireEstimates(now.Add(61 * time.Second))
				require.Zero(t, virtualService(p, "alpha"))
			}
			req := &fwksched.InferenceRequest{FairnessID: "alpha", RequestID: "r1", RequestSizeBytes: 6000 * fwkrequest.BytesPerToken}
			p.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: tc.cause, Headers: tc.headers}, nil)
			assert.Equal(t, tc.want, virtualService(p, "alpha"))
		})
	}
}

// Without the option a cut request that reported nothing is still charged nothing.
func TestCutRequest_OptionOff(t *testing.T) {
	p := newPolicy(t, `{}`)
	req := &fwksched.InferenceRequest{FairnessID: "alpha", RequestID: "r1", Body: tokenizedBody(6000)}
	p.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseClientDisconnect}, nil)
	assert.Zero(t, virtualService(p, "alpha"))
}

// The tokenized prompt, known only after dispatch, replaces the size-based estimate at a cut.
func TestEstimate_CutRequestUsesTokenizedPrompt(t *testing.T) {
	p := newPolicy(t, estimateParams)
	_, err := p.Pick(context.Background(), band(requestQueue("alpha", "r1", 350000, time.Now())))
	require.NoError(t, err)
	req := &fwksched.InferenceRequest{FairnessID: "alpha", RequestID: "r1", RequestSizeBytes: 1400000, Body: tokenizedBody(1000)}
	p.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: true, TerminationCause: fwkrh.TerminationCauseClientDisconnect}, nil)
	assert.Equal(t, 1000.0, virtualService(p, "alpha"))
}

// A cut request that reported more than its prompt pays what it reported, once.
func TestEstimate_CutRequestWithOutput(t *testing.T) {
	p := newPolicy(t, estimateParams)
	_, err := p.Pick(context.Background(), band(requestQueue("alpha", "r1", 100, time.Now())))
	require.NoError(t, err)
	endRequest(p, "r1", fwkrh.TerminationCauseClientDisconnect, 100, 30)
	assert.Equal(t, 100.0+2*30, virtualService(p, "alpha"))
}

// Requests without a finished answer say nothing about how long the flow's answers are.
func TestEstimate_MeanIgnoresUnfinishedRequests(t *testing.T) {
	tests := map[string]fwkrh.Response{
		"disconnect":   {TerminationCause: fwkrh.TerminationCauseClientDisconnect},
		"evicted":      {TerminationCause: fwkrh.TerminationCauseEvicted},
		"error":        {TerminationCause: fwkrh.TerminationCauseError},
		"answered":     {TerminationCause: fwkrh.TerminationCauseAnswered},
		"not observed": {TerminationCause: fwkrh.TerminationCauseNotObserved},
		"refused":      {TerminationCause: fwkrh.TerminationCauseNatural, Headers: map[string]string{":status": "429"}},
	}
	for name, resp := range tests {
		t.Run(name, func(t *testing.T) {
			p := newPolicy(t, estimateParams)
			completeRequest(p, "done", 100, 50)
			resp.EndOfStream = true
			for range 4 {
				p.ResponseBody(context.Background(), &fwksched.InferenceRequest{FairnessID: "alpha", RequestID: "unfinished"}, &resp, nil)
			}
			before := virtualService(p, "alpha")
			_, err := p.Pick(context.Background(), band(requestQueue("alpha", "r1", 100, time.Now())))
			require.NoError(t, err)
			assert.Equal(t, 100.0+2*50, virtualService(p, "alpha")-before)
		})
	}
}

// An estimate whose request never reaches end of stream is refunded after the TTL.
func TestEstimate_RefundedAfterTTL(t *testing.T) {
	p := newPolicy(t, estimateParams)
	now := time.Now()
	_, _ = p.Pick(context.Background(), band(requestQueue("alpha", "r1", 100, now)))

	p.maybeExpireEstimates(now.Add(30 * time.Second))
	assert.Equal(t, 100.0+2*priorOutputTokens, virtualService(p, "alpha"), "within the TTL")

	p.maybeExpireEstimates(now.Add(61 * time.Second))
	assert.Zero(t, virtualService(p, "alpha"))
	completeRequest(p, "r1", 100, 0)
	assert.Equal(t, 100.0, virtualService(p, "alpha"), "a late completion is charged once")
}

// A weight change between Pick and completion applies to the actual cost only: the estimate is
// taken back as it was charged.
func TestEstimate_SettledAcrossWeightChange(t *testing.T) {
	for _, tc := range []struct {
		name          string
		before, after float64
	}{
		{"raised", 1, 4},
		{"lowered", 4, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := newPolicy(t, estimateParams)
			now := time.Now()
			setWeight := func(w float64) { p.cfg.FlowWeights = map[string]float64{"alpha": w} }

			setWeight(tc.before)
			_, _ = p.Pick(context.Background(), band(requestQueue("alpha", "r1", 100, now)))
			setWeight(tc.after)
			completeRequest(p, "r1", 100, 50)
			assert.InDelta(t, 200/tc.after, virtualService(p, "alpha"), 1e-9, "settled at completion")

			setWeight(tc.before)
			_, _ = p.Pick(context.Background(), band(requestQueue("alpha", "r2", 100, now)))
			setWeight(tc.after)
			p.maybeExpireEstimates(now.Add(61 * time.Second))
			assert.InDelta(t, 200/tc.after, virtualService(p, "alpha"), 1e-9, "refunded after the TTL")
		})
	}
}

// BenchmarkPickAndComplete measures one dispatch and its completion, with and without the
// estimate charged at Pick.
func BenchmarkPickAndComplete(b *testing.B) {
	for _, estimate := range []bool{false, true} {
		for _, numQueues := range []int{1, 8, 64} {
			b.Run(fmt.Sprintf("estimate=%t/queues=%d", estimate, numQueues), func(b *testing.B) {
				params := fmt.Sprintf(`{"chargeEstimateAtDispatch":%t}`, estimate)
				plugin, err := WeightedFairShareFairnessPolicyFactory("bench",
					json.NewDecoder(bytes.NewReader([]byte(params))), nil)
				require.NoError(b, err)
				p := plugin.(*weightedFairShare)
				now := time.Now()
				heads := make([]*fwksched.InferenceRequest, numQueues)
				queues := make([]flowcontrol.FlowQueueAccessor, numQueues)
				for i := range numQueues {
					id := fmt.Sprintf("flow-%d", i)
					queues[i] = requestQueue(id, id+"-0", 100, now)
					heads[i] = queues[i].Peek().OriginalRequest().InferenceRequest()
				}
				bnd := band(queues...)
				ctx := context.Background()
				resp := &fwkrh.Response{EndOfStream: true}
				resp.Usage.PromptTokens, resp.Usage.CompletionTokens = 100, 50
				n := 0
				b.ReportAllocs()
				for b.Loop() {
					q, err := p.Pick(ctx, bnd)
					if err != nil || q == nil {
						b.Fatal(err)
					}
					req := q.Peek().OriginalRequest().InferenceRequest()
					p.ResponseBody(ctx, req, resp, nil)
					n++
					req.RequestID = fmt.Sprintf("%s-%d", req.FairnessID, n)
				}
			})
		}
	}
}
