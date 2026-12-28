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

package epp

import (
	"context"
	"fmt"
	"strings"
	"testing"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"
	crmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/flowcontrol/fairness/weightedfairshare"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
)

// weightedFairShareConfig routes paths the OpenAI parser claims to it and every other path to the
// passthrough parser, and shares priority 2 with the weighted fair share policy.
var weightedFairShareConfig = fmt.Sprintf(`
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
- flowControl
plugins:
- type: openai-parser
- type: passthrough-parser
- type: mock-metrics-source
- type: random-picker
- type: %[1]s
requestHandler:
  parsers:
  - pluginRef: openai-parser
  - pluginRef: passthrough-parser
dataLayer:
  injectDefaults: false
  sources:
  - pluginRef: mock-metrics-source
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: random-picker
flowControl:
  priorityBands:
  - priority: 2
    fairnessPolicyRef: %[1]s
`, weightedfairshare.WeightedFairShareFairnessPolicyType)

func TestWeightedFairShareStreamingUsage(t *testing.T) {
	for _, tc := range []struct {
		name        string
		usage       string
		wantService float64
	}{
		// Flow control on the default utilization-detector registers inflight-load-producer, whose
		// TokenizedPrompt dependency runs the estimate token producer: 3 prompt tokens at a cost
		// of 1 each on top of 3 streamed events at 2 each.
		{name: "without_usage", wantService: 9},
		{
			name:        "reported_usage",
			usage:       `,"usage":{"prompt_tokens":0,"completion_tokens":10,"total_tokens":10}`,
			wantService: 20,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Isolate the policy's per-instance collectors between harness runs.
			registry := crmetrics.Registry
			crmetrics.Registry = prometheus.NewRegistry()
			t.Cleanup(func() { crmetrics.Registry = registry })

			h := eppharness.NewTestHarness(t.Context(), t, eppharness.WithStandardMode(), eppharness.WithConfigText(weightedFairShareConfig)).WithBaseResources()
			pods := []eppharness.PodState{eppharness.P(0, 0, 0.1, modelMyModelTarget)}
			h.WithPods(pods).WaitForSync(len(pods), modelMyModel).WaitForMetricsDelivery()

			requests := fwkepp.ReqRaw(map[string]string{
				":method":                    "POST",
				":path":                      "/v1/chat/completions",
				"content-type":               "application/json",
				reqcommon.RequestIDHeaderKey: tc.name,
				metadata.ObjectiveKey:        modelMyModel,
				metadata.FlowFairnessIDKey:   "alpha",
			}, fmt.Sprintf(`{"model":%q,"stream":true,"messages":[{"role":"user","content":"hello"}]}`, modelMyModel))
			requests = append(requests, ReqResponseOnly(
				map[string]string{"content-type": "text/event-stream", ":status": "200"},
				"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n",
				"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"}}]}\n\n",
				fmt.Sprintf("data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]%s}\n\n", tc.usage),
				"data: [DONE]\n\n",
			)...)

			responses, err := fwkepp.StreamedRequest(t, h.Client, requests, len(requests))
			require.NoError(t, err)
			require.Len(t, responses, len(requests))

			h.ExpectMetrics(map[string]string{
				"llm_d_epp_weighted_fair_share_virtual_service": fmt.Sprintf(`
# HELP llm_d_epp_weighted_fair_share_virtual_service [ALPHA] Virtual service per fairness flow: charged cost divided by weight.
# TYPE llm_d_epp_weighted_fair_share_virtual_service gauge
llm_d_epp_weighted_fair_share_virtual_service{flow_id="alpha",policy="%s",priority="2"} %g
`, weightedfairshare.WeightedFairShareFairnessPolicyType, tc.wantService),
			})
		})
	}
}

// A response on a path only the passthrough parser handles reports no usage and no events. The
// policy charges it from its size, and charges a response with an error status nothing.
func TestWeightedFairSharePassthroughResponse(t *testing.T) {
	requestBody := fmt.Sprintf(`{"model":%q,"messages":[[{"role":"user","content":"hello"}]]}`, modelMyModel)
	// The usage block is not read on a passthrough route, so the charge follows the body sizes alone.
	responseBody := `{"id":"chatcmpl-batch","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hello world"},"finish_reason":"stop"}],"usage":{"prompt_tokens":999,"completion_tokens":999,"total_tokens":1998}}`
	chargedBySize := float64(len(requestBody)/fwkrequest.BytesPerToken + 2*(len(responseBody)/fwkrequest.BytesPerToken))

	for _, tc := range []struct {
		name        string
		status      string
		wantService float64
	}{
		{name: "ok_response_charged_by_size", status: "200", wantService: chargedBySize},
		{name: "server_error_not_charged", status: "500", wantService: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Isolate the policy's per-instance collectors between harness runs.
			registry := crmetrics.Registry
			crmetrics.Registry = prometheus.NewRegistry()
			t.Cleanup(func() { crmetrics.Registry = registry })

			h := eppharness.NewTestHarness(t.Context(), t, eppharness.WithStandardMode(), eppharness.WithConfigText(weightedFairShareConfig)).WithBaseResources()
			pods := []eppharness.PodState{eppharness.P(0, 0, 0.1, modelMyModelTarget)}
			h.WithPods(pods).WaitForSync(len(pods), modelMyModel).WaitForMetricsDelivery()

			requests := fwkepp.ReqRaw(map[string]string{
				":method":                    "POST",
				":path":                      "/v1/chat/completions/batch",
				"content-type":               "application/json",
				reqcommon.RequestIDHeaderKey: tc.name,
				metadata.ObjectiveKey:        modelMyModel,
				metadata.FlowFairnessIDKey:   "alpha",
			}, requestBody)
			requests = append(requests, ReqResponseOnly(
				map[string]string{"content-type": "application/json", ":status": tc.status},
				responseBody,
			)...)

			responses, err := fwkepp.StreamedRequest(t, h.Client, requests, len(requests))
			require.NoError(t, err)
			require.Len(t, responses, len(requests))

			h.ExpectMetrics(map[string]string{
				"llm_d_epp_weighted_fair_share_virtual_service": fmt.Sprintf(`
# HELP llm_d_epp_weighted_fair_share_virtual_service [ALPHA] Virtual service per fairness flow: charged cost divided by weight.
# TYPE llm_d_epp_weighted_fair_share_virtual_service gauge
llm_d_epp_weighted_fair_share_virtual_service{flow_id="alpha",policy="%s",priority="2"} %g
`, weightedfairshare.WeightedFairShareFairnessPolicyType, tc.wantService),
			})
		})
	}
}

// A stream that ends before any response, as when the client disconnects during prefill. Envoy
// resets the ext_proc stream, or half-closes it first, which the EPP reports as an error.
func TestWeightedFairShareCutBeforeResponse(t *testing.T) {
	// The estimate token producer counts four bytes of role and message text per token.
	const words, promptTokens = 1000, 1001
	estimateConfig := strings.Replace(weightedFairShareConfig, "requestHandler:", `  parameters:
    chargeEstimateAtDispatch: true
requestHandler:`, 1)
	require.NotEqual(t, weightedFairShareConfig, estimateConfig)

	for _, tc := range []struct {
		name        string
		config      string
		halfClose   bool
		wantService float64
	}{
		{name: "reset", config: estimateConfig, wantService: promptTokens},
		{name: "half_close", config: estimateConfig, halfClose: true, wantService: promptTokens},
		{name: "reset_option_off", config: weightedFairShareConfig, wantService: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Isolate the policy's per-instance collectors between harness runs.
			registry := crmetrics.Registry
			crmetrics.Registry = prometheus.NewRegistry()
			t.Cleanup(func() { crmetrics.Registry = registry })

			h := eppharness.NewTestHarness(t.Context(), t, eppharness.WithStandardMode(), eppharness.WithConfigText(tc.config)).WithBaseResources()
			pods := []eppharness.PodState{eppharness.P(0, 0, 0.1, modelMyModelTarget)}
			h.WithPods(pods).WaitForSync(len(pods), modelMyModel).WaitForMetricsDelivery()

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			stream, err := extProcPb.NewExternalProcessorClient(h.GRPCConn()).Process(ctx)
			require.NoError(t, err)
			requests := fwkepp.ReqRaw(map[string]string{
				":method":                    "POST",
				":path":                      "/v1/chat/completions",
				"content-type":               "application/json",
				reqcommon.RequestIDHeaderKey: tc.name,
				metadata.ObjectiveKey:        modelMyModel,
				metadata.FlowFairnessIDKey:   "alpha",
			}, fmt.Sprintf(`{"model":%q,"stream":true,"messages":[{"role":"user","content":%q}]}`,
				modelMyModel, strings.Repeat("the ", words)))
			// Answers to every request message mean that the request was routed to a pod.
			_, err = fwkepp.StreamedRequest(t, stream, requests, len(requests))
			require.NoError(t, err)

			if tc.halfClose {
				require.NoError(t, stream.CloseSend())
			} else {
				cancel()
			}

			h.ExpectMetrics(map[string]string{
				"llm_d_epp_weighted_fair_share_virtual_service": fmt.Sprintf(`
# HELP llm_d_epp_weighted_fair_share_virtual_service [ALPHA] Virtual service per fairness flow: charged cost divided by weight.
# TYPE llm_d_epp_weighted_fair_share_virtual_service gauge
llm_d_epp_weighted_fair_share_virtual_service{flow_id="alpha",policy="%s",priority="2"} %g
`, weightedfairshare.WeightedFairShareFairnessPolicyType, tc.wantService),
			})
		})
	}
}
