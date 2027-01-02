/*
Copyright 2025 The Kubernetes Authors.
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

// Package epp contains integration tests for the Endpoint Picker extension.
package epp

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/testing/protocmp"

	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	fwkepp "github.com/llm-d/llm-d-router/test/framework/epp"
	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
)

const (
	modelSheddable                  = "sql-lora-sheddable"
	modelSheddableTarget            = "sql-lora-1fdg3"
	modelDirect                     = "direct-model"
	modelToBeWritten                = "model-to-be-rewritten"
	modelAfterRewrite               = "rewritten-model"
	inferenceObjectiveWithPriority4 = "inference-objective-with-priority-4"
)

func TestMain(m *testing.M) { os.Exit(eppharness.Run(m)) }

func TestFullDuplexStreamed_KubeInferenceObjectiveRequest(t *testing.T) {
	// executionModes defines the permutations of EPP deployment modes to test.
	executionModes := []struct {
		name               string
		mode               eppharness.RunMode
		standaloneStrategy eppharness.StandaloneStrategy
	}{
		{name: "Standard", mode: eppharness.ModeStandard},
		{name: "Standalone-NoCRD", mode: eppharness.ModeStandalone, standaloneStrategy: eppharness.StrategyNoCRD},
		{name: "Standalone-WithCRD", mode: eppharness.ModeStandalone, standaloneStrategy: eppharness.StrategyWithCRD},
	}

	for _, executionMode := range executionModes {
		t.Run(executionMode.name, func(t *testing.T) {
			// Determine if we are running in the standalone mode without CRDs
			isNoCRD := executionMode.mode == eppharness.ModeStandalone && executionMode.standaloneStrategy == eppharness.StrategyNoCRD

			// Helper function to override priority to 0 when in NoCRD mode
			prio := func(p int) int {
				if isNoCRD {
					return 0
				}
				return p
			}

			hermeticTests := []testCase{
				{
					name:     "select lora despite higher kv cache (affinity)",
					requests: fwkepp.ReqLLM(eppharness.Logger(), "test3", modelSQLLora, modelSQLLoraTarget),
					pods: []eppharness.PodState{
						eppharness.P(0, 4, 0.2, "foo", "bar"),
						eppharness.P(1, 4, 0.4, "foo", modelSQLLoraTarget), // Winner (Affinity overrides KV)
						eppharness.P(2, 4, 0.3, "foo"),
					},
					wantResponses: ExpectRouteTo("192.168.1.2:8000", modelSQLLoraTarget, "test3", prio(2)),
					wantMetrics: map[string]string{
						"llm_d_epp_request_total": eppharness.CleanMetric(eppharness.MetricReqTotal(modelSQLLora, modelSQLLoraTarget, prio(2))),
					},
				},
				{
					name: "passthrough parser success",
					configText: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: queue-scorer
    type: endpoint-attribute-scorer
    parameters:
      attributeKey: WaitingQueueSize
      algorithm:
        type: linear_lower_is_better
        normalization:
          adaptiveRange: {}
  - name: kv-cache-utilization-scorer
    type: endpoint-attribute-scorer
    parameters:
      attributeKey: KVCacheUsagePercent
      algorithm:
        type: linear_lower_is_better
        normalization:
          fixedRange:
            min: 0
            max: 1
  - type: passthrough-parser
  - type: mock-metrics-source
  - type: core-metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: queue-scorer
      - pluginRef: kv-cache-utilization-scorer
requestHandler:
  parsers:
  - pluginRef: passthrough-parser
dataLayer:
  injectDefaults: false
  sources:
  - pluginRef: mock-metrics-source
`,
					requests: fwkepp.ReqRaw(
						map[string]string{
							"hi":                         "mom",
							reqcommon.RequestIDHeaderKey: "test-request-id",
							metadata.ObjectiveKey:        modelMyModel, // With passthrough parser, the objective key can still be used to specify priority.
						},
						"passthrough-parser",
					),
					pods: []eppharness.PodState{
						eppharness.P(0, 3, 0.2),
						eppharness.P(1, 0, 0.1), // Winner
						eppharness.P(2, 10, 0.2),
					},
					wantResponses: ExpectPassthroughRouteTo("192.168.1.2:8000", []byte("passthrough-parser")),
					wantMetrics: map[string]string{
						"llm_d_epp_request_total":   eppharness.CleanMetric(eppharness.MetricReqTotal("", "", prio(2))),
						"llm_d_epp_ready_endpoints": eppharness.CleanMetric(eppharness.MetricReadyPods(3)),
					},
				},
				{
					name:               "do not shed requests without flow control",
					withoutFlowControl: true,
					requests:           fwkepp.ReqLLM(eppharness.Logger(), "test4", modelSQLLora, modelSQLLoraTarget),
					pods: []eppharness.PodState{
						eppharness.P(0, 6, 0.2, "foo", "bar", modelSQLLoraTarget), // Winner (Lowest saturated)
						eppharness.P(1, 0, 1.0, "foo"),
						eppharness.P(2, 10, 0.9, "foo"),
					},
					wantResponses: ExpectRouteTo("192.168.1.1:8000", modelSQLLoraTarget, "test4", prio(2)),
					wantMetrics: map[string]string{
						"llm_d_epp_request_total": eppharness.CleanMetric(eppharness.MetricReqTotal(modelSQLLora, modelSQLLoraTarget, prio(2))),
					},
				},

				// --- Error Handling & Edge Cases ----
				{
					name: "invalid json body",
					requests: fwkepp.ReqRaw(
						map[string]string{"hi": "mom", reqcommon.RequestIDHeaderKey: "test-request-id"},
						"no healthy upstream",
					),
					pods: []eppharness.PodState{
						eppharness.P(0, 0, 0.2, "foo", "bar"),
					},
					wantResponses: ExpectReject(
						envoyTypePb.StatusCode_BadRequest,
						"error extracting request body: invalid character 'o' in literal null (expecting 'u')",
						"test-request-id",
					),
				},
				{
					name: "split body across chunks",
					requests: fwkepp.ReqRaw(
						map[string]string{
							"hi":                         "mom",
							metadata.ObjectiveKey:        modelSheddable,
							metadata.ModelNameRewriteKey: modelSheddableTarget,
							reqcommon.RequestIDHeaderKey: "test-request-id",
						},
						`{"max_tokens":100,"model":"sql-lo`,
						`ra-sheddable","prompt":"test6","temperature":0}`,
					),
					pods: []eppharness.PodState{
						eppharness.P(0, 4, 0.2, "foo", "bar", modelSheddableTarget),
						eppharness.P(1, 4, 0.85, "foo", modelSheddableTarget),
					},
					wantResponses: ExpectRouteTo("192.168.1.1:8000", modelSheddableTarget, "test6", prio(0)),
					wantMetrics: map[string]string{
						"llm_d_epp_request_total": eppharness.CleanMetric(eppharness.MetricReqTotal(modelSheddable, modelSheddableTarget, prio(0))),
					},
				},
				{
					name: "images edits: multipart body split across chunks, routed unchanged",
					requests: fwkepp.ReqRaw(
						map[string]string{
							":path":                      "/v1/images/edits",
							"content-type":               "multipart/form-data; boundary=" + imagesEditsBoundary,
							reqcommon.RequestIDHeaderKey: "test-request-id",
						},
						imagesEditsBody[:40],
						imagesEditsBody[40:],
					),
					pods: []eppharness.PodState{
						eppharness.P(0, 3, 0.2),
						eppharness.P(1, 0, 0.1), // Winner (Low Queue, Low KV)
						eppharness.P(2, 10, 0.2),
					},
					wantResponses: expectImagesEditsRouteTo("192.168.1.2:8000"),
				},
				{
					name: "images edits: non-multipart content-type rejected",
					requests: fwkepp.ReqRaw(
						map[string]string{
							":path":                      "/v1/images/edits",
							"content-type":               "application/json",
							reqcommon.RequestIDHeaderKey: "test-request-id",
						},
						`{"model":"my-model","prompt":"edit"}`,
					),
					wantResponses: ExpectReject(envoyTypePb.StatusCode_BadRequest,
						"images edits request must have a multipart/form-data content-type", "test-request-id"),
				},
				{
					name: "no backend pods available",
					requests: fwkepp.ReqHeaderOnly(map[string]string{
						"content-type":               "application/json",
						reqcommon.RequestIDHeaderKey: "test-request-id",
					}),
					pods:               nil,
					wantResponses:      ExpectRejectNoEndpoints("test-request-id"),
					ignoreErrorMessage: true,
				},
				{
					name: "request missing model field",
					requests: fwkepp.ReqRaw(
						map[string]string{"content-type": "application/json", reqcommon.RequestIDHeaderKey: "test-request-id"},
						`{"prompt":"hello world"}`,
					),
					wantResponses: ExpectReject(envoyTypePb.StatusCode_BadRequest,
						"model not found in request body", "test-request-id"),
				},
				{
					name: "messages API rejection uses the Anthropic envelope",
					requests: fwkepp.ReqRaw(
						map[string]string{":path": "/v1/messages", "content-type": "application/json", reqcommon.RequestIDHeaderKey: "test-request-id"},
						`{"model":"my-model","max_tokens":8}`,
					),
					wantResponses: ExpectRejectAnthropic(envoyTypePb.StatusCode_BadRequest,
						"no parser registered matching path suffix for: /v1/messages", "test-request-id"),
				},

				// --- Subsetting & Metadata ---
				{
					name: "subsetting: select best from subset",
					// Only pods in the subset list are eligible.
					requests: ReqSubset("test2", modelSQLLora, modelSQLLoraTarget,
						"192.168.1.1:8000", "192.168.1.2:8000", "192.168.1.3:8000"),
					pods: []eppharness.PodState{
						eppharness.P(0, 0, 0.2, "foo"),
						eppharness.P(1, 0, 0.1, "foo", modelSQLLoraTarget), // Winner (Low Queue + Matches Subset)
						eppharness.P(2, 10, 0.2, "foo"),
					},
					wantResponses: ExpectRouteTo("192.168.1.2:8000", modelSQLLoraTarget, "test2", prio(2)),
				},
				{
					name:     "subsetting: partial match",
					requests: ReqSubset("test2", modelSQLLora, modelSQLLoraTarget, "192.168.1.3:8000"),
					pods: []eppharness.PodState{
						eppharness.P(0, 0, 0.2, "foo"),
						eppharness.P(1, 0, 0.1, "foo", modelSQLLoraTarget),
						eppharness.P(2, 10, 0.2, "foo"), // Winner (Matches Subset, despite load)
					},
					wantResponses: ExpectRouteTo("192.168.1.3:8000", modelSQLLoraTarget, "test2", prio(2)),
				},
				{
					name:     "subsetting: no pods match",
					requests: ReqSubset("test2", modelSQLLora, modelSQLLoraTarget, "192.168.1.99:8000"),
					pods: []eppharness.PodState{
						eppharness.P(0, 0, 0.2, "foo"),
						eppharness.P(1, 0, 0.1, "foo", modelSQLLoraTarget),
					},
					wantResponses:      ExpectRejectNoEndpoints("test-request-id"),
					ignoreErrorMessage: true,
				},

				// --- Request Modification (Passthrough & Rewrite) ---
				{
					name: "passthrough: model not in objectives",
					requests: fwkepp.ReqRaw(
						map[string]string{
							"hi":                         "mom",
							metadata.ObjectiveKey:        modelDirect,
							metadata.ModelNameRewriteKey: modelDirect,
							reqcommon.RequestIDHeaderKey: "test-request-id",
						},
						`{"max_tokens":100,"model":"direct-`,
						`model","prompt":"test6","temperature":0}`,
					),
					pods: []eppharness.PodState{
						eppharness.P(0, 4, 0.2, "foo", "bar", modelSheddableTarget),
					},
					wantResponses: ExpectRouteTo("192.168.1.1:8000", modelDirect, "test6", prio(2)),
					wantMetrics: map[string]string{
						"llm_d_epp_request_total": eppharness.CleanMetric(eppharness.MetricReqTotal(modelDirect, modelDirect, prio(2))),
					},
				},
				{
					name:     "rewrite request model",
					requests: fwkepp.ReqLLM(eppharness.Logger(), "test-rewrite", modelToBeWritten, modelToBeWritten),
					pods: []eppharness.PodState{
						eppharness.P(0, 0, 0.1, "foo", modelAfterRewrite),
					},
					wantResponses: ExpectRouteTo("192.168.1.1:8000", modelAfterRewrite, "test-rewrite", prio(0)),
					wantMetrics: map[string]string{
						"llm_d_epp_request_total": eppharness.CleanMetric(eppharness.MetricReqTotal(modelToBeWritten, modelAfterRewrite, prio(0))),
					},
					requiresCRDs: true,
				},
				{
					name: "protocol: simple GET (header only)",
					requests: fwkepp.ReqHeaderOnly(map[string]string{
						"content-type": "text/event-stream",
						"status":       "200",
					}),
					pods:          []eppharness.PodState{eppharness.P(0, 0, 0, "foo")},
					wantResponses: nil,
				},
				{
					// No EndOfStream: the upgraded stream stays open with no body.
					// The scheduled response carries the destination; unchanged
					// single-line headers stay with Envoy's original request.
					name: "protocol: websocket upgrade routed at header time",
					requests: fwkepp.ReqRaw(map[string]string{
						":method":                    "GET",
						reqcommon.RequestIDHeaderKey: "test-request-id",
						"connection":                 "Upgrade",
						"upgrade":                    "websocket",
					}),
					pods:          []eppharness.PodState{eppharness.P(0, 0, 0, "foo")},
					wantResponses: fwkepp.NewRequestHeaderResponse("192.168.1.1:8000"),
				},

				{
					// The rejection must carry the no-endpoints dropped-reason,
					// like the body path's.
					name:               "protocol: websocket upgrade with no backend pods",
					withoutFlowControl: true,
					requests: fwkepp.ReqRaw(map[string]string{
						":method":                    "GET",
						reqcommon.RequestIDHeaderKey: "test-request-id",
						"connection":                 "Upgrade",
						"upgrade":                    "websocket",
					}),
					pods:               nil,
					wantResponses:      ExpectRejectNoEndpoints("test-request-id"),
					ignoreErrorMessage: true,
				},

				// --- Response Processing (Buffering & Streaming) ---
				{
					name: "response buffering: multi-chunk JSON",
					requests: ReqResponseOnly(
						map[string]string{"content-type": "application/json"},
						`{"max_tokens":100,"model":"sql-lo`,
						`ra-sheddable","prompt":"test6","temperature":0}`,
					),
					pods: []eppharness.PodState{eppharness.P(0, 4, 0.2, modelSheddableTarget)},
					wantResponses: ExpectBufferResp(
						fmt.Sprintf(`{"max_tokens":100,"model":%q,"prompt":"test6","temperature":0}`, modelSheddable),
						"application/json", ""),
				},
				{
					name: "response buffering: invalid JSON",
					requests: ReqResponseOnly(
						map[string]string{"content-type": "application/json"},
						"no healthy upstream",
					),
					pods:          []eppharness.PodState{eppharness.P(0, 4, 0.2, modelSheddableTarget)},
					wantResponses: ExpectBufferResp("no healthy upstream", "application/json", ""),
				},
				{
					name: "response buffering: empty EOS chunk (JSON)",
					requests: ReqResponseOnly(
						map[string]string{"content-type": "application/json"},
						`{"max_tokens":100,"model":"sql-lora-sheddable","prompt":"test6","temperature":0}`,
						"",
					),
					pods: []eppharness.PodState{eppharness.P(0, 4, 0.2, modelSheddableTarget)},
					wantResponses: ExpectBufferResp(
						fmt.Sprintf(`{"max_tokens":100,"model":%q,"prompt":"test6","temperature":0}`, modelSheddable),
						"application/json", ""),
				},
				{
					name: "response streaming: SSE token counting",
					requests: ReqResponseOnly(
						map[string]string{"content-type": "text/event-stream", "status": "200"},
						// Chunk 1: Simulate a standard data chunk.
						`data: {}`,
						// Chunk 2: Usage data + DONE signal.
						`data: {"usage":{"prompt_tokens":7,"total_tokens":17,"completion_tokens":10}}`+"\n"+`data: [DONE]`,
						"", // EndOfStream
					),
					pods:         []eppharness.PodState{eppharness.P(0, 4, 0.2, modelSheddableTarget)},
					waitForModel: modelSheddable,
					wantResponses: ExpectStreamResp(
						"", // No request phase, so EPP has no request ID to return.
						`data: {}`,
						`data: {"usage":{"prompt_tokens":7,"total_tokens":17,"completion_tokens":10}}`+"\n"+`data: [DONE]`,
						"",
					),
					// Labels are empty because we skipped the Request phase.
					wantMetrics: map[string]string{},
				},
				trailerTerminatedModelRewriteCase(prio),
			}
			tests := append(commonTestCases(prio), hermeticTests...)

			for _, tc := range tests {
				t.Run(tc.name, func(t *testing.T) {
					if isNoCRD && tc.requiresCRDs {
						t.Skipf("Skipping test %q: requires CRDs, but running in standalone without crd executionMode", tc.name)
					}

					ctx := t.Context()

					var h *eppharness.TestHarness
					var harnessOpts []eppharness.HarnessOption

					if len(tc.wantSpans) > 0 {
						harnessOpts = append(harnessOpts, eppharness.WithTracing())
					}

					if executionMode.mode == eppharness.ModeStandalone {
						harnessOpts = append(harnessOpts, eppharness.WithStandaloneMode(executionMode.standaloneStrategy))
					} else {
						harnessOpts = append(harnessOpts, eppharness.WithStandardMode())
					}

					if tc.configText != "" {
						harnessOpts = append(harnessOpts, eppharness.WithConfigText(tc.configText))
					}
					if tc.withoutFlowControl {
						harnessOpts = append(harnessOpts, eppharness.WithFeatureGates("flowControl=false"))
					}

					h = eppharness.NewTestHarness(ctx, t, harnessOpts...)

					if executionMode.mode == eppharness.ModeStandard || executionMode.standaloneStrategy == eppharness.StrategyWithCRD {
						h = h.WithBaseResources()
					}

					// In standalone runMode without crd, we cannot wait for an Objective CRD to sync as it doesn't exist.
					// We only wait for Pod discovery.
					modelToSync := tc.waitForModel
					if modelToSync == "" {
						modelToSync = modelMyModel
					}

					h.WithPods(tc.pods).WaitForSync(len(tc.pods), modelToSync)
					if len(tc.pods) > 0 {
						h.WaitForReadyPodsMetric(len(tc.pods))
					}

					responses, err := fwkepp.StreamedRequest(t, h.Client, tc.requests, len(tc.wantResponses))
					require.NoError(t, err)

					if len(tc.wantSpans) > 0 {
						setHeaders := responses[0].GetRequestHeaders().GetResponse().GetHeaderMutation().GetSetHeaders()
						require.NotEmpty(t, headerValue(setHeaders, "traceparent"), "expected traceparent when tracing is enabled")
						require.NotEmpty(t, headerValue(setHeaders, tracing.FairnessIDHandoffHeader), "expected the attribution handoff on a sampled trace")
						removeW3CTraceContextHeaders(responses)
						asUntracedAttributionHandoff(responses[0])
					}
					removeFlowQueueDuration(responses)

					if diff := cmp.Diff(tc.wantResponses, responses,
						protocmp.Transform(),
						protocmp.SortRepeated(func(a, b *configPb.HeaderValueOption) bool {
							return a.GetHeader().GetKey() < b.GetHeader().GetKey()
						}),
						protocmp.SortRepeated(func(a, b string) bool { return a < b }),
						errorBodyOption(tc.ignoreErrorMessage),
					); diff != "" {
						t.Errorf("Response mismatch (-want +got): %v", diff)
					}

					if len(tc.wantMetrics) > 0 {
						h.ExpectMetrics(tc.wantMetrics)
					}
					if len(tc.wantSpans) > 0 {
						// Close the stream so the server finishes processing and ends the root span
						_ = h.Client.CloseSend()

						assert.Eventually(t, func() bool {
							spans := h.GetSpans()
							recordedSpans := make(map[string]bool)
							for _, s := range spans {
								recordedSpans[s.Name] = true
							}

							for _, want := range tc.wantSpans {
								if !recordedSpans[want] {
									return false
								}
							}
							return true
						}, 5*time.Second, 50*time.Millisecond, "Expected spans %v not found", tc.wantSpans)
					}
				})
			}
		})
	}
}

// trailerTerminatedModelRewriteCase drives a streamed response that ends on trailers
// instead of an end-of-stream body chunk while the model-name occurrence is split across
// the chunk boundary. The EPP cannot rewrite the held-back prefix until the next chunk or
// the trailers arrives, so this is the sequence where the prefix must still be forwarded
// ahead of the trailers response instead of being dropped with the stream.
func trailerTerminatedModelRewriteCase(prio func(int) int) testCase {
	const prompt = "test-trailer-carry"

	upstream := `data: {"id":"c1","object":"chat.completion.chunk","model":"` + modelAfterRewrite +
		`","choices":[{"index":0,"delta":{"content":"hi"}}]}` + "\n\n"
	// cut ends the body chunk inside the backend model name, so the EPP holds back the
	// bytes that could still complete an occurrence and forwards the rest.
	cut := strings.Index(upstream, `"model":"`) + len(`"mo`)
	heldStart := cut - len(`"mo`)
	chunk, heldBack := upstream[:heldStart], upstream[heldStart:cut]

	requests := append(fwkepp.ReqLLM(eppharness.Logger(), prompt, modelToBeWritten, modelAfterRewrite),
		&extProcPb.ProcessingRequest{
			Request: &extProcPb.ProcessingRequest_ResponseHeaders{
				ResponseHeaders: &extProcPb.HttpHeaders{
					Headers: &configPb.HeaderMap{Headers: buildEnvoyHeaders(map[string]string{
						"content-type": "text/event-stream",
						"status":       "200",
					})},
				},
			},
		},
		&extProcPb.ProcessingRequest{
			Request: &extProcPb.ProcessingRequest_ResponseBody{
				ResponseBody: &extProcPb.HttpBody{Body: []byte(upstream[:cut])},
			},
		},
		&extProcPb.ProcessingRequest{
			Request: &extProcPb.ProcessingRequest_ResponseTrailers{
				ResponseTrailers: &extProcPb.HttpTrailers{},
			},
		},
	)

	wantResponses := append(ExpectRouteTo("192.168.1.1:8000", modelAfterRewrite, prompt, prio(0)),
		fwkepp.NewResponseHeaders(
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key: "x-went-into-resp-headers", RawValue: []byte("true"),
			}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{
				Key: reqcommon.RequestIDHeaderKey, RawValue: []byte("test-request-id"),
			}},
		),
		fwkepp.NewResponseStreamChunk(chunk, false),
		fwkepp.NewResponseStreamChunk(heldBack, false),
		&extProcPb.ProcessingResponse{
			Response: &extProcPb.ProcessingResponse_ResponseTrailers{
				ResponseTrailers: &extProcPb.TrailersResponse{},
			},
		},
	)

	return testCase{
		name:          "response streaming: model rewrite carry flushes before trailers",
		requests:      requests,
		pods:          []eppharness.PodState{eppharness.P(0, 0, 0.1, modelAfterRewrite)},
		wantResponses: wantResponses,
		wantMetrics:   map[string]string{},
	}
}

const imagesEditsBoundary = "imagesEditsBoundary"

// imagesEditsBody is a multipart /v1/images/edits request carrying form fields and a file part.
var imagesEditsBody = strings.Join([]string{
	"--" + imagesEditsBoundary,
	`Content-Disposition: form-data; name="model"`,
	"",
	modelMyModel,
	"--" + imagesEditsBoundary,
	`Content-Disposition: form-data; name="prompt"`,
	"",
	"make the sky blue",
	"--" + imagesEditsBoundary,
	`Content-Disposition: form-data; name="image"; filename="cat.png"`,
	"Content-Type: image/png",
	"",
	"raw-png-bytes",
	"--" + imagesEditsBoundary + "--",
	"",
}, "\r\n")

// expectImagesEditsRouteTo asserts the multipart request is routed to endpoint with its body
// forwarded unchanged: multipart payloads are raw bytes, so no model rewrite is applied.
func expectImagesEditsRouteTo(endpoint string) []*extProcPb.ProcessingResponse {
	return fwkepp.NewRequestBufferedResponse(endpoint, []byte(imagesEditsBody))
}

// removeW3CTraceContextHeaders rewrites traced responses into the untraced shape
// the shared expectations use, where EPP removes the trace headers instead of
// setting them.
func removeW3CTraceContextHeaders(responses []*extProcPb.ProcessingResponse) {
	for _, resp := range responses {
		if mutation := resp.GetRequestHeaders().GetResponse().GetHeaderMutation(); mutation != nil {
			for _, h := range mutation.GetSetHeaders() {
				if isW3CTraceContextHeader(h.GetHeader().GetKey()) {
					mutation.RemoveHeaders = append(mutation.RemoveHeaders, h.GetHeader().GetKey())
				}
			}
			mutation.SetHeaders = filterOutW3CTraceContextHeaders(mutation.GetSetHeaders())
		}
		if mutation := resp.GetResponseHeaders().GetResponse().GetHeaderMutation(); mutation != nil {
			mutation.SetHeaders = filterOutW3CTraceContextHeaders(mutation.GetSetHeaders())
		}
		if mutation := resp.GetImmediateResponse().GetHeaders(); mutation != nil {
			mutation.SetHeaders = filterOutW3CTraceContextHeaders(mutation.GetSetHeaders())
		}
	}
}

// removeFlowQueueDuration removes the response header with the time that the
// request spent in flow control, because the value differs between runs.
func removeFlowQueueDuration(responses []*extProcPb.ProcessingResponse) {
	for _, resp := range responses {
		if mutation := resp.GetResponseHeaders().GetResponse().GetHeaderMutation(); mutation != nil {
			mutation.SetHeaders = slices.DeleteFunc(mutation.GetSetHeaders(), func(h *configPb.HeaderValueOption) bool {
				return h.GetHeader().GetKey() == metadata.FlowQueueDurationHeaderKey
			})
		}
	}
}

// asUntracedAttributionHandoff rewrites a sampled response's attribution handoff into
// the untraced shape the shared expectations use: removed rather than set. The
// handoff values are asserted in TestTraceContextDownstreamPropagation.
func asUntracedAttributionHandoff(resp *extProcPb.ProcessingResponse) {
	mutation := resp.GetRequestHeaders().GetResponse().GetHeaderMutation()
	if mutation == nil {
		return
	}
	kept := make([]*configPb.HeaderValueOption, 0, len(mutation.GetSetHeaders()))
	for _, h := range mutation.GetSetHeaders() {
		switch h.GetHeader().GetKey() {
		case tracing.FairnessIDHandoffHeader, tracing.FairnessSourceHandoffHeader:
		default:
			kept = append(kept, h)
		}
	}
	mutation.SetHeaders = kept
	mutation.RemoveHeaders = append(mutation.RemoveHeaders, tracing.FairnessIDHandoffHeader, tracing.FairnessSourceHandoffHeader)
}

func filterOutW3CTraceContextHeaders(headers []*configPb.HeaderValueOption) []*configPb.HeaderValueOption {
	if len(headers) == 0 {
		return headers
	}
	filtered := make([]*configPb.HeaderValueOption, 0, len(headers))
	for _, h := range headers {
		if isW3CTraceContextHeader(h.GetHeader().GetKey()) {
			continue
		}
		filtered = append(filtered, h)
	}
	return filtered
}

func isW3CTraceContextHeader(key string) bool {
	switch strings.ToLower(key) {
	case "traceparent", "tracestate", "baggage":
		return true
	default:
		return false
	}
}
