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

package coordinate2e

import (
	"context"
	"fmt"
	"net/http"
	"strconv"
	"strings"

	"github.com/google/uuid"
	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	vllmgrpcpb "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc/api/gen"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// decodeArgsLogHTTP is the default worker args plus --log-http, which makes the
// decode worker log the body of every request it receives. The specs assert on
// that body because the coordinator logs a request before the gateway and the
// EPP process it.
var decodeArgsLogHTTP = testutils.VLLMExtraArgs("--max-model-len=131072", testutils.VLLMStrictArg, "--log-http")

// decodeArgsServerError is the default worker args plus an injected
// server_error on every inference request, which the simulator answers over
// vllm.Inference gRPC with a trailers-only UNAVAILABLE. Health checks still
// succeed.
var decodeArgsServerError = testutils.VLLMExtraArgs("--max-model-len=131072", testutils.VLLMStrictArg,
	"--failure-injection-rate=100", "--failure-types=server_error")

// encodeArgsGRPC is the default worker args without --mm-encoder-only, with
// which the simulator serves no gRPC.
var encodeArgsGRPC = testutils.VLLMExtraArgs("--max-model-len=131072", testutils.VLLMStrictArg, "--no-mm-encoder-only")

// serverErrorMessage is the simulator's message for the injected server_error.
// The coordinator and the router also return UNAVAILABLE for their own errors,
// so this message shows that the worker sent the status.
const serverErrorMessage = "The server is overloaded or not ready yet."

// agentgatewayGRPCTrailersSkip is the reason the specs that need gRPC trailers
// through the gateway skip E2E_GATEWAY=agentgateway.
const agentgatewayGRPCTrailersSkip = "agentgateway v1.5.0 drops ext_proc response trailers (agentgateway/agentgateway#3226) and END_STREAM on trailers-only responses (agentgateway/agentgateway#4381); requires v1.8.0 or later"

// These specs cover gRPC step re-runs and the non-disaggregated pipelines that
// a cmd/router deployment must serve with the same behavior as the gateway
// topology.
var _ = ginkgo.Describe("Coordinator pipeline - router parity", func() {
	ginkgo.When("the pipeline tokenizes once and decodes on one pod", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("runs render and decode with no KV transfer", func() {
			nsName := getNamespace()
			deployPipeline(nsName, pipelineDeployment{
				coordinatorConfig: coordinatorConfigTokenizeOnce,
				decodeExtraArgs:   decodeArgsLogHTTP,
			})

			status, raw, _ := postToGateway(reqcommon.PathChatCompletions, textChatBody())
			gomega.Expect(status).To(gomega.Equal(http.StatusOK), "coordinator returned non-200: body=%s", string(raw))
			gomega.Expect(raw).NotTo(gomega.BeEmpty(), "coordinator returned empty body")

			logs := fetchCoordinatorLogs(nsName)
			verifyCoordinatorSteps(logs, []string{"render", "decode"}, 0, false, false)

			ginkgo.By("Verifying no prefill request was sent")
			gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-llm-d-epp-profile":"prefill"`)).To(gomega.BeFalse(),
				"tokenize-once pipeline sent a prefill request")

			ginkgo.By("Verifying the decode worker received the kv-none transfer params and the token IDs")
			workerLogs := fetchDeploymentLogs(nsName, "vllm-d", "vllm")
			gomega.Expect(logHasLine(workerLogs, `body="`, `\"do_remote_prefill\":false`,
				`\"do_remote_decode\":false`, `\"prompt_token_ids\":[`)).To(gomega.BeTrue(),
				"decode worker did not receive the kv-none params and the token IDs")
		})
	}))

	ginkgo.When("the pipeline has no steps", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("forwards a chat completion to a decode pod unchanged", func() {
			nsName := getNamespace()
			deployPipeline(nsName, pipelineDeployment{
				coordinatorConfig: coordinatorConfigPassthrough,
				decodeExtraArgs:   decodeArgsLogHTTP,
			})

			body := textChatBody()
			status, header, raw, _ := postToGatewayWithHeader(reqcommon.PathChatCompletions, body)
			gomega.Expect(status).To(gomega.Equal(http.StatusOK), "coordinator returned non-200: body=%s", string(raw))
			gomega.Expect(raw).NotTo(gomega.BeEmpty(), "coordinator returned empty body")
			if gatewayKind == gatewayEnvoy {
				ginkgo.By("Verifying the client got both values of the header that the Envoy manifest repeats")
				gomega.Expect(header.Values(repeatedHeader)).To(gomega.Equal([]string{"first", "last"}))
			}

			logs := fetchCoordinatorLogs(nsName)
			ginkgo.By("Verifying the request took the passthrough")
			gomega.Expect(logHasLine(logs, `"logger":"passthrough"`, `"body":"received request"`,
				`"path":"`+reqcommon.PathChatCompletions+`"`)).To(gomega.BeTrue(),
				"coordinator logs have no passthrough entry for %s", reqcommon.PathChatCompletions)
			gomega.Expect(logHasLine(logs, `"body":"step complete"`)).To(gomega.BeFalse(),
				"a pipeline with no steps ran a step")

			ginkgo.By("Verifying the decode worker received the client body unchanged")
			gomega.Expect(fetchDeploymentLogs(nsName, "vllm-d", "vllm")).To(
				gomega.ContainSubstring("body="+strconv.Quote(string(body))),
				"decode worker did not receive the client body unchanged")
		})

		ginkgo.It("routes only to the matching decode pod without an InferencePool", func() {
			if gatewayKind != gatewayRouter {
				ginkgo.Skip("selector-only discovery requires E2E_GATEWAY=" + gatewayRouter)
			}

			nsName := getNamespace()
			// Only patch pods from a Deployment this spec created.
			docs := modelServerDocs(nsName, 0, 0, 2, "", decodeArgsLogHTTP)
			podsInDeploymentsReady(nsName, createOwned(nsName, docs, &specWorkload))
			workers := listRolePods(decodeSelector)
			gomega.Expect(workers).To(gomega.HaveLen(2))
			for i, color := range []string{"blue", "green"} {
				pod := &workers[i]
				patch := client.MergeFrom(pod.DeepCopy())
				pod.Labels["backend"] = color
				gomega.Expect(testConfig.K8sClient.Patch(testConfig.Context, pod, patch)).To(gomega.Succeed())
			}
			blue, green := workers[0].Name, workers[1].Name

			podsInDeploymentsReady(nsName, createRouter(nsName, routerConfigSelector, false))
			waitForCoordinatorReady()
			waitForRouterEndpoint(blue)

			status, raw, reqID := postToGateway(reqcommon.PathChatCompletions, textChatBody())
			gomega.Expect(status).To(gomega.Equal(http.StatusOK), "router returned non-200: body=%s", raw)
			gomega.Expect(raw).NotTo(gomega.BeEmpty())

			gomega.Expect(testutils.PodLogs(testConfig, nsName, blue)).To(gomega.ContainSubstring(reqID),
				"matching pod %s did not receive the request", blue)
			gomega.Expect(testutils.PodLogs(testConfig, nsName, green)).NotTo(gomega.ContainSubstring(reqcommon.PathChatCompletions),
				"nonmatching pod %s received a chat completion", green)
		})
	}))

	ginkgo.When("the pipeline has no steps and serves gRPC", ginkgo.Ordered, func() {
		if gatewayKind == gatewayAgentgateway {
			ginkgo.It("forwards allowed gRPC calls and preserves trailers-only errors", func() {
				ginkgo.Skip(agentgatewayGRPCTrailersSkip)
			})
			return
		}
		testWrapper(func() {
			ginkgo.It("forwards allowed gRPC calls and preserves trailers-only errors", func() {
				nsName := getNamespace()
				cfg := coordinatorConfigGRPCPassthrough
				if gatewayKind == gatewayRouter {
					// cmd/router adds vllm.Inference/Generate to the allowlist when
					// steps is empty, so omit grpc_allowed_methods to cover it.
					cfg = coordinatorConfigPassthrough
				}
				rolePods := deployPipeline(nsName, pipelineDeployment{
					coordinatorConfig: cfg,
					grpcParsers:       true,
					decodeExtraArgs:   decodeArgsServerError,
				})

				target := strings.TrimPrefix(gatewayBaseURL(), "http://")
				conn, err := grpc.NewClient(target, grpc.WithTransportCredentials(insecure.NewCredentials()))
				gomega.Expect(err).NotTo(gomega.HaveOccurred(), "dialing gRPC gateway at %s", target)
				ginkgo.DeferCleanup(conn.Close)

				ctx, cancel := context.WithTimeout(testConfig.Context, requestTimeout)
				defer cancel()

				ginkgo.By("Verifying an unlisted gRPC method is rejected with PERMISSION_DENIED")
				rejectID := uuid.NewString()
				rejectCtx := metadata.NewOutgoingContext(ctx, metadata.Pairs(reqcommon.RequestIDHeaderKey, rejectID))
				_, err = vllmpb.NewControlClient(conn).GetServerInfo(rejectCtx, &vllmpb.GetServerInfoRequest{})
				gomega.Expect(status.Code(err)).To(gomega.Equal(codes.PermissionDenied),
					"expected PERMISSION_DENIED for %s, got %v", vllmpb.Control_GetServerInfo_FullMethodName, err)

				ginkgo.By("Verifying a default-allowed gRPC health check succeeds through passthrough")
				var healthHeader metadata.MD
				_, err = vllmgrpcpb.NewVllmEngineClient(conn).HealthCheck(ctx, &vllmgrpcpb.HealthCheckRequest{}, grpc.Header(&healthHeader))
				gomega.Expect(err).NotTo(gomega.HaveOccurred(),
					"expected OK for %s", vllmgrpcpb.VllmEngine_HealthCheck_FullMethodName)
				expectRepeatedMetadata(healthHeader, "the health check's initial metadata")

				// Repeat the call because an early header flush on a trailers-only
				// response turns the status into INTERNAL intermittently.
				const trailersOnlyCalls = 50
				inferenceClient := vllmpb.NewInferenceClient(conn)
				var firstReqID string
				ginkgo.By("Verifying repeated trailers-only gRPC errors keep their status and empty headers")
				for i := range trailersOnlyCalls {
					reqID := uuid.NewString()
					if i == 0 {
						firstReqID = reqID
					}
					callCtx := metadata.NewOutgoingContext(ctx, metadata.Pairs(reqcommon.RequestIDHeaderKey, reqID))
					var hdr, trailer metadata.MD
					_, err = inferenceClient.Generate(callCtx, &vllmpb.GenerateRequest{
						RequestId: reqID,
						Model:     modelName,
						Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
					}, grpc.Header(&hdr), grpc.Trailer(&trailer))
					st := status.Convert(err)
					gomega.Expect(hdr).To(gomega.BeEmpty(),
						"call %d returned initial headers on a trailers-only response (status=%s): %v", i, st.Code(), hdr)
					gomega.Expect(st.Code()).To(gomega.Equal(codes.Unavailable),
						"call %d returned code %s (message=%q), want UNAVAILABLE", i, st.Code(), st.Message())
					gomega.Expect(st.Message()).To(gomega.Equal(serverErrorMessage),
						"call %d returned unexpected message", i)
					expectRepeatedMetadata(trailer, fmt.Sprintf("the trailers of call %d", i))
				}

				logs := fetchCoordinatorLogs(nsName)
				ginkgo.By("Verifying gRPC requests took the passthrough without running pipeline steps")
				gomega.Expect(logHasLine(logs, `"logger":"passthrough"`, `"body":"received request"`,
					`"path":"`+vllmpb.Inference_Generate_FullMethodName+`"`)).To(gomega.BeTrue(),
					"coordinator logs have no passthrough entry for %s", vllmpb.Inference_Generate_FullMethodName)
				gomega.Expect(logHasLine(logs, `"logger":"passthrough"`, `"body":"rejected gRPC method outside the allowlist"`,
					`"`+reqcommon.RequestIDHeaderKey+`":"`+rejectID+`"`)).To(gomega.BeTrue(),
					"coordinator logs have no rejection entry for %s", vllmpb.Control_GetServerInfo_FullMethodName)
				gomega.Expect(logHasLine(logs, `"body":"step complete"`)).To(gomega.BeFalse(),
					"a pipeline with no steps ran a step")

				verifyDecodeOnlyRouting(nsName, logs, firstReqID, rolePods)
			})
		})()
	})

	ginkgo.When("a gRPC encode leg carries media with a hash", ginkgo.Ordered, func() {
		if gatewayKind != gatewayEnvoy {
			ginkgo.It("routes the encode call on its headers", func() {
				ginkgo.Skip("only the Envoy manifests have a route that skips the request body")
			})
			return
		}
		testWrapper(func() {
			ginkgo.It("routes the encode call on its headers", func() {
				nsName := getNamespace()
				deployPipeline(nsName, pipelineDeployment{coordinatorConfig: coordinatorConfigGRPCEncode, encodeExtraArgs: encodeArgsGRPC, grpcParsers: true})

				target := strings.TrimPrefix(gatewayBaseURL(), "http://")
				conn, err := grpc.NewClient(target, grpc.WithTransportCredentials(insecure.NewCredentials()))
				gomega.Expect(err).NotTo(gomega.HaveOccurred(), "dialing gRPC gateway at %s", target)
				ginkgo.DeferCleanup(conn.Close)
				ctx, cancel := context.WithTimeout(testConfig.Context, requestTimeout)
				defer cancel()

				reqID := uuid.NewString()
				ginkgo.By("Sending a 2 MiB image with a uuid")
				_, err = vllmpb.NewInferenceClient(conn).Generate(metadata.NewOutgoingContext(ctx, metadata.Pairs(reqcommon.RequestIDHeaderKey, reqID)), &vllmpb.GenerateRequest{
					RequestId: reqID,
					Model:     modelName,
					Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
					Media: []*vllmpb.MediaItem{{
						Modality: vllmpb.Modality_MODALITY_IMAGE, Uuid: "e2e-image",
						Source: &vllmpb.MediaItem_RawBytes{RawBytes: make([]byte, 2<<20)},
					}},
				})
				gomega.Expect(err).NotTo(gomega.HaveOccurred())

				ginkgo.By("Verifying the encode EPP routed the call without its body")
				encodeEPP := eppsToCreate()[0].eppName
				gomega.Eventually(func(g gomega.Gomega) {
					logs := fetchDeploymentLogs(nsName, encodeEPP, "epp")
					g.Expect(logHasLine(logs, reqID, engine.RoutedWithoutBodyMessage)).To(gomega.BeTrue(),
						"%s has no record of %s routed without its body", encodeEPP, reqID)
				}, readyTimeout, defaultInterval).Should(gomega.Succeed())

				ginkgo.By("Verifying Envoy sent it to an encode pod, once")
				encodeIPs := podIPs(encodeSelector)
				roles := map[string]map[string]bool{gateway.PhaseEncode: encodeIPs}
				gomega.Eventually(func(g gomega.Gomega) {
					routes := parseEnvoyProfileRoutes(fetchDeploymentLogs(nsName, "envoy", "envoy"), roles, reqID)
					g.Expect(routes[gateway.PhaseEncode]).To(gomega.HaveLen(1))
					g.Expect(encodeIPs).To(gomega.HaveKey(routes[gateway.PhaseEncode][0]))
				}, readyTimeout, defaultInterval).Should(gomega.Succeed())
			})
		})()
	})

	ginkgo.When("a gRPC decode leg returns UNAVAILABLE", ginkgo.Ordered, func() {
		if gatewayKind == gatewayAgentgateway {
			ginkgo.It("re-runs prefill and decode up to max_step_reruns, then returns the error", func() {
				ginkgo.Skip(agentgatewayGRPCTrailersSkip)
			})
			return
		}
		testWrapper(func() {
			ginkgo.It("re-runs prefill and decode up to max_step_reruns, then returns the error", func() {
				nsName := getNamespace()
				rolePods := deployPipeline(nsName, pipelineDeployment{
					coordinatorConfig: coordinatorConfigGRPCRerun,
					grpcParsers:       true,
					decodeExtraArgs:   decodeArgsServerError,
				})

				ginkgo.By("Verifying HTTP " + reqcommon.PathVLLMGenerate + " returns 503 after the last decode failure")
				httpStatus, raw, httpReqID := postToGateway(reqcommon.PathVLLMGenerate, generateBody(modelName, nil))
				gomega.Expect(httpStatus).To(gomega.Equal(http.StatusServiceUnavailable),
					"coordinator returned %d after the last decode failure, want 503: body=%s", httpStatus, string(raw))

				target := strings.TrimPrefix(gatewayBaseURL(), "http://")
				conn, err := grpc.NewClient(target, grpc.WithTransportCredentials(insecure.NewCredentials()))
				gomega.Expect(err).NotTo(gomega.HaveOccurred(), "dialing gRPC gateway at %s", target)
				ginkgo.DeferCleanup(conn.Close)
				ctx, cancel := context.WithTimeout(testConfig.Context, requestTimeout)
				defer cancel()

				inferenceClient := vllmpb.NewInferenceClient(conn)
				grpcCalls := []struct {
					method string
					call   func(context.Context, *vllmpb.GenerateRequest) error
				}{
					{method: vllmpb.Inference_Generate_FullMethodName, call: func(ctx context.Context, req *vllmpb.GenerateRequest) error {
						_, err := inferenceClient.Generate(ctx, req)
						return err
					}},
					{method: vllmpb.Inference_GenerateStream_FullMethodName, call: func(ctx context.Context, req *vllmpb.GenerateRequest) error {
						stream, err := inferenceClient.GenerateStream(ctx, req)
						if err != nil {
							return err
						}
						_, err = stream.Recv()
						return err
					}},
				}
				reqIDs := make([]string, 0, 1+len(grpcCalls))
				reqIDs = append(reqIDs, httpReqID)
				for _, c := range grpcCalls {
					reqID := uuid.NewString()
					reqIDs = append(reqIDs, reqID)
					ginkgo.By("Verifying " + c.method + " returns the worker's UNAVAILABLE after the last decode failure")
					err := c.call(metadata.NewOutgoingContext(ctx, metadata.Pairs(reqcommon.RequestIDHeaderKey, reqID)),
						&vllmpb.GenerateRequest{
							RequestId: reqID,
							Model:     modelName,
							Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
						})
					st := status.Convert(err)
					gomega.Expect(st.Code()).To(gomega.Equal(codes.Unavailable),
						"%s returned code %s (message=%q), want UNAVAILABLE", c.method, st.Code(), st.Message())
					gomega.Expect(st.Message()).To(gomega.Equal(serverErrorMessage),
						"%s returned unexpected message", c.method)
				}

				logs := fetchCoordinatorLogs(nsName)
				reqField := func(reqID string) string { return `"` + reqcommon.RequestIDHeaderKey + `":"` + reqID + `"` }
				ginkgo.By("Verifying the HTTP 503 is the decode leg's upstream status")
				gomega.Expect(logHasLine(logs, reqField(httpReqID), `"body":"pipeline execution failed"`,
					`failed: decode: upstream returned HTTP 503`)).To(gomega.BeTrue(),
					"coordinator logs have no decode upstream 503 for %s", httpReqID)

				for _, reqID := range reqIDs {
					ginkgo.By("Verifying " + reqID + " re-ran from prefill once and completed prefill twice, so its error is the second decode failure")
					reruns := countLines(logs, reqField(reqID), `"body":"re-running steps after a retryable upstream failure"`,
						`"step":"decode"`, `"from":"prefill"`)
					gomega.Expect(reruns).To(gomega.Equal(1),
						"coordinator logged %d decode re-runs from prefill for %s, want 1 (max_step_reruns: 1)", reruns, reqID)
					prefills := countLines(logs, reqField(reqID), `"body":"step complete"`, `"step":"prefill"`)
					gomega.Expect(prefills).To(gomega.Equal(2),
						"coordinator logged %d completed prefill steps for %s, want 2", prefills, reqID)

					verifyRoleCalls(nsName, logs, reqID, rolePods, 2)
				}
			})
		})()
	})
})

// countLines returns how many lines in logs contain all of substrs.
func countLines(logs string, substrs ...string) int {
	n := 0
	for _, line := range strings.Split(logs, "\n") {
		if logHasLine(line, substrs...) {
			n++
		}
	}
	return n
}

// repeatedHeader is the response header that the Envoy manifests add twice, as
// first and last.
const repeatedHeader = "x-e2e-repeated"

// expectRepeatedMetadata checks that the client got both values of
// repeatedHeader behind Envoy. The workers repeat no metadata key themselves,
// so for cmd/router TestRoundTrip_RepeatedResponseHeaders covers it.
func expectRepeatedMetadata(md metadata.MD, where string) {
	if gatewayKind != gatewayEnvoy {
		return
	}
	gomega.Expect(md.Get(repeatedHeader)).To(gomega.Equal([]string{"first", "last"}), "repeated metadata in %s", where)
}

// verifyDecodeOnlyRouting checks that reqID routed to a decode pod when the
// gateway records per-request upstream selection.
func verifyDecodeOnlyRouting(nsName, logs, reqID string, rolePods map[string][]string) {
	switch gatewayKind {
	case gatewayRouter:
		ginkgo.By("Verifying the router engine selected a decode pod")
		selected := routerProfileSelections(nsName, logs, reqID)
		gomega.Expect(selected[gateway.PhaseDecode]).NotTo(gomega.BeEmpty(),
			"no decode selection in the router Request handled records for %s", reqID)
		for _, pod := range selected[gateway.PhaseDecode] {
			gomega.Expect(rolePods[gateway.PhaseDecode]).To(gomega.ContainElement(pod),
				"decode profile selected pod %s, not a decode-role pod", pod)
		}
	case gatewayEnvoy:
		ginkgo.By("Verifying Envoy routed the gRPC passthrough call to a decode pod")
		decodeIPs := podIPs(decodeSelector)
		roles := map[string]map[string]bool{gateway.PhaseDecode: decodeIPs}
		gomega.Eventually(func(g gomega.Gomega) {
			routes := parseEnvoyProfileRoutes(fetchDeploymentLogs(nsName, "envoy", "envoy"), roles, reqID)
			g.Expect(routes[gateway.PhaseDecode]).NotTo(gomega.BeEmpty(),
				"no decode route recorded in Envoy access logs for %s", reqID)
			for _, upstream := range routes[gateway.PhaseDecode] {
				g.Expect(decodeIPs).To(gomega.HaveKey(upstream),
					"decode request routed to upstream %s, not a decode-role pod", upstream)
			}
		}, readyTimeout, defaultInterval).Should(gomega.Succeed())
	}
}

// verifyRoleCalls checks that reqID sent exactly calls prefill requests to
// prefill pods and calls decode requests to decode pods.
func verifyRoleCalls(nsName, logs, reqID string, rolePods map[string][]string, calls int) {
	roles := []string{gateway.PhasePrefill, gateway.PhaseDecode}
	switch gatewayKind {
	case gatewayRouter:
		ginkgo.By(fmt.Sprintf("Verifying the router engine selected %d pods of each role for %s", calls, reqID))
		selected := routerProfileSelections(nsName, logs, reqID)
		for _, role := range roles {
			gomega.Expect(selected[role]).To(gomega.HaveLen(calls),
				"%s selections in the router Request handled records for %s", role, reqID)
			for _, pod := range selected[role] {
				gomega.Expect(rolePods[role]).To(gomega.ContainElement(pod),
					"%s profile selected pod %s, not a %s-role pod", role, pod, role)
			}
		}
	case gatewayEnvoy:
		ginkgo.By(fmt.Sprintf("Verifying Envoy routed %d requests of each role to pods of that role for %s", calls, reqID))
		roleIPs := map[string]map[string]bool{
			gateway.PhasePrefill: podIPs(prefillSelector),
			gateway.PhaseDecode:  podIPs(decodeSelector),
		}
		gomega.Eventually(func(g gomega.Gomega) {
			routes := parseEnvoyProfileRoutes(fetchDeploymentLogs(nsName, "envoy", "envoy"), roleIPs, reqID)
			for _, role := range roles {
				g.Expect(routes[role]).To(gomega.HaveLen(calls),
					"%s routes in the Envoy access log for %s", role, reqID)
				for _, upstream := range routes[role] {
					g.Expect(roleIPs[role]).To(gomega.HaveKey(upstream),
						"%s request routed to upstream %s, not a %s-role pod", role, upstream, role)
				}
			}
		}, readyTimeout, defaultInterval).Should(gomega.Succeed())
	}
}

// textChatBody is a text-only chat completion request for modelName.
func textChatBody() []byte {
	return []byte(fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hello"}],"max_tokens":5}`, modelName))
}
