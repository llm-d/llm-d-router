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
	"encoding/json"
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
	vllmgrpcpb "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc/api/gen"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// decodeArgsLogHTTP is the default worker args plus --log-http, which makes the
// decode worker log the body of every request it receives. The specs assert on
// that body because the coordinator logs a request before the gateway and the
// EPP process it.
var decodeArgsLogHTTP = testutils.VLLMExtraArgs("--max-model-len=131072", testutils.VLLMStrictArg, "--log-http")

// decodeArgsUnavailable makes the decode worker fail every inference request
// with a server error, which its gRPC server reports as UNAVAILABLE with
// injectedErrorMessage.
var decodeArgsUnavailable = testutils.VLLMExtraArgs("--max-model-len=131072", testutils.VLLMStrictArg,
	"--failure-injection-rate=100", "--failure-types=server_error")

// injectedErrorMessage is the message that the simulator adds to an injected
// server error. The coordinator and the router return UNAVAILABLE for their own
// errors too, so the message shows that the worker sent the status.
const injectedErrorMessage = "The server is overloaded or not ready yet."

// These specs cover the non-disaggregated pipelines and the step reruns that a
// cmd/router deployment must serve with the same behavior as the gateway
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
			docs := modelServerDocs(nsName, 0, 0, 2, decodeArgsLogHTTP)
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
				ginkgo.Skip("agentgateway v1.5.0 drops ext_proc response trailers (agentgateway/agentgateway#3226) and END_STREAM on trailers-only responses (agentgateway/agentgateway#4381); requires v1.8.0 or later")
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
					// The injected server_error fails every vllm.Inference call with
					// a trailers-only UNAVAILABLE. Health checks still succeed.
					decodeExtraArgs: decodeArgsUnavailable,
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
					gomega.Expect(st.Message()).To(gomega.Equal(injectedErrorMessage),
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

	ginkgo.When("the pipeline may run failed gRPC steps again once", ginkgo.Ordered, func() {
		if gatewayKind == gatewayAgentgateway {
			ginkgo.It("runs prefill and decode twice and returns the second decode failure", func() {
				ginkgo.Skip("agentgateway v1.5.0 loses the gRPC trailers that carry the failure, see the gRPC passthrough spec")
			})
			return
		}
		testWrapper(func() {
			ginkgo.It("runs prefill and decode twice and returns the second decode failure", func() {
				nsName := getNamespace()
				rolePods := deployPipeline(nsName, pipelineDeployment{
					coordinatorConfig: coordinatorConfigStepRerun,
					decodeExtraArgs:   decodeArgsUnavailable,
					grpcParsers:       true,
				})

				target := strings.TrimPrefix(gatewayBaseURL(), "http://")
				conn, err := grpc.NewClient(target, grpc.WithTransportCredentials(insecure.NewCredentials()))
				gomega.Expect(err).NotTo(gomega.HaveOccurred(), "dialing gRPC gateway at %s", target)
				ginkgo.DeferCleanup(conn.Close)
				ctx, cancel := context.WithTimeout(testConfig.Context, requestTimeout)
				defer cancel()

				client := vllmpb.NewInferenceClient(conn)
				calls := map[string]func(context.Context, *vllmpb.GenerateRequest) error{
					vllmpb.Inference_Generate_FullMethodName: func(ctx context.Context, req *vllmpb.GenerateRequest) error {
						_, err := client.Generate(ctx, req)
						return err
					},
					vllmpb.Inference_GenerateStream_FullMethodName: func(ctx context.Context, req *vllmpb.GenerateRequest) error {
						stream, err := client.GenerateStream(ctx, req)
						if err != nil {
							return err
						}
						_, err = stream.Recv()
						return err
					},
				}
				for method, call := range calls {
					reqID := uuid.NewString()
					ginkgo.By("Verifying the client gets the worker's status after the last run of " + method)
					err := call(metadata.NewOutgoingContext(ctx, metadata.Pairs(reqcommon.RequestIDHeaderKey, reqID)),
						&vllmpb.GenerateRequest{
							RequestId: reqID,
							Model:     modelName,
							Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{1, 2, 3}}},
							Stopping:  &vllmpb.StoppingCriteria{MaxNewTokens: 5},
						})
					gomega.Expect(status.Code(err)).To(gomega.Equal(codes.Unavailable), "%s returned %v", method, err)
					gomega.Expect(status.Convert(err).Message()).To(gomega.Equal(injectedErrorMessage))

					logs := fetchCoordinatorLogs(nsName)
					ginkgo.By("Verifying the pipeline ran prefill and decode exactly twice")
					gomega.Expect(startedSteps(logs, reqID)).To(gomega.Equal(
						[]string{gateway.PhasePrefill, gateway.PhaseDecode, gateway.PhasePrefill, gateway.PhaseDecode}))

					ginkgo.By("Verifying every run reached a worker of its role")
					verifyRoleCalls(nsName, logs, reqID, rolePods, 2)
				}
			})
		})()
	})
})

// startedSteps returns the pipeline steps that ran for reqID, in order.
func startedSteps(logs, reqID string) []string {
	var steps []string
	for line := range strings.SplitSeq(logs, "\n") {
		if !strings.Contains(line, `"body":"step starting"`) || !strings.Contains(line, reqID) {
			continue
		}
		var record struct {
			Step string `json:"step"`
		}
		gomega.Expect(json.Unmarshal([]byte(line), &record)).To(gomega.Succeed(), "log line %s", line)
		steps = append(steps, record.Step)
	}
	return steps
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

// verifyRoleCalls checks that reqID made the given number of calls to prefill
// pods and to decode pods.
func verifyRoleCalls(nsName, logs, reqID string, rolePods map[string][]string, calls int) {
	roles := []string{gateway.PhasePrefill, gateway.PhaseDecode}
	if gatewayKind == gatewayRouter {
		selected := routerProfileSelections(nsName, logs, reqID)
		for _, role := range roles {
			gomega.Expect(selected[role]).To(gomega.HaveLen(calls), "%s selections of %s", role, reqID)
			gomega.Expect(rolePods[role]).To(gomega.ContainElements(selected[role]), "%s pods", role)
		}
		return
	}
	rolePodIPs := map[string]map[string]bool{
		gateway.PhasePrefill: podIPs(prefillSelector),
		gateway.PhaseDecode:  podIPs(decodeSelector),
	}
	// Envoy writes its access log in batches.
	gomega.Eventually(func(g gomega.Gomega) {
		routes := parseEnvoyProfileRoutes(fetchDeploymentLogs(nsName, "envoy", "envoy"), rolePodIPs, reqID)
		for _, role := range roles {
			g.Expect(routes[role]).To(gomega.HaveLen(calls), "%s routes of %s", role, reqID)
			for _, upstream := range routes[role] {
				g.Expect(rolePodIPs[role]).To(gomega.HaveKey(upstream), "%s request routed to %s", role, upstream)
			}
		}
	}, readyTimeout, defaultInterval).Should(gomega.Succeed())
}

// textChatBody is a text-only chat completion request for modelName.
func textChatBody() []byte {
	return []byte(fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hello"}],"max_tokens":5}`, modelName))
}
