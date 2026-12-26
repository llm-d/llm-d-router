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
	"fmt"
	"net/http"
	"strconv"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"sigs.k8s.io/controller-runtime/pkg/client"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// decodeArgsLogHTTP is the default worker args plus --log-http, which makes the
// decode worker log the body of every request it receives. The specs assert on
// that body because the coordinator logs a request before the gateway and the
// EPP process it.
var decodeArgsLogHTTP = testutils.VLLMExtraArgs("--max-model-len=131072", testutils.VLLMStrictArg, "--log-http")

// These specs cover the non-disaggregated pipelines that a cmd/router
// deployment must serve with the same behavior as the gateway topology.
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
				gomega.Expect(header.Values("x-e2e-repeated")).To(gomega.Equal([]string{"first", "last"}))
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

			podsInDeploymentsReady(nsName, createRouter(nsName, routerConfigSelector))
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
})

// textChatBody is a text-only chat completion request for modelName.
func textChatBody() []byte {
	return []byte(fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hello"}],"max_tokens":5}`, modelName))
}
