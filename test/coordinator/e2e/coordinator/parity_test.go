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
	"strings"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// rerunLogLine is the pipeline's log message for a step re-run.
const rerunLogLine = `"body":"re-running steps after a retryable upstream failure"`

// These specs cover the non-disaggregated pipelines and step re-runs that a
// cmd/router deployment must serve with the same behavior as the gateway
// topology.
var _ = ginkgo.Describe("Coordinator pipeline - router parity", func() {
	ginkgo.When("the pipeline tokenizes once and decodes on one pod", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("runs render and decode with no KV transfer", func() {
			nsName := getNamespace()
			deployPipeline(nsName, pipelineDeployment{coordinatorConfig: coordinatorConfigTokenizeOnce})

			status, raw, _ := postToGateway(reqcommon.PathChatCompletions, textChatBody())
			gomega.Expect(status).To(gomega.Equal(http.StatusOK), "coordinator returned non-200: body=%s", string(raw))
			gomega.Expect(raw).NotTo(gomega.BeEmpty(), "coordinator returned empty body")

			logs := fetchCoordinatorLogs(nsName)
			verifyCoordinatorSteps(logs, []string{"render", "decode"}, 0, false, false)

			ginkgo.By("Verifying no prefill request was sent")
			gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-llm-d-epp-profile":"prefill"`)).To(gomega.BeFalse(),
				"tokenize-once pipeline sent a prefill request")

			ginkgo.By("Verifying the decode request carries kv-none transfer params")
			gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-llm-d-epp-profile":"decode"`,
				`"do_remote_prefill":false`, `"do_remote_decode":false`)).To(gomega.BeTrue(),
				"coordinator logs have no decode request body with do_remote_prefill=false and do_remote_decode=false")
		})
	}))

	ginkgo.When("the pipeline has no steps", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("forwards a chat completion to a decode pod unchanged", func() {
			nsName := getNamespace()
			deployPipeline(nsName, pipelineDeployment{coordinatorConfig: coordinatorConfigPassthrough})

			status, raw, _ := postToGateway(reqcommon.PathChatCompletions, textChatBody())
			gomega.Expect(status).To(gomega.Equal(http.StatusOK), "coordinator returned non-200: body=%s", string(raw))
			gomega.Expect(raw).NotTo(gomega.BeEmpty(), "coordinator returned empty body")

			logs := fetchCoordinatorLogs(nsName)
			ginkgo.By("Verifying the request took the passthrough")
			gomega.Expect(logHasLine(logs, `"logger":"passthrough"`, `"body":"received request"`,
				`"path":"`+reqcommon.PathChatCompletions+`"`)).To(gomega.BeTrue(),
				"coordinator logs have no passthrough entry for %s", reqcommon.PathChatCompletions)
			gomega.Expect(logHasLine(logs, `"body":"step complete"`)).To(gomega.BeFalse(),
				"a pipeline with no steps ran a step")
		})
	}))

	ginkgo.When("a gRPC decode leg returns UNAVAILABLE", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("re-runs prefill and decode up to max_step_reruns, then returns the error", func() {
			// The simulator serves gRPC only as vllm.grpc.engine.VllmEngine, so the
			// vllm.Inference calls of worker_protocol: grpc get UNIMPLEMENTED.
			ginkgo.Skip("needs vllm.Inference in the simulator: https://github.com/llm-d/llm-d-inference-sim/issues/1099")
			if threeEPP {
				ginkgo.Skip("eppConfigGRPC is a single-EPP config; the 3-EPP role configs do not parse gRPC")
			}
			nsName := getNamespace()
			// server_error is a 503, which the simulator returns on gRPC as
			// UNAVAILABLE before any response byte, the condition for a re-run.
			deployPipeline(nsName, pipelineDeployment{
				coordinatorConfig: coordinatorConfigGRPCRerun,
				decodeExtraArgs: testutils.VLLMExtraArgs("--max-model-len=131072", testutils.VLLMStrictArg,
					"--failure-injection-rate=100", "--failure-types=server_error"),
				grpcWorkers: true,
			})

			status, raw, _ := postToGateway(reqcommon.PathVLLMGenerate, generateBody(modelName, nil))
			gomega.Expect(status).NotTo(gomega.Equal(http.StatusOK),
				"coordinator returned 200 although every decode leg fails: body=%s", string(raw))

			logs := fetchCoordinatorLogs(nsName)
			ginkgo.By("Verifying the pipeline re-ran from prefill exactly max_step_reruns times")
			reruns := countLines(logs, rerunLogLine, `"step":"decode"`, `"from":"prefill"`)
			gomega.Expect(reruns).To(gomega.Equal(1),
				"coordinator logged %d decode re-runs from prefill, want 1 (max_step_reruns: 1)", reruns)
		})
	}))
})

// textChatBody is a text-only chat completion request for modelName.
func textChatBody() []byte {
	return []byte(fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hello"}],"max_tokens":5}`, modelName))
}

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
