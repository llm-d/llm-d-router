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
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os/exec"
	"slices"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	inferenceapi "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const requestTimeout = 60 * time.Second

// testImageURL and testImageURL2 are publicly accessible images used to
// exercise multimodal requests that trigger the encode stage.
const testImageURL = "https://vllm-public-assets.s3.us-west-2.amazonaws.com/multimodal_asset/cat_snow.jpg"
const testImageURL2 = "https://vllm-public-assets.s3.us-west-2.amazonaws.com/multimodal_asset/flycatcher.jpeg"

var (
	// allSteps lists the full pipeline steps for multimodal requests.
	allSteps = []string{"replace-media-urls", "render", "encode", "prefill", "decode"}
	// textOnlySteps lists the pipeline steps for text-only requests.
	textOnlySteps = []string{"prefill", "decode"}
)

var _ = ginkgo.Describe("Coordinator pipeline", func() {
	ginkgo.When("the request is text only", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("routes a text only chat completion end-to-end", func() {
			runCoordinatorPipeline(reqcommon.PathChatCompletions, []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":"hello"}]}`,
				modelName,
			)), textOnlySteps, 0, tokenLimits{})
		})
	}))

	ginkgo.When("the request carries token limits", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("forwards the client token limits to decode and caps them on prefill and encode", func() {
			runCoordinatorPipeline(reqcommon.PathChatCompletions, []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q},"uuid":"image-0"},{"type":"text","text":"Describe what you see."}]}],"min_tokens":3,"max_tokens":5,"max_completion_tokens":100}`,
				modelName, inlineImageDataURI,
			)), allSteps, 1, tokenLimits{min: 3, max: 5, maxCompletion: 100})
		})
	}))

	ginkgo.When("the request carries token limits and OpenAI passthrough is disabled", ginkgo.Ordered, testWrapper(func() {
		// Passthrough disabled collapses the chat request to the generate wire format
		// on the encode and prefill requests.
		ginkgo.It("forwards the client token limits to decode and caps them on prefill and encode with OpenAI passthrough disabled", func() {
			runCoordinatorPipeline(reqcommon.PathChatCompletions, []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q},"uuid":"image-0"},{"type":"text","text":"Describe what you see."}]}],"min_tokens":3,"max_tokens":5,"max_completion_tokens":100}`,
				modelName, inlineImageDataURI,
			)), allSteps, 1, tokenLimits{min: 3, max: 5, maxCompletion: 100}, coordinatorConfigNIXLGenerate)
		})
	}))

	ginkgo.When("the render step omits the tensors and OpenAI passthrough is disabled", ginkgo.Ordered, testWrapper(func() {
		// The render step asks for no tensors (mm_payload: none). Encode sends the
		// media as content_parts, and prefill sends features with mm_metadata
		// rebuilt from the encode response's EC descriptor.
		ginkgo.It("sends content_parts on encode and mm_metadata features on prefill", func() {
			logs := runCoordinatorPipeline(reqcommon.PathChatCompletions, []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q},"uuid":"image-0"},{"type":"text","text":"Describe what you see."}]}],"max_tokens":150}`,
				modelName, inlineImageDataURI,
			)), allSteps, 1, tokenLimits{}, coordinatorConfigNIXLGenerateMMPayload)
			verifyMMPayloadNonePath(logs)
		})
	}))

	ginkgo.When("the request carries one remote image", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("routes a multimodal image chat completion end-to-end", func() {
			runCoordinatorPipeline(reqcommon.PathChatCompletions, []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q},"uuid":"image-0"},{"type":"text","text":"Describe what you see."}]}],"max_tokens":150}`,
				modelName, testImageURL,
			)), allSteps, 1, tokenLimits{})
		})
	}))

	ginkgo.When("the request carries two remote images", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("routes a multimodal chat completion with two images end-to-end", func() {
			runCoordinatorPipeline(reqcommon.PathChatCompletions, []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q},"uuid":"image-0"},{"type":"image_url","image_url":{"url":%q},"uuid":"image-1"},{"type":"text","text":"What is in these two images?"}]}],"max_tokens":150}`,
				modelName, testImageURL, testImageURL2,
			)), allSteps, 2, tokenLimits{})
		})
	}))

	ginkgo.When("the request carries one inline base64 image", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("routes a multimodal chat completion with an inline base64 image end-to-end", func() {
			runCoordinatorPipeline(reqcommon.PathChatCompletions, []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q},"uuid":"image-0"},{"type":"text","text":"Describe what you see."}]}],"max_tokens":150}`,
				modelName, inlineImageDataURI,
			)), allSteps, 1, tokenLimits{})
		})
	}))

	ginkgo.When("the request carries an inline image without a type", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("routes an untyped image through the full pipeline", func() {
			runCoordinatorPipeline(reqcommon.PathChatCompletions, []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":[{"image_url":{"url":%q}},{"type":"text","text":"Describe what you see."}]}],"max_tokens":150}`,
				modelName, inlineImageDataURI,
			)), allSteps, 1, tokenLimits{})
		})
	}))

	ginkgo.When("the request mixes an inline and a remote image", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("routes a multimodal chat completion with one inline and one remote image end-to-end", func() {
			runCoordinatorPipeline(reqcommon.PathChatCompletions, []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":%q},"uuid":"image-0"},{"type":"image_url","image_url":{"url":%q},"uuid":"image-1"},{"type":"text","text":"Describe what you see in both images."}]}],"max_tokens":150}`,
				modelName, inlineImageDataURI, testImageURL,
			)), allSteps, 2, tokenLimits{})
		})
	}))
})

// inlineImageDataURI is a 64x64 solid-color PNG encoded as a base64 data URI.
// It exercises the inline data: branch of replace-media-urls, which the
// remote-URL specs never reach, while still flowing through encode/prefill/decode.
const inlineImageDataURI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAaUlEQVR4nOzPUQkAIRQAweMwx+sfxViG8GMQdhLsrj3zvezXAbca0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0BrQGtAa0E4AAAD//9Q1AYfjlntsAAAAAElFTkSuQmCC"

// tokenLimits are the output limits a request sends. A zero field means the
// request omits that limit, so its value is not asserted on the decode request.
type tokenLimits struct{ min, max, maxCompletion int }

// runCoordinatorPipeline deploys the e-p-d topology and coordinator, posts the
// given body to path (e.g. /v1/chat/completions or /inference/v1/generate),
// asserts a 200 with a non-empty body, and verifies that the coordinator logs
// show all expected pipeline steps completed. The workload it creates is tracked
// in specWorkload for the group's AfterEach to delete.
// expectedImages is the number of images in the request; when > 0 the encoder
// log assertions are also verified. A non-zero limits.max additionally asserts
// the token-limit contract described on verifyTokenLimits.
// coordinatorConfig, when supplied, overrides the default coordinatorConfigNIXL
// pipeline config for the coordinator deployment.
// It returns the coordinator logs it asserted against so callers can make further
// assertions on them.
func runCoordinatorPipeline(path string, body []byte, expectedSteps []string, expectedImages int, limits tokenLimits, coordinatorConfig ...string) string {
	nsName := getNamespace()
	cfg := coordinatorConfigNIXL
	if len(coordinatorConfig) > 0 {
		cfg = coordinatorConfig[0]
	}
	rolePods := deployPipeline(nsName, pipelineDeployment{coordinatorConfig: cfg})

	status, raw, reqID := postToGateway(path, body)
	gomega.Expect(status).To(gomega.Equal(http.StatusOK),
		"coordinator returned non-200: body=%s", string(raw))
	gomega.Expect(raw).NotTo(gomega.BeEmpty(), "coordinator returned empty body")

	logs := fetchCoordinatorLogs(nsName)
	if gatewayKind == gatewayRouter {
		// The client bodies carry no protected fields, so a drop means the engine
		// rejected the trust token on a pipeline call.
		ginkgo.By("Verifying the router's engine stripped no fields from the pipeline calls")
		gomega.Expect(logHasLine(logs, "dropped client-supplied")).To(gomega.BeFalse(),
			"the router's engine stripped fields from a pipeline call")
		verifyRouterRoleSelection(nsName, logs, reqID, rolePods, slices.Contains(expectedSteps, "encode"))
	}
	verifyCoordinatorSteps(logs, expectedSteps, expectedImages, true, true)
	// The native generate leg, and a chat leg with OpenAI passthrough disabled,
	// speak the generate wire format. On that leg the transfer params sit at the
	// top level of the request body, not nested under sampling_params.extra_args.
	// verifyCoordinatorSteps only substring-matches the prefill body and would
	// still pass with the params nested, so this parses the structured http_body
	// to pin the field's location.
	if path == reqcommon.PathVLLMGenerate || cfg == coordinatorConfigNIXLGenerate || cfg == coordinatorConfigNIXLGenerateMMPayload {
		verifyToplevelTransferParams(logs)
	}
	if threeEPP {
		verifyPerRoleRouting(nsName, slices.Contains(expectedSteps, "encode"), reqID)
	}
	if limits.max > 0 {
		// Prefill is always capped; encode is capped only when the request carries
		// images, since it fires one sub-request per image.
		capSteps := []string{"prefill"}
		if expectedImages > 0 {
			capSteps = append(capSteps, "encode")
		}
		// Mirrors resolveFormat: the pipeline sends generate for a native generate
		// request and for a chat request with passthrough disabled, chat otherwise.
		requestsSpeakChat := path != reqcommon.PathVLLMGenerate && cfg != coordinatorConfigNIXLGenerate && cfg != coordinatorConfigNIXLGenerateMMPayload
		verifyTokenLimits(logs, limits, requestsSpeakChat, capSteps)
	}

	if printLogs {
		testutils.DumpPodsAndLogs(testConfig, nsName, testutils.WithFullLogs())
	}

	return logs
}

// pipelineDeployment selects what deployPipeline deploys.
type pipelineDeployment struct {
	coordinatorConfig string
	// encodeExtraArgs and decodeExtraArgs, when set, replace the extra vLLM args
	// of the encode and decode workers.
	encodeExtraArgs, decodeExtraArgs string
	// grpcParsers replaces the EPP HTTP parsers with gRPC parsers (see withGRPCParsers).
	grpcParsers bool
}

// deployPipeline deploys one worker of each role, the EPP, and a coordinator,
// or the workers and a router when E2E_GATEWAY=router. It waits for gateway
// connectivity and discovery of each worker role. For the router it skips
// the phase routes and, on an existing cluster, forwards the gateway port to
// the router pod until the spec ends. It returns the pod names of each role.
func deployPipeline(nsName string, d pipelineDeployment) map[string][]string {
	// Pool first so the EPP, or the router's engine, can resolve it.
	var appProtocol inferenceapi.AppProtocol
	if d.grpcParsers {
		appProtocol = inferenceapi.AppProtocolH2C
	}
	createInferencePool(nsName, true, appProtocol)
	expectPoolExists()

	encodeReplicas, prefillReplicas, decodeReplicas := 1, 1, 1
	var workloads []string
	if gatewayKind == gatewayRouter {
		workloads = createModelServers(nsName, encodeReplicas, prefillReplicas, decodeReplicas, d.encodeExtraArgs, d.decodeExtraArgs)
		workloads = append(workloads, createRouter(nsName, routerConfigFor(d.coordinatorConfig), d.grpcParsers)...)
	} else {
		workloads = createEndPointPickers(nsName, d.grpcParsers)
		workloads = append(workloads, createModelServers(nsName, encodeReplicas, prefillReplicas, decodeReplicas, d.encodeExtraArgs, d.decodeExtraArgs)...)
		workloads = append(workloads, createCoordinator(nsName, d.coordinatorConfig)...)
	}
	podsInDeploymentsReady(nsName, workloads)
	waitForCoordinatorReady()

	rolePods := map[string][]string{
		"encode":  getPodNames(encodeSelector),
		"prefill": getPodNames(prefillSelector),
		"decode":  getPodNames(decodeSelector),
	}
	gomega.Expect(rolePods["encode"]).Should(gomega.HaveLen(encodeReplicas))
	gomega.Expect(rolePods["prefill"]).Should(gomega.HaveLen(prefillReplicas))
	gomega.Expect(rolePods["decode"]).Should(gomega.HaveLen(decodeReplicas))
	if gatewayKind == gatewayRouter {
		waitForWorkerRoles([]roleEPP{{eppName: gatewayRouter}})
	} else {
		waitForWorkerRoles(eppsToCreate())
	}
	return rolePods
}

// postToGateway posts a JSON body to path through the gateway and returns the
// response status, the response body, and the X-Request-Id it sent.
func postToGateway(path string, body []byte) (int, []byte, string) {
	status, _, raw, reqID := postToGatewayWithHeader(path, body)
	return status, raw, reqID
}

// postToGatewayWithHeader is postToGateway for a spec that reads the response
// headers.
func postToGatewayWithHeader(path string, body []byte) (int, http.Header, []byte, string) {
	req, err := http.NewRequest(http.MethodPost,
		gatewayBaseURL()+path,
		bytes.NewReader(body))
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	req.Header.Set("Content-Type", "application/json")
	// Envoy's pipeline listener preserves a client-supplied x-request-id
	// (preserve_external_request_id) and the coordinator propagates it to every
	// pipeline request, so a unique id here scopes the per-role routing check to this
	// one request. Envoy outlives the per-spec workload and its access log
	// accumulates every request and readiness probe the group sends, so an unscoped
	// parse would match unrelated entries on since-recycled pod IPs.
	reqID := uuid.NewString()
	req.Header.Set("X-Request-Id", reqID)

	client := &http.Client{Timeout: requestTimeout}
	resp, err := client.Do(req)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer resp.Body.Close()

	raw, err := io.ReadAll(resp.Body)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	return resp.StatusCode, resp.Header, raw, reqID
}

// verifyCoordinatorSteps asserts that the coordinator logs show every expected
// step has a "step complete" log entry. When kvNIXL is set it
// also asserts kv_transfer_params on the prefill and decode requests, and when
// expectedImages > 0 it asserts the encode step completed all image
// sub-requests, plus, when ecNIXL is set, the ec_transfer_params total via the
// "merged encode response" marker. The kv/ec params surface in the logs only
// for the NIXL connectors, so those checks are gated accordingly.
func verifyCoordinatorSteps(logs string, expectedSteps []string, expectedImages int, kvNIXL, ecNIXL bool) {
	ginkgo.By("Verifying coordinator logs contain all pipeline steps")

	for _, step := range expectedSteps {
		stepField := `"step":"` + step + `"`
		gomega.Expect(logHasLine(logs, `"body":"step complete"`, stepField)).To(gomega.BeTrue(),
			"coordinator logs have no 'step complete' entry for step %q", step)
	}

	if kvNIXL {
		// kv_transfer_params surfaces in three places in the NIXL handshake.
		// Prefill request: the coordinator forwards kv_transfer_params in the
		// outgoing prefill request body (gateway/client.go "request body" trace).
		// Prefill response: the prefill server returns kv_transfer_params with
		// do_remote_prefill=true; use that field to distinguish the prefill
		// response from encode responses, which carry "kv_transfer_params":null.
		// Decode: the request goes out via a reverse proxy the gateway client
		// never sees, so the kv connector's "preparing decode kv params" trace,
		// which always sets do_remote_prefill=true, is where the decode request surfaces.
		ginkgo.By("Verifying kv_transfer_params forwarded on the prefill request")
		gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-llm-d-epp-profile":"prefill"`, `"kv_transfer_params"`)).To(gomega.BeTrue(),
			"coordinator logs have no prefill request body carrying kv_transfer_params")

		ginkgo.By("Verifying kv_transfer_params in the prefill response")
		gomega.Expect(logHasLine(logs, `"body":"response body"`, `"do_remote_prefill":true`)).To(gomega.BeTrue(),
			"coordinator logs have no prefill response body carrying kv_transfer_params with do_remote_prefill=true")

		ginkgo.By("Verifying kv_transfer_params on the decode request")
		gomega.Expect(logHasLine(logs, `"body":"preparing decode kv params"`, `"do_remote_prefill":true`)).To(gomega.BeTrue(),
			"coordinator logs have no decode kv_transfer_params with do_remote_prefill=true")
	}

	if expectedImages > 0 {
		// The encode step fans out one sub-request per image; this marker is
		// logged by the step itself, so it holds for any ec connector.
		ginkgo.By("Verifying encode completed all image sub-requests")
		gomega.Expect(logHasLine(logs, `"body":"all sub-requests complete"`, fmt.Sprintf(`"count":%d`, expectedImages))).To(gomega.BeTrue(),
			"coordinator logs missing 'all sub-requests complete' with count=%d", expectedImages)

		if ecNIXL {
			// The NIXL ec connector merges one ec_transfer_params entry per image
			// ("merged encode response","total":N), then the merged set is carried
			// on the prefill request body.
			ginkgo.By("Verifying ec_transfer_params merged for all images")
			gomega.Expect(logHasLine(logs, `"body":"merged encode response"`, fmt.Sprintf(`"total":%d`, expectedImages))).To(gomega.BeTrue(),
				"coordinator logs missing merged encode response with total=%d", expectedImages)

			ginkgo.By("Verifying ec_transfer_params forwarded on the prefill request")
			gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-llm-d-epp-profile":"prefill"`, `"ec_transfer_params"`)).To(gomega.BeTrue(),
				"coordinator logs have no prefill request body carrying ec_transfer_params")
		}
	}
}

// verifyToplevelTransferParams pins the generate leg's transfer-param location
// from the coordinator's own log output: the prefill request body carries
// kv_transfer_params at the top level and its sampling_params has no
// extra_args, so a regression that nests the params under
// sampling_params.extra_args fails. verifyCoordinatorSteps only substring-
// matches the prefill body, which still passes with the params nested, so this
// parses the structured http_body the gateway logs at TRACE (log_level 5).
func verifyToplevelTransferParams(logs string) {
	ginkgo.By("Verifying the generate prefill body carries top-level kv_transfer_params")
	body := parsePrefillGenerateBody(logs)

	kv, ok := body["kv_transfer_params"].(map[string]any)
	gomega.Expect(ok).To(gomega.BeTrue(),
		"generate prefill body has no top-level kv_transfer_params object: %v", body)
	gomega.Expect(kv).NotTo(gomega.BeEmpty(),
		"generate prefill body top-level kv_transfer_params is empty: %v", body)

	sampling, ok := body["sampling_params"].(map[string]any)
	gomega.Expect(ok).To(gomega.BeTrue(),
		"generate prefill body has no sampling_params object: %v", body)
	gomega.Expect(sampling).NotTo(gomega.HaveKey("extra_args"),
		"generate prefill body nests transfer params under sampling_params.extra_args: %v", body)
}

// parsePrefillGenerateBody returns the prefill leg's outgoing request body from
// the coordinator log: the gateway's TRACE "request body" record whose
// x-llm-d-epp-profile is prefill, with its http_body field decoded. The body is the
// redacted map the gateway logs (long strings collapsed), which keeps every
// structural field this check reads.
func parsePrefillGenerateBody(logs string) map[string]any {
	prefillLine := ""
	for _, line := range strings.Split(logs, "\n") {
		if strings.Contains(line, `"x-llm-d-epp-profile":"prefill"`) && strings.Contains(line, `"http_body":{`) {
			prefillLine = line
			break
		}
	}
	gomega.Expect(prefillLine).NotTo(gomega.BeEmpty(),
		"coordinator logs have no prefill request body carrying an http_body field (is the coordinator at log_level 5?)")

	bodyJSON := extractJSONObject(prefillLine, `"http_body":`)
	var body map[string]any
	gomega.Expect(json.Unmarshal([]byte(bodyJSON), &body)).To(gomega.Succeed(),
		"prefill http_body is not valid JSON: %s", bodyJSON)
	return body
}

// extractJSONObject returns the JSON object that follows key (e.g.
// `"http_body":`) in s. It locates key anywhere in s and brace-scans forward
// with awareness of string literals, so braces inside quoted values and any
// fields logged after the object do not confuse the result.
func extractJSONObject(s, key string) string {
	i := strings.Index(s, key)
	gomega.Expect(i).To(gomega.BeNumerically(">=", 0), "log line has no %s field: %s", key, s)
	start := i + len(key)
	for start < len(s) && s[start] != '{' {
		start++
	}
	gomega.Expect(start).To(gomega.BeNumerically("<", len(s)), "no JSON object follows %s: %s", key, s)

	depth := 0
	inString, escaped := false, false
	for j := start; j < len(s); j++ {
		c := s[j]
		switch {
		case escaped:
			escaped = false
		case inString:
			switch c {
			case '\\':
				escaped = true
			case '"':
				inString = false
			}
		case c == '"':
			inString = true
		case c == '{':
			depth++
		case c == '}':
			depth--
		}
		if depth == 0 {
			return s[start : j+1]
		}
	}
	return s[start:]
}

// verifyPerRoleRouting asserts the Envoy x-llm-d-epp-profile dispatch (envoy-3-epp.yaml)
// delivered each pipeline request to a worker of its own role. The Envoy access log
// records the x-llm-d-epp-profile value and the upstream pod for every request, so each
// request must land on a pod whose role matches its profile. This is echo-mode
// independent and catches a misrouted or swapped x-llm-d-epp-profile route, which a
// status-code check (all workers return a plausible 200) cannot.
//
// reqID scopes the access-log parse to this request (see parseEnvoyProfileRoutes).
//
// The check is on where each request landed, not how many: the coordinator propagates
// the one shared request id (reqID) to every request, so the per-image encode sub-requests
// are indistinguishable in the access log. Their count is already asserted from the
// coordinator logs (see "all sub-requests complete" in verifyCoordinatorSteps);
// here we require the encode profile to appear only when the pipeline runs the
// encode step (expectEncode), and prefill and decode to always appear. The
// generate path carries images but encodes inline on prefill, so it runs no
// encode request despite the images.
func verifyPerRoleRouting(nsName string, expectEncode bool, reqID string) {
	ginkgo.By("Verifying each pipeline request was routed to its own role's worker")

	roleIPs := map[string]map[string]bool{}
	for _, e := range eppsToCreate() {
		roleIPs[e.role] = podIPs(roleSelector(e.role))
	}

	// Envoy flushes access logs asynchronously, so poll until every expected role
	// request is recorded before asserting where each was routed.
	gomega.Eventually(func(g gomega.Gomega) {
		routes := parseEnvoyProfileRoutes(fetchDeploymentLogs(nsName, "envoy", "envoy"), roleIPs, reqID)
		for _, e := range eppsToCreate() {
			role := e.role
			if role == "encode" && !expectEncode {
				g.Expect(routes[role]).To(gomega.BeEmpty(),
					"request produced an encode request in the Envoy access log but the pipeline runs no encode step")
				continue
			}
			g.Expect(routes[role]).ToNot(gomega.BeEmpty(),
				"no %s request recorded in the Envoy access log", role)
			for _, upstream := range routes[role] {
				g.Expect(roleIPs[role]).To(gomega.HaveKey(upstream),
					"%s request routed to upstream %s, not a %s-role pod; x-llm-d-epp-profile routing is wrong",
					role, upstream, role)
			}
		}
	}, readyTimeout, defaultInterval).Should(gomega.Succeed())
}

// verifyRouterRoleSelection checks the router's engine "Request handled"
// records for reqID: each profile must have selected only rolePods of the role
// it is named after, with encode present exactly when expectEncode is set. The
// step logs show which profile the pipeline asked for, not which worker the
// engine picked.
func verifyRouterRoleSelection(nsName, logs, reqID string, rolePods map[string][]string, expectEncode bool) {
	ginkgo.By("Verifying the router's engine selected a pod of each profile's role")
	selected := routerProfileSelections(nsName, logs, reqID)
	for _, role := range []string{"encode", "prefill", "decode"} {
		if role == "encode" && !expectEncode {
			gomega.Expect(selected[role]).To(gomega.BeEmpty(),
				"the engine scheduled an encode request but the pipeline runs no encode step")
			continue
		}
		gomega.Expect(selected[role]).NotTo(gomega.BeEmpty(), "no %s selection in the router's Request handled records", role)
		for _, pod := range selected[role] {
			gomega.Expect(rolePods[role]).To(gomega.ContainElement(pod),
				"%s profile selected pod %s, not a %s-role pod", role, pod, role)
		}
	}
}

// routerProfileSelections extracts the selected pod names per scheduling
// profile from the router engine's "Request handled" log lines for reqID.
func routerProfileSelections(nsName, logs, reqID string) map[string][]string {
	selected := map[string][]string{}
	for line := range strings.SplitSeq(logs, "\n") {
		// Most lines are TRACE metrics records, so skip them before decoding.
		if !strings.Contains(line, "Request handled") {
			continue
		}
		var record struct {
			Body             string              `json:"body"`
			RequestID        string              `json:"x-request-id"`
			ProfileEndpoints map[string][]string `json:"profileEndpoints"`
		}
		if json.Unmarshal([]byte(line), &record) != nil || record.Body != "Request handled" || record.RequestID != reqID {
			continue
		}
		for profile, ids := range record.ProfileEndpoints {
			for _, id := range ids {
				// Endpoint IDs are <namespace>/<pod>-rank-<n>.
				pod := strings.TrimPrefix(id, nsName+"/")
				if i := strings.LastIndex(pod, "-rank-"); i >= 0 {
					pod = pod[:i]
				}
				selected[profile] = append(selected[profile], pod)
			}
		}
	}
	return selected
}

// parseEnvoyProfileRoutes extracts the per-role pipeline requests from the Envoy access
// log (format defined in envoy-3-epp.yaml). It returns, per x-llm-d-epp-profile value in
// roles, the upstream pod IPs Envoy routed those requests to. Only lines carrying
// reqID are considered: Envoy outlives the per-spec workload and its access log
// accumulates, so scoping by request id keeps unrelated requests (on
// since-recycled pod IPs) out. Lines whose profile is not a known role (the
// external client request and readiness probes take the default route) are ignored.
func parseEnvoyProfileRoutes(logs string, roles map[string]map[string]bool, reqID string) map[string][]string {
	out := map[string][]string{}
	for _, line := range strings.Split(logs, "\n") {
		if !strings.Contains(line, "[envoy]") {
			continue
		}
		fields := map[string]string{}
		for _, tok := range strings.Fields(line) {
			if k, v, ok := strings.Cut(tok, "="); ok {
				fields[k] = v
			}
		}
		if fields["id"] != reqID {
			continue
		}
		profile := fields["epp-profile"]
		if _, ok := roles[profile]; !ok {
			continue
		}
		// upstream is host:port; keep the IP. Envoy renders an unassigned
		// upstream as "-" (an interim flush entry for an in-flight request, or a
		// request that never reached a backend); skip those.
		upstream := fields["upstream"]
		if upstream == "" || upstream == "-" {
			continue
		}
		if i := strings.LastIndex(upstream, ":"); i >= 0 {
			upstream = upstream[:i]
		}
		out[profile] = append(out[profile], upstream)
	}
	return out
}

// fetchDeploymentLogs returns the named container's logs across all pods of the
// given Deployment.
func fetchDeploymentLogs(nsName, deployment, container string) string {
	args := []string{"logs", "deployment/" + deployment,
		"-c", container, "--namespace=" + nsName}
	if k8sContext != "" {
		args = append(args, "--context="+k8sContext)
	}

	//#nosec G204 -- Fixed kubectl executable; deployment, container and context names are test-controlled argv, without a shell.
	out, err := exec.Command("kubectl", args...).CombinedOutput()
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred(),
		"failed to fetch %s logs: %s", deployment, string(out))
	return string(out)
}

// fetchCoordinatorLogs returns the coordinator container's pod logs, or the
// router container's when E2E_GATEWAY=router.
func fetchCoordinatorLogs(nsName string) string {
	if gatewayKind == gatewayRouter {
		return fetchDeploymentLogs(nsName, gatewayRouter, gatewayRouter)
	}
	return fetchDeploymentLogs(nsName, "llm-d-coordinator", "coordinator")
}

// verifyTokenLimits asserts the pipeline's token-limit contract: the decode
// request forwards the client's limits unchanged, while the synthetic prefill and
// encode requests (capSteps) cap output to a single token and strip min_tokens.
// CapSingleToken writes every output cap field the request format defines, so a
// chat request always carries max_completion_tokens=1 and a generate request
// never carries the field at all, whatever the client sent. Pipeline request
// bodies surface only at TRACE, so this relies on the coordinator running at
// log_level 5.
func verifyTokenLimits(logs string, limits tokenLimits, requestsSpeakChat bool, capSteps []string) {
	ginkgo.By("Verifying decode request forwards the client min_tokens/max_tokens")
	gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-llm-d-epp-profile":"decode"`,
		fmt.Sprintf(`"min_tokens":%d`, limits.min), fmt.Sprintf(`"max_tokens":%d`, limits.max))).To(gomega.BeTrue(),
		"coordinator logs have no decode request body carrying min_tokens=%d and max_tokens=%d", limits.min, limits.max)

	if limits.maxCompletion > 0 {
		ginkgo.By("Verifying decode request forwards the client max_completion_tokens")
		gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-llm-d-epp-profile":"decode"`,
			fmt.Sprintf(`"max_completion_tokens":%d`, limits.maxCompletion))).To(gomega.BeTrue(),
			"coordinator logs have no decode request body carrying max_completion_tokens=%d", limits.maxCompletion)
	}

	for _, phase := range capSteps {
		phaseField := `"x-llm-d-epp-profile":"` + phase + `"`

		ginkgo.By("Verifying " + phase + " request caps max_tokens to 1")
		gomega.Expect(logHasLine(logs, `"body":"request body"`, phaseField, `"max_tokens":1`)).To(gomega.BeTrue(),
			"coordinator logs have no %s request body carrying max_tokens=1", phase)

		ginkgo.By("Verifying " + phase + " request strips min_tokens")
		gomega.Expect(logHasLine(logs, `"body":"request body"`, phaseField, `"min_tokens"`)).To(gomega.BeFalse(),
			"%s request body must not carry min_tokens", phase)

		if requestsSpeakChat {
			ginkgo.By("Verifying " + phase + " request caps max_completion_tokens to 1")
			gomega.Expect(logHasLine(logs, `"body":"request body"`, phaseField, `"max_completion_tokens":1`)).To(gomega.BeTrue(),
				"coordinator logs have no %s request body carrying max_completion_tokens=1", phase)
		} else {
			ginkgo.By("Verifying " + phase + " request drops max_completion_tokens")
			gomega.Expect(logHasLine(logs, `"body":"request body"`, phaseField, `"max_completion_tokens"`)).To(gomega.BeFalse(),
				"%s request body must not carry max_completion_tokens on the generate wire format", phase)
		}
	}
}

// verifyEncodeSkipped asserts the coordinator skipped the encode fan-out on the
// generate path. The skip marker is logged immediately before the step returns,
// so its presence is dispositive: the prefill worker encodes inline from
// kwargs_data and no encode sub-request is issued. It takes the logs rather than
// fetching them again: runCoordinatorPipeline already holds the logs it asserted
// against.
func verifyEncodeSkipped(logs string) {
	ginkgo.By("Verifying encode was skipped for the generate request")
	gomega.Expect(logHasLine(logs, `"body":"skipping encode for generate request"`)).To(gomega.BeTrue(),
		"coordinator logs missing 'skipping encode for generate request'")
}

// verifyMMPayloadNonePath asserts that, with the render tensors omitted,
// generate-format encode requests carry the media as content_parts and the
// prefill request carries features with mm_metadata in place of kwargs_data.
func verifyMMPayloadNonePath(logs string) {
	ginkgo.By("Verifying encode requests carry content_parts and no kwargs_data")
	gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-llm-d-epp-profile":"encode"`, `"content_parts"`)).To(gomega.BeTrue(),
		"coordinator logs have no encode request body carrying content_parts")
	gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-llm-d-epp-profile":"encode"`, `"kwargs_data"`)).To(gomega.BeFalse(),
		"encode request body must not carry kwargs_data when render omitted the tensors")

	ginkgo.By("Verifying the prefill request carries mm_metadata features and no content_parts")
	body := parsePrefillGenerateBody(logs)
	gomega.Expect(body).NotTo(gomega.HaveKey("content_parts"), "generate prefill body must not carry content_parts: %v", body)
	features, ok := body["features"].(map[string]any)
	gomega.Expect(ok).To(gomega.BeTrue(), "generate prefill body has no features object: %v", body)
	gomega.Expect(features).To(gomega.HaveKeyWithValue("kwargs_data", gomega.HaveKeyWithValue("image", gomega.Equal([]any{nil}))),
		"generate prefill features must carry null kwargs_data: %v", features)
	gomega.Expect(features).To(gomega.HaveKeyWithValue("mm_metadata", gomega.HaveKeyWithValue("image", gomega.ConsistOf(gomega.Not(gomega.BeNil())))),
		"generate prefill features must carry mm_metadata: %v", features)

	ginkgo.By("Verifying the prefill mm_metadata was rebuilt from the encode EC descriptor")
	// The log redacts the encoded mm_metadata value, so the check pins its
	// source: render returned none, and the image's descriptor carries the
	// field the rebuild encodes.
	gomega.Expect(logHasLine(logs, `"logger":"handler.render"`, `"body":"response"`, `"mm_metadata_len":0`)).To(gomega.BeTrue(),
		"render response must carry no mm_metadata")
	hashes, _ := features["mm_hashes"].(map[string]any)
	imageHashes, _ := hashes["image"].([]any)
	gomega.Expect(imageHashes).To(gomega.HaveLen(1), "generate prefill features must carry one image mm_hash: %v", features)
	gomega.Expect(body).To(gomega.HaveKeyWithValue("ec_transfer_params",
		gomega.HaveKeyWithValue(imageHashes[0], gomega.HaveKeyWithValue("metadata", gomega.HaveKey("image_grid_thw")))),
		"generate prefill ec_transfer_params must carry image_grid_thw for the image: %v", body)
}

// logHasLine reports whether any single line in logs contains all of substrs.
func logHasLine(logs string, substrs ...string) bool {
	for _, line := range strings.Split(logs, "\n") {
		matched := true
		for _, s := range substrs {
			if !strings.Contains(line, s) {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}
