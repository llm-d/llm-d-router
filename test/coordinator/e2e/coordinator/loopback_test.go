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
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"github.com/onsi/gomega/gexec"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/types"
	sigsyaml "sigs.k8s.io/yaml"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/test/coordinator/e2e/internal/e2eutil"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// Loopback specs (llm-d/llm-d-router#4828).
//
// The coordinator runs with an sgl-router sidecar in its pod. Text requests
// go coordinator -> sgl-router (127.0.0.1:30000) -> coordinator callback
// listener (127.0.0.1:8081) -> SGLang prefill/decode workers, and the answer
// returns the same way. The workers are real SGLang servers in
// disaggregated prefill/decode mode, not the vLLM simulator: the callback
// /generate leg requires the kv-sglang connector, a prefill response carrying
// the x-llm-d-prefiller-host-port header, and the SGLang HTTP worker contract
// (/model_info, /health_generate), none of which the simulator serves.
//
// These specs are gated on E2E_LOOPBACK_SGLANG_WORKERS=true (default off):
// they need GPU nodes (one GPU per SGLang worker), the SGLang and sgl-router
// images, and HuggingFace access for the model weights and the router's
// tokenizer. The kind-run prerequisites are listed in the file header of
// test/e2e/artifacts/environments/dev/loopback-sglang/sglang-pd-workers.yaml.
// The gRPC callback (issue item 5) is not covered here: it waits on
// sgl-project/sglang#55024.
//
// The specs share one topology per spec: InferencePool + EPP (the suite's
// single-EPP config) + one SGLang prefill and one SGLang decode worker +
// coordinator with the sgl-router sidecar. The encode phase has no worker,
// so readiness waits only on the prefill and decode phase routes.

var _ = ginkgo.Describe("Coordinator pipeline - SGLang Loopback", func() {
	ginkgo.When("a text chat completion goes through Loopback", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("routes text through sgl-router and back with tokens lowered once", func() {
			if !loopbackSGLangWorkers {
				ginkgo.Skip("E2E_LOOPBACK_SGLANG_WORKERS is off: Loopback needs GPU SGLang workers")
			}
			nsName := getNamespace()
			setupLoopbackTopology(nsName, coordinatorConfigLoopback, 0)
			waitForCallbackReady(nsName)

			reqID := uuid.NewString()
			body := []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":"hello"}],"max_tokens":16}`,
				loopbackModelName,
			))
			raw := postGateway(reqcommon.PathChatCompletions, body, reqID)
			var chat struct {
				Choices []struct {
					Message struct {
						Content string `json:"content"`
					} `json:"message"`
				} `json:"choices"`
			}
			gomega.Expect(json.Unmarshal(raw, &chat)).To(gomega.Succeed(), "chat response is not valid JSON: %s", string(raw))
			gomega.Expect(chat.Choices).NotTo(gomega.BeEmpty(), "chat response has no choices: %s", string(raw))

			// The callback leg lowers the text exactly once: sgl-router
			// tokenizes the prompt and the prefill leg posts /generate with
			// input_ids. The public leg never runs the pipeline directly, so
			// no prefill request body for this id carries the chat path.
			logs := fetchCoordinatorLogs(nsName)
			gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-request-id":"`+reqID+`"`,
				`"path":"/generate"`, `"input_ids"`)).To(gomega.BeTrue(),
				"coordinator logs have no /generate prefill body with input_ids for request %s", reqID)
			gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-request-id":"`+reqID+`"`,
				`"path":"/v1/chat/completions"`)).To(gomega.BeFalse(),
				"coordinator logs show a direct-pipeline prefill for text request %s; it should have gone through Loopback", reqID)
		})
	}))

	ginkgo.When("a token-array completions request arrives", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("stays on the direct pipeline and never reaches the callback leg", func() {
			if !loopbackSGLangWorkers {
				ginkgo.Skip("E2E_LOOPBACK_SGLANG_WORKERS is off: Loopback needs GPU SGLang workers")
			}
			nsName := getNamespace()
			setupLoopbackTopology(nsName, coordinatorConfigLoopback, 0)
			waitForCallbackReady(nsName)

			reqID := uuid.NewString()
			body := []byte(fmt.Sprintf(
				`{"model":%q,"prompt":[1000,1001,1002,1003,1004],"max_tokens":8}`,
				loopbackModelName,
			))
			raw := postGateway(reqcommon.PathCompletions, body, reqID)
			gomega.Expect(raw).NotTo(gomega.BeEmpty(), "completions response is empty")

			// The direct pipeline posts the completions body to prefill on
			// its own path. No /generate leg for this id means sgl-router
			// never saw it.
			logs := fetchCoordinatorLogs(nsName)
			gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-request-id":"`+reqID+`"`,
				`"x-llm-d-epp-profile":"prefill"`, `"path":"/v1/completions"`)).To(gomega.BeTrue(),
				"coordinator logs have no direct-pipeline prefill for token-array request %s", reqID)
			gomega.Expect(logHasLine(logs, `"body":"request body"`, `"x-request-id":"`+reqID+`"`,
				`"path":"/generate"`)).To(gomega.BeFalse(),
				"coordinator logs show a /generate leg for token-array request %s; it should have stayed on the direct pipeline", reqID)
		})
	}))

	ginkgo.When("a client reaches the callback listener directly", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("serves only the SGLang worker contract and hides kv_events", func() {
			if !loopbackSGLangWorkers {
				ginkgo.Skip("E2E_LOOPBACK_SGLANG_WORKERS is off: Loopback needs GPU SGLang workers")
			}
			nsName := getNamespace()
			setupLoopbackTopology(nsName, coordinatorConfigLoopback, 0)
			session, callbackURL := forwardCallback(nsName)
			defer func() {
				_ = stopPortForward(session)
			}()

			// Unlowered text routes are not worker routes: the allowlist
			// rejects them instead of reaching the pipeline.
			for _, tc := range []struct{ method, path, body string }{
				{http.MethodPost, reqcommon.PathChatCompletions, `{"messages":[]}`},
				{http.MethodPost, reqcommon.PathCompletions, `{"prompt":"hello"}`},
				{http.MethodGet, "/v1/models", ""},
			} {
				status, _ := postCallback(callbackURL, tc.method, tc.path, tc.body)
				gomega.Expect(status).To(gomega.Equal(http.StatusNotFound),
					"callback listener answered %s %s with %d, want 404", tc.method, tc.path, status)
			}

			// Introspection answers from the decode worker through the
			// gateway, without advertising a KV-event subscription.
			for _, path := range []string{"/server_info", "/model_info"} {
				status, raw := postCallback(callbackURL, http.MethodGet, path, "")
				gomega.Expect(status).To(gomega.Equal(http.StatusOK),
					"callback listener answered GET %s with %d: %s", path, status, string(raw))
				var info map[string]any
				gomega.Expect(json.Unmarshal(raw, &info)).To(gomega.Succeed(),
					"GET %s did not return JSON: %s", path, string(raw))
				gomega.Expect(info).To(gomega.HaveKeyWithValue("served_model_name", loopbackModelName),
					"GET %s served_model_name is not %q: %v", path, loopbackModelName, info)
				gomega.Expect(info).NotTo(gomega.HaveKey("kv_events"),
					"GET %s must omit kv_events so sgl-router stays stateless: %v", path, info)
			}

			for _, path := range []string{"/health", "/health_generate"} {
				status, _ := postCallback(callbackURL, http.MethodGet, path, "")
				gomega.Expect(status).To(gomega.Equal(http.StatusOK),
					"callback listener answered GET %s with %d, want 200", path, status)
			}
		})
	}))

	ginkgo.When("a streaming request is aborted through the callback listener", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("cancels the worker streams and ends the client stream early", func() {
			if !loopbackSGLangWorkers {
				ginkgo.Skip("E2E_LOOPBACK_SGLANG_WORKERS is off: Loopback needs GPU SGLang workers")
			}
			nsName := getNamespace()
			setupLoopbackTopology(nsName, coordinatorConfigLoopback, 0)
			waitForCallbackReady(nsName)
			session, callbackURL := forwardCallback(nsName)
			defer func() {
				_ = stopPortForward(session)
			}()

			// abort_all is used instead of one rid: sgl-router mints the
			// rid opaquely, and exact-rid matching is covered by the unit
			// test TestSGLangCallbackAbortsWorkerStreams.
			reqID := uuid.NewString()
			body := []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":"count slowly"}],"max_tokens":4096,"stream":true}`,
				loopbackModelName,
			))
			firstChunk, done := postStreamChatCompletions(body, reqID)
			select {
			case <-firstChunk:
			case <-time.After(requestTimeout):
				ginkgo.Fail("streaming chat produced no chunk within the timeout")
			}

			status, _ := postCallback(callbackURL, http.MethodPost, "/abort_request", `{"abort_all":true}`)
			gomega.Expect(status).To(gomega.Equal(http.StatusOK),
				"callback listener answered POST /abort_request with %d, want 200", status)

			// The stream ends because the abort cancelled the worker legs,
			// not because generation ran to max_tokens: far fewer than 4096
			// chunks arrive.
			select {
			case got := <-done:
				gomega.Expect(got.err).NotTo(gomega.HaveOccurred(), "streaming chat failed: %v", got.err)
				gomega.Expect(got.status).To(gomega.Equal(http.StatusOK), "streaming chat status is %d", got.status)
				chunks := strings.Count(string(got.body), "data:")
				gomega.Expect(chunks).To(gomega.BeNumerically("<", 100),
					"stream delivered %d chunks after the abort; it should have ended early", chunks)
			case <-time.After(requestTimeout):
				ginkgo.Fail("streaming chat did not end within the timeout after abort")
			}
		})
	}))

	ginkgo.When("the coordinator pod is deleted mid-stream", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("keeps the callback listener open until the in-flight request finishes", func() {
			if !loopbackSGLangWorkers {
				ginkgo.Skip("E2E_LOOPBACK_SGLANG_WORKERS is off: Loopback needs GPU SGLang workers")
			}
			nsName := getNamespace()
			setupLoopbackTopology(nsName, coordinatorConfigLoopbackDrain, loopbackDrainGraceSeconds)
			waitForCallbackReady(nsName)

			reqID := uuid.NewString()
			body := []byte(fmt.Sprintf(
				`{"model":%q,"messages":[{"role":"user","content":"hello"}],"max_tokens":256,"stream":true}`,
				loopbackModelName,
			))
			firstChunk, done := postStreamChatCompletions(body, reqID)
			select {
			case <-firstChunk:
			case <-time.After(requestTimeout):
				ginkgo.Fail("streaming chat produced no chunk within the timeout")
			}

			// Pod deletion SIGTERMs the coordinator, which drains for
			// drain_timeout and then shuts down; the callback listener
			// stays open while the in-flight request finishes. Deletion
			// also SIGTERMs the sidecar, so this also depends on sgl-router
			// letting its in-flight request finish instead of cutting it.
			deleteCoordinatorPod(nsName)

			select {
			case got := <-done:
				gomega.Expect(got.err).NotTo(gomega.HaveOccurred(), "streaming chat failed during drain: %v", got.err)
				gomega.Expect(got.status).To(gomega.Equal(http.StatusOK), "streaming chat status during drain is %d", got.status)
				gomega.Expect(string(got.body)).To(gomega.ContainSubstring("data: [DONE]"),
					"streaming chat did not complete during drain: %s", string(got.body))
			case <-time.After(loopbackDrainGraceSeconds * time.Second):
				ginkgo.Fail("streaming chat did not finish within the drain grace period")
			}
		})
	}))
})

// loopbackDrainGraceSeconds bounds the drain spec: the pod's
// terminationGracePeriodSeconds must cover drain_timeout plus
// shutdown_timeout, or the kubelet SIGKILLs the pod mid-drain.
const loopbackDrainGraceSeconds = 60

// coordinatorConfigLoopback is coordinatorConfigNIXL with the SGLang KV
// connector the callback /generate leg requires, explicit Loopback addresses,
// and a shutdown timeout that leaves in-flight streams room to finish. The
// render step stays: the direct pipeline (token-array completions) still
// uses it, and the suite-wide renderer is already deployed.
const coordinatorConfigLoopback = `log_level: 5
server:
  listen_addr: ":8080"
  sgl_router_addr: "127.0.0.1:30000"
  callback_listen_addr: "127.0.0.1:8081"
  read_timeout: 30s
  shutdown_timeout: 30s

gateway:
  address: "http://${GATEWAY_SERVICE}.${NAMESPACE}.svc:8081"
  max_idle_conns_per_host: 100
  idle_conn_timeout: 90s
  timeout: 60s

pipeline:
  kv_connector: kv-sglang
  ec_connector: ec-nixl
  worker_format: passthrough
  steps:
    - type: replace-media-urls
      params:
        download_timeout: 30s
        max_concurrent_downloads: 10
    - type: render
      params:
        address: "http://vllm-render.${RENDER_NAMESPACE}.svc:${VLLM_RENDER_PORT}"
        timeout: 60s
    - type: encode
      params:
        max_parallel: 8
    - type: prefill
    - type: decode
`

// coordinatorConfigLoopbackDrain is coordinatorConfigLoopback with a drain
// window: on SIGTERM the coordinator keeps serving in-flight requests for
// drain_timeout before shutdown starts.
var coordinatorConfigLoopbackDrain = mustReplace(
	coordinatorConfigLoopback, "shutdown_timeout: 30s",
	"shutdown_timeout: 30s\n  drain_timeout: 20s")

// setupLoopbackTopology deploys one spec's Loopback topology (pool, EPP,
// SGLang workers, coordinator with the sgl-router sidecar) and waits until
// the prefill and decode phase routes and the coordinator answer. The
// workload is tracked in specWorkload for the group's AfterEach to delete.
// graceSeconds, when positive, raises the coordinator pod's termination
// grace period after creation so a drain outlives the suite's 1s override.
func setupLoopbackTopology(nsName, cfg string, graceSeconds int64) {
	createInferencePool(nsName, true)
	expectPoolExists()

	workloads := createEndPointPickers(nsName)
	workloads = append(workloads, createSGLangWorkers(nsName)...)
	workloads = append(workloads, createLoopbackCoordinator(nsName, cfg)...)
	if graceSeconds > 0 {
		setCoordinatorGracePeriod(nsName, graceSeconds)
	}
	podsInDeploymentsReady(nsName, workloads)

	waitForLoopbackRoutesReady()
	waitForCoordinatorReady()

	gomega.Expect(getPodNames(prefillSelector)).Should(gomega.HaveLen(1))
	gomega.Expect(getPodNames(decodeSelector)).Should(gomega.HaveLen(1))
}

// createSGLangWorkers deploys the SGLang prefill and decode workers from the
// loopback-sglang manifest without waiting for readiness, returning the
// created object ids. It appends the created ids to specWorkload.
func createSGLangWorkers(nsName string) []string {
	subs := map[string]string{
		"${POOL_NAME}":    poolNameBase,
		"${MODEL_NAME}":   loopbackModelName,
		"${SGLANG_IMAGE}": sglangImage,
	}
	docs := testutils.ReadYaml(sglangWorkersManifest)
	docs = e2eutil.SubstituteMany(docs, subs)
	return createTracked(nsName, docs, &specWorkload)
}

// createLoopbackCoordinator builds the coordinator ConfigMap from the given
// pipeline config and deploys the coordinator Deployment with the sgl-router
// sidecar injected, without waiting for readiness, returning the created
// object ids. It appends the created ids to specWorkload.
func createLoopbackCoordinator(nsName, config string) []string {
	coordinatorYAML := e2eutil.SubstituteMany([]string{config}, map[string]string{
		"${NAMESPACE}":        nsName,
		"${RENDER_NAMESPACE}": baseNsName,
		"${VLLM_RENDER_PORT}": vllmRenderPort,
		"${GATEWAY_SERVICE}":  gatewayKind,
	})[0]
	cm := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "llm-d-coordinator-config",
			Namespace: nsName,
		},
		Data: map[string]string{"coordinator.yaml": coordinatorYAML},
	}
	err := testConfig.K8sClient.Create(testConfig.Context, cm)
	if err != nil && !apierrors.IsAlreadyExists(err) {
		gomega.Expect(err).NotTo(gomega.HaveOccurred(), "creating coordinator ConfigMap")
	}
	specWorkload = append(specWorkload, "ConfigMap/llm-d-coordinator-config")

	// Only the Deployment is created per spec (see createStableInfra).
	docs := e2eutil.FilterKinds(coordinatorComponentDocs(), "ConfigMap", "Service", "ServiceAccount")
	docs = e2eutil.SubstituteMany(docs, coordinatorSubstitutions())
	docs = e2eutil.RemoveEmptyArgs(docs)
	docs = injectSGLRouterSidecar(docs)

	return createTracked(nsName, docs, &specWorkload)
}

// injectSGLRouterSidecar appends the sgl-router container to the coordinator
// Deployment's pod template, so the sidecar shares the pod's loopback
// interface with the coordinator: the coordinator forwards to it on
// 127.0.0.1:30000 and it calls back on 127.0.0.1:8081. The sidecar points at
// the callback listener as its only worker; --model-id is required for the
// router to tokenize text requests, and the tokenizer for that model is
// downloaded from HuggingFace unless --tokenizer-path is given. The
// --disable-circuit-breaker and --strict-openai-lowering flags are the ones
// agreed for #4828; confirm them against `sgl-router --help` if the sidecar
// fails to start.
func injectSGLRouterSidecar(docs []string) []string {
	out := make([]string, 0, len(docs))
	for _, doc := range docs {
		trimmed := strings.TrimSpace(doc)
		if trimmed == "" {
			continue
		}
		obj := &unstructured.Unstructured{}
		gomega.Expect(sigsyaml.Unmarshal([]byte(doc), &obj.Object)).To(gomega.Succeed(),
			"decoding coordinator component document")
		if obj.GetKind() != "Deployment" || obj.GetName() != "llm-d-coordinator" {
			out = append(out, doc)
			continue
		}
		containers, found, err := unstructured.NestedSlice(obj.Object, "spec", "template", "spec", "containers")
		gomega.Expect(err).NotTo(gomega.HaveOccurred(), "reading coordinator containers")
		gomega.Expect(found).To(gomega.BeTrue(), "coordinator Deployment has no containers")
		sidecar := map[string]any{
			"name":  "sgl-router",
			"image": sglRouterImage,
			"args": []any{
				"--host=127.0.0.1",
				"--port=30000",
				"--model-id=" + loopbackModelName,
				"--worker-urls=http://127.0.0.1:8081",
				"--policy=round_robin",
				"--disable-circuit-breaker",
				"--strict-openai-lowering",
			},
			"ports": []any{
				map[string]any{"name": "sgl-router", "containerPort": int64(30000)},
			},
		}
		containers = append(containers, sidecar)
		gomega.Expect(unstructured.SetNestedSlice(obj.Object, containers, "spec", "template", "spec", "containers")).To(gomega.Succeed(),
			"appending sgl-router sidecar")
		raw, err := sigsyaml.Marshal(obj.Object)
		gomega.Expect(err).NotTo(gomega.HaveOccurred(), "encoding coordinator Deployment with sidecar")
		out = append(out, string(raw))
	}
	return out
}

// setCoordinatorGracePeriod raises the coordinator Deployment's pod
// termination grace period. createTracked applies the suite's 1s override,
// so this runs after creation and before the readiness wait: the template
// change rolls the pod once, and the new pod carries the longer grace.
func setCoordinatorGracePeriod(nsName string, graceSeconds int64) {
	ctx := testConfig.Context
	deploy := &appsv1.Deployment{}
	gomega.Expect(testConfig.K8sClient.Get(ctx,
		types.NamespacedName{Namespace: nsName, Name: "llm-d-coordinator"}, deploy)).To(gomega.Succeed())
	deploy.Spec.Template.Spec.TerminationGracePeriodSeconds = &graceSeconds
	gomega.Expect(testConfig.K8sClient.Update(ctx, deploy)).To(gomega.Succeed(),
		"raising coordinator termination grace period to %ds", graceSeconds)
}

// waitForLoopbackRoutesReady polls a model server's /health through the
// prefill and decode phase routes until each returns 200. The encode phase
// has no worker in this topology, so unlike waitForPhaseRoutesReady it is
// not waited on.
func waitForLoopbackRoutesReady() {
	ginkgo.By("Waiting for the prefill and decode routes to reach SGLang workers through the EPP")
	for _, phase := range []string{gateway.PhasePrefill, gateway.PhaseDecode} {
		header := http.Header{reqcommon.EPPProfileHeaderKey: []string{phase}}
		gomega.Eventually(func() bool {
			return pollReady(gatewayBaseURL()+"/health", header)
		}, readyTimeout, defaultInterval).Should(gomega.BeTrue(),
			"%s route should reach an SGLang worker through the EPP within the ready timeout", phase)
	}
}

// forwardCallback port-forwards the coordinator pod's callback listener
// (127.0.0.1:8081 in the pod) to a per-process host port and returns the
// session and the local base URL. The caller stops the session when done.
func forwardCallback(nsName string) (*gexec.Session, string) {
	pods := getPodNames(map[string]string{"app": "llm-d-coordinator"})
	gomega.Expect(pods).Should(gomega.HaveLen(1), "expected one coordinator pod")
	localPort := testutils.ProcessPort(18081)
	args := []string{"port-forward", "pod/" + pods[0],
		fmt.Sprintf("%d:8081", localPort), "--namespace=" + nsName}
	if k8sContext != "" {
		args = append(args, "--context="+k8sContext)
	}
	//nolint:gosec // G204: fixed kubectl executable; pod, ports and namespace are separate argv, without a shell
	command := exec.Command("kubectl", args...)
	session, err := gexec.Start(command, ginkgo.GinkgoWriter, ginkgo.GinkgoWriter)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	baseURL := fmt.Sprintf("http://127.0.0.1:%d", localPort)
	gomega.Eventually(func() bool {
		return pollReady(baseURL+"/health", nil)
	}, readyTimeout, defaultInterval).Should(gomega.BeTrue(),
		"callback listener should answer /health through the port-forward within the ready timeout")
	return session, baseURL
}

// waitForCallbackReady polls /server_info through a port-forward until it
// returns 200, proving the whole Loopback chain is up: the callback
// listener answers, and its /model_info call reaches a decode worker
// through the gateway.
func waitForCallbackReady(nsName string) {
	session, callbackURL := forwardCallback(nsName)
	defer func() {
		_ = stopPortForward(session)
	}()
	gomega.Eventually(func() bool {
		status, _, err := doCallback(callbackURL, http.MethodGet, "/server_info", "")
		return err == nil && status == http.StatusOK
	}, readyTimeout, defaultInterval).Should(gomega.BeTrue(),
		"callback listener should answer /server_info within the ready timeout")
}

// deleteCoordinatorPod deletes the coordinator pod, which SIGTERMs the
// coordinator (and the sidecar sharing its pod) and starts the drain.
func deleteCoordinatorPod(nsName string) {
	pods := getPodNames(map[string]string{"app": "llm-d-coordinator"})
	gomega.Expect(pods).Should(gomega.HaveLen(1), "expected one coordinator pod")
	args := []string{"delete", "pod", pods[0], "--namespace=" + nsName}
	if k8sContext != "" {
		args = append(args, "--context="+k8sContext)
	}
	//nolint:gosec // G204: fixed kubectl executable; pod and namespace are separate argv, without a shell
	out, err := exec.Command("kubectl", args...).CombinedOutput()
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred(),
		"failed to delete coordinator pod: %s", string(out))
}

// postGateway posts body to path on the gateway with the given request id
// and returns the response body, asserting HTTP 200.
func postGateway(path string, body []byte, reqID string) []byte {
	req, err := http.NewRequest(http.MethodPost, gatewayBaseURL()+path, bytes.NewReader(body))
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Request-Id", reqID)
	client := &http.Client{Timeout: requestTimeout}
	resp, err := client.Do(req)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	gomega.Expect(resp.StatusCode).To(gomega.Equal(http.StatusOK),
		"gateway returned non-200: body=%s", string(raw))
	gomega.Expect(raw).NotTo(gomega.BeEmpty(), "gateway returned empty body")
	return raw
}

// streamResult carries a finished streaming response back to the It body:
// assertions must not run inside the reader goroutine.
type streamResult struct {
	status int
	body   []byte
	err    error
}

// postStreamChatCompletions starts a streaming chat completion through the
// gateway in a goroutine. firstChunk closes on the first SSE data line;
// done receives the finished response. Both channels are buffered so the
// goroutine never blocks on a test that stopped listening.
func postStreamChatCompletions(body []byte, reqID string) (firstChunk chan struct{}, done chan streamResult) {
	firstChunk = make(chan struct{})
	done = make(chan streamResult, 1)
	go func() {
		result := streamResult{}
		req, err := http.NewRequest(http.MethodPost,
			gatewayBaseURL()+reqcommon.PathChatCompletions, bytes.NewReader(body))
		if err != nil {
			result.err = err
			done <- result
			return
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("X-Request-Id", reqID)
		client := &http.Client{Timeout: 0}
		resp, err := client.Do(req)
		if err != nil {
			result.err = err
			done <- result
			return
		}
		defer resp.Body.Close()
		result.status = resp.StatusCode
		var buf bytes.Buffer
		chunk := make([]byte, 4096)
		announced := false
		for {
			n, err := resp.Body.Read(chunk)
			if n > 0 {
				buf.Write(chunk[:n])
				if !announced && strings.Contains(buf.String(), "data:") {
					announced = true
					close(firstChunk)
				}
			}
			if err != nil {
				if err != io.EOF {
					result.err = err
				}
				break
			}
		}
		result.body = buf.Bytes()
		done <- result
	}()
	return firstChunk, done
}

// postCallback sends one request to the callback listener at baseURL and
// returns its status and body, asserting the round trip itself succeeded.
func postCallback(baseURL, method, path, body string) (int, []byte) {
	status, raw, err := doCallback(baseURL, method, path, body)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred(), "%s %s failed: %v", method, path, err)
	return status, raw
}

// doCallback sends one request to the callback listener at baseURL and
// returns its status and body without asserting, so Eventually polls can
// retry a refused connection instead of failing the spec.
func doCallback(baseURL, method, path, body string) (int, []byte, error) {
	var reader io.Reader
	if body != "" {
		reader = strings.NewReader(body)
	}
	req, err := http.NewRequest(method, baseURL+path, reader)
	if err != nil {
		return 0, nil, err
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	client := &http.Client{Timeout: requestTimeout}
	resp, err := client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return 0, nil, err
	}
	return resp.StatusCode, raw, nil
}
