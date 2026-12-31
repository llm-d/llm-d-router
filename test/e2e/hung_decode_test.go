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

package e2e

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"

	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
	"github.com/llm-d/llm-d-router/test/e2e/utils/metrics"
	"github.com/llm-d/llm-d-router/test/e2e/utils/standalone"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	// hungDecodeName is the Deployment of the decode pod whose engine hangs.
	hungDecodeName = "vllm-d-hung"
	// hungEjectionTimeout covers the requests that it takes to hit the hung pod
	// often enough, when the picker chooses between two pods at random.
	hungEjectionTimeout = 2 * time.Minute
)

// hungDecodeClient waits longer than the sidecars' decode header timeout and
// the filter's stallDuration.
var hungDecodeClient = &http.Client{Timeout: 5 * time.Second}

// addSidecarArgs returns an edit that appends args to a decode pod's sidecar.
func addSidecarArgs(args ...string) func(*unstructured.Unstructured) {
	return func(obj *unstructured.Unstructured) {
		path := []string{"spec", "template", "spec", "initContainers"}
		containers, _, err := unstructured.NestedSlice(obj.Object, path...)
		gomega.Expect(err).NotTo(gomega.HaveOccurred())
		if len(containers) == 0 { // the prefill Deployment
			return
		}
		sidecar := containers[0].(map[string]any)
		for _, arg := range args {
			sidecar["args"] = append(sidecar["args"].([]any), arg)
		}
		gomega.Expect(unstructured.SetNestedSlice(obj.Object, containers, path...)).To(gomega.Succeed())
	}
}

// createModelServersPDHungDecode creates a prefill pod, a healthy decode pod and
// a decode pod whose simulator gets hungArgs. The hung pod passes its probes.
func createModelServersPDHungDecode(hungArgs ...string) {
	headerTimeout := "--decode-header-timeout=2s"
	createModelServersFromKustomize(pdDisaggDir, map[string]string{
		"${CONNECTOR_TYPE}":       constants.KVConnectorNIXLV2,
		"${VLLM_REPLICA_COUNT_P}": "1",
		"${VLLM_REPLICA_COUNT_D}": "1",
	}, addSidecarArgs(headerTimeout))
	createModelServersFromKustomize("artifacts/components/vllm-decode", map[string]string{
		"${VLLM_REPLICA_COUNT_D}": "1",
		"${DECODE_ROLE}":          "decode",
		"${VLLM_EXTRA_ARGS_D}":    testutils.VLLMExtraArgs(append([]string{"--mode=echo", testutils.VLLMStrictArg}, hungArgs...)...),
	}, addSidecarArgs("--kv-connector="+constants.KVConnectorNIXLV2, headerTimeout), func(obj *unstructured.Unstructured) {
		if obj.GetKind() != "Deployment" {
			return
		}
		obj.SetName(hungDecodeName)
		for _, labels := range [][]string{{"spec", "selector", "matchLabels"}, {"spec", "template", "metadata", "labels"}} {
			gomega.Expect(unstructured.SetNestedField(obj.Object, hungDecodeName, append(labels, "llm-d.ai/component")...)).To(gomega.Succeed())
		}
	})
}

// streamCompletion sends a streaming completion and returns an error when the
// client does not get the whole stream.
func streamCompletion() error {
	body := fmt.Sprintf(`{"model":%q,"prompt":%q,"max_tokens":%d,"stream":true}`, simModelName, simplePrompt, echoOutputTokens)
	resp, err := hungDecodeClient.Post(fmt.Sprintf("http://localhost:%d/v1/completions", getPort()), "application/json", strings.NewReader(body))
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()
	stream, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK || !bytes.Contains(stream, []byte("data: [DONE]")) {
		return fmt.Errorf("status %d: %s", resp.StatusCode, stream)
	}
	return nil
}

// expectHungDecodeEjected runs a decode pod with hungArgs next to a healthy one
// and expects endpoint-health-filter to eject it for reason.
func expectHungDecodeEjected(reason string, hungArgs ...string) {
	createModelServersPDHungDecode(hungArgs...)
	router := standalone.Create(standaloneConfig(), pdEndpointHealthConfig, 1, 8000)
	metricsURL := fmt.Sprintf("http://localhost:%d/metrics", getMetricsPort())
	gomega.Eventually(func() int {
		return metrics.GetCounterMetric(metricsURL, "llm_d_epp_ready_endpoints", fmt.Sprintf("name=%q", router.PoolName))
	}, testConfig.ReadyTimeout, time.Second).Should(gomega.Equal(3))

	ginkgo.By("Sending requests until the hung pod is ejected")
	failed := 0
	gomega.Eventually(func() int {
		if streamCompletion() != nil {
			failed++
		}
		return metrics.GetCounterMetric(metricsURL, "llm_d_epp_endpoint_health_ejections_total", fmt.Sprintf("reason=%q", reason))
	}, hungEjectionTimeout, requestInterval).Should(gomega.Equal(1))
	gomega.Expect(failed).To(gomega.BeNumerically(">", 0))

	ginkgo.By("Checking that the healthy pod serves every request after that")
	for range 10 {
		gomega.Expect(streamCompletion()).To(gomega.Succeed())
	}
}

// Each spec hangs the engine of one decode pod. The pod still passes its probes
// and answers metric polls, so only the filter can take it out of the pool.
var _ = ginkgo.Describe("P/D with a hung decode engine", func() {
	ginkgo.When("It sends no response headers", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("should be ejected for the 504s of its sidecar", func() {
			// The simulator sends the headers with the first token, which waits
			// for the KV transfer.
			expectHungDecodeEjected("response", "--kv-cache-transfer-latency=1h")
		})
	}))

	ginkgo.When("Its streams stop after the first token", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("should be ejected as stalled", func() {
			expectHungDecodeEjected("stall", "--stream-failure-injection-rate=100", "--stream-failure-types=stall")
		})
	}))
})
