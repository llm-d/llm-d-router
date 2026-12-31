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
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"

	"github.com/llm-d/llm-d-router/test/e2e/utils/metrics"
	"github.com/llm-d/llm-d-router/test/e2e/utils/standalone"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	stallBurstReplicas = 4
	stallBurstSize     = 80
	// engineQueueFull is the simulator's 429 body when its waiting queue is full.
	engineQueueFull = "waiting requests queue is full"
	// engineChannelFull is its 429 body when requests arrive faster than it
	// moves them into that queue.
	engineChannelFull = "newRequests: channel is full"
)

// stallBurstWords returns n words that start with seed, so two calls share a
// prefix only when they share a seed.
func stallBurstWords(seed string, n int) string {
	var b strings.Builder
	for i := range n {
		fmt.Fprintf(&b, "%s%d ", seed, i)
	}
	return b.String()
}

// stallBurstSend sends n completions at once. It returns a function that waits
// for them and returns how many the engine rejected with a full waiting queue.
// A 200 must carry a complete stream. Any other response fails the spec.
func stallBurstSend(n, maxTokens int, prompt func(i int) string) func() int {
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		rejected int
	)
	// The timeout is above flow control's default 60s TTL, so a stuck stream
	// fails the spec without holding the suite.
	client := &http.Client{Timeout: readyTimeout}
	url := fmt.Sprintf("http://localhost:%d/v1/completions", getPort())
	for i := range n {
		body := fmt.Sprintf(`{"model":%q,"prompt":%q,"max_tokens":%d,"stream":true}`, simModelName, prompt(i), maxTokens)
		wg.Add(1)
		go func() {
			defer ginkgo.GinkgoRecover()
			defer wg.Done()
			req, err := http.NewRequestWithContext(testConfig.Context, http.MethodPost, url, strings.NewReader(body))
			gomega.Expect(err).NotTo(gomega.HaveOccurred())
			req.Header.Set("Content-Type", "application/json")
			resp, err := client.Do(req)
			gomega.Expect(err).NotTo(gomega.HaveOccurred())
			respBody, err := io.ReadAll(resp.Body)
			gomega.Expect(resp.Body.Close()).To(gomega.Succeed())
			gomega.Expect(err).NotTo(gomega.HaveOccurred())
			if resp.StatusCode == http.StatusOK {
				gomega.Expect(string(respBody)).To(gomega.ContainSubstring("data: [DONE]"))
				return
			}
			gomega.Expect(resp.StatusCode).To(gomega.Equal(http.StatusTooManyRequests), string(respBody))
			gomega.Expect(string(respBody)).To(gomega.Or(
				gomega.ContainSubstring(engineQueueFull), gomega.ContainSubstring(engineChannelFull)))
			mu.Lock()
			rejected++
			mu.Unlock()
		}()
	}
	return func() int {
		wg.Wait()
		return rejected
	}
}

// The stall-and-burst test of #5603: the engines have a small waiting queue,
// flow control is on and queueDepthThreshold is half of that queue.
var _ = ginkgo.Describe("Stall and burst with a small engine queue", ginkgo.Ordered, testWrapper(func() {
	ginkgo.BeforeEach(func() {
		createModelServersFromKustomize(epdDeploymentDir, map[string]string{
			"${VLLM_REPLICA_COUNT_D}": strconv.Itoa(stallBurstReplicas),
			"${VLLM_SIM_MODE}":        "random",
			"${VLLM_EXTRA_ARGS_D}": testutils.VLLMExtraArgs(testutils.VLLMStrictArg,
				"--max-num-seqs=8", "--max-waiting-queue-length=10", "--max-model-len=131072",
				"--time-to-first-token=500ms", "--inter-token-latency=60ms"),
		})
		router := standalone.Create(standaloneConfig(), stallBurstConfig, 1, 8000)
		// Both specs size their traffic for all four engines.
		metricsURL := fmt.Sprintf("http://localhost:%d/metrics", getMetricsPort())
		gomega.Eventually(func() int {
			return metrics.GetCounterMetric(metricsURL, "llm_d_epp_ready_endpoints", fmt.Sprintf("name=%q", router.PoolName))
		}, testConfig.ReadyTimeout, time.Second).Should(gomega.Equal(stallBurstReplicas))
		// Check that the router serves requests. Random mode does not echo the
		// prompt, so runCompletion does not fit here.
		gomega.Expect(stallBurstSend(1, 1, func(int) string { return simplePrompt })()).To(gomega.BeZero())
	})

	ginkgo.It("should have no engine rejections when the burst follows a busy period", func() {
		// 32 long requests take every running seat of the four engines.
		fill := stallBurstSend(stallBurstReplicas*8, 60, func(i int) string { return stallBurstWords(fmt.Sprintf("f%d-", i), 50) })
		time.Sleep(2 * time.Second)
		burst := stallBurstSend(stallBurstSize, 10, func(i int) string { return stallBurstWords(fmt.Sprintf("b%d-", i), 50) })

		// Wait for both before asserting so no request outlives the spec.
		fillRejected, burstRejected := fill(), burst()
		gomega.Expect(fillRejected).To(gomega.BeZero())
		gomega.Expect(burstRejected).To(gomega.BeZero())
	})

	ginkgo.It("should report engine rejections when the burst shares one cached prefix", func() {
		prefix := stallBurstWords("p", 3000)
		gomega.Expect(stallBurstSend(1, 10, func(int) string { return prefix })()).To(gomega.BeZero())
		time.Sleep(time.Second)

		// Four of five requests extend the cached prefix, the rest are new prompts.
		rejected := stallBurstSend(stallBurstSize, 10, func(i int) string {
			if i%5 == 4 {
				return stallBurstWords(fmt.Sprintf("c%d-", i), 3000)
			}
			return prefix + stallBurstWords(fmt.Sprintf("s%d-", i), 20)
		})()

		// Affinity keeps the burst on the warm endpoint and overflows its queue, so
		// this spec only reports the count. It becomes an assertion of zero once
		// #5603 settles the filter order.
		ginkgo.AddReportEntry("engine rejections", fmt.Sprintf("%d of %d", rejected, stallBurstSize))
	})
}))
