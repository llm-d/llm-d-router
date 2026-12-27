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
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"

	"github.com/llm-d/llm-d-router/test/e2e/utils/standalone"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	stallBurstReplicas = 4
	stallBurstSize     = 80
	// engineQueueFull is the simulator's 429 body when its waiting queue is full.
	engineQueueFull = "waiting requests queue is full"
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
// Any other non-200 response fails the spec.
func stallBurstSend(n, maxTokens int, prompt func(i int) string) func() int {
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		rejected int
	)
	for i := range n {
		body := fmt.Sprintf(`{"model":%q,"prompt":%q,"max_tokens":%d,"stream":true}`, simModelName, prompt(i), maxTokens)
		wg.Add(1)
		go func() {
			defer ginkgo.GinkgoRecover()
			defer wg.Done()
			status, respBody := doPostWithError("/v1/completions", body, nil)
			if status == http.StatusOK {
				return
			}
			gomega.Expect(status).To(gomega.Equal(http.StatusTooManyRequests), string(respBody))
			gomega.Expect(string(respBody)).To(gomega.ContainSubstring(engineQueueFull))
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
		standalone.Create(standaloneConfig(), stallBurstConfig, 1, 8000)
		// Check that the router serves requests. Random mode does not echo the
		// prompt, so runCompletion does not fit here.
		gomega.Expect(stallBurstSend(1, 1, func(int) string { return simplePrompt })()).To(gomega.BeZero())
	})

	ginkgo.It("should have no engine rejections when the burst follows a busy period", func() {
		// 32 long requests take every running seat of the four engines.
		fill := stallBurstSend(stallBurstReplicas*8, 60, func(i int) string { return stallBurstWords(fmt.Sprintf("f%d-", i), 50) })
		time.Sleep(2 * time.Second)
		burst := stallBurstSend(stallBurstSize, 10, func(i int) string { return stallBurstWords(fmt.Sprintf("b%d-", i), 50) })

		gomega.Expect(fill()).To(gomega.BeZero())
		gomega.Expect(burst()).To(gomega.BeZero())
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
