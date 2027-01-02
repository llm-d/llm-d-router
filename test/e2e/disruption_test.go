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
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/test/e2e/utils/k8s"
	"github.com/llm-d/llm-d-router/test/e2e/utils/metrics"
	"github.com/llm-d/llm-d-router/test/e2e/utils/standalone"
)

const (
	// podRemovalTimeout is how long to wait for a deleted pod to disappear from the API.
	podRemovalTimeout = 60 * time.Second
	// eppRecoveryTimeout is how long to wait for the EPP to restart and pass health checks.
	eppRecoveryTimeout = 60 * time.Second
	// trafficProbeTimeout is how long to wait for traffic to observe a state change.
	trafficProbeTimeout = 30 * time.Second
	// requestInterval is the delay between requests in traffic loops.
	requestInterval = 200 * time.Millisecond
	// unreachablePrefiller is a prefill target no sidecar can use. A request
	// that reaches a decode sidecar with it set fails instead of decoding locally.
	unreachablePrefiller = "127.0.0.1:1"
)

var disruptionClient = &http.Client{Timeout: 10 * time.Second}

// sendRawCompletion sends a completion request and returns the HTTP status code.
func sendRawCompletion() (int, error) {
	return sendRawCompletionWith(context.Background(), disruptionClient)
}

// sendRawCompletionWith sends one completion request with the given client, for a
// caller that needs its own per-request timeout or cancellation.
func sendRawCompletionWith(ctx context.Context, httpClient *http.Client) (int, error) {
	body := fmt.Sprintf(`{"model":"%s","prompt":"%s","max_tokens":%d}`, simModelName, simplePrompt, echoOutputTokens)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://localhost:%d/v1/completions", getPort()), strings.NewReader(body))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := httpClient.Do(req)
	if err != nil {
		return 0, err
	}
	defer func() { _ = resp.Body.Close() }()
	// The status arrives before the body, so a response cut off part way through
	// still carries a 200. The caller needs the read error to see that.
	if _, err := io.Copy(io.Discard, resp.Body); err != nil {
		return resp.StatusCode, fmt.Errorf("reading response body: %w", err)
	}
	return resp.StatusCode, nil
}

// The ext_proc filter runs with response_body_mode FULL_DUPLEX_STREAMED, so the
// response body passes through the EPP. An EPP that stops mid-response leaves
// the client with a 200 and a short body, which must not count as a success.
func TestSendRawCompletionWithTruncatedBody(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		conn, buf, err := w.(http.Hijacker).Hijack()
		if err != nil {
			t.Errorf("hijack: %v", err)
			return
		}
		defer func() { _ = conn.Close() }()
		_, _ = buf.WriteString("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n")
		_, _ = buf.WriteString(`{"choices":[{"text":"cut off here`)
		_ = buf.Flush()
	}))
	defer server.Close()

	restore := basePort
	basePort = server.Listener.Addr().(*net.TCPAddr).Port
	defer func() { basePort = restore }()

	tc := &trafficCounter{}
	status, err := sendRawCompletionWith(context.Background(), &http.Client{Timeout: 5 * time.Second})
	tc.record(status, err, 0)

	if tc.successes() != 0 || tc.failures() != 1 {
		t.Fatalf("truncated response not recorded as a failure: status=%d err=%v report=%s",
			status, err, tc.report())
	}
}

// podGone returns true when the named pod no longer appears in the pod list
// and at least minRemaining pods exist.
func podGone(podName string, nsName string, minRemaining int) func() bool {
	return func() bool {
		_, currentDecode := k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, nsName)
		for _, pod := range currentDecode {
			if pod == podName {
				return false
			}
		}
		return len(currentDecode) >= minRemaining
	}
}

// eppPodReady returns true when a new EPP pod (not oldPodName) is Running and Ready.
func eppPodReady(oldPodName string, nsName string, selector map[string]string) func() bool {
	return func() bool {
		pods := k8s.GetPods(testConfig, selector, nsName)
		for _, p := range pods {
			if p.Name == oldPodName {
				continue
			}
			if standalone.ReadyRouterPod(&p) {
				return true
			}
		}
		return false
	}
}

// completionRoutedToNamespace sends one completion and reports an error on any
// failure or namespace-header mismatch, for use inside Eventually blocks.
func completionRoutedToNamespace(nsName string) error {
	nsHdr, _, err := tryCompletion(simplePrompt, simModelName)
	if err != nil {
		return err
	}
	if nsHdr != nsName {
		return fmt.Errorf("expected namespace %q, got %q", nsName, nsHdr)
	}
	return nil
}

var _ = ginkgo.Describe("Disruption tests", func() {
	ginkgo.When("A decode pod is killed mid-request", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("should recover and route to surviving pods", func() {
			nsName := getNamespace()

			createModelServersDecode(2)
			standalone.Create(standaloneConfig(), simpleConfig, 1, 8000)

			prefillPods, decodePods := k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, nsName)
			gomega.Expect(prefillPods).Should(gomega.BeEmpty())
			gomega.Expect(decodePods).Should(gomega.HaveLen(2))

			ginkgo.By("Verifying requests route successfully before disruption")
			nsHdr, _, _ := runCompletion(simplePrompt, simModelName)
			gomega.Expect(nsHdr).Should(gomega.Equal(nsName))

			targetPod := decodePods[0]

			ginkgo.By("Force-deleting decode pod " + targetPod)
			deletePodByName(targetPod)

			ginkgo.By("Waiting for killed pod to be replaced")
			gomega.Eventually(podGone(targetPod, nsName, 1), podRemovalTimeout, 1*time.Second).Should(gomega.BeTrue())

			ginkgo.By("Verifying new requests eventually route to a pod other than the killed one")
			gomega.Eventually(func() error {
				nsHdr, podHdr, err := tryCompletion(simplePrompt, simModelName)
				if err != nil {
					return err
				}
				if nsHdr != nsName {
					return fmt.Errorf("expected namespace %q, got %q", nsName, nsHdr)
				}
				if podHdr == targetPod {
					return fmt.Errorf("request still routed to killed pod %q", targetPod)
				}
				return nil
			}, eppRecoveryTimeout, 1*time.Second).Should(gomega.Succeed())

			ginkgo.By("Waiting for replacement pod to become ready")
			gomega.Eventually(func() int {
				_, currentDecode := k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, nsName)
				return len(currentDecode)
			}, readyTimeout, 2*time.Second).Should(gomega.Equal(2))

			ginkgo.By("Verifying requests succeed consistently after recovery")
			gomega.Eventually(completionRoutedToNamespace, eppRecoveryTimeout, 1*time.Second).WithArguments(nsName).
				MustPassRepeatedly(3).Should(gomega.Succeed())
		})
	}))

	ginkgo.When("A decode pod is killed while a streaming request is in-flight", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("should not hang and should recover routing", func() {
			nsName := getNamespace()

			createModelServersDecode(2)

			standalone.Create(standaloneConfig(), simpleConfig, 1, 8000)

			prefillPods, decodePods := k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, nsName)
			gomega.Expect(prefillPods).Should(gomega.BeEmpty())
			gomega.Expect(decodePods).Should(gomega.HaveLen(2))

			ginkgo.By("Verifying requests route successfully before disruption")
			nsHdr, _, _ := runCompletion(simplePrompt, simModelName)
			gomega.Expect(nsHdr).Should(gomega.Equal(nsName))

			ginkgo.By("Starting a streaming request")
			connected := make(chan string, 1)
			errCh := make(chan error, 1)
			go func() {
				defer ginkgo.GinkgoRecover()
				errCh <- sendStreamingCompletion(connected)
			}()

			targetPod := <-connected
			gomega.Expect(targetPod).ShouldNot(gomega.BeEmpty(),
				"streaming request failed to connect")

			ginkgo.By(fmt.Sprintf("Force-deleting decode pod %s during the stream", targetPod))
			deletePodByName(targetPod)

			err := <-errCh
			if err != nil {
				ginkgo.By(fmt.Sprintf("Stream terminated with error: %v", err))
				gomega.Expect(err).ShouldNot(gomega.MatchError(context.DeadlineExceeded),
					"stream should fail fast on pod kill, not hang until client timeout")
			} else {
				ginkgo.By("Stream completed before pod was killed")
			}

			ginkgo.By("Waiting for replacement pod")
			gomega.Eventually(func() int {
				_, currentDecode := k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, nsName)
				return len(currentDecode)
			}, readyTimeout, 2*time.Second).Should(gomega.Equal(2))

			ginkgo.By("Verifying requests succeed consistently after recovery")
			gomega.Eventually(completionRoutedToNamespace, eppRecoveryTimeout, 1*time.Second).WithArguments(nsName).
				MustPassRepeatedly(3).Should(gomega.Succeed())
		})
	}))

	ginkgo.When("All pods are gone", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("should return 503 to the client", func() {
			nsName := getNamespace()

			modelServers := createModelServersDecode(1)

			// Flow control holds a request for this long while there is no pod.
			standalone.Create(standaloneConfig(), simpleConfig+"flowControl:\n  noEndpointRequestTTL: 1s\n", 1, 8000)

			_, decodePods := k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, nsName)
			gomega.Expect(decodePods).Should(gomega.HaveLen(1))

			ginkgo.By("Verifying requests succeed before disruption")
			nsHdr, _, _ := runCompletion(simplePrompt, simModelName)
			gomega.Expect(nsHdr).Should(gomega.Equal(nsName))

			ginkgo.By("Scaling deployment to zero")
			k8s.ScaleDeployment(testConfig, nsName, modelServers, -1)

			ginkgo.By("Waiting for all pods to be removed")
			gomega.Eventually(func() int {
				_, currentDecode := k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, nsName)
				return len(currentDecode)
			}, podRemovalTimeout, 1*time.Second).Should(gomega.Equal(0))

			ginkgo.By("Waiting for requests to return 503")
			gomega.Eventually(func() int {
				status, err := sendRawCompletion()
				if err != nil {
					return 0
				}
				return status
			}, trafficProbeTimeout, 500*time.Millisecond).Should(gomega.Equal(http.StatusServiceUnavailable))

			ginkgo.By("Scaling deployment back up")
			k8s.ScaleDeployment(testConfig, nsName, modelServers, 1)

			ginkgo.By("Verifying requests succeed after recovery")
			gomega.Eventually(func() string {
				nsHdr, _, _ := runCompletion(simplePrompt, simModelName)
				return nsHdr
			}, eppRecoveryTimeout, 2*time.Second).Should(gomega.Equal(nsName))
		})
	}))

	ginkgo.When("Decode or required Prefill endpoints disappear while an aggregated worker remains",
		ginkgo.Ordered, ginkgo.Label("decode-fallback"), testWrapper(func() {
			ginkgo.It("should use fallback and return to P/D after recovery", func() {
				nsName := getNamespace()

				createModelServersPDWithFallback()
				standalone.Create(standaloneConfig(), aggregatedFallbackConfig, 1, 8000)

				expectCompletionOn := func(selector map[string]string) {
					gomega.Eventually(func(g gomega.Gomega) {
						ns, pod, err := tryCompletion(simplePrompt, simModelName)
						g.Expect(err).NotTo(gomega.HaveOccurred())
						g.Expect(ns).To(gomega.Equal(nsName))
						g.Expect(pod).To(gomega.BeElementOf(k8s.GetPodNames(testConfig, selector, nsName)))
					}, eppRecoveryTimeout, time.Second).Should(gomega.Succeed())
				}
				expectCompletionOn(decodeSelector)
				for _, stage := range []struct {
					deployment string
					selector   map[string]string
				}{
					{"Deployment/vllm-p", prefillSelector},
					{"Deployment/vllm-d", decodeSelector},
				} {
					deployment := []string{stage.deployment}
					ginkgo.By("Scaling " + stage.deployment + " to zero")
					k8s.ScaleDeployment(testConfig, nsName, deployment, -1)
					gomega.Eventually(func() []string {
						return k8s.GetPodNames(testConfig, stage.selector, nsName)
					}, podRemovalTimeout, time.Second).Should(gomega.BeEmpty())
					expectCompletionOn(prefillDecodeSelector)

					ginkgo.By("Restoring " + stage.deployment)
					k8s.ScaleDeployment(testConfig, nsName, deployment, 1)
					k8s.PodsInDeploymentsReady(testConfig, nsName, deployment)
					prefill := k8s.GetPodNames(testConfig, prefillSelector, nsName)
					gomega.Expect(prefill).To(gomega.HaveLen(1))
					before := metrics.GetPodRequestCount(testConfig, nsName, prefill[0])
					gomega.Expect(before).To(gomega.BeNumerically(">=", 0))
					expectCompletionOn(decodeSelector)
					gomega.Expect(metrics.GetPodRequestCount(testConfig, nsName, prefill[0])).To(gomega.BeNumerically(">", before))
				}
			})
		}))

	ginkgo.When("The EPP is killed while requests are in flight", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("should recover and resume routing after restart", func() {
			nsName := getNamespace()

			createModelServersDecode(1)

			router := standalone.Create(standaloneConfig(), simpleConfig, 1, 8000)

			ginkgo.By("Verifying requests succeed before EPP disruption")
			nsHdr, _, _ := runCompletion(simplePrompt, simModelName)
			gomega.Expect(nsHdr).Should(gomega.Equal(getNamespace()))

			ginkgo.By("Finding EPP pod")
			eppPods := k8s.GetPods(testConfig, router.Selector, nsName)
			gomega.Expect(eppPods).Should(gomega.HaveLen(1))
			eppPodName := eppPods[0].Name

			ginkgo.By("Force-deleting EPP pod " + eppPodName)
			deletePodByName(eppPodName)

			ginkgo.By("Verifying requests fail while EPP is down")
			gomega.Eventually(func() bool {
				status, err := sendRawCompletion()
				if err != nil {
					return true // connection error = EPP is down
				}
				return status >= 500
			}, trafficProbeTimeout, 500*time.Millisecond).Should(gomega.BeTrue(),
				"requests should fail while EPP is down")

			ginkgo.By("Waiting for EPP to recover")
			gomega.Eventually(eppPodReady(eppPodName, nsName, router.Selector), readyTimeout, 2*time.Second).Should(gomega.BeTrue())

			ginkgo.By("Verifying requests succeed after EPP recovery")
			gomega.Eventually(func() error {
				status, err := sendRawCompletion()
				if err != nil {
					return err
				}
				if status != http.StatusOK {
					return fmt.Errorf("expected 200, got %d", status)
				}
				return nil
			}, eppRecoveryTimeout, 2*time.Second).Should(gomega.Succeed())
		})
	}))

	ginkgo.When("Traffic is flowing during scale-to-zero and back", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("should return 503s when empty and recover when scaled back", func() {
			nsName := getNamespace()

			modelServers := createModelServersDecode(1)

			standalone.Create(standaloneConfig(), simpleConfig, 1, 8000)

			ginkgo.By("Verifying requests succeed before disruption")
			nsHdr, _, _ := runCompletion(simplePrompt, simModelName)
			gomega.Expect(nsHdr).Should(gomega.Equal(getNamespace()))

			ginkgo.By("Starting background traffic")
			ctx, cancel := context.WithCancel(context.Background())
			tc := &trafficCounter{}
			done := make(chan struct{})
			go func() {
				defer close(done)
				runTrafficLoop(ctx, tc, disruptionClient)
			}()

			ginkgo.By("Scaling to zero")
			k8s.ScaleDeployment(testConfig, nsName, modelServers, -1)

			ginkgo.By("Waiting for all pods to be removed")
			gomega.Eventually(func() int {
				_, currentDecode := k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, nsName)
				return len(currentDecode)
			}, podRemovalTimeout, 1*time.Second).Should(gomega.Equal(0))

			ginkgo.By("Waiting for traffic to observe failures")
			gomega.Eventually(tc.failures, trafficProbeTimeout, 500*time.Millisecond).Should(gomega.BeNumerically(">", 0))

			ginkgo.By("Scaling back to 1")
			k8s.ScaleDeployment(testConfig, nsName, modelServers, 1)

			ginkgo.By("Waiting for traffic to observe recovery")
			successBaseline := tc.successes()
			gomega.Eventually(func() int {
				return tc.successes() - successBaseline
			}, eppRecoveryTimeout, 500*time.Millisecond).Should(gomega.BeNumerically(">", 0))

			cancel()
			<-done

			ginkgo.By(fmt.Sprintf("Traffic results: %d successes, %d failures", tc.successes(), tc.failures()))
		})
	}))

	ginkgo.When("EPP is unavailable behind a service-mode proxy with fail-open", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("should serve requests through the fallback route and drop client routing headers", func() {
			nsName := getNamespace()

			// The decode Pods run the routing sidecar, which honours a prefiller
			// header that reaches it.
			createModelServersPDNixlV2(0, 1)

			cfg := standaloneConfig()
			cfg.ProxyMode, cfg.FailOpen = standalone.ProxyModeService, ptr.To(true)
			router := standalone.Create(cfg, simpleConfig, 1, 8000)

			ginkgo.By("Verifying requests route through EPP before the outage")
			nsHdr, _, _ := runCompletion(simplePrompt, simModelName)
			gomega.Expect(nsHdr).Should(gomega.Equal(nsName))

			router.ScaleEPP(0)

			// Requests fail open with their body only after Envoy's active health checks mark
			// the EPP host unhealthy (healthCheckInterval x healthCheckUnhealthyThreshold).
			ginkgo.By("Verifying requests reach the model servers through the fallback route")
			gomega.Eventually(func() error {
				return completionRoutedToNamespace(nsName)
			}, eppRecoveryTimeout, requestInterval).Should(gomega.Succeed())

			ginkgo.By("Verifying the fallback route removes a client-supplied prefiller header")
			body := fmt.Sprintf(`{"model":%q,"prompt":%q,"max_tokens":%d}`, simModelName, simplePrompt, echoOutputTokens)
			for range 5 {
				status, respBody := doPostWithError("/v1/completions", body,
					map[string]string{routing.PrefillEndpointHeader: unreachablePrefiller})
				gomega.Expect(status).To(gomega.Equal(http.StatusOK), "response: %s", respBody)
			}
		})
	}))

})

func sendStreamingCompletion(connected chan<- string) error {
	longPrompt := strings.Repeat("This is a longer prompt to keep the stream open. ", 20)
	body := fmt.Sprintf(`{"model":"%s","prompt":"%s","max_tokens":%d,"stream":true}`, simModelName, longPrompt, echoOutputTokens)
	req, err := http.NewRequest(http.MethodPost, fmt.Sprintf("http://localhost:%d/v1/completions", getPort()), strings.NewReader(body))
	if err != nil {
		connected <- ""
		return err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := disruptionClient.Do(req)
	if err != nil {
		connected <- ""
		return err
	}
	defer func() { _ = resp.Body.Close() }()

	connected <- resp.Header.Get("x-inference-pod")
	_, err = io.ReadAll(resp.Body)
	return err
}

type trafficCounter struct {
	mu           sync.Mutex
	successCount int
	failCount    int
	// statuses counts every HTTP status the loop saw and transportErrors every
	// request that failed with an error, body reads included, so a report names
	// what the client got instead of assuming one code.
	statuses        map[int]int
	transportErrors map[string]int
	// slowest is the longest any one request took, so a slow node can be told
	// from a dropped request.
	slowest time.Duration
}

func (tc *trafficCounter) record(status int, err error, took time.Duration) {
	tc.mu.Lock()
	defer tc.mu.Unlock()
	if took > tc.slowest {
		tc.slowest = took
	}
	switch {
	case err != nil:
		tc.failCount++
		if tc.transportErrors == nil {
			tc.transportErrors = map[string]int{}
		}
		tc.transportErrors[transportErrorKey(err)]++
	default:
		if status == http.StatusOK {
			tc.successCount++
		} else {
			tc.failCount++
		}
		if tc.statuses == nil {
			tc.statuses = map[int]int{}
		}
		tc.statuses[status]++
	}
}

// transportErrorKey groups errors by cause, so a report counts kinds of failure
// rather than listing one line per request with its own ephemeral port.
func transportErrorKey(err error) string {
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return "timeout"
	case errors.Is(err, context.Canceled):
		return "canceled"
	case errors.Is(err, syscall.ECONNREFUSED):
		return "connection refused"
	case errors.Is(err, syscall.ECONNRESET):
		return "connection reset"
	case errors.Is(err, io.EOF), errors.Is(err, io.ErrUnexpectedEOF):
		return "eof"
	default:
		return "other: " + err.Error()
	}
}

// report renders the counts for a spec's log.
func (tc *trafficCounter) report() string {
	tc.mu.Lock()
	defer tc.mu.Unlock()
	parts := make([]string, 0, len(tc.statuses)+len(tc.transportErrors))
	for _, status := range slices.Sorted(maps.Keys(tc.statuses)) {
		parts = append(parts, fmt.Sprintf("%d=%d", status, tc.statuses[status]))
	}
	for _, key := range slices.Sorted(maps.Keys(tc.transportErrors)) {
		parts = append(parts, fmt.Sprintf("%s=%d", key, tc.transportErrors[key]))
	}
	return fmt.Sprintf("%d ok, %d failed, slowest %s [%s]", tc.successCount, tc.failCount,
		tc.slowest.Round(time.Millisecond), strings.Join(parts, " "))
}

func (tc *trafficCounter) failures() int {
	tc.mu.Lock()
	defer tc.mu.Unlock()
	return tc.failCount
}

func (tc *trafficCounter) successes() int {
	tc.mu.Lock()
	defer tc.mu.Unlock()
	return tc.successCount
}

// runTrafficLoop sends one request per requestInterval with httpClient until ctx
// ends, recording every status and transport error. Each request carries the
// client's timeout as its own deadline, so a stall delays the next request
// rather than outliving the loop.
func runTrafficLoop(ctx context.Context, tc *trafficCounter, httpClient *http.Client) {
	defer ginkgo.GinkgoRecover()
	gomega.Expect(httpClient.Timeout).Should(gomega.BeNumerically(">", 0),
		"the traffic client needs a timeout to bound each request")
	ticker := time.NewTicker(requestInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			start := time.Now()
			status, err := sendRawCompletionWith(ctx, httpClient)
			// Cancelling the loop ends it without recording that request.
			if err != nil && ctx.Err() != nil {
				return
			}
			tc.record(status, err, time.Since(start))
		}
	}
}

// deletePodByName force-deletes a pod by name, so the pod gets no graceful shutdown.
func deletePodByName(podName string) {
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      podName,
			Namespace: getNamespace(),
		},
	}
	gracePeriodSeconds := int64(0)
	opts := &client.DeleteOptions{
		GracePeriodSeconds: &gracePeriodSeconds,
	}
	err := testConfig.K8sClient.Delete(testConfig.Context, pod, opts)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
}
