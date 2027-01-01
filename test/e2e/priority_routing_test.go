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
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/yaml"

	"github.com/llm-d/llm-d-router/test/e2e/utils/metrics"
	"github.com/llm-d/llm-d-router/test/e2e/utils/standalone"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	// eppRequestCounter counts the requests one EPP processed. It carries one
	// series per API surface, so a reader sums them.
	eppRequestCounter = "llm_d_epp_request_total"

	// eppContainerName is the chart's EPP container. The proxy container comes
	// first in sidecar mode, so the container is looked up by name.
	eppContainerName = "epp"

	// The ext_proc health check the switchover deadline follows from, asserted
	// against the rendered Envoy config by expectEPPHealthCheck. DNS removal and
	// outlier detection can both beat active checking, so these bound the
	// switchover rather than describe it.
	eppHealthCheckInterval = 5 * time.Second
	eppHealthCheckTimeout  = 2 * time.Second
	eppUnhealthyThreshold  = 2
	// eppUnhealthyAfter is how long active checking alone takes to mark the
	// primary down, once a probe has failed. A Pod that dies just after a
	// successful probe adds up to one interval before that.
	eppUnhealthyAfter = eppUnhealthyThreshold*eppHealthCheckInterval + eppHealthCheckTimeout
	// switchoverDeadline allows half as long again. A force-deleted Pod refuses
	// connections, so outlier detection ejects it on the first failure, well
	// inside this.
	switchoverDeadline = eppUnhealthyAfter + eppUnhealthyAfter/2
	// failbackDeadline bounds the gap until the replaced primary serves again.
	// The Pod is recreated under the same ordinal but at a new address, so Envoy
	// drops the old host and adds the replacement, which serves once it has been
	// resolved and has passed its first health check. Outlier ejection does not
	// gate this: the ejected host is the address that went away. It bounds the
	// counter poll alone, which starts once the replacement is Ready.
	failbackDeadline = 30*time.Second + 2*time.Minute

	// settleTimeout bounds how long traffic may take to settle on the primary
	// EPP after the release is created. Each proxy replica starts with the
	// primary's first gRPC health check outstanding, and serves from the standby
	// until it passes.
	settleTimeout = 90 * time.Second
	// settleBurst is how many requests one settle attempt sends. Each opens its
	// own connection, which spreads a burst over the proxy replicas.
	settleBurst        = 10
	settlePollInterval = 2 * time.Second

	// trafficRequestTimeout bounds one request of the steady-traffic loop. It is
	// short so a request that outlives a switchover is recorded as a timeout
	// instead of holding the loop open across the event under test.
	trafficRequestTimeout = 3 * time.Second
	// rolloutRequestTimeout is longer, because the rolling update asserts that
	// no request is lost: a slow node must not read as a dropped request.
	rolloutRequestTimeout = 10 * time.Second
	// trafficResumeDeadline bounds the wait for the next request the loop serves.
	// A request already in flight can consume its whole timeout and fail before
	// the next tick sends the one that succeeds.
	trafficResumeDeadline = 2*trafficRequestTimeout + requestInterval
	// switchoverFailureBudget bounds the requests lost while Envoy ejects the dead
	// primary. The two proxy replicas track failures separately. The worst
	// observed run lost 6; this allows one more per replica.
	switchoverFailureBudget = 8
	metricsPollInterval     = 500 * time.Millisecond

	// proxyConfigKey holds the rendered Envoy config in the proxy ConfigMap, and
	// extProcClusterName is the cluster in it that carries the EPP endpoints.
	proxyConfigKey     = "envoy.yaml"
	extProcClusterName = "ext_proc"
	// fallbackClusterName is rendered only with fail-open on.
	fallbackClusterName = "inference_pool_fallback"

	// rolloutAnnotation is the pod-template annotation the rolling-update spec
	// sets to make the StatefulSet replace its Pods without changing what they
	// run.
	rolloutAnnotation = "llm-d.ai/e2e-rollout"
	// rolloutPollInterval times the steps for the spec's log. The ordering proof
	// is rolloutOrder, not this poll.
	rolloutPollInterval = 250 * time.Millisecond
	// rolloutDeadline bounds the whole update: maxUnavailable 1 serialises the
	// two ordinals, and each Pod drains, stops and then passes its probes.
	rolloutDeadline = 4 * time.Minute
)

// eppOrdinalPod names the EPP StatefulSet Pod at an ordinal. Priority routing
// sizes the StatefulSet as primaries then standbys, so ordinal 0 is the primary
// and the ordinals from primaryReplicas up are the standbys.
func eppOrdinalPod(ordinal int) string {
	return fmt.Sprintf("%s-%d", eppName, ordinal)
}

// eppPod reads one EPP Pod. Its UID is how a test tells a replacement from the
// Pod it replaced, which a StatefulSet gives the same name.
func eppPod(nsName, podName string) (*corev1.Pod, error) {
	ginkgo.GinkgoHelper()
	pod := &corev1.Pod{}
	key := types.NamespacedName{Namespace: nsName, Name: podName}
	if err := testConfig.K8sClient.Get(testConfig.Context, key, pod); err != nil {
		return nil, err
	}
	return pod, nil
}

// eppRequestsServed reads how many requests one EPP Pod processed. A Pod that
// cannot be scraped returns an error rather than 0, so a caller polling for a
// rise cannot read a failed scrape as "served nothing". An EPP that has served
// nothing carries no series yet and reads as 0.
func eppRequestsServed(nsName, podName string) (int, error) {
	return metrics.SumPodCounterMetric(testConfig, nsName, podName, standalone.EPPMetricsPort, eppRequestCounter)
}

// freshConnectionClient dials a new connection per request. The router-access
// Service balances per connection, so this spreads requests over every proxy
// replica instead of pinning them to the one that answered first.
func freshConnectionClient(timeout time.Duration) *http.Client {
	return &http.Client{Timeout: timeout, Transport: &http.Transport{DisableKeepAlives: true}}
}

// expectEPPHealthCheck fails unless the rendered ext_proc health check still
// carries the values switchoverDeadline is derived from.
func expectEPPHealthCheck(nsName string) {
	ginkgo.GinkgoHelper()
	configMap := &corev1.ConfigMap{}
	key := types.NamespacedName{Namespace: nsName, Name: poolName + "-envoy"}
	gomega.Expect(testConfig.K8sClient.Get(testConfig.Context, key, configMap)).Should(gomega.Succeed())

	var config struct {
		StaticResources struct {
			Clusters []struct {
				Name         string `json:"name"`
				HealthChecks []struct {
					Timeout            string `json:"timeout"`
					Interval           string `json:"interval"`
					UnhealthyThreshold int    `json:"unhealthy_threshold"`
				} `json:"health_checks"`
			} `json:"clusters"`
		} `json:"static_resources"`
	}
	gomega.Expect(yaml.Unmarshal([]byte(configMap.Data[proxyConfigKey]), &config)).Should(gomega.Succeed())

	var checked bool
	for _, cluster := range config.StaticResources.Clusters {
		// With fail-open on, a request that reaches no EPP is still answered by a
		// model server, so the traffic loop cannot tell failover from fail-open.
		gomega.Expect(cluster.Name).ShouldNot(gomega.Equal(fallbackClusterName),
			"priority routing has to run with fail-open off")
		if cluster.Name != extProcClusterName {
			continue
		}
		gomega.Expect(cluster.HealthChecks).Should(gomega.HaveLen(1))
		check := cluster.HealthChecks[0]
		gomega.Expect(time.ParseDuration(check.Interval)).Should(gomega.Equal(eppHealthCheckInterval),
			"switchoverDeadline follows from the health check interval")
		gomega.Expect(time.ParseDuration(check.Timeout)).Should(gomega.Equal(eppHealthCheckTimeout),
			"switchoverDeadline follows from the health check timeout")
		gomega.Expect(check.UnhealthyThreshold).Should(gomega.Equal(eppUnhealthyThreshold),
			"switchoverDeadline follows from the unhealthy threshold")
		checked = true
	}
	gomega.Expect(checked).Should(gomega.BeTrue(), "the proxy should carry an %s cluster", extProcClusterName)
}

// expectEPPDrains fails unless the EPP stops gracefully: it has to keep serving
// for long enough that Envoy marks it down before it stops, or a replacement
// drops the requests in flight whatever the chart does.
func expectEPPDrains(statefulSet *appsv1.StatefulSet) {
	ginkgo.GinkgoHelper()
	var epp corev1.Container
	for _, container := range statefulSet.Spec.Template.Spec.Containers {
		if container.Name == eppContainerName {
			epp = container
		}
	}
	gomega.Expect(epp.Name).Should(gomega.Equal(eppContainerName), "the StatefulSet should run an EPP container")
	var timeout string
	for _, arg := range epp.Args {
		if value, found := strings.CutPrefix(arg, "--drain-timeout="); found {
			timeout = value
		}
	}
	gomega.Expect(timeout).ShouldNot(gomega.BeEmpty(), "the EPP should carry --drain-timeout")
	drain, err := time.ParseDuration(timeout)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	gomega.Expect(drain).Should(gomega.BeNumerically(">", eppUnhealthyAfter),
		"the EPP should drain for longer than Envoy takes to mark it down")
	gomega.Expect(epp.Lifecycle).ShouldNot(gomega.BeNil(), "the EPP should keep its preStop hook")
	gomega.Expect(epp.Lifecycle.PreStop).ShouldNot(gomega.BeNil(), "the EPP should keep its preStop hook")
}

// priorityRoutingConfig renders the hot-standby topology: one primary and one
// standby EPP behind the proxy Deployment, with fail-open off so every request
// has to reach an EPP.
func priorityRoutingConfig() standalone.Config {
	cfg := standaloneConfig()
	cfg.ProxyMode = standalone.ProxyModeService
	cfg.FailOpen = ptr.To(false)
	cfg.PriorityRouting = &standalone.PriorityRouting{PrimaryReplicas: 1, StandbyReplicas: 1}
	// Only the probe period is shortened. The suite's 1s grace period would stop
	// an EPP before Envoy observed it, so the chart's own grace periods stand:
	// 130s on the EPP StatefulSet and 70s on the proxy Deployment.
	cfg.DeploymentOverrides = testutils.DeploymentOverrides{ProbePeriodSeconds: 1}
	return cfg
}

// waitForPrimaryToServe blocks until a whole burst of requests is served by the
// primary EPP and none by the standby.
func waitForPrimaryToServe(nsName, primaryName, standbyName string, httpClient *http.Client) {
	ginkgo.GinkgoHelper()
	gomega.Eventually(func() error {
		primaryBefore, err := eppRequestsServed(nsName, primaryName)
		if err != nil {
			return err
		}
		standbyBefore, err := eppRequestsServed(nsName, standbyName)
		if err != nil {
			return err
		}
		for range settleBurst {
			status, err := sendRawCompletionWith(testConfig.Context, httpClient)
			if err != nil {
				return err
			}
			if status != http.StatusOK {
				return fmt.Errorf("status %d while the primary is up", status)
			}
		}
		standbyAfter, err := eppRequestsServed(nsName, standbyName)
		if err != nil {
			return err
		}
		if standbyAfter != standbyBefore {
			return fmt.Errorf("standby %s served %d of %d requests while the primary is up",
				standbyName, standbyAfter-standbyBefore, settleBurst)
		}
		primaryAfter, err := eppRequestsServed(nsName, primaryName)
		if err != nil {
			return err
		}
		if primaryAfter-primaryBefore != settleBurst {
			return fmt.Errorf("primary %s served %d of %d requests",
				primaryName, primaryAfter-primaryBefore, settleBurst)
		}
		return nil
	}, settleTimeout, settlePollInterval).Should(gomega.Succeed(),
		"traffic should settle on the primary EPP with the standby idle")
}

// waitForHealthyEPPs checks each proxy because the primary can serve the
// entire warmup burst before a proxy has a healthy standby.
func waitForHealthyEPPs(nsName string, selector map[string]string, wantEPPs int) {
	ginkgo.GinkgoHelper()
	pods := testConfig.KubeCli.CoreV1().Pods(nsName)
	opts := metav1.ListOptions{LabelSelector: labels.SelectorFromSet(selector).String()}
	gomega.Eventually(func() error {
		ctx, cancel := context.WithTimeout(testConfig.Context, 10*time.Second)
		defer cancel()
		proxies, err := pods.List(ctx, opts)
		if err != nil {
			return err
		}
		// The switchover failure budget assumes two independent proxies.
		const wantProxies = 2
		if len(proxies.Items) != wantProxies {
			return fmt.Errorf("found %d proxy pods, want %d", len(proxies.Items), wantProxies)
		}
		var failures []error
		for i := range proxies.Items {
			pod := &proxies.Items[i]
			if !standalone.ReadyRouterPod(pod) {
				failures = append(failures, fmt.Errorf("proxy %s is not Ready", pod.Name))
				continue
			}
			stats, err := pods.ProxyGet("http", pod.Name, "19001", "/stats/prometheus",
				map[string]string{"filter": "membership_"}).DoRaw(ctx)
			if err != nil {
				failures = append(failures, fmt.Errorf("scrape proxy %s: %w", pod.Name, err))
				continue
			}
			if err := checkEPPMembership(stats, wantEPPs); err != nil {
				failures = append(failures, fmt.Errorf("proxy %s: %w", pod.Name, err))
			}
		}
		return errors.Join(failures...)
	}, settleTimeout, metricsPollInterval).Should(gomega.Succeed())
}

func checkEPPMembership(stats []byte, want int) error {
	parser := expfmt.NewTextParser(model.LegacyValidation)
	families, err := parser.TextToMetricFamilies(bytes.NewReader(stats))
	if err != nil {
		return err
	}
	gauge := func(name string) float64 {
		for _, metric := range families[name].GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "envoy_cluster_name" && label.GetValue() == extProcClusterName {
					return metric.GetGauge().GetValue()
				}
			}
		}
		return 0
	}
	healthy := gauge("envoy_cluster_membership_healthy")
	total := gauge("envoy_cluster_membership_total")
	if healthy != float64(want) || total != float64(want) {
		return fmt.Errorf("%s has %g/%g healthy hosts, want all %d", extProcClusterName, healthy, total, want)
	}
	return nil
}

func TestCheckEPPMembership(t *testing.T) {
	const (
		header  = "# TYPE envoy_cluster_membership_healthy gauge\n# TYPE envoy_cluster_membership_total gauge\n"
		healthy = "envoy_cluster_membership_healthy{envoy_cluster_name=\"ext_proc\"} "
		total   = "envoy_cluster_membership_total{envoy_cluster_name=\"ext_proc\"} "
		other   = "envoy_cluster_membership_healthy{envoy_cluster_name=\"prometheus_stats\"} 2\n" +
			"envoy_cluster_membership_total{envoy_cluster_name=\"prometheus_stats\"} 2\n"
	)
	for _, tc := range []struct {
		name  string
		stats string
		ready bool
	}{
		{"both_healthy", other + total + "2\n" + healthy + "2\n", true},
		{"standby_unhealthy", other + total + "2\n" + healthy + "1\n", false},
		{"standby_undiscovered", other + total + "1\n" + healthy + "1\n", false},
		{"extra_host", other + total + "3\n" + healthy + "2\n", false},
		{"missing_total", healthy + "2\n", false},
		{"missing_healthy", total + "2\n", false},
		{"other_cluster_only", other, false},
		{"malformed", total + "2\n" + healthy + "invalid\n", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := checkEPPMembership([]byte(header+tc.stats), 2)
			if (err == nil) != tc.ready {
				t.Fatalf("checkEPPMembership() = %v, want ready %t", err, tc.ready)
			}
		})
	}
}

// startPriorityRoutingTraffic sends requests at a fixed rate until the returned
// stop function is called, which waits for the loop to return.
func startPriorityRoutingTraffic(tc *trafficCounter, httpClient *http.Client) func() {
	ctx, cancel := context.WithCancel(testConfig.Context)
	done := make(chan struct{})
	go func() {
		defer close(done)
		runTrafficLoop(ctx, tc, httpClient)
	}()
	return func() {
		cancel()
		<-done
	}
}

// rolloutOrder records whether the replaced standby EPP reported Ready before
// the StatefulSet took the primary down. The two happen within one reconcile of
// each other, so the order comes from a watch, which the API server delivers in
// order, rather than from polling.
type rolloutOrder struct {
	mu                sync.Mutex
	standbyReady      bool
	primaryDown       bool
	standbyReadyFirst bool
	streamEnded       bool
}

// endStream records that the watch stopped delivering, which a spec that never
// saw the primary go down reports instead of blaming the StatefulSet.
func (o *rolloutOrder) endStream() {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.streamEnded = true
}

// observe folds one Pod update into the order. primary and standby are the UIDs
// the Pods carried before the update.
func (o *rolloutOrder) observe(pod *corev1.Pod, primaryName, standbyName string, primary, standby types.UID) {
	o.mu.Lock()
	defer o.mu.Unlock()
	switch pod.Name {
	case standbyName:
		if pod.UID != standby && standalone.ReadyRouterPod(pod) {
			o.standbyReady = true
		}
	case primaryName:
		if pod.UID == primary && pod.DeletionTimestamp == nil {
			return
		}
		if !o.primaryDown {
			o.primaryDown, o.standbyReadyFirst = true, o.standbyReady
		}
	}
}

func (o *rolloutOrder) result() (primaryDown, standbyReadyFirst, streamEnded bool) {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.primaryDown, o.standbyReadyFirst, o.streamEnded
}

// startEPPPodWatch streams EPP Pod updates to observe until the returned stop
// function is called, which waits for the stream to drain.
func startEPPPodWatch(nsName string, selector map[string]string, observe func(*corev1.Pod), onEnd func()) func() {
	ginkgo.GinkgoHelper()
	watcher, err := testConfig.KubeCli.CoreV1().Pods(nsName).Watch(testConfig.Context,
		metav1.ListOptions{LabelSelector: labels.SelectorFromSet(selector).String()})
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	done := make(chan struct{})
	go func() {
		defer ginkgo.GinkgoRecover()
		defer close(done)
		defer onEnd()
		for event := range watcher.ResultChan() {
			if pod, ok := event.Object.(*corev1.Pod); ok {
				observe(pod)
			}
		}
	}()
	return func() {
		watcher.Stop()
		<-done
	}
}

var _ = ginkgo.Describe("Priority-routing EPP", func() {
	ginkgo.When("The primary EPP pod is killed under steady traffic", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("should serve from the standby and take traffic back on the replacement", func() {
			nsName := getNamespace()

			createModelServersDecode(1)
			cfg := priorityRoutingConfig()
			router := standalone.Create(cfg, simpleConfig, 1, 8000)

			primaryName, standbyName := eppOrdinalPod(0), eppOrdinalPod(cfg.PriorityRouting.PrimaryReplicas)
			primary, err := eppPod(nsName, primaryName)
			gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
			standby, err := eppPod(nsName, standbyName)
			gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
			ginkgo.By(fmt.Sprintf("Primary %s uid %s, standby %s uid %s",
				primaryName, primary.UID, standbyName, standby.UID))

			httpClient := freshConnectionClient(trafficRequestTimeout)

			expectEPPHealthCheck(nsName)

			ginkgo.By("Waiting for traffic to settle on the primary EPP")
			waitForPrimaryToServe(nsName, primaryName, standbyName, httpClient)

			ginkgo.By("Waiting for each proxy to see a healthy primary and standby")
			wantEPPs := cfg.PriorityRouting.PrimaryReplicas + cfg.PriorityRouting.StandbyReplicas
			waitForHealthyEPPs(nsName, router.ProxySelector, wantEPPs)

			tc := &trafficCounter{}
			stopTraffic := startPriorityRoutingTraffic(tc, httpClient)
			ginkgo.DeferCleanup(stopTraffic)

			// Read as late as possible, so a rise counts only what the standby
			// served after the primary was killed.
			standbyServed, err := eppRequestsServed(nsName, standbyName)
			gomega.Expect(err).ShouldNot(gomega.HaveOccurred())

			ginkgo.By("Force-deleting the primary EPP pod " + primaryName)
			deletePodByName(primaryName)
			deletedAt := time.Now()

			ginkgo.By("Verifying the standby EPP serves while the primary is gone")
			// The primary keeps serving until Envoy ejects it, so this count is
			// taken when the standby is first seen to have served, not before.
			successAtSwitchover := -1
			gomega.Eventually(func() (int, error) {
				served, err := eppRequestsServed(nsName, standbyName)
				if err == nil && served > standbyServed && successAtSwitchover < 0 {
					successAtSwitchover = tc.successes()
				}
				return served, err
			}, switchoverDeadline, metricsPollInterval).Should(gomega.BeNumerically(">", standbyServed),
				"the standby EPP should serve once the primary is gone")
			switchover := time.Since(deletedAt)
			gomega.Expect(successAtSwitchover).Should(gomega.BeNumerically(">=", 0),
				"the success count should have been taken when the standby first served")

			gomega.Eventually(tc.successes, trafficResumeDeadline, requestInterval).
				Should(gomega.BeNumerically(">", successAtSwitchover),
					"requests should succeed again once the standby is serving")
			ginkgo.By(fmt.Sprintf("Standby served after %s, traffic so far: %s",
				switchover.Round(time.Millisecond), tc.report()))

			ginkgo.By("Waiting for the primary EPP pod to be replaced and Ready")
			gomega.Eventually(func() error {
				replacement, err := eppPod(nsName, primaryName)
				if err != nil {
					return err
				}
				if replacement.UID == primary.UID {
					return fmt.Errorf("pod %s still carries the deleted uid %s", primaryName, replacement.UID)
				}
				if !standalone.ReadyRouterPod(replacement) {
					return fmt.Errorf("pod %s uid %s is not Ready", primaryName, replacement.UID)
				}
				return nil
			}, readyTimeout, time.Second).Should(gomega.Succeed())

			ginkgo.By("Verifying the replaced primary EPP takes traffic again")
			// The replacement's counters start at zero, so any request it serves
			// is one Envoy sent after the primary came back.
			gomega.Eventually(func() (int, error) {
				return eppRequestsServed(nsName, primaryName)
			}, failbackDeadline, metricsPollInterval).Should(gomega.BeNumerically(">", 0),
				"the replaced primary EPP should serve again")
			failback := time.Since(deletedAt)

			// Any rise from here is a request served with the replacement up.
			successAtFailback := tc.successes()
			gomega.Eventually(tc.successes, trafficResumeDeadline, requestInterval).
				Should(gomega.BeNumerically(">", successAtFailback),
					"the traffic loop should have kept serving once the primary was back")

			stopTraffic()

			standbyAfter, err := eppRequestsServed(nsName, standbyName)
			gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
			primaryAfter, err := eppRequestsServed(nsName, primaryName)
			gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
			ginkgo.By(fmt.Sprintf("switchover=%s failback=%s standby served %d then %d, replacement served %d, traffic: %s",
				switchover.Round(time.Millisecond), failback.Round(time.Millisecond),
				standbyServed, standbyAfter, primaryAfter, tc.report()))

			ginkgo.By("Verifying the standby was never replaced")
			standbyAtEnd, err := eppPod(nsName, standbyName)
			gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
			gomega.Expect(standbyAtEnd.UID).Should(gomega.Equal(standby.UID),
				"killing the primary should not replace the standby")

			gomega.Expect(tc.failures()).Should(gomega.BeNumerically("<=", switchoverFailureBudget),
				"too many requests failed across the switchover: %s", tc.report())
		})
	}))

	ginkgo.When("The EPP pod template changes under steady traffic", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("should replace the standby before the primary and keep serving", func() {
			nsName := getNamespace()

			createModelServersDecode(1)
			cfg := priorityRoutingConfig()
			// A rolling update stops the EPP gracefully, which is lossless only
			// while the EPP outlasts Envoy marking it down.
			cfg.EPPDrain = true
			router := standalone.Create(cfg, simpleConfig, 1, 8000)

			primaryName, standbyName := eppOrdinalPod(0), eppOrdinalPod(cfg.PriorityRouting.PrimaryReplicas)
			primary, err := eppPod(nsName, primaryName)
			gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
			standby, err := eppPod(nsName, standbyName)
			gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
			ginkgo.By(fmt.Sprintf("Primary %s uid %s, standby %s uid %s",
				primaryName, primary.UID, standbyName, standby.UID))

			httpClient := freshConnectionClient(rolloutRequestTimeout)

			expectEPPHealthCheck(nsName)

			ginkgo.By("Waiting for traffic to settle on the primary EPP")
			waitForPrimaryToServe(nsName, primaryName, standbyName, httpClient)

			order := &rolloutOrder{}
			stopWatch := startEPPPodWatch(nsName, router.Selector, func(pod *corev1.Pod) {
				order.observe(pod, primaryName, standbyName, primary.UID, standby.UID)
			}, order.endStream)
			ginkgo.DeferCleanup(stopWatch)

			tc := &trafficCounter{}
			stopTraffic := startPriorityRoutingTraffic(tc, httpClient)
			ginkgo.DeferCleanup(stopTraffic)
			gomega.Eventually(tc.successes, trafficProbeTimeout, metricsPollInterval).Should(gomega.BeNumerically(">", 0),
				"traffic should be flowing before the update")
			successAtPatch := tc.successes()

			ginkgo.By("Changing the EPP StatefulSet pod template")
			statefulSet := &appsv1.StatefulSet{}
			gomega.Expect(testConfig.K8sClient.Get(testConfig.Context,
				types.NamespacedName{Namespace: nsName, Name: eppName}, statefulSet)).Should(gomega.Succeed())
			gomega.Expect(statefulSet.Spec.UpdateStrategy.Type).Should(gomega.Equal(appsv1.RollingUpdateStatefulSetStrategyType),
				"the EPP StatefulSet should take pod template changes as a rolling update")
			expectEPPDrains(statefulSet)
			patch := client.MergeFrom(statefulSet.DeepCopy())
			if statefulSet.Spec.Template.Annotations == nil {
				statefulSet.Spec.Template.Annotations = map[string]string{}
			}
			statefulSet.Spec.Template.Annotations[rolloutAnnotation] = time.Now().Format(time.RFC3339Nano)
			gomega.Expect(testConfig.K8sClient.Patch(testConfig.Context, statefulSet, patch)).Should(gomega.Succeed())
			patchedAt := time.Now()

			var (
				standbyReadyAt        time.Time
				primaryDownAt         time.Time
				primaryReadyAt        time.Time
				successAtStandbyReady int
				standbySeen           string
				primarySeen           string
			)
			ginkgo.By("Watching the StatefulSet replace both EPP pods")
			gomega.Eventually(func() error {
				standbyNow, err := eppPod(nsName, standbyName)
				switch {
				case apierrors.IsNotFound(err):
					standbySeen = "absent"
				case err != nil:
					return err
				default:
					standbySeen = fmt.Sprintf("uid %s (was %s), ready %t",
						standbyNow.UID, standby.UID, standalone.ReadyRouterPod(standbyNow))
					if standbyNow.UID != standby.UID && standalone.ReadyRouterPod(standbyNow) && standbyReadyAt.IsZero() {
						standbyReadyAt = time.Now()
						successAtStandbyReady = tc.successes()
					}
				}

				primaryNow, err := eppPod(nsName, primaryName)
				switch {
				case apierrors.IsNotFound(err):
					primarySeen = "absent"
					if primaryDownAt.IsZero() {
						primaryDownAt = time.Now()
					}
				case err != nil:
					return err
				default:
					primarySeen = fmt.Sprintf("uid %s (was %s), ready %t, terminating %t",
						primaryNow.UID, primary.UID, standalone.ReadyRouterPod(primaryNow),
						primaryNow.DeletionTimestamp != nil)
					if primaryDownAt.IsZero() && (primaryNow.UID != primary.UID || primaryNow.DeletionTimestamp != nil) {
						primaryDownAt = time.Now()
					}
					if primaryNow.UID != primary.UID && standalone.ReadyRouterPod(primaryNow) && primaryReadyAt.IsZero() {
						primaryReadyAt = time.Now()
					}
				}

				if standbyReadyAt.IsZero() {
					return fmt.Errorf("standby %s is not yet replaced and Ready: %s; primary %s: %s",
						standbyName, standbySeen, primaryName, primarySeen)
				}
				if primaryReadyAt.IsZero() {
					return fmt.Errorf("primary %s is not yet replaced and Ready: %s", primaryName, primarySeen)
				}
				return nil
			}, rolloutDeadline, rolloutPollInterval).Should(gomega.Succeed())

			ginkgo.By(fmt.Sprintf("standby Ready after %s, primary down after %s, primary Ready after %s, traffic: %s",
				standbyReadyAt.Sub(patchedAt).Round(time.Millisecond),
				primaryDownAt.Sub(patchedAt).Round(time.Millisecond),
				primaryReadyAt.Sub(patchedAt).Round(time.Millisecond), tc.report()))

			ginkgo.By("Verifying the replaced standby was Ready before the primary went down")
			primaryDown, standbyReadyFirst, streamEnded := order.result()
			gomega.Expect(primaryDown).Should(gomega.BeTrue(),
				"the watch should have seen the primary go down; the stream ended early: %t", streamEnded)
			gomega.Expect(standbyReadyFirst).Should(gomega.BeTrue(),
				"the primary should go down only after the replaced standby reports Ready")

			ginkgo.By("Verifying traffic continued across the update")
			gomega.Expect(successAtStandbyReady).Should(gomega.BeNumerically(">", successAtPatch),
				"requests should have been served while the standby was replaced")
			successAtPrimaryReady := tc.successes()
			gomega.Expect(successAtPrimaryReady).Should(gomega.BeNumerically(">", successAtStandbyReady),
				"requests should have been served while the primary was replaced")
			gomega.Eventually(tc.successes, trafficProbeTimeout, metricsPollInterval).Should(
				gomega.BeNumerically(">", successAtPrimaryReady),
				"requests should still be served after the update")

			stopTraffic()
			ginkgo.By("Traffic across the update: " + tc.report())

			// The chart's drain keeps the EPP serving until Envoy has marked it down,
			// so a request in flight when a Pod is replaced is not dropped.
			gomega.Expect(tc.failures()).Should(gomega.Equal(0),
				"the rolling update should not drop a request: %s", tc.report())
		})
	}))
})
