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
	"fmt"
	"net/http"
	"slices"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	dto "github.com/prometheus/client_model/go"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/yaml"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p"
	approxprefixconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/constants"
	"github.com/llm-d/llm-d-router/test/e2e/utils/k8s"
	"github.com/llm-d/llm-d-router/test/e2e/utils/standalone"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// Both versions use one EPP image to test outbound v1 -> v2 -> v1 changes,
// mixed peer sync, sequenced repairs and crash expiry. Unimplemented fallback
// requires a v1-only listener such as v1.1.0.
var _ = ginkgo.Describe("Multi-EPP p2p-syncer upgrade, rollback, and crash recovery", ginkgo.Ordered, testWrapper(func() {
	const p2pRolloutPromptCount = 4
	var decodePods []string

	ginkgo.BeforeAll(func() {
		createModelServersDecode(p2pDecodeReplicas)
		_, decodePods = k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, getNamespace())
		gomega.Expect(decodePods).To(gomega.HaveLen(p2pDecodeReplicas))
	})

	ginkgo.It("rolls from v1 to v2 and back to v1 exchanging snapshots and sequenced prefix windows without duplicate state", func() {
		ns, httpClient := getNamespace(), newPodProxyHTTPClient()
		cfg := p2pStandaloneConfig(true)
		cfg.CrossReplica.P2P.ProtocolVersion = p2pProtocolV1
		cfg.CrossReplica.P2P.StateTTL = "5s"
		cfg.MutateObjects = rewriteForP2PVersionedConfigs
		router := standalone.Create(cfg, p2pFlowControlConfig(), p2pReplicas, 8000)
		v1A, v1B := p2pPodPair(ns, router)
		waitForVersionedPair(ns, router.PoolName, v1A, p2pProtocolV1, v1B, p2pProtocolV1)
		baseline, size := syncP2PBatch(httpClient, ns, v1A, v1B, "baseline", p2pRolloutPromptCount, decodePods)
		waitForDispatchReplicaSync(ns, v1A, v1B, len(baseline), 0)

		// Imported prompts stay out of the local recent window. Keep their origin
		// until the replacement has served them and can publish them on its own.
		start := time.Now()
		first, second := startEPPRollout(ns, router, v1B, p2pProtocolV1, p2pProtocolV2)
		waitForVersionedPair(ns, router.PoolName, v1A, p2pProtocolV1, first, p2pProtocolV2)
		waitForP2PJoin(ns, v1A, first, len(baseline), size)
		replayP2PBatch(httpClient, ns, first, baseline, size)
		mixed, size := syncP2PBatch(httpClient, ns, first, v1A, "mixed", p2pRolloutPromptCount, decodePods)
		replayP2PBatch(httpClient, ns, v1A, mixed, size)

		finishEPPStep(ns, v1A, p2pProtocolV1, second)
		waitForP2PPairReady(ns, router.PoolName, first, second.Name, decodePods)
		waitForP2PPairLogs(ns, first, second.Name)
		waitForP2PJoin(ns, first, second.Name, len(baseline)+len(mixed), size)
		gomega.Eventually(func(g gomega.Gomega) {
			sender, receiver := p2pSample(g, ns, first), p2pSample(g, ns, second.Name)
			requested := metricSum(receiver, "p2p_syncer_sequenced_repairs_requested_total", "kind")["initial"]
			accepted := metricSum(sender, "p2p_syncer_sequenced_repair_requests_handled_total", "outcome")["accepted"]
			pages := metricFamily(sender, "p2p_syncer_sequenced_repair_pages_sent_total").GetMetric()
			g.Expect(pages).To(gomega.HaveLen(1))
			sent := pages[0].GetCounter().GetValue()
			g.Expect([]float64{requested, accepted, sent}).To(gomega.HaveEach(gomega.BeNumerically(">", 0)))
			ginkgo.GinkgoWriter.Printf("Upgrade %s, initial=%.0f accepted=%.0f repair_pages_sent=%.0f\n", time.Since(start), requested, accepted, sent)
		}, p2pSyncTimeout, p2pPollInterval).Should(gomega.Succeed())
		live, size := syncP2PBatch(httpClient, ns, second.Name, first, "live", p2pRolloutPromptCount, decodePods)
		replayP2PBatch(httpClient, ns, first, live, size)

		start = time.Now()
		restored, last := startEPPRollout(ns, router, second.Name, p2pProtocolV2, p2pProtocolV1)
		waitForVersionedPair(ns, router.PoolName, first, p2pProtocolV2, restored, p2pProtocolV1)
		history := slices.Concat(baseline, mixed, live)
		waitForP2PJoin(ns, first, restored, len(history), size)
		replayP2PBatch(httpClient, ns, restored, history, size)
		rollback, size := syncP2PBatch(httpClient, ns, restored, first, "rollback", 2, decodePods)
		finishEPPStep(ns, first, p2pProtocolV2, last)
		waitForVersionedPair(ns, router.PoolName, restored, p2pProtocolV1, last.Name, p2pProtocolV1)
		waitForP2PJoin(ns, restored, last.Name, len(history)+len(rollback), size)
		ginkgo.GinkgoWriter.Printf("Rollback %s\n", time.Since(start))

		fresh, want := syncP2PBatch(httpClient, ns, restored, last.Name, "restored", p2pRolloutPromptCount, decodePods)
		replayP2PBatch(httpClient, ns, last.Name, fresh, want)
		for _, pod := range []string{restored, last.Name} {
			logs := testutils.PodLogs(testConfig, ns, pod)
			gomega.Expect(logLinesContaining(logs, p2pTTLExpiredLogMarker)).To(gomega.BeEmpty(), pod)
			checkP2PRolloutLogs(pod, p2pProtocolV1, logs)
		}
	})

	ginkgo.It("expires crashed peer state after stateTTL when force-deletion skips Leaving", func() {
		const p2pCrashStateTTL = 10 * time.Second
		ns, httpClient := getNamespace(), newPodProxyHTTPClient()
		cfg := p2pStandaloneConfig(false)
		// Outlast kubelet's short SIGTERM window on force deletion to prevent Leaving.
		cfg.EPPDrainTimeout = "5s"
		cfg.DeploymentOverrides.TerminationGracePeriodSeconds = ptr.To(p2pDrainGraceSeconds)
		cfg.CrossReplica.P2P.StateTTL = p2pCrashStateTTL.String()
		router := standalone.Create(cfg, p2pFlowControlConfig(), p2pReplicas, 8000)
		podA, podB := p2pPodPair(ns, router)
		waitForP2PPairReady(ns, router.PoolName, podA, podB, decodePods)
		waitForP2PPairLogs(ns, podA, podB)
		for _, pod := range []string{podA, podB} {
			gomega.Expect(metricSum(readP2PMetrics(ns, pod), p2pLastDispatchMetric, "priority")).To(gomega.Equal(map[string]float64{"0": 0}))
		}
		batch, size := syncP2PBatch(httpClient, ns, podA, podB, "crash", p2pRolloutPromptCount, decodePods)
		dispatch := waitForDispatchReplicaSync(ns, podA, podB, len(batch), 0)
		expectNoP2PLogError(podA, testutils.PodLogs(testConfig, ns, podA))

		start := time.Now()
		deletePodByName(podA)
		waitForEPPRemoved(ns, podA)
		check := func(g gomega.Gomega, want float64) []string {
			g.Expect(eppRequestsServed(ns, podB)).To(gomega.BeZero())
			fam := p2pSample(g, ns, podB)
			g.Expect(metricSum(fam, p2pLastDispatchMetric, "priority")).To(gomega.Equal(map[string]float64{"0": want}))
			return logLinesContaining(testutils.PodLogs(testConfig, ns, podB), p2pTTLExpiredLogMarker)
		}
		hold := max(time.Second, 4*time.Second-time.Since(start))
		gomega.Consistently(func(g gomega.Gomega) {
			g.Expect(check(g, dispatch)).NotTo(gomega.ContainElement(gomega.ContainSubstring(podA)))
		}, hold, p2pPollInterval).Should(gomega.Succeed())
		gomega.Eventually(func(g gomega.Gomega) {
			g.Expect(check(g, 0)).To(gomega.ContainElement(gomega.ContainSubstring(podA)))
		}, p2pEvictTimeout-time.Since(start), p2pPollInterval).Should(gomega.Succeed())
		elapsed := time.Since(start)
		ginkgo.GinkgoWriter.Printf("Crash TTL evicted %s state from %s in %s (stateTTL=%s)\n", podA, podB, elapsed, p2pCrashStateTTL)
		gomega.Expect(elapsed).To(gomega.BeNumerically(">=", p2pCrashStateTTL-time.Second))
		replayP2PBatch(httpClient, ns, podB, batch, size)
		gomega.Eventually(eppPodReady(podB, ns, router.Selector), readyTimeout, p2pPollInterval).Should(gomega.BeTrue())
		pods := k8s.GetPodNames(testConfig, router.Selector, ns)
		replacements := slices.DeleteFunc(pods, func(name string) bool { return name == podB || name == podA })
		gomega.Expect(replacements).To(gomega.HaveLen(1))
		podC := replacements[0]
		waitForP2PPairReady(ns, router.PoolName, podB, podC, decodePods)
		waitForP2PPairLogs(ns, podB, podC)
		waitForP2PJoin(ns, podB, podC, len(batch), size)
		syncP2PBatch(httpClient, ns, podC, podB, "replacement", 1, decodePods)
		pod, err := eppPod(ns, podB)
		gomega.Expect(err).NotTo(gomega.HaveOccurred())
		gomega.Expect(pod.Status.ContainerStatuses).To(gomega.HaveEach(gomega.HaveField("RestartCount", gomega.BeZero())))
		checkP2PRolloutLogs(podB, p2pProtocolV2, testutils.PodLogs(testConfig, ns, podB))
		checkP2PRolloutLogs(podC, p2pProtocolV2, testutils.PodLogs(testConfig, ns, podC))
	})
}))

func p2pPodPair(ns string, router *standalone.Router) (string, string) {
	ginkgo.GinkgoHelper()
	pods := k8s.GetPodNames(testConfig, router.Selector, ns)
	slices.Sort(pods)
	gomega.Expect(pods).To(gomega.HaveLen(p2pReplicas))
	return pods[0], pods[1]
}

func eppConfigVolume(spec *corev1.PodSpec) *corev1.ConfigMapVolumeSource {
	ginkgo.GinkgoHelper()
	i := slices.IndexFunc(spec.Volumes, func(v corev1.Volume) bool { return v.Name == "plugins-config-volume" })
	gomega.Expect(i >= 0 && spec.Volumes[i].ConfigMap != nil).To(gomega.BeTrue(), "missing EPP plugins ConfigMap volume")
	return spec.Volumes[i].ConfigMap
}

func rewriteForP2PVersionedConfigs(objs []*unstructured.Unstructured) ([]*unstructured.Unstructured, error) {
	ginkgo.GinkgoHelper()
	var updatedConfig, updatedDeployment bool
	for _, obj := range objs {
		switch {
		case obj.GetName() == eppName && obj.GetKind() == "ConfigMap":
			raw, _, err := unstructured.NestedString(obj.Object, "data", "epp-config.yaml")
			gomega.Expect(err).NotTo(gomega.HaveOccurred())
			var doc map[string]any
			gomega.Expect(yaml.Unmarshal([]byte(raw), &doc)).To(gomega.Succeed())
			obj.SetName(eppName + "-" + p2pProtocolV1)
			obj.Object["immutable"] = true
			other := obj.DeepCopy()
			other.SetName(eppName + "-" + p2pProtocolV2)
			plugins, _ := doc["plugins"].([]any)
			var params map[string]any
			for _, plugin := range plugins {
				entry, _ := plugin.(map[string]any)
				if entry["type"] == p2p.P2PSyncerType {
					params, _ = entry["parameters"].(map[string]any)
				}
			}
			gomega.Expect(params).To(gomega.HaveKeyWithValue("protocolVersion", p2pProtocolV1))
			params["protocolVersion"] = p2pProtocolV2
			data, err := yaml.Marshal(doc)
			gomega.Expect(err).NotTo(gomega.HaveOccurred())
			gomega.Expect(unstructured.SetNestedField(other.Object, string(data), "data", "epp-config.yaml")).To(gomega.Succeed())
			objs = append(objs, other)
			updatedConfig = true
		case obj.GetName() == eppName && obj.GetKind() == testutils.KindDeployment:
			var d appsv1.Deployment
			gomega.Expect(runtime.DefaultUnstructuredConverter.FromUnstructured(obj.Object, &d)).To(gomega.Succeed())
			eppConfigVolume(&d.Spec.Template.Spec).Name = eppName + "-" + p2pProtocolV1
			var err error
			obj.Object, err = runtime.DefaultUnstructuredConverter.ToUnstructured(&d)
			gomega.Expect(err).NotTo(gomega.HaveOccurred())
			updatedDeployment = true
		}
	}
	if !updatedConfig || !updatedDeployment {
		return nil, fmt.Errorf("expected ConfigMap/%s and Deployment/%s in rendered chart", eppName, eppName)
	}
	return objs, nil
}

func startEPPRollout(ns string, router *standalone.Router, pinned, old, version string) (string, *corev1.Pod) {
	ginkgo.GinkgoHelper()
	ginkgo.By("Rolling the standalone EPP Deployment to " + version)
	setPodDeletionCost(ns, pinned, "-100")
	gomega.Eventually(func(g gomega.Gomega) {
		var d appsv1.Deployment
		g.Expect(testConfig.K8sClient.Get(testConfig.Context, client.ObjectKey{Namespace: ns, Name: eppName}, &d)).To(gomega.Succeed())
		patch := client.MergeFrom(d.DeepCopy())
		eppConfigVolume(&d.Spec.Template.Spec).Name = eppName + "-" + version
		d.Spec.Template.Spec.SchedulingGates = []corev1.PodSchedulingGate{{Name: "llm-d.ai/p2p-rollout"}}
		g.Expect(testConfig.K8sClient.Patch(testConfig.Context, &d, patch)).To(gomega.Succeed())
	}, p2pSyncTimeout, p2pPollInterval).Should(gomega.Succeed())
	gated := func() *corev1.Pod {
		ginkgo.GinkgoHelper()
		var next *corev1.Pod
		gomega.Eventually(func(g gomega.Gomega) {
			pods := k8s.GetPods(testConfig, router.Selector, ns)
			g.Expect(pods).To(gomega.HaveLen(p2pReplicas + 1))
			i := slices.IndexFunc(pods, func(p corev1.Pod) bool { return len(p.Spec.SchedulingGates) > 0 })
			g.Expect(i).To(gomega.BeNumerically(">=", 0))
			next = &pods[i]
			g.Expect(eppConfigVolume(&next.Spec).Name).To(gomega.Equal(eppName + "-" + version))
		}, readyTimeout, p2pPollInterval).Should(gomega.Succeed())
		return next
	}
	first := gated()
	finishEPPStep(ns, pinned, old, first)
	return first.Name, gated()
}

// A gated surge pod can exist while the previous pod still drains. Wait for
// API removal before reading the log tail or sampling the mixed pair.
func finishEPPStep(ns, old, version string, next *corev1.Pod) {
	ginkgo.GinkgoHelper()
	ctx, cancel := context.WithTimeout(testConfig.Context, readyTimeout)
	defer cancel()
	logs := streamContainerLogs(ctx, ns, old, eppContainerName)
	patch := client.MergeFrom(next.DeepCopy())
	next.Spec.SchedulingGates = nil
	gomega.Expect(testConfig.K8sClient.Patch(testConfig.Context, next, patch)).To(gomega.Succeed())
	waitForEPPRemoved(ns, old)
	tail, err := logs()
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	gomega.Expect(tail).To(gomega.ContainSubstring(p2pDrainElapsedMarker))
	checkP2PRolloutLogs(old, version, tail)
}

func waitForEPPRemoved(ns, pod string) {
	ginkgo.GinkgoHelper()
	gomega.Eventually(func() bool {
		_, err := eppPod(ns, pod)
		return apierrors.IsNotFound(err)
	}, podRemovalTimeout, p2pPollInterval).Should(gomega.BeTrue(), "waiting for removal of %s", pod)
}

func checkP2PRolloutLogs(pod, version, logs string) {
	ginkgo.GinkgoHelper()
	start := time.Now()
	if version == p2pProtocolV2 {
		expectNoP2PLogError(pod, logs)
	} else {
		gomega.Expect(testutils.P2PLogError(logs)).To(gomega.BeEmpty(), pod)
	}
	ginkgo.GinkgoWriter.Printf("Scanned %s logs (%d bytes) in %s\n", pod, len(logs), time.Since(start))
}

func waitForVersionedPair(ns, pool, a, va, b, vb string) {
	ginkgo.GinkgoHelper()
	gomega.Eventually(func(g gomega.Gomega) {
		for _, side := range []struct{ name, version, peer string }{{a, va, b}, {b, vb, a}} {
			pod, err := eppPod(ns, side.name)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(standalone.ReadyRouterPod(pod)).To(gomega.BeTrue(), side.name)
			g.Expect(eppConfigVolume(&pod.Spec).Name).To(gomega.Equal(eppName + "-" + side.version))
			fam := p2pSample(g, ns, side.name)
			g.Expect(metricSum(fam, "ready_endpoints", "name")).To(gomega.HaveKeyWithValue(pool, float64(p2pDecodeReplicas)))
			logs := testutils.PodLogs(testConfig, ns, side.name)
			g.Expect(logLinesContaining(logs, p2pReceivingLogMarker)).To(gomega.ContainElement(gomega.ContainSubstring(side.peer)))
			connected := logLinesContaining(logs, p2pConnectedLogMarker)
			if side.version == p2pProtocolV2 {
				expectHealthyV2Peer(g, side.name, fam)
				g.Expect(connected).To(gomega.ContainElement(gomega.And(gomega.ContainSubstring(side.peer), gomega.ContainSubstring(side.version))))
				continue
			}
			g.Expect(connected).To(gomega.ContainElement(gomega.ContainSubstring(side.peer)))
			g.Expect(metricSum(fam, p2pPeerLinksMetric, "state")).To(gomega.Equal(map[string]float64{"connected": 1, "disconnected": 0}))
			for _, metric := range []string{p2pSentMessagesMetric, "p2p_syncer_sent_bytes_total"} {
				sent := metricSum(fam, metric, "protocol")
				g.Expect(sent).To(gomega.HaveKeyWithValue(p2pProtocolV1, gomega.BeNumerically(">", 0)))
				g.Expect(sent).To(gomega.HaveKeyWithValue(p2pProtocolV2, gomega.BeZero()))
			}
		}
	}, p2pSyncTimeout, p2pPollInterval).Should(gomega.Succeed())
}

func p2pBlocks(fam map[string]*dto.MetricFamily) float64 {
	ginkgo.GinkgoHelper()
	return metricSum(fam, p2pPrefixSizeMetric, "plugin_type")[approxprefixconstants.ApproxPrefixCachePluginType]
}

func waitForP2PJoin(ns, src, dst string, served int, size float64) {
	ginkgo.GinkgoHelper()
	waitForDispatchReplicaSync(ns, src, dst, served, 0)
	gomega.Eventually(func(g gomega.Gomega) {
		g.Expect(p2pBlocks(p2pSample(g, ns, src))).To(gomega.Equal(size), src)
		g.Expect(p2pBlocks(p2pSample(g, ns, dst))).To(gomega.Equal(size), dst)
	}, p2pSyncTimeout, p2pPollInterval).Should(gomega.Succeed())
}

func p2pSample(g gomega.Gomega, ns, pod string) map[string]*dto.MetricFamily {
	ginkgo.GinkgoHelper()
	fam, err := scrapeP2PMetrics(ns, pod)
	g.Expect(err).NotTo(gomega.HaveOccurred(), pod)
	g.Expect(metricSum(fam, p2pDropsMetric, "protocol")).To(gomega.Equal(map[string]float64{p2pProtocolV1: 0, p2pProtocolV2: 0}), pod)
	expectSequencedCaughtUp(g, pod, fam)
	return fam
}

type p2pPrompt struct{ body, target string }

func syncP2PBatch(httpClient *http.Client, ns, pod, peer, seed string, n int, decodePods []string) ([]p2pPrompt, float64) {
	ginkgo.GinkgoHelper()
	before := readP2PMetrics(ns, pod)
	base := p2pBlocks(readP2PMetrics(ns, peer))
	previous := metricSum(before, p2pLastDispatchMetric, "priority")["0"]
	waitForPodProxyReady(httpClient, ns, pod)
	batch := make([]p2pPrompt, n)
	for i := range batch {
		body := string(mustMarshal(map[string]any{"model": simModelName, "prompt": stallBurstWords(fmt.Sprintf("%s%d", seed, i), p2pPromptWords), "max_tokens": 1}))
		target := postPodCompletion(httpClient, ns, pod, body)
		gomega.Expect(target).To(gomega.BeElementOf(decodePods))
		if i > 0 {
			gomega.Expect(target).NotTo(gomega.Equal(batch[i-1].target), "expected alternating picks on %s", pod)
		}
		batch[i] = p2pPrompt{body, target}
	}
	var want float64
	gomega.Eventually(func(g gomega.Gomega) {
		a, b := p2pSample(g, ns, pod), p2pSample(g, ns, peer)
		last := metricSum(a, p2pLastDispatchMetric, "priority")["0"]
		g.Expect(last).To(gomega.BeNumerically(">", previous))
		g.Expect(metricSum(b, p2pLastDispatchMetric, "priority")).To(gomega.HaveKeyWithValue("0", last))
		delta := p2pBlocks(a) - p2pBlocks(before)
		g.Expect(delta).To(gomega.BeNumerically(">=", n))
		want = base + delta
		g.Expect(p2pBlocks(b)).To(gomega.Equal(want), peer)
	}, p2pSyncTimeout, p2pPollInterval).Should(gomega.Succeed())
	return batch, want
}

func replayP2PBatch(httpClient *http.Client, ns, pod string, batch []p2pPrompt, size float64) {
	ginkgo.GinkgoHelper()
	waitForPodProxyReady(httpClient, ns, pod)
	hits := func(fam map[string]*dto.MetricFamily) *dto.Histogram {
		return histogramMetric(fam, "prefix_indexer_hit_ratio", "plugin_type", approxprefixconstants.ApproxPrefixCachePluginType)
	}
	before := hits(readP2PMetrics(ns, pod))
	var misses uint64
	if before != nil {
		misses = histogramBucketCount(before, 0)
	}
	for i, p := range slices.Backward(batch) {
		gomega.Expect(postPodCompletion(httpClient, ns, pod, p.body)).To(gomega.Equal(p.target), "prompt %d on %s", i, pod)
	}
	fam := readP2PMetrics(ns, pod)
	after := hits(fam)
	gomega.Expect(after.GetSampleCount() - before.GetSampleCount()).To(gomega.Equal(uint64(len(batch))))
	gomega.Expect(after.GetSampleSum() - before.GetSampleSum()).To(gomega.BeNumerically("~", len(batch), 1e-6))
	gomega.Expect(histogramBucketCount(after, 0)).To(gomega.Equal(misses))
	gomega.Expect(p2pBlocks(fam)).To(gomega.Equal(size))
	ginkgo.GinkgoWriter.Printf("Replayed %d full hits on %s, %.0f blocks\n", len(batch), pod, size)
}
