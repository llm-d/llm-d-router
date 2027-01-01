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
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/yaml"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	"github.com/llm-d/llm-d-router/test/coordinator/e2e/internal/e2eutil"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

var _ = ginkgo.Describe("Coordinator pipeline - cmd/router p2p-syncer v2 upgrade and rollback", ginkgo.Ordered, func() {
	const spec = "exchanges state and serves each request on one worker revision throughout both rollouts"
	if threeEPP || gatewayKind != gatewayRouter || k8sContext != "" {
		ginkgo.It(spec, func() {
			ginkgo.Skip("the upgrade requires E2E_GATEWAY=router on the single-EPP topology with the suite-owned kind NodePort")
		})
		return
	}
	testWrapper(func() {
		ginkgo.It(spec, runP2PUpgrade)
	})()
})

func runP2PUpgrade() {
	ns := getNamespace()
	deployP2PRouters(ns)
	ctx, cancel := context.WithCancel(testConfig.Context)
	workers, routers := newPodLogCapture(), newPodLogCapture()
	stopLogs := sync.OnceFunc(func() {
		cancel()
		workers.wait()
		routers.wait()
	})
	defer stopLogs()
	captureWorkerLogs(ctx, workers, ns)
	captureReplicaLogs(ctx, routers, ns, gatewayRouter, gatewayRouter)
	workerNames := make([]string, 0, len(workers.workers()))
	for _, w := range workers.workers() {
		workerNames = append(workerNames, w.pod)
	}

	traffic := &haTraffic{}
	started := time.Now()
	stopTraffic := startP2PTraffic(ctx, traffic)
	defer stopTraffic()

	ginkgo.By("Checking the v1 baseline")
	checkP2PPair(routers, traffic, workerNames, "v1", "v1", haTrafficWarmup)
	roll := func(version string) (time.Time, time.Time) {
		ginkgo.By("Rolling the router Deployment to " + version)
		before := getPodNames(map[string]string{"app": gatewayRouter})
		gomega.Expect(before).To(gomega.HaveLen(haReplicas))
		start := time.Now()
		startP2PRollout(ns, version)
		ungateRouter(waitForGatedRouter(ns))
		second := waitForGatedRouter(ns)
		checkP2PPair(routers, traffic, workerNames, "v1", "v2", 5*time.Second)
		ungateRouter(second)
		waitForRollout(ns, gatewayRouter, before)
		return start, time.Now()
	}
	upgradeStart, upgradeEnd := roll("v2")
	ginkgo.By("Checking v2 in both directions after all v1 routers have exited")
	checkP2PPair(routers, traffic, workerNames, "v2", "v2", haTrafficWarmup)
	rollbackStart, rollbackEnd := roll("v1")
	// Clearing the template gate before teardown would trigger a third rollout.
	ginkgo.By("Checking the restored v1 routers after all v2 routers have exited")
	checkP2PPair(routers, traffic, workerNames, "v1", "v1", haTrafficCooldown)
	stopTraffic()

	results := traffic.snapshot()
	upgrade := summarizeHATraffic(results, upgradeStart, upgradeEnd)
	rollback := summarizeHATraffic(results, rollbackStart, rollbackEnd)
	ginkgo.GinkgoWriter.Printf("upgrade: %d requests in %s, rollback: %d requests in %s\n",
		upgrade.during, upgrade.restart, rollback.during, rollback.restart)
	gomega.Expect(upgrade.during).To(gomega.BeNumerically(">", 0))
	gomega.Expect(rollback.during).To(gomega.BeNumerically(">", 0))
	report := summarizeHATraffic(results, started, time.Now())
	report.title = "p2p upgrade and rollback"
	ginkgo.GinkgoWriter.Println(report.String())
	gomega.Expect(report.failures).To(gomega.BeEmpty())
	gomega.Eventually(func() error {
		return checkOneRevisionPerRequest(workers.workers(), results)
	}, 30*time.Second, time.Second).Should(gomega.Succeed())
	stopLogs()
	logs := routers.workers()
	gomega.Expect(logs).To(gomega.HaveLen(3 * haReplicas))
	scanStart := time.Now()
	for _, log := range logs {
		if line := p2pRouterLogError(log.text()); line != "" {
			ginkgo.Fail(fmt.Sprintf("router %s: %s", log.pod, line))
		}
	}
	ginkgo.GinkgoWriter.Printf("scanned %d router logs in %s\n", len(logs), time.Since(scanStart))
}

func p2pRouterLogError(logs string) string {
	for line := range strings.SplitSeq(logs, "\n") {
		lower := strings.ToLower(line)
		if strings.Contains(lower, "unmarshal") && strings.Contains(lower, "error") {
			return line
		}
		for _, marker := range []string{
			"cannot marshal", "cannot unmarshal", "error while marshaling", "no codec registered",
			"decode message failed", "decode value failed", "failed to unmarshal", "failed to decode",
			"create sequenced value failed", "trim sequenced value failed", "advance sequenced value failed",
			"v2 handshake timed out", "first v2 message must be hello", "first v2 response must be hello_ack",
			"peer does not support v2, falling back to v1", "skipped oversized value for v1 peer",
			"p2p-syncer: dropped a delete batch",
			"cross-replica publish failed", "cross-replica batch publish failed",
			"cross-replica batch delete failed", "cross-replica batch republish failed",
			"cross-replica read after publish failed", "failed to delete cross-replica state",
			"open peer link failed", "panic:", "runtime error:",
		} {
			if strings.Contains(lower, marker) {
				return line
			}
		}
	}
	return ""
}

func deployP2PRouters(ns string) {
	createInferencePool(ns, true, "")
	expectPoolExists()
	workloads := make([]string, 0, 3*len(workerRevisions)+1)
	for _, rev := range workerRevisions {
		workloads = append(workloads, createRevisionModelServers(ns, rev)...)
	}
	subs := map[string]string{
		"${NAMESPACE}":        ns,
		"${RENDER_NAMESPACE}": baseNsName,
		"${VLLM_RENDER_PORT}": vllmRenderPort,
	}
	for _, version := range []string{"v1", "v2"} {
		epp := mustReplace(haEPPConfig(routerEPPConfig, true), "    stateTTL: 2s",
			"    protocolVersion: "+version+"\n    stateTTL: 2s")
		configs := e2eutil.SubstituteMany([]string{haRouterConfig(), epp}, subs)
		cm := &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: "router-config-" + version, Namespace: ns},
			Immutable:  ptr.To(true),
			Data:       map[string]string{"router.yaml": configs[0], "epp-config.yaml": configs[1]},
		}
		gomega.Expect(testConfig.K8sClient.Create(testConfig.Context, cm)).To(gomega.Succeed())
		specWorkload = append(specWorkload, "ConfigMap/"+cm.Name)
	}
	docs := e2eutil.FilterKinds(testutils.ReadYaml(routerManifest), "Service")
	docs = e2eutil.SubstituteMany(docs, map[string]string{"${ROUTER_IMAGE}": routerImage})
	gomega.Expect(docs).To(gomega.HaveLen(1))
	var d appsv1.Deployment
	gomega.Expect(yaml.Unmarshal([]byte(docs[0]), &d)).To(gomega.Succeed())
	makeHighlyAvailable(&d, corev1.ContainerPort{Name: "p2p", ContainerPort: p2pPort})
	routerConfigVolume(&d.Spec.Template.Spec).Name = "router-config-v1"
	workloads = append(workloads, createHAOwned(ns, mustMarshalYAML(&d))...)
	podsInDeploymentsReady(ns, workloads)
	waitForCoordinatorReady()
	waitForReplicasDiscoverWorkers(ns, gatewayRouter)
}

func routerConfigVolume(spec *corev1.PodSpec) *corev1.ConfigMapVolumeSource {
	ginkgo.GinkgoHelper()
	var config *corev1.ConfigMapVolumeSource
	for _, volume := range spec.Volumes {
		if volume.Name == "config" {
			config = volume.ConfigMap
			break
		}
	}
	gomega.Expect(config).NotTo(gomega.BeNil(), "the router config volume must reference a ConfigMap")
	return config
}

// Hold the second surge pod unscheduled while the first replacement and
// the remaining old router exchange state. Neither readiness nor the
// Deployment controller's reconciliation interval bounds the mixed window.
func startP2PRollout(ns, version string) {
	var d appsv1.Deployment
	key := client.ObjectKey{Namespace: ns, Name: gatewayRouter}
	gomega.Expect(testConfig.K8sClient.Get(testConfig.Context, key, &d)).To(gomega.Succeed())
	patch := client.MergeFrom(d.DeepCopy())
	routerConfigVolume(&d.Spec.Template.Spec).Name = "router-config-" + version
	d.Spec.Template.Spec.SchedulingGates = []corev1.PodSchedulingGate{{Name: "llm-d.ai/p2p-rollout"}}
	gomega.Expect(testConfig.K8sClient.Patch(testConfig.Context, &d, patch)).To(gomega.Succeed())
}

func waitForGatedRouter(ns string) *corev1.Pod {
	var gated *corev1.Pod
	gomega.Eventually(func(g gomega.Gomega) {
		pods, err := listActivePods(testConfig.Context, ns, map[string]string{"app": gatewayRouter})
		g.Expect(err).NotTo(gomega.HaveOccurred())
		g.Expect(pods).To(gomega.HaveLen(haReplicas + 1))
		for i := range pods {
			if len(pods[i].Spec.SchedulingGates) > 0 {
				gated = &pods[i]
				return
			}
		}
		g.Expect(gated).NotTo(gomega.BeNil(), "waiting for a gated surge pod")
	}, haRolloutTimeout, defaultInterval).Should(gomega.Succeed())
	return gated
}

func ungateRouter(pod *corev1.Pod) {
	patch := client.MergeFrom(pod.DeepCopy())
	pod.Spec.SchedulingGates = nil
	gomega.Expect(testConfig.K8sClient.Patch(testConfig.Context, pod, patch)).To(gomega.Succeed())
}

// Stop between requests so the last response of every client is checked.
func startP2PTraffic(ctx context.Context, traffic *haTraffic) func() {
	run, cancel := context.WithCancel(ctx)
	var wg sync.WaitGroup
	for i := range haTrafficClients {
		wg.Go(func() {
			defer ginkgo.GinkgoRecover()
			httpClient := &http.Client{Timeout: requestTimeout, Transport: &http.Transport{DisableKeepAlives: true}}
			for n := 0; run.Err() == nil; n++ {
				traffic.record(sendHARequest(ctx, httpClient, 2*((n+i)%2), i*1000000+n))
			}
		})
	}
	return sync.OnceFunc(func() {
		cancel()
		wg.Wait()
	})
}

// protocolVersion selects the sender. Both listeners accept both protocols,
// so a mixed pair sends v1 in one direction and v2 in the other. A peer
// without the v2 service would return Unimplemented and force fallback.
// routerEPPConfig omits approx-prefix-cache-producer, the only SequencedValue
// source, so this spec syncs only snapshots and heartbeats and leaves
// sequenced windows (SequenceBatch frames) to the standalone multi-EPP E2E.
func checkP2PPair(routers *podLogCapture, traffic *haTraffic, workers []string, first, second string, window time.Duration) {
	versions := map[string]string{}
	var names []string
	for _, pod := range listRolePods(map[string]string{"app": gatewayRouter}) {
		if len(pod.Spec.SchedulingGates) != 0 {
			continue
		}
		testutils.PodReady(testConfig, &pod)
		names = append(names, pod.Name)
		versions[pod.Name] = strings.TrimPrefix(routerConfigVolume(&pod.Spec).Name, "router-config-")
	}
	gomega.Expect(names).To(gomega.HaveLen(haReplicas))
	gomega.Expect(versions).To(gomega.ConsistOf(first, second))
	ginkgo.By("Checking bidirectional sync and traffic on " + first + " and " + second)
	gomega.Eventually(func() error {
		return checkPeersRejoined(routers, names)
	}, 30*time.Second, defaultInterval).Should(gomega.Succeed())

	after := map[string]p2pSample{}
	read := func(g gomega.Gomega) {
		for _, name := range names {
			after[name] = readP2PSample(g, name, versions[name], workers)
		}
	}
	gomega.Eventually(read, 30*time.Second, defaultInterval).Should(gomega.Succeed())
	before := maps.Clone(after)
	start := time.Now()
	gomega.Consistently(read, window, time.Second).Should(gomega.Succeed())
	gomega.Eventually(func(g gomega.Gomega) {
		read(g)
		for _, name := range names {
			a, b := before[name], after[name]
			g.Expect(b.messages).To(gomega.BeNumerically(">", a.messages), name)
			g.Expect(b.bytes).To(gomega.BeNumerically(">", a.bytes), name)
			g.Expect(b.dispatched).To(gomega.BeNumerically(">", a.dispatched), name)
			g.Expect(b.lastDispatch).To(gomega.BeNumerically(">", a.lastDispatch), name)
		}
		g.Expect(checkReplicasServed(routers, names, traffic.snapshot(), start)).To(gomega.Succeed())
	}, 20*time.Second, defaultInterval).Should(gomega.Succeed())
	for _, name := range names {
		ginkgo.GinkgoWriter.Printf("%s protocol=%s endpoints=%d before=%+v after=%+v\n", name, versions[name], len(workers), before[name], after[name])
	}
}

type p2pSample struct {
	messages, bytes, otherMessages, otherBytes float64
	connected, disconnected, drops             float64
	dispatched, lastDispatch                   float64
}

func readP2PSample(g gomega.Gomega, pod, version string, workers []string) p2pSample {
	ctx, cancel := context.WithTimeout(testConfig.Context, 5*time.Second)
	defer cancel()
	data, err := fetchEndpoints(ctx, pod)
	g.Expect(err).NotTo(gomega.HaveOccurred(), pod)
	var snapshot endpointSnapshot
	g.Expect(json.Unmarshal(data, &snapshot)).To(gomega.Succeed(), pod)
	endpoints := make([]string, len(snapshot.Endpoints))
	for i, ep := range snapshot.Endpoints {
		endpoints[i] = ep.Name
	}
	g.Expect(endpoints).To(gomega.ConsistOf(workers), pod)

	data, err = testConfig.KubeCli.CoreV1().Pods(getNamespace()).ProxyGet("http", pod, "9090", "/metrics", nil).DoRaw(ctx)
	g.Expect(err).NotTo(gomega.HaveOccurred(), pod)
	parser := expfmt.NewTextParser(model.LegacyValidation)
	families, err := parser.TextToMetricFamilies(bytes.NewReader(data))
	g.Expect(err).NotTo(gomega.HaveOccurred(), pod)
	// Sum all drop reasons and all priority bands. A missing zero-valued
	// series must fail the check, just like a missing positive counter.
	series := func(name, label string) map[string]float64 {
		values := map[string]float64{}
		for _, m := range families[metricsutil.LLMDRouterEndpointPickerSubsystem+"_"+name].GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == label {
					values[l.GetValue()] += m.GetGauge().GetValue() + m.GetCounter().GetValue()
				}
			}
		}
		g.Expect(values).NotTo(gomega.BeEmpty(), "%s: %s", pod, name)
		return values
	}
	links := series("p2p_syncer_peer_links", "state")
	g.Expect(links).To(gomega.Equal(map[string]float64{"connected": 1, "disconnected": 0}), pod)
	drops := series("p2p_syncer_drops_total", "protocol")
	g.Expect(drops).To(gomega.Equal(map[string]float64{"v1": 0, "v2": 0}), pod)
	other := "v2"
	if version == "v2" {
		other = "v1"
	}
	messages := series("p2p_syncer_sent_messages_total", "protocol")
	sentBytes := series("p2p_syncer_sent_bytes_total", "protocol")
	for _, values := range []map[string]float64{messages, sentBytes} {
		g.Expect(values).To(gomega.HaveKeyWithValue(version, gomega.BeNumerically(">", 0)), pod)
		g.Expect(values).To(gomega.HaveKeyWithValue(other, gomega.BeZero()), pod)
	}
	outcomes := series("flow_control_requests_total", "outcome")
	dispatched := outcomes[types.QueueOutcomeDispatched.String()]
	g.Expect(outcomes).To(gomega.HaveLen(1), pod)
	g.Expect(dispatched).To(gomega.BeNumerically(">", 0), pod)
	last := series("flow_control_replicas_last_dispatch_timestamp_seconds", "priority")
	g.Expect(last).To(gomega.HaveKeyWithValue("0", gomega.BeNumerically(">", 0)), pod)
	return p2pSample{
		messages: messages[version], bytes: sentBytes[version], otherMessages: messages[other], otherBytes: sentBytes[other],
		connected: links["connected"], disconnected: links["disconnected"], drops: drops["v1"] + drops["v2"],
		dispatched: dispatched, lastDispatch: last["0"],
	}
}
