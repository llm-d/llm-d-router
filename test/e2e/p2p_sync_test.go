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
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"math/big"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/rest"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/yaml"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fctypes "github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p"
	approxprefixconstants "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix/constants"
	"github.com/llm-d/llm-d-router/test/e2e/utils/k8s"
	"github.com/llm-d/llm-d-router/test/e2e/utils/lifecycle"
	"github.com/llm-d/llm-d-router/test/e2e/utils/standalone"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	p2pProtocolV1     = "v1"
	p2pProtocolV2     = "v2"
	p2pReplicas       = 2
	p2pDecodeReplicas = 2
	// p2pStateTTL stays well above p2pEvictTimeout so only Leaving can clear a
	// drained peer's state inside the assertion window.
	p2pStateTTL          = 60 * time.Second
	p2pDrainTimeout      = "2s"
	p2pDrainGraceSeconds = int64(20)
	p2pSyncTimeout       = 30 * time.Second
	p2pEvictTimeout      = 25 * time.Second
	p2pPollInterval      = 250 * time.Millisecond
	p2pPromptCount       = 8
	p2pPromptWords       = 128
	p2pTLSVolumeName     = "p2p-tls"
	p2pTLSMountPath      = "/etc/p2p-tls"
	p2pTrustDomain       = "cluster.local"
	p2pClusterDomain     = "cluster.local"
	// approximateprefix keys state by plugin name. simple.yaml omits name, so it defaults to the type.
	p2pApproxPrefixKey      = "approx-prefix:" + approxprefixconstants.ApproxPrefixCachePluginType
	p2pReceivingLogMarker   = "p2p-syncer: receiving from peer"
	p2pConnectedLogMarker   = "p2p-syncer: peer link connected"
	p2pDrainElapsedMarker   = "Drain window elapsed, stopping ext_proc server"
	p2pTTLExpiredLogMarker  = "p2p-syncer: no message from peer for stateTTL"
	p2pDroppedMessageMarker = "p2p-syncer: dropped a message"
	p2pLastDispatchMetric   = "flow_control_replicas_last_dispatch_timestamp_seconds"
	p2pPeerLinksMetric      = "p2p_syncer_peer_links"
	p2pDropsMetric          = "p2p_syncer_drops_total"
	p2pSentMessagesMetric   = "p2p_syncer_sent_messages_total"
	p2pPrefixSizeMetric     = "prefix_indexer_size"
)

var (
	p2pTrustedCAOnce   sync.Once
	p2pTrustedCA       *p2pTestCA
	p2pUntrustedCAOnce sync.Once
	p2pUntrustedCA     *p2pTestCA
)

var _ = ginkgo.Describe("Multi-EPP p2p-syncer", ginkgo.Ordered, testWrapper(func() {
	var decodePods []string

	ginkgo.BeforeAll(func() {
		createModelServersDecode(p2pDecodeReplicas)
		_, decodePods = k8s.GetModelServerPods(testConfig, podSelector, prefillSelector, decodeSelector, getNamespace())
		gomega.Expect(decodePods).To(gomega.HaveLen(p2pDecodeReplicas))
	})

	ginkgo.It("syncs snapshots and sequenced prefix windows over v2 and evicts state on Leaving before stateTTL", func() {
		ns := getNamespace()
		httpClient := newPodProxyHTTPClient()
		cfg := p2pStandaloneConfig(true)
		router := standalone.Create(cfg, p2pFlowControlConfig(), p2pReplicas, 8000)

		pods := k8s.GetPodNames(testConfig, router.Selector, ns)
		slices.Sort(pods)
		gomega.Expect(pods).To(gomega.HaveLen(p2pReplicas))
		podA, podB := pods[0], pods[1]

		ginkgo.By("Waiting for bidirectional v2 links and sequenced window registration")
		waitForP2PPairReady(ns, router.PoolName, podA, podB, decodePods)
		waitForP2PPairLogs(ns, podA, podB)

		baseA := readP2PMetrics(ns, podA)
		gomega.Expect(metricSum(baseA, p2pLastDispatchMetric, "priority")).To(gomega.Equal(map[string]float64{"0": 0}))
		baseB := readP2PMetrics(ns, podB)
		gomega.Expect(metricSum(baseB, p2pLastDispatchMetric, "priority")).To(gomega.Equal(map[string]float64{"0": 0}))

		waitForPodProxyReady(httpClient, ns, podA)
		prompts := make([]string, p2pPromptCount)
		picked := make([]string, p2pPromptCount)
		ginkgo.By(fmt.Sprintf("Sending %d distinct prompts only to %s", p2pPromptCount, podA))
		for i := range p2pPromptCount {
			prompts[i] = string(mustMarshal(map[string]any{
				"model":      simModelName,
				"prompt":     stallBurstWords(fmt.Sprintf("p2psync%d", i), p2pPromptWords),
				"max_tokens": 1,
			}))
			target := postPodCompletion(httpClient, ns, podA, prompts[i])
			gomega.Expect(target).To(gomega.BeElementOf(decodePods))
			picked[i] = target
		}
		for i := 1; i < p2pPromptCount; i++ {
			gomega.Expect(picked[i]).NotTo(gomega.Equal(picked[i-1]), "expected alternating round-robin picks on %s", podA)
		}

		var wantLastDispatch, sizeA float64
		gomega.Eventually(func(g gomega.Gomega) {
			servedA, err := eppRequestsServed(ns, podA)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(servedA).To(gomega.Equal(p2pPromptCount))
			servedB, err := eppRequestsServed(ns, podB)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(servedB).To(gomega.BeZero())

			famA, err := scrapeP2PMetrics(ns, podA)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			expectHealthyV2Peer(g, podA, famA)
			outcomesA := metricSum(famA, "flow_control_requests_total", "outcome")
			g.Expect(outcomesA[fctypes.QueueOutcomeDispatched.String()]).To(gomega.Equal(float64(p2pPromptCount)))
			lastA := metricSum(famA, p2pLastDispatchMetric, "priority")
			g.Expect(lastA["0"]).To(gomega.BeNumerically(">", 0))
			wantLastDispatch = lastA["0"]
			sizeA = metricSum(famA, p2pPrefixSizeMetric, "plugin_type")[approxprefixconstants.ApproxPrefixCachePluginType]
			g.Expect(sizeA).To(gomega.BeNumerically(">=", float64(p2pPromptCount)))

			famB, err := scrapeP2PMetrics(ns, podB)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			expectHealthyV2Peer(g, podB, famB)
			expectSequencedCaughtUp(g, podB, famB)
			g.Expect(metricSum(famB, "flow_control_requests_total", "outcome")).To(gomega.BeEmpty())
			lastB := metricSum(famB, p2pLastDispatchMetric, "priority")
			g.Expect(lastB).To(gomega.HaveKeyWithValue("0", wantLastDispatch))
			// Flow-control priority-band state uses the priority queue and
			// approx-prefix windows use the bulk queue, so wait for podB's indexer to
			// match podA's before draining podA.
			g.Expect(metricSum(famB, p2pPrefixSizeMetric, "plugin_type")[approxprefixconstants.ApproxPrefixCachePluginType]).
				To(gomega.Equal(sizeA))
		}, p2pSyncTimeout, p2pPollInterval).Should(gomega.Succeed())

		logCtx, cancelLogs := context.WithTimeout(testConfig.Context, readyTimeout)
		defer cancelLogs()
		waitPodALogs := streamContainerLogs(logCtx, ns, podA, eppContainerName)

		ginkgo.By(fmt.Sprintf("Draining %s and verifying pre-TTL Leaving eviction on %s", podA, podB))
		setPodDeletionCost(ns, podA, "-100")
		drainStart := time.Now()
		router.ScaleEPP(1)

		gomega.Eventually(func(g gomega.Gomega) {
			servedB, err := eppRequestsServed(ns, podB)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(servedB).To(gomega.BeZero())

			famB, err := scrapeP2PMetrics(ns, podB)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(metricSum(famB, p2pPeerLinksMetric, "state")).
				To(gomega.Equal(map[string]float64{"connected": 0, "disconnected": 0}))
			g.Expect(metricSum(famB, p2pDropsMetric, "protocol")).
				To(gomega.Equal(map[string]float64{p2pProtocolV1: 0, p2pProtocolV2: 0}))
			g.Expect(metricSum(famB, p2pLastDispatchMetric, "priority")).To(gomega.Equal(map[string]float64{"0": 0}))
		}, p2pEvictTimeout, p2pPollInterval).Should(gomega.Succeed())
		evictElapsed := time.Since(drainStart)
		ginkgo.GinkgoWriter.Printf("Leaving evicted %s state from %s in %s (stateTTL=%s)\n", podA, podB, evictElapsed, p2pStateTTL)

		gomega.Eventually(func() bool {
			_, err := eppPod(ns, podA)
			return apierrors.IsNotFound(err)
		}, podRemovalTimeout, p2pPollInterval).Should(gomega.BeTrue(), "drained pod %s should be removed", podA)

		podALogs, err := waitPodALogs()
		gomega.Expect(err).NotTo(gomega.HaveOccurred())
		gomega.Expect(podALogs).To(gomega.ContainSubstring(p2pDrainElapsedMarker))
		expectNoP2PLogError(podA, podALogs)

		podBLogs := testutils.PodLogs(testConfig, ns, podB)
		gomega.Expect(podBLogs).NotTo(gomega.ContainSubstring(p2pTTLExpiredLogMarker))
		expectNoP2PLogError(podB, podBLogs)

		ginkgo.By(fmt.Sprintf("Replaying the %d prompts to %s in reverse order to verify imported sequenced prefix state", p2pPromptCount, podB))
		waitForPodProxyReady(httpClient, ns, podB)
		// Reverse order inverts the even alternating sequence from max-score-picker's
		// round-robin tie-break when podB's index is empty.
		for i := p2pPromptCount - 1; i >= 0; i-- {
			target := postPodCompletion(httpClient, ns, podB, prompts[i])
			gomega.Expect(target).To(gomega.Equal(picked[i]), "prompt %d routed differently on %s", i, podB)
		}
		famB := readP2PMetrics(ns, podB)
		hitHist := histogramMetric(famB, "prefix_indexer_hit_ratio", "plugin_type", approxprefixconstants.ApproxPrefixCachePluginType)
		gomega.Expect(hitHist).NotTo(gomega.BeNil())
		ginkgo.GinkgoWriter.Printf("Synced %.0f prefix blocks; replay hit_ratio sum=%.2f count=%d\n",
			sizeA, hitHist.GetSampleSum(), hitHist.GetSampleCount())
		gomega.Expect(hitHist.GetSampleCount()).To(gomega.Equal(uint64(p2pPromptCount)))
		gomega.Expect(hitHist.GetSampleSum()).To(gomega.BeNumerically("~", float64(p2pPromptCount), 1e-6))
		gomega.Expect(histogramBucketCount(hitHist, 0)).To(gomega.BeZero())
	})

	ginkgo.It("syncs over TLS using pod DNS SANs and rejects an untrusted server certificate", func() {
		runP2PTLSSpec(decodePods, false, false)
	})

	ginkgo.It("syncs over mTLS using SPIFFE URI SANs and rejects an untrusted peer", func() {
		runP2PTLSSpec(decodePods, true, true)
	})
}))

func runP2PTLSSpec(decodePods []string, mtls, useSPIFFE bool) {
	ns := getNamespace()
	httpClient := newPodProxyHTTPClient()
	podA, podB := eppName+"-a", eppName+"-b"
	ca := trustedTestCA()

	var podTemplate corev1.PodTemplateSpec
	cfg := p2pStandaloneConfig(false)
	cfg.MutateObjects = func(objs []*unstructured.Unstructured) ([]*unstructured.Unstructured, error) {
		return rewriteForP2PTLS(objs, ns, []string{podA, podB}, ca, mtls, useSPIFFE, &podTemplate)
	}
	router := standalone.Create(cfg, p2pFlowControlConfig(), p2pReplicas, 8000)

	waitForP2PPairReady(ns, router.PoolName, podA, podB, decodePods)
	waitForP2PPairLogs(ns, podA, podB)

	waitForPodProxyReady(httpClient, ns, podA)
	body := string(mustMarshal(map[string]any{
		"model":      simModelName,
		"prompt":     stallBurstWords("p2ptls", p2pPromptWords),
		"max_tokens": 1,
	}))
	target := postPodCompletion(httpClient, ns, podA, body)
	gomega.Expect(target).To(gomega.BeElementOf(decodePods))

	firstDispatch := waitForDispatchReplicaSync(ns, podA, podB, 1, 0)
	for _, pod := range []string{podA, podB} {
		logs := testutils.PodLogs(testConfig, ns, pod)
		expectNoP2PLogError(pod, logs)
	}

	ginkgo.By("Starting a peer signed by an untrusted CA and verifying handshake enforcement")
	untrustedPod := eppName + "-untrusted"
	// Give the untrusted peer the trusted CA bundle so it accepts podA and podB
	// as servers. With mtls false its outbound links connect while podA and podB
	// reject its server certificate; with mtls true its outbound links stay
	// disconnected because podA and podB also require a trusted client certificate.
	extra, err := buildTLSPodObjects(ns, untrustedPod, &podTemplate, untrustedTestCA(), ca.certPEM, useSPIFFE)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	resources := &lifecycle.CaseResources{Client: testConfig.K8sClient}
	lifecycle.DeferCaseCleanup(testConfig, keepClusterOnFailure, resources, ns, nil)
	gomega.Expect(resources.Create(testConfig.Context, extra)).To(gomega.Succeed())

	wantUntrustedLinks := map[string]float64{"connected": 2, "disconnected": 0}
	if mtls {
		wantUntrustedLinks = map[string]float64{"connected": 0, "disconnected": 2}
	}
	checkUntrusted := func(g gomega.Gomega) {
		famU, err := scrapeP2PMetrics(ns, untrustedPod)
		g.Expect(err).NotTo(gomega.HaveOccurred())
		g.Expect(metricSum(famU, p2pPeerLinksMetric, "state")).To(gomega.Equal(wantUntrustedLinks))
		sentV2 := metricSum(famU, p2pSentMessagesMetric, "protocol")[p2pProtocolV2]
		if mtls {
			g.Expect(sentV2).To(gomega.BeZero())
		} else {
			g.Expect(sentV2).To(gomega.BeNumerically(">", 0))
		}
		g.Expect(metricSum(famU, p2pLastDispatchMetric, "priority")).To(gomega.Equal(map[string]float64{"0": 0}))
		for _, podName := range []string{podA, podB} {
			fam, err := scrapeP2PMetrics(ns, podName)
			g.Expect(err).NotTo(gomega.HaveOccurred())
			g.Expect(metricSum(fam, p2pPeerLinksMetric, "state")).
				To(gomega.Equal(map[string]float64{"connected": 1, "disconnected": 1}))
		}
	}
	gomega.Eventually(func(g gomega.Gomega) {
		pod, err := eppPod(ns, untrustedPod)
		g.Expect(err).NotTo(gomega.HaveOccurred())
		g.Expect(standalone.ReadyRouterPod(pod)).To(gomega.BeTrue())
		checkUntrusted(g)
	}, readyTimeout, p2pPollInterval).Should(gomega.Succeed())
	// disconnected also holds before the first dial, so hold across several
	// redials to see them fail.
	gomega.Consistently(checkUntrusted, 2*time.Second, p2pPollInterval).Should(gomega.Succeed())

	postPodCompletion(httpClient, ns, podA, body)
	waitForDispatchReplicaSync(ns, podA, podB, 2, firstDispatch)
	checkUntrusted(gomega.Default)
	gomega.Expect(testutils.PodLogs(testConfig, ns, untrustedPod)).NotTo(gomega.ContainSubstring(p2pReceivingLogMarker))
	for _, podName := range []string{podA, podB} {
		logs := testutils.PodLogs(testConfig, ns, podName)
		expectNoP2PLogError(podName, logs)
		if mtls {
			for _, line := range logLinesContaining(logs, p2pReceivingLogMarker) {
				gomega.Expect(line).NotTo(gomega.ContainSubstring(untrustedPod))
			}
		}
	}
}

func p2pStandaloneConfig(drain bool) standalone.Config {
	cfg := standaloneConfig()
	cfg.ProxyMode = standalone.ProxyModeSidecar
	cfg.HAMode = standalone.HAModeAllActive
	cfg.CrossReplica = &standalone.CrossReplica{
		Type: "p2p",
		P2P: &standalone.P2PCrossReplica{
			ProtocolVersion: p2pProtocolV2,
			StateTTL:        p2pStateTTL.String(),
		},
	}
	if drain {
		cfg.EPPDrain = true
		cfg.EPPDrainTimeout = p2pDrainTimeout
		cfg.DeploymentOverrides.TerminationGracePeriodSeconds = ptr.To(p2pDrainGraceSeconds)
	}
	return cfg
}

func p2pFlowControlConfig() string {
	return strings.Replace(simpleConfig, "plugins:\n", "featureGates:\n- flowControl\nplugins:\n", 1)
}

func waitForP2PPairReady(ns, pool, podA, podB string, decodePods []string) {
	ginkgo.GinkgoHelper()
	gomega.Eventually(func(g gomega.Gomega) {
		for _, pod := range []string{podA, podB} {
			fam, err := scrapeP2PMetrics(ns, pod)
			g.Expect(err).NotTo(gomega.HaveOccurred(), pod)
			ready := metricSum(fam, "ready_endpoints", "name")
			g.Expect(ready).To(gomega.HaveKeyWithValue(pool, float64(len(decodePods))), pod)
			expectHealthyV2Peer(g, pod, fam)
			expectSequencedCaughtUp(g, pod, fam)
		}
	}, p2pSyncTimeout, p2pPollInterval).Should(gomega.Succeed())
}

func waitForP2PPairLogs(ns, podA, podB string) {
	ginkgo.GinkgoHelper()
	pairs := [][2]string{{podA, podB}, {podB, podA}}
	gomega.Eventually(func(g gomega.Gomega) {
		for _, pair := range pairs {
			logs := testutils.PodLogs(testConfig, ns, pair[0])
			g.Expect(logLinesContaining(logs, p2pReceivingLogMarker)).
				To(gomega.ContainElement(gomega.ContainSubstring(pair[1])), "%s did not log receiving from %s", pair[0], pair[1])
			g.Expect(logLinesContaining(logs, p2pConnectedLogMarker)).
				To(gomega.ContainElement(gomega.And(
					gomega.ContainSubstring(pair[1]),
					gomega.ContainSubstring(p2pProtocolV2),
				)), "%s did not log v2 connect to %s", pair[0], pair[1])
		}
	}, p2pSyncTimeout, p2pPollInterval).Should(gomega.Succeed())
}

func waitForDispatchReplicaSync(ns, podA, podB string, wantCount int, after float64) float64 {
	ginkgo.GinkgoHelper()
	var synced float64
	gomega.Eventually(func(g gomega.Gomega) {
		servedA, err := eppRequestsServed(ns, podA)
		g.Expect(err).NotTo(gomega.HaveOccurred())
		g.Expect(servedA).To(gomega.Equal(wantCount))
		servedB, err := eppRequestsServed(ns, podB)
		g.Expect(err).NotTo(gomega.HaveOccurred())
		g.Expect(servedB).To(gomega.BeZero())

		famA, err := scrapeP2PMetrics(ns, podA)
		g.Expect(err).NotTo(gomega.HaveOccurred())
		g.Expect(metricSum(famA, p2pDropsMetric, "protocol")).
			To(gomega.Equal(map[string]float64{p2pProtocolV1: 0, p2pProtocolV2: 0}), podA)
		lastA := metricSum(famA, p2pLastDispatchMetric, "priority")["0"]
		g.Expect(lastA).To(gomega.BeNumerically(">", after))

		famB, err := scrapeP2PMetrics(ns, podB)
		g.Expect(err).NotTo(gomega.HaveOccurred())
		g.Expect(metricSum(famB, p2pDropsMetric, "protocol")).
			To(gomega.Equal(map[string]float64{p2pProtocolV1: 0, p2pProtocolV2: 0}), podB)
		g.Expect(metricSum(famB, p2pLastDispatchMetric, "priority")).To(gomega.HaveKeyWithValue("0", lastA))
		synced = lastA
	}, p2pSyncTimeout, p2pPollInterval).Should(gomega.Succeed())
	return synced
}

func expectHealthyV2Peer(g gomega.Gomega, pod string, families map[string]*dto.MetricFamily) {
	g.Expect(metricSum(families, p2pPeerLinksMetric, "state")).
		To(gomega.Equal(map[string]float64{"connected": 1, "disconnected": 0}), pod)
	g.Expect(metricSum(families, p2pDropsMetric, "protocol")).
		To(gomega.Equal(map[string]float64{p2pProtocolV1: 0, p2pProtocolV2: 0}), pod)
	for _, name := range []string{p2pSentMessagesMetric, "p2p_syncer_sent_bytes_total"} {
		values := metricSum(families, name, "protocol")
		g.Expect(values).To(gomega.HaveKeyWithValue(p2pProtocolV2, gomega.BeNumerically(">", 0)), "%s: %s", pod, name)
		g.Expect(values).To(gomega.HaveKeyWithValue(p2pProtocolV1, gomega.BeZero()), "%s: %s", pod, name)
	}
}

func expectSequencedCaughtUp(g gomega.Gomega, pod string, families map[string]*dto.MetricFamily) {
	for _, name := range []string{
		"p2p_syncer_sequenced_lagging_windows",
		"p2p_syncer_sequenced_max_generation_lag",
		"p2p_syncer_sequenced_active_repairs",
	} {
		values := metricSum(families, name, "state_key")
		g.Expect(values).To(gomega.HaveKeyWithValue(p2pApproxPrefixKey, gomega.BeZero()), "%s: %s", pod, name)
	}
}

func readP2PMetrics(ns, pod string) map[string]*dto.MetricFamily {
	ginkgo.GinkgoHelper()
	families, err := scrapeP2PMetrics(ns, pod)
	gomega.Expect(err).NotTo(gomega.HaveOccurred(), pod)
	return families
}

func scrapeP2PMetrics(ns, pod string) (map[string]*dto.MetricFamily, error) {
	ctx, cancel := context.WithTimeout(testConfig.Context, 10*time.Second)
	defer cancel()
	data, err := testConfig.KubeCli.CoreV1().Pods(ns).
		ProxyGet("http", pod, strconv.Itoa(standalone.EPPMetricsPort), "/metrics", nil).
		DoRaw(ctx)
	if err != nil {
		return nil, err
	}
	parser := expfmt.NewTextParser(model.LegacyValidation)
	return parser.TextToMetricFamilies(bytes.NewReader(data))
}

func metricFamily(families map[string]*dto.MetricFamily, name string) *dto.MetricFamily {
	return families[metricsutil.LLMDRouterEndpointPickerSubsystem+"_"+name]
}

func metricSum(families map[string]*dto.MetricFamily, name, label string) map[string]float64 {
	values := map[string]float64{}
	for _, m := range metricFamily(families, name).GetMetric() {
		for _, l := range m.GetLabel() {
			if l.GetName() == label {
				values[l.GetValue()] += m.GetGauge().GetValue() + m.GetCounter().GetValue()
			}
		}
	}
	return values
}

func histogramMetric(families map[string]*dto.MetricFamily, name, label, want string) *dto.Histogram {
	for _, m := range metricFamily(families, name).GetMetric() {
		for _, l := range m.GetLabel() {
			if l.GetName() == label && l.GetValue() == want {
				return m.GetHistogram()
			}
		}
	}
	return nil
}

func histogramBucketCount(hist *dto.Histogram, upperBound float64) uint64 {
	ginkgo.GinkgoHelper()
	for _, b := range hist.GetBucket() {
		if b.GetUpperBound() == upperBound {
			return b.GetCumulativeCount()
		}
	}
	ginkgo.Fail(fmt.Sprintf("histogram missing le=%g bucket", upperBound))
	return 0
}

func newPodProxyHTTPClient() *http.Client {
	ginkgo.GinkgoHelper()
	httpClient, err := rest.HTTPClientFor(testConfig.RestConfig)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	cloned := *httpClient
	cloned.Timeout = 15 * time.Second
	return &cloned
}

func podProxyURL(ns, pod, path string) string {
	host := strings.TrimRight(testConfig.RestConfig.Host, "/")
	return fmt.Sprintf("%s/api/v1/namespaces/%s/pods/http:%s:%d/proxy%s", host, ns, pod, standalone.ProxyHTTPPort, path)
}

func waitForPodProxyReady(httpClient *http.Client, ns, pod string) {
	ginkgo.GinkgoHelper()
	target := podProxyURL(ns, pod, reqcommon.PathModels)
	gomega.Eventually(func(g gomega.Gomega) {
		req, err := http.NewRequestWithContext(testConfig.Context, http.MethodGet, target, nil)
		g.Expect(err).NotTo(gomega.HaveOccurred())
		resp, err := httpClient.Do(req) //#nosec G704 -- target is built from the test cluster RestConfig and Pod name
		g.Expect(err).NotTo(gomega.HaveOccurred())
		defer func() { _ = resp.Body.Close() }()
		body, err := io.ReadAll(resp.Body)
		g.Expect(err).NotTo(gomega.HaveOccurred())
		g.Expect(resp.StatusCode).To(gomega.Equal(http.StatusOK), "pod %s %s: %s", pod, reqcommon.PathModels, string(body))
	}, readyTimeout, time.Second).Should(gomega.Succeed(), "sidecar proxy on %s did not respond", pod)
}

func postPodCompletion(httpClient *http.Client, ns, pod, body string) string {
	ginkgo.GinkgoHelper()
	req, err := http.NewRequestWithContext(testConfig.Context, http.MethodPost,
		podProxyURL(ns, pod, reqcommon.PathCompletions), strings.NewReader(body))
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	req.Header.Set("Content-Type", "application/json")
	resp, err := httpClient.Do(req) //#nosec G704 -- URL is built from the test cluster RestConfig and Pod name
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	defer func() { _ = resp.Body.Close() }()
	raw, err := io.ReadAll(resp.Body)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	gomega.Expect(resp.StatusCode).To(gomega.Equal(http.StatusOK), "pod %s returned %d: %s", pod, resp.StatusCode, string(raw))
	return resp.Header.Get("x-inference-pod")
}

func setPodDeletionCost(ns, podName, cost string) {
	ginkgo.GinkgoHelper()
	pod, err := eppPod(ns, podName)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	patch := client.MergeFrom(pod.DeepCopy())
	if pod.Annotations == nil {
		pod.Annotations = map[string]string{}
	}
	pod.Annotations[corev1.PodDeletionCost] = cost
	gomega.Expect(testConfig.K8sClient.Patch(testConfig.Context, pod, patch)).To(gomega.Succeed())
}

func streamContainerLogs(ctx context.Context, ns, pod, container string) func() (string, error) {
	ginkgo.GinkgoHelper()
	var (
		buf     bytes.Buffer
		readErr error
		done    = make(chan struct{})
	)
	stream, err := testConfig.KubeCli.CoreV1().Pods(ns).GetLogs(pod, &corev1.PodLogOptions{
		Container: container,
		Follow:    true,
	}).Stream(ctx)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	go func() {
		defer close(done)
		_, copyErr := io.Copy(&buf, stream)
		closeErr := stream.Close()
		readErr = errors.Join(copyErr, closeErr)
	}()
	return func() (string, error) {
		<-done
		return buf.String(), readErr
	}
}

func expectNoP2PLogError(pod, logs string) {
	ginkgo.GinkgoHelper()
	gomega.Expect(testutils.P2PLogError(logs)).To(gomega.BeEmpty(), "unexpected error in %s logs", pod)
	// v2 coalesces snapshots per key and endpoint, so a send-queue drop is unexpected here.
	gomega.Expect(logLinesContaining(logs, p2pDroppedMessageMarker)).To(gomega.BeEmpty(), "unexpected drop in %s logs", pod)
}

func rewriteForP2PTLS(
	objs []*unstructured.Unstructured,
	ns string,
	podNames []string,
	ca *p2pTestCA,
	mtls, useSPIFFE bool,
	savedTemplate *corev1.PodTemplateSpec,
) ([]*unstructured.Unstructured, error) {
	out := make([]*unstructured.Unstructured, 0, len(objs)+2*len(podNames))
	var template *corev1.PodTemplateSpec
	var updatedConfig bool
	for _, obj := range objs {
		switch {
		case obj.GetKind() == "ConfigMap" && obj.GetName() == eppName:
			if err := injectP2PTLSConfig(obj, mtls, useSPIFFE); err != nil {
				return nil, err
			}
			updatedConfig = true
			out = append(out, obj)
		case obj.GetKind() == testutils.KindDeployment && obj.GetName() == eppName:
			var deploy appsv1.Deployment
			if err := runtime.DefaultUnstructuredConverter.FromUnstructured(obj.Object, &deploy); err != nil {
				return nil, err
			}
			template = deploy.Spec.Template.DeepCopy()
		default:
			out = append(out, obj)
		}
	}
	if !updatedConfig || template == nil {
		return nil, fmt.Errorf("expected ConfigMap/%s and Deployment/%s in rendered chart", eppName, eppName)
	}
	if savedTemplate != nil {
		*savedTemplate = *template.DeepCopy()
	}
	for _, podName := range podNames {
		pair, err := buildTLSPodObjects(ns, podName, template, ca, ca.certPEM, useSPIFFE)
		if err != nil {
			return nil, err
		}
		out = append(out, pair...)
	}
	return out, nil
}

func injectP2PTLSConfig(cm *unstructured.Unstructured, mtls, useSPIFFE bool) error {
	raw, found, err := unstructured.NestedString(cm.Object, "data", "epp-config.yaml")
	if err != nil || !found {
		return fmt.Errorf("read epp-config.yaml from %s: found=%v err=%w", cm.GetName(), found, err)
	}
	var doc map[string]any
	if err := yaml.Unmarshal([]byte(raw), &doc); err != nil {
		return err
	}
	plugins, _ := doc["plugins"].([]any)
	tlsCfg := map[string]any{
		"certPath":   p2pTLSMountPath + "/tls.crt",
		"keyPath":    p2pTLSMountPath + "/tls.key",
		"caCertPath": p2pTLSMountPath + "/ca.crt",
		"mtls":       mtls,
	}
	if useSPIFFE {
		tlsCfg["spiffeTrustDomain"] = p2pTrustDomain
	} else {
		tlsCfg["clusterDomain"] = p2pClusterDomain
	}
	patched := false
	for _, item := range plugins {
		entry, ok := item.(map[string]any)
		if !ok || entry["type"] != p2p.P2PSyncerType {
			continue
		}
		params, _ := entry["parameters"].(map[string]any)
		if params == nil {
			params = map[string]any{}
			entry["parameters"] = params
		}
		params["tls"] = tlsCfg
		patched = true
	}
	if !patched {
		return fmt.Errorf("%s plugin not found in epp-config.yaml", p2p.P2PSyncerType)
	}
	encoded, err := yaml.Marshal(doc)
	if err != nil {
		return err
	}
	return unstructured.SetNestedField(cm.Object, string(encoded), "data", "epp-config.yaml")
}

func buildTLSPodObjects(ns, podName string, template *corev1.PodTemplateSpec, signer *p2pTestCA, caPEM []byte, useSPIFFE bool) ([]*unstructured.Unstructured, error) {
	certPEM, keyPEM, err := signer.issuePodCert(ns, podName, useSPIFFE)
	if err != nil {
		return nil, err
	}
	secretName := podName + "-tls"
	secret := &corev1.Secret{
		TypeMeta:   metav1.TypeMeta{APIVersion: "v1", Kind: "Secret"},
		ObjectMeta: metav1.ObjectMeta{Name: secretName, Namespace: ns},
		Data: map[string][]byte{
			"ca.crt":  caPEM,
			"tls.crt": certPEM,
			"tls.key": keyPEM,
		},
	}
	pod := &corev1.Pod{
		TypeMeta:   metav1.TypeMeta{APIVersion: "v1", Kind: "Pod"},
		ObjectMeta: *template.ObjectMeta.DeepCopy(),
		Spec:       *template.Spec.DeepCopy(),
	}
	pod.Name = podName
	pod.Namespace = ns
	// Leave DefaultMode unset (0644) so the nonroot distroless EPP user can read the mounted files.
	pod.Spec.Volumes = append(pod.Spec.Volumes, corev1.Volume{
		Name:         p2pTLSVolumeName,
		VolumeSource: corev1.VolumeSource{Secret: &corev1.SecretVolumeSource{SecretName: secretName}},
	})
	mounted := false
	for i := range pod.Spec.Containers {
		if pod.Spec.Containers[i].Name != eppContainerName {
			continue
		}
		pod.Spec.Containers[i].VolumeMounts = append(pod.Spec.Containers[i].VolumeMounts, corev1.VolumeMount{
			Name:      p2pTLSVolumeName,
			MountPath: p2pTLSMountPath,
			ReadOnly:  true,
		})
		mounted = true
	}
	if !mounted {
		return nil, fmt.Errorf("container %q not found in EPP pod template", eppContainerName)
	}
	secretObj, err := runtime.DefaultUnstructuredConverter.ToUnstructured(secret)
	if err != nil {
		return nil, err
	}
	podObj, err := runtime.DefaultUnstructuredConverter.ToUnstructured(pod)
	if err != nil {
		return nil, err
	}
	return []*unstructured.Unstructured{{Object: secretObj}, {Object: podObj}}, nil
}

type p2pTestCA struct {
	cert       *x509.Certificate
	key        *ecdsa.PrivateKey
	certPEM    []byte
	nextSerial atomic.Int64
}

func trustedTestCA() *p2pTestCA {
	p2pTrustedCAOnce.Do(func() { p2pTrustedCA = mustNewP2PTestCA("p2p-e2e-ca") })
	return p2pTrustedCA
}

func untrustedTestCA() *p2pTestCA {
	p2pUntrustedCAOnce.Do(func() { p2pUntrustedCA = mustNewP2PTestCA("p2p-e2e-untrusted-ca") })
	return p2pUntrustedCA
}

func mustNewP2PTestCA(commonName string) *p2pTestCA {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	now := time.Now().Add(-time.Minute)
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: commonName},
		NotBefore:             now,
		NotAfter:              now.Add(24 * time.Hour),
		IsCA:                  true,
		BasicConstraintsValid: true,
		KeyUsage:              x509.KeyUsageCertSign | x509.KeyUsageCRLSign | x509.KeyUsageDigitalSignature,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	cert, err := x509.ParseCertificate(der)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	ca := &p2pTestCA{
		cert:    cert,
		key:     key,
		certPEM: pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
	}
	ca.nextSerial.Store(1)
	return ca
}

func (ca *p2pTestCA) issuePodCert(ns, podName string, useSPIFFE bool) ([]byte, []byte, error) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, nil, err
	}
	now := time.Now().Add(-time.Minute)
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(ca.nextSerial.Add(1)),
		Subject:               pkix.Name{CommonName: podName},
		NotBefore:             now,
		NotAfter:              now.Add(2 * time.Hour),
		BasicConstraintsValid: true,
		KeyUsage:              x509.KeyUsageDigitalSignature,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
	}
	if useSPIFFE {
		tmpl.URIs = []*url.URL{{
			Scheme: "spiffe",
			Host:   p2pTrustDomain,
			Path:   fmt.Sprintf("/ns/%s/pod/%s", ns, podName),
		}}
	} else {
		tmpl.DNSNames = []string{fmt.Sprintf("%s.%s.pod.%s", podName, ns, p2pClusterDomain)}
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, ca.cert, &key.PublicKey, ca.key)
	if err != nil {
		return nil, nil, err
	}
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		return nil, nil, err
	}
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
		pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER}), nil
}
