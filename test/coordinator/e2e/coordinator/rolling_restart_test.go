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
	"errors"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/google/uuid"
	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	apilabels "k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/yaml"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/test/coordinator/e2e/internal/e2eutil"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// The rolling restart spec runs two active replicas of the component that picks
// endpoints: two cmd/router pods with E2E_GATEWAY=router, or two EPP pods behind
// the gateway otherwise. The workers run two rollout revisions at once, so the
// disaggregatedset-rollout-screener makes a revision decision for every
// request, and a request with two images sends two parallel encode calls that
// must land on one revision. The spec restarts the replicas one at a time under
// steady traffic and checks the outcome of every request.
//
// The two topologies share state differently, as #5098 section 7.4 and the
// screener README require:
//   - cmd/router: p2p-syncer with k8s-peer-discovery, and
//     revisionGating.localCoordination, because every call of one request
//     reaches the router process that took the client request.
//   - EPP behind the gateway: redis-syncer, because parallel encode calls of
//     one request can reach different EPP replicas and need the atomic GetOrSet
//     that p2p-syncer does not offer. The gateway reaches both replicas
//     through the suite's ClusterIP EPP Service.
//
// Both topologies enable the flowControl feature gate and share its demand
// across replicas through the same syncer.
const (
	haReplicas = 2

	// logStallTimeout is how long a stream of a followed log may deliver
	// nothing, once it has delivered data, before the capture reads it again.
	logStallTimeout = 3 * time.Second

	// revisionLabelKey is the screener's default revisionLabelKey.
	revisionLabelKey = disaggregatedsetrollout.DefaultRevisionLabel

	p2pPort = 9005

	redisName  = "e2e-redis"
	redisImage = "docker.io/library/redis:7.4-alpine"

	// The pods drain the way the charts configure them, with shorter windows:
	// a preStop sleep lets endpoint removal reach kube-proxy and the gateway,
	// then the server drains and shuts down. The grace period exceeds the sum.
	haPreStopSeconds     = 5
	haDrainTimeout       = "5s"
	haShutdownTimeout    = "10s"
	haGracePeriodSeconds = int64(30)

	haTrafficClients  = 4
	haTrafficWarmup   = 10 * time.Second
	haTrafficCooldown = 15 * time.Second

	// The overload stage runs overloadClients clients for overloadDuration, each
	// asking for overloadTokens tokens with a flow-control queue TTL of
	// overloadTTL, so excess requests wait in the queue and then shed as 429.
	overloadClients    = 48
	overloadDuration   = 15 * time.Second
	overloadTokens     = 100
	overloadTTL        = "1s"
	haRolloutTimeout   = 5 * time.Minute
	haRestartedAtLabel = "kubectl.kubernetes.io/restartedAt"
)

// workerRevisions are the two rollout revisions the workers run during the
// spec. Each revision has one encode, one prefill, and one decode pod.
var workerRevisions = []string{"rev-a", "rev-b"}

var _ = ginkgo.Describe("Coordinator pipeline - two active replicas", func() {
	ginkgo.When("both replicas restart one at a time under traffic", ginkgo.Ordered, testWrapper(func() {
		ginkgo.It("serves every request, keeps each request on one revision, sheds overload with 429, and rejoins both replicas", func() {
			if threeEPP {
				ginkgo.Skip("the rolling restart spec runs on the single-EPP topology")
			}
			if gatewayKind == gatewayRouter && k8sContext != "" {
				// A port-forward binds to one router pod, which the restart
				// replaces, so the router lane needs the kind NodePort.
				ginkgo.Skip("the router rolling restart needs the suite-owned kind cluster")
			}
			nsName := getNamespace()
			deployHAPipeline(nsName)

			name := haDeploymentName()
			before := getPodNames(map[string]string{"app": name})
			gomega.Expect(before).To(gomega.HaveLen(haReplicas), "replicas of %s before the restart", name)

			// The log streams outlive the traffic, so the lines of the last
			// requests still arrive after the loop stops. The deferred calls
			// run before testWrapper's AfterEach deletes the workload: the
			// traffic stops first, then the log goroutines, and the spec
			// waits for both, so no goroutine outlives it.
			logCtx, stopLogs := context.WithCancel(context.Background())
			workerLogs := newPodLogCapture()
			replicaLogs := newPodLogCapture()
			defer func() {
				stopLogs()
				workerLogs.wait()
				replicaLogs.wait()
			}()
			captureWorkerLogs(logCtx, workerLogs, nsName)
			container := "epp"
			if gatewayKind == gatewayRouter {
				container = gatewayRouter
			}
			captureReplicaLogs(logCtx, replicaLogs, nsName, name, container)

			ctx, cancel := context.WithCancel(context.Background())
			traffic := &haTraffic{}
			var wg sync.WaitGroup
			for i := range haTrafficClients {
				wg.Add(1)
				go func() {
					defer ginkgo.GinkgoRecover()
					defer wg.Done()
					traffic.run(ctx, i)
				}()
			}
			stopTraffic := sync.OnceFunc(func() {
				cancel()
				wg.Wait()
			})
			defer stopTraffic()

			time.Sleep(haTrafficWarmup)
			ginkgo.By("Restarting " + name + " one replica at a time")
			restartStart := time.Now()
			restartDeployment(nsName, name)
			waitForRollout(nsName, name, before)
			restartEnd := time.Now()
			time.Sleep(haTrafficCooldown)
			stopTraffic()

			after := getPodNames(map[string]string{"app": name})
			results := traffic.snapshot()
			report := summarizeHATraffic(results, restartStart, restartEnd)
			ginkgo.AddReportEntry("rolling restart ("+gatewayKind+")", report.String())
			ginkgo.GinkgoWriter.Println(report.String())

			ginkgo.By("Verifying every request succeeded")
			gomega.Expect(report.total).To(gomega.BeNumerically(">", 0), "the traffic loop sent no request")
			gomega.Expect(report.during).To(gomega.BeNumerically(">", 0), "no request started during the restart")
			gomega.Expect(report.failures).To(gomega.BeEmpty(),
				"requests failed during the rolling restart:\n%s", report.String())

			ginkgo.By("Verifying each request reached workers of one revision")
			gomega.Eventually(func() error {
				return checkOneRevisionPerRequest(workerLogs.workers(), results)
			}, 20*time.Second, time.Second).Should(gomega.Succeed())

			ginkgo.By("Overloading the two replicas")
			overload := runOverload()
			ginkgo.AddReportEntry("overload ("+gatewayKind+")", overload.String())
			ginkgo.GinkgoWriter.Println(overload.String())
			for _, pod := range after {
				ginkgo.GinkgoWriter.Printf("flow control outcomes of %s: %s\n", pod, flowControlOutcomes(nsName, pod))
			}
			gomega.Expect(overload.byStatus[strconv.Itoa(http.StatusOK)]).To(gomega.BeNumerically(">", 0),
				"no request was served under overload:\n%s", overload.String())
			gomega.Expect(overload.byStatus[strconv.Itoa(http.StatusTooManyRequests)]).To(gomega.BeNumerically(">", 0),
				"flow control shed no request under overload:\n%s", overload.String())
			gomega.Expect(overload.failures).To(gomega.BeEmpty(),
				"under overload a request failed other than with 429:\n%s", overload.String())

			gomega.Expect(after).To(gomega.HaveLen(haReplicas))
			for _, pod := range after {
				gomega.Expect(before).NotTo(gomega.ContainElement(pod), "pod %s was not replaced", pod)
			}
			if gatewayKind != gatewayRouter {
				// Envoy holds a few long-lived gRPC connections to the EPP
				// ClusterIP Service, and kube-proxy balances connections, not
				// calls, so one replacement EPP can get every call. #6065 asks
				// the serve and rejoin checks of cmd/router only; the split is
				// reported for the comparison.
				ginkgo.GinkgoWriter.Printf("calls handled per replacement EPP: %s\n",
					replicaShares(replicaLogs, after, results, restartEnd))
				return
			}
			ginkgo.By("Verifying each replacement router serves requests")
			gomega.Eventually(func() error {
				return checkReplicasServed(replicaLogs, after, results, restartEnd)
			}, 20*time.Second, time.Second).Should(gomega.Succeed())

			ginkgo.By("Verifying each replacement router receives state from its peer")
			gomega.Eventually(func() error {
				return checkPeersRejoined(replicaLogs, after)
			}, 30*time.Second, time.Second).Should(gomega.Succeed())
		})
	}))
})

// haDeploymentName returns the Deployment the spec restarts.
func haDeploymentName() string {
	if gatewayKind == gatewayRouter {
		return gatewayRouter
	}
	return eppName
}

// deployHAPipeline deploys the workers of both revisions and two replicas of
// the router, or of the EPP with Redis and one coordinator, and waits until a
// request can reach each phase.
func deployHAPipeline(nsName string) {
	createInferencePool(nsName, true, "")
	expectPoolExists()

	var workloads []string
	for _, rev := range workerRevisions {
		workloads = append(workloads, createRevisionModelServers(nsName, rev)...)
	}
	if gatewayKind == gatewayRouter {
		workloads = append(workloads, createHARouter(nsName)...)
	} else {
		workloads = append(workloads, createRedis(nsName)...)
		workloads = append(workloads, createHAEndPointPicker(nsName)...)
		workloads = append(workloads, createCoordinator(nsName, coordinatorConfigNIXL)...)
	}
	podsInDeploymentsReady(nsName, workloads)
	waitForCoordinatorReady()

	for _, role := range []string{bylabel.RoleEncode, bylabel.RolePrefill, bylabel.RoleDecode} {
		for _, rev := range workerRevisions {
			pods := getPodNames(map[string]string{bylabel.RoleLabel: role, revisionLabelKey: rev})
			gomega.Expect(pods).To(gomega.HaveLen(1), "%s pods of revision %s", role, rev)
		}
	}
	waitForReplicasDiscoverWorkers(nsName, haDeploymentName())
}

// waitForReplicasDiscoverWorkers waits until each replica's /v1/endpoints lists
// the six workers of both revisions. waitForWorkerRoles expects one replica.
func waitForReplicasDiscoverWorkers(nsName, name string) {
	ginkgo.By("Waiting for each replica of " + name + " to discover the workers of both revisions")
	pods := testConfig.KubeCli.CoreV1().Pods(nsName)
	gomega.Eventually(func() error {
		ctx, cancel := context.WithTimeout(testConfig.Context, 5*time.Second)
		defer cancel()
		list, err := pods.List(ctx, metav1.ListOptions{LabelSelector: "app=" + name})
		if err != nil {
			return err
		}
		active := 0
		for _, pod := range list.Items {
			if pod.DeletionTimestamp != nil {
				continue
			}
			active++
			data, err := fetchEndpoints(ctx, pod.Name)
			if err != nil {
				return fmt.Errorf("listing endpoints for %s: %w", pod.Name, err)
			}
			var snapshot endpointSnapshot
			if err := json.Unmarshal(data, &snapshot); err != nil {
				return fmt.Errorf("%s: %w", pod.Name, err)
			}
			seen := map[string]bool{}
			for _, ep := range snapshot.Endpoints {
				seen[ep.Labels[bylabel.RoleLabel]+"/"+ep.Labels[revisionLabelKey]] = true
			}
			for _, role := range []string{bylabel.RoleEncode, bylabel.RolePrefill, bylabel.RoleDecode} {
				for _, rev := range workerRevisions {
					if !seen[role+"/"+rev] {
						return fmt.Errorf("%s lists no %s endpoint of revision %s", pod.Name, role, rev)
					}
				}
			}
		}
		if active != haReplicas {
			return fmt.Errorf("waiting for %d active %s pods, found %d", haReplicas, name, active)
		}
		return nil
	}, readyTimeout, defaultInterval).Should(gomega.Succeed())
}

// createRevisionModelServers deploys one encode, one prefill, and one decode
// worker of the rollout revision rev. Each Deployment gets the revision in its
// name, selector, and pod labels, so the two revisions run side by side. The
// workers log their HTTP requests, which carry the client's X-Request-Id, so
// verifyOneRevisionPerRequest can see which revision served each call.
func createRevisionModelServers(nsName, rev string) []string {
	subs := allSubstitutions(nsName)
	subs["${VLLM_EXTRA_ARGS_E}"] = decodeArgsLogHTTP
	subs["${VLLM_EXTRA_ARGS_P}"] = decodeArgsLogHTTP
	// Two sequences per decode worker and 10ms per token: the restart traffic
	// stays below the batch, and the overload stage queues on the workers.
	subs["${VLLM_EXTRA_ARGS_D}"] = testutils.VLLMExtraArgs("--max-model-len=131072", testutils.VLLMStrictArg,
		"--log-http", "--max-num-seqs=2", "--inter-token-latency=10ms")

	docs := e2eutil.RunKustomize(epdPoolsKustomizeDir)
	docs = e2eutil.SubstituteMany(docs, subs)
	docs = e2eutil.RemoveEmptyArgs(docs)
	docs = e2eutil.RemoveEmptyLabels(docs)

	out := make([]string, 0, len(docs))
	for _, doc := range docs {
		var deployment appsv1.Deployment
		gomega.Expect(yaml.Unmarshal([]byte(doc), &deployment)).To(gomega.Succeed())
		gomega.Expect(deployment.Kind).To(gomega.Equal("Deployment"),
			"the coordinator-epd environment renders only Deployments")
		deployment.Name += "-" + rev
		deployment.Spec.Selector.MatchLabels[revisionLabelKey] = rev
		deployment.Spec.Template.Labels[revisionLabelKey] = rev
		out = append(out, mustMarshalYAML(&deployment))
	}
	return createTracked(nsName, out, &specWorkload)
}

// createHARouter deploys two cmd/router replicas with p2p-syncer and
// localCoordination, and the drain settings of the llm-d-router-linked chart.
func createHARouter(nsName string) []string {
	routerYAML := e2eutil.SubstituteMany([]string{haRouterConfig()}, map[string]string{
		"${NAMESPACE}":        nsName,
		"${RENDER_NAMESPACE}": baseNsName,
		"${VLLM_RENDER_PORT}": vllmRenderPort,
	})[0]
	eppYAML := e2eutil.SubstituteMany([]string{haEPPConfig(routerEPPConfig, true)}, map[string]string{
		"${NAMESPACE}": nsName,
	})[0]
	cm := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: "router-config", Namespace: nsName},
		Data:       map[string]string{"router.yaml": routerYAML, "epp-config.yaml": eppYAML},
	}
	gomega.Expect(testConfig.K8sClient.Create(testConfig.Context, cm)).To(gomega.Succeed(), "creating router ConfigMap")
	specWorkload = append(specWorkload, "ConfigMap/router-config")

	docs := e2eutil.FilterKinds(testutils.ReadYaml(routerManifest), "Service")
	docs = e2eutil.SubstituteMany(docs, map[string]string{"${ROUTER_IMAGE}": routerImage})
	gomega.Expect(docs).To(gomega.HaveLen(1))
	var deployment appsv1.Deployment
	gomega.Expect(yaml.Unmarshal([]byte(docs[0]), &deployment)).To(gomega.Succeed())
	makeHighlyAvailable(&deployment, corev1.ContainerPort{Name: "p2p", ContainerPort: p2pPort})
	return createHAOwned(nsName, mustMarshalYAML(&deployment))
}

// haRouterConfig is the router config of the spec: the coordinator pipeline of
// coordinatorConfigNIXL with a drain window, so a terminating router finishes
// its requests while Service endpoint removal reaches the client.
func haRouterConfig() string {
	// VERBOSE still logs each "Request handled" record and the p2p-syncer
	// peer events; TRACE would rotate them out of the kubelet log file.
	cfg := mustReplace(routerConfigFor(coordinatorConfigNIXL), "log_level: 5\n", "log_level: 3\n")
	// The syncer, peer discovery and rollout screener have Alpha stability.
	cfg = mustReplace(cfg, "epp:\n", "epp:\n  allow_experimental_plugins: true\n")
	_, fastDrain, found := strings.Cut(cfg, "  # Recreated per spec")
	gomega.Expect(found).To(gomega.BeTrue(), "the base config no longer explains its fast drain")
	fastDrain, _, found = strings.Cut(fastDrain, "  shutdown_timeout: 1s\n")
	gomega.Expect(found).To(gomega.BeTrue(), "the base config no longer sets shutdown_timeout: 1s")
	return mustReplace(cfg, "  # Recreated per spec"+fastDrain+"  shutdown_timeout: 1s\n",
		"  drain_timeout: "+haDrainTimeout+"\n  shutdown_timeout: "+haShutdownTimeout+"\n")
}

// createHAEndPointPicker deploys two EPP replicas with redis-syncer behind the
// gateway.
func createHAEndPointPicker(nsName string) []string {
	createEPPConfigMap(nsName, "epp-config", haEPPConfig(eppConfig, false))
	specWorkload = append(specWorkload, "ConfigMap/epp-config")

	subs := eppSubstitutionsFor(nsName, eppName, poolNameBase)
	docs := e2eutil.SubstituteMany(testutils.ReadYaml(eppManifest), subs)
	docs = addEPPArgs(docs)
	gomega.Expect(docs).To(gomega.HaveLen(1))
	var deployment appsv1.Deployment
	gomega.Expect(yaml.Unmarshal([]byte(docs[0]), &deployment)).To(gomega.Succeed())
	args := deployment.Spec.Template.Spec.Containers[0].Args
	i := slices.Index(args, "--v")
	gomega.Expect(i).To(gomega.BeNumerically(">=", 0), "the EPP manifest no longer sets --v")
	// VERBOSE still logs each "Request handled" record, as in haRouterConfig.
	args[i+1] = "3"
	// The workers log each HTTP call in full, metrics responses included. The
	// EPP default scrapes each worker every 50ms, which makes the kubelet rotate
	// a worker log every few seconds and the log capture lose lines across the
	// rotation. 250ms matches the router lane, see routerEPPBlock.
	args = append(args, "--drain-timeout="+haDrainTimeout, "--refresh-metrics-interval=250ms")
	deployment.Spec.Template.Spec.Containers[0].Args = args
	makeHighlyAvailable(&deployment)
	return createHAOwned(nsName, mustMarshalYAML(&deployment))
}

// makeHighlyAvailable sets the replica count, a surge-only rolling update, the
// Downward API variables that k8s-peer-discovery reads, a preStop sleep, and a
// grace period that covers the drain.
func makeHighlyAvailable(deployment *appsv1.Deployment, ports ...corev1.ContainerPort) {
	deployment.Spec.Replicas = ptr.To(int32(haReplicas))
	deployment.Spec.Strategy = appsv1.DeploymentStrategy{
		Type: appsv1.RollingUpdateDeploymentStrategyType,
		RollingUpdate: &appsv1.RollingUpdateDeployment{
			MaxUnavailable: ptr.To(intstr.FromInt32(0)),
			MaxSurge:       ptr.To(intstr.FromInt32(1)),
		},
	}
	spec := &deployment.Spec.Template.Spec
	spec.TerminationGracePeriodSeconds = ptr.To(haGracePeriodSeconds)
	container := &spec.Containers[0]
	container.Ports = append(container.Ports, ports...)
	for _, env := range []corev1.EnvVar{
		fieldEnv("POD_NAME", "metadata.name"),
		fieldEnv("POD_IP", "status.podIP"),
		fieldEnv("NAMESPACE", "metadata.namespace"),
	} {
		// router.yaml already sets POD_NAME: replace an entry by name rather
		// than add a second one.
		if i := slices.IndexFunc(container.Env, func(e corev1.EnvVar) bool { return e.Name == env.Name }); i >= 0 {
			container.Env[i] = env
		} else {
			container.Env = append(container.Env, env)
		}
	}
	container.Lifecycle = &corev1.Lifecycle{
		PreStop: &corev1.LifecycleHandler{Sleep: &corev1.SleepAction{Seconds: haPreStopSeconds}},
	}
}

func fieldEnv(name, path string) corev1.EnvVar {
	return corev1.EnvVar{Name: name, ValueFrom: &corev1.EnvVarSource{
		FieldRef: &corev1.ObjectFieldSelector{FieldPath: path},
	}}
}

// createHAOwned creates a Deployment like createOwned, but keeps the grace
// period: fastDeploymentOverrides would cut it to one second and kill the pod
// inside its drain window. Probe periods are lowered as for the other specs.
func createHAOwned(nsName, doc string) []string {
	objs := testutils.CreateUnstructuredObjs(testConfig, []string{doc})
	ids := make([]string, 0, len(objs))
	for _, obj := range objs {
		id := obj.GetKind() + "/" + obj.GetName()
		gomega.Expect(testutils.ApplyDeploymentOverrides(obj, testutils.DeploymentOverrides{ProbePeriodSeconds: 1})).
			To(gomega.Succeed(), "applying probe overrides to %s", id)
		obj.SetNamespace(nsName)
		gomega.Expect(testConfig.K8sClient.Create(testConfig.Context, obj)).To(gomega.Succeed(), "creating %s", id)
		specWorkload = append(specWorkload, id)
		ids = append(ids, id)
	}
	return ids
}

// haEPPConfig adds to base the flowControl feature gate, the rollout screener
// over both revisions, and a cross-replica syncer for endpoint state and flow
// control demand: p2p-syncer with localCoordination for cmd/router, or
// redis-syncer for EPP replicas behind the gateway.
func haEPPConfig(base string, linked bool) string {
	const head = "apiVersion: llm-d.ai/v1\nkind: EndpointPickerConfig\nplugins:\n"
	gomega.Expect(strings.HasPrefix(base, head)).To(gomega.BeTrue(), "EPP config header changed")
	gomega.Expect(base).NotTo(gomega.ContainSubstring("\ndataLayer:"), "base EPP config already sets dataLayer")
	gomega.Expect(base).NotTo(gomega.ContainSubstring("\nflowControl:"), "base EPP config already sets flowControl")

	coordination := ""
	syncerPlugins := `- type: redis-syncer
  parameters:
    address: ` + redisName + `:6379
`
	syncer := "redis-syncer"
	interval := "200ms"
	discovery := ""
	if linked {
		coordination = "      localCoordination: true\n"
		syncerPlugins = fmt.Sprintf(`- type: k8s-peer-discovery
  parameters:
    selector: app=%s
    port: "%d"
    namespace: "${NAMESPACE}"
- type: p2p-syncer
  parameters:
    port: "%d"
    stateTTL: 2s
    refreshInterval: 100ms
`, gatewayRouter, p2pPort, p2pPort)
		syncer = "p2p-syncer"
		interval = "20ms"
		discovery = "  discovery:\n    peers:\n      pluginRef: k8s-peer-discovery\n"
	}
	screener := `- type: disaggregatedset-rollout-screener
  name: rollout-screener
  parameters:
    scope:
      labelSelector: app=` + poolNameBase + `
    revisionGating:
      roleLabelKey: llm-d.ai/role
      mode: max-role
      requiredRoles: [encode, prefill, decode]
` + coordination
	crossReplica := fmt.Sprintf("  crossReplica:\n    syncerPluginRef: %s\n    syncInterval: %s\n    publishTimeout: 1s\n", syncer, interval)

	return "apiVersion: llm-d.ai/v1\nkind: EndpointPickerConfig\nfeatureGates:\n- flowControl\nplugins:\n" +
		screener + syncerPlugins + strings.TrimPrefix(base, head) +
		"dataLayer:\n" + discovery + crossReplica +
		"flowControl:\n" + crossReplica
}

// createRedis deploys the Redis 7.4 instance redis-syncer needs.
func createRedis(nsName string) []string {
	labels := map[string]string{"app": redisName}
	deployment := &appsv1.Deployment{
		TypeMeta:   metav1.TypeMeta{APIVersion: "apps/v1", Kind: "Deployment"},
		ObjectMeta: metav1.ObjectMeta{Name: redisName, Labels: labels},
		Spec: appsv1.DeploymentSpec{
			Replicas: ptr.To(int32(1)),
			Selector: &metav1.LabelSelector{MatchLabels: labels},
			Template: corev1.PodTemplateSpec{
				ObjectMeta: metav1.ObjectMeta{Labels: labels},
				Spec: corev1.PodSpec{Containers: []corev1.Container{{
					Name:  "redis",
					Image: redisImage,
					Args:  []string{"--save", "", "--appendonly", "no"},
					Ports: []corev1.ContainerPort{{Name: "redis", ContainerPort: 6379}},
					ReadinessProbe: &corev1.Probe{
						ProbeHandler: corev1.ProbeHandler{Exec: &corev1.ExecAction{
							Command: []string{"redis-cli", "ping"},
						}},
						PeriodSeconds: 1,
					},
				}}},
			},
		},
	}
	service := &corev1.Service{
		TypeMeta:   metav1.TypeMeta{APIVersion: "v1", Kind: "Service"},
		ObjectMeta: metav1.ObjectMeta{Name: redisName, Labels: labels},
		Spec: corev1.ServiceSpec{
			Selector: labels,
			Ports:    []corev1.ServicePort{{Name: "redis", Port: 6379, TargetPort: intstr.FromInt32(6379)}},
		},
	}
	return createTracked(nsName, []string{mustMarshalYAML(deployment), mustMarshalYAML(service)}, &specWorkload)
}

// restartDeployment triggers a rolling restart, as kubectl rollout restart does.
func restartDeployment(nsName, name string) {
	var deployment appsv1.Deployment
	key := types.NamespacedName{Namespace: nsName, Name: name}
	gomega.Expect(testConfig.K8sClient.Get(testConfig.Context, key, &deployment)).To(gomega.Succeed())
	patch := client.MergeFrom(deployment.DeepCopy())
	if deployment.Spec.Template.Annotations == nil {
		deployment.Spec.Template.Annotations = map[string]string{}
	}
	deployment.Spec.Template.Annotations[haRestartedAtLabel] = time.Now().Format(time.RFC3339)
	gomega.Expect(testConfig.K8sClient.Patch(testConfig.Context, &deployment, patch)).To(gomega.Succeed())
}

// waitForRollout waits until the Deployment runs haReplicas updated, ready
// pods and every pod in before has left the API, so each old pod has drained
// and stopped while the traffic loop runs.
func waitForRollout(nsName, name string, before []string) {
	key := types.NamespacedName{Namespace: nsName, Name: name}
	gomega.Eventually(func(g gomega.Gomega) {
		var deployment appsv1.Deployment
		g.Expect(testConfig.K8sClient.Get(testConfig.Context, key, &deployment)).To(gomega.Succeed())
		g.Expect(deployment.Status.ObservedGeneration).To(gomega.Equal(deployment.Generation))
		g.Expect(deployment.Status.UpdatedReplicas).To(gomega.Equal(int32(haReplicas)))
		g.Expect(deployment.Status.ReadyReplicas).To(gomega.Equal(int32(haReplicas)))
		g.Expect(deployment.Status.Replicas).To(gomega.Equal(int32(haReplicas)))

		var pods corev1.PodList
		g.Expect(testConfig.K8sClient.List(testConfig.Context, &pods, client.InNamespace(nsName),
			client.MatchingLabels{"app": name})).To(gomega.Succeed())
		for _, pod := range pods.Items {
			g.Expect(before).NotTo(gomega.ContainElement(pod.Name), "old pod %s still exists", pod.Name)
		}
	}).WithTimeout(haRolloutTimeout).WithPolling(defaultInterval).Should(gomega.Succeed())
}

// haResult is the outcome of one request of the traffic loop.
type haResult struct {
	reqID    string
	images   int
	status   int
	err      string
	revision string
	start    time.Time
	took     time.Duration
}

// haTraffic sends requests until its context ends and records each outcome.
type haTraffic struct {
	mu      sync.Mutex
	results []haResult
}

func (t *haTraffic) run(ctx context.Context, worker int) {
	// No keep-alive: each request opens its own connection, so kube-proxy
	// spreads the router requests over both replicas and a draining replica's
	// connection close cannot fail the next request.
	httpClient := &http.Client{
		Timeout:   requestTimeout,
		Transport: &http.Transport{DisableKeepAlives: true},
	}
	for n := 0; ctx.Err() == nil; n++ {
		images := 0
		if (worker+n)%2 == 0 {
			images = 2
		}
		t.record(sendHARequest(ctx, httpClient, images, worker*1000000+n))
	}
}

func (t *haTraffic) record(r haResult) {
	if r.err == context.Canceled.Error() {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.results = append(t.results, r)
}

func (t *haTraffic) snapshot() []haResult {
	t.mu.Lock()
	defer t.mu.Unlock()
	return slices.Clone(t.results)
}

// sendHARequest posts one chat completion. With images set, it carries two
// different inline images, so the encode step sends two parallel calls.
func sendHARequest(ctx context.Context, httpClient *http.Client, images, seq int) haResult {
	return sendChat(ctx, httpClient, images, seq, 5, "")
}

// sendChat posts one chat completion of maxTokens tokens. A non-empty ttl sets
// the request's flow-control queue TTL.
func sendChat(ctx context.Context, httpClient *http.Client, images, seq, maxTokens int, ttl string) haResult {
	r := haResult{reqID: uuid.NewString(), images: images, start: time.Now()}
	content := `"hello"`
	if images > 0 {
		content = fmt.Sprintf(`[{"type":"image_url","image_url":{"url":%q},"uuid":"image-0"},`+
			`{"type":"image_url","image_url":{"url":%q},"uuid":"image-1"},`+
			`{"type":"text","text":"Compare the two images, request %d."}]`,
			haImageA, haImageB, seq)
	}
	body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%s}],"max_tokens":%d,"ignore_eos":true}`,
		modelName, content, maxTokens)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, gatewayBaseURL()+reqcommon.PathChatCompletions,
		strings.NewReader(body))
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Request-Id", r.reqID)
	if ttl != "" {
		req.Header.Set(metadata.InferenceTTLHeaderKey, ttl)
	}

	resp, err := httpClient.Do(req)
	r.took = time.Since(r.start)
	if err != nil {
		if ctx.Err() != nil {
			r.err = context.Canceled.Error()
		} else {
			r.err = transportErrorClass(err)
		}
		return r
	}
	defer resp.Body.Close()
	// A connection that breaks after the 200 headers, for example a replica
	// that stops before its drain ends, fails the read of the body.
	if _, err := io.Copy(io.Discard, resp.Body); err != nil {
		if ctx.Err() != nil {
			r.err = context.Canceled.Error()
		} else {
			r.err = transportErrorClass(err)
		}
		return r
	}
	r.took = time.Since(r.start)
	r.status = resp.StatusCode
	r.revision = resp.Header.Get(reqcommon.DisaggregatedRevisionHeaderKey)
	return r
}

// transportErrorClass reduces a client error to a short stable class.
func transportErrorClass(err error) string {
	msg := err.Error()
	for _, class := range []string{"connection refused", "connection reset", "EOF", "timeout", "deadline exceeded"} {
		if strings.Contains(msg, class) {
			return class
		}
	}
	return msg
}

// runOverload sends overloadClients concurrent text requests for
// overloadDuration and summarizes them; 429 is the expected backpressure.
func runOverload() haReport {
	ctx, cancel := context.WithTimeout(context.Background(), overloadDuration)
	defer cancel()
	traffic := &haTraffic{}
	var wg sync.WaitGroup
	for i := range overloadClients {
		wg.Go(func() {
			defer ginkgo.GinkgoRecover()
			httpClient := &http.Client{Timeout: requestTimeout, Transport: &http.Transport{DisableKeepAlives: true}}
			for n := 0; ctx.Err() == nil; n++ {
				traffic.record(sendChat(ctx, httpClient, 0, i*1000000+n, overloadTokens, overloadTTL))
			}
		})
	}
	wg.Wait()
	start := time.Now().Add(-overloadDuration)
	report := summarizeHATraffic(traffic.snapshot(), start, start.Add(overloadDuration))
	report.title = "overload: " + strconv.Itoa(overloadClients) + " clients, queue TTL " + overloadTTL
	report.failures = slices.DeleteFunc(report.failures, func(f string) bool {
		return strings.HasSuffix(f, ": "+strconv.Itoa(http.StatusTooManyRequests))
	})
	return report
}

// flowControlOutcomes returns the flow_control_requests_total samples a
// replica exports, one per outcome.
func flowControlOutcomes(nsName, pod string) string {
	raw, err := testConfig.KubeCli.CoreV1().Pods(nsName).ProxyGet("http", pod, "9090", "/metrics", nil).
		DoRaw(testConfig.Context)
	if err != nil {
		return "metrics not read: " + err.Error()
	}
	var out []string
	for _, line := range strings.Split(string(raw), "\n") {
		if strings.HasPrefix(line, "llm_d_epp_flow_control_requests_total{") {
			out = append(out, line)
		}
	}
	return strings.Join(out, "; ")
}

// haReport summarizes the traffic of one rolling restart.
type haReport struct {
	total, during int
	byStatus      map[string]int
	failures      []string
	revisions     map[string]int
	p50, p99      time.Duration
	restart       time.Duration
	title         string
}

func summarizeHATraffic(results []haResult, restartStart, restartEnd time.Time) haReport {
	report := haReport{byStatus: map[string]int{}, revisions: map[string]int{}, restart: restartEnd.Sub(restartStart)}
	latencies := make([]time.Duration, 0, len(results))
	for _, r := range results {
		report.total++
		if !r.start.Before(restartStart) && r.start.Before(restartEnd) {
			report.during++
		}
		key := strconv.Itoa(r.status)
		if r.err != "" {
			key = "error: " + r.err
		}
		report.byStatus[key]++
		if r.err != "" || r.status != http.StatusOK {
			report.failures = append(report.failures, fmt.Sprintf("%s at +%s (images %d): %s",
				r.reqID, r.start.Sub(restartStart).Round(time.Millisecond), r.images, key))
			continue
		}
		if r.revision != "" {
			report.revisions[r.revision]++
		}
		latencies = append(latencies, r.took)
	}
	if len(latencies) > 0 {
		sort.Slice(latencies, func(i, j int) bool { return latencies[i] < latencies[j] })
		report.p50 = latencies[len(latencies)*50/100]
		report.p99 = latencies[min(len(latencies)-1, len(latencies)*99/100)]
	}
	return report
}

func (r haReport) String() string {
	var b strings.Builder
	if r.title != "" {
		fmt.Fprintf(&b, "topology %s, %d replicas, %s\nrequests %d\n", gatewayKind, haReplicas, r.title, r.total)
	} else {
		fmt.Fprintf(&b, "topology %s, %d replicas, restart took %s\n", gatewayKind, haReplicas, r.restart.Round(time.Second))
		fmt.Fprintf(&b, "requests %d (%d started during the restart)\n", r.total, r.during)
	}
	statuses := make([]string, 0, len(r.byStatus))
	for k := range r.byStatus {
		statuses = append(statuses, k)
	}
	sort.Strings(statuses)
	for _, k := range statuses {
		fmt.Fprintf(&b, "  %s: %d\n", k, r.byStatus[k])
	}
	fmt.Fprintf(&b, "latency of successful requests p50 %s p99 %s\n", r.p50.Round(time.Millisecond), r.p99.Round(time.Millisecond))
	if len(r.revisions) > 0 {
		fmt.Fprintf(&b, "response revisions %v\n", r.revisions)
	}
	for i, f := range r.failures {
		if i == 20 {
			fmt.Fprintf(&b, "  ... %d more failures\n", len(r.failures)-i)
			break
		}
		fmt.Fprintf(&b, "  failed %s\n", f)
	}
	return b.String()
}

// requestIDPattern matches the X-Request-Id values of the traffic loop.
var requestIDPattern = regexp.MustCompile(`[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}`)

// checkOneRevisionPerRequest checks, in the HTTP logs of every worker, that
// the calls of each successful request reached workers of one revision only,
// that each request reached a decode worker and, with images, an encode
// worker, and that both revisions served requests. It returns the first
// mismatch, so the caller can wait for the log streams to catch up.
func checkOneRevisionPerRequest(workers []*capturedLog, results []haResult) error {
	seen := make([]map[string]bool, len(workers))
	for i, w := range workers {
		seen[i] = map[string]bool{}
		for _, id := range requestIDPattern.FindAllString(w.text(), -1) {
			seen[i][id] = true
		}
	}
	served := map[string]int{}
	var problems []string
	ok := 0
	for _, r := range results {
		if r.err != "" || r.status != http.StatusOK {
			continue
		}
		revisions := map[string]bool{}
		roles := map[string]bool{}
		for i, w := range workers {
			if seen[i][r.reqID] {
				revisions[w.revision] = true
				roles[w.role] = true
			}
		}
		ok++
		switch {
		case len(revisions) != 1:
			problems = append(problems, fmt.Sprintf("request %s (images %d, sent %s) reached workers of revisions %v",
				r.reqID, r.images, r.start.Format(time.StampMilli), revisions))
		case !roles[bylabel.RoleDecode]:
			problems = append(problems, fmt.Sprintf("request %s (sent %s) reached no decode worker, only %v",
				r.reqID, r.start.Format(time.StampMilli), roles))
		case r.images > 0 && !roles[bylabel.RoleEncode]:
			problems = append(problems, fmt.Sprintf("request %s with images (sent %s) reached no encode worker, only %v",
				r.reqID, r.start.Format(time.StampMilli), roles))
		}
		for rev := range revisions {
			served[rev]++
			if r.revision != rev {
				problems = append(problems, fmt.Sprintf("request %s reports revision %s but reached %s",
					r.reqID, r.revision, rev))
			}
		}
	}
	if len(problems) > 0 {
		return fmt.Errorf("%d of %d successful requests fail the check:\n%s", len(problems), ok,
			strings.Join(problems[:min(len(problems), 10)], "\n"))
	}
	for _, rev := range workerRevisions {
		if served[rev] == 0 {
			return fmt.Errorf("no request reached revision %s", rev)
		}
	}
	ginkgo.GinkgoWriter.Printf("requests per worker revision: %v\n", served)
	return nil
}

// handledAfterRestart counts, for each replacement pod, the requests sent
// after the restart ended that the pod logged as handled.
func handledAfterRestart(replicas *podLogCapture, pods []string, results []haResult,
	restartEnd time.Time) (map[string]int, int) {
	later := map[string]bool{}
	for _, r := range results {
		if r.start.After(restartEnd) && r.err == "" && r.status == http.StatusOK {
			later[r.reqID] = true
		}
	}
	handled := map[string]int{}
	for _, pod := range pods {
		ids := map[string]bool{}
		for _, line := range strings.Split(replicas.textOf(pod), "\n") {
			if strings.Contains(line, "Request handled") {
				for _, id := range requestIDPattern.FindAllString(line, -1) {
					if later[id] {
						ids[id] = true
					}
				}
			}
		}
		handled[pod] = len(ids)
	}
	return handled, len(later)
}

// replicaShares formats handledAfterRestart for the report.
func replicaShares(replicas *podLogCapture, pods []string, results []haResult, restartEnd time.Time) string {
	handled, total := handledAfterRestart(replicas, pods, results, restartEnd)
	parts := make([]string, 0, len(pods))
	for _, pod := range pods {
		parts = append(parts, fmt.Sprintf("%s %d of %d", pod, handled[pod], total))
	}
	return strings.Join(parts, ", ")
}

// checkReplicasServed checks that each replacement pod logged a handled
// request among those the loop sent after the restart ended.
func checkReplicasServed(replicas *podLogCapture, pods []string, results []haResult, restartEnd time.Time) error {
	handled, total := handledAfterRestart(replicas, pods, results, restartEnd)
	if total == 0 {
		return errors.New("no request succeeded after the restart")
	}
	for _, pod := range pods {
		if handled[pod] == 0 {
			return fmt.Errorf("replica %s handled none of the %d requests sent after the restart", pod, total)
		}
	}
	ginkgo.GinkgoWriter.Printf("requests handled per replacement router: %s\n",
		replicaShares(replicas, pods, results, restartEnd))
	return nil
}

// checkPeersRejoined checks that each replacement router receives p2p state
// from the other replacement router.
func checkPeersRejoined(replicas *podLogCapture, pods []string) error {
	if len(pods) != 2 {
		return fmt.Errorf("want 2 replacement routers, got %v", pods)
	}
	for i, pod := range pods {
		peer := pods[1-i]
		if !logHasLine(replicas.textOf(pod), "p2p-syncer: receiving from peer", `"pod":"`+peer+`"`) {
			return fmt.Errorf("router %s logs no state received from %s", pod, peer)
		}
	}
	return nil
}

// podLogCapture follows container logs while the spec runs. The workers log
// each HTTP call, metrics scrapes included, and the router and EPP log each
// request, so the kubelet rotates their log files within seconds and a final
// read would miss what the checks look for.
type podLogCapture struct {
	mu   sync.Mutex
	pods map[string]*capturedLog
	// wg counts the goroutines that follow logs or poll for pods.
	wg sync.WaitGroup
}

type capturedLog struct {
	pod, role, revision string
	mu                  *sync.Mutex
	buf                 bytes.Buffer
	// last is the time of the last line read, as the kubelet recorded it.
	last *metav1.Time
}

func newPodLogCapture() *podLogCapture {
	return &podLogCapture{pods: map[string]*capturedLog{}}
}

// wait returns once every goroutine of the capture has returned. Cancel the
// context passed to the capture first.
func (c *podLogCapture) wait() {
	c.wg.Wait()
}

func (l *capturedLog) text() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.buf.String()
}

// follow streams one container log into the capture until ctx ends. With
// since nil it starts at the beginning of the log. A stream can end, or stop
// delivering, before ctx does, for example around a log rotation by the
// kubelet: follow then opens it again from the last line it read. It takes the
// time from that line, because a stream can be seconds behind the log, and
// opening it from the time of the read would skip lines. The checks look for
// request ids, so lines read twice do no harm. Following a pod twice does
// nothing.
func (c *podLogCapture) follow(ctx context.Context, nsName, pod, container string, since *metav1.Time,
	role, revision string) error {
	c.mu.Lock()
	if _, ok := c.pods[pod]; ok {
		c.mu.Unlock()
		return nil
	}
	c.mu.Unlock()
	open := func(since *metav1.Time) (io.ReadCloser, error) {
		return testConfig.KubeCli.CoreV1().Pods(nsName).GetLogs(pod, &corev1.PodLogOptions{
			Container: container, Follow: true, SinceTime: since, Timestamps: true,
		}).Stream(ctx)
	}
	stream, err := open(since)
	if err != nil {
		return err
	}
	captured := &capturedLog{pod: pod, role: role, revision: revision, mu: &c.mu, last: since}
	c.mu.Lock()
	c.pods[pod] = captured
	c.mu.Unlock()
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		chunk := make([]byte, 64<<10)
		for {
			// A worker logs metrics scrapes many times a second, so a stream
			// that delivers nothing for logStallTimeout has stalled. The
			// callback closes its own copy of the stream: watchdog.Stop does
			// not wait for a callback already running, and stream is
			// reassigned below. Reset can run the callback a second time
			// once it has fired, so stalled is closed only once.
			cur := stream
			stalled := make(chan struct{})
			var stallOnce sync.Once
			watchdog := time.AfterFunc(logStallTimeout, func() {
				stallOnce.Do(func() { close(stalled) })
				_ = cur.Close()
			})
			// The kubelet reads the log file from its first byte and skips
			// the lines before since, so on a long log a stream opened again
			// delivers nothing for longer than logStallTimeout. The first
			// data starts the watchdog.
			watchdog.Stop()
			var err error
			for err == nil {
				var n int
				n, err = cur.Read(chunk)
				if n > 0 {
					watchdog.Reset(logStallTimeout)
					c.mu.Lock()
					captured.buf.Write(chunk[:n])
					if t, ok := lastLineTime(captured.buf.Bytes()); ok {
						captured.last = &metav1.Time{Time: t}
					}
					c.mu.Unlock()
				}
			}
			watchdog.Stop()
			_ = cur.Close()
			if ctx.Err() != nil || !podRunning(ctx, nsName, pod, container) {
				return
			}
			c.mu.Lock()
			from := captured.last
			c.mu.Unlock()
			select {
			case <-stalled:
				// Quiet logs stall too, for example a router once traffic
				// stops: reopen without noise.
			default:
				ginkgo.GinkgoWriter.Printf("log stream of %s ended (%v), reading again from %s\n", pod, err, from)
			}
			if stream, err = open(from); err != nil {
				ginkgo.GinkgoWriter.Printf("log stream of %s not reopened: %v\n", pod, err)
				return
			}
		}
	}()
	return nil
}

// lastLineTime returns the time that the kubelet put before the last complete
// line of a log read with timestamps.
func lastLineTime(text []byte) (time.Time, bool) {
	end := bytes.LastIndexByte(text, '\n')
	if end < 0 {
		return time.Time{}, false
	}
	line := text[bytes.LastIndexByte(text[:end], '\n')+1 : end]
	stamp, _, _ := bytes.Cut(line, []byte(" "))
	t, err := time.Parse(time.RFC3339Nano, string(stamp))
	return t, err == nil
}

// podRunning reports whether the container of the pod is running.
func podRunning(ctx context.Context, nsName, pod, container string) bool {
	p, err := testConfig.KubeCli.CoreV1().Pods(nsName).Get(ctx, pod, metav1.GetOptions{})
	if err != nil || p.DeletionTimestamp != nil {
		return false
	}
	return slices.ContainsFunc(p.Status.ContainerStatuses, func(s corev1.ContainerStatus) bool {
		return s.Name == container && s.State.Running != nil
	})
}

// listActivePods lists the pods of nsName that match the labels and are not
// being deleted.
func listActivePods(ctx context.Context, nsName string, labels map[string]string) ([]corev1.Pod, error) {
	list, err := testConfig.KubeCli.CoreV1().Pods(nsName).List(ctx, metav1.ListOptions{
		LabelSelector: apilabels.SelectorFromSet(labels).String(),
	})
	if err != nil {
		return nil, err
	}
	pods := make([]corev1.Pod, 0, len(list.Items))
	for _, pod := range list.Items {
		if pod.DeletionTimestamp == nil {
			pods = append(pods, pod)
		}
	}
	return pods, nil
}

// captureWorkerLogs starts following, in c, the vllm log of each worker from
// now on, until ctx ends. It returns once every stream is open.
func captureWorkerLogs(ctx context.Context, c *podLogCapture, nsName string) {
	since := metav1.NewTime(time.Now().Add(-time.Second))
	for _, role := range []string{bylabel.RoleEncode, bylabel.RolePrefill, bylabel.RoleDecode} {
		for _, rev := range workerRevisions {
			pods, err := listActivePods(ctx, nsName, map[string]string{bylabel.RoleLabel: role, revisionLabelKey: rev})
			gomega.Expect(err).NotTo(gomega.HaveOccurred(), "listing %s workers of revision %s", role, rev)
			for _, pod := range pods {
				err := c.follow(ctx, nsName, pod.Name, "vllm", &since, role, rev)
				gomega.Expect(err).NotTo(gomega.HaveOccurred(), "following the log of %s", pod.Name)
			}
		}
	}
	gomega.Expect(c.workers()).To(gomega.HaveLen(3 * len(workerRevisions)))
}

// captureReplicaLogs follows in c, from its first line, the log of each pod of
// the restarted Deployment, including each replacement pod as soon as its
// container runs, until ctx ends. The polling goroutine only logs errors: it
// makes no assertion.
func captureReplicaLogs(ctx context.Context, c *podLogCapture, nsName, name, container string) {
	poll := func() {
		pods, err := listActivePods(ctx, nsName, map[string]string{"app": name})
		if err != nil {
			if ctx.Err() == nil {
				ginkgo.GinkgoWriter.Printf("listing the pods of %s: %v\n", name, err)
			}
			return
		}
		for _, pod := range pods {
			if !slices.ContainsFunc(pod.Status.ContainerStatuses, func(s corev1.ContainerStatus) bool {
				return s.Name == container && (s.State.Running != nil || s.State.Terminated != nil)
			}) {
				continue
			}
			if err := c.follow(ctx, nsName, pod.Name, container, nil, "", ""); err != nil && ctx.Err() == nil {
				ginkgo.GinkgoWriter.Printf("following the log of %s: %v\n", pod.Name, err)
			}
		}
	}
	poll()
	c.wg.Add(1)
	go func() {
		defer c.wg.Done()
		defer ginkgo.GinkgoRecover()
		ticker := time.NewTicker(200 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				poll()
			}
		}
	}()
}

// workers returns the captured worker logs.
func (c *podLogCapture) workers() []*capturedLog {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]*capturedLog, 0, len(c.pods))
	for _, l := range c.pods {
		out = append(out, l)
	}
	return out
}

// textOf returns what the capture holds of one pod's log.
func (c *podLogCapture) textOf(pod string) string {
	c.mu.Lock()
	l, ok := c.pods[pod]
	c.mu.Unlock()
	if !ok {
		return ""
	}
	return l.text()
}

func mustMarshalYAML(obj any) string {
	out, err := yaml.Marshal(obj)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	return string(out)
}

// haImageA and haImageB are two different inline 64x64 PNG images, red and
// blue. The encode step deduplicates images by content, so the two images need
// different pixels to send two parallel encode calls.
const (
	haImageA = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAATUlEQVR42u3PQQkAAAgAseufzFhG8C0MVmBNvZaAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAwGUBXXKAtcSdyf4AAAAASUVORK5CYII="
	haImageB = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAATElEQVR42u3PQQkAAAgAseufzFhG8C0MVmDVPCcgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgcFhb+4C1rLBtyQAAAABJRU5ErkJggg=="
)

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// TestFollowReadsReopenedLogAfterKubeletSeek follows a log whose first stream
// stalls once. The fake API server serves the log the way the kubelet does: it
// reads the file from its first byte and skips the lines before sinceTime, so
// each stream opened again delivers its first line only after a seek that
// takes longer than logStallTimeout on a long log.
func TestFollowReadsReopenedLogAfterKubeletSeek(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const (
			interval = 100 * time.Millisecond
			stallAt  = 20
			seek     = 2 * logStallTimeout
		)
		start := time.Now().UTC()
		at := func(i int) time.Time { return start.Add(time.Duration(i) * interval) }
		line := func(i int) string { return at(i).Format(time.RFC3339Nano) + " line " + strconv.Itoa(i) + "\n" }
		pod, err := json.Marshal(&corev1.Pod{
			TypeMeta: metav1.TypeMeta{APIVersion: "v1", Kind: "Pod"},
			Status: corev1.PodStatus{ContainerStatuses: []corev1.ContainerStatus{
				{Name: "vllm", State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}},
			}},
		})
		if err != nil {
			t.Fatal(err)
		}
		opens := 0
		transport := roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			resp := &http.Response{StatusCode: http.StatusOK, Request: req,
				Header: http.Header{"Content-Type": []string{"application/json"}}}
			if !strings.HasSuffix(req.URL.Path, "/log") {
				resp.Body = io.NopCloser(bytes.NewReader(pod))
				return resp, nil
			}
			opens++
			first := 0
			if since := req.URL.Query().Get("sinceTime"); since != "" {
				from, err := time.Parse(time.RFC3339, since)
				if err != nil {
					return nil, err
				}
				first = int(from.Sub(start) / interval)
			}
			r, w := io.Pipe()
			go func(stalls, seeks bool) {
				defer w.Close()
				wait := func(d time.Duration) bool {
					select {
					case <-time.After(d):
						return true
					case <-req.Context().Done():
						return false
					}
				}
				if seeks && !wait(seek) {
					return
				}
				for i := first; (!stalls || i != stallAt) && wait(time.Until(at(i))); i++ {
					if _, err := io.WriteString(w, line(i)); err != nil {
						return
					}
				}
				<-req.Context().Done()
			}(opens == 1, opens > 1)
			resp.Body = r
			return resp, nil
		})
		cs, err := kubernetes.NewForConfig(&rest.Config{Host: "http://kube.invalid", Transport: transport})
		if err != nil {
			t.Fatal(err)
		}
		prev := testConfig
		testConfig = &testutils.TestConfig{KubeCli: cs}
		t.Cleanup(func() { testConfig = prev })

		ctx, cancel := context.WithCancel(t.Context())
		c := newPodLogCapture()
		if err := c.follow(ctx, "ns", "pod", "vllm", nil, bylabel.RoleDecode, workerRevisions[0]); err != nil {
			t.Fatal(err)
		}
		time.Sleep(30 * time.Second)
		got := c.textOf("pod")
		cancel()
		c.wait()
		if want := line(200); !strings.Contains(got, want) {
			last, _ := lastLineTime([]byte(got))
			t.Errorf("after %d opens the capture ends at +%s, want it to hold %q", opens, last.Sub(start), want)
		}
	})
}
