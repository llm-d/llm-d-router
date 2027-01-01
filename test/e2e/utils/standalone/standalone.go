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

package standalone

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os/exec"
	"path/filepath"
	goruntime "runtime"
	"strconv"
	"strings"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/yaml"

	"github.com/llm-d/llm-d-router/test/e2e/utils/lifecycle"
	"github.com/llm-d/llm-d-router/test/e2e/utils/manifest"
	"github.com/llm-d/llm-d-router/test/e2e/utils/metrics"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// EPPMetricsPort is the chart's default EPP metrics port. The chart resolves the
// port from router.epp.flags.metrics-port, then router.metricsPort, so a release
// that sets either serves metrics elsewhere.
const EPPMetricsPort = 9090

// Chart and values paths resolve from this source file because callers run
// with different working directories (the e2e suite runs from test/e2e, unit
// tests from this package).
var (
	_, sourceFile, _, _ = goruntime.Caller(0)
	chartPath           = filepath.Join(filepath.Dir(sourceFile), "..", "..", "..", "..", "config", "charts", "llm-d-router-standalone")
	valuesPath          = filepath.Join(filepath.Dir(sourceFile), "standalone-values.yaml")
)

// Config carries the suite settings the standalone router helpers need.
type Config struct {
	TestConfig *testutils.TestConfig
	Namespace  string
	EPPImage   string
	// HTTPPort and MetricsPort are the localhost ports clients dial.
	HTTPPort    int
	MetricsPort int
	// HTTPNodePort and MetricsNodePort are the router-access Service's NodePorts;
	// 0 lets the API server allocate them.
	HTTPNodePort    int
	MetricsNodePort int
	K8sContext      string
	PodSelector     map[string]string
	ReleaseName     string
	KeepOnFailure   bool
	// ProxyMode selects the chart's proxy topology. The zero value keeps the
	// chart default, which runs Envoy and EPP in one Pod.
	ProxyMode ProxyMode
	// FailOpen overrides router.proxy.failOpen when non-nil. When true, Envoy
	// routes to the model servers through the fallback route while EPP is unreachable.
	FailOpen                     *bool
	HealthCheckInterval          string
	HealthCheckNoTrafficInterval string
	// DeploymentOverrides mutates the rendered router workloads' pod templates
	// (EPP and, in service mode, proxy) in memory before creation. Zero leaves
	// chart defaults unchanged.
	DeploymentOverrides testutils.DeploymentOverrides
	// EPPDrain keeps the chart's graceful EPP stop: a drain-timeout that outlasts
	// Envoy's health-check ejection, and the preStop hook. False renders neither,
	// so the EPP exits on SIGTERM while Envoy still counts it healthy, which
	// ends a test case sooner but drops the requests in flight.
	EPPDrain bool
	// EPPDrainTimeout overrides router.epp.flags.drain-timeout when non-empty.
	EPPDrainTimeout string
	// EPPVerbosity sets the EPP's --v flag when positive. Zero keeps the EPP default.
	EPPVerbosity int
	// PriorityRouting selects router.epp.haMode=priority-routing when non-nil and
	// sizes the EPP StatefulSet. The chart rejects it outside ProxyModeService.
	PriorityRouting *PriorityRouting
	// HAMode overrides router.epp.haMode. Empty leaves it to the replica count:
	// leader-elected for more than one replica, the chart default otherwise.
	HAMode HAMode
	// CrossReplica enables router.epp.crossReplica when non-nil. The chart
	// rejects it when HAMode resolves to none or the EPP config already defines
	// crossReplica.
	CrossReplica *CrossReplica
	// MutateObjects rewrites the rendered manifests before Create applies them.
	// It runs after renderRouter reads the selectors, replica counts, and pool name.
	MutateObjects func([]*unstructured.Unstructured) ([]*unstructured.Unstructured, error)
}

// CrossReplica is the subset of router.epp.crossReplica the suite sets.
type CrossReplica struct {
	Type string
	P2P  *P2PCrossReplica
}

// P2PCrossReplica is the subset of router.epp.crossReplica.p2p the suite sets.
type P2PCrossReplica struct {
	ProtocolVersion string
	StateTTL        string
}

// PriorityRouting is the subset of router.proxy.priorityRouting the suite sets.
type PriorityRouting struct {
	PrimaryReplicas int
	StandbyReplicas int
}

// HAMode is the chart's router.epp.haMode.
type HAMode string

const (
	// HAModeLeaderElected keeps one EPP Pod Ready and the rest on standby.
	HAModeLeaderElected HAMode = "leader-elected"
	// HAModeAllActive makes every EPP Pod serve traffic.
	HAModeAllActive HAMode = "all-active"
	// HAModePriorityRouting renders the EPP as a StatefulSet behind the proxy.
	HAModePriorityRouting HAMode = "priority-routing"
)

// ProxyMode is the chart's router.proxy.mode.
type ProxyMode string

const (
	// ProxyModeSidecar runs Envoy in the EPP Pod.
	ProxyModeSidecar ProxyMode = "sidecar"
	// ProxyModeService runs Envoy in its own Deployment in front of the EPP Service.
	ProxyModeService ProxyMode = "service"
)

// proxySelectorKey is the label key of the proxy Deployment's selector in service mode.
const proxySelectorKey = "llm-d-router-proxy"

// Router describes the router one test case rendered and created.
type Router struct {
	// Selector is the EPP workload's pod selector. In sidecar mode those Pods
	// also run Envoy.
	Selector map[string]string
	// ProxySelector is the proxy Deployment's pod selector in service mode, and
	// nil in sidecar mode.
	ProxySelector map[string]string
	// PoolName is the rendered InferencePool's name.
	PoolName string

	// eppWorkload and eppWorkloadKind name the rendered EPP workload, and
	// eppReplicas is its spec.replicas. The chart renders a StatefulSet for
	// priorityRouting or gkePreferredBackends and a Deployment otherwise.
	eppWorkload     string
	eppWorkloadKind string
	eppReplicas     int
	proxyReplicas   int
	objects         []*unstructured.Unstructured
	cfg             Config
}

// Create renders the standalone chart for one test case, creates all objects,
// and blocks until the router can serve traffic.
func Create(cfg Config, plugins string, replicas int, targetPorts ...int32) *Router {
	ctx, cancel := context.WithTimeout(cfg.TestConfig.Context, cfg.TestConfig.ReadyTimeout)
	defer cancel()
	router, err := renderRouter(ctx, cfg, plugins, replicas, targetPorts)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	for _, service := range router.accessServices(cfg.Namespace, cfg.HTTPNodePort, cfg.MetricsNodePort) {
		access, err := runtime.DefaultUnstructuredConverter.ToUnstructured(service)
		gomega.Expect(err).NotTo(gomega.HaveOccurred())
		router.objects = append(router.objects, &unstructured.Unstructured{Object: access})
	}
	resources := &lifecycle.CaseResources{Client: cfg.TestConfig.K8sClient}
	var stopForwards []func()
	lifecycle.DeferCaseCleanup(cfg.TestConfig, cfg.KeepOnFailure, resources, cfg.Namespace, func() {
		for _, stop := range stopForwards {
			stop()
		}
	})
	ginkgo.By("Creating router resources from " + chartPath)
	gomega.Expect(resources.Create(ctx, router.objects)).To(gomega.Succeed())
	// The StatefulSet and all-active modes run without leader election, so every
	// EPP Pod becomes Ready and the count comes from the rendered workload.
	allReadyEPPs := router.allReadyEPPs()
	if allReadyEPPs {
		waitForReadyPods(cfg, router.Selector, router.eppReplicas)
	} else {
		WaitForReadyLeader(cfg, replicas, cfg.Namespace, router.Selector)
	}
	if router.ProxySelector != nil {
		waitForReadyPods(cfg, router.ProxySelector, router.proxyReplicas)
	}
	if cfg.K8sContext != "" {
		httpPort, metricsPort := fmt.Sprintf("%d:8081", cfg.HTTPPort), fmt.Sprintf("%d:%d", cfg.MetricsPort, EPPMetricsPort)
		if router.ProxySelector == nil {
			stopForwards = append(stopForwards, startPortForward(cfg, router.Selector, allReadyEPPs, httpPort, metricsPort))
		} else {
			// In service mode any proxy Pod serves traffic, and metrics come from
			// one Ready EPP Pod: the leader, or any of them without leader election.
			stopForwards = append(stopForwards,
				startPortForward(cfg, router.ProxySelector, true, httpPort),
				startPortForward(cfg, router.Selector, allReadyEPPs, metricsPort))
		}
	}
	router.WaitForRouting()
	return router
}

func (r *Router) allReadyEPPs() bool {
	return r.eppWorkloadKind == testutils.KindStatefulSet || r.cfg.HAMode == HAModeAllActive
}

// ScaleEPP sets the EPP workload's replica count. Scaling to 0 blocks until
// every EPP Pod is gone, so the proxy can no longer reach EPP. Pod deletion
// order differs between a Deployment and a StatefulSet, so the only
// post-condition asserted is that no Pod matches the EPP selector.
func (r *Router) ScaleEPP(replicas int32) {
	cfg := r.cfg.TestConfig
	ginkgo.By(fmt.Sprintf("Scaling EPP %s %s to %d replicas", r.eppWorkloadKind, r.eppWorkload, replicas))
	gomega.Eventually(func() error {
		workload := &unstructured.Unstructured{}
		workload.SetGroupVersionKind(appsv1.SchemeGroupVersion.WithKind(r.eppWorkloadKind))
		if err := cfg.K8sClient.Get(cfg.Context, types.NamespacedName{Namespace: r.cfg.Namespace, Name: r.eppWorkload}, workload); err != nil {
			return err
		}
		if err := unstructured.SetNestedField(workload.Object, int64(replicas), "spec", "replicas"); err != nil {
			return err
		}
		return cfg.K8sClient.Update(cfg.Context, workload)
	}, cfg.ReadyTimeout, cfg.Interval).Should(gomega.Succeed())
	if replicas != 0 {
		return
	}
	gomega.Eventually(func() ([]corev1.Pod, error) {
		pods := &corev1.PodList{}
		err := cfg.K8sClient.List(cfg.Context, pods, client.InNamespace(r.cfg.Namespace), client.MatchingLabels(r.Selector))
		return pods.Items, err
	}, cfg.ReadyTimeout, cfg.Interval).Should(gomega.BeEmpty())
}

// WaitForRouting blocks until the proxy answers a request and the EPP has
// discovered the model server Pods.
func (r *Router) WaitForRouting() {
	// Envoy's active health check can lag behind Kubernetes readiness.
	ginkgo.By("Waiting for the standalone proxy to reach EPP")
	probe := &http.Client{Timeout: 5 * time.Second}
	gomega.Eventually(func() bool {
		resp, err := probe.Get(fmt.Sprintf("http://localhost:%d/v1/models", r.cfg.HTTPPort))
		if err != nil {
			return false
		}
		defer func() { _ = resp.Body.Close() }()
		body, err := io.ReadAll(resp.Body)
		return err == nil && (resp.StatusCode == http.StatusOK || len(body) > 0)
	}, r.cfg.TestConfig.ReadyTimeout, time.Second).Should(gomega.BeTrue())
	if r.cfg.HAMode == HAModeAllActive {
		r.waitForAllEPPsToDiscoverPods()
		return
	}
	metrics.WaitForEPPToDiscoverPods(r.cfg.TestConfig, r.cfg.MetricsPort, r.PoolName)
}

func (r *Router) waitForAllEPPsToDiscoverPods() {
	cfg := r.cfg.TestConfig
	ginkgo.By("Waiting for every all-active EPP to discover pool members")
	gomega.Eventually(func() error {
		pods := &corev1.PodList{}
		if err := cfg.K8sClient.List(cfg.Context, pods, client.InNamespace(r.cfg.Namespace), client.MatchingLabels(r.Selector)); err != nil {
			return err
		}
		ready := 0
		for i := range pods.Items {
			pod := &pods.Items[i]
			if !ReadyRouterPod(pod) {
				continue
			}
			ready++
			count, err := metrics.SumPodCounterMetric(cfg, r.cfg.Namespace, pod.Name, EPPMetricsPort, "llm_d_epp_ready_endpoints")
			if err != nil {
				return err
			}
			if count < 1 {
				return fmt.Errorf("EPP Pod %s reports %d ready endpoints", pod.Name, count)
			}
		}
		if ready == 0 {
			return fmt.Errorf("no Ready EPP Pods match %v", r.Selector)
		}
		return nil
	}, cfg.ReadyTimeout, time.Second).Should(gomega.Succeed())
}

func renderRouter(ctx context.Context, cfg Config, plugins string, replicas int, targetPorts []int32) (*Router, error) {
	imageValues, err := imageValues(cfg.EPPImage)
	if err != nil {
		return nil, err
	}
	ports := make([]map[string]int32, len(targetPorts))
	for i, port := range targetPorts {
		ports[i] = map[string]int32{"number": port}
	}
	// PriorityRouting sizes the StatefulSet of one mode, and HAMode wins the switch below, so a
	// suite that set both would silently get the other mode with a single replica.
	if cfg.PriorityRouting != nil && cfg.HAMode != "" && cfg.HAMode != HAModePriorityRouting {
		return nil, fmt.Errorf("PriorityRouting requires HAMode %q, got %q", HAModePriorityRouting, cfg.HAMode)
	}
	// The mode's own fields carry the size, so a count here is a size the render would drop.
	if cfg.PriorityRouting != nil && replicas > 1 {
		return nil, fmt.Errorf("PriorityRouting sizes the EPP StatefulSet from primaryReplicas and standbyReplicas, got replicas %d", replicas)
	}
	// router.epp.haMode selects the workload kind and leader election. The StatefulSet modes
	// size themselves and reject any other router.epp.replicas.
	eppValues := map[string]any{
		"image": imageValues, "replicas": replicas,
		"pluginsCustomConfig": map[string]string{"epp-config.yaml": plugins},
	}
	switch {
	case cfg.HAMode != "":
		eppValues["haMode"] = string(cfg.HAMode)
	case cfg.PriorityRouting != nil:
		eppValues["haMode"] = string(HAModePriorityRouting)
	case replicas > 1:
		eppValues["haMode"] = string(HAModeLeaderElected)
	}
	if cfg.PriorityRouting != nil {
		// The chart takes router.epp.replicas only as 1 under this mode.
		eppValues["replicas"] = 1
	}
	eppFlags := map[string]any{}
	if !cfg.EPPDrain {
		eppValues["lifecycle"] = map[string]any{}
		eppFlags["drain-timeout"] = "0"
	}
	if cfg.EPPDrainTimeout != "" {
		eppFlags["drain-timeout"] = cfg.EPPDrainTimeout
	}
	if cfg.EPPVerbosity > 0 {
		eppFlags["v"] = strconv.Itoa(cfg.EPPVerbosity)
	}
	if len(eppFlags) > 0 {
		eppValues["flags"] = eppFlags
	}
	if cr := cfg.CrossReplica; cr != nil {
		crossReplicaValues := map[string]any{"enabled": true}
		if cr.Type != "" {
			crossReplicaValues["type"] = cr.Type
		}
		if cr.P2P != nil {
			p2pValues := map[string]any{}
			if cr.P2P.ProtocolVersion != "" {
				p2pValues["protocolVersion"] = cr.P2P.ProtocolVersion
			}
			if cr.P2P.StateTTL != "" {
				p2pValues["stateTTL"] = cr.P2P.StateTTL
			}
			if len(p2pValues) > 0 {
				crossReplicaValues["p2p"] = p2pValues
			}
		}
		eppValues["crossReplica"] = crossReplicaValues
	}
	routerValues := map[string]any{
		"modelServers": map[string]any{"matchLabels": cfg.PodSelector, "targetPorts": ports},
		"epp":          eppValues,
	}
	proxyValues := map[string]any{}
	if cfg.ProxyMode != "" {
		proxyValues["mode"] = string(cfg.ProxyMode)
	}
	if cfg.FailOpen != nil {
		proxyValues["failOpen"] = *cfg.FailOpen
	}
	if cfg.HealthCheckInterval != "" {
		proxyValues["healthCheckInterval"] = cfg.HealthCheckInterval
	}
	if cfg.HealthCheckNoTrafficInterval != "" {
		proxyValues["healthCheckNoTrafficInterval"] = cfg.HealthCheckNoTrafficInterval
	}
	if pr := cfg.PriorityRouting; pr != nil {
		proxyValues["priorityRouting"] = map[string]any{
			"primaryReplicas": pr.PrimaryReplicas,
			"standbyReplicas": pr.StandbyReplicas,
		}
	}
	if len(proxyValues) > 0 {
		routerValues["proxy"] = proxyValues
	}
	values, err := yaml.Marshal(map[string]any{
		"router": routerValues,
	})
	if err != nil {
		return nil, err
	}
	//#nosec G204 -- fixed helm executable; release name, chart path and namespace are test-controlled config, without a shell
	command := exec.CommandContext(ctx, "helm", "template", cfg.ReleaseName, chartPath,
		"--namespace", cfg.Namespace, "-f", valuesPath, "-f", "-")
	command.Stdin = bytes.NewReader(values)
	var stderr bytes.Buffer
	command.Stderr = &stderr
	output, err := command.Output()
	if err != nil {
		return nil, fmt.Errorf("render standalone chart: %w: %s", err, stderr.String())
	}
	objects, err := manifest.DecodeCaseObjects(output, cfg.Namespace)
	if err != nil {
		return nil, err
	}
	router := &Router{objects: objects, cfg: cfg}
	for _, obj := range objects {
		switch obj.GetKind() {
		// The chart renders the EPP as a StatefulSet for priorityRouting or
		// gkePreferredBackends and the proxy as a Deployment, so the proxy
		// selector still discriminates.
		case testutils.KindDeployment, testutils.KindStatefulSet:
			if err := testutils.ApplyDeploymentOverrides(obj, cfg.DeploymentOverrides); err != nil {
				return nil, fmt.Errorf("apply deployment overrides to %s %s: %w", obj.GetKind(), obj.GetName(), err)
			}
			selector, _, err := unstructured.NestedStringMap(obj.Object, "spec", "selector", "matchLabels")
			if err != nil {
				return nil, err
			}
			if len(selector) == 0 {
				return nil, fmt.Errorf("%s %s has no spec.selector.matchLabels", obj.GetKind(), obj.GetName())
			}
			if _, isProxy := selector[proxySelectorKey]; isProxy {
				if router.ProxySelector != nil {
					return nil, errors.New("standalone chart must have at most one proxy Deployment")
				}
				proxyReplicas, _, err := unstructured.NestedInt64(obj.Object, "spec", "replicas")
				if err != nil {
					return nil, err
				}
				router.ProxySelector, router.proxyReplicas = selector, int(proxyReplicas)
				continue
			}
			if router.Selector != nil {
				return nil, errors.New("standalone chart must have one EPP workload")
			}
			eppReplicas, found, err := unstructured.NestedInt64(obj.Object, "spec", "replicas")
			if err != nil {
				return nil, err
			}
			if !found {
				eppReplicas = 1
			}
			router.Selector, router.eppWorkload, router.eppWorkloadKind = selector, obj.GetName(), obj.GetKind()
			router.eppReplicas = int(eppReplicas)
		case "InferencePool":
			router.PoolName = obj.GetName()
		}
	}
	if len(router.Selector) == 0 || router.PoolName == "" {
		return nil, errors.New("standalone chart must render an EPP selector and InferencePool")
	}
	if (cfg.ProxyMode == ProxyModeService) != (router.ProxySelector != nil) {
		return nil, fmt.Errorf("proxy mode %q rendered proxy selector %v", cfg.ProxyMode, router.ProxySelector)
	}
	if router.ProxySelector != nil && router.proxyReplicas < 1 {
		return nil, fmt.Errorf("proxy Deployment has %d replicas, want at least 1", router.proxyReplicas)
	}
	if cfg.MutateObjects != nil {
		mutated, err := cfg.MutateObjects(router.objects)
		if err != nil {
			return nil, err
		}
		router.objects = mutated
	}
	return router, nil
}

func imageValues(image string) (map[string]string, error) {
	if image == "" || strings.ContainsAny(image, "@ \t\n") {
		return nil, fmt.Errorf("EPP_IMAGE must be a tagged image name, got %q", image)
	}
	name, tag := image, "latest"
	if colon := strings.LastIndex(image, ":"); colon > strings.LastIndex(image, "/") {
		name, tag = image[:colon], image[colon+1:]
	}
	registry, repository := "docker.io", name
	if first, rest, found := strings.Cut(name, "/"); found {
		if strings.ContainsAny(first, ".:") || first == "localhost" {
			registry, repository = first, rest
		}
	} else {
		repository = "library/" + name
	}
	if name == "" || repository == "" || tag == "" {
		return nil, fmt.Errorf("invalid EPP_IMAGE %q", image)
	}
	return map[string]string{"registry": registry, "repository": repository, "tag": tag, "pullPolicy": "IfNotPresent"}, nil
}

// accessServices returns the test-only NodePort Services clients reach the
// router through. In sidecar mode one Service selects the router Pods. In
// service mode HTTP goes to the proxy Pods and metrics to the EPP Pods, so each
// gets its own Service.
func (r *Router) accessServices(namespace string, httpPort, metricsPort int) []*corev1.Service {
	httpServicePort := corev1.ServicePort{Name: "http", Port: 8081, TargetPort: intstr.FromInt32(8081), NodePort: int32(httpPort)}                              //#nosec G115 -- test-controlled port, always small
	metricsServicePort := corev1.ServicePort{Name: "metrics", Port: EPPMetricsPort, TargetPort: intstr.FromInt32(EPPMetricsPort), NodePort: int32(metricsPort)} //#nosec G115 -- test-controlled port, always small
	if r.ProxySelector == nil {
		return []*corev1.Service{accessService(namespace, "router-access", r.Selector, httpServicePort, metricsServicePort)}
	}
	return []*corev1.Service{
		accessService(namespace, "router-access", r.ProxySelector, httpServicePort),
		accessService(namespace, "router-metrics-access", r.Selector, metricsServicePort),
	}
}

func accessService(namespace, name string, selector map[string]string, ports ...corev1.ServicePort) *corev1.Service {
	return &corev1.Service{
		TypeMeta:   metav1.TypeMeta{APIVersion: "v1", Kind: "Service"},
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: namespace},
		Spec:       corev1.ServiceSpec{Type: corev1.ServiceTypeNodePort, Selector: selector, Ports: ports},
	}
}

// waitForReadyPods blocks until want live Pods match selector and all are Ready.
func waitForReadyPods(cfg Config, selector map[string]string, want int) {
	gomega.Eventually(func() error {
		pods := &corev1.PodList{}
		if err := cfg.TestConfig.K8sClient.List(cfg.TestConfig.Context, pods, client.InNamespace(cfg.Namespace), client.MatchingLabels(selector)); err != nil {
			return err
		}
		ready := 0
		for _, pod := range pods.Items {
			if ReadyRouterPod(&pod) {
				ready++
			}
		}
		if ready != want {
			return fmt.Errorf("%d of %d Pods matching %v are Ready", ready, want, selector)
		}
		return nil
	}, cfg.TestConfig.ReadyTimeout, cfg.TestConfig.Interval).Should(gomega.Succeed())
}

// WaitForReadyLeader blocks until replicas live router Pods exist and exactly
// one is Ready, then returns that leader Pod.
func WaitForReadyLeader(cfg Config, replicas int, namespace string, selector map[string]string) *corev1.Pod {
	var leaderPod *corev1.Pod
	gomega.Eventually(func() error {
		podList := &corev1.PodList{}
		if err := cfg.TestConfig.K8sClient.List(cfg.TestConfig.Context, podList, client.InNamespace(namespace), client.MatchingLabels(selector)); err != nil {
			return err
		}
		var err error
		leaderPod, err = readyLeader(podList.Items, replicas)
		return err
	}, cfg.TestConfig.ReadyTimeout, cfg.TestConfig.Interval).Should(gomega.Succeed())
	return leaderPod
}

// ReadyRouterPod reports whether every container of a router Pod is running
// and Ready: Envoy and EPP in sidecar mode, or the single container of an EPP
// or proxy Pod in service mode.
func ReadyRouterPod(pod *corev1.Pod) bool {
	if pod.DeletionTimestamp != nil || pod.Status.Phase != corev1.PodRunning || !allContainersStarted(pod) {
		return false
	}
	for _, container := range pod.Status.ContainerStatuses {
		if !container.Ready || container.State.Running == nil {
			return false
		}
	}
	for _, condition := range pod.Status.Conditions {
		if condition.Type == corev1.PodReady && condition.Status == corev1.ConditionTrue {
			return true
		}
	}
	return false
}

func readyLeader(pods []corev1.Pod, replicas int) (*corev1.Pod, error) {
	live, ready := 0, 0
	var leader *corev1.Pod
	for _, pod := range pods {
		if pod.DeletionTimestamp != nil {
			continue
		}
		live++
		if pod.Status.Phase != corev1.PodRunning || !allContainersStarted(&pod) {
			return nil, fmt.Errorf("router Pod %s has not started all containers", pod.Name)
		}
		for _, container := range pod.Status.ContainerStatuses {
			if container.State.Running == nil || (container.Name == "envoy-proxy" && !container.Ready) {
				return nil, fmt.Errorf("router container %s/%s is not running", pod.Name, container.Name)
			}
		}
		if ReadyRouterPod(&pod) {
			ready++
			leader = pod.DeepCopy()
		}
	}
	if live != replicas || ready != 1 {
		return nil, fmt.Errorf("router has %d live Pods and %d Ready Pods, want %d and 1", live, ready, replicas)
	}
	return leader, nil
}

// allContainersStarted reports whether the kubelet reports a status for every
// container in the Pod spec.
func allContainersStarted(pod *corev1.Pod) bool {
	return len(pod.Status.ContainerStatuses) > 0 && len(pod.Status.ContainerStatuses) == len(pod.Spec.Containers)
}

type forwardProcess struct {
	done <-chan struct{}
	stop func()
}

type routerPortForward struct {
	podUID  types.UID
	process *forwardProcess
	start   func(context.Context, *corev1.Pod) (*forwardProcess, error)
	// anyReady follows any one Ready Pod. Otherwise exactly one Pod, the
	// leader, may be Ready.
	anyReady bool
}

func (f *routerPortForward) close() {
	if f.process != nil {
		f.process.stop()
		<-f.process.done
		f.process = nil
		f.podUID = ""
	}
}

func (f *routerPortForward) reconcile(ctx context.Context, pods []corev1.Pod) error {
	var leader *corev1.Pod
	for i := range pods {
		pod := &pods[i]
		if !ReadyRouterPod(pod) {
			continue
		}
		if f.anyReady {
			// Keep the Pod already forwarded to while it stays Ready, else take the first.
			if leader == nil || pod.UID == f.podUID {
				leader = pod.DeepCopy()
			}
			continue
		}
		if leader != nil {
			f.close()
			return errors.New("multiple Ready router Pods")
		}
		leader = pod.DeepCopy()
	}
	if f.process != nil {
		select {
		case <-f.process.done:
			f.close()
		default:
		}
	}
	if leader == nil || leader.UID != f.podUID {
		f.close()
	}
	if leader == nil || f.process != nil {
		return nil
	}
	process, err := f.start(ctx, leader)
	if err != nil {
		return err
	}
	f.process, f.podUID = process, leader.UID
	return nil
}

// startPortForward follows a Ready Pod matching selector with a kubectl
// port-forward subprocess for ports (local:remote) and returns a function that
// stops it. With anyReady false it follows the single Ready leader.
func startPortForward(cfg Config, selector map[string]string, anyReady bool, ports ...string) func() {
	ctx, cancel := context.WithCancel(cfg.TestConfig.Context)
	done := make(chan struct{})
	forward := &routerPortForward{anyReady: anyReady, start: func(ctx context.Context, pod *corev1.Pod) (*forwardProcess, error) {
		args := append([]string{"port-forward", "pod/" + pod.Name}, ports...)
		args = append(args, "--context="+cfg.K8sContext, "--namespace="+cfg.Namespace, "--address=127.0.0.1")
		//#nosec G204 -- Fixed kubectl executable; API Pod names, integer ports and test settings are separate argv, without a shell.
		command := exec.CommandContext(ctx, "kubectl", args...)
		command.Stdout, command.Stderr = ginkgo.GinkgoWriter, ginkgo.GinkgoWriter
		if err := command.Start(); err != nil {
			return nil, err
		}
		exited := make(chan struct{})
		go func() {
			_ = command.Wait()
			close(exited)
		}()
		return &forwardProcess{done: exited, stop: func() { _ = command.Process.Kill() }}, nil
	}}
	go func() {
		defer close(done)
		defer forward.close()
		ticker := time.NewTicker(cfg.TestConfig.Interval)
		defer ticker.Stop()
		for {
			pods := &corev1.PodList{}
			err := cfg.TestConfig.K8sClient.List(ctx, pods, client.InNamespace(cfg.Namespace), client.MatchingLabels(selector))
			if err == nil {
				err = forward.reconcile(ctx, pods.Items)
			}
			if err != nil && ctx.Err() == nil {
				ginkgo.GinkgoLogr.Error(err, "Router port-forward will retry")
			}
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
			}
		}
	}()
	return func() {
		cancel()
		<-done
	}
}
