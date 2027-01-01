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
	"context"
	"fmt"
	"net/http"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"github.com/onsi/gomega/gexec"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	inferenceapi "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/test/coordinator/e2e/internal/e2eutil"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

// coordinatorComponentDocs renders the coordinator component once per process.
// Its output depends only on the manifest tree, and both the per-group Services
// and the per-spec Deployment are sliced out of the same render.
var coordinatorComponentDocs = sync.OnceValue(func() []string {
	return e2eutil.RunKustomize(coordinatorComponentDir)
})

// portForwardExitTimeout bounds each wait for the port-forward process to exit,
// first after SIGTERM and then after SIGKILL.
const portForwardExitTimeout = 30 * time.Second

// fastDeploymentOverrides bounds pod shutdown and probe intervals on
// Deployments created by this suite without editing shared dev manifests.
func fastDeploymentOverrides() testutils.DeploymentOverrides {
	return testutils.DeploymentOverrides{
		TerminationGracePeriodSeconds: ptr.To(int64(1)),
		ProbePeriodSeconds:            1,
	}
}

// stopPortForward stops the port-forward process and waits for it to exit, so
// the next port-forward on this process can rebind the same host port: a bind
// that fails surfaces only as a waitForCoordinatorReady timeout. It sends
// SIGKILL if SIGTERM does not stop the process within portForwardExitTimeout.
// It returns an error if the process is still running after SIGKILL, and does
// not assert, so the caller can finish its teardown before it fails.
func stopPortForward(session *gexec.Session) error {
	session.Terminate()
	select {
	case <-session.Exited:
		return nil
	case <-time.After(portForwardExitTimeout):
	}
	ginkgo.By("Port-forward did not exit after SIGTERM, sending SIGKILL")
	session.Kill()
	select {
	case <-session.Exited:
		return nil
	case <-time.After(portForwardExitTimeout):
		return fmt.Errorf("port-forward did not exit %s after SIGKILL", portForwardExitTimeout)
	}
}

// createEnvoy applies the active topology's Envoy routing ConfigMap plus the
// shared Envoy Deployment and Service in nsName, the agentgateway manifest
// when E2E_GATEWAY=agentgateway, or the router Service when E2E_GATEWAY=router.
// It appends created ids to objects without waiting for Deployment readiness;
// callers wait via podsInDeploymentsReady.
func createEnvoy(nsName string, objects *[]string) {
	infraSubs := map[string]string{
		"${NAMESPACE}":       nsName,
		"${ENVOY_NODE_PORT}": strconv.Itoa(getGatewayNodePort()),
	}
	if gatewayKind == gatewayRouter {
		ginkgo.By("Applying the router Service from " + routerManifest)
		docs := e2eutil.FilterKinds(testutils.ReadYaml(routerManifest), "Deployment")
		createOwned(nsName, e2eutil.SubstituteMany(docs, infraSubs), objects)
		return
	}
	if gatewayKind == gatewayAgentgateway {
		infraSubs["${EPP_NAME}"] = eppName
		ginkgo.By("Applying agentgateway from " + agentgatewayManifest)
		applyManifest(nsName, agentgatewayManifest, infraSubs, objects)
		return
	}
	manifest := envoyManifest
	if threeEPP {
		manifest = envoy3EPPManifest
		infraSubs["${EPP_NAME_ENCODE}"] = eppNameEncode
		infraSubs["${EPP_NAME_PREFILL}"] = eppNamePrefill
		infraSubs["${EPP_NAME_DECODE}"] = eppNameDecode
	} else {
		infraSubs["${EPP_NAME}"] = eppName
	}

	ginkgo.By("Applying Envoy routing ConfigMap from " + manifest)
	applyManifest(nsName, manifest, infraSubs, objects)
	ginkgo.By("Applying shared Envoy Deployment and Service from " + sharedEnvoyManifest)
	applyManifest(nsName, sharedEnvoyManifest, infraSubs, objects)
}

// forwardGateway forwards the gateway port on an existing cluster, where the
// kind nodePort mapping is unavailable, and returns the session. It returns
// nil on a suite-owned kind cluster.
func forwardGateway(nsName string) *gexec.Session {
	if k8sContext == "" {
		return nil
	}
	//nolint:gosec // G204: fixed kubectl executable; ports, context and namespace are separate argv, without a shell
	command := exec.Command("kubectl", "port-forward", "service/"+gatewayKind,
		strconv.Itoa(getGatewayPort())+":8081",
		"--context="+k8sContext, "--namespace="+nsName)
	portForwardSession, err := gexec.Start(command, ginkgo.GinkgoWriter, ginkgo.GinkgoWriter)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	return portForwardSession
}

// testWrapper wraps a group of specs with the setup and teardown they share:
// the namespace, the gateway, and the Services/ServiceAccounts/RBAC the per-spec
// workload binds to. It is used as a wrapper of the function passed to
// ginkgo.When calls. Ginkgo hands an Ordered group to a single process
// start-to-finish, so the group must carry the ginkgo.Ordered decorator both to
// keep it on the process that set its gateway up and to enable BeforeAll/AfterAll.
func testWrapper(test func()) func() {
	var (
		nsName           string
		createdNameSpace bool

		envoyObjects       []string
		stableInfraObjects []string
		portForwardSession *gexec.Session
	)
	return func() {
		ginkgo.BeforeAll(func() {
			// The tracker outlives a spec whose AfterEach did not drain it (an
			// interrupt, a failed delete, or the keepClusterOnFailure return
			// below), and this group repeats the object names, so start from empty.
			specWorkload = nil
			nsName = nextGroupNamespace()
			createdNameSpace = testutils.SetupNamespace(testConfig, nsName)
			createEnvoy(nsName, &envoyObjects)
			createStableInfra(nsName, &stableInfraObjects)
			podsInDeploymentsReady(nsName, envoyObjects)
			// waitForCoordinatorReady forwards to the router per spec.
			if gatewayKind != gatewayRouter {
				portForwardSession = forwardGateway(nsName)
			}
		})

		ginkgo.AfterEach(func() {
			if ginkgo.CurrentSpecReport().Failed() {
				// Dump the workload before the deletes below remove it.
				testutils.DumpPodsAndLogs(testConfig, nsName, testutils.WithFullLogs())
				dumpGWExtProcStats(nsName)
				if keepClusterOnFailure {
					return
				}
			}
			deleteSpecWorkload(nsName)
		})

		ginkgo.AfterAll(func() {
			if portForwardSession != nil {
				err := stopPortForward(portForwardSession)
				// A port-forward that did not exit still holds the host port, so
				// fail this group instead of the next. Deferred so the teardown
				// below runs first.
				defer gomega.Expect(err).NotTo(gomega.HaveOccurred())
			}
			// Without ginkgo.ContinueOnFailure, an Ordered group stops at its first
			// failed spec and runs AfterAll in that spec, so CurrentSpecReport
			// reflects the whole group.
			if ginkgo.CurrentSpecReport().Failed() && keepClusterOnFailure {
				return
			}
			// Deleting the namespace reaps every object in it, so the per-object
			// deletes with their serial NotFound waits are only needed when the
			// namespace is not ours to delete.
			if createdNameSpace {
				testutils.DeleteNamespace(testConfig, nsName)
				return
			}
			testutils.DeleteObjects(testConfig, stableInfraObjects, nsName)
			testutils.DeleteObjects(testConfig, envoyObjects, nsName)
		})

		test()
	}
}

// specWorkload holds the ids of the per-spec workload (InferencePool, EPPs,
// model servers, coordinator) in creation order. The specs create it (see
// createTracked and createOwned) and the group's AfterEach deletes it. Draining
// after each spec keeps the next spec from adopting these objects on
// AlreadyExists, since it repeats their names. Ginkgo hands an Ordered group to
// one process start to finish and runs its specs one at a time, so the tracker
// holds one spec's workload.
var specWorkload []string

// deleteSpecWorkload deletes the tracked per-spec objects and clears the
// tracker. It deletes in reverse creation order, so each object goes before the
// one it was created for: the coordinator ahead of the workers it drives, the
// pool last.
func deleteSpecWorkload(nsName string) {
	objects := slices.Clone(specWorkload)
	slices.Reverse(objects)
	testutils.DeleteObjects(testConfig, objects, nsName)
	specWorkload = nil
}

// createCRDs installs the GIE CRDs used for testing. The ids are discarded: the
// suite installs CRDs only on a kind cluster it owns, and deleting that cluster
// reclaims them.
func createCRDs() {
	ginkgo.By("Installing GIE CRDs from " + crdGIEPath)
	gieCRDs := e2eutil.RunKustomize(crdGIEPath)
	_ = testutils.CreateObjsFromYaml(testConfig, gieCRDs, "")
}

// createEndPointPickers creates each EPP's scheduling ConfigMap and Deployment
// for the active topology without waiting for readiness, returning the created
// object ids. The single-EPP topology creates one EPP from eppConfig; the 3-EPP
// topology creates one per role, each from its role config with a per-role
// ConfigMap. When grpcParsers is true, each config uses withGRPCParsers. It
// appends the created ids to specWorkload.
func createEndPointPickers(nsName string, grpcParsers bool) []string {
	epps := eppsToCreate()
	created := make([]string, 0, len(epps))
	for _, e := range epps {
		if grpcParsers {
			e.config = withGRPCParsers(e.config)
		}
		created = append(created, createOneEndPointPicker(nsName, e)...)
	}
	return created
}

// createOneEndPointPicker creates a single EPP's ConfigMap and Deployment
// without waiting for readiness, returning the created Deployment object ids.
// In the 3-EPP topology each role gets its own ConfigMap (epp-config-<role>)
// and the shared Deployment's config volume is retargeted to it (see
// renameEPPConfigVolume), so the three EPPs do not share one ConfigMap.
func createOneEndPointPicker(nsName string, e roleEPP) []string {
	cmName := "epp-config"
	if threeEPP {
		cmName = "epp-config-" + e.role
	}
	createEPPConfigMap(nsName, cmName, e.config)
	specWorkload = append(specWorkload, "ConfigMap/"+cmName)

	// eppManifest is the EPP Deployment only (see createStableInfra).
	docs := testutils.ReadYaml(eppManifest)
	docs = e2eutil.SubstituteMany(docs, eppSubstitutionsFor(nsName, e.eppName, e.poolName))
	if threeEPP {
		docs = renameEPPConfigVolume(docs, cmName)
	}
	docs = addEPPArgs(docs)
	return createTracked(nsName, docs, &specWorkload)
}

// renameEPPConfigVolume retargets the EPP Deployment's config volume, volume
// mount, and ConfigMap reference from the shared "epp-config" name to cmName so
// each 3-EPP role mounts its own ConfigMap. It matches only the "name: epp-config"
// line endings, leaving the "/etc/epp/epp-config.yaml" mount path and ConfigMap
// key (still keyed "epp-config.yaml") untouched. The match count is asserted so a
// formatting change in the shared manifest fails here instead of silently
// no-opping and leaving all three roles pointed at the wrong ConfigMap.
func renameEPPConfigVolume(docs []string, cmName string) []string {
	const oldRef = "name: epp-config\n"
	out := make([]string, len(docs))
	matches := 0
	for i, d := range docs {
		matches += strings.Count(d, oldRef)
		out[i] = strings.ReplaceAll(d, oldRef, "name: "+cmName+"\n")
	}
	gomega.Expect(matches).To(gomega.Equal(3),
		"expected 3 %q references (volume, volumeMount, configMap) in the EPP Deployment; the shared manifest format may have changed", oldRef)
	return out
}

// addEPPArgs adds --enable-endpoints-api for waitForWorkerRoles. Agentgateway
// uses plaintext gRPC and also needs --secure-serving=false. Envoy health
// checks the EPP over gRPC on its ext_proc port, which answers only with
// --health-checking, as the charts set it. Requiring the anchor to match once
// prevents a manifest change from silently omitting or duplicating the flags.
func addEPPArgs(docs []string) []string {
	const anchor = "        - --allow-experimental-plugins=true\n"
	args := anchor + "        - --enable-endpoints-api\n"
	switch gatewayKind {
	case gatewayAgentgateway:
		args += "        - --secure-serving=false\n"
	case gatewayEnvoy:
		args += "        - --health-checking\n"
	}
	out := make([]string, len(docs))
	matches := 0
	for i, d := range docs {
		matches += strings.Count(d, anchor)
		out[i] = strings.ReplaceAll(d, anchor, args)
	}
	gomega.Expect(matches).To(gomega.Equal(1),
		"expected 1 %q arg in the EPP Deployment; the shared manifest format may have changed", anchor)
	return out
}

// createInferencePool creates the InferencePool(s) for the active topology: one
// pool covering all three worker roles (single-EPP), or one role-scoped pool per
// role (3-EPP). When toDelete is set, the existing pool(s) are removed first so
// the test starts clean. When appProtocol is non-empty, it sets spec.appProtocol
// on each pool (overriding the CRD default of http). It appends the created ids
// to specWorkload.
func createInferencePool(nsName string, toDelete bool, appProtocol inferenceapi.AppProtocol) {
	if toDelete {
		for _, name := range poolNames() {
			deletePoolIfExists(nsName, name)
		}
	}

	subs := eppSubstitutionsFor(nsName, eppName, poolNameBase)
	// TARGET_PORTS is a YAML block-sequence fragment for the pool manifest's
	// targetPorts field, at that field's 2-space indentation. The coordinator's
	// vLLM workers all listen on 8000.
	subs["${TARGET_PORTS}"] = "\n  - number: 8000"
	manifest := poolManifest
	if threeEPP {
		manifest = pool3EPPManifest
		subs["${EPP_NAME_ENCODE}"] = eppNameEncode
		subs["${EPP_NAME_PREFILL}"] = eppNamePrefill
		subs["${EPP_NAME_DECODE}"] = eppNameDecode
		subs["${POOL_NAME_ENCODE}"] = poolNameEncode
		subs["${POOL_NAME_PREFILL}"] = poolNamePrefill
		subs["${POOL_NAME_DECODE}"] = poolNameDecode
	}
	docs := testutils.ReadYaml(manifest)
	docs = e2eutil.SubstituteMany(docs, subs)
	if appProtocol != "" {
		docs = setPoolAppProtocol(docs, appProtocol, len(poolNames()))
	}
	createTracked(nsName, docs, &specWorkload)
}

// setPoolAppProtocol inserts spec.appProtocol into every InferencePool document
// and asserts the expected match count so a manifest formatting change cannot
// silently leave pools on the CRD default of http.
func setPoolAppProtocol(docs []string, appProtocol inferenceapi.AppProtocol, want int) []string {
	const anchor = "\nspec:\n"
	replacement := "\nspec:\n  appProtocol: " + string(appProtocol) + "\n"
	out := make([]string, len(docs))
	matches := 0
	for i, d := range docs {
		matches += strings.Count(d, anchor)
		out[i] = strings.ReplaceAll(d, anchor, replacement)
	}
	gomega.Expect(matches).To(gomega.Equal(want),
		"expected %d %q blocks in the InferencePool manifest; the manifest format may have changed", want, anchor)
	return out
}

// deletePoolIfExists removes the named InferencePool when present so a rerun
// against a persistent cluster starts clean. testutils.DeleteObjects asserts
// the object exists, so a fresh cluster needs the existence check first.
func deletePoolIfExists(nsName, name string) {
	pool := &inferenceapi.InferencePool{}
	err := testConfig.K8sClient.Get(testConfig.Context,
		types.NamespacedName{Namespace: nsName, Name: name}, pool)
	if apierrors.IsNotFound(err) {
		return
	}
	gomega.Expect(err).NotTo(gomega.HaveOccurred(), "checking InferencePool %s", name)
	testutils.DeleteObjects(testConfig, []string{"InferencePool/" + name}, nsName)
}

// createModelServers deploys the vLLM encode/prefill/decode workers from the
// coordinator-epd kustomize environment with the given per-type replica counts
// without waiting for readiness, returning the created object ids. It appends
// the created ids to specWorkload. A non-empty encodeExtraArgs or decodeExtraArgs
// replaces the extra vLLM args of these workers.
func createModelServers(nsName string, encodeReplicas, prefillReplicas, decodeReplicas int, encodeExtraArgs, decodeExtraArgs string) []string {
	docs := modelServerDocs(nsName, encodeReplicas, prefillReplicas, decodeReplicas, encodeExtraArgs, decodeExtraArgs)
	return createTracked(nsName, docs, &specWorkload)
}

func modelServerDocs(nsName string, encodeReplicas, prefillReplicas, decodeReplicas int, encodeExtraArgs, decodeExtraArgs string) []string {
	subs := allSubstitutions(nsName)
	subs["${VLLM_REPLICA_COUNT_E}"] = strconv.Itoa(encodeReplicas)
	subs["${VLLM_REPLICA_COUNT_P}"] = strconv.Itoa(prefillReplicas)
	subs["${VLLM_REPLICA_COUNT_D}"] = strconv.Itoa(decodeReplicas)
	if encodeExtraArgs != "" {
		subs["${VLLM_EXTRA_ARGS_E}"] = encodeExtraArgs
	}
	if decodeExtraArgs != "" {
		subs["${VLLM_EXTRA_ARGS_D}"] = decodeExtraArgs
	}

	docs := e2eutil.RunKustomize(epdPoolsKustomizeDir)
	docs = e2eutil.SubstituteMany(docs, subs)
	docs = e2eutil.RemoveEmptyArgs(docs)
	return e2eutil.RemoveEmptyLabels(docs)
}

// createCoordinator builds the coordinator ConfigMap from the given pipeline
// config and deploys the coordinator Deployment without waiting for readiness,
// returning the created object ids. It appends the created ids to specWorkload.
func createCoordinator(nsName, config string) []string {
	coordinatorYAML := e2eutil.SubstituteMany([]string{config}, map[string]string{
		"${NAMESPACE}":        nsName,
		"${RENDER_NAMESPACE}": baseNsName,
		"${VLLM_RENDER_PORT}": vllmRenderPort,
		"${GATEWAY_SERVICE}":  gatewayKind,
	})[0]
	cm := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "llm-d-coordinator-config",
			Namespace: nsName,
		},
		Data: map[string]string{"coordinator.yaml": coordinatorYAML},
	}
	err := testConfig.K8sClient.Create(testConfig.Context, cm)
	if err != nil && !apierrors.IsAlreadyExists(err) {
		gomega.Expect(err).NotTo(gomega.HaveOccurred(), "creating coordinator ConfigMap")
	}
	specWorkload = append(specWorkload, "ConfigMap/llm-d-coordinator-config")

	// Only the Deployment is created per spec (see createStableInfra).
	docs := e2eutil.FilterKinds(coordinatorComponentDocs(), "ConfigMap", "Service", "ServiceAccount")
	docs = e2eutil.SubstituteMany(docs, coordinatorSubstitutions())
	docs = e2eutil.RemoveEmptyArgs(docs)

	return createTracked(nsName, docs, &specWorkload)
}

// createRouter builds the router-config ConfigMap from routerConfig and
// routerEPPConfig (or its withGRPCParsers variant when grpcParsers is true),
// tracks the ConfigMap and Deployment in specWorkload, and returns the
// Deployment id without waiting for readiness.
func createRouter(nsName, routerConfig string, grpcParsers bool) []string {
	routerYAML := e2eutil.SubstituteMany([]string{routerConfig}, map[string]string{
		"${NAMESPACE}":        nsName,
		"${RENDER_NAMESPACE}": baseNsName,
		"${VLLM_RENDER_PORT}": vllmRenderPort,
	})[0]
	eppYAML := routerEPPConfig
	if grpcParsers {
		eppYAML = withGRPCParsers(eppYAML)
	}
	cm := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{
			Name:      "router-config",
			Namespace: nsName,
		},
		Data: map[string]string{"router.yaml": routerYAML, "epp-config.yaml": eppYAML},
	}
	gomega.Expect(testConfig.K8sClient.Create(testConfig.Context, cm)).To(gomega.Succeed(), "creating router ConfigMap")
	specWorkload = append(specWorkload, "ConfigMap/router-config")

	// Only the Deployment is created per spec (see createEnvoy).
	docs := e2eutil.FilterKinds(testutils.ReadYaml(routerManifest), "Service")
	docs = e2eutil.SubstituteMany(docs, map[string]string{"${ROUTER_IMAGE}": routerImage})
	return createOwned(nsName, docs, &specWorkload)
}

// The Service outlives the per-spec Deployment. Wait for the new pod
// to become reachable through the same route as the test request.
func waitForCoordinatorReady() {
	if gatewayKind != gatewayRouter {
		waitForPhaseRoutesReady()
	} else if session := forwardGateway(getNamespace()); session != nil {
		// A port-forward binds to the pod it resolves at start, and the router
		// pod lives for one spec.
		ginkgo.DeferCleanup(stopPortForward, session)
	}

	ginkgo.By("Waiting for coordinator to be reachable via gateway")
	gomega.Eventually(func() bool {
		return pollReady(gatewayBaseURL()+"/readyz", nil)
	}, readyTimeout, defaultInterval).Should(gomega.BeTrue(), "coordinator should be reachable via gateway within the ready timeout")
}

// waitForPhaseRoutesReady polls a model server's /health through each phase
// route until it returns 200. Those routes run ext_proc against the EPP, which
// the coordinator's /readyz route skips, so a Deployment-ready EPP can still
// fail a phase call while the gateway's ext_proc stream or the EPP's datastore is
// not yet usable. A bodyless GET makes the EPP pick a random pool endpoint.
func waitForPhaseRoutesReady() {
	ginkgo.By("Waiting for each phase route to reach a model server through the EPP")
	for _, phase := range []string{gateway.PhaseEncode, gateway.PhasePrefill, gateway.PhaseDecode} {
		header := http.Header{reqcommon.EPPProfileHeaderKey: []string{phase}}
		gomega.Eventually(func() bool {
			return pollReady(gatewayBaseURL()+"/health", header)
		}, readyTimeout, defaultInterval).Should(gomega.BeTrue(),
			"%s route should reach a model server through the EPP within the ready timeout", phase)
	}
}

// dumpGWExtProcStats prints the gateway's ext_proc filter and EPP cluster stats
// (stream failures, connect failures, healthy members). Envoy answers a failed
// ext_proc call with an empty 500 that no EPP or access log line explains, so
// these counters are what separate an unhealthy EPP from a failed connect or a
// reset stream. agentgateway has no equivalent ext_proc counters and cmd/router
// has no ext_proc hop, so for those it only logs that none are available.
func dumpGWExtProcStats(nsName string) {
	if gatewayKind != gatewayEnvoy {
		ginkgo.GinkgoWriter.Printf("ext_proc stats are not available for %s\n", gatewayKind)
		return
	}
	ctx, cancel := context.WithTimeout(testConfig.Context, 10*time.Second)
	defer cancel()
	pods, err := testConfig.KubeCli.CoreV1().Pods(nsName).List(ctx, metav1.ListOptions{LabelSelector: "app=envoy"})
	if err != nil {
		ginkgo.GinkgoWriter.Printf("Failed to list Envoy pods: %v\n", err)
		return
	}
	for i := range pods.Items {
		name := pods.Items[i].Name
		out, err := testConfig.KubeCli.CoreV1().Pods(nsName).
			ProxyGet("http", name, "19001", "/stats/prometheus", map[string]string{"filter": "ext_proc"}).
			DoRaw(ctx)
		if err != nil {
			ginkgo.GinkgoWriter.Printf("Failed to fetch Envoy stats from %s: %v\n", name, err)
			continue
		}
		ginkgo.GinkgoWriter.Printf("--- Envoy ext_proc stats: %s ---\n%s\n", name, out)
	}
}

// pollReady reports whether a GET on url with the given headers returns HTTP 200
// within the client timeout.
func pollReady(url string, header http.Header) bool {
	req, err := http.NewRequest(http.MethodGet, url, nil)
	if err != nil {
		return false
	}
	req.Header = header
	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	_ = resp.Body.Close()
	return resp.StatusCode == http.StatusOK
}

func createEPPConfigMap(nsName, name, content string) {
	cm := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: nsName,
		},
		Data: map[string]string{"epp-config.yaml": content},
	}
	err := testConfig.K8sClient.Create(testConfig.Context, cm)
	if err != nil && !apierrors.IsAlreadyExists(err) {
		gomega.Expect(err).NotTo(gomega.HaveOccurred(), "creating ConfigMap %s", name)
	}
}

// applyManifest reads a manifest, substitutes vars, and creates the objects in
// nsName, appending their ids to objects (see createTracked). It does not
// strip empty args: the manifests it applies (the gateway, the EPP's
// Deployment/RBAC/ServiceAccount/Service) carry no empty ${VLLM_EXTRA_ARGS_*}
// placeholders, and rbac.yaml's core API group ("") is a legitimate `- ""`
// that RemoveEmptyArgs would wrongly drop. The vLLM workers, which do need arg
// stripping, go through createModelServers instead.
func applyManifest(nsName, path string, subs map[string]string, objects *[]string) {
	docs := testutils.ReadYaml(path)
	docs = e2eutil.SubstituteMany(docs, subs)
	createTracked(nsName, docs, objects)
}

// createTracked decodes docs, applies fastDeploymentOverrides to each object,
// creates them in nsName without waiting for Deployment readiness, and appends
// each object's id to objects as soon as it exists. A failure partway through
// still leaves the already-created ids tracked for deletion, which matters when
// the suite did not create the namespace. Callers wait for Deployment readiness
// via podsInDeploymentsReady.
func createTracked(nsName string, docs []string, objects *[]string) []string {
	objs := testutils.CreateUnstructuredObjs(testConfig, docs)
	overrides := fastDeploymentOverrides()
	for _, obj := range objs {
		gomega.Expect(testutils.ApplyDeploymentOverrides(obj, overrides)).To(gomega.Succeed(),
			"applying deployment overrides to %s/%s", obj.GetKind(), obj.GetName())
	}
	return testutils.CreateObjsWithVerifier(testConfig, objs, nsName, func(kind string, clientObj client.Object) {
		*objects = append(*objects, kind+"/"+clientObj.GetName())
	})
}

// createOwned creates the router objects like createTracked, except that it
// fails on AlreadyExists instead of adopting the existing object, appends an
// object's id only after its create succeeds, and does not wait for the object
// to be readable. Teardown then never deletes an object the suite did not
// create.
func createOwned(nsName string, docs []string, objects *[]string) []string {
	objs := testutils.CreateUnstructuredObjs(testConfig, docs)
	overrides := fastDeploymentOverrides()
	ids := make([]string, 0, len(objs))
	for _, obj := range objs {
		id := obj.GetKind() + "/" + obj.GetName()
		gomega.Expect(testutils.ApplyDeploymentOverrides(obj, overrides)).To(gomega.Succeed(),
			"applying deployment overrides to %s", id)
		obj.SetNamespace(nsName)
		gomega.Expect(testConfig.K8sClient.Create(testConfig.Context, obj)).To(gomega.Succeed(), "creating %s", id)
		*objects = append(*objects, id)
		ids = append(ids, id)
	}
	return ids
}

var _ = ginkgo.Describe("Coordinator e2e - router object ownership", func() {
	ginkgo.It("fails on a pre-existing router object and leaves it in place", func() {
		if gatewayKind != gatewayRouter {
			ginkgo.Skip("router objects are created only with E2E_GATEWAY=" + gatewayRouter)
		}
		specWorkload = nil
		nsName := nextGroupNamespace()
		createdNamespace := testutils.SetupNamespace(testConfig, nsName)
		if createdNamespace {
			ginkgo.DeferCleanup(testutils.DeleteNamespace, testConfig, nsName)
		}
		existing := []client.Object{
			&corev1.Service{
				ObjectMeta: metav1.ObjectMeta{Name: gatewayRouter, Namespace: nsName},
				Spec:       corev1.ServiceSpec{Ports: []corev1.ServicePort{{Port: 8081}}},
			},
			&corev1.ServiceAccount{ObjectMeta: metav1.ObjectMeta{Name: gatewayRouter, Namespace: nsName}},
			&corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: "router-config", Namespace: nsName}},
		}
		for _, obj := range existing {
			gomega.Expect(testConfig.K8sClient.Create(testConfig.Context, obj)).To(gomega.Succeed())
			if !createdNamespace {
				uid := obj.GetUID()
				ginkgo.DeferCleanup(func() {
					err := testConfig.K8sClient.Delete(testConfig.Context, obj, client.Preconditions{UID: &uid})
					gomega.Expect(client.IgnoreNotFound(err)).To(gomega.Succeed())
				})
			}
		}

		var gateway, stableInfra []string
		gatewayErr := gomega.InterceptGomegaFailure(func() { createEnvoy(nsName, &gateway) })
		infraErr := gomega.InterceptGomegaFailure(func() { createStableInfra(nsName, &stableInfra) })
		routerErr := gomega.InterceptGomegaFailure(func() { createRouter(nsName, routerConfigFor(coordinatorConfigNIXL), false) })
		// Teardown runs before the error assertions, so a create that failed for
		// another reason leaves none of the objects created before it.
		deleteSpecWorkload(nsName)
		testutils.DeleteObjects(testConfig, stableInfra, nsName)
		testutils.DeleteObjects(testConfig, gateway, nsName)
		expectCollision := func(err error, what string) {
			gomega.ExpectWithOffset(1, err).To(gomega.MatchError(gomega.And(
				gomega.ContainSubstring("creating "+what), gomega.ContainSubstring("already exists"))))
		}
		expectCollision(gatewayErr, "Service/"+gatewayRouter)
		expectCollision(infraErr, "ServiceAccount/"+gatewayRouter)
		expectCollision(routerErr, "router ConfigMap")

		for _, obj := range existing {
			current := obj.DeepCopyObject().(client.Object)
			gomega.Expect(testConfig.K8sClient.Get(testConfig.Context, client.ObjectKeyFromObject(obj), current)).To(gomega.Succeed(),
				"teardown deleted the pre-existing %s", obj.GetName())
			gomega.Expect(current.GetUID()).To(gomega.Equal(obj.GetUID()),
				"teardown replaced the pre-existing %s", obj.GetName())
		}
	})
})

// createStableInfra creates the coordinator and EPP Services, ServiceAccounts,
// and RoleBindings the group's specs bind to. The gateway reaches the Services
// by DNS name (Envoy via STRICT_DNS clusters) and outlives the per-spec workload;
// recreating a Service each spec would rotate its ClusterIP and force the gateway
// to re-resolve, so only the Deployments behind them churn per spec. It appends
// to objects as it goes (see createTracked). When E2E_GATEWAY=router it creates
// only the router's ServiceAccount and RBAC, which are the EPP's because the
// router runs the EPP engine, and fails if one already exists (see createOwned).
func createStableInfra(nsName string, objects *[]string) {
	if gatewayKind == gatewayRouter {
		subs := eppSubstitutionsFor(nsName, gatewayRouter, poolNameBase)
		for _, manifest := range []string{eppRbacManifest, eppServiceAccountManifest} {
			createOwned(nsName, e2eutil.SubstituteMany(testutils.ReadYaml(manifest), subs), objects)
		}
		return
	}
	docs := e2eutil.FilterKinds(coordinatorComponentDocs(), "ConfigMap", "Deployment")
	docs = e2eutil.SubstituteMany(docs, coordinatorSubstitutions())
	docs = e2eutil.RemoveEmptyArgs(docs)
	createTracked(nsName, docs, objects)

	// Each EPP's RBAC, ServiceAccount, and Service come from the shared
	// inference-gateway component's split files; the Deployment is recreated per
	// spec in createEndPointPickers. In the 3-EPP topology this runs once per role.
	for _, e := range eppsToCreate() {
		subs := eppSubstitutionsFor(nsName, e.eppName, e.poolName)
		for _, manifest := range []string{eppRbacManifest, eppServiceAccountManifest, eppServicesManifest} {
			applyManifest(nsName, manifest, subs, objects)
		}
	}
}

func eppSubstitutionsFor(nsName, name, pool string) map[string]string {
	return map[string]string{
		"${EPP_NAME}":               name,
		"${POOL_NAME}":              pool,
		"${EPP_IMAGE}":              eppImage,
		"${NAMESPACE}":              nsName,
		"${METRICS_ENDPOINT_AUTH}":  "false",
		"${EPP_REPLICA_COUNT}":      "1",
		"${ENABLE_LEADER_ELECTION}": "false",
	}
}

// allSubstitutions returns the substitution map for the coordinator-epd kustomize
// environment (vLLM workers only), with the workers placed in nsName.
func allSubstitutions(nsName string) map[string]string {
	// The pipeline base64-inlines each image into the request body, and the dummy
	// tokenizer counts that blob as text: the largest test image is ~97k tokens,
	// far past the simulator's default 1024-token context. Every vLLM role raises
	// --max-model-len so the encode sub-request is not rejected as over-length.
	//
	// The workers run random mode for the same reason. Echo mode returns the
	// prompt as the response, which costs a second copy of it: an inlined image
	// needs twice ~97k tokens of context, past the raised --max-model-len, and it
	// also requires the output limit to reach the prompt length, which the specs'
	// max_tokens does not. No assertion here reads response content.
	vllmArgs := testutils.VLLMExtraArgs("--max-model-len=131072", testutils.VLLMStrictArg)
	// ${EPP_NAME} is the zmq endpoint the decode workers publish KV events to. In
	// the 3-EPP topology that is the decode EPP's Service.
	workerEPPName := eppName
	if threeEPP {
		workerEPPName = eppNameDecode
	}
	return map[string]string{
		"${POOL_NAME}":               poolNameBase,
		"${MODEL_NAME}":              modelName,
		"${VLLM_IMAGE}":              vllmSimImage,
		"${VLLM_RENDER_URL}":         fmt.Sprintf("http://vllm-render.%s.svc:%s", baseNsName, vllmRenderPort),
		"${VLLM_DATA_PARALLEL_SIZE}": "1",
		"${VLLM_REPLICA_COUNT_E}":    "1",
		"${VLLM_REPLICA_COUNT_P}":    "1",
		"${VLLM_REPLICA_COUNT_D}":    "1",
		"${VLLM_EXTRA_ARGS_E}":       vllmArgs,
		"${VLLM_EXTRA_ARGS_P}":       vllmArgs,
		"${VLLM_EXTRA_ARGS_D}":       vllmArgs,
		"${KV_CONNECTOR_TYPE}":       "",
		"${EC_CONNECTOR_TYPE}":       "",
		"${CONNECTOR_TYPE}":          "",
		"${VLLM_SIM_MODE}":           "random",
		"${KV_CACHE_ENABLED}":        "false",
		"${HF_TOKEN}":                "",
		"${EPP_NAME}":                workerEPPName,
		"${NAMESPACE}":               nsName,
		"${DECODE_ROLE}":             "decode",
	}
}

// coordinatorSubstitutions returns the substitution map for the coordinator
// component manifests.
func coordinatorSubstitutions() map[string]string {
	return map[string]string{
		"${COORDINATOR_IMAGE}": coordinatorImage,
	}
}

// rendererSubstitutions returns the substitution map for the vllm-render
// component manifests.
func rendererSubstitutions() map[string]string {
	return map[string]string{
		"${VLLM_RENDER_IMAGE}": vllmRenderImage,
		"${VLLM_RENDER_PORT}":  vllmRenderPort,
		"${MODEL_NAME}":        modelName,
	}
}

// createRenderer deploys the vllm-render component in nsName and waits for
// readiness.
func createRenderer(nsName string) []string {
	ginkgo.By("Deploying vllm-render in " + nsName)
	docs := testutils.ReadYaml(rendererManifest)
	docs = e2eutil.SubstituteMany(docs, rendererSubstitutions())
	docs = e2eutil.RemoveEmptyArgs(docs)
	objects := testutils.CreateObjsFromYaml(testConfig, docs, nsName)
	podsInDeploymentsReady(nsName, objects)
	return objects
}
