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

// Package coordinate2e runs end-to-end tests for the coordinator service
// against the e-p-d-pools topology: a single InferencePool covering the
// encode, prefill, and decode worker pods, served by one EPP that runs the
// scheduling profile named by each request's x-llm-d-epp-profile header, behind a
// standalone gateway routing on that same header, and the coordinator deployed
// as a pod. The gateway is a hand-rolled Envoy, or agentgateway with
// E2E_GATEWAY=agentgateway. With E2E_GATEWAY=router, one cmd/router pod runs
// the pipeline and the EPP engine in place of the gateway, the EPP, and the
// coordinator. No Istio, no Gateway/HTTPRoute CRDs.
package coordinate2e

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	"github.com/onsi/gomega/gexec"
	apiextv1 "k8s.io/apiextensions-apiserver/pkg/apis/apiextensions/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"sigs.k8s.io/controller-runtime/pkg/client/config"
	k8slog "sigs.k8s.io/controller-runtime/pkg/log"
	infextv1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	infextv1a2 "github.com/llm-d/llm-d-router/apix/v1alpha2"
	"github.com/llm-d/llm-d-router/pkg/epp/util/env"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	kindClusterName = "e2e-coordinator-tests"

	defaultReadyTimeout    = 10 * time.Minute
	defaultInterval        = 250 * time.Millisecond
	defaultGatewayHostPort = 30080

	poolNameBase = "qwen3-vl-2b-instruct-inference-pool"
	eppName      = "e2e-epp"

	// 3-EPP topology (E2E_EPP_TOPOLOGY=3epp): one role-scoped EPP and
	// InferencePool per phase. Each EPP name doubles as its Service and
	// InferencePool endpointPickerRef name.
	eppNameEncode  = "e2e-epp-encode"
	eppNamePrefill = "e2e-epp-prefill"
	eppNameDecode  = "e2e-epp-decode"

	poolNameEncode  = "qwen3-vl-2b-instruct-encode-pool"
	poolNamePrefill = "qwen3-vl-2b-instruct-prefill-pool"
	poolNameDecode  = "qwen3-vl-2b-instruct-decode-pool"

	// EPP resources are the shared inference-gateway component's split files.
	// Gateway/HTTPRoute manifests in that component are unused: the coordinator
	// e2e fronts the EPP with a standalone gateway (see gatewayKind).
	eppManifest               = "../../../e2e/artifacts/components/inference-gateway/deployment.yaml"
	poolManifest              = "../../../e2e/artifacts/components/inference-gateway/inference-pools.yaml"
	eppRbacManifest           = "../../../e2e/artifacts/components/inference-gateway/rbac.yaml"
	eppServiceAccountManifest = "../../../e2e/artifacts/components/inference-gateway/service-accounts.yaml"
	eppServicesManifest       = "../../../e2e/artifacts/components/inference-gateway/services.yaml"

	epdPoolsKustomizeDir    = "../../../e2e/artifacts/environments/dev/coordinator-epd"
	coordinatorComponentDir = "../../../e2e/artifacts/coordinator"
	rendererManifest        = "../../../e2e/artifacts/environments/dev/e2e-infra/vllm-render.yaml"

	envoyManifest = "../../../e2e/artifacts/environments/dev/coordinator-e2e-infra/envoy.yaml"

	// sharedEnvoyManifest holds the Envoy Deployment and Service, identical
	// across topologies; the per-topology manifests carry only the routing
	// ConfigMap it mounts.
	sharedEnvoyManifest = "../../../e2e/artifacts/environments/dev/coordinator-e2e-infra/shared-envoy-resources.yaml"

	// 3-EPP topology manifests: the Envoy that fans x-llm-d-epp-profile out to three
	// role-scoped ext_proc clusters, and the three role-scoped InferencePools.
	envoy3EPPManifest = "../../../e2e/artifacts/environments/dev/coordinator-e2e-infra/envoy-3-epp.yaml"
	pool3EPPManifest  = "../../../e2e/artifacts/environments/dev/coordinator-e2e-infra/inference-pools-3-epp.yaml"

	// agentgatewayManifest holds the agentgateway ConfigMap, Deployment and
	// Service used instead of the Envoy manifests when E2E_GATEWAY=agentgateway.
	agentgatewayManifest = "../../../e2e/artifacts/environments/dev/coordinator-e2e-infra/agentgateway.yaml"

	// routerManifest holds the cmd/router Deployment and Service used when
	// E2E_GATEWAY=router.
	routerManifest = "../../../e2e/artifacts/environments/dev/coordinator-e2e-infra/router.yaml"

	crdGIEPath = "../../../e2e/artifacts/components/crds-gie"

	// E2E_GATEWAY values; each is also the gateway's Service name. The router
	// Deployment, container, and ServiceAccount share the gatewayRouter name.
	gatewayEnvoy        = "envoy"
	gatewayAgentgateway = "agentgateway"
	gatewayRouter       = "router"
)

var (
	baseGatewayPort = env.GetEnvInt("E2E_GATEWAY_PORT", defaultGatewayHostPort, ginkgo.GinkgoLogr)

	testConfig *testutils.TestConfig

	keepClusterOnFailure = env.GetEnvBool("E2E_KEEP_CLUSTER_ON_FAILURE", false, ginkgo.GinkgoLogr)
	printLogs            = env.GetEnvBool("E2E_PRINT_LOGS", false, ginkgo.GinkgoLogr)

	// threeEPP selects the 3-EPP topology (one role-scoped EPP + InferencePool per
	// phase) instead of the default single-EPP topology. See envoy3EPPManifest and
	// the eppConfigLeastBusy (encode, decode) and eppConfigPrefill configs.
	threeEPP = env.GetEnvString("E2E_EPP_TOPOLOGY", "single", ginkgo.GinkgoLogr) == "3epp"

	// gatewayKind is the E2E_GATEWAY topology described in the package doc.
	gatewayKind = env.GetEnvString("E2E_GATEWAY", gatewayEnvoy, ginkgo.GinkgoLogr)

	containerRuntime = env.GetEnvString("CONTAINER_RUNTIME", "docker", ginkgo.GinkgoLogr)
	eppImage         = env.GetEnvString("EPP_IMAGE", "ghcr.io/llm-d/llm-d-router-endpoint-picker:dev", ginkgo.GinkgoLogr)
	vllmSimImage     = env.GetEnvString("VLLM_IMAGE", "", ginkgo.GinkgoLogr)
	vllmRenderImage  = env.GetEnvString("VLLM_RENDER_IMAGE", vllmSimImage, ginkgo.GinkgoLogr)
	vllmRenderPort   = env.GetEnvString("VLLM_RENDER_PORT", "8082", ginkgo.GinkgoLogr)
	coordinatorImage = env.GetEnvString("COORDINATOR_IMAGE", "", ginkgo.GinkgoLogr)
	routerImage      = env.GetEnvString("ROUTER_IMAGE", "", ginkgo.GinkgoLogr)
	modelName        = env.GetEnvString("MODEL_NAME", "Qwen/Qwen3-VL-2B-Instruct", ginkgo.GinkgoLogr)

	numProcesses = env.GetEnvInt("E2E_NUM_PROCS", 1, ginkgo.GinkgoLogr)

	// baseNsName is the base of the namespace in which the K8S objects will be created.
	baseNsName        = env.GetEnvString("NAMESPACE", testutils.DefaultNsName(numProcesses, "e2e-coordinator"), ginkgo.GinkgoLogr)
	explicitNamespace = os.Getenv("NAMESPACE") != ""
	k8sContext        = env.GetEnvString("K8S_CONTEXT", "", ginkgo.GinkgoLogr)

	// activeNamespace and groupSeq track the current Ordered group's namespace
	// on this process. Giving each suite-owned group a distinct namespace name
	// prevents CoreDNS's 30s cache from serving a deleted group's ClusterIP to
	// the next group on the same process.
	activeNamespace string
	groupSeq        int

	readyTimeout = env.GetEnvDuration("READY_TIMEOUT", defaultReadyTimeout, ginkgo.GinkgoLogr)

	rendererObjects   []string
	createdRendererNS bool
)

// roleEPP describes one EPP to create: its EPP/Service name, the InferencePool
// it backs, and its scheduling config. The single-EPP topology has one entry
// (all three roles, eppConfig); the 3-EPP topology has one per role.
type roleEPP struct {
	role     string
	eppName  string
	poolName string
	config   string
}

// eppsToCreate returns the EPPs for the active topology, in encode/prefill/decode
// order for 3-EPP.
func eppsToCreate() []roleEPP {
	if threeEPP {
		return []roleEPP{
			{role: "encode", eppName: eppNameEncode, poolName: poolNameEncode, config: eppConfigLeastBusy},
			{role: "prefill", eppName: eppNamePrefill, poolName: poolNamePrefill, config: eppConfigPrefill},
			{role: "decode", eppName: eppNameDecode, poolName: poolNameDecode, config: eppConfigLeastBusy},
		}
	}
	return []roleEPP{{eppName: eppName, poolName: poolNameBase, config: eppConfig}}
}

// poolNames returns the InferencePool names for the active topology, derived
// from eppsToCreate so the topology branch lives in one place.
func poolNames() []string {
	epps := eppsToCreate()
	names := make([]string, len(epps))
	for i, e := range epps {
		names[i] = e.poolName
	}
	return names
}

func TestCoordinatorE2E(t *testing.T) {
	gomega.RegisterFailHandler(ginkgo.Fail)
	ginkgo.RunSpecs(t, "Coordinator E2E Suite")
}

// Process 1 provisions what every process shares: the cluster, the CRDs, and
// the single renderer in baseNsName that each process's coordinator reaches
// cross-namespace. Every other process only needs its own client.
var _ = ginkgo.SynchronizedBeforeSuite(func() {
	gomega.Expect(gatewayKind).To(gomega.BeElementOf(gatewayEnvoy, gatewayAgentgateway, gatewayRouter),
		"E2E_GATEWAY must be "+gatewayEnvoy+", "+gatewayAgentgateway+" or "+gatewayRouter)
	gomega.Expect(threeEPP && gatewayKind != gatewayEnvoy).To(gomega.BeFalse(),
		"E2E_EPP_TOPOLOGY=3epp needs E2E_GATEWAY=envoy: the router runs one engine, and the per-role check parses Envoy access logs")
	if gatewayKind == gatewayRouter {
		gomega.Expect(routerImage).NotTo(gomega.BeEmpty(), "ROUTER_IMAGE must be set")
	} else {
		gomega.Expect(coordinatorImage).NotTo(gomega.BeEmpty(), "COORDINATOR_IMAGE must be set")
	}
	gomega.Expect(vllmSimImage).NotTo(gomega.BeEmpty(), "VLLM_IMAGE must be set")

	testutils.RequireParallelProcessesMatch(numProcesses)

	if k8sContext == "" {
		setupK8sCluster()
	}
	testConfig = testutils.NewTestConfig(k8sContext)
	setupK8sClient()
	// Only a suite-owned kind cluster gets CRDs installed. An existing cluster is
	// assumed to have them already, and installing here would adopt them on
	// AlreadyExists, so teardown would delete CRDs the suite does not own, taking
	// every InferencePool in that cluster with them.
	if k8sContext == "" {
		createCRDs()
	}
	createdRendererNS = testutils.SetupNamespace(testConfig, baseNsName)
	rendererObjects = createRenderer(baseNsName)
}, func() {
	if ginkgo.GinkgoParallelProcess() != 1 {
		testConfig = testutils.NewTestConfig(k8sContext)
		setupK8sClient()
	}
})

// ReportAfterSuite receives the full suite report and uses report.SuiteSucceeded
// to detect any failure, including failures in the suite setup nodes, which a
// ReportAfterEach would miss. It tears down only what process 1 created; the
// per-group namespace, gateway, and Services are torn down by testWrapper.
var _ = ginkgo.ReportAfterSuite("cleanup", func(report ginkgo.Report) {
	if !report.SuiteSucceeded {
		// baseNsName holds the shared renderer, and is the only namespace still
		// alive when the suite fails in SynchronizedBeforeSuite before any group
		// runs. The per-process namespaces are usually already gone by now: a
		// group's AfterEach dumps its own namespace when a spec failed (which
		// includes specs interrupted by --fail-fast) and its AfterAll then
		// deletes it.
		testutils.DumpPodsAndLogs(testConfig, baseNsName)
		if explicitNamespace {
			for idx := range numProcesses {
				if nsName := testutils.NamespaceForProcess(baseNsName, numProcesses, idx+1); nsName != baseNsName {
					testutils.DumpPodsAndLogs(testConfig, nsName)
				}
			}
		} else if testConfig != nil && testConfig.KubeCli != nil {
			// Group namespaces are <base>-<group> or <base>-<process>-<group>
			// (see nextGroupNamespace), so find them by listing.
			groupNamespace := regexp.MustCompile(`^` + regexp.QuoteMeta(baseNsName) + `(-\d+){1,2}$`)
			nsList, err := testConfig.KubeCli.CoreV1().Namespaces().List(testConfig.Context, metav1.ListOptions{})
			if err != nil {
				ginkgo.GinkgoLogr.Error(err, "Failed to list namespaces for the failure dump")
			} else {
				for _, ns := range nsList.Items {
					if groupNamespace.MatchString(ns.Name) {
						testutils.DumpPodsAndLogs(testConfig, ns.Name)
					}
				}
			}
		}
	}

	shouldKeep := keepClusterOnFailure && !report.SuiteSucceeded
	if k8sContext != "" {
		if shouldKeep {
			ginkgo.By("Keeping created Kubernetes objects due to suite failure (E2E_KEEP_CLUSTER_ON_FAILURE=true)")
			return
		}
		// CRDs are not deleted here: the suite installs them only on a kind cluster
		// it owns, which this branch is not.
		ginkgo.By("Deleting created Kubernetes objects")
		testutils.DeleteObjects(testConfig, rendererObjects, baseNsName)
		if createdRendererNS {
			testutils.DeleteNamespace(testConfig, baseNsName)
		}
		return
	}

	if shouldKeep {
		ginkgo.By("Keeping kind cluster " + kindClusterName + " due to suite failure (E2E_KEEP_CLUSTER_ON_FAILURE=true)")
		return
	}
	ginkgo.By("Deleting kind cluster " + kindClusterName)
	command := exec.Command("kind", "delete", "cluster", "--name", kindClusterName)
	session, err := gexec.Start(command, ginkgo.GinkgoWriter, ginkgo.GinkgoWriter)
	if err != nil {
		ginkgo.GinkgoLogr.Error(err, "Failed to delete kind cluster")
		return
	}
	gomega.Eventually(session).WithTimeout(60 * time.Second).Should(gexec.Exit())
})

func setupK8sCluster() {
	// extraPortMappings is substituted into `extraPortMappings: ${EXTRA_PORT_MAPPINGS}` in the Kind
	// cluster configuration below; keep its indentation in sync with testutils.BuildExtraPortMappings.
	extraPortMappings := testutils.BuildExtraPortMappings(numProcesses,
		[2]int{defaultGatewayHostPort, baseGatewayPort},
	)

	command := exec.Command("kind", "create", "cluster", "--name", kindClusterName, "--config", "-")
	stdin, err := command.StdinPipe()
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	go func() {
		defer func() {
			err := stdin.Close()
			gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
		}()
		clusterConfig := strings.ReplaceAll(kindClusterConfig, "${EXTRA_PORT_MAPPINGS}", extraPortMappings)
		_, err := io.WriteString(stdin, clusterConfig)
		gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	}()
	session, err := gexec.Start(command, ginkgo.GinkgoWriter, ginkgo.GinkgoWriter)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	gomega.Eventually(session).WithTimeout(600 * time.Second).Should(gexec.Exit(0))

	images := []string{vllmSimImage, eppImage, coordinatorImage}
	if gatewayKind == gatewayRouter {
		images = []string{vllmSimImage, routerImage}
	}
	if vllmRenderImage != vllmSimImage {
		images = append(images, vllmRenderImage)
	}
	for _, img := range images {
		kindLoadImage(img)
	}
}

func kindLoadImage(image string) {
	ginkgo.By(fmt.Sprintf("Loading %s into the cluster %s using %s", image, kindClusterName, containerRuntime))
	if containerRuntime == "docker" {
		nodeName := kindClusterName + "-control-plane"
		//#nosec G204 -- fixed docker executable; image is a test-controlled image reference, without a shell
		save := exec.Command("docker", "save", image)
		importCmd := exec.Command("docker", "exec", "--privileged", "-i", nodeName,
			"ctr", "--namespace=k8s.io", "images", "import", "--digests", "--snapshotter=overlayfs", "-")
		pipe, err := save.StdoutPipe()
		gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
		importCmd.Stdin = pipe
		importCmd.Stdout = ginkgo.GinkgoWriter
		importCmd.Stderr = ginkgo.GinkgoWriter
		gomega.Expect(save.Start()).ShouldNot(gomega.HaveOccurred())
		gomega.Expect(importCmd.Start()).ShouldNot(gomega.HaveOccurred())
		gomega.Expect(save.Wait()).ShouldNot(gomega.HaveOccurred())
		gomega.Expect(importCmd.Wait()).ShouldNot(gomega.HaveOccurred())
		return
	}
	//#nosec G204 -- fixed kind executable; cluster name and image are test-controlled, without a shell
	command := exec.Command("kind", "--name", kindClusterName, "load", "docker-image", image)
	session, err := gexec.Start(command, ginkgo.GinkgoWriter, ginkgo.GinkgoWriter)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())
	gomega.Eventually(session).WithTimeout(600 * time.Second).Should(gexec.Exit(0))
}

func setupK8sClient() {
	k8sCfg, err := config.GetConfigWithContext(k8sContext)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	gomega.ExpectWithOffset(1, k8sCfg).NotTo(gomega.BeNil())

	gomega.Expect(clientgoscheme.AddToScheme(testConfig.Scheme)).To(gomega.Succeed())
	gomega.Expect(infextv1.Install(testConfig.Scheme)).To(gomega.Succeed())
	gomega.Expect(apiextv1.AddToScheme(testConfig.Scheme)).To(gomega.Succeed())
	gomega.Expect(infextv1a2.Install(testConfig.Scheme)).To(gomega.Succeed())

	testConfig.CreateCli()
	k8slog.SetLogger(ginkgo.GinkgoLogr)
}

// getGatewayPort returns the host port this process reaches the gateway on,
// derived from E2E_GATEWAY_PORT. See testutils.ProcessPort.
func getGatewayPort() int {
	return testutils.ProcessPort(baseGatewayPort)
}

// getGatewayNodePort returns the gateway Service's NodePort for this process. It
// derives from defaultGatewayHostPort rather than baseGatewayPort because it is
// the cluster-side port: it must match the containerPort BuildExtraPortMappings
// maps to the host, and stay inside the Kubernetes NodePort range whatever host
// port E2E_GATEWAY_PORT asks for. See testutils.ProcessPort.
func getGatewayNodePort() int {
	return testutils.ProcessPort(defaultGatewayHostPort)
}

// nextGroupNamespace assigns and returns the namespace for the next Ordered
// group on this process. When NAMESPACE is unset, each group receives a
// monotonic suffix so Service DNS records do not collide with CoreDNS's 30s
// cache for a just-deleted group. An explicit NAMESPACE keeps its names, which
// the caller may have provisioned.
func nextGroupNamespace() string {
	ns := testutils.Namespace(baseNsName, numProcesses)
	if !explicitNamespace {
		groupSeq++
		ns = fmt.Sprintf("%s-%d", ns, groupSeq)
	}
	activeNamespace = ns
	return ns
}

// getNamespace returns the namespace active for the current Ordered group on
// this process.
func getNamespace() string {
	return activeNamespace
}

func gatewayBaseURL() string {
	return testutils.LocalhostURL(getGatewayPort())
}

// kindClusterConfig raises the kubelet's log size limit, 10 MiB by default. The
// workers write that much within a minute, and a spec that follows a log can
// lose lines when the kubelet rotates it.
const kindClusterConfig = `
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
kubeadmConfigPatches:
- |
  kind: KubeletConfiguration
  containerLogMaxSize: 200Mi
nodes:
- image: kindest/node:v1.31.12
  extraPortMappings:${EXTRA_PORT_MAPPINGS}
`
