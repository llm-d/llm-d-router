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
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	testutils "github.com/llm-d/llm-d-router/test/utils"
)

const (
	poolName           = "food-review-inference-pool"
	eppName            = poolName + "-epp"
	proxyConfigMapName = poolName + "-envoy"
	testImage          = "registry.example:5000/team/router:dev"

	simpleConfig = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
  parameters:
    maxPrefixTokensToMatch: 16384
    lruCapacityPerServer: 256
- type: prefix-cache-scorer
- type: decode-filter
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
`
)

var podSelector = map[string]string{"app": poolName}

func testConfig(namespace string) Config {
	return Config{Namespace: namespace, EPPImage: testImage, PodSelector: podSelector, ReleaseName: poolName}
}

func TestStandaloneChart(t *testing.T) {
	for _, tc := range []struct {
		name                         string
		namespace                    string
		replicas                     int
		ports                        []int32
		failOpen                     *bool
		healthCheckInterval          string
		healthCheckNoTrafficInterval string
	}{
		{"single", "e2e-1", 1, []int32{8000}, nil, "", ""},
		{"leader-election", "e2e-2", 3, []int32{8000}, nil, "", ""},
		{"data-parallel", "e2e-3", 1, []int32{8000, 8001}, nil, "", ""},
		{"fail-open", "e2e-4", 1, []int32{8000}, ptr.To(true), "1s", ""},
		{"fail-closed", "e2e-5", 1, []int32{8000}, ptr.To(false), "", ""},
		{"no-traffic-interval", "e2e-6", 1, []int32{8000}, nil, "", "3s"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := testConfig(tc.namespace)
			cfg.FailOpen = tc.failOpen
			cfg.HealthCheckInterval = tc.healthCheckInterval
			cfg.HealthCheckNoTrafficInterval = tc.healthCheckNoTrafficInterval
			router, err := renderRouter(context.Background(), cfg, simpleConfig, tc.replicas, tc.ports)
			if err != nil {
				t.Fatal(err)
			}
			objects := make(map[string]*unstructured.Unstructured)
			for _, obj := range router.objects {
				if obj.GetNamespace() != tc.namespace {
					t.Fatalf("%s/%s has namespace %q", obj.GetKind(), obj.GetName(), obj.GetNamespace())
				}
				objects[obj.GetKind()+"/"+obj.GetName()] = obj
			}
			for _, name := range []string{
				"Deployment/" + eppName, "Service/" + eppName,
				"ServiceAccount/" + eppName, "ConfigMap/" + eppName,
				"ConfigMap/" + proxyConfigMapName, "InferencePool/" + poolName,
				"Role/" + eppName + "-sa", "RoleBinding/" + eppName + "-sa",
				"Role/" + eppName + "-non-sa", "RoleBinding/" + eppName + "-non-sa",
			} {
				if objects[name] == nil {
					t.Fatalf("chart did not render %s", name)
				}
			}
			deploy := objects["Deployment/"+eppName]
			replicas, _, _ := unstructured.NestedInt64(deploy.Object, "spec", "replicas")
			if replicas != int64(tc.replicas) {
				t.Fatalf("replicas = %d, want %d", replicas, tc.replicas)
			}
			containers, _, err := unstructured.NestedSlice(deploy.Object, "spec", "template", "spec", "containers")
			if err != nil || len(containers) != 2 {
				t.Fatalf("expected Envoy and EPP containers, got %v (%v)", containers, err)
			}
			var epp map[string]any
			for _, container := range containers {
				c := container.(map[string]any)
				if c["name"] == "epp" {
					epp = c
				}
				if _, ok := c["readinessProbe"]; !ok {
					t.Fatalf("%s has no readiness probe", c["name"])
				}
			}
			if epp["image"] != testImage {
				t.Fatalf("image = %v, want %s", epp["image"], testImage)
			}
			if epp["imagePullPolicy"] != "IfNotPresent" {
				t.Fatalf("unexpected EPP pull policy: %v", epp["imagePullPolicy"])
			}
			args, _, _ := unstructured.NestedStringSlice(epp, "args")
			for _, flag := range []string{"--allow-experimental-plugins=true", "--drain-timeout=0", "--metrics-endpoint-auth=false"} {
				if !strings.Contains(strings.Join(args, "\n"), flag) {
					t.Errorf("missing EPP flag %s", flag)
				}
			}
			if !strings.Contains(strings.Join(args, "\n"), "--health-checking=true") {
				t.Fatal("Envoy requires EPP's gRPC health service")
			}
			hasElection := strings.Contains(strings.Join(args, "\n"), "--ha-enable-leader-election")
			if hasElection != (tc.replicas > 1) {
				t.Fatalf("leader election enabled = %t for %d replicas", hasElection, tc.replicas)
			}
			if hasElection && objects["Role/"+eppName+"-leader-election"] == nil {
				t.Fatal("missing leader election RBAC")
			}
			config, _, _ := unstructured.NestedString(objects["ConfigMap/"+eppName].Object, "data", "epp-config.yaml")
			if strings.TrimSpace(config) != strings.TrimSpace(simpleConfig) {
				t.Fatal("plugin configuration changed during rendering")
			}
			envoy, _, _ := unstructured.NestedString(objects["ConfigMap/"+proxyConfigMapName].Object, "data", "envoy.yaml")
			failOpen := tc.failOpen != nil && *tc.failOpen
			if !strings.Contains(envoy, fmt.Sprintf("failure_mode_allow: %t", failOpen)) || !strings.Contains(envoy, "address: 127.0.0.1") {
				t.Fatal("unexpected sidecar proxy configuration")
			}
			healthCheckInterval := tc.healthCheckInterval
			if healthCheckInterval == "" {
				healthCheckInterval = "5s"
			}
			if !strings.Contains(envoy, " interval: "+healthCheckInterval+"\n") {
				t.Fatalf("Envoy health-check interval must be %s", healthCheckInterval)
			}
			// Envoy probes a cluster that has not carried traffic every 60s by default,
			// so a restarted EPP would stay out of rotation for minutes.
			noTrafficInterval := tc.healthCheckNoTrafficInterval
			if noTrafficInterval == "" {
				noTrafficInterval = "1s"
			}
			if !strings.Contains(envoy, " no_traffic_interval: "+noTrafficInterval+"\n") {
				t.Fatalf("Envoy health-check no_traffic_interval must be %s", noTrafficInterval)
			}
			volumes, _, _ := unstructured.NestedSlice(deploy.Object, "spec", "template", "spec", "volumes")
			var mountedConfigMap string
			for _, volume := range volumes {
				v := volume.(map[string]any)
				if v["name"] != "config" {
					continue
				}
				configMap, ok := v["configMap"].(map[string]any)
				if !ok {
					t.Fatal("config volume is not backed by a ConfigMap")
				}
				mountedConfigMap, _ = configMap["name"].(string)
			}
			if mountedConfigMap != proxyConfigMapName {
				t.Fatalf("proxy mounts ConfigMap %q, want %q", mountedConfigMap, proxyConfigMapName)
			}
			pool := objects["InferencePool/"+poolName]
			ports, _, _ := unstructured.NestedSlice(pool.Object, "spec", "targetPorts")
			if len(ports) != len(tc.ports) {
				t.Fatalf("target ports = %v, want %v", ports, tc.ports)
			}
			for i, port := range ports {
				if port.(map[string]any)["number"] != int64(tc.ports[i]) {
					t.Fatalf("target port = %v, want %d", port, tc.ports[i])
				}
			}
			picker, _, _ := unstructured.NestedString(pool.Object, "spec", "endpointPickerRef", "name")
			if picker != eppName || router.PoolName != poolName {
				t.Fatalf("pool or EPP service identity changed: %s, %s", router.PoolName, picker)
			}
			if router.ProxySelector != nil {
				t.Fatalf("sidecar mode rendered a proxy selector: %v", router.ProxySelector)
			}
			services := router.accessServices(tc.namespace, 30080, 32090)
			if len(services) != 1 {
				t.Fatalf("sidecar mode access services = %d, want 1", len(services))
			}
			service := services[0]
			if !reflect.DeepEqual(service.Spec.Selector, router.Selector) || service.Spec.Ports[0].NodePort != 30080 || service.Spec.Ports[1].NodePort != 32090 {
				t.Fatalf("invalid test access service: %+v", service.Spec)
			}
			ports, _, _ = unstructured.NestedSlice(objects["Service/"+eppName].Object, "spec", "ports")
			for _, want := range []int64{8081, 5557, 9090} {
				found := false
				for _, port := range ports {
					found = found || port.(map[string]any)["port"] == want
				}
				if !found {
					t.Errorf("EPP service missing port %d", want)
				}
			}
		})
	}
}

func TestStandaloneChartDefaults(t *testing.T) {
	defaultValues := filepath.Join(t.TempDir(), "values.yaml")
	if err := os.WriteFile(defaultValues, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	originalValuesPath := valuesPath
	valuesPath = defaultValues
	t.Cleanup(func() { valuesPath = originalValuesPath })

	cfg := testConfig("e2e-defaults")
	router, err := renderRouter(context.Background(), cfg, simpleConfig, 1, []int32{8000})
	if err != nil {
		t.Fatal(err)
	}
	for _, obj := range router.objects {
		if obj.GetKind() == "ConfigMap" && obj.GetName() == cfg.ReleaseName+"-envoy" {
			envoy, _, _ := unstructured.NestedString(obj.Object, "data", "envoy.yaml")
			if !strings.Contains(envoy, "failure_mode_allow: true") {
				t.Fatal("unset fail-open must preserve the chart default")
			}
			if !strings.Contains(envoy, " no_traffic_interval: 1s\n") || !strings.Contains(envoy, " healthy_threshold: 1\n") {
				t.Fatal("a restarted EPP must be admitted about 1s after it serves")
			}
			return
		}
	}
	t.Fatal("chart did not render the Envoy configuration")
}

func TestStandaloneChartServiceModeFailOpen(t *testing.T) {
	cfg := testConfig("e2e-1")
	cfg.ProxyMode, cfg.FailOpen = ProxyModeService, ptr.To(true)
	router, err := renderRouter(context.Background(), cfg, simpleConfig, 1, []int32{8000})
	if err != nil {
		t.Fatal(err)
	}
	if router.eppWorkload != eppName || router.eppWorkloadKind != testutils.KindDeployment || router.Selector[proxySelectorKey] != "" {
		t.Fatalf("EPP %s = %q, selector = %v", router.eppWorkloadKind, router.eppWorkload, router.Selector)
	}
	if router.eppReplicas != 1 {
		t.Fatalf("recorded EPP replicas = %d, want 1", router.eppReplicas)
	}
	if router.ProxySelector == nil || router.proxyReplicas < 1 {
		t.Fatalf("service mode proxy selector = %v, replicas = %d", router.ProxySelector, router.proxyReplicas)
	}
	objects := make(map[string]*unstructured.Unstructured)
	for _, obj := range router.objects {
		objects[obj.GetKind()+"/"+obj.GetName()] = obj
	}
	containers, _, _ := unstructured.NestedSlice(objects["Deployment/"+eppName].Object, "spec", "template", "spec", "containers")
	if len(containers) != 1 {
		t.Fatalf("service mode EPP Pod containers = %d, want 1", len(containers))
	}
	if objects["Service/"+eppName+"-model-servers"] == nil {
		t.Fatal("fail-open did not render the model-server fallback Service")
	}
	envoy, _, _ := unstructured.NestedString(objects["ConfigMap/"+cfg.ReleaseName+"-envoy"].Object, "data", "envoy.yaml")
	if !strings.Contains(envoy, "failure_mode_allow: true") || !strings.Contains(envoy, "inference_pool_fallback") {
		t.Fatal("expected a fail-open proxy configuration with the fallback cluster")
	}
	services := router.accessServices(cfg.Namespace, 30080, 32090)
	if len(services) != 2 {
		t.Fatalf("service mode access services = %d, want 2", len(services))
	}
	httpService, metricsService := services[0], services[1]
	if !reflect.DeepEqual(httpService.Spec.Selector, router.ProxySelector) || len(httpService.Spec.Ports) != 1 || httpService.Spec.Ports[0].NodePort != 30080 {
		t.Fatalf("HTTP access must select the proxy Pods: %+v", httpService.Spec)
	}
	if !reflect.DeepEqual(metricsService.Spec.Selector, router.Selector) || len(metricsService.Spec.Ports) != 1 || metricsService.Spec.Ports[0].NodePort != 32090 {
		t.Fatalf("metrics access must select the EPP Pods: %+v", metricsService.Spec)
	}
	if httpService.Name == metricsService.Name {
		t.Fatalf("access Services share the name %q", httpService.Name)
	}
}

// decodeStandalonePodTemplate reads spec.template from either workload kind the
// chart renders for the EPP.
func decodeStandalonePodTemplate(t *testing.T, obj *unstructured.Unstructured) corev1.PodTemplateSpec {
	t.Helper()
	if obj == nil {
		t.Fatal("workload not rendered")
	}
	rawTemplate, found, err := unstructured.NestedMap(obj.Object, "spec", "template")
	if err != nil || !found {
		t.Fatalf("read pod template of %s %q: found=%v err=%v", obj.GetKind(), obj.GetName(), found, err)
	}
	var template corev1.PodTemplateSpec
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(rawTemplate, &template); err != nil {
		t.Fatalf("decode pod template of %s %q: %v", obj.GetKind(), obj.GetName(), err)
	}
	return template
}

func decodeStandaloneDeployment(t *testing.T, obj *unstructured.Unstructured) appsv1.Deployment {
	t.Helper()
	if obj == nil {
		t.Fatal("Deployment not rendered")
	}
	var deploy appsv1.Deployment
	if err := runtime.DefaultUnstructuredConverter.FromUnstructured(obj.Object, &deploy); err != nil {
		t.Fatalf("decode Deployment %q: %v", obj.GetName(), err)
	}
	return deploy
}

func containerByName(t *testing.T, containers []corev1.Container, name string) corev1.Container {
	t.Helper()
	for _, c := range containers {
		if c.Name == name {
			return c
		}
	}
	t.Fatalf("container %q not found", name)
	return corev1.Container{}
}

func TestStandaloneChartDeploymentOverrides(t *testing.T) {
	overrides := testutils.DeploymentOverrides{
		TerminationGracePeriodSeconds: ptr.To(int64(1)),
		ProbePeriodSeconds:            1,
	}

	cases := []struct {
		name            string
		proxyMode       ProxyMode
		failOpen        *bool
		priorityRouting *PriorityRouting
		wantEPPKind     string
	}{
		{name: "sidecar_mode", proxyMode: ProxyModeSidecar, wantEPPKind: testutils.KindDeployment},
		{name: "service_mode", proxyMode: ProxyModeService, failOpen: ptr.To(true), wantEPPKind: testutils.KindDeployment},
		{
			name:            "service_mode_statefulset_epp",
			proxyMode:       ProxyModeService,
			failOpen:        ptr.To(true),
			priorityRouting: &PriorityRouting{PrimaryReplicas: 1, StandbyReplicas: 1},
			wantEPPKind:     testutils.KindStatefulSet,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Config{
				Namespace:           "e2e-overrides",
				EPPImage:            testImage,
				PodSelector:         podSelector,
				ReleaseName:         poolName,
				ProxyMode:           tc.proxyMode,
				FailOpen:            tc.failOpen,
				PriorityRouting:     tc.priorityRouting,
				DeploymentOverrides: overrides,
			}

			router, err := renderRouter(context.Background(), cfg, simpleConfig, 1, []int32{8000})
			if err != nil {
				t.Fatal(err)
			}

			objects := make(map[string]*unstructured.Unstructured)
			for _, obj := range router.objects {
				objects[obj.GetKind()+"/"+obj.GetName()] = obj
			}

			if router.eppWorkloadKind != tc.wantEPPKind {
				t.Fatalf("EPP workload kind = %q, want %q", router.eppWorkloadKind, tc.wantEPPKind)
			}
			eppTemplate := decodeStandalonePodTemplate(t, objects[tc.wantEPPKind+"/"+eppName])
			if got := eppTemplate.Spec.TerminationGracePeriodSeconds; got == nil || *got != 1 {
				t.Fatalf("EPP terminationGracePeriodSeconds = %v, want 1", got)
			}

			epp := containerByName(t, eppTemplate.Spec.Containers, "epp")
			if epp.StartupProbe == nil || epp.StartupProbe.PeriodSeconds != 1 || epp.StartupProbe.FailureThreshold != 300 || epp.StartupProbe.TimeoutSeconds != 5 {
				t.Fatalf("unexpected EPP startupProbe: %+v", epp.StartupProbe)
			}
			if epp.ReadinessProbe == nil || epp.ReadinessProbe.PeriodSeconds != 1 || epp.ReadinessProbe.FailureThreshold != 6 {
				t.Fatalf("unexpected EPP readinessProbe: %+v", epp.ReadinessProbe)
			}
			if epp.LivenessProbe == nil || epp.LivenessProbe.PeriodSeconds != 10 {
				t.Fatalf("EPP livenessProbe must remain unchanged, got %+v", epp.LivenessProbe)
			}
			if epp.Lifecycle != nil && epp.Lifecycle.PreStop != nil {
				t.Fatalf("EPP preStop must be disabled, got %+v", epp.Lifecycle)
			}

			proxyContainers := eppTemplate.Spec.Containers
			if tc.proxyMode == ProxyModeService {
				if len(router.Selector) == 0 || len(router.ProxySelector) == 0 || router.proxyReplicas < 1 {
					t.Fatalf("service mode selectors/replicas lost after override: sel=%v proxySel=%v replicas=%d",
						router.Selector, router.ProxySelector, router.proxyReplicas)
				}
				proxyDeploy := decodeStandaloneDeployment(t, objects["Deployment/"+poolName+"-proxy"])
				if got := proxyDeploy.Spec.Template.Spec.TerminationGracePeriodSeconds; got == nil || *got != 1 {
					t.Fatalf("proxy terminationGracePeriodSeconds = %v, want 1", got)
				}
				proxyContainers = proxyDeploy.Spec.Template.Spec.Containers
			}

			envoy := containerByName(t, proxyContainers, "envoy-proxy")
			if envoy.ReadinessProbe == nil || envoy.ReadinessProbe.PeriodSeconds != 1 || envoy.ReadinessProbe.FailureThreshold != 5 || envoy.ReadinessProbe.TimeoutSeconds != 1 || envoy.ReadinessProbe.SuccessThreshold != 1 {
				t.Fatalf("unexpected envoy-proxy readinessProbe: %+v", envoy.ReadinessProbe)
			}
			if envoy.Lifecycle != nil && envoy.Lifecycle.PreStop != nil {
				t.Fatalf("envoy-proxy preStop must be disabled, got %+v", envoy.Lifecycle)
			}
		})
	}

	cfg := Config{
		Namespace:           "e2e-overrides",
		EPPImage:            testImage,
		PodSelector:         podSelector,
		ReleaseName:         poolName,
		DeploymentOverrides: testutils.DeploymentOverrides{ProbePeriodSeconds: -1},
	}
	if _, err := renderRouter(context.Background(), cfg, simpleConfig, 1, []int32{8000}); err == nil {
		t.Fatal("expected error for negative probePeriodSeconds")
	}
}

func TestStandaloneChartStatefulSetEPP(t *testing.T) {
	cfg := testConfig("e2e-sts")
	cfg.ProxyMode, cfg.FailOpen = ProxyModeService, ptr.To(true)
	cfg.PriorityRouting = &PriorityRouting{PrimaryReplicas: 2, StandbyReplicas: 1}

	router, err := renderRouter(context.Background(), cfg, simpleConfig, 1, []int32{8000})
	if err != nil {
		t.Fatal(err)
	}
	if router.eppWorkloadKind != testutils.KindStatefulSet || router.eppWorkload != eppName {
		t.Fatalf("EPP workload = %s/%q, want %s/%q", router.eppWorkloadKind, router.eppWorkload, testutils.KindStatefulSet, eppName)
	}
	if len(router.Selector) == 0 || router.Selector[proxySelectorKey] != "" {
		t.Fatalf("EPP selector must be non-empty and must not be the proxy selector, got %v", router.Selector)
	}
	if len(router.ProxySelector) == 0 || router.proxyReplicas < 1 {
		t.Fatalf("proxy selector = %v, replicas = %d", router.ProxySelector, router.proxyReplicas)
	}
	if reflect.DeepEqual(router.Selector, router.ProxySelector) {
		t.Fatalf("EPP and proxy selectors must differ, both are %v", router.Selector)
	}

	var statefulSets, deployments []string
	for _, obj := range router.objects {
		switch obj.GetKind() {
		case testutils.KindStatefulSet:
			statefulSets = append(statefulSets, obj.GetName())
		case testutils.KindDeployment:
			deployments = append(deployments, obj.GetName())
		}
	}
	if !reflect.DeepEqual(statefulSets, []string{eppName}) {
		t.Fatalf("rendered StatefulSets = %v, want only the EPP", statefulSets)
	}
	if len(deployments) != 1 {
		t.Fatalf("rendered Deployments = %v, want only the proxy", deployments)
	}

	// priorityRouting resolves the EPP replica count from primaryReplicas plus
	// standbyReplicas, not from router.epp.replicas.
	objects := make(map[string]*unstructured.Unstructured)
	for _, obj := range router.objects {
		objects[obj.GetKind()+"/"+obj.GetName()] = obj
	}
	replicas, _, err := unstructured.NestedInt64(objects[testutils.KindStatefulSet+"/"+eppName].Object, "spec", "replicas")
	if err != nil {
		t.Fatal(err)
	}
	if replicas != 3 {
		t.Fatalf("EPP StatefulSet replicas = %d, want 3", replicas)
	}
	// Create waits for this many Ready EPP Pods, so it must track the render.
	if router.eppReplicas != 3 {
		t.Fatalf("recorded EPP replicas = %d, want 3", router.eppReplicas)
	}
}

func TestStandaloneChartEPPDrain(t *testing.T) {
	for _, tc := range []struct {
		name         string
		drain        bool
		drainTimeout string
		wantTimeout  string
		wantPreStop  bool
	}{
		{"disabled_by_default", false, "", "0", false},
		{"enabled_keeps_chart_defaults", true, "", "45s", true},
		{"enabled_with_timeout_override", true, "2s", "2s", true},
		{"disabled_with_timeout_override", false, "2s", "2s", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := testConfig("e2e-drain")
			cfg.EPPDrain = tc.drain
			cfg.EPPDrainTimeout = tc.drainTimeout

			router, err := renderRouter(context.Background(), cfg, simpleConfig, 1, []int32{8000})
			if err != nil {
				t.Fatal(err)
			}
			var workload *unstructured.Unstructured
			for _, obj := range router.objects {
				if obj.GetName() == eppName && (obj.GetKind() == testutils.KindDeployment || obj.GetKind() == testutils.KindStatefulSet) {
					workload = obj
				}
			}
			template := decodeStandalonePodTemplate(t, workload)
			epp := containerByName(t, template.Spec.Containers, "epp")

			var timeout string
			for _, arg := range epp.Args {
				if value, found := strings.CutPrefix(arg, "--drain-timeout="); found {
					timeout = value
				}
			}
			if timeout != tc.wantTimeout {
				t.Errorf("--drain-timeout = %q, want %q", timeout, tc.wantTimeout)
			}
			hasPreStop := epp.Lifecycle != nil && epp.Lifecycle.PreStop != nil
			if hasPreStop != tc.wantPreStop {
				t.Errorf("preStop hook present = %t, want %t", hasPreStop, tc.wantPreStop)
			}
		})
	}
}

func TestStandaloneChartPriorityRoutingConflicts(t *testing.T) {
	for _, tc := range []struct {
		name     string
		haMode   HAMode
		replicas int
		wantErr  string
	}{
		{"unset", "", 1, ""},
		{"matching", HAModePriorityRouting, 1, ""},
		{"all_active", HAModeAllActive, 1, string(HAModeAllActive)},
		{"leader_elected", HAModeLeaderElected, 1, string(HAModeLeaderElected)},
		{"replicas_above_one", "", 2, "replicas 2"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := testConfig("e2e-pr-hamode")
			cfg.ProxyMode, cfg.FailOpen = ProxyModeService, ptr.To(true)
			cfg.PriorityRouting = &PriorityRouting{PrimaryReplicas: 1, StandbyReplicas: 1}
			cfg.HAMode = tc.haMode
			router, err := renderRouter(context.Background(), cfg, simpleConfig, tc.replicas, []int32{8000})
			if tc.wantErr != "" {
				if err == nil {
					t.Fatalf("HAMode %q with %d replicas and PriorityRouting must not render", tc.haMode, tc.replicas)
				}
				if !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("error must name %q, got %v", tc.wantErr, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if router.eppWorkloadKind != testutils.KindStatefulSet {
				t.Fatalf("EPP workload kind = %q, want %q", router.eppWorkloadKind, testutils.KindStatefulSet)
			}
		})
	}
}

func TestStandaloneChartAllActiveEnvoyFailureDetection(t *testing.T) {
	cfg := Config{
		Namespace: "e2e-1", EPPImage: testImage, PodSelector: podSelector,
		ReleaseName: poolName, ProxyMode: ProxyModeService, FailOpen: ptr.To(true),
		HAMode: HAModeAllActive,
	}
	router, err := renderRouter(context.Background(), cfg, simpleConfig, 2, []int32{8000})
	if err != nil {
		t.Fatal(err)
	}
	var envoy string
	for _, obj := range router.objects {
		if obj.GetKind() == "ConfigMap" && obj.GetName() == cfg.ReleaseName+"-envoy" {
			envoy, _, _ = unstructured.NestedString(obj.Object, "data", "envoy.yaml")
		}
	}
	// Envoy drops an EPP pod that left the headless Service at its next DNS
	// refresh, even though the pod last passed a health check.
	for _, want := range []string{"-discovery.", " dns_refresh_rate: 1s\n", " ignore_health_on_host_removal: true\n"} {
		if !strings.Contains(envoy, want) {
			t.Errorf("all-active ext_proc cluster missing %q", want)
		}
	}
	// TCP keepalive on original_destination_cluster and inference_pool_fallback
	// fails streams to a model server that died without closing its connection.
	if got := strings.Count(envoy, " keepalive_time: 30\n"); got != 2 {
		t.Errorf("model-server clusters with TCP keepalive = %d, want 2", got)
	}
}

func TestStandaloneImageValues(t *testing.T) {
	for _, tc := range []struct{ image, registry, repository, tag string }{
		{"registry.example:5000/team/router:dev", "registry.example:5000", "team/router", "dev"},
		{"llm-d/router:dev", "docker.io", "llm-d/router", "dev"},
		{"router", "docker.io", "library/router", "latest"},
		{"localhost:5000/router", "localhost:5000", "router", "latest"},
	} {
		t.Run(tc.image, func(t *testing.T) {
			image, err := imageValues(tc.image)
			if err != nil {
				t.Fatal(err)
			}
			if image["registry"] != tc.registry || image["repository"] != tc.repository || image["tag"] != tc.tag {
				t.Fatalf("image values = %v", image)
			}
		})
	}
	if _, err := imageValues("router@sha256:abcd"); err == nil {
		t.Fatal("digest images must fail explicitly because the chart requires a tag")
	}
}

func readyTestRouterPod(name string, ready bool) corev1.Pod {
	condition := corev1.ConditionFalse
	if ready {
		condition = corev1.ConditionTrue
	}
	return corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, UID: types.UID(name)},
		Spec:       corev1.PodSpec{Containers: []corev1.Container{{Name: "envoy-proxy"}, {Name: "epp"}}},
		Status: corev1.PodStatus{
			Phase:      corev1.PodRunning,
			Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: condition}},
			ContainerStatuses: []corev1.ContainerStatus{
				{Name: "envoy-proxy", Ready: true, State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}},
				{Name: "epp", Ready: ready, State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}},
			},
		},
	}
}

// readySingleContainerPod is a service-mode EPP or proxy Pod.
func readySingleContainerPod(name, container string, ready bool) corev1.Pod {
	pod := readyTestRouterPod(name, ready)
	pod.Spec.Containers = []corev1.Container{{Name: container}}
	pod.Status.ContainerStatuses = []corev1.ContainerStatus{
		{Name: container, Ready: ready, State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}},
	}
	return pod
}

func TestStandaloneReadyLeader(t *testing.T) {
	leader := readyTestRouterPod("leader", true)
	standby := readyTestRouterPod("standby", false)
	for _, tc := range []struct {
		name     string
		pods     []corev1.Pod
		replicas int
		wantErr  bool
	}{
		{"single", []corev1.Pod{leader}, 1, false},
		{"three with standbys", []corev1.Pod{leader, standby, standby}, 3, false},
		{"missing standby", []corev1.Pod{leader, standby}, 3, true},
		{"two leaders", []corev1.Pod{leader, leader, standby}, 3, true},
		{"no leader", []corev1.Pod{standby, standby, standby}, 3, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := readyLeader(tc.pods, tc.replicas)
			if (err != nil) != tc.wantErr {
				t.Fatalf("readiness error = %v, wantErr = %t", err, tc.wantErr)
			}
		})
	}
	leader.DeletionTimestamp = &metav1.Time{Time: metav1.Now().Time}
	if _, err := readyLeader([]corev1.Pod{leader}, 1); err == nil {
		t.Fatal("terminating leader must not be Ready")
	}
	leader = readyTestRouterPod("leader", true)
	leader.Status.ContainerStatuses[0].Ready = false
	if _, err := readyLeader([]corev1.Pod{leader}, 1); err == nil {
		t.Fatal("unready Envoy must not be Ready")
	}
	leader = readyTestRouterPod("leader", true)
	leader.Status.ContainerStatuses = leader.Status.ContainerStatuses[1:]
	if _, err := readyLeader([]corev1.Pod{leader}, 1); err == nil {
		t.Fatal("a sidecar-mode Pod with one started container must not be Ready")
	}
	eppLeader := readySingleContainerPod("epp-leader", "epp", true)
	eppStandby := readySingleContainerPod("epp-standby", "epp", false)
	if _, err := readyLeader([]corev1.Pod{eppLeader, eppStandby}, 2); err != nil {
		t.Fatalf("service-mode EPP leader: %v", err)
	}
	if !ReadyRouterPod(&eppLeader) || ReadyRouterPod(&eppStandby) {
		t.Fatal("service-mode EPP readiness must follow its single container")
	}
}

func TestStandalonePortForwardRecovery(t *testing.T) {
	ctx := context.Background()
	var events []string
	var exited chan struct{}
	forward := &routerPortForward{start: func(_ context.Context, pod *corev1.Pod) (*forwardProcess, error) {
		events = append(events, "start "+pod.Name)
		exited = make(chan struct{})
		done := exited
		return &forwardProcess{done: done, stop: func() {
			events = append(events, "stop "+pod.Name)
			select {
			case <-done:
			default:
				close(done)
			}
		}}, nil
	}}
	leader := readyTestRouterPod("leader", true)
	standby := readyTestRouterPod("standby", false)
	for _, pods := range [][]corev1.Pod{{standby}, {standby, leader}, {leader, standby}} {
		if err := forward.reconcile(ctx, pods); err != nil {
			t.Fatal(err)
		}
	}
	if !reflect.DeepEqual(events, []string{"start leader"}) {
		t.Fatalf("standby or duplicate forwarding: %v", events)
	}
	close(exited)
	if err := forward.reconcile(ctx, []corev1.Pod{leader}); err != nil {
		t.Fatal(err)
	}
	leader.DeletionTimestamp = &metav1.Time{Time: metav1.Now().Time}
	newLeader := readyTestRouterPod("new-leader", true)
	if err := forward.reconcile(ctx, []corev1.Pod{leader, standby, newLeader}); err != nil {
		t.Fatal(err)
	}
	forward.close()
	want := []string{"start leader", "stop leader", "start leader", "stop leader", "start new-leader", "stop new-leader"}
	if !reflect.DeepEqual(events, want) {
		t.Fatalf("forward lifecycle = %v, want %v", events, want)
	}
	select {
	case <-exited:
	default:
		t.Fatal("cleanup returned before the process exited")
	}
	forward.start = func(context.Context, *corev1.Pod) (*forwardProcess, error) {
		return nil, errors.New("start failed")
	}
	if err := forward.reconcile(ctx, []corev1.Pod{newLeader}); err == nil {
		t.Fatal("expected start failure")
	}
}

func TestStandalonePortForwardAnyReady(t *testing.T) {
	ctx := context.Background()
	var started []string
	forward := &routerPortForward{anyReady: true, start: func(_ context.Context, pod *corev1.Pod) (*forwardProcess, error) {
		started = append(started, pod.Name)
		done := make(chan struct{})
		return &forwardProcess{done: done, stop: func() { close(done) }}, nil
	}}
	first := readySingleContainerPod("proxy-a", "envoy-proxy", true)
	second := readySingleContainerPod("proxy-b", "envoy-proxy", true)
	for _, pods := range [][]corev1.Pod{{first, second}, {second, first}} {
		if err := forward.reconcile(ctx, pods); err != nil {
			t.Fatalf("several Ready proxy Pods must not be an error: %v", err)
		}
	}
	if !reflect.DeepEqual(started, []string{"proxy-a"}) {
		t.Fatalf("forward must stay on the first Ready proxy Pod: %v", started)
	}
	first.DeletionTimestamp = &metav1.Time{Time: metav1.Now().Time}
	if err := forward.reconcile(ctx, []corev1.Pod{first, second}); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(started, []string{"proxy-a", "proxy-b"}) {
		t.Fatalf("forward must move to another Ready proxy Pod: %v", started)
	}
}

func TestStandalonePortForwardWaitsForExit(t *testing.T) {
	exited := make(chan struct{})
	stopped := make(chan struct{})
	closed := make(chan struct{})
	forward := &routerPortForward{process: &forwardProcess{done: exited, stop: func() { close(stopped) }}}
	go func() {
		forward.close()
		close(closed)
	}()
	<-stopped
	select {
	case <-closed:
		t.Fatal("port-forward cleanup returned before process exit")
	default:
	}
	close(exited)
	<-closed
}

func TestStandaloneChartEPPVerbosity(t *testing.T) {
	cfg := testConfig("e2e-verbosity")
	cfg.EPPVerbosity = 3

	router, err := renderRouter(context.Background(), cfg, simpleConfig, 1, []int32{8000})
	if err != nil {
		t.Fatal(err)
	}
	var workload *unstructured.Unstructured
	for _, obj := range router.objects {
		if obj.GetName() == eppName && obj.GetKind() == testutils.KindDeployment {
			workload = obj
		}
	}
	template := decodeStandalonePodTemplate(t, workload)
	args := containerByName(t, template.Spec.Containers, "epp").Args
	for _, want := range []string{"--v=3", "--drain-timeout=0"} {
		if !slices.Contains(args, want) {
			t.Errorf("EPP args %v do not contain %q", args, want)
		}
	}
}

func TestStandaloneChartAllActiveP2P(t *testing.T) {
	cfg := testConfig("e2e-p2p")
	cfg.ProxyMode = ProxyModeSidecar
	cfg.HAMode = HAModeAllActive
	cfg.CrossReplica = &CrossReplica{
		Type: "p2p",
		P2P:  &P2PCrossReplica{ProtocolVersion: "v2", StateTTL: "60s"},
	}
	flowControlConfig := strings.Replace(simpleConfig, "plugins:\n", "featureGates:\n- flowControl\nplugins:\n", 1)

	router, err := renderRouter(context.Background(), cfg, flowControlConfig, 2, []int32{8000})
	if err != nil {
		t.Fatal(err)
	}
	if !router.allReadyEPPs() {
		t.Fatal("all-active mode must wait for every EPP Pod to become Ready")
	}
	if router.eppWorkloadKind != testutils.KindDeployment || router.eppReplicas != 2 {
		t.Fatalf("EPP workload = %s replicas=%d, want Deployment replicas=2", router.eppWorkloadKind, router.eppReplicas)
	}

	objects := make(map[string]*unstructured.Unstructured, len(router.objects))
	for _, obj := range router.objects {
		objects[obj.GetKind()+"/"+obj.GetName()] = obj
	}
	eppConfig, _, _ := unstructured.NestedString(objects["ConfigMap/"+eppName].Object, "data", "epp-config.yaml")
	for _, want := range []string{
		"type: k8s-peer-discovery",
		"type: p2p-syncer",
		"protocolVersion: v2",
		"stateTTL: 60s",
		"syncerPluginRef: p2p-syncer",
		"flowControl:\n  crossReplica:",
	} {
		if !strings.Contains(eppConfig, want) {
			t.Errorf("rendered epp-config.yaml missing %q:\n%s", want, eppConfig)
		}
	}
	template := decodeStandalonePodTemplate(t, objects["Deployment/"+eppName])
	epp := containerByName(t, template.Spec.Containers, "epp")
	if !slices.Contains(epp.Args, "--ha-enable-leader-election=false") {
		t.Errorf("EPP args %v missing --ha-enable-leader-election=false", epp.Args)
	}
	hasPodIP := slices.ContainsFunc(epp.Env, func(e corev1.EnvVar) bool { return e.Name == "POD_IP" })
	if !hasPodIP {
		t.Error("EPP container missing POD_IP env var")
	}
	hasP2PPort := slices.ContainsFunc(epp.Ports, func(p corev1.ContainerPort) bool { return p.Name == "p2p" && p.ContainerPort == 9005 })
	if !hasP2PPort {
		t.Errorf("EPP container ports %v missing p2p/9005", epp.Ports)
	}
}

func TestStandaloneChartAllActiveMutateObjects(t *testing.T) {
	cfg := testConfig("e2e-mutate")
	cfg.HAMode = HAModeAllActive
	extra := &unstructured.Unstructured{
		Object: map[string]any{
			"apiVersion": "v1",
			"kind":       "Secret",
			"metadata":   map[string]any{"name": "p2p-tls", "namespace": cfg.Namespace},
		},
	}
	cfg.MutateObjects = func(objs []*unstructured.Unstructured) ([]*unstructured.Unstructured, error) {
		out := make([]*unstructured.Unstructured, 0, len(objs))
		for _, obj := range objs {
			if obj.GetKind() == testutils.KindDeployment {
				continue
			}
			out = append(out, obj)
		}
		return append(out, extra), nil
	}

	router, err := renderRouter(context.Background(), cfg, simpleConfig, 2, []int32{8000})
	if err != nil {
		t.Fatal(err)
	}
	if len(router.Selector) == 0 || router.PoolName != poolName || router.eppReplicas != 2 {
		t.Fatalf("metadata not captured before mutation: selector=%v pool=%q replicas=%d",
			router.Selector, router.PoolName, router.eppReplicas)
	}
	hasSecret := slices.ContainsFunc(router.objects, func(obj *unstructured.Unstructured) bool {
		return obj.GetKind() == "Secret" && obj.GetName() == "p2p-tls"
	})
	if !hasSecret {
		t.Fatal("mutated objects missing injected Secret")
	}
	hasDeploy := slices.ContainsFunc(router.objects, func(obj *unstructured.Unstructured) bool {
		return obj.GetKind() == testutils.KindDeployment
	})
	if hasDeploy {
		t.Fatal("mutated objects still contain removed Deployment")
	}

	wantErr := errors.New("boom")
	cfg.MutateObjects = func([]*unstructured.Unstructured) ([]*unstructured.Unstructured, error) {
		return nil, wantErr
	}
	if _, err := renderRouter(context.Background(), cfg, simpleConfig, 2, []int32{8000}); !errors.Is(err, wantErr) {
		t.Fatalf("renderRouter error = %v, want %v", err, wantErr)
	}
}
