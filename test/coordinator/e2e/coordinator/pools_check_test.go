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
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/sets"
	inferenceapi "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

// expectPoolExists asserts that every InferencePool for the active topology
// exists in the test namespace: the single pool covering all three roles
// (single-EPP), or the three role-scoped pools (3-EPP). Their existence is the
// hard signal that the env wired correctly, since every route in the pipeline
// depends on them.
func expectPoolExists() {
	nsName := getNamespace()
	for _, name := range poolNames() {
		pool := &inferenceapi.InferencePool{}
		key := types.NamespacedName{Namespace: nsName, Name: name}
		gomega.Eventually(func() error {
			return testConfig.K8sClient.Get(testConfig.Context, key, pool)
		}, readyTimeout, defaultInterval).Should(
			gomega.Succeed(),
			"InferencePool %q not found in namespace %q", name, nsName,
		)
	}
}

// waitForWorkerRoles waits for each EPP's /v1/endpoints to list a worker for
// every role it serves. A bodyless phase probe can reach any pool endpoint.
// Checking all EPPs in one poll avoids counting a worker from an earlier poll
// after it becomes NotReady.
func waitForWorkerRoles(epps []roleEPP) {
	ginkgo.By("Waiting for each EPP to discover its worker roles")
	pods := testConfig.KubeCli.CoreV1().Pods(getNamespace())
	gomega.Eventually(func() error {
		ctx, cancel := context.WithTimeout(testConfig.Context, 5*time.Second)
		defer cancel()
		for _, e := range epps {
			list, err := pods.List(ctx, metav1.ListOptions{LabelSelector: "app=" + e.eppName})
			if err != nil {
				return err
			}
			if len(list.Items) != 1 || list.Items[0].DeletionTimestamp != nil {
				return fmt.Errorf("waiting for one active %s pod", e.eppName)
			}
			name := list.Items[0].Name
			data, err := fetchEndpoints(ctx, name)
			if err != nil {
				return fmt.Errorf("listing endpoints for %s: %w", name, err)
			}
			if err := checkEndpointRoles(data, e.role); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
		}
		return nil
	}, readyTimeout, defaultInterval).Should(gomega.Succeed())
}

type endpointSnapshot struct {
	Endpoints []struct {
		Name   string            `json:"name"`
		Labels map[string]string `json:"labels"`
	} `json:"endpoints"`
}

func fetchEndpoints(ctx context.Context, pod string) ([]byte, error) {
	pods := testConfig.KubeCli.CoreV1().Pods(getNamespace())
	return pods.ProxyGet("http", pod, "9090", engine.EndpointsAPIPath, nil).DoRaw(ctx)
}

// A successful request alone can pass by chance if both workers were discovered.
func waitForRouterEndpoint(worker string) {
	ginkgo.By("Waiting for the router to discover only " + worker)
	routers := getPodNames(map[string]string{"app": gatewayRouter})
	gomega.Expect(routers).To(gomega.HaveLen(1))
	gomega.Eventually(func(g gomega.Gomega) {
		ctx, cancel := context.WithTimeout(testConfig.Context, 5*time.Second)
		defer cancel()
		data, err := fetchEndpoints(ctx, routers[0])
		g.Expect(err).NotTo(gomega.HaveOccurred())
		var snapshot endpointSnapshot
		g.Expect(json.Unmarshal(data, &snapshot)).To(gomega.Succeed())
		g.Expect(snapshot.Endpoints).To(gomega.HaveLen(1))
		g.Expect(snapshot.Endpoints[0].Name).To(gomega.Equal(worker))
	}, readyTimeout, defaultInterval).Should(gomega.Succeed())
}

func checkEndpointRoles(data []byte, role string) error {
	var snapshot endpointSnapshot
	if err := json.Unmarshal(data, &snapshot); err != nil {
		return err
	}
	missing := sets.New(bylabel.RoleEncode, bylabel.RolePrefill, bylabel.RoleDecode)
	if role != "" {
		missing = sets.New(role)
	}
	for _, ep := range snapshot.Endpoints {
		missing.Delete(ep.Labels[bylabel.RoleLabel])
	}
	if len(missing) > 0 {
		return fmt.Errorf("no endpoints for roles %v", sets.List(missing))
	}
	return nil
}

func TestCheckEndpointRoles(t *testing.T) {
	const (
		encode  = `{"labels":{"llm-d.ai/role":"encode"}}`
		prefill = `{"labels":{"llm-d.ai/role":"prefill"}}`
		decode  = `{"labels":{"llm-d.ai/role":"decode"}}`
	)
	for _, tc := range []struct {
		name      string
		role      string
		endpoints []string
		ready     bool
	}{
		{name: "all_roles", endpoints: []string{encode, decode, prefill}, ready: true},
		{name: "missing_encode", endpoints: []string{prefill, decode}},
		{name: "duplicate_encode_missing_prefill", endpoints: []string{encode, encode, decode}},
		{name: "missing_decode", endpoints: []string{encode, prefill}},
		{name: "role_scoped_pool", role: "prefill", endpoints: []string{prefill}, ready: true},
		{name: "wrong_role_in_scoped_pool", role: "prefill", endpoints: []string{encode}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data := `{"endpoints":[` + strings.Join(tc.endpoints, ",") + `]}`
			err := checkEndpointRoles([]byte(data), tc.role)
			if (err == nil) != tc.ready {
				t.Errorf("checkEndpointRoles() error = %v, want ready = %t", err, tc.ready)
			}
		})
	}
}
