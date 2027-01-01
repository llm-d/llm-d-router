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

package scripts

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"
	"sigs.k8s.io/yaml"
)

// devEnvStubs stand in for the tools kubernetes-dev-env.sh calls. The kustomize output is the InferencePool manifest
// alone, and envsubst is stubbed because the builder image does not have it.
var devEnvStubs = map[string]string{
	"kubectl": `#!/bin/bash
case "$*" in
  "kustomize "*) cat test/e2e/artifacts/components/inference-gateway/inference-pools.yaml ;;
  "-n dev apply -f -") cat > "$STUB_DIR/applied.yaml" ;;
  *" -f -") cat > /dev/null ;;
esac
`,
	"helm": `#!/bin/bash
printf '%q ' "$@" >> "$STUB_DIR/helm.log"
`,
	"envsubst": `#!/bin/bash
exec perl -pe 's/\$\{(\w+)\}/$ENV{$1}/g'
`,
}

// runKubernetesDevEnv runs kubernetes-dev-env.sh against the stubs and returns the directory they write to.
func runKubernetesDevEnv(t *testing.T, env ...string) string {
	t.Helper()
	// Only subprocesses open these files, and go test reruns a cached pass only for files the test itself reads.
	for _, f := range []string{
		"kubernetes-dev-env.sh",
		"../test/e2e/artifacts/components/inference-gateway/inference-pools.yaml",
	} {
		if _, err := os.ReadFile(f); err != nil {
			t.Fatal(err)
		}
	}
	dir := t.TempDir()
	// PATH cannot hold such a directory, so the script would run the real kubectl and helm.
	if strings.ContainsRune(dir, os.PathListSeparator) {
		t.Fatalf("temp dir %q contains %q", dir, os.PathListSeparator)
	}
	for name, body := range devEnvStubs {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "Chart.yaml"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.CommandContext(t.Context(), "bash", "scripts/kubernetes-dev-env.sh")
	cmd.Dir = ".."
	cmd.Env = append([]string{
		"PATH=" + dir + string(os.PathListSeparator) + os.Getenv("PATH"),
		"STUB_DIR=" + dir,
		"VLLM_CHART_DIR=" + dir,
		"NAMESPACE=dev",
		"HF_TOKEN=token",
	}, env...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("kubernetes-dev-env.sh: %v\n%s", err, out)
	}
	return dir
}

func TestKubernetesDevEnvTargetPorts(t *testing.T) {
	// Only a deploy reads this file, so the cleanup test does not need it.
	if _, err := os.ReadFile("../test/e2e/artifacts/config/epp-precise-prefix-cache-config.yaml"); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		env  []string
		want []v1.Port
	}{
		{name: "default", want: []v1.Port{{Number: 8000}}},
		{name: "empty", env: []string{"TARGET_PORTS="}, want: []v1.Port{{Number: 8000}}},
		{name: "exported_by_user", env: []string{"TARGET_PORTS=\n  - number: 8000\n  - number: 8001"},
			want: []v1.Port{{Number: 8000}, {Number: 8001}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b, err := os.ReadFile(filepath.Join(runKubernetesDevEnv(t, tc.env...), "applied.yaml"))
			if err != nil {
				t.Fatal(err)
			}
			var pool v1.InferencePool
			if err := yaml.UnmarshalStrict(b, &pool); err != nil {
				t.Fatalf("applied InferencePool: %v\n%s", err, b)
			}
			if !slices.Equal(pool.Spec.TargetPorts, tc.want) {
				t.Errorf("targetPorts = %v, want %v", pool.Spec.TargetPorts, tc.want)
			}
		})
	}
}

func TestKubernetesDevEnvCleanupRelease(t *testing.T) {
	for _, tc := range []struct {
		name string
		env  []string
		want string
	}{
		{name: "default", want: "vllm"},
		{name: "custom", env: []string{"VLLM_HELM_RELEASE_NAME=myvllm"}, want: "myvllm"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b, err := os.ReadFile(filepath.Join(runKubernetesDevEnv(t, append(tc.env, "CLEAN=true")...), "helm.log"))
			if err != nil {
				t.Fatal(err)
			}
			want := "uninstall " + tc.want + " --namespace dev --ignore-not-found"
			if got := strings.TrimSpace(string(b)); got != want {
				t.Errorf("helm called with %q, want %q", got, want)
			}
		})
	}
}
