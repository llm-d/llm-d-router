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
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"

	"sigs.k8s.io/yaml"
)

// renderPipeline returns the variables kind-dev-env.sh passes to envsubst for the scenario manifests, and the awk
// programs it pipes them through afterwards, in order.
func renderPipeline(t *testing.T) ([]string, []string) {
	t.Helper()
	src, err := os.ReadFile("kind-dev-env.sh")
	if err != nil {
		t.Fatal(err)
	}
	_, block, ok := strings.Cut(string(src), "# Deploy scenario-specific vLLM components")
	if !ok {
		t.Fatal("scenario render pipeline not found in kind-dev-env.sh")
	}
	block, _, ok = strings.Cut(block, "| kubectl --context ${KUBE_CONTEXT} apply -f -")
	if !ok {
		t.Fatal("the scenario render pipeline does not end in kubectl apply")
	}
	_, rest, ok := strings.Cut(block, "envsubst '")
	if !ok {
		t.Fatal("no envsubst in the scenario render pipeline")
	}
	list, _, ok := strings.Cut(rest, "'")
	if !ok {
		t.Fatal("the envsubst variable list is not closed")
	}
	vars := regexp.MustCompile(`\$\{([A-Z0-9_]+)\}`).FindAllStringSubmatch(list, -1)
	names := make([]string, 0, len(vars))
	for _, v := range vars {
		names = append(names, v[1])
	}
	parts := strings.Split(block, "| awk '\n")[1:]
	stages := make([]string, 0, len(parts))
	for _, part := range parts {
		prog, _, ok := strings.Cut(part, "\n  ' \\")
		if !ok {
			t.Fatal("an awk stage in the scenario render pipeline is not closed")
		}
		stages = append(stages, prog)
	}
	if len(stages) == 0 {
		t.Fatal("no awk stage found in the scenario render pipeline")
	}
	return names, stages
}

// renderArgs renders a decode Deployment, as kubectl kustomize emits it, through the script's pipeline and returns
// its container args, with a null item as "<null>". quoted keeps the quotes around the placeholder item.
func renderArgs(t *testing.T, envsubst, stages []string, variable, value string, quoted bool) []string {
	t.Helper()
	const renderedDeployment = `apiVersion: apps/v1
kind: Deployment
spec:
  template:
    spec:
      containers:
      - name: vllm
        args:
        - --port=8000
        - ${VAR}
`
	env := map[string]string{variable: value}
	placeholder := "${" + variable + "}"
	if quoted {
		placeholder = `"` + placeholder + `"`
	}
	out := strings.ReplaceAll(renderedDeployment, "${VAR}", placeholder)
	for _, name := range envsubst {
		out = strings.ReplaceAll(out, "${"+name+"}", env[name])
	}
	for _, prog := range stages {
		cmd := exec.Command("awk", prog)
		cmd.Env = append(os.Environ(), variable+"="+value)
		cmd.Stdin = strings.NewReader(out)
		var stderr strings.Builder
		cmd.Stderr = &stderr
		b, err := cmd.Output()
		if err != nil {
			t.Fatalf("awk: %v\n%s", err, stderr.String())
		}
		out = string(b)
	}
	var d struct {
		Spec struct {
			Template struct {
				Spec struct {
					Containers []struct {
						Args []any `json:"args"`
					} `json:"containers"`
				} `json:"spec"`
			} `json:"template"`
		} `json:"spec"`
	}
	if err := yaml.Unmarshal([]byte(out), &d); err != nil {
		t.Fatalf("rendered manifest is not valid YAML: %v\n%s", err, out)
	}
	args := make([]string, 0, len(d.Spec.Template.Spec.Containers[0].Args))
	for _, a := range d.Spec.Template.Spec.Containers[0].Args {
		if a == nil {
			args = append(args, "<null>")
			continue
		}
		args = append(args, a.(string))
	}
	return args
}

func TestKindDevEnvExtraArgs(t *testing.T) {
	if _, err := exec.LookPath("awk"); err != nil {
		t.Skip("awk is not installed")
	}
	envsubst, stages := renderPipeline(t)
	for _, tc := range []struct {
		name   string
		value  string
		quoted bool
		want   []string
	}{
		{name: "empty drops the item", value: "", want: []string{"--port=8000"}},
		{name: "whitespace only drops the item", value: " \t ", want: []string{"--port=8000"}},
		{name: "one flag", value: "--kv-cache-size=256", want: []string{"--port=8000", "--kv-cache-size=256"}},
		{name: "two flags", value: "--max-model-len=131072 --kv-cache-size=8192",
			want: []string{"--port=8000", "--max-model-len=131072", "--kv-cache-size=8192"}},
		{name: "three flags with surrounding and repeated whitespace", value: "  --a=1   --b=2 \t--c=3  ",
			want: []string{"--port=8000", "--a=1", "--b=2", "--c=3"}},
		{name: "tab separated", value: "--strict\t--max-model-len=131072",
			want: []string{"--port=8000", "--strict", "--max-model-len=131072"}},
		{name: "a JSON value", value: `--mm-processor-kwargs={"num_crops":4}`,
			want: []string{"--port=8000", `--mm-processor-kwargs={"num_crops":4}`}},
		{name: "a JSON value with another flag stays one argument", value: `--mm-processor-kwargs={"num_crops":4} --max-model-len=131072`,
			want: []string{"--port=8000", `--mm-processor-kwargs={"num_crops":4} --max-model-len=131072`}},
		{name: "a quoted value with another flag stays one argument", value: "--chat-template='a b' --max-model-len=4096",
			want: []string{"--port=8000", "--chat-template='a b' --max-model-len=4096"}},
		{name: "a backslash with another flag stays one argument", value: `--model=foo\path --strict`,
			want: []string{"--port=8000", `--model=foo\path --strict`}},
		{name: "multi-line list form", value: "--max-model-len=131072\n        - --strict",
			want: []string{"--port=8000", "--max-model-len=131072", "--strict"}},
		{name: "multi-line continuation folds into one argument", value: "--model=foo\n          --literal",
			want: []string{"--port=8000", "--model=foo --literal"}},
		{name: "quoted empty drops the item", value: "", quoted: true, want: []string{"--port=8000"}},
		{name: "quoted whitespace only is unchanged", value: " ", quoted: true, want: []string{"--port=8000", " "}},
		{name: "quoted one flag", value: "--kv-cache-size=256", quoted: true,
			want: []string{"--port=8000", "--kv-cache-size=256"}},
		{name: "quoted two flags", value: "--max-model-len=131072 --kv-cache-size=8192", quoted: true,
			want: []string{"--port=8000", "--max-model-len=131072", "--kv-cache-size=8192"}},
		{name: "quoted three flags with surrounding and repeated whitespace", value: "  --a=1   --b=2 \t--c=3  ", quoted: true,
			want: []string{"--port=8000", "--a=1", "--b=2", "--c=3"}},
		{name: "quoted tab separated", value: "--strict\t--max-model-len=131072", quoted: true,
			want: []string{"--port=8000", "--strict", "--max-model-len=131072"}},
	} {
		for _, variable := range []string{"VLLM_EXTRA_ARGS_E", "VLLM_EXTRA_ARGS_P", "VLLM_EXTRA_ARGS_D"} {
			t.Run(variable+"/"+tc.name, func(t *testing.T) {
				if got := renderArgs(t, envsubst, stages, variable, tc.value, tc.quoted); !reflect.DeepEqual(got, tc.want) {
					t.Fatalf("args %q, want %q", got, tc.want)
				}
			})
		}
	}
}

// manifest holds the fields of a PodMonitor and of a Deployment that decide which container ports are scraped.
type manifest struct {
	Kind     string `json:"kind"`
	Metadata struct {
		Name string `json:"name"`
	} `json:"metadata"`
	Spec struct {
		Selector struct {
			MatchLabels map[string]string `json:"matchLabels"`
		} `json:"selector"`
		PodMetricsEndpoints []struct {
			Port string `json:"port"`
			Path string `json:"path"`
		} `json:"podMetricsEndpoints"`
		Template struct {
			Metadata struct {
				Labels map[string]string `json:"labels"`
			} `json:"metadata"`
			Spec struct {
				InitContainers []container `json:"initContainers"`
				Containers     []container `json:"containers"`
			} `json:"spec"`
		} `json:"template"`
	} `json:"spec"`
}

type container struct {
	Ports []struct {
		Name string `json:"name"`
	} `json:"ports"`
}

// kustomize renders the manifests of one kind from a kustomization under test/e2e/artifacts.
func kustomize(t *testing.T, dir, kind string) []manifest {
	t.Helper()
	cmd := exec.Command("kubectl", "kustomize", "../test/e2e/artifacts/"+dir)
	var stderr strings.Builder
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("kubectl kustomize %s: %v\n%s", dir, err, stderr.String())
	}
	var found []manifest
	for _, doc := range strings.Split(string(out), "\n---\n") {
		var m manifest
		if err := yaml.Unmarshal([]byte(doc), &m); err != nil {
			t.Fatalf("%s is not valid YAML: %v\n%s", dir, err, doc)
		}
		if m.Kind == kind {
			found = append(found, m)
		}
	}
	return found
}

// scrapedPorts lists what the PodMonitors scrape on a Deployment's pods, as port name plus path.
func scrapedPorts(monitors []manifest, deployment manifest) []string {
	pod := deployment.Spec.Template
	var scraped []string
	for _, m := range monitors {
		selected := true
		for k, v := range m.Spec.Selector.MatchLabels {
			selected = selected && pod.Metadata.Labels[k] == v
		}
		if !selected {
			continue
		}
		for _, e := range m.Spec.PodMetricsEndpoints {
			for _, c := range slices.Concat(pod.Spec.InitContainers, pod.Spec.Containers) {
				for _, p := range c.Ports {
					if p.Name == e.Port {
						scraped = append(scraped, p.Name+e.Path)
					}
				}
			}
		}
	}
	return scraped
}

// No scraped port means a pod's metrics are missed. Two means they are collected twice, because the routing sidecar
// forwards /metrics to the vLLM container in the same pod. The data-parallel rank ports are not scraped.
func TestKindDevEnvPodMonitorScrapesEachModelServerOnce(t *testing.T) {
	if _, err := exec.LookPath("kubectl"); err != nil {
		t.Skip("kubectl is not installed")
	}
	// go test does not see the files kubectl reads. Walking them here stops it reusing a cached pass after they change.
	if err := filepath.WalkDir("../test/e2e/artifacts", func(_ string, _ os.DirEntry, err error) error { return err }); err != nil {
		t.Fatal(err)
	}
	monitors := kustomize(t, "components/monitoring", "PodMonitor")
	for _, tc := range []struct {
		mode string
		want map[string][]string
	}{
		{mode: "epd", want: map[string][]string{"vllm-d": {"http/metrics"}}},
		{mode: "p-d", want: map[string][]string{"vllm-d": {"http/metrics"}, "vllm-p": {"prefill-http/metrics"}}},
		{mode: "e-pd", want: map[string][]string{"vllm-d": {"http/metrics"}, "vllm-e": {"encode-http/metrics"}}},
		{mode: "e-p-d", want: map[string][]string{"vllm-d": {"http/metrics"}, "vllm-e": {"encode-http/metrics"}, "vllm-p": {"prefill-http/metrics"}}},
	} {
		t.Run(tc.mode, func(t *testing.T) {
			got := map[string][]string{}
			for _, d := range kustomize(t, "environments/dev/"+tc.mode, "Deployment") {
				got[d.Metadata.Name] = scrapedPorts(monitors, d)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("scraped ports per Deployment %v, want %v", got, tc.want)
			}
		})
	}
}
