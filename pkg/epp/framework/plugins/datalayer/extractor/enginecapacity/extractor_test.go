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

package enginecapacity

import (
	"context"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"testing"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
)

// captureRegistrar collects PendingRegistrations for test inspection.
type captureRegistrar struct {
	regs []fwkdl.PendingRegistration
}

func (r *captureRegistrar) Register(reg fwkdl.PendingRegistration) error {
	r.regs = append(r.regs, reg)
	return nil
}

func (r *captureRegistrar) epHandler() fwkdl.EndpointExtractor {
	for _, reg := range r.regs {
		if ext, ok := reg.Extractor.(fwkdl.EndpointExtractor); ok {
			return ext
		}
	}
	return nil
}

func (r *captureRegistrar) podHandler() fwkdl.NotificationExtractor {
	for _, reg := range r.regs {
		if ext, ok := reg.Extractor.(fwkdl.NotificationExtractor); ok {
			return ext
		}
	}
	return nil
}

const (
	testPluginName = "test"
	testNamespace  = "default"
)

func readCapacity(ep fwkdl.Endpoint) (*attrenginecapacity.EngineCapacity, bool) {
	dk := attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(testPluginName)
	raw, ok := ep.GetAttributes().Get(dk)
	if !ok {
		return nil, false
	}
	c, ok := raw.(*attrenginecapacity.EngineCapacity)
	return c, ok
}

// newRankEndpoint creates an endpoint whose NamespacedName uses the rank suffix
// matching the real datastore convention (pod.Name + "-rank-" + idx).
func newRankEndpoint(podName string, rank int) fwkdl.Endpoint {
	epName := fmt.Sprintf("%s-rank-%d", podName, rank)
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:     types.NamespacedName{Name: epName, Namespace: testNamespace},
		Name:   podName,
		Labels: map[string]string{"app": "vllm"},
	}, nil)
}

// makePod builds an unstructured Pod with the given containers, readiness, and
// deletion state. Each container is a map with optional "command" and "args"
// string slices.
func makePod(name string, ready bool, containers ...map[string]any) *unstructured.Unstructured {
	u := &unstructured.Unstructured{}
	u.SetGroupVersionKind(podGVK)
	u.SetName(name)
	u.SetNamespace(testNamespace)
	status := "False"
	if ready {
		status = "True"
	}
	_ = unstructured.SetNestedSlice(u.Object, []any{
		map[string]any{"type": "Ready", "status": status},
	}, "status", "conditions")
	if containers != nil {
		list := make([]any, 0, len(containers))
		for _, c := range containers {
			list = append(list, c)
		}
		_ = unstructured.SetNestedSlice(u.Object, list, "spec", "containers")
	}
	return u
}

func container(command, args []string) map[string]any {
	c := map[string]any{"name": "vllm"}
	if command != nil {
		list := make([]any, 0, len(command))
		for _, s := range command {
			list = append(list, s)
		}
		c["command"] = list
	}
	if args != nil {
		list := make([]any, 0, len(args))
		for _, s := range args {
			list = append(list, s)
		}
		c["args"] = list
	}
	return c
}

// getHandlers creates an EngineCapacityExtractor and returns its endpoint and
// pod handlers via a captureRegistrar.
func getHandlers(t *testing.T) (*EngineCapacityExtractor, fwkdl.EndpointExtractor, fwkdl.NotificationExtractor) {
	t.Helper()
	plugin, err := Factory(testPluginName, nil, nil)
	if err != nil {
		t.Fatalf("Factory: %v", err)
	}
	ext := plugin.(*EngineCapacityExtractor)
	var reg captureRegistrar
	if err := ext.RegisterDependencies(&reg); err != nil {
		t.Fatalf("RegisterDependencies: %v", err)
	}
	epH := reg.epHandler()
	podH := reg.podHandler()
	if epH == nil {
		t.Fatal("no EndpointExtractor registered")
	}
	if podH == nil {
		t.Fatal("no NotificationExtractor registered")
	}
	return ext, epH, podH
}

func epEvent(t fwkdl.EventType, ep fwkdl.Endpoint) fwkdl.EndpointEvent {
	return fwkdl.EndpointEvent{Type: t, Endpoint: ep}
}

func podEvent(t fwkdl.EventType, pod *unstructured.Unstructured) fwkdl.NotificationEvent {
	return fwkdl.NotificationEvent{Type: t, Object: pod}
}

// --- command line parsing ---

func TestParseMaxNumSeqs(t *testing.T) {
	seqs := int64(256)
	seqs2 := int64(128)
	tests := []struct {
		name   string
		tokens []string
		want   *int64
	}{
		{name: "separate_value_form", tokens: []string{"vllm", "serve", "model", "--max-num-seqs", "256"}, want: &seqs},
		{name: "inline_value_form", tokens: []string{"--max-num-seqs=256"}, want: &seqs},
		{name: "missing_value", tokens: []string{"--max-num-seqs"}},
		{name: "value_is_flag", tokens: []string{"--max-num-seqs", "--max-model-len", "4096"}},
		{name: "zero_value_ignored", tokens: []string{"--max-num-seqs", "0"}},
		{name: "negative_value_ignored", tokens: []string{"--max-num-seqs", "-1"}},
		{name: "non_numeric_value_ignored", tokens: []string{"--max-num-seqs", "auto"}},
		{name: "last_occurrence_wins", tokens: []string{"--max-num-seqs", "256", "--max-num-seqs", "128"}, want: &seqs2},
		{name: "no_flags", tokens: []string{"vllm", "serve", "--model", "qwen"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := parseMaxNumSeqs(tt.tokens)
			if !equalPtr(got, tt.want) {
				t.Errorf("maxNumSeqs = %v, want %v", ptrStr(got), ptrStr(tt.want))
			}
		})
	}
}

func TestPortEngines(t *testing.T) {
	tests := []struct {
		name   string
		tokens []string
		want   int64
	}{
		{name: "no_data_parallel", tokens: []string{"vllm", "serve", "m"}, want: 1},
		{name: "size_one", tokens: []string{"--data-parallel-size", "1"}, want: 1},
		{name: "internal_lb", tokens: []string{"--data-parallel-size", "4"}, want: 4},
		{name: "internal_lb_short_inline", tokens: []string{"-dp=4"}, want: 4},
		{name: "internal_lb_head_spans_nodes", tokens: []string{"-dp", "16", "-dpl", "8"}, want: 16},
		{name: "external_lb_rank", tokens: []string{"-dp", "4", "--data-parallel-rank", "0"}, want: 1},
		{name: "external_lb_flag", tokens: []string{"-dp", "4", "--data-parallel-external-lb"}, want: 1},
		{name: "external_lb_flag_negated", tokens: []string{"-dp", "4", "-dpe", "--no-data-parallel-external-lb"}, want: 4},
		{name: "multi_port_external_lb", tokens: []string{"-dp", "4", "-dpl", "4", "-dpm"}, want: 1},
		{name: "hybrid_lb", tokens: []string{"--data-parallel-hybrid-lb", "-dp", "16", "--data-parallel-size-local", "8"}, want: 8},
		{name: "hybrid_lb_inferred_from_start_rank", tokens: []string{"-dp", "16", "-dpl", "8", "--data-parallel-start-rank", "8"}, want: 8},
		{name: "hybrid_lb_negated", tokens: []string{"-dph", "--no-data-parallel-hybrid-lb", "-dp", "16", "-dpl", "8"}, want: 16},
		{name: "hybrid_lb_single_node", tokens: []string{"-dph", "-dp", "4", "-dpl", "4"}, want: 4},
		{name: "hybrid_lb_without_local_size", tokens: []string{"-dph", "-dp", "16"}, want: 1},
		{name: "start_rank_without_local_size", tokens: []string{"-dp", "4", "-dpr", "0"}, want: 4},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := portEngines(tt.tokens); got != tt.want {
				t.Errorf("portEngines = %d, want %d", got, tt.want)
			}
		})
	}
}

func ptrStr(p *int64) string {
	if p == nil {
		return "<nil>"
	}
	return strconv.FormatInt(*p, 10)
}

func equalPtr(got, want *int64) bool {
	if got == nil || want == nil {
		return got == want
	}
	return *got == *want
}

func TestParseCapacity(t *testing.T) {
	for _, tt := range []struct {
		name          string
		command, args []string
		want          podCapacity
	}{
		{name: "command_and_args", command: []string{"vllm", "serve", "model", "-dp", "2"}, args: []string{"--max-num-seqs=64"}, want: podCapacity{hasSeqs: true, engine: 64, port: 128}},
		// A shell wrapper carries the whole engine command line as one argument.
		{name: "script", command: []string{"bash", "-c"}, args: []string{"vllm serve model --data-parallel-size 4 --max-num-seqs 256"}, want: podCapacity{hasSeqs: true, engine: 256, port: 1024}},
		{name: "no_limit", args: []string{"--model", "qwen", "-dp", "2"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := parseCapacity(commandLine(container(tt.command, tt.args))); got != tt.want {
				t.Errorf("capacity = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestParsePodEngines_NoContainers(t *testing.T) {
	if got := parsePodEngines(makePod("worker-4", true)); len(got.engines) != 0 {
		t.Errorf("expected no engines, got %+v", got)
	}
}

// portedContainer is a container with the ports that it declares.
func portedContainer(args []string, ports ...int64) map[string]any {
	c := container(nil, args)
	list := make([]any, 0, len(ports))
	for _, port := range ports {
		list = append(list, map[string]any{"containerPort": port})
	}
	c["ports"] = list
	return c
}

// TestEngineBehindPort gives each endpoint the limits of the engine behind its
// port. Every engine sets another --max-num-seqs.
func TestEngineBehindPort(t *testing.T) {
	const unknown = 0
	prefill, decode := []string{"--max-num-seqs", "16"}, []string{"--max-num-seqs", "256"}
	sidecar := []string{"--port=8000", "--model-server-port=8200"}
	native := container(nil, sidecar)
	native["restartPolicy"] = "Always"
	for _, tt := range []struct {
		name             string
		containers, init []map[string]any
		// want is the --max-num-seqs of the endpoint on each port.
		want map[string]int64
	}{
		{name: "declared_ports", containers: []map[string]any{portedContainer(prefill, 8000), portedContainer(decode, 8001)}, want: map[string]int64{"8000": 16, "8001": 256}},
		{name: "ports_on_the_command_line", containers: []map[string]any{container(nil, append([]string{"--port=8000"}, prefill...)), container(nil, append([]string{"--port", "8001"}, decode...))}, want: map[string]int64{"8000": 16, "8001": 256}},
		{name: "two_engines_without_ports", containers: []map[string]any{container(nil, prefill), container(nil, decode)}, want: map[string]int64{"8000": unknown}},
		{name: "one_engine_without_ports", containers: []map[string]any{container([]string{"helper"}, []string{"--data-parallel-size", "8"}), container(nil, decode)}, want: map[string]int64{"8000": 256}},
		{name: "one_engine_with_a_port_for_each_rank", containers: []map[string]any{portedContainer(decode, 8000)}, want: map[string]int64{"8000": 256, "8001": 256}},
		{name: "llm_d_sidecar", containers: []map[string]any{container(nil, sidecar), portedContainer(decode, 8200), portedContainer(prefill, 8100)}, want: map[string]int64{"8000": 256, "8100": 16}},
		{name: "llm_d_sidecar_as_init_container", containers: []map[string]any{portedContainer(prefill, 8100), portedContainer(decode, 8200)}, init: []map[string]any{native}, want: map[string]int64{"8000": 256, "8100": 16}},
		{name: "data_parallel_sidecar_with_a_container_for_each_rank", containers: []map[string]any{container(nil, append([]string{"--data-parallel-size=2"}, sidecar...)), portedContainer(prefill, 8200), portedContainer(decode, 8201)}, want: map[string]int64{"8000": 16, "8001": 256}},
		{name: "data_parallel_sidecar_with_ranks_in_one_container", containers: []map[string]any{container(nil, []string{"--model-server-port=8200", "--data-parallel-size=2"}), portedContainer(decode, 8200), portedContainer(prefill, 8100)}, want: map[string]int64{"8000": 256, "8001": 256, "8100": 16}},
		{name: "data_parallel_sidecar_with_a_rank_without_limits", containers: []map[string]any{container(nil, append([]string{"--data-parallel-size=2"}, sidecar...)), portedContainer(prefill, 8200), portedContainer(nil, 8201)}, want: map[string]int64{"8000": 16, "8001": unknown}},
		{name: "llm_d_sidecar_on_its_default_port", containers: []map[string]any{container(nil, []string{"--model-server-port=8200"}), portedContainer(prefill, 8100), portedContainer(decode, 8200)}, want: map[string]int64{"8000": 256}},
		{name: "llm_d_sidecar_of_an_engine_without_ports", containers: []map[string]any{container(nil, sidecar), container(nil, decode)}, want: map[string]int64{"8000": 256}},
		{name: "llm_d_sidecar_of_a_container_without_limits", containers: []map[string]any{container(nil, sidecar), portedContainer(prefill, 8100), portedContainer(nil, 8200)}, want: map[string]int64{"8000": unknown}},
		{name: "llm_d_sidecar_of_a_port_that_no_container_declares", containers: []map[string]any{container(nil, sidecar), portedContainer(prefill, 8100), container(nil, nil)}, want: map[string]int64{"8000": unknown}},
		{name: "other_proxy", containers: []map[string]any{portedContainer(nil, 8443), portedContainer(decode, 8000)}, want: map[string]int64{"8443": 256}},
		{name: "second_engine_without_limits", containers: []map[string]any{portedContainer(prefill, 8000), portedContainer(nil, 8001)}, want: map[string]int64{"8000": 16, "8001": unknown}},
		{name: "pool_on_the_port_of_a_container_without_limits", containers: []map[string]any{portedContainer(prefill, 8000), portedContainer(nil, 8001)}, want: map[string]int64{"8001": 16}},
		{name: "finished_init_container", containers: []map[string]any{container(nil, decode)}, init: []map[string]any{portedContainer(prefill, 8000)}, want: map[string]int64{"8000": 256}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, epH, podH := getHandlers(t)
			pod := makePod("pod", true, tt.containers...)
			if tt.init != nil {
				list := make([]any, 0, len(tt.init))
				for _, c := range tt.init {
					list = append(list, c)
				}
				_ = unstructured.SetNestedSlice(pod.Object, list, "spec", "initContainers")
			}
			if err := podH.Extract(t.Context(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
				t.Fatalf("podH.Extract: %v", err)
			}
			endpoints := make(map[string]fwkdl.Endpoint, len(tt.want))
			// The last port comes first, so an endpoint can lose the limits that it got
			// before the other one came.
			for i, port := range slices.Backward(slices.Sorted(maps.Keys(tt.want))) {
				endpoints[port] = newRankEndpoint("pod", i)
				endpoints[port].GetMetadata().Port = port
				if err := epH.Extract(t.Context(), epEvent(fwkdl.EventAddOrUpdate, endpoints[port])); err != nil {
					t.Fatalf("epH.Extract: %v", err)
				}
			}
			for port, want := range tt.want {
				got, ok := readCapacity(endpoints[port])
				if !ok {
					t.Fatalf("port %s: no EngineCapacity attribute", port)
				}
				if want == unknown && got.MaxNumSeqs != nil || want != unknown && (got.MaxNumSeqs == nil || *got.MaxNumSeqs != want) {
					t.Errorf("port %s: MaxNumSeqs = %v, want %d", port, ptrStr(got.MaxNumSeqs), want)
				}
			}
		})
	}
}

// TestQueueOfEachContainer checks that the endpoints of another container do not
// count as ranks: each SGLang container is behind one port with all its ranks.
func TestQueueOfEachContainer(t *testing.T) {
	_, epH, podH := getHandlers(t)
	pod := makePod("pod", true,
		portedContainer([]string{"--dp-size", "2", "--max-queued-requests", "5"}, 8000),
		portedContainer([]string{"--dp-size", "4", "--max-queued-requests", "5"}, 8001))
	if err := podH.Extract(t.Context(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}
	endpoints := []fwkdl.Endpoint{newRankEndpoint("pod", 0), newRankEndpoint("pod", 1)}
	for i, ep := range endpoints {
		ep.GetMetadata().Port = strconv.Itoa(8000 + i)
		if err := epH.Extract(t.Context(), epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
			t.Fatalf("epH.Extract: %v", err)
		}
	}
	checkQueues := func(when string, want ...int64) {
		t.Helper()
		for i, want := range want {
			got, ok := readCapacity(endpoints[i])
			if !ok || got.MaxQueuedRequests == nil || *got.MaxQueuedRequests != want {
				t.Errorf("%s: endpoint %d: capacity %+v, want a queue cap of %d", when, i, got, want)
			}
		}
	}
	checkQueues("one endpoint each", 10, 20)

	rank := newRankEndpoint("pod", 2)
	rank.GetMetadata().Port, rank.GetMetadata().RankByHeader = "8000", true
	if err := epH.Extract(t.Context(), epEvent(fwkdl.EventAddOrUpdate, rank)); err != nil {
		t.Fatalf("epH.Extract: %v", err)
	}
	checkQueues("second rank of the first container", 5, 20)
	if err := epH.Extract(t.Context(), epEvent(fwkdl.EventDelete, rank)); err != nil {
		t.Fatalf("epH.Extract: %v", err)
	}
	checkQueues("without the second rank", 10, 20)
}

// TestQueueOfRustServerRank checks that a port of SGLang's Rust server has the queue of one rank, also
// when the pool lists one port only and after an update of the pod.
func TestQueueOfRustServerRank(t *testing.T) {
	for _, tc := range []struct {
		name string
		env  []any
		want int64
	}{
		{name: "rust_server", env: []any{map[string]any{"name": "SGLANG_RUST_SERVER", "value": "1"}}, want: 5},
		{name: "rust_server_in_words", env: []any{map[string]any{"name": "SGLANG_RUST_SERVER", "value": "True"}}, want: 5},
		{name: "rust_server_off", env: []any{map[string]any{"name": "SGLANG_RUST_SERVER", "value": "0"}}, want: 10},
		{name: "value_not_in_the_pod_spec", env: []any{map[string]any{"name": "SGLANG_RUST_SERVER", "valueFrom": map[string]any{}}}, want: 10},
		{name: "no_env", want: 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, epH, podH := getHandlers(t)
			c := container(nil, []string{"--max-queued-requests", "5", "--dp-size", "2"})
			if tc.env != nil {
				c["env"] = tc.env
			}
			ep := newRankEndpoint("worker-sglang", 0)
			if err := epH.Extract(t.Context(), epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
				t.Fatalf("epH.Extract: %v", err)
			}
			for range 2 {
				if err := podH.Extract(t.Context(), podEvent(fwkdl.EventAddOrUpdate, makePod("worker-sglang", true, c))); err != nil {
					t.Fatalf("podH.Extract: %v", err)
				}
				got, ok := readCapacity(ep)
				if !ok {
					t.Fatal("expected EngineCapacity attribute")
				}
				if got.MaxQueuedRequests == nil || *got.MaxQueuedRequests != tc.want {
					t.Errorf("MaxQueuedRequests = %v, want %d", ptrStr(got.MaxQueuedRequests), tc.want)
				}
			}
		})
	}
}

// --- pod event then endpoint event (normal production order) ---

func TestPodFirst_SingleEndpoint(t *testing.T) {
	_, epH, podH := getHandlers(t)

	pod := makePod("worker-5", true, container(nil, []string{"--max-num-seqs", "256"}))
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}

	ep := newRankEndpoint("worker-5", 0)
	if err := epH.Extract(context.Background(), epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
		t.Fatalf("epH.Extract: %v", err)
	}

	got, ok := readCapacity(ep)
	if !ok {
		t.Fatal("expected EngineCapacity attribute")
	}
	if got.MaxNumSeqs == nil || *got.MaxNumSeqs != 256 {
		t.Errorf("MaxNumSeqs = %v, want 256", ptrStr(got.MaxNumSeqs))
	}
}

func TestPodFirst_MultiRank(t *testing.T) {
	_, epH, podH := getHandlers(t)

	pod := makePod("worker-6", true, container(nil, []string{"--max-num-seqs=64"}))
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}

	eps := []fwkdl.Endpoint{newRankEndpoint("worker-6", 0), newRankEndpoint("worker-6", 1)}
	for i, ep := range eps {
		if err := epH.Extract(context.Background(), epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
			t.Fatalf("epH.Extract rank %d: %v", i, err)
		}
	}

	for i, ep := range eps {
		got, ok := readCapacity(ep)
		if !ok {
			t.Fatalf("rank %d: expected EngineCapacity attribute", i)
		}
		if got.MaxNumSeqs == nil || *got.MaxNumSeqs != 64 {
			t.Errorf("rank %d: MaxNumSeqs = %v, want 64", i, ptrStr(got.MaxNumSeqs))
		}
	}
}

// TestDataParallelCapacity stamps one endpoint added before the pod event and
// one added after it, covering both stamping paths.
func TestDataParallelCapacity(t *testing.T) {
	tests := []struct {
		name         string
		args         []string
		rankByHeader bool
		want         int64
	}{
		{name: "pod_endpoint_internal_lb", args: []string{"--data-parallel-size", "4", "--max-num-seqs", "64"}, want: 256},
		{name: "pod_endpoint_hybrid_lb", args: []string{"-dph", "-dp", "16", "-dpl", "8", "--max-num-seqs", "64"}, want: 512},
		{name: "pod_endpoint_external_lb", args: []string{"-dp", "4", "-dpn", "2", "--max-num-seqs", "64"}, want: 64},
		{name: "pod_endpoint_external_lb_dashed", args: []string{"-dp", "4", "--data-parallel-rank=0", "--max-num-seqs", "64"}, want: 64},
		{name: "pod_endpoint_external_lb_underscored", args: []string{"-dp", "4", "--data_parallel_rank=0", "--max-num-seqs", "64"}, want: 64},
		{name: "pod_endpoint_hybrid_lb_underscored", args: []string{"--data_parallel_hybrid_lb", "-dp", "16", "-dpl", "8", "--max-num-seqs", "64"}, want: 512},
		{name: "pod_endpoint_hybrid_lb_negated_underscored", args: []string{"-dph", "--no-data_parallel_hybrid_lb", "-dp", "16", "-dpl", "8", "--max-num-seqs", "64"}, want: 1024},
		{name: "pod_endpoint_internal_lb_underscored", args: []string{"--data_parallel_size", "4", "--max_num_seqs=64"}, want: 256},
		{name: "rank_endpoint", args: []string{"--data-parallel-size", "4", "--max-num-seqs", "64"}, rankByHeader: true, want: 64},
		{name: "pod_endpoint_overflow_saturates", args: []string{"-dp", "2", "--max-num-seqs", strconv.FormatInt(math.MaxInt64, 10)}, want: math.MaxInt64},
		{name: "vllm_cap_below_running", args: []string{"--max-num-seqs", "64", "--max-num-queued-reqs", "32"}, want: 32},
		{name: "vllm_cap_above_running", args: []string{"--max-num-seqs", "64", "--max-num-queued-reqs", "80"}, want: 64},
		{name: "vllm_cap_shared_by_ranks", args: []string{"-dp", "4", "--max-num-seqs", "64", "--max-num-queued-reqs", "100"}, want: 100},
		{name: "vllm_cap_of_rank_endpoint", args: []string{"-dp", "4", "--max-num-seqs", "64", "--max-num-queued-reqs", "100"}, rankByHeader: true, want: 64},
		{name: "vllm_cap_zero", args: []string{"--max-num-seqs", "64", "--max-num-queued-reqs", "0"}, want: 0},
		{name: "vllm_cap_zero_of_rank_endpoint", args: []string{"-dp", "4", "--max-num-seqs", "64", "--max-num-queued-reqs", "0"}, rankByHeader: true, want: 0},
		{name: "vllm_cap_overridden_to_zero", args: []string{"--max-num-seqs", "64", "--max-num-queued-reqs", "32", "--max-num-queued-reqs", "0"}, want: 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, epH, podH := getHandlers(t)
			newEndpoint := func(rank int) fwkdl.Endpoint {
				ep := newRankEndpoint("dp-pod", rank)
				ep.GetMetadata().RankByHeader = tt.rankByHeader
				return ep
			}
			before, after := newEndpoint(0), newEndpoint(1)

			if err := epH.Extract(t.Context(), epEvent(fwkdl.EventAddOrUpdate, before)); err != nil {
				t.Fatalf("epH.Extract: %v", err)
			}
			pod := makePod("dp-pod", true, container([]string{"vllm", "serve", "m"}, tt.args))
			if err := podH.Extract(t.Context(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
				t.Fatalf("podH.Extract: %v", err)
			}
			if err := epH.Extract(t.Context(), epEvent(fwkdl.EventAddOrUpdate, after)); err != nil {
				t.Fatalf("epH.Extract: %v", err)
			}

			for _, ep := range []fwkdl.Endpoint{before, after} {
				got, ok := readCapacity(ep)
				if !ok {
					t.Fatalf("%s: expected EngineCapacity attribute", ep.GetMetadata().ID.Name)
				}
				if got.MaxNumSeqs == nil || *got.MaxNumSeqs != tt.want {
					t.Errorf("%s: MaxNumSeqs = %v, want %d", ep.GetMetadata().ID.Name, ptrStr(got.MaxNumSeqs), tt.want)
				}
			}
		})
	}
}

func TestMaxQueuedRequests(t *testing.T) {
	tests := []struct {
		name string
		args []string
		// wantPod is the cap of an endpoint that carries every rank of the pod, and wantRank that of
		// an endpoint that carries one rank.
		wantPod, wantRank *int64
	}{
		{name: "sglang", args: []string{"--max-queued-requests", "16"}, wantPod: ptr.To[int64](16), wantRank: ptr.To[int64](16)},
		{name: "sglang_dp", args: []string{"--dp-size", "4", "--max-queued-requests=16"}, wantPod: ptr.To[int64](64), wantRank: ptr.To[int64](16)},
		{name: "sglang_dp_attention", args: []string{"--attn-dp-size=8", "--max-queued-requests", "16"}, wantPod: ptr.To[int64](128), wantRank: ptr.To[int64](16)},
		{name: "sglang_overflow_saturates", args: []string{"--dp-size", "4", "--attn-dp-size", strconv.FormatInt(math.MaxInt64, 10), "--max-queued-requests", "16"}, wantPod: ptr.To[int64](math.MaxInt64), wantRank: ptr.To[int64](16)},
		{name: "sglang_zero", args: []string{"--dp-size", "4", "--max-queued-requests", "0"}, wantPod: ptr.To[int64](0), wantRank: ptr.To[int64](0)},
		{name: "sglang_ignores_cap_when_disaggregated", args: []string{"--disaggregation-mode", "decode", "--max-queued-requests", "16"}},
		{name: "sglang_disaggregation_mode_null", args: []string{"--disaggregation-mode", "null", "--max-queued-requests", "16"}, wantPod: ptr.To[int64](16), wantRank: ptr.To[int64](16)},
		{name: "sglang_disaggregation_mode_overridden_to_null", args: []string{"--disaggregation-mode", "decode", "--max-queued-requests", "16", "--disaggregation-mode=null"}, wantPod: ptr.To[int64](16), wantRank: ptr.To[int64](16)},
		{name: "sglang_disaggregation_mode_overridden_to_decode", args: []string{"--disaggregation-mode", "null", "--max-queued-requests", "16", "--disaggregation-mode=decode"}},
		{name: "simulator_rank_on_each_port", args: []string{"--data-parallel-size", "2", "--max-num-seqs", "256", "--max-waiting-queue-length", "2048"}, wantPod: ptr.To[int64](2048), wantRank: ptr.To[int64](2048)},
		{name: "simulator_zero", args: []string{"--max-waiting-queue-length", "0"}, wantPod: ptr.To[int64](0), wantRank: ptr.To[int64](0)},
		{name: "simulator_overridden_to_zero", args: []string{"--max-waiting-queue-length", "8", "--max-waiting-queue-length=0"}, wantPod: ptr.To[int64](0), wantRank: ptr.To[int64](0)},
		{name: "vllm_cap_counts_running", args: []string{"--max-num-seqs", "64", "--max-num-queued-reqs", "80"}, wantPod: ptr.To[int64](16), wantRank: ptr.To[int64](16)},
		{name: "vllm_dp_shares_cap", args: []string{"-dp", "4", "--max-num-seqs", "64", "--max-num-queued-reqs", "300"}, wantPod: ptr.To[int64](44), wantRank: ptr.To[int64](44)},
		{name: "vllm_cap_below_running", args: []string{"--max-num-seqs", "64", "--max-num-queued-reqs", "32"}, wantPod: ptr.To[int64](0), wantRank: ptr.To[int64](0)},
		{name: "vllm_max_num_seqs_unknown", args: []string{"--max-num-queued-reqs", "80"}},
		{name: "vllm_zero", args: []string{"--max-num-seqs", "64", "--max-num-queued-reqs", "0"}, wantPod: ptr.To[int64](0), wantRank: ptr.To[int64](0)},
		{name: "vllm_overridden_to_zero_max_num_seqs_unknown", args: []string{"--max-num-queued-reqs", "80", "--max-num-queued-reqs=0"}, wantPod: ptr.To[int64](0), wantRank: ptr.To[int64](0)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			layouts := []struct {
				name         string
				endpoints    int
				rankByHeader bool
				want         *int64
			}{
				{name: "one_endpoint", endpoints: 1, want: tt.wantPod},
				{name: "rank_behind_header", endpoints: 2, rankByHeader: true, want: tt.wantRank},
				{name: "port_for_each_rank", endpoints: 2, want: tt.wantRank},
			}
			for _, layout := range layouts {
				_, epH, podH := getHandlers(t)
				endpoints := make([]fwkdl.Endpoint, layout.endpoints)
				for rank := range endpoints {
					endpoints[rank] = newRankEndpoint("queue-pod", rank)
					endpoints[rank].GetMetadata().RankByHeader = layout.rankByHeader
					if err := epH.Extract(t.Context(), epEvent(fwkdl.EventAddOrUpdate, endpoints[rank])); err != nil {
						t.Fatalf("epH.Extract: %v", err)
					}
					// The pod event arrives between the first endpoint and the others.
					if rank > 0 {
						continue
					}
					pod := makePod("queue-pod", true, container(nil, tt.args))
					if err := podH.Extract(t.Context(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
						t.Fatalf("podH.Extract: %v", err)
					}
				}

				for _, ep := range endpoints {
					got, ok := readCapacity(ep)
					if !ok {
						got = &attrenginecapacity.EngineCapacity{}
					}
					if !equalPtr(got.MaxQueuedRequests, layout.want) {
						t.Errorf("%s: %s: MaxQueuedRequests = %v, want %v", layout.name, ep.GetMetadata().ID.Name, ptrStr(got.MaxQueuedRequests), ptrStr(layout.want))
					}
					if !hasFlag(tt.args, maxNumSeqsFlag) && got.MaxNumSeqs != nil {
						t.Errorf("%s: %s: MaxNumSeqs = %d, want nil without --max-num-seqs", layout.name, ep.GetMetadata().ID.Name, *got.MaxNumSeqs)
					}
				}
			}
		})
	}
}

// TestDataParallelCapacity_EndpointBecomesRank covers a pod annotated with
// llm-d.ai/data-parallel-size-local while it runs: the datastore keeps the
// endpoint's ID, updates its metadata in place and sends an update event.
func TestDataParallelCapacity_EndpointBecomesRank(t *testing.T) {
	_, epH, podH := getHandlers(t)

	ep := newRankEndpoint("dp-pod-flip", 0)
	if err := epH.Extract(t.Context(), epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
		t.Fatalf("epH.Extract: %v", err)
	}
	pod := makePod("dp-pod-flip", true, container(nil, []string{"--data-parallel-size", "4", "--max-num-seqs", "64"}))
	if err := podH.Extract(t.Context(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}
	got, ok := readCapacity(ep)
	if !ok {
		t.Fatal("expected EngineCapacity attribute")
	}
	if got.MaxNumSeqs == nil || *got.MaxNumSeqs != 256 {
		t.Fatalf("pod-level endpoint: MaxNumSeqs = %v, want 256", ptrStr(got.MaxNumSeqs))
	}

	meta := ep.GetMetadata().Clone()
	meta.RankByHeader = true
	ep.UpdateMetadata(meta)
	if err := epH.Extract(t.Context(), epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
		t.Fatalf("epH.Extract: %v", err)
	}
	got, ok = readCapacity(ep)
	if !ok {
		t.Fatal("expected EngineCapacity attribute")
	}
	if got.MaxNumSeqs == nil || *got.MaxNumSeqs != 64 {
		t.Errorf("rank endpoint: MaxNumSeqs = %v, want 64", ptrStr(got.MaxNumSeqs))
	}
}

// --- endpoint event then pod event (race edge case) ---

func TestEndpointFirst_StampedByLaterPodEvent(t *testing.T) {
	_, epH, podH := getHandlers(t)

	ep := newRankEndpoint("worker-7", 0)
	if err := epH.Extract(context.Background(), epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
		t.Fatalf("epH.Extract: %v", err)
	}
	if _, ok := readCapacity(ep); ok {
		t.Fatal("expected no attribute before the pod event")
	}

	pod := makePod("worker-7", true, container(nil, []string{"--max-num-seqs", "32"}))
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}

	got, ok := readCapacity(ep)
	if !ok {
		t.Fatal("expected EngineCapacity attribute after the pod event")
	}
	if got.MaxNumSeqs == nil || *got.MaxNumSeqs != 32 {
		t.Errorf("MaxNumSeqs = %v, want 32", ptrStr(got.MaxNumSeqs))
	}
}

// --- pods without discoverable limits ---

func TestPodWithoutFlags_NoAttribute(t *testing.T) {
	_, epH, podH := getHandlers(t)

	pod := makePod("worker-8", true, container(nil, []string{"--model", "qwen"}))
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}

	ep := newRankEndpoint("worker-8", 0)
	if err := epH.Extract(context.Background(), epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
		t.Fatalf("epH.Extract: %v", err)
	}
	if _, ok := readCapacity(ep); ok {
		t.Error("expected no EngineCapacity attribute for a pod without engine limits")
	}
}

// --- readiness filtering and cache lifecycle ---

func TestNotReadyPod_NotCached(t *testing.T) {
	ext, epH, podH := getHandlers(t)

	pod := makePod("worker-9", false, container(nil, []string{"--max-num-seqs", "256"}))
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}

	ep := newRankEndpoint("worker-9", 0)
	if err := epH.Extract(context.Background(), epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
		t.Fatalf("epH.Extract: %v", err)
	}
	if _, ok := readCapacity(ep); ok {
		t.Error("expected no EngineCapacity attribute for a not-ready pod")
	}

	ext.mu.Lock()
	_, cached := ext.capacities[types.NamespacedName{Name: "worker-9", Namespace: testNamespace}]
	ext.mu.Unlock()
	if cached {
		t.Error("expected capacity not cached for not-ready pod")
	}
}

func TestNotReadyEvictsCache(t *testing.T) {
	ext, _, podH := getHandlers(t)

	podKey := types.NamespacedName{Name: "worker-10", Namespace: testNamespace}
	ready := makePod("worker-10", true, container(nil, []string{"--max-num-seqs", "256"}))
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventAddOrUpdate, ready)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}
	ext.mu.Lock()
	_, cached := ext.capacities[podKey]
	ext.mu.Unlock()
	if !cached {
		t.Fatal("precondition: expected capacity cached")
	}

	notReady := makePod("worker-10", false, container(nil, []string{"--max-num-seqs", "256"}))
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventAddOrUpdate, notReady)); err != nil {
		t.Fatalf("podH.Extract not-ready: %v", err)
	}
	ext.mu.Lock()
	_, still := ext.capacities[podKey]
	ext.mu.Unlock()
	if still {
		t.Error("expected capacity cache evicted when pod becomes not-ready")
	}
}

func TestPodDelete_ClearsCache(t *testing.T) {
	ext, _, podH := getHandlers(t)

	podKey := types.NamespacedName{Name: "worker-11", Namespace: testNamespace}
	ready := makePod("worker-11", true, container(nil, []string{"--max-num-seqs", "256"}))
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventAddOrUpdate, ready)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}

	deleted := makePod("worker-11", false)
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventDelete, deleted)); err != nil {
		t.Fatalf("podH.Extract delete: %v", err)
	}
	ext.mu.Lock()
	_, still := ext.capacities[podKey]
	ext.mu.Unlock()
	if still {
		t.Error("expected capacity cache cleared on pod delete")
	}
}

func TestPodUpdate_RestampsEndpoints(t *testing.T) {
	_, epH, podH := getHandlers(t)

	ep := newRankEndpoint("worker-12", 0)
	if err := epH.Extract(context.Background(), epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
		t.Fatalf("epH.Extract: %v", err)
	}

	first := makePod("worker-12", true, container(nil, []string{"--max-num-seqs", "16"}))
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventAddOrUpdate, first)); err != nil {
		t.Fatalf("podH.Extract first: %v", err)
	}
	got, ok := readCapacity(ep)
	if !ok || got.MaxNumSeqs == nil || *got.MaxNumSeqs != 16 {
		t.Fatalf("MaxNumSeqs = %v, want 16", ptrStr(got.MaxNumSeqs))
	}

	// The same pod name is recreated with different limits (StatefulSet rollout).
	second := makePod("worker-12", true, container(nil, []string{"--max-num-seqs", "48"}))
	if err := podH.Extract(context.Background(), podEvent(fwkdl.EventAddOrUpdate, second)); err != nil {
		t.Fatalf("podH.Extract second: %v", err)
	}
	got, ok = readCapacity(ep)
	if !ok || got.MaxNumSeqs == nil || *got.MaxNumSeqs != 48 {
		t.Errorf("MaxNumSeqs = %v, want 48 after update", ptrStr(got.MaxNumSeqs))
	}
}

// TestEndpointDelete_RestampsTheLastEndpoint checks the queue cap of the endpoint that an SGLang pod with
// two ranks keeps. Behind one port it gets the queues of both ranks, and with a port for each rank it
// keeps the queue of its own.
func TestEndpointDelete_RestampsTheLastEndpoint(t *testing.T) {
	for _, tc := range []struct {
		name         string
		rankByHeader bool
		want         int64
	}{
		{name: "ranks_behind_one_port", rankByHeader: true, want: 10},
		{name: "a_port_for_each_rank", want: 5},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, epH, podH := getHandlers(t)
			ep0, ep1 := newRankEndpoint("worker-sglang", 0), newRankEndpoint("worker-sglang", 1)
			ep1.GetMetadata().RankByHeader = tc.rankByHeader
			pod := makePod("worker-sglang", true, container(nil, []string{"--max-queued-requests", "5", "--dp-size", "2"}))
			if err := podH.Extract(t.Context(), podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
				t.Fatalf("podH.Extract: %v", err)
			}
			for _, step := range []struct {
				event fwkdl.EndpointEvent
				want  int64
			}{
				{event: epEvent(fwkdl.EventAddOrUpdate, ep0), want: 10},
				{event: epEvent(fwkdl.EventAddOrUpdate, ep1), want: 5},
				{event: epEvent(fwkdl.EventDelete, ep1), want: tc.want},
			} {
				if err := epH.Extract(t.Context(), step.event); err != nil {
					t.Fatalf("epH.Extract: %v", err)
				}
				got, ok := readCapacity(ep0)
				if !ok {
					t.Fatal("expected EngineCapacity attribute")
				}
				if got.MaxQueuedRequests == nil || *got.MaxQueuedRequests != step.want {
					t.Errorf("after %v: MaxQueuedRequests = %v, want %d", step.event.Type, ptrStr(got.MaxQueuedRequests), step.want)
				}
			}
		})
	}
}

func TestEndpointDelete_RemovesFromMap(t *testing.T) {
	ext, epH, _ := getHandlers(t)

	podKey := types.NamespacedName{Name: "worker-13", Namespace: testNamespace}
	ep0 := newRankEndpoint("worker-13", 0)
	ep1 := newRankEndpoint("worker-13", 1)
	_ = epH.Extract(context.Background(), epEvent(fwkdl.EventAddOrUpdate, ep0))
	_ = epH.Extract(context.Background(), epEvent(fwkdl.EventAddOrUpdate, ep1))

	ext.mu.Lock()
	count := len(ext.endpoints[podKey])
	ext.mu.Unlock()
	if count != 2 {
		t.Fatalf("precondition: expected 2 endpoints, got %d", count)
	}

	if err := epH.Extract(context.Background(), epEvent(fwkdl.EventDelete, ep0)); err != nil {
		t.Fatalf("epH.Extract delete: %v", err)
	}
	ext.mu.Lock()
	count = len(ext.endpoints[podKey])
	ext.mu.Unlock()
	if count != 1 {
		t.Errorf("expected 1 endpoint after deleting rank-0, got %d", count)
	}

	if err := epH.Extract(context.Background(), epEvent(fwkdl.EventDelete, ep1)); err != nil {
		t.Fatalf("epH.Extract delete: %v", err)
	}
	ext.mu.Lock()
	_, still := ext.endpoints[podKey]
	ext.mu.Unlock()
	if still {
		t.Error("expected pod entry removed from map when all endpoints deleted")
	}
}

// --- registration ---

func TestRegisterDependencies_RegistersBothHandlers(t *testing.T) {
	plugin, err := Factory("", nil, nil)
	if err != nil {
		t.Fatalf("Factory: %v", err)
	}
	var reg captureRegistrar
	if err := plugin.(*EngineCapacityExtractor).RegisterDependencies(&reg); err != nil {
		t.Fatalf("RegisterDependencies: %v", err)
	}
	if len(reg.regs) != 2 {
		t.Fatalf("expected 2 registrations, got %d", len(reg.regs))
	}
	if reg.epHandler() == nil {
		t.Error("no EndpointExtractor registered")
	}
	if reg.podHandler() == nil {
		t.Error("no NotificationExtractor registered")
	}
}

func TestPodHandler_GVK(t *testing.T) {
	_, _, podH := getHandlers(t)
	gvk := podH.GVK()
	if gvk.Group != "" || gvk.Version != "v1" || gvk.Kind != "Pod" {
		t.Errorf("unexpected GVK: %v", gvk)
	}
}

func TestTypedName_DefaultsToPluginType(t *testing.T) {
	plugin, err := Factory("", nil, nil)
	if err != nil {
		t.Fatalf("Factory: %v", err)
	}
	tn := plugin.TypedName()
	if tn.Type != attrenginecapacity.EngineCapacityExtractorType {
		t.Errorf("type = %q, want %q", tn.Type, attrenginecapacity.EngineCapacityExtractorType)
	}
	if tn.Name != attrenginecapacity.EngineCapacityExtractorType {
		t.Errorf("name = %q, want %q", tn.Name, attrenginecapacity.EngineCapacityExtractorType)
	}
}

func TestProduces_DeclaresEngineCapacity(t *testing.T) {
	plugin, err := Factory(testPluginName, nil, nil)
	if err != nil {
		t.Fatalf("Factory: %v", err)
	}
	produces := plugin.(fwkplugin.ProducerPlugin).Produces()
	dk := attrenginecapacity.EngineCapacityAttributeKey.WithNonEmptyProducerName(testPluginName)
	if _, ok := produces[dk]; !ok {
		t.Errorf("Produces() does not declare key %v", dk)
	}
}
