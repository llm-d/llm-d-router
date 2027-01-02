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
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"testing"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkplugins "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins"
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

func TestParsePodEngineCapacity_ContainerOrder(t *testing.T) {
	// The data-parallel flags come from the container that sets --max-num-seqs.
	pod := makePod("worker-1", true,
		container([]string{"sidecar"}, []string{"--verbose", "--data-parallel-size", "8"}),
		container(nil, []string{"--max-num-seqs", "256"}),
	)
	got, ok := parsePodEngineCapacity(pod)
	if want := (podCapacity{hasSeqs: true, engine: 256, port: 256}); !ok || got != want {
		t.Errorf("capacity = %+v, %v, want %+v", got, ok, want)
	}
}

func TestParsePodEngineCapacity_CommandAndArgsCombined(t *testing.T) {
	pod := makePod("worker-2", true,
		container([]string{"vllm", "serve", "model", "-dp", "2"}, []string{"--max-num-seqs=64"}),
	)
	got, ok := parsePodEngineCapacity(pod)
	if want := (podCapacity{hasSeqs: true, engine: 64, port: 128}); !ok || got != want {
		t.Errorf("capacity = %+v, %v, want %+v", got, ok, want)
	}
}

func TestParsePodEngineCapacity_ScriptStringForm(t *testing.T) {
	// A shell wrapper carries the whole engine command line as one argument.
	pod := makePod("worker-2b", true,
		container([]string{"bash", "-c"}, []string{"vllm serve model --data-parallel-size 4 --max-num-seqs 256"}),
	)
	got, ok := parsePodEngineCapacity(pod)
	if want := (podCapacity{hasSeqs: true, engine: 256, port: 1024}); !ok || got != want {
		t.Errorf("capacity = %+v, %v, want %+v", got, ok, want)
	}
}

func TestParsePodEngineCapacity_NoFlags_NotFound(t *testing.T) {
	pod := makePod("worker-3", true, container(nil, []string{"--model", "qwen", "-dp", "2"}))
	if got, ok := parsePodEngineCapacity(pod); ok {
		t.Errorf("expected no capacity, got %+v", got)
	}
}

func TestParsePodEngineCapacity_NoContainers_NotFound(t *testing.T) {
	pod := makePod("worker-4", true)
	if got, ok := parsePodEngineCapacity(pod); ok {
		t.Errorf("expected no capacity, got %+v", got)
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

func TestEngineTypeDispatch(t *testing.T) {
	tests := []struct {
		name          string
		engineType    string
		args          []string
		wantPodSeq    *int64
		wantRankSeq   *int64
		wantPodQueue  *int64
		wantRankQueue *int64
		wantAttr      bool
	}{
		{
			name:          "vllm_reads_max_num_seqs",
			engineType:    "vllm",
			args:          []string{"--max-num-seqs", "64", "--max-num-queued-reqs", "80"},
			wantPodSeq:    ptr.To[int64](64),
			wantRankSeq:   ptr.To[int64](64),
			wantPodQueue:  ptr.To[int64](16),
			wantRankQueue: ptr.To[int64](16),
			wantAttr:      true,
		},
		{
			name:          "vllm_labeled_simulator_reads_waiting_queue_length",
			engineType:    "vllm",
			args:          []string{"--max-num-seqs", "64", "--max-waiting-queue-length", "10"},
			wantPodSeq:    ptr.To[int64](64),
			wantRankSeq:   ptr.To[int64](64),
			wantPodQueue:  ptr.To[int64](10),
			wantRankQueue: ptr.To[int64](10),
			wantAttr:      true,
		},
		{
			name:        "vllm_omni_reads_max_num_seqs",
			engineType:  "vllm-omni",
			args:        []string{"--max-num-seqs", "32"},
			wantPodSeq:  ptr.To[int64](32),
			wantRankSeq: ptr.To[int64](32),
			wantAttr:    true,
		},
		{
			name:        "atom_reads_max_num_seqs",
			engineType:  "atom",
			args:        []string{"--max-num-seqs", "256"},
			wantPodSeq:  ptr.To[int64](256),
			wantRankSeq: ptr.To[int64](256),
			wantAttr:    true,
		},
		{
			name:        "tokenspeed_splits_by_dp_size",
			engineType:  "tokenspeed",
			args:        []string{"--max-num-seqs", "128", "--data-parallel-size", "4"},
			wantPodSeq:  ptr.To[int64](128),
			wantRankSeq: ptr.To[int64](32),
			wantAttr:    true,
		},
		{
			name:        "tokenspeed_clamps_rank_to_one",
			engineType:  "tokenspeed",
			args:        []string{"--max-num-seqs", "2", "--data-parallel-size", "8"},
			wantPodSeq:  ptr.To[int64](2),
			wantRankSeq: ptr.To[int64](1),
			wantAttr:    true,
		},
		{
			name:          "sglang_single_rank",
			engineType:    "sglang",
			args:          []string{"--max-running-requests", "128", "--max-queued-requests", "32"},
			wantPodSeq:    ptr.To[int64](128),
			wantRankSeq:   ptr.To[int64](128),
			wantPodQueue:  ptr.To[int64](32),
			wantRankQueue: ptr.To[int64](32),
			wantAttr:      true,
		},
		{
			name:        "sglang_dp_without_attention_dp",
			engineType:  "sglang",
			args:        []string{"--dp-size", "4", "--max-running-requests", "64"},
			wantPodSeq:  ptr.To[int64](256),
			wantRankSeq: ptr.To[int64](64),
			wantAttr:    true,
		},
		{
			name:        "sglang_enable_dp_attention_splits_max_running",
			engineType:  "sglang",
			args:        []string{"--dp-size", "4", "--enable-dp-attention", "--max-running-requests", "128"},
			wantPodSeq:  ptr.To[int64](128),
			wantRankSeq: ptr.To[int64](32),
			wantAttr:    true,
		},
		{
			name:        "sglang_attention_dp_clamps_per_rank_to_one",
			engineType:  "sglang",
			args:        []string{"--dp-size", "4", "--enable-dp-attention", "--max-running-requests", "2"},
			wantPodSeq:  ptr.To[int64](4),
			wantRankSeq: ptr.To[int64](1),
			wantAttr:    true,
		},
		{
			name:          "sglang_attn_dp_size_splits_max_running",
			engineType:    "sglang",
			args:          []string{"--attn-dp-size=8", "--max_running_requests=256", "--max-queued-requests", "10"},
			wantPodSeq:    ptr.To[int64](256),
			wantRankSeq:   ptr.To[int64](32),
			wantPodQueue:  ptr.To[int64](80),
			wantRankQueue: ptr.To[int64](10),
			wantAttr:      true,
		},
		{
			name:       "sglang_ignores_vllm_flags",
			engineType: "sglang",
			args:       []string{"--max-num-seqs", "64"},
			wantAttr:   false,
		},
		{
			name:        "trtllm_serve_max_batch_size",
			engineType:  "trtllm-serve",
			args:        []string{"--max-batch-size", "64"},
			wantPodSeq:  ptr.To[int64](64),
			wantRankSeq: ptr.To[int64](64),
			wantAttr:    true,
		},
		{
			name:        "trtllm_serve_underscore_flag",
			engineType:  "trtllm-serve",
			args:        []string{"--max_batch_size=96"},
			wantPodSeq:  ptr.To[int64](96),
			wantRankSeq: ptr.To[int64](96),
			wantAttr:    true,
		},
		{
			name:       "triton_tensorrt_llm_no_cli_flags",
			engineType: "triton-tensorrt-llm",
			args:       []string{"--max-num-seqs", "64"},
			wantAttr:   false,
		},
		{
			name:       "triton_no_cli_flags",
			engineType: "triton",
			args:       []string{"--max-batch-size", "64"},
			wantAttr:   false,
		},
		{
			name:       "unknown_non_empty_engine_no_cli_flags",
			engineType: "custom-engine",
			args:       []string{"--max-num-seqs", "64"},
			wantAttr:   false,
		},
		{
			name:        "unlabeled_fallback_trtllm",
			engineType:  "",
			args:        []string{"--max-batch-size", "48"},
			wantPodSeq:  ptr.To[int64](48),
			wantRankSeq: ptr.To[int64](48),
			wantAttr:    true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			_, epH, podH := getHandlers(t)
			pod := makePod("worker-dispatch", true, container(nil, tt.args))
			if tt.engineType != "" {
				pod.SetLabels(map[string]string{fwkplugins.EngineTypeLabelKey: tt.engineType})
			}
			if err := podH.Extract(ctx, podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
				t.Fatalf("podH.Extract: %v", err)
			}

			podEP := newRankEndpoint("worker-dispatch", 0)
			if err := epH.Extract(ctx, epEvent(fwkdl.EventAddOrUpdate, podEP)); err != nil {
				t.Fatalf("epH.Extract: %v", err)
			}
			got, ok := readCapacity(podEP)
			if !tt.wantAttr {
				if ok {
					t.Fatalf("expected no attribute, got %+v", got)
				}
				return
			}
			if !ok {
				t.Fatal("expected EngineCapacity attribute, got none")
			}
			if !equalPtr(got.MaxNumSeqs, tt.wantPodSeq) {
				t.Errorf("pod MaxNumSeqs = %v, want %v", ptrStr(got.MaxNumSeqs), ptrStr(tt.wantPodSeq))
			}
			if !equalPtr(got.MaxQueuedRequests, tt.wantPodQueue) {
				t.Errorf("pod MaxQueuedRequests = %v, want %v", ptrStr(got.MaxQueuedRequests), ptrStr(tt.wantPodQueue))
			}

			rankEP := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
				ID:           types.NamespacedName{Name: "worker-dispatch-hdr-0", Namespace: testNamespace},
				Name:         "worker-dispatch",
				RankByHeader: true,
			}, nil)
			if err := epH.Extract(ctx, epEvent(fwkdl.EventAddOrUpdate, rankEP)); err != nil {
				t.Fatalf("epH.Extract rank: %v", err)
			}
			gotRank, ok := readCapacity(rankEP)
			if !ok {
				t.Fatal("expected EngineCapacity attribute on rank endpoint")
			}
			if !equalPtr(gotRank.MaxNumSeqs, tt.wantRankSeq) {
				t.Errorf("rank MaxNumSeqs = %v, want %v", ptrStr(gotRank.MaxNumSeqs), ptrStr(tt.wantRankSeq))
			}
			if !equalPtr(gotRank.MaxQueuedRequests, tt.wantRankQueue) {
				t.Errorf("rank MaxQueuedRequests = %v, want %v", ptrStr(gotRank.MaxQueuedRequests), ptrStr(tt.wantRankQueue))
			}
		})
	}
}

func TestSGLangTwoPortPod_RankPerPort(t *testing.T) {
	ctx := t.Context()
	_, epH, podH := getHandlers(t)

	pod := makePod("sglang-two-port", true, container(nil, []string{
		"--dp-size", "2", "--max-running-requests", "4", "--max-queued-requests", "6",
	}))
	pod.SetLabels(map[string]string{fwkplugins.EngineTypeLabelKey: "sglang"})
	if err := podH.Extract(ctx, podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}

	ep0 := newRankEndpoint("sglang-two-port", 0)
	ep1 := newRankEndpoint("sglang-two-port", 1)
	if err := epH.Extract(ctx, epEvent(fwkdl.EventAddOrUpdate, ep0)); err != nil {
		t.Fatalf("epH.Extract ep0: %v", err)
	}
	if err := epH.Extract(ctx, epEvent(fwkdl.EventAddOrUpdate, ep1)); err != nil {
		t.Fatalf("epH.Extract ep1: %v", err)
	}

	for i, ep := range []fwkdl.Endpoint{ep0, ep1} {
		got, ok := readCapacity(ep)
		if !ok {
			t.Fatalf("ep%d: expected EngineCapacity attribute", i)
		}
		if !equalPtr(got.MaxNumSeqs, ptr.To[int64](4)) {
			t.Errorf("ep%d MaxNumSeqs = %v, want 4", i, ptrStr(got.MaxNumSeqs))
		}
		if !equalPtr(got.MaxQueuedRequests, ptr.To[int64](6)) {
			t.Errorf("ep%d MaxQueuedRequests = %v, want 6", i, ptrStr(got.MaxQueuedRequests))
		}
	}
}

func TestPodAnnotations_Override(t *testing.T) {
	tests := []struct {
		name        string
		engineType  string
		args        []string
		annotations map[string]string
		wantSeqs    *int64
		wantQueue   *int64
		wantAttr    bool
	}{
		{
			name:       "annotations_only_for_config_file_pod",
			engineType: "vllm",
			args:       []string{"--config", "/etc/vllm/serve.yaml"},
			annotations: map[string]string{
				attrenginecapacity.MaxNumSeqsAnnotation:        "128",
				attrenginecapacity.MaxQueuedRequestsAnnotation: "32",
			},
			wantSeqs:  ptr.To[int64](128),
			wantQueue: ptr.To[int64](32),
			wantAttr:  true,
		},
		{
			name:       "annotations_for_non_cli_engine",
			engineType: "triton",
			annotations: map[string]string{
				attrenginecapacity.MaxNumSeqsAnnotation:        "64",
				attrenginecapacity.MaxQueuedRequestsAnnotation: "16",
			},
			wantSeqs:  ptr.To[int64](64),
			wantQueue: ptr.To[int64](16),
			wantAttr:  true,
		},
		{
			name:       "annotation_merges_per_field_with_cli",
			engineType: "trtllm-serve",
			args:       []string{"--max-batch-size", "64"},
			annotations: map[string]string{
				attrenginecapacity.MaxQueuedRequestsAnnotation: "24",
			},
			wantSeqs:  ptr.To[int64](64),
			wantQueue: ptr.To[int64](24),
			wantAttr:  true,
		},
		{
			name:       "annotation_overrides_cli_seqs",
			engineType: "vllm",
			args:       []string{"--max-num-seqs", "32", "--max-num-queued-reqs", "80"},
			annotations: map[string]string{
				attrenginecapacity.MaxNumSeqsAnnotation: "128",
			},
			wantSeqs:  ptr.To[int64](128),
			wantQueue: ptr.To[int64](48),
			wantAttr:  true,
		},
		{
			name: "zero_annotations_accepted",
			annotations: map[string]string{
				attrenginecapacity.MaxNumSeqsAnnotation:        "0",
				attrenginecapacity.MaxQueuedRequestsAnnotation: "0",
			},
			wantSeqs:  ptr.To[int64](0),
			wantQueue: ptr.To[int64](0),
			wantAttr:  true,
		},
		{
			name: "invalid_annotations_ignored",
			annotations: map[string]string{
				attrenginecapacity.MaxNumSeqsAnnotation:        "-5",
				attrenginecapacity.MaxQueuedRequestsAnnotation: "not-a-number",
			},
			wantAttr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			_, epH, podH := getHandlers(t)
			pod := makePod("worker-ann", true, container(nil, tt.args))
			if tt.engineType != "" {
				pod.SetLabels(map[string]string{fwkplugins.EngineTypeLabelKey: tt.engineType})
			}
			pod.SetAnnotations(tt.annotations)
			if err := podH.Extract(ctx, podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
				t.Fatalf("podH.Extract: %v", err)
			}
			ep := newRankEndpoint("worker-ann", 0)
			if err := epH.Extract(ctx, epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
				t.Fatalf("epH.Extract: %v", err)
			}
			got, ok := readCapacity(ep)
			if !tt.wantAttr {
				if ok {
					t.Fatalf("expected no attribute, got %+v", got)
				}
				return
			}
			if !ok {
				t.Fatal("expected EngineCapacity attribute, got none")
			}
			if !equalPtr(got.MaxNumSeqs, tt.wantSeqs) {
				t.Errorf("MaxNumSeqs = %v, want %v", ptrStr(got.MaxNumSeqs), ptrStr(tt.wantSeqs))
			}
			if !equalPtr(got.MaxQueuedRequests, tt.wantQueue) {
				t.Errorf("MaxQueuedRequests = %v, want %v", ptrStr(got.MaxQueuedRequests), ptrStr(tt.wantQueue))
			}
		})
	}
}

func TestPodUpdate_ClearsStaleCapacity(t *testing.T) {
	tests := []struct {
		name    string
		initial func() *unstructured.Unstructured
		updated func() *unstructured.Unstructured
	}{
		{
			name: "removing_annotation",
			initial: func() *unstructured.Unstructured {
				pod := makePod("worker-clear", true, container(nil, nil))
				pod.SetAnnotations(map[string]string{attrenginecapacity.MaxNumSeqsAnnotation: "64"})
				return pod
			},
			updated: func() *unstructured.Unstructured {
				return makePod("worker-clear", true, container(nil, nil))
			},
		},
		{
			name: "setting_invalid_annotation",
			initial: func() *unstructured.Unstructured {
				pod := makePod("worker-clear", true, container(nil, nil))
				pod.SetAnnotations(map[string]string{attrenginecapacity.MaxNumSeqsAnnotation: "64"})
				return pod
			},
			updated: func() *unstructured.Unstructured {
				pod := makePod("worker-clear", true, container(nil, nil))
				pod.SetAnnotations(map[string]string{attrenginecapacity.MaxNumSeqsAnnotation: "bad"})
				return pod
			},
		},
		{
			name: "relabeling_to_triton",
			initial: func() *unstructured.Unstructured {
				pod := makePod("worker-clear", true, container(nil, []string{"--max-num-seqs", "64"}))
				pod.SetLabels(map[string]string{fwkplugins.EngineTypeLabelKey: "vllm"})
				return pod
			},
			updated: func() *unstructured.Unstructured {
				pod := makePod("worker-clear", true, container(nil, []string{"--max-num-seqs", "64"}))
				pod.SetLabels(map[string]string{fwkplugins.EngineTypeLabelKey: "triton"})
				return pod
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			ext, epH, podH := getHandlers(t)

			ep := newRankEndpoint("worker-clear", 0)
			if err := epH.Extract(ctx, epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
				t.Fatalf("epH.Extract: %v", err)
			}
			if err := podH.Extract(ctx, podEvent(fwkdl.EventAddOrUpdate, tt.initial())); err != nil {
				t.Fatalf("podH.Extract initial: %v", err)
			}
			got, ok := readCapacity(ep)
			if !ok || !equalPtr(got.MaxNumSeqs, ptr.To[int64](64)) {
				t.Fatalf("initial MaxNumSeqs = %v, want 64", ptrStr(got.MaxNumSeqs))
			}

			if err := podH.Extract(ctx, podEvent(fwkdl.EventAddOrUpdate, tt.updated())); err != nil {
				t.Fatalf("podH.Extract updated: %v", err)
			}
			got, ok = readCapacity(ep)
			if !ok || got == nil {
				t.Fatal("expected non-nil empty EngineCapacity stamped on live endpoint")
			}
			if got.MaxNumSeqs != nil || got.MaxQueuedRequests != nil {
				t.Errorf("expected nil fields after clearing, got %+v", got)
			}

			key := types.NamespacedName{Name: "worker-clear", Namespace: testNamespace}
			ext.mu.Lock()
			_, cached := ext.capacities[key]
			ext.mu.Unlock()
			if cached {
				t.Error("expected cached capacity deleted when pod no longer yields limits")
			}
		})
	}
}

func TestCustomEngineLabelKey(t *testing.T) {
	ctx := t.Context()
	dec := fwkplugin.StrictDecoder(json.RawMessage(`{"engineLabelKey":"custom.example.com/engine"}`))
	plugin, err := Factory(testPluginName, dec, nil)
	if err != nil {
		t.Fatalf("Factory: %v", err)
	}
	var reg captureRegistrar
	if err := plugin.(*EngineCapacityExtractor).RegisterDependencies(&reg); err != nil {
		t.Fatalf("RegisterDependencies: %v", err)
	}
	epH := reg.epHandler()
	podH := reg.podHandler()

	// Default label is ignored when custom engineLabelKey is configured;
	// custom label selects trtllm-serve instead of triton.
	pod := makePod("worker-custom-label", true, container(nil, []string{"--max-batch-size", "64"}))
	pod.SetLabels(map[string]string{
		fwkplugins.EngineTypeLabelKey: "triton",
		"custom.example.com/engine":   "trtllm-serve",
	})
	if err := podH.Extract(ctx, podEvent(fwkdl.EventAddOrUpdate, pod)); err != nil {
		t.Fatalf("podH.Extract: %v", err)
	}
	ep := newRankEndpoint("worker-custom-label", 0)
	if err := epH.Extract(ctx, epEvent(fwkdl.EventAddOrUpdate, ep)); err != nil {
		t.Fatalf("epH.Extract: %v", err)
	}
	got, ok := readCapacity(ep)
	if !ok || !equalPtr(got.MaxNumSeqs, ptr.To[int64](64)) {
		t.Fatalf("MaxNumSeqs = %v, want 64", ptrStr(got.MaxNumSeqs))
	}

	// Pod with only the default label set (to triton) falls back as unlabeled
	// because the custom label is absent.
	defaultOnlyPod := makePod("worker-default-only", true, container(nil, []string{"--max-batch-size", "32"}))
	defaultOnlyPod.SetLabels(map[string]string{fwkplugins.EngineTypeLabelKey: "triton"})
	if err := podH.Extract(ctx, podEvent(fwkdl.EventAddOrUpdate, defaultOnlyPod)); err != nil {
		t.Fatalf("podH.Extract defaultOnly: %v", err)
	}
	ep2 := newRankEndpoint("worker-default-only", 0)
	if err := epH.Extract(ctx, epEvent(fwkdl.EventAddOrUpdate, ep2)); err != nil {
		t.Fatalf("epH.Extract ep2: %v", err)
	}
	got2, ok := readCapacity(ep2)
	if !ok || !equalPtr(got2.MaxNumSeqs, ptr.To[int64](32)) {
		t.Fatalf("default-only pod MaxNumSeqs = %v, want 32 (default label ignored)", ptrStr(got2.MaxNumSeqs))
	}
}

func TestFactory_InvalidConfig(t *testing.T) {
	tests := []struct {
		name string
		raw  json.RawMessage
	}{
		{name: "malformed_json", raw: json.RawMessage(`{"engineLabelKey":`)},
		{name: "unknown_field", raw: json.RawMessage(`{"unknownField":"value"}`)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Factory(testPluginName, fwkplugin.StrictDecoder(tt.raw), nil)
			if err == nil {
				t.Fatalf("expected error for %s, got nil", tt.name)
			}
		})
	}
}
