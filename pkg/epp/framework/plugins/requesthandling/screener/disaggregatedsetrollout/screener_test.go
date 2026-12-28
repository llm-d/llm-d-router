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

package disaggregatedsetrollout

import (
	"slices"
	"testing"

	corev1 "k8s.io/api/core/v1"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// The old revision lost every decode Pod mid-rollout, so admission must not count its two idle prefill Pods.
func TestServedEndpointsLeavesOutUncoveredRevision(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{"old": {"prefill": 2}, "new": {"prefill": 1, "decode": 1}})
	ep := func(name, revision string) fwkdl.Endpoint {
		return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Name: name, Labels: revLabels(revision)}, nil)
	}
	endpoints := []fwkdl.Endpoint{ep("old-p0", "old"), ep("old-p1", "old"), ep("new-p0", "new"), ep("unlabeled", ""), nil}

	// ServedEndpoints compacts its argument in place, so each call gets a clone.
	buf := slices.Clone(endpoints)
	got := screener.ServedEndpoints(buf)
	if len(got) != 1 || got[0].GetMetadata().Name != "new-p0" {
		t.Fatalf("want only new-p0, got %v", got)
	}
	for i := len(got); i < len(buf); i++ {
		if buf[i] != nil {
			t.Fatalf("want the dropped entry at index %d cleared, got %v", i, buf[i])
		}
	}

	cfg := validConfig()
	cfg.RevisionGating = &RevisionGating{Mode: GatingModeDisabled}
	if got := newTestScreener(cfg).ServedEndpoints(slices.Clone(endpoints)); len(got) != len(endpoints) {
		t.Fatalf("without gating every endpoint is served, got %d of %d", len(got), len(endpoints))
	}

	// Outside a rollout every endpoint is served: the same backing array comes back with no allocation.
	served := []fwkdl.Endpoint{ep("new-p0", "new"), ep("new-d0", "new")}
	if got := screener.ServedEndpoints(served); len(got) != 2 || &got[0] != &served[0] {
		t.Fatalf("want both endpoints in the same slice, got %v", got)
	}
	if allocs := testing.AllocsPerRun(100, func() { screener.ServedEndpoints(served) }); allocs != 0 {
		t.Fatalf("want no allocation, got %v", allocs)
	}

	// No revision covers the required roles, so nothing is served.
	uncovered := newTestScreener(validConfig())
	seedCounts(t, uncovered, map[string]map[string]int{"old": {"prefill": 2}})
	if got := uncovered.ServedEndpoints(slices.Clone(endpoints)); len(got) != 0 {
		t.Fatalf("want no endpoints, got %v", got)
	}
}

// A route sends matching requests to its class whatever the unrouted share is,
// so admission must still count that class.
func TestServedEndpointsWithTrafficSplit(t *testing.T) {
	routeTo := func(class string) []TrafficRoute {
		return []TrafficRoute{{To: class, Values: []string{"team-a"}}}
	}
	stable := []*corev1.Pod{readyPod("s-p", "stable-rev", "prefill"), readyPod("s-d", "stable-rev", "decode")}
	canary := []*corev1.Pod{classPod("c-p", "canary-rev", "prefill", "canary"), classPod("c-d", "canary-rev", "decode", "canary")}
	tests := []struct {
		name    string
		percent map[string]float64
		routes  []TrafficRoute
		pods    []*corev1.Pod
		want    []string
	}{
		{"route_only_split", nil, routeTo("canary"), slices.Concat(stable, canary), []string{"stable-rev", "canary-rev"}},
		{"routed_canary_without_stable", nil, routeTo("canary"), canary, []string{"canary-rev"}},
		{"zero_percent_unrouted_class", map[string]float64{"canary": 0}, nil, slices.Concat(stable, canary), []string{"stable-rev"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := splitConfig(tt.percent)
			cfg.RevisionGating.TrafficSplit.Routes = tt.routes
			screener := newTestScreener(cfg)
			seedPods(t, screener, tt.pods...)
			endpoints := []fwkdl.Endpoint{
				fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Name: "stable-rev", Labels: revLabels("stable-rev")}, nil),
				fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Name: "canary-rev", Labels: revLabels("canary-rev")}, nil),
			}
			var got []string
			for _, endpoint := range screener.ServedEndpoints(endpoints) {
				got = append(got, endpoint.GetMetadata().Name)
			}
			if !slices.Equal(got, tt.want) {
				t.Fatalf("want %v served, got %v", tt.want, got)
			}
		})
	}
}
