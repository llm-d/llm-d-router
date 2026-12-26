/*
Copyright 2025 The Kubernetes Authors.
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

package maxscore

import (
	"context"
	"fmt"
	"testing"

	"github.com/go-logr/logr"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestEqualScoreDistribution(t *testing.T) {
	// Verifies that concurrent requests with equal scores are distributed
	// across endpoints via round-robin, not concentrated on one winner.
	// This prevents routing imbalance when prefix cache affinity causes
	// all endpoints to receive identical scores.
	numPods := 8
	endpoints := make([]fwksched.Endpoint, numPods)
	for i := 0; i < numPods; i++ {
		endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: k8stypes.NamespacedName{Name: fmt.Sprintf("pod%d", i)},
		}, nil, nil)
	}

	picker := NewMaxScorePicker(1)
	picks := make(map[string]int)

	// Simulate 80 concurrent requests all seeing the same scores
	for i := 0; i < 80; i++ {
		scored := make([]*fwksched.ScoredEndpoint, numPods)
		for j := 0; j < numPods; j++ {
			scored[j] = &fwksched.ScoredEndpoint{Endpoint: endpoints[j], Score: 50} // all equal
		}
		result := picker.Pick(context.Background(), scored)
		winner := result.TargetEndpoints[0].String()
		picks[winner]++
	}

	// Each pod should get exactly 10 requests (80/8)
	for pod, count := range picks {
		if count != 10 {
			t.Errorf("Pod %s got %d requests, expected 10 (even distribution)", pod, count)
		}
	}

	// All 8 pods should have been picked
	if len(picks) != numPods {
		t.Errorf("Only %d of %d pods were picked — routing imbalance", len(picks), numPods)
	}
}

func TestEqualScoreDistribution_WithLowerScoredCandidates(t *testing.T) {
	numPods := 8
	endpoints := make([]fwksched.Endpoint, numPods)
	for i := 0; i < numPods; i++ {
		endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: k8stypes.NamespacedName{Name: fmt.Sprintf("pod%d", i)},
		}, nil, nil)
	}

	picker := NewMaxScorePicker(1)
	picks := make(map[string]int)

	// Simulate 80 requests: pod0 and pod1 both have top score 50 (e.g. prefix cache hit).
	// pod2 through pod7 have score 0 (cache miss).
	for i := 0; i < 80; i++ {
		scored := make([]*fwksched.ScoredEndpoint, numPods)
		scored[0] = &fwksched.ScoredEndpoint{Endpoint: endpoints[0], Score: 50}
		scored[1] = &fwksched.ScoredEndpoint{Endpoint: endpoints[1], Score: 50}
		for j := 2; j < numPods; j++ {
			scored[j] = &fwksched.ScoredEndpoint{Endpoint: endpoints[j], Score: 0}
		}
		result := picker.Pick(context.Background(), scored)
		winner := result.TargetEndpoints[0].GetMetadata().ID.Name
		picks[winner]++
	}

	// Both pod0 and pod1 have identical top scores; they must receive equal traffic (40 each).
	if picks["pod0"] != 40 || picks["pod1"] != 40 {
		t.Errorf("Routing imbalance between equal top-scoring endpoints: got pod0=%d, pod1=%d, want 40 each",
			picks["pod0"], picks["pod1"])
	}
}

func scoredPods(scores []float64) []*fwksched.ScoredEndpoint {
	scored := make([]*fwksched.ScoredEndpoint, len(scores))
	for i, score := range scores {
		ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: k8stypes.NamespacedName{Name: fmt.Sprintf("pod%d", i)},
		}, nil, nil)
		scored[i] = &fwksched.ScoredEndpoint{Endpoint: ep, Score: score}
	}
	return scored
}

func TestEqualScoreDistribution_AlternatingTiers(t *testing.T) {
	// Two prefixes hit disjoint pairs in the same pool. With three targets,
	// each pair also competes for the last slot on the other prefix's requests.
	a := []float64{1, 0, 0, 1}
	b := []float64{0, 1, 1, 0}
	requests := []struct {
		scores []float64
		want   []string
	}{
		{a, []string{"pod0", "pod3", "pod1"}},
		// Both new tiers start at the pool's second position.
		{b, []string{"pod2", "pod1", "pod3"}},
		// A different pool with the same tied pairs has its own rotation.
		{[]float64{1, 0.5, 0.5, 1, 0}, []string{"pod0", "pod3", "pod1"}},
		{a, []string{"pod3", "pod0", "pod2"}},
		{b, []string{"pod1", "pod2", "pod0"}},
	}

	for _, limit := range []int{1, 3} {
		picker := NewMaxScorePicker(limit)
		for i, req := range requests {
			scored := scoredPods(req.scores)
			got := make([]string, 0, limit)
			for _, ep := range picker.Pick(t.Context(), scored).TargetEndpoints {
				got = append(got, ep.GetMetadata().ID.Name)
			}
			if diff := cmp.Diff(req.want[:limit], got); diff != "" {
				t.Errorf("limit %d, request %d (-want +got):\n%s", limit, i, diff)
			}
		}
	}
}

func TestEqualScoreDistribution_OneOffTies(t *testing.T) {
	const numPods = 8
	picker := NewMaxScorePicker(1)
	picks := make(map[string]int)

	// Each pair ties for first place exactly once in the same pool.
	for i := range numPods {
		for j := i + 1; j < numPods; j++ {
			scores := make([]float64, numPods)
			scores[i], scores[j] = 1, 1
			winner := picker.Pick(t.Context(), scoredPods(scores)).TargetEndpoints[0]
			picks[winner.GetMetadata().ID.Name]++
		}
	}

	// The 28 first choices should split into three or four per pod.
	for i := range numPods {
		name := fmt.Sprintf("pod%d", i)
		if n := picks[name]; n < 3 || n > 4 {
			t.Fatalf("%s won %d times, want 3 or 4; picks=%v", name, n, picks)
		}
	}
}

func TestEqualScoreDistribution_ActiveTieAtCapacity(t *testing.T) {
	picker := NewMaxScorePicker(1)
	pick := func(pool string) string {
		scored := make([]*fwksched.ScoredEndpoint, 2)
		for i := range scored {
			ep := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				ID: k8stypes.NamespacedName{Namespace: pool, Name: fmt.Sprintf("pod%d", i)},
			}, nil, nil)
			scored[i] = &fwksched.ScoredEndpoint{Endpoint: ep}
		}
		return picker.Pick(t.Context(), scored).TargetEndpoints[0].GetMetadata().ID.Name
	}

	for i := range maxTieCounters - 1 {
		pick(fmt.Sprintf("pool%d", i))
	}
	first := pick("active")
	pick("new")
	if got := pick("active"); got == first {
		t.Errorf("active pool picked %s twice across eviction", got)
	}
}

func TestEqualScoreDistribution_PoolsSharingPicker(t *testing.T) {
	// Decode and prefill share one picker in P/D; each pool must still alternate.
	newPool := func(prefix string) []fwksched.Endpoint {
		return []fwksched.Endpoint{
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: prefix + "-0"}}, nil, nil),
			fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: prefix + "-1"}}, nil, nil),
		}
	}
	decode, prefill := newPool("decode"), newPool("prefill")
	picker := NewMaxScorePicker(1)
	picks := make(map[string]int)

	pick := func(pool []fwksched.Endpoint, reversed bool) {
		scored := []*fwksched.ScoredEndpoint{{Endpoint: pool[0], Score: 50}, {Endpoint: pool[1], Score: 50}}
		if reversed {
			scored[0], scored[1] = scored[1], scored[0]
		}
		picks[picker.Pick(context.Background(), scored).TargetEndpoints[0].GetMetadata().ID.Name]++
	}
	for i := range 100 {
		pick(decode, i%3 == 0)
		pick(prefill, i%5 == 0)
	}

	for _, name := range []string{"decode-0", "decode-1", "prefill-0", "prefill-1"} {
		if picks[name] != 50 {
			t.Errorf("%s got %d of 100 requests, want 50; picks=%v", name, picks[name], picks)
		}
	}
}

func TestEqualScoreDistribution_PickersSharingPool(t *testing.T) {
	// Two picker instances that see the same pods each keep their own rotation, so neither
	// moves the other's: a picker's tie-break state lives in the picker, not in the process.
	endpoints := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod0"}}, nil, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil),
	}
	pickers := []*MaxScorePicker{NewMaxScorePicker(1), NewMaxScorePicker(1)}
	picks := []map[string]int{{}, {}}

	for range 50 {
		for i, picker := range pickers {
			scored := []*fwksched.ScoredEndpoint{{Endpoint: endpoints[0], Score: 50}, {Endpoint: endpoints[1], Score: 50}}
			picks[i][picker.Pick(context.Background(), scored).TargetEndpoints[0].GetMetadata().ID.Name]++
		}
	}

	for i := range pickers {
		if picks[i]["pod0"] != 25 || picks[i]["pod1"] != 25 {
			t.Errorf("picker %d: got pod0=%d, pod1=%d, want 25 each", i, picks[i]["pod0"], picks[i]["pod1"])
		}
	}
}

func TestEqualScoreDistribution_MultiEndpointsTieStraddlingCutoff(t *testing.T) {
	// Verifies that when maxNumOfEndpoints > 1 and a tie group straddles the cutoff boundary,
	// the tied candidates are rotated evenly across requests to fill the remaining slots.
	numPods := 5
	endpoints := make([]fwksched.Endpoint, numPods)
	for i := range numPods {
		endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: k8stypes.NamespacedName{Name: fmt.Sprintf("pod%d", i)},
		}, nil, nil)
	}

	picker := NewMaxScorePicker(2)
	picks := make(map[string]int)

	// pod0 has top score 50 (always selected).
	// pod1, pod2, pod3 tie with score 30, straddling the cutoff boundary for maxNumOfEndpoints=2.
	// pod4 has score 10 (never selected).
	const numRequests = 90
	for range numRequests {
		scored := make([]*fwksched.ScoredEndpoint, numPods)
		scored[0] = &fwksched.ScoredEndpoint{Endpoint: endpoints[0], Score: 50}
		scored[1] = &fwksched.ScoredEndpoint{Endpoint: endpoints[1], Score: 30}
		scored[2] = &fwksched.ScoredEndpoint{Endpoint: endpoints[2], Score: 30}
		scored[3] = &fwksched.ScoredEndpoint{Endpoint: endpoints[3], Score: 30}
		scored[4] = &fwksched.ScoredEndpoint{Endpoint: endpoints[4], Score: 10}

		result := picker.Pick(context.Background(), scored)
		if len(result.TargetEndpoints) != 2 {
			t.Fatalf("Expected 2 endpoints, got %d", len(result.TargetEndpoints))
		}
		for _, ep := range result.TargetEndpoints {
			picks[ep.GetMetadata().ID.Name]++
		}
	}

	// pod0 must be chosen on every request
	if picks["pod0"] != numRequests {
		t.Errorf("pod0 got %d requests, expected %d", picks["pod0"], numRequests)
	}

	// pod1, pod2, pod3 straddle the cutoff and must evenly share the second slot (30 each)
	expectedTiedPicks := numRequests / 3
	for _, podName := range []string{"pod1", "pod2", "pod3"} {
		if picks[podName] != expectedTiedPicks {
			t.Errorf("%s got %d requests, expected %d", podName, picks[podName], expectedTiedPicks)
		}
	}

	// pod4 has lower score and must not be chosen
	if picks["pod4"] != 0 {
		t.Errorf("pod4 got %d requests, expected 0", picks["pod4"])
	}
}

func TestEqualScoreDistribution_MultipleTieTiers(t *testing.T) {
	// Verifies that when a single pick call contains multiple tie groups of size > 1,
	// each group rotates independently across requests.
	numPods := 5
	endpoints := make([]fwksched.Endpoint, numPods)
	for i := range numPods {
		endpoints[i] = fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: k8stypes.NamespacedName{Name: fmt.Sprintf("pod%d", i)},
		}, nil, nil)
	}

	picker := NewMaxScorePicker(3)
	picks := make(map[string]int)

	// pod0, pod1 tie with top score 50 (tier 1, size 2; fills 2 slots).
	// pod2, pod3, pod4 tie with score 30 (tier 2, size 3; straddles cutoff to fill remaining 1 slot).
	const numRequests = 60
	for range numRequests {
		scored := make([]*fwksched.ScoredEndpoint, numPods)
		scored[0] = &fwksched.ScoredEndpoint{Endpoint: endpoints[0], Score: 50}
		scored[1] = &fwksched.ScoredEndpoint{Endpoint: endpoints[1], Score: 50}
		scored[2] = &fwksched.ScoredEndpoint{Endpoint: endpoints[2], Score: 30}
		scored[3] = &fwksched.ScoredEndpoint{Endpoint: endpoints[3], Score: 30}
		scored[4] = &fwksched.ScoredEndpoint{Endpoint: endpoints[4], Score: 30}

		result := picker.Pick(context.Background(), scored)
		if len(result.TargetEndpoints) != 3 {
			t.Fatalf("Expected 3 endpoints, got %d", len(result.TargetEndpoints))
		}
		for _, ep := range result.TargetEndpoints {
			picks[ep.GetMetadata().ID.Name]++
		}
	}

	// pod0 and pod1 must be chosen on every request
	for _, podName := range []string{"pod0", "pod1"} {
		if picks[podName] != numRequests {
			t.Errorf("%s got %d requests, expected %d", podName, picks[podName], numRequests)
		}
	}

	// pod2, pod3, pod4 must evenly share the remaining third slot (20 each)
	expectedTier2Picks := numRequests / 3
	for _, podName := range []string{"pod2", "pod3", "pod4"} {
		if picks[podName] != expectedTier2Picks {
			t.Errorf("%s got %d requests, expected %d", podName, picks[podName], expectedTier2Picks)
		}
	}
}

func TestPickMaxScorePicker(t *testing.T) {
	endpoint1 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, nil, nil)
	endpoint2 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, nil, nil)
	endpoint3 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod3"}}, nil, nil)

	tests := []struct {
		name               string
		picker             fwksched.Picker
		input              []*fwksched.ScoredEndpoint
		output             []fwksched.Endpoint
		tieBreakCandidates int // tie break is random, specify how many candidate with max score
	}{
		{
			name:   "Single max score",
			picker: NewMaxScorePicker(1),
			input: []*fwksched.ScoredEndpoint{
				{Endpoint: endpoint1, Score: 10},
				{Endpoint: endpoint2, Score: 25},
				{Endpoint: endpoint3, Score: 15},
			},
			output: []fwksched.Endpoint{
				&fwksched.ScoredEndpoint{Endpoint: endpoint2, Score: 25},
			},
		},
		{
			name:   "Multiple max scores, all are equally scored",
			picker: NewMaxScorePicker(2),
			input: []*fwksched.ScoredEndpoint{
				{Endpoint: endpoint1, Score: 50},
				{Endpoint: endpoint2, Score: 50},
				{Endpoint: endpoint3, Score: 30},
			},
			output: []fwksched.Endpoint{
				&fwksched.ScoredEndpoint{Endpoint: endpoint1, Score: 50},
				&fwksched.ScoredEndpoint{Endpoint: endpoint2, Score: 50},
			},
			tieBreakCandidates: 2,
		},
		{
			name:   "Multiple results sorted by highest score, more pods than needed",
			picker: NewMaxScorePicker(2),
			input: []*fwksched.ScoredEndpoint{
				{Endpoint: endpoint1, Score: 20},
				{Endpoint: endpoint2, Score: 25},
				{Endpoint: endpoint3, Score: 30},
			},
			output: []fwksched.Endpoint{
				&fwksched.ScoredEndpoint{Endpoint: endpoint3, Score: 30},
				&fwksched.ScoredEndpoint{Endpoint: endpoint2, Score: 25},
			},
		},
		{
			name:   "Multiple results sorted by highest score, less pods than needed",
			picker: NewMaxScorePicker(4), // picker is required to return 4 pods at most, but we have only 3.
			input: []*fwksched.ScoredEndpoint{
				{Endpoint: endpoint1, Score: 20},
				{Endpoint: endpoint2, Score: 25},
				{Endpoint: endpoint3, Score: 30},
			},
			output: []fwksched.Endpoint{
				&fwksched.ScoredEndpoint{Endpoint: endpoint3, Score: 30},
				&fwksched.ScoredEndpoint{Endpoint: endpoint2, Score: 25},
				&fwksched.ScoredEndpoint{Endpoint: endpoint1, Score: 20},
			},
		},
		{
			name:   "Multiple results sorted by highest score, num of pods exactly needed",
			picker: NewMaxScorePicker(3), // picker is required to return 3 pods at most, we have only 3.
			input: []*fwksched.ScoredEndpoint{
				{Endpoint: endpoint1, Score: 30},
				{Endpoint: endpoint2, Score: 25},
				{Endpoint: endpoint3, Score: 30},
			},
			output: []fwksched.Endpoint{
				&fwksched.ScoredEndpoint{Endpoint: endpoint1, Score: 30},
				&fwksched.ScoredEndpoint{Endpoint: endpoint3, Score: 30},
				&fwksched.ScoredEndpoint{Endpoint: endpoint2, Score: 25},
			},
			tieBreakCandidates: 2,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			result := test.picker.Pick(context.Background(), test.input)
			got := result.TargetEndpoints

			if test.tieBreakCandidates > 0 {
				testMaxScoredEndpoints := test.output[:test.tieBreakCandidates]
				gotMaxScoredEndpoints := got[:test.tieBreakCandidates]
				diff := cmp.Diff(testMaxScoredEndpoints, gotMaxScoredEndpoints, cmpopts.SortSlices(func(a, b fwksched.Endpoint) bool {
					return a.String() < b.String() // predictable order within the endpoints with equal scores
				}), cmp.Comparer(fwksched.ScoredEndpointComparer))
				if diff != "" {
					t.Errorf("Unexpected output (-want +got): %v", diff)
				}
				test.output = test.output[test.tieBreakCandidates:]
				got = got[test.tieBreakCandidates:]
			}

			if diff := cmp.Diff(test.output, got, cmp.Comparer(fwksched.ScoredEndpointComparer)); diff != "" {
				t.Errorf("Unexpected output (-want +got): %v", diff)
			}
		})
	}
}

func BenchmarkMaxScorePicker_Pick(b *testing.B) {
	for _, tc := range []struct {
		name   string
		scores []float64
	}{
		{"distinct", []float64{0, 10, 20, 30, 40, 50, 60, 70}},
		{"top_tie", []float64{0, 10, 20, 30, 40, 50, 70, 70}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			picker := NewMaxScorePicker(1)
			input := scoredPods(tc.scores)
			ctx := logr.NewContext(b.Context(), logr.Discard())
			scored := make([]*fwksched.ScoredEndpoint, len(input))
			b.ReportAllocs()
			for b.Loop() {
				copy(scored, input)
				picker.Pick(ctx, scored)
			}
		})
	}
}
