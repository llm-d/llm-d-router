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
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"testing"

	corev1 "k8s.io/api/core/v1"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/sessionaffinity"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

const testClassLabel = "rollout.poc/version"

func splitConfig(percent map[string]float64) Config {
	config := validConfig()
	config.RevisionGating.Mode = GatingModeMaxRole
	config.RevisionGating.TrafficSplit = &TrafficSplit{LabelKey: testClassLabel, Percent: percent}
	return config
}

func classPod(name, revision, role, class string) *corev1.Pod {
	pod := readyPod(name, revision, role)
	pod.Labels[testClassLabel] = class
	return pod
}

func approx(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

func TestApplyTrafficSplit(t *testing.T) {
	split := func(p map[string]float64) *TrafficSplit { return &TrafficSplit{LabelKey: testClassLabel, Percent: p} }
	takeOver := func(p map[string]float64) *TrafficSplit {
		return &TrafficSplit{LabelKey: testClassLabel, Percent: p, TakeOver: true}
	}
	podShares := map[string]float64{"a": 0.8, "b": 0.2}
	tests := []struct {
		name    string
		shares  map[string]float64
		classes map[string]string
		split   *TrafficSplit
		want    map[string]float64
	}{
		{"no_split_keeps_pod_shares", podShares, map[string]string{"b": "canary"}, nil, podShares},
		{"canary_5_percent", podShares, map[string]string{"a": "stable", "b": "canary"}, split(map[string]float64{"canary": 5}), map[string]float64{"a": 0.95, "b": 0.05}},
		{"canary_0_stays_covered", podShares, map[string]string{"b": "canary"}, split(map[string]float64{"canary": 0}), map[string]float64{"a": 1, "b": 0}},
		{"canary_100_leaves_unlisted_at_0", podShares, map[string]string{"b": "canary"}, split(map[string]float64{"canary": 100}), map[string]float64{"a": 0, "b": 1}},
		{"only_listed_class_at_0_with_takeover_falls_back_to_pod_shares", map[string]float64{"b": 1}, map[string]string{"b": "canary"}, takeOver(map[string]float64{"canary": 0}), map[string]float64{"b": 1}},
		{"listed_classes_summing_to_100_cover_all_traffic", map[string]float64{"a": 0.5, "b": 0.5}, map[string]string{"a": "stable", "b": "canary"},
			split(map[string]float64{"stable": 90, "canary": 10}), map[string]float64{"a": 0.9, "b": 0.1}},
		{"canary_100_serves_all_once_stable_is_gone", map[string]float64{"b": 1}, map[string]string{"b": "canary"}, split(map[string]float64{"canary": 100}), map[string]float64{"b": 1}},
		{"route_target_without_percent_stays_at_0", map[string]float64{"a": 0.6, "b": 0.2, "c": 0.2}, map[string]string{"b": "canary-a", "c": "canary-b"},
			&TrafficSplit{LabelKey: testClassLabel, Percent: map[string]float64{"canary-a": 5}, Routes: []TrafficRoute{{To: "canary-b", Values: []string{"team-a"}}}},
			map[string]float64{"a": 0.95, "b": 0.05, "c": 0}},
		{"two_revisions_of_one_class_split_by_pod_share", map[string]float64{"a": 0.5, "b": 0.3, "c": 0.2}, map[string]string{"b": "canary", "c": "canary"}, split(map[string]float64{"canary": 10}),
			map[string]float64{"a": 0.9, "b": 0.06, "c": 0.04}},
		// Every addition order of 0.1 and three 33.3 sums to 99.99999999999999.
		{"fractional_percents_summing_to_100_cover_all_traffic", map[string]float64{"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25},
			map[string]string{"a": "canary", "b": "x", "c": "y", "d": "z"}, split(map[string]float64{"canary": 0.1, "x": 33.3, "y": 33.3, "z": 33.3}),
			map[string]float64{"a": 0.001, "b": 0.333, "c": 0.333, "d": 0.333}},
		{"fractional_percents_summing_to_100_leave_unlisted_at_0", map[string]float64{"u": 0.2, "a": 0.2, "b": 0.2, "c": 0.2, "d": 0.2},
			map[string]string{"a": "canary", "b": "x", "c": "y", "d": "z"}, split(map[string]float64{"canary": 0.1, "x": 33.3, "y": 33.3, "z": 33.3}),
			map[string]float64{"u": 0, "a": 0.001, "b": 0.333, "c": 0.333, "d": 0.333}},
		{"fractional_percents_short_of_100_keep_the_gap", map[string]float64{"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25},
			map[string]string{"a": "canary", "b": "x", "c": "y", "d": "z"}, split(map[string]float64{"canary": 0.1, "x": 33.3, "y": 33.3, "z": 33.2}),
			map[string]float64{"a": 0, "b": 0, "c": 0, "d": 0}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got := applyTrafficSplit(test.shares, test.classes, test.split)
			if len(got) != len(test.want) {
				t.Fatalf("got %v, want %v", got, test.want)
			}
			for revision, want := range test.want {
				if got[revision] < 0 || (want == 0 && got[revision] != 0) {
					t.Fatalf("share of %s: got %v, want exactly %v", revision, got[revision], want)
				}
				if !approx(got[revision], want) {
					t.Fatalf("share of %s: got %v, want %v (all: %v)", revision, got[revision], want, got)
				}
			}
		})
	}
}

func TestValidate_TrafficSplit(t *testing.T) {
	bad := map[string]*TrafficSplit{
		"empty class":     {LabelKey: testClassLabel, Percent: map[string]float64{"": 5}},
		"within [0, 100]": {LabelKey: testClassLabel, Percent: map[string]float64{"canary": 101}},
		"more than 100":   {LabelKey: testClassLabel, Percent: map[string]float64{"a": 60, "b": 50}},
		"must be within":  {LabelKey: testClassLabel, Percent: map[string]float64{"canary": -1}},
		"to 100.000001":   {LabelKey: testClassLabel, Percent: map[string]float64{"a": 50, "b": 50.000001}},
	}
	for want, split := range bad {
		cfg := validConfig()
		cfg.RevisionGating.TrafficSplit = split
		assertValidateError(t, cfg, want)
	}
	cfg := validConfig()
	cfg.RevisionGating.Mode = GatingModeDisabled
	cfg.RevisionGating.TrafficSplit = &TrafficSplit{LabelKey: testClassLabel, Percent: map[string]float64{"canary": 5}}
	assertValidateError(t, cfg, "trafficSplit requires")

	ok := splitConfig(map[string]float64{"canary": 5})
	if err := ok.Validate(); err != nil {
		t.Fatalf("valid split rejected: %v", err)
	}
	// Every addition order of 0.4 and three 33.2 sums to 100.00000000000001.
	ok = splitConfig(map[string]float64{"canary": 0.4, "a": 33.2, "b": 33.2, "c": 33.2})
	if err := ok.Validate(); err != nil {
		t.Fatalf("split summing to 100 rejected: %v", err)
	}
}

func splitCandidates(stable, canary int) []fwksched.Endpoint {
	out := make([]fwksched.Endpoint, 0, stable+canary)
	for i := range stable {
		out = append(out, endpoint(fmt.Sprintf("stable-%d", i), revLabels("stable-rev")))
	}
	for i := range canary {
		out = append(out, endpoint(fmt.Sprintf("canary-%d", i), revLabels("canary-rev")))
	}
	return out
}

func seedSplitPods(t testing.TB, screener *Screener, stable, canary int) {
	t.Helper()
	for i := range stable {
		for _, role := range []string{"prefill", "decode"} {
			seedPods(t, screener, classPod(fmt.Sprintf("s-%s-%d", role, i), "stable-rev", role, "stable"))
		}
	}
	for i := range canary {
		for _, role := range []string{"prefill", "decode"} {
			seedPods(t, screener, classPod(fmt.Sprintf("c-%s-%d", role, i), "canary-rev", role, "canary"))
		}
	}
}

func canaryShare(t *testing.T, screener *Screener, candidates []fwksched.Endpoint, headers map[string]string) float64 {
	t.Helper()
	const iterations = 20000
	canary := 0
	for range iterations {
		request := &fwksched.InferenceRequest{Headers: map[string]string{}}
		for k, v := range headers {
			request.Headers[k] = v
		}
		got := screenCandidates(t, screener, request, candidates)
		if len(got) == 0 {
			t.Fatal("empty survivor set")
		}
		if got[0].GetMetadata().Labels[testRevLabel] == "canary-rev" {
			canary++
		}
	}
	return float64(canary) / iterations
}

func TestScreenerTrafficSplitFixedShareIndependentOfPodCounts(t *testing.T) {
	// 4 stable pods per role against 2 canary pods per role would give the
	// canary 33% by counts; the split pins it to 5%.
	screener := newTestScreener(splitConfig(map[string]float64{"canary": 5}))
	seedSplitPods(t, screener, 4, 2)
	got := canaryShare(t, screener, splitCandidates(4, 2), nil)
	if math.Abs(got-0.05) > 0.01 {
		t.Fatalf("canary share: want 0.05 +/- 0.01, got %.3f", got)
	}
}

func TestScreenerTrafficSplitZeroPercentOnlyByHeader(t *testing.T) {
	screener := newTestScreener(splitConfig(map[string]float64{"canary": 0}))
	seedSplitPods(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	if got := canaryShare(t, screener, candidates, nil); got != 0 {
		t.Fatalf("0%% canary received %.3f of unheaded traffic", got)
	}
	if got := canaryShare(t, screener, candidates, map[string]string{DefaultRevisionHeader: "canary-rev"}); got != 1 {
		t.Fatalf("revision header must reach the 0%% canary, got share %.3f", got)
	}
}

func TestScreenerTrafficSplitUncoveredCanaryGivesShareBack(t *testing.T) {
	screener := newTestScreener(splitConfig(map[string]float64{"canary": 30}))
	seedSplitPods(t, screener, 4, 0)
	// A canary revision with only a prefill pod is not covered.
	seedPods(t, screener, classPod("c-prefill-0", "canary-rev", "prefill", "canary"))
	got := canaryShare(t, screener, splitCandidates(4, 1), nil)
	if got != 0 {
		t.Fatalf("uncovered canary must receive nothing, got %.3f", got)
	}
}

func TestScreenerTrafficSplitKeepsAffinityStable(t *testing.T) {
	config := splitConfig(map[string]float64{"canary": 20})
	config.RevisionGating.Affinity = &RevisionAffinity{Mode: AffinityModePrefix, Sources: []sessionaffinity.SessionIDSource{{Header: "x-session"}}}
	screener := newTestScreener(config)
	seedSplitPods(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	canary := 0
	const sessions = 4000
	for i := range sessions {
		headers := map[string]string{"x-session": fmt.Sprintf("session-%d", i)}
		first := ""
		for range 5 {
			got := screenCandidates(t, screener, &fwksched.InferenceRequest{Headers: headers}, candidates)
			revision := got[0].GetMetadata().Labels[testRevLabel]
			if first == "" {
				first = revision
			} else if revision != first {
				t.Fatalf("session %d moved from %s to %s", i, first, revision)
			}
		}
		if first == "canary-rev" {
			canary++
		}
	}
	if share := float64(canary) / sessions; math.Abs(share-0.2) > 0.03 {
		t.Fatalf("canary session share: want 0.2 +/- 0.03, got %.3f", share)
	}
}

func TestScreenerTrafficSplitStableDownServesNothingByDefault(t *testing.T) {
	screener := newTestScreener(splitConfig(map[string]float64{"canary": 5}))
	seedSplitPods(t, screener, 0, 2)
	candidates := splitCandidates(0, 2)
	got := screenCandidates(t, screener, &fwksched.InferenceRequest{Headers: map[string]string{}}, candidates)
	if len(got) != 0 {
		t.Fatalf("stable down without takeOver: want no endpoint, got %d", len(got))
	}
	if share := canaryShare(t, screener, candidates, map[string]string{DefaultRevisionHeader: "canary-rev"}); share != 1 {
		t.Fatalf("revision header must still reach the canary, got share %.3f", share)
	}
}

func TestScreenerTrafficSplitStableDownTakeOver(t *testing.T) {
	config := splitConfig(map[string]float64{"canary": 0})
	config.RevisionGating.TrafficSplit.TakeOver = true
	screener := newTestScreener(config)
	seedSplitPods(t, screener, 0, 2)
	if share := canaryShare(t, screener, splitCandidates(0, 2), nil); share != 1 {
		t.Fatalf("takeOver: canary must take all traffic, got share %.3f", share)
	}
}

// cappedOverflowScreener has revisions v1 (stable) and v2 (canary at 50%) with
// two prefill and two decode Ready Pods each, guarded for overflow.
func cappedOverflowScreener(t *testing.T) *Screener {
	t.Helper()
	config := overflowConfig()
	config.RevisionGating.Mode = GatingModeMaxRole
	config.RevisionGating.TrafficSplit = &TrafficSplit{LabelKey: testClassLabel, Percent: map[string]float64{"canary": 50}}
	screener, err := newGuardedScreener(t, config, testGuardParams)
	if err != nil {
		t.Fatal(err)
	}
	for revision, class := range map[string]string{"v1": "stable", "v2": "canary"} {
		for _, role := range []string{"prefill", "decode"} {
			for i := range 2 {
				seedPods(t, screener, classPod(fmt.Sprintf("%s-%s-%d", revision, role, i), revision, role, class))
			}
		}
	}
	return screener
}

func TestOverflowNeverMovesIntoACappedClass(t *testing.T) {
	screener := cappedOverflowScreener(t)
	// v1 (stable) is full and v2 (canary at 50%) is idle: without the cap,
	// every request that drew v1 would overflow to v2.
	counts := screenDraws(t, screener, overflowPool(testOverflowLimit, 0))
	if counts["v1"] == 0 || counts["v2"] == testDraws {
		t.Fatalf("stable full: served %v, want the requests that drew v1 kept on v1", counts)
	}
}

func TestOverflowStillMovesOutOfACappedClass(t *testing.T) {
	screener := cappedOverflowScreener(t)
	// v2 (canary) is full: requests that drew it overflow to v1.
	if counts := screenDraws(t, screener, overflowPool(0, testOverflowLimit)); counts["v1"] != testDraws {
		t.Fatalf("canary full: served %v, want every request on v1", counts)
	}
}

func reconfigureParams(t *testing.T, config Config) *json.Decoder {
	t.Helper()
	raw, err := json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	return fwkplugin.StrictDecoder(raw)
}

func TestReconfigureChangesPercentLive(t *testing.T) {
	screener := newTestScreener(splitConfig(map[string]float64{"canary": 5}))
	seedSplitPods(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	if got := canaryShare(t, screener, candidates, nil); math.Abs(got-0.05) > 0.01 {
		t.Fatalf("before reload: canary share %.3f, want 0.05", got)
	}
	apply, err := screener.PrepareReconfigure(reconfigureParams(t, splitConfig(map[string]float64{"canary": 50})))
	if err != nil {
		t.Fatal(err)
	}
	if got := canaryShare(t, screener, candidates, nil); math.Abs(got-0.05) > 0.01 {
		t.Fatalf("prepared but not applied: canary share %.3f, want still 0.05", got)
	}
	apply()
	if got := canaryShare(t, screener, candidates, nil); math.Abs(got-0.5) > 0.02 {
		t.Fatalf("after reload: canary share %.3f, want 0.5", got)
	}
}

func TestReconfigureEnablesSplitOnTrackedPods(t *testing.T) {
	config := validConfig()
	config.RevisionGating.Mode = GatingModeMaxRole
	screener := newTestScreener(config)
	seedSplitPods(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	if got := canaryShare(t, screener, candidates, nil); math.Abs(got-2.0/6.0) > 0.02 {
		t.Fatalf("no split: canary share %.3f, want pod counts 0.333", got)
	}
	apply, err := screener.PrepareReconfigure(reconfigureParams(t, routesConfig(map[string]float64{"canary": 0}, TrafficRoute{To: "canary", Values: []string{"team-a"}})))
	if err != nil {
		t.Fatal(err)
	}
	apply()
	if got := canaryShare(t, screener, candidates, nil); got != 0 {
		t.Fatalf("after enabling a 0%% split: canary share %.3f, want 0", got)
	}
	if got := canaryShare(t, screener, candidates, map[string]string{metadata.FlowFairnessIDKey: "team-a"}); got != 1 {
		t.Fatalf("after reload team-a must reach the canary, got %.3f", got)
	}
}

func TestReconfigureRefusesOtherFields(t *testing.T) {
	screener := newTestScreener(splitConfig(map[string]float64{"canary": 5}))
	other := splitConfig(map[string]float64{"canary": 5})
	other.Scope.LabelSelector = DefaultSetNameLabel + "=other-set"
	if _, err := screener.PrepareReconfigure(reconfigureParams(t, other)); !errors.Is(err, fwkplugin.ErrStartupOnlyParameter) {
		t.Fatalf("scope change: err = %v, want ErrStartupOnlyParameter", err)
	}
	bad := splitConfig(map[string]float64{"canary": 150})
	_, err := screener.PrepareReconfigure(reconfigureParams(t, bad))
	if err == nil || errors.Is(err, fwkplugin.ErrStartupOnlyParameter) {
		t.Fatalf("percent 150: err = %v, want a validation error", err)
	}
}

func routesConfig(percent map[string]float64, routes ...TrafficRoute) Config {
	config := splitConfig(percent)
	config.RevisionGating.TrafficSplit.Routes = routes
	return config
}

func TestScreenerRouteToCanaryOthersFollowPercent(t *testing.T) {
	screener := newTestScreener(routesConfig(map[string]float64{"canary": 5}, TrafficRoute{To: "canary", Values: []string{"team-a", "team-c"}}))
	seedSplitPods(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	for _, team := range []string{"team-a", "team-c"} {
		if got := canaryShare(t, screener, candidates, map[string]string{metadata.FlowFairnessIDKey: team}); got != 1 {
			t.Fatalf("%s must always reach the canary, got share %.3f", team, got)
		}
	}
	if got := canaryShare(t, screener, candidates, map[string]string{metadata.FlowFairnessIDKey: "team-b"}); math.Abs(got-0.05) > 0.01 {
		t.Fatalf("team-b follows the 5%% split, got %.3f", got)
	}
}

func TestScreenerRouteWithoutPercent(t *testing.T) {
	screener := newTestScreener(routesConfig(nil, TrafficRoute{To: "canary", Values: []string{"team-a"}}))
	seedSplitPods(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	if got := canaryShare(t, screener, candidates, map[string]string{metadata.FlowFairnessIDKey: "team-a"}); got != 1 {
		t.Fatalf("team-a must always reach the canary, got share %.3f", got)
	}
	// Without a percent, the canary serves only its routed requests.
	if got := canaryShare(t, screener, candidates, nil); got != 0 {
		t.Fatalf("other requests must stay off a route-only canary, got %.3f", got)
	}
	if got := canaryShare(t, screener, candidates, map[string]string{metadata.FlowFairnessIDKey: "team-b"}); got != 0 {
		t.Fatalf("an unrouted tenant must stay off a route-only canary, got %.3f", got)
	}
}

// seedUnlabeledStable seeds stable Pods without the class label and canary
// Pods carrying it.
func seedUnlabeledStable(t *testing.T, screener *Screener, stable, canary int) {
	t.Helper()
	for i := range stable {
		for _, role := range []string{"prefill", "decode"} {
			seedPods(t, screener, readyPod(fmt.Sprintf("s-%s-%d", role, i), "stable-rev", role))
		}
	}
	for i := range canary {
		for _, role := range []string{"prefill", "decode"} {
			seedPods(t, screener, classPod(fmt.Sprintf("c-%s-%d", role, i), "canary-rev", role, "canary"))
		}
	}
}

func TestScreenerRouteWithoutToTargetsLabeledPods(t *testing.T) {
	// Only the canary Pods carry the label, so the route needs no To.
	screener := newTestScreener(routesConfig(nil, TrafficRoute{Values: []string{"team-a"}}))
	seedUnlabeledStable(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	if got := canaryShare(t, screener, candidates, map[string]string{metadata.FlowFairnessIDKey: "team-a"}); got != 1 {
		t.Fatalf("team-a must reach the labeled canary, got share %.3f", got)
	}
	if got := canaryShare(t, screener, candidates, nil); got != 0 {
		t.Fatalf("others must stay on the unlabeled stable revision, got %.3f", got)
	}
}

func TestScreenerRoutesToTwoVersionsOthersGetNoEndpoint(t *testing.T) {
	screener := newTestScreener(routesConfig(nil,
		TrafficRoute{To: "stable", Values: []string{"team-a"}},
		TrafficRoute{To: "canary", Values: []string{"team-b"}}))
	seedSplitPods(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	if got := canaryShare(t, screener, candidates, map[string]string{metadata.FlowFairnessIDKey: "team-a"}); got != 0 {
		t.Fatalf("team-a must always reach stable, got canary share %.3f", got)
	}
	if got := canaryShare(t, screener, candidates, map[string]string{metadata.FlowFairnessIDKey: "team-b"}); got != 1 {
		t.Fatalf("team-b must always reach the canary, got share %.3f", got)
	}
	got := screenCandidates(t, screener, &fwksched.InferenceRequest{Headers: map[string]string{metadata.FlowFairnessIDKey: "team-z"}}, candidates)
	if len(got) != 0 {
		t.Fatalf("every version is reserved: an unrouted request must get no endpoint, got %d", len(got))
	}
}

func TestScreenerRouteDeprecatedHeaderAndCustomHeader(t *testing.T) {
	screener := newTestScreener(routesConfig(map[string]float64{"canary": 0}, TrafficRoute{To: "canary", Values: []string{"team-a"}}))
	seedSplitPods(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	if got := canaryShare(t, screener, candidates, map[string]string{metadata.OldFlowFairnessIDKey: "team-a"}); got != 1 {
		t.Fatalf("deprecated metadata.FlowFairnessIDKey header must route team-a, got share %.3f", got)
	}
	custom := newTestScreener(routesConfig(map[string]float64{"canary": 0}, TrafficRoute{To: "canary", Header: "X-User", Values: []string{"alice"}}))
	seedSplitPods(t, custom, 4, 2)
	if got := canaryShare(t, custom, candidates, map[string]string{"x-user": "alice"}); got != 1 {
		t.Fatalf("custom header must route alice, got share %.3f", got)
	}
	if got := canaryShare(t, custom, candidates, map[string]string{metadata.FlowFairnessIDKey: "alice"}); got != 0 {
		t.Fatalf("a route on x-user must not match the metadata.FlowFairnessIDKey ID, got share %.3f", got)
	}
}

func TestScreenerFirstMatchingRouteWins(t *testing.T) {
	screener := newTestScreener(routesConfig(nil,
		TrafficRoute{To: "canary", Values: []string{"team-a"}},
		TrafficRoute{To: "stable", Values: []string{"team-a", "team-b"}}))
	seedSplitPods(t, screener, 4, 2)
	if got := canaryShare(t, screener, splitCandidates(4, 2), map[string]string{metadata.FlowFairnessIDKey: "team-a"}); got != 1 {
		t.Fatalf("the first route must win for team-a, got canary share %.3f", got)
	}
}

func TestScreenerRouteClassDownFallsBackToSplit(t *testing.T) {
	screener := newTestScreener(routesConfig(map[string]float64{"canary": 5}, TrafficRoute{To: "canary", Values: []string{"team-a"}}))
	seedSplitPods(t, screener, 4, 0)
	if got := canaryShare(t, screener, splitCandidates(4, 0), map[string]string{metadata.FlowFairnessIDKey: "team-a"}); got != 0 {
		t.Fatalf("canary down: team-a must be served by stable, got canary share %.3f", got)
	}
}

func TestValidate_TrafficSplitRoutes(t *testing.T) {
	for _, empty := range []*TrafficSplit{{}, {LabelKey: testClassLabel}} {
		cfg := validConfig()
		cfg.RevisionGating.TrafficSplit = empty
		if err := cfg.Validate(); err != nil {
			t.Fatalf("empty split %+v rejected: %v", *empty, err)
		}
	}
	cfg := validConfig()
	cfg.RevisionGating.TrafficSplit = &TrafficSplit{Routes: []TrafficRoute{{Values: []string{"team-a"}}}}
	assertValidateError(t, cfg, "routes[0].to is required")
	cfg.RevisionGating.TrafficSplit = &TrafficSplit{LabelKey: DefaultSetNameLabel, Routes: []TrafficRoute{{Values: []string{"team-a"}}}}
	assertValidateError(t, cfg, "routes[0].to is required")
	cfg.RevisionGating.TrafficSplit = &TrafficSplit{Percent: map[string]float64{"canary-set": 5}}
	if err := cfg.Validate(); err != nil || cfg.RevisionGating.TrafficSplit.LabelKey != DefaultSetNameLabel {
		t.Fatalf("default labelKey: err=%v key=%q", err, cfg.RevisionGating.TrafficSplit.LabelKey)
	}
	cfg.RevisionGating.TrafficSplit = &TrafficSplit{LabelKey: testClassLabel, Routes: []TrafficRoute{{To: "canary"}}}
	assertValidateError(t, cfg, "at least one value")
	cfg.RevisionGating.TrafficSplit = &TrafficSplit{LabelKey: testClassLabel, Routes: []TrafficRoute{{Values: []string{""}}}}
	assertValidateError(t, cfg, "empty value")
	ok := routesConfig(nil, TrafficRoute{Values: []string{"team-a"}}, TrafficRoute{Header: "X-User", Values: []string{"alice"}})
	if err := ok.Validate(); err != nil {
		t.Fatalf("routes-only split rejected: %v", err)
	}
	routes := ok.RevisionGating.TrafficSplit.Routes
	if routes[0].Header != metadata.FlowFairnessIDKey || routes[1].Header != "x-user" {
		t.Fatalf("route headers = %q, %q; want the metadata.FlowFairnessIDKey ID default and a lowercased custom header", routes[0].Header, routes[1].Header)
	}
}

func TestScreenerEmptySplitKeepsPodCounts(t *testing.T) {
	config := splitConfig(nil)
	config.RevisionGating.TrafficSplit = &TrafficSplit{}
	screener := newTestScreener(config)
	seedSplitPods(t, screener, 4, 2)
	if got := canaryShare(t, screener, splitCandidates(4, 2), nil); math.Abs(got-2.0/6.0) > 0.02 {
		t.Fatalf("empty split: canary share %.3f, want pod counts 0.333", got)
	}
}

// setPod is a Ready Pod of DisaggregatedSet set, as the controller labels it.
func setPod(name, set, revision, role string) *corev1.Pod {
	pod := readyPod(name, revision, role)
	pod.Labels[DefaultSetNameLabel] = set
	return pod
}

func TestScreenerDefaultLabelKeyIsTheDisaggregatedSetName(t *testing.T) {
	config := validConfig()
	config.Scope.LabelSelector = DefaultSetNameLabel + " in (prod,prod-canary)"
	config.RevisionGating.Mode = GatingModeMaxRole
	config.RevisionGating.TrafficSplit = &TrafficSplit{
		Percent: map[string]float64{"prod-canary": 10},
		Routes:  []TrafficRoute{{To: "prod-canary", Values: []string{"team-a"}}},
	}
	screener := newTestScreener(config)
	for i := range 4 {
		for _, role := range []string{"prefill", "decode"} {
			seedPods(t, screener, setPod(fmt.Sprintf("p-%s-%d", role, i), "prod", "stable-rev", role))
		}
	}
	for i := range 2 {
		for _, role := range []string{"prefill", "decode"} {
			seedPods(t, screener, setPod(fmt.Sprintf("c-%s-%d", role, i), "prod-canary", "canary-rev", role))
		}
	}
	candidates := splitCandidates(4, 2)
	if got := canaryShare(t, screener, candidates, map[string]string{metadata.FlowFairnessIDKey: "team-a"}); got != 1 {
		t.Fatalf("team-a must reach the canary set, got share %.3f", got)
	}
	if got := canaryShare(t, screener, candidates, nil); math.Abs(got-0.10) > 0.015 {
		t.Fatalf("others follow 10%% to the canary set, got %.3f", got)
	}
}

// TestPrefixCacheNeverRaisesAListedClassAboveItsPercent sends tokenized
// requests, which have no affinity key, while only the canary holds their
// prefix: the cache step must not push the canary past its percent.
func TestPrefixCacheNeverRaisesAListedClassAboveItsPercent(t *testing.T) {
	resetMetrics(t)
	config := prefixCacheConfig(RevisionPrefixCache{})
	config.RevisionGating.TrafficSplit = &TrafficSplit{LabelKey: testClassLabel, Percent: map[string]float64{"canary": 5}}
	screener := newTestScreener(config)
	for revision, class := range map[string]string{"v1": "stable", "v2": "canary"} {
		for _, role := range []string{"prefill", "decode"} {
			seedPods(t, screener, classPod(revision+"-"+role, revision, role, class))
		}
	}
	const requests = 4000
	counts := screenRevisions(t, screener, cachedPool(0, 10), requests)
	share := float64(counts["v2"]) / requests
	t.Logf("canary share %.4f", share)
	if share > 0.065 {
		t.Fatalf("canary share = %.3f with the cache favoring it, want at most its 5%%", share)
	}
}

func TestScreenerTrafficSplitSumMode(t *testing.T) {
	config := routesConfig(map[string]float64{"canary": 5}, TrafficRoute{To: "canary", Values: []string{"team-a"}})
	config.RevisionGating.Mode = GatingModeSum
	screener := newTestScreener(config)
	seedSplitPods(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	if got := canaryShare(t, screener, candidates, nil); math.Abs(got-0.05) > 0.01 {
		t.Fatalf("sum mode: canary share %.3f, want 0.05", got)
	}
	if got := canaryShare(t, screener, candidates, map[string]string{metadata.FlowFairnessIDKey: "team-a"}); got != 1 {
		t.Fatalf("sum mode: team-a must reach the canary, got %.3f", got)
	}
}

func TestScreenerTrafficSplitWithCoordination(t *testing.T) {
	config := routesConfig(map[string]float64{"canary": 0}, TrafficRoute{To: "canary", Values: []string{"team-a"}})
	config.RevisionGating.DisableCoordination = false
	screener := newTestScreener(config)
	seedSplitPods(t, screener, 4, 2)
	candidates := splitCandidates(4, 2)
	syncer := &decisionSyncer{actual: "canary-rev"}
	screener.handle.SetCrossReplicaSyncer(syncer)

	// The routed request's decision goes through the syncer, which keeps it.
	routed := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RequestIDHeaderKey: "r1", metadata.FlowFairnessIDKey: "team-a"}}
	if got := screenCandidates(t, screener, routed, candidates); len(got) == 0 || got[0].GetMetadata().Labels[testRevLabel] != "canary-rev" {
		t.Fatalf("routed request with coordination: got %v", got)
	}
	if syncer.calls != 1 || syncer.ids[0] != "r1" {
		t.Fatalf("GetOrSet calls %d ids %v, want one call for r1", syncer.calls, syncer.ids)
	}

	// With stable gone and the canary at 0%, an unrouted request has no
	// revision to draw and fails closed before any coordination.
	handler := &podNotificationHandler{screener: screener}
	for i := range 4 {
		for _, role := range []string{"prefill", "decode"} {
			pod := classPod(fmt.Sprintf("s-%s-%d", role, i), "stable-rev", role, "stable")
			if err := handler.Extract(t.Context(), podEvent(t, pod, fwkdl.EventDelete)); err != nil {
				t.Fatal(err)
			}
		}
	}
	plain := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RequestIDHeaderKey: "r2"}}
	if got := screenCandidates(t, screener, plain, splitCandidates(0, 2)); len(got) != 0 {
		t.Fatalf("stable gone at 0%%: want no endpoint, got %d", len(got))
	}
	if syncer.calls != 1 {
		t.Fatalf("a request with no revision to draw must not reach the syncer, calls %d", syncer.calls)
	}
}

// TestScreenerTrafficSplitFractionalPercentsSummingTo100 lists every class with
// takeOver off, so a false gap would leave no endpoint.
func TestScreenerTrafficSplitFractionalPercentsSummingTo100(t *testing.T) {
	tests := []struct {
		name              string
		localCoordination bool
		wantSyncerCalls   int
	}{
		{"shared_coordination", false, 1},
		{"local_coordination", true, 0},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			// Every addition order of 0.1 and three 33.3 sums to 99.99999999999999.
			config := splitConfig(map[string]float64{"canary": 0.1, "a": 33.3, "b": 33.3, "c": 33.3})
			config.RevisionGating.LocalCoordination = test.localCoordination
			screener := newTestScreener(config)
			classes := []string{"canary", "a", "b", "c"}
			candidates := make([]fwksched.Endpoint, 0, len(classes))
			for _, class := range classes {
				for _, role := range []string{"prefill", "decode"} {
					seedPods(t, screener, classPod(class+"-"+role, class+"-rev", role, class))
				}
				candidates = append(candidates, endpoint(class, revLabels(class+"-rev")))
			}
			syncer := &decisionSyncer{actual: "a-rev"}
			screener.handle.SetCrossReplicaSyncer(syncer)
			request := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RequestIDHeaderKey: "r1"}}
			if got := screenCandidates(t, screener, request, candidates); len(got) == 0 {
				t.Fatal("want an endpoint, got none")
			}
			if syncer.calls != test.wantSyncerCalls {
				t.Fatalf("GetOrSet calls %d, want %d", syncer.calls, test.wantSyncerCalls)
			}
		})
	}
}

// TestScreenerRouteSkipsRevisionMissingFromEndpoints keeps a routed request
// served while one revision of its class is tracked but absent from the
// request's endpoints, as during a rollout or discovery lag.
func TestScreenerRouteSkipsRevisionMissingFromEndpoints(t *testing.T) {
	screener := newTestScreener(routesConfig(nil, TrafficRoute{To: "canary", Values: []string{"team-a"}}))
	seedSplitPods(t, screener, 4, 2)
	for _, role := range []string{"prefill", "decode"} {
		seedPods(t, screener, classPod("c2-"+role, "canary-rev-2", role, "canary"))
	}
	// canary-rev-2 is Ready in the Pod watch but not among the endpoints.
	if got := canaryShare(t, screener, splitCandidates(4, 2), map[string]string{metadata.FlowFairnessIDKey: "team-a"}); got != 1 {
		t.Fatalf("team-a must reach canary-rev, got share %.3f", got)
	}
}

// TestApplyTrafficSplitPercentsSummingTo100AreExact repeats the split, since
// map order changes the float sum of percents divided one by one.
func TestApplyTrafficSplitPercentsSummingTo100AreExact(t *testing.T) {
	shares := map[string]float64{"u": 0.25, "x": 0.25, "y": 0.25, "z": 0.25}
	classes := map[string]string{"x": "x", "y": "y", "z": "z"}
	split := &TrafficSplit{LabelKey: testClassLabel, Percent: map[string]float64{"x": 20, "y": 70, "z": 10}}
	for range 200 {
		if got := applyTrafficSplit(shares, classes, split)["u"]; got != 0 {
			t.Fatalf("unlisted share = %v, want exactly 0", got)
		}
	}
}

// A routed request can arrive before the first Pod notification, at startup
// or while the scope has no Pods.
func TestScreenerRoutedRequestBeforeFirstPodNotification(t *testing.T) {
	screener := newTestScreener(routesConfig(nil, TrafficRoute{To: "canary", Values: []string{"team-a"}}))
	request := &fwksched.InferenceRequest{Headers: map[string]string{metadata.FlowFairnessIDKey: "team-a"}}
	if got := screenCandidates(t, screener, request, splitCandidates(4, 2)); len(got) != 0 {
		t.Fatalf("got %d endpoints before any Pod is known, want none", len(got))
	}
}

func TestRebuildDistributionSkipsClassMapWithoutSplit(t *testing.T) {
	noSplit := validConfig()
	noSplit.RevisionGating.Mode = GatingModeMaxRole
	screener := newTestScreener(noSplit)
	seedSplitPods(t, screener, 4, 2)

	if screener.distribution.classes != nil {
		t.Fatalf("without split: expected nil class map, got %v", screener.distribution.classes)
	}

	enable, err := screener.PrepareReconfigure(reconfigureParams(t, splitConfig(map[string]float64{"canary": 5})))
	if err != nil {
		t.Fatal(err)
	}
	enable()
	if got := screener.distribution.classes; got["stable-rev"] != "stable" || got["canary-rev"] != "canary" {
		t.Fatalf("with split enabled: got classes %v, want stable and canary", got)
	}
	if got := screener.distribution.shares["canary-rev"]; !approx(got, 0.05) {
		t.Fatalf("with split enabled: canary share %.4f, want 0.05", got)
	}

	disable, err := screener.PrepareReconfigure(reconfigureParams(t, noSplit))
	if err != nil {
		t.Fatal(err)
	}
	disable()
	if screener.distribution.classes != nil {
		t.Fatalf("after disabling split: expected nil class map, got %v", screener.distribution.classes)
	}
	if got := screener.distribution.shares["canary-rev"]; !approx(got, 2.0/6.0) {
		t.Fatalf("after disabling split: canary share %.4f, want 0.3333", got)
	}
}

func BenchmarkPodNotificationUpdate(b *testing.B) {
	noSplit := validConfig()
	noSplit.RevisionGating.Mode = GatingModeMaxRole
	cases := []struct {
		name   string
		config Config
	}{
		{"no_split", noSplit},
		{"with_split", splitConfig(map[string]float64{"canary": 5})},
	}
	events := make([]fwkdl.NotificationEvent, 0, 16)
	for i := range 4 {
		for _, role := range []string{"prefill", "decode"} {
			events = append(events,
				podEvent(b, classPod(fmt.Sprintf("s-%s-%d", role, i), "stable-rev", role, "stable"), fwkdl.EventAddOrUpdate),
				podEvent(b, classPod(fmt.Sprintf("c-%s-%d", role, i), "canary-rev", role, "canary"), fwkdl.EventAddOrUpdate),
			)
		}
	}
	for _, tc := range cases {
		b.Run(tc.name, func(b *testing.B) {
			screener := newTestScreener(tc.config)
			seedSplitPods(b, screener, 4, 4)
			handler := &podNotificationHandler{screener: screener}
			ctx := b.Context()
			b.ReportAllocs()
			i := 0
			for b.Loop() {
				if err := handler.Extract(ctx, events[i%len(events)]); err != nil {
					b.Fatal(err)
				}
				i++
			}
		})
	}
}
