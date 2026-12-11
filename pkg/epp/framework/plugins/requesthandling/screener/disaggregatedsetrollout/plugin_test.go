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
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/go-logr/logr/funcr"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

const (
	testRevLabel  = "disaggregatedset.x-k8s.io/revision"
	testRoleLabel = "disaggregatedset.x-k8s.io/role"
	testNS        = "default"
	testSelector  = "disaggregatedset.x-k8s.io/name=my-set"
)

func readyPod(name, revision, role string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: testNS,
			Labels: map[string]string{
				testRevLabel:                     revision,
				testRoleLabel:                    role,
				"disaggregatedset.x-k8s.io/name": "my-set",
			},
		},
		Status: corev1.PodStatus{
			Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{
				{Type: corev1.PodReady, Status: corev1.ConditionTrue},
			},
		},
	}
}

func notReadyPod(name, revision, role string) *corev1.Pod {
	pod := readyPod(name, revision, role)
	pod.Status.Conditions[0].Status = corev1.ConditionFalse
	return pod
}

func newTestScreener(config Config) *Screener {
	if err := config.Validate(); err != nil {
		panic(err)
	}
	scope, err := labels.Parse(config.Scope.LabelSelector)
	if err != nil {
		panic(err)
	}
	return newScreener("test-screener", config, scope, fwkplugin.NewEppHandle(context.Background(), nil))
}

func endpoint(name string, endpointLabels map[string]string) fwksched.Endpoint {
	meta := &fwkdl.EndpointMetadata{
		ID:     types.NamespacedName{Namespace: testNS, Name: name},
		Name:   name,
		Labels: endpointLabels,
	}
	return fwksched.NewEndpoint(meta, &fwkdl.Metrics{}, nil)
}

func revLabels(revision string) map[string]string {
	return map[string]string{testRevLabel: revision, testRoleLabel: "prefill"}
}

func podEvent(t *testing.T, pod *corev1.Pod, eventType fwkdl.EventType) fwkdl.NotificationEvent {
	t.Helper()
	object, err := runtime.DefaultUnstructuredConverter.ToUnstructured(pod)
	if err != nil {
		t.Fatalf("convert Pod: %v", err)
	}
	result := &fwkdl.NotificationEvent{Type: eventType}
	result.Object = &unstructured.Unstructured{Object: object}
	result.Object.SetGroupVersionKind(podGVK)
	return *result
}

func seedPods(t *testing.T, screener *Screener, pods ...*corev1.Pod) {
	t.Helper()
	handler := &podNotificationHandler{screener: screener}
	for _, pod := range pods {
		if err := handler.Extract(context.Background(), podEvent(t, pod, fwkdl.EventAddOrUpdate)); err != nil {
			t.Fatalf("seed pod %s: %v", pod.Name, err)
		}
	}
}

func seedCounts(t *testing.T, screener *Screener, counts map[string]map[string]int) {
	t.Helper()
	index := 0
	for revision, roles := range counts {
		for role, count := range roles {
			for range count {
				index++
				seedPods(t, screener, readyPod(fmt.Sprintf("%s-%s-%d", revision, role, index), revision, role))
			}
		}
	}
}

func screenCandidates(t *testing.T, screener *Screener, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint {
	t.Helper()
	return screener.Screen(context.Background(), request, endpoints)
}

func TestScreenerFactoryAndPodDependency(t *testing.T) {
	raw, err := json.Marshal(validConfig())
	if err != nil {
		t.Fatal(err)
	}
	handle := fwkplugin.NewEppHandle(context.Background(), nil)
	plugin, err := Factory("rollout-screener", fwkplugin.StrictDecoder(raw), handle)
	if err != nil {
		t.Fatalf("Factory: %v", err)
	}
	screener := plugin.(*Screener)
	var _ fwkrh.Screener = screener
	if screener.handle != handle {
		t.Fatal("screener did not retain its framework handle")
	}
	if screener.TypedName() != (fwkplugin.TypedName{Type: PluginType, Name: "rollout-screener"}) {
		t.Fatalf("unexpected typed name: %v", screener.TypedName())
	}
	registrar := &captureRegistrar{}
	if err := screener.RegisterDependencies(registrar); err != nil {
		t.Fatalf("RegisterDependencies: %v", err)
	}
	if len(registrar.registrations) != 1 {
		t.Fatalf("want one Pod dependency, got %d", len(registrar.registrations))
	}
	source, ok := registrar.registrations[0].DefaultSource.(fwkdl.NotificationSource)
	if !ok || source.GVK() != podGVK {
		t.Fatalf("dependency is not a Pod notification source: %#v", registrar.registrations[0])
	}
}

func TestScreenerWithDisabledGatingDoesNotRegisterPodDependency(t *testing.T) {
	config := validConfig()
	config.RevisionGating = &RevisionGating{Mode: GatingModeDisabled}
	screener := newTestScreener(config)
	registrar := &captureRegistrar{}
	if err := screener.RegisterDependencies(registrar); err != nil {
		t.Fatalf("RegisterDependencies: %v", err)
	}
	if len(registrar.registrations) != 0 {
		t.Fatalf("want no Pod dependencies, got %d", len(registrar.registrations))
	}
}

type captureRegistrar struct {
	registrations []fwkdl.PendingRegistration
}

func (r *captureRegistrar) Register(registration fwkdl.PendingRegistration) error {
	r.registrations = append(r.registrations, registration)
	return nil
}

func TestPodNotificationsTrackLabeledPodsAndCountOnlyReadyPods(t *testing.T) {
	screener := newTestScreener(validConfig())
	handler := &podNotificationHandler{screener: screener}
	inScope := readyPod("p1", "v1", "prefill")
	outOfScope := readyPod("p2", "v2", "decode")
	outOfScope.Labels["disaggregatedset.x-k8s.io/name"] = "other"
	notReady := notReadyPod("p3", "v1", "decode")
	for _, pod := range []*corev1.Pod{inScope, outOfScope, notReady} {
		if err := handler.Extract(context.Background(), podEvent(t, pod, fwkdl.EventAddOrUpdate)); err != nil {
			t.Fatal(err)
		}
	}
	if len(screener.pods) != 2 {
		t.Fatalf("tracked Pods = %d, want the Ready and NotReady in-scope Pods", len(screener.pods))
	}
	counts := screener.distributionSnapshot().roleCounts
	if counts["v1"]["prefill"] != 1 || len(counts["v1"]) != 1 || len(counts) != 1 {
		t.Fatalf("unexpected counts: %#v", counts)
	}

	if err := handler.Extract(context.Background(), podEvent(t, inScope, fwkdl.EventDelete)); err != nil {
		t.Fatal(err)
	}
	if got := screener.distributionSnapshot().roleCounts; len(got) != 0 {
		t.Fatalf("delete did not remove Pod: %#v", got)
	}
}

func TestPodNotificationsRefreshCachedRevisionShares(t *testing.T) {
	screener := newTestScreener(validConfig())
	v1Decode := readyPod("v1-decode-1", "v1", "decode")
	seedPods(t, screener,
		readyPod("v1-prefill-1", "v1", "prefill"),
		readyPod("v1-prefill-2", "v1", "prefill"),
		v1Decode,
		readyPod("v1-decode-2", "v1", "decode"),
		readyPod("v2-prefill-1", "v2", "prefill"),
		readyPod("v2-decode-1", "v2", "decode"),
	)

	distribution := screener.distributionSnapshot()
	if math.Abs(distribution.shares["v1"]-2.0/3.0) > 1e-9 || math.Abs(distribution.shares["v2"]-1.0/3.0) > 1e-9 {
		t.Fatalf("unexpected initial shares: %#v", distribution.shares)
	}

	handler := &podNotificationHandler{screener: screener}
	movedToV2 := v1Decode.DeepCopy()
	movedToV2.Labels[testRevLabel] = "v2"
	if err := handler.Extract(context.Background(), podEvent(t, movedToV2, fwkdl.EventAddOrUpdate)); err != nil {
		t.Fatal(err)
	}
	distribution = screener.distributionSnapshot()
	if math.Abs(distribution.shares["v1"]-1.0/2.0) > 1e-9 || math.Abs(distribution.shares["v2"]-1.0/2.0) > 1e-9 {
		t.Fatalf("shares retained stale Pod labels: %#v", distribution.shares)
	}

	notReady := movedToV2.DeepCopy()
	notReady.Status.Conditions[0].Status = corev1.ConditionFalse
	if err := handler.Extract(context.Background(), podEvent(t, notReady, fwkdl.EventAddOrUpdate)); err != nil {
		t.Fatal(err)
	}
	distribution = screener.distributionSnapshot()
	if math.Abs(distribution.shares["v1"]-3.0/5.0) > 1e-9 || math.Abs(distribution.shares["v2"]-2.0/5.0) > 1e-9 {
		t.Fatalf("shares were not refreshed: %#v", distribution.shares)
	}
}

func TestRevisionSumWeightAndCoverage(t *testing.T) {
	tests := []struct {
		name    string
		counts  map[string]int
		want    int
		covered bool
	}{
		{name: "covered", counts: map[string]int{"prefill": 2, "decode": 8}, want: 10, covered: true},
		{name: "missing role", counts: map[string]int{"decode": 8}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got, covered := revisionSumWeight(test.counts, []string{"prefill", "decode"})
			if got != test.want || covered != test.covered {
				t.Fatalf("revisionSumWeight() = (%d, %t), want (%d, %t)", got, covered, test.want, test.covered)
			}
		})
	}
}

func TestDominantRoleUsesCountsAcrossCoveredRevisions(t *testing.T) {
	const (
		prefillRole = "prefill"
		decodeRole  = "decode"
	)
	covered := map[string]map[string]int{
		"v1": {prefillRole: 8, decodeRole: 1},
		"v2": {prefillRole: 2, decodeRole: 4},
	}
	if got := dominantRole(covered, []string{prefillRole, decodeRole}); got != prefillRole {
		t.Fatalf("dominantRole() = %q, want prefill", got)
	}
	if got := dominantRole(covered, []string{decodeRole, prefillRole}); got != prefillRole {
		t.Fatalf("dominantRole() = %q, want prefill", got)
	}

	tied := map[string]map[string]int{
		"v1": {prefillRole: 8, decodeRole: 2},
		"v2": {prefillRole: 2, decodeRole: 8},
	}
	if got := dominantRole(tied, []string{prefillRole, decodeRole}); got != prefillRole {
		t.Fatalf("tied dominantRole() = %q, want first required role prefill", got)
	}
}

func TestRevisionModesCacheExpectedShares(t *testing.T) {
	tests := []struct {
		name      string
		mode      GatingMode
		shareRole string
		counts    map[string]map[string]int
		wantV2    float64
	}{
		{
			name: "2p10d sum",
			mode: GatingModeSum,
			counts: map[string]map[string]int{
				"v1": {"prefill": 2, "decode": 8},
				"v2": {"prefill": 1, "decode": 2},
			},
			wantV2: 3.0 / 13.0,
		},
		{
			name: "2p10d max role",
			mode: GatingModeMaxRole,
			counts: map[string]map[string]int{
				"v1": {"prefill": 2, "decode": 8},
				"v2": {"prefill": 1, "decode": 2},
			},
			wantV2: 2.0 / 10.0,
		},
		{
			name: "10p10d sum",
			mode: GatingModeSum,
			counts: map[string]map[string]int{
				"v1": {"prefill": 8, "decode": 8},
				"v2": {"prefill": 2, "decode": 2},
			},
			wantV2: 2.0 / 10.0,
		},
		{
			name: "10p10d max role",
			mode: GatingModeMaxRole,
			counts: map[string]map[string]int{
				"v1": {"prefill": 8, "decode": 8},
				"v2": {"prefill": 2, "decode": 2},
			},
			wantV2: 2.0 / 10.0,
		},
		{
			name: "10p2d sum",
			mode: GatingModeSum,
			counts: map[string]map[string]int{
				"v1": {"prefill": 8, "decode": 2},
				"v2": {"prefill": 2, "decode": 1},
			},
			wantV2: 3.0 / 13.0,
		},
		{
			name: "10p2d max role",
			mode: GatingModeMaxRole,
			counts: map[string]map[string]int{
				"v1": {"prefill": 8, "decode": 2},
				"v2": {"prefill": 2, "decode": 1},
			},
			wantV2: 2.0 / 10.0,
		},
		{
			name: "max role is shared across revisions",
			mode: GatingModeMaxRole,
			counts: map[string]map[string]int{
				"v1": {"prefill": 8, "decode": 1},
				"v2": {"prefill": 2, "decode": 4},
			},
			wantV2: 2.0 / 10.0,
		},
		{
			name: "max role ignores incomplete revisions",
			mode: GatingModeMaxRole,
			counts: map[string]map[string]int{
				"v1": {"prefill": 2, "decode": 8},
				"v2": {"prefill": 1, "decode": 2},
				"v3": {"prefill": 100},
			},
			wantV2: 2.0 / 10.0,
		},
		{
			name: "6p9d_max_role",
			mode: GatingModeMaxRole,
			counts: map[string]map[string]int{
				"v1": {"prefill": 5, "decode": 7},
				"v2": {"prefill": 1, "decode": 2},
			},
			wantV2: 2.0 / 9.0,
		},
		{
			name:      "6p9d_share_role_prefill",
			mode:      GatingModeMaxRole,
			shareRole: "prefill",
			counts: map[string]map[string]int{
				"v1": {"prefill": 5, "decode": 7},
				"v2": {"prefill": 1, "decode": 2},
			},
			wantV2: 1.0 / 6.0,
		},
		{
			name:      "6p5d_share_role_prefill",
			mode:      GatingModeMaxRole,
			shareRole: "prefill",
			counts: map[string]map[string]int{
				"v1": {"prefill": 5, "decode": 3},
				"v2": {"prefill": 1, "decode": 2},
			},
			wantV2: 1.0 / 6.0,
		},
		{
			name:      "6p5d_share_role_decode",
			mode:      GatingModeMaxRole,
			shareRole: "decode",
			counts: map[string]map[string]int{
				"v1": {"prefill": 5, "decode": 3},
				"v2": {"prefill": 1, "decode": 2},
			},
			wantV2: 2.0 / 5.0,
		},
		{
			name:      "share_role_prefill_missing_decode",
			mode:      GatingModeMaxRole,
			shareRole: "prefill",
			counts: map[string]map[string]int{
				"v1": {"prefill": 5, "decode": 7},
				"v2": {"prefill": 1},
			},
			wantV2: 0,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			config := validConfig()
			config.RevisionGating.Mode = test.mode
			config.RevisionGating.ShareRole = test.shareRole
			screener := newTestScreener(config)
			seedCounts(t, screener, test.counts)

			shares := screener.distributionSnapshot().shares
			if math.Abs(shares["v2"]-test.wantV2) > 1e-9 || math.Abs(shares["v1"]-(1-test.wantV2)) > 1e-9 {
				t.Fatalf("unexpected shares: %#v", shares)
			}
		})
	}
}

func TestPickWeightedRevision(t *testing.T) {
	shares := map[string]float64{"v1": 0.75, "v2": 0.25}
	if got := pickWeightedRevision(shares, 0); got != "v1" {
		t.Fatalf("draw 0 selected %q, want v1", got)
	}
	if got := pickWeightedRevision(shares, 0.9); got != "v2" {
		t.Fatalf("draw 0.9 selected %q, want v2", got)
	}
}

func decodeEndpoint(name, revision string) fwksched.Endpoint {
	return endpoint(name, map[string]string{testRevLabel: revision, testRoleLabel: "decode"})
}

// A decode EPP can receive a revision forwarded by prefill before its own Pod
// watch has seen that revision's prefill Pod turn Ready. The header is
// authoritative, so the revision's decode endpoints still serve the request.
func TestScreenerForwardedRevisionNotYetCoveredLocally(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{
		"v1": {"prefill": 1, "decode": 1},
		"v2": {"decode": 1},
	})
	candidates := []fwksched.Endpoint{decodeEndpoint("v1-d", "v1"), decodeEndpoint("v2-d", "v2")}

	request := &fwksched.InferenceRequest{Headers: map[string]string{"x-llm-d-disagg-revision": "v2"}}
	got := screenCandidates(t, screener, request, candidates)
	if len(got) != 1 || got[0].GetMetadata().Name != "v2-d" {
		t.Fatalf("forwarded revision v2 must keep its decode endpoint, got %v", got)
	}

	// Without the header the Screener draws the revision itself, and the
	// uncovered revision stays gated. Only v1 holds a share, so the draw is
	// deterministic and one call covers it.
	got = screenCandidates(t, screener, &fwksched.InferenceRequest{Headers: map[string]string{}}, candidates)
	if len(got) != 1 || got[0].GetMetadata().Name != "v1-d" {
		t.Fatalf("a drawn revision must be covered, got %v", got)
	}
}

func TestScreenerForwardedRevisionWithoutCandidatesFailsClosed(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{
		"v1": {"prefill": 1, "decode": 1},
		"v2": {"prefill": 1},
	})
	candidates := []fwksched.Endpoint{decodeEndpoint("v1-d", "v1")}
	request := &fwksched.InferenceRequest{Headers: map[string]string{"x-llm-d-disagg-revision": "v2"}}
	if got := screenCandidates(t, screener, request, candidates); len(got) != 0 {
		t.Fatalf("a forwarded revision with no candidate endpoint must fail closed, got %v", got)
	}
}

func TestScreenerSingleRevisionStillChecksCrossRoleCoverage(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{"v1": {"prefill": 2}})
	request := &fwksched.InferenceRequest{Headers: map[string]string{}}
	candidates := []fwksched.Endpoint{endpoint("v1-p", revLabels("v1"))}
	if got := screenCandidates(t, screener, request, candidates); len(got) != 0 {
		t.Fatalf("single uncovered revision must be gated, got %v", got)
	}
}

func TestScreenerFailsClosedUntilPodNotificationsArrive(t *testing.T) {
	screener := newTestScreener(validConfig())
	request := &fwksched.InferenceRequest{Headers: map[string]string{}}
	candidates := []fwksched.Endpoint{endpoint("v1-p", revLabels("v1"))}
	if got := screenCandidates(t, screener, request, candidates); len(got) != 0 {
		t.Fatalf("empty notification state must fail closed, got %v", got)
	}
}

func TestScreenerWeightedDistribution(t *testing.T) {
	tests := []struct {
		name      string
		mode      GatingMode
		counts    map[string]map[string]int
		wantShare float64
	}{
		{"2p10d sum", GatingModeSum, map[string]map[string]int{"v1": {"prefill": 2, "decode": 8}, "v2": {"prefill": 1, "decode": 2}}, 3.0 / 13.0},
		{"2p10d max role", GatingModeMaxRole, map[string]map[string]int{"v1": {"prefill": 2, "decode": 8}, "v2": {"prefill": 1, "decode": 2}}, 2.0 / 10.0},
		{"10p10d sum", GatingModeSum, map[string]map[string]int{"v1": {"prefill": 8, "decode": 8}, "v2": {"prefill": 2, "decode": 2}}, 2.0 / 10.0},
		{"10p10d max role", GatingModeMaxRole, map[string]map[string]int{"v1": {"prefill": 8, "decode": 8}, "v2": {"prefill": 2, "decode": 2}}, 2.0 / 10.0},
		{"10p2d sum", GatingModeSum, map[string]map[string]int{"v1": {"prefill": 8, "decode": 2}, "v2": {"prefill": 2, "decode": 1}}, 3.0 / 13.0},
		{"10p2d max role", GatingModeMaxRole, map[string]map[string]int{"v1": {"prefill": 8, "decode": 2}, "v2": {"prefill": 2, "decode": 1}}, 2.0 / 10.0},
	}
	const iterations = 10000
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			config := validConfig()
			config.RevisionGating.Mode = test.mode
			screener := newTestScreener(config)
			seedCounts(t, screener, test.counts)
			candidates := candidatePool(test.counts["v1"]["prefill"], test.counts["v2"]["prefill"])
			v2 := 0
			for range iterations {
				request := &fwksched.InferenceRequest{Headers: map[string]string{}}
				got := screenCandidates(t, screener, request, candidates)
				if len(got) == 0 {
					t.Fatal("empty survivor set")
				}
				if got[0].GetMetadata().Labels[testRevLabel] == "v2" {
					v2++
				}
			}
			share := float64(v2) / iterations
			if share < test.wantShare-0.03 || share > test.wantShare+0.03 {
				t.Fatalf("want v2 share %.3f +/- .03, got %.3f", test.wantShare, share)
			}
		})
	}
}

type decisionSyncer struct {
	actual any
	err    error
	calls  int
	ids    []string
}

func (s *decisionSyncer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "decision-syncer", Name: "decision-syncer"}
}

func (s *decisionSyncer) Set(context.Context, fwkdl.CrossReplicaSpec, string) error { return nil }

func (s *decisionSyncer) Get(context.Context, fwkdl.CrossReplicaSpec, string) (any, bool, error) {
	return nil, false, nil
}

func (s *decisionSyncer) Delete(context.Context, fwkdl.StateKey, string) error { return nil }

func (s *decisionSyncer) GetOrSet(_ context.Context, _ fwkdl.StateKey, id string, _ any) (any, bool, error) {
	s.calls++
	s.ids = append(s.ids, id)
	return s.actual, true, s.err
}

func TestRequiresCoordinationFollowsRevisionGating(t *testing.T) {
	disabled := validConfig()
	disabled.RevisionGating.DisableCoordination = true
	local := validConfig()
	local.RevisionGating.LocalCoordination = true
	inactive := validConfig()
	inactive.RevisionGating.Mode = GatingModeDisabled
	for name, tc := range map[string]struct {
		config Config
		want   bool
	}{
		"coordination on":     {config: validConfig(), want: true},
		"disableCoordination": {config: disabled, want: false},
		"localCoordination":   {config: local, want: false},
		"revision gating off": {config: inactive, want: false},
	} {
		t.Run(name, func(t *testing.T) {
			if got := newTestScreener(tc.config).RequiresCoordination(); got != tc.want {
				t.Fatalf("RequiresCoordination() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestScreenerCoordinatesOnlyWhileMultipleRevisionsAreObserved(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{"v1": {"prefill": 1, "decode": 1}})
	syncer := &decisionSyncer{actual: "v1"}
	screener.handle.SetCrossReplicaSyncer(syncer)
	candidates := candidatePool(1, 0)

	screen := func(requestID string) {
		t.Helper()
		request := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RequestIDHeaderKey: requestID}}
		if got := screenCandidates(t, screener, request, candidates); len(got) != 1 {
			t.Fatalf("screening returned %v", got)
		}
	}

	screen("stable")
	if syncer.calls != 0 {
		t.Fatalf("stable revision called GetOrSet %d times", syncer.calls)
	}

	seedPods(t, screener, notReadyPod("v1-scale-up", "v1", "decode"))
	screen("same-revision-scale-up")
	if syncer.calls != 0 {
		t.Fatalf("same-revision scale-up called GetOrSet %d times", syncer.calls)
	}

	v2Pending := notReadyPod("v2-pending", "v2", "prefill")
	seedPods(t, screener, v2Pending)
	screen("rollout-started")
	if syncer.calls != 1 {
		t.Fatalf("pending second revision called GetOrSet %d times, want 1", syncer.calls)
	}
	distribution := screener.distributionSnapshot()
	if distribution.shares["v1"] != 1 || distribution.shares["v2"] != 0 {
		t.Fatalf("NotReady revision affected traffic shares: %#v", distribution.shares)
	}

	handler := &podNotificationHandler{screener: screener}
	if err := handler.Extract(context.Background(), podEvent(t, v2Pending, fwkdl.EventDelete)); err != nil {
		t.Fatal(err)
	}
	screen("rollout-cancelled")
	if syncer.calls != 1 {
		t.Fatalf("deleted second revision left GetOrSet enabled: %d calls", syncer.calls)
	}
}

func TestScreenerCoordinationCanBeDisabled(t *testing.T) {
	config := validConfig()
	config.RevisionGating.DisableCoordination = true
	screener := newTestScreener(config)
	seedCounts(t, screener, map[string]map[string]int{
		"v1": {"prefill": 1, "decode": 1},
		"v2": {"prefill": 1, "decode": 1},
	})
	syncer := &decisionSyncer{err: errors.New("must not be called")}
	screener.handle.SetCrossReplicaSyncer(syncer)

	request := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RequestIDHeaderKey: "request-id"}}
	if got := screenCandidates(t, screener, request, candidatePool(1, 1)); len(got) != 1 {
		t.Fatalf("screening returned %v", got)
	}
	if syncer.calls != 0 {
		t.Fatalf("disableCoordination=true called GetOrSet %d times", syncer.calls)
	}
}

func TestScreenerLocalCoordinationIgnoresSyncer(t *testing.T) {
	config := validConfig()
	config.RevisionGating.LocalCoordination = true
	screener := newTestScreener(config)
	seedCounts(t, screener, map[string]map[string]int{
		"v1": {"prefill": 1, "decode": 1},
		"v2": {"prefill": 1, "decode": 1},
	})
	syncer := &decisionSyncer{err: errors.New("must not be called")}
	screener.handle.SetCrossReplicaSyncer(syncer)

	request := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RevisionDecisionIDHeaderKey: "decision-id"}}
	if first := screenCandidates(t, screener, request, []fwksched.Endpoint{endpoint("v1", revLabels("v1"))}); len(first) != 1 {
		t.Fatalf("initial local decision returned %v", first)
	}
	second := screenCandidates(t, screener, request, candidatePool(1, 1))
	if len(second) != 1 || second[0].GetMetadata().Labels[testRevLabel] != "v1" {
		t.Fatalf("local decision was not stable: %v", second)
	}
	if syncer.calls != 0 {
		t.Fatalf("localCoordination=true called GetOrSet %d times", syncer.calls)
	}
}

func TestScreenerUsesSharedRevisionDecisionID(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{
		"v1": {"prefill": 1, "decode": 1},
		"v2": {"prefill": 1, "decode": 1},
	})
	syncer := &decisionSyncer{actual: "v2"}
	screener.handle.SetCrossReplicaSyncer(syncer)

	request := &fwksched.InferenceRequest{Headers: map[string]string{
		reqcommon.RevisionDecisionIDHeaderKey: "decision-id",
		reqcommon.RequestIDHeaderKey:          "request-id",
	}}
	got := screenCandidates(t, screener, request, candidatePool(1, 1))
	if len(got) != 1 || got[0].GetMetadata().Labels[testRevLabel] != "v2" {
		t.Fatalf("shared decision did not pin revision v2: %v", got)
	}
	if syncer.calls != 1 || len(syncer.ids) != 1 || syncer.ids[0] != "decision-id" {
		t.Fatalf("GetOrSet calls = %d, ids = %v", syncer.calls, syncer.ids)
	}
}

func TestScreenerUsesRequestIDWithoutRevisionDecisionID(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{
		"v1": {"prefill": 1, "decode": 1},
		"v2": {"prefill": 1, "decode": 1},
	})
	syncer := &decisionSyncer{actual: "v2"}
	screener.handle.SetCrossReplicaSyncer(syncer)

	request := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RequestIDHeaderKey: "request-id"}}
	got := screenCandidates(t, screener, request, candidatePool(1, 1))
	if len(got) != 1 || got[0].GetMetadata().Labels[testRevLabel] != "v2" {
		t.Fatalf("request ID fallback did not pin revision v2: %v", got)
	}
	if syncer.calls != 1 || len(syncer.ids) != 1 || syncer.ids[0] != "request-id" {
		t.Fatalf("GetOrSet calls = %d, ids = %v", syncer.calls, syncer.ids)
	}
}

func TestScreenerRejectsNonStringRevisionDecision(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{
		"v1": {"prefill": 1, "decode": 1},
		"v2": {"prefill": 1, "decode": 1},
	})
	screener.handle.SetCrossReplicaSyncer(&decisionSyncer{actual: 1})

	request := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RevisionDecisionIDHeaderKey: "decision-id"}}
	if got := screenCandidates(t, screener, request, candidatePool(1, 1)); len(got) != 0 {
		t.Fatalf("non-string revision decision must fail closed, got %v", got)
	}
}

func TestScreenerLocalRoutingDecisionIsStable(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{
		"v1": {"prefill": 1, "decode": 1},
		"v2": {"prefill": 1, "decode": 1},
	})
	request := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RevisionDecisionIDHeaderKey: "decision-id"}}
	first := screenCandidates(t, screener, request, []fwksched.Endpoint{endpoint("v1", revLabels("v1"))})
	if len(first) != 1 {
		t.Fatalf("initial local decision returned %v", first)
	}
	second := screenCandidates(t, screener, request, candidatePool(1, 1))
	if len(second) != 1 || second[0].GetMetadata().Labels[testRevLabel] != "v1" {
		t.Fatalf("local decision was not stable: %v", second)
	}
}

func TestScreenerSharedRoutingDecisionFailureFailsClosed(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{
		"v1": {"prefill": 1, "decode": 1},
		"v2": {"prefill": 1, "decode": 1},
	})
	screener.handle.SetCrossReplicaSyncer(&decisionSyncer{err: errors.New("store unavailable")})
	request := &fwksched.InferenceRequest{Headers: map[string]string{reqcommon.RevisionDecisionIDHeaderKey: "decision-id"}}
	if got := screenCandidates(t, screener, request, candidatePool(1, 1)); len(got) != 0 {
		t.Fatalf("sync failure must fail closed, got %v", got)
	}
}

func TestScreenerStrictRevisionBypassesSharedRoutingDecision(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{
		"v1": {"prefill": 1, "decode": 1},
		"v2": {"prefill": 1, "decode": 1},
	})
	syncer := &decisionSyncer{err: errors.New("must not be called")}
	screener.handle.SetCrossReplicaSyncer(syncer)
	request := &fwksched.InferenceRequest{Headers: map[string]string{
		reqcommon.RevisionDecisionIDHeaderKey: "decision-id",
		"x-llm-d-disagg-revision":             "v1",
	}}
	got := screenCandidates(t, screener, request, candidatePool(1, 1))
	if len(got) != 1 || syncer.calls != 0 {
		t.Fatalf("strict revision should bypass GetOrSet: endpoints=%v calls=%d", got, syncer.calls)
	}
}

func candidatePool(v1, v2 int) []fwksched.Endpoint {
	result := make([]fwksched.Endpoint, 0, v1+v2)
	for i := range v1 {
		result = append(result, endpoint("v1-"+strconv.Itoa(i), revLabels("v1")))
	}
	for i := range v2 {
		result = append(result, endpoint("v2-"+strconv.Itoa(i), revLabels("v2")))
	}
	return result
}

func TestScreenerStrictRevisionWithGatingDisabled(t *testing.T) {
	config := validConfig()
	config.RevisionGating = &RevisionGating{Mode: GatingModeDisabled}
	screener := newTestScreener(config)
	candidates := []fwksched.Endpoint{endpoint("v1", revLabels("v1")), endpoint("v2", revLabels("v2"))}
	request := &fwksched.InferenceRequest{Headers: map[string]string{"x-llm-d-disagg-revision": "v2"}}
	got := screenCandidates(t, screener, request, candidates)
	if len(got) != 1 || got[0].GetMetadata().Name != "v2" {
		t.Fatalf("strict screening mismatch: %v", got)
	}
	request.Headers["x-llm-d-disagg-revision"] = "missing"
	if got := screenCandidates(t, screener, request, candidates); len(got) != 0 {
		t.Fatalf("strict no-match must be empty: %v", got)
	}
}

func TestResponseHeaderStampsRevision(t *testing.T) {
	screener := newTestScreener(validConfig())
	response := &fwkrh.Response{Headers: map[string]string{}}
	screener.ResponseHeader(context.Background(), nil, response, &fwkdl.EndpointMetadata{Labels: revLabels("v1")})
	if response.Headers["x-llm-d-disagg-revision"] != "v1" {
		t.Fatalf("revision header not stamped: %#v", response.Headers)
	}
}

func TestResponseHeaderStampsRevisionWithGatingDisabled(t *testing.T) {
	config := validConfig()
	config.RevisionGating = &RevisionGating{Mode: GatingModeDisabled}
	screener := newTestScreener(config)
	response := &fwkrh.Response{Headers: map[string]string{}}
	screener.ResponseHeader(context.Background(), nil, response, &fwkdl.EndpointMetadata{Labels: revLabels("v1")})
	if response.Headers["x-llm-d-disagg-revision"] != "v1" {
		t.Fatalf("revision header not stamped with gating disabled: %#v", response.Headers)
	}
}

func TestImmediateResponseHeaderStampsRevision(t *testing.T) {
	t.Run("stamps_revision_header", func(t *testing.T) {
		screener := newTestScreener(validConfig())
		headers := map[string]string{}
		screener.ImmediateResponseHeader(context.Background(), nil, headers, &fwkdl.EndpointMetadata{Labels: revLabels("v2")})
		if headers["x-llm-d-disagg-revision"] != "v2" {
			t.Fatalf("revision header not stamped on immediate response: %#v", headers)
		}
	})

	t.Run("stamps_with_gating_disabled", func(t *testing.T) {
		config := validConfig()
		config.RevisionGating = &RevisionGating{Mode: GatingModeDisabled}
		screener := newTestScreener(config)
		headers := map[string]string{}
		screener.ImmediateResponseHeader(context.Background(), nil, headers, &fwkdl.EndpointMetadata{Labels: revLabels("v2")})
		if headers["x-llm-d-disagg-revision"] != "v2" {
			t.Fatalf("revision header not stamped with gating disabled: %#v", headers)
		}
	})

	t.Run("no_op_when_endpoint_or_label_missing", func(t *testing.T) {
		screener := newTestScreener(validConfig())
		headers := map[string]string{}
		screener.ImmediateResponseHeader(context.Background(), nil, headers, nil)
		screener.ImmediateResponseHeader(context.Background(), nil, headers, &fwkdl.EndpointMetadata{})
		screener.ImmediateResponseHeader(context.Background(), nil, nil, &fwkdl.EndpointMetadata{Labels: revLabels("v2")})
		if len(headers) != 0 {
			t.Fatalf("expected no headers when endpoint or revision label is missing, got %#v", headers)
		}
	})
}

const missingRoleLog = "Required roles have no Ready Pod in scope"

func missingRoleLogContext(logged *int) context.Context {
	return log.IntoContext(context.Background(), funcr.New(func(_, args string) {
		if strings.Contains(args, missingRoleLog) {
			*logged++
		}
	}, funcr.Options{}))
}

func screenCountingMissingRoleLogs(t *testing.T, screener *Screener, candidates []fwksched.Endpoint) int {
	t.Helper()
	logged := 0
	ctx := missingRoleLogContext(&logged)
	request := &fwksched.InferenceRequest{Headers: map[string]string{}}
	// Three requests: the log must appear once, not once per request.
	for range 3 {
		screener.Screen(ctx, request, candidates)
	}
	return logged
}

// A scope that matches only the decode pool hides every prefill Pod, so no
// revision is ever covered and every request without a revision header fails
// closed.
func TestScreenerLogsRequiredRoleMissingFromScopeOnce(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{"v1": {"decode": 2}, "v2": {"decode": 1}})
	if got := screenCountingMissingRoleLogs(t, screener, []fwksched.Endpoint{decodeEndpoint("v1-d", "v1")}); got != 1 {
		t.Fatalf("want one log for the missing prefill role, got %d", got)
	}
}

// During a rollout step a new revision lacks a role while the old one is
// covered. Every required role has a Ready Pod in scope, so nothing is logged.
func TestScreenerDoesNotLogUncoveredRevisionDuringRollout(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{"v1": {"prefill": 1, "decode": 1}, "v2": {"decode": 1}})
	if got := screenCountingMissingRoleLogs(t, screener, []fwksched.Endpoint{decodeEndpoint("v1-d", "v1")}); got != 0 {
		t.Fatalf("want no missing-role log during a rollout step, got %d", got)
	}
}

// A roleLabelKey the Pods do not carry leaves the Screener tracking no Pod,
// so every required role is missing while the pool has endpoints.
func TestScreenerLogsRequiredRolesWhenNoPodIsTracked(t *testing.T) {
	config := validConfig()
	config.RevisionGating.RoleLabelKey = "llm-d.ai/role"
	screener := newTestScreener(config)
	seedCounts(t, screener, map[string]map[string]int{"v1": {"prefill": 1, "decode": 1}})
	if got := screenCountingMissingRoleLogs(t, screener, []fwksched.Endpoint{decodeEndpoint("v1-d", "v1")}); got != 1 {
		t.Fatalf("want one log for the untracked required roles, got %d", got)
	}
}

func TestScreenerDoesNotLogMissingRolesForEmptyPool(t *testing.T) {
	screener := newTestScreener(validConfig())
	if got := screenCountingMissingRoleLogs(t, screener, nil); got != 0 {
		t.Fatalf("want no missing-role log without Pods or endpoints, got %d", got)
	}
}

// A request that took its snapshot before recovery and logs after a newer
// request must not restore the resolved warning.
func TestScreenerIgnoresStaleMissingRoleSnapshot(t *testing.T) {
	screener := newTestScreener(validConfig())
	seedCounts(t, screener, map[string]map[string]int{"v1": {"decode": 1}})
	stale := screener.distributionSnapshot()
	seedPods(t, screener, readyPod("v1-p", "v1", "prefill"))
	candidates := []fwksched.Endpoint{decodeEndpoint("v1-d", "v1")}
	request := &fwksched.InferenceRequest{Headers: map[string]string{}}
	logged := 0
	ctx := missingRoleLogContext(&logged)
	screener.Screen(ctx, request, candidates)
	screener.logMissingRoles(ctx, stale.generation, stale.missingRoles)
	screener.Screen(ctx, request, candidates)
	if logged != 0 {
		t.Fatalf("want no missing-role log from a stale snapshot, got %d", logged)
	}
}

func dsEvent(t *testing.T, name string, eventType fwkdl.EventType, desired map[string]*int32) fwkdl.NotificationEvent {
	t.Helper()
	roleStatuses := make([]any, 0, len(desired))
	for _, role := range slices.Sorted(maps.Keys(desired)) {
		status := map[string]any{"name": role}
		if v := desired[role]; v != nil {
			status["desiredReplicas"] = int64(*v)
		}
		roleStatuses = append(roleStatuses, status)
	}
	object := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "disaggregatedset.x-k8s.io/v1",
		"kind":       "DisaggregatedSet",
		"metadata":   map[string]any{"name": name, "namespace": testNS},
		"status":     map[string]any{"roleStatuses": roleStatuses},
	}}
	return fwkdl.NotificationEvent{Type: eventType, Object: object}
}

// inSet relabels pod as owned by the named DisaggregatedSet; an empty set
// removes the label.
func inSet(pod *corev1.Pod, set string) *corev1.Pod {
	if set == "" {
		delete(pod.Labels, "disaggregatedset.x-k8s.io/name")
		return pod
	}
	pod.Labels["disaggregatedset.x-k8s.io/name"] = set
	return pod
}

// roleScope tracks every Pod carrying a role label, whatever its set.
const roleScope = "disaggregatedset.x-k8s.io/role"

type dsChange struct {
	name      string
	eventType fwkdl.EventType
	desired   map[string]*int32
}

func TestScreenerWaivesRequiredRoleOnlyWhenDesiredReplicasAreZero(t *testing.T) {
	zero, one, two := ptr.To[int32](0), ptr.To[int32](1), ptr.To[int32](2)
	decodeOnlyPods := []*corev1.Pod{readyPod("v1-decode", "v1", "decode")}
	decodeOnlyCandidates := []fwksched.Endpoint{decodeEndpoint("v1-d", "v1")}
	tests := []struct {
		name       string
		waive      bool
		mode       GatingMode
		shareRole  string
		scope      string
		changes    []dsChange
		pods       []*corev1.Pod
		candidates []fwksched.Endpoint
		// want is the only revision every request may be served from; empty
		// means every request fails closed.
		want string
	}{
		{
			name:       "desired_zero_prefill_decode_only_revision_serves",
			waive:      true,
			changes:    []dsChange{{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}}},
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
			want:       "v1",
		},
		{
			name:       "desired_zero_max_role_serves",
			waive:      true,
			mode:       GatingModeMaxRole,
			changes:    []dsChange{{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}}},
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
			want:       "v1",
		},
		{
			name:       "desired_zero_share_role_falls_back_to_dominant_role",
			waive:      true,
			mode:       GatingModeMaxRole,
			shareRole:  "prefill",
			changes:    []dsChange{{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}}},
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
			want:       "v1",
		},
		{
			name:       "all_required_roles_desired_zero_fails_closed",
			waive:      true,
			changes:    []dsChange{{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": zero}}},
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
		},
		{
			name:       "all_required_roles_desired_zero_max_role_fails_closed",
			waive:      true,
			mode:       GatingModeMaxRole,
			changes:    []dsChange{{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": zero}}},
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
		},
		{
			name:  "two_sets_both_at_zero_serve",
			waive: true,
			scope: roleScope,
			changes: []dsChange{
				{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}},
				{"set-b", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}},
			},
			pods:       []*corev1.Pod{readyPod("v1-decode", "v1", "decode"), inSet(readyPod("b-decode", "v1", "decode"), "set-b")},
			candidates: decodeOnlyCandidates,
			want:       "v1",
		},
		{
			name:  "two_sets_one_not_at_zero_gates",
			waive: true,
			scope: roleScope,
			changes: []dsChange{
				{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}},
				{"set-b", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": one, "decode": one}},
			},
			pods:       []*corev1.Pod{readyPod("v1-decode", "v1", "decode"), inSet(readyPod("b-decode", "v1", "decode"), "set-b")},
			candidates: decodeOnlyCandidates,
		},
		{
			name:       "pod_without_set_label_gates",
			waive:      true,
			scope:      roleScope,
			changes:    []dsChange{{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}}},
			pods:       []*corev1.Pod{readyPod("v1-decode", "v1", "decode"), inSet(readyPod("v2-decode", "v2", "decode"), "")},
			candidates: []fwksched.Endpoint{decodeEndpoint("v1-d", "v1"), decodeEndpoint("v2-d", "v2")},
		},
		{
			name:       "option_off_desired_zero_still_gates",
			changes:    []dsChange{{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}}},
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
		},
		{
			name:       "no_disaggregatedset_seen_gates",
			waive:      true,
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
		},
		{
			name:       "role_status_missing_gates",
			waive:      true,
			changes:    []dsChange{{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"decode": one}}},
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
		},
		{
			name:       "desired_replicas_unset_gates",
			waive:      true,
			changes:    []dsChange{{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": nil, "decode": one}}},
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
		},
		{
			name:  "warm_up_zero_to_one_without_ready_prefill_gates",
			waive: true,
			changes: []dsChange{
				{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}},
				{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": one, "decode": one}},
			},
			pods:       []*corev1.Pod{notReadyPod("v1-prefill", "v1", "prefill"), readyPod("v1-decode", "v1", "decode")},
			candidates: decodeOnlyCandidates,
		},
		{
			name:  "warm_up_during_rollout_stays_on_covered_revision",
			waive: true,
			changes: []dsChange{
				{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": two}},
				{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": one, "decode": two}},
			},
			pods: []*corev1.Pod{
				readyPod("v1-prefill", "v1", "prefill"),
				readyPod("v1-decode", "v1", "decode"),
				readyPod("v2-decode", "v2", "decode"),
				notReadyPod("v2-prefill", "v2", "prefill"),
			},
			candidates: []fwksched.Endpoint{decodeEndpoint("v1-d", "v1"), decodeEndpoint("v2-d", "v2")},
			want:       "v1",
		},
		{
			name:  "disaggregatedset_deleted_gates_again",
			waive: true,
			changes: []dsChange{
				{"my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}},
				{"my-set", fwkdl.EventDelete, map[string]*int32{"prefill": zero, "decode": one}},
			},
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
		},
		{
			name:       "other_disaggregatedset_at_zero_does_not_waive",
			waive:      true,
			changes:    []dsChange{{"other-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": zero, "decode": one}}},
			pods:       decodeOnlyPods,
			candidates: decodeOnlyCandidates,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			config := validConfig()
			config.RevisionGating.WaiveScaledToZero = test.waive
			config.RevisionGating.Mode = cmp.Or(test.mode, GatingModeSum)
			config.RevisionGating.ShareRole = test.shareRole
			config.Scope.LabelSelector = cmp.Or(test.scope, config.Scope.LabelSelector)
			screener := newTestScreener(config)
			seedPods(t, screener, test.pods...)
			handler := &disaggregatedSetNotificationHandler{screener: screener}
			for _, change := range test.changes {
				if err := handler.Extract(context.Background(), dsEvent(t, change.name, change.eventType, change.desired)); err != nil {
					t.Fatalf("apply DisaggregatedSet %s %v: %v", change.name, change.eventType, err)
				}
			}
			for range 20 {
				got := screenCandidates(t, screener, &fwksched.InferenceRequest{Headers: map[string]string{}}, test.candidates)
				if test.want == "" {
					if len(got) != 0 {
						t.Fatalf("want every request gated, got %v", got)
					}
					continue
				}
				if len(got) == 0 {
					t.Fatalf("want revision %s served, got no endpoint", test.want)
				}
				for _, e := range got {
					if rev := e.GetMetadata().Labels[testRevLabel]; rev != test.want {
						t.Fatalf("served revision %q, want only %q: %v", rev, test.want, got)
					}
				}
			}
		})
	}
}

func TestScreenerWaivesRoleWhenDisaggregatedSetArrivesBeforePods(t *testing.T) {
	config := validConfig()
	config.RevisionGating.WaiveScaledToZero = true
	screener := newTestScreener(config)
	handler := &disaggregatedSetNotificationHandler{screener: screener}
	if err := handler.Extract(context.Background(), dsEvent(t, "my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": ptr.To[int32](0), "decode": ptr.To[int32](1)})); err != nil {
		t.Fatalf("apply DisaggregatedSet: %v", err)
	}
	seedPods(t, screener, readyPod("v1-decode", "v1", "decode"))
	got := screenCandidates(t, screener, &fwksched.InferenceRequest{Headers: map[string]string{}}, []fwksched.Endpoint{decodeEndpoint("v1-d", "v1")})
	if len(got) != 1 || got[0].GetMetadata().Labels[testRevLabel] != "v1" {
		t.Fatalf("want the v1 decode endpoint served, got %v", got)
	}
}

func TestScreenerGatesAgainWhenDisaggregatedSetStatusIsUnreadable(t *testing.T) {
	config := validConfig()
	config.RevisionGating.WaiveScaledToZero = true
	screener := newTestScreener(config)
	seedPods(t, screener, readyPod("v1-decode", "v1", "decode"))
	handler := &disaggregatedSetNotificationHandler{screener: screener}
	if err := handler.Extract(context.Background(), dsEvent(t, "my-set", fwkdl.EventAddOrUpdate, map[string]*int32{"prefill": ptr.To[int32](0), "decode": ptr.To[int32](1)})); err != nil {
		t.Fatalf("apply DisaggregatedSet: %v", err)
	}
	bad := dsEvent(t, "my-set", fwkdl.EventAddOrUpdate, nil)
	bad.Object.Object["status"] = map[string]any{"roleStatuses": "not-a-list"}
	if err := handler.Extract(context.Background(), bad); err != nil {
		t.Fatalf("an unreadable status must not be retried: %v", err)
	}
	got := screenCandidates(t, screener, &fwksched.InferenceRequest{Headers: map[string]string{}}, []fwksched.Endpoint{decodeEndpoint("v1-d", "v1")})
	if len(got) != 0 {
		t.Fatalf("want the request gated after an unreadable status, got %v", got)
	}
}

func TestScreenerGatesRoleListedTwiceWithDisagreeingDesiredReplicas(t *testing.T) {
	config := validConfig()
	config.RevisionGating.WaiveScaledToZero = true
	screener := newTestScreener(config)
	seedPods(t, screener, readyPod("v1-decode", "v1", "decode"))
	event := dsEvent(t, "my-set", fwkdl.EventAddOrUpdate, nil)
	event.Object.Object["status"] = map[string]any{"roleStatuses": []any{
		map[string]any{"name": "prefill", "desiredReplicas": int64(0)},
		map[string]any{"name": "prefill", "desiredReplicas": int64(1)},
		map[string]any{"name": "decode", "desiredReplicas": int64(1)},
	}}
	handler := &disaggregatedSetNotificationHandler{screener: screener}
	if err := handler.Extract(context.Background(), event); err != nil {
		t.Fatalf("apply DisaggregatedSet: %v", err)
	}
	got := screenCandidates(t, screener, &fwksched.InferenceRequest{Headers: map[string]string{}}, []fwksched.Endpoint{decodeEndpoint("v1-d", "v1")})
	if len(got) != 0 {
		t.Fatalf("want the request gated while one prefill entry is not 0, got %v", got)
	}
}

func TestScreenerRegistersDisaggregatedSetDependencyOnlyWhenWaiving(t *testing.T) {
	tests := []struct {
		name  string
		waive bool
		want  int
	}{
		{name: "waive_off_registers_pod_only", want: 1},
		{name: "waive_on_registers_disaggregatedset", waive: true, want: 2},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			config := validConfig()
			config.RevisionGating.WaiveScaledToZero = test.waive
			registrar := &captureRegistrar{}
			if err := newTestScreener(config).RegisterDependencies(registrar); err != nil {
				t.Fatalf("RegisterDependencies: %v", err)
			}
			if len(registrar.registrations) != test.want {
				t.Fatalf("registrations = %d, want %d", len(registrar.registrations), test.want)
			}
			if source, ok := registrar.registrations[0].DefaultSource.(fwkdl.NotificationSource); !ok || source.GVK() != podGVK {
				t.Fatalf("first dependency is not a Pod notification source: %#v", registrar.registrations[0])
			}
			if test.want < 2 {
				return
			}
			if source, ok := registrar.registrations[1].DefaultSource.(fwkdl.NotificationSource); !ok || source.GVK() != disaggregatedSetGVK {
				t.Fatalf("second dependency is not a DisaggregatedSet notification source: %#v", registrar.registrations[1])
			}
			if extractor, ok := registrar.registrations[1].Extractor.(fwkdl.NotificationExtractor); !ok || extractor.GVK() != disaggregatedSetGVK {
				t.Fatalf("second extractor does not match the DisaggregatedSet source: %#v", registrar.registrations[1].Extractor)
			}
		})
	}
}
