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
	"maps"
	"slices"
	"testing"

	"github.com/go-logr/logr/funcr"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// dsStatus is one DisaggregatedSet notification. A nil value in desired leaves
// that role's desiredReplicas unset.
type dsStatus struct {
	set       string
	namespace string
	eventType fwkdl.EventType
	desired   map[string]any
}

func (s dsStatus) event() fwkdl.NotificationEvent {
	roleStatuses := make([]any, 0, len(s.desired))
	for _, role := range slices.Sorted(maps.Keys(s.desired)) {
		status := map[string]any{"name": role}
		if v, ok := s.desired[role].(int); ok {
			status["desiredReplicas"] = int64(v)
		}
		roleStatuses = append(roleStatuses, status)
	}
	object := &unstructured.Unstructured{Object: map[string]any{
		"status": map[string]any{"roleStatuses": roleStatuses},
	}}
	object.SetGroupVersionKind(disaggregatedSetGVK)
	object.SetName(cmp.Or(s.set, "my-set"))
	object.SetNamespace(cmp.Or(s.namespace, testNS))
	return fwkdl.NotificationEvent{Type: s.eventType, Object: object}
}

func applyStatuses(t *testing.T, screener *Screener, statuses ...dsStatus) {
	t.Helper()
	handler := &disaggregatedSetNotificationHandler{screener: screener}
	for _, status := range statuses {
		if err := handler.Extract(t.Context(), status.event()); err != nil {
			t.Fatalf("apply DisaggregatedSet %v: %v", status, err)
		}
	}
}

func desired(prefill, decode any) dsStatus {
	return dsStatus{desired: map[string]any{"prefill": prefill, "decode": decode}}
}

// inSet relabels pod as owned by the named DisaggregatedSet; an empty set
// removes the label.
func inSet(pod *corev1.Pod, set string) *corev1.Pod {
	pod.Labels[DefaultSetNameLabel] = set
	if set == "" {
		delete(pod.Labels, DefaultSetNameLabel)
	}
	return pod
}

func waiverConfig(mode GatingMode, scope string, roles []string) Config {
	config := validConfig()
	config.RevisionGating.WaiveScaledToZero = true
	config.RevisionGating.Mode = cmp.Or(mode, GatingModeSum)
	config.Scope.LabelSelector = cmp.Or(scope, config.Scope.LabelSelector)
	if roles != nil {
		config.RevisionGating.RequiredRoles = roles
	}
	return config
}

// decodeCandidates returns one decode endpoint per revision of pods.
func decodeCandidates(pods []*corev1.Pod) []fwksched.Endpoint {
	revisions := map[string]bool{}
	for _, pod := range pods {
		revisions[pod.Labels[testRevLabel]] = true
	}
	out := make([]fwksched.Endpoint, 0, len(revisions))
	for _, revision := range slices.Sorted(maps.Keys(revisions)) {
		out = append(out, decodeEndpoint(revision+"-d", revision))
	}
	return out
}

func TestScreenerWaiverServes(t *testing.T) {
	// A testRoleLabel scope tracks every Pod with a role label, whatever its set.
	threeRoles := []string{"encode", "prefill", "decode"}
	decodeOnly := []*corev1.Pod{readyPod("v1-decode", "v1", "decode")}
	twoSets := []*corev1.Pod{readyPod("v1-decode", "v1", "decode"), inSet(readyPod("b-decode", "v1", "decode"), "set-b")}
	oldAndNew := []*corev1.Pod{
		readyPod("v1-prefill", "v1", "prefill"),
		readyPod("v1-decode", "v1", "decode"),
		readyPod("v2-decode", "v2", "decode"),
		notReadyPod("v2-prefill", "v2", "prefill"),
	}
	tests := []struct {
		name      string
		mode      GatingMode
		shareRole string
		scope     string
		roles     []string
		statuses  []dsStatus
		pods      []*corev1.Pod
		want      map[string]float64
	}{
		{
			name:     "desired_zero_sum",
			statuses: []dsStatus{desired(0, 1)},
			pods:     decodeOnly,
			want:     map[string]float64{"v1": 1},
		},
		{
			name:     "desired_zero_weights_by_remaining_roles",
			statuses: []dsStatus{desired(0, 4)},
			pods: []*corev1.Pod{
				readyPod("a", "v1", "decode"), readyPod("b", "v1", "decode"), readyPod("c", "v1", "decode"),
				readyPod("d", "v2", "decode"),
			},
			want: map[string]float64{"v1": 0.75, "v2": 0.25},
		},
		{
			name:      "waived_share_role_weights_by_dominant_role",
			mode:      GatingModeMaxRole,
			shareRole: "prefill",
			roles:     threeRoles,
			statuses:  []dsStatus{{desired: map[string]any{"encode": 1, "prefill": 0, "decode": 4}}},
			// Dominant role decode gives 3:1; sum gives 4:2.
			pods: []*corev1.Pod{
				readyPod("v1-encode", "v1", "encode"),
				readyPod("a", "v1", "decode"), readyPod("b", "v1", "decode"), readyPod("c", "v1", "decode"),
				readyPod("v2-encode", "v2", "encode"), readyPod("d", "v2", "decode"),
			},
			want: map[string]float64{"v1": 0.75, "v2": 0.25},
		},
		{
			name:     "desired_zero_with_ready_pod_in_incomplete_revision",
			statuses: []dsStatus{desired(0, 1)},
			pods:     []*corev1.Pod{readyPod("v1-prefill", "v1", "prefill"), readyPod("v2-decode", "v2", "decode")},
			want:     map[string]float64{"v2": 1},
		},
		{
			name:  "two_sets_both_at_zero",
			scope: testRoleLabel,
			statuses: []dsStatus{
				desired(0, 1),
				{set: "set-b", desired: map[string]any{"prefill": 0, "decode": 1}},
			},
			pods: twoSets,
			want: map[string]float64{"v1": 1},
		},
		{
			name:  "warming_set_next_to_zero_set",
			scope: testRoleLabel,
			statuses: []dsStatus{
				desired(0, 1),
				{set: "set-b", desired: map[string]any{"prefill": 1, "decode": 1}},
			},
			pods: twoSets,
			want: map[string]float64{"v1": 1},
		},
		{
			name:     "zero_role_and_warming_role",
			roles:    threeRoles,
			statuses: []dsStatus{{desired: map[string]any{"encode": 1, "prefill": 0, "decode": 1}}},
			pods:     decodeOnly,
			want:     map[string]float64{"v1": 1},
		},
		{
			name:     "desired_zero_while_pods_drain_keeps_complete_revision",
			statuses: []dsStatus{desired(0, 2)},
			pods:     oldAndNew,
			want:     map[string]float64{"v1": 1},
		},
		{
			name:     "draining_role_stays_required_beside_gone_zero_role",
			roles:    threeRoles,
			statuses: []dsStatus{{desired: map[string]any{"encode": 0, "prefill": 0, "decode": 2}}},
			pods:     oldAndNew,
			want:     map[string]float64{"v1": 1},
		},
		{
			name:     "draining_role_stays_required_beside_warming_role",
			roles:    threeRoles,
			statuses: []dsStatus{{desired: map[string]any{"encode": 1, "prefill": 0, "decode": 2}}},
			pods:     oldAndNew,
			want:     map[string]float64{"v1": 1},
		},
		{
			name:     "warming_role_gates_beside_zero_role",
			roles:    threeRoles,
			statuses: []dsStatus{{desired: map[string]any{"encode": 0, "prefill": 1, "decode": 2}}},
			pods:     oldAndNew,
			want:     map[string]float64{"v1": 1},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			config := waiverConfig(test.mode, test.scope, test.roles)
			config.RevisionGating.ShareRole = test.shareRole
			screener := newTestScreener(config)
			seedPods(t, screener, test.pods...)
			applyStatuses(t, screener, test.statuses...)

			if got := screener.distributionSnapshot().shares; !maps.Equal(got, test.want) {
				t.Fatalf("shares = %v, want %v", got, test.want)
			}
			got := screenCandidates(t, screener, &fwksched.InferenceRequest{Headers: map[string]string{}}, decodeCandidates(test.pods))
			if len(got) != 1 || test.want[got[0].GetMetadata().Labels[testRevLabel]] == 0 {
				t.Fatalf("want one endpoint of %v, got %v", test.want, got)
			}
		})
	}
}

// Shares are asserted after each step of a prefill scale from 0 to 1.
func TestScreenerWaiverZeroToOne(t *testing.T) {
	tests := []struct {
		name    string
		pods    []*corev1.Pod
		atZero  map[string]float64
		warming map[string]float64
		arrives *corev1.Pod
		ready   map[string]float64
	}{
		{
			name:    "no_other_revision_stays_optional",
			pods:    []*corev1.Pod{notReadyPod("v1-prefill", "v1", "prefill"), readyPod("v1-decode", "v1", "decode")},
			atZero:  map[string]float64{"v1": 1},
			warming: map[string]float64{"v1": 1},
			arrives: readyPod("v1-prefill", "v1", "prefill"),
			ready:   map[string]float64{"v1": 1},
		},
		{
			name: "first_ready_pod_takes_all_traffic",
			pods: []*corev1.Pod{
				readyPod("a", "v1", "decode"), readyPod("b", "v1", "decode"), readyPod("c", "v1", "decode"),
				readyPod("d", "v2", "decode"),
			},
			atZero:  map[string]float64{"v1": 0.75, "v2": 0.25},
			warming: map[string]float64{"v1": 0.75, "v2": 0.25},
			arrives: readyPod("v2-prefill", "v2", "prefill"),
			ready:   map[string]float64{"v2": 1},
		},
		{
			name: "during_rollout_stays_on_old_revision",
			pods: []*corev1.Pod{
				readyPod("v1-prefill", "v1", "prefill"),
				readyPod("v1-decode", "v1", "decode"),
				readyPod("v2-decode", "v2", "decode"),
				notReadyPod("v2-prefill", "v2", "prefill"),
			},
			atZero:  map[string]float64{"v1": 1},
			warming: map[string]float64{"v1": 1},
			arrives: readyPod("v2-prefill", "v2", "prefill"),
			ready:   map[string]float64{"v1": 0.5, "v2": 0.5},
		},
		{
			name:    "stale_zero_would_serve_an_incomplete_revision",
			pods:    []*corev1.Pod{readyPod("v1-prefill", "v1", "prefill"), readyPod("v2-decode", "v2", "decode")},
			atZero:  map[string]float64{"v2": 1},
			warming: map[string]float64{},
			arrives: readyPod("v2-prefill", "v2", "prefill"),
			ready:   map[string]float64{"v2": 1},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			screener := newTestScreener(waiverConfig("", "", nil))
			seedPods(t, screener, test.pods...)

			applyStatuses(t, screener, desired(0, 1))
			if got := screener.distributionSnapshot().shares; !maps.Equal(got, test.atZero) {
				t.Fatalf("at 0: shares = %v, want %v", got, test.atZero)
			}
			applyStatuses(t, screener, desired(1, 1))
			if got := screener.distributionSnapshot().shares; !maps.Equal(got, test.warming) {
				t.Fatalf("warming: shares = %v, want %v", got, test.warming)
			}
			seedPods(t, screener, test.arrives)
			if got := screener.distributionSnapshot().shares; !maps.Equal(got, test.ready) {
				t.Fatalf("ready: shares = %v, want %v", got, test.ready)
			}
			if got := screener.distributionSnapshot().waivedRoles; len(got) != 0 {
				t.Fatalf("ready: waived roles = %v, want none", got)
			}
		})
	}
}

func TestScreenerWaiverFailsClosed(t *testing.T) {
	decodeOnly := []*corev1.Pod{readyPod("v1-decode", "v1", "decode")}
	twoSets := []*corev1.Pod{readyPod("v1-decode", "v1", "decode"), inSet(readyPod("b-decode", "v1", "decode"), "set-b")}
	tests := []struct {
		name     string
		mode     GatingMode
		scope    string
		waiveOff bool
		statuses []dsStatus
		pods     []*corev1.Pod
	}{
		{name: "option_off", waiveOff: true, statuses: []dsStatus{desired(0, 1)}, pods: decodeOnly},
		{name: "all_roles_zero", statuses: []dsStatus{desired(0, 0)}, pods: decodeOnly},
		{name: "all_roles_zero_max_role", mode: GatingModeMaxRole, statuses: []dsStatus{desired(0, 0)}, pods: decodeOnly},
		{name: "no_set_seen", pods: decodeOnly},
		{name: "role_status_missing", statuses: []dsStatus{{desired: map[string]any{"decode": 1}}}, pods: decodeOnly},
		{name: "desired_unset", statuses: []dsStatus{desired(nil, 1)}, pods: decodeOnly},
		{
			name:     "set_deleted",
			statuses: []dsStatus{desired(0, 1), {eventType: fwkdl.EventDelete, desired: map[string]any{"prefill": 0, "decode": 1}}},
			pods:     decodeOnly,
		},
		{
			name:     "other_set_at_zero",
			statuses: []dsStatus{{set: "other-set", desired: map[string]any{"prefill": 0}}},
			pods:     decodeOnly,
		},
		{
			name:     "same_name_in_other_namespace_at_zero",
			statuses: []dsStatus{{namespace: "other", desired: map[string]any{"prefill": 0}}},
			pods:     decodeOnly,
		},
		{
			name:     "pod_without_set_label",
			scope:    testRoleLabel,
			statuses: []dsStatus{desired(0, 1)},
			pods:     []*corev1.Pod{readyPod("v1-decode", "v1", "decode"), inSet(readyPod("v2-decode", "v2", "decode"), "")},
		},
		{
			name:     "second_set_unknown",
			scope:    testRoleLabel,
			statuses: []dsStatus{desired(1, 1)},
			pods:     twoSets,
		},
		{
			name:     "other_set_has_only_not_ready_pods",
			scope:    testRoleLabel,
			statuses: []dsStatus{desired(0, 1)},
			pods: []*corev1.Pod{
				readyPod("v1-decode", "v1", "decode"),
				inSet(notReadyPod("b-decode", "v2", "decode"), "set-b"),
			},
		},
		{
			name:     "negative_count_after_zero",
			statuses: []dsStatus{desired(0, 1), desired(-1, 1)},
			pods:     decodeOnly,
		},
		{
			name:     "warming_roles_are_ready_in_different_revisions",
			statuses: []dsStatus{desired(1, 1)},
			pods:     []*corev1.Pod{readyPod("v1-prefill", "v1", "prefill"), readyPod("v2-decode", "v2", "decode")},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			config := waiverConfig(test.mode, test.scope, nil)
			config.RevisionGating.WaiveScaledToZero = !test.waiveOff
			screener := newTestScreener(config)
			seedPods(t, screener, test.pods...)
			applyStatuses(t, screener, test.statuses...)

			got := screenCandidates(t, screener, &fwksched.InferenceRequest{Headers: map[string]string{}}, decodeCandidates(test.pods))
			if len(got) != 0 {
				t.Fatalf("want the request gated, got %v", got)
			}
		})
	}
}

func TestScreenerWaiverRestoresRole(t *testing.T) {
	logged := []string{}
	ctx := log.IntoContext(context.Background(), funcr.New(func(_, args string) {
		logged = append(logged, args)
	}, funcr.Options{}))
	config := waiverConfig("", "", nil)
	screener := newTestScreener(config)
	screener.handle = fwkplugin.NewEppHandle(ctx, nil)

	// Set first, then Pods.
	handler := &disaggregatedSetNotificationHandler{screener: screener}
	if err := handler.Extract(ctx, desired(0, 1).event()); err != nil {
		t.Fatalf("Extract: %v", err)
	}
	seedPods(t, screener, readyPod("v1-decode", "v1", "decode"))
	seedPods(t, screener, readyPod("v1-decode-2", "v1", "decode"))
	if got := screener.distributionSnapshot().shares; got["v1"] != 1 {
		t.Fatalf("want v1 served while prefill is waived, shares = %v", got)
	}
	missingLogs := screenCountingMissingRoleLogs(t, screener, []fwksched.Endpoint{decodeEndpoint("v1-d", "v1")})
	if missingLogs != 0 {
		t.Fatalf("a waived role must not be reported missing, got %d logs", missingLogs)
	}

	unreadable := desired(0, 1).event()
	unreadable.Object.Object["status"] = map[string]any{"roleStatuses": "not-a-list"}
	if err := handler.Extract(ctx, unreadable); err != nil {
		t.Fatalf("an unreadable status must not be retried: %v", err)
	}
	if err := handler.Extract(t.Context(), fwkdl.NotificationEvent{}); err != nil {
		t.Fatalf("an event without an object: %v", err)
	}
	if got := screener.distributionSnapshot().shares; len(got) != 0 {
		t.Fatalf("want prefill required after an unreadable status, shares = %v", got)
	}

	want := []string{
		`"level"=0 "msg"="Changed the required roles waived from revision coverage" "plugin"="test-screener" "waivedRoles"=["prefill"] "requiredRoles"=["prefill" "decode"]`,
		`"msg"="Unreadable status.roleStatuses; keeping every role required" "error"=".status.roleStatuses accessor error: not-a-list is of the type string, expected []interface{}" "disaggregatedSet"={"name"="my-set" "namespace"="default"}`,
		`"level"=0 "msg"="Changed the required roles waived from revision coverage" "plugin"="test-screener" "waivedRoles"=[] "requiredRoles"=["prefill" "decode"]`,
	}
	if !slices.Equal(logged, want) {
		t.Fatalf("logs = %q, want %q", logged, want)
	}
}

func TestScreenerWaiverRegistersSources(t *testing.T) {
	tests := []struct {
		name  string
		waive bool
		want  []schema.GroupVersionKind
	}{
		{name: "off", want: []schema.GroupVersionKind{{Version: "v1", Kind: "Pod"}}},
		{name: "on", waive: true, want: []schema.GroupVersionKind{
			{Version: "v1", Kind: "Pod"},
			{Group: "disaggregatedset.x-k8s.io", Version: "v1", Kind: "DisaggregatedSet"},
		}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			config := validConfig()
			config.RevisionGating.WaiveScaledToZero = test.waive
			registrar := &captureRegistrar{}
			if err := newTestScreener(config).RegisterDependencies(registrar); err != nil {
				t.Fatalf("RegisterDependencies: %v", err)
			}
			got := make([]schema.GroupVersionKind, 0, len(registrar.registrations))
			for _, registration := range registrar.registrations {
				gvk := registration.DefaultSource.(fwkdl.NotificationSource).GVK()
				if extractor := registration.Extractor.(fwkdl.NotificationExtractor).GVK(); extractor != gvk {
					t.Fatalf("extractor GVK %v does not match source GVK %v", extractor, gvk)
				}
				got = append(got, gvk)
			}
			if !slices.Equal(got, test.want) {
				t.Fatalf("sources = %v, want %v", got, test.want)
			}
		})
	}
}

func TestScreenerWaiverWatchIsNamespaced(t *testing.T) {
	t.Setenv("NAMESPACE", "pool-ns")
	registrar := &captureRegistrar{}
	if err := newTestScreener(waiverConfig("", "", nil)).RegisterDependencies(registrar); err != nil {
		t.Fatalf("RegisterDependencies: %v", err)
	}
	scope := registrar.registrations[1].DefaultSource.(fwkdl.ScopableNotificationSource).WatchScope()
	if scope == nil || scope.Namespace != "pool-ns" {
		t.Fatalf("watch scope = %#v, want namespace pool-ns", scope)
	}
}

func TestValidateRejectsWaiveScaledToZeroWhenDisabled(t *testing.T) {
	config := waiverConfig(GatingModeDisabled, "", nil)
	if err := config.Validate(); err == nil {
		t.Fatal("want an error for waiveScaledToZero with mode disabled")
	}
}
