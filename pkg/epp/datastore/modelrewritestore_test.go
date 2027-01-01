/*
Copyright 2025 The llm-d Authors.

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

package datastore

import (
	"fmt"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/apix/v1alpha2"
)

func TestModelRewriteStore(t *testing.T) {
	now := time.Now()
	oneMinuteAgo := now.Add(-1 * time.Minute)

	// Define common rules with generic names
	ruleModel1V1 := v1alpha2.InferenceModelRewriteRule{
		Matches: []v1alpha2.Match{{Model: &v1alpha2.ModelMatch{Value: "model1"}}},
		Targets: []v1alpha2.TargetModel{{ModelRewrite: "model1-v1"}},
	}
	ruleModel1V2 := v1alpha2.InferenceModelRewriteRule{
		Matches: []v1alpha2.Match{{Model: &v1alpha2.ModelMatch{Value: "model1"}}},
		Targets: []v1alpha2.TargetModel{{ModelRewrite: "model1-v2"}},
	}
	ruleGeneric := v1alpha2.InferenceModelRewriteRule{
		Targets: []v1alpha2.TargetModel{{ModelRewrite: "generic-fallback"}},
	}

	// Define rewrite objects using plain structs
	rewriteOld := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{Name: "rewrite-old", Namespace: "default", CreationTimestamp: metav1.NewTime(oneMinuteAgo)},
		Spec:       v1alpha2.InferenceModelRewriteSpec{Rules: []v1alpha2.InferenceModelRewriteRule{ruleModel1V1}},
	}
	rewriteNew := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{Name: "rewrite-new", Namespace: "default", CreationTimestamp: metav1.NewTime(now)},
		Spec:       v1alpha2.InferenceModelRewriteSpec{Rules: []v1alpha2.InferenceModelRewriteRule{ruleModel1V2}},
	}
	rewriteGenericOld := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{Name: "rewrite-generic-old", Namespace: "default", CreationTimestamp: metav1.NewTime(oneMinuteAgo)},
		Spec:       v1alpha2.InferenceModelRewriteSpec{Rules: []v1alpha2.InferenceModelRewriteRule{ruleGeneric}},
	}
	rewriteGenericNew := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{Name: "rewrite-generic-new", Namespace: "default", CreationTimestamp: metav1.NewTime(now)},
		Spec:       v1alpha2.InferenceModelRewriteSpec{Rules: []v1alpha2.InferenceModelRewriteRule{{Targets: []v1alpha2.TargetModel{{ModelRewrite: "new-generic"}}}}},
	}
	rewriteUpdated := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{Name: "rewrite-old", Namespace: "default", CreationTimestamp: metav1.NewTime(now)}, // Same name as rewriteOld
		Spec:       v1alpha2.InferenceModelRewriteSpec{Rules: []v1alpha2.InferenceModelRewriteRule{ruleModel1V2}},
	}

	// rewriteTieA and rewriteTieB share a creation timestamp and match the same requests.
	rewriteTieA := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{Name: "rewrite-tie-a", Namespace: "default", CreationTimestamp: metav1.NewTime(now)},
		Spec:       v1alpha2.InferenceModelRewriteSpec{Rules: []v1alpha2.InferenceModelRewriteRule{ruleModel1V1, ruleGeneric}},
	}
	rewriteTieB := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{Name: "rewrite-tie-b", Namespace: "default", CreationTimestamp: metav1.NewTime(now)},
		Spec:       v1alpha2.InferenceModelRewriteSpec{Rules: []v1alpha2.InferenceModelRewriteRule{ruleModel1V2, {Targets: []v1alpha2.TargetModel{{ModelRewrite: "tie-b-generic"}}}}},
	}

	tests := []struct {
		name         string
		initialState []*v1alpha2.InferenceModelRewrite
		op           func(store *modelRewriteStore)
		modelToGet   string
		wantRule     *v1alpha2.InferenceModelRewriteRule
		wantName     string
		wantGetAll   []*v1alpha2.InferenceModelRewrite
	}{
		{
			name:         "Simple exact match",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteOld},
			modelToGet:   "model1",
			wantRule:     &ruleModel1V1,
			wantName:     rewriteOld.Name,
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteOld},
		},
		{
			name:         "Simple generic match",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteGenericOld},
			modelToGet:   "model2", // A different model to test generic fallback
			wantRule:     &ruleGeneric,
			wantName:     rewriteGenericOld.Name,
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteGenericOld},
		},
		{
			name:         "No match",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteOld},
			modelToGet:   "model2",
			wantRule:     nil,
			wantName:     "",
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteOld},
		},
		{
			name:         "Precedence: Exact match wins over generic",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteOld, rewriteGenericOld},
			modelToGet:   "model1",
			wantRule:     &ruleModel1V1,
			wantName:     rewriteOld.Name,
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteOld, rewriteGenericOld},
		},
		{
			name:         "Precedence: Fallback to generic when no exact match",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteOld, rewriteGenericOld},
			modelToGet:   "model2",
			wantRule:     &ruleGeneric,
			wantName:     rewriteGenericOld.Name,
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteOld, rewriteGenericOld},
		},
		{
			name:         "Precedence: Oldest exact match wins",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteNew, rewriteOld},
			modelToGet:   "model1",
			wantRule:     &ruleModel1V1,
			wantName:     rewriteOld.Name,
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteNew, rewriteOld},
		},
		{
			name:         "Precedence: Oldest generic match wins",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteGenericNew, rewriteGenericOld},
			modelToGet:   "any-model",
			wantRule:     &ruleGeneric,
			wantName:     rewriteGenericOld.Name,
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteGenericNew, rewriteGenericOld},
		},
		{
			name:         "same_timestamp_exact_in_reverse_name_order",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteTieB, rewriteTieA},
			modelToGet:   "model1",
			wantRule:     &ruleModel1V1,
			wantName:     rewriteTieA.Name,
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteTieA, rewriteTieB},
		},
		{
			name:         "same_timestamp_exact_then_winner_set_again",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteTieA, rewriteTieB, rewriteTieA},
			modelToGet:   "model1",
			wantRule:     &ruleModel1V1,
			wantName:     rewriteTieA.Name,
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteTieA, rewriteTieB},
		},
		{
			name:         "same_timestamp_generic_in_reverse_name_order",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteTieB, rewriteTieA},
			modelToGet:   "model2",
			wantRule:     &ruleGeneric,
			wantName:     rewriteTieA.Name,
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteTieA, rewriteTieB},
		},
		{
			name:         "same_timestamp_generic_then_winner_set_again",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteTieA, rewriteTieB, rewriteTieA},
			modelToGet:   "model2",
			wantRule:     &ruleGeneric,
			wantName:     rewriteTieA.Name,
			wantGetAll:   []*v1alpha2.InferenceModelRewrite{rewriteTieA, rewriteTieB},
		},
		{
			name:         "Delete: successfully deletes a rewrite",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteOld, rewriteGenericOld},
			op: func(store *modelRewriteStore) {
				store.delete(types.NamespacedName{Namespace: rewriteOld.Namespace, Name: rewriteOld.Name})
			},
			modelToGet: "model1",
			wantRule:   &ruleGeneric, // Falls back to generic
			wantName:   rewriteGenericOld.Name,
			wantGetAll: []*v1alpha2.InferenceModelRewrite{rewriteGenericOld},
		},
		{
			name:         "Delete: non-existent rewrite does nothing",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteOld},
			op: func(store *modelRewriteStore) {
				store.delete(types.NamespacedName{Name: "non-existent", Namespace: "default"})
			},
			modelToGet: "model1",
			wantRule:   &ruleModel1V1,
			wantName:   rewriteOld.Name,
			wantGetAll: []*v1alpha2.InferenceModelRewrite{rewriteOld},
		},
		{
			name:         "Update: Setting a rewrite with the same name replaces the old one",
			initialState: []*v1alpha2.InferenceModelRewrite{rewriteOld},
			op: func(store *modelRewriteStore) {
				store.set(rewriteUpdated)
			},
			modelToGet: "model1",
			wantRule:   &ruleModel1V2,
			wantName:   rewriteUpdated.Name,
			wantGetAll: []*v1alpha2.InferenceModelRewrite{rewriteUpdated},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			store := newModelRewriteStore()
			for _, r := range tc.initialState {
				store.set(r)
			}

			if tc.op != nil {
				tc.op(store)
			}

			gotRule, gotName := store.getRule(tc.modelToGet)
			if diff := cmp.Diff(tc.wantRule, gotRule); diff != "" {
				t.Errorf("GetRule() mismatch (-want +got):\n%s", diff)
			}
			if gotName != tc.wantName {
				t.Errorf("GetRule() returned incorrect name: got %s, want %s", gotName, tc.wantName)
			}

			if tc.wantGetAll != nil {
				gotAll := store.getAll()
				if diff := cmp.Diff(tc.wantGetAll, gotAll, cmpopts.SortSlices(func(a, b *v1alpha2.InferenceModelRewrite) bool {
					return a.Name < b.Name
				})); diff != "" {
					t.Errorf("GetAll() mismatch (-want +got):\n%s", diff)
				}
			}
		})
	}
}

func TestConfiguredModelNames(t *testing.T) {
	rewrite := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{Name: "rewrite", Namespace: "default"},
		Spec: v1alpha2.InferenceModelRewriteSpec{Rules: []v1alpha2.InferenceModelRewriteRule{
			{
				Matches: []v1alpha2.Match{{Model: &v1alpha2.ModelMatch{Value: "model1"}}},
				Targets: []v1alpha2.TargetModel{{ModelRewrite: "model1-v1"}, {ModelRewrite: "model1-v2"}},
			},
			{
				// Generic rule: no exact-match source to enumerate, target only.
				Targets: []v1alpha2.TargetModel{{ModelRewrite: "generic-fallback"}},
			},
			{
				// Duplicate names collapse.
				Matches: []v1alpha2.Match{{Model: &v1alpha2.ModelMatch{Value: "model1"}}},
				Targets: []v1alpha2.TargetModel{{ModelRewrite: "model1-v2"}},
			},
		}},
	}

	got := configuredModelNames(rewrite)
	want := []string{"generic-fallback", "model1", "model1-v1", "model1-v2"}
	if diff := cmp.Diff(want, got, cmpopts.SortSlices(func(a, b string) bool { return a < b })); diff != "" {
		t.Errorf("configuredModelNames() mismatch (-want +got):\n%s", diff)
	}
}

// The rule lists hold more than 12 entries because sort.Slice keeps equal
// elements in order only for shorter slices.
func TestModelRewriteStoreKeepsRuleListOrder(t *testing.T) {
	now := time.Now()
	newer := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{Name: "newer", Namespace: "default", CreationTimestamp: metav1.NewTime(now)},
		Spec: v1alpha2.InferenceModelRewriteSpec{Rules: []v1alpha2.InferenceModelRewriteRule{
			{
				Matches: []v1alpha2.Match{{Model: &v1alpha2.ModelMatch{Value: "model1"}}},
				Targets: []v1alpha2.TargetModel{{ModelRewrite: "newer-exact"}},
			},
			{Targets: []v1alpha2.TargetModel{{ModelRewrite: "newer-generic"}}},
		}},
	}
	older := &v1alpha2.InferenceModelRewrite{
		ObjectMeta: metav1.ObjectMeta{Name: "older", Namespace: "default", CreationTimestamp: metav1.NewTime(now.Add(-time.Minute))},
	}
	const rulesPerKind = 20
	for i := range rulesPerKind {
		older.Spec.Rules = append(older.Spec.Rules, v1alpha2.InferenceModelRewriteRule{
			Matches: []v1alpha2.Match{{Model: &v1alpha2.ModelMatch{Value: "model1"}}},
			Targets: []v1alpha2.TargetModel{{ModelRewrite: fmt.Sprintf("older-exact-%d", i)}},
		})
	}
	for i := range rulesPerKind {
		older.Spec.Rules = append(older.Spec.Rules, v1alpha2.InferenceModelRewriteRule{
			Targets: []v1alpha2.TargetModel{{ModelRewrite: fmt.Sprintf("older-generic-%d", i)}},
		})
	}

	store := newModelRewriteStore()
	store.set(newer)
	store.set(older)

	gotRule, gotName := store.getRule("model1")
	if diff := cmp.Diff(&older.Spec.Rules[0], gotRule); diff != "" {
		t.Errorf("getRule(exact) mismatch (-want +got):\n%s", diff)
	}
	if gotName != older.Name {
		t.Errorf("getRule(exact) returned name %q, want %q", gotName, older.Name)
	}

	gotRule, gotName = store.getRule("model2")
	if diff := cmp.Diff(&older.Spec.Rules[rulesPerKind], gotRule); diff != "" {
		t.Errorf("getRule(generic) mismatch (-want +got):\n%s", diff)
	}
	if gotName != older.Name {
		t.Errorf("getRule(generic) returned name %q, want %q", gotName, older.Name)
	}
}
