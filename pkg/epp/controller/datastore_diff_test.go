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

package controller

import (
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
)

var endpointPoolCmpOpts = []cmp.Option{
	cmp.Comparer(func(a, b labels.Selector) bool {
		if a == nil && b == nil {
			return true
		}
		if a == nil || b == nil {
			return false
		}
		return a.String() == b.String()
	}),
}

type diffStoreParams struct {
	wantPool       *datalayer.EndpointPool
	wantEndpoints  []string
	wantObjectives []*apixv1.InferenceObjective
}

func diffStore(store datastore.Datastore, params diffStoreParams) string {
	gotPool, _ := store.PoolGet()
	if diff := cmp.Diff(params.wantPool, gotPool, endpointPoolCmpOpts...); diff != "" {
		return "inferencePool:" + diff
	}

	// Default wantPods if not set because PodGetAll returns an empty slice when empty.
	if params.wantEndpoints == nil {
		params.wantEndpoints = []string{}
	}
	gotEndpoints := []string{}
	for _, em := range store.PodList(datastore.AllPodsPredicate) {
		gotEndpoints = append(gotEndpoints, em.GetMetadata().ID.Name)
	}
	if diff := cmp.Diff(params.wantEndpoints, gotEndpoints, cmpopts.SortSlices(func(a, b string) bool { return a < b })); diff != "" {
		return "endpoints:" + diff
	}

	// Default wantModels if not set because ModelGetAll returns an empty slice when empty.
	if params.wantObjectives == nil {
		params.wantObjectives = []*apixv1.InferenceObjective{}
	}

	if diff := cmp.Diff(params.wantObjectives, store.ObjectiveGetAll(), cmpopts.SortSlices(func(a, b *apixv1.InferenceObjective) bool {
		return a.Name < b.Name
	}),
		// The fake client stamps ResourceVersion on stored objects. It is
		// apiserver bookkeeping, not reconciled behavior.
		cmpopts.IgnoreFields(metav1.ObjectMeta{}, "ResourceVersion")); diff != "" {
		return "models:" + diff
	}
	return ""
}
