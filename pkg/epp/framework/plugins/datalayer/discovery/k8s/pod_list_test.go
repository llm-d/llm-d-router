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

package k8s

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// unstructuredOnlyReader stands in for the manager cache, holding Pods only
// in unstructured form, and records the list calls it gets.
type unstructuredOnlyReader struct {
	client.Reader
	pods  []unstructured.Unstructured
	lists []client.ObjectList
	opts  []client.ListOption
}

func (r *unstructuredOnlyReader) List(_ context.Context, list client.ObjectList, opts ...client.ListOption) error {
	r.lists = append(r.lists, list)
	r.opts = opts
	if u, ok := list.(*unstructured.UnstructuredList); ok {
		u.Items = r.pods
	}
	return nil
}

func TestPodListFromUnstructured(t *testing.T) {
	pod := func(name string) unstructured.Unstructured {
		u := unstructured.Unstructured{}
		u.SetAPIVersion("v1")
		u.SetKind("Pod")
		u.SetNamespace("default")
		u.SetName(name)
		u.SetLabels(map[string]string{"app": "model-server"})
		return u
	}
	inner := &unstructuredOnlyReader{pods: []unstructured.Unstructured{pod("pod-a"), pod("pod-b")}}
	reader := podListFromUnstructured{Reader: inner}
	selector := labels.SelectorFromSet(labels.Set{"app": "model-server"})
	listOpts := &client.ListOptions{Namespace: "default", LabelSelector: selector}

	pods := &corev1.PodList{}
	require.NoError(t, reader.List(context.Background(), pods, listOpts))
	require.Len(t, inner.lists, 1)
	u, ok := inner.lists[0].(*unstructured.UnstructuredList)
	require.True(t, ok, "Pods listed as %T, want an unstructured list", inner.lists[0])
	assert.Equal(t, corev1.SchemeGroupVersion.WithKind("PodList"), u.GroupVersionKind())
	assert.Equal(t, []client.ListOption{listOpts}, inner.opts, "list options were not passed through")
	require.Len(t, pods.Items, 2)
	assert.Equal(t, "pod-a", pods.Items[0].Name)
	assert.Equal(t, "model-server", pods.Items[1].Labels["app"])

	// Other lists pass through unchanged.
	services := &corev1.ServiceList{}
	require.NoError(t, reader.List(context.Background(), services))
	require.Len(t, inner.lists, 2)
	assert.Same(t, services, inner.lists[1])
}
