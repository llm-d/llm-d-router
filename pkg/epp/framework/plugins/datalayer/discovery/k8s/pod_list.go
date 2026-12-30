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

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// podListFromUnstructured lists Pods as unstructured objects and converts
// them to a corev1.PodList. The manager cache keeps a separate informer per
// object form. This plugin watches Pods through its Pod notification source,
// which the framework delivers as unstructured objects
// (fwkdl.NotificationEvent.Object), so the pool resync in Store.PoolSet lists
// them in that form too: reading the cache this way reuses the notification
// informer instead of starting a second, typed Pod informer. Other reads pass
// through.
type podListFromUnstructured struct {
	client.Reader
}

// List serves a *corev1.PodList from an unstructured Pod list read with the
// same options, and passes every other list through.
func (r podListFromUnstructured) List(ctx context.Context, list client.ObjectList, opts ...client.ListOption) error {
	podList, ok := list.(*corev1.PodList)
	if !ok {
		return r.Reader.List(ctx, list, opts...)
	}
	u := &unstructured.UnstructuredList{}
	u.SetGroupVersionKind(corev1.SchemeGroupVersion.WithKind("PodList"))
	if err := r.Reader.List(ctx, u, opts...); err != nil {
		return err
	}
	return runtime.DefaultUnstructuredConverter.FromUnstructured(u.UnstructuredContent(), podList)
}
