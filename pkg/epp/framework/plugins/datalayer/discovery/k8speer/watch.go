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

package k8speer

import (
	"context"
	"fmt"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"
	"k8s.io/client-go/tools/cache"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// WatchPods lists and watches the peer Pods itself, filtered by the plugin's
// namespace and selector, and hands them to Start. It is for an EPP without a
// controller manager (file-discovery mode), where the datalayer Pod
// notification source never binds and the plugin would otherwise see no peers.
func (p *Plugin) WatchPods(ctx context.Context, cfg *rest.Config) error {
	client, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		return fmt.Errorf("%s: kubernetes client: %w", PluginType, err)
	}
	return p.watchPods(ctx, client)
}

func (p *Plugin) watchPods(ctx context.Context, client kubernetes.Interface) error {
	factory := informers.NewSharedInformerFactoryWithOptions(client, 0,
		informers.WithNamespace(p.namespace),
		informers.WithTweakListOptions(func(o *metav1.ListOptions) { o.LabelSelector = p.selector.String() }))
	informer := factory.Core().V1().Pods().Informer()
	if _, err := informer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc:    func(obj any) { p.podChanged(ctx, obj) },
		UpdateFunc: func(_, obj any) { p.podChanged(ctx, obj) },
		DeleteFunc: func(obj any) {
			if tomb, ok := obj.(cache.DeletedFinalStateUnknown); ok {
				obj = tomb.Obj
			}
			if pod, ok := obj.(*corev1.Pod); ok {
				_ = p.emit(ctx, peerEvent{kind: fwkdl.EventDelete, id: types.NamespacedName{Namespace: pod.Namespace, Name: pod.Name}})
			}
		},
	}); err != nil {
		return fmt.Errorf("%s: add Pod handler: %w", PluginType, err)
	}
	log.FromContext(ctx).Info("watching peer Pods without a controller manager", "plugin", p.typedName.Name,
		"namespace", p.namespace, "selector", p.selector.String())
	factory.Start(ctx.Done())
	<-ctx.Done()
	factory.Shutdown()
	return nil
}

func (p *Plugin) podChanged(ctx context.Context, obj any) {
	pod, ok := obj.(*corev1.Pod)
	if !ok {
		return
	}
	id := types.NamespacedName{Namespace: pod.Namespace, Name: pod.Name}
	if !p.acceptsPod(pod) {
		_ = p.emit(ctx, peerEvent{kind: fwkdl.EventDelete, id: id})
		return
	}
	_ = p.emit(ctx, peerEvent{kind: fwkdl.EventAddOrUpdate, peer: &fwkdl.PeerMetadata{ID: id, Address: pod.Status.PodIP, Port: p.port}})
}
