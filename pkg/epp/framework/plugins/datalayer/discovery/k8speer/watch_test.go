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
	"sync"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

func readyPod(name, ip string, lbls map[string]string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "ns", Labels: lbls},
		Status:     corev1.PodStatus{PodIP: ip, Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}},
	}
}

// TestWatchPods: without a controller manager the plugin still learns its peers from its own Pod watch.
func TestWatchPods(t *testing.T) {
	sel, _ := labels.Parse("app=hub")
	p := &Plugin{typedName: fwkplugin.TypedName{Type: PluginType, Name: "peers"}, selector: sel, port: "9005",
		namespace: "ns", selfAddress: "10.0.0.1", events: make(chan peerEvent), ready: make(chan struct{})}
	client := fake.NewSimpleClientset(
		readyPod("self", "10.0.0.1", map[string]string{"app": "hub"}),
		readyPod("peer", "10.0.0.2", map[string]string{"app": "hub"}),
		readyPod("other", "10.0.0.3", map[string]string{"app": "other"}),
	)
	// The fake clientset does not replay events missed between the informer's List and Watch:
	// signal when the watch is open, so the delete below happens after it.
	watching := make(chan struct{})
	var once sync.Once
	client.PrependWatchReactor("pods", func(action k8stesting.Action) (bool, watch.Interface, error) {
		w, err := client.Tracker().Watch(action.GetResource(), action.GetNamespace())
		once.Do(func() { close(watching) })
		return true, w, err
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() { _ = p.watchPods(ctx, client) }()

	seen := map[string]peerEvent{}
	deadline := time.After(5 * time.Second)
	for len(seen) < 2 {
		select {
		case ev := <-p.events:
			seen[eventName(ev)] = ev
		case <-deadline:
			t.Fatalf("events %v", seen)
		}
	}
	if ev, ok := seen["peer"]; !ok || ev.kind != fwkdl.EventAddOrUpdate || ev.peer.Address != "10.0.0.2" || ev.peer.Port != "9005" {
		t.Fatalf("peer not added: %+v", seen)
	}
	if ev, ok := seen["self"]; !ok || ev.kind != fwkdl.EventDelete {
		t.Fatalf("self must not be a peer: %+v", seen)
	}
	if _, ok := seen["other"]; ok {
		t.Fatalf("a Pod outside the selector reached the plugin")
	}

	<-watching
	if err := client.CoreV1().Pods("ns").Delete(ctx, "peer", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	select {
	case ev := <-p.events:
		if ev.kind != fwkdl.EventDelete || eventName(ev) != "peer" {
			t.Fatalf("want peer delete, got %+v", ev)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no delete event")
	}
}

func eventName(ev peerEvent) string {
	if ev.peer != nil {
		return ev.peer.ID.Name
	}
	return ev.id.Name
}
