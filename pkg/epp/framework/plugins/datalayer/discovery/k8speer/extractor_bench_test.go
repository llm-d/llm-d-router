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
	"encoding/json"
	"fmt"
	"testing"

	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/statesync"
)

// BenchmarkPodEventToPeerStore measures one Pod notification on the plugin's
// execution path: Extract converts and filters the Pod, hands the event to
// Start, and Start applies it to the peer store. Matching Pods are upserts,
// non-matching Pods in the namespace are deletes, and Pods in another
// namespace return before the handoff.
func BenchmarkPodEventToPeerStore(b *testing.B) {
	cases := []struct {
		name      string
		namespace string
		labels    map[string]string
		ready     bool
	}{
		{name: "upsert", namespace: "ns", labels: map[string]string{"app": "epp"}, ready: true},
		{name: "filtered", namespace: "ns", labels: map[string]string{"app": "other"}, ready: true},
		{name: "other-namespace", namespace: "other-ns", labels: map[string]string{"app": "epp"}, ready: true},
	}
	for _, tc := range cases {
		for _, peers := range []int{16, 256} {
			b.Run(fmt.Sprintf("%s/peers=%d", tc.name, peers), func(b *testing.B) {
				b.Setenv("NAMESPACE", "ns")
				b.Setenv("POD_IP", "10.0.0.1")
				plugin, err := Factory("peer-disc", fwkplugin.StrictDecoder(
					json.RawMessage(`{"selector":"app=epp","port":"9002","namespace":"ns"}`)), nil)
				if err != nil {
					b.Fatalf("Factory: %v", err)
				}
				peerPlugin := plugin.(*Plugin)
				var registrar testRegistrar
				if err := peerPlugin.RegisterDependencies(&registrar); err != nil {
					b.Fatalf("RegisterDependencies: %v", err)
				}
				extractor := registrar.registration.Extractor.(fwkdl.NotificationExtractor)

				objs := make([]*unstructured.Unstructured, peers)
				for i := range objs {
					pod := makePod(fmt.Sprintf("epp-%d", i), tc.namespace,
						fmt.Sprintf("10.0.%d.%d", i/250, i%250+2), tc.labels, tc.ready)
					m, err := runtime.DefaultUnstructuredConverter.ToUnstructured(pod)
					if err != nil {
						b.Fatalf("ToUnstructured: %v", err)
					}
					objs[i] = &unstructured.Unstructured{Object: m}
				}

				ctx, cancel := context.WithCancel(context.Background())
				store := statesync.NewMemoryPeerStore()
				done := make(chan error, 1)
				go func() { done <- peerPlugin.Start(ctx, fwkdl.NewPeerNotifier(store)) }()
				extractor.(fwkdl.InitialSyncNotificationExtractor).InitialSyncDone()
				<-peerPlugin.Ready()

				b.ReportAllocs()
				i := 0
				for b.Loop() {
					event := fwkdl.NotificationEvent{Type: fwkdl.EventAddOrUpdate, Object: objs[i%peers]}
					if err := extractor.Extract(ctx, event); err != nil {
						b.Fatalf("Extract: %v", err)
					}
					i++
				}
				b.StopTimer()
				cancel()
				if err := <-done; err != nil {
					b.Fatalf("Start: %v", err)
				}
			})
		}
	}
}
