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

package datalayer

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/rest"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/config"
	"sigs.k8s.io/controller-runtime/pkg/manager"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	extractormocks "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/mocks"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

// capturingManager records the runnables registered with Add instead of
// running them.
type capturingManager struct {
	manager.Manager
	added []manager.Runnable
}

func (m *capturingManager) Add(r manager.Runnable) error {
	m.added = append(m.added, r)
	return nil
}

func newCapturingManager(t *testing.T) *capturingManager {
	t.Helper()
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		t.Fatalf("add clientgo scheme: %v", err)
	}
	// The manager builds its cache and client lazily and is never started, so
	// nothing connects to this address.
	mgr, err := manager.New(&rest.Config{Host: "http://127.0.0.1:1"}, manager.Options{
		Scheme:     scheme,
		Metrics:    metricsserver.Options{BindAddress: "0"},
		Controller: config.Controller{SkipNameValidation: ptr.To(true)},
	})
	if err != nil {
		t.Fatalf("manager.New: %v", err)
	}
	return &capturingManager{Manager: mgr}
}

func TestRuntimeStartNotificationLeaderElection(t *testing.T) {
	podGVK := schema.GroupVersionKind{Version: "v1", Kind: "Pod"}
	for _, runOnNonLeaders := range []bool{false, true} {
		t.Run(fmt.Sprintf("run_on_non_leaders_%v", runOnNonLeaders), func(t *testing.T) {
			r := NewRuntime(time.Second)
			if err := r.Register(fwkdl.PendingRegistration{
				Owner:      fwkplugin.TypedName{Type: "test", Name: "test"},
				SourceType: sourcenotifications.NotificationSourceType,
				Extractor:  extractormocks.NewNotificationExtractor("pods").WithGVK(podGVK),
				DefaultSource: sourcenotifications.NewK8sNotificationSource(
					sourcenotifications.NotificationSourceType, "pods", podGVK),
			}); err != nil {
				t.Fatalf("Register: %v", err)
			}
			if err := r.Configure(nil, logr.Discard()); err != nil {
				t.Fatalf("Configure: %v", err)
			}
			r.RunNotificationsOnNonLeaders(runOnNonLeaders)

			mgr := newCapturingManager(t)
			if err := r.Start(context.Background(), mgr); err != nil {
				t.Fatalf("Start: %v", err)
			}
			if len(mgr.added) != 1 {
				t.Fatalf("expected 1 runnable registered, got %d", len(mgr.added))
			}
			ler, ok := mgr.added[0].(manager.LeaderElectionRunnable)
			if !ok {
				t.Fatal("registered runnable is not a LeaderElectionRunnable")
			}
			if got, want := ler.NeedLeaderElection(), !runOnNonLeaders; got != want {
				t.Errorf("NeedLeaderElection() = %v, want %v", got, want)
			}
		})
	}
}
