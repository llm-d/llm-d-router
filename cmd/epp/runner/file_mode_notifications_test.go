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

package runner

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	ctrl "sigs.k8s.io/controller-runtime"

	fwknet "github.com/llm-d/llm-d-router/test/framework/net"

	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

// fakePodAPI starts an API server that serves the discovery documents needed to map the Pod kind
// and hands every other request to pods. KUBECONFIG points at it for the rest of the test.
func fakePodAPI(t *testing.T, pods http.HandlerFunc) {
	t.Helper()
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch req.URL.Path {
		case "/api":
			_, _ = w.Write([]byte(`{"kind":"APIVersions","versions":["v1"]}`))
		case "/apis":
			_, _ = w.Write([]byte(`{"kind":"APIGroupList","groups":[]}`))
		case "/api/v1":
			_, _ = w.Write([]byte(`{"kind":"APIResourceList","groupVersion":"v1","resources":[{"name":"pods","namespaced":true,"kind":"Pod","verbs":["list","watch"]}]}`))
		default:
			pods(w, req)
		}
	}))
	t.Cleanup(api.Close)
	kubeconfig := filepath.Join(t.TempDir(), "kubeconfig")
	require.NoError(t, os.WriteFile(kubeconfig, []byte(`apiVersion: v1
kind: Config
clusters: [{name: c, cluster: {server: "`+api.URL+`"}}]
users: [{name: u, user: {token: t}}]
contexts: [{name: c, context: {cluster: c, user: u}}]
current-context: c
`), 0o600))
	t.Setenv("KUBECONFIG", kubeconfig)
}

func skipNameValidation(o *ctrl.Options) {
	skip := true
	o.Controller.SkipNameValidation = &skip
}

// fileModeOptions returns file-discovery options, with a Pod notification source when withPods is set.
func fileModeOptions(t *testing.T, withPods bool) *runserver.Options {
	t.Helper()
	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o644))

	opts := runserver.NewOptions()
	opts.MetricsPort = 0
	opts.SecureServing = false
	opts.PoolName = testPoolName
	opts.PoolNamespace = "pool-ns"
	opts.ConfigText = fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: file-discovery
  type: file-discovery
  parameters:
    path: %q
    watchFile: false
`, endpointsPath)
	if withPods {
		opts.ConfigText += `- name: pods
  type: k8s-notification-source
  parameters:
    version: v1
    kind: Pod
`
	}
	opts.ConfigText += `dataLayer:
  discovery:
    endpoints:
      pluginRef: file-discovery
`
	if withPods {
		opts.ConfigText += "  sources:\n  - pluginRef: pods\n"
	}
	return opts
}

// File mode binds notification sources to a manager of their own. The manager is never started,
// so the Pod API is never called.
func TestBindFileModeNotifications(t *testing.T) {
	fakePodAPI(t, http.NotFound)

	eng, err := engine.New(t.Context(), fileModeOptions(t, false).Config)
	require.NoError(t, err)
	mgr, err := bindFileModeNotifications(eng)
	require.NoError(t, err)
	assert.Nil(t, mgr, "no manager without notification sources")

	eng, err = engine.New(t.Context(), fileModeOptions(t, true).Config)
	require.NoError(t, err)
	mgr, err = bindFileModeNotifications(eng, skipNameValidation)
	require.NoError(t, err)
	require.NotNil(t, mgr)
	assert.ErrorContains(t, eng.Ready(), "has not processed its initial events")

	t.Setenv("KUBECONFIG", filepath.Join(t.TempDir(), "missing"))
	_, err = bindFileModeNotifications(eng)
	assert.ErrorContains(t, err, "notification sources need Kubernetes API access")
}

// runWithFileDiscovery starts the notification manager, which lists Pods in the pool namespace,
// and the health check serves only after that first list is processed.
func TestRunWithFileDiscovery_NotificationSources(t *testing.T) {
	const podsPath = "/api/v1/namespaces/pool-ns/pods"
	listed := make(chan struct{})
	var listedOnce atomic.Bool
	release := make(chan struct{})
	fakePodAPI(t, func(w http.ResponseWriter, req *http.Request) {
		if req.URL.Path != podsPath {
			t.Errorf("unexpected API request %s", req.URL.Path)
			http.NotFound(w, req)
			return
		}
		if req.URL.Query().Get("sendInitialEvents") == "true" {
			// Refuse a streaming list so the client falls back to a plain list.
			w.WriteHeader(http.StatusUnprocessableEntity)
			_, _ = w.Write([]byte(`{"kind":"Status","apiVersion":"v1","status":"Failure","reason":"Invalid","code":422}`))
			return
		}
		if req.URL.Query().Get("watch") == "true" {
			w.(http.Flusher).Flush()
			<-req.Context().Done()
			return
		}
		if listedOnce.CompareAndSwap(false, true) {
			close(listed)
		}
		select {
		case <-release:
		case <-req.Context().Done():
			return
		}
		_, _ = w.Write([]byte(`{"kind":"PodList","apiVersion":"v1","metadata":{"resourceVersion":"1"},"items":[]}`))
	})

	grpcListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = grpcListener.Close() })
	healthListener, err := fwknet.ReserveListener()
	require.NoError(t, err)
	t.Cleanup(func() { _ = healthListener.Close() })

	opts := fileModeOptions(t, true)

	r := NewRunner()
	r.grpcListener = grpcListener
	r.healthListener = healthListener
	r.notificationManagerOverrides = []func(*ctrl.Options){skipNameValidation}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	rawConfig, err := r.parseConfigurationPhaseOne(ctx, opts)
	require.NoError(t, err)

	runErr := make(chan error, 1)
	go func() { runErr <- r.runWithFileDiscovery(ctx, opts, rawConfig) }()

	select {
	case <-listed:
	case err := <-runErr:
		t.Fatalf("runWithFileDiscovery exited before listing Pods: %v", err)
	case <-time.After(10 * time.Second):
		t.Fatal("timeout waiting for the Pod list in the pool namespace")
	}
	healthAddr := healthListener.Addr().String()
	assert.Never(t, func() bool { return checkHealthServing(healthAddr) }, 300*time.Millisecond, 50*time.Millisecond,
		"not ready before the Pod source processed its first list")

	close(release)
	assert.Eventually(t, func() bool { return checkHealthServing(healthAddr) }, 10*time.Second, 50*time.Millisecond,
		"ready once the Pod source processed its first list")

	cancel()
	select {
	case err := <-runErr:
		if err != nil && !errors.Is(err, context.Canceled) {
			t.Fatalf("runWithFileDiscovery returned %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("runWithFileDiscovery did not return after cancel")
	}
}
