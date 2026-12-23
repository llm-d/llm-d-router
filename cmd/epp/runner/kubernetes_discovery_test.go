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
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/cache/informertest"
	"sigs.k8s.io/controller-runtime/pkg/client"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/decisionhistory"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

func TestNotificationCacheOverride(t *testing.T) {
	scheme := runtime.NewScheme()
	require.NoError(t, clientgoscheme.AddToScheme(scheme))
	unstructuredOf := func(gvk schema.GroupVersionKind) *unstructured.Unstructured {
		u := &unstructured.Unstructured{}
		u.SetGroupVersionKind(gvk)
		return u
	}
	sliceGVK := discoveryv1.SchemeGroupVersion.WithKind("EndpointSlice")
	podGVK := corev1.SchemeGroupVersion.WithKind("Pod")
	sel := labels.SelectorFromSet(labels.Set{discoveryv1.LabelServiceName: "model-server"})
	managerPodScope := cache.ByObject{Namespaces: map[string]cache.Config{"pool": {}}}

	opts := &ctrl.Options{
		Scheme: scheme,
		Cache:  cache.Options{ByObject: map[client.Object]cache.ByObject{&corev1.Pod{}: managerPodScope}},
	}
	engine.NotificationCacheOverride(map[client.Object]cache.ByObject{
		unstructuredOf(sliceGVK): {Namespaces: map[string]cache.Config{"models": {LabelSelector: sel}}},
		unstructuredOf(podGVK):   {Label: sel},
	}, setupLog)(opts)

	byGVK := map[schema.GroupVersionKind][]cache.ByObject{}
	for obj, scope := range opts.Cache.ByObject {
		gvk := obj.GetObjectKind().GroupVersionKind()
		if _, typed := obj.(*corev1.Pod); typed {
			gvk = podGVK
		}
		byGVK[gvk] = append(byGVK[gvk], scope)
	}
	require.Len(t, byGVK[sliceGVK], 1, "the slice scope is added")
	require.Equal(t, sel.String(), byGVK[sliceGVK][0].Namespaces["models"].LabelSelector.String())
	require.Equal(t, []cache.ByObject{managerPodScope}, byGVK[podGVK], "the manager's Pod scope is kept")

	empty := &ctrl.Options{}
	engine.NotificationCacheOverride(nil, setupLog)(empty)
	require.Nil(t, empty.Cache.ByObject)
}

// readyDiscovery is an EndpointDiscovery whose Ready channel the test closes.
type readyDiscovery struct {
	ready chan struct{}
}

func (d *readyDiscovery) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "test-discovery", Name: "test-discovery"}
}
func (d *readyDiscovery) Start(context.Context, fwkdl.DiscoveryNotifier) error { return nil }
func (d *readyDiscovery) Ready() <-chan struct{}                               { return d.ready }

func TestDiscoveryReadiness(t *testing.T) {
	d := &readyDiscovery{ready: make(chan struct{})}
	checker := engine.DiscoveryReadiness{EndpointDiscovery: d}
	require.ErrorContains(t, checker.CheckReady(), "test-discovery")
	close(d.ready)
	require.NoError(t, checker.CheckReady())
}

// TestEndpointsAPIReady gates the endpoints API on the configured discovery
// plugin's Ready channel, because the pool is set before discovery runs, and
// on the pool sync otherwise.
func TestEndpointsAPIReady(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	r := NewRunner()
	ds := datastore.NewDatastore(ctx, r.setupMetricsCollection(runserver.NewOptions())).
		WithEndpointPool(datalayer.NewEndpointPool("default", "epp"))
	require.True(t, ds.PoolHasSynced())

	d := &readyDiscovery{ready: make(chan struct{})}
	require.True(t, engine.EndpointsAPIReady(ds, d, false)(), "without a configured plugin the pool sync gates")

	ready := engine.EndpointsAPIReady(ds, d, true)
	require.False(t, ready(), "a configured plugin gates until its initial sync")
	close(d.ready)
	require.True(t, ready())
}

type muxRegistrar struct {
	*http.ServeMux
}

func (m muxRegistrar) AddMetricsServerExtraHandler(path string, handler http.Handler) error {
	m.Handle(path, handler)
	return nil
}

type emptyPluginHandle struct {
	fwkplugin.HandlePlugins
}

func (emptyPluginHandle) GetAllPluginsWithNames() map[string]fwkplugin.Plugin {
	return map[string]fwkplugin.Plugin{}
}

func TestRegisterAdminHandlers_EndpointsAPI(t *testing.T) {
	newEngine := func() (*engine.Engine, *readyDiscovery) {
		ds := datastore.NewDatastore(t.Context(), nil).WithEndpointPool(datalayer.NewEndpointPool("default", "epp"))
		d := &readyDiscovery{ready: make(chan struct{})}
		eng := engine.NewWithDependencies(engine.Dependencies{
			Datastore:        ds,
			PluginHandle:     emptyPluginHandle{},
			DecisionRecorder: decisionhistory.NewRecorder(2, 5),
			EndpointsReady:   engine.EndpointsAPIReady(ds, d, true),
		})
		return eng, d
	}
	getStatus := func(h http.Handler, path string) int {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
		return rec.Code
	}

	t.Run("disabled", func(t *testing.T) {
		eng, _ := newEngine()
		mux := muxRegistrar{ServeMux: http.NewServeMux()}
		require.NoError(t, registerAdminHandlers(mux, eng.AdminHandlers(), false, false))
		require.Equal(t, http.StatusNotFound, getStatus(mux, engine.EndpointsAPIPath))
		require.Equal(t, http.StatusOK, getStatus(mux, engine.PluginStateDebugPath))
		require.Equal(t, http.StatusOK, getStatus(mux, engine.SchedulingDecisionsDebugPath))
	})

	t.Run("enabled", func(t *testing.T) {
		eng, d := newEngine()
		mux := muxRegistrar{ServeMux: http.NewServeMux()}
		require.NoError(t, registerAdminHandlers(mux, eng.AdminHandlers(), true, true))
		require.Equal(t, http.StatusServiceUnavailable, getStatus(mux, engine.EndpointsAPIPath))
		close(d.ready)
		require.Equal(t, http.StatusOK, getStatus(mux, engine.EndpointsAPIPath))
		require.Equal(t, http.StatusOK, getStatus(mux, engine.PluginStateDebugPath))
		require.Equal(t, http.StatusOK, getStatus(mux, engine.SchedulingDecisionsDebugPath))
	})
}

func TestSetup_KubernetesDiscoveryLeaderElectionID(t *testing.T) {
	server, _ := newDrainTestBackend(t, &atomic.Bool{})
	base := newDrainTestOptions(server)
	base.PoolName = ""
	base.PoolNamespace = "models"
	base.EndpointSelector = nil
	base.ConfigText = kubernetesDiscoveryConfig(t)
	base.AllowExperimentalPlugins = true
	base.EnableLeaderElection = true

	for _, tc := range []struct{ name, podName, wantID string }{
		{"deployment", "router-blue-7d9f8b6c5-x2k4p", "epp-models-router-blue.llm-d.ai"},
		{"statefulset", "router-green-2", "epp-models-router-green.llm-d.ai"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("POD_NAME", tc.podName)
			opts := *base
			var electionID string
			setupDrainTestRunnerWithManager(t.Context(), t, &opts, func(o *ctrl.Options) {
				require.True(t, o.LeaderElection)
				require.Equal(t, opts.PoolNamespace, o.LeaderElectionNamespace)
				electionID = o.LeaderElectionID

				// The manager has its election options. Skip the runner's wait on
				// mgr.Elected() because this test never starts the manager.
				opts.EnableLeaderElection = false
				o.NewCache = func(*rest.Config, cache.Options) (cache.Cache, error) {
					return &informertest.FakeInformers{}, nil
				}
			})
			require.Equal(t, tc.wantID, electionID)
		})
	}

	t.Run("missing_pod_name", func(t *testing.T) {
		t.Setenv("POD_NAME", "")
		_, _, err := NewRunner().setup(t.Context(), t.Context(), &rest.Config{Host: "https://127.0.0.1:1"}, base, nil)
		require.ErrorContains(t, err, "pod name is required")
	})
}

// TestSetupRejectsKubernetesDiscoveryWithoutNotificationSource fails startup
// and --validate-config when a plugin registered with
// RegisterKubernetesDiscovery registers no notification source, instead of
// never becoming ready.
func TestSetupRejectsKubernetesDiscoveryWithoutNotificationSource(t *testing.T) {
	const pluginType = "test-k8s-discovery-without-source"
	fwkplugin.RegisterKubernetesDiscovery(pluginType, fwkplugin.StabilityAlpha,
		func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
			return &readyDiscovery{ready: make(chan struct{})}, nil
		})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, pluginType)
		delete(fwkplugin.RegistryMetadata, pluginType)
	})

	t.Setenv("POD_NAME", "epp-7d9f8b6c5-x2k4p")
	opts := runserver.NewOptions()
	opts.PoolNamespace = "models"
	opts.ConfigText = `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: disc
    type: ` + pluginType + `
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
  - name: metrics-source
    type: metrics-data-source
  - name: metrics-extractor
    type: core-metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  injectDefaults: false
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
  discovery:
    endpoints:
      pluginRef: disc
`
	r := NewRunner()
	// The check fails setup before the manager is created, so the rest config
	// is never dialed.
	_, _, err := r.setup(t.Context(), t.Context(), &rest.Config{Host: "https://127.0.0.1:1"}, opts, nil)
	require.ErrorContains(t, err, "registers no notification source")

	// --validate-config runs the same check.
	r = NewRunner()
	rawConfig, err := r.parseConfigurationPhaseOne(t.Context(), opts)
	require.NoError(t, err)
	require.ErrorContains(t, r.validateConfig(t.Context(), opts, rawConfig), "registers no notification source")
}
