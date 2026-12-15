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
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	discoveryendpointslice "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/endpointslice"
	discoveryfile "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/file"
	runserver "github.com/llm-d/llm-d-router/pkg/epp/server"
)

func discoveryConfig(ref string, plugins ...configapiv1.PluginSpec) *configapiv1.EndpointPickerConfig {
	return &configapiv1.EndpointPickerConfig{
		Plugins: plugins,
		DataLayer: &configapiv1.DataLayerConfig{
			Discovery: &configapiv1.DiscoveryConfig{
				Endpoints: &configapiv1.EndpointDiscoveryConfig{PluginRef: ref},
			},
		},
	}
}

func TestKubernetesDiscoveryPlugin_InTreeTypes(t *testing.T) {
	NewRunner().registerInTreePlugins()

	tests := []struct {
		name string
		cfg  *configapiv1.EndpointPickerConfig
		want bool
	}{
		{name: "nil config", cfg: nil, want: false},
		{name: "no discovery", cfg: &configapiv1.EndpointPickerConfig{}, want: false},
		{
			name: "endpointslice by name",
			cfg:  discoveryConfig("slices", configapiv1.PluginSpec{Name: "slices", Type: discoveryendpointslice.PluginType}),
			want: true,
		},
		{
			name: "endpointslice by type when unnamed",
			cfg:  discoveryConfig(discoveryendpointslice.PluginType, configapiv1.PluginSpec{Type: discoveryendpointslice.PluginType}),
			want: true,
		},
		{
			name: "file discovery",
			cfg:  discoveryConfig("files", configapiv1.PluginSpec{Name: "files", Type: discoveryfile.PluginType}),
			want: false,
		},
		{
			name: "dangling ref",
			cfg:  discoveryConfig("missing", configapiv1.PluginSpec{Name: "slices", Type: discoveryendpointslice.PluginType}),
			want: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			require.Equal(t, tt.want, kubernetesDiscoveryPlugin(tt.cfg))
		})
	}
}

func TestEppWorkloadGKNN(t *testing.T) {
	deployment := schema.GroupKind{Group: "apps", Kind: "Deployment"}
	statefulSet := schema.GroupKind{Group: "apps", Kind: "StatefulSet"}
	tests := []struct {
		name     string
		podName  string
		wantName string
		wantKind schema.GroupKind
		wantErr  string
	}{
		{name: "deployment", podName: "my-router-epp-7d9f8b6c5-x2k4p", wantName: "my-router-epp", wantKind: deployment},
		// A Pod suffix of digits only is still a Deployment Pod.
		{name: "deployment digit suffix", podName: "my-router-epp-7d9f8b6c5-24567", wantName: "my-router-epp", wantKind: deployment},
		// Not truncated to "igw" as a Deployment name would be.
		{name: "statefulset", podName: "igw-epp-0", wantName: "igw-epp", wantKind: statefulSet},
		{name: "statefulset ordinal 12", podName: "igw-epp-12", wantName: "igw-epp", wantKind: statefulSet},
		{name: "unparsable", podName: "epp", wantErr: "--epp-identity"},
		{name: "no POD_NAME", podName: "", wantErr: "POD_NAME"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("NAMESPACE", "")
			t.Setenv("POD_NAME", tt.podName)
			gknn, err := eppWorkloadGKNN("models", "")
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				require.ErrorContains(t, err, "--epp-identity")
				return
			}
			require.NoError(t, err)
			require.Equal(t, "models", gknn.Namespace)
			require.Equal(t, tt.wantName, gknn.Name)
			require.Equal(t, tt.wantKind, gknn.GroupKind)
		})
	}
}

// --pool-name names the EPP when a discovery plugin supplies the endpoints, so
// replicas of different workloads can share one name; otherwise the name of the
// EPP workload is used.
func TestPluginDiscoveryGKNN(t *testing.T) {
	t.Setenv("NAMESPACE", "")
	t.Setenv("POD_NAME", "igw-epp-blue-7d9f8b6c5-x2k4p")

	gknn, err := pluginDiscoveryGKNN("igw-epp", "models", "")
	require.NoError(t, err)
	require.Equal(t, types.NamespacedName{Namespace: "models", Name: "igw-epp"}, gknn.NamespacedName)

	gknn, err = pluginDiscoveryGKNN("", "models", "")
	require.NoError(t, err)
	require.Equal(t, types.NamespacedName{Namespace: "models", Name: "igw-epp-blue"}, gknn.NamespacedName)

	t.Setenv("POD_NAME", "")
	gknn, err = pluginDiscoveryGKNN("igw-epp", "models", "")
	require.NoError(t, err, "--pool-name needs no POD_NAME, as when running with --kubeconfig")
	require.Equal(t, "igw-epp", gknn.Name)

	gknn, err = pluginDiscoveryGKNN("", "models", "llama-blue")
	require.NoError(t, err, "--epp-identity needs no POD_NAME, as when running with --kubeconfig")
	require.Equal(t, "llama-blue", gknn.Name)
	gknn, err = pluginDiscoveryGKNN("igw-epp", "models", "llama-blue")
	require.NoError(t, err)
	require.Equal(t, "llama-blue", gknn.Name, "--epp-identity takes precedence over --pool-name")
}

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
	notificationCacheOverride(map[client.Object]cache.ByObject{
		unstructuredOf(sliceGVK): {Namespaces: map[string]cache.Config{"models": {LabelSelector: sel}}},
		unstructuredOf(podGVK):   {Label: sel},
	})(opts)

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
	notificationCacheOverride(nil)(empty)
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
	checker := discoveryReadiness{d}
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
	require.True(t, endpointsAPIReady(ds, d, false)(), "without a configured plugin the pool sync gates")

	ready := endpointsAPIReady(ds, d, true)
	require.False(t, ready(), "a configured plugin gates until its initial sync")
	close(d.ready)
	require.True(t, ready())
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

// Without --epp-identity the EPP keeps the name its discovery mode derives, so
// the lease, metrics and flow control scope are unchanged; with it, only the
// name changes, not the namespace.
func TestEPPIdentity(t *testing.T) {
	resolved := types.NamespacedName{Namespace: "models", Name: "vllm-llama"}

	opts := runserver.NewOptions()
	require.Equal(t, resolved, eppIdentity(opts, resolved))

	opts.EPPIdentity = "llama-blue"
	require.Equal(t, types.NamespacedName{Namespace: "models", Name: "llama-blue"}, eppIdentity(opts, resolved))
}

// TestEPPIdentityPerMode pins the identity each discovery mode derives, in
// order of precedence: --epp-identity, then --pool-name where the mode reads
// it, then the EPP's Deployment or StatefulSet name or "epp". Without
// --epp-identity every mode keeps the name it derived before the flag existed.
func TestEPPIdentityPerMode(t *testing.T) {
	selector := labels.SelectorFromSet(labels.Set{"app": "vllm"})
	resolve := map[string]func(poolName, eppIdentity string) (string, error){
		"inference pool": func(poolName, eppIdentity string) (string, error) {
			gknn, err := extractGKNN(poolName, "inference.networking.k8s.io", "models", eppIdentity, nil)
			if err != nil {
				return "", err
			}
			return gknn.Name, nil
		},
		"endpoint selector": func(_, eppIdentity string) (string, error) {
			gknn, err := extractGKNN("", "", "models", eppIdentity, selector)
			if err != nil {
				return "", err
			}
			return gknn.Name, nil
		},
		"discovery plugin": func(poolName, eppIdentity string) (string, error) {
			gknn, err := pluginDiscoveryGKNN(poolName, "models", eppIdentity)
			if err != nil {
				return "", err
			}
			return gknn.Name, nil
		},
		"file": func(poolName, _ string) (string, error) {
			return fileDiscoveryPoolName(poolName), nil
		},
	}
	tests := []struct {
		mode        string
		podName     string
		poolName    string
		eppIdentity string
		want        string
		wantErr     string
	}{
		{mode: "inference pool", poolName: "vllm-llama", want: "vllm-llama"},
		{mode: "inference pool", poolName: "vllm-llama", eppIdentity: "llama-blue", want: "llama-blue"},
		{mode: "endpoint selector", podName: "igw-epp-7d9f8b6c5-x2k4p", want: "igw-epp"},
		{mode: "endpoint selector", podName: "igw-epp-7d9f8b6c5-x2k4p", eppIdentity: "llama-blue", want: "llama-blue"},
		{mode: "endpoint selector", eppIdentity: "llama-blue", want: "llama-blue"},
		{mode: "endpoint selector", wantErr: "POD_NAME"},
		{mode: "discovery plugin", podName: "igw-epp-0", want: "igw-epp"},
		{mode: "discovery plugin", podName: "igw-epp-0", poolName: "vllm-llama", want: "vllm-llama"},
		{mode: "discovery plugin", podName: "igw-epp-0", poolName: "vllm-llama", eppIdentity: "llama-blue", want: "llama-blue"},
		{mode: "discovery plugin", eppIdentity: "llama-blue", want: "llama-blue"},
		{mode: "discovery plugin", wantErr: "POD_NAME"},
		{mode: "file", want: "epp"},
		{mode: "file", poolName: "vllm-llama", want: "vllm-llama"},
		{mode: "file", poolName: "vllm-llama", eppIdentity: "llama-blue", want: "llama-blue"},
	}
	for _, tt := range tests {
		name := fmt.Sprintf("%s/pod=%q/pool=%q/identity=%q", tt.mode, tt.podName, tt.poolName, tt.eppIdentity)
		t.Run(name, func(t *testing.T) {
			t.Setenv("NAMESPACE", "")
			t.Setenv("POD_NAME", tt.podName)
			resolved, err := resolve[tt.mode](tt.poolName, tt.eppIdentity)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			opts := runserver.NewOptions()
			opts.EPPIdentity = tt.eppIdentity
			got := eppIdentity(opts, types.NamespacedName{Namespace: "models", Name: resolved})
			require.Equal(t, types.NamespacedName{Namespace: "models", Name: tt.want}, got)
		})
	}
}
