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

package engine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	discoveryv1 "k8s.io/api/discovery/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/cache/informertest"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/manager"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/common"
	"github.com/llm-d/llm-d-router/pkg/epp/controller"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	localsyncer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
	k8sdiscovery "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8s"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

type lifecycleSyncer struct {
	fwkdl.CrossReplicaSyncer
	typedName            fwkplugin.TypedName
	started              atomic.Bool
	closed               atomic.Bool
	startCount           atomic.Int32
	startErr             error
	publishedBeforeStart chan string
	mu                   sync.RWMutex
	sets                 map[string]struct{}
	peerSource           fwkdl.PeerSource
	setPeerCount         atomic.Int32
}

var _ fwkdl.CrossReplicaCloser = (*lifecycleSyncer)(nil)

func newLifecycleSyncer(pluginType, name string) *lifecycleSyncer {
	return &lifecycleSyncer{
		CrossReplicaSyncer:   localsyncer.NewLocalSyncer(name, "test-replica"),
		typedName:            fwkplugin.TypedName{Type: pluginType, Name: name},
		publishedBeforeStart: make(chan string, 1),
		sets:                 make(map[string]struct{}),
	}
}

func (s *lifecycleSyncer) TypedName() fwkplugin.TypedName { return s.typedName }

func (s *lifecycleSyncer) Close(context.Context) { s.closed.Store(true) }

func (s *lifecycleSyncer) Start(context.Context) error {
	s.startCount.Add(1)
	if s.startErr != nil {
		return s.startErr
	}
	s.started.Store(true)
	return nil
}

func (s *lifecycleSyncer) Set(ctx context.Context, spec fwkdl.CrossReplicaSpec, endpointID string) error {
	if !s.started.Load() {
		select {
		case s.publishedBeforeStart <- string(spec.StateKey):
		default:
		}
	}
	if err := s.CrossReplicaSyncer.Set(ctx, spec, endpointID); err != nil {
		return err
	}
	s.mu.Lock()
	s.sets[string(spec.StateKey)+":"+endpointID] = struct{}{}
	s.mu.Unlock()
	return nil
}

func (s *lifecycleSyncer) hasBandDemand(scope string) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	_, ok := s.sets["flowcontrol-priorityband-demand:"+scope+":0"]
	return ok
}

type peerConsumerLifecycleSyncer struct {
	*lifecycleSyncer
}

func (s *peerConsumerLifecycleSyncer) SetPeerSource(source fwkdl.PeerSource) {
	s.setPeerCount.Add(1)
	s.peerSource = source
}

type countingDiscovery struct {
	name       fwkplugin.TypedName
	ready      chan struct{}
	startCount atomic.Int32
	startErr   error
	block      bool
}

func (d *countingDiscovery) TypedName() fwkplugin.TypedName { return d.name }
func (d *countingDiscovery) Ready() <-chan struct{}         { return d.ready }
func (d *countingDiscovery) Start(ctx context.Context, _ fwkdl.DiscoveryNotifier) error {
	d.startCount.Add(1)
	if d.startErr != nil {
		return d.startErr
	}
	if d.block {
		<-ctx.Done()
	}
	return nil
}

type recordingK8sDiscovery struct {
	countingDiscovery
	gknn      common.GKNN
	bound     atomic.Bool
	boundDS   k8sdiscovery.Store
	boundRead client.Reader
}

func (d *recordingK8sDiscovery) PoolGKNN() common.GKNN { return d.gknn }
func (d *recordingK8sDiscovery) Bind(store k8sdiscovery.Store, reader client.Reader) {
	d.boundDS = store
	d.boundRead = reader
	d.bound.Store(true)
}

type fakeSetupManager struct {
	manager.Manager
	cache cache.Cache
	added []manager.Runnable
}

func (m *fakeSetupManager) GetCache() cache.Cache { return m.cache }
func (m *fakeSetupManager) Add(r manager.Runnable) error {
	m.added = append(m.added, r)
	return nil
}

func TestEngine_CheckLiveness(t *testing.T) {
	t.Parallel()
	ctx := t.Context()

	assert.ErrorIs(t, NewWithDependencies(Dependencies{}).CheckLiveness(), errPoolNotSynced)

	pool := datalayer.NewEndpointPool("default", "pool")
	pool.AppProtocol = v1.AppProtocolH2C
	synced := datastore.NewDatastore(ctx, nil).WithEndpointPool(pool)

	h2cParser := parsing.NewParserRegistry([]fwkrh.Parser{
		&stubParser{name: fwkplugin.TypedName{Type: "p", Name: "h2c"}, protocols: []v1.AppProtocol{v1.AppProtocolH2C}},
	}, logr.Discard())
	httpOnly := parsing.NewParserRegistry([]fwkrh.Parser{
		&stubParser{name: fwkplugin.TypedName{Type: "p", Name: "http"}, protocols: []v1.AppProtocol{v1.AppProtocolHTTP}},
	}, logr.Discard())

	// CheckLiveness ignores failing readiness checkers when pool and parsers match.
	eng := NewWithDependencies(Dependencies{
		Datastore:      synced,
		Director:       &hookDirector{},
		ParserRegistry: h2cParser,
		ReadinessCheckers: []fwkplugin.ReadinessChecker{
			&stubReadinessChecker{name: fwkplugin.TypedName{Type: "scorer", Name: "s1"}, err: errors.New("warming")},
		},
		Logger: logr.Discard(),
	})
	assert.NoError(t, eng.CheckLiveness())
	assert.ErrorContains(t, eng.Ready(), "warming")

	// Protocol mismatch fails both CheckLiveness and Ready.
	mismatch := NewWithDependencies(Dependencies{
		Datastore:      synced,
		Director:       &hookDirector{},
		ParserRegistry: httpOnly,
		Logger:         logr.Discard(),
	})
	assert.ErrorIs(t, mismatch.CheckLiveness(), errProtocolUnsupported)
	assert.ErrorIs(t, mismatch.Ready(), errProtocolUnsupported)
}

func TestEngine_NotificationCacheOverride(t *testing.T) {
	t.Parallel()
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
	NotificationCacheOverride(map[client.Object]cache.ByObject{
		unstructuredOf(sliceGVK): {Namespaces: map[string]cache.Config{"models": {LabelSelector: sel}}},
		unstructuredOf(podGVK):   {Label: sel},
	}, logr.Discard())(opts)

	var foundSlice bool
	for obj, scope := range opts.Cache.ByObject {
		if obj.GetObjectKind().GroupVersionKind() == sliceGVK {
			foundSlice = true
			assert.Equal(t, sel.String(), scope.Namespaces["models"].LabelSelector.String())
		}
		if _, typed := obj.(*corev1.Pod); typed {
			assert.Equal(t, managerPodScope, scope)
		}
	}
	assert.True(t, foundSlice)

	// Engine without a datalayer runtime returns a no-op override.
	empty := &ctrl.Options{}
	NewWithDependencies(Dependencies{}).NotificationCacheOverride()(empty)
	assert.Nil(t, empty.Cache.ByObject)
}

func TestEngine_StartNonK8s_LifecycleAndIdempotency(t *testing.T) {
	const syncerType = "test-engine-lifecycle-syncer"
	syncer := newLifecycleSyncer(syncerType, "shared")
	fwkplugin.Register(syncerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return syncer, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, syncerType)
		delete(fwkplugin.RegistryMetadata, syncerType)
	})

	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")
	cfgYAML := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - name: shared
    type: %s
  - name: random-picker
    type: random-picker
  - name: max-score-picker
    type: max-score-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  crossReplica:
    syncerPluginRef: shared
    syncInterval: 5ms
flowControl:
  priorityBands:
    - priority: 0
  crossReplica:
    syncerPluginRef: shared
    syncInterval: 5ms
`, syncerType)
	require.NoError(t, os.WriteFile(cfgPath, []byte(cfgYAML), 0o600))

	disc := &countingDiscovery{
		name:  fwkplugin.TypedName{Type: "stub-disc", Name: "stub-disc"},
		ready: make(chan struct{}),
		block: true,
	}
	close(disc.ready)

	eng, err := New(t.Context(), testConfig(func(c *Config) {
		c.ConfigFile = cfgPath
		c.WatchConfigFile = true
		c.PoolNamespace = "ns"
		c.PoolName = "pool"
	}), WithEndpointDiscovery(disc), WithLogger(logr.Discard()))
	require.NoError(t, err)
	require.Equal(t, RunModeNonK8s, eng.RunMode())
	require.NotNil(t, eng.ReloadableScheduler())

	startCtx, cancel := context.WithCancel(t.Context())
	done1 := make(chan error, 1)
	go func() { done1 <- eng.Start(startCtx) }()

	require.Eventually(t, func() bool {
		return syncer.hasBandDemand("ns/pool")
	}, 2*time.Second, 10*time.Millisecond, "Engine.Start must start syncer and flow-control publisher")
	assert.Empty(t, syncer.publishedBeforeStart, "publisher must not run before syncer.Start")
	assert.Equal(t, int32(1), syncer.startCount.Load())
	assert.Equal(t, int32(1), disc.startCount.Load())

	// A concurrent second Start call waits on its context without restarting loops.
	ctx2, cancel2 := context.WithCancel(t.Context())
	done2 := make(chan error, 1)
	go func() { done2 <- eng.Start(ctx2) }()
	cancel2()
	require.NoError(t, <-done2)
	assert.Equal(t, int32(1), disc.startCount.Load())
	assert.Equal(t, int32(1), syncer.startCount.Load())

	// Hot reload works while Start is active.
	updated := strings.Replace(cfgYAML, "pluginRef: random-picker", "pluginRef: max-score-picker", 1)
	require.NoError(t, os.WriteFile(cfgPath, []byte(updated), 0o600))
	require.Eventually(t, func() bool {
		return eng.ReloadableScheduler().Generation() == 2
	}, 3*time.Second, 20*time.Millisecond, "config watcher should reload scheduler")

	cancel()
	require.NoError(t, <-done1)
}

func TestEngine_StartNonK8s_PropagatesDiscoveryError(t *testing.T) {
	disc := &countingDiscovery{
		name:     fwkplugin.TypedName{Type: "failing-disc", Name: "failing-disc"},
		ready:    make(chan struct{}),
		startErr: errors.New("boom"),
	}
	eng, err := New(t.Context(), testConfig(func(c *Config) {
		c.ConfigText = minimalConfigYAML
		c.PoolNamespace = "ns"
	}), WithEndpointDiscovery(disc), WithLogger(logr.Discard()))
	require.NoError(t, err)

	err = eng.Start(t.Context())
	require.ErrorContains(t, err, "discovery")
	require.ErrorContains(t, err, "boom")
}

func TestEngine_SetupWithManager(t *testing.T) {
	const syncerType = "test-engine-mgr-syncer"
	const peerType = "test-engine-mgr-peers"
	base := newLifecycleSyncer(syncerType, "shared")
	syncer := &peerConsumerLifecycleSyncer{lifecycleSyncer: base}
	peers := newStubPeerDiscovery()
	fwkplugin.Register(syncerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return syncer, nil
	})
	fwkplugin.Register(peerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return peers, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, syncerType)
		delete(fwkplugin.RegistryMetadata, syncerType)
		delete(fwkplugin.Registry, peerType)
		delete(fwkplugin.RegistryMetadata, peerType)
	})

	dir := t.TempDir()
	cfgPath := filepath.Join(dir, "config.yaml")
	cfgYAML := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - name: shared
    type: %s
  - name: peers
    type: %s
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  discovery:
    peers:
      pluginRef: peers
  crossReplica:
    syncerPluginRef: shared
    syncInterval: 5ms
flowControl:
  priorityBands:
    - priority: 0
  crossReplica:
    syncerPluginRef: shared
    syncInterval: 5ms
`, syncerType, peerType)
	require.NoError(t, os.WriteFile(cfgPath, []byte(cfgYAML), 0o600))

	gknn := common.GKNN{
		NamespacedName: types.NamespacedName{Namespace: "prod", Name: "pool-a"},
		GroupKind:      schema.GroupKind{Group: "inference.networking.k8s.io", Kind: "InferencePool"},
	}
	k8sDisc := &recordingK8sDiscovery{
		countingDiscovery: countingDiscovery{
			name:  fwkplugin.TypedName{Type: k8sdiscovery.StaticSelectorPluginType, Name: "k8s-disc"},
			ready: make(chan struct{}),
		},
		gknn: gknn,
	}

	eng, err := New(t.Context(), testConfig(func(c *Config) {
		c.ConfigFile = cfgPath
		c.WatchConfigFile = true
		c.PoolName = "pool-a"
		c.PoolNamespace = "prod"
		c.EndpointSelector = labels.Everything()
		c.EndpointTargetPorts = []int{8000}
	}), WithEndpointDiscovery(k8sDisc), WithLogger(logr.Discard()))
	require.NoError(t, err)

	// Nil manager is rejected when Engine owns a datalayer runtime.
	require.ErrorContains(t, eng.SetupWithManager(nil, controller.NewControllerConfig(false)), "manager must not be nil")

	fakeCache := &informertest.FakeInformers{}
	mgr := &fakeSetupManager{cache: fakeCache}
	require.NoError(t, eng.SetupWithManager(mgr, controller.NewControllerConfig(false)))

	assert.True(t, k8sDisc.bound.Load(), "KubernetesDiscovery must be bound to datastore and cache")
	assert.Same(t, eng.Datastore(), k8sDisc.boundDS)
	assert.Equal(t, fakeCache, k8sDisc.boundRead)
	assert.NotNil(t, syncer.peerSource, "PeerConsumer must receive peer store before syncer starts")
	assert.Equal(t, int32(1), syncer.setPeerCount.Load(), "shared PeerConsumer must receive peer store exactly once")
	assert.Equal(t, int32(1), syncer.startCount.Load(), "shared syncer must start exactly once even without data-layer contributors")
	// Runnables: peer discovery + endpoint discovery + config watcher.
	assert.Len(t, mgr.added, 3)

	require.Eventually(t, func() bool {
		return syncer.hasBandDemand("prod/pool-a")
	}, 2*time.Second, 10*time.Millisecond)
	assert.Empty(t, syncer.publishedBeforeStart)
}

func TestEngine_FlowControlOnlyCrossReplicaSyncer(t *testing.T) {
	const syncerType = "test-engine-fc-only-syncer"
	const peerType = "test-engine-fc-only-peers"

	newPair := func(startErr error) (*peerConsumerLifecycleSyncer, *stubPeerDiscovery) {
		base := newLifecycleSyncer(syncerType, "fc-syncer")
		base.startErr = startErr
		return &peerConsumerLifecycleSyncer{lifecycleSyncer: base}, newStubPeerDiscovery()
	}

	var curSyncer *peerConsumerLifecycleSyncer
	var curPeers *stubPeerDiscovery
	fwkplugin.Register(syncerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return curSyncer, nil
	})
	fwkplugin.Register(peerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
		return curPeers, nil
	})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, syncerType)
		delete(fwkplugin.RegistryMetadata, syncerType)
		delete(fwkplugin.Registry, peerType)
		delete(fwkplugin.RegistryMetadata, peerType)
	})

	fcOnlyWithoutPeers := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - name: fc-syncer
    type: %s
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
flowControl:
  priorityBands:
    - priority: 0
  crossReplica:
    syncerPluginRef: fc-syncer
    syncInterval: 5ms
`, syncerType)

	fcOnlyWithPeers := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - name: fc-syncer
    type: %s
  - name: peers
    type: %s
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  discovery:
    peers:
      pluginRef: peers
flowControl:
  priorityBands:
    - priority: 0
  crossReplica:
    syncerPluginRef: fc-syncer
    syncInterval: 5ms
`, syncerType, peerType)

	t.Run("validate_config_requires_peers_for_flow_control_only_consumer", func(t *testing.T) {
		curSyncer, curPeers = newPair(nil)
		err := ValidateConfig(t.Context(), testConfig(func(c *Config) {
			c.ConfigText = fcOnlyWithoutPeers
			c.PoolName = "pool-a"
			c.PoolNamespace = "prod"
		}), WithLogger(logr.Discard()))
		require.ErrorContains(t, err, "dataLayer.discovery.peers")
	})

	t.Run("new_requires_peers_for_flow_control_only_consumer", func(t *testing.T) {
		curSyncer, curPeers = newPair(nil)
		_, err := New(t.Context(), testConfig(func(c *Config) {
			c.ConfigText = fcOnlyWithoutPeers
			c.PoolName = "pool-a"
			c.PoolNamespace = "prod"
		}), WithLogger(logr.Discard()))
		require.ErrorContains(t, err, "dataLayer.discovery.peers")
	})

	t.Run("k8s_setup_connects_peers_starts_syncer_and_publishes", func(t *testing.T) {
		curSyncer, curPeers = newPair(nil)
		gknn := common.GKNN{
			NamespacedName: types.NamespacedName{Namespace: "prod", Name: "pool-a"},
			GroupKind:      schema.GroupKind{Group: "inference.networking.k8s.io", Kind: "InferencePool"},
		}
		k8sDisc := &recordingK8sDiscovery{
			countingDiscovery: countingDiscovery{
				name:  fwkplugin.TypedName{Type: k8sdiscovery.StaticSelectorPluginType, Name: "k8s-disc"},
				ready: make(chan struct{}),
			},
			gknn: gknn,
		}
		eng, err := New(t.Context(), testConfig(func(c *Config) {
			c.ConfigText = fcOnlyWithPeers
			c.PoolName = "pool-a"
			c.PoolNamespace = "prod"
			c.EndpointSelector = labels.Everything()
			c.EndpointTargetPorts = []int{8000}
		}), WithEndpointDiscovery(k8sDisc), WithLogger(logr.Discard()))
		require.NoError(t, err)

		mgr := &fakeSetupManager{cache: &informertest.FakeInformers{}}
		require.NoError(t, eng.SetupWithManager(mgr, controller.NewControllerConfig(false)))
		assert.NotNil(t, curSyncer.peerSource)
		assert.Equal(t, int32(1), curSyncer.setPeerCount.Load())
		assert.Equal(t, int32(1), curSyncer.startCount.Load())
		require.Eventually(t, func() bool {
			return curSyncer.hasBandDemand("prod/pool-a")
		}, 2*time.Second, 10*time.Millisecond)
		assert.Empty(t, curSyncer.publishedBeforeStart)
	})

	t.Run("k8s_setup_propagates_flow_control_syncer_start_error", func(t *testing.T) {
		curSyncer, curPeers = newPair(errors.New("address already in use"))
		gknn := common.GKNN{
			NamespacedName: types.NamespacedName{Namespace: "prod", Name: "pool-a"},
			GroupKind:      schema.GroupKind{Group: "inference.networking.k8s.io", Kind: "InferencePool"},
		}
		k8sDisc := &recordingK8sDiscovery{
			countingDiscovery: countingDiscovery{
				name:  fwkplugin.TypedName{Type: k8sdiscovery.StaticSelectorPluginType, Name: "k8s-disc"},
				ready: make(chan struct{}),
			},
			gknn: gknn,
		}
		eng, err := New(t.Context(), testConfig(func(c *Config) {
			c.ConfigText = fcOnlyWithPeers
			c.PoolName = "pool-a"
			c.PoolNamespace = "prod"
			c.EndpointSelector = labels.Everything()
			c.EndpointTargetPorts = []int{8000}
		}), WithEndpointDiscovery(k8sDisc), WithLogger(logr.Discard()))
		require.NoError(t, err)

		mgr := &fakeSetupManager{cache: &informertest.FakeInformers{}}
		err = eng.SetupWithManager(mgr, controller.NewControllerConfig(false))
		require.ErrorContains(t, err, "address already in use")
	})

	t.Run("non_k8s_start_runs_cluster_free_peer_discovery", func(t *testing.T) {
		curSyncer, curPeers = newPair(nil)
		disc := &countingDiscovery{
			name:  fwkplugin.TypedName{Type: "stub-disc", Name: "stub-disc"},
			ready: make(chan struct{}),
			block: true,
		}
		eng, err := New(t.Context(), testConfig(func(c *Config) {
			c.ConfigText = fcOnlyWithPeers
			c.PoolName = "pool-a"
			c.PoolNamespace = "prod"
		}), WithEndpointDiscovery(disc), WithLogger(logr.Discard()))
		require.NoError(t, err)
		require.Equal(t, RunModeNonK8s, eng.RunMode())

		startCtx, cancel := context.WithCancel(t.Context())
		errCh := make(chan error, 1)
		go func() { errCh <- eng.Start(startCtx) }()
		select {
		case <-curPeers.started:
		case <-time.After(2 * time.Second):
			t.Fatal("peer discovery did not start")
		}
		assert.NotNil(t, curSyncer.peerSource)
		assert.Equal(t, int32(1), curSyncer.setPeerCount.Load())

		cancel()
		select {
		case err := <-errCh:
			require.NoError(t, err)
		case <-time.After(5 * time.Second):
			t.Fatal("engine did not stop")
		}
	})

	t.Run("non_k8s_start_returns_peer_discovery_error", func(t *testing.T) {
		curSyncer, curPeers = newPair(nil)
		curPeers.startErr = errors.New("lookup failed")
		disc := &countingDiscovery{
			name:  fwkplugin.TypedName{Type: "stub-disc", Name: "stub-disc"},
			ready: make(chan struct{}),
			block: true,
		}
		eng, err := New(t.Context(), testConfig(func(c *Config) {
			c.ConfigText = fcOnlyWithPeers
			c.PoolName = "pool-a"
			c.PoolNamespace = "prod"
		}), WithEndpointDiscovery(disc), WithLogger(logr.Discard()))
		require.NoError(t, err)

		startCtx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		require.ErrorContains(t, eng.Start(startCtx), "peer-discovery: lookup failed")
	})

	t.Run("non_k8s_start_skips_k8s_peer_discovery_without_consumer", func(t *testing.T) {
		// A config ported from Kubernetes mode: k8s-peer-discovery in another
		// namespace than the pool, and a syncer that consumes no peer set.
		const plainSyncerType = "test-engine-fc-only-ported-syncer"
		syncer := newLifecycleSyncer(plainSyncerType, "fc-syncer")
		fwkplugin.Register(plainSyncerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
			return syncer, nil
		})
		t.Cleanup(func() {
			delete(fwkplugin.Registry, plainSyncerType)
			delete(fwkplugin.RegistryMetadata, plainSyncerType)
		})
		t.Setenv("NAMESPACE", "other")
		cfgText := strings.Replace(fcOnlyWithPeers, syncerType, plainSyncerType, 1)
		cfgText = strings.Replace(cfgText, "    type: "+peerType+"\n",
			"    type: k8s-peer-discovery\n    parameters:\n      selector: app=epp\n      port: \"9002\"\n      namespace: other\n", 1)
		disc := &countingDiscovery{
			name:  fwkplugin.TypedName{Type: "stub-disc", Name: "stub-disc"},
			ready: make(chan struct{}),
			block: true,
		}
		eng, err := New(t.Context(), testConfig(func(c *Config) {
			c.ConfigText = cfgText
			c.PoolName = "pool-a"
			c.PoolNamespace = "prod"
			c.AllowExperimentalPlugins = true
		}), WithEndpointDiscovery(disc), WithLogger(logr.Discard()))
		require.NoError(t, err)
		require.Equal(t, RunModeNonK8s, eng.RunMode())

		startCtx, cancel := context.WithCancel(t.Context())
		errCh := make(chan error, 1)
		go func() { errCh <- eng.Start(startCtx) }()
		require.Eventually(t, func() bool { return syncer.startCount.Load() == 1 }, 2*time.Second, 10*time.Millisecond)

		cancel()
		select {
		case err := <-errCh:
			require.NoError(t, err)
		case <-time.After(5 * time.Second):
			t.Fatal("engine did not stop")
		}
	})

	t.Run("non_k8s_start_starts_flow_control_only_syncer_and_propagates_error", func(t *testing.T) {
		// This syncer consumes no peer set, so the config needs no peer discovery.
		const plainSyncerType = "test-engine-fc-only-plain-syncer"
		syncer := newLifecycleSyncer(plainSyncerType, "fc-syncer")
		syncer.startErr = errors.New("port busy")
		fwkplugin.Register(plainSyncerType, fwkplugin.StabilityBeta, func(_ string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
			return syncer, nil
		})
		t.Cleanup(func() {
			delete(fwkplugin.Registry, plainSyncerType)
			delete(fwkplugin.RegistryMetadata, plainSyncerType)
		})
		disc := &countingDiscovery{
			name:  fwkplugin.TypedName{Type: "stub-disc", Name: "stub-disc"},
			ready: make(chan struct{}),
			block: true,
		}
		eng, err := New(t.Context(), testConfig(func(c *Config) {
			c.ConfigText = strings.Replace(fcOnlyWithoutPeers, syncerType, plainSyncerType, 1)
			c.PoolName = "pool-a"
			c.PoolNamespace = "prod"
		}), WithEndpointDiscovery(disc), WithLogger(logr.Discard()))
		require.NoError(t, err)

		startCtx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		err = eng.Start(startCtx)
		require.ErrorContains(t, err, "port busy")
		assert.Equal(t, int32(1), syncer.startCount.Load())
	})

	t.Run("shared_syncer_with_no_datalayer_contributors_still_starts_once", func(t *testing.T) {
		curSyncer, curPeers = newPair(nil)
		noContribYAML := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
featureGates:
  - flowControl
plugins:
  - name: fc-syncer
    type: %s
  - name: peers
    type: %s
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
    peers:
      pluginRef: peers
  crossReplica:
    syncerPluginRef: fc-syncer
    syncInterval: 5ms
flowControl:
  priorityBands:
    - priority: 0
  crossReplica:
    syncerPluginRef: fc-syncer
    syncInterval: 5ms
`, syncerType, peerType)

		gknn := common.GKNN{
			NamespacedName: types.NamespacedName{Namespace: "prod", Name: "pool-a"},
			GroupKind:      schema.GroupKind{Group: "inference.networking.k8s.io", Kind: "InferencePool"},
		}
		k8sDisc := &recordingK8sDiscovery{
			countingDiscovery: countingDiscovery{
				name:  fwkplugin.TypedName{Type: k8sdiscovery.StaticSelectorPluginType, Name: "k8s-disc"},
				ready: make(chan struct{}),
			},
			gknn: gknn,
		}
		eng, err := New(t.Context(), testConfig(func(c *Config) {
			c.ConfigText = noContribYAML
			c.PoolName = "pool-a"
			c.PoolNamespace = "prod"
			c.EndpointSelector = labels.Everything()
			c.EndpointTargetPorts = []int{8000}
		}), WithEndpointDiscovery(k8sDisc), WithLogger(logr.Discard()))
		require.NoError(t, err)

		mgr := &fakeSetupManager{cache: &informertest.FakeInformers{}}
		require.NoError(t, eng.SetupWithManager(mgr, controller.NewControllerConfig(false)))
		assert.Equal(t, int32(1), curSyncer.setPeerCount.Load())
		assert.Equal(t, int32(1), curSyncer.startCount.Load())
		require.Eventually(t, func() bool {
			return curSyncer.hasBandDemand("prod/pool-a")
		}, 2*time.Second, 10*time.Millisecond)
		assert.Empty(t, curSyncer.publishedBeforeStart)
	})
}

func TestCloseCrossReplicaSyncers(t *testing.T) {
	t.Parallel()

	t.Run("nil_handle", func(t *testing.T) {
		require.NotPanics(t, func() { CloseCrossReplicaSyncers(nil) })
	})

	newHandle := func(ctx context.Context) (fwkplugin.Handle, *lifecycleSyncer) {
		handle := fwkplugin.NewEppHandle(ctx, nil)
		syncer := newLifecycleSyncer(localsyncer.LocalSyncerType, "syncer")
		handle.AddPlugin(syncer.TypedName().Name, syncer)
		return handle, syncer
	}

	t.Run("nil_context", func(t *testing.T) {
		handle, syncer := newHandle(nil)
		require.NotPanics(t, func() { CloseCrossReplicaSyncers(handle) })
		assert.False(t, syncer.closed.Load())
	})

	t.Run("canceled_context", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			handle, syncer := newHandle(ctx)
			CloseCrossReplicaSyncers(handle)
			// Without the cancellation guard, the helper can return before Close runs.
			synctest.Wait()
			assert.False(t, syncer.closed.Load())
		})
	})

	t.Run("live_context", func(t *testing.T) {
		handle, syncer := newHandle(t.Context())
		CloseCrossReplicaSyncers(handle)
		assert.True(t, syncer.closed.Load())
	})
}

func TestNewAndValidateConfigRejectSameErrors(t *testing.T) {
	const alphaType = "test-startup-checks-alpha"
	fwkplugin.Register(alphaType, fwkplugin.StabilityAlpha,
		func(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
			return &stubDiscovery{name: fwkplugin.TypedName{Type: alphaType, Name: name}}, nil
		})
	t.Cleanup(func() {
		delete(fwkplugin.Registry, alphaType)
		delete(fwkplugin.RegistryMetadata, alphaType)
	})

	for _, tc := range []struct {
		name      string
		plugins   string
		dataLayer string
		wantErr   string
	}{
		{
			name:      "endpoint_discovery_wrong_plugin_type",
			dataLayer: "dataLayer:\n  discovery:\n    endpoints:\n      pluginRef: random-picker\n",
			wantErr:   `plugin "random-picker" does not implement EndpointDiscovery`,
		},
		{
			name:    "plugin_stability",
			plugins: "  - name: alpha\n    type: " + alphaType + "\n",
			wantErr: "plugin stability validation failed",
		},
		{
			name: "data_layer",
			plugins: "  - name: endpoint-source\n    type: endpoint-notification-source\n" +
				"  - name: metrics-extractor\n    type: core-metrics-extractor\n",
			dataLayer: "dataLayer:\n  sources:\n    - pluginRef: endpoint-source\n" +
				"      extractors:\n        - pluginRef: metrics-extractor\n",
			wantErr: "failed to configure datalayer",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := testConfig(func(c *Config) {
				c.ConfigText = strings.Replace(minimalConfigYAML, "plugins:\n", "plugins:\n"+tc.plugins, 1) + tc.dataLayer
				c.PoolName = "epp"
				c.PoolNamespace = "default"
			})
			_, err := New(t.Context(), cfg, WithLogger(logr.Discard()))
			require.ErrorContains(t, err, tc.wantErr)
			require.ErrorContains(t, ValidateConfig(t.Context(), cfg, WithLogger(logr.Discard())), tc.wantErr)
		})
	}
}

func TestValidateConfig(t *testing.T) {
	endpointsPath := filepath.Join(t.TempDir(), "endpoints.yaml")
	require.NoError(t, os.WriteFile(endpointsPath, []byte("endpoints: []\n"), 0o600))
	invalidObjectives := writeObjectivesFile(t, "objectives:\n  - priority: 10\n")

	t.Run("valid_k8s_pool_name", func(t *testing.T) {
		cfg := testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.PoolName = "epp"
		})
		require.NoError(t, ValidateConfig(t.Context(), cfg, WithLogger(logr.Discard())))
	})

	t.Run("valid_endpoint_selector_offline_without_pod_name", func(t *testing.T) {
		cfg := testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.EndpointSelector = labels.SelectorFromSet(labels.Set{"app": "vllm"})
			c.EndpointTargetPorts = []int{8000}
		})
		require.NoError(t, ValidateConfig(t.Context(), cfg, WithLogger(logr.Discard())))
	})

	t.Run("valid_file_discovery", func(t *testing.T) {
		cfg := testConfig(func(c *Config) {
			c.ConfigText = fileDiscoveryConfigYAML(endpointsPath)
		})
		require.NoError(t, ValidateConfig(t.Context(), cfg, WithLogger(logr.Discard())))
	})

	t.Run("file_discovery_scrape_sharding_with_stale_threshold", func(t *testing.T) {
		// A replica relies on its peers' scrapes for longer than the threshold.
		cfgText := strings.Replace(fileDiscoveryConfigYAML(endpointsPath), "  - name: random-picker\n",
			"  - name: p2p\n    type: p2p-syncer\n    parameters:\n      port: \"9010\"\n"+
				"  - name: peers\n    type: dns-peer-discovery\n    parameters:\n      hostname: epp-peers.default.svc\n      port: \"9010\"\n"+
				"  - name: metrics-source\n    type: metrics-data-source\n"+
				"  - name: metrics-extractor\n    type: core-metrics-extractor\n    parameters:\n      syncCrossReplicaState: true\n"+
				"  - name: random-picker\n", 1) +
			"    peers:\n      pluginRef: peers\n" +
			"  crossReplica:\n    syncerPluginRef: p2p\n" +
			"  sources:\n    - pluginRef: metrics-source\n      extractors:\n        - pluginRef: metrics-extractor\n"
		cfg := testConfig(func(c *Config) {
			c.ConfigText = cfgText
			c.AllowExperimentalPlugins = true
			c.MetricsStalenessThreshold = 100 * time.Millisecond
		})
		require.ErrorContains(t, ValidateConfig(t.Context(), cfg, WithLogger(logr.Discard())),
			"--metrics-staleness-threshold is 100ms, but an EPP replica relies on its peers' scrapes")
	})

	t.Run("invalid_objectives_file", func(t *testing.T) {
		cfg := testConfig(func(c *Config) {
			c.ConfigText = fileDiscoveryConfigYAML(endpointsPath)
			c.ObjectivesFile = invalidObjectives
		})
		require.ErrorContains(t, ValidateConfig(t.Context(), cfg, WithLogger(logr.Discard())), "objective 0: name is required")
	})

	t.Run("negative_process_settings_rejected", func(t *testing.T) {
		cfg := testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.PoolName = "epp"
			c.FairnessIDMetricLabelLimit = -1
		})
		require.ErrorContains(t, ValidateConfig(t.Context(), cfg, WithLogger(logr.Discard())), "fairness-id-metric-label-limit")
	})

	t.Run("zero_request_body_memory_limit_rejected", func(t *testing.T) {
		cfg := testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
			c.PoolName = "epp"
			c.RequestBodyMemoryLimit = 0
		})
		require.ErrorContains(t, ValidateConfig(t.Context(), cfg, WithLogger(logr.Discard())), "request-body-memory-limit must be positive")
	})

	t.Run("injected_non_k8s_discovery_without_pool_or_selector", func(t *testing.T) {
		disc := &countingDiscovery{
			name:  fwkplugin.TypedName{Type: "injected-disc", Name: "injected-disc"},
			ready: make(chan struct{}),
		}
		cfg := testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
		})
		require.NoError(t, ValidateConfig(t.Context(), cfg, WithEndpointDiscovery(disc), WithLogger(logr.Discard())))
	})

	t.Run("injected_k8s_discovery_validates_with_pool_namespace", func(t *testing.T) {
		gknn := common.GKNN{
			NamespacedName: types.NamespacedName{Namespace: "prod", Name: "pool-a"},
			GroupKind:      schema.GroupKind{Group: "inference.networking.k8s.io", Kind: "InferencePool"},
		}
		k8sDisc := &recordingK8sDiscovery{
			countingDiscovery: countingDiscovery{
				name:  fwkplugin.TypedName{Type: k8sdiscovery.InferencePoolPluginType, Name: "injected-k8s"},
				ready: make(chan struct{}),
			},
			gknn: gknn,
		}
		cfg := testConfig(func(c *Config) {
			c.ConfigText = minimalConfigYAML
		})
		require.NoError(t, ValidateConfig(t.Context(), cfg, WithEndpointDiscovery(k8sDisc), WithLogger(logr.Discard())))
	})

	t.Run("injected_discovery_rejected_when_config_selects_k8s_discovery", func(t *testing.T) {
		const k8sType = "test-validate-selected-k8s-with-injected"
		fwkplugin.RegisterKubernetesDiscovery(k8sType, fwkplugin.StabilityBeta,
			func(string, *json.Decoder, fwkplugin.Handle) (fwkplugin.Plugin, error) {
				return &stubDiscovery{name: fwkplugin.TypedName{Type: k8sType, Name: "k8s-disc"}}, nil
			})
		t.Cleanup(func() {
			delete(fwkplugin.Registry, k8sType)
			delete(fwkplugin.RegistryMetadata, k8sType)
		})

		disc := &countingDiscovery{
			name:  fwkplugin.TypedName{Type: "injected-disc", Name: "injected-disc"},
			ready: make(chan struct{}),
		}
		k8sCfg := fmt.Sprintf(`apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: k8s-disc
    type: %s
  - name: random-picker
    type: random-picker
  - name: single-profile-handler
    type: single-profile-handler
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: random-picker
dataLayer:
  discovery:
    endpoints:
      pluginRef: k8s-disc
`, k8sType)
		cfg := testConfig(func(c *Config) {
			c.ConfigText = k8sCfg
		})
		require.ErrorContains(t, ValidateConfig(t.Context(), cfg, WithEndpointDiscovery(disc), WithLogger(logr.Discard())),
			"cannot use WithEndpointDiscovery when the configuration selects a Kubernetes discovery plugin")
	})
}
