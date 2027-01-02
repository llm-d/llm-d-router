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
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"math/big"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/manager"

	configapiv1 "github.com/llm-d/llm-d-router/apix/config/v1"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/dnspeer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/k8speer"
)

type addOnlyManager struct {
	manager.Manager
	added []manager.Runnable
}

func (m *addOnlyManager) Add(r manager.Runnable) error {
	m.added = append(m.added, r)
	return nil
}

type stubPeerDiscovery struct {
	mu       sync.Mutex
	notifier fwkdl.PeerNotifier
	ready    chan struct{}
	started  chan struct{}
	startErr error
}

func newStubPeerDiscovery() *stubPeerDiscovery {
	return &stubPeerDiscovery{ready: make(chan struct{}), started: make(chan struct{})}
}

func (s *stubPeerDiscovery) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "stub-peer-discovery", Name: "stub"}
}

func (s *stubPeerDiscovery) Start(ctx context.Context, notifier fwkdl.PeerNotifier) error {
	s.mu.Lock()
	s.notifier = notifier
	s.mu.Unlock()
	close(s.started)
	close(s.ready)
	if s.startErr != nil {
		return s.startErr
	}
	<-ctx.Done()
	return nil
}

func (s *stubPeerDiscovery) Ready() <-chan struct{} { return s.ready }

type peerConsumingSyncer struct {
	source fwkdl.PeerSource
}

func (s *peerConsumingSyncer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "p2p-syncer", Name: "p2p"}
}

func (s *peerConsumingSyncer) SetPeerSource(source fwkdl.PeerSource) { s.source = source }

type stubScrapeSharer struct {
	peerConsumingSyncer
	shares bool
}

func (s *stubScrapeSharer) SharesScrapes() bool                     { return s.shares }
func (s *stubScrapeSharer) SetScrapeTiming(_, _ time.Duration)      {}
func (s *stubScrapeSharer) NeedsScrape(fwkdl.Endpoint, string) bool { return true }

type nonConsumingSyncer struct{}

func (s *nonConsumingSyncer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "redis-syncer", Name: "redis"}
}

func peersRawConfig(ref string) *configapiv1.EndpointPickerConfig {
	return &configapiv1.EndpointPickerConfig{
		DataLayer: &configapiv1.DataLayerConfig{
			Discovery: &configapiv1.DiscoveryConfig{
				Peers: &configapiv1.PeerDiscoveryConfig{PluginRef: ref},
			},
		},
	}
}

func TestSetupPeerDiscovery(t *testing.T) {
	t.Run("connects_store_to_consumer_and_adds_runnable", func(t *testing.T) {
		disc := newStubPeerDiscovery()
		syncer := &peerConsumingSyncer{}
		h := fwkplugin.NewEppHandle(t.Context(), nil)
		h.AddPlugin("my-peers", disc)
		h.SetCrossReplicaSyncer(syncer)
		mgr := &addOnlyManager{}

		require.NoError(t, SetupPeerDiscovery(mgr, h, peersRawConfig("my-peers"), "pool-ns", logr.Discard()))
		require.Len(t, mgr.added, 1)
		require.NotNil(t, syncer.source)
		assert.Empty(t, syncer.source.Peers())
		assert.Zero(t, syncer.source.SelfID(), "the stub discovery reports no ID")
		assert.Equal(t, disc.Ready(), syncer.source.Ready())

		ctx, cancel := context.WithCancel(t.Context())
		errCh := make(chan error, 1)
		go func() { errCh <- mgr.added[0].Start(ctx) }()
		<-disc.started

		disc.mu.Lock()
		notifier := disc.notifier
		disc.mu.Unlock()
		notifier.Upsert(&fwkdl.PeerMetadata{
			ID:      types.NamespacedName{Namespace: "pool-ns", Name: "epp-1"},
			Address: "10.0.0.1",
			Port:    "9002",
		})
		require.Len(t, syncer.source.Peers(), 1)
		assert.Equal(t, "10.0.0.1", syncer.source.Peers()[0].Address)

		cancel()
		require.NoError(t, <-errCh)
	})

	t.Run("nil_config_and_non_consumer_syncer", func(t *testing.T) {
		h := fwkplugin.NewEppHandle(t.Context(), nil)
		h.SetCrossReplicaSyncer(&nonConsumingSyncer{})
		mgr := &addOnlyManager{}

		require.NoError(t, SetupPeerDiscovery(mgr, h, nil, "pool-ns", logr.Discard()))
		assert.Empty(t, mgr.added)
	})

	t.Run("consumer_without_peers_config_rejected", func(t *testing.T) {
		h := fwkplugin.NewEppHandle(t.Context(), nil)
		h.SetCrossReplicaSyncer(&peerConsumingSyncer{})
		mgr := &addOnlyManager{}

		err := SetupPeerDiscovery(mgr, h, &configapiv1.EndpointPickerConfig{}, "pool-ns", logr.Discard())
		require.ErrorContains(t, err, "dataLayer.discovery.peers")
		assert.Empty(t, mgr.added)
	})

	t.Run("missing_or_wrong_plugin_rejected", func(t *testing.T) {
		h := fwkplugin.NewEppHandle(t.Context(), nil)
		h.AddPlugin("other", &nonConsumingSyncer{})

		_, err := ResolvePeerDiscovery(nil, peersRawConfig("missing"), "pool-ns")
		require.ErrorContains(t, err, "missing")

		_, err = ResolvePeerDiscovery(h, peersRawConfig("other"), "pool-ns")
		require.ErrorContains(t, err, "PeerDiscovery")
	})

	t.Run("k8s_peer_namespace_check", func(t *testing.T) {
		t.Setenv("NAMESPACE", "other-ns")
		params, err := json.Marshal(map[string]string{
			"selector":  "app=epp",
			"port":      "9002",
			"namespace": "other-ns",
		})
		require.NoError(t, err)
		p, err := k8speer.Factory("peer-disc", fwkplugin.StrictDecoder(params), nil)
		require.NoError(t, err)

		h := fwkplugin.NewEppHandle(t.Context(), nil)
		h.AddPlugin("peer-disc", p)

		_, err = ResolvePeerDiscovery(h, peersRawConfig("peer-disc"), "pool-ns")
		require.ErrorContains(t, err, "must match pool namespace")

		disc, err := ResolvePeerDiscovery(h, peersRawConfig("peer-disc"), "other-ns")
		require.NoError(t, err)
		assert.Same(t, p, disc)
	})

	t.Run("consumer_sees_k8s_peer_self_id", func(t *testing.T) {
		t.Setenv("NAMESPACE", "pool-ns")
		t.Setenv("POD_NAME", "epp-0")
		params, err := json.Marshal(map[string]string{
			"selector":  "app=epp",
			"port":      "9002",
			"namespace": "pool-ns",
		})
		require.NoError(t, err)
		p, err := k8speer.Factory("peer-disc", fwkplugin.StrictDecoder(params), nil)
		require.NoError(t, err)
		syncer := &peerConsumingSyncer{}
		h := fwkplugin.NewEppHandle(t.Context(), nil)
		h.AddPlugin("peer-disc", p)
		h.SetCrossReplicaSyncer(syncer)

		require.NoError(t, SetupPeerDiscovery(&addOnlyManager{}, h, peersRawConfig("peer-disc"), "pool-ns", logr.Discard()))
		require.NotNil(t, syncer.source)
		assert.Equal(t, types.NamespacedName{Namespace: "pool-ns", Name: "epp-0"}, syncer.source.SelfID())
	})

	t.Run("non_k8s_mode_keeps_cluster_free_plugin_and_rejects_k8s_peer_consumer", func(t *testing.T) {
		disc := newStubPeerDiscovery()
		h := fwkplugin.NewEppHandle(t.Context(), nil)
		h.AddPlugin("my-peers", disc)
		h.SetCrossReplicaSyncer(&peerConsumingSyncer{})
		got, err := nonK8sPeerDiscovery(h, peersRawConfig("my-peers"))
		require.NoError(t, err)
		assert.Same(t, disc, got)

		t.Setenv("NAMESPACE", "pool-ns")
		params, err := json.Marshal(map[string]string{"selector": "app=epp", "port": "9002", "namespace": "pool-ns"})
		require.NoError(t, err)
		p, err := k8speer.Factory("peer-disc", fwkplugin.StrictDecoder(params), nil)
		require.NoError(t, err)

		h = fwkplugin.NewEppHandle(t.Context(), nil)
		h.AddPlugin("peer-disc", p)
		got, err = nonK8sPeerDiscovery(h, peersRawConfig("peer-disc"))
		require.NoError(t, err)
		assert.Nil(t, got, "k8s-peer-discovery with no consumer is skipped")

		h.SetCrossReplicaSyncer(&peerConsumingSyncer{})
		_, err = nonK8sPeerDiscovery(h, peersRawConfig("peer-disc"))
		require.ErrorContains(t, err, "k8s-peer-discovery needs Kubernetes discovery")
	})

	t.Run("scrape_sharer_receives_peers", func(t *testing.T) {
		h := fwkplugin.NewEppHandle(t.Context(), nil)
		h.AddPlugin("my-peers", newStubPeerDiscovery())
		sharing, local := &stubScrapeSharer{shares: true}, &stubScrapeSharer{}
		h.AddPlugin("sharing", sharing)
		h.AddPlugin("local", local)

		require.NoError(t, SetupPeerDiscovery(&addOnlyManager{}, h, peersRawConfig("my-peers"), "pool-ns", logr.Discard()))
		assert.NotNil(t, sharing.source)
		assert.Nil(t, local.source, "sharing is off")
	})

	t.Run("extra_syncer_peer_consumer_requires_and_receives_peers", func(t *testing.T) {
		disc := newStubPeerDiscovery()
		fcSyncer := &peerConsumingSyncer{}
		h := fwkplugin.NewEppHandle(t.Context(), nil)
		h.AddPlugin("my-peers", disc)
		mgr := &addOnlyManager{}

		// Flow-control-only PeerConsumer requires dataLayer.discovery.peers.
		err := SetupPeerDiscovery(mgr, h, &configapiv1.EndpointPickerConfig{}, "pool-ns", logr.Discard(), fcSyncer)
		require.ErrorContains(t, err, "dataLayer.discovery.peers")
		assert.Empty(t, mgr.added)

		// When peers are configured, the flow-control-only PeerConsumer receives the peer store.
		require.NoError(t, SetupPeerDiscovery(mgr, h, peersRawConfig("my-peers"), "pool-ns", logr.Discard(), fcSyncer))
		require.Len(t, mgr.added, 1)
		assert.NotNil(t, fcSyncer.source)
	})
}

// newP2PSyncer returns a p2p-syncer. withTLS configures it with a self-signed
// certificate of the pod epp-0 in pool-ns.
func newP2PSyncer(t *testing.T, withTLS bool) fwkplugin.Plugin {
	t.Helper()
	params := map[string]any{"port": "9002"}
	if withTLS {
		key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
		require.NoError(t, err)
		template := &x509.Certificate{SerialNumber: big.NewInt(1), DNSNames: []string{"epp-0.pool-ns.pod.cluster.local"}}
		cert, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
		require.NoError(t, err)
		keyDER, err := x509.MarshalPKCS8PrivateKey(key)
		require.NoError(t, err)
		certPath, keyPath := filepath.Join(t.TempDir(), "tls.crt"), filepath.Join(t.TempDir(), "tls.key")
		require.NoError(t, os.WriteFile(certPath, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: cert}), 0o600))
		require.NoError(t, os.WriteFile(keyPath, pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER}), 0o600))
		params["tls"] = map[string]any{"certPath": certPath, "keyPath": keyPath, "caCertPath": certPath}
	}
	raw, err := json.Marshal(params)
	require.NoError(t, err)
	handle := fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(prometheus.NewRegistry()))
	syncer, err := p2p.P2PSyncerFactory("syncer", fwkplugin.StrictDecoder(raw), handle)
	require.NoError(t, err)
	return syncer
}

// p2p-syncer TLS checks the namespace and pod name of a peer, and
// dns-peer-discovery knows only its IP address.
func TestResolvePeerDiscovery_P2PSyncerTLS(t *testing.T) {
	t.Setenv("NAMESPACE", "pool-ns")
	dns, err := dnspeer.Factory("peers", fwkplugin.StrictDecoder(json.RawMessage(`{"hostname":"epp-peers","port":"9002"}`)), nil)
	require.NoError(t, err)
	k8s, err := k8speer.Factory("peers", fwkplugin.StrictDecoder(json.RawMessage(`{"selector":"app=epp","port":"9002","namespace":"pool-ns"}`)), nil)
	require.NoError(t, err)
	plain, withTLS := newP2PSyncer(t, false), newP2PSyncer(t, true)

	resolve := func(t *testing.T, peers, dataLayerSyncer, flowControlSyncer fwkplugin.Plugin) (fwkdl.PeerDiscovery, error) {
		h := fwkplugin.NewEppHandle(t.Context(), nil)
		h.AddPlugin("peers", peers)
		h.SetCrossReplicaSyncer(dataLayerSyncer)
		return ResolvePeerDiscovery(h, peersRawConfig("peers"), "pool-ns", flowControlSyncer)
	}

	for _, tc := range []struct {
		name                               string
		dataLayerSyncer, flowControlSyncer fwkplugin.Plugin
	}{
		{name: "dns_with_tls_on_the_data_layer_syncer", dataLayerSyncer: withTLS},
		{name: "dns_with_tls_on_the_flow_control_syncer", dataLayerSyncer: plain, flowControlSyncer: withTLS},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := resolve(t, dns, tc.dataLayerSyncer, tc.flowControlSyncer)
			require.EqualError(t, err, `peerDiscovery: plugin "peers" of type dns-peer-discovery cannot be used with p2p-syncer TLS because it sets IP peer IDs without namespace/pod identity`)
		})
	}

	for _, tc := range []struct {
		name          string
		peers, syncer fwkplugin.Plugin
	}{
		{name: "dns_without_tls", peers: dns, syncer: plain},
		{name: "k8s_with_tls", peers: k8s, syncer: withTLS},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := resolve(t, tc.peers, tc.syncer, tc.syncer)
			require.NoError(t, err)
			assert.Same(t, tc.peers, got)
		})
	}
}

type dynamicUncomparablePlugin struct {
	extra any
}

func (dynamicUncomparablePlugin) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "dynamic-uncomparable", Name: "dynamic-uncomparable"}
}

func TestSamePlugin_DynamicUncomparableValue(t *testing.T) {
	a := dynamicUncomparablePlugin{extra: []int{1}}
	b := dynamicUncomparablePlugin{extra: []int{1}}
	assert.NotPanics(t, func() {
		assert.False(t, samePlugin(a, b))
	})
	c := dynamicUncomparablePlugin{extra: 1}
	assert.True(t, samePlugin(c, dynamicUncomparablePlugin{extra: 1}))
}
