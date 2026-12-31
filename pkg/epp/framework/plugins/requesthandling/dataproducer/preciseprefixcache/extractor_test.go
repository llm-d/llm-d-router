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

package preciseprefixcache

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-zeromq/zmq4"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/peer"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"k8s.io/apimachinery/pkg/labels"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	srckvevents "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
)

// Avoid a -race ding from subscriber goroutines writing through a t-bound
// logger after t.Run cleanup.
func discardCtx(t *testing.T) context.Context {
	t.Helper()
	return log.IntoContext(context.Background(), logr.Discard())
}

func newExtractorProducer(t *testing.T, discoverPods bool) *Producer {
	t.Helper()

	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = discoverPods
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557

	pool, err := kvevents.NewPool(cfg, nil, nil, nil)
	require.NoError(t, err)

	return &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: kvevents.NewSubscriberManager(pool),
		kvEventsConfig:     cfg,
		kvCacheIndexer:     &fakeKVCacheIndexer{index: &fakeKVBlockIndex{}},
		subscriberCtx:      context.Background(),
	}
}

func newEndpoint(name, addr string) fwkdl.Endpoint {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "ns", Name: name},
		Address: addr,
		Port:    "8080",
	}, nil)
}

func TestProducer_EndpointExtractor_InterfaceContract(t *testing.T) {
	ctx := discardCtx(t)
	p := newExtractorProducer(t, true)
	defer p.subscribersManager.Shutdown(ctx)

	var _ fwkdl.EndpointExtractor = p
	assert.True(t, reflect.TypeOf(p).Implements(reflect.TypeFor[fwkdl.EndpointExtractor]()))
}

func TestProducer_ExtractEndpoint_AddAndDelete(t *testing.T) {
	ctx := discardCtx(t)
	p := newExtractorProducer(t, true)
	defer p.subscribersManager.Shutdown(ctx)

	ep := newEndpoint("pod-a", "10.0.0.1")
	wantKey := "ns/pod-a"
	wantEndpoint := "tcp://10.0.0.1:5557"

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type:     fwkdl.EventAddOrUpdate,
		Endpoint: ep,
	}))

	ids, endpoints := p.subscribersManager.GetActiveSubscribers()
	require.Equal(t, []string{wantKey}, ids)
	require.Equal(t, []string{wantEndpoint}, endpoints)

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type:     fwkdl.EventAddOrUpdate,
		Endpoint: ep,
	}))
	ids, _ = p.subscribersManager.GetActiveSubscribers()
	assert.Len(t, ids, 1, "duplicate add must not create a second subscriber")

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type:     fwkdl.EventDelete,
		Endpoint: ep,
	}))
	ids, _ = p.subscribersManager.GetActiveSubscribers()
	assert.Empty(t, ids)
}

// DiscoverPods=false → global-socket mode, per-pod discovery off.
func TestProducer_ExtractEndpoint_DiscoverPodsDisabledIsNoOp(t *testing.T) {
	ctx := discardCtx(t)
	p := newExtractorProducer(t, false)
	defer p.subscribersManager.Shutdown(ctx)

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type:     fwkdl.EventAddOrUpdate,
		Endpoint: newEndpoint("pod-a", "10.0.0.1"),
	}))

	ids, _ := p.subscribersManager.GetActiveSubscribers()
	assert.Empty(t, ids)
}

func TestProducer_ExtractEndpoint_IgnoresMissingMetadata(t *testing.T) {
	ctx := discardCtx(t)
	p := newExtractorProducer(t, true)
	defer p.subscribersManager.Shutdown(ctx)

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a"},
	}, nil)

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type:     fwkdl.EventAddOrUpdate,
		Endpoint: ep,
	}))

	ids, _ := p.subscribersManager.GetActiveSubscribers()
	assert.Empty(t, ids)
}

// Regression: subscribers must survive request-ctx cancellation.
func TestProducer_EnsureSubscriber_SurvivesRequestCtxCancel(t *testing.T) {
	p := newExtractorProducer(t, true)
	defer p.subscribersManager.Shutdown(context.Background())

	reqCtx, cancel := context.WithCancel(context.Background())

	require.NoError(t, p.ensureSubscriber(reqCtx, &fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a"},
		Address: "10.0.0.1", Port: "8080",
	}))

	cancel()

	ids, _ := p.subscribersManager.GetActiveSubscribers()
	assert.ElementsMatch(t, []string{"ns/pod-a"}, ids)
}

// Per-rank subscribers at SocketPort + RankIndex (vLLM offset_endpoint_port).
func TestProducer_ExtractEndpoint_OffsetsZMQPortByRankIndex(t *testing.T) {
	ctx := discardCtx(t)
	p := newExtractorProducer(t, true)
	defer p.subscribersManager.Shutdown(ctx)

	endpoints := []struct {
		name    string
		address string
		rank    int
		wantZMQ string
	}{
		{name: "pod-a-rank-0", address: "10.0.0.1", rank: 0, wantZMQ: "tcp://10.0.0.1:5557"},
		{name: "pod-a-rank-1", address: "10.0.0.1", rank: 1, wantZMQ: "tcp://10.0.0.1:5558"},
		{name: "pod-a-rank-2", address: "10.0.0.1", rank: 2, wantZMQ: "tcp://10.0.0.1:5559"},
		{name: "pod-v6-rank-0", address: "fd00::1", rank: 0, wantZMQ: "tcp://[fd00::1]:5557"},
		{name: "pod-v6-rank-1", address: "fd00::1", rank: 1, wantZMQ: "tcp://[fd00::1]:5558"},
	}

	for _, ep := range endpoints {
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
			Type: fwkdl.EventAddOrUpdate,
			Endpoint: fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
				ID:        k8stypes.NamespacedName{Namespace: "ns", Name: ep.name},
				Address:   ep.address,
				Port:      "8080",
				RankIndex: ep.rank,
			}, nil),
		}))
	}

	ids, zmqEndpoints := p.subscribersManager.GetActiveSubscribers()
	gotByID := make(map[string]string, len(ids))
	for i, id := range ids {
		gotByID[id] = zmqEndpoints[i]
	}
	for _, ep := range endpoints {
		key := "ns/" + ep.name
		assert.Equal(t, ep.wantZMQ, gotByID[key],
			"rank %d must subscribe at SocketPort + rank", ep.rank)
	}
}

func TestProducer_EnsureSubscriber_PassesServingEndpoint(t *testing.T) {
	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = true
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557

	subscribers := &fakeSubscriberManager{}
	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: subscribers,
		kvEventsConfig:     cfg,
		subscriberCtx:      context.Background(),
	}

	require.NoError(t, p.ensureSubscriber(context.Background(), &fwkdl.EndpointMetadata{
		ID:        k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a-rank-3"},
		Address:   "10.0.0.1",
		Port:      "8003",
		RankIndex: 3,
	}))

	assert.Equal(t, []string{"ns/pod-a-rank-3"}, subscribers.ids)
	assert.Equal(t, []string{"10.0.0.1:8003"}, subscribers.sourceEndpoints)
	assert.Equal(t, []string{"tcp://10.0.0.1:5560"}, subscribers.endpoints)
}

// IPv6 addresses must be bracketed in the zmq endpoint.
func TestProducer_EnsureSubscriber_IPv6BracketsEndpoint(t *testing.T) {
	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = true
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557

	subscribers := &fakeSubscriberManager{}
	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: subscribers,
		kvEventsConfig:     cfg,
		subscriberCtx:      context.Background(),
	}

	require.NoError(t, p.ensureSubscriber(context.Background(), &fwkdl.EndpointMetadata{
		ID:        k8stypes.NamespacedName{Namespace: "ns", Name: "pod-v6"},
		Address:   "fd00::1",
		Port:      "8080",
		RankIndex: 0,
	}))

	assert.Equal(t, []string{"tcp://[fd00::1]:5557"}, subscribers.endpoints)
	assert.Equal(t, []string{"fd00::1:8080"}, subscribers.sourceEndpoints)
}

type blockingServerInfo struct {
	apiv1.UnimplementedSglangServiceServer
	requests chan context.Context
}

func (s *blockingServerInfo) GetServerInfo(
	ctx context.Context, _ *apiv1.GetServerInfoRequest,
) (*apiv1.GetServerInfoResponse, error) {
	s.requests <- ctx
	<-ctx.Done()
	return nil, ctx.Err()
}

func TestProducer_ExtractCancelsGRPCLookupOnDelete(t *testing.T) {
	server := &blockingServerInfo{requests: make(chan context.Context, 1)}
	addr := grpctest.StartGRPCServer(t, func(gs *grpc.Server) {
		apiv1.RegisterSglangServiceServer(gs, server)
	})
	host, port, err := net.SplitHostPort(addr)
	require.NoError(t, err)
	grpcPort, err := strconv.Atoi(port)
	require.NoError(t, err)

	p := newExtractorProducer(t, true)
	p.subscriberCtx = t.Context()
	p.kvEventsConfig.PodDiscoveryConfig.GrpcBasePort = grpcPort - 1
	defer p.subscribersManager.Shutdown(t.Context())
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:        k8stypes.NamespacedName{Name: "pod-rank-1"},
		Address:   host,
		RankIndex: 1,
	}, nil)
	queryCtx, cancel := context.WithCancel(t.Context())
	cancel()
	require.NoError(t, p.Extract(queryCtx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate, Endpoint: ep,
	}))

	var requestCtx context.Context
	select {
	case requestCtx = <-server.requests:
	case <-time.After(5 * time.Second):
		t.Fatal("GetServerInfo did not start")
	}
	require.NoError(t, requestCtx.Err())
	require.NoError(t, p.Extract(t.Context(), fwkdl.EndpointEvent{
		Type: fwkdl.EventDelete, Endpoint: ep,
	}))
	select {
	case <-requestCtx.Done():
		require.ErrorIs(t, requestCtx.Err(), context.Canceled)
	case <-time.After(time.Second):
		t.Fatal("removing the endpoint did not cancel GetServerInfo")
	}
	ids, _ := p.subscribersManager.GetActiveSubscribers()
	require.Empty(t, ids)
}

// RankIndex=0 must dial the base SocketPort unchanged.
func TestProducer_ExtractEndpoint_SingleRankUsesBaseSocketPort(t *testing.T) {
	ctx := discardCtx(t)
	p := newExtractorProducer(t, true)
	defer p.subscribersManager.Shutdown(ctx)

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate,
		Endpoint: fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a"},
			Address: "10.0.0.1",
			Port:    "8080",
			// RankIndex stays at its zero value.
		}, nil),
	}))

	_, zmqEndpoints := p.subscribersManager.GetActiveSubscribers()
	assert.Equal(t, []string{"tcp://10.0.0.1:5557"}, zmqEndpoints,
		"single-rank pod (RankIndex=0) must dial the base SocketPort")
}

// EventDelete clears index entries for the removed pod's address.
func TestProducer_ExtractEndpoint_DeleteClearsIndex(t *testing.T) {
	ctx := discardCtx(t)

	clearedPod := make(chan string, 1)
	fakeIndex := &fakeKVBlockIndex{
		clearFn: func(_ context.Context, podIdentifier string) error {
			clearedPod <- podIdentifier
			return nil
		},
	}
	fakeIndexer := &fakeKVCacheIndexer{index: fakeIndex}

	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = true
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557
	pool, err := kvevents.NewPool(cfg, fakeIndex, nil, nil)
	require.NoError(t, err)
	pool.Start(ctx)
	defer pool.Shutdown(ctx)

	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: kvevents.NewSubscriberManager(pool),
		kvEventsConfig:     cfg,
		kvCacheIndexer:     fakeIndexer,
		subscriberCtx:      context.Background(),
	}
	defer p.subscribersManager.Shutdown(ctx)

	ep := newEndpoint("pod-clear", "10.0.0.99")

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type:     fwkdl.EventAddOrUpdate,
		Endpoint: ep,
	}))

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type:     fwkdl.EventDelete,
		Endpoint: ep,
	}))

	select {
	case got := <-clearedPod:
		assert.Equal(t, "10.0.0.99:8080", got, "index should be cleared using pod IP:Port matching PodIdentifier format")
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for removed pod index state to clear")
	}

	ids, _ := p.subscribersManager.GetActiveSubscribers()
	assert.Empty(t, ids)
}

// Delete by NamespacedName must work even when the event has no address.
func TestProducer_ExtractEndpoint_DeleteWithMissingAddressRemovesExistingSubscriber(t *testing.T) {
	ctx := discardCtx(t)
	p := newExtractorProducer(t, true)
	defer p.subscribersManager.Shutdown(ctx)

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type:     fwkdl.EventAddOrUpdate,
		Endpoint: newEndpoint("pod-a", "10.0.0.1"),
	}))

	ids, _ := p.subscribersManager.GetActiveSubscribers()
	require.Len(t, ids, 1)

	deleteEndpoint := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a"},
	}, nil)

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type:     fwkdl.EventDelete,
		Endpoint: deleteEndpoint,
	}))

	ids, _ = p.subscribersManager.GetActiveSubscribers()
	assert.Empty(t, ids)
}

func TestPluginFactory_PodLabelSelectorDefaults(t *testing.T) {
	cases := []struct {
		name           string
		parameters     string
		wantSubscribed bool
	}{
		{name: "no parameters", wantSubscribed: true},
		{name: "empty parameters", parameters: `{}`, wantSubscribed: true},
		{name: "discovery enabled", parameters: `{"kvEventsConfig":{"discoverPods":true}}`, wantSubscribed: true},
		{name: "socket configured", parameters: `{"kvEventsConfig":{"podDiscoveryConfig":{"socketPort":5557}}}`, wantSubscribed: true},
		{name: "empty selector", parameters: `{"kvEventsConfig":{"podDiscoveryConfig":{"podLabelSelector":""}}}`, wantSubscribed: true},
		{name: "explicit selector", parameters: `{"kvEventsConfig":{"podDiscoveryConfig":{"podLabelSelector":"llm-d.ai/inference-serving=true"}}}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(discardCtx(t))
			defer cancel()
			handle := plugin.NewEppHandle(ctx, nil)
			result, err := PluginFactory(PluginType, plugin.StrictDecoder(json.RawMessage(tc.parameters)), handle)
			require.NoError(t, err)
			p := result.(*Producer)
			defer p.subscribersManager.Shutdown(ctx)

			require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
				Type: fwkdl.EventAddOrUpdate, Endpoint: newEndpoint("unlabeled", "10.0.0.1"),
			}))
			ids, _ := p.subscribersManager.GetActiveSubscribers()
			if tc.wantSubscribed {
				assert.Equal(t, []string{"ns/unlabeled"}, ids)
			} else {
				assert.Empty(t, ids)
			}
		})
	}
}

func TestNew_PodLabelSelector(t *testing.T) {
	cases := []struct {
		name         string
		selector     string
		discoverPods bool
		wantIDs      []string
		wantErr      bool
	}{
		{name: "equality selector", selector: "llm-d.ai/role=prefill", discoverPods: true, wantIDs: []string{"ns/prefill"}},
		{name: "set selector", selector: "llm-d.ai/role in (prefill,decode)", discoverPods: true, wantIDs: []string{"ns/prefill", "ns/decode"}},
		{name: "empty selector", discoverPods: true, wantIDs: []string{"ns/prefill", "ns/decode", "ns/unlabeled"}},
		{name: "invalid selector", selector: "llm-d.ai/role===", discoverPods: true, wantErr: true},
		{name: "discovery disabled", selector: "llm-d.ai/role==="},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(discardCtx(t))
			defer cancel()
			indexerConfig, err := kvcache.NewDefaultConfig()
			require.NoError(t, err)
			cfg := kvevents.DefaultConfig()
			cfg.DiscoverPods = tc.discoverPods
			cfg.PodDiscoveryConfig.PodLabelSelector = tc.selector
			p, err := New(ctx, PluginType, PluginConfig{IndexerConfig: indexerConfig, KVEventsConfig: cfg})
			if tc.wantErr {
				require.ErrorContains(t, err, "kvEventsConfig.podDiscoveryConfig.podLabelSelector")
				return
			}
			require.NoError(t, err)
			defer p.subscribersManager.Shutdown(ctx)

			for _, endpoint := range []struct {
				name   string
				labels map[string]string
			}{
				{name: "prefill", labels: map[string]string{"llm-d.ai/role": "prefill"}},
				{name: "decode", labels: map[string]string{"llm-d.ai/role": "decode"}},
				{name: "unlabeled"},
			} {
				require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
					Type: fwkdl.EventAddOrUpdate,
					Endpoint: fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
						ID:      k8stypes.NamespacedName{Namespace: "ns", Name: endpoint.name},
						Address: "10.0.0.1",
						Port:    "8080",
						Labels:  endpoint.labels,
					}, nil),
				}))
			}
			ids, _ := p.subscribersManager.GetActiveSubscribers()
			assert.ElementsMatch(t, tc.wantIDs, ids)
		})
	}
}

func TestProducer_ExtractEndpoint_ExcludedUpdatesManageSubscriber(t *testing.T) {
	ctx := discardCtx(t)
	p := newExtractorProducer(t, true)
	defer p.subscribersManager.Shutdown(ctx)
	p.podSelector = labels.SelectorFromSet(labels.Set{"llm-d.ai/role": "prefill"})

	steps := []struct {
		name            string
		eventType       fwkdl.EventType
		role            string
		wantSubscribers int
	}{
		{name: "excluded add", eventType: fwkdl.EventAddOrUpdate, role: "decode"},
		{name: "excluded update", eventType: fwkdl.EventAddOrUpdate, role: "decode"},
		{name: "matching update", eventType: fwkdl.EventAddOrUpdate, role: "prefill", wantSubscribers: 1},
		{name: "subscriber removed", eventType: fwkdl.EventAddOrUpdate, role: "decode"},
		{name: "repeated excluded update", eventType: fwkdl.EventAddOrUpdate, role: "decode"},
		{name: "delete without subscriber", eventType: fwkdl.EventDelete, role: "decode"},
	}
	for _, step := range steps {
		require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
			Type: step.eventType,
			Endpoint: fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
				ID:      k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a"},
				Address: "10.0.0.1",
				Port:    "8080",
				Labels:  map[string]string{"llm-d.ai/role": step.role},
			}, nil),
		}), step.name)
		ids, _ := p.subscribersManager.GetActiveSubscribers()
		assert.Len(t, ids, step.wantSubscribers, step.name)
	}
}

func TestProducer_ExtractEndpoint_PodLabelSelectorCleanup(t *testing.T) {
	cases := []struct {
		name      string
		eventType fwkdl.EventType
		labels    map[string]string
		address   string
	}{
		{name: "update with nonmatching labels", eventType: fwkdl.EventAddOrUpdate, labels: map[string]string{"llm-d.ai/role": "decode"}, address: "10.0.0.1"},
		{name: "update without labels", eventType: fwkdl.EventAddOrUpdate, address: "10.0.0.1"},
		{name: "delete with matching labels", eventType: fwkdl.EventDelete, labels: map[string]string{"llm-d.ai/role": "prefill"}, address: "10.0.0.1"},
		{name: "delete with nonmatching labels", eventType: fwkdl.EventDelete, labels: map[string]string{"llm-d.ai/role": "decode"}, address: "10.0.0.1"},
		{name: "delete without labels", eventType: fwkdl.EventDelete, address: "10.0.0.1"},
		{name: "delete with only ID", eventType: fwkdl.EventDelete},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := discardCtx(t)
			p := newExtractorProducer(t, true)
			defer p.subscribersManager.Shutdown(ctx)
			p.podSelector = labels.SelectorFromSet(labels.Set{"llm-d.ai/role": "prefill"})
			ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
				ID:      k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a"},
				Address: "10.0.0.1",
				Port:    "8080",
				Labels:  map[string]string{"llm-d.ai/role": "prefill"},
			}, nil)
			require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
			ids, _ := p.subscribersManager.GetActiveSubscribers()
			require.Equal(t, []string{"ns/pod-a"}, ids)

			require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
				Type: tc.eventType,
				Endpoint: fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
					ID:      ep.GetMetadata().ID,
					Address: tc.address,
					Port:    "8080",
					Labels:  tc.labels,
				}, nil),
			}))
			ids, _ = p.subscribersManager.GetActiveSubscribers()
			assert.Empty(t, ids)

			if tc.eventType == fwkdl.EventAddOrUpdate {
				require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
				ids, _ = p.subscribersManager.GetActiveSubscribers()
				assert.Equal(t, []string{"ns/pod-a"}, ids)
			}
		})
	}
}

func TestProducer_EnsureSubscriber_RankEndpointSourceIncludesRank(t *testing.T) {
	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = true
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557

	subscribers := &fakeSubscriberManager{}
	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: subscribers,
		kvEventsConfig:     cfg,
		subscriberCtx:      context.Background(),
	}

	require.NoError(t, p.ensureSubscriber(context.Background(), &fwkdl.EndpointMetadata{
		ID:           k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a-rank-1"},
		Address:      "10.0.0.1",
		Port:         "8000",
		RankIndex:    1,
		RankByHeader: true,
	}))

	assert.Equal(t, []string{"10.0.0.1:8000/rank-1"}, subscribers.sourceEndpoints)
	assert.Equal(t, []string{"tcp://10.0.0.1:5558"}, subscribers.endpoints)
}

// vLLM offsets each engine's publisher ports by its global data-parallel rank,
// so a rank endpoint of a group spanning pods dials socketPort + global rank.
func TestProducer_EnsureSubscriber_RankEndpointDialsGlobalRank(t *testing.T) {
	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = true
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557
	cfg.PodDiscoveryConfig.SnapshotSocketPort = 5600

	subscribers := &fakeSubscriberManager{}
	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: subscribers,
		kvEventsConfig:     cfg,
		subscriberCtx:      context.Background(),
	}

	require.NoError(t, p.ensureSubscriber(context.Background(), &fwkdl.EndpointMetadata{
		ID:           k8stypes.NamespacedName{Namespace: "ns", Name: "pod-b-rank-3"},
		Address:      "10.0.0.2",
		Port:         "8000",
		RankIndex:    11,
		RankByHeader: true,
	}))

	assert.Equal(t, []string{"tcp://10.0.0.2:5568"}, subscribers.endpoints)
	assert.Equal(t, []string{"tcp://10.0.0.2:5611"}, subscribers.snapshotEndpoints)
}

// A deprecated replaySocketPort still decodes, and the subscriber recovers
// from the snapshot alone.
func TestProducer_EnsureSubscriber_IgnoresReplaySocketPort(t *testing.T) {
	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = true
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557
	cfg.PodDiscoveryConfig.ReplaySocketPort = 5558 //nolint:staticcheck // SA1019: exercising the deprecated field on purpose.
	cfg.PodDiscoveryConfig.SnapshotSocketPort = 5600

	subscribers := &fakeSubscriberManager{}
	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: subscribers,
		kvEventsConfig:     cfg,
		subscriberCtx:      context.Background(),
	}

	require.NoError(t, p.ensureSubscriber(context.Background(), &fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a"},
		Address: "10.0.0.1",
		Port:    "8000",
	}))

	assert.Equal(t, []string{"tcp://10.0.0.1:5600"}, subscribers.snapshotEndpoints)
}

const kvStreamTestModel = "stream-model"

type kvStreamFixture struct {
	vllmpb.UnimplementedControlServer
	vllmpb.UnimplementedKvEventsServer
	discovered     sync.Map
	sources        atomic.Pointer[vllmpb.GetKvEventSourcesResponse]
	model          atomic.Pointer[string]
	emptyDiscovery chan struct{}
	restart        chan struct{}
	out            [2]chan *vllmpb.SubscribeKvEventsResponse
	starts         [2]atomic.Int32
	stopped        [2]chan struct{}
}

func (f *kvStreamFixture) GetKvEventSources(ctx context.Context, _ *vllmpb.GetKvEventSourcesRequest) (*vllmpb.GetKvEventSourcesResponse, error) {
	p, _ := peer.FromContext(ctx)
	f.discovered.Store(p.Addr.String(), true)
	if sources := f.sources.Load(); sources != nil {
		if len(sources.GetSources()) == 0 {
			select {
			case f.emptyDiscovery <- struct{}{}:
			default:
			}
		}
		return sources, nil
	}
	return &vllmpb.GetKvEventSourcesResponse{Sources: []*vllmpb.KvEventSource{
		{Transport: "grpc", Encoding: "protobuf", SchemaVersion: 1, DataParallelRank: proto.Uint32(0)},
		{Transport: "grpc", Encoding: "protobuf", SchemaVersion: 1, DataParallelRank: proto.Uint32(1)},
	}}, nil
}

func (f *kvStreamFixture) GetModelInfo(context.Context, *vllmpb.GetModelInfoRequest) (*vllmpb.ModelInfo, error) {
	if model := f.model.Load(); model != nil {
		return &vllmpb.ModelInfo{ServedModelName: *model}, nil
	}
	return &vllmpb.ModelInfo{ServedModelName: kvStreamTestModel}, nil
}

func (f *kvStreamFixture) SubscribeKvEvents(req *vllmpb.SubscribeKvEventsRequest, stream vllmpb.KvEvents_SubscribeKvEventsServer) error {
	p, _ := peer.FromContext(stream.Context())
	if _, ok := f.discovered.Load(p.Addr.String()); !ok {
		return status.Error(codes.FailedPrecondition, "discover on the serving connection first")
	}
	rank := req.GetDataParallelRank()
	if rank >= uint32(len(f.out)) {
		return status.Error(codes.InvalidArgument, "unexpected rank")
	}
	f.starts[rank].Add(1)
	defer func() { f.stopped[rank] <- struct{}{} }()
	for {
		select {
		case <-stream.Context().Done():
			return stream.Send(kvStreamBatch(rank, 100, kvStreamStore(1)))
		case <-f.restart:
			return status.Error(codes.FailedPrecondition, "publisher restarting")
		case response := <-f.out[rank]:
			if err := stream.Send(response); err != nil {
				return err
			}
		}
	}
}

func kvStreamBatch(rank uint32, seq uint64, events ...*vllmpb.KvCacheEvent) *vllmpb.SubscribeKvEventsResponse {
	return &vllmpb.SubscribeKvEventsResponse{Item: &vllmpb.SubscribeKvEventsResponse_Batch{Batch: &vllmpb.KvEventBatch{
		SequenceNumber: seq, DataParallelRank: proto.Uint32(rank), Events: events,
	}}}
}

func kvStreamHash(id uint32) []*vllmpb.BlockHash {
	return []*vllmpb.BlockHash{{Value: &vllmpb.BlockHash_UnsignedValue{UnsignedValue: uint64(id)}}}
}

func kvStreamStore(id uint32) *vllmpb.KvCacheEvent {
	return &vllmpb.KvCacheEvent{Event: &vllmpb.KvCacheEvent_BlockStored{BlockStored: &vllmpb.BlockStored{
		BlockHashes: kvStreamHash(id), TokenIds: []uint32{id}, BlockSize: 1,
	}}}
}

func TestKVEventsConfiguredTransport(t *testing.T) {
	for _, transport := range []struct {
		name   string
		grpc   bool
		shared bool
	}{
		{name: "grpc_shared", grpc: true, shared: true},
		{name: "grpc_producer", grpc: true},
		{name: "default_zmq", shared: true},
	} {
		t.Run(transport.name, func(t *testing.T) {
			testKVEventsConfiguredTransport(t, transport.grpc, transport.shared)
		})
	}
}

func testKVEventsConfiguredTransport(t *testing.T, useGRPC, shared bool) {
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	handle := plugin.NewEppHandle(ctx, nil)

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	host, port, err := net.SplitHostPort(listener.Addr().String())
	require.NoError(t, err)
	server := grpc.NewServer()
	f := &kvStreamFixture{}
	pubs := make([]zmq4.Socket, 2)
	metadata := make([]*fwkdl.EndpointMetadata, 2)
	for rank := range metadata {
		f.out[rank] = make(chan *vllmpb.SubscribeKvEventsResponse, 16)
		f.stopped[rank] = make(chan struct{}, 16)
		pubs[rank] = zmq4.NewPub(ctx)
		t.Cleanup(func() { _ = pubs[rank].Close() })
		require.NoError(t, pubs[rank].Listen("tcp://127.0.0.1:0"))
		metadata[rank] = &fwkdl.EndpointMetadata{
			ID:      k8stypes.NamespacedName{Name: fmt.Sprintf("%s-rank-%d", strings.ReplaceAll(t.Name(), "/", "-"), rank)},
			Address: host, Port: port, RankIndex: rank, RankByHeader: true,
			ZMQPort: pubs[rank].Addr().(*net.TCPAddr).Port,
		}
	}
	vllmpb.RegisterControlServer(server, f)
	vllmpb.RegisterKvEventsServer(server, f)
	go func() { _ = server.Serve(listener) }()
	t.Cleanup(server.Stop)

	if useGRPC {
		directCtx, stopDirect := context.WithTimeout(ctx, 3*time.Second)
		defer stopDirect()
		conn, err := grpc.NewClient(listener.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
		require.NoError(t, err)
		t.Cleanup(func() { _ = conn.Close() })
		discovery, err := vllmpb.NewControlClient(conn).GetKvEventSources(directCtx, &vllmpb.GetKvEventSourcesRequest{})
		require.NoError(t, err)
		require.NotNil(t, discovery.GetSources()[0].DataParallelRank)
		stream, err := vllmpb.NewKvEventsClient(conn).SubscribeKvEvents(directCtx, &vllmpb.SubscribeKvEventsRequest{})
		require.NoError(t, err)
		f.out[0] <- kvStreamBatch(0, 1, kvStreamStore(1))
		first, err := stream.Recv()
		require.NoError(t, err)
		require.Equal(t, []uint32{1}, first.GetBatch().GetEvents()[0].GetBlockStored().GetTokenIds())
		stopDirect()
		select {
		case <-f.stopped[0]:
		case <-time.After(3 * time.Second):
			t.Fatal("direct client did not stop")
		}
	}

	params := `{"podDiscoveryConfig":{"podLabelSelector":""}}`
	if useGRPC {
		params = `{"transport":"grpc","podDiscoveryConfig":{"podLabelSelector":""}}`
	}
	producerParams := `"kvEventsConfig":` + params
	var extractor fwkdl.EndpointExtractor
	if shared {
		source, err := srckvevents.Factory("events", json.NewDecoder(strings.NewReader(params)), handle)
		require.NoError(t, err)
		handle.AddPlugin("events", source)
		extractor = source.(*srckvevents.Source)
		producerParams = `"kvEventsSourceRef":"events"`
	}
	var producers []*Producer
	for _, name := range []string{"cache", "second-cache"} {
		instance, err := PluginFactory(name, json.NewDecoder(strings.NewReader(
			`{"tokenProcessorConfig":{"blockSizeTokens":1},`+producerParams+`}`)), handle)
		require.NoError(t, err)
		producers = append(producers, instance.(*Producer))
		if !shared {
			break
		}
	}
	producer := producers[0]
	if !shared {
		extractor = producer

	}
	notify := func(eventType fwkdl.EventType, rank int) {
		t.Helper()
		require.NoError(t, extractor.Extract(ctx, fwkdl.EndpointEvent{
			Type: eventType, Endpoint: fwkdl.NewEndpoint(metadata[rank], nil),
		}))
	}
	for rank := range metadata {
		notify(fwkdl.EventAddOrUpdate, rank)
		notify(fwkdl.EventAddOrUpdate, rank)
		if !useGRPC {
			require.Eventually(t, func() bool {
				return len(pubs[rank].(zmq4.Topics).Topics()) > 0
			}, 3*time.Second, 10*time.Millisecond)
		}
	}
	send := func(rank uint32, seq uint64, events ...*vllmpb.KvCacheEvent) {
		t.Helper()
		if useGRPC {
			f.out[rank] <- kvStreamBatch(rank, seq, events...)
			return
		}
		wire := make([]any, 0, len(events))
		for _, ev := range events {
			switch {
			case ev.GetBlockStored() != nil:
				store := ev.GetBlockStored()
				wire = append(wire, []any{"BlockStored", []uint64{store.GetBlockHashes()[0].GetUnsignedValue()}, nil, store.GetTokenIds(), 1, nil, nil, nil})
			case ev.GetBlockRemoved() != nil:
				wire = append(wire, []any{"BlockRemoved", []uint64{ev.GetBlockRemoved().GetBlockHashes()[0].GetUnsignedValue()}, nil})
			default:
				wire = append(wire, []any{"AllBlocksCleared"})
			}
		}
		payload, err := msgpack.Marshal([]any{1.0, wire, rank})
		require.NoError(t, err)
		require.NoError(t, pubs[rank].Send(zmq4.NewMsgFrom([]byte("kv@"+kvStreamTestModel), binary.BigEndian.AppendUint64(nil, seq), payload)))
	}
	tokens, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 1})
	require.NoError(t, err)
	ids := [...]uint32{1, 2, 3}
	keys := make([]kvblock.BlockHash, 0, len(ids))
	for _, id := range ids {
		key, err := tokens.TokensToKVBlockKeys(kvblock.EmptyBlockHash, []uint32{id}, kvStreamTestModel, nil)
		require.NoError(t, err)
		require.Len(t, key, 1)
		keys = append(keys, key[0])
	}
	expect := func(step string, want [2][3]bool) {
		t.Helper()
		require.EventuallyWithT(t, func(c *assert.CollectT) {
			for _, consumer := range producers {
				hits, err := consumer.kvCacheIndexer.KVBlockIndex().Lookup(ctx, keys, nil)
				if !assert.NoError(c, err) {
					return
				}
				var got [2][3]bool
				for i, key := range keys {
					for _, hit := range hits[key] {
						for rank, md := range metadata {
							if hit.PodIdentifier == srckvevents.PodIdentifier(md) {
								got[rank][i] = true
							}
						}
					}
				}
				assert.Equal(c, want, got, "%s: %s", consumer.TypedName(), step)
			}
		}, 3*time.Second, 10*time.Millisecond, step)
	}
	firstStore := kvStreamStore(1)
	if useGRPC {
		firstStore.GetBlockStored().Locality = proto.String(strings.Repeat("x", 4<<20))
	}
	send(0, 1, firstStore)
	send(1, 1, kvStreamStore(1))
	expect("configured stream stores on both ranks", [2][3]bool{{true}, {true}})

	remove := &vllmpb.KvCacheEvent{Event: &vllmpb.KvCacheEvent_BlockRemoved{BlockRemoved: &vllmpb.BlockRemoved{BlockHashes: kvStreamHash(1)}}}
	clearEvent := &vllmpb.KvCacheEvent{Event: &vllmpb.KvCacheEvent_AllBlocksCleared{AllBlocksCleared: &vllmpb.AllBlocksCleared{}}}
	send(0, 2, remove, kvStreamStore(2))
	expect("remove and store affect only rank zero", [2][3]bool{{false, true}, {true}})

	// Sequence 3 would remove block 2. A later live batch does not recover
	// the missed removal or discard existing state.
	send(0, 4, kvStreamStore(1))
	expect("forward gap leaves a stale block without a snapshot", [2][3]bool{{true, true}, {true}})
	if useGRPC {
		rankZero := metadata[0].ID.String()
		require.Equal(t, float64(1), testutil.ToFloat64(metrics.EventsSequenceGaps.WithLabelValues(rankZero)))
		require.Equal(t, float64(1), testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(rankZero)))
		// Neither a foreign rank nor a malformed suffix may apply a clear.
		f.out[0] <- kvStreamBatch(1, 5, clearEvent)
		send(0, 6, clearEvent, &vllmpb.KvCacheEvent{})
		malformedStore := &vllmpb.KvCacheEvent{}
		malformedStore.ProtoReflect().SetUnknown([]byte{0x08, 0x01})
		send(0, 6, clearEvent, malformedStore)
		badLookahead := kvStreamStore(3)
		badLookahead.GetBlockStored().LookaheadTokenIds = []*vllmpb.TokenIds{{Ids: []uint32{4}}, {Ids: []uint32{5}}}
		send(0, 7, clearEvent, badLookahead)
		large := kvStreamStore(3)
		large.GetBlockStored().Locality = proto.String(strings.Repeat("x", 16<<20))
		send(0, 8, clearEvent, large)
		require.Eventually(t, func() bool { return f.starts[0].Load() == 3 }, 3*time.Second, 10*time.Millisecond)
		select {
		case <-f.stopped[0]:
		case <-time.After(3 * time.Second):
			t.Fatal("disconnected stream did not exit")
		}
	} else {
		// A replacement publisher continues the sequence at the same socket.
		address := pubs[0].Addr().String()
		require.NoError(t, pubs[0].Close())
		pubs[0] = zmq4.NewPub(ctx)
		require.NoError(t, pubs[0].Listen("tcp://"+address))
		require.Eventually(t, func() bool {
			return len(pubs[0].(zmq4.Topics).Topics()) > 0
		}, 10*time.Second, 10*time.Millisecond)
	}
	send(0, 8, kvStreamStore(3))
	expect("the first new batch after reconnect retains state", [2][3]bool{{true, true, true}, {true}})
	send(0, 9, clearEvent, kvStreamStore(2))
	expect("clear removes stale state before the next store in the batch", [2][3]bool{{false, true}, {true}})
	if useGRPC {
		send(0, 9, clearEvent)
		send(0, 10, kvStreamStore(3))
		expect("duplicate clear does not remove a hit", [2][3]bool{{false, true, true}, {true}})
		send(0, 0, kvStreamStore(1))
		expect("rewind clears only the restarting rank", [2][3]bool{{true}, {true}})
	}
	notify(fwkdl.EventDelete, 0)
	if useGRPC {
		select {
		case <-f.stopped[0]:
		case <-time.After(3 * time.Second):
			t.Fatal("removed endpoint did not cancel its stream")
		}
		require.EqualValues(t, 3, f.starts[0].Load())
		require.EqualValues(t, 1, f.starts[1].Load())
		for _, pub := range pubs {
			require.Empty(t, pub.(zmq4.Topics).Topics(), "opt-in must not subscribe to ZMQ")
		}
	}
	send(1, 2, kvStreamStore(2))
	expect("retirement fences late events without affecting the other rank", [2][3]bool{{}, {true, true}})
	if useGRPC {
		cancel()
		select {
		case <-f.stopped[1]:
		case <-time.After(3 * time.Second):
			t.Fatal("plugin cancellation did not stop the remaining stream")
		}
		require.EqualValues(t, 1, f.starts[1].Load())
	}
}

type kvStreamBatchRecorder chan kvevents.EventSource

func (r kvStreamBatchRecorder) ProcessEvents(_ context.Context, source kvevents.EventSource, _ kvevents.EventBatch) error {
	r <- source
	return nil
}

func (kvStreamBatchRecorder) Reset(context.Context, kvevents.EventSource) error {
	return nil
}

func TestKVEventsServingStream(t *testing.T) {
	for _, name := range []string{"shared_endpoint_aliases", "mixed_endpoint_aliases", "mixed_endpoint_aliases_ranked_first", "recovers_after_rediscovery", "reconnect_reuses_sequence", "sparse_store_without_kind", "empty_sliding_window_store", "empty_mamba_store", "empty_sliding_window_mla_store", "empty_chunked_local_attention_store", "short_sliding_window_store", "short_sliding_window_mla_store", "short_mamba_store", "short_chunked_local_attention_store", "duplicate_keeps_layout"} {
		t.Run(name, func(t *testing.T) {
			ctx := t.Context()
			handle := plugin.NewEppHandle(ctx, nil)
			sourcePlugin, err := srckvevents.Factory("events", json.NewDecoder(strings.NewReader(
				`{"transport":"grpc","podDiscoveryConfig":{"podLabelSelector":""}}`)), handle)
			require.NoError(t, err)
			source := sourcePlugin.(*srckvevents.Source)
			handle.AddPlugin("events", source)
			instance, err := PluginFactory("cache", json.NewDecoder(strings.NewReader(
				`{"tokenProcessorConfig":{"blockSizeTokens":1},"kvEventsSourceRef":"events"}`)), handle)
			require.NoError(t, err)
			index := instance.(*Producer).kvCacheIndexer.KVBlockIndex()
			received := make(kvStreamBatchRecorder, 8)
			emptyKind, emptyStore := strings.CutPrefix(name, "empty_")
			emptyKind = strings.TrimSuffix(emptyKind, "_store")
			shortKind, shortStore := strings.CutPrefix(name, "short_")
			shortKind = strings.TrimSuffix(shortKind, "_store")
			if name == "sparse_store_without_kind" || name == "duplicate_keeps_layout" || emptyStore || shortStore {
				require.NoError(t, source.AddConsumer(plugin.TypedName{}, received))
			}

			listener, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			host, port, err := net.SplitHostPort(listener.Addr().String())
			require.NoError(t, err)
			server := grpc.NewServer()
			f := &kvStreamFixture{restart: make(chan struct{}, 1), emptyDiscovery: make(chan struct{}, 1)}
			for rank := range f.out {
				f.out[rank] = make(chan *vllmpb.SubscribeKvEventsResponse, 4)
				f.stopped[rank] = make(chan struct{}, 4)
			}
			advertise := func(rank uint32) {
				f.sources.Store(&vllmpb.GetKvEventSourcesResponse{Sources: []*vllmpb.KvEventSource{
					{Transport: "grpc", Encoding: "protobuf", SchemaVersion: 1, DataParallelRank: proto.Uint32(rank)},
				}})
			}
			advertise(0)
			vllmpb.RegisterControlServer(server, f)
			vllmpb.RegisterKvEventsServer(server, f)
			go func() { _ = server.Serve(listener) }()
			t.Cleanup(server.Stop)

			extract := func(eventType fwkdl.EventType, endpoint string, ranked bool) error {
				return source.Extract(ctx, fwkdl.EndpointEvent{
					Type: eventType,
					Endpoint: fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
						ID: k8stypes.NamespacedName{Name: endpoint}, Address: host, Port: port,
						RankByHeader: ranked,
					}, nil),
				})
			}
			notify := func(eventType fwkdl.EventType, endpoint string) {
				t.Helper()
				require.NoError(t, extract(eventType, endpoint, false))
			}
			tokens, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 1})
			require.NoError(t, err)
			expectHit := func(model string, id uint32, want bool) {
				t.Helper()
				keys, err := tokens.TokensToKVBlockKeys(kvblock.EmptyBlockHash, []uint32{id}, model, nil)
				require.NoError(t, err)
				require.EventuallyWithT(t, func(c *assert.CollectT) {
					hits, err := index.Lookup(ctx, keys, nil)
					if assert.NoError(c, err) {
						assert.Equal(c, want, len(hits[keys[0]]) > 0, "%s block %d", model, id)
					}
				}, 3*time.Second, 10*time.Millisecond)
			}

			groupedStore := func(id uint32, size int) *vllmpb.KvCacheEvent {
				event := kvStreamStore(id)
				store := event.GetBlockStored()
				store.BlockSize = uint32(size)
				store.TokenIds = make([]uint32, size)
				store.TokenIds[0] = id
				store.GroupIdx = proto.Uint32(0)
				store.KvCacheSpecKind = proto.String("full_attention")
				return event
			}
			rankedFirst := name == "mixed_endpoint_aliases_ranked_first"
			require.NoError(t, extract(fwkdl.EventAddOrUpdate, "primary", rankedFirst))
			waitSequence := func() uint64 {
				t.Helper()
				select {
				case batch := <-received:
					return batch.Sequence
				case <-time.After(3 * time.Second):
					t.Fatal("stream did not deliver the barrier batch")
					return 0
				}
			}
			if shortStore {
				// Two token blocks and one hash: vLLM skipped the other block.
				short := func(id uint32, kind string) *vllmpb.KvCacheEvent {
					event := groupedStore(id, 1)
					store := event.GetBlockStored()
					store.TokenIds = append(store.TokenIds, id+1)
					store.GroupIdx = proto.Uint32(1)
					store.KvCacheSpecKind = nil
					if kind != "" {
						store.KvCacheSpecKind = proto.String(kind)
					}
					return event
				}
				learn := groupedStore(1, 1)
				learn.GetBlockStored().GroupIdx = proto.Uint32(1)
				learn.GetBlockStored().KvCacheSpecKind = proto.String(shortKind)
				f.out[0] <- kvStreamBatch(0, 1, learn)
				f.out[0] <- kvStreamBatch(0, 2, short(2, ""))
				f.out[0] <- kvStreamBatch(0, 3, short(4, shortKind))
				f.out[0] <- kvStreamBatch(0, 4, groupedStore(6, 1))
				for _, want := range []uint64{1, 2, 3, 4} {
					require.Equal(t, want, waitSequence(), "a short %s store must keep its batch", shortKind)
				}
				return
			}
			if name == "duplicate_keeps_layout" {
				layout := func(kind string) *vllmpb.KvCacheEvent {
					event := groupedStore(1, 1)
					event.GetBlockStored().KvCacheSpecKind = proto.String(kind)
					return event
				}
				unhashed := groupedStore(2, 1)
				unhashed.GetBlockStored().BlockHashes = nil
				unhashed.GetBlockStored().KvCacheSpecKind = nil
				f.out[0] <- kvStreamBatch(0, 1, layout("full_attention"))
				f.out[0] <- kvStreamBatch(0, 1, layout("sliding_window"))
				f.out[0] <- kvStreamBatch(0, 2, unhashed)
				f.out[0] <- kvStreamBatch(0, 3, groupedStore(3, 1))
				require.EqualValues(t, 1, waitSequence())
				require.EqualValues(t, 3, waitSequence(), "a duplicate must not replace the learned layout")
				return
			}
			if emptyStore {
				// vLLM sends a store for a group even when it kept none of its blocks.
				empty := func(group uint32, kind string) *vllmpb.KvCacheEvent {
					event := groupedStore(9, 1)
					store := event.GetBlockStored()
					store.BlockHashes = nil
					store.GroupIdx = proto.Uint32(group)
					store.KvCacheSpecKind = proto.String(kind)
					return event
				}
				f.out[0] <- kvStreamBatch(0, 1, groupedStore(1, 1), empty(1, emptyKind))
				f.out[0] <- kvStreamBatch(0, 2, groupedStore(2, 1), empty(0, "full_attention"))
				f.out[0] <- kvStreamBatch(0, 3, groupedStore(3, 1))
				require.EqualValues(t, 1, waitSequence())
				require.EqualValues(t, 3, waitSequence(), "a dense store without hashes must reject its batch")
				expectHit(kvStreamTestModel, 1, true)
				expectHit(kvStreamTestModel, 2, false)
				expectHit(kvStreamTestModel, 3, true)
				return
			}
			if name == "sparse_store_without_kind" {
				sparse := func(id uint32, group uint32, kind *string) *vllmpb.KvCacheEvent {
					event := groupedStore(id, 1)
					store := event.GetBlockStored()
					store.GroupIdx = proto.Uint32(group)
					store.KvCacheSpecKind = kind
					store.TokenIds = append(store.TokenIds, id+1)
					return event
				}
				f.out[0] <- kvStreamBatch(0, 1, sparse(1, 0, proto.String("sliding_window")), kvStreamStore(2))
				require.EqualValues(t, 1, waitSequence())
				expectHit(kvStreamTestModel, 2, true)
				// A sparse store for the learned window group is valid without a kind.
				f.out[0] <- kvStreamBatch(0, 2, sparse(3, 0, nil))
				// An omitted kind on a dense group cannot bypass validation.
				dense := groupedStore(4, 1).GetBlockStored()
				dense.GroupIdx = proto.Uint32(1)
				sparseDense := sparse(4, 1, nil)
				clear := &vllmpb.KvCacheEvent{Event: &vllmpb.KvCacheEvent_AllBlocksCleared{AllBlocksCleared: &vllmpb.AllBlocksCleared{}}}
				f.out[0] <- kvStreamBatch(0, 3, &vllmpb.KvCacheEvent{Event: &vllmpb.KvCacheEvent_BlockStored{BlockStored: dense}})
				f.out[0] <- kvStreamBatch(0, 4, clear, sparseDense)
				f.out[0] <- kvStreamBatch(0, 5, kvStreamStore(5))
				require.EqualValues(t, 2, waitSequence(), "the learned sparse layout must admit the continuation before the barrier")
				require.EqualValues(t, 3, waitSequence())
				require.EqualValues(t, 5, waitSequence(), "a malformed dense continuation must reject its preceding clear")
				expectHit(kvStreamTestModel, 2, true)
				return
			}
			initial := kvStreamStore(1)
			if name == "recovers_after_rediscovery" {
				initial = groupedStore(1, 32)
			}
			f.out[0] <- kvStreamBatch(0, 5, initial)
			expectHit(kvStreamTestModel, 1, true)
			if name == "mixed_endpoint_aliases" || rankedFirst {
				require.Error(t, extract(fwkdl.EventAddOrUpdate, "alias", !rankedFirst))
				f.out[0] <- kvStreamBatch(0, 6, kvStreamStore(2))
				expectHit(kvStreamTestModel, 2, true)
				require.EqualValues(t, 1, f.starts[0].Load())
				require.NoError(t, extract(fwkdl.EventDelete, "primary", rankedFirst))
				select {
				case <-f.stopped[0]:
				case <-time.After(3 * time.Second):
					t.Fatal("removing the primary did not stop the stream")
				}
				expectHit(kvStreamTestModel, 1, false)
				f.out[0] <- kvStreamBatch(0, 5, kvStreamStore(3))
				expectHit(kvStreamTestModel, 3, true)
				require.EqualValues(t, 2, f.starts[0].Load())
				require.NoError(t, extract(fwkdl.EventDelete, "alias", !rankedFirst))
				select {
				case <-f.stopped[0]:
				case <-time.After(3 * time.Second):
					t.Fatal("removing the remaining alias did not stop the stream")
				}
				return
			}
			if name == "reconnect_reuses_sequence" {
				f.restart <- struct{}{}
				require.Eventually(t, func() bool { return f.starts[0].Load() == 2 }, 3*time.Second, 10*time.Millisecond)
				expectHit(kvStreamTestModel, 1, true)
				f.out[0] <- kvStreamBatch(0, 5, kvStreamStore(2))
				expectHit(kvStreamTestModel, 2, true)
				expectHit(kvStreamTestModel, 1, false)
				return
			}
			if name == "shared_endpoint_aliases" {
				notify(fwkdl.EventAddOrUpdate, "alias")
				state, err := source.DumpState()
				require.NoError(t, err)
				var dump struct {
					TotalSubscribers int `json:"totalSubscribers"`
				}
				require.NoError(t, json.Unmarshal(state, &dump))
				require.Equal(t, 1, dump.TotalSubscribers)
				notify(fwkdl.EventDelete, "primary")
				f.out[0] <- kvStreamBatch(0, 6, kvStreamStore(2))
				expectHit(kvStreamTestModel, 2, true)
				expectHit(kvStreamTestModel, 1, true)
				notify(fwkdl.EventAddOrUpdate, "primary")
				notify(fwkdl.EventDelete, "alias")
				f.out[0] <- kvStreamBatch(0, 7, kvStreamStore(3))
				expectHit(kvStreamTestModel, 3, true)
				expectHit(kvStreamTestModel, 1, true)
				require.EqualValues(t, 1, f.starts[0].Load())
				notify(fwkdl.EventDelete, "primary")
				select {
				case <-f.stopped[0]:
				case <-time.After(3 * time.Second):
					t.Fatal("removing the final owner did not stop the stream")
				}
				expectHit(kvStreamTestModel, 1, false)
				return
			}

			const newModel = "replacement-model"
			f.model.Store(new(newModel))
			f.restart <- struct{}{}
			require.Eventually(t, func() bool { return f.starts[0].Load() == 2 }, 3*time.Second, 10*time.Millisecond)
			expectHit(kvStreamTestModel, 1, false)
			f.out[0] <- kvStreamBatch(0, 5, groupedStore(2, 16))
			expectHit(newModel, 2, true)

			f.sources.Store(&vllmpb.GetKvEventSourcesResponse{})
			f.restart <- struct{}{}
			select {
			case <-f.emptyDiscovery:
			case <-time.After(3 * time.Second):
				t.Fatal("subscriber did not retry discovery after publisher restart")
			}
			advertise(1)
			require.Eventually(t, func() bool { return f.starts[1].Load() == 1 }, 3*time.Second, 10*time.Millisecond)
			expectHit(newModel, 2, false)
			f.out[1] <- kvStreamBatch(1, 5, groupedStore(3, 8))
			expectHit(newModel, 3, true)
		})
	}
}
