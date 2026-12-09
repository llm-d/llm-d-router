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
	"encoding/json"
	"net"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"k8s.io/apimachinery/pkg/labels"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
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

// GrpcBasePort set: the dial port follows the rank's reported global DP rank,
// not the rank index.
func TestProducer_EnsureSubscriber_DerivesZMQPortFromReportedRank(t *testing.T) {
	grpcPort := startFakeServerInfoPort(t, serverInfoResponse(2,
		&apiv1.KvEventSource{DpRank: 2, Endpoint: "tcp://127.0.0.1:5558"}))

	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = true
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557
	cfg.PodDiscoveryConfig.GrpcBasePort = grpcPort

	subscribers := &fakeSubscriberManager{}
	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: subscribers,
		kvEventsConfig:     cfg,
		subscriberCtx:      context.Background(),
	}

	require.NoError(t, p.ensureSubscriber(discardCtx(t), &fwkdl.EndpointMetadata{
		ID:        k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a-rank-0"},
		Address:   "127.0.0.1",
		Port:      "30000",
		RankIndex: 0,
	}))

	assert.Equal(t, []string{"ns/pod-a-rank-0"}, subscribers.ids)
	assert.Equal(t, []string{"tcp://127.0.0.1:5559"}, subscribers.endpoints,
		"rank index 0 must dial SocketPort + reported dpRank (5557+2)")
	assert.Equal(t, []string{"127.0.0.1:30000"}, subscribers.sourceEndpoints)
}

func TestProducer_EnsureSubscriber_ServerInfoFailureStartsNoSubscriber(t *testing.T) {
	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = true
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557
	cfg.PodDiscoveryConfig.GrpcBasePort = 1

	subscriberCtx, cancel := context.WithCancel(discardCtx(t))
	defer cancel()

	subscribers := &fakeSubscriberManager{}
	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: subscribers,
		kvEventsConfig:     cfg,
		subscriberCtx:      subscriberCtx,
	}

	queryCtx, cancelQuery := context.WithCancel(discardCtx(t))
	cancelQuery()
	require.NoError(t, p.ensureSubscriber(queryCtx, &fwkdl.EndpointMetadata{
		ID:        k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a-rank-1"},
		Address:   "127.0.0.1",
		Port:      "30001",
		RankIndex: 1,
	}))

	assert.Empty(t, subscribers.endpoints)
}

func TestProducer_ServerInfoRetryUpdatesSubscriber(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	defer listener.Close()

	ctx, cancel := context.WithCancel(discardCtx(t))
	p := newExtractorProducer(t, true)
	p.subscriberCtx = ctx
	p.kvEventsConfig.PodDiscoveryConfig.GrpcBasePort = addrPort(t, listener.Addr())
	defer func() {
		cancel()
		p.subscribersManager.Shutdown(context.Background())
	}()

	meta := &fwkdl.EndpointMetadata{
		ID:      k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a"},
		Address: "127.0.0.1",
		Port:    "8080",
	}

	// The listener is open, but the gRPC server has not started.
	queryCtx, cancelQuery := context.WithTimeout(ctx, 100*time.Millisecond)
	defer cancelQuery()
	require.NoError(t, p.ensureSubscriber(queryCtx, meta))

	_, endpoints := p.subscribersManager.GetActiveSubscribers()
	require.Empty(t, endpoints)

	server := grpc.NewServer()
	apiv1.RegisterSglangServiceServer(server, &fakeServerInfo{
		resp: serverInfoResponse(2, &apiv1.KvEventSource{DpRank: 2}),
	})
	go func() { _ = server.Serve(listener) }()
	defer server.Stop()

	require.Eventually(t, func() bool {
		_, endpoints := p.subscribersManager.GetActiveSubscribers()
		return len(endpoints) == 1 &&
			endpoints[0] == "tcp://127.0.0.1:5559"
	}, 5*time.Second, 10*time.Millisecond)
}

type changingServerInfo struct {
	apiv1.UnimplementedSglangServiceServer
	publishes atomic.Bool
}

type blockingRetryServer struct {
	apiv1.UnimplementedSglangServiceServer
	attempts      atomic.Int32
	retryStarted  chan struct{}
	retryCanceled chan struct{}
}

func (s *blockingRetryServer) GetServerInfo(
	ctx context.Context, _ *apiv1.GetServerInfoRequest,
) (*apiv1.GetServerInfoResponse, error) {
	switch s.attempts.Add(1) {
	case 1:
		return nil, status.Error(codes.Unavailable, "not ready")
	case 2:
		s.retryStarted <- struct{}{}
		<-ctx.Done()
		s.retryCanceled <- struct{}{}
		return nil, ctx.Err()
	default:
		return serverInfoResponse(2, &apiv1.KvEventSource{DpRank: 2}), nil
	}
}

func TestProducer_CancelsServerInfoRetryOnEndpointDeletion(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	defer listener.Close()

	info := &blockingRetryServer{
		retryStarted:  make(chan struct{}, 1),
		retryCanceled: make(chan struct{}, 1),
	}
	server := grpc.NewServer()
	apiv1.RegisterSglangServiceServer(server, info)
	go func() { _ = server.Serve(listener) }()
	defer server.Stop()

	ctx, cancel := context.WithCancel(discardCtx(t))
	p := newExtractorProducer(t, true)
	p.subscriberCtx = ctx
	p.kvEventsConfig.PodDiscoveryConfig.GrpcBasePort = addrPort(t, listener.Addr())
	defer func() {
		cancel()
		p.subscribersManager.Shutdown(context.Background())
	}()

	endpoint := newEndpoint("pod-a", "127.0.0.1")
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate, Endpoint: endpoint,
	}))

	select {
	case <-info.retryStarted:
	case <-time.After(5 * time.Second):
		t.Fatal("gRPC retry did not start")
	}

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventDelete, Endpoint: endpoint,
	}))

	select {
	case <-info.retryCanceled:
	case <-time.After(time.Second):
		t.Fatal("gRPC retry was not cancelled")
	}

	ids, _ := p.subscribersManager.GetActiveSubscribers()
	require.Empty(t, ids)
}

func TestProducer_ReplacesServerInfoRetryOnEndpointUpdate(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	defer listener.Close()

	info := &blockingRetryServer{
		retryStarted:  make(chan struct{}, 1),
		retryCanceled: make(chan struct{}, 1),
	}
	server := grpc.NewServer()
	apiv1.RegisterSglangServiceServer(server, info)
	go func() { _ = server.Serve(listener) }()
	defer server.Stop()

	ctx, cancel := context.WithCancel(discardCtx(t))
	defer cancel()

	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = true
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557
	cfg.PodDiscoveryConfig.GrpcBasePort = addrPort(t, listener.Addr())

	subscribers := &fakeSubscriberManager{}
	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: subscribers,
		kvEventsConfig:     cfg,
		subscriberCtx:      ctx,
	}

	endpoint := newEndpoint("pod-a", "127.0.0.1")
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate, Endpoint: endpoint,
	}))

	select {
	case <-info.retryStarted:
	case <-time.After(5 * time.Second):
		t.Fatal("gRPC retry did not start")
	}

	updatedMeta := endpoint.GetMetadata().Clone()
	updatedMeta.Port = "8081"
	updated := fwkdl.NewEndpoint(updatedMeta, nil)
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate, Endpoint: updated,
	}))

	select {
	case <-info.retryCanceled:
	case <-time.After(time.Second):
		t.Fatal("old gRPC retry was not cancelled")
	}

	require.Equal(t, []string{"tcp://127.0.0.1:5559"}, subscribers.endpoints)
	require.Equal(t, []string{"127.0.0.1:8081"}, subscribers.sourceEndpoints)
}

func (s *changingServerInfo) GetServerInfo(
	context.Context, *apiv1.GetServerInfoRequest,
) (*apiv1.GetServerInfoResponse, error) {
	if s.publishes.Load() {
		return serverInfoResponse(2, &apiv1.KvEventSource{DpRank: 2}), nil
	}
	return serverInfoResponse(2), nil
}

func TestProducer_RemovesSubscriberWhenRankStopsPublishing(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	defer listener.Close()

	info := &changingServerInfo{}
	info.publishes.Store(true)
	server := grpc.NewServer()
	apiv1.RegisterSglangServiceServer(server, info)
	go func() { _ = server.Serve(listener) }()
	defer server.Stop()

	ctx, cancel := context.WithCancel(discardCtx(t))
	p := newExtractorProducer(t, true)
	p.subscriberCtx = ctx
	p.kvEventsConfig.PodDiscoveryConfig.GrpcBasePort = addrPort(t, listener.Addr())
	defer func() {
		cancel()
		p.subscribersManager.Shutdown(context.Background())
	}()

	endpoint := newEndpoint("pod-a", "127.0.0.1")
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate, Endpoint: endpoint,
	}))

	_, endpoints := p.subscribersManager.GetActiveSubscribers()
	require.Equal(t, []string{"tcp://127.0.0.1:5559"}, endpoints)

	info.publishes.Store(false)
	updatedMeta := endpoint.GetMetadata().Clone()
	updatedMeta.Port = "8081"
	updated := fwkdl.NewEndpoint(updatedMeta, nil)

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate, Endpoint: updated,
	}))

	_, endpoints = p.subscribersManager.GetActiveSubscribers()
	require.Empty(t, endpoints)
}

func TestProducer_DoesNotReuseServerInfoAfterEndpointRemoval(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	defer listener.Close()

	server := grpc.NewServer()
	apiv1.RegisterSglangServiceServer(server, &fakeServerInfo{
		resp: serverInfoResponse(2, &apiv1.KvEventSource{DpRank: 2}),
	})
	go func() { _ = server.Serve(listener) }()
	defer server.Stop()

	ctx, cancel := context.WithCancel(discardCtx(t))
	p := newExtractorProducer(t, true)
	p.subscriberCtx = ctx
	p.kvEventsConfig.PodDiscoveryConfig.GrpcBasePort = addrPort(t, listener.Addr())
	defer func() {
		cancel()
		p.subscribersManager.Shutdown(context.Background())
	}()

	endpoint := newEndpoint("pod-a", "127.0.0.1")
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate, Endpoint: endpoint,
	}))

	_, endpoints := p.subscribersManager.GetActiveSubscribers()
	require.Equal(t, []string{"tcp://127.0.0.1:5559"}, endpoints)

	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventDelete, Endpoint: endpoint,
	}))
	server.Stop()

	replacement := newEndpoint("pod-a", "127.0.0.2")
	require.NoError(t, p.Extract(ctx, fwkdl.EndpointEvent{
		Type: fwkdl.EventAddOrUpdate, Endpoint: replacement,
	}))

	_, endpoints = p.subscribersManager.GetActiveSubscribers()
	require.Empty(t, endpoints)
}

// A rank whose GetServerInfo reports no KV-event source gets no subscriber.
func TestProducer_EnsureSubscriber_RankWithoutSourceGetsNoSubscriber(t *testing.T) {
	grpcPort := startFakeServerInfoPort(t, serverInfoResponse(3))

	cfg := kvevents.DefaultConfig()
	cfg.DiscoverPods = true
	cfg.PodDiscoveryConfig = kvevents.DefaultPodReconcilerConfig()
	cfg.PodDiscoveryConfig.SocketPort = 5557
	cfg.PodDiscoveryConfig.GrpcBasePort = grpcPort

	subscribers := &fakeSubscriberManager{}
	p := &Producer{
		typedName:          plugin.TypedName{Type: PluginType, Name: PluginType},
		subscribersManager: subscribers,
		kvEventsConfig:     cfg,
		subscriberCtx:      context.Background(),
	}

	require.NoError(t, p.ensureSubscriber(discardCtx(t), &fwkdl.EndpointMetadata{
		ID:        k8stypes.NamespacedName{Namespace: "ns", Name: "pod-a-rank-0"},
		Address:   "127.0.0.1",
		Port:      "30000",
		RankIndex: 0,
	}))

	assert.Empty(t, subscribers.ids)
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
