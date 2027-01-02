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

package kvevents

import (
	"context"
	"net/netip"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"k8s.io/apimachinery/pkg/types"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	events "github.com/llm-d/llm-d-router/pkg/kvevents"
)

type fakeServerInfo struct {
	apiv1.UnimplementedSglangServiceServer
	resp     *apiv1.GetServerInfoResponse
	attempts atomic.Int32
}

func (f *fakeServerInfo) GetServerInfo(context.Context, *apiv1.GetServerInfoRequest) (*apiv1.GetServerInfoResponse, error) {
	f.attempts.Add(1)
	return f.resp, nil
}

func startServerInfo(t *testing.T, srv apiv1.SglangServiceServer) string {
	t.Helper()
	return grpctest.StartGRPCServer(t, func(gs *grpc.Server) {
		apiv1.RegisterSglangServiceServer(gs, srv)
	})
}

func newServerInfoClient(t *testing.T, srv apiv1.SglangServiceServer) apiv1.SglangServiceClient {
	t.Helper()
	return apiv1.NewSglangServiceClient(grpctest.Dial(t, startServerInfo(t, srv)))
}

func serverInfoPort(t *testing.T, srv apiv1.SglangServiceServer) int {
	t.Helper()
	addr, err := netip.ParseAddrPort(startServerInfo(t, srv))
	require.NoError(t, err)
	return int(addr.Port())
}

func serverInfoResponse(dpRank uint32, sources ...*apiv1.KvEventSource) *apiv1.GetServerInfoResponse {
	return &apiv1.GetServerInfoResponse{
		DeploymentInfo: &apiv1.DeploymentInfo{
			DpRank:         &dpRank,
			KvEventSources: sources,
		},
	}
}

func TestReadServerInfo(t *testing.T) {
	for _, tc := range []struct {
		name          string
		resp          *apiv1.GetServerInfoResponse
		wantDpRank    uint32
		wantPublishes bool
	}{
		{
			name:          "rank_zero_is_valid",
			resp:          serverInfoResponse(0, &apiv1.KvEventSource{DpRank: 0}),
			wantDpRank:    0,
			wantPublishes: true,
		},
		{
			name:          "own_source_picked_among_other_ranks",
			resp:          serverInfoResponse(3, &apiv1.KvEventSource{DpRank: 2, Endpoint: "tcp://127.0.0.1:5558"}, &apiv1.KvEventSource{DpRank: 3, Endpoint: "tcp://127.0.0.1:5559"}),
			wantDpRank:    3,
			wantPublishes: true,
		},
		{
			name:          "sources_hold_another_rank_only",
			resp:          serverInfoResponse(3, &apiv1.KvEventSource{DpRank: 2, Endpoint: "tcp://127.0.0.1:5558"}),
			wantDpRank:    3,
			wantPublishes: false,
		},
		{
			name:          "no_sources",
			resp:          serverInfoResponse(3),
			wantDpRank:    3,
			wantPublishes: false,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := newServerInfoClient(t, &fakeServerInfo{resp: tc.resp})
			dpRank, publishes, err := readServerInfo(context.Background(), client)
			require.NoError(t, err)
			assert.Equal(t, tc.wantDpRank, dpRank)
			assert.Equal(t, tc.wantPublishes, publishes)
		})
	}
}

func TestReadServerInfoMissingRank(t *testing.T) {
	for _, tc := range []struct {
		name string
		resp *apiv1.GetServerInfoResponse
	}{
		{
			name: "no_deployment_info",
			resp: &apiv1.GetServerInfoResponse{},
		},
		{
			name: "deployment_info_without_dp_rank",
			resp: &apiv1.GetServerInfoResponse{
				DeploymentInfo: &apiv1.DeploymentInfo{},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := newServerInfoClient(t, &fakeServerInfo{resp: tc.resp})
			_, _, err := readServerInfo(context.Background(), client)
			require.Error(t, err)
		})
	}
}

type lookupResult struct {
	source string
	err    error
}

type lookupRecorder struct {
	*events.SubscriberManager
	finished chan lookupResult
}

func (r *lookupRecorder) FinishLookup(
	ctx, lookupCtx context.Context,
	id, source, endpoint, snapshot, topic string,
	publishes bool,
) error {
	err := r.SubscriberManager.FinishLookup(ctx, lookupCtx, id, source,
		endpoint, snapshot, topic, publishes)
	r.finished <- lookupResult{source: source, err: err}
	return err
}

func (r *lookupRecorder) wait(t *testing.T) string {
	t.Helper()
	select {
	case result := <-r.finished:
		require.NoError(t, result.err)
		return result.source
	case <-time.After(5 * time.Second):
		t.Fatal("subscriber lookup did not finish")
		return ""
	}
}

func newLookupRecorder(t *testing.T, port int) (*events.Config, *lookupRecorder) {
	t.Helper()
	cfg := events.DefaultConfig()
	cfg.PodDiscoveryConfig.GrpcBasePort = port
	cfg.PodDiscoveryConfig.SocketPort = 5557
	pool, err := events.NewPool(cfg, nil, nil, nil)
	require.NoError(t, err)
	recorder := &lookupRecorder{
		SubscriberManager: events.NewSubscriberManager(pool),
		finished:          make(chan lookupResult, 1),
	}
	t.Cleanup(func() {
		recorder.Shutdown(context.Background())
		pool.Shutdown(context.Background())
	})
	return cfg, recorder
}

func lookupMetadata() *fwkdl.EndpointMetadata {
	return &fwkdl.EndpointMetadata{
		ID:      types.NamespacedName{Namespace: "ns", Name: "pod-a"},
		Address: "127.0.0.1",
		Port:    "8080",
	}
}

func TestReconcileSubscriberGRPCDerivesZMQPortFromReportedRank(t *testing.T) {
	resp := serverInfoResponse(2, &apiv1.KvEventSource{DpRank: 2, Endpoint: "tcp://127.0.0.1:5558"})
	grpcPort := serverInfoPort(t, &fakeServerInfo{resp: resp})

	for _, tc := range []struct {
		name, pod, wantSource string
		rank                  int
		byHeader              bool
	}{
		{"by_port", "pod-a-rank-0", "127.0.0.1:30000", 0, false},
		{"by_header", "pod-a-rank-1", "127.0.0.1:30000/rank-1", 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, recorder := newLookupRecorder(t, grpcPort-tc.rank)
			meta := &fwkdl.EndpointMetadata{
				ID:           types.NamespacedName{Namespace: "ns", Name: tc.pod},
				Address:      "127.0.0.1",
				Port:         "30000",
				RankIndex:    tc.rank,
				RankByHeader: tc.byHeader,
			}
			ReconcileSubscriberGRPC(t.Context(), recorder, meta, cfg)

			require.Equal(t, tc.wantSource, recorder.wait(t))
			ids, endpoints := recorder.GetActiveSubscribers()
			require.Equal(t, []string{"ns/" + tc.pod}, ids)
			require.Equal(t, []string{"tcp://127.0.0.1:5559"}, endpoints)
		})
	}
}

type blockingRetryServer struct {
	apiv1.UnimplementedSglangServiceServer
	attempts      atomic.Int32
	retryStarted  chan struct{}
	retryCanceled chan struct{}
	allowRetry    chan struct{}
}

func (s *blockingRetryServer) GetServerInfo(
	ctx context.Context, _ *apiv1.GetServerInfoRequest,
) (*apiv1.GetServerInfoResponse, error) {
	switch s.attempts.Add(1) {
	case 1:
		return nil, status.Error(codes.Unavailable, "not ready")
	case 2:
		s.retryStarted <- struct{}{}
		select {
		case <-ctx.Done():
			s.retryCanceled <- struct{}{}
			return nil, ctx.Err()
		case <-s.allowRetry:
		}
	}
	return serverInfoResponse(2, &apiv1.KvEventSource{DpRank: 2}), nil
}

func startRetryServer(t *testing.T) (*blockingRetryServer, int) {
	t.Helper()
	info := &blockingRetryServer{
		retryStarted:  make(chan struct{}, 1),
		retryCanceled: make(chan struct{}, 1),
		allowRetry:    make(chan struct{}),
	}
	return info, serverInfoPort(t, info)
}

func (s *blockingRetryServer) waitForRetry(t *testing.T) {
	t.Helper()
	select {
	case <-s.retryStarted:
	case <-time.After(5 * time.Second):
		t.Fatal("gRPC retry did not start")
	}
}

func TestReconcileSubscriberGRPCStopsOnMissingRank(t *testing.T) {
	info := &fakeServerInfo{resp: &apiv1.GetServerInfoResponse{
		DeploymentInfo: &apiv1.DeploymentInfo{
			KvEventSources: []*apiv1.KvEventSource{{DpRank: 0}},
		},
	}}
	cfg, recorder := newLookupRecorder(t, serverInfoPort(t, info))
	ReconcileSubscriberGRPC(t.Context(), recorder, lookupMetadata(), cfg)

	require.Eventually(t, func() bool {
		return info.attempts.Load() > 0
	}, 5*time.Second, 10*time.Millisecond)

	// Allow the first retry delay to elapse.
	select {
	case <-recorder.finished:
		t.Fatal("missing dp_rank reached FinishLookup")
	case <-time.After(2 * time.Second):
	}
	require.Equal(t, int32(1), info.attempts.Load())
	ids, _ := recorder.GetActiveSubscribers()
	require.Empty(t, ids)
}

func TestReconcileSubscriberGRPCRetryUpdatesSubscriber(t *testing.T) {
	info, port := startRetryServer(t)
	cfg, recorder := newLookupRecorder(t, port)
	ReconcileSubscriberGRPC(t.Context(), recorder, lookupMetadata(), cfg)

	info.waitForRetry(t)
	_, endpoints := recorder.GetActiveSubscribers()
	require.Empty(t, endpoints)

	close(info.allowRetry)
	recorder.wait(t)
	_, endpoints = recorder.GetActiveSubscribers()
	require.Equal(t, []string{"tcp://127.0.0.1:5559"}, endpoints)
}

func TestReconcileSubscriberGRPCReplacesRetryOnUpdate(t *testing.T) {
	info, port := startRetryServer(t)
	cfg, recorder := newLookupRecorder(t, port)
	meta := lookupMetadata()
	ReconcileSubscriberGRPC(t.Context(), recorder, meta, cfg)

	info.waitForRetry(t)
	updated := meta.Clone()
	updated.Port = "8081"
	ReconcileSubscriberGRPC(t.Context(), recorder, updated, cfg)

	select {
	case <-info.retryCanceled:
	case <-time.After(time.Second):
		t.Fatal("old gRPC retry was not cancelled")
	}

	require.Equal(t, "127.0.0.1:8081", recorder.wait(t))
	_, endpoints := recorder.GetActiveSubscribers()
	require.Equal(t, []string{"tcp://127.0.0.1:5559"}, endpoints)
}

type changingServerInfo struct {
	apiv1.UnimplementedSglangServiceServer
	publishes atomic.Bool
}

func (s *changingServerInfo) GetServerInfo(
	context.Context, *apiv1.GetServerInfoRequest,
) (*apiv1.GetServerInfoResponse, error) {
	if s.publishes.Load() {
		return serverInfoResponse(2, &apiv1.KvEventSource{DpRank: 2}), nil
	}
	return serverInfoResponse(2), nil
}

func TestReconcileSubscriberGRPCTracksPublishingChanges(t *testing.T) {
	info := &changingServerInfo{}
	cfg, recorder := newLookupRecorder(t, serverInfoPort(t, info))
	meta := lookupMetadata()
	ReconcileSubscriberGRPC(t.Context(), recorder, meta, cfg)
	recorder.wait(t)
	ids, _ := recorder.GetActiveSubscribers()
	require.Empty(t, ids)

	info.publishes.Store(true)
	ReconcileSubscriberGRPC(t.Context(), recorder, meta, cfg)
	recorder.wait(t)
	_, endpoints := recorder.GetActiveSubscribers()
	require.Equal(t, []string{"tcp://127.0.0.1:5559"}, endpoints)

	info.publishes.Store(false)
	updated := meta.Clone()
	updated.Port = "8081"
	ReconcileSubscriberGRPC(t.Context(), recorder, updated, cfg)

	recorder.wait(t)
	_, endpoints = recorder.GetActiveSubscribers()
	require.Empty(t, endpoints)
}

func TestReconcileSubscriberGRPCDoesNotReuseServerInfoAfterRemoval(t *testing.T) {
	info := &changingServerInfo{}
	info.publishes.Store(true)
	cfg, recorder := newLookupRecorder(t, serverInfoPort(t, info))
	meta := lookupMetadata()
	ReconcileSubscriberGRPC(t.Context(), recorder, meta, cfg)

	recorder.wait(t)
	_, endpoints := recorder.GetActiveSubscribers()
	require.Equal(t, []string{"tcp://127.0.0.1:5559"}, endpoints)

	require.True(t, recorder.RemoveSubscriber(t.Context(), meta.ID.String()))
	info.publishes.Store(false)
	ReconcileSubscriberGRPC(t.Context(), recorder, lookupMetadata(), cfg)

	recorder.wait(t)
	_, endpoints = recorder.GetActiveSubscribers()
	require.Empty(t, endpoints)
}

func TestAdvertisedStreamRank(t *testing.T) {
	protobuf := func(rank *uint32, encoding string, version uint32) *vllmpb.KvEventSource {
		return &vllmpb.KvEventSource{
			Transport: events.TransportGRPC, Encoding: encoding, SchemaVersion: version, DataParallelRank: rank,
		}
	}
	zero := protobuf(new(uint32(0)), "protobuf", 1)
	two := protobuf(new(uint32(2)), "protobuf", 1)
	zmq := &vllmpb.KvEventSource{Transport: "zmq", DataParallelRank: new(uint32(0))}
	for _, tc := range []struct {
		name    string
		sources []*vllmpb.KvEventSource
		wanted  *uint32
		want    uint32
		wantErr string
	}{
		{name: "explicit_zero", sources: []*vllmpb.KvEventSource{zmq, zero}},
		{name: "matches_routing_rank", sources: []*vllmpb.KvEventSource{zero, two}, wanted: new(uint32(2)), want: 2},
		{name: "only_zmq", sources: []*vllmpb.KvEventSource{zmq}, wantErr: "no matching"},
		{name: "wrong_rank", sources: []*vllmpb.KvEventSource{two}, wanted: new(uint32(0)), wantErr: "no matching"},
		{name: "missing_rank", sources: []*vllmpb.KvEventSource{protobuf(nil, "protobuf", 1)}, wantErr: "omits its rank"},
		{name: "missing_encoding", sources: []*vllmpb.KvEventSource{protobuf(new(uint32(0)), "", 1)}, wantErr: "unsupported"},
		{name: "wrong_schema", sources: []*vllmpb.KvEventSource{protobuf(new(uint32(0)), "protobuf", 2)}, wantErr: "unsupported"},
		{name: "ambiguous_rank", sources: []*vllmpb.KvEventSource{zero, two}, wantErr: "multiple"},
		{name: "duplicate_rank", sources: []*vllmpb.KvEventSource{zero, zero}, wanted: new(uint32(0)), wantErr: "multiple"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rank, err := advertisedStreamRank(tc.sources, tc.wanted)
			if tc.wantErr != "" {
				require.Equal(t, codes.FailedPrecondition, status.Code(err))
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, rank)
		})
	}
}
