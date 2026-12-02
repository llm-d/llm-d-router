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

package grpcdiscovery

import (
	"context"
	"encoding/json"
	"fmt"
	"net"
	"strings"
	"testing"
	"time"

	api "github.com/llm-d/llm-d-router/apix/discovery/v1alpha1"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

func TestWatchEndpointsAppliesSnapshots(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	srv := grpc.NewServer()
	clearPool := make(chan struct{})
	api.RegisterEndpointDiscoveryServer(srv, &scriptedDiscoveryServer{clearPool: clearPool})
	go func() { _ = srv.Serve(listener) }()
	t.Cleanup(srv.Stop)

	parameters := fmt.Sprintf(`{"address":%q,"namespace":"sandbox","poolName":"demo"}`, listener.Addr().String())
	p, err := Factory("test", json.NewDecoder(strings.NewReader(parameters)), nil)
	require.NoError(t, err)
	disc := p.(fwkdl.EndpointDiscovery)
	ds := datastore.NewDatastore(t.Context(), &datalayer.FakeEndpointFactory{})
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() { done <- disc.Start(ctx, fwkdl.NewDiscoveryNotifier(ds)) }()
	t.Cleanup(func() {
		cancel()
		select {
		case err := <-done:
			require.ErrorIs(t, err, context.Canceled)
		case <-time.After(5 * time.Second):
			t.Error("discovery plugin failed to stop")
		}
	})

	select {
	case <-disc.Ready():
	case <-time.After(5 * time.Second):
		t.Fatal("initial snapshot was not applied")
	}
	endpoints := ds.PodList(datastore.AllPodsPredicate)
	require.Len(t, endpoints, 1)
	require.Equal(t, "192.0.2.1", endpoints[0].GetMetadata().Address)

	close(clearPool)
	require.Eventually(t, func() bool {
		return len(ds.PodList(datastore.AllPodsPredicate)) == 0
	}, 5*time.Second, 20*time.Millisecond)
}

type scriptedDiscoveryServer struct {
	api.UnimplementedEndpointDiscoveryServer
	clearPool <-chan struct{}
}

func (s *scriptedDiscoveryServer) WatchEndpoints(pool *api.Pool, stream grpc.ServerStreamingServer[api.Snapshot]) error {
	if pool.GetNamespace() != "sandbox" || pool.GetName() != "demo" {
		return status.Error(codes.InvalidArgument, "unexpected pool")
	}
	endpoint := &api.Endpoint{Id: "decode", PodName: "decode", Address: "192.0.2.1", Port: 40000}
	if err := stream.Send(&api.Snapshot{Pool: pool, Revision: 1, Endpoints: []*api.Endpoint{endpoint}}); err != nil {
		return err
	}
	select {
	case <-s.clearPool:
		return stream.Send(&api.Snapshot{Pool: pool, Revision: 2})
	case <-stream.Context().Done():
		return stream.Context().Err()
	}
}

func TestInvalidSnapshotPreservesPreviousEndpoints(t *testing.T) {
	ds := datastore.NewDatastore(t.Context(), &datalayer.FakeEndpointFactory{})
	notifier := fwkdl.NewDiscoveryNotifier(ds)
	d := &discovery{cfg: params{Namespace: "sandbox", PoolName: "demo"}}
	pool := &api.Pool{Namespace: "sandbox", Name: "demo"}
	old := &api.Endpoint{Id: "first", PodName: "first", Address: "192.0.2.1", Port: 40000}
	fresh := &api.Endpoint{Id: "second", PodName: "second", Address: "192.0.2.2", Port: 40000}
	require.NoError(t, d.apply(&api.Snapshot{Pool: pool, Endpoints: []*api.Endpoint{old}}, notifier))
	for _, s := range []*api.Snapshot{
		{Pool: &api.Pool{Namespace: "other", Name: "demo"}},
		{Pool: pool, Endpoints: []*api.Endpoint{fresh, nil}},
		{Pool: pool, Endpoints: []*api.Endpoint{fresh, fresh}},
	} {
		require.Error(t, d.apply(s, notifier))
		eps := ds.PodList(func(fwkdl.Endpoint) bool { return true })
		require.Len(t, eps, 1)
		require.Equal(t, old.Address, eps[0].GetMetadata().Address)
	}
}
