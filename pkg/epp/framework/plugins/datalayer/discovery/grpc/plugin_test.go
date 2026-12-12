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
	"math"
	"net"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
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

func TestRemoteDiscoveryRequiresTrustedCA(t *testing.T) {
	for _, tc := range []struct{ caPath, wantError string }{
		{"", "requires caCertPath"},
		{"missing-ca.pem", "load discovery CA"},
	} {
		params := fmt.Sprintf(`{"address":"discovery.demo.svc:19090","caCertPath":%q,"namespace":"demo","poolName":"pool"}`, tc.caPath)
		_, err := Factory("test", json.NewDecoder(strings.NewReader(params)), nil)
		require.ErrorContains(t, err, tc.wantError)
	}
}

func TestOptInPlaintextService(t *testing.T) {
	const cfg = `{"address":"discovery.demo.svc:19090","namespace":"demo","poolName":"pool","allowPlaintext":true%s}`
	p, err := Factory("test", json.NewDecoder(strings.NewReader(fmt.Sprintf(cfg, ""))), nil)
	require.NoError(t, err)
	require.Equal(t, "insecure", p.(*discovery).creds.Info().SecurityProtocol)
	_, err = Factory("test", json.NewDecoder(strings.NewReader(fmt.Sprintf(cfg, `,"caCertPath":"ca.pem"`))), nil)
	require.ErrorContains(t, err, "mutually exclusive")
}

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
	clearPool     <-chan struct{}
	subscriptions atomic.Int32
}

func (s *scriptedDiscoveryServer) WatchEndpoints(pool *api.Pool, stream grpc.ServerStreamingServer[api.Snapshot]) error {
	s.subscriptions.Add(1)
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

func TestRetryRegistrationOnUnchangedStream(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	source := &scriptedDiscoveryServer{}
	srv := grpc.NewServer()
	api.RegisterEndpointDiscoveryServer(srv, source)
	go func() { _ = srv.Serve(listener) }()
	t.Cleanup(srv.Stop)

	parameters := fmt.Sprintf(`{"address":%q,"namespace":"sandbox","poolName":"demo"}`, listener.Addr().String())
	p, err := Factory("test", json.NewDecoder(strings.NewReader(parameters)), nil)
	require.NoError(t, err)
	disc := p.(fwkdl.EndpointDiscovery)
	ctx, cancel := context.WithCancel(t.Context())
	first := make(chan struct{})
	retry := make(chan struct{})
	allow := make(chan struct{})
	var attempts atomic.Int32
	ds := datastore.NewDatastore(ctx, &datalayer.FakeEndpointFactory{
		NewEndpointFn: func(_ context.Context, meta *fwkdl.EndpointMetadata) fwkdl.Endpoint {
			if attempts.Add(1) == 1 {
				close(first)
				return nil
			}
			close(retry)
			select {
			case <-allow:
				return fwkdl.NewEndpoint(meta, fwkdl.NewMetrics())
			case <-ctx.Done():
				return nil
			}
		},
	})
	done := make(chan error, 1)
	go func() { done <- disc.Start(ctx, fwkdl.NewDiscoveryNotifier(ds)) }()
	t.Cleanup(func() { cancel(); require.ErrorIs(t, <-done, context.Canceled) })
	select {
	case <-first:
	case <-time.After(5 * time.Second):
		t.Fatal("first registration did not run")
	}
	select {
	case <-disc.Ready():
		t.Fatal("discovery became ready after a failed registration")
	case <-retry:
	case <-time.After(5 * time.Second):
		t.Fatal("no retry for unchanged pool")
	}
	select {
	case <-disc.Ready():
		t.Fatal("discovery became ready before the retry succeeded")
	default:
	}
	close(allow)
	select {
	case <-disc.Ready():
	case <-time.After(5 * time.Second):
		t.Fatal("discovery stayed unready after recovery")
	}
	endpoints := ds.PodList(datastore.AllPodsPredicate)
	require.Len(t, endpoints, 1)
	require.Equal(t, "192.0.2.1", endpoints[0].GetMetadata().Address)
	require.EqualValues(t, 1, source.subscriptions.Load())
}

type snapshotStream struct {
	grpc.ServerStreamingClient[api.Snapshot]
	ctx    context.Context
	frames chan *api.Snapshot
}

func (s *snapshotStream) Recv() (*api.Snapshot, error) {
	select {
	case f := <-s.frames:
		return f, nil
	case <-s.ctx.Done():
		return nil, s.ctx.Err()
	}
}

func TestNewSnapshotSupersedesPendingRegistrations(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		pool := &api.Pool{Namespace: "sandbox", Name: "demo"}
		d := &discovery{cfg: params{Namespace: pool.Namespace, PoolName: pool.Name}, ready: make(chan struct{})}
		attempts := 0
		ds := datastore.NewDatastore(ctx, &datalayer.FakeEndpointFactory{
			NewEndpointFn: func(_ context.Context, m *fwkdl.EndpointMetadata) fwkdl.Endpoint {
				if m.ID.Name == "pending" {
					attempts++
					return nil
				}
				return fwkdl.NewEndpoint(m, fwkdl.NewMetrics())
			},
		})
		stream := &snapshotStream{ctx: ctx, frames: make(chan *api.Snapshot)}
		go func() { _, _ = d.consume(ctx, stream, fwkdl.NewDiscoveryNotifier(ds).(registrationNotifier)) }()
		stream.frames <- &api.Snapshot{Pool: pool, Revision: 1, Endpoints: []*api.Endpoint{
			{Id: "active", PodName: "active", Address: "192.0.2.1", Port: 8000},
			{Id: "pending", PodName: "pending", Address: "192.0.2.2", Port: 8000},
		}}
		synctest.Wait()
		require.Len(t, ds.PodList(datastore.AllPodsPredicate), 1)
		stream.frames <- &api.Snapshot{Pool: pool, Revision: 2}
		synctest.Wait()
		select {
		case <-d.Ready():
		default:
			t.Fatal("valid empty snapshot did not complete initial sync")
		}
		time.Sleep(2 * maxRetryDelay)
		synctest.Wait()
		require.Equal(t, 1, attempts)
		require.Empty(t, ds.PodList(datastore.AllPodsPredicate))
	})
}

func TestMissingPoolKeepsSubscriptionUntilRecreated(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		pool := &api.Pool{Namespace: "sandbox", Name: "demo"}
		d := &discovery{cfg: params{Namespace: pool.Namespace, PoolName: pool.Name}, ready: make(chan struct{})}
		ds := datastore.NewDatastore(ctx, &datalayer.FakeEndpointFactory{})
		stream := &snapshotStream{ctx: ctx, frames: make(chan *api.Snapshot)}
		go func() { _, _ = d.consume(ctx, stream, fwkdl.NewDiscoveryNotifier(ds).(registrationNotifier)) }()
		send := func(rev uint64, missing bool, endpoints ...*api.Endpoint) {
			stream.frames <- &api.Snapshot{Pool: pool, Revision: rev, PoolMissing: missing, Endpoints: endpoints}
			synctest.Wait()
		}
		send(1, true)
		require.Error(t, d.CheckReady())
		select {
		case <-d.Ready():
			t.Fatal("a missing pool completed initial sync")
		default:
		}
		send(2, false)
		require.NoError(t, d.CheckReady())
		select {
		case <-d.Ready():
		default:
			t.Fatal("an existing pool with no endpoints did not complete initial sync")
		}
		ep := &api.Endpoint{Id: "one", PodName: "one", Address: "192.0.2.1", Port: 8000}
		send(3, false, ep)
		require.Len(t, ds.PodList(datastore.AllPodsPredicate), 1)
		send(4, true)
		require.Error(t, d.CheckReady())
		require.Empty(t, ds.PodList(datastore.AllPodsPredicate))
		ep.Address = "192.0.2.2"
		send(5, false, ep)
		require.NoError(t, d.CheckReady())
		eps := ds.PodList(datastore.AllPodsPredicate)
		require.Len(t, eps, 1)
		require.Equal(t, "192.0.2.2", eps[0].GetMetadata().Address)
	})
}

func TestInvalidSnapshotPreservesPreviousEndpoints(t *testing.T) {
	ds := datastore.NewDatastore(t.Context(), &datalayer.FakeEndpointFactory{})
	notifier := fwkdl.NewDiscoveryNotifier(ds).(registrationNotifier)
	d := &discovery{cfg: params{Namespace: "sandbox", PoolName: "demo"}}
	pool := &api.Pool{Namespace: "sandbox", Name: "demo"}
	old := &api.Endpoint{Id: "first", PodName: "first", Address: "192.0.2.1", Port: 40000}
	fresh := &api.Endpoint{Id: "second", PodName: "second", Address: "192.0.2.2", Port: 40000}
	pending, err := d.apply(t.Context(), &api.Snapshot{Pool: pool, Endpoints: []*api.Endpoint{old}}, notifier)
	require.NoError(t, err)
	require.Empty(t, pending)
	for _, s := range []*api.Snapshot{
		{Pool: &api.Pool{Namespace: "other", Name: "demo"}},
		{Pool: pool, PoolMissing: true, Endpoints: []*api.Endpoint{fresh}},
		{Pool: pool, Endpoints: []*api.Endpoint{fresh, nil}},
		{Pool: pool, Endpoints: []*api.Endpoint{fresh, fresh}},
		{Pool: pool, Endpoints: []*api.Endpoint{{Id: fresh.Id, PodName: fresh.PodName, Address: fresh.Address, Port: fresh.Port, Rank: math.MaxInt + 1}}},
	} {
		_, err := d.apply(t.Context(), s, notifier)
		require.Error(t, err)
		eps := ds.PodList(func(fwkdl.Endpoint) bool { return true })
		require.Len(t, eps, 1)
		require.Equal(t, old.Address, eps[0].GetMetadata().Address)
	}
}
