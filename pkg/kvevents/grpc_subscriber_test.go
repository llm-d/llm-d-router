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

package kvevents //nolint:testpackage // controls the queue handoff at cancellation

import (
	"context"
	"errors"
	"net"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

func TestGRPCSubscriberCancellationFencesQueuedBatch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		cfg := DefaultConfig()
		cfg.Concurrency = 1
		consumer := &recordingConsumer{}
		pool, err := NewConsumerPool(cfg, &sourceEndpointAdapter{}, consumer)
		require.NoError(t, err)
		defer pool.Shutdown(t.Context())

		sub := &grpcSubscriber{pool: pool, source: "serving:8000", model: "model"}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		finished := make(chan bool, 1)
		go func() { finished <- sub.deliver(ctx, 1, EventBatch{}) }()
		synctest.Wait()
		require.Len(t, pool.queues, 1)
		require.Equal(t, 1, pool.queues[0].Len())
		select {
		case <-finished:
			t.Fatal("receive loop advanced before the worker acknowledged its batch")
		default:
		}

		cancel()
		sub.retire(true)
		require.False(t, <-finished)
		require.False(t, sub.deliver(t.Context(), 2, EventBatch{}), "retired subscribers cannot enqueue again")

		pool.Start(t.Context())
		synctest.Wait()
		require.Equal(t, []string{"reset:serving:8000"}, consumer.operations)
	})
}

type grpcLifecycleTestAdapter struct {
	sourceEndpointAdapter
}

func (*grpcLifecycleTestAdapter) ParseGRPCResponse(*vllmpb.SubscribeKvEventsResponse) (uint64, EventBatch, error) {
	return 0, EventBatch{}, nil
}

type grpcLifecycleTestServer struct {
	vllmpb.UnimplementedControlServer
	vllmpb.UnimplementedKvEventsServer
	initialError codes.Code
	calls        atomic.Int32
	subscribed   chan struct{}
}

func (s *grpcLifecycleTestServer) GetKvEventSources(context.Context, *vllmpb.GetKvEventSourcesRequest) (*vllmpb.GetKvEventSourcesResponse, error) {
	if s.calls.Add(1) == 1 {
		return nil, status.Error(s.initialError, "publisher not yet available")
	}
	return &vllmpb.GetKvEventSourcesResponse{}, nil
}

func (s *grpcLifecycleTestServer) SubscribeKvEvents(_ *vllmpb.SubscribeKvEventsRequest, stream vllmpb.KvEvents_SubscribeKvEventsServer) error {
	select {
	case s.subscribed <- struct{}{}:
	default:
	}
	<-stream.Context().Done()
	return stream.Context().Err()
}

func TestGRPCSubscriberRetriesDiscoveryWithoutEndpointUpdate(t *testing.T) {
	for _, code := range []codes.Code{codes.Unimplemented, codes.PermissionDenied, codes.Unauthenticated} {
		t.Run(code.String(), func(t *testing.T) {
			pool, err := NewConsumerPool(DefaultConfig(), &grpcLifecycleTestAdapter{}, &recordingConsumer{})
			require.NoError(t, err)
			defer pool.Shutdown(t.Context())

			manager := NewSubscriberManager(pool)
			defer manager.Shutdown(t.Context())
			server := &grpcLifecycleTestServer{initialError: code, subscribed: make(chan struct{}, 1)}
			endpoint := grpctest.StartGRPCServer(t, func(s *grpc.Server) {
				vllmpb.RegisterControlServer(s, server)
				vllmpb.RegisterKvEventsServer(s, server)
			})
			discover := func(ctx context.Context, conn grpc.ClientConnInterface) (uint32, string, error) {
				_, err := vllmpb.NewControlClient(conn).GetKvEventSources(ctx, &vllmpb.GetKvEventSourcesRequest{})
				return 0, "model", err
			}
			require.NoError(t, manager.EnsureGRPCSubscriber(t.Context(), "pod", endpoint, endpoint, discover))
			select {
			case <-server.subscribed:
			case <-time.After(10 * time.Second):
				t.Fatal("stream did not start without another endpoint notification")
			}
			require.EqualValues(t, 2, server.calls.Load())
			ids, _ := manager.GetActiveSubscribers()
			require.Equal(t, []string{"pod"}, ids)
		})
	}
}

func TestGRPCSubscriberReplacesReceiverBeforeCleanup(t *testing.T) {
	pool, err := NewConsumerPool(DefaultConfig(), &grpcLifecycleTestAdapter{}, &recordingConsumer{})
	require.NoError(t, err)
	defer pool.Shutdown(t.Context())

	manager := NewSubscriberManager(pool)
	defer manager.Shutdown(t.Context())
	server := &grpcLifecycleTestServer{subscribed: make(chan struct{}, 1)}
	endpoint := grpctest.StartGRPCServer(t, func(s *grpc.Server) {
		vllmpb.RegisterKvEventsServer(s, server)
	})
	discover := func(context.Context, grpc.ClientConnInterface) (uint32, string, error) {
		return 0, "model", nil
	}

	// The receiver finished while cleanup is waiting to enter the manager.
	finished := make(chan struct{})
	close(finished)
	old := &subscriberEntry{
		grpc:           &grpcSubscriber{pool: pool, source: endpoint},
		owners:         map[string]struct{}{"primary": {}},
		endpoint:       endpoint,
		sourceEndpoint: endpoint,
		cancel:         func() {},
		releaseMetrics: func() {},
		done:           finished,
	}
	streamKey := grpcStreamKey{source: endpoint, address: endpoint}
	manager.grpcStreams[streamKey] = old
	manager.grpcOwners["primary"] = old

	require.NoError(t, manager.EnsureGRPCSubscriber(t.Context(), "alias", endpoint, endpoint, discover))
	manager.mu.RLock()
	replacement := manager.grpcOwners["alias"]
	primary := manager.grpcOwners["primary"]
	manager.mu.RUnlock()
	require.NotSame(t, old, replacement, "the update must not attach to an exited receiver")
	require.Same(t, replacement, primary, "the existing registration must survive replacement")
	select {
	case <-server.subscribed:
	case <-time.After(3 * time.Second):
		t.Fatal("replacement receiver did not subscribe")
	}
	require.True(t, manager.RemoveSubscriber(t.Context(), "alias"))
	ids, _ := manager.GetActiveSubscribers()
	require.Equal(t, []string{"primary"}, ids)
	require.True(t, manager.RemoveSubscriber(t.Context(), "primary"))
	select {
	case <-replacement.done:
	case <-time.After(3 * time.Second):
		t.Fatal("removing the last owner did not stop the replacement receiver")
	}
}

// outageListener drops the first six connections, then signals the next one.
// The next default gRPC backoff is over 8s; one capped at 5s is at most 6s.
type outageListener struct {
	net.Listener
	dropped     int
	restored    chan struct{}
	reconnected chan struct{}
}

func (l *outageListener) Accept() (net.Conn, error) {
	for l.dropped < 6 {
		conn, err := l.Listener.Accept()
		if err != nil {
			return nil, err
		}
		_ = conn.Close()
		if l.dropped++; l.dropped == 6 {
			close(l.restored)
		}
	}
	conn, err := l.Listener.Accept()
	if err == nil {
		select {
		case l.reconnected <- struct{}{}:
		default:
		}
	}
	return conn, err
}

func TestGRPCSubscriberReconnectsWithinRetryCapAfterOutage(t *testing.T) {
	pool, err := NewConsumerPool(DefaultConfig(), &grpcLifecycleTestAdapter{}, &recordingConsumer{})
	require.NoError(t, err)
	defer pool.Shutdown(t.Context())

	manager := NewSubscriberManager(pool)
	defer manager.Shutdown(t.Context())

	raw, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	listener := &outageListener{Listener: raw, restored: make(chan struct{}), reconnected: make(chan struct{}, 1)}
	server := &grpcLifecycleTestServer{subscribed: make(chan struct{}, 1)}
	grpcServer := grpc.NewServer()
	vllmpb.RegisterKvEventsServer(grpcServer, server)
	go func() { _ = grpcServer.Serve(listener) }()
	defer grpcServer.Stop()

	discover := func(context.Context, grpc.ClientConnInterface) (uint32, string, error) {
		return 0, "model", nil
	}
	endpoint := raw.Addr().String()
	require.NoError(t, manager.EnsureGRPCSubscriber(t.Context(), "pod", endpoint, endpoint, discover))

	for _, step := range []struct {
		done    <-chan struct{}
		within  time.Duration
		failure string
	}{
		{listener.restored, 30 * time.Second, "subscriber stopped dialling during the outage"},
		{listener.reconnected, 7 * time.Second, "connection backoff exceeds the retry cap"},
		{server.subscribed, 7 * time.Second, "stream did not start after reconnecting"},
	} {
		select {
		case <-step.done:
		case <-time.After(step.within):
			t.Fatal(step.failure)
		}
	}
}

type grpcRejectingAdapter struct {
	sourceEndpointAdapter
}

func (*grpcRejectingAdapter) ParseGRPCResponse(*vllmpb.SubscribeKvEventsResponse) (uint64, EventBatch, error) {
	return 0, EventBatch{}, errors.New("bad batch")
}

// Each stream sends two batches and ends, except the third, which stays open.
type grpcTwoBatchServer struct {
	vllmpb.UnimplementedKvEventsServer
	streams atomic.Int32
	third   chan struct{}
}

func (s *grpcTwoBatchServer) SubscribeKvEvents(_ *vllmpb.SubscribeKvEventsRequest, stream vllmpb.KvEvents_SubscribeKvEventsServer) error {
	if s.streams.Add(1) == 3 {
		close(s.third)
		<-stream.Context().Done()
		return nil
	}
	for range 2 {
		if err := stream.Send(&vllmpb.SubscribeKvEventsResponse{}); err != nil {
			return err
		}
	}
	return nil
}

func TestGRPCSubscriberLogsFirstRejectedBatchOfEachStream(t *testing.T) {
	pool, err := NewConsumerPool(DefaultConfig(), &grpcRejectingAdapter{}, &recordingConsumer{})
	require.NoError(t, err)
	defer pool.Shutdown(t.Context())

	var logged atomic.Int32
	ctx := log.IntoContext(t.Context(), funcr.New(func(_, args string) {
		if strings.Contains(args, `"msg"="Rejected KV event batch" "error"="bad batch"`) {
			logged.Add(1)
		}
	}, funcr.Options{}))
	manager := NewSubscriberManager(pool)
	defer manager.Shutdown(t.Context())
	server := &grpcTwoBatchServer{third: make(chan struct{})}
	endpoint := grpctest.StartGRPCServer(t, func(s *grpc.Server) {
		vllmpb.RegisterKvEventsServer(s, server)
	})
	discover := func(context.Context, grpc.ClientConnInterface) (uint32, string, error) {
		return 0, "model", nil
	}
	rejected := metrics.EventsDropped.WithLabelValues("pod", "decode_error")
	before := testutil.ToFloat64(rejected)
	require.NoError(t, manager.EnsureGRPCSubscriber(ctx, "pod", endpoint, endpoint, discover))

	select {
	case <-server.third:
	case <-time.After(10 * time.Second):
		t.Fatal("subscriber did not reconnect twice")
	}
	require.EqualValues(t, 2, logged.Load())
	require.InDelta(t, 4, testutil.ToFloat64(rejected)-before, 0)
}
