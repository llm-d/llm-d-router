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

package p2p

import (
	"bytes"
	"context"
	"encoding/gob"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"
	"weak"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpctest"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

func newV2Replica(t testing.TB, name, listenAddress string) *replica {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	syncer := newP2PSyncer(ctx, "p2p", name, listenAddress, "", 30*time.Second, 10*time.Second)
	syncer.protocolVersion = protocolVersionV2
	require.NoError(t, syncer.Start(ctx))
	r := &replica{name: name, syncer: syncer, loads: newLoads(), peers: &staticPeers{}, cancel: cancel}
	syncer.SetPeerSource(r.peers)
	t.Cleanup(cancel)
	return r
}

// v1OnlyPeer serves only llmd.epp.p2psyncer.v1.PeerSync so tests can verify
// real gRPC Unimplemented negotiation and mixed-rollout behavior.
type v1OnlyPeer struct {
	listener net.Listener
	server   *grpc.Server

	mu     sync.Mutex
	values map[fwkdl.StateKey]map[string][]byte
	count  atomic.Int64
}

func newV1OnlyPeer(t testing.TB, listenAddress string) *v1OnlyPeer {
	t.Helper()
	listener, err := net.Listen("tcp", listenAddress)
	require.NoError(t, err)
	peer := &v1OnlyPeer{
		listener: listener,
		values:   map[fwkdl.StateKey]map[string][]byte{},
	}
	peer.server = grpc.NewServer(
		grpc.MaxRecvMsgSize(maxMessageBytes),
		grpc.MaxConcurrentStreams(maxStreamsPerConnection),
	)
	peer.server.RegisterService(&grpc.ServiceDesc{
		ServiceName: serviceName,
		HandlerType: (*any)(nil),
		Streams: []grpc.StreamDesc{{
			StreamName:    publishStream.StreamName,
			Handler:       func(_ any, stream grpc.ServerStream) error { return peer.receive(stream) },
			ClientStreams: true,
		}},
	}, peer)
	go func() { _ = peer.server.Serve(listener) }()
	t.Cleanup(peer.close)
	return peer
}

func (p *v1OnlyPeer) address() string { return p.listener.Addr().String() }

func (p *v1OnlyPeer) close() { p.server.Stop() }

func (p *v1OnlyPeer) receive(stream grpc.ServerStream) error {
	for {
		var msg []byte
		if err := stream.RecvMsg(&msg); err != nil {
			return nil
		}
		var env envelope
		if err := gob.NewDecoder(bytes.NewReader(msg)).Decode(&env); err != nil {
			continue
		}
		p.count.Add(1)
		p.mu.Lock()
		key := fwkdl.StateKey(env.Key)
		if p.values[key] == nil {
			p.values[key] = map[string][]byte{}
		}
		for endpointID, raw := range env.Values {
			p.values[key][endpointID] = append([]byte(nil), raw...)
		}
		for _, endpointID := range env.Deleted {
			delete(p.values[key], endpointID)
		}
		p.mu.Unlock()
	}
}

func (p *v1OnlyPeer) rawValue(key fwkdl.StateKey, endpointID string) ([]byte, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	raw, ok := p.values[key][endpointID]
	return raw, ok
}

func (p *v1OnlyPeer) requests() int64 {
	raw, ok := p.rawValue(testStateKey, testEndpointID)
	if !ok {
		return 0
	}
	v, err := crossreplica.DecodeValue(raw, &attrconcurrency.InFlightLoad{})
	if err != nil {
		return -1
	}
	return v.(*attrconcurrency.InFlightLoad).Requests
}

func TestProtocolVersionConfiguration(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	_, freePort, _ := net.SplitHostPort(listener.Addr().String())
	require.NoError(t, listener.Close())

	tests := []struct {
		name    string
		params  string
		want    string
		wantErr string
	}{
		{name: "default_v1", params: `{"port": "` + freePort + `"}`, want: protocolVersionV1},
		{name: "explicit_v1", params: `{"port": "` + freePort + `", "protocolVersion": "v1"}`, want: protocolVersionV1},
		{name: "explicit_v2", params: `{"port": "` + freePort + `", "protocolVersion": "v2"}`, want: protocolVersionV2},
		{name: "invalid_version", params: `{"port": "` + freePort + `", "protocolVersion": "v3"}`, wantErr: "protocolVersion"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			plugin, err := P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(tt.params)), nil)
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				return
			}
			require.NoError(t, err)
			syncer := plugin.(*P2PSyncer)
			t.Cleanup(syncer.close)
			assert.Equal(t, tt.want, syncer.protocolVersion)
		})
	}
}

func TestV2NegotiationSyncDeleteAndHeartbeat(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	b := newV2Replica(t, "b", "127.0.0.1:0")
	mesh(a, b)

	a.loads.set(testEndpointID, 4)
	b.loads.set(testEndpointID, 2)
	publishUntil(t, func() bool {
		return a.requests(testEndpointID) == 6 && b.requests(testEndpointID) == 6
	}, a, b)

	linkAB := a.link("b")
	require.NotNil(t, linkAB)
	assert.Equal(t, linkProtocolV2, linkAB.protocol(), "v2 peers must negotiate v2")

	require.NoError(t, a.syncer.Delete(t.Context(), testStateKey, testEndpointID))
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 2 }, eventually, tick)

	// Heartbeats advance peer liveness on b after a stops publishing values.
	b.syncer.recvMu.Lock()
	before := b.syncer.peers[a.syncer.replicaID].heardAt
	b.syncer.recvMu.Unlock()

	a.syncer.sendHeartbeat()
	require.Eventually(t, func() bool {
		b.syncer.recvMu.Lock()
		defer b.syncer.recvMu.Unlock()
		peer, ok := b.syncer.peers[a.syncer.replicaID]
		return ok && peer.heardAt.After(before)
	}, eventually, tick)
}

func TestV2LeavingWireFormat(t *testing.T) {
	frame, err := proto.Marshal(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Leaving{Leaving: &v2pb.Leaving{}},
	})
	require.NoError(t, err)
	want := protowire.AppendBytes(protowire.AppendTag(nil, 5, protowire.BytesType), nil)
	assert.Equal(t, want, frame)
}

func TestV2LeavingDropsOnlyDepartingReplica(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	b := newV2Replica(t, "b", "127.0.0.1:0")
	c := newV2Replica(t, "c", "127.0.0.1:0")
	legacy := newV1OnlyPeer(t, "127.0.0.1:0")
	a.loads.set(testEndpointID, 4)
	b.loads.set(testEndpointID, 2)
	c.loads.set(testEndpointID, 1)
	long := b.loads.spec()
	long.StateKey, long.StateTTL = "long", time.Minute
	require.NoError(t, b.syncer.Set(t.Context(), long, testEndpointID))
	b.publish(t)
	c.publish(t)
	mesh(a, b, c)
	a.peers.set(peerOf("b", b.address()), peerOf("c", c.address()), peerOf("legacy", legacy.address()))
	publishUntil(t, func() bool {
		return b.requests(testEndpointID) == 7 && c.requests(testEndpointID) == 7 && legacy.requests() == 4
	}, a, b, c)
	source := a.loads.spec()
	source.StateKey = long.StateKey
	require.NoError(t, a.syncer.Set(t.Context(), source, testEndpointID))
	require.Eventually(t, func() bool {
		peer, _, ok := b.syncer.PeerSnapshot(long, testEndpointID)
		return ok && peer.(*attrconcurrency.InFlightLoad).Requests == 4
	}, eventually, tick)
	_, before, _ := b.syncer.PeerSnapshot(long, testEndpointID)

	ctx, cancel := context.WithTimeout(t.Context(), eventually)
	defer cancel()
	var wg sync.WaitGroup
	for range 2 {
		wg.Go(func() { a.syncer.Close(ctx) })
	}
	wg.Wait()
	a.syncer.Close(ctx)
	require.NoError(t, ctx.Err())
	assert.Equal(t, int64(3), b.requests(testEndpointID))
	assert.Equal(t, int64(3), c.requests(testEndpointID))
	assert.Equal(t, int64(4), legacy.requests())
	peer, after, ok := b.syncer.PeerSnapshot(long, testEndpointID)
	require.True(t, ok)
	assert.Zero(t, peer.(*attrconcurrency.InFlightLoad).Requests)
	assert.Greater(t, after, before)
	b.syncer.recvMu.Lock()
	defer b.syncer.recvMu.Unlock()
	assert.NotContains(t, b.syncer.peers, a.syncer.replicaID)
	assert.Contains(t, b.syncer.peers, c.syncer.replicaID)
	assert.Empty(t, b.syncer.received[long.StateKey])
}

func TestV2LeavingReleasesSequencedState(t *testing.T) {
	const deletedEndpoint = "deleted"
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	require.NoError(t, s.Start(t.Context()))
	registerPrefixEndpoints(t, s, h, testEndpointID, deletedEndpoint)
	publish := func(replica string, epoch, hash uint64) grpc.BidiStreamingClient[v2pb.SyncRequest, v2pb.SyncResponse] {
		t.Helper()
		stream, _ := dialV2Sync(t, s.listener.Addr().String(), replica, uint32(maxV2MessageBytes))
		require.NoError(t, stream.Send(&v2pb.SyncRequest{
			Body: &v2pb.SyncRequest_Sequence{Sequence: &v2pb.SequenceBatch{
				StateKey: string(testPrefixStateKey),
				Pages: []*v2pb.SequencePage{
					{EndpointId: testEndpointID, Epoch: epoch, Elements: [][]byte{encodePrompt(hash)}},
					{EndpointId: deletedEndpoint, Epoch: epoch, Elements: [][]byte{encodePrompt(hash)}},
				},
			}},
		}))
		return stream
	}
	departing := publish("peer-1", 1, 42)
	publish("peer-2", 1, 77)
	require.NoError(t, departing.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Snapshot{Snapshot: &v2pb.SnapshotBatch{
			StateKey: string(testPrefixStateKey), Deleted: []string{deletedEndpoint},
		}},
	}))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		snap, _, ok := s.PeerSnapshot(h.spec(), testEndpointID)
		if assert.True(c, ok) {
			assert.Equal(c, [][]uint64{{42}, {77}}, snap.(*attrprefix.PrefixHashSet).Prompts)
		}
		_, seq, _, _ := storedPrefix(s, deletedEndpoint, "peer-1")
		if assert.NotNil(c, seq) {
			assert.True(c, seq.rejected)
		}
	}, eventually, tick)
	_, before, ok := s.PeerSnapshot(h.spec(), deletedEndpoint)
	require.True(t, ok)
	_, _, deletedAt, ok := storedPrefix(s, deletedEndpoint, "peer-1")
	require.True(t, ok)

	require.NoError(t, departing.Send(&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Leaving{Leaving: &v2pb.Leaving{}}}))
	_, err := departing.Recv()
	require.ErrorIs(t, err, io.EOF)
	snap, _, ok := s.PeerSnapshot(h.spec(), testEndpointID)
	require.True(t, ok)
	assert.Equal(t, [][]uint64{{77}}, snap.(*attrprefix.PrefixHashSet).Prompts)
	_, after, ok := s.PeerSnapshot(h.spec(), deletedEndpoint)
	require.True(t, ok)
	assert.Equal(t, before, after, "Leaving must not rebuild an already deleted endpoint")
	_, _, retainedAt, ok := storedPrefix(s, deletedEndpoint, "peer-1")
	assert.True(t, ok)
	assert.True(t, retainedAt.Equal(deletedAt), "Leaving must not extend an existing tombstone's TTL")
	value, seq, _, ok := storedPrefix(s, testEndpointID, "peer-1")
	if assert.True(t, ok) && assert.NotNil(t, seq) {
		assert.Nil(t, value)
		assert.True(t, seq.rejected)
		assert.Zero(t, seq.bytes)
	}
	s.recvMu.Lock()
	assert.NotContains(t, s.peers, "peer-1")
	assert.NotContains(t, s.seqPeerBytes, "peer-1")
	assert.Positive(t, s.seqPeerBytes["peer-2"])
	assert.Equal(t, s.seqPeerBytes["peer-2"], s.seqTotalBytes)
	s.recvMu.Unlock()

	// A newer stream passes the stream watermark even when it replays the same epoch.
	reconnect := func(epoch uint64, want [][]uint64) {
		t.Helper()
		stream := publish("peer-1", epoch, 42)
		require.NoError(t, stream.CloseSend())
		_, err := stream.Recv()
		require.ErrorIs(t, err, io.EOF)
		for _, endpointID := range []string{testEndpointID, deletedEndpoint} {
			snap, _, ok := s.PeerSnapshot(h.spec(), endpointID)
			require.True(t, ok)
			assert.Equal(t, want, snap.(*attrprefix.PrefixHashSet).Prompts, "endpoint %s", endpointID)
		}
	}
	reconnect(1, [][]uint64{{77}})
	reconnect(2, [][]uint64{{42}, {77}})
}

func TestV2LeavingDuringBudgetWait(t *testing.T) {
	peer := &customMaxFrameV2Server{maxFrameBytes: maxV2MessageBytes, received: map[string][]byte{}}
	addr := grpctest.StartGRPCServer(t, func(s *grpc.Server) { v2pb.RegisterPeerSyncServer(s, peer) })
	a := newV2Replica(t, "a", "127.0.0.1:0")
	s := a.syncer
	// Allow only the first of two snapshot frames through before shutdown.
	payload := &blob{Data: make([]byte, 600<<10)}
	spec := fwkdl.CrossReplicaSpec{StateKey: "bulk", Read: func(string) fwkdl.Cloneable { return payload }, Aggregate: func(v []any) any { return v[0] }}
	require.Empty(t, s.SetBatch(t.Context(), spec, []string{"first", "second"}, 0))
	s.outbound.mu.Lock()
	s.outbound.remaining, s.outbound.refill = 700<<10, time.Now().Add(time.Hour)
	s.outbound.mu.Unlock()
	a.peers.set(peerOf("peer", addr))
	require.Eventually(t, func() bool {
		peer.mu.Lock()
		defer peer.mu.Unlock()
		return len(peer.received) == 1
	}, eventually, tick)
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	s.Close(ctx)
	require.NoError(t, ctx.Err())
	peer.mu.Lock()
	defer peer.mu.Unlock()
	require.True(t, peer.sawLeaving)
	require.Len(t, peer.received, 1)
}

func TestV2LeavingWithStalledPeer(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	b := newV2Replica(t, "b", "127.0.0.1:0")
	stalled := newV2Replica(t, "stalled", "127.0.0.1:0")
	proxy := newProxy(t, stalled.address())
	b.publish(t)
	stalled.publish(t)
	a.loads.set(testEndpointID, 4)
	a.peers.set(peerOf("b", b.address()), peerOf("stalled", proxy.address()))
	b.peers.set(peerOf("a", a.address()))
	stalled.peers.set(peerOf("a", a.address()))
	publishUntil(t, func() bool {
		return b.requests(testEndpointID) == 4 && stalled.requests(testEndpointID) == 4
	}, a)
	proxy.setPaused(true)

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan struct{})
	go func() {
		a.syncer.Close(ctx)
		close(done)
	}()
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 0 }, eventually, tick)
	select {
	case <-done:
		t.Fatal("close returned before the stalled stream ended")
	default:
	}
	cancel()
	select {
	case <-done:
	case <-time.After(eventually):
		t.Fatal("stalled peer blocked shutdown after cancellation")
	}
	assert.Equal(t, int64(4), stalled.requests(testEndpointID))
	stalled.syncer.expire(time.Now().Add(time.Minute))
	assert.Zero(t, stalled.requests(testEndpointID))
}

func TestSupersededV2LeavingPreservesNewStream(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	b := newV2Replica(t, "b", "127.0.0.1:0")
	allowLoopbackClient(t, b)
	ctx, cancel := context.WithTimeout(t.Context(), eventually)
	defer cancel()
	old, err := v2pb.NewPeerSyncClient(grpctest.Dial(t, b.address())).Sync(ctx)
	require.NoError(t, err)
	require.NoError(t, old.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Hello{Hello: &v2pb.Hello{
			ReplicaId:    a.syncer.replicaID,
			Capabilities: []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
		}},
	}))
	_, err = old.Recv()
	require.NoError(t, err)
	b.publish(t)
	a.loads.set(testEndpointID, 5)
	mesh(a, b)
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 5 }, a)

	require.NoError(t, old.Send(&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Leaving{Leaving: &v2pb.Leaving{}}}))
	_, err = old.Recv()
	require.Equal(t, codes.Aborted, status.Code(err))
	assert.Equal(t, int64(5), b.requests(testEndpointID))
	b.syncer.recvMu.Lock()
	defer b.syncer.recvMu.Unlock()
	assert.Contains(t, b.syncer.peers, a.syncer.replicaID)
}

func TestV2FallsBackToV1OnlyOnUnimplemented(t *testing.T) {
	v1Peer := newV1OnlyPeer(t, "127.0.0.1:0")
	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("v1peer", v1Peer.address()))

	a.loads.set(testEndpointID, 7)
	publishUntil(t, func() bool { return v1Peer.requests() == 7 }, a)

	link := a.link("v1peer")
	require.NotNil(t, link)
	assert.Equal(t, linkProtocolV1, link.protocol(), "v1-only peer must trigger explicit v1 fallback")
}

type flakyV2Server struct {
	v2pb.UnimplementedPeerSyncServer
	v2Attempts atomic.Int64
	v1Calls    atomic.Int64
	inner      *v2Server
}

func (f *flakyV2Server) Sync(stream grpc.BidiStreamingServer[v2pb.SyncRequest, v2pb.SyncResponse]) error {
	if f.v2Attempts.Add(1) == 1 {
		return status.Error(codes.Unavailable, "transient transport error")
	}
	return f.inner.Sync(stream)
}

func TestV2DoesNotDowngradeOnTransportError(t *testing.T) {
	b := newV2Replica(t, "b", "127.0.0.1:0")
	b.publish(t)

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	srv := grpc.NewServer(grpc.MaxRecvMsgSize(maxV2MessageBytes))
	flaky := &flakyV2Server{inner: &v2Server{syncer: b.syncer}}
	srv.RegisterService(&grpc.ServiceDesc{
		ServiceName: serviceName,
		HandlerType: (*any)(nil),
		Streams: []grpc.StreamDesc{{
			StreamName: publishStream.StreamName,
			Handler: func(_ any, stream grpc.ServerStream) error {
				flaky.v1Calls.Add(1)
				return b.syncer.receive(stream)
			},
			ClientStreams: true,
		}},
	}, flaky)
	v2pb.RegisterPeerSyncServer(srv, flaky)
	go func() { _ = srv.Serve(listener) }()
	t.Cleanup(srv.Stop)

	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("b", listener.Addr().String()))
	a.loads.set(testEndpointID, 9)
	require.Eventually(t, func() bool {
		a.publish(t)
		return b.requests(testEndpointID) == 9
	}, 5*time.Second, tick)

	assert.GreaterOrEqual(t, flaky.v2Attempts.Load(), int64(2), "v2 must retry after Unavailable")
	assert.Zero(t, flaky.v1Calls.Load(), "transient transport error must not downgrade to v1")
	link := a.link("b")
	require.NotNil(t, link)
	assert.Equal(t, linkProtocolV2, link.protocol())
}

func TestV2UpgradeAndRollbackAcrossRestart(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")

	// Start peer on v1 only; a negotiates fallback to v1.
	v1Peer := newV1OnlyPeer(t, "127.0.0.1:0")
	addr := v1Peer.address()
	a.peers.set(peerOf("peer", addr))
	a.loads.set(testEndpointID, 3)
	publishUntil(t, func() bool { return v1Peer.requests() == 3 }, a)
	require.Equal(t, linkProtocolV1, a.link("peer").protocol())

	// Retain the pre-upgrade v1 queue reference so we can verify switching to v2
	// installs a fresh queue and later writes to the old reference never replay.
	link := a.link("peer")
	oldV1Queue := link.queue.Load()
	v1Peer.close()

	// Upgrade peer on the same address to a v2-capable replica; a promotes to v2.
	upgraded := newV2Replica(t, "peer", addr)
	upgraded.peers.set(peerOf("a", a.address()))
	a.loads.set(testEndpointID, 5)
	require.Eventually(t, func() bool {
		upgraded.publish(t)
		a.publish(t)
		return upgraded.requests(testEndpointID) == 5 && a.link("peer").protocol() == linkProtocolV2
	}, 5*time.Second, tick)
	assert.NotSame(t, oldV1Queue, link.queue.Load(), "upgrading to v2 must replace the active link queue")

	// Simulate a delayed publisher writing into the old v1 queue after the switch.
	staleV1 := make([]byte, 512)
	oldV1Queue.bytes.Add(int64(len(staleV1)))
	oldV1Queue.ch <- queuedFrame{data: staleV1}

	// Roll peer back to v1-only on the same address; a falls back to v1 cleanly
	// with a brand-new queue rather than reusing oldV1Queue.
	upgraded.syncer.close()
	rolledBack := newV1OnlyPeer(t, addr)
	a.loads.set(testEndpointID, 7)
	require.Eventually(t, func() bool {
		a.publish(t)
		return rolledBack.requests() == 7 && a.link("peer").protocol() == linkProtocolV1
	}, 5*time.Second, tick)
	assert.NotSame(t, oldV1Queue, link.queue.Load(), "rolling back to v1 must not reuse the pre-upgrade queue")
}

func TestMixedRolloutOversizedV1ValueStillReachesV2Peer(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	b := newV2Replica(t, "b", "127.0.0.1:0")
	v1Peer := newV1OnlyPeer(t, "127.0.0.1:0")

	a.peers.set(peerOf("b", b.address()), peerOf("v1peer", v1Peer.address()))
	b.peers.set(peerOf("a", a.address()))

	// Wait until b is connected on v2 and v1Peer has fallen back to v1.
	a.loads.set(testEndpointID, 1)
	require.Eventually(t, func() bool {
		b.publish(t)
		a.publish(t)
		linkB := a.link("b")
		linkV1 := a.link("v1peer")
		return b.requests(testEndpointID) == 1 &&
			v1Peer.requests() == 1 &&
			linkB != nil && linkB.protocol() == linkProtocolV2 &&
			linkV1 != nil && linkV1.protocol() == linkProtocolV1
	}, 5*time.Second, tick)

	// x/one_mib encodes close to 1 MiB, so it exceeds v1's 1 MiB frame limit
	// with gob headers while fitting inside v2's 1 MiB + 64 KiB frame limit.
	const (
		smallID  = "x/small"
		oneMiBID = "x/one_mib"
		blobKey  = fwkdl.StateKey("blob")
	)
	sizes := map[string]int{
		smallID:  1024,
		oneMiBID: maxMessageBytes - 64,
	}
	spec := fwkdl.CrossReplicaSpec{
		StateKey: blobKey,
		Read: func(endpointID string) fwkdl.Cloneable {
			return &blob{Data: make([]byte, sizes[endpointID])}
		},
		Aggregate: func(values []any) any {
			if len(values) == 0 {
				return &blob{}
			}
			return values[0]
		},
	}
	endpoints := []string{smallID, oneMiBID}
	require.Empty(t, b.syncer.SetBatch(t.Context(), spec, endpoints, time.Second))

	failures := a.syncer.SetBatch(t.Context(), spec, endpoints, time.Second)
	require.ErrorIs(t, failures[oneMiBID], errMessageTooLarge, "v1 oversize must be reported explicitly")
	assert.NotContains(t, failures, smallID)
	var partial *fwkdl.PartialPublishError
	require.ErrorAs(t, failures[oneMiBID], &partial, "the v2 peer received the value")

	require.Eventually(t, func() bool {
		vSmall, okSmall := b.syncer.loadCacheEntry(b.syncer.cacheKey(blobKey, smallID))
		vBig, okBig := b.syncer.loadCacheEntry(b.syncer.cacheKey(blobKey, oneMiBID))
		_, v1Small := v1Peer.rawValue(blobKey, smallID)
		return okSmall && vSmall.peers == 1 &&
			okBig && vBig.peers == 1 &&
			v1Small
	}, eventually, tick, "v2 peer must still receive the 1 MiB value while v1 peer receives small values")

	_, v1Big := v1Peer.rawValue(blobKey, oneMiBID)
	assert.False(t, v1Big, "v1 peer must not receive a frame exceeding the v1 limit")

	// Values exceeding maxV2MessageBytes fail for v2 as well.
	sizes[oneMiBID] = maxV2MessageBytes
	oversized := a.syncer.SetBatch(t.Context(), spec, []string{oneMiBID}, time.Second)
	require.ErrorIs(t, oversized[oneMiBID], errMessageTooLarge)
	assert.False(t, errors.As(oversized[oneMiBID], &partial), "a failure on every v1 and v2 peer is not partial")
}

func TestSupersededStreamMessagesAreDiscarded(t *testing.T) {
	const peerReplica = "peer-same-replica-id"
	b := newV2Replica(t, "b", "127.0.0.1:0")
	allowLoopbackClient(t, b)
	b.publish(t)

	encodeLoad := func(n int64) []byte {
		t.Helper()
		raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: n})
		require.NoError(t, err)
		return raw
	}
	encodeV1 := func(n int64) []byte {
		t.Helper()
		var buf bytes.Buffer
		require.NoError(t, gob.NewEncoder(&buf).Encode(envelope{
			Key: string(testStateKey), Replica: peerReplica, Pod: "peer",
			Values: map[string][]byte{testEndpointID: encodeLoad(n)},
		}))
		return buf.Bytes()
	}

	dial := func() *grpc.ClientConn {
		t.Helper()
		conn, err := grpc.NewClient(b.address(), grpc.WithTransportCredentials(insecure.NewCredentials()))
		require.NoError(t, err)
		t.Cleanup(func() { _ = conn.Close() })
		return conn
	}

	// Stream 1 (v1) delivers 1.
	conn1 := dial()
	s1, err := conn1.NewStream(t.Context(), &publishStream, publishMethod, grpc.CallContentSubtype(P2PSyncerType))
	require.NoError(t, err)
	require.NoError(t, s1.SendMsg(encodeV1(1)))
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 1 }, eventually, tick)

	// Stream 2 (v2) from the same replica supersedes stream 1 and delivers 2.
	conn2 := dial()
	s2, err := v2pb.NewPeerSyncClient(conn2).Sync(t.Context())
	require.NoError(t, err)
	require.NoError(t, s2.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Hello{
			Hello: &v2pb.Hello{
				ReplicaId:     peerReplica,
				PodName:       "peer",
				MaxFrameBytes: uint32(maxV2MessageBytes),
				Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
			},
		},
	}))
	ack, err := s2.Recv()
	require.NoError(t, err)
	require.NotNil(t, ack.GetHelloAck())
	sendV2 := func(n int64) {
		t.Helper()
		require.NoError(t, s2.Send(&v2pb.SyncRequest{
			Body: &v2pb.SyncRequest_Snapshot{
				Snapshot: &v2pb.SnapshotBatch{
					StateKey: string(testStateKey),
					Values:   []*v2pb.EndpointValue{{EndpointId: testEndpointID, Payload: encodeLoad(n)}},
				},
			},
		}))
	}
	sendV2(2)
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 2 }, eventually, tick)

	// Expire the peer entry while stream 1 and stream 2 are both still open;
	// stream 1 must remain superseded instead of restoring stale load.
	b.syncer.expire(time.Now().Add(time.Minute))
	require.Zero(t, b.requests(testEndpointID))

	// Late message on superseded v1 stream 1 must be ignored and abort the stream.
	require.NoError(t, s1.SendMsg(encodeV1(99)))
	require.NoError(t, s1.CloseSend())
	err = s1.RecvMsg(new([]byte))
	require.Equal(t, codes.Aborted, status.Code(err), "superseded v1 stream must exit with Aborted")
	assert.Zero(t, b.requests(testEndpointID), "superseded v1 stream must not restore state after peer expiry")

	// Stream 3 (v1, rollback) supersedes v2 stream 2 and delivers 4.
	conn3 := dial()
	s3, err := conn3.NewStream(t.Context(), &publishStream, publishMethod, grpc.CallContentSubtype(P2PSyncerType))
	require.NoError(t, err)
	require.NoError(t, s3.SendMsg(encodeV1(4)))
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 4 }, eventually, tick)

	// Late message on superseded v2 stream 2 must be ignored and abort the stream.
	sendV2(88)
	require.NoError(t, s2.CloseSend())
	_, err = s2.Recv()
	require.Equal(t, codes.Aborted, status.Code(err), "superseded v2 stream must exit with Aborted")
	assert.Equal(t, int64(4), b.requests(testEndpointID), "superseded v2 stream must not overwrite rolled-back v1 state")

	// Closing the final stream releases the replica's stream watermark entry.
	require.NoError(t, s3.CloseSend())
	_ = s3.RecvMsg(new([]byte))
	require.Eventually(t, func() bool {
		b.syncer.recvMu.Lock()
		defer b.syncer.recvMu.Unlock()
		_, exists := b.syncer.peerStreams[peerReplica]
		return !exists
	}, eventually, tick)
}

func TestV2HandshakeRejectsMalformedAndUnsupportedHello(t *testing.T) {
	b := newV2Replica(t, "b", "127.0.0.1:0")
	allowLoopbackClient(t, b)
	conn, err := grpc.NewClient(b.address(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })

	t.Run("missing_hello", func(t *testing.T) {
		stream, err := v2pb.NewPeerSyncClient(conn).Sync(t.Context())
		require.NoError(t, err)
		require.NoError(t, stream.Send(&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Heartbeat{Heartbeat: &v2pb.Heartbeat{}}}))
		_, err = stream.Recv()
		require.Equal(t, codes.InvalidArgument, status.Code(err))
	})

	t.Run("missing_snapshot_capability", func(t *testing.T) {
		stream, err := v2pb.NewPeerSyncClient(conn).Sync(t.Context())
		require.NoError(t, err)
		require.NoError(t, stream.Send(&v2pb.SyncRequest{
			Body: &v2pb.SyncRequest_Hello{
				Hello: &v2pb.Hello{ReplicaId: "peer-nocap", PodName: "peer"},
			},
		}))
		_, err = stream.Recv()
		require.Equal(t, codes.Unimplemented, status.Code(err))
	})
}

func TestV2QueueBoundsAndOversizedInboundFrame(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	link := &peerLink{}
	q := link.setProtocol(linkProtocolV2)
	a.syncer.linkList.Store(&[]*peerLink{link})

	req := &v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Snapshot{
			Snapshot: &v2pb.SnapshotBatch{
				StateKey: string(testStateKey),
				Values:   []*v2pb.EndpointValue{{EndpointId: testEndpointID, Payload: make([]byte, maxMessageBytes)}},
			},
		},
	}
	frame, err := proto.Marshal(req)
	require.NoError(t, err)
	frameSize := int64(len(frame))
	for range maxV2QueuedBytes/int(frameSize) + 2 {
		a.syncer.enqueueV2(frame)
	}
	assert.LessOrEqual(t, q.bytes.Load(), int64(maxV2QueuedBytes))
	assert.Equal(t, int(maxV2QueuedBytes/frameSize), len(q.ch))

	// A v2 frame larger than maxV2MessageBytes ends only its own stream.
	b := newV2Replica(t, "b", "127.0.0.1:0")
	allowLoopbackClient(t, b)
	conn, err := grpc.NewClient(b.address(),
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultCallOptions(grpc.MaxCallSendMsgSize(maxV2MessageBytes*2)),
	)
	require.NoError(t, err)
	t.Cleanup(func() { _ = conn.Close() })
	stream, err := v2pb.NewPeerSyncClient(conn).Sync(t.Context())
	require.NoError(t, err)
	require.NoError(t, stream.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Hello{
			Hello: &v2pb.Hello{
				ReplicaId:     "oversize-peer",
				PodName:       "oversize",
				MaxFrameBytes: uint32(maxV2MessageBytes),
				Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
			},
		},
	}))
	_, err = stream.Recv()
	require.NoError(t, err)
	_ = stream.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Snapshot{
			Snapshot: &v2pb.SnapshotBatch{
				StateKey: string(testStateKey),
				Values:   []*v2pb.EndpointValue{{EndpointId: testEndpointID, Payload: make([]byte, maxV2MessageBytes+1)}},
			},
		},
	})
	_, err = stream.Recv()
	require.Error(t, err, "oversized v2 inbound frame must end its stream")

	mesh(a, b)
	a.loads.set(testEndpointID, 6)
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 6 }, a, b)
}

type customMaxFrameV2Server struct {
	v2pb.UnimplementedPeerSyncServer
	maxFrameBytes uint32

	mu           sync.Mutex
	maxSeenBytes int
	sawLeaving   bool
	received     map[string][]byte
	v2Streams    atomic.Int64
	v1Received   atomic.Int64
}

func (c *customMaxFrameV2Server) Sync(stream grpc.BidiStreamingServer[v2pb.SyncRequest, v2pb.SyncResponse]) error {
	c.v2Streams.Add(1)
	req, err := stream.Recv()
	if err != nil {
		return err
	}
	if req.GetHello() == nil {
		return status.Error(codes.InvalidArgument, "missing hello")
	}
	if err := stream.Send(&v2pb.SyncResponse{
		Body: &v2pb.SyncResponse_HelloAck{
			HelloAck: &v2pb.HelloAck{
				ReplicaId:     "custom-frame-peer",
				PodName:       "custom-frame-peer",
				MaxFrameBytes: c.maxFrameBytes,
				Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
			},
		},
	}); err != nil {
		return err
	}
	for {
		req, err := stream.Recv()
		if err != nil {
			return nil
		}
		size := proto.Size(req)
		c.mu.Lock()
		if size > c.maxSeenBytes {
			c.maxSeenBytes = size
		}
		if req.GetLeaving() != nil {
			c.sawLeaving = true
		}
		if snap := req.GetSnapshot(); snap != nil {
			for _, ev := range snap.GetValues() {
				c.received[ev.GetEndpointId()] = append([]byte(nil), ev.GetPayload()...)
			}
		}
		c.mu.Unlock()
	}
}

func TestV2LeavingWhenPeerIgnoresControlFrame(t *testing.T) {
	// This server reads until EOF, as a v2 receiver without Leaving support does.
	peer := &customMaxFrameV2Server{maxFrameBytes: maxV2MessageBytes, received: map[string][]byte{}}
	addr := grpctest.StartGRPCServer(t, func(s *grpc.Server) {
		v2pb.RegisterPeerSyncServer(s, peer)
	})
	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.loads.set(testEndpointID, 4)
	a.publish(t)
	// Hold the initial sync after HelloAck until the sender is asked to leave.
	a.syncer.sendMu.Lock()
	go func() {
		defer a.syncer.sendMu.Unlock()
		select {
		case <-a.syncer.leaving:
		case <-t.Context().Done():
		}
	}()
	a.peers.set(peerOf("peer", addr))
	require.Eventually(t, func() bool {
		link := a.link("peer")
		return link != nil && link.downSince.Load() == 0
	}, eventually, tick)

	ctx, cancel := context.WithTimeout(t.Context(), eventually)
	defer cancel()
	a.syncer.Close(ctx)
	require.NoError(t, ctx.Err())
	peer.mu.Lock()
	defer peer.mu.Unlock()
	assert.True(t, peer.sawLeaving, "the peer must receive Leaving before EOF")
	assert.Empty(t, peer.received, "the initial sync must yield to Leaving")
}

func TestV2NegotiatedMaxFrameBytes(t *testing.T) {
	t.Run("smaller_frame_limit_and_prequeued_drop", func(t *testing.T) {
		const peerLimit = 4096
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		custom := &customMaxFrameV2Server{
			maxFrameBytes: peerLimit,
			received:      map[string][]byte{},
		}
		srv := grpc.NewServer(grpc.MaxRecvMsgSize(peerLimit))
		v2pb.RegisterPeerSyncServer(srv, custom)
		go func() { _ = srv.Serve(listener) }()
		t.Cleanup(srv.Stop)

		a := newV2Replica(t, "a", "127.0.0.1:0")
		a.peers.set(peerOf("peer", listener.Addr().String()))
		require.Eventually(t, func() bool {
			l := a.link("peer")
			return l != nil && l.downSince.Load() == 0 && l.v2MaxFrame.Load() == peerLimit
		}, eventually, tick)

		// Enqueue an oversized frame directly as if queued before HelloAck; the
		// sender loop must drop it without breaking the stream.
		q := a.link("peer").queue.Load()
		oversizedPreQueued := make([]byte, peerLimit+1024)
		q.bytes.Add(int64(len(oversizedPreQueued)))
		q.ch <- queuedFrame{data: oversizedPreQueued}

		sizes := map[string]int{
			"x/fit-1":   1800,
			"x/fit-2":   1800,
			"x/fit-3":   1800,
			"x/too-big": peerLimit,
		}
		spec := fwkdl.CrossReplicaSpec{
			StateKey: "blob",
			Read: func(endpointID string) fwkdl.Cloneable {
				return &blob{Data: make([]byte, sizes[endpointID])}
			},
			Aggregate: func(values []any) any {
				if len(values) == 0 {
					return &blob{}
				}
				return values[0]
			},
		}
		endpoints := []string{"x/fit-1", "x/fit-2", "x/fit-3", "x/too-big"}
		failures := a.syncer.SetBatch(t.Context(), spec, endpoints, time.Second)
		require.ErrorIs(t, failures["x/too-big"], errMessageTooLarge)
		assert.Len(t, failures, 1)

		require.Eventually(t, func() bool {
			custom.mu.Lock()
			defer custom.mu.Unlock()
			_, ok1 := custom.received["x/fit-1"]
			_, ok2 := custom.received["x/fit-2"]
			_, ok3 := custom.received["x/fit-3"]
			return ok1 && ok2 && ok3
		}, eventually, tick)

		custom.mu.Lock()
		maxSeen := custom.maxSeenBytes
		_, gotTooBig := custom.received["x/too-big"]
		custom.mu.Unlock()
		assert.LessOrEqual(t, maxSeen, peerLimit)
		assert.False(t, gotTooBig)
		assert.Equal(t, int64(1), custom.v2Streams.Load(), "oversized pre-queued frame must be dropped without breaking the stream")
	})

	t.Run("below_min_falls_back_to_v1", func(t *testing.T) {
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		custom := &customMaxFrameV2Server{
			maxFrameBytes: minV2FrameBytes - 1,
			received:      map[string][]byte{},
		}
		srv := grpc.NewServer(grpc.MaxRecvMsgSize(maxV2MessageBytes))
		srv.RegisterService(&grpc.ServiceDesc{
			ServiceName: serviceName,
			HandlerType: (*any)(nil),
			Streams: []grpc.StreamDesc{{
				StreamName: publishStream.StreamName,
				Handler: func(_ any, stream grpc.ServerStream) error {
					for {
						var msg []byte
						if err := stream.RecvMsg(&msg); err != nil {
							return nil
						}
						custom.v1Received.Add(1)
					}
				},
				ClientStreams: true,
			}},
		}, custom)
		v2pb.RegisterPeerSyncServer(srv, custom)
		go func() { _ = srv.Serve(listener) }()
		t.Cleanup(srv.Stop)

		a := newV2Replica(t, "a", "127.0.0.1:0")
		a.peers.set(peerOf("peer", listener.Addr().String()))
		a.loads.set(testEndpointID, 3)
		publishUntil(t, func() bool {
			l := a.link("peer")
			return l != nil && l.protocol() == linkProtocolV1 && custom.v1Received.Load() > 0
		}, a)
	})
}

func TestPackV2SizeMatchesProtoMarshal(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	for _, key := range []fwkdl.StateKey{"", "inflight", "prefix/window/long-key"} {
		values := map[string][]byte{
			"x/zero":  {},
			"x/small": make([]byte, 127),
			"x/var1":  make([]byte, 128),
			"x/var2":  make([]byte, 16384),
			"x/fit":   make([]byte, 2000),
		}
		const limit = 20000
		failures := map[string]error{}
		links[0].v2MaxFrame.Store(limit)
		jobs, _, _ := s.encodeValuesV2(key, values, failures)
		require.Empty(t, failures)
		s.queueTransfersV2(0, jobs)
		gotEndpoints := map[string]int{}
		for len(q.ready) > 0 {
			page := takePage(t, q)
			frame := encodePage(t, page)
			require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, page))
			assert.LessOrEqual(t, len(frame), limit)
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(frame, &req))
			assert.Equal(t, len(frame), proto.Size(&req))
			snap := req.GetSnapshot()
			require.NotNil(t, snap)
			assert.Equal(t, string(key), snap.GetStateKey())
			snapSize := v2SnapshotBaseSize(snap.GetStateKey())
			for _, ev := range snap.GetValues() {
				snapSize += v2EndpointEntrySize(ev)
				gotEndpoints[ev.GetEndpointId()] = len(ev.GetPayload())
			}
			assert.Equal(t, len(frame), v2SnapshotFrameSize(snapSize))
		}
		assert.Len(t, gotEndpoints, len(values))
		require.Zero(t, q.bytes.Load())
	}
}

func TestV2RestartedPeerGetsStateBeforeRefresh(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	b := newV2Replica(t, "b", "127.0.0.1:0")
	mesh(a, b)
	a.loads.set(testEndpointID, 5)
	publishUntil(t, func() bool { return b.requests(testEndpointID) == 5 }, a, b)

	address := b.address()
	b.syncer.close()
	restarted := newV2Replica(t, "b", address)
	restarted.peers.set(peerOf("a", a.address()))
	publishUntil(t, func() bool { return restarted.requests(testEndpointID) == 5 }, a, restarted)
	assert.Equal(t, linkProtocolV2, a.link("b").protocol())
}

func TestV2SyncLinkSendsQueuedDeletesBeforeValues(t *testing.T) {
	const deleted, recreated = "x/deleted", "x/recreated"
	s, _ := newSequenceTestSyncer(t, time.Minute, time.Second)
	loads := newLoads()
	link := &peerLink{}
	q := link.setProtocol(linkProtocolV2)
	link.v2MaxFrame.Store(maxV2MessageBytes)
	s.linkList.Store(&[]*peerLink{link})
	loads.set(deleted, 1)
	loads.set(recreated, 2)
	require.Empty(t, s.SetBatch(t.Context(), loads.spec(), []string{deleted, recreated}, time.Second))
	require.NoError(t, s.Delete(t.Context(), testStateKey, deleted))
	require.NoError(t, s.Delete(t.Context(), testStateKey, recreated))
	loads.set(recreated, 3)
	require.Empty(t, s.SetBatch(t.Context(), loads.spec(), []string{recreated}, time.Second))

	require.ErrorIs(t, syncTestLink(t, s, &brokenStream{}, link), io.EOF)
	stream := &sentFrames{}
	require.NoError(t, syncTestLink(t, s, stream, link))
	require.Len(t, stream.frames, 3)
	snapshots := make([]*v2pb.SnapshotBatch, len(stream.frames))
	for i, frame := range stream.frames {
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(frame, &req))
		snapshots[i] = req.GetSnapshot()
		require.NotNil(t, snapshots[i])
	}
	assert.Equal(t, []string{deleted}, snapshots[0].GetDeleted())
	assert.Equal(t, []string{recreated}, snapshots[1].GetDeleted())
	require.Len(t, snapshots[2].GetValues(), 1)
	assert.Equal(t, recreated, snapshots[2].GetValues()[0].GetEndpointId())
	assert.Equal(t, encodedLoad(t, 3), snapshots[2].GetValues()[0].GetPayload())
	assert.Empty(t, q.ch)
	assert.Zero(t, q.bytes.Load())
	assert.Zero(t, q.deleteBytes)
}

func openV2Stream(t *testing.T, client v2pb.PeerSyncClient, replica string) v2pb.PeerSync_SyncClient {
	t.Helper()
	stream, err := client.Sync(t.Context())
	require.NoError(t, err)
	require.NoError(t, stream.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Hello{Hello: &v2pb.Hello{
			ReplicaId:     replica,
			PodName:       "peer",
			MaxFrameBytes: uint32(maxV2MessageBytes),
			Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
		}},
	}))
	_, err = stream.Recv()
	require.NoError(t, err)
	return stream
}

func TestDelayedFirstFrameAfterNewerStreamClosesIsRejected(t *testing.T) {
	const peerReplica = "peer-delayed-first-frame"
	tests := []struct {
		name              string
		expireBeforeFrame bool
		leaving           bool
		priorLeaves       int
		laterLeaves       int
		wantLoad          int64
	}{
		{name: "before_expiry", wantLoad: 2},
		{name: "after_expiry", expireBeforeFrame: true, wantLoad: 0},
		{name: "after_leaving", leaving: true, wantLoad: 0},
		{name: "leaving_at_limit", leaving: true, priorLeaves: maxRetainedStreams - 1},
		{name: "leaving_over_limit", leaving: true, priorLeaves: maxRetainedStreams},
		{name: "after_watermark_eviction", leaving: true, laterLeaves: maxRetainedStreams},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := newV2Replica(t, "b", "127.0.0.1:0")
			allowLoopbackClient(t, b)
			b.publish(t)

			encodeLoad := func(n int64) []byte {
				t.Helper()
				raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: n})
				require.NoError(t, err)
				return raw
			}

			// Open an older v1 stream without sending its first identifying frame yet.
			conn1 := grpctest.Dial(t, b.address())
			older, err := conn1.NewStream(t.Context(), &publishStream, publishMethod, grpc.CallContentSubtype(P2PSyncerType))
			require.NoError(t, err)
			require.Eventually(t, func() bool { return b.syncer.nextStreamSeq.Load() == 1 }, eventually, tick)

			client := v2pb.NewPeerSyncClient(grpctest.Dial(t, b.address()))
			closeStream := func(stream v2pb.PeerSync_SyncClient) {
				t.Helper()
				if tt.leaving {
					require.NoError(t, stream.Send(&v2pb.SyncRequest{
						Body: &v2pb.SyncRequest_Leaving{Leaving: &v2pb.Leaving{}},
					}))
				}
				require.NoError(t, stream.CloseSend())
				_, err := stream.Recv()
				require.ErrorIs(t, err, io.EOF)
			}
			// Each departure frees a peer slot while the older stream pins its watermark.
			departures := func(count int) {
				t.Helper()
				for i := range count {
					closeStream(openV2Stream(t, client, fmt.Sprintf("departed-%d", i)))
				}
			}
			departures(tt.priorLeaves)
			newer := openV2Stream(t, client, peerReplica)
			require.NoError(t, newer.Send(&v2pb.SyncRequest{
				Body: &v2pb.SyncRequest_Snapshot{
					Snapshot: &v2pb.SnapshotBatch{
						StateKey: string(testStateKey),
						Values:   []*v2pb.EndpointValue{{EndpointId: testEndpointID, Payload: encodeLoad(2)}},
					},
				},
			}))
			require.Eventually(t, func() bool { return b.requests(testEndpointID) == 2 }, eventually, tick)
			closeStream(newer)
			departures(tt.laterLeaves)
			if tt.leaving {
				require.Zero(t, b.requests(testEndpointID))
			} else {
				require.Equal(t, int64(2), b.requests(testEndpointID))
			}

			require.Eventually(t, func() bool {
				b.syncer.recvMu.Lock()
				defer b.syncer.recvMu.Unlock()
				st := b.syncer.peerStreams[peerReplica]
				if tt.laterLeaves > 0 {
					return st == nil && len(b.syncer.peerStreams) <= maxRetainedStreams
				}
				return st != nil && st.open == 0
			}, eventually, tick)

			if tt.expireBeforeFrame {
				b.syncer.expire(time.Now().Add(time.Minute))
				require.Zero(t, b.requests(testEndpointID))
			}

			var buf bytes.Buffer
			require.NoError(t, gob.NewEncoder(&buf).Encode(envelope{
				Key:     string(testStateKey),
				Replica: peerReplica,
				Pod:     "peer",
				Values:  map[string][]byte{testEndpointID: encodeLoad(99)},
			}))
			require.NoError(t, older.SendMsg(buf.Bytes()))
			require.NoError(t, older.CloseSend())
			err = older.RecvMsg(new([]byte))
			require.Equal(t, codes.Aborted, status.Code(err), "delayed first frame on older stream must abort")
			assert.Equal(t, tt.wantLoad, b.requests(testEndpointID), "delayed first frame must not restore superseded state")

			require.Eventually(t, func() bool {
				b.syncer.recvMu.Lock()
				defer b.syncer.recvMu.Unlock()
				return len(b.syncer.peerStreams) == 0 && len(b.syncer.unidentifiedStreams) == 0
			}, eventually, tick)
		})
	}
}

func TestClosingUnidentifiedStreamPrunesWatermark(t *testing.T) {
	const peerReplica = "peer-pruned-watermark"
	b := newV2Replica(t, "b", "127.0.0.1:0")
	allowLoopbackClient(t, b)
	b.publish(t)

	dial := func() *grpc.ClientConn {
		t.Helper()
		conn, err := grpc.NewClient(b.address(), grpc.WithTransportCredentials(insecure.NewCredentials()))
		require.NoError(t, err)
		t.Cleanup(func() { _ = conn.Close() })
		return conn
	}

	older, err := dial().NewStream(t.Context(), &publishStream, publishMethod, grpc.CallContentSubtype(P2PSyncerType))
	require.NoError(t, err)
	require.Eventually(t, func() bool { return b.syncer.nextStreamSeq.Load() == 1 }, eventually, tick)

	newer, err := v2pb.NewPeerSyncClient(dial()).Sync(t.Context())
	require.NoError(t, err)
	require.NoError(t, newer.Send(&v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Hello{
			Hello: &v2pb.Hello{
				ReplicaId:     peerReplica,
				PodName:       "peer",
				MaxFrameBytes: uint32(maxV2MessageBytes),
				Capabilities:  []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS},
			},
		},
	}))
	_, err = newer.Recv()
	require.NoError(t, err)
	require.NoError(t, newer.CloseSend())
	_, err = newer.Recv()
	require.ErrorIs(t, err, io.EOF)

	require.Eventually(t, func() bool {
		b.syncer.recvMu.Lock()
		defer b.syncer.recvMu.Unlock()
		st := b.syncer.peerStreams[peerReplica]
		return st != nil && st.open == 0
	}, eventually, tick)

	require.NoError(t, older.CloseSend())
	_ = older.RecvMsg(new([]byte))
	require.Eventually(t, func() bool {
		b.syncer.recvMu.Lock()
		defer b.syncer.recvMu.Unlock()
		return len(b.syncer.peerStreams) == 0 && len(b.syncer.unidentifiedStreams) == 0
	}, eventually, tick)
}

func TestRetainedStreamWatermarksAreBounded(t *testing.T) {
	b := newV2Replica(t, "b", "127.0.0.1:0")
	allowLoopbackClient(t, b)
	openV1 := func() grpc.ClientStream {
		t.Helper()
		seq := b.syncer.nextStreamSeq.Load() + 1
		conn := grpctest.Dial(t, b.address())
		stream, err := conn.NewStream(t.Context(), &publishStream, publishMethod, grpc.CallContentSubtype(P2PSyncerType))
		require.NoError(t, err)
		require.Eventually(t, func() bool { return b.syncer.nextStreamSeq.Load() == seq }, eventually, tick)
		return stream
	}

	// An older stream that never identifies itself keeps later records alive.
	openV1()
	var pending grpc.ClientStream
	active := openV2Stream(t, v2pb.NewPeerSyncClient(grpctest.Dial(t, b.address())), "active")
	client := v2pb.NewPeerSyncClient(grpctest.Dial(t, b.address()))
	for i := range maxRetainedStreams + maxPeers {
		if i == maxRetainedStreams {
			pending = openV1()
		}
		// Free the peer slots so each new replica ID is accepted.
		if i%maxPeers == 0 {
			b.syncer.expire(time.Now().Add(time.Minute))
		}
		stream := openV2Stream(t, client, fmt.Sprintf("peer-%d", i))
		require.NoError(t, stream.CloseSend())
		_, err := stream.Recv()
		require.ErrorIs(t, err, io.EOF)
	}

	// Both the identified stream and a handshake newer than the evicted
	// records must still be able to publish heartbeats.
	b.syncer.expire(time.Now().Add(time.Minute))
	require.NoError(t, active.Send(&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Heartbeat{Heartbeat: &v2pb.Heartbeat{}}}))
	require.NoError(t, active.CloseSend())
	_, err := active.Recv()
	require.ErrorIs(t, err, io.EOF)

	var buf bytes.Buffer
	require.NoError(t, gob.NewEncoder(&buf).Encode(envelope{Key: heartbeatKey, Replica: "pending"}))
	require.NoError(t, pending.SendMsg(buf.Bytes()))
	require.NoError(t, pending.CloseSend())
	require.Eventually(t, func() bool {
		b.syncer.recvMu.Lock()
		defer b.syncer.recvMu.Unlock()
		return len(b.syncer.peerStreams) == maxRetainedStreams &&
			b.syncer.peers["active"] != nil && b.syncer.peers["pending"] != nil
	}, eventually, tick)
}

func TestV2AllV1FallbackReportsOversizeUntilItFits(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	legacy := newV1OnlyPeer(t, "127.0.0.1:0")
	a.peers.set(peerOf("legacy", legacy.address()))
	a.loads.set(testEndpointID, 7)
	publishUntil(t, func() bool { return legacy.requests() == 7 }, a)
	require.Equal(t, linkProtocolV1, a.link("legacy").protocol())

	const (
		blobKey = fwkdl.StateKey("blob")
		gobOver = "x/gob-over"
		rawOver = "x/raw-over"
	)
	sizes := map[string]int{
		gobOver: maxMessageBytes - 64,
		rawOver: maxMessageBytes + 1024,
	}
	spec := fwkdl.CrossReplicaSpec{
		StateKey:  blobKey,
		Read:      func(endpointID string) fwkdl.Cloneable { return &blob{Data: make([]byte, sizes[endpointID])} },
		Aggregate: func([]any) any { return &blob{} },
	}
	endpoints := []string{gobOver, rawOver}
	for range 2 {
		failures := a.syncer.SetBatch(t.Context(), spec, endpoints, time.Second)
		for _, id := range endpoints {
			require.ErrorIs(t, failures[id], errMessageTooLarge)
			var partial *fwkdl.PartialPublishError
			require.False(t, errors.As(failures[id], &partial), "no v2 peer received the value")
			_, _, registered := a.syncer.PeerSnapshot(spec, id)
			assert.False(t, registered)
			_, got := legacy.rawValue(blobKey, id)
			assert.False(t, got)
		}
	}

	sizes[gobOver] = 1
	sizes[rawOver] = 1
	assert.Empty(t, a.syncer.SetBatch(t.Context(), spec, endpoints, time.Second))
	require.Eventually(t, func() bool {
		_, gotGob := legacy.rawValue(blobKey, gobOver)
		_, gotRaw := legacy.rawValue(blobKey, rawOver)
		return gotGob && gotRaw
	}, eventually, tick)
}

func TestFilterV1ValuesSkipsV2FailuresAndOversizedPayloads(t *testing.T) {
	allFit := map[string][]byte{
		"x/small": make([]byte, 16),
		"x/exact": make([]byte, maxMessageBytes),
	}
	v1Failures := map[string]error{}
	got := filterV1Values(allFit, map[string]error{}, v1Failures)
	assert.Empty(t, v1Failures)
	assert.Len(t, got, 2)
	got["x/alias"] = nil
	assert.Contains(t, allFit, "x/alias", "fast path must return input map without copying")

	mixed := map[string][]byte{
		"x/ok":     make([]byte, 16),
		"x/v2fail": make([]byte, 16),
		"x/big":    make([]byte, maxMessageBytes+1),
	}
	v2Failures := map[string]error{"x/v2fail": errors.New("rejected by v2")}
	v1Failures = map[string]error{}
	got = filterV1Values(mixed, v2Failures, v1Failures)
	assert.Equal(t, map[string][]byte{"x/ok": mixed["x/ok"]}, got)
	require.Len(t, v1Failures, 1)
	require.ErrorIs(t, v1Failures["x/big"], errMessageTooLarge)

	allSkipped := map[string][]byte{
		"x/v2fail": make([]byte, maxV2MessageBytes+1),
		"x/big":    make([]byte, maxMessageBytes+1),
	}
	v1Failures = map[string]error{}
	got = filterV1Values(allSkipped, v2Failures, v1Failures)
	assert.Nil(t, got)
	require.Len(t, v1Failures, 1)
	require.ErrorIs(t, v1Failures["x/big"], errMessageTooLarge)
}

type reconnectV1Server struct {
	v2pb.UnimplementedPeerSyncServer

	mu            sync.Mutex
	values        map[fwkdl.StateKey]map[string][]byte
	v1Streams     atomic.Int64
	v2Probes      atomic.Int64
	dropFirstV1   chan struct{}
	probeStarted  chan struct{}
	releaseProbe  chan struct{}
	probeSignaled sync.Once
}

func (r *reconnectV1Server) Sync(stream grpc.BidiStreamingServer[v2pb.SyncRequest, v2pb.SyncResponse]) error {
	if _, err := stream.Recv(); err != nil {
		return err
	}
	if r.v2Probes.Add(1) == 2 {
		r.probeSignaled.Do(func() { close(r.probeStarted) })
		select {
		case <-r.releaseProbe:
		case <-stream.Context().Done():
			return stream.Context().Err()
		}
	}
	return status.Error(codes.Unimplemented, "v2 not supported")
}

func (r *reconnectV1Server) receiveV1(stream grpc.ServerStream) error {
	isFirst := r.v1Streams.Add(1) == 1
	msgCh := make(chan []byte, 8)
	errCh := make(chan error, 1)
	go func() {
		for {
			var msg []byte
			if err := stream.RecvMsg(&msg); err != nil {
				errCh <- err
				return
			}
			msgCh <- msg
		}
	}()
	for {
		var drop <-chan struct{}
		if isFirst {
			drop = r.dropFirstV1
		}
		select {
		case <-drop:
			return status.Error(codes.Unavailable, "simulated disconnect")
		case <-errCh:
			return nil
		case msg := <-msgCh:
			var env envelope
			if err := gob.NewDecoder(bytes.NewReader(msg)).Decode(&env); err != nil {
				continue
			}
			r.mu.Lock()
			key := fwkdl.StateKey(env.Key)
			if r.values[key] == nil {
				r.values[key] = map[string][]byte{}
			}
			for endpointID, raw := range env.Values {
				r.values[key][endpointID] = append([]byte(nil), raw...)
			}
			for _, endpointID := range env.Deleted {
				delete(r.values[key], endpointID)
			}
			r.mu.Unlock()
		}
	}
}

func (r *reconnectV1Server) has(endpointID string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	_, ok := r.values[testStateKey][endpointID]
	return ok
}

func TestV2ReconnectToV1PreservesPendingDelete(t *testing.T) {
	const (
		deletedDuringBackoff = "x/deleted-backoff"
		deletedDuringProbe   = "x/deleted-probe"
		liveEndpoint         = "x/live"
	)
	peer := &reconnectV1Server{
		values:       map[fwkdl.StateKey]map[string][]byte{},
		dropFirstV1:  make(chan struct{}),
		probeStarted: make(chan struct{}),
		releaseProbe: make(chan struct{}),
	}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	srv := grpc.NewServer(grpc.MaxRecvMsgSize(maxV2MessageBytes))
	srv.RegisterService(&grpc.ServiceDesc{
		ServiceName: serviceName,
		HandlerType: (*any)(nil),
		Streams: []grpc.StreamDesc{{
			StreamName:    publishStream.StreamName,
			Handler:       func(_ any, stream grpc.ServerStream) error { return peer.receiveV1(stream) },
			ClientStreams: true,
		}},
	}, peer)
	v2pb.RegisterPeerSyncServer(srv, peer)
	go func() { _ = srv.Serve(listener) }()
	t.Cleanup(srv.Stop)

	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("v1peer", listener.Addr().String()))
	a.loads.set(deletedDuringBackoff, 7)
	a.loads.set(deletedDuringProbe, 8)
	require.Eventually(t, func() bool {
		require.Empty(t, a.syncer.SetBatch(t.Context(), a.loads.spec(), []string{deletedDuringBackoff, deletedDuringProbe}, time.Second))
		l := a.link("v1peer")
		return l != nil && l.protocol() == linkProtocolV1 && l.downSince.Load() == 0 &&
			peer.has(deletedDuringBackoff) && peer.has(deletedDuringProbe)
	}, eventually, tick)

	// Drop the v1 stream and queue a Delete while backing off, before the next
	// v2 probe runs.
	close(peer.dropFirstV1)
	require.Eventually(t, func() bool { return a.link("v1peer").downSince.Load() != 0 }, eventually, tick)
	require.NoError(t, a.syncer.Delete(t.Context(), testStateKey, deletedDuringBackoff))

	// Queue a second Delete while the v2 Hello probe is still in flight.
	select {
	case <-peer.probeStarted:
	case <-time.After(eventually):
		close(peer.releaseProbe)
		t.Fatal("timed out waiting for second v2 probe")
	}
	require.NoError(t, a.syncer.Delete(t.Context(), testStateKey, deletedDuringProbe))
	close(peer.releaseProbe)

	a.loads.set(liveEndpoint, 5)
	require.Eventually(t, func() bool {
		require.Empty(t, a.syncer.SetBatch(t.Context(), a.loads.spec(), []string{liveEndpoint}, time.Second))
		return peer.has(liveEndpoint)
	}, eventually, tick)

	require.Eventually(t, func() bool {
		return !peer.has(deletedDuringBackoff) && !peer.has(deletedDuringProbe)
	}, eventually, tick, "pending deletes must survive v2 probe and fallback to v1")
	assert.Equal(t, linkProtocolV1, a.link("v1peer").protocol())
}

type missingAckV2Server struct {
	v2pb.UnimplementedPeerSyncServer
	v2Attempts atomic.Int64
	v1Calls    atomic.Int64
	inner      *v2Server
}

func (m *missingAckV2Server) Sync(stream grpc.BidiStreamingServer[v2pb.SyncRequest, v2pb.SyncResponse]) error {
	if m.v2Attempts.Add(1) == 1 {
		if _, err := stream.Recv(); err != nil {
			return err
		}
		if err := stream.Send(&v2pb.SyncResponse{}); err != nil {
			return err
		}
		<-stream.Context().Done()
		return stream.Context().Err()
	}
	return m.inner.Sync(stream)
}

func TestV2DoesNotDowngradeOnMissingHelloAck(t *testing.T) {
	b := newV2Replica(t, "b", "127.0.0.1:0")
	b.publish(t)

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	srv := grpc.NewServer(grpc.MaxRecvMsgSize(maxV2MessageBytes))
	missing := &missingAckV2Server{inner: &v2Server{syncer: b.syncer}}
	srv.RegisterService(&grpc.ServiceDesc{
		ServiceName: serviceName,
		HandlerType: (*any)(nil),
		Streams: []grpc.StreamDesc{{
			StreamName: publishStream.StreamName,
			Handler: func(_ any, stream grpc.ServerStream) error {
				missing.v1Calls.Add(1)
				return b.syncer.receive(stream)
			},
			ClientStreams: true,
		}},
	}, missing)
	v2pb.RegisterPeerSyncServer(srv, missing)
	go func() { _ = srv.Serve(listener) }()
	t.Cleanup(srv.Stop)

	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("b", listener.Addr().String()))
	a.loads.set(testEndpointID, 9)
	require.Eventually(t, func() bool {
		a.publish(t)
		return b.requests(testEndpointID) == 9
	}, 5*time.Second, tick)

	assert.GreaterOrEqual(t, missing.v2Attempts.Load(), int64(2), "v2 must retry after an empty SyncResponse")
	assert.Zero(t, missing.v1Calls.Load(), "missing HelloAck must not downgrade to v1")
	assert.Equal(t, linkProtocolV2, a.link("b").protocol())
}

func TestV2OversizedUpdatesDoNotSuppressV1Heartbeats(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	syncer := newP2PSyncer(ctx, "p2p", "a", "127.0.0.1:0", "", 30*time.Second, 100*time.Millisecond)
	syncer.protocolVersion = protocolVersionV2
	require.NoError(t, syncer.Start(ctx))
	a := &replica{name: "a", syncer: syncer, loads: newLoads(), peers: &staticPeers{}, cancel: cancel}
	syncer.SetPeerSource(a.peers)

	b := newV2Replica(t, "b", "127.0.0.1:0")
	v1Peer := newV1OnlyPeer(t, "127.0.0.1:0")
	a.peers.set(peerOf("b", b.address()), peerOf("v1peer", v1Peer.address()))
	b.peers.set(peerOf("a", a.address()))

	require.Eventually(t, func() bool {
		lb := a.link("b")
		lv1 := a.link("v1peer")
		return lb != nil && lb.protocol() == linkProtocolV2 && lb.downSince.Load() == 0 &&
			lv1 != nil && lv1.protocol() == linkProtocolV1 && lv1.downSince.Load() == 0 &&
			v1Peer.count.Load() >= 1
	}, eventually, tick)

	const blobID = "x/v2-only"
	payload := make([]byte, maxMessageBytes-64)
	var seq byte
	spec := fwkdl.CrossReplicaSpec{
		StateKey: "blob",
		Read:     func(string) fwkdl.Cloneable { return &blob{Data: payload} },
		Aggregate: func(values []any) any {
			if len(values) == 0 {
				return &blob{}
			}
			return values[0]
		},
	}
	require.Empty(t, b.syncer.SetBatch(ctx, spec, []string{blobID}, time.Second))

	beforeV1 := v1Peer.count.Load()
	beforeV2Send := a.syncer.lastSend[linkProtocolV2].Load()
	require.Eventually(t, func() bool {
		seq++
		payload[0] = seq
		failures := a.syncer.SetBatch(ctx, spec, []string{blobID}, time.Second)
		assert.ErrorIs(t, failures[blobID], errMessageTooLarge)
		return v1Peer.count.Load() >= beforeV1+2
	}, eventually, 20*time.Millisecond, "continuous v2-only updates must not suppress heartbeats to v1 peers")
	assert.Greater(t, a.syncer.lastSend[linkProtocolV2].Load(), beforeV2Send)
}

func scheduledLinks(t *testing.T, n int) (*P2PSyncer, []*peerLink, *linkQueue) {
	s, _ := newSequenceTestSyncer(t, time.Minute, time.Second)
	links := make([]*peerLink, n)
	for i := range links {
		links[i] = newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
	}
	s.linkList.Store(&links)
	return s, links, links[0].queue.Load()
}

func takePage(t *testing.T, q *linkQueue) *dispatch {
	t.Helper()
	require.Len(t, q.ready, 1)
	return <-q.ready
}

func sendTestPage(s *P2PSyncer, stream grpc.ClientStream, l *peerLink, q *linkQueue, p *dispatch) error {
	var queued int
	_, err := s.sendDispatch(stream, l, q, p, nil, &queued)
	return err
}

func encodePage(t testing.TB, p *dispatch) []byte {
	t.Helper()
	// Inspect a single-writer grant without consuming its inputs before SendMsg.
	encode := p.encode
	if p.enc == nil {
		encode = p.marshal
	}
	data, _, err := encode(nil)
	require.NoError(t, err)
	require.Len(t, data, p.size)
	return data
}

func TestV2SchedulerRevivalPreservesPriority(t *testing.T) {
	for _, kind := range []transferKind{transferSnapshot, transferSequence} {
		s, links, q := scheduledLinks(t, 2)
		for i := range sendQueueLimit {
			q.offer(&transfer{id: [2]string{"prefix", strconv.Itoa(i)}, kind: transferSequence}, false)
		}
		id := [2]string{"bulk", "revived"}
		deletes, err := buildDeleteBatchesV2(fwkdl.StateKey(id[0]), []string{id[1]})
		require.NoError(t, err)
		require.Equal(t, offerAccepted, q.offer(deletes[0], false))
		require.Equal(t, offerAccepted, q.offer(&transfer{id: id, kind: kind}, false))
		require.Zero(t, q.deleteDrops)
		require.Equal(t, 1, q.deletes)
		require.Equal(t, sendQueueLimit+1, q.bulk.count)
		require.Empty(t, s.SetBatch(t.Context(), newLoads().spec(), []string{"ep"}, 0))
		for _, l := range links {
			page := takePage(t, l.queue.Load())
			require.True(t, page.primary.priority)
			s.complete(l, l.queue.Load(), page, true, time.Now())
		}
		s.schedule(time.Now())
		counter := takePage(t, q)
		require.Equal(t, testStateKey, fwkdl.StateKey(counter.stateKey))
		s.complete(links[0], q, counter, true, time.Now())
		require.Zero(t, q.deletes)
		s.schedule(time.Now())
		bulk := takePage(t, q)
		require.Len(t, bulk.items, sendQueueLimit)
		s.complete(links[0], q, bulk, true, time.Now())
		s.schedule(time.Now())
		require.Equal(t, id, takePage(t, q).primary.id)
		require.Empty(t, links[1].queue.Load().index)
	}
}

func TestV2SchedulerCoalescingAndPriority(t *testing.T) {
	require.False(t, isPriorityStateKey("scrape"))
	for _, key := range []string{"inflight:load", "flowcontrol-priorityband-demand:pool", "flowcontrol-priorityband-snapshot:pool", "scrape:core", "prefix"} {
		s, links, q := scheduledLinks(t, 1)
		s.outbound.refill = time.Now().Add(time.Hour)
		for i, k := range []transferKind{transferSnapshot, transferSequence, transferRepair} {
			q.offer(&transfer{id: [2]string{"prefix", strconv.Itoa(i)}, kind: k}, false)
		}
		links[0].v2Cap.Store(v2CapUnknown)
		var last *transfer
		for _, v := range []byte{1, 2, 3} {
			if key == "prefix" {
				require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, "x"))
				last = q.at(q.index[transferKey{id: [2]string{key, "x"}}])
			} else {
				jobs, _, _ := s.encodeValuesV2(fwkdl.StateKey(key), map[string][]byte{"x": {v}}, map[string]error{})
				last = jobs[0]
				q.offer(last, false)
			}
		}
		links[0].v2Cap.Store(v2CapSequenced)
		require.Len(t, q.index, 4)
		s.schedule(time.Now())
		p := takePage(t, q)
		require.Same(t, last, p.primary)
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(encodePage(t, p), &req))
		if last.isDelete {
			require.Equal(t, []string{"x"}, req.GetSnapshot().GetDeleted())
		} else {
			require.Equal(t, []byte{3}, req.GetSnapshot().GetValues()[0].GetPayload())
		}
		s.complete(links[0], q, p, true, time.Now())
		s.sendHeartbeat()
		require.Len(t, q.ch, 1)
		require.Zero(t, s.outbound.remaining)
		require.ErrorIs(t, s.Delete(t.Context(), testPrefixStateKey, "\xff"), proto.Error)
	}
}

func TestV2SchedulerBudgetAndFairRotation(t *testing.T) {
	s, links, _ := scheduledLinks(t, 2)
	now := time.Now().Add(time.Hour)
	chunk := make([]uint64, (defaultBulkAllowance/2)/8)
	v := makePrefixSet(40, chunk, chunk, chunk)
	for _, l := range links {
		for _, id := range []string{"a", "b"} {
			l.queue.Load().offer(&transfer{id: [2]string{"prefix", id}, kind: transferSequence, from: 40, tip: 43, val: v, elemSizes: sequenceElementSizes(v, 40, 43)}, false)
		}
	}
	for i := range 8 {
		s.schedule(now)
		l, q := links[i%2], links[i%2].queue.Load()
		p := takePage(t, q)
		require.Equal(t, []string{"a", "b"}[i/2%2], p.primary.id[1])
		require.Equal(t, uint64(40+i/4), p.primary.from)
		require.Equal(t, defaultBulkAllowance-len(encodePage(t, p)), s.outbound.remaining)
		if i == 0 {
			q.offer(&transfer{id: p.primary.id, kind: transferSequence, from: 43, tip: 43, val: v}, false)
		}
		s.complete(l, q, p, true, time.Now())
		require.Zero(t, testing.AllocsPerRun(5, func() { s.schedule(now) }))
		require.Empty(t, q.ready)
		now = now.Add(maintenanceInterval)
	}
}

func TestV2SchedulerCounterPriorityBeforeBulkRefill(t *testing.T) {
	s, links, stalled := scheduledLinks(t, 3)
	// Keep publications in one budget interval until the explicit refill.
	now := time.Now().Add(time.Hour)
	s.schedule(now)
	refill := s.outbound.refill
	h := newPrefixHarness()
	chunk := make([]uint64, (defaultBulkAllowance/4)/8)
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, chunk, chunk))
	registerPrefixEndpoints(t, s, h, testEndpointID)

	held := takePage(t, stalled)
	require.Equal(t, transferSequence, held.kind)
	require.Equal(t, defaultBulkAllowance-len(links)*len(encodePage(t, held)), s.outbound.remaining)
	require.Less(t, s.outbound.remaining, len(chunk)*8)

	// Leave too little bulk budget even for a counter frame.
	s.outbound.remaining = 1
	load := newLoads()
	for n := int64(1); n <= 12; n++ {
		load.set(testEndpointID, n)
		require.NoError(t, s.Set(t.Context(), load.spec(), testEndpointID))
		want := encodedLoad(t, n)
		for _, l := range links[1:] {
			q := l.queue.Load()
			if n == 1 {
				// The first healthy link must be waiting for bulk when the second becomes free.
				first := takePage(t, q)
				require.Equal(t, transferSequence, first.kind)
				require.Zero(t, first.entry(0).from)
				require.Equal(t, uint64(1), first.entry(0).end)
				require.True(t, s.complete(l, q, first, true, now))
				s.schedule(now)
			}
			p := takePage(t, q)
			require.True(t, p.priority)
			require.Equal(t, string(testStateKey), p.stateKey)
			require.Equal(t, want, p.entry(0).data)
			require.True(t, s.complete(l, q, p, true, now))
			s.schedule(now)
			require.Empty(t, q.ready)
			require.Equal(t, 1, q.bulk.count)
		}
		require.True(t, refill.Equal(s.outbound.refill))
		require.Equal(t, 1, s.outbound.remaining)
		require.Same(t, held.primary, stalled.inFlight)
		require.Empty(t, stalled.ready)
		require.Equal(t, int64(held.size), stalled.bytes.Load())
		require.Equal(t, 1, stalled.bulk.count)
		require.Equal(t, 1, stalled.prio.count)
		require.Equal(t, want, stalled.next().payload)
	}

	s.schedule(refill)
	for _, l := range links[1:] {
		q := l.queue.Load()
		p := takePage(t, q)
		require.Equal(t, transferSequence, p.kind)
		require.Equal(t, uint64(1), p.entry(0).from)
		require.Equal(t, uint64(2), p.entry(0).end)
		s.complete(l, q, p, true, refill)
		require.Empty(t, q.index)
	}
	require.Same(t, held.primary, stalled.inFlight)
}

func TestV2SchedulerTrimDuringMarker(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	s.outbound.refill = time.Now().Add(time.Hour)
	a := &transfer{id: [2]string{"inflight", "ep1"}, kind: transferSequence, priority: true, epoch: 1, from: 2, tip: 2}
	b := *a
	b.id[1] = "ep2"
	s.queueTransfersV2(v2CapSequenced, []*transfer{a, &b})
	marker := takePage(t, q)
	require.Equal(t, 2, marker.entryCount())
	a2, b2 := *a, b
	a2.tip, a2.val, b2.base = 3, makePrefixSet(0, []uint64{1}, []uint64{2}, []uint64{3}), 1
	a2.elemSizes = sequenceElementSizes(a2.val, 2, 3)
	s.queueTransfersV2(v2CapSequenced, []*transfer{&a2, &b2})
	s.complete(links[0], q, marker, true, time.Now())
	s.schedule(time.Now())
	next := takePage(t, q)
	want, err := marshalSequenceBatch("inflight", []*v2pb.SequencePage{
		{EndpointId: "ep1", Epoch: 1, Start: 2, Elements: [][]byte{encodePrompt(3)}},
		{EndpointId: "ep2", Epoch: 1, Base: 1, Start: 2},
	})
	require.NoError(t, err)
	require.Equal(t, want, encodePage(t, next))
	s.queueTransfersV2(v2CapSequenced, []*transfer{&b2})
	s.complete(links[0], q, next, true, time.Now())
	require.Empty(t, q.index)
}

func TestV2SchedulerDeferredPage(t *testing.T) {
	s, links, q := scheduledLinks(t, 7)
	h := newPrefixHarness()
	setHarnessPrefix(h, "x", makePrefixSet(0, make([]uint64, 2000)))
	registerPrefixEndpoints(t, s, h, "x")
	first := takePage(t, q)
	retry := *first.primary
	s.complete(links[0], q, first, true, time.Now())
	for _, l := range links[1:] {
		p := takePage(t, l.queue.Load())
		require.Same(t, &encodePage(t, first)[0], &encodePage(t, p)[0])
		s.complete(l, l.queue.Load(), p, true, time.Now())
	}
	s.outbound.refill = time.Now().Add(time.Hour)
	now := s.outbound.refill.Add(-time.Nanosecond)
	s.outbound.remaining = 1
	s.queueTransfersV2(v2CapSequenced, []*transfer{&retry})
	require.Zero(t, testing.AllocsPerRun(10, func() { q.next().needed = 0; s.schedule(now) }))
	require.Equal(t, len(encodePage(t, first)), q.next().needed)
	s.schedule(s.outbound.refill)
	require.Equal(t, encodePage(t, first), encodePage(t, takePage(t, q)))
}

func TestV2SchedulerSameTipRepairOverNarrowDelta(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	v := makePrefixSet(4, []uint64{1}, []uint64{2, 3})
	setHarnessPrefix(h, testEndpointID, v)
	registerPrefixEndpoints(t, s, h, testEndpointID)
	l, rt := newSenderTestLink(v2CapSequenced, maxV2MessageBytes), newRepairTracker()
	l.repairs.Store(rt)
	s.linkList.Store(&[]*peerLink{l})
	q := l.queue.Load()
	w := s.seqSent[testPrefixStateKey][testEndpointID]
	sizes := sequenceElementSizes(v, w.base, w.tip)
	delta := &transfer{
		id: s.cacheKey(testPrefixStateKey, testEndpointID), kind: transferSequence,
		epoch: w.epoch, base: w.base, from: w.base + 1, tip: w.tip, val: v, elemSizes: sizes[1:],
	}
	require.Equal(t, offerAccepted, q.offer(delta, false))
	require.Greater(t, delta.sizeBase(), w.base)

	now := time.Now()
	rt.addBatch(s, &v2pb.RepairRequest{
		StateKey: string(testPrefixStateKey),
		Ranges:   []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: w.epoch, From: w.base}},
	}, now)
	s.promoteRepairs(l, q, rt, now)
	repair := q.repair
	require.NotNil(t, repair)
	require.Equal(t, sizes, repair.elemSizes)
	require.Equal(t, w.base, repair.sizeBase())
	require.False(t, repair.needsRepairSizes())

	s.schedule(now)
	p := takePage(t, q)
	require.Same(t, repair, p.primary)
	require.Equal(t, transferRepair, p.kind)
	require.Equal(t, w.base, p.items[0].from)
	require.Equal(t, w.tip, p.items[0].end)
	require.NoError(t, sendTestPage(s, &sentFrames{}, l, q, p))
	require.False(t, rt.pending.Load())
	require.Empty(t, q.index)
}

func TestV2SchedulerRepairBoundsAndPromotion(t *testing.T) {
	for _, n := range []int{100, sendQueueLimit + 1} {
		resetSequencedMetrics()
		t.Cleanup(resetSequencedMetrics)
		reg := prometheus.NewRegistry()
		s := newMetricsSyncer(t, reg)
		h, req := newPrefixHarness(), &v2pb.RepairRequest{StateKey: string(testPrefixStateKey)}
		for i := range n {
			id := strconv.Itoa(i)
			setHarnessPrefix(h, id, makePrefixSet(0, []uint64{1}, []uint64{2}))
			registerPrefixEndpoints(t, s, h, id)
			req.Ranges = append(req.Ranges, &v2pb.RepairRange{EndpointId: id, Epoch: s.seqSent[testPrefixStateKey][id].epoch})
		}
		l, rt := newSenderTestLink(v2CapSequenced, maxV2MessageBytes), newRepairTracker()
		q := l.queue.Load()
		l.repairs.Store(rt)
		s.linkList.Store(&[]*peerLink{l})
		now := time.Now()
		rt.addBatch(s, req, now)
		s.promoteRepairs(l, q, rt, now)
		accepted := min(n, sendQueueLimit)
		require.Equal(t, float64(n-accepted), gatherSequenced(t, reg)["repair_requests_handled_total/capped"])
		require.Equal(t, float64(accepted), gatherSequenced(t, reg)["active_repairs"])
		for i := range accepted {
			require.Len(t, q.index, 1)
			s.schedule(now)
			p := takePage(t, q)
			require.Equal(t, transferRepair, p.primary.kind)
			require.Equal(t, strconv.Itoa(i), p.primary.id[1])
			require.Zero(t, p.primary.from)
			require.Equal(t, uint64(2), p.items[0].end)
			s.complete(l, q, p, true, time.Now())
		}
		require.Empty(t, rt.queue)
		require.Empty(t, q.index)
		require.Zero(t, gatherSequenced(t, reg)["active_repairs"])
		s.close()
	}
}

func TestV2SchedulerControlReserveAndStalledPeerIsolation(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	q.bytes.Store(maxV2QueuedBytes - maxV2MessageBytes)
	q.offer(&transfer{id: [2]string{"bulk", "x"}, payload: []byte{1}}, false)
	s.schedule(time.Now())
	require.Empty(t, q.ready)
	q.offer(&transfer{priority: true, isDelete: true, batch: &deleteBatch{ids: []string{"x"}, wireSize: maxV2MessageBytes}}, false)
	s.schedule(time.Now())
	require.Equal(t, int64(maxV2QueuedBytes), q.bytes.Load())
	s.complete(links[0], q, takePage(t, q), true, time.Now())
	q.bytes.Store(0)
	s.schedule(time.Now())
	require.Len(t, q.ready, 1)
	links[0].v2Cap.Store(v2CapUnknown)
	links[0].downSince.Store(time.Now().UnixNano())
	q.discardGrants(&s.outbound)
	require.Empty(t, q.ready)
	require.Empty(t, q.index)
	for i := range sendQueueLimit + 1 {
		require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, strconv.Itoa(i)))
	}
	jobs, _, _ := s.encodeValuesV2("bulk", map[string][]byte{"x": nil}, map[string]error{})
	s.queueTransfersV2(0, jobs)
	s.queueTransfersV2(v2CapSequenced, []*transfer{{id: [2]string{"prefix", "0"}, kind: transferSequence}})
	require.Len(t, q.index, sendQueueLimit)
	require.False(t, slices.ContainsFunc(q.prio.entries, func(job *transfer) bool { return !job.isDelete }))
	require.Zero(t, q.bytes.Load())
}

func TestV2SchedulerConcurrentDeleteAndRepair(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	l, rt, h := links[0], newRepairTracker(), newPrefixHarness()
	l.repairs.Store(rt)
	setHarnessPrefix(h, "stable", makePrefixSet(0, []uint64{1}))
	registerPrefixEndpoints(t, s, h, "stable", "x")
	s.complete(l, q, takePage(t, q), true, time.Now())
	req := &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: "stable", Epoch: 1}}}
	var wg sync.WaitGroup
	for range 32 {
		wg.Go(func() { _ = s.Delete(t.Context(), testPrefixStateKey, "x") })
		wg.Go(func() { s.SetBatch(t.Context(), h.spec(), []string{"x"}, time.Second) })
		wg.Go(func() { rt.addBatch(s, req, time.Now()); s.promoteRepairs(l, q, rt, time.Now()) })
		wg.Go(func() { _ = s.syncLink(&sentFrames{}, l); s.schedule(time.Now()) })
	}
	wg.Wait()
	setHarnessPrefix(h, "x", makePrefixSet(0, []uint64{42}))
	registerPrefixEndpoints(t, s, h, "x")
	s.promoteRepairs(l, q, rt, time.Now())
	s.schedule(time.Now())
	sink := &sentFrames{}
	for len(q.ready) > 0 {
		require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))
	}
	var got [][]byte
	for _, data := range sink.frames {
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(data, &req))
		if slices.Contains(req.GetSnapshot().GetDeleted(), "x") {
			got = nil
		}
		for _, page := range req.GetSequence().GetPages() {
			if page.GetEndpointId() == "x" {
				got = page.GetElements()
			}
		}
	}
	require.Equal(t, [][]byte{encodePrompt(42)}, got)
	require.False(t, rt.pending.Load())
	require.Empty(t, rt.queue)
	require.Empty(t, q.index)
	require.Zero(t, q.bytes.Load())
	require.Zero(t, q.deleteBytes)
}

func TestV2SchedulerEdgeCases(t *testing.T) {
	s, _, q := scheduledLinks(t, 1)
	spec := newPrefixHarness().spec()
	oversized := &digestSeqWindow{sizes: []int{fwkdl.MaxSequencedElementBytes + 1}}
	spec.Read = func(string) fwkdl.Cloneable { return oversized }
	require.ErrorIs(t, s.SetBatch(t.Context(), spec, []string{"x"}, time.Second)["x"], errMessageTooLarge)
	require.Empty(t, s.seqSent[spec.StateKey])
	for _, kind := range []transferKind{transferSequence, transferRepair} {
		r := &transfer{kind: transferRepair, tip: 1}
		q.offer(r, false)
		v := makePrefixSet(1, []uint64{2})
		q.offer(&transfer{kind: kind, base: 1, from: 1, tip: 2, val: v, elemSizes: sequenceElementSizes(v, 1, 2)}, false)
		r = q.next()
		require.Equal(t, uint64(1), r.from)
		require.Equal(t, uint64(2), r.tip)
		require.Same(t, v, r.val)
		require.Same(t, r, q.at(q.index[r.key()]))
		q.discardGrants(&s.outbound)
	}
}

func TestV2SchedulerPageTarget(t *testing.T) {
	for _, tc := range []struct{ hashes, count, pages, limit int }{{2000, 32, 8, seqTargetPageBytes}, {fwkdl.MaxSequencedElementBytes / 8, 1, 1, maxV2MessageBytes}} {
		s, links, q := scheduledLinks(t, 1)
		h, prompts := newPrefixHarness(), slices.Repeat([][]uint64{make([]uint64, tc.hashes)}, tc.count)
		setHarnessPrefix(h, "x", makePrefixSet(0, prompts...))
		registerPrefixEndpoints(t, s, h, "x")
		for range tc.pages {
			p := takePage(t, q)
			require.LessOrEqual(t, len(encodePage(t, p)), tc.limit)
			s.complete(links[0], q, p, true, time.Now())
			s.schedule(time.Now())
		}
		require.Empty(t, q.index)
	}
}

func TestV2SchedulerLiveEndpoints(t *testing.T) {
	for _, tc := range []struct {
		name      string
		seq, load int
		reconnect bool
	}{
		{"sequence", 300, 0, false}, {"load", 0, 300, false}, {"markers", 300, 0, true}, {"mixed", 150, 150, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			ids := make([]string, 300)
			for i := range ids {
				ids[i] = strconv.Itoa(i)
			}
			if tc.reconnect {
				links[0].v2Cap.Store(v2CapUnknown)
			}
			if tc.seq > 0 {
				registerPrefixEndpoints(t, s, newPrefixHarness(), ids[:tc.seq]...)
			}
			if tc.load > 0 {
				require.Empty(t, s.SetBatch(t.Context(), newLoads().spec(), ids[:tc.load], 0))
			}
			if tc.reconnect {
				links[0].v2Cap.Store(v2CapSequenced)
				s.enqueueSequenceMarkersTo(links[0], q)
				s.schedule(time.Now())
			}
			seen := map[[2]string]bool{}
			for len(q.ready) > 0 {
				page := takePage(t, q)
				for i := range page.entryCount() {
					item := page.entry(i)
					require.False(t, seen[item.job.id])
					seen[item.job.id] = true
				}
				s.complete(links[0], q, page, true, time.Now())
				s.schedule(time.Now())
			}
			require.Equal(t, 300, len(seen))
			require.Empty(t, q.index)
		})
	}
}

func TestV2SchedulerSnapshotBatch(t *testing.T) {
	s, links, q := scheduledLinks(t, 2)
	for _, l := range links {
		l.v2Cap.Store(v2CapSnapshot)
	}
	key := fwkdl.StateKey("bulk")
	jobs, _, failures := s.encodeValuesV2(key, map[string][]byte{"a": {1}, "b": {2}, "c": {3}}, map[string]error{})
	require.Empty(t, failures)
	s.queueTransfersV2(0, jobs)
	first := takePage(t, q)
	require.Equal(t, 3, first.entryCount())
	other := takePage(t, links[1].queue.Load())
	require.Same(t, &encodePage(t, first)[0], &encodePage(t, other)[0])
	var req v2pb.SyncRequest
	require.NoError(t, proto.Unmarshal(encodePage(t, first), &req))
	require.Len(t, req.GetSnapshot().GetValues(), 3)
	next, _, _ := s.encodeValuesV2(key, map[string][]byte{"a": {4}}, map[string]error{})
	s.queueTransfersV2(0, next)
	require.NoError(t, s.Delete(t.Context(), key, "b"))
	for _, l := range links {
		page := first
		if l != links[0] {
			page = other
		}
		s.complete(l, l.queue.Load(), page, true, time.Now())
	}
	s.schedule(time.Now())
	del := takePage(t, q)
	require.True(t, del.primary.isDelete)
	require.Equal(t, "b", del.primary.id[1])
	s.complete(links[0], q, del, true, time.Now())
	s.schedule(time.Now())
	newer := takePage(t, q)
	require.NoError(t, proto.Unmarshal(encodePage(t, newer), &req))
	require.Len(t, req.GetSnapshot().GetValues(), 1)
	require.Equal(t, []byte{4}, req.GetSnapshot().GetValues()[0].GetPayload())
	require.NoError(t, proto.Unmarshal(encodePage(t, first), &req))
	require.Len(t, req.GetSnapshot().GetValues(), 3)
}

func TestV2SchedulerSnapshotLimits(t *testing.T) {
	for _, key := range []fwkdl.StateKey{"bulk", testStateKey} {
		s, links, q := scheduledLinks(t, 1)
		data := make([]byte, 600)
		values := map[string][]byte{"x": data, "y": data, "z": data}
		jobs, _, _ := s.encodeValuesV2(key, values, map[string]error{})
		size := v2SnapshotFrameSize(v2SnapshotBaseSize(string(key)) + 2*v2EndpointEntrySize(&v2pb.EndpointValue{EndpointId: "x", Payload: data}))
		s.outbound.refill = time.Now().Add(time.Hour)
		if key == testStateKey {
			links[0].v2MaxFrame.Store(int64(size))
		} else {
			s.outbound.remaining = size
		}
		s.queueTransfersV2(0, jobs)
		page := takePage(t, q)
		require.Len(t, page.items, 2)
		require.Len(t, encodePage(t, page), size)
		require.Zero(t, s.outbound.remaining)
		s.complete(links[0], q, page, true, time.Now())
		s.schedule(s.outbound.refill)
		require.Len(t, takePage(t, q).items, 1)
	}
}

func TestV2SchedulerSnapshotInvalidUTF8(t *testing.T) {
	for _, id := range [][2]string{{"\xff", "a"}, {"bulk", "\xff"}} {
		failures := map[string]error{}
		validateV2Sizes(fwkdl.StateKey(id[0]), map[string][]byte{id[1]: nil}, maxV2MessageBytes, failures)
		require.ErrorIs(t, failures[id[1]], proto.Error)
	}
	require.False(t, isPriorityStateKey("inflight"))
}

func TestV2SchedulerRetractionAcrossPeers(t *testing.T) {
	s, links, q := scheduledLinks(t, 2)
	var total int
	for i, l := range links {
		hashes := []uint64{42}
		if i == 1 {
			hashes = nil
		}
		j := &transfer{id: [2]string{"prefix", "ep"}, kind: transferSequence, epoch: 1, tip: 1, val: makePrefixSet(0, hashes)}
		j.elemSizes = sequenceElementSizes(j.val, 0, 1)
		l.queue.Load().offer(j, false)
		total += v2SequenceFrameSize(v2StringFieldSize("prefix") + v2SequencePageEntrySize(v2SequencePageHeaderSize("ep", 1, 0, 0)+v2SequenceElemSize(8*len(hashes))))
	}
	s.outbound.remaining, s.outbound.refill = total, time.Now().Add(time.Hour)
	s.schedule(time.Now())
	first := takePage(t, q)
	second := takePage(t, links[1].queue.Load())
	require.Equal(t, len(encodePage(t, first))-8, len(encodePage(t, second)))
	require.Zero(t, s.outbound.remaining)
	var req v2pb.SyncRequest
	require.NoError(t, proto.Unmarshal(encodePage(t, second), &req))
	require.Empty(t, req.GetSequence().GetPages()[0].GetElements()[0])
}

func TestV2SchedulerRepairKeepsNewerWindow(t *testing.T) {
	q := newLinkQueue(linkProtocolV2)
	v := makePrefixSet(1, []uint64{1}, []uint64{2}, []uint64{3})
	q.offer(&transfer{kind: transferSequence, epoch: 1, base: 1, from: 3, tip: 4, val: v, elemSizes: sequenceElementSizes(v, 1, 4)}, false)
	r := &transfer{kind: transferRepair, epoch: 1, tip: 3}
	q.offer(r, false)
	require.Equal(t, uint64(1), r.base)
	require.Equal(t, uint64(1), r.from)
	require.Equal(t, uint64(4), r.tip)
	require.Same(t, v, r.val)
	require.Same(t, r, q.at(q.index[r.key()]))
}

func TestV2SchedulerRepairAfterNewerMarker(t *testing.T) {
	for _, tc := range []struct {
		name           string
		base, staleTip uint64
	}{
		{"append", 0, 3},
		{"trim", 1, 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			q := newLinkQueue(linkProtocolV2)
			marker := &transfer{kind: transferSequence, epoch: 1, base: tc.base, tip: 4, from: 4}
			q.offer(marker, false)
			q.offer(&transfer{kind: transferRepair, epoch: 1, tip: tc.staleTip, elemSizes: []int{2, 2, 2, 2}[:tc.staleTip]}, false)
			require.Same(t, marker, q.next())
			require.Nil(t, q.repair)
			fresh := &transfer{kind: transferRepair, epoch: 1, base: tc.base, tip: 4, elemSizes: []int{2, 2, 2, 2}[tc.base:]}
			q.offer(fresh, false)
			require.Same(t, fresh, q.next())
			require.Equal(t, tc.base, fresh.from)
		})
	}
}

func TestV2SchedulerRefill(t *testing.T) {
	var out outboundScheduler
	now := time.Now()
	out.refillBudget(now)
	require.Equal(t, maintenanceInterval, out.refill.Sub(now))
	require.True(t, out.refill.Equal(now.Add(maintenanceInterval)))
	out.remaining = 0
	out.refillBudget(now.Add(-time.Hour))
	require.Zero(t, out.remaining)
	out.refillBudget(out.refill.Add(-time.Nanosecond))
	require.Zero(t, out.remaining)
	out.refillBudget(now.Add(maintenanceInterval))
	require.Equal(t, defaultBulkAllowance, out.remaining)
}

func TestV2ReplayPriorityBeforeBudgetWait(t *testing.T) {
	s, links, _ := scheduledLinks(t, 1)
	links[0].v2Cap.Store(v2CapSnapshot)
	now := time.Now()
	s.sent[testStateKey] = map[string]*sentValue{"ep": {data: []byte{1}, sentAt: now}}
	for i := range 32 {
		s.sent[fwkdl.StateKey(strconv.Itoa(i))] = map[string]*sentValue{"ep": {data: make([]byte, 64<<10), sentAt: now}}
	}
	q := links[0].queue.Load()
	s.outbound.refill = now.Add(time.Hour)
	require.NoError(t, s.syncLink(&sentFrames{}, links[0]))
	s.schedule(now)
	page := takePage(t, q)
	require.Equal(t, string(testStateKey), page.primary.id[0])
	require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, page))
	require.Empty(t, q.ready)
	require.Equal(t, 32, q.bulk.count)
}

func TestV2SchedulerEmptyAndSaturatedBatch(t *testing.T) {
	w := newWorkload(t, workloadSnapshot, 0, 2, 1, 1)
	s := w.sender
	s.queueTransfersV2(0, nil)
	require.True(t, s.outbound.refill.IsZero())
	for _, link := range w.links {
		link.queue.bytes.Store(maxV2QueuedBytes)
	}
	require.Empty(t, s.SetBatch(t.Context(), newLoads().spec(), []string{"a", "b", "c"}, 0))
	require.Zero(t, w.shed.Load())
	for _, link := range w.links {
		require.Empty(t, link.queue.ready)
		link.queue.bytes.Store(0)
	}
	s.schedule(time.Now())
	for _, link := range w.links {
		page := takePage(t, link.queue)
		require.Len(t, page.items, 3)
		s.complete(link.peer, link.queue, page, true, time.Now())
		require.Empty(t, link.queue.index)
	}
}

func TestV2SchedulerPriorityPreemptsDueRepair(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	q.offer(&transfer{id: [2]string{"bulk", "a"}}, false)
	repair := &transfer{id: [2]string{"prefix", "b"}, kind: transferRepair}
	q.offer(repair, false)
	q.liveSinceRepair = maxLiveFramesPerRepair
	require.Empty(t, s.SetBatch(t.Context(), newLoads().spec(), []string{"ep"}, 0))
	page := takePage(t, q)
	require.True(t, page.primary.priority)
	s.complete(links[0], q, page, true, time.Now())
	s.schedule(time.Now())
	require.Same(t, repair, takePage(t, q).primary)
	require.Zero(t, q.liveSinceRepair)
}

func TestV2SchedulerBlockedRepairLookup(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	l, rt, h := links[0], newRepairTracker(), newPrefixHarness()
	l.repairs.Store(rt)
	setHarnessPrefix(h, "repair", makePrefixSet(0, []uint64{1}))
	registerPrefixEndpoints(t, s, h, "repair")
	first := takePage(t, q)
	registerPrefixEndpoints(t, s, h, "live")
	now := time.Now()
	rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: "repair", Epoch: 1}}}, now)

	// Pause promotion with the live bulk allowance exhausted.
	q.liveSinceRepair = maxLiveFramesPerRepair
	s.sendMu.Lock()
	done := make(chan struct{})
	go func() {
		defer close(done)
		s.complete(l, q, first, true, now)
	}()
	assert.EventuallyWithT(t, func(c *assert.CollectT) {
		s.outbound.mu.Lock()
		defer s.outbound.mu.Unlock()
		assert.Nil(c, q.inFlight)
		assert.Equal(c, maxLiveFramesPerRepair, q.liveSinceRepair)
	}, eventually, tick)
	s.schedule(now)
	blocked := len(q.ready) == 0
	jobs, _, _ := s.encodeValuesV2(testStateKey, map[string][]byte{"load": {1}}, map[string]error{})
	s.queueTransfersV2(0, jobs)
	s.sendMu.Unlock()
	<-done
	require.True(t, blocked)
	priority := takePage(t, q)
	require.True(t, priority.primary.priority)
	require.NotNil(t, q.repair)
	require.Equal(t, "repair", q.repair.id[1])
	s.complete(l, q, priority, true, now)
	require.Equal(t, maxLiveFramesPerRepair, q.liveSinceRepair)
	s.schedule(now)
	repair := takePage(t, q)
	require.Equal(t, transferRepair, repair.primary.kind)
	s.complete(l, q, repair, true, now)
	s.schedule(now)
	require.Equal(t, "live", takePage(t, q).primary.id[1])
}

type repairTrimCase struct {
	name               string
	tick, bulk, queued bool
}

func TestV2SchedulerRepairTickDuringResizing(t *testing.T) {
	checkRepairTrims(t, []repairTrimCase{
		{name: "no_tick"},
		{name: "bulk_control", bulk: true},
		{name: "tick", tick: true},
		{name: "tick_with_bulk", tick: true, bulk: true},
	})
}

func TestV2SchedulerQueuedRepairTrimInvalidation(t *testing.T) {
	checkRepairTrims(t, []repairTrimCase{
		{name: "priority", queued: true},
		{name: "priority_lookup", queued: true},
		{name: "bulk_inflight", queued: true},
		{name: "budget_wait", queued: true},
		{name: "heartbeat", queued: true},
	})
}

func checkRepairTrims(t *testing.T, cases []repairTrimCase) {
	t.Helper()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			l, h := links[0], newPrefixHarness()
			sink := &sentFrames{}
			prompt := make([]uint64, 5000)
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, prompt, prompt, prompt))
			if tc.name == "priority_lookup" {
				s.linkList.Store(&[]*peerLink{})
				spec := h.spec()
				calls := 0
				spec.Read = func(string) fwkdl.Cloneable {
					return &hookedSequencedValue{SequencedValue: makePrefixSet(0, prompt, prompt, prompt), onElementSize: func() {
						calls++
						if calls == 4 {
							require.NoError(t, s.Set(t.Context(), newLoads().spec(), "counter"))
						}
					}}
				}
				require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
				s.linkList.Store(&links)
			} else {
				registerPrefixEndpoints(t, s, h, testEndpointID)
			}
			for len(q.ready) > 0 {
				require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))
			}

			// The receiver joins at tip 3 and requests the missing prefix.
			rt := newRepairTracker()
			l.repairs.Store(rt)
			receiver, rh := newSequenceTestSyncer(t, time.Minute, time.Second)
			registerPrefixEndpoints(t, receiver, rh, testEndpointID)
			now := time.Now()
			deliver := func(p *dispatch) {
				t.Helper()
				require.NoError(t, sendTestPage(s, sink, l, q, p))
				var msg v2pb.SyncRequest
				require.NoError(t, proto.Unmarshal(sink.frames[len(sink.frames)-1], &msg))
				if msg.GetSnapshot() != nil {
					require.Equal(t, p.stateKey, msg.GetSnapshot().GetStateKey())
					return
				}
				active, requests := receiver.applySequenceBatchV2(testPrefixStateKey, "replica", "replica", msg.GetSequence().GetPages(), 1, now)
				require.True(t, active)
				if tc.name == "bulk_inflight" && len(requests) > 0 {
					spec := newLoads().spec()
					spec.StateKey = "bulk"
					require.NoError(t, s.Set(t.Context(), spec, "counter"))
				}
				rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: requests}, now)
			}
			s.enqueueSequenceMarkersTo(l, q)
			s.schedule(now)
			deliver(takePage(t, q))
			require.Len(t, rt.notify, 1)
			<-rt.notify
			switch tc.name {
			case "priority":
				require.NoError(t, s.Set(t.Context(), newLoads().spec(), "counter"))
			case "heartbeat":
				q.sendingHB = true
			case "budget_wait":
				s.outbound.remaining = 0
				s.outbound.refill = now.Add(time.Hour)
			}
			s.promoteRepairs(l, q, rt, now)
			s.schedule(now)
			var first *dispatch
			if tc.name == "budget_wait" || tc.name == "heartbeat" {
				require.Empty(t, q.ready)
			} else {
				first = takePage(t, q)
				if !tc.queued {
					require.Equal(t, transferRepair, first.kind)
					require.Zero(t, first.entry(0).from)
					require.Equal(t, uint64(1), first.entry(0).end)
				} else {
					require.Equal(t, transferSnapshot, first.kind)
					require.Equal(t, tc.name != "bulk_inflight", first.priority)
				}
			}
			require.NotNil(t, q.repair)
			require.Len(t, q.repair.elemSizes, 3)

			// Pause the append after tip 4 commits, then trim before its sizes arrive.
			paused, resume := make(chan struct{}), make(chan struct{})
			done := make(chan error, 1)
			appendSpec := h.spec()
			calls := 0
			appendSpec.Read = func(string) fwkdl.Cloneable {
				return &hookedSequencedValue{SequencedValue: makePrefixSet(0, prompt, prompt, prompt, []uint64{42}), onElementSize: func() {
					calls++
					if calls == 5 {
						close(paused)
						select {
						case <-resume:
						case <-t.Context().Done():
						}
					}
				}}
			}
			go func() { done <- s.Set(t.Context(), appendSpec, testEndpointID) }()
			select {
			case <-paused:
			case err := <-done:
				t.Fatalf("append finished before size measurement: %v", err)
			case <-time.After(eventually):
				t.Fatal("append did not reach unlocked size measurement")
			}
			trim := h.spec()
			measures := 0
			trim.Read = func(string) fwkdl.Cloneable {
				return &hookedSequencedValue{SequencedValue: makePrefixSet(1, prompt, prompt, []uint64{42}), onElementSize: func() {
					measures++
					// The fourth call starts the unlocked repair lookup.
					if measures == 4 {
						require.True(t, rt.pending.Load())
						rk := repairKey{testPrefixStateKey, testEndpointID}
						require.Equal(t, []repairKey{rk}, rt.queue)
						if tc.queued {
							require.Zero(t, rt.entries[rk].next)
						} else {
							require.Equal(t, uint64(1), rt.entries[rk].next)
						}
						require.Zero(t, q.liveSinceRepair)
						if tc.tick {
							s.schedule(now.Add(maintenanceInterval))
							assert.Nil(t, q.repair)
						}
					}
				}}
			}
			require.NoError(t, s.Set(t.Context(), trim, testEndpointID))
			if tc.bulk {
				bulk := newLoads().spec()
				bulk.StateKey = "bulk"
				require.NoError(t, s.Set(t.Context(), bulk, "other"))
				require.Equal(t, 1, q.bulk.count)
			}
			if tc.queued {
				assert.Nil(t, q.repair)
				require.True(t, rt.pending.Load())
			}
			if first == nil {
				q.sendingHB = false
				require.Len(t, rt.notify, 1)
				<-rt.notify
				s.promoteRepairs(l, q, rt, now)
				s.schedule(s.outbound.refill)
			} else {
				deliver(first)
			}
			if tc.bulk {
				live := takePage(t, q)
				require.Equal(t, "bulk", live.stateKey)
				require.Equal(t, 1, q.liveSinceRepair)
				deliver(live)
			}
			next := takePage(t, q)
			assert.Equal(t, transferRepair, next.kind)
			assert.Equal(t, uint64(1), next.entry(0).from)
			assert.Equal(t, uint64(2), next.entry(0).end)
			deliver(next)
			assert.GreaterOrEqual(t, measures, 4)
			close(resume)
			require.NoError(t, <-done)
			for i := 0; i < 6 && len(q.ready) > 0; i++ {
				deliver(takePage(t, q))
			}
			rv := receiver.received[testPrefixStateKey][testEndpointID].byReplica["replica"]
			assert.Equal(t, uint64(4), rv.value.(fwkdl.SequencedValue).SequenceTip())
			assert.Zero(t, rv.seq.want)
			require.False(t, rt.pending.Load())
			require.Empty(t, q.ready)
			require.Empty(t, q.index)
			require.Zero(t, q.bytes.Load())
		})
	}
}

func TestV2SchedulerUnsizedRepairAtGrant(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	rt := newRepairTracker()
	links[0].repairs.Store(rt)
	rt.pending.Store(true)
	job := &transfer{kind: transferRepair, base: 1, requested: 1, from: 1, tip: 4, elemSizes: []int{2, 2, 2}}
	q.offer(job, false)
	job.elemSizes, job.from = nil, job.tip
	s.schedule(time.Now())
	require.Empty(t, q.ready)
	require.Nil(t, q.repair)
	require.Empty(t, q.index)
	require.Zero(t, q.bytes.Load())
	require.Len(t, rt.notify, 1)
}

func TestV2SchedulerCompleteSnapshot(t *testing.T) {
	for _, tc := range []struct {
		name    string
		deleted bool
		order   []string
	}{
		{"delete_keeps_position", true, []string{"hot", "other"}},
		{"snapshot_rotates", false, []string{"other", "hot"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			h := newLoads()
			require.NoError(t, s.Set(t.Context(), h.spec(), "hot"))
			first := takePage(t, q)
			require.True(t, first.priority)
			if tc.deleted {
				require.NoError(t, s.Delete(t.Context(), testStateKey, "hot"))
			} else {
				h.set("hot", 2)
				require.NoError(t, s.Set(t.Context(), h.spec(), "hot"))
			}
			require.NoError(t, s.Delete(t.Context(), testStateKey, "other"))
			require.Equal(t, 2, q.prio.count)
			require.Equal(t, "hot", q.next().id[1])
			sink := &sentFrames{}
			require.NoError(t, sendTestPage(s, sink, links[0], q, first))
			for _, id := range tc.order {
				p := takePage(t, q)
				require.Equal(t, id, p.primary.id[1])
				require.Equal(t, tc.deleted || id == "other", p.isDelete)
				require.NoError(t, sendTestPage(s, sink, links[0], q, p))
			}
			require.Empty(t, q.index)
			require.Zero(t, q.deleteBytes)
			require.Zero(t, q.bytes.Load())
		})
	}
}

func TestV2SchedulerSnapshotRotation(t *testing.T) {
	for _, tc := range []struct {
		name       string
		hot, other fwkdl.StateKey
		deleted    bool
	}{
		{"delete", testStateKey, testStateKey, true},
		{"priority", testStateKey, "flowcontrol-priorityband-demand:pool", false},
		{"bulk", "bulk", "bulk", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			links[0].v2MaxFrame.Store(minV2FrameBytes)
			data := make([]byte, 600)
			spec := fwkdl.CrossReplicaSpec{StateKey: tc.hot, Read: func(string) fwkdl.Cloneable { return &blob{Data: data} }}
			require.NoError(t, s.Set(t.Context(), spec, "hot"))
			first := takePage(t, q)
			if tc.deleted {
				require.NoError(t, s.Delete(t.Context(), tc.other, "other"))
			} else {
				other := spec
				other.StateKey = tc.other
				require.NoError(t, s.Set(t.Context(), other, "other"))
			}
			data[0]++
			require.NoError(t, s.Set(t.Context(), spec, "hot"))
			latest := q.at(q.index[first.primary.key()])
			require.NotSame(t, first.primary, latest)
			require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, first))
			second := takePage(t, q)
			require.Equal(t, s.cacheKey(tc.other, "other"), second.primary.id)
			require.Equal(t, tc.deleted, second.primary.isDelete)
			s.complete(links[0], q, second, true, time.Now())
			s.schedule(time.Now())
			last := takePage(t, q)
			require.Same(t, latest, last.primary)
			s.complete(links[0], q, last, true, time.Now())
			require.Empty(t, q.index)
			require.Zero(t, q.bulk.count)
			require.Zero(t, q.deletes)
		})
	}
}

func TestV2SchedulerCompactionAfterDeleteOverflow(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	h := newLoads()
	require.NoError(t, s.Set(t.Context(), h.spec(), "hot"))
	for i := range sendQueueLimit + 1 {
		require.NoError(t, s.Delete(t.Context(), testStateKey, strconv.Itoa(i)))
	}
	h.set("hot", 2)
	require.NoError(t, s.Set(t.Context(), h.spec(), "hot"))
	require.Equal(t, uint64(1), q.deleteDrops)
	for range sendQueueLimit + 1 {
		require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, takePage(t, q)))
	}
	require.Zero(t, q.deletes)
	require.Len(t, q.index, 1)
	require.Equal(t, q.prio.head, q.index[transferKey{id: s.cacheKey(testStateKey, "hot")}].idx)
	require.Less(t, len(q.prio.entries), sendQueueLimit)
	for _, slot := range q.prio.entries[len(q.prio.entries):cap(q.prio.entries)] {
		require.Nil(t, slot)
	}
	stream := &sentFrames{}
	require.NoError(t, sendTestPage(s, stream, links[0], q, takePage(t, q)))
	require.Empty(t, q.ready)
	require.Empty(t, q.index)
	require.Zero(t, q.prio.head)
	require.Zero(t, q.bulk.count)
	require.Len(t, stream.frames, 1)
	var req v2pb.SyncRequest
	require.NoError(t, proto.Unmarshal(stream.frames[0], &req))
	require.Equal(t, s.sent[testStateKey]["hot"].data, req.GetSnapshot().GetValues()[0].GetPayload())
}

func TestV2PriorityWithBlockedReceiver(t *testing.T) {
	for _, tc := range []struct {
		name      string
		reconnect bool
	}{
		{"live", false},
		{"reconnect", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			blocked := newRecordingV2Server(t, "blocked", maxV2MessageBytes, v2pb.Capability_CAPABILITY_SNAPSHOTS)
			blocked.mu.Lock()
			blocked.blockAfter = 1
			blocked.mu.Unlock()
			healthy := newRecordingV2Server(t, "healthy", maxV2MessageBytes, v2pb.Capability_CAPABILITY_SNAPSHOTS)
			// Hold the receive window closed after frame one until both priority messages are queued.
			healthy.mu.Lock()
			healthy.blockAfter = 1
			healthy.mu.Unlock()
			a := newV2Replica(t, "a", "127.0.0.1:0")
			slow, fast := peerOf("blocked", blocked.address()), peerOf("healthy", healthy.address())
			a.peers.set(slow, fast)
			waitLinkCap(t, a, "blocked", v2CapSnapshot)
			waitLinkCap(t, a, "healthy", v2CapSnapshot)
			if tc.reconnect {
				a.peers.set(slow)
				require.Eventually(t, func() bool { return a.link("healthy") == nil }, eventually, tick)
			}

			ids := make([]string, 8)
			for i := range ids {
				ids[i] = strconv.Itoa(i)
			}
			payload := &blob{Data: make([]byte, 800<<10)}
			spec := fwkdl.CrossReplicaSpec{StateKey: "bulk", Read: func(string) fwkdl.Cloneable { return payload }}
			require.Empty(t, a.syncer.SetBatch(t.Context(), spec, ids, 0))
			require.Eventually(t, func() bool {
				blocked.mu.Lock()
				defer blocked.mu.Unlock()
				return len(blocked.snapshots) == 1
			}, eventually, tick)
			if tc.reconnect {
				a.peers.set(slow, fast)
			}
			require.Eventually(t, func() bool {
				healthy.mu.Lock()
				defer healthy.mu.Unlock()
				return len(healthy.snapshots) > 0
			}, eventually, tick)
			require.NoError(t, a.syncer.Set(t.Context(), a.loads.spec(), testEndpointID))
			require.NoError(t, a.syncer.Delete(t.Context(), spec.StateKey, "removed"))
			healthy.unblock()
			require.Eventually(t, func() bool {
				healthy.mu.Lock()
				defer healthy.mu.Unlock()
				return len(healthy.snapshots) == len(ids)+2
			}, 3*eventually, tick)
			healthy.mu.Lock()
			defer healthy.mu.Unlock()
			var bulk, counter, deleted int
			for _, snap := range healthy.snapshots {
				switch {
				case snap.GetStateKey() == string(testStateKey):
					counter = bulk
				case len(snap.GetDeleted()) != 0:
					require.Equal(t, []string{"removed"}, snap.GetDeleted())
					deleted = bulk
				default:
					bulk++
				}
			}
			require.Equal(t, len(ids), bulk)
			require.Positive(t, counter)
			require.Positive(t, deleted)
			assert.Less(t, counter, bulk)
			assert.Less(t, deleted, bulk)
			blocked.mu.Lock()
			defer blocked.mu.Unlock()
			require.Equal(t, 1, blocked.recvCount)
		})
	}
}

func TestV2SchedulerContinuingRepairYieldsToLiveBulk(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	prompts := slices.Repeat([][]uint64{make([]uint64, 5000)}, 8)
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, prompts...))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	l, rt := newSenderTestLink(v2CapSequenced, maxV2MessageBytes), newRepairTracker()
	l.repairs.Store(rt)
	s.linkList.Store(&[]*peerLink{l})
	q := l.queue.Load()
	now := time.Now()
	rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1}}}, now)
	s.promoteRepairs(l, q, rt, now)
	s.schedule(now)
	registerPrefixEndpoints(t, s, h, "live")
	var pages, beforeLive int
	for len(q.ready) != 0 {
		p := takePage(t, q)
		if p.primary.kind == transferRepair {
			require.Equal(t, uint64(pages), p.items[0].from)
			pages++
		} else {
			require.Equal(t, "live", p.primary.id[1])
			beforeLive = pages
		}
		s.complete(l, q, p, true, now)
		s.schedule(now)
	}
	require.Equal(t, len(prompts), pages)
	require.Equal(t, 1, beforeLive)
	require.Empty(t, rt.queue)
}

func TestV2SchedulerSingleFrameFastPath(t *testing.T) {
	for _, tc := range []struct {
		name      string
		sequenced bool
	}{{"markers", true}, {"loads", false}} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 7)
			ids := make([]string, 100)
			for i := range ids {
				ids[i] = fmt.Sprintf("pool/endpoint-%03d", i)
			}
			spec := newLoads().spec()
			if tc.sequenced {
				spec = newPrefixHarness().spec()
			}
			require.Empty(t, s.SetBatch(t.Context(), spec, ids, 0))
			page := takePage(t, q)
			require.True(t, page.shared)
			require.Nil(t, page.items)
			require.Equal(t, len(ids), page.entryCount())
			for i, l := range links {
				peer := l.queue.Load()
				if i > 0 {
					require.Same(t, page, takePage(t, peer))
				}
				require.True(t, peer.isEmpty())
				s.complete(l, peer, page, true, time.Now())
				require.Zero(t, peer.bytes.Load())
			}
		})
	}
}

func TestV2SchedulerSnapshotPreservesSequenceScratch(t *testing.T) {
	s, _, q := scheduledLinks(t, 1)
	slab := make([]byte, 0, 1<<20)
	for _, j := range []*transfer{{id: [2]string{"bulk", "ep"}, payload: make([]byte, 28)}, {kind: transferSequence, id: [2]string{"prefix", "ep"}, tip: 1, val: makePrefixSet(0, []uint64{7}), elemSizes: []int{v2SequenceElemSize(8)}}} {
		q.offer(j, false)
		s.schedule(time.Now())
		p := takePage(t, q)
		data, scratch, err := p.encode(slab)
		require.NoError(t, err)
		want := slices.Clone(data)
		clear(slab[:cap(slab)])
		require.Same(t, &slab[:1][0], &scratch[:1][0])
		require.Equal(t, want, data)
		s.complete((*s.linkList.Load())[0], q, p, true, time.Now())
	}
}

func TestV2ReplaySmallerFrameAndNewerPublish(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	l := links[0]
	l.v2Cap.Store(v2CapUnknown)
	ids := make([]string, 512)
	for i := range ids {
		ids[i] = fmt.Sprintf("ns/backend-%03d", i)
	}
	held := newLoads()
	for _, id := range ids {
		held.set(id, 1)
	}
	require.Empty(t, s.SetBatch(t.Context(), held.singleOwnerSpec(), ids, 0))
	require.Empty(t, s.SetBatch(t.Context(), newLoads().singleOwnerSpec(), ids, 0))
	require.Equal(t, 1, q.deletes)
	require.NoError(t, s.Set(t.Context(), held.singleOwnerSpec(), ids[0]))
	l.v2MaxFrame.Store(minV2FrameBytes)
	l.v2Cap.Store(v2CapSnapshot)
	stream := &sentFrames{}
	require.NoError(t, s.syncLink(stream, l))
	held.set(ids[0], 2)
	require.NoError(t, s.Set(t.Context(), held.singleOwnerSpec(), ids[0]))
	for q.deletes > 0 {
		require.NoError(t, sendTestPage(s, stream, l, q, takePage(t, q)))
	}
	require.Equal(t, ids, deletedIDs(t, stream.frames, minV2FrameBytes))
	page := takePage(t, q)
	var req v2pb.SyncRequest
	require.NoError(t, proto.Unmarshal(encodePage(t, page), &req))
	require.Len(t, req.GetSnapshot().GetValues(), 1)
	require.Equal(t, encodedLoad(t, 2), req.GetSnapshot().GetValues()[0].GetPayload())
	require.NoError(t, sendTestPage(s, stream, l, q, page))
	require.Zero(t, q.bytes.Load())
	require.Zero(t, q.deleteBytes)
	require.Empty(t, q.ready)
}

func TestV2SchedulerSmallerDeleteLimit(t *testing.T) {
	for _, tc := range []struct {
		name      string
		drain     bool
		wantDrops uint64
	}{
		{name: "initial_drain", drain: true},
		{name: "scheduled_send"},
		{name: "individual_id_too_large", wantDrops: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			link := links[0]
			link.v2Cap.Store(v2CapUnknown)
			ids := make([]string, 4)
			for i := range ids {
				ids[i] = strings.Repeat(strconv.Itoa(i), 253)
			}
			batch := ids
			if tc.wantDrops > 0 {
				batch = append(batch, strings.Repeat("x", minV2FrameBytes))
			}
			require.NoError(t, s.broadcastDelete(testStateKey, batch...))
			require.Equal(t, 1, q.deletes)
			link.v2MaxFrame.Store(minV2FrameBytes)
			link.v2Cap.Store(v2CapSnapshot)
			s.schedule(time.Now())
			stream := &sentFrames{}
			if tc.drain {
				require.NoError(t, syncTestLink(t, s, stream, link))
			} else {
				for len(q.ready) > 0 {
					page := takePage(t, q)
					require.LessOrEqual(t, len(encodePage(t, page)), minV2FrameBytes)
					require.NoError(t, sendTestPage(s, stream, link, q, page))
				}
			}
			require.Equal(t, ids, deletedIDs(t, stream.frames, minV2FrameBytes))
			require.Equal(t, tc.wantDrops, q.deleteDrops)
			require.Zero(t, q.deleteBytes)
			require.Zero(t, q.bytes.Load())
		})
	}
}

func TestV2SchedulerReplayCharge(t *testing.T) {
	for _, tc := range []struct {
		name   string
		refill bool
	}{
		{"same_interval", false},
		{"new_interval", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			s.outbound.refill = time.Now().Add(time.Hour)
			s.outbound.remaining = defaultBulkAllowance
			spec := newLoads().spec()
			spec.StateKey = "bulk"
			require.NoError(t, s.Set(t.Context(), spec, "id"))
			require.Len(t, q.ready, 1)
			if tc.refill {
				s.schedule(s.outbound.refill)
			}
			require.NoError(t, s.syncLink(&sentFrames{}, links[0]))
			require.Zero(t, q.bytes.Load())
			s.schedule(time.Now())
			p := takePage(t, q)
			sink := &sentFrames{}
			require.NoError(t, sendTestPage(s, sink, links[0], q, p))
			require.Len(t, sink.frames, 1)
			require.Equal(t, len(sink.frames[0]), defaultBulkAllowance-s.outbound.remaining)
		})
	}
}

func TestV2StreamWaitsForInitialDrain(t *testing.T) {
	peer := newRecordingV2Server(t, "peer", minV2FrameBytes, v2pb.Capability_CAPABILITY_SNAPSHOTS)
	s, _ := newSequenceTestSyncer(t, time.Minute, time.Second)
	link, err := s.dial(peerOf("peer", peer.address()).ID, peer.address(), time.Now())
	require.NoError(t, err)
	defer link.conn.Close()
	s.linkList.Store(&[]*peerLink{link})
	q := link.queue.Load()
	held := newLoads()
	ids := make([]string, 512)
	for i := range ids {
		ids[i] = fmt.Sprintf("ns/backend-%03d", i)
		held.set(ids[i], 1)
	}
	require.Empty(t, s.SetBatch(t.Context(), held.singleOwnerSpec(), ids, 0))
	require.Empty(t, s.SetBatch(t.Context(), newLoads().singleOwnerSpec(), ids, 0))
	require.NoError(t, s.Set(t.Context(), held.singleOwnerSpec(), ids[0]))
	bulk := held.spec()
	bulk.StateKey = "bulk"
	require.NoError(t, s.Set(t.Context(), bulk, "id"))
	s.outbound.refill = time.Now().Add(time.Hour)
	s.outbound.remaining = defaultBulkAllowance
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	defer func() { cancel(); <-done }()
	// Block the initial drain while publishers and maintenance observe HelloAck.
	s.recvMu.Lock()
	go func() { done <- s.streamV2(ctx, link) }()
	func() {
		defer s.recvMu.Unlock()
		require.Eventually(t, func() bool {
			return link.downSince.Load() == 0 && link.v2MaxFrame.Load() == minV2FrameBytes && link.v2Cap.Load() == v2CapSnapshot
		}, eventually, tick)
		s.schedule(time.Now())
		held.set("id", 7)
		require.NoError(t, s.Set(t.Context(), bulk, "id"))
		assert.Equal(t, 1, q.deletes)
		assert.Empty(t, q.ready)
		assert.Equal(t, defaultBulkAllowance, s.outbound.remaining)
	}()
	require.Eventually(t, func() bool {
		peer.mu.Lock()
		defer peer.mu.Unlock()
		return len(peer.snapshots) > 0 && peer.snapshots[len(peer.snapshots)-1].GetStateKey() == "bulk"
	}, eventually, tick)
	peer.mu.Lock()
	defer peer.mu.Unlock()
	got := make([]string, 0, len(ids))
	require.GreaterOrEqual(t, len(peer.snapshots), 3)
	for _, snap := range peer.snapshots[:len(peer.snapshots)-2] {
		require.Empty(t, snap.GetValues())
		got = append(got, snap.GetDeleted()...)
	}
	require.Equal(t, ids, got)
	renewed := peer.snapshots[len(peer.snapshots)-2].GetValues()
	require.Len(t, renewed, 1)
	require.Equal(t, ids[0], renewed[0].GetEndpointId())
	require.Equal(t, encodedLoad(t, 1), renewed[0].GetPayload())
	last := peer.snapshots[len(peer.snapshots)-1]
	require.Len(t, last.GetValues(), 1)
	require.Equal(t, encodedLoad(t, 7), last.GetValues()[0].GetPayload())
	s.outbound.mu.Lock()
	defer s.outbound.mu.Unlock()
	require.Equal(t, v2SnapshotFrameSize(proto.Size(last)), defaultBulkAllowance-s.outbound.remaining)
	require.Zero(t, q.deleteBytes)
	require.Zero(t, q.deletes)
}

func TestV2LiveDeleteLimitChangesAfterEncoding(t *testing.T) {
	s, links, q := scheduledLinks(t, 2)
	ids := make([]string, 512)
	for i := range ids {
		ids[i] = fmt.Sprintf("ns/backend-%03d", i)
	}
	jobs, err := buildDeleteBatchesV2(testStateKey, ids)
	require.NoError(t, err)
	links[0].v2MaxFrame.Store(minV2FrameBytes)
	s.queueTransfersV2(0, jobs)
	var got []string
	for len(q.ready) > 0 {
		require.Equal(t, 1, q.deletes)
		page := takePage(t, q)
		require.LessOrEqual(t, len(encodePage(t, page)), minV2FrameBytes)
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(encodePage(t, page), &req))
		got = append(got, req.GetSnapshot().GetDeleted()...)
		require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, page))
	}
	require.Equal(t, ids, got)
	require.Zero(t, q.deletes)
	require.Zero(t, q.deleteDrops)
	q = links[1].queue.Load()
	original := takePage(t, q)
	var req v2pb.SyncRequest
	require.NoError(t, proto.Unmarshal(encodePage(t, original), &req))
	require.Equal(t, ids, req.GetSnapshot().GetDeleted())
	require.NoError(t, sendTestPage(s, &sentFrames{}, links[1], q, original))
	require.Empty(t, q.ready)
}

func TestV2DeleteLimitBeforeEncoding(t *testing.T) {
	long := strings.Repeat("x", minV2FrameBytes)
	for _, tc := range []struct {
		name       string
		ids, valid []string
	}{
		{"oversized_first", []string{long, "ok"}, []string{"ok"}},
		{"oversized_middle", []string{"a", long, "b"}, []string{"a", "b"}},
		{"oversized_last", []string{"ok", long}, []string{"ok"}},
		{"oversized_all", []string{long, long + "2"}, []string{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := newWorkload(t, workloadSnapshot, 0, 2, 1, 1)
			s := w.sender
			links := *s.linkList.Load()
			links[0].v2MaxFrame.Store(minV2FrameBytes)
			links[1].v2MaxFrame.Store(maxV2MessageBytes)
			require.NoError(t, s.broadcastDelete(testStateKey, tc.ids...))
			for i, link := range links {
				queue := link.queue.Load()
				sink := &sentFrames{}
				if i == 0 && tc.name == "oversized_middle" {
					require.NoError(t, sendTestPage(s, sink, link, queue, takePage(t, queue)))
					require.Equal(t, uint32(2), queue.next().delCursor)
					require.ErrorIs(t, sendTestPage(s, &brokenStream{}, link, queue, takePage(t, queue)), io.EOF)
					queue.discardGrants(&s.outbound)
					require.NoError(t, syncTestLink(t, s, sink, link))
				}
				for len(queue.ready) > 0 {
					require.NoError(t, sendTestPage(s, sink, link, queue, takePage(t, queue)))
				}
				want := tc.ids
				if i == 0 {
					want = tc.valid
				}
				require.Equal(t, want, deletedIDs(t, sink.frames, int(link.v2MaxFrame.Load())))
				require.Empty(t, queue.index)
				require.Zero(t, queue.deleteBytes)
				require.Zero(t, queue.bytes.Load())
			}
			require.Equal(t, uint64(len(tc.ids)-len(tc.valid)), links[0].queue.Load().deleteDrops)
			require.Zero(t, links[1].queue.Load().deleteDrops)
			require.Equal(t, int64(1), w.deleteLogs.Load())
			require.Zero(t, w.shed.Load())
		})
	}
}

func deletedIDs(t *testing.T, frames [][]byte, limit int) []string {
	t.Helper()
	ids := make([]string, 0, len(frames))
	for _, frame := range frames {
		require.LessOrEqual(t, len(frame), limit)
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(frame, &req))
		ids = append(ids, req.GetSnapshot().GetDeleted()...)
	}
	return ids
}

type heartbeatBeforeEOF struct {
	brokenStream
	s *P2PSyncer
}

func (f *heartbeatBeforeEOF) SendMsg(m any) error {
	f.s.sendHeartbeats(false, true)
	return f.brokenStream.SendMsg(m)
}

func TestV2DeleteRetryBound(t *testing.T) {
	for _, tc := range []struct {
		name         string
		first, later int
		heartbeat    bool
	}{
		{"at_limit", 1, sendQueueLimit - 1, false},
		{"over_limit", 1, sendQueueLimit, false},
		{"heartbeat", sendQueueLimit, 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := newWorkload(t, workloadSnapshot, 0, 1, 1, 1)
			s, link, q := w.sender, w.links[0].peer, w.links[0].queue
			var ids []string
			for _, count := range []int{tc.first, tc.later} {
				if count == 0 {
					continue
				}
				link.v2Cap.Store(v2CapUnknown)
				for range count {
					id := strconv.Itoa(len(ids))
					ids = append(ids, id)
					require.NoError(t, s.Delete(t.Context(), testStateKey, id))
				}
				link.v2Cap.Store(v2CapSnapshot)
				var stream grpc.ClientStream = &brokenStream{}
				if tc.heartbeat {
					stream = &heartbeatBeforeEOF{s: s}
				}
				require.ErrorIs(t, syncTestLink(t, s, stream, link), io.EOF)
				q.discardGrants(&s.outbound)
			}
			sink := &sentFrames{}
			require.NoError(t, syncTestLink(t, s, sink, link))
			got := deletedIDs(t, sink.frames, maxV2MessageBytes)
			require.Len(t, got, sendQueueLimit)
			require.Equal(t, ids[:sendQueueLimit], got)
			require.Equal(t, uint64(len(ids)-sendQueueLimit), q.deleteDrops)
			require.Equal(t, linkProtocolV2, link.protocol())
			require.Equal(t, int64(q.deleteDrops), w.shed.Load())
			require.Zero(t, w.deleteLogs.Load())
			require.Zero(t, q.deleteBytes)
			require.Zero(t, q.deletes)
			require.Zero(t, q.bytes.Load())
		})
	}
}

func TestV2DeleteRetryBytes(t *testing.T) {
	ids := make([]string, 4000)
	held := newLoads()
	for i := range ids {
		ids[i] = fmt.Sprintf("ns/%0250d", i)
		held.set(ids[i], 1)
	}
	for _, n := range []int{8, 9, 12} {
		t.Run(fmt.Sprintf("%d_keys", n), func(t *testing.T) {
			w := newWorkload(t, workloadSnapshot, 0, 1, 1, 1)
			s, link, q := w.sender, w.links[0].peer, w.links[0].queue
			link.v2MaxFrame.Store(maxV2MessageBytes)
			require.Equal(t, linkProtocolV2, link.protocol())
			link.v2Cap.Store(v2CapUnknown)
			for i := range n {
				full, empty := held.singleOwnerSpec(), newLoads().singleOwnerSpec()
				full.StateKey += fwkdl.StateKey(strconv.Itoa(i))
				empty.StateKey = full.StateKey
				require.Empty(t, s.SetBatch(t.Context(), full, ids, 0))
				require.Empty(t, s.SetBatch(t.Context(), empty, ids, 0))
			}
			require.Equal(t, 8, q.deletes)
			retained := q.deleteBytes
			require.Equal(t, int64(8*q.next().batch.wireSize), retained)
			require.LessOrEqual(t, retained, int64(maxV2QueuedBytes))
			require.Equal(t, int64(n-8), w.shed.Load())
			require.Zero(t, w.deleteLogs.Load())
			require.Zero(t, q.bytes.Load())
			link.v2Cap.Store(v2CapSnapshot)
			require.NoError(t, s.syncLink(&sentFrames{}, link))
			s.schedule(time.Now())
			page := takePage(t, q)
			require.Equal(t, int64(page.size), q.bytes.Load())
			require.Equal(t, retained, q.deleteBytes)
			require.ErrorIs(t, sendTestPage(s, &brokenStream{}, link, q, page), io.EOF)
			require.Equal(t, retained, q.deleteBytes)
			q.discardGrants(&s.outbound)
			sink := &sentFrames{}
			require.NoError(t, syncTestLink(t, s, sink, link))
			require.Len(t, sink.frames, 8)
			for i, frame := range sink.frames {
				var req v2pb.SyncRequest
				require.NoError(t, proto.Unmarshal(frame, &req))
				require.Equal(t, string(testStateKey)+strconv.Itoa(i), req.GetSnapshot().GetStateKey())
				require.True(t, slices.Equal(ids, req.GetSnapshot().GetDeleted()))
			}
			require.Equal(t, uint64(n-8), q.deleteDrops)
			require.Zero(t, q.deleteBytes)
			require.Zero(t, q.bytes.Load())
		})
	}
}

func TestV2DeleteFragmentRetry(t *testing.T) {
	for _, tc := range []struct {
		name      string
		count     int
		beforeEOF int
	}{
		{"at_channel_limit", 512, 0},
		{"over_channel_limit", 1024, 0},
		{"partial_drain", 1024, 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			link := links[0]
			ids := make([]string, tc.count)
			for i := range ids {
				ids[i] = fmt.Sprintf("ns/%0250d", i)
			}
			link.v2Cap.Store(v2CapUnknown)
			require.NoError(t, s.broadcastDelete(testStateKey, ids...))
			link.v2MaxFrame.Store(minV2FrameBytes)
			link.v2Cap.Store(v2CapSnapshot)
			s.schedule(time.Now())
			sink := &sentFrames{}
			require.NoError(t, sendTestPage(s, sink, link, q, takePage(t, q)))
			require.ErrorIs(t, sendTestPage(s, &brokenStream{}, link, q, takePage(t, q)), io.EOF)
			q.discardGrants(&s.outbound)
			broken := &brokenStream{left: tc.beforeEOF}
			require.ErrorIs(t, syncTestLink(t, s, broken, link), io.EOF)
			sink.frames = append(sink.frames, broken.frames...)
			q.discardGrants(&s.outbound)
			assert.Equal(t, 1, q.deletes)
			assert.Zero(t, len(q.ch))
			link.v2Cap.Store(v2CapUnknown)
			held := newLoads()
			held.set(ids[0], 2)
			require.NoError(t, s.Set(t.Context(), held.singleOwnerSpec(), ids[0]))
			link.v2Cap.Store(v2CapSnapshot)
			require.NoError(t, s.syncLink(sink, link))
			s.schedule(time.Now())
			for q.deletes > 0 {
				require.NoError(t, sendTestPage(s, sink, link, q, takePage(t, q)))
			}
			got := deletedIDs(t, sink.frames, minV2FrameBytes)
			require.Equal(t, len(ids), len(got))
			require.True(t, slices.Equal(ids, got))
			require.Zero(t, q.deleteDrops)
			require.Zero(t, q.deletes)
			require.Zero(t, q.deleteBytes)
			s.schedule(time.Now())
			renewal := takePage(t, q)
			require.Equal(t, ids[0], renewal.primary.id[1])
			require.Equal(t, encodedLoad(t, 2), renewal.primary.payload)
			require.NoError(t, sendTestPage(s, sink, link, q, renewal))
			require.Zero(t, q.bytes.Load())
		})
	}
}

func TestV2DeleteBroadcastIsolatesSmallPeerLimit(t *testing.T) {
	for _, n := range []int{1024, 4000} {
		for _, small := range []int{0, 1} {
			t.Run(fmt.Sprintf("ids_%d_small_%d", n, small), func(t *testing.T) {
				s, links, _ := scheduledLinks(t, 2)
				links[small].v2MaxFrame.Store(minV2FrameBytes)
				links[small].v2Cap.Store(v2CapSnapshot)
				held := newLoads()
				ids := make([]string, n)
				for i := range ids {
					ids[i] = fmt.Sprintf("%s/%0253d-rank-0", strings.Repeat("n", 63), i)
					held.set(ids[i], 1)
				}
				require.Empty(t, s.SetBatch(t.Context(), held.singleOwnerSpec(), ids, 0))
				require.Empty(t, s.SetBatch(t.Context(), newLoads().singleOwnerSpec(), ids, 0))
				batches := 1
				if n == 4000 {
					batches = 2
				}
				for _, i := range []int{1 - small, small} {
					l := links[i]
					q := l.queue.Load()
					require.Equal(t, batches, q.deletes)
					sink := &sentFrames{}
					for len(q.ready) > 0 {
						require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))
					}
					got := deletedIDs(t, sink.frames, int(l.v2MaxFrame.Load()))
					require.True(t, slices.Equal(ids, got))
					if i != small {
						require.Len(t, sink.frames, batches+1)
					}
					require.Zero(t, q.deleteDrops)
					require.Zero(t, q.deletes)
					require.Zero(t, q.deleteBytes)
					require.Zero(t, q.bytes.Load())
				}
			})
		}
	}
}

func TestV2DeleteBeforeNegotiation(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	link := links[0]
	link.v2Cap.Store(v2CapUnknown)
	link.v2MaxFrame.Store(minV2FrameBytes)
	id := strings.Repeat("x", minV2FrameBytes)
	require.NoError(t, s.Delete(t.Context(), testStateKey, id))
	require.Equal(t, 1, q.deletes)
	link.v2MaxFrame.Store(maxV2MessageBytes)
	link.v2Cap.Store(v2CapSnapshot)
	sink := &sentFrames{}
	require.NoError(t, syncTestLink(t, s, sink, link))
	require.Equal(t, []string{id}, deletedIDs(t, sink.frames, maxV2MessageBytes))
	require.Zero(t, q.deleteDrops)
	require.Zero(t, q.deleteBytes)
	require.Zero(t, q.bytes.Load())
}

func TestV2SchedulerRepeatedMarkerMergeZeroAlloc(t *testing.T) {
	s, links, q := scheduledLinks(t, 2)
	require.NoError(t, s.Set(t.Context(), newLoads().spec(), "busy"))
	jobs := []*transfer{{kind: transferSequence, id: [2]string{"prefix", "ep"}, from: 2, tip: 2}}
	s.queueTransfersV2(v2CapSequenced, jobs)
	require.Zero(t, testing.AllocsPerRun(1000, func() { s.queueTransfersV2(v2CapSequenced, jobs) }))
	other := links[1].queue.Load().next()
	require.NotSame(t, q.next(), other)
	q.next().from, q.next().needed = 1, 100
	require.Equal(t, uint64(2), other.from)
	require.Zero(t, other.needed)
	require.Equal(t, uint64(2), jobs[0].from)
}

func TestV2DeleteWireSize(t *testing.T) {
	for _, tc := range []struct {
		name, key string
		ids       []string
	}{
		{"empty", "", nil},
		{"empty_id", "", []string{""}},
		{"single", "key", []string{"ep"}},
		{"multiple", "key", []string{"", "x", strings.Repeat("y", 128)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			size := v2SnapshotBaseSize(tc.key)
			for _, id := range tc.ids {
				size += v2DeletedEntrySize(id)
			}
			req := &v2pb.SyncRequest{Body: &v2pb.SyncRequest_Snapshot{Snapshot: &v2pb.SnapshotBatch{StateKey: tc.key, Deleted: tc.ids}}}
			data, err := proto.Marshal(req)
			require.NoError(t, err)
			require.Equal(t, proto.Size(req), v2SnapshotFrameSize(size))
			require.Len(t, data, proto.Size(req))
			jobs, err := buildDeleteBatchesV2(fwkdl.StateKey(tc.key), tc.ids)
			require.NoError(t, err)
			if len(tc.ids) > 0 {
				require.Len(t, jobs, 1)
				require.Equal(t, len(data), jobs[0].batch.wireSize)
			}
		})
	}
}

func TestV2DeleteCursorRenegotiation(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	l := links[0]
	l.v2Cap.Store(v2CapSnapshot)
	l.v2MaxFrame.Store(4096)
	ids := make([]string, 4000)
	for i := range ids {
		ids[i] = fmt.Sprintf("ns/%0250d", i)
	}
	require.NoError(t, s.broadcastDelete(testStateKey, ids...))
	sink := &sentFrames{}
	got := make([]string, 0, len(ids))
	for _, limit := range []int64{minV2FrameBytes, 64 << 10} {
		p := takePage(t, q)
		require.Equal(t, len(got), p.delFrom)
		require.Less(t, p.delTo, len(ids))
		require.Nil(t, p.delBatch.enc.frame)
		require.NoError(t, sendTestPage(s, sink, l, q, p))
		got = append(got, deletedIDs(t, sink.frames, int(l.v2MaxFrame.Load()))...)
		sink.frames = nil
		require.ErrorIs(t, sendTestPage(s, &brokenStream{}, l, q, takePage(t, q)), io.EOF)
		require.Equal(t, len(got), int(q.next().delCursor))
		q.discardGrants(&s.outbound)
		l.v2MaxFrame.Store(limit)
		require.NoError(t, s.syncLink(sink, l))
		s.schedule(time.Now())
	}
	for len(q.ready) > 0 {
		require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))
	}
	require.Greater(t, len(sink.frames[0]), minV2FrameBytes)
	got = append(got, deletedIDs(t, sink.frames, int(l.v2MaxFrame.Load()))...)
	require.True(t, slices.Equal(ids, got))
	require.Zero(t, q.deleteDrops)
	require.Zero(t, q.deleteBytes)
	require.Zero(t, q.bytes.Load())
}

func TestV2SchedulerCompleteReschedule(t *testing.T) {
	for _, tc := range []string{"idle", "pending", "promote", "refill", "heartbeat"} {
		t.Run(tc, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			require.NoError(t, s.Set(t.Context(), newLoads().spec(), "ep"))
			p := takePage(t, q)
			now := s.outbound.refill.Add(-time.Nanosecond)
			switch tc {
			case "pending", "heartbeat":
				q.sendingHB = tc == "heartbeat"
				require.NoError(t, s.Set(t.Context(), newLoads().spec(), "other"))
			case "promote":
				rt := newRepairTracker()
				rt.pending.Store(true)
				links[0].repairs.Store(rt)
			case "refill":
				now = s.outbound.refill
			}
			require.Equal(t, tc != "idle" && tc != "heartbeat", s.complete(links[0], q, p, true, now))
		})
	}
}

func TestV2SchedulerAbortRefundWakesPeer(t *testing.T) {
	s, links, q := scheduledLinks(t, 2)
	other := links[1].queue.Load()
	s.outbound.refill = time.Now().Add(time.Hour)
	bad := &transfer{id: [2]string{"bulk", string([]byte{0xff})}}
	good := &transfer{id: [2]string{"bulk", "b"}}
	q.offer(bad, false)
	other.offer(good, false)
	s.outbound.remaining = singleFrame([]*transfer{good}).size
	s.schedule(time.Now())
	require.Empty(t, other.ready)
	require.Zero(t, s.outbound.remaining)
	sink := &sentFrames{}
	require.NoError(t, sendTestPage(s, sink, links[0], q, takePage(t, q)))
	require.Empty(t, sink.frames)
	require.Zero(t, q.bytes.Load())
	require.True(t, q.isEmpty())
	require.NoError(t, sendTestPage(s, sink, links[1], other, takePage(t, other)))
	require.Len(t, sink.frames, 1)
	require.Zero(t, s.outbound.remaining)
}

type publishingSequence struct {
	fwkdl.SequencedValue
	publish func()
}

func (v *publishingSequence) AppendElement(dst []byte, gen uint64) []byte {
	v.publish()
	return v.SequencedValue.AppendElement(dst, gen)
}

func TestV2SchedulerEncodesOutsideOutboundLock(t *testing.T) {
	s, links, _ := scheduledLinks(t, 7)
	calls := 0
	v := &publishingSequence{SequencedValue: makePrefixSet(0, []uint64{7}), publish: func() {
		calls++
		require.True(t, s.outbound.mu.TryLock())
		s.outbound.mu.Unlock()
		require.NoError(t, s.Set(t.Context(), newLoads().spec(), "counter"))
	}}
	s.queueTransfersV2(v2CapSequenced, []*transfer{{kind: transferSequence, id: [2]string{"prefix", "ep"}, tip: 1, val: v, elemSizes: sequenceElementSizes(v, 0, 1)}})
	require.Zero(t, calls)
	sink := &sentFrames{}
	for _, l := range links {
		q := l.queue.Load()
		require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))
		counter := takePage(t, q)
		require.True(t, counter.priority)
		s.complete(l, q, counter, true, time.Now())
	}
	require.Equal(t, 1, calls)
	require.Len(t, sink.frames, len(links))
	for _, frame := range sink.frames {
		require.Same(t, &sink.frames[0][0], &frame[0])
	}
}

func TestV2SchedulerSuppressesQueuedRepair(t *testing.T) {
	resetSequencedMetrics()
	t.Cleanup(resetSequencedMetrics)
	reg := prometheus.NewRegistry()
	s := newMetricsSyncer(t, reg)
	h := newPrefixHarness()
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{1}))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	l, rt := newSenderTestLink(v2CapSequenced, maxV2MessageBytes), newRepairTracker()
	l.repairs.Store(rt)
	s.linkList.Store(&[]*peerLink{l})
	q := l.queue.Load()
	req := &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1}}}
	now := time.Now()
	s.outbound.refill = now.Add(time.Hour)
	rt.addBatch(s, req, now)
	require.Len(t, rt.notify, 1)
	<-rt.notify
	s.promoteRepairs(l, q, rt, now)
	first := q.repair
	require.NotNil(t, first)
	for range 99 {
		rt.addBatch(s, req, now)
	}
	require.Empty(t, rt.notify)
	require.Same(t, first, q.repair)
	metrics := gatherSequenced(t, reg)
	require.Equal(t, 1., metrics["repair_requests_handled_total/accepted"])
	require.Equal(t, 99., metrics["repair_requests_handled_total/suppressed"])
	s.schedule(now)
	require.Empty(t, q.ready)
	s.schedule(s.outbound.refill)
	require.NoError(t, sendTestPage(s, &sentFrames{}, l, q, takePage(t, q)))
	require.True(t, q.isEmpty())
	require.Empty(t, rt.queue)
}

func queueBulkMarkers(q *linkQueue, count int) {
	for i := range count {
		q.offer(&transfer{kind: transferSequence, id: [2]string{"bulk", strconv.Itoa(i)}}, false)
	}
}

func TestV2SchedulerPriorityWithBulkBacklog(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	queueBulkMarkers(q, 16384)
	require.NoError(t, s.Set(t.Context(), newLoads().spec(), "load"))
	p := takePage(t, q)
	require.True(t, p.priority)
	require.Equal(t, 1, p.entryCount())
	require.True(t, s.complete(links[0], q, p, true, time.Now()))
	require.Equal(t, 16384, q.bulk.count)
}

func BenchmarkV2SchedulerPriorityWithBulkBacklog(b *testing.B) {
	for _, n := range []int{100, 4000, 16384} {
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			s, _ := newSequenceTestSyncer(b, time.Minute, time.Second)
			links := make([]*peerLink, 7)
			for i := range links {
				links[i] = newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
				queueBulkMarkers(links[i].queue.Load(), n)
			}
			s.linkList.Store(&links)
			spec := newLoads().spec()
			s.outbound.refill = time.Now().Add(time.Hour)
			for b.Loop() {
				if v := s.sent[testStateKey]["ep"]; v != nil {
					v.sentAt = time.Time{}
				}
				if err := s.Set(b.Context(), spec, "ep"); err != nil {
					b.Fatal(err)
				}
				for _, l := range links {
					q := l.queue.Load()
					p := <-q.ready
					if !p.priority {
						b.Fatal("bulk before counter")
					}
					if _, _, err := p.encode(nil); err != nil {
						b.Fatal(err)
					}
					s.complete(l, q, p, true, time.Now())
				}
			}
		})
	}
}

type slidingSeqWindow struct {
	base, tip uint64
	elem      []byte
}

func (w *slidingSeqWindow) Clone() fwkdl.Cloneable { return w }
func (w *slidingSeqWindow) SequenceBase() uint64   { return w.base }
func (w *slidingSeqWindow) SequenceTip() uint64    { return w.tip }
func (w *slidingSeqWindow) ElementSize(uint64) int { return len(w.elem) }
func (w *slidingSeqWindow) AppendElement(dst []byte, _ uint64) []byte {
	return append(dst, w.elem...)
}
func (w *slidingSeqWindow) NewSequence(uint64, [][]byte) (fwkdl.SequencedValue, error) {
	return w, nil
}
func (w *slidingSeqWindow) Advance(uint64, [][]byte) (fwkdl.SequencedValue, error) {
	return w, nil
}

func BenchmarkV2SchedulerIdleSequenceAppend(b *testing.B) {
	const windowLen = 4096
	s, _ := newSequenceTestSyncer(b, time.Minute, time.Second)
	links := make([]*peerLink, 7)
	for i := range links {
		links[i] = newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
	}
	s.linkList.Store(&links)
	elem := []byte{1, 2, 3, 4, 5, 6, 7, 8}
	windows := [2]slidingSeqWindow{
		{base: 0, tip: windowLen, elem: elem},
		{base: 0, tip: windowLen, elem: elem},
	}
	cur := &windows[0]
	spec := newPrefixHarness().spec()
	spec.Read = func(string) fwkdl.Cloneable { return cur }
	if err := s.Set(b.Context(), spec, testEndpointID); err != nil {
		b.Fatal(err)
	}
	now := time.Now()
	s.outbound.refill = now.Add(time.Hour)
	for _, l := range links {
		q := l.queue.Load()
		for len(q.ready) > 0 {
			p := <-q.ready
			s.complete(l, q, p, true, now)
			s.schedule(now)
		}
		q.discardGrants(&s.outbound)
	}
	var base uint64
	slot := 0
	for b.Loop() {
		base++
		slot ^= 1
		windows[slot].base = base
		windows[slot].tip = base + windowLen
		cur = &windows[slot]
		s.outbound.remaining = defaultBulkAllowance
		if err := s.Set(b.Context(), spec, testEndpointID); err != nil {
			b.Fatal(err)
		}
		for _, l := range links {
			q := l.queue.Load()
			p := <-q.ready
			if _, _, err := p.encode(nil); err != nil {
				b.Fatal(err)
			}
			s.complete(l, q, p, true, now)
		}
	}
}

func schedulerDelete(t *testing.T, ids ...string) *transfer {
	t.Helper()
	jobs, err := buildDeleteBatchesV2(testStateKey, ids)
	require.NoError(t, err)
	require.Len(t, jobs, 1)
	return jobs[0]
}

func TestV2SchedulerDeleteDuplicateKeepsPosition(t *testing.T) {
	q := newLinkQueue(linkProtocolV2)
	first := schedulerDelete(t, "first")
	require.Equal(t, offerAccepted, q.offer(first, false))
	for i := 1; i < sendQueueLimit; i++ {
		require.Equal(t, offerAccepted, q.offer(schedulerDelete(t, strconv.Itoa(i)), false))
	}
	retained := q.deleteBytes
	duplicate := schedulerDelete(t, "first")
	var result offerResult
	allocs := testing.AllocsPerRun(100, func() { result = q.offer(duplicate, true) })
	require.Equal(t, offerAccepted, result)
	require.Same(t, first, q.next())
	require.Zero(t, allocs)
	require.Equal(t, sendQueueLimit, q.deletes)
	require.Equal(t, retained, q.deleteBytes)
	require.Zero(t, q.deleteDrops)

	// At the count limit a replacement can reuse the single delete's slot.
	batch := schedulerDelete(t, "first", "first", "second")
	require.Equal(t, offerAccepted, q.offer(batch, false))
	require.Equal(t, sendQueueLimit, q.deletes)
	require.Equal(t, retained-first.deleteBytes()+batch.deleteBytes(), q.deleteBytes)
	require.Zero(t, q.deleteDrops)
	require.NotContains(t, q.index, first.key())
	require.Same(t, batch, q.at(q.index[batch.key()]))
}

func TestV2SchedulerDeleteFullPreservesRenewal(t *testing.T) {
	for _, tc := range []struct {
		name string
		ids  []string
	}{
		{"single", []string{"hot"}},
		{"batch", []string{"hot", "other"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			old := schedulerDelete(t, "hot")
			require.Equal(t, offerAccepted, q.offer(old, false))
			renewal := &transfer{id: old.id, priority: true, payload: []byte{1}}
			require.Equal(t, offerAccepted, q.offer(renewal, false))
			for i := 1; i < sendQueueLimit; i++ {
				require.Equal(t, offerAccepted, q.offer(schedulerDelete(t, strconv.Itoa(i)), false))
			}
			for _, id := range tc.ids[1:] {
				require.Equal(t, offerAccepted, q.offer(&transfer{id: [2]string{old.id[0], id}}, false))
			}
			retained := q.deleteBytes
			require.Equal(t, offerQueueFull, q.offer(schedulerDelete(t, tc.ids...), true))
			require.Zero(t, q.bulk.count)
			require.Equal(t, uint64(1), q.deleteDrops)
			require.Equal(t, sendQueueLimit, q.deletes)
			require.Equal(t, retained, q.deleteBytes)
			require.Same(t, old, q.next())
			require.Same(t, old, q.at(q.index[old.key()]))
			require.NotContains(t, q.index, renewal.key())
			renewal = &transfer{id: old.id, priority: true, payload: []byte{2}}
			require.Equal(t, offerAccepted, q.offer(renewal, false))
			require.Same(t, renewal, q.at(q.index[renewal.key()]))
			s.schedule(time.Now())
			sink := &sentFrames{}
			require.NoError(t, sendTestPage(s, sink, links[0], q, takePage(t, q)))
			require.Equal(t, []string{"hot"}, deletedIDs(t, sink.frames, maxV2MessageBytes))
			for range sendQueueLimit - 1 {
				require.NoError(t, sendTestPage(s, sink, links[0], q, takePage(t, q)))
			}
			require.Len(t, deletedIDs(t, sink.frames, maxV2MessageBytes), sendQueueLimit)
			next := takePage(t, q)
			require.Same(t, renewal, next.primary)
			require.NoError(t, sendTestPage(s, sink, links[0], q, next))
			require.Empty(t, q.ready)
			require.Empty(t, q.index)
			require.Zero(t, q.deletes)
			require.Zero(t, q.deleteBytes)
			require.Zero(t, q.bytes.Load())
		})
	}
}

func fillProtectedDeleteQueue(t *testing.T, q *linkQueue, over int, saturateCount bool) (first, second, batch *transfer) {
	t.Helper()
	first, second = schedulerDelete(t, "first"), schedulerDelete(t, "second")
	require.Equal(t, offerAccepted, q.offer(first, false))
	require.Equal(t, offerAccepted, q.offer(second, false))
	batch = schedulerDelete(t, "first", "first", "second", strings.Repeat("y", 64))
	target := maxV2QueuedBytes - batch.batch.wireSize + over
	if saturateCount {
		for q.deletes < sendQueueLimit-maxV2QueuedBytes/maxV2MessageBytes {
			fill := schedulerDelete(t, strconv.Itoa(q.deletes))
			require.Equal(t, offerAccepted, q.offer(fill, false))
			target -= fill.batch.wireSize
		}
	}
	// Fill with large single-ID frames whose protobuf length prefixes have the same width.
	padding := strings.Repeat("x", maxV2MessageBytes)
	overhead := schedulerDelete(t, padding).batch.wireSize - len(padding)
	for i := 0; target > 0; i++ {
		size := min(target, maxV2MessageBytes)
		suffix := strconv.Itoa(i)
		fill := schedulerDelete(t, padding[:size-overhead-len(suffix)]+suffix)
		require.Equal(t, size, fill.batch.wireSize)
		require.Equal(t, offerAccepted, q.offer(fill, false))
		target -= size
	}
	return first, second, batch
}

func drainProtectedDeletes(t *testing.T, s *P2PSyncer, link *peerLink) [][]byte {
	t.Helper()
	sink := &sentFrames{}
	require.NoError(t, syncTestLink(t, s, sink, link))
	q := link.queue.Load()
	require.Empty(t, q.index)
	require.Zero(t, q.deletes)
	require.Zero(t, q.deleteBytes)
	require.Zero(t, q.bytes.Load())
	return sink.frames
}

func TestV2SchedulerProtectedDeleteExactCapacity(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	first, second, batch := fillProtectedDeleteQueue(t, q, 0, false)
	count := q.deletes
	require.Equal(t, offerAccepted, q.offer(batch, true))
	require.Equal(t, count-1, q.deletes)
	require.Equal(t, int64(maxV2QueuedBytes), q.deleteBytes)
	require.Zero(t, q.deleteDrops)
	require.NotContains(t, q.index, first.key())
	require.NotContains(t, q.index, second.key())
	frames := drainProtectedDeletes(t, s, links[0])
	require.Equal(t, batch.batch.ids, deletedIDs(t, frames[len(frames)-1:], maxV2MessageBytes))
}

func checkProtectedDeleteRejection(t *testing.T, q *linkQueue, first, second, batch *transfer) {
	t.Helper()
	count, retained := q.deletes, q.deleteBytes
	require.Equal(t, offerQueueFull, q.offer(batch, true))
	require.Equal(t, uint64(1), q.deleteDrops)
	require.Equal(t, count, q.deletes)
	require.Equal(t, retained, q.deleteBytes)
	require.Same(t, first, q.next())
	require.Same(t, first, q.at(q.index[first.key()]))
	require.Same(t, second, q.at(q.index[second.key()]))
}

func TestV2SchedulerProtectedDeleteOverCapacity(t *testing.T) {
	t.Run("duplicate_one_byte_over", func(t *testing.T) {
		s, links, q := scheduledLinks(t, 1)
		first, second, batch := fillProtectedDeleteQueue(t, q, 1, false)
		checkProtectedDeleteRejection(t, q, first, second, batch)
		frames := drainProtectedDeletes(t, s, links[0])
		require.Equal(t, []string{"first", "second"}, deletedIDs(t, frames[:2], maxV2MessageBytes))
	})
	t.Run("in_flight_one_byte_over", func(t *testing.T) {
		s, links, q := scheduledLinks(t, 1)
		first, second, batch := fillProtectedDeleteQueue(t, q, 1, true)
		require.Equal(t, sendQueueLimit, q.deletes)
		s.schedule(time.Now())
		require.Same(t, first, q.inFlight)
		checkProtectedDeleteRejection(t, q, first, second, batch)
		require.ErrorIs(t, sendTestPage(s, &brokenStream{}, links[0], q, takePage(t, q)), io.EOF)
		q.discardGrants(&s.outbound)
		frames := drainProtectedDeletes(t, s, links[0])
		require.Equal(t, []string{"first", "second"}, deletedIDs(t, frames[:2], maxV2MessageBytes))
	})
}

func TestV2SchedulerDeleteReplacementAccounting(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	require.NoError(t, s.Delete(t.Context(), testStateKey, "hot"))
	first := takePage(t, q)
	firstBytes := q.deleteBytes
	require.NoError(t, s.Delete(t.Context(), testStateKey, "hot"))
	require.Same(t, first.primary, q.next())
	require.Equal(t, firstBytes, q.deleteBytes)
	require.NoError(t, s.Set(t.Context(), newLoads().spec(), "hot"))
	require.NoError(t, s.Delete(t.Context(), testStateKey, "other"))
	require.Equal(t, 2, q.deletes)
	retained := q.deleteBytes - firstBytes
	require.Positive(t, retained)
	require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, first))
	require.False(t, q.remove(first.primary))
	require.Equal(t, retained, q.deleteBytes)
	require.Equal(t, 1, q.deletes)
	for len(q.ready) > 0 {
		require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, takePage(t, q)))
	}
	require.Zero(t, q.deleteBytes)
	require.Zero(t, q.deletes)
	require.Zero(t, q.bytes.Load())
}

func TestV2CoalescesHeartbeatsAcrossRepair(t *testing.T) {
	w := newWorkload(t, workloadSnapshot, 0, 1, 1, 1)
	l := w.links[0]
	rt := newRepairTracker()
	l.peer.repairs.Store(rt)
	w.sender.sendHeartbeat()
	rt.pending.Store(true)
	for range sendQueueLimit + 1 {
		w.sender.sendHeartbeat()
	}
	require.Len(t, l.queue.ch, 1)
	require.Equal(t, int64(len(v2HeartbeatFrame)), l.queue.bytes.Load())
	require.Zero(t, w.shed.Load())
	require.NoError(t, w.sender.syncLink(&sentFrames{}, l.peer))
	require.False(t, l.queue.hbQueued.Load())
	require.Zero(t, l.queue.bytes.Load())
}

func TestV2SchedulerElementSizeRunsOutsideOutboundLock(t *testing.T) {
	for _, n := range []int{1, 7} {
		for _, busy := range []bool{false, true} {
			t.Run(fmt.Sprintf("links_%d_busy_%t", n, busy), func(t *testing.T) {
				s, links, q := scheduledLinks(t, n)
				if busy {
					require.NoError(t, s.Set(t.Context(), newLoads().spec(), "busy"))
				}
				held, free := 0, 0
				v := &hookedSequencedValue{SequencedValue: makePrefixSet(0, []uint64{1}), onElementSize: func() {
					if s.outbound.mu.TryLock() {
						s.outbound.mu.Unlock()
						free++
					} else {
						held++
					}
				}}
				spec := newPrefixHarness().spec()
				spec.Read = func(string) fwkdl.Cloneable { return v }
				require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
				sink := &sentFrames{}
				for _, l := range links {
					queue := l.queue.Load()
					if busy {
						require.NoError(t, sendTestPage(s, sink, l, queue, takePage(t, queue)))
					}
					require.NoError(t, sendTestPage(s, sink, l, queue, takePage(t, queue)))
				}
				require.Positive(t, free)
				assert.Zero(t, held)
				beforeRepair := free
				if busy {
					// A window published before any sequenced peer connected has no cached sizes.
					s.seqSent[testPrefixStateKey][testEndpointID].elemSizes = nil
				}
				rt := newRepairTracker()
				links[0].repairs.Store(rt)
				rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1}}}, time.Now())
				s.promoteRepairs(links[0], q, rt, time.Now())
				s.schedule(time.Now())
				page := takePage(t, q)
				require.Equal(t, transferRepair, page.kind)
				require.NoError(t, sendTestPage(s, sink, links[0], q, page))
				require.Equal(t, busy, free > beforeRepair)
				require.Zero(t, held)
			})
		}
	}
}

func TestV2SchedulerInFlightDeleteSurvivesRecreateAndReconnect(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	l := links[0]
	h := newPrefixHarness()
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{1}))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	sink := &sentFrames{}
	require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))
	require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, testEndpointID))
	del := takePage(t, q)
	require.True(t, del.isDelete)
	retained := q.deleteBytes
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{2}))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	assert.Equal(t, retained, q.deleteBytes)
	require.ErrorIs(t, sendTestPage(s, &brokenStream{}, l, q, del), io.EOF)
	q.discardGrants(&s.outbound)
	require.NoError(t, s.syncLink(sink, l))
	s.enqueueSequenceMarkersTo(l, q)
	s.schedule(time.Now())
	first := takePage(t, q)
	require.True(t, first.isDelete)
	require.Equal(t, []string{testEndpointID}, deletedIDs(t, [][]byte{encodePage(t, first)}, maxV2MessageBytes))
	require.NoError(t, sendTestPage(s, sink, l, q, first))
	next := takePage(t, q)
	require.Equal(t, transferSequence, next.kind)
	require.Equal(t, uint64(2), next.entry(0).epoch)
	require.NoError(t, sendTestPage(s, sink, l, q, next))
	require.Zero(t, q.deletes)
	require.Zero(t, q.deleteBytes)
	require.Zero(t, q.bytes.Load())
	require.Empty(t, q.index)
}

func TestV2DeleteOversizeBeforeCapacity(t *testing.T) {
	for _, tc := range []struct {
		name        string
		count, size int
	}{
		{"oversizefull", sendQueueLimit, maxV2MessageBytes + 1},
		{"overbudgetid", 0, maxV2QueuedBytes + 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := newWorkload(t, workloadSnapshot, 0, 1, 1, 1)
			l := w.links[0]
			l.peer.v2Cap.Store(v2CapUnknown)
			for i := range tc.count {
				require.NoError(t, w.sender.Delete(t.Context(), testStateKey, strconv.Itoa(i)))
			}
			retained := l.queue.deleteBytes
			require.NoError(t, w.sender.Delete(t.Context(), testStateKey, strings.Repeat("x", tc.size)))
			assert.Zero(t, w.shed.Load())
			assert.Equal(t, int64(1), w.deleteLogs.Load())
			require.Equal(t, uint64(1), l.queue.deleteDrops)
			require.Equal(t, tc.count, l.queue.deletes)
			require.Equal(t, retained, l.queue.deleteBytes)
		})
	}
}

func TestV2SchedulerSharedSequencePayload(t *testing.T) {
	for _, busy := range []int{0, 1} {
		t.Run(strconv.Itoa(busy), func(t *testing.T) {
			s, links, _ := scheduledLinks(t, 2)
			links[busy].queue.Load().bytes.Store(1)
			h := newPrefixHarness()
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{1}, make([]uint64, 16)))
			registerPrefixEndpoints(t, s, h, testEndpointID)
			links[busy].queue.Load().bytes.Add(-1)
			a := takePage(t, links[0].queue.Load())
			b := takePage(t, links[1].queue.Load())
			require.NotEqual(t, a.shared, b.shared)
			require.Equal(t, 17*8, a.entry(0).payload)
			require.Equal(t, 17*8, b.entry(0).payload)
			require.Same(t, &encodePage(t, a)[0], &encodePage(t, b)[0])
		})
	}
}

func TestV2SchedulerMergedElementSizes(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	require.NoError(t, s.Set(t.Context(), newLoads().spec(), "busy"))
	h := newPrefixHarness()
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{1}, []uint64{2}))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	// Retract the second payload and trim the first while both are queued.
	setHarnessPrefix(h, testEndpointID, makePrefixSet(1, nil, []uint64{3}))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	s.enqueueSequenceMarkersTo(links[0], q)
	require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, takePage(t, q)))
	p := takePage(t, q)
	require.Equal(t, uint64(1), p.entry(0).from)
	require.Equal(t, 8, p.entry(0).payload)
	var req v2pb.SyncRequest
	require.NoError(t, proto.Unmarshal(encodePage(t, p), &req))
	elems := req.GetSequence().GetPages()[0].GetElements()
	require.Len(t, elems, 2)
	require.Empty(t, elems[0])
	require.Equal(t, encodePrompt(3), elems[1])
}

func TestV2SchedulerReconnectMarkerAfterPartialPage(t *testing.T) {
	checkPartialPageOvertake(t, false)
}

func TestV2SchedulerTrimOvertakeDuringPartialPage(t *testing.T) {
	checkPartialPageOvertake(t, true)
}

func checkPartialPageOvertake(t *testing.T, trim bool) {
	t.Helper()
	s, links, q := scheduledLinks(t, 1)
	link := links[0]
	sink := &sentFrames{}
	q.opening = true
	require.NoError(t, s.syncLink(sink, link))
	require.False(t, q.opening)
	h := newPrefixHarness()
	prompt := make([]uint64, 5000)
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, prompt, prompt))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	first := takePage(t, q)
	require.False(t, first.shared)
	require.Equal(t, uint64(1), first.items[0].end)

	// Pause after the new tip is committed but before its sizes are queued.
	paused, resume := make(chan struct{}), make(chan struct{})
	done := make(chan error, 1)
	calls := 0
	spec := h.spec()
	spec.Read = func(string) fwkdl.Cloneable {
		return &hookedSequencedValue{SequencedValue: makePrefixSet(0, prompt, prompt, []uint64{42}), onElementSize: func() {
			calls++
			if calls == 4 {
				close(paused)
				select {
				case <-resume:
				case <-t.Context().Done():
				}
			}
		}}
	}
	go func() { done <- s.Set(t.Context(), spec, testEndpointID) }()
	select {
	case <-paused:
	case err := <-done:
		t.Fatalf("append finished before size measurement: %v", err)
	case <-time.After(eventually):
		t.Fatal("append did not reach unlocked size measurement")
	}
	var base uint64
	if trim {
		base = 1
		setHarnessPrefix(h, testEndpointID, makePrefixSet(base, prompt, []uint64{42}))
		registerPrefixEndpoints(t, s, h, testEndpointID)
	} else {
		s.enqueueSequenceMarkersTo(link, q)
	}
	s.schedule(time.Now())
	require.NoError(t, sendTestPage(s, sink, link, q, first))
	marker := takePage(t, q)
	var req v2pb.SyncRequest
	require.NoError(t, proto.Unmarshal(encodePage(t, marker), &req))
	page := req.GetSequence().GetPages()[0]
	require.Equal(t, base, page.GetBase())
	require.Equal(t, uint64(3), page.GetStart())
	require.Empty(t, page.GetElements())
	close(resume)
	require.NoError(t, <-done)
	require.NoError(t, sendTestPage(s, sink, link, q, marker))
	delta := takePage(t, q)
	require.Equal(t, base, delta.entry(0).val.SequenceBase())
	require.NoError(t, proto.Unmarshal(encodePage(t, delta), &req))
	page = req.GetSequence().GetPages()[0]
	require.Equal(t, base, page.GetBase())
	require.Equal(t, uint64(2), page.GetStart())
	require.Equal(t, [][]byte{encodePrompt(42)}, page.GetElements())
	require.NoError(t, sendTestPage(s, sink, link, q, delta))
	require.Empty(t, q.index)
	require.Zero(t, q.bytes.Load())
}

type snapshotPayload []byte

func (p snapshotPayload) Clone() fwkdl.Cloneable   { return slices.Clone(p) }
func (p snapshotPayload) Encoded() ([]byte, error) { return p, nil }

func TestV2SchedulerSnapshotReplacementReleasesSiblingPayload(t *testing.T) {
	s, links, _ := scheduledLinks(t, 2)
	require.NoError(t, s.Set(t.Context(), newLoads().spec(), "busy"))
	values := map[string]snapshotPayload{"x": {1}, "y": make(snapshotPayload, 1<<20)}
	spec := fwkdl.CrossReplicaSpec{StateKey: "snap", Read: func(id string) fwkdl.Cloneable { return values[id] }}
	require.Empty(t, s.SetBatch(t.Context(), spec, []string{"x", "y"}, 0))
	old := weak.Make(&values["y"][0])
	values["y"] = snapshotPayload{2}
	require.NoError(t, s.Set(t.Context(), spec, "y"))
	runtime.GC()
	runtime.GC()
	require.Nil(t, old.Value())
	for _, l := range links {
		q := l.queue.Load()
		require.Len(t, q.index, 2)
		s.complete(l, q, takePage(t, q), true, time.Now())
	}
	s.schedule(time.Now())
	var frame []byte
	for _, l := range links {
		q := l.queue.Load()
		p := takePage(t, q)
		require.False(t, p.shared)
		require.Len(t, p.items, 2)
		got := encodePage(t, p)
		if frame != nil {
			require.Same(t, &frame[0], &got[0])
		}
		frame = got
		s.complete(l, q, p, true, time.Now())
		require.Empty(t, q.index)
		require.Zero(t, q.bytes.Load())
	}
}

func TestV2SchedulerSnapshotReuseWithBusyPeer(t *testing.T) {
	for _, busy := range []int{0, 1} {
		t.Run(strconv.Itoa(busy), func(t *testing.T) {
			s, links, _ := scheduledLinks(t, 2)
			q := links[busy].queue.Load()
			q.bytes.Store(1)
			h := newLoads()
			h.set("x", 1)
			require.NoError(t, s.Set(t.Context(), h.spec(), "x"))
			q.bytes.Add(-1)
			a, b := takePage(t, links[0].queue.Load()), takePage(t, links[1].queue.Load())
			require.NotEqual(t, a.shared, b.shared)
			require.NotSame(t, a.primary, b.primary)
			other := *a.primary
			other.id[1] = "y"
			require.False(t, b.sameFrame(singleFrame([]*transfer{&other})))
			other.id = a.primary.id
			other.payload = slices.Clone(a.primary.payload)
			require.False(t, b.sameFrame(singleFrame([]*transfer{&other})))
			require.Same(t, &encodePage(t, a)[0], &encodePage(t, b)[0])
			h.set("x", 2)
			require.NoError(t, s.Set(t.Context(), h.spec(), "x"))
			for i, p := range []*dispatch{a, b} {
				l := links[i]
				queue := l.queue.Load()
				newer := queue.next()
				require.NotSame(t, p.primary, newer)
				s.complete(l, queue, p, true, time.Now())
				require.Same(t, newer, queue.next())
			}
			s.schedule(time.Now())
			for _, l := range links {
				queue := l.queue.Load()
				next := takePage(t, queue)
				require.Same(t, queue.next(), next.items[0].job)
				s.complete(l, queue, next, true, time.Now())
				require.Empty(t, queue.index)
			}
		})
	}
}

func TestV2SchedulerDeleteFullRetiresLiveValues(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	require.NoError(t, s.Set(t.Context(), newLoads().spec(), "blocking"))
	first := takePage(t, q)
	ids := make([]string, sendQueueLimit)
	for i := range ids {
		ids[i] = strconv.Itoa(i)
		require.NoError(t, s.Delete(t.Context(), testStateKey, ids[i]))
	}
	retained := q.deleteBytes
	spec := fwkdl.CrossReplicaSpec{StateKey: "bulk", Read: func(string) fwkdl.Cloneable { return &blob{Data: make([]byte, 64<<10)} }}
	for i := range 192 {
		id := "ep" + strconv.Itoa(i)
		require.NoError(t, s.Set(t.Context(), spec, id))
		require.NoError(t, s.Delete(t.Context(), spec.StateKey, id))
	}
	var payload int
	for _, j := range q.bulk.entries {
		if j != nil {
			payload += len(j.payload)
		}
	}
	assert.Zero(t, payload)
	assert.Zero(t, q.bulk.count)
	require.Equal(t, uint64(192), q.deleteDrops)
	require.Equal(t, sendQueueLimit, q.deletes)
	require.Equal(t, retained, q.deleteBytes)
	spec.Read = func(string) fwkdl.Cloneable { return &blob{Data: []byte{1}} }
	require.NoError(t, s.Set(t.Context(), spec, "ep0"))
	now := time.Now().Add(2 * time.Minute)
	s.complete(links[0], q, first, true, now)
	var frames [][]byte
	var live []string
	for range sendQueueLimit + 1 {
		s.schedule(now)
		if len(q.ready) == 0 {
			break
		}
		p := takePage(t, q)
		data := encodePage(t, p)
		if p.isDelete {
			frames = append(frames, data)
		} else {
			for i := range p.entryCount() {
				require.Less(t, len(p.entry(i).data), 64<<10)
				live = append(live, p.entry(i).endpointID)
			}
		}
		s.complete(links[0], q, p, true, now)
		now = now.Add(maintenanceInterval)
	}
	require.Equal(t, ids, deletedIDs(t, frames, maxV2MessageBytes))
	require.Equal(t, []string{"ep0"}, live)
	require.Empty(t, q.index)
	require.Zero(t, q.deleteBytes)
	require.Zero(t, q.bytes.Load())
}

func TestV2SchedulerDeleteFullRetiresPartialSequence(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	h := newPrefixHarness()
	chunk := make([]uint64, 5000)
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, chunk, chunk))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	p := takePage(t, q)
	require.Equal(t, uint64(1), p.entry(0).end)
	for i := range sendQueueLimit {
		require.NoError(t, s.Delete(t.Context(), testStateKey, strconv.Itoa(i)))
	}
	require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, testEndpointID))
	require.Empty(t, s.seqSent[testPrefixStateKey])
	s.complete(links[0], q, p, true, time.Now())
	require.Zero(t, q.bulk.count)
	require.Len(t, q.index, sendQueueLimit)
}

func TestV2SchedulerImpossibleRepair(t *testing.T) {
	for _, tc := range []struct {
		name, id string
		words    int
	}{
		{"sizing", strings.Repeat("x", 64<<10), fwkdl.MaxSequencedElementBytes / 8},
		{"encoding", string([]byte{0xff}), 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
			setHarnessPrefix(h, tc.id, makePrefixSet(0, make([]uint64, tc.words)))
			setHarnessPrefix(h, "ok", makePrefixSet(0, []uint64{1}))
			registerPrefixEndpoints(t, s, h, tc.id, "ok")
			l, rt := newSenderTestLink(v2CapSequenced, maxV2MessageBytes), newRepairTracker()
			l.repairs.Store(rt)
			s.linkList.Store(&[]*peerLink{l})
			q := l.queue.Load()
			now := time.Now()
			rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: tc.id, Epoch: 1}, {EndpointId: "ok", Epoch: 2}}}, now)
			sink := &sentFrames{}
			for range 4 {
				select {
				case <-rt.notify:
					s.promoteRepairs(l, q, rt, now)
				default:
				}
				s.schedule(now)
				if len(q.ready) > 0 {
					require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))
				}
			}
			require.False(t, rt.pending.Load())
			require.Empty(t, rt.queue)
			require.Len(t, sink.frames, 1)
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(sink.frames[0], &req))
			require.Equal(t, "ok", req.GetSequence().GetPages()[0].GetEndpointId())
			spec := fwkdl.CrossReplicaSpec{StateKey: "bulk", Read: func(string) fwkdl.Cloneable { return &blob{Data: []byte{1}} }}
			for i := range maxLiveFramesPerRepair + 1 {
				require.NoError(t, s.Set(t.Context(), spec, strconv.Itoa(i)))
				require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))
			}
			require.Empty(t, q.index)
			require.Zero(t, q.bytes.Load())
		})
	}
}

func TestV2SchedulerRepairWaitsForBudgetAndRetriesSend(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	setHarnessPrefix(h, "ok", makePrefixSet(0, []uint64{1}))
	registerPrefixEndpoints(t, s, h, "ok")
	l, rt := newSenderTestLink(v2CapSequenced, maxV2MessageBytes), newRepairTracker()
	l.repairs.Store(rt)
	s.linkList.Store(&[]*peerLink{l})
	q := l.queue.Load()
	now := time.Now()
	rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: "ok", Epoch: 1}}}, now)
	s.promoteRepairs(l, q, rt, now)
	s.outbound.refill = now.Add(maintenanceInterval)
	s.schedule(now)
	require.Empty(t, q.ready)
	require.True(t, rt.pending.Load())
	s.schedule(s.outbound.refill)
	require.ErrorIs(t, sendTestPage(s, &brokenStream{}, l, q, takePage(t, q)), io.EOF)
	require.True(t, rt.pending.Load())
	require.Len(t, rt.queue, 1)
	q.discardGrants(&s.outbound)
	s.promoteRepairs(l, q, rt, now)
	s.schedule(now)
	p := takePage(t, q)
	require.Zero(t, p.entry(0).from)
	require.NoError(t, sendTestPage(s, &sentFrames{}, l, q, p))
	require.False(t, rt.pending.Load())
}

func TestV2SchedulerColdRepairSizes(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	prompts := make([][]uint64, 128)
	for i := range prompts {
		prompts[i] = make([]uint64, 5000)
	}
	calls := 0
	v := &hookedSequencedValue{SequencedValue: makePrefixSet(0, prompts...), onElementSize: func() {
		require.True(t, s.sendMu.TryLock())
		s.sendMu.Unlock()
		require.True(t, s.outbound.mu.TryLock())
		s.outbound.mu.Unlock()
		calls++
	}}
	spec := h.spec()
	spec.Read = func(string) fwkdl.Cloneable { return v }
	require.NoError(t, s.Set(t.Context(), spec, "ok"))
	calls = 0
	l, rt := newSenderTestLink(v2CapSequenced, maxV2MessageBytes), newRepairTracker()
	q := l.queue.Load()
	l.repairs.Store(rt)
	s.linkList.Store(&[]*peerLink{l})
	now := time.Now()
	rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: "ok", Epoch: 1}}}, now)
	s.promoteRepairs(l, q, rt, now)
	for i := range prompts {
		now = now.Add(maintenanceInterval)
		s.schedule(now)
		p := takePage(t, q)
		require.Equal(t, uint64(i), p.entry(0).from)
		encodePage(t, p)
		s.complete(l, q, p, true, now)
	}
	require.False(t, rt.pending.Load())
	require.Equal(t, len(prompts), calls)
}

func TestV2SchedulerColdRepairInvalidation(t *testing.T) {
	retract := makePrefixSet(0, nil, []uint64{2})
	retract.AppendRetract(0)
	for _, tc := range []struct {
		name string
		next *attrprefix.PrefixHashSet
	}{
		{"trim", makePrefixSet(1, []uint64{2})},
		{"replace", makePrefixSet(0, []uint64{3, 4})},
		{"retract", retract},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
			v := &hookedSequencedValue{SequencedValue: makePrefixSet(0, []uint64{1}, []uint64{2}), onElementSize: func() {}}
			spec := h.spec()
			spec.Read = func(string) fwkdl.Cloneable { return v }
			require.NoError(t, s.Set(t.Context(), spec, "x"))
			setHarnessPrefix(h, "x", tc.next)
			v.onElementSize = sync.OnceFunc(func() { registerPrefixEndpoints(t, s, h, "x") })
			s.lookupSequencedWindow(testPrefixStateKey, "x")
			cur := s.seqSent[testPrefixStateKey]["x"]
			require.Empty(t, cur.elemSizes)
			w, ok := s.lookupSequencedWindow(testPrefixStateKey, "x")
			require.True(t, ok)
			require.Equal(t, sequenceElementSizes(tc.next, tc.next.SequenceBase(), tc.next.SequenceTip()), w.elemSizes)
			require.Equal(t, w.elemSizes, cur.elemSizes)
		})
	}
}

func TestV2SchedulerMarkerReleasesTrimmedValues(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	ids := make([]string, 32)
	for i := range ids {
		ids[i] = "id" + strconv.Itoa(i)
		setHarnessPrefix(h, ids[i], makePrefixSet(0, make([]uint64, 65536)))
	}
	registerPrefixEndpoints(t, s, h, ids...)
	for _, w := range s.seqSent[testPrefixStateKey] {
		w.sentAt = time.Time{}
	}
	l := newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
	q := l.queue.Load()
	s.linkList.Store(&[]*peerLink{l})
	registerPrefixEndpoints(t, s, h, ids...)
	p := takePage(t, q)
	require.True(t, p.shared)
	require.Len(t, p.jobs, len(ids))
	encodePage(t, p)
	for _, id := range ids {
		setHarnessPrefix(h, id, makePrefixSet(1))
	}
	registerPrefixEndpoints(t, s, h, ids...)
	var held int
	for _, j := range p.jobs {
		require.Equal(t, j.from, j.tip)
		if j.val != nil {
			held += j.val.ElementSize(0)
		}
	}
	require.Zero(t, held)
	s.complete(l, q, p, true, time.Now())
	s.schedule(time.Now())
	trimmed := takePage(t, q)
	for _, item := range trimmed.items {
		require.Nil(t, item.val)
		require.Nil(t, item.job.val)
	}
	encodePage(t, trimmed)
}

func TestV2SchedulerMarkerMergesWithDelta(t *testing.T) {
	for _, kind := range []transferKind{transferSequence, transferRepair} {
		t.Run(fmt.Sprintf("kind_%d", kind), func(t *testing.T) {
			q := newLinkQueue(linkProtocolV2)
			v := makePrefixSet(0, []uint64{42})
			delta := &transfer{kind: kind, epoch: 1, tip: 1, val: v, elemSizes: sequenceElementSizes(v, 0, 1)}
			marker := &transfer{kind: transferSequence, epoch: 1, tip: 1, from: 1}
			q.offer(marker, true)
			q.offer(delta, true)
			q.offer(marker, true)
			j := q.next()
			require.Same(t, v, j.val)
			p := q.page(j, maxV2MessageBytes, &outboundScheduler{remaining: defaultBulkAllowance})
			require.Equal(t, uint64(1), p.entry(0).end)
			encodePage(t, p)
			q.offer(&transfer{kind: transferSequence, epoch: 1, base: 1, from: 1, tip: 1}, true)
			require.Nil(t, q.next().val)
		})
	}
}

func TestV2SchedulerPartialTrimReleasesPrefix(t *testing.T) {
	for _, tc := range []struct {
		name string
		kind transferKind
	}{
		{"live", transferSequence},
		{"repair", transferRepair},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			l := links[0]
			rt := newRepairTracker()
			l.repairs.Store(rt)
			require.NoError(t, s.Set(t.Context(), newLoads().spec(), "blocking"))
			blocked := takePage(t, q)
			h := newPrefixHarness()
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, make([]uint64, 65536), []uint64{42}))
			registerPrefixEndpoints(t, s, h, testEndpointID)
			if tc.kind == transferRepair {
				now := time.Now()
				rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1}}}, now)
				s.promoteRepairs(l, q, rt, now)
				require.Same(t, q.next(), q.repair)
			}
			require.Equal(t, tc.kind, q.next().kind)
			prefix := weak.Make(&q.next().val.(*attrprefix.PrefixHashSet).Prompts[0][0])

			idle := newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
			s.linkList.Store(&[]*peerLink{l, idle})
			setHarnessPrefix(h, testEndpointID, makePrefixSet(1, []uint64{42}))
			registerPrefixEndpoints(t, s, h, testEndpointID)
			marker := takePage(t, idle.queue.Load())
			require.True(t, marker.shared)
			require.Nil(t, marker.primary.val)
			require.Nil(t, marker.primary.elemSizes)
			for range 2 {
				s.seqSent[testPrefixStateKey][testEndpointID].sentAt = time.Time{}
				registerPrefixEndpoints(t, s, h, testEndpointID)
			}
			refresh := idle.queue.Load().next()
			require.NotNil(t, refresh)
			require.Nil(t, refresh.val)
			require.Nil(t, refresh.elemSizes)
			runtime.GC()
			runtime.GC()
			require.Nil(t, prefix.Value())
			pending := q.next()
			require.Equal(t, tc.kind, pending.kind)
			require.Equal(t, uint64(1), pending.val.SequenceBase())
			require.Equal(t, []int{v2SequenceElemSize(8)}, pending.elemSizes)
			encodePage(t, marker)
			require.NoError(t, sendTestPage(s, &sentFrames{}, l, q, blocked))
			p := takePage(t, q)
			require.Equal(t, tc.kind, p.kind)
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(encodePage(t, p), &req))
			page := req.GetSequence().GetPages()[0]
			require.Equal(t, uint64(1), page.GetBase())
			require.Equal(t, uint64(1), page.GetStart())
			require.Equal(t, [][]byte{encodePrompt(42)}, page.GetElements())
			s.complete(l, q, p, true, time.Now())
			require.False(t, rt.pending.Load())
			require.Empty(t, q.index)
			require.Zero(t, q.bytes.Load())
		})
	}
}

func TestV2SchedulerSnapshotCommitOrder(t *testing.T) {
	for _, tc := range []struct {
		name        string
		full, renew bool
	}{
		{"delete", false, false},
		{"renew", false, true},
		{"full", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				s, links, q := scheduledLinks(t, 1)
				h := newLoads()
				h.set("x", 1)
				var deleted []string
				if tc.full {
					for i := range sendQueueLimit {
						id := strconv.Itoa(i)
						deleted = append(deleted, id)
						require.Equal(t, offerAccepted, q.offer(schedulerDelete(t, id), false))
					}
				} else {
					deleted = []string{"x"}
				}
				// Stop the writer handoff while the snapshot is being queued.
				q.ready = make(chan *dispatch)
				set, del := make(chan error, 1), make(chan error, 1)
				go func() { set <- s.Set(t.Context(), h.spec(), "x") }()
				synctest.Wait()
				if s.sendMu.TryLock() {
					s.sendMu.Unlock()
					t.Error("snapshot commit unlocked before fan-out finished")
				}
				go func() { del <- s.Delete(t.Context(), testStateKey, "x") }()
				first := <-q.ready
				require.NoError(t, <-set)
				require.NoError(t, <-del)
				q.ready = make(chan *dispatch, 1)
				if tc.renew {
					h.set("x", 2)
					require.NoError(t, s.Set(t.Context(), h.spec(), "x"))
				}
				l := links[0]
				wire, replay := &sentFrames{}, &sentFrames{}
				require.NoError(t, sendTestPage(s, wire, l, q, first))
				for len(q.ready) > 0 {
					require.NoError(t, sendTestPage(s, wire, l, q, takePage(t, q)))
				}
				require.NoError(t, syncTestLink(t, s, replay, l))
				check := func(data []byte, load int64) {
					t.Helper()
					var req v2pb.SyncRequest
					require.NoError(t, proto.Unmarshal(data, &req))
					values := req.GetSnapshot().GetValues()
					require.Len(t, values, 1)
					require.Equal(t, "x", values[0].GetEndpointId())
					require.Equal(t, encodedLoad(t, load), values[0].GetPayload())
				}
				frames := wire.frames
				if !tc.full {
					check(frames[0], 1)
					frames = frames[1:]
				} else {
					require.Equal(t, uint64(1), q.deleteDrops)
				}
				if tc.renew {
					check(frames[len(frames)-1], 2)
					frames = frames[:len(frames)-1]
					require.Len(t, replay.frames, 1)
					check(replay.frames[0], 2)
				} else {
					require.Empty(t, replay.frames)
				}
				require.Len(t, frames, len(deleted))
				require.Equal(t, deleted, deletedIDs(t, frames, maxV2MessageBytes))
				require.Zero(t, q.bytes.Load())
			})
		})
	}
}

func TestV2SchedulerTrimCompactsSizes(t *testing.T) {
	for _, tc := range []struct {
		name string
		step int
	}{
		{"large", 127},
		{"incremental", 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 2)
			h := newPrefixHarness()
			require.NoError(t, s.Set(t.Context(), newLoads().spec(), "blocking"))
			prompts := make([][]uint64, 128)
			prompts[127] = []uint64{42}
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, prompts...))
			registerPrefixEndpoints(t, s, h, testEndpointID)
			old := weak.Make(&s.seqSent[testPrefixStateKey][testEndpointID].elemSizes[0])
			l, rt := links[1], newRepairTracker()
			l.repairs.Store(rt)
			rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1}}}, time.Now())
			s.promoteRepairs(l, l.queue.Load(), rt, time.Now())
			for base := tc.step; base < len(prompts); base += tc.step {
				setHarnessPrefix(h, testEndpointID, makePrefixSet(uint64(base), prompts[base:]...))
				registerPrefixEndpoints(t, s, h, testEndpointID)
			}
			runtime.GC()
			runtime.GC()
			require.Nil(t, old.Value())
			sizes := s.seqSent[testPrefixStateKey][testEndpointID].elemSizes
			require.Equal(t, []int{v2SequenceElemSize(8)}, sizes)
			for _, j := range []*transfer{q.next(), l.queue.Load().repair} {
				require.NotNil(t, j)
				require.Same(t, &sizes[0], &j.elemSizes[0])
				require.Equal(t, uint64(127), j.from)
			}
		})
	}
}

type pausedDispatchStream struct {
	grpc.ClientStream
	frame  chan []byte
	resume chan struct{}
}

func (f *pausedDispatchStream) SendMsg(m any) error {
	f.frame <- m.([]byte)
	<-f.resume
	return nil
}

func TestV2SchedulerBlockedSendReleasesInputs(t *testing.T) {
	for _, tc := range []struct {
		name        string
		peers, busy int
		remove      bool
	}{
		{"shared_trim", 1, -1, false},
		{"queued_trim", 1, 0, false},
		{"shared_delete", 1, -1, true},
		{"queued_delete", 1, 0, true},
		{"queued_first", 3, 0, false},
		{"shared_first", 3, 1, true},
		{"simultaneous", 3, 1, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, _ := scheduledLinks(t, tc.peers)
			h := newPrefixHarness()
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, make([]uint64, 65536)))
			registerPrefixEndpoints(t, s, h, testEndpointID)
			for _, l := range links {
				peer := l.queue.Load()
				s.complete(l, peer, takePage(t, peer), true, time.Now())
			}
			if tc.busy >= 0 {
				links[tc.busy].queue.Load().bytes.Store(1)
			}
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, make([]uint64, 65536), []uint64{42}))
			registerPrefixEndpoints(t, s, h, testEndpointID)
			if tc.busy >= 0 {
				links[tc.busy].queue.Load().bytes.Add(-1)
			}
			old := weak.Make(&s.seqSent[testPrefixStateKey][testEndpointID].value.(*attrprefix.PrefixHashSet).Prompts[0][0])
			stream := &pausedDispatchStream{frame: make(chan []byte, tc.peers), resume: make(chan struct{})}
			unblock := sync.OnceFunc(func() { close(stream.resume) })
			t.Cleanup(unblock)
			done := make(chan error, tc.peers)
			var frames [][]byte
			waitFrame := func() {
				t.Helper()
				select {
				case data := <-stream.frame:
					frames = append(frames, data)
				case <-time.After(eventually):
					t.Fatal("writer did not reach SendMsg")
				}
			}
			for i, l := range links {
				peer := l.queue.Load()
				p := takePage(t, peer)
				require.Equal(t, i != tc.busy, p.shared)
				go func() { done <- sendTestPage(s, stream, l, peer, p) }()
				if i == 0 && tc.name != "simultaneous" {
					waitFrame()
				}
			}
			for len(frames) < len(links) {
				waitFrame()
			}
			if tc.remove {
				assert.NoError(t, s.Delete(t.Context(), testPrefixStateKey, testEndpointID))
			} else {
				setHarnessPrefix(h, testEndpointID, makePrefixSet(1, []uint64{42}))
				assert.NoError(t, s.Set(t.Context(), h.spec(), testEndpointID))
			}
			runtime.GC()
			runtime.GC()
			assert.Nil(t, old.Value())
			unblock()
			for range links {
				require.NoError(t, <-done)
			}
			for _, frame := range frames[1:] {
				require.Same(t, &frames[0][0], &frame[0])
			}
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(frames[0], &req))
			require.Equal(t, [][]byte{encodePrompt(42)}, req.GetSequence().GetPages()[0].GetElements())
			for _, l := range links {
				peer := l.queue.Load()
				require.NoError(t, sendTestPage(s, &sentFrames{}, l, peer, takePage(t, peer)))
				require.Empty(t, peer.index)
				require.Zero(t, peer.bytes.Load())
			}
		})
	}
}

type pausedHeartbeatStream struct {
	grpc.ClientStream
	entered, resume chan struct{}
}

func (f *pausedHeartbeatStream) SendMsg(m any) error {
	if data, ok := m.([]byte); ok && bytes.Equal(data, v2HeartbeatFrame) {
		close(f.entered)
		select {
		case <-f.resume:
		case <-f.Context().Done():
			return f.Context().Err()
		}
	}
	return f.ClientStream.SendMsg(m)
}

func TestV2SchedulerBlockedHeartbeatReleasesInputs(t *testing.T) {
	for _, action := range []string{"trim", "delete"} {
		t.Run(action, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			l := links[0]
			l.v2Cap.Store(v2CapUnknown)
			peer := newRecordingV2Server(t, "peer", maxV2MessageBytes,
				v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
			entered, resume := make(chan struct{}), make(chan struct{})
			intercept := func(ctx context.Context, desc *grpc.StreamDesc, cc *grpc.ClientConn, method string, next grpc.Streamer, opts ...grpc.CallOption) (grpc.ClientStream, error) {
				cs, err := next(ctx, desc, cc, method, opts...)
				if err != nil {
					return nil, err
				}
				return &pausedHeartbeatStream{cs, entered, resume}, nil
			}
			conn, err := grpc.NewClient(peer.address(), grpc.WithTransportCredentials(insecure.NewCredentials()), grpc.WithStreamInterceptor(intercept))
			require.NoError(t, err)
			l.conn = conn
			ctx, cancel := context.WithCancel(t.Context())
			done := make(chan error, 1)
			go func() { done <- s.streamV2(ctx, l) }()
			t.Cleanup(func() {
				cancel()
				_ = conn.Close()
				select {
				case <-done:
				case <-time.After(eventually):
					t.Error("stream did not stop")
				}
			})
			require.Eventually(t, func() bool {
				s.outbound.mu.Lock()
				defer s.outbound.mu.Unlock()
				return l.v2Cap.Load() == v2CapSequenced && !q.opening
			}, eventually, tick)
			h := newPrefixHarness()
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, make([]uint64, 65536)))
			registerPrefixEndpoints(t, s, h, testEndpointID)
			require.Eventually(t, func() bool {
				peer.mu.Lock()
				defer peer.mu.Unlock()
				return len(peer.events) == 1
			}, eventually, tick)
			s.sendHeartbeat()
			select {
			case <-entered:
			case <-time.After(eventually):
				t.Fatal("heartbeat did not reach SendMsg")
			}
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, make([]uint64, 65536), []uint64{42}))
			registerPrefixEndpoints(t, s, h, testEndpointID)
			old := weak.Make(&s.seqSent[testPrefixStateKey][testEndpointID].value.(*attrprefix.PrefixHashSet).Prompts[0][0])
			if action == "delete" {
				require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, testEndpointID))
			} else {
				setHarnessPrefix(h, testEndpointID, makePrefixSet(1, []uint64{42}))
				registerPrefixEndpoints(t, s, h, testEndpointID)
			}
			runtime.GC()
			runtime.GC()
			assert.Nil(t, old.Value())
			assert.Empty(t, q.ready)
			close(resume)
			require.Eventually(t, func() bool {
				s.outbound.mu.Lock()
				defer s.outbound.mu.Unlock()
				return q.inFlight == nil && q.isEmpty() && q.bytes.Load() == 0 && q.deleteBytes == 0
			}, eventually, tick)
			require.Eventually(t, func() bool {
				peer.mu.Lock()
				defer peer.mu.Unlock()
				return len(peer.events) >= 3
			}, eventually, tick)
			peer.mu.Lock()
			defer peer.mu.Unlock()
			require.Len(t, peer.events, 3)
			require.Equal(t, "seq", peer.events[0].kind)
			require.Equal(t, "hb", peer.events[1].kind)
			if action == "delete" {
				require.Equal(t, []string{testEndpointID}, peer.events[2].snap.GetDeleted())
			} else {
				pages := peer.events[2].batch.GetPages()
				require.Len(t, pages, 1)
				require.Equal(t, uint64(1), pages[0].GetBase())
				require.Equal(t, uint64(1), pages[0].GetStart())
				require.Equal(t, [][]byte{encodePrompt(42)}, pages[0].GetElements())
			}
		})
	}
}

func TestV2SchedulerGrantBeforeHeartbeat(t *testing.T) {
	for _, tc := range []struct {
		name  string
		sends int
	}{
		{"success", 2},
		{"grant_failure", 0},
		{"heartbeat_failure", 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			l := links[0]
			s.sendHeartbeat()
			require.Len(t, q.ch, 1)
			frame := <-q.ch
			h := newLoads()
			for _, n := range []int64{1, 2} {
				h.set(testEndpointID, n)
				require.NoError(t, s.Set(t.Context(), h.spec(), testEndpointID))
			}
			require.Len(t, q.ready, 1)
			stream := &brokenStream{left: tc.sends}
			done := make(chan error, 1)
			go func() {
				var queued int
				_, err := s.sendQueued(stream, l, q, frame, nil, &queued)
				done <- err
			}()
			select {
			case err := <-done:
				if tc.sends < 2 {
					require.ErrorIs(t, err, io.EOF)
				} else {
					require.NoError(t, err)
				}
			case <-time.After(eventually):
				t.Fatal("heartbeat stalled with a ready grant")
			}
			require.False(t, q.hbQueued.Load())
			require.False(t, q.sendingHB)
			require.Len(t, stream.frames, tc.sends)
			if tc.sends > 0 {
				var req v2pb.SyncRequest
				require.NoError(t, proto.Unmarshal(stream.frames[0], &req))
				values := req.GetSnapshot().GetValues()
				require.Len(t, values, 1)
				require.Equal(t, encodedLoad(t, 1), values[0].GetPayload())
			}
			sink := &sentFrames{}
			if tc.sends == 2 {
				require.Equal(t, v2HeartbeatFrame, stream.frames[1])
				require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))
			} else {
				require.Empty(t, q.ready)
				require.NoError(t, syncTestLink(t, s, sink, l))
			}
			require.Len(t, sink.frames, 1)
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(sink.frames[0], &req))
			values := req.GetSnapshot().GetValues()
			require.Len(t, values, 1)
			require.Equal(t, encodedLoad(t, 2), values[0].GetPayload())
			require.Empty(t, q.index)
			require.Empty(t, q.ready)
			require.Nil(t, q.inFlight)
			require.Zero(t, q.bytes.Load())
		})
	}
}

type blockingHeartbeatStream struct {
	grpc.ClientStream
	entered chan struct{}
	resume  chan struct{}
	once    sync.Once
}

func (f *blockingHeartbeatStream) SendMsg(m any) error {
	if data, ok := m.([]byte); ok && bytes.Equal(data, v2HeartbeatFrame) {
		f.once.Do(func() { close(f.entered) })
		<-f.resume
	}
	return nil
}

func TestV2SchedulerHeartbeatFinishWakesPeerAfterRefill(t *testing.T) {
	for _, tc := range []struct {
		name              string
		elapseBeforeGrant bool
	}{
		{"elapsed_before_complete", true},
		{"elapsed_during_send", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, qA := scheduledLinks(t, 2)
			lA, lB := links[0], links[1]
			qB := lB.queue.Load()
			s.enqueueFrameToLink(lA, qA, maxV2QueuedBytes, queuedFrame{data: v2HeartbeatFrame})
			hbFrame := <-qA.ch

			s.outbound.remaining = 0
			s.outbound.refill = time.Now().Add(time.Hour)
			require.Equal(t, offerAccepted, qB.offer(&transfer{id: [2]string{"bulk", "b"}, payload: []byte{1}}, false))
			s.schedule(time.Now())
			require.Empty(t, qB.ready)

			require.Equal(t, offerAccepted, qA.offer(&transfer{id: [2]string{string(testStateKey), "a"}, priority: true, payload: encodedLoad(t, 1)}, false))
			s.schedule(time.Now())
			require.Len(t, qA.ready, 1)

			if tc.elapseBeforeGrant {
				s.outbound.refill = time.Now().Add(-time.Nanosecond)
			}
			stream := &blockingHeartbeatStream{entered: make(chan struct{}), resume: make(chan struct{})}
			done := make(chan error, 1)
			go func() {
				var queued int
				_, err := s.sendQueued(stream, lA, qA, hbFrame, nil, &queued)
				done <- err
			}()
			select {
			case <-stream.entered:
			case <-time.After(eventually):
				t.Fatal("heartbeat did not reach SendMsg")
			}

			s.outbound.mu.Lock()
			require.True(t, qA.sendingHB)
			require.Nil(t, qA.inFlight)
			require.True(t, qA.isEmpty())
			require.Empty(t, qB.ready)
			if !tc.elapseBeforeGrant {
				s.outbound.refill = time.Now().Add(-time.Nanosecond)
			}
			s.outbound.mu.Unlock()

			close(stream.resume)
			select {
			case err := <-done:
				require.NoError(t, err)
			case <-time.After(eventually):
				t.Fatal("sendQueued did not return")
			}
			require.False(t, qA.sendingHB)
			require.True(t, qA.isEmpty())
			require.Empty(t, qA.ready)

			p := takePage(t, qB)
			require.Equal(t, "bulk", p.stateKey)
			require.False(t, p.priority)
			s.complete(lB, qB, p, true, time.Now())
			require.True(t, qB.isEmpty())
			require.Zero(t, qB.bytes.Load())
		})
	}
}

type genHookedSequencedValue struct {
	fwkdl.SequencedValue
	onElementSize func(uint64)
}

func (h *genHookedSequencedValue) ElementSize(gen uint64) int {
	h.onElementSize(gen)
	return h.SequencedValue.ElementSize(gen)
}

func TestV2SchedulerIdleAppendMeasuresDeltaOnly(t *testing.T) {
	t.Run("idle_4096_elements", func(t *testing.T) {
		const baseLen = 4096
		s, links, _ := scheduledLinks(t, 7)
		h := newPrefixHarness()
		prompts := make([][]uint64, baseLen)
		for i := range prompts {
			prompts[i] = []uint64{uint64(i + 1)}
		}
		setHarnessPrefix(h, testEndpointID, makePrefixSet(0, prompts...))
		registerPrefixEndpoints(t, s, h, testEndpointID)
		now := time.Now()
		for _, l := range links {
			q := l.queue.Load()
			for len(q.ready) > 0 {
				s.complete(l, q, takePage(t, q), true, now)
				s.schedule(now)
			}
		}

		nextPrompts := append(slices.Clone(prompts), []uint64{baseLen + 1})
		callsByGen := make([]atomic.Int64, baseLen+1)
		v := &genHookedSequencedValue{
			SequencedValue: makePrefixSet(0, nextPrompts...),
			onElementSize:  func(gen uint64) { callsByGen[gen].Add(1) },
		}
		spec := h.spec()
		spec.Read = func(string) fwkdl.Cloneable { return v }
		require.NoError(t, s.Set(t.Context(), spec, testEndpointID))

		for gen := range baseLen {
			require.Equal(t, int64(1), callsByGen[gen].Load(), "gen %d must only be scanned by sequencedValueBytes", gen)
		}
		require.Equal(t, int64(2), callsByGen[baseLen].Load())
		require.Nil(t, s.seqSent[testPrefixStateKey][testEndpointID].elemSizes)

		pages := make([]*dispatch, len(links))
		for i, l := range links {
			p := takePage(t, l.queue.Load())
			require.True(t, p.shared)
			require.Equal(t, uint64(baseLen), p.jobs[0].sizeBase())
			require.Equal(t, uint64(baseLen), p.jobs[0].from)
			require.Equal(t, uint64(baseLen+1), p.jobs[0].tip)
			pages[i] = p
		}
		var expected []byte
		for i, l := range links {
			q := l.queue.Load()
			p := pages[i]
			data := encodePage(t, p)
			if expected == nil {
				expected = data
				var req v2pb.SyncRequest
				require.NoError(t, proto.Unmarshal(data, &req))
				seqPages := req.GetSequence().GetPages()
				require.Len(t, seqPages, 1)
				require.Zero(t, seqPages[0].GetBase())
				require.Equal(t, uint64(baseLen), seqPages[0].GetStart())
				require.Equal(t, [][]byte{encodePrompt(baseLen + 1)}, seqPages[0].GetElements())
			} else {
				require.Equal(t, expected, data)
			}
			s.complete(l, q, p, true, now)
		}
	})

	for _, tc := range []string{
		"in_flight",
		"sending_hb",
		"opening",
		"queued_work",
		"queued_bytes",
		"repair_pending",
		"budget_exhausted",
	} {
		t.Run("busy_"+tc, func(t *testing.T) {
			const baseLen = 16
			s, links, q0 := scheduledLinks(t, 2)
			h := newPrefixHarness()
			prompts := make([][]uint64, baseLen)
			for i := range prompts {
				prompts[i] = []uint64{uint64(i + 1)}
			}
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, prompts...))
			registerPrefixEndpoints(t, s, h, testEndpointID)
			now := time.Now()
			s.outbound.refill = now.Add(time.Hour)
			for _, l := range links {
				q := l.queue.Load()
				for len(q.ready) > 0 {
					s.complete(l, q, takePage(t, q), true, now)
					s.schedule(now)
				}
			}

			switch tc {
			case "in_flight":
				q0.inFlight = &transfer{}
			case "sending_hb":
				q0.sendingHB = true
			case "opening":
				q0.opening = true
			case "queued_work":
				require.Equal(t, offerAccepted, q0.offer(&transfer{id: [2]string{"other", "x"}, payload: []byte{1}}, false))
			case "queued_bytes":
				q0.bytes.Store(1)
			case "repair_pending":
				rt := newRepairTracker()
				rt.pending.Store(true)
				links[0].repairs.Store(rt)
			case "budget_exhausted":
				s.outbound.remaining = 0
			}

			nextPrompts := append(slices.Clone(prompts), []uint64{baseLen + 1})
			callsByGen := make([]atomic.Int64, baseLen+1)
			v := &genHookedSequencedValue{
				SequencedValue: makePrefixSet(0, nextPrompts...),
				onElementSize:  func(gen uint64) { callsByGen[gen].Add(1) },
			}
			spec := h.spec()
			spec.Read = func(string) fwkdl.Cloneable { return v }
			require.NoError(t, s.Set(t.Context(), spec, testEndpointID))

			for gen := range baseLen + 1 {
				require.Equal(t, int64(2), callsByGen[gen].Load(), "gen %d must be scanned in full window when busy", gen)
			}
			require.Len(t, s.seqSent[testPrefixStateKey][testEndpointID].elemSizes, baseLen+1)
		})
	}
}

func TestV2SchedulerIdleAppendConcurrentTrim(t *testing.T) {
	for _, tc := range []struct {
		name     string
		trimBase uint64
	}{
		{"cur_base_below_size_base", 2},
		{"cur_base_equal_size_base", 4},
		{"cur_base_above_size_base", 5},
		{"cur_base_full_trim", 6},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			l, h := links[0], newPrefixHarness()
			prompts := [][]uint64{{1}, {2}, {3}, {4}}
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, prompts...))
			registerPrefixEndpoints(t, s, h, testEndpointID)
			sink := &sentFrames{}
			require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))

			nextPrompts := [][]uint64{{1}, {2}, {3}, {4}, {5}, {6}}
			paused, resume := make(chan struct{}), make(chan struct{})
			var seen atomic.Int64
			spec := h.spec()
			spec.Read = func(string) fwkdl.Cloneable {
				return &genHookedSequencedValue{
					SequencedValue: makePrefixSet(0, nextPrompts...),
					onElementSize: func(gen uint64) {
						if gen == 4 && seen.Add(1) == 2 {
							close(paused)
							select {
							case <-resume:
							case <-t.Context().Done():
							}
						}
					},
				}
			}
			done := make(chan error, 1)
			go func() { done <- s.Set(t.Context(), spec, testEndpointID) }()
			select {
			case <-paused:
			case err := <-done:
				t.Fatalf("append finished before unlocked measurement: %v", err)
			case <-time.After(eventually):
				t.Fatal("append did not reach unlocked measurement")
			}

			trimmed := makePrefixSet(tc.trimBase, nextPrompts[tc.trimBase:]...)
			setHarnessPrefix(h, testEndpointID, trimmed)
			require.NoError(t, s.Set(t.Context(), h.spec(), testEndpointID))
			close(resume)
			require.NoError(t, <-done)

			cur := s.seqSent[testPrefixStateKey][testEndpointID]
			if tc.trimBase < 4 || tc.trimBase == 6 {
				require.Nil(t, cur.elemSizes)
			} else {
				require.Equal(t, sequenceElementSizes(trimmed, tc.trimBase, 6), cur.elemSizes)
			}

			marker := takePage(t, q)
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(encodePage(t, marker), &req))
			page := req.GetSequence().GetPages()[0]
			require.Equal(t, tc.trimBase, page.GetBase())
			require.Equal(t, uint64(6), page.GetStart())
			require.Empty(t, page.GetElements())
			require.NoError(t, sendTestPage(s, sink, l, q, marker))

			if tc.trimBase < 6 {
				delta := takePage(t, q)
				require.Equal(t, tc.trimBase, delta.entry(0).val.SequenceBase())
				require.NoError(t, proto.Unmarshal(encodePage(t, delta), &req))
				page = req.GetSequence().GetPages()[0]
				require.Equal(t, tc.trimBase, page.GetBase())
				wantStart := max(uint64(4), tc.trimBase)
				require.Equal(t, wantStart, page.GetStart())
				var wantElems [][]byte
				for gen := wantStart; gen < 6; gen++ {
					wantElems = append(wantElems, encodePrompt(gen+1))
				}
				require.Equal(t, wantElems, page.GetElements())
				require.NoError(t, sendTestPage(s, sink, l, q, delta))
			}
			require.Empty(t, q.ready)
			require.Empty(t, q.index)
			require.Zero(t, q.bytes.Load())
		})
	}
}

func TestV2SchedulerMidCallBusyFallsBackToRepair(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	l, h := links[0], newPrefixHarness()
	rt := newRepairTracker()
	l.repairs.Store(rt)
	receiver, rh := newSequenceTestSyncer(t, time.Minute, time.Second)
	registerPrefixEndpoints(t, receiver, rh, testEndpointID)
	sink := &sentFrames{}
	now := time.Now()
	deliver := func(p *dispatch) []*v2pb.RepairRange {
		t.Helper()
		require.NoError(t, sendTestPage(s, sink, l, q, p))
		var msg v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(sink.frames[len(sink.frames)-1], &msg))
		active, reqs := receiver.applySequenceBatchV2(testPrefixStateKey, "replica", "replica", msg.GetSequence().GetPages(), 1, now)
		require.True(t, active)
		return reqs
	}

	p0 := [][]uint64{{1}, {2}}
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, p0...))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	require.Empty(t, deliver(takePage(t, q)))

	paused1, resume1 := make(chan struct{}), make(chan struct{})
	var seen1 atomic.Int64
	spec1 := h.spec()
	spec1.Read = func(string) fwkdl.Cloneable {
		return &genHookedSequencedValue{
			SequencedValue: makePrefixSet(0, []uint64{1}, []uint64{2}, []uint64{3}),
			onElementSize: func(gen uint64) {
				if gen == 2 && seen1.Add(1) == 2 {
					close(paused1)
					select {
					case <-resume1:
					case <-t.Context().Done():
					}
				}
			},
		}
	}
	done1 := make(chan error, 1)
	go func() { done1 <- s.Set(t.Context(), spec1, testEndpointID) }()
	select {
	case <-paused1:
	case err := <-done1:
		t.Fatalf("append 1 finished early: %v", err)
	case <-time.After(eventually):
		t.Fatal("append 1 did not pause")
	}

	paused2, resume2 := make(chan struct{}), make(chan struct{})
	var seen2 atomic.Int64
	var calls2 [4]atomic.Int64
	spec2 := h.spec()
	spec2.Read = func(string) fwkdl.Cloneable {
		return &genHookedSequencedValue{
			SequencedValue: makePrefixSet(0, []uint64{1}, []uint64{2}, []uint64{3}, []uint64{4}),
			onElementSize: func(gen uint64) {
				calls2[gen].Add(1)
				if gen == 3 && seen2.Add(1) == 2 {
					close(paused2)
					select {
					case <-resume2:
					case <-t.Context().Done():
					}
				}
			},
		}
	}
	done2 := make(chan error, 1)
	go func() { done2 <- s.Set(t.Context(), spec2, testEndpointID) }()
	select {
	case <-paused2:
	case err := <-done2:
		t.Fatalf("append 2 finished early: %v", err)
	case <-time.After(eventually):
		t.Fatal("append 2 did not pause")
	}

	require.NoError(t, s.Set(t.Context(), newLoads().spec(), "busy"))
	blocking := takePage(t, q)
	close(resume1)
	require.NoError(t, <-done1)
	close(resume2)
	require.NoError(t, <-done2)
	require.Nil(t, s.seqSent[testPrefixStateKey][testEndpointID].elemSizes)

	require.NoError(t, sendTestPage(s, sink, l, q, blocking))
	reqs := deliver(takePage(t, q))
	require.Len(t, reqs, 1)
	require.Equal(t, uint64(2), reqs[0].GetFrom())

	rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: reqs}, now)
	for i := range calls2 {
		calls2[i].Store(0)
	}
	s.promoteRepairs(l, q, rt, now)
	for i := range calls2 {
		require.Equal(t, int64(1), calls2[i].Load(), "lookupSequencedWindow must measure gen %d", i)
	}
	require.Len(t, s.seqSent[testPrefixStateKey][testEndpointID].elemSizes, 4)

	s.schedule(now)
	for i := 0; i < 4 && len(q.ready) > 0; i++ {
		deliver(takePage(t, q))
		s.schedule(now)
	}
	rv := receiver.received[testPrefixStateKey][testEndpointID].byReplica["replica"]
	require.Equal(t, uint64(4), rv.value.(fwkdl.SequencedValue).SequenceTip())
	require.Zero(t, rv.seq.want)
	require.False(t, rt.pending.Load())

	_, ok := s.lookupSequencedWindow(testPrefixStateKey, testEndpointID)
	require.True(t, ok)
	for i := range calls2 {
		require.Equal(t, int64(1), calls2[i].Load(), "cached elemSizes must avoid remeasuring gen %d", i)
	}
}

func TestV2SchedulerOfferBatchRebindReleasesSupersededWindow(t *testing.T) {
	s, links, q := scheduledLinks(t, 1)
	l, h := links[0], newPrefixHarness()
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{1}, []uint64{2}))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	sink := &sentFrames{}
	require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))

	enqueueLargeAppend := func() (*dispatch, weak.Pointer[uint64]) {
		paused, resume := make(chan struct{}), make(chan struct{})
		var seen atomic.Int64
		spec := h.spec()
		spec.Read = func(string) fwkdl.Cloneable {
			return &genHookedSequencedValue{
				SequencedValue: makePrefixSet(0, make([]uint64, 65536), []uint64{1}, []uint64{42}),
				onElementSize: func(gen uint64) {
					if gen == 2 && seen.Add(1) == 2 {
						close(paused)
						select {
						case <-resume:
						case <-t.Context().Done():
						}
					}
				},
			}
		}
		done := make(chan error, 1)
		go func() { done <- s.Set(t.Context(), spec, testEndpointID) }()
		select {
		case <-paused:
		case err := <-done:
			t.Fatalf("append finished early: %v", err)
		case <-time.After(eventually):
			t.Fatal("append did not pause")
		}
		require.NoError(t, s.Set(t.Context(), newLoads().spec(), "busy"))
		blocked := takePage(t, q)
		close(resume)
		require.NoError(t, <-done)
		old := weak.Make(&s.seqSent[testPrefixStateKey][testEndpointID].value.(*genHookedSequencedValue).SequencedValue.(*attrprefix.PrefixHashSet).Prompts[0][0])
		return blocked, old
	}

	blocked, old := enqueueLargeAppend()
	require.Equal(t, uint64(2), q.next().sizeBase())
	require.NotNil(t, q.next().val)

	setHarnessPrefix(h, testEndpointID, makePrefixSet(1, []uint64{1}, []uint64{42}))
	registerPrefixEndpoints(t, s, h, testEndpointID)

	pending := q.next()
	require.Equal(t, uint64(1), pending.val.SequenceBase())
	require.Equal(t, uint64(2), pending.sizeBase())
	require.Len(t, pending.elemSizes, 1)

	runtime.GC()
	runtime.GC()
	require.Nil(t, old.Value())

	require.NoError(t, sendTestPage(s, sink, l, q, blocked))
	p := takePage(t, q)
	var req v2pb.SyncRequest
	require.NoError(t, proto.Unmarshal(encodePage(t, p), &req))
	page := req.GetSequence().GetPages()[0]
	require.Equal(t, uint64(1), page.GetBase())
	require.Equal(t, uint64(2), page.GetStart())
	require.Equal(t, [][]byte{encodePrompt(42)}, page.GetElements())
	require.NoError(t, sendTestPage(s, sink, l, q, p))
	require.Empty(t, q.index)
	require.Zero(t, q.bytes.Load())
}

func TestV2DispatchMarshalMatchesProto(t *testing.T) {
	v1 := makePrefixSet(1, []uint64{10, 20}, []uint64{})
	v2 := makePrefixSet(0, []uint64{30})
	tests := []struct {
		name string
		d    *dispatch
		want *v2pb.SyncRequest
	}{
		{
			name: "sequence_single_page_repair",
			d: &dispatch{
				stateKey: "approx-prefix:test",
				kind:     transferRepair,
				items: []dispatchItem{{
					endpointID: "pool/ep-001",
					epoch:      3,
					base:       1,
					from:       1,
					end:        3,
					val:        v1,
					payload:    v1.ElementSize(1) + v1.ElementSize(2),
				}},
			},
			want: &v2pb.SyncRequest{Body: &v2pb.SyncRequest_Sequence{Sequence: &v2pb.SequenceBatch{
				StateKey: "approx-prefix:test",
				Pages: []*v2pb.SequencePage{{
					EndpointId: "pool/ep-001",
					Epoch:      3,
					Base:       1,
					Start:      1,
					Elements:   [][]byte{encodePrompt(10, 20), {}},
				}},
			}}},
		},
		{
			name: "sequence_multi_page_marker_and_delta",
			d: &dispatch{
				stateKey: "approx-prefix:test",
				kind:     transferSequence,
				items: []dispatchItem{
					{endpointID: "ep-marker", epoch: 1, base: 0, from: 2, end: 2},
					{endpointID: "ep-delta", epoch: 2, base: 0, from: 0, end: 1, val: v2, payload: v2.ElementSize(0)},
				},
			},
			want: &v2pb.SyncRequest{Body: &v2pb.SyncRequest_Sequence{Sequence: &v2pb.SequenceBatch{
				StateKey: "approx-prefix:test",
				Pages: []*v2pb.SequencePage{
					{EndpointId: "ep-marker", Epoch: 1, Base: 0, Start: 2},
					{EndpointId: "ep-delta", Epoch: 2, Base: 0, Start: 0, Elements: [][]byte{encodePrompt(30)}},
				},
			}}},
		},
		{
			name: "sequence_zero_fields_empty_element",
			d: &dispatch{
				kind:  transferSequence,
				items: []dispatchItem{{from: 0, end: 1, val: makePrefixSet(0, []uint64{})}},
			},
			want: &v2pb.SyncRequest{Body: &v2pb.SyncRequest_Sequence{Sequence: &v2pb.SequenceBatch{
				Pages: []*v2pb.SequencePage{{Elements: [][]byte{{}}}},
			}}},
		},
		{
			name: "snapshot_values_with_empty_payload",
			d: &dispatch{
				stateKey: "inflight:default",
				kind:     transferSnapshot,
				items: []dispatchItem{
					{endpointID: "ep-1", data: []byte{1, 2, 3}},
					{endpointID: "ep-empty"},
				},
			},
			want: &v2pb.SyncRequest{Body: &v2pb.SyncRequest_Snapshot{Snapshot: &v2pb.SnapshotBatch{
				StateKey: "inflight:default",
				Values: []*v2pb.EndpointValue{
					{EndpointId: "ep-1", Payload: []byte{1, 2, 3}},
					{EndpointId: "ep-empty"},
				},
			}}},
		},
		{
			name: "snapshot_deletes",
			d: &dispatch{
				stateKey: "inflight:default",
				kind:     transferSnapshot,
				isDelete: true,
				delBatch: &deleteBatch{ids: []string{"ep-a", "", "ep-b"}},
				delFrom:  0,
				delTo:    3,
			},
			want: &v2pb.SyncRequest{Body: &v2pb.SyncRequest_Snapshot{Snapshot: &v2pb.SnapshotBatch{
				StateKey: "inflight:default",
				Deleted:  []string{"ep-a", "", "ep-b"},
			}}},
		},
	}

	var slab []byte
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			wantBytes, err := proto.Marshal(tc.want)
			require.NoError(t, err)
			var gotBytes []byte
			gotBytes, slab, err = tc.d.marshal(slab)
			require.NoError(t, err)
			require.Equal(t, wantBytes, gotBytes)
		})
	}

	invalidCases := []struct {
		name string
		d    *dispatch
	}{
		{name: "invalid_state_key", d: &dispatch{stateKey: string([]byte{0xff}), kind: transferSnapshot, items: []dispatchItem{{endpointID: "ep"}}}},
		{name: "invalid_snapshot_endpoint", d: &dispatch{stateKey: "k", kind: transferSnapshot, items: []dispatchItem{{endpointID: string([]byte{0xff})}}}},
		{name: "invalid_delete_endpoint", d: &dispatch{stateKey: "k", kind: transferSnapshot, isDelete: true, delBatch: &deleteBatch{ids: []string{string([]byte{0xff})}}, delTo: 1}},
		{name: "invalid_sequence_endpoint", d: &dispatch{stateKey: "k", kind: transferSequence, items: []dispatchItem{{endpointID: string([]byte{0xff})}}}},
	}
	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			var err error
			_, slab, err = tc.d.marshal(slab)
			require.ErrorIs(t, err, proto.Error)
		})
	}

	seqDispatch := tests[0].d
	snapDispatch := tests[3].d
	warmSlab := make([]byte, 0, 1024)
	seqAllocs := testing.AllocsPerRun(50, func() {
		var err error
		_, warmSlab, err = seqDispatch.marshal(warmSlab)
		if err != nil {
			t.Fatal(err)
		}
	})
	require.Equal(t, float64(1), seqAllocs)
	snapAllocs := testing.AllocsPerRun(50, func() {
		var err error
		_, warmSlab, err = snapDispatch.marshal(warmSlab)
		if err != nil {
			t.Fatal(err)
		}
	})
	require.Equal(t, float64(1), snapAllocs)
}

func TestV2RecoveryPerPageAllocations(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	prompts := make([][]uint64, 16)
	for i := range prompts {
		prompts[i] = make([]uint64, 2000)
	}
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, prompts...))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	l, rt := newSenderTestLink(v2CapSequenced, maxV2MessageBytes), newRepairTracker()
	l.repairs.Store(rt)
	s.linkList.Store(&[]*peerLink{l})
	q := l.queue.Load()
	now := time.Now()
	rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1}}}, now)
	s.promoteRepairs(l, q, rt, now)
	s.schedule(now)
	first := takePage(t, q)
	s.complete(l, q, first, true, now)

	promoteAllocs := testing.AllocsPerRun(20, func() {
		s.promoteRepairs(l, q, rt, now)
	})
	require.Zero(t, promoteAllocs)

	out := &outboundScheduler{remaining: defaultBulkAllowance}
	warmSlab := make([]byte, 0, seqTargetPageBytes)
	pageEncodeAllocs := testing.AllocsPerRun(20, func() {
		p := q.page(q.repair, maxV2MessageBytes, out)
		if p == nil {
			t.Fatal("expected repair page")
		}
		var err error
		_, warmSlab, err = p.encode(warmSlab)
		if err != nil {
			t.Fatal(err)
		}
	})
	require.LessOrEqual(t, pageEncodeAllocs, float64(2))

	aggSyncer, _ := newSequenceTestSyncer(t, time.Minute, time.Second)
	ck := aggSyncer.cacheKey(testStateKey, testEndpointID)
	aggSyncer.ensureCacheEntry(ck)
	aggSyncer.recvMu.Lock()
	defer aggSyncer.recvMu.Unlock()
	aggSyncer.specs[testStateKey] = &keySpec{aggregate: func(values []any) any { return values[0] }, ttl: time.Minute}
	aggSyncer.received[testStateKey] = map[string]receivedEndpoint{
		testEndpointID: {byReplica: map[string]*receivedValue{"r1": {value: "v1"}}},
	}
	singleAllocs := testing.AllocsPerRun(50, func() {
		aggSyncer.refreshAggregateLocked(testStateKey, testEndpointID)
	})
	require.LessOrEqual(t, singleAllocs, float64(1))

	aggSyncer.received[testStateKey][testEndpointID].byReplica["r2"] = &receivedValue{value: "v2"}
	multiAllocs := testing.AllocsPerRun(50, func() {
		aggSyncer.refreshAggregateLocked(testStateKey, testEndpointID)
	})
	require.LessOrEqual(t, multiAllocs, float64(1))
}

func v2EndpointEntrySize(ev *v2pb.EndpointValue) int {
	return protowire.SizeTag(2) + protowire.SizeBytes(proto.Size(ev))
}

func TestV2QueuedMarkerRejectionReleasesPayload(t *testing.T) {
	for _, mode := range []string{"success", "trim", "bad_utf8"} {
		t.Run(mode, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
			a, b := "a", "b"
			if mode == "trim" {
				a = strings.Repeat("a", 65508)
			}
			ids := []string{a, b}
			if mode == "bad_utf8" {
				ids = []string{a, "\xff", b}
			}
			big := make([]uint64, fwkdl.MaxSequencedElementBytes/8)
			if mode == "bad_utf8" {
				setHarnessPrefix(h, a, makePrefixSet(0, []uint64{1}, big))
			} else {
				setHarnessPrefix(h, a, makePrefixSet(0, []uint64{1}))
			}
			registerPrefixEndpoints(t, s, h, ids...)
			l := newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
			s.linkList.Store(&[]*peerLink{l})
			q := l.queue.Load()
			s.outbound.refill = time.Now().Add(time.Hour)
			s.enqueueSequenceMarkersTo(l, q)
			s.outbound.mu.Lock()
			ordered := make([]*transfer, len(ids))
			for i, id := range ids {
				k := transferKey{id: s.cacheKey(testPrefixStateKey, id)}
				ordered[i] = q.at(q.index[k])
				q.index[k] = queueSlot{lane: &q.bulk, idx: i}
			}
			copy(q.bulk.entries, ordered)
			clear(ordered)
			s.outbound.mu.Unlock()

			if mode == "bad_utf8" {
				setHarnessPrefix(h, a, makePrefixSet(0, []uint64{1}, big, []uint64{2}))
			} else {
				setHarnessPrefix(h, a, makePrefixSet(0, []uint64{1}, big))
			}
			registerPrefixEndpoints(t, s, h, a)
			if mode == "trim" {
				require.Equal(t, maxV2MessageBytes, q.next().needed)
				setHarnessPrefix(h, a, makePrefixSet(1, big))
				registerPrefixEndpoints(t, s, h, a)
			}
			win := s.seqSent[testPrefixStateKey][a]
			old := weak.Make(&win.value.(*attrprefix.PrefixHashSet).Prompts[1-win.base][0])
			setHarnessPrefix(h, a, nil)
			s.schedule(s.outbound.refill)
			sink := &sentFrames{}
			switch mode {
			case "bad_utf8":
				for i := range 2 {
					p := takePage(t, q)
					require.Equal(t, ids[i], p.primary.id[1])
					require.NoError(t, sendTestPage(s, sink, l, q, p))
				}
				require.Empty(t, sink.frames)
			case "success":
				require.NoError(t, sendTestPage(s, sink, l, q, takePage(t, q)))
				require.Len(t, sink.frames, 1)
			}
			require.Len(t, q.index, 1)
			hold := takePage(t, q)
			require.Equal(t, b, hold.primary.id[1])
			_, _, err := hold.encode(nil)
			require.NoError(t, err)
			require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, a))
			runtime.GC()
			runtime.GC()
			require.Nil(t, old.Value(), "discarded payload remained reachable while sibling marker stayed in flight")
			s.complete(l, q, hold, true, time.Now())
			runtime.GC()
			runtime.GC()
			require.Nil(t, old.Value(), "payload must be collectible after sibling marker completes")
			runtime.KeepAlive(s)
		})
	}
}
