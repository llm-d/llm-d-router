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
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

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
		vSmall, okSmall := b.syncer.cache.Load(b.syncer.cacheKey(blobKey, smallID))
		vBig, okBig := b.syncer.cache.Load(b.syncer.cacheKey(blobKey, oneMiBID))
		_, v1Small := v1Peer.rawValue(blobKey, smallID)
		return okSmall && vSmall.(*aggregateCacheEntry).peers == 1 &&
			okBig && vBig.(*aggregateCacheEntry).peers == 1 &&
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
	a := newV2Replica(t, "a", "127.0.0.1:0")
	link := &peerLink{}
	q := link.setProtocol(linkProtocolV2)
	a.syncer.linkList.Store(&[]*peerLink{link})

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
		require.NoError(t, packAndEnqueueSnapshotsV2(key, values, limit, failures, func(frame []byte) error {
			a.syncer.enqueueV2(frame)
			return nil
		}))
		require.Empty(t, failures)

		gotEndpoints := map[string]int{}
		for len(q.ch) > 0 {
			frame := (<-q.ch).data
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
		q.bytes.Store(0)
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
	a := newV2Replica(t, "a", "127.0.0.1:0")
	link := &peerLink{}
	q := link.setProtocol(linkProtocolV2)
	link.v2MaxFrame.Store(maxV2MessageBytes)
	a.syncer.linkList.Store(&[]*peerLink{link})
	a.loads.set(deleted, 1)
	a.loads.set(recreated, 2)
	require.Empty(t, a.syncer.SetBatch(t.Context(), a.loads.spec(), []string{deleted, recreated}, time.Second))
	require.NoError(t, a.syncer.Delete(t.Context(), testStateKey, deleted))
	require.NoError(t, a.syncer.Delete(t.Context(), testStateKey, recreated))
	a.loads.set(recreated, 3)
	require.Empty(t, a.syncer.SetBatch(t.Context(), a.loads.spec(), []string{recreated}, time.Second))

	stream := &sentFrames{}
	require.NoError(t, a.syncer.syncLink(stream, link))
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
