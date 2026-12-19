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

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

func newV2Replica(t testing.TB, name, listenAddress string, stateTTL, refreshInterval time.Duration) *replica {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	syncer := newP2PSyncer(ctx, "p2p", name, listenAddress, "", stateTTL, refreshInterval)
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
	a := newV2Replica(t, "a", "127.0.0.1:0", 400*time.Millisecond, 50*time.Millisecond)
	b := newV2Replica(t, "b", "127.0.0.1:0", 400*time.Millisecond, 50*time.Millisecond)
	mesh(a, b)

	a.loads.set(testEndpointID, 4)
	b.loads.set(testEndpointID, 2)
	publishUntil(t, func() bool {
		return a.requests(testEndpointID) == 6 && b.requests(testEndpointID) == 6
	}, a, b)

	linkAB := a.link("b")
	require.NotNil(t, linkAB)
	assert.Equal(t, linkProtocolV2, linkAB.protocol.Load(), "v2 peers must negotiate v2")

	require.NoError(t, a.syncer.Delete(t.Context(), testStateKey, testEndpointID))
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 2 }, eventually, tick)

	// Heartbeats keep peer liveness on b after a stops publishing values.
	a.syncer.sendHeartbeat()
	require.Eventually(t, func() bool {
		b.syncer.recvMu.Lock()
		defer b.syncer.recvMu.Unlock()
		_, ok := b.syncer.peers[a.syncer.replicaID]
		return ok
	}, eventually, tick)
}

func TestV2FallsBackToV1OnlyOnUnimplemented(t *testing.T) {
	v1Peer := newV1OnlyPeer(t, "127.0.0.1:0")
	a := newV2Replica(t, "a", "127.0.0.1:0", 30*time.Second, 10*time.Second)
	a.peers.set(peerOf("v1peer", v1Peer.address()))

	a.loads.set(testEndpointID, 7)
	publishUntil(t, func() bool { return v1Peer.requests() == 7 }, a)

	link := a.link("v1peer")
	require.NotNil(t, link)
	assert.Equal(t, linkProtocolV1, link.protocol.Load(), "v1-only peer must trigger explicit v1 fallback")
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
	b := newV2Replica(t, "b", "127.0.0.1:0", 30*time.Second, 10*time.Second)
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

	a := newV2Replica(t, "a", "127.0.0.1:0", 30*time.Second, 10*time.Second)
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
	assert.Equal(t, linkProtocolV2, link.protocol.Load())
}

func TestV2UpgradeAndRollbackAcrossRestart(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0", 30*time.Second, 10*time.Second)

	// Start peer on v1 only; a negotiates fallback to v1.
	v1Peer := newV1OnlyPeer(t, "127.0.0.1:0")
	addr := v1Peer.address()
	a.peers.set(peerOf("peer", addr))
	a.loads.set(testEndpointID, 3)
	publishUntil(t, func() bool { return v1Peer.requests() == 3 }, a)
	require.Equal(t, linkProtocolV1, a.link("peer").protocol.Load())

	// Upgrade peer on the same address to a v2-capable replica; a promotes to v2.
	v1Peer.close()
	upgraded := newV2Replica(t, "peer", addr, 30*time.Second, 10*time.Second)
	a.loads.set(testEndpointID, 5)
	require.Eventually(t, func() bool {
		upgraded.publish(t)
		a.publish(t)
		return upgraded.requests(testEndpointID) == 5 && a.link("peer").protocol.Load() == linkProtocolV2
	}, 5*time.Second, tick)

	// Roll peer back to v1-only on the same address; a falls back to v1 cleanly.
	upgraded.syncer.close()
	rolledBack := newV1OnlyPeer(t, addr)
	a.loads.set(testEndpointID, 7)
	require.Eventually(t, func() bool {
		a.publish(t)
		return rolledBack.requests() == 7 && a.link("peer").protocol.Load() == linkProtocolV1
	}, 5*time.Second, tick)
}

func TestMixedRolloutOversizedV1ValueStillReachesV2Peer(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0", 30*time.Second, 10*time.Second)
	b := newV2Replica(t, "b", "127.0.0.1:0", 30*time.Second, 10*time.Second)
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
			linkB != nil && linkB.protocol.Load() == linkProtocolV2 &&
			linkV1 != nil && linkV1.protocol.Load() == linkProtocolV1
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
}

func TestSupersededStreamMessagesAreDiscarded(t *testing.T) {
	const peerReplica = "peer-same-replica-id"
	b := newV2Replica(t, "b", "127.0.0.1:0", 30*time.Second, 10*time.Second)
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

	// Late message on superseded v1 stream 1 must be ignored. Closing the send
	// side and waiting for EOF ensures b has processed the frame before asserting.
	require.NoError(t, s1.SendMsg(encodeV1(99)))
	require.NoError(t, s1.CloseSend())
	_ = s1.RecvMsg(new([]byte))
	assert.Equal(t, int64(2), b.requests(testEndpointID), "superseded v1 stream must not overwrite v2 state")

	// Stream 3 (v1, rollback) supersedes v2 stream 2 and delivers 4.
	conn3 := dial()
	s3, err := conn3.NewStream(t.Context(), &publishStream, publishMethod, grpc.CallContentSubtype(P2PSyncerType))
	require.NoError(t, err)
	require.NoError(t, s3.SendMsg(encodeV1(4)))
	require.Eventually(t, func() bool { return b.requests(testEndpointID) == 4 }, eventually, tick)

	// Late message on superseded v2 stream 2 must be ignored.
	sendV2(88)
	require.NoError(t, s2.CloseSend())
	_, _ = s2.Recv()
	assert.Equal(t, int64(4), b.requests(testEndpointID), "superseded v2 stream must not overwrite rolled-back v1 state")
}

func TestV2HandshakeRejectsMalformedAndUnsupportedHello(t *testing.T) {
	b := newV2Replica(t, "b", "127.0.0.1:0", 30*time.Second, 10*time.Second)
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
	a := newV2Replica(t, "a", "127.0.0.1:0", 30*time.Second, 10*time.Second)
	link := &peerLink{v2Queue: make(chan *v2pb.SyncRequest, sendQueueLimit)}
	link.protocol.Store(linkProtocolV2)
	a.syncer.linkList.Store(&[]*peerLink{link})

	req := &v2pb.SyncRequest{
		Body: &v2pb.SyncRequest_Snapshot{
			Snapshot: &v2pb.SnapshotBatch{
				StateKey: string(testStateKey),
				Values:   []*v2pb.EndpointValue{{EndpointId: testEndpointID, Payload: make([]byte, maxMessageBytes)}},
			},
		},
	}
	frameSize := int64(len(req.GetSnapshot().GetValues()[0].GetPayload()))
	for range maxV2QueuedBytes/maxMessageBytes + 2 {
		a.syncer.enqueueV2(req, frameSize)
	}
	assert.LessOrEqual(t, link.v2QueuedBytes.Load(), int64(maxV2QueuedBytes))
	assert.Equal(t, int(maxV2QueuedBytes/frameSize), len(link.v2Queue))

	// A v2 frame larger than maxV2MessageBytes ends only its own stream.
	b := newV2Replica(t, "b", "127.0.0.1:0", 30*time.Second, 10*time.Second)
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
