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
	"fmt"
	"math/rand/v2"
	"net"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

type trackedPrefix struct {
	*attrprefix.PrefixHashSet
	gobEncodes *atomic.Int64
}

func (p *trackedPrefix) Clone() fwkdl.Cloneable {
	return &trackedPrefix{
		PrefixHashSet: p.PrefixHashSet.Clone().(*attrprefix.PrefixHashSet),
		gobEncodes:    p.gobEncodes,
	}
}

func (p *trackedPrefix) GobEncode() ([]byte, error) {
	if p.gobEncodes != nil {
		p.gobEncodes.Add(1)
	}
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(p.PrefixHashSet); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func (p *trackedPrefix) GobDecode(data []byte) error {
	var set attrprefix.PrefixHashSet
	if err := gob.NewDecoder(bytes.NewReader(data)).Decode(&set); err != nil {
		return err
	}
	p.PrefixHashSet = &set
	return nil
}

func makePrefixSet(base uint64, prompts ...[]uint64) *attrprefix.PrefixHashSet {
	set := &attrprefix.PrefixHashSet{Base: base}
	for _, p := range prompts {
		set.AppendContent(p)
	}
	return set
}

func trackedPrefixSpec(h *prefixHarness, gobEncodes *atomic.Int64, onRead func()) fwkdl.CrossReplicaSpec {
	base := h.spec()
	return fwkdl.CrossReplicaSpec{
		StateKey: base.StateKey,
		Read: func(endpointID string) fwkdl.Cloneable {
			if onRead != nil {
				onRead()
			}
			h.mu.Lock()
			v := h.local[endpointID]
			var cp *attrprefix.PrefixHashSet
			if v != nil {
				cp = v.Clone().(*attrprefix.PrefixHashSet)
			} else {
				cp = &attrprefix.PrefixHashSet{}
			}
			h.mu.Unlock()
			return &trackedPrefix{PrefixHashSet: cp, gobEncodes: gobEncodes}
		},
		Aggregate: base.Aggregate,
	}
}

func setHarnessPrefix(h *prefixHarness, endpointID string, set *attrprefix.PrefixHashSet) {
	h.mu.Lock()
	h.local[endpointID] = set
	h.mu.Unlock()
}

type recordedEvent struct {
	stream int
	kind   string
	batch  *v2pb.SequenceBatch
	snap   *v2pb.SnapshotBatch
}

type recordingV2Server struct {
	v2pb.UnimplementedPeerSyncServer

	mu          sync.Mutex
	maxFrame    uint32
	caps        []v2pb.Capability
	replicaID   string
	streamCount int
	hellos      []*v2pb.Hello
	seqBatches  []*v2pb.SequenceBatch
	snapshots   []*v2pb.SnapshotBatch
	events      []recordedEvent
	dropCh      chan struct{}
	repairCh    chan *v2pb.RepairRequest
	blockAfter  int
	releaseRecv chan struct{}
	recvCount   int

	listener net.Listener
	server   *grpc.Server
}

func newRecordingV2Server(t testing.TB, replicaID string, maxFrame uint32, caps ...v2pb.Capability) *recordingV2Server {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	rec := &recordingV2Server{
		maxFrame:    maxFrame,
		caps:        append([]v2pb.Capability(nil), caps...),
		replicaID:   replicaID,
		dropCh:      make(chan struct{}),
		repairCh:    make(chan *v2pb.RepairRequest, 64),
		releaseRecv: make(chan struct{}),
		listener:    listener,
	}
	recvLimit := int(maxFrame)
	if recvLimit == 0 || recvLimit > maxV2MessageBytes {
		recvLimit = maxV2MessageBytes
	}
	rec.server = grpc.NewServer(grpc.MaxRecvMsgSize(recvLimit))
	v2pb.RegisterPeerSyncServer(rec.server, rec)
	go func() { _ = rec.server.Serve(listener) }()
	t.Cleanup(func() {
		rec.unblock()
		rec.server.Stop()
	})
	return rec
}

func (r *recordingV2Server) address() string { return r.listener.Addr().String() }

func (r *recordingV2Server) setMode(maxFrame uint32, caps ...v2pb.Capability) {
	r.mu.Lock()
	r.maxFrame = maxFrame
	r.caps = append([]v2pb.Capability(nil), caps...)
	r.mu.Unlock()
}

func (r *recordingV2Server) dropCurrentStream() {
	r.mu.Lock()
	close(r.dropCh)
	r.dropCh = make(chan struct{})
	r.mu.Unlock()
}

func (r *recordingV2Server) unblock() {
	r.mu.Lock()
	select {
	case <-r.releaseRecv:
	default:
		close(r.releaseRecv)
	}
	r.mu.Unlock()
}

func (r *recordingV2Server) sendRepair(req *v2pb.RepairRequest) {
	r.repairCh <- req
}

func (r *recordingV2Server) Sync(stream grpc.BidiStreamingServer[v2pb.SyncRequest, v2pb.SyncResponse]) error {
	req, err := stream.Recv()
	if err != nil {
		return err
	}
	hello := req.GetHello()
	if hello == nil {
		return status.Error(codes.InvalidArgument, "missing hello")
	}
	r.mu.Lock()
	r.streamCount++
	streamID := r.streamCount
	r.hellos = append(r.hellos, proto.CloneOf(hello))
	maxFrame := r.maxFrame
	caps := append([]v2pb.Capability(nil), r.caps...)
	dropCh := r.dropCh
	r.mu.Unlock()

	if err := stream.Send(&v2pb.SyncResponse{
		Body: &v2pb.SyncResponse_HelloAck{
			HelloAck: &v2pb.HelloAck{
				ReplicaId:     r.replicaID,
				PodName:       r.replicaID,
				MaxFrameBytes: maxFrame,
				Capabilities:  caps,
			},
		},
	}); err != nil {
		return err
	}

	done := make(chan struct{})
	defer close(done)
	sendErr := make(chan error, 1)
	go func() {
		for {
			select {
			case <-done:
				return
			case <-stream.Context().Done():
				return
			case repair := <-r.repairCh:
				if err := stream.Send(&v2pb.SyncResponse{
					Body: &v2pb.SyncResponse_Repair{Repair: repair},
				}); err != nil {
					sendErr <- err
					return
				}
			}
		}
	}()

	type recvItem struct {
		req *v2pb.SyncRequest
		err error
	}
	recvCh := make(chan recvItem, 1)
	go func() {
		for {
			r.mu.Lock()
			blockAfter := r.blockAfter
			recvCount := r.recvCount
			release := r.releaseRecv
			r.mu.Unlock()
			if blockAfter > 0 && recvCount >= blockAfter {
				select {
				case <-release:
				case <-done:
					return
				}
			}
			msg, rerr := stream.Recv()
			if rerr == nil {
				r.mu.Lock()
				r.recvCount++
				r.mu.Unlock()
			}
			select {
			case recvCh <- recvItem{req: msg, err: rerr}:
			case <-done:
				return
			}
			if rerr != nil {
				return
			}
		}
	}()

	for {
		select {
		case <-dropCh:
			return status.Error(codes.Unavailable, "dropped by test")
		case err := <-sendErr:
			return err
		case item := <-recvCh:
			if item.err != nil {
				return nil
			}
			r.mu.Lock()
			switch body := item.req.GetBody().(type) {
			case *v2pb.SyncRequest_Sequence:
				cloned := proto.CloneOf(body.Sequence)
				r.seqBatches = append(r.seqBatches, cloned)
				r.events = append(r.events, recordedEvent{stream: streamID, kind: "seq", batch: cloned})
			case *v2pb.SyncRequest_Snapshot:
				cloned := proto.CloneOf(body.Snapshot)
				r.snapshots = append(r.snapshots, cloned)
				r.events = append(r.events, recordedEvent{stream: streamID, kind: "snap", snap: cloned})
			case *v2pb.SyncRequest_Heartbeat:
				r.events = append(r.events, recordedEvent{stream: streamID, kind: "hb"})
			}
			r.mu.Unlock()
		}
	}
}

func newV2ReplicaWithTimers(t testing.TB, name string, ttl, refresh time.Duration) *replica {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	syncer := newP2PSyncer(ctx, "p2p", name, "127.0.0.1:0", "", ttl, refresh)
	syncer.protocolVersion = protocolVersionV2
	require.NoError(t, syncer.Start(ctx))
	r := &replica{name: name, syncer: syncer, loads: newLoads(), peers: &staticPeers{}, cancel: cancel}
	syncer.SetPeerSource(r.peers)
	t.Cleanup(cancel)
	return r
}

func waitLinkCap(t testing.TB, r *replica, peer string, want int32) {
	t.Helper()
	require.Eventually(t, func() bool {
		l := r.link(peer)
		return l != nil && l.downSince.Load() == 0 && l.v2Cap.Load() == want
	}, eventually, tick)
}

func TestV2SequenceSenderUnchangedSendsMarkersOnly(t *testing.T) {
	srv := newRecordingV2Server(t, "peer-b2", uint32(maxV2MessageBytes),
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	a := newV2ReplicaWithTimers(t, "a", 2*time.Second, 30*time.Millisecond)
	a.peers.set(peerOf("peer-b2", srv.address()))
	waitLinkCap(t, a, "peer-b2", v2CapSequenced)

	srv.mu.Lock()
	require.NotEmpty(t, srv.hellos)
	assert.True(t, hasV2Capability(srv.hellos[0].GetCapabilities(), v2pb.Capability_CAPABILITY_SEQUENCED))
	srv.mu.Unlock()

	h := newPrefixHarness()
	var gobEncodes atomic.Int64
	spec := trackedPrefixSpec(h, &gobEncodes, func() {
		if assert.True(t, a.syncer.sendMu.TryLock(), "sendMu held during Read") {
			a.syncer.sendMu.Unlock()
		}
		if assert.True(t, a.syncer.recvMu.TryLock(), "recvMu held during Read") {
			a.syncer.recvMu.Unlock()
		}
	})
	setHarnessPrefix(h, "ns/ep1", makePrefixSet(0, []uint64{1, 2}, []uint64{3}))
	setHarnessPrefix(h, "ns/ep2", makePrefixSet(0, []uint64{4}, []uint64{5}))

	require.Empty(t, a.syncer.SetBatch(t.Context(), spec, []string{"ns/ep1", "ns/ep2"}, time.Second))
	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.seqBatches) >= 1
	}, eventually, tick)

	srv.mu.Lock()
	require.Len(t, srv.seqBatches, 1, "both endpoints must pack into one SequenceBatch frame")
	require.Len(t, srv.seqBatches[0].GetPages(), 2)
	srv.mu.Unlock()

	// Publish unchanged windows across multiple refresh intervals.
	require.Eventually(t, func() bool {
		require.Empty(t, a.syncer.SetBatch(t.Context(), spec, []string{"ns/ep1", "ns/ep2"}, time.Second))
		srv.mu.Lock()
		defer srv.mu.Unlock()
		markers := 0
		for _, b := range srv.seqBatches[1:] {
			for _, p := range b.GetPages() {
				if len(p.GetElements()) == 0 {
					markers++
				}
			}
		}
		return markers >= 4
	}, eventually, 10*time.Millisecond)

	srv.mu.Lock()
	for _, b := range srv.seqBatches[1:] {
		for _, p := range b.GetPages() {
			assert.Empty(t, p.GetElements(), "unchanged window must send markers only")
			assert.Equal(t, uint64(2), p.GetStart())
		}
	}
	assert.Empty(t, srv.snapshots, "sequenced peer must not receive snapshots")
	beforeDelta := len(srv.seqBatches)
	srv.mu.Unlock()
	assert.Zero(t, gobEncodes.Load(), "sequenced-only publish must not encode gob")

	// Advance ep1 by one element and trim ep2 without adding elements.
	setHarnessPrefix(h, "ns/ep1", makePrefixSet(0, []uint64{1, 2}, []uint64{3}, []uint64{6}))
	setHarnessPrefix(h, "ns/ep2", makePrefixSet(1, []uint64{5}))
	require.Empty(t, a.syncer.SetBatch(t.Context(), spec, []string{"ns/ep1", "ns/ep2"}, time.Second))

	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.seqBatches) > beforeDelta
	}, eventually, tick)

	srv.mu.Lock()
	deltaPages := map[string]*v2pb.SequencePage{}
	for _, p := range srv.seqBatches[beforeDelta].GetPages() {
		deltaPages[p.GetEndpointId()] = p
	}
	srv.mu.Unlock()
	require.Contains(t, deltaPages, "ns/ep1")
	assert.Equal(t, uint64(2), deltaPages["ns/ep1"].GetStart())
	assert.Len(t, deltaPages["ns/ep1"].GetElements(), 1)
	require.Contains(t, deltaPages, "ns/ep2")
	assert.Equal(t, uint64(1), deltaPages["ns/ep2"].GetBase())
	assert.Equal(t, uint64(2), deltaPages["ns/ep2"].GetStart())
	assert.Empty(t, deltaPages["ns/ep2"].GetElements())

	canceledCtx, cancel := context.WithCancel(t.Context())
	cancel()
	failures := a.syncer.SetBatch(canceledCtx, spec, []string{"ns/ep1", "ns/ep2"}, time.Second)
	assert.ErrorIs(t, failures["ns/ep1"], context.Canceled)
	assert.ErrorIs(t, failures["ns/ep2"], context.Canceled)

	// Non-sequenced v2 publish must reuse the first Read call instead of reading twice.
	loadReads := 0
	loadSpec := a.loads.spec()
	origRead := loadSpec.Read
	loadSpec.Read = func(endpointID string) fwkdl.Cloneable {
		loadReads++
		return origRead(endpointID)
	}
	require.Empty(t, a.syncer.SetBatch(t.Context(), loadSpec, []string{"ns/ep1", "ns/ep2"}, time.Second))
	assert.Equal(t, 2, loadReads)
}

func TestV2SequenceSenderNeverConnectedPeerSkipsGobAndQueue(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	h := newPrefixHarness()
	var gobEncodes atomic.Int64
	spec := trackedPrefixSpec(h, &gobEncodes, nil)
	setHarnessPrefix(h, "ns/ep1", makePrefixSet(0, []uint64{10}))

	require.Empty(t, a.syncer.SetBatch(t.Context(), spec, []string{"ns/ep1"}, time.Second))
	_, _, ok := a.syncer.PeerSnapshot(spec, "ns/ep1")
	assert.True(t, ok, "first publish must register cache entry even without peers")
	assert.Zero(t, gobEncodes.Load())

	// Bind and close a port so the peer stays unreachable with unknown capability.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	closedAddr := ln.Addr().String()
	require.NoError(t, ln.Close())
	a.peers.set(peerOf("down", closedAddr))
	require.Eventually(t, func() bool { return a.link("down") != nil }, eventually, tick)

	setHarnessPrefix(h, "ns/ep2", makePrefixSet(0, []uint64{20, 21}))
	require.Empty(t, a.syncer.SetBatch(t.Context(), spec, []string{"ns/ep1", "ns/ep2"}, time.Second))

	link := a.link("down")
	assert.Equal(t, v2CapUnknown, link.v2Cap.Load())
	q := link.queue.Load()
	for {
		select {
		case raw := <-q.ch:
			q.bytes.Add(-int64(len(raw)))
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(raw, &req))
			assert.Nil(t, req.GetSequence(), "unknown-capability link must not queue sequenced windows")
			assert.Nil(t, req.GetSnapshot(), "unknown-capability link must not queue sequenced snapshots")
		default:
			goto drained
		}
	}
drained:
	assert.Zero(t, gobEncodes.Load())
	_, _, ok = a.syncer.PeerSnapshot(spec, "ns/ep2")
	assert.True(t, ok)
}

func TestV2SequenceSenderPendingDeleteBeforeReconnectMarkers(t *testing.T) {
	srv := newRecordingV2Server(t, "peer-b2", uint32(maxV2MessageBytes),
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("peer-b2", srv.address()))
	waitLinkCap(t, a, "peer-b2", v2CapSequenced)

	h := newPrefixHarness()
	setHarnessPrefix(h, "ns/del", makePrefixSet(0, []uint64{1}))
	setHarnessPrefix(h, "ns/keep", makePrefixSet(0, []uint64{2}))
	require.Empty(t, a.syncer.SetBatch(t.Context(), h.spec(), []string{"ns/del", "ns/keep"}, time.Second))
	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.seqBatches) >= 1
	}, eventually, tick)

	srv.dropCurrentStream()
	require.Eventually(t, func() bool {
		l := a.link("peer-b2")
		return l != nil && l.downSince.Load() != 0 && l.v2Cap.Load() == v2CapUnknown
	}, eventually, tick)

	require.NoError(t, a.syncer.Delete(t.Context(), testPrefixStateKey, "ns/del"))

	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		for _, ev := range srv.events {
			if ev.stream >= 2 && ev.kind == "seq" {
				return true
			}
		}
		return false
	}, eventually, tick)

	srv.mu.Lock()
	defer srv.mu.Unlock()
	deleteIdx := -1
	markerIdx := -1
	for i, ev := range srv.events {
		if ev.stream < 2 {
			continue
		}
		if ev.kind == "snap" && deleteIdx < 0 {
			for _, ep := range ev.snap.GetDeleted() {
				if ep == "ns/del" {
					deleteIdx = i
				}
			}
		}
		if ev.kind == "seq" {
			for _, p := range ev.batch.GetPages() {
				assert.NotEqual(t, "ns/del", p.GetEndpointId(), "deleted endpoint must not receive reconnect marker")
				if p.GetEndpointId() == "ns/keep" && markerIdx < 0 {
					markerIdx = i
				}
			}
		}
	}
	require.GreaterOrEqual(t, deleteIdx, 0, "pending delete must reach peer after reconnect")
	require.GreaterOrEqual(t, markerIdx, 0, "live endpoint must receive reconnect marker")
	assert.Less(t, deleteIdx, markerIdx, "pending delete must flush before reconnect markers")
}

func TestV2SequenceSenderOverLimitFailsAndBumpsEpoch(t *testing.T) {
	srv := newRecordingV2Server(t, "peer-b2", uint32(maxV2MessageBytes),
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.syncer.seqLimits.window = 512
	a.peers.set(peerOf("peer-b2", srv.address()))
	waitLinkCap(t, a, "peer-b2", v2CapSequenced)

	h := newPrefixHarness()
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{1}))
	require.Empty(t, a.syncer.SetBatch(t.Context(), h.spec(), []string{testEndpointID}, time.Second))
	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.seqBatches) == 1
	}, eventually, tick)
	assert.Equal(t, uint64(1), srv.seqBatches[0].GetPages()[0].GetEpoch())

	// Nine empty slots cost 9 * 64 = 576 bytes, exceeding the 512-byte limit.
	oversized := &attrprefix.PrefixHashSet{Base: 0, Prompts: make([][]uint64, 9)}
	setHarnessPrefix(h, testEndpointID, oversized)
	failures := a.syncer.SetBatch(t.Context(), h.spec(), []string{testEndpointID}, time.Second)
	require.ErrorIs(t, failures[testEndpointID], errSequencedWindowTooLarge)

	a.syncer.sendMu.Lock()
	_, kept := a.syncer.seqSent[testPrefixStateKey][testEndpointID]
	a.syncer.sendMu.Unlock()
	assert.False(t, kept, "over-limit window must be evicted from seqSent")

	// Shrink back under the limit; epoch must advance to 2.
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{1}, []uint64{2}))
	require.Empty(t, a.syncer.SetBatch(t.Context(), h.spec(), []string{testEndpointID}, time.Second))
	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.seqBatches) == 2
	}, eventually, tick)
	assert.Equal(t, uint64(2), srv.seqBatches[1].GetPages()[0].GetEpoch())

	// Regress tip; epoch must advance to 3.
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{9}))
	require.Empty(t, a.syncer.SetBatch(t.Context(), h.spec(), []string{testEndpointID}, time.Second))
	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.seqBatches) == 3
	}, eventually, tick)
	assert.Equal(t, uint64(3), srv.seqBatches[2].GetPages()[0].GetEpoch())
}

func TestV2SequenceSenderLiveTrafficDoesNotStarveRepairs(t *testing.T) {
	srv := newRecordingV2Server(t, "peer-b2", uint32(maxV2MessageBytes),
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("peer-b2", srv.address()))
	waitLinkCap(t, a, "peer-b2", v2CapSequenced)

	// Five 700 KiB prompts require five separate repair frames.
	const numPrompts = 5
	chunk := make([]uint64, (700<<10)/8)
	chunk[0] = 77
	prompts := make([][]uint64, numPrompts)
	for i := range prompts {
		p := append([]uint64(nil), chunk...)
		p[1] = uint64(i)
		prompts[i] = p
	}
	h := newPrefixHarness()
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, prompts...))
	require.Empty(t, a.syncer.SetBatch(t.Context(), h.spec(), []string{testEndpointID}, time.Second))
	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.seqBatches) == numPrompts
	}, eventually, tick)

	srv.mu.Lock()
	srv.events = nil
	srv.mu.Unlock()

	hbFrame, err := proto.Marshal(&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Heartbeat{Heartbeat: &v2pb.Heartbeat{}}})
	require.NoError(t, err)
	link := a.link("peer-b2")
	q := link.queue.Load()
	floodCtx, stopFlood := context.WithCancel(t.Context())
	defer stopFlood()
	var wg sync.WaitGroup
	wg.Go(func() {
		for floodCtx.Err() == nil {
			a.syncer.enqueueFrameToLink(link, q, maxV2QueuedBytes, hbFrame)
		}
	})
	defer wg.Wait()

	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.events) >= 16
	}, eventually, tick)

	srv.sendRepair(&v2pb.RepairRequest{
		StateKey: string(testPrefixStateKey),
		Ranges:   []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1, From: 0}},
	})

	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		repairs := 0
		for _, ev := range srv.events {
			if ev.kind == "seq" {
				repairs++
			}
		}
		return repairs == numPrompts
	}, eventually, tick)
	stopFlood()
	wg.Wait()

	srv.mu.Lock()
	defer srv.mu.Unlock()
	seenRepair := false
	hbsBetween := 0
	maxBetween := 0
	for _, ev := range srv.events {
		switch ev.kind {
		case "seq":
			if seenRepair && hbsBetween > maxBetween {
				maxBetween = hbsBetween
			}
			seenRepair = true
			hbsBetween = 0
		case "hb":
			if seenRepair {
				hbsBetween++
			}
		}
	}
	assert.LessOrEqual(t, maxBetween, maxLiveFramesPerRepair, "live frames between repair pages must be bounded")
}

func TestV2SequenceRepairTrackerAndSlowManyWindowJoin(t *testing.T) {
	t.Run("cooldown_and_dropped_first_page_retry", func(t *testing.T) {
		s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
		p0, p1, p2 := make([]uint64, 10), make([]uint64, 10), make([]uint64, 10)
		p0[0], p1[0], p2[0] = 1, 2, 3
		setHarnessPrefix(h, "ns/ep1", makePrefixSet(0, p0, p1, p2))
		require.Empty(t, s.SetBatch(t.Context(), h.spec(), []string{"ns/ep1"}, time.Second))

		const limit = 128 // Fits one 80-byte prompt per frame, not two.
		rt := newRepairTracker()
		t0 := time.Unix(100, 0)
		req0 := &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges:   []*v2pb.RepairRange{{EndpointId: "ns/ep1", Epoch: 1, From: 0}},
		}
		decodePage := func(frame []byte) *v2pb.SequencePage {
			t.Helper()
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(frame, &req))
			require.Len(t, req.GetSequence().GetPages(), 1)
			return req.GetSequence().GetPages()[0]
		}

		rt.addBatch(s, req0, t0)
		var slab []byte
		frame, slab, hasMore, ok := rt.nextFrame(s, limit, slab, t0.Add(10*time.Millisecond))
		require.True(t, ok)
		assert.True(t, hasMore)
		assert.Equal(t, uint64(0), decodePage(frame).GetStart())

		// Repeat within refreshInterval of pass start is suppressed.
		rt.addBatch(s, req0, t0.Add(50*time.Millisecond))
		frame, slab, hasMore, ok = rt.nextFrame(s, limit, slab, t0.Add(80*time.Millisecond))
		require.True(t, ok)
		assert.True(t, hasMore)
		assert.Equal(t, uint64(1), decodePage(frame).GetStart(), "suppressed repeat must not restart pass")

		// Repeat at refreshInterval after pass start (10ms + 100ms) restarts even though page 2 emitted at 80ms.
		rt.addBatch(s, req0, t0.Add(110*time.Millisecond))
		for want := uint64(0); want < 3; want++ {
			frame, slab, hasMore, ok = rt.nextFrame(s, limit, slab, t0.Add(120*time.Millisecond+time.Duration(want)*10*time.Millisecond))
			require.True(t, ok)
			assert.Equal(t, want < 2, hasMore)
			assert.Equal(t, want, decodePage(frame).GetStart())
		}

		// Inactive entry suppresses stale repeat during cooldown, then prunes after expiry.
		rt.addBatch(s, req0, t0.Add(150*time.Millisecond))
		_, _, _, ok = rt.nextFrame(s, limit, slab, t0.Add(150*time.Millisecond))
		assert.False(t, ok)
		rt.mu.Lock()
		assert.Len(t, rt.entries, 1)
		rt.mu.Unlock()

		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges:   []*v2pb.RepairRange{{EndpointId: "ns/unknown", Epoch: 1, From: 0}},
		}, t0.Add(230*time.Millisecond))
		rt.mu.Lock()
		assert.Empty(t, rt.entries, "expired inactive entry must be pruned")
		rt.mu.Unlock()
	})

	t.Run("trim_marker_and_stale_window", func(t *testing.T) {
		s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
		setHarnessPrefix(h, "ns/trim", makePrefixSet(10))
		require.Empty(t, s.SetBatch(t.Context(), h.spec(), []string{"ns/trim"}, time.Second))

		rt := newRepairTracker()
		t0 := time.Unix(200, 0)
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges: []*v2pb.RepairRange{
				{EndpointId: "ns/unknown", Epoch: 1, From: 0},
				{EndpointId: "ns/trim", Epoch: 99, From: 0},
				{EndpointId: "ns/trim", Epoch: 1, From: 10},
				{EndpointId: "ns/trim", Epoch: 1, From: 5},
			},
		}, t0)

		frame, _, hasMore, ok := rt.nextFrame(s, 256, nil, t0)
		require.True(t, ok)
		assert.False(t, hasMore)
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(frame, &req))
		page := req.GetSequence().GetPages()[0]
		assert.Equal(t, uint64(10), page.GetBase())
		assert.Equal(t, uint64(10), page.GetStart())
		assert.Empty(t, page.GetElements())

		// Deleting the window before nextFrame drops the pending entry cleanly.
		setHarnessPrefix(h, "ns/ep2", makePrefixSet(0, []uint64{1}))
		require.Empty(t, s.SetBatch(t.Context(), h.spec(), []string{"ns/ep2"}, time.Second))
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges:   []*v2pb.RepairRange{{EndpointId: "ns/ep2", Epoch: 2, From: 0}},
		}, t0)
		require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, "ns/ep2"))
		_, _, _, ok = rt.nextFrame(s, 256, nil, t0)
		assert.False(t, ok)
		rt.mu.Lock()
		assert.NotContains(t, rt.entries, repairKey{stateKey: testPrefixStateKey, endpointID: "ns/ep2"})
		rt.mu.Unlock()
	})

	t.Run("many_window_slow_join_zero_repair_duplicates", func(t *testing.T) {
		const (
			numWindows = 20
			limit      = 256
		)
		rng := rand.New(rand.NewPCG(42, 7))
		sender, sh := newSequenceTestSyncer(t, 5*time.Second, 200*time.Millisecond)
		recv, rh := newSequenceTestSyncer(t, 5*time.Second, 200*time.Millisecond)
		endpoints := make([]string, numWindows)
		for i := range numWindows {
			ep := fmt.Sprintf("ns/ep-%02d", i)
			endpoints[i] = ep
			set := &attrprefix.PrefixHashSet{Base: 0}
			for g := range 6 {
				prompt := make([]uint64, 8)
				prompt[0] = uint64(i*1000 + g + 1)
				set.AppendContent(prompt)
			}
			setHarnessPrefix(sh, ep, set)
		}
		registerPrefixEndpoints(t, recv, rh, endpoints...)
		require.Empty(t, sender.SetBatch(t.Context(), sh.spec(), endpoints, time.Second))

		rt := newRepairTracker()
		now := time.Unix(300, 0)
		// Send initial connect markers, triggering repair requests for every window.
		sender.sendMu.Lock()
		initialPages := make([]*v2pb.SequencePage, 0, numWindows)
		for _, ep := range endpoints {
			ss := sender.seqSent[testPrefixStateKey][ep]
			initialPages = append(initialPages, &v2pb.SequencePage{
				EndpointId: ep, Epoch: ss.epoch, Base: ss.base, Start: ss.tip,
			})
		}
		sender.sendMu.Unlock()
		active, repairs := recv.applySequenceBatchV2(testPrefixStateKey, "sender", "sender", initialPages, 1, now)
		require.True(t, active)
		require.Len(t, repairs, numWindows)
		rt.addBatch(sender, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: repairs}, now)

		type inFlight struct {
			deliverAt time.Time
			batch     *v2pb.SequenceBatch
		}
		var wire []inFlight
		type genKey struct {
			ep  string
			gen uint64
		}
		repairSent := map[genKey]int{}
		liveSent := map[genKey]bool{}
		var slab []byte
		liveOverlaps := 0

		for step := range 400 {
			now = now.Add(5 * time.Millisecond)
			// Advance one random window periodically and deliver or drop the live delta.
			if step < 80 && step%4 == 0 {
				ep := endpoints[rng.IntN(numWindows)]
				sh.mu.Lock()
				cur := sh.local[ep].Clone().(*attrprefix.PrefixHashSet)
				sh.mu.Unlock()
				prompt := make([]uint64, 8)
				prompt[0] = uint64(100000 + step)
				cur.AppendContent(prompt)
				setHarnessPrefix(sh, ep, cur)
				prevTip := cur.SequenceTip() - 1
				require.Empty(t, sender.SetBatch(t.Context(), sh.spec(), endpoints, time.Second))
				sender.sendMu.Lock()
				ss := sender.seqSent[testPrefixStateKey][ep]
				sender.sendMu.Unlock()
				if rng.IntN(2) == 0 {
					liveSent[genKey{ep: ep, gen: prevTip}] = true
					elem := ss.value.AppendElement(nil, prevTip)
					page := &v2pb.SequencePage{
						EndpointId: ep, Epoch: ss.epoch, Base: ss.base, Start: prevTip, Elements: [][]byte{elem},
					}
					batch := &v2pb.SequenceBatch{StateKey: string(testPrefixStateKey), Pages: []*v2pb.SequencePage{page}}
					wire = append(wire, inFlight{deliverAt: now.Add(time.Duration(1+rng.IntN(4)) * 5 * time.Millisecond), batch: batch})
				} else {
					// Simulate dropped data page followed by marker at new tip.
					page := &v2pb.SequencePage{EndpointId: ep, Epoch: ss.epoch, Base: ss.base, Start: ss.tip}
					wire = append(wire, inFlight{
						deliverAt: now.Add(5 * time.Millisecond),
						batch:     &v2pb.SequenceBatch{StateKey: string(testPrefixStateKey), Pages: []*v2pb.SequencePage{page}},
					})
				}
			}

			// Emit one repair page per tick to simulate a slow link.
			var frame []byte
			var ok bool
			frame, slab, _, ok = rt.nextFrame(sender, limit, slab, now)
			if ok {
				var req v2pb.SyncRequest
				require.NoError(t, proto.Unmarshal(frame, &req))
				batch := req.GetSequence()
				for _, p := range batch.GetPages() {
					for i := range p.GetElements() {
						gk := genKey{ep: p.GetEndpointId(), gen: p.GetStart() + uint64(i)}
						if liveSent[gk] {
							liveOverlaps++
						}
						repairSent[gk]++
						assert.Equal(t, 1, repairSent[gk], "duplicate repair generation %+v", gk)
					}
				}
				wire = append(wire, inFlight{deliverAt: now.Add(10 * time.Millisecond), batch: batch})
			}

			remaining := wire[:0]
			for _, msg := range wire {
				if now.Before(msg.deliverAt) {
					remaining = append(remaining, msg)
					continue
				}
				active, reqs := recv.applySequenceBatchV2(testPrefixStateKey, "sender", "sender", msg.batch.GetPages(), 1, now)
				require.True(t, active)
				if len(reqs) > 0 {
					rt.addBatch(sender, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: reqs}, now)
				}
			}
			wire = remaining
		}
		_ = liveOverlaps

		// After traffic stops, deliver one marker batch to guarantee convergence.
		now = now.Add(500 * time.Millisecond)
		sender.sendMu.Lock()
		finalMarkers := make([]*v2pb.SequencePage, 0, numWindows)
		for _, ep := range endpoints {
			ss := sender.seqSent[testPrefixStateKey][ep]
			finalMarkers = append(finalMarkers, &v2pb.SequencePage{
				EndpointId: ep, Epoch: ss.epoch, Base: ss.base, Start: ss.tip,
			})
		}
		sender.sendMu.Unlock()
		_, reqs := recv.applySequenceBatchV2(testPrefixStateKey, "sender", "sender", finalMarkers, 1, now)
		assert.Empty(t, reqs, "all windows should converge without trailing repairs")

		for _, ep := range endpoints {
			got, _, _, ok := storedPrefix(recv, ep, "sender")
			require.True(t, ok, "missing window %s", ep)
			sh.mu.Lock()
			want := sh.local[ep]
			sh.mu.Unlock()
			assert.Equal(t, want.Base, got.Base)
			assert.Equal(t, want.Prompts, got.Prompts)
		}
	})
}

func TestV2SequenceSenderReconnectDoesNotSpamHealthyPeer(t *testing.T) {
	healthy := newRecordingV2Server(t, "healthy", uint32(maxV2MessageBytes),
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	flaky := newRecordingV2Server(t, "flaky", uint32(maxV2MessageBytes),
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("healthy", healthy.address()), peerOf("flaky", flaky.address()))
	waitLinkCap(t, a, "healthy", v2CapSequenced)
	waitLinkCap(t, a, "flaky", v2CapSequenced)

	h := newPrefixHarness()
	setHarnessPrefix(h, "ns/ep1", makePrefixSet(0, []uint64{1}))
	setHarnessPrefix(h, "ns/ep2", makePrefixSet(0, []uint64{2}))
	require.Empty(t, a.syncer.SetBatch(t.Context(), h.spec(), []string{"ns/ep1", "ns/ep2"}, time.Second))
	require.Eventually(t, func() bool {
		healthy.mu.Lock()
		hCount := len(healthy.seqBatches)
		healthy.mu.Unlock()
		flaky.mu.Lock()
		fCount := len(flaky.seqBatches)
		flaky.mu.Unlock()
		return hCount == 1 && fCount == 1
	}, eventually, tick)

	flaky.dropCurrentStream()
	require.Eventually(t, func() bool {
		flaky.mu.Lock()
		defer flaky.mu.Unlock()
		for _, ev := range flaky.events {
			if ev.stream >= 2 && ev.kind == "seq" {
				return true
			}
		}
		return false
	}, eventually, tick)

	// Re-publish unchanged sequenced windows and a load update as a barrier.
	require.Empty(t, a.syncer.SetBatch(t.Context(), h.spec(), []string{"ns/ep1", "ns/ep2"}, time.Second))
	a.loads.set(testEndpointID, 9)
	a.publish(t)
	require.Eventually(t, func() bool {
		healthy.mu.Lock()
		defer healthy.mu.Unlock()
		return len(healthy.snapshots) >= 1
	}, eventually, tick)

	healthy.mu.Lock()
	assert.Len(t, healthy.seqBatches, 1, "reconnecting peer must not cause extra sequenced frames on healthy peer")
	healthy.mu.Unlock()
}

func TestV2SequenceSenderBlockedReceiverDoesNotStallHealthyPeer(t *testing.T) {
	blocked := newRecordingV2Server(t, "blocked", uint32(maxV2MessageBytes),
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	blocked.mu.Lock()
	blocked.blockAfter = 1
	blocked.mu.Unlock()
	healthy := newRecordingV2Server(t, "healthy", uint32(maxV2MessageBytes),
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)

	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("blocked", blocked.address()), peerOf("healthy", healthy.address()))
	waitLinkCap(t, a, "blocked", v2CapSequenced)
	waitLinkCap(t, a, "healthy", v2CapSequenced)

	h := newPrefixHarness()
	payload := make([]uint64, (256<<10)/8)
	cur := &attrprefix.PrefixHashSet{Base: 0}
	const updates = 40
	for i := range updates {
		p := append([]uint64(nil), payload...)
		p[0] = uint64(i + 1)
		cur = cur.Clone().(*attrprefix.PrefixHashSet)
		cur.AppendContent(p)
		setHarnessPrefix(h, testEndpointID, cur)
		start := time.Now()
		require.Empty(t, a.syncer.SetBatch(t.Context(), h.spec(), []string{testEndpointID}, time.Second))
		require.Less(t, time.Since(start), 500*time.Millisecond, "SetBatch must not block on stalled peer")
	}

	require.Eventually(t, func() bool {
		healthy.mu.Lock()
		defer healthy.mu.Unlock()
		var maxEnd uint64
		for _, b := range healthy.seqBatches {
			for _, p := range b.GetPages() {
				if end := p.GetStart() + uint64(len(p.GetElements())); end > maxEnd {
					maxEnd = end
				}
			}
		}
		return maxEnd == updates
	}, eventually, tick)
}

func TestV2SequenceSenderMixedV1B1B2LargeWindow(t *testing.T) {
	v1Peer := newV1OnlyPeer(t, "127.0.0.1:0")
	b1Peer := newRecordingV2Server(t, "b1", uint32(maxV2MessageBytes), v2pb.Capability_CAPABILITY_SNAPSHOTS)
	b2Peer := newV2Replica(t, "b2", "127.0.0.1:0")
	a := newV2Replica(t, "a", "127.0.0.1:0")

	a.peers.set(
		peerOf("v1", v1Peer.address()),
		peerOf("b1", b1Peer.address()),
		peerOf("b2", b2Peer.address()),
	)
	b2Peer.peers.set(peerOf("a", a.address()))
	waitLinkCap(t, a, "b1", v2CapSnapshot)
	waitLinkCap(t, a, "b2", v2CapSequenced)
	require.Eventually(t, func() bool {
		l := a.link("v1")
		return l != nil && l.protocol() == linkProtocolV1 && l.downSince.Load() == 0
	}, eventually, tick)

	ah, bh := newPrefixHarness(), newPrefixHarness()
	registerPrefixEndpoints(t, b2Peer.syncer, bh, "ns/small", "ns/large")
	setHarnessPrefix(ah, "ns/small", makePrefixSet(0, []uint64{1, 2}))
	// Populate high bits so gob varint encoding exceeds maxV2MessageBytes (1 MiB + 64 KiB)
	// while the raw sequenced window remains 1.5 MiB (under the 16 MiB window limit).
	bigPrompt := make([]uint64, (500<<10)/8)
	for i := range bigPrompt {
		bigPrompt[i] = 1<<63 | uint64(i)
	}
	p1, p2, p3 := append([]uint64(nil), bigPrompt...), append([]uint64(nil), bigPrompt...), append([]uint64(nil), bigPrompt...)
	p1[0], p2[0], p3[0] = 11, 22, 33
	setHarnessPrefix(ah, "ns/large", makePrefixSet(0, p1, p2, p3))

	failures := a.syncer.SetBatch(t.Context(), ah.spec(), []string{"ns/small", "ns/large"}, time.Second)
	require.ErrorIs(t, failures["ns/large"], errMessageTooLarge)
	assert.NotContains(t, failures, "ns/small")

	_, _, ok := a.syncer.PeerSnapshot(ah.spec(), "ns/large")
	assert.True(t, ok, "large window delivered to B2 peer must still register sender cache entry")

	require.Eventually(t, func() bool {
		_, v1Small := v1Peer.rawValue(testPrefixStateKey, "ns/small")
		b1Peer.mu.Lock()
		b1Small := false
		for _, snap := range b1Peer.snapshots {
			for _, ev := range snap.GetValues() {
				if ev.GetEndpointId() == "ns/small" {
					b1Small = true
				}
			}
		}
		b1Peer.mu.Unlock()
		smallSet, _, _, okS := storedPrefix(b2Peer.syncer, "ns/small", a.syncer.replicaID)
		largeSet, _, _, okL := storedPrefix(b2Peer.syncer, "ns/large", a.syncer.replicaID)
		return v1Small && b1Small && okS && len(smallSet.Prompts) == 1 && okL && len(largeSet.Prompts) == 3
	}, eventually, tick)

	_, v1Large := v1Peer.rawValue(testPrefixStateKey, "ns/large")
	assert.False(t, v1Large)
	b1Peer.mu.Lock()
	for _, snap := range b1Peer.snapshots {
		for _, ev := range snap.GetValues() {
			assert.NotEqual(t, "ns/large", ev.GetEndpointId())
		}
	}
	assert.Empty(t, b1Peer.seqBatches)
	b1Peer.mu.Unlock()

	// Unchanged republish must keep epoch 2 (no epoch bump from partial failure).
	a.syncer.sendMu.Lock()
	wantEpoch := a.syncer.seqSent[testPrefixStateKey]["ns/large"].epoch
	a.syncer.sendMu.Unlock()
	_ = a.syncer.SetBatch(t.Context(), ah.spec(), []string{"ns/small", "ns/large"}, time.Second)
	a.syncer.sendMu.Lock()
	gotEpoch := a.syncer.seqSent[testPrefixStateKey]["ns/large"].epoch
	a.syncer.sendMu.Unlock()
	assert.Equal(t, wantEpoch, gotEpoch)
}

func TestV2SequenceSenderSmallFrameFallsBackToSnapshot(t *testing.T) {
	srv := newRecordingV2Server(t, "small", 4096,
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("small", srv.address()))
	waitLinkCap(t, a, "small", v2CapSnapshot)

	h := newPrefixHarness()
	var gobEncodes atomic.Int64
	spec := trackedPrefixSpec(h, &gobEncodes, nil)
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{1, 2, 3}))
	require.Empty(t, a.syncer.SetBatch(t.Context(), spec, []string{testEndpointID}, time.Second))

	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.snapshots) == 1
	}, eventually, tick)
	assert.Equal(t, int64(1), gobEncodes.Load())

	// Unexpected RepairRequest must be ignored when capability fell back to snapshot.
	srv.sendRepair(&v2pb.RepairRequest{
		StateKey: string(testPrefixStateKey),
		Ranges:   []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1, From: 0}},
	})
	a.loads.set(testEndpointID, 4)
	a.publish(t)
	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.snapshots) >= 2
	}, eventually, tick)
	srv.mu.Lock()
	assert.Empty(t, srv.seqBatches)
	srv.mu.Unlock()
}

func TestV2SequenceSenderRollbackAndUpgradeClearsSent(t *testing.T) {
	srv := newRecordingV2Server(t, "peer", uint32(maxV2MessageBytes),
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("peer", srv.address()))
	waitLinkCap(t, a, "peer", v2CapSequenced)

	h := newPrefixHarness()
	var gobEncodes atomic.Int64
	spec := trackedPrefixSpec(h, &gobEncodes, nil)
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{42}))
	require.Empty(t, a.syncer.SetBatch(t.Context(), spec, []string{testEndpointID}, time.Second))
	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.seqBatches) == 1
	}, eventually, tick)
	assert.Zero(t, gobEncodes.Load())

	// Roll back to snapshot-only B1.
	srv.setMode(uint32(maxV2MessageBytes), v2pb.Capability_CAPABILITY_SNAPSHOTS)
	srv.dropCurrentStream()
	waitLinkCap(t, a, "peer", v2CapSnapshot)
	require.Empty(t, a.syncer.SetBatch(t.Context(), spec, []string{testEndpointID}, time.Second))
	require.Eventually(t, func() bool {
		srv.mu.Lock()
		defer srv.mu.Unlock()
		return len(srv.snapshots) == 1
	}, eventually, tick)
	assert.Equal(t, int64(1), gobEncodes.Load())
	a.syncer.sendMu.Lock()
	assert.NotNil(t, a.syncer.sent[testPrefixStateKey])
	a.syncer.sendMu.Unlock()

	// Upgrade back to B2; stale gob buffer is cleared on next SetBatch.
	srv.setMode(uint32(maxV2MessageBytes), v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	srv.dropCurrentStream()
	waitLinkCap(t, a, "peer", v2CapSequenced)
	require.Empty(t, a.syncer.SetBatch(t.Context(), spec, []string{testEndpointID}, time.Second))
	a.syncer.sendMu.Lock()
	assert.Nil(t, a.syncer.sent[testPrefixStateKey], "sent gob map must clear once no v1 or snapshot peer remains")
	a.syncer.sendMu.Unlock()
	assert.Equal(t, int64(1), gobEncodes.Load())

	// Roll back to v1-only peer on a new link.
	v1Peer := newV1OnlyPeer(t, "127.0.0.1:0")
	a.peers.set(peerOf("peer", v1Peer.address()))
	require.Eventually(t, func() bool {
		l := a.link("peer")
		return l != nil && l.protocol() == linkProtocolV1 && l.downSince.Load() == 0
	}, eventually, tick)
	require.Empty(t, a.syncer.SetBatch(t.Context(), spec, []string{testEndpointID}, time.Second))
	require.Eventually(t, func() bool {
		_, ok := v1Peer.rawValue(testPrefixStateKey, testEndpointID)
		return ok
	}, eventually, tick)
}

func TestV2SequenceSenderFourReplicaPartitionAndHeal(t *testing.T) {
	names := []string{"a", "b", "c", "d"}
	replicas := make([]*replica, len(names))
	harnesses := make([]*prefixHarness, len(names))
	for i, name := range names {
		replicas[i] = newV2ReplicaWithTimers(t, name, 30*time.Second, 40*time.Millisecond)
		harnesses[i] = newPrefixHarness()
	}
	mesh(replicas...)

	endpoints := []string{"ns/ep1", "ns/ep2"}
	publishAll := func() {
		for i, r := range replicas {
			assert.Empty(t, r.syncer.SetBatch(t.Context(), harnesses[i].spec(), endpoints, time.Second))
			assert.Empty(t, r.syncer.SetBatch(t.Context(), r.loads.spec(), endpoints, time.Second))
		}
	}
	for i, r := range replicas {
		setHarnessPrefix(harnesses[i], "ns/ep1", makePrefixSet(0, []uint64{uint64(i + 1)}))
		setHarnessPrefix(harnesses[i], "ns/ep2", makePrefixSet(0, []uint64{uint64(10 + i)}))
		r.loads.set("ns/ep1", int64(i+1))
		r.loads.set("ns/ep2", int64(10+i))
	}

	require.Eventually(t, func() bool {
		publishAll()
		for _, r := range replicas {
			if r.requests("ns/ep1") != 10 {
				return false
			}
		}
		return true
	}, eventually, 10*time.Millisecond)

	// Partition into {a, b} and {c, d}.
	mesh(replicas[0], replicas[1])
	mesh(replicas[2], replicas[3])
	require.Eventually(t, func() bool {
		return replicas[0].link("c") == nil && replicas[2].link("a") == nil
	}, eventually, tick)

	// Mutate both sides concurrently under -race, including delete and recreate on a.
	var wg sync.WaitGroup
	wg.Go(func() {
		setHarnessPrefix(harnesses[0], "ns/ep1", makePrefixSet(0, []uint64{1}, []uint64{100}, []uint64{101}))
		replicas[0].loads.set("ns/ep1", 5)
		_ = replicas[0].syncer.Delete(t.Context(), testPrefixStateKey, "ns/ep2")
		setHarnessPrefix(harnesses[0], "ns/ep2", makePrefixSet(0, []uint64{200}))
	})
	wg.Go(func() {
		setHarnessPrefix(harnesses[3], "ns/ep1", makePrefixSet(1, []uint64{300}, []uint64{301}))
		replicas[3].loads.set("ns/ep1", 8)
		setHarnessPrefix(harnesses[3], "ns/ep2", makePrefixSet(0, []uint64{13}, []uint64{302}))
	})
	wg.Wait()
	publishAll()

	// Heal the partition and verify full convergence.
	mesh(replicas...)
	wantLoad := int64(5 + 2 + 3 + 8)
	require.Eventually(t, func() bool {
		publishAll()
		for _, r := range replicas {
			if r.requests("ns/ep1") != wantLoad {
				return false
			}
			for j, src := range replicas {
				if src == r {
					continue
				}
				for _, ep := range endpoints {
					got, _, _, ok := storedPrefix(r.syncer, ep, src.syncer.replicaID)
					if !ok {
						return false
					}
					harnesses[j].mu.Lock()
					want := harnesses[j].local[ep]
					harnesses[j].mu.Unlock()
					if got.Base != want.Base || len(got.Prompts) != len(want.Prompts) {
						return false
					}
					for k := range want.Prompts {
						if len(got.Prompts[k]) != len(want.Prompts[k]) || (len(want.Prompts[k]) > 0 && got.Prompts[k][0] != want.Prompts[k][0]) {
							return false
						}
					}
				}
			}
		}
		return true
	}, 5*time.Second, 15*time.Millisecond)
}

func TestV2SequenceFramePackerExactSize(t *testing.T) {
	const limit = 20000
	var frames [][]byte
	wordCounts := []int{0, 15, 16, 2047, 2048}
	predicted := make([]int, 0, len(wordCounts))
	packer := newSequenceFramePacker("prefix", limit, func(frame []byte) {
		frames = append(frames, frame)
	})
	// Check exact protowire prediction across empty, 128-byte, and 16384-byte boundaries.
	for _, elemWords := range wordCounts {
		single := newSequenceFramePacker("prefix", limit, func(frame []byte) {
			assert.Equal(t, predicted[len(predicted)-1], len(frame))
		})
		require.NoError(t, single.addRange("ns/ep", 1, 0, 0, 1, makePrefixSet(0, make([]uint64, elemWords))))
		predicted = append(predicted, v2SequenceFrameSize(single.batchSize))
		require.NoError(t, single.flush())
	}
	require.NoError(t, packer.addRange("ns/marker", 1, 5, 5, 5, nil))
	set := makePrefixSet(0, make([]uint64, 16), make([]uint64, 2050), make([]uint64, 2050))
	require.NoError(t, packer.addRange("ns/big", 2, 0, 0, 3, set))
	lastPredicted := v2SequenceFrameSize(packer.batchSize)
	require.NoError(t, packer.flush())
	require.Len(t, frames, 2)
	assert.Equal(t, lastPredicted, len(frames[1]))
	for _, frame := range frames {
		assert.LessOrEqual(t, len(frame), limit)
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(frame, &req))
		assert.Equal(t, proto.Size(&req), len(frame))
	}

	tiny := newSequenceFramePacker("prefix", 16, func([]byte) {})
	err := tiny.addRange("ns/too-long-endpoint-id", 1, 0, 0, 0, nil)
	require.ErrorIs(t, err, errMessageTooLarge)
}
