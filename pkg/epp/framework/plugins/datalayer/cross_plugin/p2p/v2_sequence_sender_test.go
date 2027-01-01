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
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/proto"
	"sigs.k8s.io/controller-runtime/pkg/log"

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
	requests    []*v2pb.SyncRequest
	seqBatches  []*v2pb.SequenceBatch
	snapshots   []*v2pb.SnapshotBatch
	events      []recordedEvent
	dropCh      chan struct{}
	repairCh    chan *v2pb.RepairRequest
	// blockAfter stops reading once recvCount, the frames other than heartbeats,
	// reaches it, until releaseRecv is closed. 0 never stops.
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
	// Keep blockAfter effective even when the connection has measured high throughput.
	rec.server = grpc.NewServer(grpc.MaxRecvMsgSize(recvLimit), grpc.StaticStreamWindowSize(64<<10))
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

// received returns the requests that followed the Hello of each stream.
func (r *recordingV2Server) received() []*v2pb.SyncRequest {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]*v2pb.SyncRequest(nil), r.requests...)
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
			// The first heartbeat goes out within maintenanceInterval of the link
			// coming up, so it can arrive before any data.
			if rerr == nil && msg.GetHeartbeat() == nil {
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
			r.requests = append(r.requests, item.req)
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
	spec := trackedPrefixSpec(h, &gobEncodes, nil)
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
		for _, b := range srv.seqBatches[beforeDelta:] {
			for _, p := range b.GetPages() {
				if len(p.GetElements()) > 0 {
					return true
				}
			}
		}
		return false
	}, eventually, tick)

	srv.mu.Lock()
	deltaPages := map[string]*v2pb.SequencePage{}
	for _, b := range srv.seqBatches[beforeDelta:] {
		hasData := false
		for _, p := range b.GetPages() {
			if len(p.GetElements()) > 0 {
				hasData = true
				break
			}
		}
		if !hasData {
			for _, p := range b.GetPages() {
				assert.Empty(t, p.GetElements(), "in-flight batch before delta must contain markers only")
				assert.Equal(t, uint64(2), p.GetStart())
			}
			continue
		}
		for _, p := range b.GetPages() {
			deltaPages[p.GetEndpointId()] = p
		}
		break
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
	// Coalesce maintenance heartbeats with a known frame while checking the queue.
	a.syncer.sendHeartbeat()
	q := link.queue.Load()
	for {
		select {
		case frame := <-q.ch:
			q.bytes.Add(-int64(len(frame.data)))
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(frame.data, &req))
			assert.Nil(t, req.GetSequence(), "unknown-capability link must not queue sequenced windows")
			assert.Nil(t, req.GetSnapshot(), "unknown-capability link must not queue sequenced snapshots")
		default:
			goto drained
		}
	}
drained:
	a.syncer.outbound.mu.Lock()
	assert.Empty(t, q.index)
	assert.Empty(t, q.ready)
	assert.Nil(t, q.inFlight)
	assert.Empty(t, q.ch)
	a.syncer.outbound.mu.Unlock()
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
	var wg sync.WaitGroup
	wg.Go(func() {
		for floodCtx.Err() == nil {
			a.syncer.enqueueFrameToLink(link, q, maxV2QueuedBytes, queuedFrame{data: hbFrame})
		}
	})
	defer func() {
		stopFlood()
		wg.Wait()
	}()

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

func TestV2SequenceSenderLiveBulkDoesNotStarveRepairs(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	chunk := make([]uint64, 12000)
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, chunk, chunk, chunk, chunk, chunk))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	l, rt := newSenderTestLink(v2CapSequenced, maxV2MessageBytes), newRepairTracker()
	l.repairs.Store(rt)
	s.linkList.Store(&[]*peerLink{l})
	q := l.queue.Load()
	ids := make([]string, 12)
	for i := range ids {
		ids[i] = fmt.Sprintf("live-%d", i)
	}
	now := time.Now().Add(time.Hour)
	s.schedule(now)
	live, totalLive, refills, pages := 0, 0, 0, 0
	for turn := range 32 {
		for _, id := range ids {
			setHarnessPrefix(h, id, makePrefixSet(uint64(turn), chunk))
		}
		registerPrefixEndpoints(t, s, h, ids...)
		if turn == 0 {
			rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1}}}, now)
		}
		if len(q.ready) == 0 {
			refills++
			now = s.outbound.refill
			s.schedule(now)
		}
		page := takePage(t, q)
		queued := q.repair
		if page.primary.kind == transferRepair {
			require.Equal(t, uint64(pages), page.primary.from)
			pages++
			live = 0
		} else if turn > 0 {
			live++
			totalLive++
			require.LessOrEqual(t, live, maxLiveFramesPerRepair)
		}
		s.complete(l, q, page, true, now)
		if page.primary.kind != transferRepair && queued != nil {
			require.Same(t, queued, q.repair)
		}
		if len(rt.queue) == 0 {
			break
		}
	}
	require.Equal(t, 5, pages)
	require.Positive(t, totalLive)
	require.Positive(t, refills)
	require.Empty(t, rt.queue)
}

// Drive one scheduler turn with a logical clock. Publications between turns
// stay local so each test controls which live deltas reach the receiver.
func scheduleRepair(t *testing.T, s *P2PSyncer, rt *repairTracker, limit int, now time.Time) ([]byte, bool, bool) {
	t.Helper()
	l := newSenderTestLink(v2CapSequenced, int64(limit))
	l.repairs.Store(rt)
	old := s.linkList.Swap(&[]*peerLink{l})
	defer s.linkList.Store(old)
	q := l.queue.Load()
	s.promoteRepairs(l, q, rt, now)
	s.schedule(now)
	if len(q.ready) == 0 {
		return nil, false, false
	}
	page := takePage(t, q)
	require.Equal(t, transferRepair, page.primary.kind)
	s.complete(l, q, page, true, now)
	return encodePage(t, page), len(rt.queue) > 0, true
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
		frame, hasMore, ok := scheduleRepair(t, s, rt, limit, t0.Add(10*time.Millisecond))
		require.True(t, ok)
		assert.True(t, hasMore)
		assert.Equal(t, uint64(0), decodePage(frame).GetStart())

		// Repeat within refreshInterval of pass start is suppressed.
		rt.addBatch(s, req0, t0.Add(50*time.Millisecond))
		frame, hasMore, ok = scheduleRepair(t, s, rt, limit, t0.Add(80*time.Millisecond))
		require.True(t, ok)
		assert.True(t, hasMore)
		assert.Equal(t, uint64(1), decodePage(frame).GetStart(), "suppressed repeat must not restart pass")

		// Repeat at refreshInterval after pass start (10ms + 100ms) restarts even though page 2 emitted at 80ms.
		rt.addBatch(s, req0, t0.Add(110*time.Millisecond))
		for want := uint64(0); want < 3; want++ {
			frame, hasMore, ok = scheduleRepair(t, s, rt, limit, t0.Add(120*time.Millisecond+time.Duration(want)*10*time.Millisecond))
			require.True(t, ok)
			assert.Equal(t, want < 2, hasMore)
			assert.Equal(t, want, decodePage(frame).GetStart())
		}

		// Inactive entry suppresses stale repeat during cooldown, then prunes after expiry.
		rt.addBatch(s, req0, t0.Add(150*time.Millisecond))
		_, _, ok = scheduleRepair(t, s, rt, limit, t0.Add(150*time.Millisecond))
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

		frame, hasMore, ok := scheduleRepair(t, s, rt, 256, t0)
		require.True(t, ok)
		assert.False(t, hasMore)
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(frame, &req))
		page := req.GetSequence().GetPages()[0]
		assert.Equal(t, uint64(10), page.GetBase())
		assert.Equal(t, uint64(10), page.GetStart())
		assert.Empty(t, page.GetElements())

		// Deleting the window before promotion drops the pending entry cleanly.
		setHarnessPrefix(h, "ns/ep2", makePrefixSet(0, []uint64{1}))
		require.Empty(t, s.SetBatch(t.Context(), h.spec(), []string{"ns/ep2"}, time.Second))
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges:   []*v2pb.RepairRange{{EndpointId: "ns/ep2", Epoch: 2, From: 0}},
		}, t0)
		require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, "ns/ep2"))
		_, _, ok = scheduleRepair(t, s, rt, 256, t0)
		assert.False(t, ok)
		rt.mu.Lock()
		assert.NotContains(t, rt.entries, repairKey{stateKey: testPrefixStateKey, endpointID: "ns/ep2"})
		rt.mu.Unlock()
	})

	t.Run("epoch_change_drops_pending_repair", func(t *testing.T) {
		s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
		setHarnessPrefix(h, "ns/ep", makePrefixSet(0, []uint64{1}, []uint64{2}))
		require.Empty(t, s.SetBatch(t.Context(), h.spec(), []string{"ns/ep"}, time.Second))
		rt := newRepairTracker()
		rt.addBatch(s, nil, time.Unix(200, 0))
		rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey)}, time.Unix(200, 0))
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges:   []*v2pb.RepairRange{{EndpointId: "ns/ep", Epoch: 1, From: 0}},
		}, time.Unix(200, 0))
		setHarnessPrefix(h, "ns/ep", makePrefixSet(0, []uint64{9}))
		require.Empty(t, s.SetBatch(t.Context(), h.spec(), []string{"ns/ep"}, time.Second))
		_, _, ok := scheduleRepair(t, s, rt, 256, time.Unix(200, 0))
		assert.False(t, ok, "a request for a replaced epoch must not send the new window")
		assert.Empty(t, rt.entries)
		assert.Nil(t, rt.queue)
		assert.True(t, rt.nextPrune.IsZero())
	})

	t.Run("stale_skip_preserves_next_prune", func(t *testing.T) {
		s, h := newSequenceTestSyncer(t, 2*time.Second, 100*time.Millisecond)
		setHarnessPrefix(h, "ns/ep", makePrefixSet(0, []uint64{1}))
		registerPrefixEndpoints(t, s, h, "ns/ep")
		rt := newRepairTracker()
		now := time.Unix(200, 0)
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges:   []*v2pb.RepairRange{{EndpointId: "ns/ep", Epoch: 1, From: 0}},
		}, now)
		require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, "ns/ep"))
		later := now.Add(time.Hour)
		sentinel := repairKey{stateKey: testPrefixStateKey, endpointID: "ns/sentinel"}
		rt.nextPrune = later
		rt.entries[sentinel] = &repairEntry{
			epoch:         1,
			started:       true,
			passStartedAt: now.Add(-time.Minute),
		}
		_, _, ok := scheduleRepair(t, s, rt, maxV2MessageBytes, now)
		assert.False(t, ok)
		assert.True(t, rt.nextPrune.Equal(later), "skipping a stale entry must not trigger early prune")
		assert.Contains(t, rt.entries, sentinel)
	})

	t.Run("waiting_windows_are_served_in_arrival_order", func(t *testing.T) {
		s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
		endpoints := make([]string, 8)
		for i := range endpoints {
			endpoints[i] = fmt.Sprintf("ns/ep-%d", i)
			setHarnessPrefix(h, endpoints[i], makePrefixSet(0, []uint64{uint64(i + 1)}))
		}
		require.Empty(t, s.SetBatch(t.Context(), h.spec(), endpoints, time.Second))
		rt := newRepairTracker()
		now := time.Unix(200, 0)
		request := func(endpointID string) {
			win, ok := s.lookupSequencedWindow(testPrefixStateKey, endpointID)
			require.True(t, ok)
			rt.addBatch(s, &v2pb.RepairRequest{
				StateKey: string(testPrefixStateKey),
				Ranges:   []*v2pb.RepairRange{{EndpointId: endpointID, Epoch: win.epoch, From: 0}},
			}, now)
		}
		for _, ep := range endpoints[:3] {
			request(ep)
		}
		served := make([]string, 0, len(endpoints))
		for i := range endpoints {
			frame, _, ok := scheduleRepair(t, s, rt, 256, now)
			require.True(t, ok)
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(frame, &req))
			served = append(served, req.GetSequence().GetPages()[0].GetEndpointId())
			if i+3 < len(endpoints) {
				request(endpoints[i+3])
			}
		}
		assert.Equal(t, endpoints, served)
		assert.Nil(t, rt.queue)
	})

	t.Run("a_window_finishes_before_the_next_starts", func(t *testing.T) {
		s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
		endpoints := []string{"ns/a", "ns/b", "ns/c"}
		for _, ep := range endpoints {
			setHarnessPrefix(h, ep, makePrefixSet(0, make([]uint64, 10), make([]uint64, 10)))
		}
		require.Empty(t, s.SetBatch(t.Context(), h.spec(), endpoints, time.Second))
		rt := newRepairTracker()
		now := time.Unix(200, 0)
		for _, ep := range endpoints {
			win, ok := s.lookupSequencedWindow(testPrefixStateKey, ep)
			require.True(t, ok)
			rt.addBatch(s, &v2pb.RepairRequest{
				StateKey: string(testPrefixStateKey),
				Ranges:   []*v2pb.RepairRange{{EndpointId: ep, Epoch: win.epoch, From: 0}},
			}, now)
		}
		got := make([]string, 0, 6)
		for range 6 {
			// The limit fits one 80-byte prompt per page.
			frame, _, ok := scheduleRepair(t, s, rt, 128, now)
			require.True(t, ok)
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(frame, &req))
			page := req.GetSequence().GetPages()[0]
			got = append(got, fmt.Sprintf("%s/%d", page.GetEndpointId(), page.GetStart()))
		}
		assert.Equal(t, []string{"ns/a/0", "ns/a/1", "ns/b/0", "ns/b/1", "ns/c/0", "ns/c/1"}, got)
	})

	t.Run("unstarted_front_window_keeps_turn_on_wider_request", func(t *testing.T) {
		s, h := newSequenceTestSyncer(t, 2*time.Second, 100*time.Millisecond)
		setHarnessPrefix(h, "ns/a", makePrefixSet(0, []uint64{1}, []uint64{2}, []uint64{3}))
		setHarnessPrefix(h, "ns/b", makePrefixSet(0, []uint64{1}))
		registerPrefixEndpoints(t, s, h, "ns/a", "ns/b")
		rt := newRepairTracker()
		now := time.Unix(200, 0)
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges: []*v2pb.RepairRange{
				{EndpointId: "ns/a", Epoch: 1, From: 2},
				{EndpointId: "ns/b", Epoch: 2, From: 0},
			},
		}, now)
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges:   []*v2pb.RepairRange{{EndpointId: "ns/a", Epoch: 1, From: 0}},
		}, now)
		frame, _, ok := scheduleRepair(t, s, rt, maxV2MessageBytes, now)
		require.True(t, ok)
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(frame, &req))
		assert.Equal(t, "ns/a", req.GetSequence().GetPages()[0].GetEndpointId())
	})

	t.Run("rolling_window_yields_after_opening_tip", func(t *testing.T) {
		s, h := newSequenceTestSyncer(t, 2*time.Second, 100*time.Millisecond)
		prompt := make([]uint64, 10)
		setHarnessPrefix(h, "ns/a", makePrefixSet(0, prompt, prompt))
		setHarnessPrefix(h, "ns/b", makePrefixSet(0, prompt))
		registerPrefixEndpoints(t, s, h, "ns/a", "ns/b")
		rt := newRepairTracker()
		now := time.Unix(200, 0)
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges: []*v2pb.RepairRange{
				{EndpointId: "ns/a", Epoch: 1, From: 0},
				{EndpointId: "ns/b", Epoch: 2, From: 0},
			},
		}, now)
		got := make([]string, 0, 4)
		for i := range 4 {
			frame, _, ok := scheduleRepair(t, s, rt, 128, now)
			require.True(t, ok)
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(frame, &req))
			page := req.GetSequence().GetPages()[0]
			got = append(got, fmt.Sprintf("%s/%d", page.GetEndpointId(), page.GetStart()))
			if i == 0 {
				setHarnessPrefix(h, "ns/a", makePrefixSet(0, prompt, prompt, prompt))
				registerPrefixEndpoints(t, s, h, "ns/a")
			}
			now = now.Add(60 * time.Millisecond)
		}
		assert.Equal(t, []string{"ns/a/0", "ns/a/1", "ns/b/0", "ns/a/2"}, got)
		// The second turn for ns/a started at t+180ms, so a repeat at t+200ms is suppressed.
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges:   []*v2pb.RepairRange{{EndpointId: "ns/a", Epoch: 1, From: 2}},
		}, time.Unix(200, 0).Add(200*time.Millisecond))
		_, _, ok := scheduleRepair(t, s, rt, 128, time.Unix(200, 0).Add(200*time.Millisecond))
		assert.False(t, ok)
	})

	t.Run("accepted_retry_rewind_yields_to_next_window", func(t *testing.T) {
		s, h := newSequenceTestSyncer(t, 2*time.Second, 100*time.Millisecond)
		prompt := make([]uint64, 10)
		setHarnessPrefix(h, "ns/a", makePrefixSet(0, prompt, prompt))
		setHarnessPrefix(h, "ns/b", makePrefixSet(0, prompt))
		registerPrefixEndpoints(t, s, h, "ns/a", "ns/b")
		rt := newRepairTracker()
		now := time.Unix(200, 0)
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges: []*v2pb.RepairRange{
				{EndpointId: "ns/a", Epoch: 1, From: 0},
				{EndpointId: "ns/b", Epoch: 2, From: 0},
			},
		}, now)
		_, _, ok := scheduleRepair(t, s, rt, 128, now)
		require.True(t, ok)
		now = now.Add(150 * time.Millisecond)
		rt.addBatch(s, &v2pb.RepairRequest{
			StateKey: string(testPrefixStateKey),
			Ranges:   []*v2pb.RepairRange{{EndpointId: "ns/a", Epoch: 1, From: 0}},
		}, now)
		frame, _, ok := scheduleRepair(t, s, rt, 128, now)
		require.True(t, ok)
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(frame, &req))
		assert.Equal(t, "ns/b", req.GetSequence().GetPages()[0].GetEndpointId())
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
			frame, _, ok = scheduleRepair(t, sender, rt, limit, now)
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
		t.Logf("live overlaps: %d", liveOverlaps)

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
	var partial *fwkdl.PartialPublishError
	require.ErrorAs(t, failures["ns/large"], &partial, "the sequenced peer received the value")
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

	// Unchanged republish must keep the epoch (no bump from the partial failure).
	a.syncer.sendMu.Lock()
	wantEpoch := a.syncer.seqSent[testPrefixStateKey]["ns/large"].epoch
	a.syncer.sendMu.Unlock()
	again := a.syncer.SetBatch(t.Context(), ah.spec(), []string{"ns/small", "ns/large"}, time.Second)
	a.syncer.sendMu.Lock()
	gotEpoch := a.syncer.seqSent[testPrefixStateKey]["ns/large"].epoch
	a.syncer.sendMu.Unlock()
	assert.Equal(t, wantEpoch, gotEpoch)
	require.ErrorIs(t, again["ns/large"], errMessageTooLarge)
	assert.ErrorAs(t, again["ns/large"], &partial, "cached failure on an unchanged tick stays partial")
}

// A v1 peer plus a sequenced v2 peer, with no snapshot-only v2 peer: the v1
// oversize failure is partial because the sequenced peer received the value.
func TestV2SequenceSenderMixedV1B2OversizeIsPartial(t *testing.T) {
	v1Peer := newV1OnlyPeer(t, "127.0.0.1:0")
	b2Peer := newV2Replica(t, "b2", "127.0.0.1:0")
	a := newV2Replica(t, "a", "127.0.0.1:0")
	a.peers.set(peerOf("v1", v1Peer.address()), peerOf("b2", b2Peer.address()))
	b2Peer.peers.set(peerOf("a", a.address()))
	waitLinkCap(t, a, "b2", v2CapSequenced)
	require.Eventually(t, func() bool {
		l := a.link("v1")
		return l != nil && l.protocol() == linkProtocolV1 && l.downSince.Load() == 0
	}, eventually, tick)

	ah, bh := newPrefixHarness(), newPrefixHarness()
	registerPrefixEndpoints(t, b2Peer.syncer, bh, "ns/small", "ns/large")
	setHarnessPrefix(ah, "ns/small", makePrefixSet(0, []uint64{1, 2}))
	// Two prompts of about 690 KiB when gob-encoded: above maxMessageBytes
	// (v1 limit), well below the sequenced window limit.
	p1 := make([]uint64, (600<<10)/8)
	for i := range p1 {
		p1[i] = 1<<63 | uint64(i)
	}
	p2 := append([]uint64(nil), p1...)
	p2[0] = 7
	setHarnessPrefix(ah, "ns/large", makePrefixSet(0, p1, p2))

	failures := a.syncer.SetBatch(t.Context(), ah.spec(), []string{"ns/small", "ns/large"}, time.Second)
	require.ErrorIs(t, failures["ns/large"], errMessageTooLarge)
	var partial *fwkdl.PartialPublishError
	require.ErrorAs(t, failures["ns/large"], &partial, "the sequenced peer received the value")
	assert.NotContains(t, failures, "ns/small")
}

func TestV2SequenceSenderSmallFrameFallsBackToSnapshot(t *testing.T) {
	resetSequencedMetrics()
	t.Cleanup(resetSequencedMetrics)
	srv := newRecordingV2Server(t, "small", 4096,
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	a := newV2Replica(t, "a", "127.0.0.1:0")
	require.NoError(t, registerMetrics(prometheus.NewRegistry(), a.syncer))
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
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(seqRepairRequestsHandled.WithLabelValues("ignored")) == 1
	}, eventually, tick)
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
						if !slices.Equal(got.Prompts[k], want.Prompts[k]) {
							return false
						}
					}
				}
			}
		}
		return true
	}, 5*time.Second, 15*time.Millisecond)
}

func TestV2SchedulerSequenceExactSize(t *testing.T) {
	const limit = 20000
	s, links, q := scheduledLinks(t, 1)
	links[0].v2MaxFrame.Store(limit)
	now := time.Now()
	for _, words := range []int{0, 15, 16, 2047, 2048} {
		job := &transfer{id: [2]string{"prefix", "ns/ep"}, kind: transferSequence, epoch: 1, tip: 1, val: makePrefixSet(0, make([]uint64, words))}
		job.elemSizes = sequenceElementSizes(job.val, 0, 1)
		q.offer(job, false)
		s.schedule(now)
		page := takePage(t, q)
		header := v2SequencePageHeaderSize(job.id[1], 1, 0, 0)
		predicted := v2SequenceFrameSize(v2StringFieldSize(job.id[0]) + v2SequencePageEntrySize(header+v2SequenceElemSize(words*8)))
		require.Equal(t, words*8, page.entry(0).payload)
		require.Len(t, encodePage(t, page), predicted)
		s.complete(links[0], q, page, true, now)
	}
	q.offer(&transfer{id: [2]string{"prefix", "ns/marker"}, kind: transferSequence, epoch: 1, base: 5, from: 5, tip: 5}, false)
	set := makePrefixSet(0, make([]uint64, 16), make([]uint64, 2050), make([]uint64, 2050))
	q.offer(&transfer{id: [2]string{"prefix", "ns/big"}, kind: transferSequence, epoch: 2, tip: 3, val: set, elemSizes: sequenceElementSizes(set, 0, 3)}, false)
	for range 2 {
		s.schedule(now)
		page := takePage(t, q)
		require.LessOrEqual(t, len(encodePage(t, page)), limit)
		var req v2pb.SyncRequest
		require.NoError(t, proto.Unmarshal(encodePage(t, page), &req))
		require.Equal(t, proto.Size(&req), len(encodePage(t, page)))
		s.complete(links[0], q, page, true, now)
	}
	require.Empty(t, q.index)
	id := strings.Repeat("x", maxV2MessageBytes)
	require.ErrorIs(t, s.SetBatch(t.Context(), newPrefixHarness().spec(), []string{id}, 0)[id], errMessageTooLarge)
}

func newSenderTestLink(capMode int32, maxFrame int64) *peerLink {
	link := &peerLink{}
	link.setProtocol(linkProtocolV2)
	link.v2MaxFrame.Store(maxFrame)
	link.v2Cap.Store(capMode)
	return link
}

type hookedSequencedValue struct {
	fwkdl.SequencedValue
	onElementSize func()
}

func (h *hookedSequencedValue) ElementSize(gen uint64) int {
	h.onElementSize()
	return h.SequencedValue.ElementSize(gen)
}

type hookedEncodePrefix struct {
	*trackedPrefix
	onEncode func()
}

func (h *hookedEncodePrefix) GobEncode() ([]byte, error) {
	h.onEncode()
	return h.trackedPrefix.GobEncode()
}

func TestV2SequenceSenderReadUnlocksAndCancelsMidBatch(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Second, 100*time.Millisecond)
	reads := 0
	lockSpec := trackedPrefixSpec(h, nil, func() {
		reads++
		require.True(t, s.sendMu.TryLock(), "sendMu held during Read")
		s.sendMu.Unlock()
		require.True(t, s.recvMu.TryLock(), "recvMu held during Read")
		s.recvMu.Unlock()
	})
	require.Empty(t, s.SetBatch(t.Context(), lockSpec, []string{"ns/a", "ns/b"}, time.Second))
	assert.Equal(t, 2, reads)

	// Cancel during the first Read so SetBatch enters setBatchSequencedV2 and stops before reading ns/b.
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	reads = 0
	cancelSpec := trackedPrefixSpec(h, nil, func() {
		reads++
		cancel()
	})
	failures := s.SetBatch(ctx, cancelSpec, []string{"ns/a", "ns/b"}, time.Second)
	assert.ErrorIs(t, failures["ns/a"], context.Canceled)
	assert.ErrorIs(t, failures["ns/b"], context.Canceled)
	assert.Equal(t, 1, reads)
}

func TestV2SequenceSenderOversizedSnapshotCache(t *testing.T) {
	s, h := newSequenceTestSyncer(t, 30*time.Second, 10*time.Second)
	snap := newSenderTestLink(v2CapSnapshot, 4096)
	links := []*peerLink{snap}
	s.linkList.Store(&links)

	var gobEncodes atomic.Int64
	spec := trackedPrefixSpec(h, &gobEncodes, nil)
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, make([]uint64, 8192)))
	for range 3 {
		failures := s.SetBatch(t.Context(), spec, []string{testEndpointID}, time.Second)
		require.ErrorIs(t, failures[testEndpointID], errMessageTooLarge)
	}
	assert.Equal(t, int64(1), gobEncodes.Load(), "an unchanged oversized window must encode once")

	sv := s.sent[testPrefixStateKey][testEndpointID]
	require.NotNil(t, sv)
	assert.Empty(t, sv.data, "rejected snapshot payload must not be retained")

	// Aging past refreshInterval with the same limit must not re-encode.
	sv.sentAt = time.Now().Add(-time.Minute)
	setHarnessPrefix(h, "ns/other", makePrefixSet(0, []uint64{1}))
	for _, ids := range [][]string{{testEndpointID}, {"ns/other", testEndpointID}, {testEndpointID, "ns/other"}} {
		failures := s.SetBatch(t.Context(), spec, ids, time.Second)
		require.Len(t, failures, 1)
		require.ErrorIs(t, failures[testEndpointID], errMessageTooLarge)
	}
	assert.Equal(t, int64(2), gobEncodes.Load())

	// Raising the peer frame limit retries and clears the cached failure.
	snap.v2MaxFrame.Store(maxV2MessageBytes)
	require.Empty(t, s.SetBatch(t.Context(), spec, []string{testEndpointID}, time.Second))
	assert.Equal(t, int64(3), gobEncodes.Load())
	assert.Nil(t, s.seqSent[testPrefixStateKey][testEndpointID].failure)

	// Dropping the limit caches a failure again, and losing the snapshot peer clears both sent and failure.
	snap.v2MaxFrame.Store(4096)
	setHarnessPrefix(h, testEndpointID, makePrefixSet(1, make([]uint64, 8192)))
	failures := s.SetBatch(t.Context(), spec, []string{testEndpointID}, time.Second)
	require.ErrorIs(t, failures[testEndpointID], errMessageTooLarge)
	empty := []*peerLink{}
	s.linkList.Store(&empty)
	require.Empty(t, s.SetBatch(t.Context(), spec, []string{testEndpointID}, time.Second))
	assert.Nil(t, s.sent[testPrefixStateKey])
	assert.Nil(t, s.seqSent[testPrefixStateKey][testEndpointID].failure)
}

func TestV2SequenceSenderPeerSnapshotRecovery(t *testing.T) {
	for _, mode := range []string{"no_peers", "only_sequenced", "higher_limit", "mixed"} {
		t.Run(mode, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, 30*time.Second, 10*time.Second)
			snap := newSenderTestLink(v2CapSnapshot, 4096)
			initial := []*peerLink{snap}
			s.linkList.Store(&initial)
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, make([]uint64, 8192)))
			spec := h.spec()
			require.ErrorIs(t, s.Set(t.Context(), spec, testEndpointID), errMessageTooLarge)

			seq := newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
			switch mode {
			case "no_peers":
				next := []*peerLink{}
				s.linkList.Store(&next)
			case "only_sequenced":
				next := []*peerLink{seq}
				s.linkList.Store(&next)
				s.enqueueSequenceMarkersTo(seq, seq.queue.Load())
			case "higher_limit":
				next := []*peerLink{newSenderTestLink(v2CapSnapshot, maxV2MessageBytes)}
				s.linkList.Store(&next)
			case "mixed":
				next := []*peerLink{snap, seq}
				s.linkList.Store(&next)
				s.enqueueSequenceMarkersTo(seq, seq.queue.Load())
			}
			for range 3 {
				err := s.Set(t.Context(), spec, testEndpointID)
				if mode == "mixed" {
					require.ErrorIs(t, err, errMessageTooLarge)
				} else {
					require.NoError(t, err)
				}
			}
			_, _, ok := s.PeerSnapshot(spec, testEndpointID)
			assert.True(t, ok, "cache entry must be registered after publish becomes valid")
		})
	}
}

func TestV2SequenceSenderSnapshotDisconnectBetweenPasses(t *testing.T) {
	for _, tc := range []string{"stale_data", "stale_error"} {
		t.Run(tc, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, 30*time.Second, 10*time.Second)
			snap := newSenderTestLink(v2CapSnapshot, 4096)
			links := []*peerLink{snap}
			s.linkList.Store(&links)
			spec := h.spec()
			setHarnessPrefix(h, "ns/b", makePrefixSet(0, []uint64{1}))
			ids := []string{"ns/b"}
			if tc == "stale_error" {
				setHarnessPrefix(h, "ns/a", makePrefixSet(0, make([]uint64, 8192)))
				ids = []string{"ns/a", "ns/b"}
			}
			errs := s.SetBatch(t.Context(), spec, ids, time.Second)
			if tc == "stale_error" {
				require.ErrorIs(t, errs["ns/a"], errMessageTooLarge)
			} else {
				require.Empty(t, errs)
			}
			oldData := append([]byte(nil), s.sent[testPrefixStateKey]["ns/b"].data...)

			setHarnessPrefix(h, "ns/b", makePrefixSet(0, []uint64{1}, []uint64{2}))
			nextSpec := spec
			nextSpec.Read = func(id string) fwkdl.Cloneable {
				v := spec.Read(id).(fwkdl.SequencedValue)
				if id != "ns/b" {
					return v
				}
				return &hookedSequencedValue{
					SequencedValue: v,
					onElementSize: func() {
						empty := []*peerLink{}
						s.linkList.Store(&empty)
					},
				}
			}
			require.Empty(t, s.SetBatch(t.Context(), nextSpec, ids, time.Second))

			s.linkList.Store(&links)
			require.NoError(t, s.Set(t.Context(), spec, "ns/b"))
			assert.NotEqual(t, oldData, s.sent[testPrefixStateKey]["ns/b"].data)
		})
	}
}

func TestV2SequenceSenderLateSequenceAfterDelete(t *testing.T) {
	for _, tc := range []string{"delete", "recreate"} {
		t.Run(tc, func(t *testing.T) {
			s, links, q := scheduledLinks(t, 1)
			require.NoError(t, s.Set(t.Context(), newLoads().spec(), "busy"))
			h := newPrefixHarness()
			setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{7}))
			spec := h.spec()
			calls := 0
			spec.Read = func(string) fwkdl.Cloneable {
				return &hookedSequencedValue{SequencedValue: makePrefixSet(0, []uint64{1}), onElementSize: func() {
					calls++
					if calls == 2 {
						require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, testEndpointID))
						if tc == "recreate" {
							require.NoError(t, s.Set(t.Context(), h.spec(), testEndpointID))
						}
					}
				}}
			}
			require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
			require.NoError(t, sendTestPage(s, &sentFrames{}, links[0], q, takePage(t, q)))
			sink := &sentFrames{}
			for len(q.ready) > 0 {
				require.NoError(t, sendTestPage(s, sink, links[0], q, takePage(t, q)))
			}
			require.NotEmpty(t, sink.frames)
			removed := deletedIDs(t, sink.frames[:1], maxV2MessageBytes)
			require.Equal(t, []string{testEndpointID}, removed)
			dst, dh := newSequenceTestSyncer(t, time.Minute, time.Second)
			registerPrefixEndpoints(t, dst, dh, testEndpointID)
			active, _ := dst.applySequenceBatchV2(testPrefixStateKey, "peer", "pod", []*v2pb.SequencePage{{EndpointId: testEndpointID, Epoch: 1, Elements: [][]byte{encodePrompt(1)}}}, 1, time.Now())
			require.True(t, active)
			require.True(t, dst.applySnapshotV2(testPrefixStateKey, "peer", "pod", nil, removed, 1, time.Now()))
			snap, _, ok := dst.PeerSnapshot(dh.spec(), testEndpointID)
			require.True(t, ok)
			require.Empty(t, snap.(*attrprefix.PrefixHashSet).Prompts)
			if tc == "delete" {
				require.Len(t, sink.frames, 1)
				require.Empty(t, s.seqSent[testPrefixStateKey])
				return
			}
			require.Len(t, sink.frames, 2)
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(sink.frames[1], &req))
			page := req.GetSequence().GetPages()[0]
			require.Equal(t, uint64(2), page.GetEpoch())
			require.Equal(t, [][]byte{encodePrompt(7)}, page.GetElements())
		})
	}
}

func TestV2SequenceSenderLateSnapshotAfterDelete(t *testing.T) {
	for _, tc := range []string{"delete", "replace"} {
		t.Run(tc, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, 30*time.Second, 10*time.Second)
			snap := newSenderTestLink(v2CapSnapshot, 4096)
			links := []*peerLink{snap}
			s.linkList.Store(&links)
			q := snap.queue.Load()
			require.NoError(t, s.Set(t.Context(), newLoads().spec(), "busy"))
			setHarnessPrefix(h, "ns/a", makePrefixSet(0, []uint64{7}))
			spec := h.spec()
			spec.Read = func(string) fwkdl.Cloneable {
				p := makePrefixSet(0, []uint64{1})
				if tc == "replace" {
					p = makePrefixSet(0, make([]uint64, 8192))
				}
				return &hookedEncodePrefix{
					trackedPrefix: &trackedPrefix{PrefixHashSet: p},
					onEncode: func() {
						require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, "ns/a"))
						if tc == "replace" {
							require.NoError(t, s.Set(t.Context(), h.spec(), "ns/a"))
						}
					},
				}
			}
			err := s.Set(t.Context(), spec, "ns/a")
			require.NoError(t, sendTestPage(s, &sentFrames{}, snap, q, takePage(t, q)))
			sink := &sentFrames{}
			for len(q.ready) > 0 {
				require.NoError(t, sendTestPage(s, sink, snap, q, takePage(t, q)))
			}
			require.NotEmpty(t, sink.frames)
			require.Equal(t, []string{"ns/a"}, deletedIDs(t, sink.frames[:1], 4096))
			if tc == "delete" {
				require.NoError(t, err)
				require.Len(t, sink.frames, 1)
				_, _, ok := s.PeerSnapshot(spec, "ns/a")
				assert.False(t, ok, "late snapshot must not resurrect a deleted endpoint")
				assert.Empty(t, s.sent[testPrefixStateKey])
				return
			}
			require.Len(t, sink.frames, 2)
			var req v2pb.SyncRequest
			require.NoError(t, proto.Unmarshal(sink.frames[1], &req))
			require.Equal(t, s.sent[testPrefixStateKey]["ns/a"].data, req.GetSnapshot().GetValues()[0].GetPayload())
			require.ErrorIs(t, err, errMessageTooLarge)
			require.NoError(t, s.Set(t.Context(), h.spec(), "ns/a"))
		})
	}
}

func TestV2SequenceSenderDuplicateEndpointPreservesReadError(t *testing.T) {
	s, h := newSequenceTestSyncer(t, 30*time.Second, 10*time.Second)
	calls := 0
	spec := fwkdl.CrossReplicaSpec{
		StateKey: testPrefixStateKey,
		Read: func(string) fwkdl.Cloneable {
			calls++
			if calls == 1 {
				return makePrefixSet(0, []uint64{1})
			}
			return &blob{Data: []byte("not-sequenced")}
		},
		Aggregate: h.spec().Aggregate,
	}
	failures := s.SetBatch(t.Context(), spec, []string{"ns/a", "ns/a"}, time.Second)
	assert.Contains(t, failures, "ns/a")
}

func TestV2SingleOwnerKeySendsSequencedValuesWhole(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	b := newV2Replica(t, "b", "127.0.0.1:0")
	mesh(a, b)
	prompts := [][]uint64{{1, 2}, {3}}
	specOf := func(owned string) fwkdl.CrossReplicaSpec {
		spec := newPrefixHarness().spec()
		spec.Ownership = fwkdl.OwnershipSingleOwner
		spec.Read = func(endpointID string) fwkdl.Cloneable {
			if endpointID != owned {
				return nil
			}
			return makePrefixSet(0, prompts...)
		}
		return spec
	}
	endpointIDs := []string{testEndpointID, "x/other"}
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		require.Empty(c, a.syncer.SetBatch(t.Context(), specOf(testEndpointID), endpointIDs, time.Second))
		require.Empty(c, b.syncer.SetBatch(t.Context(), specOf("x/other"), endpointIDs, time.Second))
		value, ok, err := b.syncer.Get(t.Context(), specOf("x/other"), testEndpointID)
		require.NoError(c, err)
		require.True(c, ok)
		assert.Equal(c, prompts, value.(*attrprefix.PrefixHashSet).Prompts)
	}, eventually, tick)
}

func TestV2SequenceSenderPartialSendDoesNotSuppressHeartbeat(t *testing.T) {
	s, h := newSequenceTestSyncer(t, 30*time.Second, 10*time.Second)
	snap := newSenderTestLink(v2CapSnapshot, 4096)
	seq := newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
	links := []*peerLink{snap, seq}
	s.linkList.Store(&links)
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, make([]uint64, 8192)))
	require.ErrorIs(t, s.Set(t.Context(), h.spec(), testEndpointID), errMessageTooLarge)

	s.sendHeartbeatsDue(time.Now())
	q := snap.queue.Load()
	require.Len(t, q.ch, 1)
	var req v2pb.SyncRequest
	require.NoError(t, proto.Unmarshal((<-q.ch).data, &req))
	assert.NotNil(t, req.GetHeartbeat())
}

func TestV2DeleteHoldsSendMuWhileQueueing(t *testing.T) {
	var s *P2PSyncer
	seen := false
	held := false
	ctx := log.IntoContext(t.Context(), funcr.New(func(_, _ string) {
		seen = true
		if s.sendMu.TryLock() {
			s.sendMu.Unlock()
		} else {
			held = true
		}
	}, funcr.Options{}))
	s = newP2PSyncer(ctx, "p2p", "a", "", "", 30*time.Second, 10*time.Second)
	t.Cleanup(s.close)
	s.protocolVersion = protocolVersionV2
	h := newPrefixHarness()
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{1}))
	registerPrefixEndpoints(t, s, h, testEndpointID)

	full := newSenderTestLink(v2CapUnknown, maxV2MessageBytes)
	open := newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
	for i := range sendQueueLimit {
		full.queue.Load().offer(&transfer{id: [2]string{"other", strconv.Itoa(i)}, priority: true, isDelete: true}, false)
	}
	links := []*peerLink{full, open}
	s.linkList.Store(&links)

	require.NoError(t, s.Delete(ctx, testPrefixStateKey, testEndpointID))
	require.True(t, seen)
	assert.True(t, held, "sendMu must stay held while queueing deletes")

	registerPrefixEndpoints(t, s, h, testEndpointID)
	q := open.queue.Load()
	require.Len(t, q.ready, 1)
	require.Len(t, q.index, 2)
	require.Equal(t, 1, q.deletes)
	var first, second v2pb.SyncRequest
	p := takePage(t, q)
	require.NoError(t, proto.Unmarshal(encodePage(t, p), &first))
	s.complete(open, q, p, true, time.Now())
	s.schedule(time.Now())
	require.NoError(t, proto.Unmarshal(encodePage(t, takePage(t, q)), &second))
	assert.Equal(t, []string{testEndpointID}, first.GetSnapshot().GetDeleted())
	assert.Equal(t, uint64(2), second.GetSequence().GetPages()[0].GetEpoch())
}

func TestV2SyncLinkSendsWhatThePeerSupports(t *testing.T) {
	tests := []struct {
		name    string
		capMode int32
		want    []string
	}{
		{name: "snapshot", capMode: v2CapSnapshot, want: []string{"x/load", "ns/window"}},
		// Markers cover ns/window on a sequenced link.
		{name: "sequenced", capMode: v2CapSequenced, want: []string{"x/load"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
			loads := newLoads()
			healthy := newSenderTestLink(v2CapSnapshot, minV2FrameBytes)
			s.linkList.Store(&[]*peerLink{healthy})
			loads.set("x/load", 5)
			require.Empty(t, s.SetBatch(t.Context(), loads.spec(), []string{"x/load"}, time.Second))

			setHarnessPrefix(h, "ns/window", makePrefixSet(0, []uint64{1}))
			setHarnessPrefix(h, "ns/too-large", makePrefixSet(0, make([]uint64, 8192)))
			failures := s.SetBatch(t.Context(), h.spec(), []string{"ns/window", "ns/too-large"}, time.Second)
			require.Len(t, failures, 1)
			require.ErrorIs(t, failures["ns/too-large"], errMessageTooLarge)
			q := healthy.queue.Load()
			inspect := func() (*dispatch, *transfer) {
				t.Helper()
				s.outbound.mu.Lock()
				defer s.outbound.mu.Unlock()
				require.Empty(t, q.ch)
				grant := takePage(t, q)
				q.ready <- grant
				require.Same(t, grant.primary, q.inFlight)
				require.Len(t, q.index, 1)
				key := transferKey{id: s.cacheKey(testPrefixStateKey, "ns/window")}
				require.Contains(t, q.index, key)
				return grant, q.at(q.index[key])
			}
			grant, queued := inspect()
			payload := bytes.Clone(queued.payload)
			load := encodePage(t, grant)

			stream := &sentFrames{}
			reopened := newSenderTestLink(tt.capMode, maxV2MessageBytes)
			s.linkList.Store(&[]*peerLink{healthy, reopened})
			require.NoError(t, syncTestLink(t, s, stream, reopened))
			got := make([]string, 0, len(tt.want))
			for _, frame := range stream.frames {
				var req v2pb.SyncRequest
				require.NoError(t, proto.Unmarshal(frame, &req))
				for _, ev := range req.GetSnapshot().GetValues() {
					got = append(got, ev.GetEndpointId())
				}
			}
			assert.ElementsMatch(t, tt.want, got)
			after, job := inspect()
			require.Same(t, queued, job)
			require.Same(t, grant, after)
			assert.Equal(t, payload, job.payload)
			assert.Equal(t, load, encodePage(t, after))
		})
	}
}

func TestV2SyncLinkDropsQueuedPagesForSnapshotPeer(t *testing.T) {
	s, _ := newSequenceTestSyncer(t, time.Minute, time.Second)
	link := newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
	s.linkList.Store(&[]*peerLink{link})
	h := newPrefixHarness()
	setHarnessPrefix(h, "ns/kept", makePrefixSet(0, []uint64{1}))
	setHarnessPrefix(h, "ns/deleted", makePrefixSet(0, []uint64{2}))
	require.Empty(t, s.SetBatch(t.Context(), h.spec(), []string{"ns/kept", "ns/deleted"}, time.Second))
	require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, "ns/deleted"))
	q := link.queue.Load()
	require.Len(t, q.ready, 1)
	require.Equal(t, transferSequence, q.inFlight.kind)
	require.Len(t, q.index, 1)
	require.True(t, q.next().isDelete)
	q.discardGrants(&s.outbound)

	// The peer restarts as a version without sequenced sync.
	link.v2Cap.Store(v2CapSnapshot)
	stream := &sentFrames{}
	require.NoError(t, syncTestLink(t, s, stream, link))
	require.Len(t, stream.frames, 1)
	var req v2pb.SyncRequest
	require.NoError(t, proto.Unmarshal(stream.frames[0], &req))
	assert.Equal(t, []string{"ns/deleted"}, req.GetSnapshot().GetDeleted())

	require.Empty(t, s.SetBatch(t.Context(), h.spec(), []string{"ns/kept"}, time.Second))
	require.Len(t, q.ready, 1, "the next publish sends the window as a snapshot")
	req.Reset()
	require.NoError(t, proto.Unmarshal(encodePage(t, takePage(t, q)), &req))
	require.Len(t, req.GetSnapshot().GetValues(), 1)
	assert.Equal(t, "ns/kept", req.GetSnapshot().GetValues()[0].GetEndpointId())
}
