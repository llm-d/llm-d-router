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
	"context"
	"fmt"
	"io"
	"math"
	"slices"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

// frameStream is the server side of a v2 stream whose client sends encoded frames.
type frameStream struct {
	grpc.ServerStream
	ctx    context.Context
	frames []byte
	sent   []*v2pb.SyncResponse
}

func (f *frameStream) Context() context.Context { return f.ctx }

func (f *frameStream) Send(response *v2pb.SyncResponse) error {
	f.sent = append(f.sent, response)
	return nil
}

func (f *frameStream) Recv() (*v2pb.SyncRequest, error) {
	frame, n := protowire.ConsumeBytes(f.frames)
	if n < 0 {
		return nil, io.EOF
	}
	f.frames = f.frames[n:]
	request := &v2pb.SyncRequest{}
	return request, preencodedProtoCodec{}.Unmarshal(frame, request)
}

// encodeFrames returns requests as the frames of a frameStream.
func encodeFrames(t testing.TB, requests ...*v2pb.SyncRequest) []byte {
	t.Helper()
	var frames []byte
	for _, request := range requests {
		frame, err := proto.Marshal(request)
		require.NoError(t, err)
		frames = protowire.AppendBytes(frames, frame)
	}
	return frames
}

func helloRequest(replica string) *v2pb.SyncRequest {
	return &v2pb.SyncRequest{Body: &v2pb.SyncRequest_Hello{Hello: &v2pb.Hello{
		ReplicaId: replica, PodName: replica,
		Capabilities: []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED},
	}}}
}

func sequenceRequest(pages ...*v2pb.SequencePage) *v2pb.SyncRequest {
	return &v2pb.SyncRequest{Body: &v2pb.SyncRequest_Sequence{Sequence: &v2pb.SequenceBatch{StateKey: string(testPrefixStateKey), Pages: pages}}}
}

// requireSequencedAccounting checks every sequenced value that s received against the bytes that s
// charges for it, and the sums against the limits.
func requireSequencedAccounting(t *testing.T, s *P2PSyncer) {
	t.Helper()
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	total, byPeer := int64(0), map[string]int64{}
	for key, byEndpoint := range s.received {
		for endpointID, received := range byEndpoint {
			for replica, value := range received.byReplica {
				if value.seq == nil {
					continue
				}
				var want int64
				if !value.seq.rejected {
					sequence, ok := value.value.(fwkdl.SequencedValue)
					require.True(t, ok, "%s of %s from %s has no value", key, endpointID, replica)
					want, ok = sequencedValueBytes(sequence, math.MaxInt64)
					require.True(t, ok, "%s of %s from %s is no window", key, endpointID, replica)
				} else {
					require.Nil(t, value.value, "%s of %s from %s retained a value after rejection", key, endpointID, replica)
				}
				require.Equal(t, want, value.seq.bytes)
				require.LessOrEqual(t, want, s.seqLimits.window)
				if want > 0 {
					byPeer[replica] += want
					total += want
				}
			}
		}
	}
	require.Equal(t, total, s.seqTotalBytes)
	require.Equal(t, byPeer, s.seqPeerBytes)
	require.LessOrEqual(t, total, s.seqLimits.total)
	for replica, bytes := range byPeer {
		require.LessOrEqual(t, bytes, s.seqLimits.peer, replica)
	}
}

// FuzzV2Sync feeds the server the frames of two peers. Whatever they hold, the server must not panic,
// and it must charge exactly the windows that it keeps.
func FuzzV2Sync(f *testing.F) {
	page := func(endpointID string, epoch, base, start uint64, elements ...[]byte) *v2pb.SequencePage {
		return &v2pb.SequencePage{EndpointId: endpointID, Epoch: epoch, Base: base, Start: start, Elements: elements}
	}
	growing := encodeFrames(f,
		sequenceRequest(page(testEndpointID, 1, 0, 0, encodePrompt(1), encodePrompt(1, 2)), page("ep-2", 1, 5, 5, encodePrompt(7))),
		sequenceRequest(page(testEndpointID, 1, 1, 2, encodeRetract(1), encodePrompt(3))),
		sequenceRequest(page(testEndpointID, 1, 1, 4)),
		&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Heartbeat{Heartbeat: &v2pb.Heartbeat{}}})
	gap := encodeFrames(f,
		sequenceRequest(page(testEndpointID, 1, 0, 2, encodePrompt(3))),
		sequenceRequest(page(testEndpointID, 1, 0, 0, encodePrompt(1), encodePrompt(2), encodePrompt(3))),
		sequenceRequest(page(testEndpointID, 2, 9, 9, encodePrompt(4))),
		sequenceRequest(page(testEndpointID, 3, math.MaxUint64-1, math.MaxUint64-1, encodePrompt(5), encodePrompt(6))))
	payload, err := crossreplica.EncodeValue(makePrefixSet(0, []uint64{1}))
	require.NoError(f, err)
	// The snapshot replaces one of the peer's windows and deletes the other.
	snapshot := slices.Concat(growing, encodeFrames(f,
		&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Snapshot{Snapshot: &v2pb.SnapshotBatch{
			StateKey: string(testPrefixStateKey), Values: []*v2pb.EndpointValue{{EndpointId: testEndpointID, Payload: payload}}, Deleted: []string{"ep-2"},
		}}},
		&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Leaving{Leaving: &v2pb.Leaving{}}}))
	overLimit := encodeFrames(f, sequenceRequest(page(testEndpointID, 1, 0, 0, encodePrompt(make([]uint64, 200)...))))
	for _, frames := range [][]byte{growing, gap, snapshot, overLimit} {
		f.Add(frames, growing)
	}

	f.Fuzz(func(t *testing.T, first, second []byte) {
		s, h := newSequenceTestSyncer(t, 5*time.Second, 100*time.Millisecond)
		s.seqLimits = sequencedLimits{window: 1024, peer: 1536, total: 2048}
		registerPrefixEndpoints(t, s, h, testEndpointID, "ep-2")

		for i, frames := range [][]byte{first, second} {
			hello := encodeFrames(t, helloRequest(fmt.Sprintf("peer-%d", i)))
			stream := &frameStream{ctx: t.Context(), frames: append(hello, frames...)}
			_ = (&v2Server{syncer: s}).Sync(stream)

			require.NotNil(t, stream.sent[0].GetHelloAck())
			requireSequencedAccounting(t, s)
		}
	})
}

// FuzzV2RepairRequest serves whatever ranges a peer asks for. A peer cannot ask for an element that
// the published window does not hold, and the tracker must run dry.
func FuzzV2RepairRequest(f *testing.F) {
	encode := func(ranges ...*v2pb.RepairRange) []byte {
		frame, err := proto.Marshal(&v2pb.SyncResponse{Body: &v2pb.SyncResponse_Repair{
			Repair: &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: ranges},
		}})
		require.NoError(f, err)
		return frame
	}
	// The sender counts its epochs, so testEndpointID is at epoch 1 and ep-2 at epoch 2.
	f.Add(encode(&v2pb.RepairRange{EndpointId: testEndpointID, Epoch: 1}, &v2pb.RepairRange{EndpointId: "ep-2", Epoch: 2, From: 6}))
	f.Add(encode(&v2pb.RepairRange{EndpointId: testEndpointID, Epoch: 1, From: 4}, &v2pb.RepairRange{EndpointId: testEndpointID, Epoch: 1, From: 2}))
	f.Add(encode(&v2pb.RepairRange{EndpointId: "ep-2", Epoch: 2, From: math.MaxUint64}, &v2pb.RepairRange{EndpointId: "ep-3", Epoch: 1}, &v2pb.RepairRange{EndpointId: "ep-2", Epoch: 3}))

	f.Fuzz(func(t *testing.T, frame []byte) {
		response := &v2pb.SyncResponse{}
		if (preencodedProtoCodec{}).Unmarshal(frame, response) != nil {
			t.Skip("not a v2 response")
		}
		s, h := newSequenceTestSyncer(t, 5*time.Second, 100*time.Millisecond)
		windows := map[string]*attrprefix.PrefixHashSet{
			testEndpointID: makePrefixSet(2, []uint64{1}, []uint64{1, 2}, []uint64{3}, []uint64{4, 5, 6}),
			"ep-2":         makePrefixSet(5, []uint64{7}, []uint64{8, 9}),
		}
		for endpointID, window := range windows {
			setHarnessPrefix(h, endpointID, window)
		}
		registerPrefixEndpoints(t, s, h, testEndpointID, "ep-2")
		epochs := map[string]uint64{testEndpointID: 1, "ep-2": 2}
		// One element fills a frame, so a range takes several.
		link, tracker := newSenderTestLink(v2CapSequenced, 64), newRepairTracker()
		q := link.queue.Load()
		link.repairs.Store(tracker)
		s.linkList.Store(&[]*peerLink{link})
		now := time.Now()

		tracker.addBatch(s, response.GetRepair(), now)

		for sent := 0; tracker.pending.Load(); sent++ {
			require.Less(t, sent, 100, "the repairs of two windows with six elements do not end")
			s.promoteRepairs(link, q, tracker, now)
			s.schedule(now)
			if len(q.ready) == 0 {
				continue
			}
			page := takePage(t, q)
			served := &v2pb.SyncRequest{}
			require.NoError(t, proto.Unmarshal(encodePage(t, page), served))
			s.complete(link, q, page, true, now)
			for _, p := range served.GetSequence().GetPages() {
				window := windows[p.GetEndpointId()]
				require.NotNil(t, window)
				require.Equal(t, epochs[p.GetEndpointId()], p.GetEpoch())
				require.Equal(t, window.SequenceBase(), p.GetBase())
				require.GreaterOrEqual(t, p.GetStart(), window.SequenceBase())
				require.NotEmpty(t, p.GetElements())
				for i, element := range p.GetElements() {
					generation := p.GetStart() + uint64(i)
					require.Less(t, generation, window.SequenceTip())
					require.Equal(t, window.AppendElement(nil, generation), element)
				}
			}
		}
		require.Empty(t, tracker.queue)
	})
}

// FuzzV2SequencePageSize checks the sizes that the sender plans frames with against protobuf's own
// encoding, which has to come back as it was.
func FuzzV2SequencePageSize(f *testing.F) {
	f.Add("ns/pod", uint64(1), uint64(0), uint64(0), []byte{1}, []byte(nil))
	f.Add("", uint64(math.MaxUint64), uint64(127), uint64(128), []byte(nil), make([]byte, 128))
	f.Add("ep", uint64(1<<35), uint64(1<<14), uint64(math.MaxUint64), make([]byte, 127), make([]byte, 1<<14))

	f.Fuzz(func(t *testing.T, endpointID string, epoch, base, start uint64, first, second []byte) {
		if !utf8.ValidString(endpointID) {
			t.Skip("protobuf refuses the endpoint ID")
		}
		page := &v2pb.SequencePage{EndpointId: endpointID, Epoch: epoch, Base: base, Start: start, Elements: [][]byte{first, second}}
		pageSize := v2SequencePageHeaderSize(endpointID, epoch, base, start) + v2SequenceElemSize(len(first)) + v2SequenceElemSize(len(second))
		require.Equal(t, proto.Size(page), pageSize)

		frame, err := marshalSequenceBatch(string(testPrefixStateKey), []*v2pb.SequencePage{page, page})

		require.NoError(t, err)
		batchSize := v2StringFieldSize(string(testPrefixStateKey)) + 2*v2SequencePageEntrySize(pageSize)
		require.Len(t, frame, v2SequenceFrameSize(batchSize))
		request := &v2pb.SyncRequest{}
		require.NoError(t, preencodedProtoCodec{}.Unmarshal(frame, request))
		require.Len(t, request.GetSequence().GetPages(), 2)
		for _, decoded := range request.GetSequence().GetPages() {
			require.True(t, proto.Equal(page, decoded))
		}
	})
}
