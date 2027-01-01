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
	"errors"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

const (
	gatedPayload        = "gated"
	gatedErrorPayload   = "gated error"
	gatedPanicPayload   = "gated panic"
	decoderPanicPayload = "decoder panic"
	otherEndpointID     = "other-endpoint"
)

// gatedValue blocks the decode of a gated payload until activeDecodeGate opens.
// The decodes of gatedErrorPayload and gatedPanicPayload then fail.
type gatedValue struct{ data string }

type decodeGate struct {
	entered chan struct{}
	open    chan struct{}
}

var activeDecodeGate *decodeGate

func (v *gatedValue) Clone() fwkdl.Cloneable     { return &gatedValue{data: v.data} }
func (v *gatedValue) GobEncode() ([]byte, error) { return []byte(v.data), nil }
func (v *gatedValue) GobDecode(data []byte) error {
	v.data = string(data)
	switch v.data {
	case gatedPayload, gatedErrorPayload, gatedPanicPayload:
		gate := activeDecodeGate
		close(gate.entered)
		<-gate.open
	}
	switch v.data {
	case gatedErrorPayload:
		return errors.New(v.data)
	case gatedPanicPayload, decoderPanicPayload:
		panic(v.data)
	}
	return nil
}

func gatedSpec() fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey: testStateKey,
		Read:     func(string) fwkdl.Cloneable { return &gatedValue{data: "local"} },
		Aggregate: func(values []any) any {
			got := make([]string, 0, len(values))
			for _, v := range values {
				got = append(got, v.(*gatedValue).data)
			}
			return &gatedValue{data: strings.Join(got, ",")}
		},
	}
}

// newGatedSyncer returns a syncer that is not started, with both endpoints set.
func newGatedSyncer(t *testing.T, spec fwkdl.CrossReplicaSpec) *P2PSyncer {
	t.Helper()
	s := newP2PSyncer(t.Context(), "p2p", "dst", "", "", time.Hour, time.Hour)
	require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
	require.NoError(t, s.Set(t.Context(), spec, otherEndpointID))
	return s
}

func deleteThenSet(ctx context.Context, s *P2PSyncer, spec fwkdl.CrossReplicaSpec) {
	_ = s.Delete(ctx, testStateKey, testEndpointID)
	_ = s.Set(ctx, spec, testEndpointID)
}

// peerData returns the aggregate for endpointID, or "" if it is not set.
func peerData(s *P2PSyncer, endpointID string) string {
	got, _, owned := s.PeerSnapshot(gatedSpec(), endpointID)
	if !owned {
		return ""
	}
	return got.(*gatedValue).data
}

type applyFunc func(s *P2PSyncer, env envelope, streamSeq uint64) bool

// receivePaths open a stream, apply one message, close the stream, and report
// whether it was still active.
var receivePaths = map[string]applyFunc{
	"v1": func(s *P2PSyncer, env envelope, streamSeq uint64) bool {
		active, registered := s.applyEnvelope(testStateKey, env, streamSeq, true, time.Now())
		if registered {
			s.endInboundStream(env.Replica, streamSeq)
		}
		return active
	},
	"v2": func(s *P2PSyncer, env envelope, streamSeq uint64) bool {
		if s.activateStreamPeer(env.Replica, env.Replica, streamSeq, time.Now()) != nil {
			return false
		}
		defer s.endInboundStream(env.Replica, streamSeq)
		values := make([]*v2pb.EndpointValue, 0, len(env.Values))
		for endpointID, raw := range env.Values {
			values = append(values, &v2pb.EndpointValue{EndpointId: endpointID, Payload: raw})
		}
		return s.applySnapshotV2(testStateKey, env.Replica, env.Replica, values, env.Deleted, streamSeq, time.Now())
	},
}

// testReceivePaths runs test in a synctest bubble for each receive path.
func testReceivePaths(t *testing.T, test func(t *testing.T, path string, apply applyFunc)) {
	for path, apply := range receivePaths {
		t.Run(path, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) { test(t, path, apply) })
		})
	}
}

// recoverPanic returns apply for a message whose decoder may panic.
func recoverPanic(apply applyFunc) applyFunc {
	return func(s *P2PSyncer, env envelope, streamSeq uint64) (active bool) {
		defer func() {
			if recover() != nil {
				active = true
			}
		}()
		return apply(s, env, streamSeq)
	}
}

// startDecode applies a message with a gated payload and returns during its
// decode. finish ends the decode and waits until the message is applied.
func startDecode(t *testing.T, s *P2PSyncer, apply applyFunc, message envelope) (finish func()) {
	t.Helper()
	gate := &decodeGate{entered: make(chan struct{}), open: make(chan struct{})}
	activeDecodeGate = gate
	active := make(chan bool, 1)
	go func() { active <- apply(s, message, 1) }()
	<-gate.entered
	return func() {
		close(gate.open)
		assert.True(t, <-active)
	}
}

// applyWaiting starts a message that waits for the decode of the same peer.
func applyWaiting(s *P2PSyncer, path string, raw []byte) <-chan bool {
	active := make(chan bool, 1)
	go func() {
		if path == "v1" {
			active <- receivePaths[path](s, valueFrom("peer", raw), 1)
			return
		}
		// The stream is active already, so only the snapshot waits.
		active <- s.applySnapshotV2(testStateKey, "peer", "peer", snapshotOf(raw), nil, 1, time.Now())
	}()
	synctest.Wait()
	return active
}

// valueFrom is a message from peer that carries raw for testEndpointID.
func valueFrom(peer string, raw []byte) envelope {
	return envelope{Replica: peer, Values: map[string][]byte{testEndpointID: raw}}
}

// snapshotOf names testEndpointID once for each payload.
func snapshotOf(payloads ...[]byte) []*v2pb.EndpointValue {
	values := make([]*v2pb.EndpointValue, 0, len(payloads))
	for _, raw := range payloads {
		values = append(values, &v2pb.EndpointValue{EndpointId: testEndpointID, Payload: raw})
	}
	return values
}

func encodeGated(t *testing.T, data string) []byte {
	t.Helper()
	raw, err := crossreplica.EncodeValue(&gatedValue{data: data})
	require.NoError(t, err)
	return raw
}

// TestReceiveDuringDecode checks that a slow decode blocks only later messages
// of the same replica, and that its result is dropped when the endpoint was
// deleted while it ran. The decoding message also deletes otherEndpointID.
func TestReceiveDuringDecode(t *testing.T) {
	other := encodeGated(t, "other")
	tests := []struct {
		name        string
		keyTTL      time.Duration
		during      func(s *P2PSyncer, apply applyFunc)
		waits       bool
		want        string
		wantAtOther string
	}{
		{
			name: "delete_drops_the_value",
			during: func(s *P2PSyncer, _ applyFunc) {
				_ = s.Delete(t.Context(), testStateKey, testEndpointID)
			},
		},
		{
			name: "delete_of_another_endpoint_keeps_the_first_delete",
			during: func(s *P2PSyncer, _ applyFunc) {
				deleteThenSet(t.Context(), s, gatedSpec())
				_ = s.Delete(t.Context(), testStateKey, otherEndpointID)
			},
		},
		{
			name:   "newer_stream_keeps_its_value",
			during: func(s *P2PSyncer, apply applyFunc) { apply(s, valueFrom("peer", other), 2) },
			waits:  true,
			want:   "other",
		},
		{
			name:   "newer_stream_without_the_endpoint_keeps_the_message",
			during: func(s *P2PSyncer, apply applyFunc) { apply(s, envelope{Replica: "peer"}, 2) },
			waits:  true,
			want:   gatedPayload,
		},
		{
			// Only a v1 stream can name a replica it did not register.
			name: "v1_stream_of_another_replica_names_the_peer",
			during: func(s *P2PSyncer, _ applyFunc) {
				s.applyEnvelope(testStateKey, envelope{Replica: "peer-2"}, 2, true, time.Now())
				defer s.endInboundStream("peer-2", 2)
				s.applyEnvelope(testStateKey, envelope{Replica: "peer", Values: map[string][]byte{otherEndpointID: other}}, 2, false, time.Now())
			},
			waits:       true,
			want:        gatedPayload,
			wantAtOther: "other",
		},
		{
			name:   "leaving_drops_the_value",
			during: func(s *P2PSyncer, _ applyFunc) { _ = s.applyLeavingV2("peer", 1, time.Now()) },
		},
		{
			name:   "other_peer_is_aggregated",
			during: func(s *P2PSyncer, apply applyFunc) { apply(s, valueFrom("peer-2", other), 2) },
			want:   gatedPayload + ",other",
		},
		{
			name:   "expiry_with_a_full_peer_set_keeps_a_live_value",
			keyTTL: 3 * time.Hour,
			during: func(s *P2PSyncer, _ applyFunc) {
				// A value already stored would hold the slot of the peer.
				_ = s.Delete(t.Context(), testStateKey, otherEndpointID)
				later := time.Now().Add(2 * time.Hour)
				s.expire(later)
				for i := range maxPeers {
					s.apply(testStateKey, envelope{Replica: strconv.Itoa(i)}, later)
				}
			},
			want: gatedPayload,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
				spec := gatedSpec()
				spec.StateTTL = tc.keyTTL
				s := newGatedSyncer(t, spec)
				require.True(t, apply(s, envelope{Replica: "peer", Values: map[string][]byte{otherEndpointID: encodeGated(t, "stored")}}, 1))
				message := valueFrom("peer", encodeGated(t, gatedPayload))
				message.Values[otherEndpointID] = encodeGated(t, "deleted in the same message")
				message.Deleted = []string{otherEndpointID}

				finish := startDecode(t, s, apply, message)
				done := make(chan struct{})
				go func() {
					defer close(done)
					tc.during(s, apply)
				}()
				// Wait returns once the competing call has finished or is blocked
				// on a channel. A call blocked on recvMu does not let it return.
				synctest.Wait()
				select {
				case <-done:
					assert.False(t, tc.waits, "did not wait for the decode")
				default:
					assert.True(t, tc.waits, "blocked until the decode finished")
				}
				s.recvMu.Lock()
				assert.Equal(t, uint64(1), s.peerStreams["peer"].active, "a newer stream became active during the decode")
				s.recvMu.Unlock()
				finish()
				<-done

				assert.Equal(t, tc.want, peerData(s, testEndpointID))
				assert.Equal(t, tc.wantAtOther, peerData(s, otherEndpointID), "the delete was lost or applied out of order")
				assert.Empty(t, s.peerStreams)
				assert.Empty(t, s.receiving)
			})
		})
	}
}

// gatedSequence is a gatedValue whose state key can also be sent as sequence
// pages.
type gatedSequence struct{ gatedValue }

func (v *gatedSequence) Clone() fwkdl.Cloneable                    { return &gatedSequence{v.gatedValue} }
func (v *gatedSequence) SequenceBase() uint64                      { return 0 }
func (v *gatedSequence) SequenceTip() uint64                       { return 0 }
func (v *gatedSequence) ElementSize(uint64) int                    { return 0 }
func (v *gatedSequence) AppendElement(dst []byte, _ uint64) []byte { return dst }
func (v *gatedSequence) Advance(uint64, [][]byte) (fwkdl.SequencedValue, error) {
	return v, nil
}
func (v *gatedSequence) NewSequence(uint64, [][]byte) (fwkdl.SequencedValue, error) {
	return &gatedSequence{}, nil
}

func gatedSequenceSpec() fwkdl.CrossReplicaSpec {
	return fwkdl.CrossReplicaSpec{
		StateKey:  testStateKey,
		Read:      func(string) fwkdl.Cloneable { return &gatedSequence{gatedValue{data: "local"}} },
		Aggregate: func(values []any) any { return len(values) },
	}
}

// TestDeleteDuringDecodeOfSequencedKey checks that a value decoded across a
// delete is dropped when the sequence sender registers the endpoint again.
func TestDeleteDuringDecodeOfSequencedKey(t *testing.T) {
	spec := gatedSequenceSpec()
	raw, err := crossreplica.EncodeValue(&gatedSequence{gatedValue{data: gatedPayload}})
	require.NoError(t, err)
	testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
		s := newGatedSyncer(t, spec)
		finish := startDecode(t, s, apply, valueFrom("peer", raw))
		deleteThenSet(t.Context(), s, spec)
		_, before, owned := s.PeerSnapshot(spec, testEndpointID)
		require.True(t, owned)
		finish()
		_, after, _ := s.PeerSnapshot(spec, testEndpointID)
		assert.Equal(t, before, after, "a value from before the delete reached the aggregate")
	})
}

// TestDeleteKeepsTheDeletedEpoch checks that a message that deletes a sequenced
// value and also carries a value blocks delayed pages of the deleted epoch, and
// does not block a newer epoch.
func TestDeleteKeepsTheDeletedEpoch(t *testing.T) {
	spec := gatedSequenceSpec()
	encode := func(data string) []byte {
		raw, err := crossreplica.EncodeValue(&gatedSequence{gatedValue{data: data}})
		require.NoError(t, err)
		return raw
	}
	tests := []struct {
		name   string
		remove func(t *testing.T, s *P2PSyncer, apply applyFunc)
	}{
		{
			// The deleted value would have expired during the decode.
			name: "expiry_during_the_decode",
			remove: func(t *testing.T, s *P2PSyncer, apply applyFunc) {
				time.Sleep(50 * time.Minute)
				finish := startDecode(t, s, apply, envelope{Replica: "peer", Values: map[string][]byte{otherEndpointID: encode(gatedPayload)}, Deleted: []string{testEndpointID}})
				time.Sleep(20 * time.Minute)
				go s.expire(time.Now())
				synctest.Wait()
				finish()
			},
		},
		{
			name: "expiry_while_the_delete_waits",
			remove: func(t *testing.T, s *P2PSyncer, apply applyFunc) {
				time.Sleep(50 * time.Minute)
				finish := startDecode(t, s, apply, envelope{Replica: "peer", Values: map[string][]byte{otherEndpointID: encode(gatedPayload)}})
				deleted := make(chan bool, 1)
				go func() { deleted <- apply(s, envelope{Replica: "peer", Deleted: []string{testEndpointID}}, 1) }()
				synctest.Wait()
				time.Sleep(20 * time.Minute)
				s.expire(time.Now())
				finish()
				require.True(t, <-deleted)
			},
		},
		{
			name: "expiry_before_a_delete_that_waits",
			remove: func(t *testing.T, s *P2PSyncer, apply applyFunc) {
				time.Sleep(50 * time.Minute)
				finish := startDecode(t, s, apply, envelope{Replica: "peer", Values: map[string][]byte{otherEndpointID: encode(gatedPayload)}})
				time.Sleep(20 * time.Minute)
				s.expire(time.Now())
				deleted := make(chan bool, 1)
				go func() { deleted <- apply(s, envelope{Replica: "peer", Deleted: []string{testEndpointID}}, 1) }()
				synctest.Wait()
				finish()
				require.True(t, <-deleted)
			},
		},
		{
			name: "endpoint_in_both_lists",
			remove: func(t *testing.T, s *P2PSyncer, apply applyFunc) {
				message := valueFrom("peer", encode("full"))
				message.Deleted = []string{testEndpointID}
				require.True(t, apply(s, message, 1))
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
				s := newGatedSyncer(t, spec)
				// page returns the number of peer values after one sequence page.
				page := func(epoch uint64) any {
					s.applySequenceBatchV2(testStateKey, "peer", "peer", []*v2pb.SequencePage{{EndpointId: testEndpointID, Epoch: epoch, Base: 1, Start: 1}}, 1, time.Now())
					got, _, _ := s.PeerSnapshot(spec, testEndpointID)
					return got
				}
				require.Equal(t, 1, page(7))
				tc.remove(t, s, apply)
				got, _, _ := s.PeerSnapshot(spec, testEndpointID)
				assert.Equal(t, 0, got, "the delete left a value")
				assert.Equal(t, 0, page(7), "a delayed page restored the deleted epoch")
				assert.Equal(t, 1, page(8), "a newer epoch was refused")
			})
		})
	}
}

// TestDeleteWhileMessageWaits checks that a message that waits for its peer's
// decode across a delete does not restore the value when the endpoint is set
// again, and that no message stays marked as receiving.
func TestDeleteWhileMessageWaits(t *testing.T) {
	testReceivePaths(t, func(t *testing.T, path string, apply applyFunc) {
		s := newGatedSyncer(t, gatedSpec())
		finish := startDecode(t, s, apply, valueFrom("peer", encodeGated(t, gatedPayload)))
		waiting := applyWaiting(s, path, encodeGated(t, "waiting"))
		deleteThenSet(t.Context(), s, gatedSpec())
		finish()
		require.True(t, <-waiting)

		assert.Empty(t, peerData(s, testEndpointID))
		require.True(t, apply(s, valueFrom("peer", encodeGated(t, "next")), 1))
		assert.Equal(t, "next", peerData(s, testEndpointID))
		assert.Empty(t, s.receiving)
	})
}

// TestDeletesDuringDecodeKeepNoUnrelatedRecords checks that deletes of other
// endpoints do not add up while a message decodes and further ones wait.
func TestDeletesDuringDecodeKeepNoUnrelatedRecords(t *testing.T) {
	testReceivePaths(t, func(t *testing.T, path string, apply applyFunc) {
		s := newGatedSyncer(t, gatedSpec())
		finish := startDecode(t, s, apply, valueFrom("peer", encodeGated(t, gatedPayload)))
		waiting := applyWaiting(s, path, encodeGated(t, "waiting"))
		reconnected := make(chan error, 1)
		go func() { reconnected <- s.activateStreamPeer("peer", "peer", 2, time.Now()) }()
		synctest.Wait()
		for i := range 1000 {
			id := strconv.Itoa(i)
			require.NoError(t, s.Set(t.Context(), gatedSpec(), id))
			require.NoError(t, s.Delete(t.Context(), testStateKey, id))
		}
		deleteThenSet(t.Context(), s, gatedSpec())
		require.Len(t, s.receiving, 3)
		records := 0
		for msg := range s.receiving {
			records += len(msg.deleted)
		}
		assert.Equal(t, 2, records, "want one record for each message with a value of the deleted endpoint")
		finish()
		<-waiting
		require.NoError(t, <-reconnected)
		assert.Empty(t, peerData(s, testEndpointID))
	})
}

// TestSnapshotReplacesSequence checks that a full value replaces the peer's
// sequenced value and releases the bytes counted for it.
func TestSnapshotReplacesSequence(t *testing.T) {
	testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
		s := newGatedSyncer(t, gatedSpec())
		s.recvMu.Lock()
		rv := &receivedValue{value: &gatedValue{data: "sequence"}, receivedAt: time.Now(), seq: &sequencedState{epoch: 1}}
		s.ensureReceivedLocked(testStateKey)[testEndpointID] = receivedEndpoint{byReplica: map[string]*receivedValue{"peer": rv}, newestAt: rv.receivedAt}
		s.setSequencedBytesLocked("peer", rv.seq, 128)
		s.recvMu.Unlock()

		require.True(t, apply(s, valueFrom("peer", encodeGated(t, "full")), 1))
		assert.Equal(t, "full", peerData(s, testEndpointID))
		assert.Zero(t, s.seqTotalBytes)
		assert.Empty(t, s.seqPeerBytes)
	})
}

// TestUndecodableValueKeepsTheLastValue checks that a value that fails to
// decode does not replace the peer's previous one or block its next message.
func TestUndecodableValueKeepsTheLastValue(t *testing.T) {
	testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
		s := newGatedSyncer(t, gatedSpec())
		require.True(t, apply(s, valueFrom("peer", encodeGated(t, "good")), 1))
		require.True(t, apply(s, valueFrom("peer", []byte("not gob")), 1))
		assert.Equal(t, "good", peerData(s, testEndpointID))
		require.True(t, apply(s, valueFrom("peer", encodeGated(t, "next")), 1))
		assert.Equal(t, "next", peerData(s, testEndpointID))
	})
}

// TestReceiveContinuesAfterRecoveredPanic checks that a plugin panic leaves no
// lock held and no message marked as receiving, so that a caller that recovers
// it can apply the peer's next message.
func TestReceiveContinuesAfterRecoveredPanic(t *testing.T) {
	spec := gatedSpec()
	join := spec.Aggregate
	spec.Aggregate = func(values []any) any {
		if len(values) == 1 && values[0].(*gatedValue).data == "aggregate panic" {
			panic("aggregate panic")
		}
		return join(values)
	}
	tests := []struct {
		name string
		// stored is what each peer holds for otherEndpointID before the message.
		stored  []string
		value   string
		deletes []string
		waits   bool
	}{
		{name: "decoder", value: decoderPanicPayload},
		{name: "aggregate_of_a_decoded_value", value: "aggregate panic"},
		{name: "aggregate_after_a_delete", stored: []string{"good", "aggregate panic"}, deletes: []string{otherEndpointID}},
		{name: "aggregate_after_a_delete_that_waited", stored: []string{"good", "aggregate panic"}, deletes: []string{otherEndpointID}, waits: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, path string, apply applyFunc) {
				s := newGatedSyncer(t, spec)
				// Without a delete there is one value and no stored ones.
				for i, data := range tc.stored {
					replica := []string{"peer", "peer-2"}[i]
					require.True(t, apply(s, envelope{Replica: replica, Values: map[string][]byte{otherEndpointID: encodeGated(t, data)}}, 1))
				}
				message := envelope{Replica: "peer", Deleted: tc.deletes}
				if tc.value != "" {
					message = valueFrom("peer", encodeGated(t, tc.value))
				}
				finish := func() {}
				if tc.waits {
					finish = startDecode(t, s, apply, valueFrom("peer", encodeGated(t, gatedPayload)))
				}
				recovered := make(chan any, 1)
				go func() {
					defer func() { recovered <- recover() }()
					if path == "v1" {
						s.apply(testStateKey, message, time.Now())
						return
					}
					var values []*v2pb.EndpointValue
					if tc.value != "" {
						values = snapshotOf(message.Values[testEndpointID])
					}
					s.applySnapshotV2(testStateKey, "peer", "peer", values, message.Deleted, 1, time.Now())
				}()
				synctest.Wait()
				finish()
				require.NotNil(t, <-recovered, "the plugin did not panic")

				require.True(t, s.recvMu.TryLock(), "recvMu is still held")
				s.recvMu.Unlock()
				require.Empty(t, s.receiving)
				require.True(t, apply(s, valueFrom("peer", encodeGated(t, "next")), 1))
				assert.Equal(t, "next", peerData(s, testEndpointID))
			})
		})
	}
}

// TestReceiveWithoutChangesDoesNotAllocate covers the messages that peers send
// all the time: they are not tracked and prepare nothing to decode.
func TestReceiveWithoutChangesDoesNotAllocate(t *testing.T) {
	raw := encodeGated(t, "stored")
	values, snapshot := map[string][]byte{testEndpointID: raw}, snapshotOf(raw)
	tests := []struct {
		name string
		in   fullMessage
	}{
		{name: "heartbeat"},
		{name: "unchanged_v1", in: fullMessage{values: values}},
		{name: "unchanged_v2", in: fullMessage{snapshot: snapshot}},
		{name: "delete_of_a_value_not_held", in: fullMessage{deleted: []string{otherEndpointID}}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := newGatedSyncer(t, gatedSpec())
			require.True(t, receivePaths["v1"](s, valueFrom("peer", raw), 1))
			in := tc.in
			in.key, in.replica, in.now = testStateKey, "peer", time.Now()
			assert.Zero(t, testing.AllocsPerRun(100, func() { s.applyMessage(&in) }))
		})
	}
}

// TestLateCommitKeepsTheEndpointFresh checks that a message that decodes while
// another peer's newer value is applied does not make the endpoint look older,
// which would evict it first.
func TestLateCommitKeepsTheEndpointFresh(t *testing.T) {
	testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
		s := newGatedSyncer(t, gatedSpec())
		s.maxEntriesPerKey = 2
		require.NoError(t, s.Set(t.Context(), gatedSpec(), "third-endpoint"))
		at := func(endpointID string) envelope {
			return envelope{Replica: "peer-2", Values: map[string][]byte{endpointID: encodeGated(t, "other")}}
		}
		finish := startDecode(t, s, apply, valueFrom("peer", encodeGated(t, gatedPayload)))
		time.Sleep(time.Second)
		require.True(t, apply(s, at(otherEndpointID), 2))
		time.Sleep(time.Second)
		require.True(t, apply(s, at(testEndpointID), 2))
		finish()
		time.Sleep(time.Second)
		require.True(t, apply(s, at("third-endpoint"), 2))

		assert.Equal(t, gatedPayload+",other", peerData(s, testEndpointID))
		assert.Empty(t, peerData(s, otherEndpointID), "the oldest endpoint was not the one evicted")
	})
}

// TestDecodingValueKeepsTheEndpointFresh checks that a changed value counts for
// eviction from its arrival. Otherwise another peer's value for the endpoint
// would be evicted during the decode.
func TestDecodingValueKeepsTheEndpointFresh(t *testing.T) {
	testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
		s := newGatedSyncer(t, gatedSpec())
		s.maxEntriesPerKey = 2
		require.NoError(t, s.Set(t.Context(), gatedSpec(), "third-endpoint"))
		store := func(endpointID string) {
			time.Sleep(time.Second)
			require.True(t, apply(s, envelope{Replica: "peer-2", Values: map[string][]byte{endpointID: encodeGated(t, "other")}}, 2))
		}
		store(testEndpointID)
		store(otherEndpointID)
		time.Sleep(time.Second)
		finish := startDecode(t, s, apply, valueFrom("peer", encodeGated(t, gatedPayload)))
		// A failed decode of a third peer does not undo this.
		finishFailed := startDecode(t, s, apply, valueFrom("peer-3", encodeGated(t, gatedErrorPayload)))
		store("third-endpoint")
		finishFailed()
		finish()

		assert.Equal(t, gatedPayload+",other", peerData(s, testEndpointID))
		assert.Empty(t, peerData(s, otherEndpointID), "the oldest endpoint was not the one evicted")
	})
}

// TestDroppedValueDoesNotKeepTheEndpointFresh checks that a value that is never
// applied does not protect its endpoint from eviction. Otherwise a newer value
// of another endpoint would be evicted in its place.
func TestDroppedValueDoesNotKeepTheEndpointFresh(t *testing.T) {
	tests := []struct {
		name  string
		holds bool // the peer has a value for the endpoint already
		drop  func(t *testing.T, s *P2PSyncer, apply applyFunc)
	}{
		{name: "undecodable_from_a_holder", holds: true, drop: dropUndecodable},
		{name: "undecodable_from_a_new_peer", drop: dropUndecodable},
		{name: "deleted_by_a_holder", holds: true, drop: dropDeleted},
		{name: "deleted_by_a_new_peer", drop: dropDeleted},
		{
			name: "decoder_panics",
			drop: func(t *testing.T, s *P2PSyncer, apply applyFunc) {
				assert.Panics(t, func() { apply(s, valueFrom("peer", encodeGated(t, decoderPanicPayload)), 1) })
			},
		},
		{
			name: "peer_leaves_during_the_decode",
			drop: func(t *testing.T, s *P2PSyncer, apply applyFunc) {
				finish := startDecode(t, s, apply, valueFrom("peer", encodeGated(t, gatedPayload)))
				_ = s.applyLeavingV2("peer", 1, time.Now())
				finish()
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
				s := newGatedSyncer(t, gatedSpec())
				s.maxEntriesPerKey = 2
				require.NoError(t, s.Set(t.Context(), gatedSpec(), "third-endpoint"))
				store := func(endpointID string) {
					require.True(t, apply(s, envelope{Replica: "peer-2", Values: map[string][]byte{endpointID: encodeGated(t, "other")}}, 2))
					time.Sleep(time.Second)
				}
				store(testEndpointID)
				if tc.holds {
					require.True(t, apply(s, valueFrom("peer", encodeGated(t, "stored")), 1))
					time.Sleep(time.Second)
				}
				store(otherEndpointID)
				tc.drop(t, s, apply)
				time.Sleep(time.Second)
				store("third-endpoint")

				assert.Equal(t, "other", peerData(s, otherEndpointID), "the newer endpoint was evicted")
				assert.Empty(t, peerData(s, testEndpointID), "the oldest endpoint was not the one evicted")
			})
		})
	}
}

func dropUndecodable(t *testing.T, s *P2PSyncer, apply applyFunc) {
	require.True(t, apply(s, valueFrom("peer", []byte("not gob")), 1))
}

func dropDeleted(t *testing.T, s *P2PSyncer, apply applyFunc) {
	message := valueFrom("peer", encodeGated(t, "changed"))
	message.Deleted = []string{testEndpointID}
	require.True(t, apply(s, message, 1))
}

// TestFailedDecodeDoesNotEvictAnotherEndpoint checks that a value that decodes
// while its key is over the entry limit costs no other endpoint its values when
// it is never applied, and that the key returns to its limit without another
// message.
func TestFailedDecodeDoesNotEvictAnotherEndpoint(t *testing.T) {
	tests := []struct {
		name    string
		payload string
		// during runs before the decode ends.
		during func(s *P2PSyncer)
	}{
		{name: "decoder_fails", payload: gatedErrorPayload},
		{name: "decoder_panics", payload: gatedPanicPayload},
		{
			name:    "peer_leaves",
			payload: gatedPayload,
			during:  func(s *P2PSyncer) { _ = s.applyLeavingV2("peer", 1, time.Now()) },
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
				s := newGatedSyncer(t, gatedSpec())
				s.maxEntriesPerKey = 2
				require.NoError(t, s.Set(t.Context(), gatedSpec(), "third-endpoint"))
				store := func(endpointID string) {
					require.True(t, apply(s, envelope{Replica: "peer-2", Values: map[string][]byte{endpointID: encodeGated(t, "other")}}, 2))
					time.Sleep(time.Second)
				}
				store(testEndpointID)
				store(otherEndpointID)
				finish := startDecode(t, s, recoverPanic(apply), valueFrom("peer", encodeGated(t, tc.payload)))
				store("third-endpoint")
				if tc.during != nil {
					tc.during(s)
				}
				finish()

				assert.Equal(t, "other", peerData(s, otherEndpointID), "the newer endpoint was evicted")
				assert.Equal(t, "other", peerData(s, "third-endpoint"))
				assert.Empty(t, peerData(s, testEndpointID), "the oldest endpoint was not the one evicted")
				assert.Len(t, s.received[testStateKey], 2)
			})
		})
	}
}

// TestDecodesExceedTheEntryLimitByOneEach checks that messages that decode many
// of the oldest endpoints keep the key over its limit by at most one endpoint
// each, no matter how many new endpoints arrive, and only until they end.
func TestDecodesExceedTheEntryLimitByOneEach(t *testing.T) {
	const (
		limit    = 64
		decodes  = 8
		perPeer  = 6
		arriving = 200
	)
	for _, payload := range []string{gatedPayload, gatedErrorPayload, gatedPanicPayload} {
		t.Run(strings.ReplaceAll(payload, " ", "_"), func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
				s := newGatedSyncer(t, gatedSpec())
				s.maxEntriesPerKey = limit
				store := func(i int) int {
					id := strconv.Itoa(i)
					require.NoError(t, s.Set(t.Context(), gatedSpec(), id))
					require.True(t, apply(s, envelope{Replica: "peer", Values: map[string][]byte{id: encodeGated(t, "stored")}}, 1))
					time.Sleep(time.Second)
					return len(s.received[testStateKey])
				}
				for i := range limit {
					store(i)
				}
				finishes := make([]func(), decodes)
				for p := range decodes {
					message := envelope{Replica: "decoding-" + strconv.Itoa(p), Values: map[string][]byte{}}
					for i := range perPeer {
						message.Values[strconv.Itoa(p*perPeer+i)] = encodeGated(t, "changed")
					}
					message.Values[strconv.Itoa(p*perPeer)] = encodeGated(t, payload)
					finishes[p] = startDecode(t, s, recoverPanic(apply), message)
				}
				most := 0
				for i := range arriving {
					most = max(most, store(limit+i))
				}
				assert.Equal(t, limit+decodes, most, "most endpoints held during the decodes")
				for _, finish := range finishes {
					finish()
				}
				assert.LessOrEqual(t, len(s.received[testStateKey]), limit, "still over the limit after the last decode")
			})
		})
	}
}

// TestWaitingMessagesDoNotRaiseTheEntryLimit checks that only the message that
// decodes lets a key exceed its limit, not the ones that wait for it. The empty
// key equals the key of a message without one.
func TestWaitingMessagesDoNotRaiseTheEntryLimit(t *testing.T) {
	const limit = 64
	for _, key := range []fwkdl.StateKey{"", testStateKey} {
		t.Run("key="+string(key), func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				spec := gatedSpec()
				spec.StateKey = key
				s := newP2PSyncer(t.Context(), "p2p", "dst", "", "", time.Hour, time.Hour)
				s.maxEntriesPerKey = limit
				store := func(i int) int {
					id := strconv.Itoa(i)
					require.NoError(t, s.Set(t.Context(), spec, id))
					s.applyEnvelope(key, envelope{Replica: "peer", Values: map[string][]byte{id: encodeGated(t, "stored")}}, 1, false, time.Now())
					time.Sleep(time.Second)
					return len(s.received[key])
				}
				for i := range limit {
					store(i)
				}
				applyKey := func(s *P2PSyncer, env envelope, streamSeq uint64) bool {
					active, _ := s.applyEnvelope(key, env, streamSeq, false, time.Now())
					return active
				}
				slow := envelope{Replica: "slow", Values: map[string][]byte{"0": encodeGated(t, gatedPayload)}}
				for i := 1; i < 20; i++ {
					slow.Values[strconv.Itoa(i)] = encodeGated(t, "changed")
				}
				finish := startDecode(t, s, applyKey, slow)
				for range 5 {
					go applyKey(s, envelope{Replica: "slow", Values: map[string][]byte{"0": encodeGated(t, "waiting")}}, 1)
				}
				synctest.Wait()
				require.Len(t, s.receiving, 6)
				most := 0
				for i := range 100 {
					most = max(most, store(limit+i))
				}
				assert.Equal(t, limit+1, most, "most endpoints held during the decode")
				finish()
				synctest.Wait()
				assert.LessOrEqual(t, len(s.received[key]), limit)
			})
		})
	}
}

// TestEvictionLogReportsOnlyEvictions checks that a pass that keeps the only due
// endpoint logs nothing, so that the next eviction is not lost to the log
// interval.
func TestEvictionLogReportsOnlyEvictions(t *testing.T) {
	testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
		s := newGatedSyncer(t, gatedSpec())
		s.maxEntriesPerKey = 2
		var logged []string
		s.ctx = logr.NewContext(s.ctx, funcr.New(func(_, args string) {
			if strings.Contains(args, `"evicted"=`) {
				logged = append(logged, args)
			}
		}, funcr.Options{}))
		store := func(endpointID string) {
			require.NoError(t, s.Set(t.Context(), gatedSpec(), endpointID))
			require.True(t, apply(s, envelope{Replica: "peer-2", Values: map[string][]byte{endpointID: encodeGated(t, "other")}}, 2))
			time.Sleep(time.Second)
		}
		store(testEndpointID)
		store(otherEndpointID)
		finish := startDecode(t, s, apply, valueFrom("peer", encodeGated(t, gatedPayload)))
		store("third-endpoint")
		require.Len(t, s.received[testStateKey], 3, "an endpoint was evicted during its decode")
		assert.Empty(t, logged, "logged without an eviction")

		finish()
		require.Len(t, s.received[testStateKey], 2)
		require.Len(t, logged, 1)
		assert.Contains(t, logged[0], `"evicted"=1`)
	})
}

// TestEndedOrUnrelatedDecodeDoesNotDelayEviction checks that only a value that
// still decodes for the same state key keeps its endpoint from eviction.
func TestEndedOrUnrelatedDecodeDoesNotDelayEviction(t *testing.T) {
	arrival := func(t *testing.T) envelope {
		return envelope{Replica: "peer", Values: map[string][]byte{"third-endpoint": encodeGated(t, "other")}}
	}
	tests := []struct {
		name  string
		apply func(t *testing.T, s *P2PSyncer, apply applyFunc)
	}{
		{
			name: "undecodable_value_in_the_message_that_exceeds_the_limit",
			apply: func(t *testing.T, s *P2PSyncer, apply applyFunc) {
				message := arrival(t)
				message.Values[testEndpointID] = []byte("not gob")
				require.True(t, apply(s, message, 1))
			},
		},
		{
			name: "decode_for_another_key",
			apply: func(t *testing.T, s *P2PSyncer, apply applyFunc) {
				spec := gatedSpec()
				spec.StateKey = "other-key"
				require.NoError(t, s.Set(t.Context(), spec, testEndpointID))
				finish := startDecode(t, s, func(s *P2PSyncer, env envelope, _ uint64) bool {
					s.apply(spec.StateKey, env, time.Now())
					return true
				}, valueFrom("peer-3", encodeGated(t, gatedPayload)))
				defer finish()
				require.True(t, apply(s, arrival(t), 1))
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
				s := newGatedSyncer(t, gatedSpec())
				s.maxEntriesPerKey = 2
				require.NoError(t, s.Set(t.Context(), gatedSpec(), "third-endpoint"))
				for _, endpointID := range []string{testEndpointID, otherEndpointID} {
					require.True(t, apply(s, envelope{Replica: "peer-2", Values: map[string][]byte{endpointID: encodeGated(t, "other")}}, 2))
					time.Sleep(time.Second)
				}
				tc.apply(t, s, apply)

				assert.Empty(t, peerData(s, testEndpointID), "the oldest endpoint was not evicted")
				assert.Equal(t, "other", peerData(s, otherEndpointID), "the newer endpoint was evicted")
				assert.Equal(t, "other", peerData(s, "third-endpoint"))
			})
		})
	}
}

// TestSequencedValueExpiresDuringDecode checks that a decode of the same peer
// delays the expiry of a sequenced value for one more TTL of the syncer at most.
func TestSequencedValueExpiresDuringDecode(t *testing.T) {
	testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
		spec := gatedSequenceSpec()
		s := newGatedSyncer(t, spec)
		s.applySequenceBatchV2(testStateKey, "peer", "peer", []*v2pb.SequencePage{{EndpointId: testEndpointID, Epoch: 7, Base: 1, Start: 1}}, 1, time.Now())
		got, _, _ := s.PeerSnapshot(spec, testEndpointID)
		require.Equal(t, 1, got)
		raw, err := crossreplica.EncodeValue(&gatedSequence{gatedValue{data: gatedPayload}})
		require.NoError(t, err)
		finish := startDecode(t, s, apply, envelope{Replica: "peer", Values: map[string][]byte{otherEndpointID: raw}})
		time.Sleep(2*time.Hour + time.Second)
		s.expire(time.Now())

		got, _, _ = s.PeerSnapshot(spec, testEndpointID)
		assert.Equal(t, 0, got, "the expired value is still readable")
		finish()
	})
}

// TestDecodeOutlastsTTL checks that a message whose decode outlasts the TTL
// applies only its deletes, and that a peer left without a live value holds no
// slot. The syncer is not started, so no tick frees it.
func TestDecodeOutlastsTTL(t *testing.T) {
	testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
		s := newGatedSyncer(t, gatedSpec())
		require.True(t, apply(s, valueFrom("peer", encodeGated(t, "stored")), 1))
		_, before, _ := s.PeerSnapshot(gatedSpec(), otherEndpointID)

		late := envelope{Replica: "peer", Values: map[string][]byte{otherEndpointID: encodeGated(t, gatedPayload)}, Deleted: []string{testEndpointID}}
		finish := startDecode(t, s, apply, late)
		// Checked before the TTL passes, because expiry would also remove it.
		assert.Empty(t, peerData(s, testEndpointID), "the delete waited for the decode")
		time.Sleep(2 * time.Hour)
		finish()

		_, after, _ := s.PeerSnapshot(gatedSpec(), otherEndpointID)
		assert.Equal(t, before, after, "the expired value reached the aggregate")
		assert.Empty(t, s.peers)
	})
}

// TestTTLOfReceivedMessage checks that the TTL of the key decides whether a
// decoded value is too old, and that the time a message waits for its peer's
// earlier decode counts. The decode takes twice the TTL of the syncer.
func TestTTLOfReceivedMessage(t *testing.T) {
	tests := []struct {
		name   string
		keyTTL time.Duration
		waits  bool
		want   string
	}{
		{name: "longer_key_ttl_keeps_the_value", keyTTL: 3 * time.Hour, want: gatedPayload},
		{name: "wait_counts_against_the_ttl", waits: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, path string, apply applyFunc) {
				spec := gatedSpec()
				spec.StateTTL = tc.keyTTL
				s := newGatedSyncer(t, spec)
				finish := startDecode(t, s, apply, valueFrom("peer", encodeGated(t, gatedPayload)))
				var waiting <-chan bool
				if tc.waits {
					waiting = applyWaiting(s, path, encodeGated(t, "waiting"))
				}
				time.Sleep(2 * time.Hour)
				finish()
				if tc.waits {
					<-waiting
				}
				assert.Equal(t, tc.want, peerData(s, testEndpointID))
			})
		})
	}
}

// TestWaitAndDecodeShareTheTTL checks that a message that waits and then decodes
// is dropped when only the two together outlast the TTL.
func TestWaitAndDecodeShareTheTTL(t *testing.T) {
	testReceivePaths(t, func(t *testing.T, path string, apply applyFunc) {
		s := newGatedSyncer(t, gatedSpec())
		finish := startDecode(t, s, apply, envelope{Replica: "peer", Values: map[string][]byte{otherEndpointID: encodeGated(t, gatedPayload)}})
		gate := &decodeGate{entered: make(chan struct{}), open: make(chan struct{})}
		activeDecodeGate = gate // for the waiting message; the first one already waits on its own
		waiting := applyWaiting(s, path, encodeGated(t, gatedPayload))
		time.Sleep(40 * time.Minute)
		finish()
		<-gate.entered
		time.Sleep(40 * time.Minute)
		close(gate.open)
		require.True(t, <-waiting)
		assert.Empty(t, peerData(s, testEndpointID))
	})
}

// TestOlderMessageKeepsHeardAt checks that a message that waited while a later
// one was applied does not make the peer look silent or its value older.
func TestOlderMessageKeepsHeardAt(t *testing.T) {
	s := newGatedSyncer(t, gatedSpec())
	now := time.Now()
	message := valueFrom("peer", encodeGated(t, "stored"))
	s.apply(testStateKey, message, now)
	s.apply(testStateKey, message, now.Add(-2*time.Hour))
	assert.True(t, s.peers["peer"].heardAt.Equal(now))
	s.expire(now)
	assert.Equal(t, "stored", peerData(s, testEndpointID))
}

// TestRepeatedEndpointInOneSnapshot checks that the last value that decodes
// applies when a v2 snapshot names an endpoint more than once.
func TestRepeatedEndpointInOneSnapshot(t *testing.T) {
	first, second, stored, bad := encodeGated(t, "first"), encodeGated(t, "second"), encodeGated(t, "stored"), []byte("not gob")
	tests := []struct {
		name   string
		values [][]byte
		want   string
	}{
		{name: "both_decode", values: [][]byte{first, second}, want: "second"},
		{name: "last_does_not_decode", values: [][]byte{first, bad}, want: "first"},
		{name: "first_does_not_decode", values: [][]byte{bad, second}, want: "second"},
		{name: "last_is_unchanged", values: [][]byte{first, stored}, want: "stored"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := newGatedSyncer(t, gatedSpec())
			require.True(t, receivePaths["v2"](s, valueFrom("peer", stored), 1))
			require.True(t, s.applySnapshotV2(testStateKey, "peer", "peer", snapshotOf(tc.values...), nil, 2, time.Now()))
			assert.Equal(t, tc.want, peerData(s, testEndpointID))
		})
	}
}

// TestReceiveRacesDeleteAndExpire runs both receive paths against Delete and
// expire. After a final Delete no peer value may remain for the endpoint.
func TestReceiveRacesDeleteAndExpire(t *testing.T) {
	s := newGatedSyncer(t, gatedSpec())
	payloads := [][]byte{encodeGated(t, "a"), encodeGated(t, "b")}

	const rounds = 300
	var wg sync.WaitGroup
	for path, apply := range receivePaths {
		wg.Go(func() {
			for i := range rounds {
				apply(s, valueFrom(path, payloads[i%2]), 1)
			}
		})
	}
	wg.Go(func() {
		for range rounds {
			deleteThenSet(t.Context(), s, gatedSpec())
		}
		_ = s.Delete(t.Context(), testStateKey, testEndpointID)
	})
	wg.Go(func() {
		for range rounds {
			s.expire(time.Now())
		}
	})
	wg.Wait()

	_, _, owned := s.PeerSnapshot(gatedSpec(), testEndpointID)
	assert.False(t, owned)
	assert.Empty(t, s.received[testStateKey][testEndpointID])
}

// TestEntryLimitHoldsAcrossDecode checks that values of a sequenced key that
// pass the entry limit before their decode cannot exceed it afterwards or push
// out an endpoint that another peer filled.
func TestEntryLimitHoldsAcrossDecode(t *testing.T) {
	encode := func(data string) []byte {
		raw, err := crossreplica.EncodeValue(&gatedSequence{gatedValue{data: data}})
		require.NoError(t, err)
		return raw
	}
	tests := []struct {
		name  string
		limit int
		// stored is held before the message, during is applied in its decode.
		stored, during, message map[string][]byte
		wantHeld                []string
	}{
		{
			name:     "endpoint_filled_during_the_decode",
			limit:    1,
			during:   map[string][]byte{"held": encode("held")},
			message:  map[string][]byte{"new": encode(gatedPayload)},
			wantHeld: []string{"held"},
		},
		{
			name:     "two_new_endpoints_in_one_message",
			limit:    2,
			stored:   map[string][]byte{"held": encode("held")},
			message:  map[string][]byte{"new": encode(gatedPayload), "new-2": encode("new")},
			wantHeld: []string{"held"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
				s := newP2PSyncer(t.Context(), "p2p", "dst", "", "", time.Hour, time.Hour)
				s.maxEntriesPerKey = tc.limit
				for _, id := range []string{"held", "new", "new-2"} {
					require.NoError(t, s.Set(t.Context(), gatedSequenceSpec(), id))
				}
				require.True(t, apply(s, envelope{Replica: "peer-2", Values: tc.stored}, 1))
				// The message arrives last, so eviction would drop the others first.
				time.Sleep(time.Second)
				finish := startDecode(t, s, apply, envelope{Replica: "peer", Values: tc.message})
				require.True(t, apply(s, envelope{Replica: "peer-2", Values: tc.during}, 2))
				finish()

				held := s.received[testStateKey]
				assert.Len(t, held, tc.limit)
				for _, id := range tc.wantHeld {
					assert.Contains(t, held, id)
				}
			})
		})
	}
}

// TestFullSequencedKeyDoesNotDecodeNewEndpoints checks that a value the entry
// limit refuses is not decoded first.
func TestFullSequencedKeyDoesNotDecodeNewEndpoints(t *testing.T) {
	encode := func(data string) []byte {
		raw, err := crossreplica.EncodeValue(&gatedSequence{gatedValue{data: data}})
		require.NoError(t, err)
		return raw
	}
	testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
		s := newGatedSyncer(t, gatedSequenceSpec())
		s.maxEntriesPerKey = 1
		require.True(t, apply(s, envelope{Replica: "peer", Values: map[string][]byte{otherEndpointID: encode("held")}}, 1))
		gate := &decodeGate{entered: make(chan struct{}), open: make(chan struct{})}
		close(gate.open)
		activeDecodeGate = gate
		require.True(t, apply(s, valueFrom("peer", encode(gatedPayload)), 1))
		select {
		case <-gate.entered:
			assert.Fail(t, "decoded a value that the key has no room for")
		default:
		}
	})
}

// countedValue counts its decodes.
type countedValue struct{ gatedValue }

var countedDecodes atomic.Int64

func (v *countedValue) Clone() fwkdl.Cloneable { return &countedValue{v.gatedValue} }
func (v *countedValue) GobDecode(data []byte) error {
	countedDecodes.Add(1)
	return v.gatedValue.GobDecode(data)
}

// TestDroppedValuesAreNotDecoded checks that a message does not decode values
// that it can no longer apply.
func TestDroppedValuesAreNotDecoded(t *testing.T) {
	spec := gatedSpec()
	spec.Read = func(string) fwkdl.Cloneable { return &countedValue{gatedValue{data: "local"}} }
	spec.Aggregate = func(values []any) any { return len(values) }
	encode := func(data string) []byte {
		raw, err := crossreplica.EncodeValue(&countedValue{gatedValue{data: data}})
		require.NoError(t, err)
		return raw
	}
	tests := []struct {
		name string
		// during runs while the message waits for its peer's earlier decode.
		during func(s *P2PSyncer)
		want   int64
	}{
		{name: "live_value_is_decoded", during: func(*P2PSyncer) {}, want: 2},
		{name: "deleted_and_set_again_while_waiting", during: func(s *P2PSyncer) { deleteThenSet(t.Context(), s, spec) }, want: 1},
		{name: "expired_while_waiting", during: func(*P2PSyncer) { time.Sleep(2 * time.Hour) }, want: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, path string, apply applyFunc) {
				s := newGatedSyncer(t, spec)
				countedDecodes.Store(0)
				finish := startDecode(t, s, apply, valueFrom("peer", encode(gatedPayload)))
				waiting := applyWaiting(s, path, encode("waiting"))
				tc.during(s)
				finish()
				require.True(t, <-waiting)
				assert.Equal(t, tc.want, countedDecodes.Load())
			})
		})
	}
	t.Run("deleted_in_the_same_message", func(t *testing.T) {
		testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
			s := newGatedSyncer(t, spec)
			countedDecodes.Store(0)
			message := valueFrom("peer", encode("value"))
			message.Deleted = []string{testEndpointID}
			require.True(t, apply(s, message, 1))
			assert.Zero(t, countedDecodes.Load())
		})
	})
}

// TestSingleOwnerReceivesDuringDecode checks what this replica reads for a
// single-owner key while a value of the owner, "peer", decodes.
func TestSingleOwnerReceivesDuringDecode(t *testing.T) {
	tests := []struct {
		name   string
		held   bool // this replica holds a value when the decode starts
		during func(s *P2PSyncer, spec fwkdl.CrossReplicaSpec, apply applyFunc)
		want   string // "" if no replica holds a value
	}{
		{
			name:   "replica_that_never_held_a_value_reads_the_owners",
			during: func(*P2PSyncer, fwkdl.CrossReplicaSpec, applyFunc) {},
			want:   gatedPayload,
		},
		{
			name: "replica_that_gives_up_its_value_reads_the_new_owners",
			held: true,
			during: func(s *P2PSyncer, spec fwkdl.CrossReplicaSpec, _ applyFunc) {
				assert.Empty(t, s.SetBatch(t.Context(), spec, []string{testEndpointID, otherEndpointID}, time.Second))
			},
			want: gatedPayload,
		},
		{
			name: "removal_by_the_owner_waits_for_its_value",
			during: func(s *P2PSyncer, _ fwkdl.CrossReplicaSpec, apply applyFunc) {
				apply(s, envelope{Replica: "peer", Deleted: []string{otherEndpointID, testEndpointID}}, 2)
			},
		},
		{
			name: "new_owner_replaces_the_old_one",
			during: func(s *P2PSyncer, _ fwkdl.CrossReplicaSpec, apply applyFunc) {
				apply(s, valueFrom("peer-2", encodeGated(t, "new")), 2)
				apply(s, envelope{Replica: "peer", Deleted: []string{testEndpointID}}, 3)
			},
			want: "new",
		},
		{
			name: "endpoint_deleted_and_set_again_drops_the_value",
			during: func(s *P2PSyncer, spec fwkdl.CrossReplicaSpec, _ applyFunc) {
				deleteThenSet(t.Context(), s, spec)
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			testReceivePaths(t, func(t *testing.T, _ string, apply applyFunc) {
				held := tc.held
				spec := gatedSpec()
				spec.Ownership = fwkdl.OwnershipSingleOwner
				spec.Read = func(string) fwkdl.Cloneable {
					if !held {
						return nil
					}
					return &gatedValue{data: "local"}
				}
				s := newGatedSyncer(t, spec)

				finish := startDecode(t, s, apply, valueFrom("peer", encodeGated(t, gatedPayload)))
				held = false
				done := make(chan struct{})
				go func() {
					defer close(done)
					tc.during(s, spec, apply)
				}()
				synctest.Wait()
				finish()
				<-done

				got, ok, err := s.Get(t.Context(), spec, testEndpointID)
				require.NoError(t, err)
				require.Equal(t, tc.want != "", ok)
				if ok {
					assert.Equal(t, tc.want, got.(*gatedValue).data)
				}
			})
		})
	}
}
