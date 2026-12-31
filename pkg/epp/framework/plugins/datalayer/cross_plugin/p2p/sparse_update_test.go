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
	"strconv"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

func sparseValues(raw []byte, ids ...string) []*v2pb.EndpointValue {
	values := make([]*v2pb.EndpointValue, len(ids))
	for i, id := range ids {
		values[i] = &v2pb.EndpointValue{EndpointId: id, Payload: raw}
	}
	return values
}

func TestSparseSnapshotEviction(t *testing.T) {
	t.Run("unchanged_takes_no_keep_slot", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			s := newGatedSyncer(t, gatedSpec())
			s.maxEntriesPerKey = 3
			for _, id := range []string{"a", "b", "c", "d", "e"} {
				require.NoError(t, s.Set(t.Context(), gatedSpec(), id))
			}
			now := time.Now()
			streams := make(map[string]uint64)
			for _, peer := range []string{"p", "r", "q"} {
				seq := s.beginInboundStream()
				require.NoError(t, s.activateStreamPeer(peer, peer, seq, now))
				defer s.endInboundStream(peer, seq)
				streams[peer] = seq
			}
			apply := func(peer string, tick int, values []*v2pb.EndpointValue) bool {
				return s.applySnapshotV2(testStateKey, peer, peer, values, nil, streams[peer], now.Add(time.Duration(tick)*time.Millisecond))
			}
			stored := encodeGated(t, "stored")
			require.True(t, apply("p", 0, sparseValues(stored, "a", "b", "c")))
			snapshot := append(sparseValues(encodeGated(t, gatedPayload), "a"), sparseValues(stored, "b", "c")...)
			finish := startDecode(t, s, func(*P2PSyncer, envelope, uint64) bool {
				return apply("p", 1, snapshot)
			}, envelope{})
			defer finish()
			// b is oldest, followed by a. Only a has a pending decode.
			fresh := encodeGated(t, "fresh")
			require.True(t, apply("r", 2, sparseValues(fresh, "a")))
			require.True(t, apply("r", 3, sparseValues(fresh, "c")))
			require.True(t, apply("q", 4, sparseValues(fresh, "d", "e")))
			assert.Contains(t, peerData(s, "a"), "fresh")
			assert.Empty(t, peerData(s, "b"))
		})
	})
}

func TestSparseSnapshotDeletedOnly(t *testing.T) {
	t.Run("only_changed_is_deleted", func(t *testing.T) {
		s := newGatedSyncer(t, gatedSpec())
		stored := encodeGated(t, "stored")
		for _, id := range []string{"a", "b", "c"} {
			require.NoError(t, s.Set(t.Context(), gatedSpec(), id))
		}
		require.True(t, receivePaths["v2"](s, envelope{Replica: "peer", Values: map[string][]byte{"a": stored, "b": stored, "c": stored}}, 1))
		msg, _, _, active, _ := s.changedValues(&fullMessage{
			key: testStateKey, replica: "peer", pod: "peer", protocol: linkProtocolV2, now: time.Now(),
			snapshot: append(sparseValues(encodeGated(t, "changed"), "a"), sparseValues(stored, "b", "c")...),
			deleted:  []string{"a"},
		})
		require.True(t, active)
		assert.Nil(t, msg)
		assert.Empty(t, s.receiving)
		assert.Empty(t, peerData(s, "a"))
		assert.Equal(t, "stored", peerData(s, "b"))
		assert.Equal(t, "stored", peerData(s, "c"))
	})
}

func TestSparseSnapshotDuplicateOrder(t *testing.T) {
	stored, first, last := encodeGated(t, "stored"), encodeGated(t, "first"), encodeGated(t, "last")
	invalid := []byte("invalid")
	for _, tc := range []struct {
		name     string
		payloads [][]byte
		want     string
	}{
		{"changed_then_stored", [][]byte{first, stored}, "stored"},
		{"stored_then_changed", [][]byte{stored, first}, "first"},
		{"changed_stored_changed", [][]byte{first, stored, last}, "last"},
		{"changed_stored_invalid", [][]byte{first, stored, invalid}, "stored"},
		{"changed_then_invalid", [][]byte{first, invalid}, "first"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := newGatedSyncer(t, gatedSpec())
			require.True(t, receivePaths["v2"](s, valueFrom("peer", stored), 1))
			require.True(t, s.applySnapshotV2(testStateKey, "peer", "peer", snapshotOf(tc.payloads...), nil, 0, time.Now()))
			assert.Equal(t, tc.want, peerData(s, testEndpointID))
		})
	}
}

func TestSparseSnapshotSetThreshold(t *testing.T) {
	for _, n := range []int{8, 9} {
		t.Run("changed_"+strconv.Itoa(n), func(t *testing.T) {
			s := newGatedSyncer(t, gatedSpec())
			ids := make([]string, n)
			for i := range ids {
				ids[i] = strconv.Itoa(i)
				require.NoError(t, s.Set(t.Context(), gatedSpec(), ids[i]))
			}
			stored := encodeGated(t, "stored")
			require.True(t, s.applySnapshotV2(testStateKey, "peer", "peer", sparseValues(stored, ids...), nil, 0, time.Now()))
			snapshot := append(sparseValues(encodeGated(t, "new"), ids...), sparseValues(stored, ids[0], ids[n-1])...)
			require.True(t, s.applySnapshotV2(testStateKey, "peer", "peer", snapshot, nil, 0, time.Now()))
			for i, id := range ids {
				want := "new"
				if i == 0 || i == n-1 {
					want = "stored"
				}
				assert.Equal(t, want, peerData(s, id), id)
			}
		})
	}
}

func TestSparseSnapshotIndexGrowth(t *testing.T) {
	stored, changed := encodeGated(t, "stored"), encodeGated(t, "changed")
	t.Run("duplicate_after_index_creation", func(t *testing.T) {
		s := newGatedSyncer(t, gatedSpec())
		ids := make([]string, 10)
		for i := range ids {
			ids[i] = strconv.Itoa(i)
			require.NoError(t, s.Set(t.Context(), gatedSpec(), ids[i]))
		}
		require.True(t, s.applySnapshotV2(testStateKey, "peer", "peer", sparseValues(stored, ids...), nil, 0, time.Now()))
		snapshot := sparseValues(changed, ids[:9]...)
		snapshot = append(snapshot, sparseValues(stored, ids[0])...)
		snapshot = append(snapshot, sparseValues(changed, ids[9])...)
		snapshot = append(snapshot, sparseValues(stored, ids[9])...)
		require.True(t, s.applySnapshotV2(testStateKey, "peer", "peer", snapshot, nil, 0, time.Now()))
		require.Equal(t, "stored", peerData(s, ids[9]))
		require.Equal(t, "stored", peerData(s, ids[0]))
		require.Equal(t, "changed", peerData(s, ids[8]))
	})
}
