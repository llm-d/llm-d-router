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
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/internal/crossreplica"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

func encodeLoad(tb testing.TB, requests int64) []byte {
	tb.Helper()
	raw, err := crossreplica.EncodeValue(&attrconcurrency.InFlightLoad{Requests: requests})
	require.NoError(tb, err)
	return raw
}

func at(seconds int) time.Time {
	return time.Unix(int64(100+seconds), 0)
}

func peerPrompts(t *testing.T, s *P2PSyncer, h *prefixHarness, endpointID string) [][]uint64 {
	t.Helper()
	snap, _, ok := s.PeerSnapshot(h.spec(), endpointID)
	require.True(t, ok)
	return snap.(*attrprefix.PrefixHashSet).Prompts
}

// The endpoint with the oldest newest value goes first, whichever way that
// newest value came about.
func TestMaxEntriesPerKeyEvictsTheLeastRecentlyReceivedEndpoint(t *testing.T) {
	const first, second, extra = 0, 1, 2
	type step struct {
		at       int
		from     string
		add, del []int
		leave    string
		expire   bool
	}
	for _, tc := range []struct {
		name  string
		steps []step
		want  int
	}{
		{name: "first_received", want: first, steps: []step{
			{at: 0, from: "b", add: []int{first}},
			{at: 1, from: "b", add: []int{second}},
		}},
		{name: "identical_refresh_counts", want: second, steps: []step{
			{at: 0, from: "b", add: []int{first}},
			{at: 1, from: "b", add: []int{second}},
			{at: 2, from: "b", add: []int{first}},
		}},
		{name: "second_replica_counts", want: second, steps: []step{
			{at: 0, from: "b", add: []int{first}},
			{at: 1, from: "b", add: []int{second}},
			{at: 2, from: "c", add: []int{first}},
		}},
		{name: "newest_replica_deletes", want: first, steps: []step{
			{at: 0, from: "b", add: []int{first}},
			{at: 1, from: "b", add: []int{second}},
			{at: 2, from: "c", add: []int{first}},
			{at: 3, from: "c", del: []int{first}},
		}},
		{name: "older_replica_deletes", want: second, steps: []step{
			{at: 0, from: "b", add: []int{first}},
			{at: 1, from: "b", add: []int{second}},
			{at: 2, from: "c", add: []int{first}},
			{at: 3, from: "b", del: []int{first}},
		}},
		{name: "newest_replica_leaves", want: first, steps: []step{
			{at: 0, from: "b", add: []int{first}},
			{at: 1, from: "b", add: []int{second}},
			{at: 2, from: "c", add: []int{first}},
			{leave: "c", at: 3},
		}},
		{name: "older_value_expires", want: second, steps: []step{
			{at: 0, from: "b", add: []int{first}},
			{at: 20, from: "c", add: []int{second}},
			{at: 25, from: "c", add: []int{first}},
			{at: 35, expire: true},
		}},
		{name: "every_value_expired_and_one_returned", want: second, steps: []step{
			{at: 0, from: "b", add: []int{first}},
			{at: 1, from: "c", add: []int{first}},
			{at: 20, from: "b", add: []int{second}},
			{at: 40, expire: true},
			{at: 41, from: "b", add: []int{first}},
		}},
	} {
		for _, version := range []string{protocolVersionV1, protocolVersionV2} {
			t.Run(version+"_"+tc.name, func(t *testing.T) {
				r, ids := limitedReplica(t.Context(), t, 2, 3)
				raw := encodeLoad(t, 5)
				pick := func(indexes []int) []string {
					out := make([]string, len(indexes))
					for i, index := range indexes {
						out[i] = ids[index]
					}
					return out
				}
				joinPeer(r.syncer, "c", at(0))
				for _, st := range tc.steps {
					switch {
					case st.expire:
						r.syncer.expire(at(st.at))
					case st.leave != "":
						require.NoError(t, r.syncer.applyLeavingV2(st.leave, 1, at(st.at)))
					default:
						sendMessage(r.syncer, version, st.from, pick(st.add), pick(st.del), raw, at(st.at))
					}
				}
				sendMessage(r.syncer, version, "b", pick([]int{extra}), nil, raw, at(42))

				assert.Zero(t, r.requests(ids[tc.want]), "the least recently received endpoint stayed")
				assert.NotZero(t, r.requests(ids[1-tc.want]))
				assert.Equal(t, int64(5), r.requests(ids[extra]))
			})
		}
	}
}

// A departing peer's values change only the endpoints it published.
func TestPeerDepartureRefreshesOnlyItsOwnEndpoints(t *testing.T) {
	r, ids := limitedReplica(t.Context(), t, 10, 3)
	raw := encodeLoad(t, 5)
	joinPeer(r.syncer, "leaver", at(0))
	sendMessage(r.syncer, protocolVersionV2, "leaver", ids[:2], nil, raw, at(0))
	sendMessage(r.syncer, protocolVersionV2, "stays", ids[1:], nil, raw, at(0))
	_, before, _ := r.syncer.PeerSnapshot(r.loads.spec(), ids[2])

	require.NoError(t, r.syncer.applyLeavingV2("leaver", 1, at(1)))

	assert.Zero(t, r.requests(ids[0]))
	assert.Equal(t, int64(5), r.requests(ids[1]))
	_, after, _ := r.syncer.PeerSnapshot(r.loads.spec(), ids[2])
	assert.Equal(t, before, after, "an endpoint the peer never published changed version")
}

// A delete record stays until it expires or a newer epoch replaces it, no
// matter how many other endpoints arrive.
func TestV2SequenceEntryLimitKeepsDeletedEpochs(t *testing.T) {
	remove := map[string]func(*testing.T, *P2PSyncer){
		"delete": func(t *testing.T, s *P2PSyncer) {
			require.True(t, s.applySnapshotV2(testPrefixStateKey, "gone", "gone", nil, []string{"a"}, 1, at(1)))
		},
		"leaving": func(t *testing.T, s *P2PSyncer) {
			require.NoError(t, s.applyLeavingV2("gone", 1, at(1)))
		},
	}
	for name, removeA := range remove {
		for _, tc := range []struct {
			name  string
			other []string
			want  [][]uint64
		}{
			{name: "its_only_replica"},
			{name: "one_of_two_replicas", other: []string{"live"}, want: [][]uint64{{42}}},
		} {
			t.Run(name+"_"+tc.name, func(t *testing.T) {
				s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
				s.maxEntriesPerKey = 2
				registerPrefixEndpoints(t, s, h, "a", "b", "c")
				joinPeer(s, "gone", at(0))
				for _, replica := range append([]string{"gone"}, tc.other...) {
					applyPrefixPage(t, s, replica, "a", at(0))
				}
				removeA(t, s)
				assert.NotContains(t, s.seqPeerBytes, "gone", "the deleted window still uses memory")
				applyPrefixPage(t, s, "live", "b", at(2))
				applyPrefixPage(t, s, "live", "c", at(3))

				applyPrefixPage(t, s, "gone", "a", at(4))
				assert.Equal(t, tc.want, peerPrompts(t, s, h, "a"), "a delayed page restored a deleted epoch")

				active, _ := s.applySequenceBatchV2(testPrefixStateKey, "gone", "gone", []*v2pb.SequencePage{{
					EndpointId: "a", Epoch: 8, Elements: [][]byte{encodePrompt(77)},
				}}, 1, at(5))
				require.True(t, active)
				assert.Equal(t, append([][]uint64{{77}}, tc.want...), peerPrompts(t, s, h, "a"), "a newer epoch must replace the record")
			})
		}
	}
}

// The delete record of the only endpoint a key may hold also stays.
func TestV2SequenceEntryLimitOfOneKeepsDeletedEpoch(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	s.maxEntriesPerKey = 1
	registerPrefixEndpoints(t, s, h, "a", "b")
	applyPrefixPage(t, s, "gone", "a", at(0))
	require.True(t, s.applySnapshotV2(testPrefixStateKey, "gone", "gone", nil, []string{"a"}, 1, at(1)))

	applyPrefixPage(t, s, "live", "b", at(2))
	applyPrefixPage(t, s, "gone", "a", at(3))
	assert.Empty(t, peerPrompts(t, s, h, "a"), "a delayed page restored a deleted epoch")

	s.expire(at(62))
	applyPrefixPage(t, s, "live", "b", at(62))
	assert.Equal(t, [][]uint64{{42}}, peerPrompts(t, s, h, "b"), "the expired record must free the slot")
}

// Readers never see the value of an endpoint that the same message evicts or
// deletes, however often a peer resends that message.
func TestMaxEntriesPerKeyNeverExposesAnEvictedValue(t *testing.T) {
	const limit = 2
	raw := encodeLoad(t, 5)
	for _, version := range []string{protocolVersionV1, protocolVersionV2} {
		for _, deletes := range []int{0, 1} {
			t.Run(fmt.Sprintf("%s_%d_deletes", version, deletes), func(t *testing.T) {
				r, ids := limitedReplica(t.Context(), t, limit, limit+1)
				ks := r.syncer.specs[testStateKey]
				aggregate, visible := ks.aggregate, map[string]bool{}
				look := func() {
					for _, id := range ids {
						if r.requests(id) > 0 {
							visible[id] = true
						}
					}
				}
				ks.aggregate = func(values []any) any {
					look()
					return aggregate(values)
				}
				for round := range 4 {
					sendMessage(r.syncer, version, "b", ids, ids[:deletes], raw, at(round))
					look()
				}
				for _, id := range ids {
					_, held := r.syncer.received[testStateKey][id]
					assert.Equal(t, held, visible[id], id)
				}
			})
		}
	}
}

// A key at the limit creates nothing for a new endpoint, from any message type,
// and keeps serving the endpoints it holds.
func TestV2SequenceEntryLimitDefersNewEndpoints(t *testing.T) {
	raw, err := crossreplica.EncodeValue(&attrprefix.PrefixHashSet{Prompts: [][]uint64{{42}}})
	require.NoError(t, err)
	send := map[string]func(*testing.T, *P2PSyncer, string, time.Time){
		"page": func(t *testing.T, s *P2PSyncer, id string, now time.Time) {
			applyPrefixPage(t, s, "peer-2", id, now)
		},
		"v2_snapshot": func(t *testing.T, s *P2PSyncer, id string, now time.Time) {
			require.True(t, s.applySnapshotV2(testPrefixStateKey, "peer-2", "peer-2",
				[]*v2pb.EndpointValue{{EndpointId: id, Payload: raw}}, nil, 1, now))
		},
		"v1_snapshot": func(_ *testing.T, s *P2PSyncer, id string, now time.Time) {
			s.apply(testPrefixStateKey, envelope{Replica: "peer-2", Values: map[string][]byte{id: raw}}, now)
		},
	}
	free := map[string]func(*testing.T, *P2PSyncer){
		"expiry": func(_ *testing.T, s *P2PSyncer) { s.expire(at(62)) },
		"local_delete": func(t *testing.T, s *P2PSyncer) {
			require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, "b"))
		},
	}
	for sendName, sendTo := range send {
		for freeName, freeB := range free {
			t.Run(sendName+"_until_"+freeName, func(t *testing.T) {
				s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
				s.maxEntriesPerKey = 2
				registerPrefixEndpoints(t, s, h, "a", "b", "c")
				applyPrefixPage(t, s, "peer-1", "a", at(0))
				applyPrefixPage(t, s, "peer-1", "b", at(0))
				bytes := s.seqTotalBytes

				sendTo(t, s, "c", at(1))
				assert.Equal(t, []string{"a", "b"}, receivedPrefixEndpoints(s))
				assert.Equal(t, bytes, s.seqTotalBytes)
				assert.Empty(t, peerPrompts(t, s, h, "c"))

				sendTo(t, s, "a", at(2))
				assert.Equal(t, [][]uint64{{42}, {42}}, peerPrompts(t, s, h, "a"), "another replica must join a held endpoint")

				freeB(t, s)
				sendTo(t, s, "c", at(62))
				assert.Equal(t, [][]uint64{{42}}, peerPrompts(t, s, h, "c"), "a free slot must admit the endpoint")
			})
		}
	}
}

// Refreshes carry only the window's position. A receiver that lost the window
// asks for it again, so eviction at the limit would repeat the repairs forever.
func TestV2SequenceEntryLimitRequestsNoRepeatedRepairs(t *testing.T) {
	const limit, groups, rounds = 100, 5, 4
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	s.maxEntriesPerKey = limit
	s.metricsEnabled = true
	ids := make([]string, limit+1)
	for i := range ids {
		ids[i] = fmt.Sprintf("ep-%03d", i)
	}
	registerPrefixEndpoints(t, s, h, ids...)
	for _, id := range ids {
		applyPrefixPage(t, s, "peer-1", id, at(0))
	}
	refresh := func(round int) (repaired []string) {
		for group := range groups {
			var pages []*v2pb.SequencePage
			for i := group; i < len(ids); i += groups {
				pages = append(pages, &v2pb.SequencePage{EndpointId: ids[i], Epoch: 7, Start: 1})
			}
			active, repairs := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "peer-1", pages, 1,
				at(round).Add(time.Duration(group)*time.Second/groups))
			require.True(t, active)
			for _, r := range repairs {
				repaired = append(repaired, r.GetEndpointId())
			}
		}
		return repaired
	}

	for round := 1; round <= rounds; round++ {
		assert.Empty(t, refresh(round), "refresh %d", round)
	}
	assert.Equal(t, ids[:limit], receivedPrefixEndpoints(s))

	require.NoError(t, s.Delete(t.Context(), testPrefixStateKey, ids[0]))
	assert.Equal(t, ids[limit:], refresh(rounds+1), "the free slot admits the waiting endpoint with one repair")
	applyPrefixPage(t, s, "peer-1", ids[limit], at(rounds+2))
	assert.Empty(t, refresh(rounds+2))
	assert.Equal(t, [][]uint64{{42}}, peerPrompts(t, s, h, ids[limit]))
}

// Readers never see a window from a data page that the limit turns away.
func TestV2SequenceEntryLimitPublishesOnlyWhatItKeeps(t *testing.T) {
	s, h := newSequenceTestSyncer(t, time.Minute, time.Second)
	s.maxEntriesPerKey = 2
	ids := []string{"a", "b", "c"}
	registerPrefixEndpoints(t, s, h, ids...)
	version := func(id string) uint64 {
		_, v, ok := s.PeerSnapshot(h.spec(), id)
		require.True(t, ok)
		return v
	}
	before := map[string]uint64{}
	pages := make([]*v2pb.SequencePage, 0, len(ids))
	for _, id := range ids {
		before[id] = version(id)
		pages = append(pages, &v2pb.SequencePage{EndpointId: id, Epoch: 7, Elements: [][]byte{encodePrompt(42)}})
	}
	h.rebuilds.Store(0)

	active, _ := s.applySequenceBatchV2(testPrefixStateKey, "peer-1", "peer-1", pages, 1, at(0))
	require.True(t, active)

	assert.Equal(t, int64(2), h.rebuilds.Load(), "one aggregate per kept endpoint")
	kept := receivedPrefixEndpoints(s)
	require.Len(t, kept, 2)
	for _, id := range ids {
		if slices.Contains(kept, id) {
			assert.Greater(t, version(id), before[id], id)
			continue
		}
		assert.Equal(t, before[id], version(id), "the rejected endpoint %s was published", id)
		assert.Empty(t, peerPrompts(t, s, h, id))
	}
}

// BenchmarkEntryLimitOverflow measures one snapshot for a new endpoint that
// arrives when a key already holds the default limit.
func BenchmarkEntryLimitOverflow(b *testing.B) {
	for _, peers := range []int{1, 7, 64} {
		b.Run(fmt.Sprintf("peers_%d", peers), func(b *testing.B) {
			r, ids := limitedReplica(b.Context(), b, defaultMaxEntriesPerKey, defaultMaxEntriesPerKey+1)
			held, extra := ids[:defaultMaxEntriesPerKey], ids[defaultMaxEntriesPerKey:]
			raw := encodeLoad(b, 5)
			now := time.Now()
			fill := func() {
				now = now.Add(time.Millisecond)
				for peer := range peers {
					sendMessage(r.syncer, protocolVersionV2, fmt.Sprintf("peer-%d", peer), held, nil, raw, now)
				}
			}
			for b.Loop() {
				b.StopTimer()
				require.NoError(b, r.syncer.Delete(b.Context(), testStateKey, extra[0]))
				require.NoError(b, r.syncer.Set(b.Context(), r.loads.spec(), extra[0]))
				fill()
				now = now.Add(time.Millisecond)
				b.StartTimer()
				sendMessage(r.syncer, protocolVersionV2, "peer-0", extra, nil, raw, now)
			}
		})
	}
}

// BenchmarkSnapshotTenEndpoints measures one message with ten endpoints below
// the limit, with changed values and with an identical resend.
func BenchmarkSnapshotTenEndpoints(b *testing.B) {
	for _, version := range []string{protocolVersionV1, protocolVersionV2} {
		for _, changed := range []bool{true, false} {
			b.Run(fmt.Sprintf("%s_changed_%t", version, changed), func(b *testing.B) {
				r, ids := limitedReplica(b.Context(), b, 100, 10)
				raws := [][]byte{encodeLoad(b, 5), encodeLoad(b, 6)}
				now := time.Now()
				b.ReportAllocs()
				i := 0
				for b.Loop() {
					raw := raws[0]
					if changed {
						raw = raws[i%2]
					}
					sendMessage(r.syncer, version, "peer", ids, nil, raw, now)
					i++
				}
			})
		}
	}
}

// BenchmarkPeerDeparture measures applyLeavingV2 for a peer with 100 endpoints.
func BenchmarkPeerDeparture(b *testing.B) {
	r, ids := limitedReplica(b.Context(), b, 1000, 100)
	raw := encodeLoad(b, 5)
	now := time.Now()
	b.ReportAllocs()
	for b.Loop() {
		b.StopTimer()
		joinPeer(r.syncer, "leaver", now)
		sendMessage(r.syncer, protocolVersionV2, "leaver", ids, nil, raw, now)
		b.StartTimer()
		if err := r.syncer.applyLeavingV2("leaver", 1, now); err != nil {
			b.Fatal(err)
		}
	}
}

// joinPeer registers stream 1 of a peer, so that applyLeavingV2 accepts it.
func joinPeer(s *P2PSyncer, replica string, now time.Time) {
	s.recvMu.Lock()
	defer s.recvMu.Unlock()
	s.acceptPeerStreamLocked(linkProtocolV2, replica, replica, 1, true, now)
}
