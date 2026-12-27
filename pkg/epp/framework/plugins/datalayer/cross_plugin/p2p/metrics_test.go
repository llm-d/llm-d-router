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
	"io"
	"maps"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

// resetMetrics isolates a test from earlier ones: the counters are process-wide,
// and a replica whose context was canceled closes in the background.
func resetMetrics(t *testing.T) {
	t.Helper()
	require.Eventually(t, func() bool { return len(seqStateCollector.live()) == 0 }, eventually, tick)
	for _, vec := range []*prometheus.CounterVec{sentMessages, sentBytes, drops, resends} {
		vec.Reset()
	}
}

// gatherMetrics returns the series outside sequenced_*, by name and label values.
func gatherMetrics(t *testing.T, reg *prometheus.Registry) map[string]float64 {
	t.Helper()
	families, err := reg.Gather()
	require.NoError(t, err)
	values := map[string]float64{}
	for _, family := range families {
		name := strings.TrimPrefix(family.GetName(), "llm_d_epp_p2p_syncer_")
		if strings.HasPrefix(name, "sequenced_") {
			continue
		}
		for _, metric := range family.GetMetric() {
			id := []string{name}
			for _, label := range metric.GetLabel() {
				id = append(id, label.GetValue())
			}
			values[strings.Join(id, "/")] = metric.GetGauge().GetValue() + metric.GetCounter().GetValue()
		}
	}
	return values
}

func gatherNonzero(t *testing.T, reg *prometheus.Registry) map[string]float64 {
	t.Helper()
	values := gatherMetrics(t, reg)
	maps.DeleteFunc(values, func(_ string, v float64) bool { return v == 0 })
	return values
}

func TestMetricsStartAtZero(t *testing.T) {
	const want = `
# HELP llm_d_epp_p2p_syncer_drops_total [ALPHA] Messages, endpoints, snapshot values, sequence pages and sequenced windows dropped at a limit, by reason.
# TYPE llm_d_epp_p2p_syncer_drops_total counter
llm_d_epp_p2p_syncer_drops_total{protocol="v1",reason="endpoint_limit"} 0
llm_d_epp_p2p_syncer_drops_total{protocol="v1",reason="max_peers"} 0
llm_d_epp_p2p_syncer_drops_total{protocol="v1",reason="queue_full"} 0
llm_d_epp_p2p_syncer_drops_total{protocol="v2",reason="endpoint_limit"} 0
llm_d_epp_p2p_syncer_drops_total{protocol="v2",reason="max_peers"} 0
llm_d_epp_p2p_syncer_drops_total{protocol="v2",reason="queue_full"} 0
llm_d_epp_p2p_syncer_drops_total{protocol="v2",reason="sequence_peer_limit"} 0
llm_d_epp_p2p_syncer_drops_total{protocol="v2",reason="sequence_total_limit"} 0
llm_d_epp_p2p_syncer_drops_total{protocol="v2",reason="sequence_window_limit"} 0
# HELP llm_d_epp_p2p_syncer_max_peer_queued_bytes [ALPHA] Largest number of bytes queued for any single peer.
# TYPE llm_d_epp_p2p_syncer_max_peer_queued_bytes gauge
llm_d_epp_p2p_syncer_max_peer_queued_bytes 0
# HELP llm_d_epp_p2p_syncer_peer_links [ALPHA] Links to discovered peers, by whether their stream is open.
# TYPE llm_d_epp_p2p_syncer_peer_links gauge
llm_d_epp_p2p_syncer_peer_links{state="connected"} 0
llm_d_epp_p2p_syncer_peer_links{state="disconnected"} 0
# HELP llm_d_epp_p2p_syncer_resends_total [ALPHA] Attempts to resend the published state to a peer whose link connected.
# TYPE llm_d_epp_p2p_syncer_resends_total counter
llm_d_epp_p2p_syncer_resends_total{protocol="v1"} 0
llm_d_epp_p2p_syncer_resends_total{protocol="v2"} 0
# HELP llm_d_epp_p2p_syncer_sent_bytes_total [ALPHA] Bytes of the messages sent to peers.
# TYPE llm_d_epp_p2p_syncer_sent_bytes_total counter
llm_d_epp_p2p_syncer_sent_bytes_total{protocol="v1"} 0
llm_d_epp_p2p_syncer_sent_bytes_total{protocol="v2"} 0
# HELP llm_d_epp_p2p_syncer_sent_messages_total [ALPHA] Messages sent to peers.
# TYPE llm_d_epp_p2p_syncer_sent_messages_total counter
llm_d_epp_p2p_syncer_sent_messages_total{protocol="v1"} 0
llm_d_epp_p2p_syncer_sent_messages_total{protocol="v2"} 0
`
	resetMetrics(t)
	reg := prometheus.NewRegistry()
	newMetricsSyncer(t, reg)
	require.NoError(t, testutil.GatherAndCompare(reg, strings.NewReader(want),
		"llm_d_epp_p2p_syncer_drops_total",
		"llm_d_epp_p2p_syncer_max_peer_queued_bytes",
		"llm_d_epp_p2p_syncer_peer_links",
		"llm_d_epp_p2p_syncer_resends_total",
		"llm_d_epp_p2p_syncer_sent_bytes_total",
		"llm_d_epp_p2p_syncer_sent_messages_total",
	))
}

func TestMetricsQueueDropsAndLinks(t *testing.T) {
	resetMetrics(t)
	reg := prometheus.NewRegistry()
	s, other := newMetricsSyncer(t, reg), newMetricsSyncer(t, reg)

	link := func(protocol int32, queued int64) *peerLink {
		l := &peerLink{}
		l.setProtocol(protocol).bytes.Store(queued)
		return l
	}
	// The second link is one byte short of its byte limit, so it drops every
	// message. The other two fill sendQueueLimit slots first.
	links := []*peerLink{link(linkProtocolV1, 0), link(linkProtocolV1, maxQueuedBytes-1), link(linkProtocolV2, 0)}
	links[0].downSince.Store(1)
	s.linkList.Store(&links)
	msg := make([]byte, 4)
	for range sendQueueLimit + 2 {
		s.enqueue(msg)
	}
	for range sendQueueLimit + 1 {
		s.enqueueV2(msg)
	}
	other.linkList.Store(&[]*peerLink{link(linkProtocolV2, maxQueuedBytes), link(linkProtocolV2, 0)})
	unregistered := newMetricsSyncer(t, nil)
	unregistered.linkList.Store(&[]*peerLink{link(linkProtocolV1, maxQueuedBytes+1)})
	unregistered.enqueue(msg)
	require.Equal(t, map[string]float64{
		"drops_total/v1/queue_full": 2 + sendQueueLimit + 2,
		"drops_total/v2/queue_full": 1,
		"peer_links/connected":      4,
		"peer_links/disconnected":   1,
		"max_peer_queued_bytes":     maxQueuedBytes,
	}, gatherNonzero(t, reg))
}

// Negotiation can switch the link to a new queue after a publish loaded the
// full one.
func TestMetricsQueueFullAfterProtocolSwitch(t *testing.T) {
	fills := map[string]func(*linkQueue){
		"bytes": func(q *linkQueue) { q.bytes.Store(maxQueuedBytes) },
		"slots": func(q *linkQueue) {
			for range sendQueueLimit {
				q.ch <- queuedFrame{}
			}
		},
	}
	for _, tt := range []struct{ from, to int32 }{
		{from: linkProtocolV1, to: linkProtocolV2},
		{from: linkProtocolV2, to: linkProtocolV1},
	} {
		for limit, fill := range fills {
			t.Run(protocolLabels[tt.from]+"_"+limit, func(t *testing.T) {
				resetMetrics(t)
				reg := prometheus.NewRegistry()
				s := newMetricsSyncer(t, reg)
				link := &peerLink{}
				q := link.setProtocol(tt.from)
				fill(q)
				link.setProtocol(tt.to)
				s.enqueueFrameToLink(link, q, maxQueuedBytes, queuedFrame{data: make([]byte, 4)})
				require.Equal(t, map[string]float64{
					"drops_total/" + protocolLabels[tt.from] + "/queue_full": 1,
				}, gatherNonzero(t, reg))
			})
		}
	}
}

// A v2 peer without a stream takes no messages, so removals fill its queue.
func TestMetricsDeletesForDisconnectedPeer(t *testing.T) {
	resetMetrics(t)
	reg := prometheus.NewRegistry()
	s := newMetricsSyncer(t, reg)
	link := &peerLink{}
	link.setProtocol(linkProtocolV2)
	link.downSince.Store(1)
	s.linkList.Store(&[]*peerLink{link})
	for i := range sendQueueLimit + 1 {
		require.NoError(t, s.Delete(t.Context(), testStateKey, "x/"+strconv.Itoa(i)))
	}
	got := gatherNonzero(t, reg)
	require.Positive(t, got["max_peer_queued_bytes"])
	delete(got, "max_peer_queued_bytes")
	require.Equal(t, map[string]float64{
		"drops_total/v2/queue_full": 1,
		"peer_links/disconnected":   1,
	}, got)
}

func TestMetricsQueuedDeleteAcrossRetry(t *testing.T) {
	resetMetrics(t)
	reg := prometheus.NewRegistry()
	s := newMetricsSyncer(t, reg)
	link := newSenderTestLink(v2CapSnapshot, maxV2MessageBytes)
	s.linkList.Store(&[]*peerLink{link})
	q := link.queue.Load()
	require.NoError(t, s.Delete(t.Context(), testStateKey, testEndpointID))
	page := takePage(t, q)
	queued := func() float64 { return gatherMetrics(t, reg)["max_peer_queued_bytes"] }
	require.Equal(t, float64(page.size), queued())
	require.ErrorIs(t, sendTestPage(s, &brokenStream{}, link, q, page), io.EOF)
	require.Equal(t, float64(page.size), queued())
	s.schedule(time.Now())
	require.NoError(t, sendTestPage(s, &sentFrames{}, link, q, takePage(t, q)))
	require.Zero(t, queued())
}

func TestMetricsMaxPeersDrops(t *testing.T) {
	resetMetrics(t)
	reg := prometheus.NewRegistry()
	s := newMetricsSyncer(t, reg)
	for i := range maxPeers {
		s.peers["replica-"+strconv.Itoa(i)] = &peerState{}
	}
	now := time.Now()
	s.apply(testStateKey, envelope{Replica: "new-v1", Pod: "new-v1"}, now)
	require.Error(t, s.activateStreamPeer("new-v2", "new-v2", 0, now))
	s.applySnapshotV2(testStateKey, "new-v2", "new-v2", nil, nil, 0, now)
	s.applySequenceBatchV2(testStateKey, "new-v2", "new-v2", nil, 0, now)
	require.Equal(t, map[string]float64{
		"drops_total/v1/max_peers": 1,
		"drops_total/v2/max_peers": 3,
	}, gatherNonzero(t, reg))
}

// A full key with snapshot values evicts endpoints, and one with sequenced
// windows keeps new endpoints out.
func TestMetricsEndpointLimitDrops(t *testing.T) {
	resetMetrics(t)
	reg := prometheus.NewRegistry()
	s := newMetricsSyncer(t, reg)
	s.maxEntriesPerKey = 2
	ids := []string{"x/0", "x/1", "x/2", "x/3"}
	loads := newLoads()
	for _, id := range ids {
		require.NoError(t, s.Set(t.Context(), loads.spec(), id))
	}
	registerPrefixEndpoints(t, s, newPrefixHarness(), ids...)
	raw := encodeLoad(t, 5)

	// Each message brings the key to two endpoints above the limit.
	sendMessage(s, protocolVersionV1, "b", ids, nil, raw, at(0))
	sendMessage(s, protocolVersionV2, "b", ids, nil, raw, at(1))
	require.Equal(t, map[string]float64{
		"drops_total/v1/endpoint_limit": 2,
		"drops_total/v2/endpoint_limit": 2,
	}, gatherNonzero(t, reg))

	applyPrefixPage(t, s, "c", ids[0], at(2))
	applyPrefixPage(t, s, "c", ids[1], at(2))
	applyPrefixPage(t, s, "c", ids[2], at(2))
	applyPrefixPage(t, s, "c", ids[2], at(3))
	s.apply(testPrefixStateKey, envelope{Replica: "b", Values: map[string][]byte{ids[3]: raw}}, at(3))
	require.Equal(t, map[string]float64{
		"drops_total/v1/endpoint_limit": 3,
		"drops_total/v2/endpoint_limit": 4,
	}, gatherNonzero(t, reg))
}

func TestMetricsSequenceLimitDrops(t *testing.T) {
	const (
		slot = sequencedElementOverhead + 8 // charged for one 8-byte prompt
		low  = 2*slot - 1
	)
	for _, tt := range []struct {
		reason string
		limits sequencedLimits
	}{
		{reason: "sequence_window_limit", limits: sequencedLimits{window: low, peer: 9 * slot, total: 9 * slot}},
		{reason: "sequence_peer_limit", limits: sequencedLimits{window: 9 * slot, peer: low, total: 9 * slot}},
		{reason: "sequence_total_limit", limits: sequencedLimits{window: 9 * slot, peer: 9 * slot, total: low}},
	} {
		t.Run(tt.reason, func(t *testing.T) {
			resetMetrics(t)
			reg := prometheus.NewRegistry()
			s := newMetricsSyncer(t, reg)
			s.seqLimits = tt.limits
			registerPrefixEndpoints(t, s, newPrefixHarness(), testEndpointID)
			now := time.Now()
			apply := func(epoch, start uint64, elements ...[]byte) {
				page := &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: epoch, Start: start, Elements: elements}
				s.applySequenceBatchV2(testPrefixStateKey, "a", "a", []*v2pb.SequencePage{page}, 0, now)
			}

			// A peer's Delete is not a limit.
			apply(1, 0, encodePrompt(1))
			s.applySnapshotV2(testPrefixStateKey, "a", "a", nil, []string{testEndpointID}, 0, now)
			require.Empty(t, gatherNonzero(t, reg))

			// One page over the limit. Later pages of the rejected epoch are ignored.
			apply(2, 0, encodePrompt(1), encodePrompt(2))
			apply(2, 0, encodePrompt(1))
			require.Equal(t, map[string]float64{"drops_total/v2/" + tt.reason: 1}, gatherNonzero(t, reg))

			// The same epoch counts again once its rejected record expired.
			now = now.Add(2 * s.stateTTL)
			s.expire(now)
			apply(2, 0, encodePrompt(1), encodePrompt(2))
			require.Equal(t, map[string]float64{"drops_total/v2/" + tt.reason: 2}, gatherNonzero(t, reg))

			// The second page exceeds the limit only together with the stored prompt.
			apply(3, 0, encodePrompt(1))
			apply(3, 1, encodePrompt(2))
			require.Equal(t, map[string]float64{"drops_total/v2/" + tt.reason: 3}, gatherNonzero(t, reg))
		})
	}
}

func TestMetricsSkipFailedSends(t *testing.T) {
	messages, bytes := prometheus.NewCounter(prometheus.CounterOpts{}), prometheus.NewCounter(prometheus.CounterOpts{})
	stream := &countedStream{ClientStream: &brokenStream{left: 1}, messages: messages, bytes: bytes}
	require.NoError(t, stream.SendMsg(make([]byte, 5)))
	require.ErrorIs(t, stream.SendMsg(make([]byte, 7)), io.EOF)
	require.Equal(t, 1., testutil.ToFloat64(messages))
	require.Equal(t, 5., testutil.ToFloat64(bytes))
}

func TestMetricsSendsAndResends(t *testing.T) {
	resetMetrics(t)
	reg := prometheus.NewRegistry()
	a := newV2ReplicaWithTimers(t, "a", 2*time.Hour, time.Hour)
	b := newRecordingV2Server(t, "b", maxV2MessageBytes,
		v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED)
	legacy := newV1OnlyPeer(t, "127.0.0.1:0")
	require.NoError(t, registerMetrics(reg, a.syncer))
	t.Cleanup(a.syncer.close)
	for i := range a.syncer.lastSend {
		// No heartbeat falls due during the test.
		a.syncer.lastSend[i].Store(time.Now().UnixNano())
	}
	received := func(n int) {
		t.Helper()
		require.Eventually(t, func() bool { return len(b.received()) == n }, eventually, tick)
	}

	// No link is open yet, so b gets the load and the window's position on connect.
	a.loads.set(testEndpointID, 5)
	a.publish(t)
	prefixes := newPrefixHarness()
	setHarnessPrefix(prefixes, testEndpointID, makePrefixSet(0, []uint64{1}))
	registerPrefixEndpoints(t, a.syncer, prefixes, testEndpointID)
	a.peers.set(peerOf("b", b.address()))
	received(2)
	b.sendRepair(&v2pb.RepairRequest{
		StateKey: string(testPrefixStateKey),
		Ranges:   []*v2pb.RepairRange{{EndpointId: testEndpointID, Epoch: 1}},
	})
	received(3)
	require.NoError(t, a.syncer.Delete(t.Context(), testPrefixStateKey, testEndpointID))
	received(4)
	a.syncer.sendHeartbeat()
	received(5)
	a.peers.set(peerOf("b", b.address()), peerOf("legacy", legacy.address()))

	v2Bytes := 0
	for _, req := range b.received() {
		v2Bytes += proto.Size(req)
	}
	v1Message, err := a.syncer.encodeMessage(testStateKey, envelope{Values: map[string][]byte{testEndpointID: encodeLoad(t, 5)}})
	require.NoError(t, err)
	// A send is counted after SendMsg returns, so a peer can receive it first.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Equal(c, map[string]float64{
			"sent_messages_total/v2": 5,
			"sent_bytes_total/v2":    float64(v2Bytes),
			"sent_messages_total/v1": 1,
			"sent_bytes_total/v1":    float64(len(v1Message)),
			"resends_total/v2":       1,
			"resends_total/v1":       1,
			"peer_links/connected":   2,
		}, gatherNonzero(t, reg))
	}, eventually, tick)
}
