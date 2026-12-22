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
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

func newMetricsSyncer(t *testing.T, reg *prometheus.Registry) *P2PSyncer {
	t.Helper()
	var handle fwkplugin.Handle
	if reg != nil {
		handle = fwkplugin.NewEppHandle(t.Context(), nil, fwkplugin.WithMetricsRecorder(reg))
	}
	plug, err := P2PSyncerFactory("p2p", json.NewDecoder(strings.NewReader(`{"port":"9005","protocolVersion":"v2"}`)), handle)
	require.NoError(t, err)
	s := plug.(*P2PSyncer)
	t.Cleanup(s.close)
	return s
}

func gatherSequenced(t *testing.T, reg *prometheus.Registry) map[string]float64 {
	t.Helper()
	families, err := reg.Gather()
	require.NoError(t, err)
	values := map[string]float64{}
	for _, family := range families {
		name, ok := strings.CutPrefix(family.GetName(), "llm_d_epp_p2p_syncer_sequenced_")
		if !ok {
			continue
		}
		for _, metric := range family.GetMetric() {
			if name == "repair_pages_sent_total" {
				require.Empty(t, metric.GetLabel())
			}
			id := name
			for _, label := range metric.GetLabel() {
				switch label.GetName() {
				case "state_key":
					require.Equal(t, string(testPrefixStateKey), label.GetValue())
				case "kind", "outcome":
					id += "/" + label.GetValue()
				default:
					t.Fatalf("unexpected label %s", label.GetName())
				}
			}
			values[id] = metric.GetGauge().GetValue() + metric.GetCounter().GetValue()
			if h := metric.GetHistogram(); h != nil {
				require.Len(t, h.GetBucket(), 13)
				values[id] = h.GetSampleSum()
				values[id+"/count"] = float64(h.GetSampleCount())
			}
		}
	}
	return values
}

func TestV2SequencedMetricsReceiver(t *testing.T) {
	for _, mode := range []string{"converge", "two_gaps", "same_batch", "delete", "expire", "reject"} {
		t.Run(mode, func(t *testing.T) {
			resetSequencedMetrics()
			t.Cleanup(resetSequencedMetrics)
			reg := prometheus.NewRegistry()
			s := newMetricsSyncer(t, reg)
			registerPrefixEndpoints(t, s, newPrefixHarness(), testEndpointID)
			now := time.Now()
			marker := &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 1, Start: 2}
			fill := &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 1, Elements: [][]byte{encodePrompt(1), encodePrompt(2)}}
			apply := func(at time.Time, pages ...*v2pb.SequencePage) {
				s.applySequenceBatchV2(testPrefixStateKey, "a", "a", pages, 0, at)
			}
			if mode == "two_gaps" {
				apply(now, marker)
				apply(now.Add(time.Second), fill)
				apply(now.Add(5*time.Second), &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 1, Start: 3})
				apply(now.Add(6*time.Second), &v2pb.SequencePage{EndpointId: testEndpointID, Epoch: 1, Start: 2, Elements: [][]byte{encodePrompt(3)}})
				got := gatherSequenced(t, reg)
				require.Equal(t, 2., got["repairs_requested_total/initial"])
				require.Zero(t, got["repairs_requested_total/retry"])
				require.Equal(t, 2., got["repair_duration_seconds/count"])
				require.Equal(t, 2., got["repair_duration_seconds"])
				require.Zero(t, got["lagging_windows"])
				return
			}
			if mode == "same_batch" {
				apply(now, marker, fill)
				require.NotContains(t, gatherSequenced(t, reg), "repairs_requested_total/initial")
			} else {
				apply(now, marker)
				apply(now.Add(s.refreshInterval), marker)
				got := gatherSequenced(t, reg)
				require.Equal(t, 1., got["lagging_windows"])
				require.Equal(t, 2., got["max_generation_lag"])
				require.Equal(t, 1., got["repairs_requested_total/initial"])
				require.Equal(t, 1., got["repairs_requested_total/retry"])
				switch mode {
				case "delete":
					s.applySnapshotV2(testPrefixStateKey, "a", "a", nil, []string{testEndpointID}, 0, now)
				case "expire":
					s.expire(now.Add(2 * s.stateTTL))
				case "reject":
					s.seqLimits.window = 1
					apply(now.Add(time.Second), fill)
				case "converge":
					apply(now.Add(time.Second), fill)
				}
			}
			got := gatherSequenced(t, reg)
			require.Contains(t, got, "lagging_windows")
			require.Zero(t, got["lagging_windows"])
			require.Zero(t, got["max_generation_lag"])
			if mode == "converge" {
				require.Equal(t, 1., got["repair_duration_seconds"])
				require.Equal(t, 1., got["repair_duration_seconds/count"])
			} else {
				require.NotContains(t, got, "repair_duration_seconds")
			}
		})
	}
}

func TestV2SequencedMetricsSender(t *testing.T) {
	resetSequencedMetrics()
	t.Cleanup(resetSequencedMetrics)
	reg := prometheus.NewRegistry()
	s := newMetricsSyncer(t, reg)
	other := newMetricsSyncer(t, reg)
	require.False(t, newMetricsSyncer(t, nil).metricsEnabled)
	h := newPrefixHarness()
	ids := []string{"one", "two"}
	for _, id := range ids {
		setHarnessPrefix(h, id, makePrefixSet(0, []uint64{1}))
	}
	registerPrefixEndpoints(t, s, h, ids...)
	req := &v2pb.RepairRequest{StateKey: string(testPrefixStateKey)}
	for _, id := range ids {
		req.Ranges = append(req.Ranges, &v2pb.RepairRange{EndpointId: id, Epoch: s.seqSent[testPrefixStateKey][id].epoch})
	}
	links := []*peerLink{newSenderTestLink(v2CapSequenced, maxV2MessageBytes), newSenderTestLink(v2CapSequenced, maxV2MessageBytes)}
	now := time.Now()
	for i, link := range links {
		rt := newRepairTracker()
		link.repairs.Store(rt)
		rt.addBatch(s, &v2pb.RepairRequest{StateKey: req.StateKey, Ranges: req.Ranges[i:]}, now)
	}
	s.linkList.Store(&links)
	got := gatherSequenced(t, reg)
	require.Equal(t, 3., got["active_repairs"])
	require.Equal(t, 2., got["max_peer_active_repairs"])
	rt := links[1].repairs.Load()
	q := links[1].queue.Load()
	s.promoteRepairs(links[1], q, rt, now)
	s.schedule(now)
	s.complete(links[1], q, takePage(t, q), true, now)
	rt.addBatch(s, &v2pb.RepairRequest{StateKey: req.StateKey, Ranges: req.Ranges[1:]}, now)
	rt.addBatch(s, &v2pb.RepairRequest{StateKey: "untrusted", Ranges: req.Ranges}, now)
	got = gatherSequenced(t, reg)
	require.Equal(t, 3., got["repair_requests_handled_total/accepted"])
	require.Equal(t, 1., got["repair_requests_handled_total/suppressed"])
	require.Equal(t, 2., got["repair_requests_handled_total/ignored"])
	require.Equal(t, 2., got["active_repairs"])
	s.close()
	require.NotContains(t, gatherSequenced(t, reg), "lagging_windows")
	require.Zero(t, gatherSequenced(t, reg)["max_peer_active_repairs"])
	other.close()
}

func TestV2SequencedMetricsSentPage(t *testing.T) {
	resetSequencedMetrics()
	t.Cleanup(resetSequencedMetrics)
	reg := prometheus.NewRegistry()
	s := newMetricsSyncer(t, reg)
	s.listenAddress = "127.0.0.1:0"
	h := newPrefixHarness()
	setHarnessPrefix(h, testEndpointID, makePrefixSet(0, []uint64{1}))
	registerPrefixEndpoints(t, s, h, testEndpointID)
	b := newV2Replica(t, "b", "127.0.0.1:0")
	registerPrefixEndpoints(t, b.syncer, newPrefixHarness(), testEndpointID)
	require.NoError(t, s.Start(t.Context()))
	a := &replica{name: s.podName, syncer: s, peers: &staticPeers{}}
	s.SetPeerSource(a.peers)
	mesh(a, b)
	require.Eventually(t, func() bool {
		got, _, _, _ := storedPrefix(b.syncer, testEndpointID, s.replicaID)
		return got != nil && got.SequenceTip() == 1
	}, eventually, tick)
	link := a.link("b")
	require.NotNil(t, link)
	require.NotNil(t, link.repairs.Load())
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(seqRepairPagesSent) == 1
	}, eventually, tick)
	require.Equal(t, 1., gatherSequenced(t, reg)["repair_pages_sent_total"])
	b.cancel()
	require.Eventually(t, func() bool { return link.repairs.Load() == nil }, eventually, tick)
}

func TestV2SchedulerStaleFirstRepair(t *testing.T) {
	resetSequencedMetrics()
	t.Cleanup(resetSequencedMetrics)
	reg := prometheus.NewRegistry()
	s := newMetricsSyncer(t, reg)
	defer s.close()
	h := newPrefixHarness()
	for _, id := range []string{"ep0", "ep1"} {
		setHarnessPrefix(h, id, makePrefixSet(0, []uint64{1}, []uint64{2}))
	}
	registerPrefixEndpoints(t, s, h, "ep0", "ep1")
	rt := newRepairTracker()
	now := time.Now()
	rt.addBatch(s, &v2pb.RepairRequest{StateKey: string(testPrefixStateKey), Ranges: []*v2pb.RepairRange{{EndpointId: "ep0", Epoch: 1}, {EndpointId: "ep1", Epoch: 2}}}, now)
	l := newSenderTestLink(v2CapSequenced, maxV2MessageBytes)
	l.repairs.Store(rt)
	s.linkList.Store(&[]*peerLink{l})
	q := l.queue.Load()
	require.Len(t, rt.notify, 1)
	<-rt.notify
	s.promoteRepairs(l, q, rt, now)
	// Exhaust the live turns so the next valid repair must precede the new epoch.
	for range maxLiveFramesPerRepair {
		q.offer(&transfer{id: [2]string{"bulk", "live"}}, false)
		s.schedule(now)
		live := takePage(t, q)
		require.Equal(t, transferSnapshot, live.kind)
		s.complete(l, q, live, true, now)
	}
	setHarnessPrefix(h, "ep0", makePrefixSet(0, []uint64{3}))
	registerPrefixEndpoints(t, s, h, "ep0")
	require.Empty(t, q.ready)
	require.Len(t, rt.notify, 1)
	<-rt.notify
	s.promoteRepairs(l, q, rt, now)
	s.schedule(now)
	page := takePage(t, q)
	require.Equal(t, transferRepair, page.primary.kind)
	require.Equal(t, "ep1", page.primary.id[1])
	s.complete(l, q, page, true, now)
	s.schedule(now)
	live := takePage(t, q)
	require.Equal(t, transferSequence, live.primary.kind)
	require.Equal(t, "ep0", live.primary.id[1])
	s.complete(l, q, live, true, now)
	s.schedule(now)
	require.Empty(t, q.ready)
	require.Empty(t, rt.queue)
	require.Equal(t, 1., gatherSequenced(t, reg)["repair_pages_sent_total"])
}
