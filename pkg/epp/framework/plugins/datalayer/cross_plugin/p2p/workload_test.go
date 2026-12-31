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
	"encoding/binary"
	"encoding/gob"
	"fmt"
	"math/rand/v2"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/cespare/xxhash/v2"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/p2p/internal/v2pb"
)

func TestReplicationWorkload(t *testing.T) {
	for _, version := range workloadModes {
		t.Run(version, func(t *testing.T) {
			replicas, cold := workloadMesh(t, version, 3, 10, 8500, false)
			w := replicas[0]
			if w.sequenced {
				require.Positive(t, cold.repairReq)
				require.Equal(t, int64(60*8500*8), cold.hashBytes)
			}
			var first fwkdl.SequencedValue = w.windows[w.ids[0]].value
			require.Equal(t, uint64(5), first.SequenceTip())
			require.Equal(t, 500*8, first.ElementSize(4))

			var stats workloadStats
			for range 5 {
				w.step(true)
				w.publish(t, &stats)
			}
			require.Equal(t, 8, w.prompts)
			next := w.windows[w.ids[0]].value
			require.Equal(t, uint64(1), next.SequenceBase())
			delta := next.AppendElement(nil, first.SequenceTip())
			require.Len(t, delta, 16000)
			got, err := first.Advance(next.SequenceBase(), [][]byte{delta})
			require.NoError(t, err)
			require.Equal(t, next, got)
			// Six changed endpoints on ticks 1-4, then all ten on tick 5.
			if w.sequenced {
				require.Equal(t, int64(8*16000*2), stats.hashBytes)
				require.Positive(t, stats.marker)
				require.Equal(t, stats.delivered, stats.marker+stats.delta+stats.repairFwd+stats.control)
				require.Less(t, (stats.delivered+stats.repairReq)*5, int64(5_000_000))
			} else {
				require.Equal(t, int64(16*8500*8*2), stats.hashBytes)
			}
			require.Positive(t, stats.control)
			require.Greater(t, stats.offered, stats.hashBytes+stats.control)
			require.Equal(t, stats.offered, stats.delivered)
			require.Equal(t, 5, stats.counters)
			require.Zero(t, stats.dropped)

			stats = workloadStats{}
			for range 4 {
				w.step(false)
				w.publish(t, &stats)
				require.Zero(t, stats.hashBytes)
			}
			w.step(false)
			w.publish(t, &stats)
			require.Equal(t, 8, w.prompts)
			if w.sequenced {
				require.Zero(t, stats.hashBytes)
				require.Positive(t, stats.marker)
			} else {
				require.Equal(t, int64(10*8500*8*2), stats.hashBytes)
			}
			require.Equal(t, stats.offered, stats.delivered)
			for _, link := range w.links {
				require.Zero(t, link.queue.bytes.Load())
				require.Empty(t, link.queue.ch)
				require.Empty(t, link.queue.index)
				require.Empty(t, link.queue.ready)
				if w.sequenced {
					require.Empty(t, link.peer.repairs.Load().queue)
				}
				for id, window := range w.windows {
					rv := link.dst.received[workloadKey][id].byReplica[w.sender.replicaID]
					require.NotNil(t, rv)
					got := rv.value.(*attrprefix.PrefixHashSet)
					require.Equal(t, window.value.Base, got.Base)
					require.Equal(t, window.value.Prompts, got.Prompts)
				}
			}
		})
	}
}

func TestWorkloadSinkBounds(t *testing.T) {
	for _, version := range workloadModes {
		t.Run(version, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				replicas, _ := workloadMesh(t, version, 3, 1, 8500, false)
				w := replicas[0]
				var warm workloadStats
				w.tick = 5
				w.publish(t, &warm)
				time.Sleep(2 * defaultRefreshInterval)
				start := time.Now()
				// Hold one queue's entire byte allowance across a counter-only tick.
				q := w.links[0].queue
				limit := int64(maxQueuedBytes)
				if version != protocolVersionV1 {
					limit = maxV2QueuedBytes
				}
				q.bytes.Store(limit)
				var stats workloadStats
				w.step(false)
				w.publish(t, &stats)
				require.Zero(t, time.Since(start))
				require.Equal(t, limit, q.bytes.Swap(0))
				if version != protocolVersionV1 {
					require.Zero(t, w.shed.Load())
					require.Zero(t, stats.dropped)
					require.Zero(t, stats.counters)
					require.Equal(t, 2*stats.delivered, stats.offered)
					w.sender.schedule(time.Now())
					deferred := takePage(t, q)
					probe, err := w.counterFrame()
					require.NoError(t, err)
					require.Equal(t, probe, encodePage(t, deferred))
					w.sender.complete(w.links[0].peer, q, deferred, true, time.Now())
					require.Empty(t, q.index)
					w.step(false)
					w.publish(t, &stats)
					require.Equal(t, 1, stats.counters)
					require.Zero(t, stats.dropped)
				} else {
					require.Equal(t, 1, stats.dropped)
					require.Zero(t, stats.counters)
					require.Zero(t, stats.latency)
					require.Positive(t, stats.delivered)
					require.Equal(t, 2*stats.delivered, stats.offered)
					w.step(false)
					w.publish(t, &stats)
					require.Equal(t, 1, stats.counters)
					require.Equal(t, 1, stats.dropped)
				}
				// Offered traffic includes refreshes deferred on every link.
				for _, link := range w.links {
					link.queue.bytes.Store(limit)
				}
				w.tick = 10
				var lost workloadStats
				w.publish(t, &lost)
				require.Zero(t, time.Since(start))
				require.Zero(t, lost.delivered)
				probe, err := w.counterFrame()
				require.NoError(t, err)
				require.Equal(t, warm.offered-warm.control+int64(2*len(probe)), lost.offered)
				if version == protocolVersionV1 {
					require.Equal(t, 2, lost.dropped)
					return
				}
				if w.sequenced {
					id := w.ids[0]
					win := w.sender.seqSent[workloadKey][id]
					marker, err := marshalSequenceBatch(string(workloadKey), []*v2pb.SequencePage{{
						EndpointId: id, Epoch: win.epoch, Base: win.base, Start: win.tip,
					}})
					require.NoError(t, err)
					require.Equal(t, int64(len(w.links)*(len(probe)+len(marker))), lost.offered)
				}
				require.Zero(t, lost.dropped)
				require.Zero(t, w.shed.Load())
				for _, l := range w.links {
					l.queue.bytes.Store(0)
				}
				now := w.start.Add(10 * publishPeriod)
				w.sender.schedule(now)
				for _, l := range w.links {
					for i := range 2 {
						p := takePage(t, l.queue)
						data := encodePage(t, p)
						if i == 0 {
							require.Equal(t, probe, data)
						} else {
							require.Equal(t, string(workloadKey), p.stateKey)
						}
						w.deliver(t, l, data, false, now, &workloadStats{})
						w.sender.complete(l.peer, l.queue, p, true, now)
						w.sender.schedule(now)
					}
					require.True(t, l.queue.isEmpty())
					require.Zero(t, l.queue.bytes.Load())
					require.Empty(t, l.queue.ready)
				}
				for i := range sendQueueLimit + 1 {
					require.NoError(t, w.sender.Delete(t.Context(), testStateKey, strconv.Itoa(i)))
				}
				require.Equal(t, int64(len(w.links)), w.shed.Load())
				require.Zero(t, w.deleteLogs.Load())
			})
		})
	}
}

const (
	workloadSnapshot                 = "v2-snapshot"
	workloadSequenced                = "v2-sequenced"
	publishPeriod                    = 20 * time.Millisecond
	hashesPerPrompt                  = 2000
	workloadKey       fwkdl.StateKey = "approx-prefix:benchmark"
)

var workloadModes = []string{protocolVersionV1, workloadSnapshot, workloadSequenced}

type workloadWindow struct {
	value   *attrprefix.PrefixHashSet
	hashes  int
	last    *sentValue
	lastTip uint64
}

type workloadFrame struct {
	data []byte
	at   time.Time
}

type workloadLink struct {
	peer    *peerLink
	dst     *P2PSyncer
	stream  uint64
	queue   *linkQueue
	slab    []byte
	drained chan struct{}
	frames  []workloadFrame
}

func (l *workloadLink) drain() {
	for frame := range l.queue.ch {
		if frame.data == nil {
			l.drained <- struct{}{}
			continue
		}
		at := time.Now()
		l.queue.bytes.Add(-int64(len(frame.data)))
		l.frames = append(l.frames, workloadFrame{data: frame.data, at: at})
	}
}

type workload struct {
	deleteLogs              atomic.Int64
	sequenced               bool
	start                   time.Time
	shed                    atomic.Int64
	frameBytes, entryBytes  int
	sender                  *P2PSyncer
	links                   []*workloadLink
	ids                     []string
	windows                 map[string]*workloadWindow
	random                  *rand.Rand
	capacity, tick, prompts int
}

type workloadStats struct {
	marker, delta, repairFwd, repairReq    int64
	frames, repairFrames, reqFrames        int
	logical                                time.Duration
	offered, delivered, control, hashBytes int64
	counters, dropped                      int
	latency                                time.Duration
}

func newWorkload(t testing.TB, version string, replica, peers, endpoints, capacity int) *workload {
	w := &workload{
		capacity: capacity, random: rand.New(rand.NewPCG(1, uint64(replica))),
		windows: make(map[string]*workloadWindow, endpoints),
	}
	ctx := log.IntoContext(t.Context(), funcr.New(func(_, msg string) {
		if strings.Contains(msg, "deleteDrops") && !strings.Contains(msg, "peer") {
			w.deleteLogs.Add(1)
		}
		if strings.Contains(msg, "send queue full") {
			w.shed.Add(1)
		}
	}, funcr.Options{}))
	name := fmt.Sprintf("router-%d", replica)
	s := newP2PSyncer(ctx, "p2p", name, "", "", time.Second, defaultRefreshInterval)
	w.sender = s
	s.queueFullLog.Every = 1
	w.sequenced = version == workloadSequenced
	// Keep real-time scheduling calls inside the logical refill interval.
	w.start = time.Now().Add(time.Hour).Truncate(maintenanceInterval)
	t.Cleanup(s.close)
	protocol := linkProtocolV1
	if version != protocolVersionV1 {
		s.protocolVersion = protocolVersionV2
		protocol = linkProtocolV2
	}
	var drainers sync.WaitGroup
	links := make([]*peerLink, peers)
	for i := range links {
		links[i] = &peerLink{}
		if version == workloadSnapshot {
			links[i].v2Cap.Store(v2CapSnapshot)
		}
		link := &workloadLink{peer: links[i], queue: links[i].setProtocol(protocol), drained: make(chan struct{}, 1)}
		w.links = append(w.links, link)
		if version == protocolVersionV1 {
			drainers.Go(link.drain)
		}
	}
	if !w.sequenced {
		s.linkList.Store(&links)
	}
	t.Cleanup(func() {
		for _, link := range w.links {
			close(link.queue.ch)
		}
		drainers.Wait()
	})
	for i := range endpoints {
		id := fmt.Sprintf("pool/endpoint-%03d", i)
		value := &attrprefix.PrefixHashSet{}
		for left := capacity; left > 0; left -= hashesPerPrompt {
			value.AppendContent(w.prompt(min(left, hashesPerPrompt)))
		}
		w.ids = append(w.ids, id)
		w.windows[id] = &workloadWindow{value: value, hashes: capacity}
	}
	return w
}

func (w *workload) prompt(n int) []uint64 {
	hashes := make([]uint64, n)
	for i := range hashes {
		hashes[i] = w.random.Uint64()
	}
	return hashes
}

// Advance logical time independently of encoder throughput. Trim whole prompts
// as approximateprefix does, including the partial prompt at the window edge.
func (w *workload) step(active bool) {
	w.tick++
	if !active {
		return
	}
	arrivals := func(tick int) int { return tick * 80 / int(time.Second/publishPeriod) }
	for range arrivals(w.tick) - arrivals(w.tick-1) {
		window := w.windows[w.ids[w.prompts%len(w.ids)]]
		w.prompts++
		old := window.value
		base := old.SequenceBase()
		window.hashes += hashesPerPrompt
		for window.hashes > w.capacity {
			window.hashes -= old.ElementSize(base) / 8
			base++
		}
		next := &attrprefix.PrefixHashSet{Base: base}
		next.Prompts = append(next.Prompts, old.Prompts[base-old.Base:]...)
		next.AppendContent(w.prompt(hashesPerPrompt))
		window.value = next
	}
}

// SetBatch samples time once before scanning endpoints. Make only every fifth
// tick due for refresh, independent of time spent encoding previous batches.
func (w *workload) publish(t testing.TB, stats *workloadStats) {
	s := w.sender
	if s.protocolVersion == protocolVersionV2 {
		now := w.start.Add(time.Duration(w.tick) * publishPeriod)
		// Run maintenance at its own cadence between publisher ticks.
		if due := s.outbound.refill; !due.IsZero() && due.Before(now) {
			s.schedule(due)
		}
		s.schedule(now)
	}
	ctx := t.Context()
	counter := fwkdl.CrossReplicaSpec{
		Aggregate: workloadAggregate,
		StateKey:  testStateKey,
		Read:      func(string) fwkdl.Cloneable { return &attrconcurrency.InFlightLoad{Requests: int64(w.tick)} },
	}
	prefix := fwkdl.CrossReplicaSpec{
		Aggregate: workloadAggregate,
		StateKey:  workloadKey,
		Read:      func(id string) fwkdl.Cloneable { return w.windows[id].value },
	}

	s.sendMu.Lock()
	stamp := time.Now()
	if time.Duration(w.tick)*publishPeriod%s.refreshInterval == 0 {
		stamp = time.Time{}
	}
	for _, prev := range s.seqSent[workloadKey] {
		prev.sentAt = stamp
	}
	for _, prev := range s.sent[workloadKey] {
		prev.sentAt = stamp
	}
	s.sendMu.Unlock()

	var wg sync.WaitGroup
	var started time.Time
	var failures map[string]error
	wg.Go(func() {
		started = time.Now()
		failures = s.SetBatch(ctx, counter, []string{testEndpointID}, 0)
	})
	prefixFailures := s.SetBatch(ctx, prefix, w.ids, 0)
	wg.Wait()
	if len(prefixFailures)+len(failures) != 0 {
		t.Fatalf("SetBatch failures: prefix %v, counter %v", prefixFailures, failures)
	}

	if s.protocolVersion == protocolVersionV2 {
		if w.tick == 0 && !w.sequenced {
			w.collectScheduled(t, stats, time.Time{})
			w.start = s.outbound.refill
			s.schedule(w.start)
		} else if w.tick > 0 {
			w.collectScheduled(t, stats, started)
		}
		return
	}
	// A FIFO boundary after both publishers finish also completes ticks where
	// a queue shed the counter. No further frames can arrive until the next tick.
	for _, link := range w.links {
		link.queue.ch <- queuedFrame{}
	}
	w.collect(t, stats, started)
}

// Reconstruct only the counter from SetBatch's recorded payload. This also
// gives its offered size if every link dropped it.
func (w *workload) counterFrame() ([]byte, error) {
	s := w.sender
	data := s.sent[testStateKey][testEndpointID].data
	if s.protocolVersion == protocolVersionV1 {
		return s.encodeMessage(testStateKey, envelope{Values: map[string][]byte{testEndpointID: data}})
	}
	snap := &v2pb.SnapshotBatch{
		StateKey: string(testStateKey),
		Values:   []*v2pb.EndpointValue{{EndpointId: testEndpointID, Payload: data}},
	}
	return proto.Marshal(&v2pb.SyncRequest{Body: &v2pb.SyncRequest_Snapshot{Snapshot: snap}})
}

// SetBatch reports encoding failures but queue admission is best effort.
// Count every rejected copy, even if no peer observed the frame.
func (w *workload) collect(t testing.TB, stats *workloadStats, started time.Time) {
	counter, err := w.counterFrame()
	if err != nil {
		t.Fatal(err)
	}
	shed := int(w.shed.Swap(0))
	copies, missing := shed, 0

	var last time.Time
	var delivered int
	for _, link := range w.links {
		if w.sender.protocolVersion == protocolVersionV1 {
			<-link.drained
		}
		found := false

		for _, frame := range link.frames {

			copies++
			if link.dst != nil {
				if w.sender.protocolVersion == protocolVersionV1 {
					var env envelope
					require.NoError(t, gob.NewDecoder(bytes.NewReader(frame.data)).Decode(&env))
					link.dst.apply(fwkdl.StateKey(env.Key), env, frame.at)
				} else {
					var req v2pb.SyncRequest
					require.NoError(t, proto.Unmarshal(frame.data, &req))
					snap := req.GetSnapshot()
					link.dst.applySnapshotV2(fwkdl.StateKey(snap.GetStateKey()), w.sender.replicaID, w.sender.podName, snap.GetValues(), nil, 0, frame.at)
				}
			}
			delivered += len(frame.data)
			if bytes.Equal(frame.data, counter) {
				found = true
				stats.control += int64(len(frame.data))
				if frame.at.After(last) {
					last = frame.at
				}
			}
		}
		if !found {
			missing++
			if w.sender.protocolVersion == protocolVersionV2 {
				_, ok := link.queue.index[transferKey{id: w.sender.cacheKey(testStateKey, testEndpointID)}]
				require.True(t, ok)
				copies++
			}
		}
		clear(link.frames)
		link.frames = link.frames[:0]
	}
	peers := len(w.links)
	if copies < peers || w.sender.protocolVersion == protocolVersionV1 && (missing > shed || copies%peers != 0) {
		t.Fatalf("unexpected fan-out: %d copies for %d links", copies, peers)
	}
	// A v2 peer can fill its remaining budget with a smaller batch.
	offered := w.bulkBytes(t, stats, copies-peers) + len(counter)*peers
	if w.sender.protocolVersion == protocolVersionV1 && shed == missing && offered != delivered+missing*len(counter) {
		t.Fatalf("framing mismatch: %d offered, %d delivered, %d missing", offered, delivered, missing)
	}
	stats.offered += int64(offered)
	stats.delivered += int64(delivered)
	if w.sender.protocolVersion == protocolVersionV1 {
		stats.dropped += missing
	} else {
		require.Zero(t, shed)
	}
	if missing == 0 {
		stats.latency += last.Sub(started)
		stats.counters++
	}
}

// The workload uses equal-length endpoint IDs and stable length-prefix widths.
// Measure framing with one and two entries outside the timed loop. This keeps
// the byte count independent of how SetBatch partitions the endpoint map.
func (w *workload) bulkBytes(t testing.TB, stats *workloadStats, frames int) int {
	if w.sender.protocolVersion == protocolVersionV2 {
		base := v2SnapshotBaseSize(string(workloadKey))
		total, size := 0, base
		var ev v2pb.EndpointValue
		for _, id := range w.ids {
			window := w.windows[id]
			sent := w.sender.sent[workloadKey][id]
			if window.last == sent {
				continue
			}
			window.last = sent
			ev.EndpointId, ev.Payload = id, sent.data
			entry := v2EndpointEntrySize(&ev)
			if v2SnapshotFrameSize(size+entry) > maxV2MessageBytes {
				total += v2SnapshotFrameSize(size)
				size = base
			}
			size += entry
		}
		if size > base {
			total += v2SnapshotFrameSize(size)
		}
		return total * len(w.links)
	}
	payload, entries := 0, 0
	var sample []byte
	for id, window := range w.windows {
		sent := w.sender.sent[workloadKey][id]
		if window.last != sent {
			window.last = sent
			sample = sent.data
			payload += len(sample)
			entries++
			stats.hashBytes += int64(window.hashes * 8 * len(w.links))
		}
	}
	if (entries == 0) != (frames == 0) || frames > entries*len(w.links) {
		t.Fatalf("unexpected bulk frames: %d for %d entries", frames, entries)
	}
	if w.tick == 0 {
		// Limit the sample so two entries fit even for a 4M window.
		sample = sample[:min(len(sample), maxMessageBytes/3)]
		size := func(n int) int {
			values := make(map[string][]byte)
			for i := range n {
				values[fmt.Sprintf("pool/endpoint-%03d", i)] = sample
			}
			frame, err := w.sender.encodeMessage(workloadKey, envelope{Values: values})
			if err != nil {
				t.Fatal(err)
			}
			return len(frame)
		}
		one, two := size(1), size(2)
		w.frameBytes = 2*one - two
		w.entryBytes = two - one - len(sample)
	}
	return (payload+entries*w.entryBytes)*len(w.links) + frames*w.frameBytes
}

// BenchmarkReplicationWorkload runs five 20 ms ticks per operation. Use
// -benchtime=5x for 500 ms of logical time. Rates exclude warm-up and gRPC.
// Counter latency ends at the last dequeue for snapshot baselines and
// the last receiver apply for sequenced links. Dropped counters count individual links that missed the probe.
func BenchmarkReplicationWorkload(b *testing.B) {
	for _, version := range workloadModes {
		for _, millions := range []int{2, 4} {
			for _, mode := range []string{"idle", "active"} {
				b.Run(fmt.Sprintf("%s/%dM/%s", version, millions, mode), func(b *testing.B) {
					replicas, cold := workloadMesh(b, version, 8, 100, millions*1_000_000/64, true)
					runtime.GC()
					var stats workloadStats
					var peak uint64
					b.ReportAllocs()
					start := workloadCPU(b)
					for b.Loop() {
						for range 5 {
							for _, w := range replicas {
								w.step(mode == "active")
								w.publish(b, &stats)
							}
							var mem runtime.MemStats
							runtime.ReadMemStats(&mem)
							peak = max(peak, mem.HeapAlloc)
						}
					}
					if version != protocolVersionV1 {
						require.Equal(b, b.N*5*len(replicas), stats.counters)
					}
					seconds := float64(b.N*5) * publishPeriod.Seconds()
					links := len(replicas) * (len(replicas) - 1)
					rate := func(bytes int64) float64 { return float64(bytes) / float64(links) / seconds }
					reportWorkloadCPU(b, start)
					b.ReportMetric(float64(peak), "peak-heap-B")
					if version == workloadSequenced {
						b.ReportMetric(float64(cold.delivered)/float64(links), "cold-fwd-B/link")
						b.ReportMetric(float64(cold.repairReq)/float64(links), "cold-rev-B/link")
						b.ReportMetric(float64(cold.repairFrames)/float64(links), "cold-repair-frames/link")
						b.ReportMetric(rate(stats.marker), "marker-B/s/link")
						b.ReportMetric(rate(stats.delta), "live-B/s/link")
						b.ReportMetric(rate(stats.repairFwd), "repair-fwd-B/s/link")
						b.ReportMetric(rate(stats.repairReq), "repair-req-B/s/link")
						b.ReportMetric(rate(int64(stats.frames)), "fwd-frames/s/link")
						b.ReportMetric(rate(int64(stats.reqFrames)), "rev-frames/s/link")
						if stats.hashBytes != int64(replicas[0].prompts*hashesPerPrompt*8*links) || stats.dropped != 0 || rate(stats.delivered+stats.repairReq) >= 5_000_000 {
							b.Fatalf("unexpected steady traffic: %+v", stats)
						}
					}
					b.ReportMetric(rate(stats.offered), "offered-B/s/link")
					b.ReportMetric(rate(stats.delivered), "delivered-B/s/link")
					b.ReportMetric(float64(replicas[0].prompts)*hashesPerPrompt*8/seconds, "delta-B/s/link")
					b.ReportMetric(rate(stats.control), "control-B/s/link")
					b.ReportMetric(rate(stats.hashBytes), "hash-B/s/link")
					b.ReportMetric(float64(stats.dropped), "dropped-counters")
					if stats.counters > 0 {
						b.ReportMetric(float64(stats.latency)/float64(stats.counters), "counter-ns")
					}
				})
			}
		}
	}
}

// Keep aggregation independent of the prefix union cost.
func workloadAggregate(values []any) any { return values[0] }

// Only one benchmark replica retains decoded hashes. The other receivers
// still read every byte and charge the same encoded sizes to receive limits.
type digestSeqWindow struct {
	base    uint64
	sizes   []int
	digests []uint64
}

func (d *digestSeqWindow) Clone() fwkdl.Cloneable              { return d }
func (d *digestSeqWindow) SequenceBase() uint64                { return d.base }
func (d *digestSeqWindow) SequenceTip() uint64                 { return d.base + uint64(len(d.sizes)) }
func (d *digestSeqWindow) ElementSize(gen uint64) int          { return d.sizes[gen-d.base] }
func (d *digestSeqWindow) AppendElement([]byte, uint64) []byte { panic("receive only") }
func (d *digestSeqWindow) NewSequence(base uint64, elems [][]byte) (fwkdl.SequencedValue, error) {
	return (&digestSeqWindow{}).Advance(base, elems)
}
func (d *digestSeqWindow) Advance(base uint64, elems [][]byte) (fwkdl.SequencedValue, error) {
	base = max(base, d.base)
	i := min(base, d.SequenceTip()) - d.base
	next := &digestSeqWindow{base: base, sizes: slices.Clone(d.sizes[i:]), digests: slices.Clone(d.digests[i:])}
	for _, elem := range elems {
		if len(elem) == 9 && elem[0] == 0 {
			gen := binary.LittleEndian.Uint64(elem[1:])
			if gen >= base && gen < next.SequenceTip() && next.ElementSize(gen) != 9 {
				next.sizes[gen-base] = 0
				next.digests[gen-base] = xxhash.Sum64(nil)
			}
		} else if len(elem) > fwkdl.MaxSequencedElementBytes || len(elem)%8 != 0 {
			return nil, fmt.Errorf("invalid element length %d", len(elem))
		}
		next.sizes = append(next.sizes, len(elem))
		next.digests = append(next.digests, xxhash.Sum64(elem))
	}
	return next, nil
}

func workloadMesh(t testing.TB, version string, n, endpoints, capacity int, bench bool) ([]*workload, workloadStats) {
	replicas := make([]*workload, n)
	var cold workloadStats
	for i := range replicas {
		w := newWorkload(t, version, i, n-1, endpoints, capacity)
		replicas[i] = w
		if bench && w.sequenced && i > 0 {
			require.NoError(t, w.sender.registerSpec(fwkdl.CrossReplicaSpec{StateKey: workloadKey, Aggregate: workloadAggregate}, &digestSeqWindow{}))
		}
		w.publish(t, &cold)
	}
	for i, w := range replicas {
		for j, l := range w.links {
			dst := replicas[(i+j+1)%n].sender
			if w.sequenced || !bench {
				l.dst = dst
			}
		}
		if w.sequenced {
			w.join(t, &cold)
		}
	}
	return replicas, cold
}

func (w *workload) join(t testing.TB, stats *workloadStats) {
	s := w.sender
	caps := []v2pb.Capability{v2pb.Capability_CAPABILITY_SNAPSHOTS, v2pb.Capability_CAPABILITY_SEQUENCED}
	hello := &v2pb.Hello{ReplicaId: s.replicaID, PodName: s.podName, Capabilities: caps, MaxFrameBytes: maxV2MessageBytes}
	links := make([]*peerLink, len(w.links))
	for i, l := range w.links {
		l.stream = l.dst.beginInboundStream()
		require.NoError(t, l.dst.activateStreamPeer(hello.GetReplicaId(), hello.GetPodName(), l.stream, w.start))
		ack := &v2pb.HelloAck{Capabilities: caps, MaxFrameBytes: maxV2MessageBytes}
		limit := min(clampV2ClientFrameBytes(hello.GetMaxFrameBytes()), int(ack.GetMaxFrameBytes()))
		for _, c := range [][]v2pb.Capability{hello.GetCapabilities(), ack.GetCapabilities()} {
			require.True(t, hasV2Capability(c, v2pb.Capability_CAPABILITY_SEQUENCED))
		}
		require.GreaterOrEqual(t, limit, maxV2MessageBytes)
		links[i] = l.peer
		l.peer.v2MaxFrame.Store(int64(limit))
		l.peer.repairs.Store(newRepairTracker())
		l.peer.v2Cap.Store(v2CapSequenced)
	}
	s.linkList.Store(&links)
	s.schedule(w.start)
	for _, l := range w.links {
		s.enqueueSequenceMarkersTo(l.peer, l.queue)
	}
	w.collectScheduled(t, stats, time.Time{})
	// Start steady traffic with a full interval after cold recovery.
	w.start = s.outbound.refill
	s.schedule(w.start)
	for _, l := range w.links {
		for id, window := range w.windows {
			window.lastTip = window.value.SequenceTip()
			rv := l.dst.received[workloadKey][id].byReplica[s.replicaID]
			if rv == nil || rv.value.(fwkdl.SequencedValue).SequenceTip() != window.value.SequenceTip() {
				t.Fatalf("incomplete join for %s", id)
			}
		}
	}
}

func (w *workload) deliver(t testing.TB, l *workloadLink, frame []byte, repair bool, now time.Time, stats *workloadStats) time.Time {
	s := w.sender
	var req v2pb.SyncRequest
	if err := proto.Unmarshal(frame, &req); err != nil {
		t.Fatal(err)
	}
	size := int64(len(frame))
	stats.frames++
	stats.delivered += size
	if snap := req.GetSnapshot(); snap != nil {
		if !l.dst.applySnapshotV2(fwkdl.StateKey(snap.GetStateKey()), s.replicaID, s.podName, snap.GetValues(), snap.GetDeleted(), l.stream, now) {
			t.Fatal("inactive snapshot stream")
		}
		stats.control += size
		return time.Now()
	}
	seq := req.GetSequence()
	var payload, marker int64
	for _, page := range seq.GetPages() {
		if len(page.GetElements()) == 0 {
			marker += int64(v2SequencePageEntrySize(proto.Size(page)))
		}
		for _, elem := range page.GetElements() {
			payload += int64(len(elem))
		}
	}
	stats.hashBytes += payload
	switch {
	case repair:
		stats.repairFwd += size
		stats.repairFrames++
	case payload == 0:
		stats.marker += size
	default:
		stats.marker += marker
		stats.delta += size - marker
	}
	active, ranges := l.dst.applySequenceBatchV2(fwkdl.StateKey(seq.GetStateKey()), s.replicaID, s.podName, seq.GetPages(), l.stream, now)
	if !active {
		t.Fatal("inactive sequence stream")
	}
	if len(ranges) > 0 {
		stream := &retainingRepairStream{}
		if err := sendRepairRequestsV2(stream, seq.GetStateKey(), ranges, int(l.peer.v2MaxFrame.Load())); err != nil {
			t.Fatal(err)
		}
		for _, resp := range stream.msgs {
			stats.repairReq += int64(proto.Size(resp))
			stats.reqFrames++
			l.peer.repairs.Load().addBatch(s, resp.GetRepair(), now)
		}
	}
	return time.Time{}
}

func (w *workload) collectScheduled(t testing.TB, stats *workloadStats, started time.Time) {
	s := w.sender
	now := w.start.Add(time.Duration(w.tick) * publishPeriod)
	begin := now
	counter, err := w.counterFrame()
	require.NoError(t, err)
	before := stats.delivered
	missing := len(w.links)
	var last time.Time
	for {
		s.schedule(now)
		progress, waiting := false, false
		for _, l := range w.links {
			q := l.queue
			if len(q.ready) == 0 {
				waiting = waiting || len(q.index) > 0 && q.bytes.Load() == 0
				continue
			}
			p := <-q.ready
			var frame []byte
			frame, l.slab, err = p.encode(l.slab)
			if err != nil {
				t.Fatal(err)
			}
			if !w.sequenced {
				if !p.priority || bytes.Equal(frame, counter) {
					l.frames = append(l.frames, workloadFrame{data: frame, at: time.Now()})
					if !p.priority {
						for i := range p.entryCount() {
							stats.hashBytes += int64(w.windows[p.entry(i).endpointID].hashes * 8)
						}
					}
				}
			} else if at := w.deliver(t, l, frame, p.kind == transferRepair, now, stats); !at.IsZero() && bytes.Equal(frame, counter) {
				missing--
				last = at
			}
			s.complete(l.peer, q, p, true, now)
			progress = true
		}
		if !progress && (!waiting || !started.IsZero()) {
			break
		}
		if !progress {

			now = s.outbound.refill
			require.Less(t, now.Sub(begin), time.Minute, "scheduler failed to drain")
		}
	}
	stats.logical += now.Sub(begin)

	if !w.sequenced {
		w.collect(t, stats, started)
		return
	}
	if started.IsZero() {
		stats.offered += stats.delivered - before
		return
	}
	// Each active window appends at most one prompt per tick. Count its
	// publication once, independently of when the receiving link has space.
	size := v2StringFieldSize(string(workloadKey))
	offered := 0
	for _, id := range w.ids {
		win := s.seqSent[workloadKey][id]
		window := w.windows[id]
		from := window.lastTip
		if from == win.tip && time.Duration(w.tick)*publishPeriod%s.refreshInterval != 0 {
			continue
		}
		window.lastTip = win.tip
		page := v2SequencePageHeaderSize(id, win.epoch, win.base, from)
		for gen := from; gen < win.tip; gen++ {
			page += v2SequenceElemSize(win.value.ElementSize(gen))
		}
		entry := v2SequencePageEntrySize(page)
		if v2SequenceFrameSize(size+entry) > seqTargetPageBytes {
			offered += v2SequenceFrameSize(size)
			size = v2StringFieldSize(string(workloadKey))
		}
		size += entry
	}
	if size > v2StringFieldSize(string(workloadKey)) {
		offered += v2SequenceFrameSize(size)
	}
	stats.offered += int64((offered + len(counter)) * len(w.links))
	if missing == 0 {
		stats.counters++
		stats.latency += last.Sub(started)
	} else {
		deferred := 0
		for _, l := range w.links {
			if _, ok := l.queue.index[transferKey{id: s.cacheKey(testStateKey, testEndpointID)}]; ok {
				deferred++
			}
		}
		stats.dropped += missing - deferred

	}
	require.Zero(t, w.shed.Swap(0))
}

func BenchmarkReplicationRecovery(b *testing.B) {
	for _, millions := range []int{2, 4} {
		b.Run(fmt.Sprintf("%dM", millions), func(b *testing.B) {
			w := newWorkload(b, workloadSequenced, 0, 1, 100, millions*1_000_000/64)
			dst := newWorkload(b, workloadSequenced, 1, 0, 100, millions*1_000_000/64)
			l := w.links[0]
			l.dst = dst.sender
			w.publish(b, &workloadStats{})
			dst.publish(b, &workloadStats{})
			var stats workloadStats
			var peak uint64
			b.ReportAllocs()
			start := workloadCPU(b)
			for b.Loop() {
				w.join(b, &stats)
				l.dst.endInboundStream(w.sender.replicaID, l.stream)
				l.dst.expire(w.start.Add(2 * l.dst.stateTTL))
				var mem runtime.MemStats
				runtime.ReadMemStats(&mem)
				peak = max(peak, mem.HeapAlloc)
			}
			reportWorkloadCPU(b, start)
			b.ReportMetric(float64(peak), "peak-heap-B")
			b.ReportMetric(float64(stats.logical)/float64(b.N), "logical-ns/op")
			b.ReportMetric(float64(stats.delivered)/float64(b.N), "recovery-fwd-B/op")
			b.ReportMetric(float64(stats.repairReq)/float64(b.N), "recovery-rev-B/op")
			b.ReportMetric(float64(stats.frames+stats.reqFrames)/float64(b.N), "recovery-frames/op")
		})
	}
}

func TestReplicationWorkloadNegotiatedGRPC(t *testing.T) {
	a := newV2Replica(t, "a", "127.0.0.1:0")
	b := newV2Replica(t, "b", "127.0.0.1:0")
	ids := []string{"one", "two", "three", "four"}
	h := newPrefixHarness()
	for _, id := range ids {
		setHarnessPrefix(h, id, makePrefixSet(0, []uint64{1}))
	}
	registerPrefixEndpoints(t, a.syncer, h, ids...)
	registerPrefixEndpoints(t, b.syncer, newPrefixHarness(), ids...)
	b.publish(t)
	mesh(a, b)
	waitLinkCap(t, a, "b", v2CapSequenced)
	waitLinkCap(t, b, "a", v2CapSequenced)
	for _, id := range ids {
		require.Eventually(t, func() bool {
			got, _, _, _ := storedPrefix(b.syncer, id, a.syncer.replicaID)
			return got != nil && slices.EqualFunc(got.Prompts, h.local[id].Prompts, slices.Equal[[]uint64])
		}, eventually, tick)
	}
	setHarnessPrefix(h, ids[0], makePrefixSet(0, []uint64{1}, []uint64{2}))
	a.loads.set(testEndpointID, 7)
	var wg sync.WaitGroup
	var failures map[string]error
	wg.Go(func() { failures = a.syncer.SetBatch(t.Context(), a.loads.spec(), []string{testEndpointID}, 0) })
	registerPrefixEndpoints(t, a.syncer, h, ids...)
	wg.Wait()
	require.Empty(t, failures)
	require.Eventually(t, func() bool {
		got, _, _, _ := storedPrefix(b.syncer, ids[0], a.syncer.replicaID)
		return got != nil && got.SequenceTip() == 2 && b.requests(testEndpointID) == 7
	}, eventually, tick)
	got, _, before, _ := storedPrefix(b.syncer, ids[0], a.syncer.replicaID)
	a.syncer.sendMu.Lock()
	for _, win := range a.syncer.seqSent[testPrefixStateKey] {
		win.sentAt = time.Time{}
	}
	a.syncer.sendMu.Unlock()
	registerPrefixEndpoints(t, a.syncer, h, ids...)
	require.Eventually(t, func() bool {
		next, _, at, _ := storedPrefix(b.syncer, ids[0], a.syncer.replicaID)
		return at.After(before) && next == got
	}, eventually, tick)
}
