//go:build unix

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
	"fmt"
	"math/rand/v2"
	"runtime"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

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
	for _, version := range []string{protocolVersionV1, protocolVersionV2} {
		t.Run(version, func(t *testing.T) {
			w := newWorkload(t, version, 1, 2, 10, 8500)
			w.publish(t, &workloadStats{})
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
			require.Equal(t, int64(16*8500*8*2), stats.hashBytes)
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
			require.Equal(t, int64(10*8500*8*2), stats.hashBytes)
			require.Equal(t, stats.offered, stats.delivered)
			for _, link := range w.links {
				require.Zero(t, link.queue.bytes.Load())
			}
		})
	}
}

func TestWorkloadSinkBounds(t *testing.T) {
	for _, version := range []string{protocolVersionV1, protocolVersionV2} {
		t.Run(version, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				w := newWorkload(t, version, 1, 2, 1, 8500)
				var warm workloadStats
				w.publish(t, &warm)
				time.Sleep(2 * defaultRefreshInterval)
				start := time.Now()
				// Hold one queue's entire byte allowance across a counter-only tick.
				q := w.links[0].queue
				limit := int64(maxQueuedBytes)
				if version == protocolVersionV2 {
					limit = maxV2QueuedBytes
				}
				q.bytes.Store(limit)
				var stats workloadStats
				w.step(false)
				w.publish(t, &stats)
				require.Zero(t, time.Since(start))
				require.Equal(t, limit, q.bytes.Swap(0))
				require.Equal(t, 1, stats.dropped)
				require.Zero(t, stats.counters)
				require.Zero(t, stats.latency)
				require.Positive(t, stats.delivered)
				require.Equal(t, 2*stats.delivered, stats.offered)
				w.step(false)
				w.publish(t, &stats)
				require.Equal(t, 1, stats.counters)
				require.Equal(t, 1, stats.dropped)

				// Even a refresh lost on every link contributes offered bytes.
				for _, link := range w.links {
					link.queue.bytes.Store(limit)
				}
				w.tick = 5
				var lost workloadStats
				w.publish(t, &lost)
				require.Zero(t, time.Since(start))
				require.Equal(t, 2, lost.dropped)
				require.Zero(t, lost.delivered)
				probe, err := w.counterFrame()
				require.NoError(t, err)
				require.Equal(t, warm.offered-warm.control+int64(2*len(probe)), lost.offered)
			})
		})
	}
}

const (
	publishPeriod                  = 20 * time.Millisecond
	hashesPerPrompt                = 2000
	workloadKey     fwkdl.StateKey = "approx-prefix:benchmark"
)

type workloadWindow struct {
	value  *attrprefix.PrefixHashSet
	hashes int
	last   *sentValue
}

type workloadFrame struct {
	data []byte
	at   time.Time
}

type workloadLink struct {
	queue   *linkQueue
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
	offered, delivered, control, hashBytes int64
	counters, dropped                      int
	latency                                time.Duration
}

func newWorkload(t testing.TB, version string, replica, peers, endpoints, capacity int) *workload {
	w := &workload{
		capacity: capacity, random: rand.New(rand.NewPCG(1, uint64(replica))),
		windows: make(map[string]*workloadWindow, endpoints),
	}
	// Only the queue-full path logs errors on these unstarted senders.
	ctx := log.IntoContext(t.Context(), funcr.New(func(_, _ string) { w.shed.Add(1) }, funcr.Options{}))
	name := fmt.Sprintf("router-%d", replica)
	s := newP2PSyncer(ctx, "p2p", name, "", "", time.Second, defaultRefreshInterval)
	w.sender = s
	s.queueFullLog.Every = 1
	s.protocolVersion = version
	t.Cleanup(s.close)
	protocol := linkProtocolV1
	if version == protocolVersionV2 {
		protocol = linkProtocolV2
	}
	var drainers sync.WaitGroup
	links := make([]*peerLink, peers)
	for i := range links {
		links[i] = &peerLink{}
		if version == protocolVersionV2 {
			// Use v2CapSnapshot to exercise the snapshot-only v2 path.
			links[i].v2Cap.Store(v2CapSnapshot)
		}
		link := &workloadLink{queue: links[i].setProtocol(protocol), drained: make(chan struct{}, 1)}
		w.links = append(w.links, link)
		drainers.Go(link.drain)
	}
	s.linkList.Store(&links)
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
	ctx := t.Context()
	counter := fwkdl.CrossReplicaSpec{
		StateKey: testStateKey,
		Read:     func(string) fwkdl.Cloneable { return &attrconcurrency.InFlightLoad{Requests: int64(w.tick)} },
	}
	prefix := fwkdl.CrossReplicaSpec{
		StateKey: workloadKey,
		Read:     func(id string) fwkdl.Cloneable { return w.windows[id].value },
	}

	s.sendMu.Lock()
	stamp := time.Now()
	if time.Duration(w.tick)*publishPeriod%s.refreshInterval == 0 {
		stamp = time.Time{}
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
		<-link.drained
		found := false
		for _, frame := range link.frames {
			copies++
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
		}
		clear(link.frames)
		link.frames = link.frames[:0]
	}
	peers := len(w.links)
	if missing > shed || copies%peers != 0 || copies < peers {
		t.Fatalf("unexpected fan-out: %d copies for %d links", copies, peers)
	}
	bulkFrames := copies/peers - 1
	offered := (w.bulkBytes(t, stats, bulkFrames) + len(counter)) * peers
	if shed == missing && offered != delivered+missing*len(counter) {
		t.Fatalf("framing mismatch: %d offered, %d delivered, %d missing", offered, delivered, missing)
	}
	stats.offered += int64(offered)
	stats.delivered += int64(delivered)
	stats.dropped += missing
	if missing == 0 {
		stats.latency += last.Sub(started)
		stats.counters++
	}
}

// The workload uses equal-length endpoint IDs and stable length-prefix widths.
// Measure framing with one and two entries outside the timed loop. This keeps
// the byte count independent of how SetBatch partitions the endpoint map.
func (w *workload) bulkBytes(t testing.TB, stats *workloadStats, frames int) int {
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
	if (entries == 0) != (frames == 0) || frames > entries {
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
			if w.sender.protocolVersion == protocolVersionV1 {
				frame, err := w.sender.encodeMessage(workloadKey, envelope{Values: values})
				if err != nil {
					t.Fatal(err)
				}
				return len(frame)
			}
			total := v2SnapshotBaseSize(string(workloadKey))
			for id, data := range values {
				total += v2EndpointEntrySize(&v2pb.EndpointValue{EndpointId: id, Payload: data})
			}
			return v2SnapshotFrameSize(total)
		}
		one, two := size(1), size(2)
		w.frameBytes = 2*one - two
		w.entryBytes = two - one - len(sample)
	}
	return payload + entries*w.entryBytes + frames*w.frameBytes
}

func workloadCPU(b *testing.B) time.Duration {
	var usage syscall.Rusage
	if err := syscall.Getrusage(syscall.RUSAGE_SELF, &usage); err != nil {
		b.Fatal(err)
	}
	return time.Duration(usage.Utime.Nano() + usage.Stime.Nano())
}

// BenchmarkReplicationWorkload runs five 20 ms ticks per operation. Use
// -benchtime=5x for 500 ms of logical time. Rates exclude warm-up and gRPC.
// Counter latency covers SetBatch through the last dequeue for complete
// fan-outs. Dropped counters count individual links that missed the probe.
func BenchmarkReplicationWorkload(b *testing.B) {
	for _, version := range []string{protocolVersionV1, protocolVersionV2} {
		for _, millions := range []int{2, 4} {
			for _, mode := range []string{"idle", "active"} {
				b.Run(fmt.Sprintf("%s/%dM/%s", version, millions, mode), func(b *testing.B) {
					replicas := make([]*workload, 8)
					for i := range replicas {
						replicas[i] = newWorkload(b, version, i, len(replicas)-1, 100, millions*1_000_000/64)
						replicas[i].publish(b, &workloadStats{})
					}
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
					seconds := float64(b.N*5) * publishPeriod.Seconds()
					links := len(replicas) * (len(replicas) - 1)
					rate := func(bytes int64) float64 { return float64(bytes) / float64(links) / seconds }
					b.ReportMetric(float64(workloadCPU(b)-start)/float64(b.N), "cpu-ns/op")
					b.ReportMetric(float64(peak), "peak-heap-B")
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
