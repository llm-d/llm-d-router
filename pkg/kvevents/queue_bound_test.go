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

package kvevents_test

import (
	"context"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/go-zeromq/zmq4"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

const unavailableCut = -2

// stallingConsumer records the blocks each endpoint holds. While stalled, it
// keeps the worker at the next message.
type stallingConsumer struct {
	mu      sync.Mutex
	blocks  map[string]map[uint64]bool
	resets  map[string]int
	entered int
	stalled chan struct{}
}

func (c *stallingConsumer) enter() {
	c.mu.Lock()
	c.entered++
	stalled := c.stalled
	c.mu.Unlock()
	if stalled != nil {
		<-stalled
	}
}

func (c *stallingConsumer) ProcessEvents(_ context.Context, source kvevents.EventSource, batch kvevents.EventBatch) error {
	c.enter()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.blocks[source.Endpoint] == nil {
		c.blocks[source.Endpoint] = map[uint64]bool{}
	}
	for _, event := range batch.Events {
		if stored, ok := event.(*kvevents.BlockStoredEvent); ok {
			for _, hash := range stored.BlockHashes {
				c.blocks[source.Endpoint][hash] = true
			}
		}
	}
	return nil
}

func (c *stallingConsumer) Reset(_ context.Context, source kvevents.EventSource) error {
	c.enter()
	c.mu.Lock()
	defer c.mu.Unlock()
	c.resets[source.Endpoint]++
	delete(c.blocks, source.Endpoint)
	return nil
}

func (c *stallingConsumer) held(endpoint string) []uint64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	hashes := make([]uint64, 0, len(c.blocks[endpoint]))
	for hash := range c.blocks[endpoint] {
		hashes = append(hashes, hash)
	}
	slices.Sort(hashes)
	return hashes
}

func (c *stallingConsumer) resetCount(endpoint string) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.resets[endpoint]
}

func (c *stallingConsumer) enteredCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.entered
}

// boundedPool is a pool with one worker, so every pod shares its queue.
type boundedPool struct {
	ctx      context.Context
	manager  *kvevents.SubscriberManager
	consumer *stallingConsumer
}

func newBoundedPool(
	t *testing.T, adapter kvevents.EngineAdapter, maxQueueDepth int, timers kvevents.ReplayTimersForTest,
) *boundedPool {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	consumer := &stallingConsumer{blocks: map[string]map[uint64]bool{}, resets: map[string]int{}}
	cfg := kvevents.DefaultConfig()
	cfg.Concurrency = 1
	cfg.MaxQueueDepth = maxQueueDepth
	pool, err := kvevents.NewConsumerPool(cfg, adapter, consumer)
	require.NoError(t, err)
	pool.Start(ctx)
	manager := kvevents.NewSubscriberManagerWithReplayTimersForTest(pool, timers)
	t.Cleanup(func() {
		shutdownSubscriberManager(ctx, manager)
		cancel()
		pool.Shutdown(ctx)
	})
	return &boundedPool{ctx: ctx, manager: manager, consumer: consumer}
}

// stall holds the worker at its next message until the returned func runs.
func (p *boundedPool) stall(t *testing.T) (release func()) {
	t.Helper()
	stalled := make(chan struct{})
	p.consumer.mu.Lock()
	p.consumer.stalled = stalled
	p.consumer.mu.Unlock()
	release = sync.OnceFunc(func() {
		p.consumer.mu.Lock()
		if p.consumer.stalled == stalled {
			p.consumer.stalled = nil
		}
		p.consumer.mu.Unlock()
		close(stalled)
	})
	t.Cleanup(release)
	return release
}

// boundedPod is one engine of a boundedPool.
type boundedPod struct {
	*subscriberHarness
	id, endpoint string
	pool         *boundedPool
	build        func(*testing.T, uint64) []byte
}

func (p *boundedPool) addPod(
	t *testing.T, name, snapshotEndpoint string, build func(*testing.T, uint64) []byte,
) *boundedPod {
	t.Helper()
	pub := zmq4.NewPub(p.ctx)
	pubEndpoint := listenEphemeral(t, pub)
	t.Cleanup(func() { _ = pub.Close() })
	pod := &boundedPod{
		subscriberHarness: &subscriberHarness{
			ctx: p.ctx, pub: pub, subManager: p.manager, topic: []byte("kv@" + name + ":8000@TestModel"),
		},
		id: t.Name() + "-" + name, endpoint: name + ":8000", pool: p, build: build,
	}
	require.NoError(t, p.manager.EnsureSubscriber(
		p.ctx, pod.id, pod.endpoint, pubEndpoint, snapshotEndpoint, "kv@", true))
	require.Eventually(t, func() bool {
		return slices.Contains(pub.(zmq4.Topics).Topics(), "kv@")
	}, 5*time.Second, 5*time.Millisecond, "the subscription must reach the publisher")
	return pod
}

func (p *boundedPool) addVLLMPod(t *testing.T, name string) (*boundedPod, *snapshotServer) {
	t.Helper()
	server, endpoint := startSnapshotServer(t, p.ctx)
	return p.addPod(t, name, endpoint, buildDistinctBlockStoredPayload), server
}

// addSGLangPod adds a pod whose engine has not published yet. Its server names
// the pod's own topic, and the pod loads an empty snapshot on connect.
func (p *boundedPool) addSGLangPod(t *testing.T, name string) (*boundedPod, *chunkedSnapshotServer) {
	t.Helper()
	server, endpoint := p.startSGLangServer(t, name)
	pod := p.addPod(t, name, endpoint, func(t *testing.T, hash uint64) []byte {
		t.Helper()
		return identified(t, buildSGLangStoredPayload(t, hash), 0)
	})
	// One reset comes with the subscription, and one with the snapshot on connect.
	require.Eventually(t, func() bool { return p.consumer.resetCount(pod.endpoint) == 2 },
		5*time.Second, 5*time.Millisecond, "the pod must load a snapshot on connect")
	return pod, server
}

func (p *boundedPool) startSGLangServer(t *testing.T, name string) (*chunkedSnapshotServer, string) {
	t.Helper()
	server, endpoint := startChunkedSnapshotServer(t, p.ctx)
	server.mu.Lock()
	server.topic, server.cursor = "kv@"+name+":8000@TestModel", -1
	server.mu.Unlock()
	return server, endpoint
}

// setBlock makes the server answer with the cursor and a snapshot of one block.
func (s *chunkedSnapshotServer) setBlock(t *testing.T, cursor int64, hash uint64) {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cursor, s.batches = cursor, [][]byte{buildSGLangStoredPayload(t, hash)}
}

func (s *chunkedSnapshotServer) requirePolls(t *testing.T, n int32) {
	t.Helper()
	polls := s.cursors.Load()
	require.Eventually(t, func() bool { return s.cursors.Load() >= polls+n }, 5*time.Second, 5*time.Millisecond)
}

// store publishes the block 100+seq at each seq.
func (p *boundedPod) store(t *testing.T, seqs ...uint64) {
	t.Helper()
	for _, seq := range seqs {
		p.send(t, seq, p.build(t, 100+seq))
	}
}

// storeAndStall publishes seq and returns once the stalled worker holds it.
func (p *boundedPod) storeAndStall(t *testing.T, seq uint64) (release func()) {
	t.Helper()
	release = p.pool.stall(t)
	entered := p.pool.consumer.enteredCount()
	p.store(t, seq)
	require.Eventually(t, func() bool { return p.pool.consumer.enteredCount() > entered },
		5*time.Second, 5*time.Millisecond, "the worker must take the event")
	return release
}

func (p *boundedPod) requireHeld(t *testing.T, want ...uint64) {
	t.Helper()
	require.Eventually(t, func() bool { return slices.Equal(want, p.pool.consumer.held(p.endpoint)) },
		5*time.Second, 5*time.Millisecond, "%s must hold %v", p.endpoint, want)
}

func (p *boundedPod) dropped(reason string) int {
	return int(testutil.ToFloat64(metrics.EventsDropped.WithLabelValues(p.id, reason)))
}

func (p *boundedPod) requireRefused(t *testing.T, want int) {
	t.Helper()
	require.Eventually(t, func() bool { return p.dropped("queue_full") >= want },
		5*time.Second, 5*time.Millisecond, "the full queue must refuse %d events", want)
}

// sendEmpty publishes an empty batch at each seq, as an idle vLLM engine does.
func (p *boundedPod) sendEmpty(t *testing.T, seqs ...uint64) {
	t.Helper()
	for _, seq := range seqs {
		p.send(t, seq, identified(t, buildEventPayload(t), 0))
	}
}

// requireReceived returns once the subscriber has received want messages, so it has
// handled all but the last of them.
func (p *boundedPod) requireReceived(t *testing.T, want int) {
	t.Helper()
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(metrics.MessagesReceived.WithLabelValues(p.id)) == float64(want)
	}, 5*time.Second, 5*time.Millisecond, "the subscriber must receive %d messages", want)
}

func requireQueueDepth(t *testing.T, want int) {
	t.Helper()
	require.Eventually(t, func() bool { return testutil.ToFloat64(metrics.PoolQueueDepth) == float64(want) },
		5*time.Second, 5*time.Millisecond, "the queue and the worker must hold %d messages", want)
}

func requireRequests(t *testing.T, server *snapshotServer, want int32) {
	t.Helper()
	require.Eventually(t, func() bool { return server.requests.Load() == want },
		5*time.Second, 5*time.Millisecond, "the pod must request %d snapshots", want)
}

func TestQueueBound_FullQueueRebuildsThePodFromItsSnapshot(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 4, kvevents.ReplayTimersForTest{})
	a, server := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	a.store(t, 0)
	a.requireHeld(t, 100)
	b.store(t, 0)
	b.requireHeld(t, 100)
	resetsA, resetsB := p.consumer.resetCount(a.endpoint), p.consumer.resetCount(b.endpoint)

	release := a.storeAndStall(t, 1)
	b.store(t, 1)
	// Queueing b's event first keeps it ahead of the refusal.
	require.Eventually(t, func() bool { return testutil.ToFloat64(metrics.PoolQueueDepth) == 2 },
		5*time.Second, 5*time.Millisecond)
	// The snapshot has more batches than the full queue has room for.
	server.set(5, buildDistinctBlockStoredPayload(t, 103), buildDistinctBlockStoredPayload(t, 104),
		buildDistinctBlockStoredPayload(t, 105))
	a.store(t, 2, 3, 4, 5)
	requireRequests(t, server, 1)
	a.requireRefused(t, 1)
	assert.Equal(t, 1, a.dropped("queue_full"))
	assert.Equal(t, 3, a.dropped("superseded"), "the pod's queued events must not be applied")

	release()
	a.requireHeld(t, 103, 104, 105)
	b.requireHeld(t, 100, 101)
	assert.Equal(t, resetsA+1, p.consumer.resetCount(a.endpoint))
	assert.Equal(t, resetsB, p.consumer.resetCount(b.endpoint))
	assert.Equal(t, 0, b.dropped("queue_full")+b.dropped("superseded"))
	assert.Equal(t, int32(0), serverB.requests.Load())

	// The stream continues after the snapshot's cut.
	a.store(t, 6)
	a.requireHeld(t, 103, 104, 105, 106)
	assert.Equal(t, int32(1), server.requests.Load())
}

func TestQueueBound_WithoutSnapshotDropsOnlyTheRefusedEvents(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	pod := p.addPod(t, "10.0.0.1", "", buildDistinctBlockStoredPayload)
	pod.store(t, 0)
	pod.requireHeld(t, 100)
	resets := p.consumer.resetCount(pod.endpoint)

	release := pod.storeAndStall(t, 1)
	pod.store(t, 2, 3, 4)
	pod.requireRefused(t, 1)
	release()
	pod.requireHeld(t, 100, 101, 102, 103)
	pod.store(t, 5)
	pod.requireHeld(t, 100, 101, 102, 103, 105)
	assert.Equal(t, 1, pod.dropped("queue_full"))
	assert.Equal(t, 0, pod.dropped("superseded"))
	assert.Equal(t, resets, p.consumer.resetCount(pod.endpoint))
}

func TestQueueBound_RemovalClearsThePodWhenTheQueueIsFull(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	pod := p.addPod(t, "10.0.0.1", "", buildDistinctBlockStoredPayload)
	pod.store(t, 0)
	pod.requireHeld(t, 100)
	resets := p.consumer.resetCount(pod.endpoint)

	release := pod.storeAndStall(t, 1)
	pod.store(t, 2, 3, 4)
	pod.requireRefused(t, 1)
	require.True(t, p.manager.RemoveSubscriber(p.ctx, pod.id))
	release()
	pod.requireHeld(t)
	assert.Equal(t, resets+1, p.consumer.resetCount(pod.endpoint))
}

func TestQueueBound_KeepsQueuedEventsAfterAFailedSnapshot(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	pod, server := p.addVLLMPod(t, "10.0.0.1")
	server.set(unavailableCut)
	pod.store(t, 1)
	pod.requireHeld(t, 101)
	requireRequests(t, server, 1)

	release := pod.storeAndStall(t, 2)
	pod.store(t, 3, 4, 5)
	pod.requireRefused(t, 1)
	release()
	pod.requireHeld(t, 101, 102, 103, 104)
	assert.Equal(t, 0, pod.dropped("superseded"))
	assert.Equal(t, int32(1), server.requests.Load(), "the cooldown applies to a full queue")
}

// The engine cannot serve another snapshot, so the queued one is the only source
// of the new process's earlier blocks.
func TestQueueBound_FullQueueKeepsTheSnapshotOfARestart(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 5, kvevents.ReplayTimersForTest{})
	pod, server := p.addVLLMPod(t, "10.0.0.1")
	pod.store(t, 0)
	pod.requireHeld(t, 100)
	release := pod.storeAndStall(t, 1)

	server.set(0, buildDistinctBlockStoredPayload(t, 200))
	pod.send(t, 0, buildDistinctBlockStoredPayload(t, 200))
	requireRequests(t, server, 1)
	server.set(unavailableCut)
	for seq := range uint64(3) {
		pod.send(t, seq+1, buildDistinctBlockStoredPayload(t, 201+seq))
	}
	pod.requireRefused(t, 1)
	assert.Equal(t, 2, pod.dropped("superseded"))
	release()
	pod.requireHeld(t, 200)

	pod.send(t, 4, buildDistinctBlockStoredPayload(t, 204))
	pod.requireHeld(t, 200, 204)
	assert.Equal(t, int32(2), server.requests.Load())
}

func TestQueueBound_NewSnapshotSupersedesTheQueuedOne(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 64, kvevents.ReplayTimersForTest{})
	pod, server := p.addVLLMPod(t, "10.0.0.1")
	pod.store(t, 0)
	pod.requireHeld(t, 100)
	resets := p.consumer.resetCount(pod.endpoint)
	release := pod.storeAndStall(t, 1)

	for restart := range int32(3) {
		hash := uint64(200 + 10*restart) //nolint:gosec // a small loop index
		server.set(0, buildDistinctBlockStoredPayload(t, hash))
		pod.send(t, 0, buildDistinctBlockStoredPayload(t, hash))
		requireRequests(t, server, restart+1)
		pod.send(t, 1, buildDistinctBlockStoredPayload(t, hash+1))
	}
	release()
	pod.requireHeld(t, 220, 221)
	// Each restart clears the pod once, and only the latest snapshot is applied.
	assert.Equal(t, resets+3+1, p.consumer.resetCount(pod.endpoint))
}

func TestQueueBound_RebuildsOnePodAtATime(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	b.store(t, 0)
	b.requireHeld(t, 100)
	a.store(t, 0)
	a.requireHeld(t, 100)

	release := a.storeAndStall(t, 1)
	serverA.set(4, buildDistinctBlockStoredPayload(t, 104))
	a.store(t, 2, 3, 4)
	requireRequests(t, serverA, 1)
	b.store(t, 1, 2)
	b.requireRefused(t, 2)
	assert.Equal(t, int32(0), serverB.requests.Load(), "the shard's turn is taken")

	release()
	a.requireHeld(t, 104)
	serverB.set(3, buildDistinctBlockStoredPayload(t, 103))
	b.store(t, 3)
	b.requireHeld(t, 103)
	assert.Equal(t, int32(1), serverB.requests.Load())
}

func TestQueueBound_FailedSnapshotGivesUpTheTurn(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	b.store(t, 0)
	b.requireHeld(t, 100)
	a.store(t, 0)
	a.requireHeld(t, 100)

	release := a.storeAndStall(t, 1)
	serverA.set(unavailableCut)
	a.store(t, 2, 3, 4)
	requireRequests(t, serverA, 1)
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(metrics.ZMQErrors.WithLabelValues(a.id, "snapshot")) == 1
	}, 5*time.Second, 5*time.Millisecond)

	serverB.set(1, buildDistinctBlockStoredPayload(t, 101))
	b.store(t, 1)
	requireRequests(t, serverB, 1)
	release()
	b.requireHeld(t, 101)
}

func TestQueueBound_RemovedPodGivesUpTheTurn(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	b.store(t, 0)
	b.requireHeld(t, 100)
	a.store(t, 0)
	a.requireHeld(t, 100)

	release := a.storeAndStall(t, 1)
	serverA.mu.Lock()
	serverA.silent = true
	serverA.mu.Unlock()
	a.store(t, 2, 3, 4)
	requireRequests(t, serverA, 1)
	require.True(t, p.manager.RemoveSubscriber(p.ctx, a.id))

	serverB.set(1000, buildDistinctBlockStoredPayload(t, 300))
	// The turn is free once a's request ends, so b keeps publishing until then.
	seq, event := uint64(0), buildDistinctBlockStoredPayload(t, 101)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		seq++
		require.NoError(c, b.pub.Send(zmq4.NewMsgFrom(b.topic, seqFrame(seq), event)))
		require.Equal(c, int32(1), serverB.requests.Load())
	}, 5*time.Second, 5*time.Millisecond, "the removed pod must give up the shard's turn")
	release()
	b.requireHeld(t, 300)
	a.requireHeld(t)
}

func TestQueueBound_GapKeepsThePodsBlocksWhenTheSnapshotFails(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 64, kvevents.ReplayTimersForTest{})
	pod, server := p.addVLLMPod(t, "10.0.0.1")
	server.set(unavailableCut)
	pod.store(t, 0)
	pod.requireHeld(t, 100)
	resets := p.consumer.resetCount(pod.endpoint)

	pod.store(t, 5)
	pod.requireHeld(t, 100, 105)
	assert.Equal(t, int32(1), server.requests.Load())
	assert.Equal(t, resets, p.consumer.resetCount(pod.endpoint))
}

// The pod is cleared while the engine has not answered the snapshot request yet.
func TestQueueBound_RestartClearsThePodBeforeTheSnapshot(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 64, kvevents.ReplayTimersForTest{})
	pod, server := p.addVLLMPod(t, "10.0.0.1")
	server.mu.Lock()
	server.silent = true
	server.mu.Unlock()
	pod.store(t, 0, 1)
	pod.requireHeld(t, 100, 101)

	pod.send(t, 0, buildDistinctBlockStoredPayload(t, 200))
	requireRequests(t, server, 1)
	pod.requireHeld(t)
}

// b loses events while a has the shard's turn, then publishes nothing more.
func TestQueueBound_IdlePodRebuildsOnceTheTurnIsFree(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), 2, fastCursorPoll)
	a, serverA := p.addSGLangPod(t, "10.0.0.1")
	b, serverB := p.addSGLangPod(t, "10.0.0.2")
	serverB.setBlock(t, 0, 100)
	b.store(t, 0)
	b.requireHeld(t, 100)

	release := a.storeAndStall(t, 0)
	serverA.setBlock(t, 3, 103)
	a.store(t, 1, 2, 3)
	require.Eventually(t, func() bool { return serverA.requests.Load() == 2 }, 5*time.Second, 5*time.Millisecond)
	serverB.setBlock(t, 2, 102)
	b.store(t, 1, 2)
	b.requireRefused(t, 2)
	serverB.requirePolls(t, 4)
	assert.Equal(t, int32(1), serverB.requests.Load(), "the shard's turn is taken")

	release()
	a.requireHeld(t, 103)
	b.requireHeld(t, 102)
	assert.Equal(t, int32(2), serverB.requests.Load())
}

// takeTurn stalls the worker and fills its queue of 2 with a's events, so that a's
// snapshot of the block 104 is queued and holds the shard's turn. a has a base at 0.
func takeTurn(t *testing.T, a *boundedPod, server *snapshotServer) (release func()) {
	t.Helper()
	release = a.storeAndStall(t, 1)
	server.set(4, buildDistinctBlockStoredPayload(t, 104))
	a.store(t, 2, 3, 4)
	requireRequests(t, server, 1)
	return release
}

// b's first event is refused while a has the shard's turn.
func TestQueueBound_PodWithoutABaseWaitsForTheTurn(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	a.store(t, 0)
	a.requireHeld(t, 100)

	release := takeTurn(t, a, serverA)
	b.store(t, 0, 1)
	b.requireRefused(t, 2)
	assert.Equal(t, int32(0), serverB.requests.Load(), "the shard's turn is taken")

	release()
	a.requireHeld(t, 104)
	serverB.set(2, buildDistinctBlockStoredPayload(t, 102))
	b.store(t, 2)
	b.requireHeld(t, 102)
}

// The queue refuses b's event, and b's request fails. Then a takes the turn.
func TestQueueBound_PodWaitsForTheTurnAfterAFailedSnapshot(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2,
		kvevents.ReplayTimersForTest{Cooldown: time.Nanosecond})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	serverB.set(unavailableCut)
	a.store(t, 0)
	a.requireHeld(t, 100)
	b.store(t, 0)
	b.requireHeld(t, 100)

	release := a.storeAndStall(t, 1)
	b.store(t, 1, 2, 3)
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(metrics.ZMQErrors.WithLabelValues(b.id, "snapshot")) == 1
	}, 5*time.Second, 5*time.Millisecond, "b's request must fail")
	serverA.set(2, buildDistinctBlockStoredPayload(t, 104))
	a.store(t, 2)
	requireRequests(t, serverA, 1)
	b.store(t, 4)
	b.requireRefused(t, 2)
	assert.Equal(t, int32(1), serverB.requests.Load(), "the shard's turn is taken")

	release()
	a.requireHeld(t, 104)
	serverB.set(5, buildDistinctBlockStoredPayload(t, 105))
	b.store(t, 5)
	b.requireHeld(t, 105)
}

func TestQueueBound_PodThatJoinsMidStreamWaitsForTheTurn(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	a.store(t, 0)
	a.requireHeld(t, 100)

	release := takeTurn(t, a, serverA)
	b.store(t, 1)
	b.requireRefused(t, 1)
	b.store(t, 2)
	b.requireRefused(t, 2)
	assert.Equal(t, int32(0), serverB.requests.Load(), "the shard's turn is taken")

	release()
	a.requireHeld(t, 104)
	serverB.set(3, buildDistinctBlockStoredPayload(t, 103))
	b.store(t, 3)
	b.requireHeld(t, 103)
}

// The queue has not refused an event of b when b's stream shows the gap.
func TestQueueBound_GapOnAFullQueueWaitsForTheTurn(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	b.store(t, 0)
	b.requireHeld(t, 100)
	a.store(t, 0)
	a.requireHeld(t, 100)

	release := takeTurn(t, a, serverA)
	b.store(t, 5, 6)
	b.requireRefused(t, 2)
	assert.Equal(t, 0, b.dropped("replay_cooldown"))
	assert.Equal(t, int32(0), serverB.requests.Load(), "the shard's turn is taken")

	release()
	a.requireHeld(t, 104)
	serverB.set(7, buildDistinctBlockStoredPayload(t, 107))
	b.store(t, 7)
	b.requireHeld(t, 107)
	assert.Equal(t, int32(1), serverB.requests.Load())
}

// b connects while a has the turn, and its engine is idle.
func TestQueueBound_PodThatConnectsWaitsForTheTurn(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), 2, fastCursorPoll)
	a, serverA := p.addSGLangPod(t, "10.0.0.1")
	release := a.storeAndStall(t, 0)
	serverA.setBlock(t, 3, 103)
	a.store(t, 1, 2, 3)
	require.Eventually(t, func() bool { return serverA.requests.Load() == 2 }, 5*time.Second, 5*time.Millisecond)

	serverB, endpointB := p.startSGLangServer(t, "10.0.0.2")
	serverB.setBlock(t, 0, 100)
	b := p.addPod(t, "10.0.0.2", endpointB, nil)
	serverB.requirePolls(t, 4)
	assert.Equal(t, int32(0), serverB.requests.Load(), "the shard's turn is taken")

	release()
	a.requireHeld(t, 103)
	b.requireHeld(t, 100)
	assert.Equal(t, int32(1), serverB.requests.Load())
}

// b and c both lose an event while the queue is full. Both publish again once it
// has room.
func TestQueueBound_GapsOnAFullQueueRebuildOneAtATime(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	c, serverC := p.addVLLMPod(t, "10.0.0.3")
	for _, pod := range []*boundedPod{a, b, c} {
		pod.store(t, 0)
		pod.requireHeld(t, 100)
	}

	release := takeTurn(t, a, serverA)
	b.store(t, 5)
	b.requireRefused(t, 1)
	c.store(t, 5)
	c.requireRefused(t, 1)
	release()
	a.requireHeld(t, 104)

	serverB.mu.Lock()
	serverB.silent = true
	serverB.mu.Unlock()
	b.store(t, 6)
	requireRequests(t, serverB, 1)
	c.store(t, 6)
	c.requireRefused(t, 2)
	assert.Equal(t, int32(0), serverC.requests.Load(), "b has the shard's turn")
}

func TestQueueBound_GapBehindAQueuedSnapshotIsNotACooldownDrop(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 64, kvevents.ReplayTimersForTest{})
	pod, server := p.addVLLMPod(t, "10.0.0.1")
	pod.store(t, 0)
	pod.requireHeld(t, 100)

	release := pod.storeAndStall(t, 1)
	server.set(5, buildDistinctBlockStoredPayload(t, 105))
	pod.store(t, 5)
	requireRequests(t, server, 1)
	pod.store(t, 8)
	require.Eventually(t, func() bool { return pod.dropped("snapshot_queued") == 1 },
		5*time.Second, 5*time.Millisecond, "the queued snapshot must hold off the next one")
	assert.Equal(t, 0, pod.dropped("replay_cooldown")+pod.dropped("queue_full"))
	release()
	pod.requireHeld(t, 105)
}

// A resync that ran at once would queue a snapshot ahead of b's turn.
func TestQueueBound_ResyncWaitsForTheRebuild(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	b.store(t, 0)
	b.requireHeld(t, 100)
	a.store(t, 0)
	a.requireHeld(t, 100)

	release := takeTurn(t, a, serverA)
	b.store(t, 1)
	b.requireRefused(t, 1)
	p.manager.RequestResync(b.endpoint)
	b.store(t, 2)
	b.requireRefused(t, 2)
	assert.Equal(t, int32(0), serverB.requests.Load(), "the shard's turn is taken")

	release()
	a.requireHeld(t, 104)
	serverB.set(3, buildDistinctBlockStoredPayload(t, 103))
	b.store(t, 3)
	b.requireHeld(t, 103)
	// The rebuild covers the resync.
	b.store(t, 4)
	b.requireHeld(t, 103, 104)
	assert.Equal(t, int32(1), serverB.requests.Load())
}

// The queue has not refused an event of b when b sees the resync.
func TestQueueBound_ResyncWaitsWhileTheQueueIsFull(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	b.store(t, 0)
	b.requireHeld(t, 100)
	a.store(t, 0)
	a.requireHeld(t, 100)

	release := takeTurn(t, a, serverA)
	p.manager.RequestResync(b.endpoint)
	b.store(t, 1)
	b.requireRefused(t, 1)
	assert.Equal(t, int32(0), serverB.requests.Load(), "the queue is full")

	release()
	a.requireHeld(t, 104)
	serverB.set(2, buildDistinctBlockStoredPayload(t, 102))
	b.store(t, 2)
	b.requireHeld(t, 102)
	assert.Equal(t, int32(1), serverB.requests.Load())
}

// The new process loses an event of its own while its snapshot cools down.
func TestQueueBound_RestartForgetsTheRefusedEvents(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	pod, server := p.addVLLMPod(t, "10.0.0.1")
	server.set(unavailableCut)
	pod.store(t, 0)
	pod.requireHeld(t, 100)
	release := pod.storeAndStall(t, 1)
	pod.store(t, 2, 3, 4)
	requireRequests(t, server, 1)
	release()
	pod.requireHeld(t, 100, 101)

	pod.send(t, 0, buildDistinctBlockStoredPayload(t, 200))
	requireRequests(t, server, 2)
	pod.requireHeld(t, 200)
	refused := pod.dropped("queue_full")
	pod.store(t, 5)
	require.Eventually(t, func() bool { return pod.dropped("replay_cooldown") == 1 },
		5*time.Second, 5*time.Millisecond, "the queue refused no event of the new process")
	assert.Equal(t, refused, pod.dropped("queue_full"))
}

func TestQueueBound_RestartDoesNotWaitForTheTurn(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	b.store(t, 0)
	b.requireHeld(t, 100)
	a.store(t, 0)
	a.requireHeld(t, 100)

	release := takeTurn(t, a, serverA)
	b.store(t, 1)
	b.requireRefused(t, 1)
	serverB.set(0, buildDistinctBlockStoredPayload(t, 200))
	b.send(t, 0, buildDistinctBlockStoredPayload(t, 200))
	requireRequests(t, serverB, 1)
	release()
	a.requireHeld(t, 104)
	b.requireHeld(t, 200)
}

func TestQueueBound_RebuiltPodDoesNotWaitAfterAGap(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	b.store(t, 0)
	b.requireHeld(t, 100)
	a.store(t, 0)
	a.requireHeld(t, 100)
	takeTurn(t, b, serverB)()
	b.requireHeld(t, 104)

	releaseEvent := takeTurn(t, a, serverA)
	// The worker takes the reset and then the batch of a's snapshot, which leaves
	// the queue empty while a still has the turn.
	releaseReset := p.stall(t)
	entered := p.consumer.enteredCount()
	releaseEvent()
	require.Eventually(t, func() bool { return p.consumer.enteredCount() > entered }, 5*time.Second, 5*time.Millisecond)
	releaseBatch := p.stall(t)
	releaseReset()
	require.Eventually(t, func() bool { return p.consumer.enteredCount() > entered+1 }, 5*time.Second, 5*time.Millisecond)

	serverB.set(6, buildDistinctBlockStoredPayload(t, 106))
	b.store(t, 6)
	requireRequests(t, serverB, 2)
	releaseBatch()
	a.requireHeld(t, 104)
	b.requireHeld(t, 106)
}

// a restarts while its first snapshot is queued. The worker is past that one, and
// the snapshot of the new process still fills the queue.
func TestQueueBound_SecondSnapshotKeepsTheTurn(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	b.store(t, 0)
	b.requireHeld(t, 100)
	a.store(t, 0)
	a.requireHeld(t, 100)

	releaseEvent := takeTurn(t, a, serverA)
	serverA.set(0, buildDistinctBlockStoredPayload(t, 200))
	a.send(t, 0, buildDistinctBlockStoredPayload(t, 200))
	a.store(t, 1) // refused once the second snapshot is queued
	a.requireRefused(t, 2)
	// The next message the worker applies is the reset of the restart.
	releaseReset := p.stall(t)
	entered := p.consumer.enteredCount()
	releaseEvent()
	require.Eventually(t, func() bool { return p.consumer.enteredCount() > entered }, 5*time.Second, 5*time.Millisecond)

	b.store(t, 1, 2)
	b.requireRefused(t, 2)
	assert.Equal(t, int32(0), serverB.requests.Load(), "a's second snapshot is still queued")
	releaseReset()
	a.requireHeld(t, 200)
	serverB.set(3, buildDistinctBlockStoredPayload(t, 103))
	b.store(t, 3)
	b.requireHeld(t, 103)
}

// b's only event is refused while a has the shard's turn, then b is idle.
func TestQueueBound_IdlePodWithoutABaseWaitsForTheTurn(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), 2, fastCursorPoll)
	a, serverA := p.addSGLangPod(t, "10.0.0.1")
	b, serverB := p.addSGLangPod(t, "10.0.0.2")

	release := a.storeAndStall(t, 0)
	serverA.setBlock(t, 3, 103)
	a.store(t, 1, 2, 3)
	require.Eventually(t, func() bool { return serverA.requests.Load() == 2 }, 5*time.Second, 5*time.Millisecond)
	serverB.setBlock(t, 0, 100)
	b.store(t, 0)
	b.requireRefused(t, 1)
	serverB.requirePolls(t, 4)
	assert.Equal(t, int32(1), serverB.requests.Load(), "the shard's turn is taken")

	release()
	a.requireHeld(t, 103)
	b.requireHeld(t, 100)
	assert.Equal(t, int32(2), serverB.requests.Load())
}

// b's engine publishes while b's stream is silent, so b reconnects while a has the
// shard's turn.
func TestQueueBound_ReconnectWaitsForTheTurn(t *testing.T) {
	timers := fastCursorPoll
	timers.RetryInterval = time.Millisecond
	p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), 2, timers)
	a, serverA := p.addSGLangPod(t, "10.0.0.1")
	b, serverB := p.addSGLangPod(t, "10.0.0.2")
	serverB.setBlock(t, 0, 100)
	b.store(t, 0)
	b.requireHeld(t, 100)

	release := a.storeAndStall(t, 0)
	serverA.setBlock(t, 3, 103)
	a.store(t, 1, 2, 3)
	require.Eventually(t, func() bool { return serverA.requests.Load() == 2 }, 5*time.Second, 5*time.Millisecond)
	serverB.setBlock(t, 2, 102)
	serverB.mu.Lock()
	serverB.cursorStep = 1
	serverB.mu.Unlock()
	b.store(t, 1, 2)
	b.requireRefused(t, 2)
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(metrics.SubscriberReconnections.WithLabelValues(b.id)) >= 1
	}, 5*time.Second, 5*time.Millisecond)
	serverB.requirePolls(t, 2)
	assert.Equal(t, int32(1), serverB.requests.Load(), "the shard's turn is taken")

	release()
	a.requireHeld(t, 103)
	b.requireHeld(t, 102)
}

// idle has an event in the queue and is up to date when the queue fills.
func TestQueueBound_RefusedEmptyBatchDoesNotRebuildThePod(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	busy, _ := p.addVLLMPod(t, "10.0.0.1")
	idle, server := p.addVLLMPod(t, "10.0.0.2")
	idle.store(t, 0)
	idle.requireHeld(t, 100)
	busy.store(t, 0)
	busy.requireHeld(t, 100)

	release := busy.storeAndStall(t, 1)
	idle.store(t, 1)
	requireQueueDepth(t, 2)
	busy.store(t, 2)
	requireQueueDepth(t, 3) // the event the worker holds and a full queue

	server.set(3, buildDistinctBlockStoredPayload(t, 100), buildDistinctBlockStoredPayload(t, 101))
	idle.sendEmpty(t, 2, 3)
	idle.requireReceived(t, 4)
	release()

	idle.store(t, 4)
	idle.requireHeld(t, 100, 101, 104)
	assert.Equal(t, int32(0), server.requests.Load(), "the pod missed no events")
	assert.Equal(t, 0, idle.dropped("superseded"))
	assert.Equal(t, 0, idle.dropped("queue_full"))
}

// b loses one event while a has the shard's turn, then its engine is idle.
func TestQueueBound_WaitingPodDoesNotCountEmptyBatches(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, _ := p.addVLLMPod(t, "10.0.0.2")
	b.store(t, 0)
	b.requireHeld(t, 100)
	a.store(t, 0)
	a.requireHeld(t, 100)

	takeTurn(t, a, serverA)
	b.store(t, 1)
	b.sendEmpty(t, 2, 3, 4)
	b.requireReceived(t, 5)
	assert.Equal(t, 1, b.dropped("queue_full"))
}

// b and c connect while a has the turn, so both still need a snapshot. Their engines
// are idle.
func TestQueueBound_IdlePodsWithoutABaseRebuildOneAtATime(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, serverA := p.addVLLMPod(t, "10.0.0.1")
	b, serverB := p.addVLLMPod(t, "10.0.0.2")
	c, serverC := p.addVLLMPod(t, "10.0.0.3")
	a.store(t, 0)
	a.requireHeld(t, 100)

	release := takeTurn(t, a, serverA)
	b.sendEmpty(t, 5, 6)
	b.requireReceived(t, 2)
	c.sendEmpty(t, 5, 6)
	c.requireReceived(t, 2)
	release()
	a.requireHeld(t, 104)

	serverB.mu.Lock()
	serverB.silent = true
	serverB.mu.Unlock()
	b.sendEmpty(t, 7)
	requireRequests(t, serverB, 1)
	c.sendEmpty(t, 7, 8)
	c.requireReceived(t, 4)
	assert.Equal(t, int32(0), serverC.requests.Load(), "b has the shard's turn")
}
