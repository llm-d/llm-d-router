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
	options ...kvevents.SubscriberOption,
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
	manager := kvevents.NewSubscriberManagerWithReplayTimersForTest(pool, timers, options...)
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

// addIndexedVLLMPod adds a pod that holds the block 100 and has a base at 0.
func (p *boundedPool) addIndexedVLLMPod(t *testing.T, name string) (*boundedPod, *snapshotServer) {
	t.Helper()
	pod, server := p.addVLLMPod(t, name)
	pod.storeApplied(t, 0)
	return pod, server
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

// storeApplied publishes like store and waits until the pod holds each block.
func (p *boundedPod) storeApplied(t *testing.T, seqs ...uint64) {
	t.Helper()
	for _, seq := range seqs {
		p.store(t, seq)
		require.Eventually(t, func() bool { return slices.Contains(p.pool.consumer.held(p.endpoint), 100+seq) },
			5*time.Second, 5*time.Millisecond, "%s must hold %d", p.endpoint, 100+seq)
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

func requireOneRequest(t *testing.T, server *snapshotServer) {
	t.Helper()
	require.Eventually(t, func() bool { return server.requests.Load() == 1 },
		5*time.Second, 5*time.Millisecond, "the pod must request one snapshot")
}

// fillQueue stalls the worker at a message of the pod and then queues that
// many more of its events.
func (p *boundedPod) fillQueue(t *testing.T, from uint64, queued int) (release func()) {
	t.Helper()
	release = p.storeAndStall(t, from)
	for i := range queued {
		p.store(t, from+1+uint64(i)) //nolint:gosec // a small loop index
	}
	requireQueueDepth(t, queued+1)
	return release
}

func TestQueueBound_FullQueueRebuildsThePodOnceItDrains(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 4, kvevents.ReplayTimersForTest{})
	a, server := p.addIndexedVLLMPod(t, "10.0.0.1")
	b, serverB := p.addIndexedVLLMPod(t, "10.0.0.2")
	resetsA, resetsB := p.consumer.resetCount(a.endpoint), p.consumer.resetCount(b.endpoint)

	release := b.fillQueue(t, 1, 1)
	a.store(t, 1, 2, 3, 4, 5)
	a.requireRefused(t, 2)
	assert.Equal(t, int32(0), server.requests.Load(), "the queue is full")

	// The pod keeps its blocks and its queued events until the snapshot replaces them.
	release()
	a.requireHeld(t, 100, 101, 102, 103)
	requireQueueDepth(t, 0)
	server.set(6, buildDistinctBlockStoredPayload(t, 105), buildDistinctBlockStoredPayload(t, 106))
	a.store(t, 6)
	a.requireHeld(t, 105, 106)
	b.requireHeld(t, 100, 101, 102)
	assert.Equal(t, 2, a.dropped("queue_full"))
	assert.Equal(t, resetsA+1, p.consumer.resetCount(a.endpoint))
	assert.Equal(t, resetsB, p.consumer.resetCount(b.endpoint))
	assert.Equal(t, 0, b.dropped("queue_full"))
	assert.Equal(t, int32(0), serverB.requests.Load())

	// The stream continues after the snapshot's cut.
	a.store(t, 7)
	a.requireHeld(t, 105, 106, 107)
	assert.Equal(t, int32(1), server.requests.Load())
}

// The bound is 8, so a snapshot loads with fewer than 2 messages in the queue.
func TestQueueBound_SnapshotLoadsBelowTheLowWatermark(t *testing.T) {
	for name, tc := range map[string]struct {
		queued   int
		requests int32
		refused  int
	}{
		"below": {queued: 1, requests: 1},
		"at":    {queued: 2, refused: 1},
	} {
		t.Run(name, func(t *testing.T) {
			p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 8, kvevents.ReplayTimersForTest{})
			a, _ := p.addIndexedVLLMPod(t, "10.0.0.1")
			b, server := p.addIndexedVLLMPod(t, "10.0.0.2")
			server.set(5, buildDistinctBlockStoredPayload(t, 105))

			release := a.fillQueue(t, 1, tc.queued)
			b.store(t, 5)
			require.Eventually(t, func() bool {
				return server.requests.Load() == tc.requests && b.dropped("queue_full") == tc.refused
			}, 5*time.Second, 5*time.Millisecond)
			assert.Equal(t, 0, b.dropped("replay_cooldown"))
			release()
			requireQueueDepth(t, 0)
			b.store(t, 6)
			requireOneRequest(t, server)
		})
	}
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
	assert.Equal(t, resets, p.consumer.resetCount(pod.endpoint))
}

func TestQueueBound_SharedPoolClearsOnRefusedEviction(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{}, kvevents.WithResetOnLoss())
	pod := p.addPod(t, "10.0.0.1", "", buildDistinctBlockStoredPayload)
	other := p.addPod(t, "10.0.0.2", "", buildDistinctBlockStoredPayload)
	other.storeApplied(t, 0)
	pod.storeApplied(t, 0)
	resets := p.consumer.resetCount(pod.endpoint)

	release := pod.fillQueue(t, 1, 2)
	pod.send(t, 4, buildBlockRemovedPayload(t, 100))
	pod.send(t, 5, buildBlockRemovedPayload(t, 101))
	pod.requireRefused(t, 2)
	release()
	requireQueueDepth(t, 0)
	assert.Empty(t, p.consumer.held(pod.endpoint))
	assert.Equal(t, resets+1, p.consumer.resetCount(pod.endpoint))
	other.requireHeld(t, 100)

	pod.store(t, 6)
	pod.requireHeld(t, 106)

	// A successful store must re-arm the reset for the next overflow.
	release = pod.fillQueue(t, 7, 2)
	pod.send(t, 10, buildBlockRemovedPayload(t, 106))
	pod.requireRefused(t, 3)
	release()
	requireQueueDepth(t, 0)
	assert.Empty(t, p.consumer.held(pod.endpoint))
	assert.Equal(t, resets+2, p.consumer.resetCount(pod.endpoint))
	other.requireHeld(t, 100)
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

// The snapshot endpoint stops serving, and the pod still gets its queued events.
func TestQueueBound_FullQueueKeepsQueuedEventsAfterAFailedSnapshot(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	pod, server := p.addVLLMPod(t, "10.0.0.1")
	server.set(unavailableCut)
	pod.store(t, 1)
	pod.requireHeld(t, 101)
	requireOneRequest(t, server)

	release := pod.storeAndStall(t, 2)
	pod.store(t, 3, 4, 5)
	pod.requireRefused(t, 1)
	release()
	pod.requireHeld(t, 101, 102, 103, 104)
	assert.Equal(t, int32(1), server.requests.Load(), "the cooldown applies to a full queue")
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
	requireOneRequest(t, server)
	pod.requireHeld(t)
}

func TestQueueBound_RestartLoadsItsSnapshotIntoAFullQueue(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, _ := p.addIndexedVLLMPod(t, "10.0.0.1")
	b, server := p.addIndexedVLLMPod(t, "10.0.0.2")
	b.storeApplied(t, 1)

	release := a.fillQueue(t, 1, 2)
	server.set(0, buildDistinctBlockStoredPayload(t, 200))
	b.send(t, 0, buildDistinctBlockStoredPayload(t, 200))
	requireOneRequest(t, server)
	// The event the worker holds, a full queue, the reset of the restart, and the
	// snapshot's reset and batch.
	requireQueueDepth(t, 1+2+1+2)
	release()
	b.requireHeld(t, 200)
	a.requireHeld(t, 100, 101, 102, 103)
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
	pod.requireRefused(t, 1)
	release()
	pod.requireHeld(t, 100, 101, 102, 103)

	pod.send(t, 0, buildDistinctBlockStoredPayload(t, 200))
	requireOneRequest(t, server)
	pod.requireHeld(t, 200)
	pod.store(t, 5)
	require.Eventually(t, func() bool { return pod.dropped("replay_cooldown") == 1 },
		5*time.Second, 5*time.Millisecond, "the queue refused no event of the new process")
	assert.Equal(t, 1, pod.dropped("queue_full"))
}

// The restarted pod has a base, and its failed snapshot cools down when the gap comes.
func TestQueueBound_CoolingPodDoesNotCountEmptyBatches(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 64, kvevents.ReplayTimersForTest{})
	pod, server := p.addVLLMPod(t, "10.0.0.1")
	server.set(unavailableCut)
	pod.store(t, 0, 1)
	pod.requireHeld(t, 100, 101)
	pod.send(t, 0, buildDistinctBlockStoredPayload(t, 200))
	pod.requireHeld(t, 200)

	pod.store(t, 5)
	pod.sendEmpty(t, 6, 7)
	pod.store(t, 8)
	pod.sendEmpty(t, 9)
	pod.requireReceived(t, 8)
	assert.Equal(t, 2, pod.dropped("replay_cooldown"))
	assert.Equal(t, 0, pod.dropped("queue_full"))
}

// b loses events while the queue is full, and asks at its next event after that.
func TestQueueBound_PodWaitsForTheQueueToDrain(t *testing.T) {
	for name, tc := range map[string]struct {
		base, lost []uint64
	}{
		"refused_event":     {base: []uint64{0}, lost: []uint64{1, 2}},
		"gap":               {base: []uint64{0}, lost: []uint64{5, 6}},
		"first_event":       {lost: []uint64{0, 1}},
		"joined_mid_stream": {lost: []uint64{1, 2}},
	} {
		t.Run(name, func(t *testing.T) {
			p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
			a, _ := p.addIndexedVLLMPod(t, "10.0.0.1")
			b, server := p.addVLLMPod(t, "10.0.0.2")
			b.storeApplied(t, tc.base...)

			release := a.fillQueue(t, 1, 2)
			b.store(t, tc.lost...)
			b.requireRefused(t, len(tc.lost))
			assert.Equal(t, 0, b.dropped("replay_cooldown"))
			assert.Equal(t, int32(0), server.requests.Load(), "the queue is full")

			release()
			requireQueueDepth(t, 0)
			next := tc.lost[len(tc.lost)-1] + 1
			server.set(int64(next), buildDistinctBlockStoredPayload(t, 100+next)) //nolint:gosec // a small sequence
			b.store(t, next)
			b.requireHeld(t, 100+next)
			assert.Equal(t, int32(1), server.requests.Load())
		})
	}
}

// A low watermark of 3 lets the second pod load its snapshot while the
// first pod's empty batch and the second pod's subscription reset are queued.
const sglangQueueDepth = 12

// b loses events while the queue is full, then publishes nothing more.
func TestQueueBound_IdlePodRebuildsOnceTheQueueDrains(t *testing.T) {
	for name, tc := range map[string]struct {
		base, lost []uint64
	}{
		"with_a_base":    {base: []uint64{0}, lost: []uint64{1, 2}},
		"without_a_base": {lost: []uint64{0}},
	} {
		t.Run(name, func(t *testing.T) {
			p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), sglangQueueDepth, fastCursorPoll)
			a, _ := p.addSGLangPod(t, "10.0.0.1")
			b, server := p.addSGLangPod(t, "10.0.0.2")
			b.storeApplied(t, tc.base...)

			release := a.fillQueue(t, 0, sglangQueueDepth)
			last := tc.lost[len(tc.lost)-1]
			server.setBlock(t, int64(last), 100+last) //nolint:gosec // a small sequence
			b.store(t, tc.lost...)
			b.requireRefused(t, len(tc.lost))
			server.requirePolls(t, 4)
			assert.Equal(t, int32(1), server.requests.Load(), "the queue is full")

			release()
			requireQueueDepth(t, 0)
			polls := server.cursors.Load()
			b.requireHeld(t, 100+last)
			assert.Equal(t, int32(2), server.requests.Load())
			assert.LessOrEqual(t, server.cursorsAtRequest.Load(), polls+1, "the first poll after the wait must load")
		})
	}
}

// roomToConnect is a queue bound at which an SGLang pod loads its snapshot on connect
// while the messages of that connect are still queued.
const roomToConnect = 12

// b loses events 1 to 3 while the queue is full. A cursor poll sees the gap first, then
// event 4 does.
func TestQueueBound_GapSeenByACursorPollIsCountedOnce(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), roomToConnect, fastCursorPoll)
	a, _ := p.addSGLangPod(t, "10.0.0.1")
	b, server := p.addSGLangPod(t, "10.0.0.2")
	b.storeApplied(t, 0)
	gaps := metrics.EventsSequenceGaps.WithLabelValues(b.id)

	a.fillQueue(t, 0, roomToConnect)
	server.setBlock(t, 3, 103)
	require.Eventually(t, func() bool { return testutil.ToFloat64(gaps) == 1 },
		5*time.Second, 5*time.Millisecond, "a poll must count the gap")
	b.store(t, 4)
	b.requireRefused(t, 1)

	assert.Equal(t, 1.0, testutil.ToFloat64(gaps))
	assert.Equal(t, 3.0, testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(b.id)))
}

// The engine of b restarts while b's stream is silent and the queue is full.
func TestQueueBound_CursorPollShowsARestartWhileTheQueueIsFull(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), sglangQueueDepth, fastCursorPoll)
	a, _ := p.addSGLangPod(t, "10.0.0.1")
	b, server := p.addSGLangPod(t, "10.0.0.2")
	b.storeApplied(t, 0)

	release := a.fillQueue(t, 0, sglangQueueDepth)
	server.setBlock(t, 0, 200)
	server.mu.Lock()
	server.publisher = publisherID(1)
	server.mu.Unlock()
	require.Eventually(t, func() bool { return server.requests.Load() == 2 }, 5*time.Second, 5*time.Millisecond,
		"a restart does not wait for the queue")
	release()
	b.requireHeld(t, 200)
}

// b connects while the queue is full, and its engine is idle.
func TestQueueBound_PodThatConnectsWaitsForTheQueueToDrain(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), sglangQueueDepth, fastCursorPoll)
	a, _ := p.addSGLangPod(t, "10.0.0.1")
	release := a.fillQueue(t, 0, sglangQueueDepth)

	server, endpoint := p.startSGLangServer(t, "10.0.0.2")
	server.setBlock(t, 0, 100)
	b := p.addPod(t, "10.0.0.2", endpoint, nil)
	server.requirePolls(t, 4)
	assert.Equal(t, int32(0), server.requests.Load(), "the queue is full")

	release()
	b.requireHeld(t, 100)
	assert.Equal(t, int32(1), server.requests.Load())
}

// b's engine publishes while b's stream is silent, so b reconnects while the queue is
// full.
func TestQueueBound_PodThatReconnectsWaitsForTheQueueToDrain(t *testing.T) {
	timers := fastCursorPoll
	timers.RetryInterval = time.Millisecond
	p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), sglangQueueDepth, timers)
	a, _ := p.addSGLangPod(t, "10.0.0.1")
	b, server := p.addSGLangPod(t, "10.0.0.2")
	b.storeApplied(t, 0)

	release := a.fillQueue(t, 0, sglangQueueDepth)
	server.setBlock(t, 2, 102)
	server.mu.Lock()
	server.cursorStep = 1
	server.mu.Unlock()
	b.store(t, 1, 2)
	b.requireRefused(t, 2)
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(metrics.SubscriberReconnections.WithLabelValues(b.id)) >= 1
	}, 5*time.Second, 5*time.Millisecond)
	server.requirePolls(t, 2)
	assert.Equal(t, int32(1), server.requests.Load(), "the queue is full")

	release()
	b.requireHeld(t, 102)
}

// b's stream delivers, but the full queue refuses its events, and the cursor moves between
// two polls.
func TestQueueBound_PodWithRefusedEventsDoesNotReconnect(t *testing.T) {
	timers := fastCursorPoll
	timers.RetryInterval = time.Millisecond
	p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), sglangQueueDepth, timers)
	a, _ := p.addSGLangPod(t, "10.0.0.1")
	b, server := p.addSGLangPod(t, "10.0.0.2")
	b.storeApplied(t, 0)

	release := a.fillQueue(t, 0, sglangQueueDepth)
	for i, seq := range []uint64{1, 2} {
		b.store(t, seq)
		b.requireRefused(t, i+1)
		server.setBlock(t, int64(seq), 100+seq) //nolint:gosec // a small sequence
		server.requirePolls(t, 4)
	}

	release()
	b.requireHeld(t, 102)
	assert.Equal(t, int32(2), server.requests.Load())
	assert.Zero(t, testutil.ToFloat64(metrics.SubscriberReconnections.WithLabelValues(b.id)))
}

func TestQueueBound_ResyncWaitsForTheQueueToDrain(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, _ := p.addIndexedVLLMPod(t, "10.0.0.1")
	b, server := p.addIndexedVLLMPod(t, "10.0.0.2")

	release := a.fillQueue(t, 1, 2)
	p.manager.RequestResync(b.endpoint)
	b.sendEmpty(t, 1, 2)
	b.requireReceived(t, 3)
	assert.Equal(t, int32(0), server.requests.Load(), "the queue is full")

	release()
	requireQueueDepth(t, 0)
	server.set(3, buildDistinctBlockStoredPayload(t, 103))
	b.store(t, 3)
	requireOneRequest(t, server)
}

// b publishes nothing after the resync request.
func TestQueueBound_ResyncOfAnIdlePodWaitsForTheQueueToDrain(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewSGLangAdapter(), roomToConnect, fastCursorPoll)
	a, _ := p.addSGLangPod(t, "10.0.0.1")
	b, server := p.addSGLangPod(t, "10.0.0.2")
	b.storeApplied(t, 0)

	release := a.fillQueue(t, 0, roomToConnect)
	server.setBlock(t, 0, 200)
	p.manager.RequestResync(b.endpoint)
	server.requirePolls(t, 4)
	assert.Equal(t, int32(1), server.requests.Load(), "the queue is full")

	release()
	b.requireHeld(t, 200)
	server.requirePolls(t, 4)
	assert.Equal(t, int32(2), server.requests.Load(), "one snapshot must cover the resync")
}

func TestQueueBound_SnapshotAfterALossCoversTheResync(t *testing.T) {
	for name, base := range map[string][]uint64{"with_a_base": {0}, "without_a_base": nil} {
		t.Run(name, func(t *testing.T) {
			p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
			a, _ := p.addIndexedVLLMPod(t, "10.0.0.1")
			b, server := p.addVLLMPod(t, "10.0.0.2")
			b.storeApplied(t, base...)

			release := a.fillQueue(t, 1, 2)
			p.manager.RequestResync(b.endpoint)
			b.store(t, 1)
			b.requireRefused(t, 1)

			release()
			requireQueueDepth(t, 0)
			server.set(2, buildDistinctBlockStoredPayload(t, 102))
			b.store(t, 2)
			b.requireHeld(t, 102)
			b.store(t, 3)
			b.requireHeld(t, 102, 103)
			assert.Equal(t, int32(1), server.requests.Load())
		})
	}
}

// idle has an event in the queue and is up to date when the queue fills.
func TestQueueBound_RefusedEmptyBatchDoesNotRebuildThePod(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	busy, _ := p.addIndexedVLLMPod(t, "10.0.0.1")
	idle, server := p.addIndexedVLLMPod(t, "10.0.0.2")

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
	assert.Equal(t, 0, idle.dropped("queue_full"))
}

// b loses one event while the queue is full, then its engine is idle.
func TestQueueBound_WaitingPodDoesNotCountEmptyBatches(t *testing.T) {
	p := newBoundedPool(t, engineadapter.NewVLLMAdapter(), 2, kvevents.ReplayTimersForTest{})
	a, _ := p.addIndexedVLLMPod(t, "10.0.0.1")
	b, server := p.addIndexedVLLMPod(t, "10.0.0.2")

	release := a.fillQueue(t, 1, 2)
	b.store(t, 1)
	b.sendEmpty(t, 2, 3, 4)
	b.requireReceived(t, 5)
	assert.Equal(t, 1, b.dropped("queue_full"))

	// The empty batch after the queue drains brings the lost event back.
	release()
	requireQueueDepth(t, 0)
	server.set(5, buildDistinctBlockStoredPayload(t, 101))
	b.sendEmpty(t, 5)
	b.requireHeld(t, 101)
}
