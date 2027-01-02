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

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

const evictorTestSource = "10.0.0.1:8000"

// evictorHarness follows one pod: its engine, and the evictor of its files.
type evictorHarness struct {
	ctx          context.Context
	index        kvblock.Index
	subManager   *kvevents.SubscriberManager
	engine       zmq4.Socket
	engineSeq    uint64
	evictor      zmq4.Socket
	evictorBound string
}

func newEvictorHarness(t *testing.T) *evictorHarness {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	t.Cleanup(cancel)
	index, _, pool := newTestPool(t, ctx)
	h := &evictorHarness{ctx: ctx, index: index, engine: zmq4.NewPub(ctx), evictor: zmq4.NewPub(ctx)}
	h.subManager = kvevents.NewSubscriberManagerWithReplayTimersForTest(pool,
		kvevents.ReplayTimersForTest{RetryInterval: 20 * time.Millisecond})
	t.Cleanup(func() {
		_ = h.engine.Close()
		_ = h.evictor.Close()
		shutdownSubscriberManager(ctx, h.subManager)
	})
	h.evictorBound = listenEphemeral(t, h.evictor)
	require.NoError(t, h.subManager.EnsureSubscriber(
		ctx, "ns/pod", evictorTestSource, listenEphemeral(t, h.engine), "", "kv@", true))
	require.NoError(t, h.subManager.EnsureEvictorSubscriber(
		ctx, "ns/pod", evictorTestSource, h.evictorBound, "", "kv@"))
	waitSubscribed(t, h.engine)
	waitSubscribed(t, h.evictor)
	return h
}

// waitSubscribed returns once nothing that pub sends is dropped any more.
func waitSubscribed(t *testing.T, pub zmq4.Socket) {
	t.Helper()
	require.Eventually(t, func() bool {
		return slices.Contains(pub.(zmq4.Topics).Topics(), "kv@")
	}, 5*time.Second, 5*time.Millisecond)
}

// store reports the block in GPU memory and as a file of vLLM's fs tier, which
// names a cache group.
func (h *evictorHarness) store(t *testing.T, hash uint64) {
	t.Helper()
	event := func(medium string) []any {
		return []any{
			string(kvevents.EventTypeBlockStored), []uint64{hash}, uint64(0), makeTestTokens(hash), 64,
			nil, medium, nil, nil, 0, string(kvevents.KVCacheSpecKindFullAttention),
		}
	}
	h.engineSeq++
	require.NoError(t, h.engine.Send(zmq4.NewMsgFrom([]byte("kv@"+evictorTestSource+"@TestModel"),
		seqFrame(h.engineSeq), buildEventPayload(t, event("GPU"), event("STORAGE")))))
	h.requireTiers(t, hash, "gpu", "storage")
}

// remove sends a batch as llm-d-incubation/kv-cache-evictor does: another
// medium name than vLLM's, and no group.
func (h *evictorHarness) remove(t *testing.T, seq, hash uint64) {
	t.Helper()
	require.NoError(t, h.evictor.Send(zmq4.NewMsgFrom([]byte("kv@SHARED_STORAGE@TestModel"), seqFrame(seq),
		buildEventPayload(t, []any{string(kvevents.EventTypeBlockRemoved), []uint64{hash}, "SHARED_STORAGE"}))))
}

func (h *evictorHarness) requireTiers(t *testing.T, hash uint64, want ...string) {
	t.Helper()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		key, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", hash))
		require.NoError(c, err)
		entries, err := h.index.Lookup(h.ctx, []kvblock.BlockHash{key}, nil)
		require.NoError(c, err)
		var tiers []string
		for _, entry := range entries[key] {
			require.Equal(c, evictorTestSource, entry.PodIdentifier)
			tiers = append(tiers, entry.DeviceTier)
		}
		require.ElementsMatch(c, want, tiers)
	}, 5*time.Second, 10*time.Millisecond)
}

func TestEvictorSubscriber_RemovesOnlyTheDeletedFile(t *testing.T) {
	h := newEvictorHarness(t)
	h.store(t, 100)
	h.store(t, 200)

	h.remove(t, 1, 100)
	h.requireTiers(t, 100, "gpu")
	h.requireTiers(t, 200, "gpu", "storage")

	// The next sequence number is no gap.
	h.remove(t, 2, 300)
	h.store(t, 400)
	h.requireTiers(t, 200, "gpu", "storage")
}

func TestEvictorSubscriber_MissedRemovalsClearTheTier(t *testing.T) {
	h := newEvictorHarness(t)
	h.store(t, 100)
	h.store(t, 200)
	h.remove(t, 1, 300)
	h.remove(t, 3, 300)
	h.requireTiers(t, 100, "gpu")
	h.requireTiers(t, 200, "gpu")

	h.store(t, 400)
	h.requireTiers(t, 400, "gpu", "storage")
}

func TestEvictorSubscriber_ReconnectClearsTheTier(t *testing.T) {
	h := newEvictorHarness(t)
	h.store(t, 100)
	require.NoError(t, h.evictor.Close())

	// No removal has to arrive: what was missed is unknown either way.
	h.evictor = zmq4.NewPub(h.ctx)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		require.NoError(c, h.evictor.Listen(h.evictorBound))
	}, 5*time.Second, 20*time.Millisecond)
	h.requireTiers(t, 100, "gpu")

	h.store(t, 200)
	waitSubscribed(t, h.evictor)
	h.remove(t, 1, 200)
	h.requireTiers(t, 200, "gpu")
}

// An evictor that starts late can delete files before the next attempt to connect.
func TestEvictorSubscriber_FailedConnectClearsTheTier(t *testing.T) {
	h := newEvictorHarness(t)
	late := zmq4.NewPub(h.ctx)
	address := listenEphemeral(t, late)
	require.NoError(t, late.Close())
	connectErrors := func() float64 {
		return testutil.ToFloat64(metrics.ZMQErrors.WithLabelValues("ns/pod/evictor", "connect"))
	}
	before := connectErrors()
	require.NoError(t, h.subManager.EnsureEvictorSubscriber(h.ctx, "ns/pod", evictorTestSource, address, "", "kv@"))
	h.store(t, 100)
	require.Eventually(t, func() bool { return connectErrors() > before }, 10*time.Second, 10*time.Millisecond)
	h.requireTiers(t, 100, "gpu", "storage")

	late = zmq4.NewPub(h.ctx)
	defer late.Close()
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		require.NoError(c, late.Listen(address))
	}, 5*time.Second, 20*time.Millisecond)
	h.requireTiers(t, 100, "gpu")
}

// The engine's subscriber and the evictor's share the pod's identity. One of
// them being replaced must not stop the reset of the other's state.
func TestEvictorSubscriber_DoesNotHoldBackTheEngineReset(t *testing.T) {
	h := newEvictorHarness(t)
	h.store(t, 100)

	moved := zmq4.NewPub(h.ctx)
	defer moved.Close()
	require.NoError(t, h.subManager.EnsureSubscriber(
		h.ctx, "ns/pod", evictorTestSource, listenEphemeral(t, moved), "", "kv@", true))
	h.requireTiers(t, 100)
	ids, _ := h.subManager.GetActiveSubscribers()
	require.ElementsMatch(t, []string{"ns/pod", "ns/pod/evictor"}, ids)

	require.True(t, h.subManager.RemoveSubscriber(h.ctx, "ns/pod"))
	ids, _ = h.subManager.GetActiveSubscribers()
	require.Empty(t, ids)
}

type evictorTestConsumer struct {
	mu      sync.Mutex
	sources []kvevents.EventSource
	events  []kvevents.GenericEvent
	resets  int
}

func (c *evictorTestConsumer) ProcessEvents(_ context.Context, source kvevents.EventSource, batch kvevents.EventBatch) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.sources = append(c.sources, source)
	c.events = append(c.events, batch.Events...)
	return nil
}

func (c *evictorTestConsumer) Reset(context.Context, kvevents.EventSource) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.resets++
	return nil
}

// A shared event source passes both on as events that name the tier. Reset
// would drop the pod's GPU and CPU blocks too.
func TestEvictorSubscriber_SharedSourceGetsEventsNotResets(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	consumer := &evictorTestConsumer{}
	pool, err := kvevents.NewConsumerPool(kvevents.DefaultConfig(), engineadapter.NewVLLMAdapter(), consumer)
	require.NoError(t, err)
	pool.Start(ctx)
	defer pool.Shutdown(ctx)
	subManager := kvevents.NewSubscriberManager(pool)
	defer shutdownSubscriberManager(ctx, subManager)
	h := &evictorHarness{ctx: ctx, evictor: zmq4.NewPub(ctx)}
	defer h.evictor.Close()
	require.NoError(t, subManager.EnsureEvictorSubscriber(
		ctx, "ns/pod", evictorTestSource, listenEphemeral(t, h.evictor), "Storage", "kv@"))
	waitSubscribed(t, h.evictor)

	h.remove(t, 1, 100)
	h.remove(t, 3, 200)
	require.Eventually(t, func() bool {
		consumer.mu.Lock()
		defer consumer.mu.Unlock()
		return len(consumer.events) == 3
	}, 5*time.Second, 10*time.Millisecond)
	require.Equal(t, []kvevents.GenericEvent{
		&kvevents.BlockRemovedEvent{BlockHashes: []uint64{100}, DeviceTier: "storage"},
		&kvevents.AllBlocksClearedEvent{DeviceTier: "storage"},
		&kvevents.BlockRemovedEvent{BlockHashes: []uint64{200}, DeviceTier: "storage"},
	}, consumer.events)
	for _, source := range consumer.sources {
		require.True(t, source.Evictor)
	}
	require.Zero(t, consumer.resets)
}
