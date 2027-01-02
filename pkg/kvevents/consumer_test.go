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

package kvevents //nolint:testpackage // exercises stream lifecycle internals

import (
	"context"
	"errors"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	miniredisserver "github.com/alicebob/miniredis/v2/server"
	"github.com/go-logr/logr/funcr"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

type recordingConsumer struct {
	operations []string
	sources    []EventSource
	batches    []EventBatch
	err        error
	resetErr   error
}

func (c *recordingConsumer) ProcessEvents(_ context.Context, source EventSource, batch EventBatch) error {
	c.operations = append(c.operations, "batch")
	c.sources = append(c.sources, source)
	c.batches = append(c.batches, batch)
	return c.err
}

func (c *recordingConsumer) Reset(_ context.Context, source EventSource) error {
	c.operations = append(c.operations, "reset:"+source.Endpoint)
	return c.resetErr
}

func TestConsumerPoolOrderedEventsAndReset(t *testing.T) {
	c := &recordingConsumer{}
	p, err := NewConsumerPool(DefaultConfig(), &sourceEndpointAdapter{}, c)
	require.NoError(t, err)
	t.Cleanup(func() { p.Shutdown(t.Context()) })
	for _, msg := range []*RawMessage{
		{Payload: []byte{1}, SourceEndpoint: "serving:8000", Sequence: 4},
		{SourceEndpoint: "serving:8000", reset: true},
		{Payload: []byte{2}, SourceEndpoint: "serving:8000", Sequence: 5},
	} {
		p.processRawMessage(t.Context(), msg)
	}
	assert.Equal(t, []string{"batch", "reset:serving:8000", "batch"}, c.operations)
	assert.Equal(t, EventSource{Endpoint: "serving:8000", ModelName: "test-model", Sequence: 4}, c.sources[0])
	stored := c.batches[0].Events[0].(*BlockStoredEvent)
	assert.Zero(t, stored.BlockSize, "consumer sees events even when the token path would reject them")
	c.err = errors.New("consumer failed")
	p.processRawMessage(t.Context(), &RawMessage{Payload: []byte{3}, SourceEndpoint: "serving:8000"})
	assert.Equal(t, []string{"batch", "reset:serving:8000"}, c.operations[3:])
}

type undecodableAdapter struct{ sourceEndpointAdapter }

func (a *undecodableAdapter) ParseMessage(*RawMessage) (string, string, EventBatch, error) {
	return "", "", EventBatch{}, errors.New("malformed payload")
}

func TestConsumerPoolDecodeFailure(t *testing.T) {
	c := &recordingConsumer{}
	p, err := NewConsumerPool(DefaultConfig(), &undecodableAdapter{}, c)
	require.NoError(t, err)
	t.Cleanup(func() { p.Shutdown(t.Context()) })
	p.processRawMessage(t.Context(), &RawMessage{Payload: []byte{1}, SourceEndpoint: "serving:8000"})
	assert.Empty(t, c.operations)
	p.processRawMessage(t.Context(), &RawMessage{Payload: []byte{1}, SourceEndpoint: "pool", resetOnDecodeError: true})
	assert.Equal(t, []string{"reset:pool"}, c.operations)
}

func TestConsumerSubscriberReconnectKeepsReplayState(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Concurrency = 1
	p, err := NewConsumerPool(cfg, &sourceEndpointAdapter{}, &recordingConsumer{})
	require.NoError(t, err)
	t.Cleanup(func() { p.Shutdown(t.Context()) })
	// The endpoint has no transport, so every connection attempt returns at once.
	z := newZMQSubscriber(p, "pod", "serving:8000", "unreachable", "", "", true)
	failed := time.Now()
	z.lastSeq, z.hasLastSeq = 7, true
	z.lastLiveSeq, z.hasLastLiveSeq = 7, true
	z.lastReplayFailure = failed
	z.publisherID = []byte{1}
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan struct{})
	go func() {
		defer close(done)
		z.Start(ctx)
	}()
	time.Sleep(100 * time.Millisecond)
	cancel()
	<-done
	assert.Zero(t, p.queues[0].Len(), "a reconnect keeps the consumer's state")
	assert.Equal(t, uint64(7), z.lastSeq)
	assert.True(t, z.hasLastSeq)
	assert.True(t, z.hasLastLiveSeq)
	assert.Equal(t, failed, z.lastReplayFailure, "a reconnect keeps the replay cooldown")
	assert.Equal(t, []byte{1}, z.publisherID)
}

func TestConsumerSubscriberDetachDrainsBeforeReset(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Concurrency = 1
	p, err := NewConsumerPool(cfg, &sourceEndpointAdapter{}, &recordingConsumer{})
	require.NoError(t, err)
	t.Cleanup(func() { p.Shutdown(t.Context()) })
	sm := NewSubscriberManager(p)
	done := make(chan struct{})
	sm.subscribers["pod"] = &subscriberEntry{
		releaseMetrics: metrics.RetainSubscriberMetrics("pod").Release,
		sourceEndpoint: "serving:8000", done: done,
		subscriber: newZMQSubscriber(p, "pod", "serving:8000", "", "", "", true),
		cancel: func() {
			p.AddTask(&RawMessage{Payload: []byte{1}, SourceEndpoint: "serving:8000"})
			close(done)
		},
	}
	sm.RemoveSubscriber(t.Context(), "pod")
	require.Equal(t, 2, p.queues[0].Len())
	for _, reset := range []bool{false, true} {
		msg, shutdown := p.queues[0].Get()
		require.False(t, shutdown)
		assert.Equal(t, reset, msg.reset)
		p.queues[0].Done(msg)
	}
}

func TestConsumerSubscriberAttachInvalidatesRetainedState(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Concurrency = 1
	p, err := NewConsumerPool(cfg, &sourceEndpointAdapter{}, &recordingConsumer{})
	require.NoError(t, err)
	t.Cleanup(func() { p.Shutdown(t.Context()) })
	sm := NewSubscriberManager(p)
	// A bound socket waits without producing connection errors.
	require.NoError(t, sm.EnsureSubscriber(t.Context(), "pod", "serving:8000", "tcp://127.0.0.1:0", "", "", false))
	require.Equal(t, 1, p.queues[0].Len())
	msg, shutdown := p.queues[0].Get()
	require.False(t, shutdown)
	assert.True(t, msg.reset)
	assert.Equal(t, "serving:8000", msg.SourceEndpoint)
	p.queues[0].Done(msg)
	sm.RemoveSubscriber(t.Context(), "pod")
}

func TestConsumerSubscriberRetirementDoesNotWaitForSocketClose(t *testing.T) {
	for _, replace := range []bool{false, true} {
		name := "remove"
		if replace {
			name = "replace"
		}
		t.Run(name, func(t *testing.T) {
			cfg := DefaultConfig()
			cfg.Concurrency = 1
			p, err := NewConsumerPool(cfg, &sourceEndpointAdapter{}, &recordingConsumer{})
			require.NoError(t, err)
			t.Cleanup(func() { p.Shutdown(t.Context()) })
			sm := NewSubscriberManager(p)
			t.Cleanup(func() { sm.Shutdown(t.Context()) })
			done := make(chan struct{})
			t.Cleanup(func() { close(done) })
			old := newZMQSubscriber(p, "pod", "serving:8000", "old", "", "", true)
			sm.subscribers["pod"] = &subscriberEntry{
				releaseMetrics: metrics.RetainSubscriberMetrics("pod").Release,
				subscriber:     old, endpoint: "old", sourceEndpoint: "serving:8000",
				done: done, cancel: func() {},
			}
			old.addTask(t.Context(), "topic", 1, []byte{1})
			completed := make(chan error, 1)
			go func() {
				if replace {
					// A bound socket waits without generating reconnect resets.
					completed <- sm.EnsureSubscriber(t.Context(), "pod", "serving:8000", "tcp://127.0.0.1:0", "", "", false)
				} else {
					sm.RemoveSubscriber(t.Context(), "pod")
					completed <- nil
				}
			}()
			select {
			case err := <-completed:
				require.NoError(t, err)
			case <-time.After(time.Second):
				t.Fatal("endpoint reconciliation waited for the retired socket to close")
			}
			// Late events and reconnect resets from the retired subscriber must
			// not alter residency after its removal or replacement.
			old.addTask(t.Context(), "topic", 2, []byte{2})
			old.resetForSource("topic")
			want := []bool{false, true}
			if replace {
				sm.subscribers["pod"].subscriber.addTask(t.Context(), "topic", 3, []byte{3})
				want = append(want, true, false)
			}
			require.Equal(t, len(want), p.queues[0].Len())
			for _, reset := range want {
				msg, shutdown := p.queues[0].Get()
				require.False(t, shutdown)
				assert.Equal(t, reset, msg.reset)
				assert.Equal(t, "serving:8000", msg.SourceEndpoint)
				if !reset {
					assert.NotEqual(t, uint64(2), msg.Sequence)
				}
				p.queues[0].Done(msg)
			}
		})
	}
}

func TestIndexConsumerPreservesDecodedBatch(t *testing.T) {
	p, _, _ := newTestPool(t, 16)
	defer p.Shutdown(t.Context())
	group := 0
	source := EventSource{Endpoint: "serving:8000", ModelName: "model"}
	stored := &BlockStoredEvent{BlockHashes: []uint64{10}, Tokens: makeTokens(16), BlockSize: 16, GroupIdx: &group, KVCacheSpecKind: KVCacheSpecKindFullAttention}
	require.NoError(t, p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{stored}}))
	inferred := &BlockStoredEvent{BlockHashes: []uint64{20}, Tokens: makeTokens(16), BlockSize: 16, GroupIdx: &group}
	require.NoError(t, p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{inferred}}))
	require.Empty(t, inferred.KVCacheSpecKind, "inference must remain private to the index consumer")
	require.NoError(t, p.Reset(t.Context(), source))
	_, found := p.GroupCatalog().Get(source.Endpoint, 0)
	require.True(t, found, "stream recovery preserves learned group formats")
	source.Retired = true
	require.NoError(t, p.Reset(t.Context(), source))
	_, found = p.GroupCatalog().Get(source.Endpoint, 0)
	require.False(t, found, "endpoint retirement discards learned formats")
}

const removalTestModel = "model"

// newRedisIndexConsumer returns an index consumer over a miniredis server.
func newRedisIndexConsumer(t *testing.T) (*Pool, *miniredis.Miniredis) {
	t.Helper()
	server := miniredis.RunT(t)
	index, err := kvblock.NewRedisIndex(&kvblock.RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)
	tokens, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"})
	require.NoError(t, err)
	return NewIndexConsumer(index, tokens), server
}

// refuseRemovals makes the server refuse HDEL the way a primary that cannot persist does.
// Stores still succeed, so a test can tell a skipped event from a refused one.
func refuseRemovals(server *miniredis.Miniredis) {
	server.Server().SetPreHook(func(peer *miniredisserver.Peer, command string, _ ...string) bool {
		if command != "HDEL" {
			return false
		}
		peer.WriteError("MISCONF Errors writing to the AOF file")
		return true
	})
}

func storedBlock(hash uint64, firstToken uint32) *BlockStoredEvent {
	tokens := make([]uint32, 16)
	for i := range tokens {
		tokens[i] = firstToken + uint32(i) //#nosec G115 -- test data, i is small
	}
	return &BlockStoredEvent{BlockHashes: []uint64{hash}, Tokens: tokens, BlockSize: 16}
}

// residentBlock takes a TestingT so a polling goroutine can fail its own collector.
func residentBlock(t require.TestingT, p *Pool, endpoint string, hash uint64) bool {
	ctx := context.Background()
	key, err := p.index.GetRequestKey(ctx, ModelEngineKey(removalTestModel, hash))
	if err != nil {
		return false
	}
	hits, err := p.index.Lookup(ctx, []kvblock.BlockHash{key}, nil)
	require.NoError(t, err)
	return slices.ContainsFunc(hits[key], func(e kvblock.PodEntry) bool { return e.PodIdentifier == endpoint })
}

func TestIndexConsumerReportsFailedRemovals(t *testing.T) {
	for name, removal := range map[string]GenericEvent{
		"block_removed":      &BlockRemovedEvent{BlockHashes: []uint64{100}},
		"all_blocks_cleared": &AllBlocksClearedEvent{},
		"tier_cleared":       &AllBlocksClearedEvent{DeviceTier: defaultEventSourceDeviceTier},
	} {
		t.Run(name, func(t *testing.T) {
			p, server := newRedisIndexConsumer(t)
			source := EventSource{Endpoint: "serving:8000", ModelName: removalTestModel}
			require.NoError(t, p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{storedBlock(100, 1)}}))
			refuseRemovals(server)

			err := p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{removal, storedBlock(200, 1000)}})
			require.ErrorIs(t, err, ErrIndexWrite)
			require.True(t, redis.HasErrorPrefix(err, "MISCONF"), "the Redis error stays matchable, got %v", err)
			require.True(t, residentBlock(t, p, source.Endpoint, 100))
			require.True(t, residentBlock(t, p, source.Endpoint, 200), "events after a failed removal are still applied")
		})
	}
}

// A clear sends the queued removals of earlier events first, and it can succeed
// where they were refused.
func TestIndexConsumerReportsRemovalRefusedBeforeClear(t *testing.T) {
	p, server := newRedisIndexConsumer(t)
	source := EventSource{Endpoint: "serving:8000", ModelName: removalTestModel}
	require.NoError(t, p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{storedBlock(100, 1)}}))
	var refused atomic.Bool
	server.Server().SetPreHook(func(peer *miniredisserver.Peer, command string, _ ...string) bool {
		if command != "HDEL" || !refused.CompareAndSwap(false, true) {
			return false
		}
		peer.WriteError("MISCONF Errors writing to the AOF file")
		return true
	})

	err := p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{
		&BlockRemovedEvent{BlockHashes: []uint64{100}}, &AllBlocksClearedEvent{DeviceTier: "cpu"},
	}})
	require.True(t, refused.Load())
	require.ErrorIs(t, err, ErrIndexWrite)
	require.True(t, residentBlock(t, p, source.Endpoint, 100), "clearing another tier leaves the block")
}

func TestIndexConsumerRemovalOfUnknownBlockIsNoError(t *testing.T) {
	p, _ := newRedisIndexConsumer(t)
	source := EventSource{Endpoint: "serving:8000", ModelName: removalTestModel}
	require.NoError(t, p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{
		&BlockRemovedEvent{BlockHashes: []uint64{100}}, &AllBlocksClearedEvent{},
	}}))
}

// Shutdown cancels the worker context.
// The error stays distinguishable, and the reset that follows cannot clear a shared index.
func TestIndexConsumerCancelledContextRemovesNothing(t *testing.T) {
	p, _ := newRedisIndexConsumer(t)
	source := EventSource{Endpoint: "serving:8000", ModelName: removalTestModel}
	require.NoError(t, p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{storedBlock(100, 1)}}))
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	require.ErrorIs(t, p.ProcessEvents(ctx, source, EventBatch{Events: []GenericEvent{
		&BlockRemovedEvent{BlockHashes: []uint64{100}},
	}}), context.Canceled)
	require.ErrorIs(t, p.Reset(ctx, source), context.Canceled)
	require.True(t, residentBlock(t, p, source.Endpoint, 100))
}

// failingRemovalIndex returns a distinct error per removal call.
type failingRemovalIndex struct {
	kvblock.Index
	evictErrs map[kvblock.KeyType]error
	clearErr  error
}

func (i *failingRemovalIndex) Evict(ctx context.Context, keyType kvblock.KeyType, keys []kvblock.BlockHash, entries []kvblock.PodEntry) error {
	if err := i.evictErrs[keyType]; err != nil {
		return err
	}
	return i.Index.Evict(ctx, keyType, keys, entries)
}

func (i *failingRemovalIndex) Clear(ctx context.Context, podIdentifier string, deviceTiers ...string) error {
	if i.clearErr != nil {
		return i.clearErr
	}
	return i.Index.Clear(ctx, podIdentifier, deviceTiers...)
}

func TestIndexConsumerJoinsRemovalErrors(t *testing.T) {
	errEngine, errRequest, errClear := errors.New("engine keys"), errors.New("request keys"), errors.New("clear")
	tests := []struct {
		name       string
		engine     error
		request    error
		clear      error
		wantErrors []error
	}{
		{name: "engine_keys", engine: errEngine, wantErrors: []error{errEngine}},
		{name: "dependent_request_keys", request: errRequest, wantErrors: []error{errRequest}},
		{name: "clear", clear: errClear, wantErrors: []error{errClear}},
		{name: "all", engine: errEngine, request: errRequest, clear: errClear, wantErrors: []error{errEngine, errRequest, errClear}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p, idx, _ := newTestPool(t, 16)
			defer p.Shutdown(t.Context())
			source := EventSource{Endpoint: "pod-a", ModelName: anchorTestModel}
			conversation := makeTokens(180)
			// The second store completes a canonical block over tokens of the first,
			// so removing the first evicts a dependent request key.
			require.NoError(t, p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{
				radixNodeStore(conversation, 0, 100, 1, trunkHashBase),
				radixNodeStore(conversation, 100, 180, 1, trunkHashBase),
			}}))
			p.index = &failingRemovalIndex{
				Index: idx, clearErr: tt.clear,
				evictErrs: map[kvblock.KeyType]error{kvblock.EngineKey: tt.engine, kvblock.RequestKey: tt.request},
			}
			err := p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{
				radixNodeRemove(98, 99), &AllBlocksClearedEvent{},
			}})
			for _, want := range tt.wantErrors {
				require.ErrorIs(t, err, want)
			}
		})
	}
}

func TestIndexConsumerResetReportsFailedClear(t *testing.T) {
	p, server := newRedisIndexConsumer(t)
	group := 0
	source := EventSource{Endpoint: "serving:8000", ModelName: removalTestModel, Retired: true}
	stored := storedBlock(100, 1)
	stored.GroupIdx, stored.KVCacheSpecKind = &group, KVCacheSpecKindFullAttention
	require.NoError(t, p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{stored, stored, stored}}))
	// Three stores of one block make the dedup filter hold back the first two removals.
	scope := blockScope{
		podIdentifier: source.Endpoint, deviceTier: defaultEventSourceDeviceTier,
		groupIdx: groupIdxOrNoGroup(stored.GroupIdx), dataParallelRank: noDataParallelRank,
	}
	forwarded, _ := p.dedup.filterRemove(scope, []uint64{100}, false)
	require.Empty(t, forwarded)
	refuseRemovals(server)

	err := p.Reset(t.Context(), source)
	require.True(t, redis.HasErrorPrefix(err, "MISCONF"), "got %v", err)
	_, found := p.GroupCatalog().Get(source.Endpoint, 0)
	require.False(t, found, "a failed clear still discards learned formats")
	forwarded, _ = p.dedup.filterRemove(scope, []uint64{100}, false)
	require.Equal(t, []uint64{100}, forwarded, "a failed clear still discards the dedup references")
}

func TestIndexConsumerResetClearsAnchorsAfterFailedClear(t *testing.T) {
	p, idx, _ := newTestPool(t, 16)
	defer p.Shutdown(t.Context())
	source := EventSource{Endpoint: "pod-a", ModelName: anchorTestModel}
	conversation := makeTokens(180)
	require.NoError(t, p.ProcessEvents(t.Context(), source, EventBatch{Events: []GenericEvent{
		radixNodeStore(conversation, 0, 100, 1, trunkHashBase),
	}}))
	require.True(t, p.anchors.hasPod(source.Endpoint))
	errClear := errors.New("clear")
	p.index = &failingRemovalIndex{Index: idx, clearErr: errClear}
	require.ErrorIs(t, p.Reset(t.Context(), source), errClear)
	require.False(t, p.anchors.hasPod(source.Endpoint))
}

// A failed removal leaves the index behind the batch, so neither its age nor its lag is reported.
func TestFailedRemovalRecordsNoFreshness(t *testing.T) {
	const endpoint, subscriber = "serving:8000", "ns/failed-removal"
	t.Cleanup(func() { metrics.CleanupSubscriber(subscriber) })
	lagCount := func(t *testing.T) uint64 {
		observer, err := metrics.EventsProcessingLag.GetMetricWithLabelValues(EngineTypeVLLM, subscriber)
		require.NoError(t, err)
		var m dto.Metric
		require.NoError(t, observer.(prometheus.Metric).Write(&m))
		return m.GetHistogram().GetSampleCount()
	}
	for name, tt := range map[string]struct {
		refuse    bool
		wantKnown int
	}{"applied": {wantKnown: 1}, "refused": {refuse: true}} {
		t.Run(name, func(t *testing.T) {
			consumer, server := newRedisIndexConsumer(t)
			require.NoError(t, consumer.ProcessEvents(t.Context(), EventSource{Endpoint: endpoint, ModelName: removalTestModel},
				EventBatch{Events: []GenericEvent{storedBlock(100, 1)}}))
			if tt.refuse {
				refuseRemovals(server)
			}
			batch := EventBatch{
				Timestamp: float64(time.Now().Add(-time.Second).UnixNano()) / 1e9,
				Events:    []GenericEvent{&BlockRemovedEvent{BlockHashes: []uint64{100}}},
			}

			freshness := kvcache.NewEventFreshness(0)
			consumer.SetEventFreshness(freshness)
			err := consumer.ProcessEvents(t.Context(), EventSource{Endpoint: endpoint, ModelName: removalTestModel}, batch)
			require.Equal(t, tt.refuse, err != nil)
			require.Equal(t, tt.wantKnown, freshness.Observe(sets.New(endpoint)).Known)

			// An unknown block removes nothing, so the standalone pool gets its own store first.
			p, err := NewPool(DefaultConfig(), consumer.index, consumer.tokenProcessor, &fixedBatchAdapter{batches: map[byte]EventBatch{
				1: {Events: []GenericEvent{storedBlock(100, 1)}}, 2: batch,
			}})
			require.NoError(t, err)
			freshness = kvcache.NewEventFreshness(0)
			p.SetEventFreshness(freshness)
			before := lagCount(t)
			for _, payload := range []byte{1, 2} {
				p.processRawMessage(t.Context(), &RawMessage{Payload: []byte{payload}, SourceEndpoint: endpoint, PodIdentifier: subscriber})
			}
			require.Equal(t, tt.wantKnown, freshness.Observe(sets.New(endpoint)).Known)
			require.Equal(t, before+uint64(tt.wantKnown), lagCount(t)) //#nosec G115 -- wantKnown is 0 or 1
		})
	}
}

func TestConsumerPoolLogsFailedReset(t *testing.T) {
	consumer := &recordingConsumer{err: errors.New("batch refused"), resetErr: errors.New("reset refused")}
	p, err := NewConsumerPool(DefaultConfig(), &fixedBatchAdapter{}, consumer)
	require.NoError(t, err)
	var lines []string
	ctx := log.IntoContext(t.Context(), funcr.New(func(_, args string) { lines = append(lines, args) }, funcr.Options{}))
	p.processRawMessage(ctx, &RawMessage{Payload: []byte{1}, SourceEndpoint: "serving:8000"})
	require.Equal(t, []string{"batch", "reset:serving:8000"}, consumer.operations)
	logged := strings.Join(lines, "\n")
	require.Contains(t, logged, "batch refused")
	require.Contains(t, logged, "reset refused")
}

func TestIndexConsumerReportsFailedWindowIndexClear(t *testing.T) {
	for name, tier := range map[string]string{"pod": "", "tier": defaultEventSourceDeviceTier} {
		t.Run(name, func(t *testing.T) {
			p, idx, _ := newTestPool(t, 16)
			defer p.Shutdown(t.Context())
			errClear, errWindow := errors.New("clear"), errors.New("window clear")
			p.windowIndex = &failingRemovalIndex{Index: idx, clearErr: errWindow}
			err := p.ProcessEvents(t.Context(), EventSource{Endpoint: "pod-a", ModelName: removalTestModel},
				EventBatch{Events: []GenericEvent{&AllBlocksClearedEvent{DeviceTier: tier}}})
			require.ErrorIs(t, err, errWindow)
			require.ErrorIs(t, err, ErrIndexWrite)

			p.index = &failingRemovalIndex{Index: idx, clearErr: errClear}
			err = p.ProcessEvents(t.Context(), EventSource{Endpoint: "pod-a", ModelName: removalTestModel},
				EventBatch{Events: []GenericEvent{&AllBlocksClearedEvent{DeviceTier: tier}}})
			require.ErrorIs(t, err, errClear)
			require.ErrorIs(t, err, errWindow)
		})
	}
}

func TestIndexConsumerResetReportsFailedWindowIndexClear(t *testing.T) {
	p, idx, _ := newTestPool(t, 16)
	defer p.Shutdown(t.Context())
	errClear, errWindow := errors.New("clear"), errors.New("window clear")
	source := EventSource{Endpoint: "pod-a", ModelName: removalTestModel}
	p.windowIndex = &failingRemovalIndex{Index: idx, clearErr: errWindow}
	require.ErrorIs(t, p.Reset(t.Context(), source), errWindow)

	p.index = &failingRemovalIndex{Index: idx, clearErr: errClear}
	err := p.Reset(t.Context(), source)
	require.ErrorIs(t, err, errClear)
	require.ErrorIs(t, err, errWindow)
}

type fixedBatchAdapter struct {
	sourceEndpointAdapter
	batches map[byte]EventBatch
}

func (a *fixedBatchAdapter) ParseMessage(msg *RawMessage) (string, string, EventBatch, error) {
	return msg.SourceEndpoint, removalTestModel, a.batches[msg.Payload[0]], nil
}

// A pool that owns its index has no caller to return a removal error to, so it
// logs the error once and keeps processing the endpoint's queue.
func TestStandalonePoolContinuesAfterFailedRemovals(t *testing.T) {
	consumer, server := newRedisIndexConsumer(t)
	cfg := DefaultConfig()
	cfg.Concurrency = 1
	p, err := NewPool(cfg, consumer.index, consumer.tokenProcessor, &fixedBatchAdapter{batches: map[byte]EventBatch{
		1: {Events: []GenericEvent{storedBlock(100, 1)}},
		2: {Events: []GenericEvent{&BlockRemovedEvent{BlockHashes: []uint64{100}}}},
		3: {Events: []GenericEvent{storedBlock(200, 1000)}},
	}})
	require.NoError(t, err)
	const endpoint = "serving:8000"
	p.processRawMessage(t.Context(), &RawMessage{Payload: []byte{1}, SourceEndpoint: endpoint})
	refuseRemovals(server)

	refused := make(chan string, 16)
	ctx := log.IntoContext(t.Context(), funcr.New(func(_, args string) {
		if strings.Contains(args, "MISCONF") {
			refused <- args
		}
	}, funcr.Options{}))
	for _, msg := range []*RawMessage{{Payload: []byte{2}}, {reset: true}, {Payload: []byte{3}}} {
		msg.SourceEndpoint = endpoint
		p.AddTask(msg)
	}
	p.Start(ctx)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		require.True(c, residentBlock(c, p, endpoint, 200))
	}, 5*time.Second, time.Millisecond)
	p.Shutdown(t.Context())
	close(refused)
	counts := map[string]int{}
	for line := range refused {
		require.Contains(t, line, endpoint)
		for _, msg := range []string{"Failed to write KV block events to index", "Failed to clear pod from index"} {
			if strings.Contains(line, msg) {
				counts[msg]++
			}
		}
	}
	require.Equal(t, map[string]int{"Failed to write KV block events to index": 1, "Failed to clear pod from index": 1}, counts)
}
