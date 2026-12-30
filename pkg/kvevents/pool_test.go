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

package kvevents //nolint:testpackage // tests use unexported processEventBatch

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-logr/logr/funcr"
	zmq4 "github.com/go-zeromq/zmq4"
	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// newTestPool creates a Pool with real InMemoryIndex and
// ChunkedTokenDatabase. blockSize (blockSizeTokens) is the canonical block size used by the
// TokenProcessor; engine block sizes are derived per-event from the ratio of
// tokens to engine keys.
func newTestPool(t *testing.T, blockSize int) (
	*Pool, kvblock.Index, kvblock.TokenProcessor,
) {
	t.Helper()

	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)

	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: blockSize,
		HashSeed:        "test",
	})
	require.NoError(t, err)

	cfg := DefaultConfig()
	pool, err := NewPool(cfg, idx, tp, nil)
	require.NoError(t, err)
	return pool, idx, tp
}

// A bound global socket takes the pod identity from the topic, so NewPool
// refuses to bind it where other hosts can reach it unless the config opts in.
func TestNewPoolRejectsNonLocalGlobalSocket(t *testing.T) {
	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"})
	require.NoError(t, err)

	tests := []struct {
		endpoint string
		allow    bool
		wantErr  bool
	}{
		{endpoint: "", wantErr: false},
		{endpoint: "tcp://127.0.0.1:5557", wantErr: false},
		{endpoint: "tcp://localhost:5557", wantErr: false},
		{endpoint: "tcp://[::1]:5557", wantErr: false},
		{endpoint: "ipc:///tmp/kv-events", wantErr: false},
		{endpoint: "inproc://kv-events", wantErr: false},
		{endpoint: "tcp://0.0.0.0:5557", wantErr: true},
		{endpoint: "tcp://*:5557", wantErr: true},
		{endpoint: "tcp://:5557", wantErr: true},
		{endpoint: "tcp://[::]:5557", wantErr: true},
		{endpoint: "tcp://10.0.0.5:5557", wantErr: true},
		{endpoint: "tcp://epp.ns.svc:5557", wantErr: true},
		{endpoint: "tcp://5557", wantErr: true},
		{endpoint: "tcp://0.0.0.0:5557", allow: true, wantErr: false},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprintf("%s allow=%t", tt.endpoint, tt.allow), func(t *testing.T) {
			cfg := DefaultConfig()
			cfg.ZMQEndpoint = tt.endpoint
			cfg.AllowUntrustedPublishers = tt.allow
			_, err := NewPool(cfg, idx, tp, nil)
			if tt.wantErr {
				require.ErrorContains(t, err, "allowUntrustedPublishers")
				return
			}
			require.NoError(t, err)
		})
	}
}

type recordingIndex struct {
	kvblock.Index
	getRequestKeyCalls  int
	getRequestKeysCalls int
	evictCalls          int
}

func (i *recordingIndex) GetRequestKeys(ctx context.Context, engineKeys []kvblock.BlockHash) ([][]kvblock.BlockHash, error) {
	i.getRequestKeysCalls++
	return i.Index.GetRequestKeys(ctx, engineKeys)
}

func (i *recordingIndex) GetRequestKey(ctx context.Context, engineKey kvblock.BlockHash) (kvblock.BlockHash, error) {
	i.getRequestKeyCalls++
	return i.Index.GetRequestKey(ctx, engineKey)
}

func (i *recordingIndex) Evict(
	ctx context.Context,
	keyType kvblock.KeyType,
	keys []kvblock.BlockHash,
	entries []kvblock.PodEntry,
) error {
	i.evictCalls++
	return i.Index.Evict(ctx, keyType, keys, entries)
}

// makeTokens creates a token slice [1, 2, ..., n].
func makeTokens(n int) []uint32 {
	tokens := make([]uint32, n)
	for i := range tokens {
		tokens[i] = uint32(i + 1) //#nosec G115 -- test data, i is small
	}
	return tokens
}

// makeEngineKeys creates engine key slice [base, base+1, ..., base+n-1].
func makeEngineKeys(n int, base uint64) []uint64 {
	keys := make([]uint64, n)
	for i := range keys {
		keys[i] = base + uint64(i) //#nosec G115 -- test data, i is small
	}
	return keys
}

func TestBigramStoreValidationAndFormatLifecycle(t *testing.T) {
	lookahead := uint32(33)
	for _, tc := range []struct {
		blockSize  int
		hashes     []uint64
		wantReason string
	}{
		{blockSize: 0, hashes: []uint64{100}, wantReason: "invalid_block_size"},
		{blockSize: 2, hashes: []uint64{100, 101}, wantReason: "non_dense_block_span"},
		{blockSize: 2, hashes: []uint64{100}},
	} {
		event := &BlockStoredEvent{
			Tokens: []uint32{11, 22}, LookaheadToken: &lookahead,
			BlockSize: tc.blockSize, BlockHashes: tc.hashes,
		}
		ok, reason := blockStoredEventDigestible(event, event.KVCacheSpecKind, 1, false)
		require.Equal(t, tc.wantReason == "", ok)
		require.Equal(t, tc.wantReason, reason)
	}
	pool, _, _ := newTestPool(t, 1)
	pool.processEventBatch(t.Context(), &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
		Tokens: []uint32{11, 22}, LookaheadToken: &lookahead,
		BlockSize: 2, BlockHashes: []uint64{100},
	}}}, "pod", "model")
	format, ok := pool.CacheFormats().Get("pod")
	require.True(t, ok)
	require.Equal(t, kvblock.CacheFormat{Bigram: true, BlockSize: 2}, format)
	pool.clearPod(t.Context(), "pod", false)
	_, ok = pool.CacheFormats().Get("pod")
	require.True(t, ok)
	pool.clearPod(t.Context(), "pod", true)
	_, ok = pool.CacheFormats().Get("pod")
	require.False(t, ok)
}

type sourceEndpointAdapter struct{}

func (a *sourceEndpointAdapter) ParseMessage(msg *RawMessage) (string, string, EventBatch, error) {
	return "10.0.0.1:8000", "test-model", EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: []uint64{uint64(msg.Payload[0])},
				Tokens:      makeTokens(16),
			},
		},
	}, nil
}

func (a *sourceEndpointAdapter) ShardingKey(*RawMessage) string {
	return "10.0.0.1:8000"
}

func TestProcessRawMessage_UsesSubscriberSourceEndpoint(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tokenProcessor := newTestPool(t, 16)
	pool.adapter = &sourceEndpointAdapter{}

	for i, sourceEndpoint := range []string{"10.0.0.1:8000", "10.0.0.1:8003"} {
		pool.processRawMessage(ctx, &RawMessage{
			Topic:          "kv@10.0.0.1:8000@test-model",
			Payload:        []byte{byte(i + 1)},
			SourceEndpoint: sourceEndpoint,
		})
	}

	keys, err := tokenProcessor.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, makeTokens(16), "test-model", nil)
	require.NoError(t, err)
	require.Len(t, keys, 1)

	result, err := idx.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	require.Len(t, result[keys[0]], 2)

	got := []string{
		result[keys[0]][0].PodIdentifier,
		result[keys[0]][1].PodIdentifier,
	}
	assert.ElementsMatch(t, []string{"10.0.0.1:8000", "10.0.0.1:8003"}, got)
}

func TestSubscriberManager_RemoveSubscriberResetsQueuedPodState(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tokenProcessor := newTestPool(t, 16)
	pool.adapter = &sourceEndpointAdapter{}
	pool.concurrency = 1
	defer pool.Shutdown(ctx)

	const (
		podIdentifier  = "ns/pod-1"
		sourceEndpoint = "10.0.0.1:8000"
	)
	done := make(chan struct{})
	subscriber := newZMQSubscriber(pool, podIdentifier, sourceEndpoint, "", "", "kv@", false)

	manager := NewSubscriberManager(pool)
	manager.subscribers[podIdentifier] = &subscriberEntry{
		releaseMetrics: metrics.RetainSubscriberMetrics(podIdentifier).Release,
		subscriber:     subscriber,
		cancel:         func() {},
		sourceEndpoint: sourceEndpoint,
		done:           done,
	}
	// Learn group metadata keyed by the source endpoint, which is the pod
	// identifier the retire reset clears.
	groupIdx := 0
	pool.processEventBatch(ctx, &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				GroupIdx:        &groupIdx,
				KVCacheSpecKind: KVCacheSpecKindFullAttention,
				BlockSize:       16,
			},
		},
	}, sourceEndpoint, "test-model")
	subscriber.addTask(ctx, "kv@10.0.0.1:8000@test-model", 1, []byte{1})

	removed := make(chan struct{})
	go func() {
		manager.RemoveSubscriber(ctx, podIdentifier)
		close(removed)
	}()

	select {
	case <-removed:
	case <-time.After(time.Second):
		t.Fatal("endpoint reconciliation waited for the subscriber socket to close")
	}
	// A message arriving from the closing socket after retirement must be dropped.
	subscriber.addTask(ctx, "kv@10.0.0.1:8000@test-model", 2, []byte{2})
	close(done)

	require.Equal(t, 2, pool.queues[0].Len())
	for _, wantReset := range []bool{false, true} {
		msg, shutdown := pool.queues[0].Get()
		require.False(t, shutdown)
		assert.Equal(t, wantReset, msg.reset)
		if !wantReset {
			assert.Equal(t, uint64(1), msg.Sequence)
		}
		pool.processRawMessage(ctx, msg)
		pool.queues[0].Done(msg)
	}

	keys, err := tokenProcessor.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, makeTokens(16), "test-model", nil)
	require.NoError(t, err)
	require.Len(t, keys, 1)
	pool.dedup.mu.Lock()
	_, tracked := pool.dedup.refs[sourceEndpoint]
	pool.dedup.mu.Unlock()
	assert.False(t, tracked)
	_, cataloged := pool.GroupCatalog().Get(sourceEndpoint, kvblock.GroupID(0))
	assert.False(t, cataloged, "retire reset must drop learned group metadata")
	result, err := idx.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	assert.Empty(t, result[keys[0]])
}

func TestSubscriberManager_RemoveSubscriberKeepsSharedSourceUntilLastSubscriber(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)
	pool.adapter = &sourceEndpointAdapter{}
	pool.concurrency = 1
	defer pool.Shutdown(ctx)

	const sourceEndpoint = "10.0.0.1:8000"
	manager := NewSubscriberManager(pool)
	dones := []chan struct{}{make(chan struct{}), make(chan struct{})}
	subscribers := []*zmqSubscriber{
		newZMQSubscriber(pool, "ns/pod-rank-0", sourceEndpoint, "", "", "kv@", false),
		newZMQSubscriber(pool, "ns/pod-rank-1", sourceEndpoint, "", "", "kv@", false),
	}
	for i, podIdentifier := range []string{"ns/pod-rank-0", "ns/pod-rank-1"} {
		manager.subscribers[podIdentifier] = &subscriberEntry{
			releaseMetrics: metrics.RetainSubscriberMetrics(podIdentifier).Release,
			subscriber:     subscribers[i],
			cancel:         func() {},
			sourceEndpoint: sourceEndpoint,
			done:           dones[i],
		}
	}

	subscribers[0].addTask(ctx, "kv@", 1, []byte{1})
	manager.RemoveSubscriber(ctx, "ns/pod-rank-0")
	subscribers[0].addTask(ctx, "kv@", 2, []byte{2}) // retired: dropped
	subscribers[1].addTask(ctx, "kv@", 3, []byte{3}) // shared source: retained
	require.Equal(t, 2, pool.queues[0].Len(), "removing one rank must not reset a source still in use")

	manager.RemoveSubscriber(ctx, "ns/pod-rank-1")
	require.Equal(t, 3, pool.queues[0].Len(), "removing the last rank must queue one source reset")
	for _, want := range []struct {
		reset    bool
		sequence uint64
	}{{false, 1}, {false, 3}, {true, 0}} {
		msg, shutdown := pool.queues[0].Get()
		require.False(t, shutdown)
		assert.Equal(t, want.reset, msg.reset)
		assert.Equal(t, want.sequence, msg.Sequence)
		pool.queues[0].Done(msg)
	}
	for _, done := range dones {
		close(done)
	}
}

func TestZMQSubscriber_RetireDropsMessagesWithoutSourceEndpoint(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)
	pool.adapter = &sourceEndpointAdapter{}
	pool.concurrency = 1
	defer pool.Shutdown(ctx)

	subscriber := newZMQSubscriber(pool, "local-subscriber", "", "", "", "kv@", false)
	subscriber.addTask(ctx, "kv@10.0.0.1:8000@test-model", 1, []byte{1})
	subscriber.retire(false)
	subscriber.addTask(ctx, "kv@10.0.0.1:8000@test-model", 2, []byte{2})

	require.Equal(t, 1, pool.queues[0].Len())
	msg, shutdown := pool.queues[0].Get()
	require.False(t, shutdown)
	assert.Equal(t, uint64(1), msg.Sequence)
	pool.queues[0].Done(msg)
}

func TestProcessRawMessage_FallsBackToTopicEndpoint(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tokenProcessor := newTestPool(t, 16)
	pool.adapter = &sourceEndpointAdapter{}

	pool.processRawMessage(ctx, &RawMessage{
		Topic:   "kv@10.0.0.1:8000@test-model",
		Payload: []byte{1},
	})

	keys, err := tokenProcessor.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, makeTokens(16), "test-model", nil)
	require.NoError(t, err)
	require.Len(t, keys, 1)

	result, err := idx.Lookup(ctx, keys, nil)
	require.NoError(t, err)
	require.Len(t, result[keys[0]], 1)
	assert.Equal(t, "10.0.0.1:8000", result[keys[0]][0].PodIdentifier)
}

// topicPodAdapter returns the pod and model of a "kv@<pod>@<model>" topic and
// stores one block, keyed by the payload's first byte, per message.
type topicPodAdapter struct{}

func (topicPodAdapter) ParseMessage(msg *RawMessage) (string, string, EventBatch, error) {
	parts := strings.SplitN(msg.Topic, "@", 3)
	return parts[1], parts[2], EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: []uint64{uint64(msg.Payload[0])},
				Tokens:      makeTokens(16),
			},
		},
	}, nil
}

func (topicPodAdapter) ShardingKey(*RawMessage) string {
	return ""
}

func TestProcessRawMessage_DropsTopicNamingAnotherPod(t *testing.T) {
	for _, tc := range []struct {
		name, topicPod, source, wantPod string
	}{
		{"same endpoint", "10.0.0.1:8000", "10.0.0.1:8000", "10.0.0.1:8000"},
		{"data-parallel rank on its own port", "10.0.0.1:8000", "10.0.0.1:8003", "10.0.0.1:8003"},
		{"host without port", "10.0.0.1", "10.0.0.1:8000", "10.0.0.1:8000"},
		{"no pod", "", "10.0.0.1:8000", "10.0.0.1:8000"},
		{"IPv6 rank on its own port", "fd00::1:8000", "fd00::1:8001", "fd00::1:8001"},
		{"IPv6 host without port", "fd00::1", "fd00::1:8000", "fd00::1:8000"},
		{"IPv6 host without port ending in groups", "fd00::1:2", "fd00::1:2:8000", "fd00::1:2:8000"},
		{"bracketed IPv6", "[fd00::1]:8000", "fd00::1:8000", "fd00::1:8000"},
		{"bracketed IPv6 without port", "[fd00::1]", "fd00::1:8000", "fd00::1:8000"},
		{"IPv6 written another way", "fd00:0:0::1:8000", "fd00::1:8000", "fd00::1:8000"},
		{"pod name", "vllm-0", "10.0.0.1:8000", "10.0.0.1:8000"},
		{"pod name with port", "vllm-0:8000", "10.0.0.1:8000", "10.0.0.1:8000"},
		{"dialed by name", "10.0.0.2:8000", "vllm-0.vllm:8000", "vllm-0.vllm:8000"},
		{"bound socket", "10.0.0.2:8000", "", "10.0.0.2:8000"},
		{"another pod", "10.0.0.2:8000", "10.0.0.1:8000", ""},
		{"another pod without port", "10.0.0.2", "10.0.0.1:8000", ""},
		{"another IPv6 pod", "fd00::2:8000", "fd00::1:8000", ""},
		{"another IPv6 host without port", "fd00::2", "fd00::1:8000", ""},
		{"another IPv6 host without port ending in groups", "fd00::2:3", "fd00::1:2:8000", ""},
		{"bracketed IPv6 of another pod", "[fd00::2]:8000", "fd00::1:8000", ""},
		{"bracketed IPv6 of another pod without port", "[fd00::2]", "fd00::1:8000", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			pool, idx, tokenProcessor := newTestPool(t, 16)
			pool.adapter = topicPodAdapter{}
			const subscriber = "default/pod-a"
			t.Cleanup(func() { metrics.CleanupSubscriber(subscriber) })
			dropped := counterVecValue(t, metrics.EventsDropped, subscriber, "topic_pod_mismatch")

			pool.processRawMessage(ctx, &RawMessage{
				Topic:          "kv@" + tc.topicPod + "@test-model",
				Payload:        []byte{1},
				SourceEndpoint: tc.source,
				PodIdentifier:  subscriber,
			})

			keys, err := tokenProcessor.TokensToKVBlockKeys(
				kvblock.EmptyBlockHash, makeTokens(16), "test-model", nil)
			require.NoError(t, err)
			result, err := idx.Lookup(ctx, keys, nil)
			require.NoError(t, err)
			if tc.wantPod == "" {
				assert.Empty(t, result[keys[0]])
				assert.Equal(t, dropped+1, counterVecValue(t, metrics.EventsDropped, subscriber, "topic_pod_mismatch"))
				return
			}
			require.Len(t, result[keys[0]], 1)
			assert.Equal(t, tc.wantPod, result[keys[0]][0].PodIdentifier)
			assert.Equal(t, dropped, counterVecValue(t, metrics.EventsDropped, subscriber, "topic_pod_mismatch"))
		})
	}

	// Without a subscriber-bound PodIdentifier the drop is counted under
	// "unknown", as a decode failure is.
	t.Run("no pod identifier", func(t *testing.T) {
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		pool, _, _ := newTestPool(t, 16)
		pool.adapter = topicPodAdapter{}
		dropped := counterVecValue(t, metrics.EventsDropped, "unknown", "topic_pod_mismatch")

		pool.processRawMessage(ctx, &RawMessage{
			Topic:          "kv@10.0.0.2:8000@test-model",
			Payload:        []byte{1},
			SourceEndpoint: "10.0.0.1:8000",
		})

		assert.Equal(t, dropped+1, counterVecValue(t, metrics.EventsDropped, "unknown", "topic_pod_mismatch"))
	})
}

// TestCanonicalWritePath_FallbackLegacy verifies that when BlockSize equals
// the engine block size, the pool takes the 1:1 path: engine keys are passed
// directly to Index.Add with 1:1 mapping.
func TestCanonicalWritePath_FallbackLegacy(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, _ := newTestPool(t, 16) // BlockSize == engine block size -> 1:1 path

	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 500) // 4 keys, engine block size 16

	batch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      tokens,
				ParentHash:  0,
			},
		},
	}
	pool.processEventBatch(ctx, batch, "pod-legacy", "test-model")

	// Verify engine->request mapping exists in the Index (legacy 1:1 path)
	for _, ek := range engineKeys {
		reqKey, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", ek))
		require.NoError(t, err, "engine key %d should be resolvable via index", ek)
		assert.NotEqual(t, kvblock.EmptyBlockHash, reqKey)
	}
}

// TestCanonicalWritePath_ManyToOne verifies the many:1 mapping when engine block size (16)
// is smaller than canonical (64): 4 engine keys map to 1 canonical request key.
func TestCanonicalWritePath_ManyToOne(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64)

	// 128 tokens, 8 engine keys -> engine block size 16
	// canonical block size = 64 -> 2 full canonical keys
	// 4 engine keys per canonical key (many:1)
	tokens := makeTokens(128)
	engineKeys := makeEngineKeys(8, 100)

	batch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      tokens,
				ParentHash:  0,
			},
		},
	}
	pool.processEventBatch(ctx, batch, "pod-a", "test-model")

	// Compute expected canonical keys independently
	canonicalKeys, err := tp.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 2)

	// Verify both canonical keys are in the index with pod-a
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 1, "canonical key should have exactly one pod")
		assert.Equal(t, "pod-a", result[ck][0].PodIdentifier)
	}

	// Only the engine keys that end a canonical block name one: 3 resolves to
	// canonical[0], 7 to canonical[1]; 0-2 and 4-6 end inside one.
	for i, ek := range engineKeys {
		reqKey, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", ek))
		if i%4 != 3 {
			assert.Error(t, err, "engine key %d ends inside canonical key %d", i, i/4)
			continue
		}
		require.NoError(t, err, "engine key %d ends canonical key %d", i, i/4)
		assert.Equal(t, canonicalKeys[i/4], reqKey,
			"engine key %d should resolve to canonical key %d", i, i/4)
	}
}

// TestCanonicalWritePath_ManyToOneTrailingBlock covers a many:1 store that ends
// mid canonical block: 9 engine blocks of 16 tokens against 64-token canonical
// blocks. Only an engine block that ends a canonical block names it; the
// trailing engine block starts past the last covered canonical block and names
// none.
func TestCanonicalWritePath_ManyToOneTrailingBlock(t *testing.T) {
	tokens := makeTokens(144)
	engineKeys := makeEngineKeys(9, 100)
	trailing := engineKeys[8]

	store := func(t *testing.T) (*Pool, kvblock.Index, []kvblock.BlockHash) {
		t.Helper()
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		pool, idx, tp := newTestPool(t, 64)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: engineKeys, Tokens: tokens, BlockSize: 16},
		}}, "pod-a", "test-model")
		canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
		require.NoError(t, err)
		require.Len(t, canonicalKeys, 2)
		return pool, idx, canonicalKeys
	}

	t.Run("engine keys map to the canonical key holding their tokens", func(t *testing.T) {
		ctx := context.Background()
		_, idx, canonicalKeys := store(t)
		for i, ek := range engineKeys[:8] {
			reqKey, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", ek))
			if i%4 != 3 {
				assert.Error(t, err, "engine key %d ends inside canonical key %d", i, i/4)
				continue
			}
			require.NoError(t, err, "engine key %d ends canonical key %d", i, i/4)
			assert.Equal(t, canonicalKeys[i/4], reqKey, "engine key %d should resolve to canonical key %d", i, i/4)
		}
		_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", trailing))
		assert.Error(t, err, "the trailing engine key holds no full canonical block")
	})

	t.Run("removing the trailing block keeps both canonical keys", func(t *testing.T) {
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		pool, idx, canonicalKeys := store(t)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockRemovedEvent{BlockHashes: []uint64{trailing}},
		}}, "pod-a", "test-model")

		result, err := idx.Lookup(ctx, canonicalKeys, nil)
		require.NoError(t, err)
		for i, ck := range canonicalKeys {
			assert.Len(t, result[ck], 1, "canonical key %d should still be held by pod-a", i)
		}
	})

	t.Run("a child of the trailing block completes its canonical block", func(t *testing.T) {
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		pool, idx, tp := newTestPool(t, 64)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: engineKeys, Tokens: tokens, BlockSize: 16},
		}}, "pod-a", "test-model")

		childKeys := makeEngineKeys(4, 200)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: childKeys, Tokens: makeTokens(208)[144:], ParentHash: trailing, BlockSize: 16},
		}}, "pod-a", "test-model")

		canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, makeTokens(208), "test-model", nil)
		require.NoError(t, err)
		require.Len(t, canonicalKeys, 3)
		result, err := idx.Lookup(ctx, canonicalKeys, nil)
		require.NoError(t, err)
		assert.Len(t, result[canonicalKeys[2]], 1, "the block spanning both stores should be held by pod-a")

		// The trailing block and the child's first three blocks form the third
		// canonical block, which the third names; the child's last block starts
		// a fourth.
		reqKey, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", childKeys[2]))
		require.NoError(t, err, "engine key %d", childKeys[2])
		assert.Equal(t, canonicalKeys[2], reqKey, "engine key %d", childKeys[2])
		_, err = idx.GetRequestKey(ctx, ModelEngineKey("test-model", childKeys[3]))
		assert.Error(t, err, "the child's last engine key holds no full canonical block")
	})
}

// TestCanonicalWritePath_InteriorParentBlock covers the parent case a many:1
// store leaves open: an engine block that ends inside a canonical block names
// no request key of its own, so a child chained on it is keyed from the
// block's anchor.
func TestCanonicalWritePath_InteriorParentBlock(t *testing.T) {
	// 8 engine blocks of 16 tokens against 64-token canonical blocks: blocks 3
	// and 7 end a canonical block, the rest end inside one.
	store := func(t *testing.T) (*Pool, kvblock.Index, []kvblock.BlockHash) {
		t.Helper()
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		pool, idx, tp := newTestPool(t, 64)
		tokens := makeTokens(128)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: makeEngineKeys(8, 100), Tokens: tokens, BlockSize: 16},
		}}, "pod-a", "test-model")
		canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
		require.NoError(t, err)
		require.Len(t, canonicalKeys, 2)
		return pool, idx, canonicalKeys
	}

	t.Run("an_interior_engine_block_names_no_request_key", func(t *testing.T) {
		ctx := context.Background()
		_, idx, canonicalKeys := store(t)
		for _, i := range []int{0, 1, 2, 4, 5, 6} {
			_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", 100+uint64(i)))
			assert.Error(t, err, "engine block %d ends inside canonical block %d", i, i/4)
		}
		for _, i := range []int{3, 7} {
			rk, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", 100+uint64(i)))
			require.NoError(t, err, "engine block %d ends canonical block %d", i, i/4)
			assert.Equal(t, canonicalKeys[i/4], rk)
		}
	})

	t.Run("a_child_of_an_interior_block_chains_from_its_anchor", func(t *testing.T) {
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		pool, idx, canonicalKeys := store(t)
		skipped := metrics.KVEventStoresSkipped.WithLabelValues(
			cacheKindLabel(""), "unresolved_sub_canonical_parent")
		before := counterValue(t, skipped)

		// Engine block 2 ends at token 48, inside canonical block 0.
		childKeys := makeEngineKeys(4, 200)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: childKeys, Tokens: makeTokens(112)[48:],
				ParentHash: 102, BlockSize: 16,
			},
		}}, "pod-a", "test-model")

		assert.Zero(t, counterValue(t, skipped)-before)
		// The child's first block ends canonical block 0; the other three end
		// inside canonical block 1.
		rk, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", childKeys[0]))
		require.NoError(t, err, "the child's first block ends canonical block 0")
		assert.Equal(t, canonicalKeys[0], rk)
		for _, ck := range childKeys[1:] {
			_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", ck))
			assert.Error(t, err, "engine block %d ends inside canonical block 1", ck)
		}
	})

	t.Run("another_pods_recompute_leaves_the_boundary_block_alone", func(t *testing.T) {
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		pool, idx, canonicalKeys := store(t)
		// pod-b holds the same blocks, so canonical block 0 is shared.
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: makeEngineKeys(8, 100), Tokens: makeTokens(128), BlockSize: 16},
		}}, "pod-b", "test-model")

		// pod-a drops its tail block; pod-b still holds canonical block 0.
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockRemovedEvent{BlockHashes: []uint64{107}},
		}}, "pod-a", "test-model")

		// pod-a recomputes from token 48 over its own cached blocks.
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: makeEngineKeys(5, 103), Tokens: makeTokens(128)[48:],
				ParentHash: 102, BlockSize: 16,
			},
		}}, "pod-a", "test-model")

		// pod-b continues from block 103, which ends canonical block 0.
		childKeys := makeEngineKeys(4, 400)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: childKeys, Tokens: makeTokens(128)[64:],
				ParentHash: 103, BlockSize: 16,
			},
		}}, "pod-b", "test-model")

		// Block 103 ends canonical block 0 and keeps naming it.
		rk, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", 103))
		require.NoError(t, err, "block 103 ends canonical block 0")
		assert.Equal(t, canonicalKeys[0], rk)

		// The child's own canonical block is 1: the closing engine block names it.
		rk, err = idx.GetRequestKey(ctx, ModelEngineKey("test-model", childKeys[3]))
		require.NoError(t, err, "block 403 ends canonical block 1")
		assert.Equal(t, canonicalKeys[1], rk, "pod-b's block belongs to canonical block 1")
	})
}

// TestCanonicalWritePath_NonDividingInteriorParentBlock covers a sub-canonical
// store whose block size does not divide the canonical block: 8 engine blocks
// of 24 tokens against 64-token canonical blocks, so block 7 ends a canonical
// block (token 192) while blocks 2 and 5 end at tokens 72 and 144, inside
// canonical blocks 1 and 2.
func TestCanonicalWritePath_NonDividingInteriorParentBlock(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())

	store := func(t *testing.T) (*Pool, kvblock.Index, []kvblock.BlockHash, []uint32) {
		t.Helper()
		pool, idx, tp := newTestPool(t, 64)
		tokens := makeTokens(192)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: makeEngineKeys(8, 100), Tokens: tokens, BlockSize: 24},
		}}, "pod-a", "test-model")
		canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
		require.NoError(t, err)
		require.Len(t, canonicalKeys, 3)
		return pool, idx, canonicalKeys, tokens
	}

	t.Run("only_the_block_that_ends_the_canonical_chain_names_one", func(t *testing.T) {
		_, idx, canonicalKeys, _ := store(t)
		for i := 0; i < 7; i++ {
			_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", 100+uint64(i)))
			assert.Error(t, err, "engine block %d ends inside a canonical block", i)
		}
		rk, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", 107))
		require.NoError(t, err, "engine block 7 ends at token 192")
		assert.Equal(t, canonicalKeys[2], rk)
	})

	t.Run("a_child_of_block_2_is_skipped", func(t *testing.T) {
		pool, idx, _, tokens := store(t)
		skipped := metrics.KVEventStoresSkipped.WithLabelValues(
			cacheKindLabel(""), "unresolved_sub_canonical_parent")
		before := counterValue(t, skipped)

		// Engine block 2 ends at token 72, inside canonical block 1.
		childKeys := makeEngineKeys(5, 200)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: childKeys, Tokens: tokens[72:],
				ParentHash: 102, BlockSize: 24,
			},
		}}, "pod-a", "test-model")

		assert.Equal(t, 1.0, counterValue(t, skipped)-before)
		_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", childKeys[0]))
		assert.Error(t, err, "a child chained inside a canonical block is not indexed")
	})
}

// TestCanonicalWritePath_StraddlingParentBlock covers sub-canonical stores that
// stop short of a canonical block boundary: 24-token engine blocks against
// 64-token canonical blocks. coveredEngineKeys keeps the block that straddles
// the boundary, and no block ends on one, so none names a request key.
func TestCanonicalWritePath_StraddlingParentBlock(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())

	store := func(t *testing.T, numBlocks int) (*Pool, kvblock.Index, []kvblock.BlockHash) {
		t.Helper()
		pool, idx, tp := newTestPool(t, 64)
		tokens := makeTokens(numBlocks * 24)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: makeEngineKeys(numBlocks, 100), Tokens: tokens, BlockSize: 24},
		}}, "pod-a", "test-model")
		canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
		require.NoError(t, err)
		return pool, idx, canonicalKeys
	}

	t.Run("three_blocks_name_no_request_key", func(t *testing.T) {
		_, idx, canonicalKeys := store(t, 3)
		require.Len(t, canonicalKeys, 1)
		for i := 0; i < 3; i++ {
			_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", 100+uint64(i)))
			assert.Error(t, err, "engine block %d ends at token %d, inside canonical block 0", i, (i+1)*24)
		}
		found, err := idx.Lookup(ctx, canonicalKeys, nil)
		require.NoError(t, err)
		require.Len(t, found[canonicalKeys[0]], 1, "the store still covers canonical block 0")
	})

	t.Run("a_child_of_the_straddling_block_is_skipped", func(t *testing.T) {
		pool, idx, _ := store(t, 3)
		skipped := metrics.KVEventStoresSkipped.WithLabelValues(
			cacheKindLabel(""), "unresolved_sub_canonical_parent")
		before := counterValue(t, skipped)

		childKeys := makeEngineKeys(4, 200)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: childKeys, Tokens: makeTokens(168)[72:],
				ParentHash: 102, BlockSize: 24,
			},
		}}, "pod-a", "test-model")

		assert.Equal(t, 1.0, counterValue(t, skipped)-before)
		for _, ck := range childKeys {
			_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", ck))
			assert.Error(t, err, "a child chained on a straddling block is not indexed")
		}
	})

	t.Run("six_blocks_stop_short_of_the_second_canonical_block", func(t *testing.T) {
		_, idx, canonicalKeys := store(t, 6)
		require.Len(t, canonicalKeys, 2)
		for i := 0; i < 6; i++ {
			_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", 100+uint64(i)))
			assert.Error(t, err, "engine block %d ends at token %d, inside a canonical block", i, (i+1)*24)
		}
		found, err := idx.Lookup(ctx, canonicalKeys, nil)
		require.NoError(t, err)
		for _, ck := range canonicalKeys {
			require.Len(t, found[ck], 1, "the store still covers both canonical blocks")
		}
	})
}

// TestCanonicalWritePath_OneToMany verifies the 1:many mapping when engine block size (128)
// is larger than canonical (64): 1 engine key maps to 2 canonical request keys.
func TestCanonicalWritePath_OneToMany(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64)

	// 256 tokens, 2 engine keys -> engine block size 128
	// canonical block size = 64 -> 4 full canonical keys
	// Each engine key covers two canonical keys (1:many)
	tokens := makeTokens(256)
	engineKeys := makeEngineKeys(2, 200)

	batch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      tokens,
				ParentHash:  0,
			},
		},
	}
	pool.processEventBatch(ctx, batch, "pod-b", "test-model")

	// Compute expected canonical keys independently
	canonicalKeys, err := tp.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 4)

	// Verify all 4 canonical keys are in the index with pod-b
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 1, "canonical key should have exactly one pod")
		assert.Equal(t, "pod-b", result[ck][0].PodIdentifier)
	}

	// Verify engine key 0 resolves to canonical[1] (last of its mapped keys)
	reqKey0, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", engineKeys[0]))
	require.NoError(t, err)
	assert.Equal(t, canonicalKeys[1], reqKey0, "engine key 0 should resolve to its last mapped canonical key")

	// Verify engine key 1 resolves to canonical[3]
	reqKey1, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", engineKeys[1]))
	require.NoError(t, err)
	assert.Equal(t, canonicalKeys[3], reqKey1, "engine key 1 should resolve to its last mapped canonical key")

	// Verify evicting engine key 0 removes canonical keys 0 and 1
	removeBatch := &EventBatch{
		Events: []GenericEvent{
			&BlockRemovedEvent{
				BlockHashes: []uint64{engineKeys[0]},
			},
		},
	}
	pool.processEventBatch(ctx, removeBatch, "pod-b", "test-model")

	for _, ck := range canonicalKeys[:2] {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		assert.Empty(t, result[ck], "canonical key mapped to evicted engine key should be gone")
	}

	// Canonical keys 2 and 3 should still be present
	for _, ck := range canonicalKeys[2:] {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		assert.Len(t, result[ck], 1, "canonical keys mapped to non-evicted engine key should remain")
	}
}

// TestCanonicalEviction_Eager verifies eager eviction: removing one engine key evicts its
// mapped canonical key from the index while leaving unrelated canonical keys intact.
func TestCanonicalEviction_Eager(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64)

	// 128 tokens, 8 engine keys -> engine block size 16
	// canonical block size = 64 -> 2 full canonical keys
	// 4 engine keys per canonical key (many:1)
	tokens := makeTokens(128)
	engineKeys := makeEngineKeys(8, 100)

	batch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      tokens,
				ParentHash:  0,
			},
		},
	}
	pool.processEventBatch(ctx, batch, "pod-a", "test-model")

	canonicalKeys, err := tp.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 2)

	// Evict engineKey 0 which maps to canonical key 0
	removeBatch := &EventBatch{
		Events: []GenericEvent{
			&BlockRemovedEvent{
				BlockHashes: []uint64{engineKeys[0]},
			},
		},
	}
	pool.processEventBatch(ctx, removeBatch, "pod-a", "test-model")

	// Verify canonical key 0 is evicted
	result0, err := idx.Lookup(ctx, []kvblock.BlockHash{canonicalKeys[0]}, nil)
	require.NoError(t, err)
	assert.Empty(t, result0[canonicalKeys[0]], "canonical key 0 should be evicted after engine key 0 removal")

	// Verify canonical key 1 still present
	result1, err := idx.Lookup(ctx, []kvblock.BlockHash{canonicalKeys[1]}, nil)
	require.NoError(t, err)
	assert.Len(t, result1[canonicalKeys[1]], 1, "canonical key 1 should still have pod-a")

	// Verify engine key 0 is no longer resolvable
	_, err = idx.GetRequestKey(ctx, ModelEngineKey("test-model", engineKeys[0]))
	assert.Error(t, err, "evicted engine key should not be resolvable")
}

// TestCanonicalWritePath_CrossEngineScoring verifies that two engines with different block sizes
// (16 and 32) storing the same tokens produce identical canonical keys, so both pods appear in lookups.
func TestCanonicalWritePath_CrossEngineScoring(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64)

	tokens := makeTokens(128)

	// Engine A: block size 16, 8 engine keys
	batchA := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: makeEngineKeys(8, 100),
				Tokens:      tokens,
				ParentHash:  0,
			},
		},
	}
	pool.processEventBatch(ctx, batchA, "pod-a", "test-model")

	// Engine B: block size 32, 4 engine keys
	batchB := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: makeEngineKeys(4, 200),
				Tokens:      tokens,
				ParentHash:  0,
			},
		},
	}
	pool.processEventBatch(ctx, batchB, "pod-b", "test-model")

	// Both produce the same 2 canonical keys
	canonicalKeys, err := tp.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 2)

	// Both pods should appear under each canonical key
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		pods := result[ck]
		require.Len(t, pods, 2, "both pods should be present")

		podIDs := map[string]bool{}
		for _, p := range pods {
			podIDs[p.PodIdentifier] = true
		}
		assert.True(t, podIDs["pod-a"], "pod-a should be present")
		assert.True(t, podIDs["pod-b"], "pod-b should be present")
	}
}

// TestCanonicalEviction_UnknownEngineKey verifies that evicting an engine key not in the
// Index is a no-op — no panic, no error.
func TestCanonicalEviction_UnknownEngineKey(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 64)

	// Evict an engine key that was never stored
	removeBatch := &EventBatch{
		Events: []GenericEvent{
			&BlockRemovedEvent{
				BlockHashes: []uint64{999999},
			},
		},
	}

	// Should not panic or error, just skip
	assert.NotPanics(t, func() {
		pool.processEventBatch(ctx, removeBatch, "pod-x", "test-model")
	})
}

// TestRealignExtraFeatures verifies that engine-granularity extraFeatures are
// correctly converted to canonical-block granularity.
func TestRealignExtraFeatures(t *testing.T) {
	t.Run("1:1 passthrough", func(t *testing.T) {
		features := []*kvblock.BlockExtraFeatures{nil, nil, nil, nil}
		result := realignExtraFeatures(features, 16, 64)
		assert.Equal(t, features, result)
	})

	t.Run("1:many replication (all nil, text-only)", func(t *testing.T) {
		// 2 engine blocks → 8 canonical blocks (ratio 4)
		features := []*kvblock.BlockExtraFeatures{nil, nil}
		result := realignExtraFeatures(features, 16, 128)
		require.Len(t, result, 8)
		for _, f := range result {
			assert.Nil(t, f)
		}
	})

	t.Run("1:many replication (with MM features)", func(t *testing.T) {
		// 2 engine blocks → 4 canonical blocks (ratio 2)
		feat0 := &kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{{Hash: "img0"}}}
		features := []*kvblock.BlockExtraFeatures{feat0, nil}
		result := realignExtraFeatures(features, 16, 64)
		require.Len(t, result, 4)
		// Engine block 0 → canonical blocks 0, 1
		assert.Equal(t, feat0, result[0])
		assert.Equal(t, feat0, result[1])
		// Engine block 1 → canonical blocks 2, 3
		assert.Nil(t, result[2])
		assert.Nil(t, result[3])
	})

	t.Run("many:1 merge (all nil, text-only)", func(t *testing.T) {
		// 8 engine blocks → 2 canonical blocks (ratio 4)
		features := make([]*kvblock.BlockExtraFeatures, 8)
		result := realignExtraFeatures(features, 64, 128)
		require.Len(t, result, 2)
		for _, f := range result {
			assert.Nil(t, f)
		}
	})

	t.Run("many:1 merge (with MM features)", func(t *testing.T) {
		// 4 engine blocks → 2 canonical blocks (ratio 2)
		// Engine blocks 0,1 → canonical 0; engine blocks 2,3 → canonical 1
		features := []*kvblock.BlockExtraFeatures{
			{MMHashes: []kvblock.MMHash{{Hash: "a"}}},
			{MMHashes: []kvblock.MMHash{{Hash: "b"}}},
			nil,
			{MMHashes: []kvblock.MMHash{{Hash: "c"}}},
		}
		result := realignExtraFeatures(features, 64, 128)
		require.Len(t, result, 2)
		// Canonical 0 should merge features from engine blocks 0 and 1
		require.NotNil(t, result[0])
		assert.Len(t, result[0].MMHashes, 2)
		assert.Equal(t, "a", result[0].MMHashes[0].Hash)
		assert.Equal(t, "b", result[0].MMHashes[1].Hash)
		// Canonical 1 should have features from engine block 3 only (block 2 is nil)
		require.NotNil(t, result[1])
		assert.Len(t, result[1].MMHashes, 1)
		assert.Equal(t, "c", result[1].MMHashes[0].Hash)
	})

	t.Run("many:1 merge (MM item spans several engine blocks)", func(t *testing.T) {
		// 4 engine blocks → 1 canonical block (ratio 4). The engine tags every
		// block an item overlaps, so "img" appears on blocks 0-2 and "vid" on 2-3.
		img := kvblock.MMHash{Hash: "img"}
		vid := kvblock.MMHash{Hash: "vid"}
		features := []*kvblock.BlockExtraFeatures{
			{MMHashes: []kvblock.MMHash{img}},
			{MMHashes: []kvblock.MMHash{img}},
			{MMHashes: []kvblock.MMHash{img, vid}},
			{MMHashes: []kvblock.MMHash{vid}},
		}
		result := realignExtraFeatures(features, 64, 64)
		require.Len(t, result, 1)
		require.NotNil(t, result[0])
		assert.Equal(t, []kvblock.MMHash{img, vid}, result[0].MMHashes)

		// The request side lists each overlapping item once for the same layout.
		want := kvblock.ComputeBlockExtraFeatures(
			map[string][]string{"image": {"img"}, "video": {"vid"}},
			map[string][]kvblock.PlaceholderRange{
				"image": {{Offset: 0, Length: 40}},
				"video": {{Offset: 40, Length: 24}},
			},
			64, 64)
		require.Len(t, want, 1)
		assert.Equal(t, want[0].MMHashes, result[0].MMHashes)
	})

	t.Run("many:1 merge matches the request side", func(t *testing.T) {
		// Engine BS 16, canonical BS 64. The engine tags each 16-token block the
		// way ComputeBlockExtraFeatures does, so realigning its features must give
		// what the request side computes at the canonical block size.
		cases := []struct {
			name         string
			hashes       []string
			placeholders []kvblock.PlaceholderRange
			numTokens    int
		}{
			{
				name:         "same image twice in one canonical block",
				hashes:       []string{"img", "img"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 0, Length: 20}, {Offset: 20, Length: 20}},
				numTokens:    64,
			},
			{
				name:         "item crosses a canonical boundary",
				hashes:       []string{"img"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 40, Length: 50}},
				numTokens:    128,
			},
			{
				name:         "tokens not a multiple of the canonical block size",
				hashes:       []string{"img"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 70, Length: 70}},
				numTokens:    368,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				mmHashes := map[string][]string{"image": tc.hashes}
				mmPlaceholders := map[string][]kvblock.PlaceholderRange{"image": tc.placeholders}
				engine := kvblock.ComputeBlockExtraFeatures(mmHashes, mmPlaceholders, 16, tc.numTokens)
				want := kvblock.ComputeBlockExtraFeatures(mmHashes, mmPlaceholders, 64, tc.numTokens)
				assert.Equal(t, want, realignExtraFeatures(engine, 64, tc.numTokens))
			})
		}
	})

	t.Run("many:1 merge keeps the cache salt after the item", func(t *testing.T) {
		// With bare identifiers, the cache salt stays in block 0's MMHashes, after its items,
		// so the item continuing into block 1 is not block 0's last entry.
		img := kvblock.MMHash{Hash: "img"}
		salt := kvblock.MMHash{Hash: "salt"}
		features := []*kvblock.BlockExtraFeatures{
			{MMHashes: []kvblock.MMHash{img, salt}},
			{MMHashes: []kvblock.MMHash{img}},
			{MMHashes: []kvblock.MMHash{img}},
			nil,
		}
		result := realignExtraFeatures(features, 64, 64)
		require.Len(t, result, 1)
		require.NotNil(t, result[0])
		assert.Equal(t, []kvblock.MMHash{img, salt}, result[0].MMHashes)
	})

	t.Run("many:1 merge keeps the cache salt apart from later engine blocks' items", func(t *testing.T) {
		// With the item starting in engine block 1, block 0 holds only the salt.
		img := kvblock.MMHash{Hash: "img"}
		features := []*kvblock.BlockExtraFeatures{
			{CacheSalt: "salt"},
			{MMHashes: []kvblock.MMHash{img}, FirstContinuation: kvblock.MMContinuationNew},
			{MMHashes: []kvblock.MMHash{img}, FirstContinuation: kvblock.MMContinuationContinues},
			nil,
		}
		result := realignExtraFeatures(features, 64, 64)
		require.Len(t, result, 1)
		require.NotNil(t, result[0])
		assert.Equal(t, []kvblock.MMHash{img}, result[0].MMHashes)
		assert.Equal(t, "salt", result[0].CacheSalt)
	})

	t.Run("many:1 merge uses the event offset for repeated items", func(t *testing.T) {
		// Engine BS 16, canonical BS 32. vLLM emits (identifier, offset) with the
		// offset relative to the block start; a negative offset is a continuation.
		cases := []struct {
			name         string
			raw          [][]any
			hashes       []string
			placeholders []kvblock.PlaceholderRange
		}{
			{
				name:         "same image in adjacent engine blocks",
				raw:          [][]any{{[]any{"img", int64(10)}}, {[]any{"img", int64(6)}}},
				hashes:       []string{"img", "img"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 10, Length: 3}, {Offset: 22, Length: 8}},
			},
			{
				name:         "one image spanning both engine blocks",
				raw:          [][]any{{[]any{"img", int64(10)}}, {[]any{"img", int64(-6)}}},
				hashes:       []string{"img"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 10, Length: 20}},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				engine, err := kvblock.ParseRawExtraKeys(tc.raw, "")
				require.NoError(t, err)
				got := realignExtraFeatures(engine, 32, 32)
				want := kvblock.ComputeBlockExtraFeatures(map[string][]string{"image": tc.hashes},
					map[string][]kvblock.PlaceholderRange{"image": tc.placeholders}, 32, 32)
				assert.Equal(t, want, got)
			})
		}
	})

	t.Run("1:many split uses the event offsets", func(t *testing.T) {
		// Engine BS 16, canonical BS 4: each item must land only on the sub-blocks it overlaps.
		cases := []struct {
			name         string
			raw          [][]any
			hashes       []string
			placeholders []kvblock.PlaceholderRange
			salt         string
		}{
			{
				name:         "image starts mid engine block",
				raw:          [][]any{{[]any{"img", int64(4)}}, nil},
				hashes:       []string{"img"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 4, Length: 12}},
			},
			{
				name:         "image spans both engine blocks",
				raw:          [][]any{{[]any{"img", int64(10)}}, {[]any{"img", int64(-6)}}},
				hashes:       []string{"img"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 10, Length: 22}},
			},
			{
				name:         "two images back to back in one engine block",
				raw:          [][]any{{[]any{"a", int64(0)}, []any{"b", int64(6)}}, nil},
				hashes:       []string{"a", "b"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 0, Length: 6}, {Offset: 6, Length: 10}},
			},
			{
				name:         "cache salt stays on the first sub-block",
				raw:          [][]any{{[]any{"img", int64(4)}, "salt"}, nil},
				hashes:       []string{"img"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 4, Length: 12}},
				salt:         "salt",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				engine, err := kvblock.ParseRawExtraKeys(tc.raw, "")
				require.NoError(t, err)
				want := kvblock.ComputeBlockExtraFeatures(map[string][]string{"image": tc.hashes},
					map[string][]kvblock.PlaceholderRange{"image": tc.placeholders}, 4, 32)
				if tc.salt != "" {
					if want[0] == nil {
						want[0] = &kvblock.BlockExtraFeatures{}
					}
					want[0].CacheSalt = tc.salt
				}
				assert.Equal(t, want, realignExtraFeatures(engine, 4, 32))
			})
		}
	})

	t.Run("1:many split replicates without usable offsets", func(t *testing.T) {
		img := kvblock.MMHash{Hash: "img"}
		vid := kvblock.MMHash{Hash: "vid"}
		cases := []struct {
			name string
			feat *kvblock.BlockExtraFeatures
		}{
			// vLLM <= v0.18 sends no offsets, so an item's position in the engine block is unknown.
			{"bare identifiers", &kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{img}}},
			{"offset past the block end", &kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{img}, MMOffsets: []int{16}}},
			{"offsets out of order", &kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{img, vid}, MMOffsets: []int{8, 2}}},
			{"negative offset after the first", &kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{img, vid}, MMOffsets: []int{2, -1}}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				result := realignExtraFeatures([]*kvblock.BlockExtraFeatures{tc.feat}, 4, 16)
				assert.Equal(t, []*kvblock.BlockExtraFeatures{tc.feat, tc.feat, tc.feat, tc.feat}, result)
			})
		}
	})

	t.Run("1:many split replicates when the canonical BS does not divide the engine BS", func(t *testing.T) {
		// Engine BS 6, canonical BS 4: sub-block 1 straddles both engine blocks.
		feat := &kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{{Hash: "img"}}, MMOffsets: []int{4}}
		result := realignExtraFeatures([]*kvblock.BlockExtraFeatures{feat, nil}, 4, 12)
		assert.Equal(t, []*kvblock.BlockExtraFeatures{feat, feat, nil}, result)
	})

	t.Run("one_to_many_split_uses_event_lengths", func(t *testing.T) {
		// Engine BS 16, canonical BS 4: 3-tuples carry lengths so trailing text
		// sub-blocks inside the same engine block stay untagged.
		cases := []struct {
			name         string
			raw          [][]any
			hashes       []string
			placeholders []kvblock.PlaceholderRange
		}{
			{
				name:         "image_followed_by_text_in_same_engine_block",
				raw:          [][]any{{[]any{"img", int64(0), int64(4)}}, nil},
				hashes:       []string{"img"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 0, Length: 4}},
			},
			{
				name:         "continuing_image_followed_by_text",
				raw:          [][]any{{[]any{"img", int64(12), int64(4)}}, {[]any{"img", int64(-1), int64(4)}}},
				hashes:       []string{"img"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 12, Length: 8}},
			},
			{
				name:         "text_gap_between_two_images_in_same_engine_block",
				raw:          [][]any{{[]any{"a", int64(4), int64(4)}, []any{"b", int64(12), int64(4)}}, nil},
				hashes:       []string{"a", "b"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 4, Length: 4}, {Offset: 12, Length: 4}},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				engine, err := kvblock.ParseRawExtraKeys(tc.raw, "")
				require.NoError(t, err)
				want := kvblock.ComputeBlockExtraFeatures(
					map[string][]string{"image": tc.hashes},
					map[string][]kvblock.PlaceholderRange{"image": tc.placeholders},
					4, 32,
				)
				assert.Equal(t, want, realignExtraFeatures(engine, 4, 32))
			})
		}
	})

	t.Run("many_to_one_merge_uses_lengths_across_child_boundary", func(t *testing.T) {
		// Engine BS 4, canonical BS 16: child events starting at offset 0 set
		// FirstContinuation=Continues (offset -1) without knowing the parent's
		// tail. prev's offset and length distinguish a genuine continuation from
		// a second copy of the same image separated by text or another image.
		cases := []struct {
			name         string
			raw          [][]any
			hashes       []string
			placeholders []kvblock.PlaceholderRange
		}{
			{
				name: "same_image_separated_by_text_not_deduplicated",
				raw: [][]any{
					{[]any{"img-a", int64(0), int64(2)}},
					{[]any{"img-a", int64(-1), int64(2)}},
					nil,
					nil,
				},
				hashes:       []string{"img-a", "img-a"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 0, Length: 2}, {Offset: 4, Length: 2}},
			},
			{
				name: "same_image_separated_by_other_image_not_deduplicated",
				raw: [][]any{
					{[]any{"img-a", int64(0), int64(2)}, []any{"img-b", int64(2), int64(2)}},
					{[]any{"img-a", int64(-1), int64(2)}},
					nil,
					nil,
				},
				hashes:       []string{"img-a", "img-b", "img-a"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 0, Length: 2}, {Offset: 2, Length: 2}, {Offset: 4, Length: 2}},
			},
			{
				name: "image_reaching_block_end_deduplicated",
				raw: [][]any{
					{[]any{"img-a", int64(2), int64(2)}},
					{[]any{"img-a", int64(-1), int64(2)}},
					nil,
					nil,
				},
				hashes:       []string{"img-a"},
				placeholders: []kvblock.PlaceholderRange{{Offset: 2, Length: 4}},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				engine, err := kvblock.ParseRawExtraKeys(tc.raw, "")
				require.NoError(t, err)
				want := kvblock.ComputeBlockExtraFeatures(
					map[string][]string{"image": tc.hashes},
					map[string][]kvblock.PlaceholderRange{"image": tc.placeholders},
					16, 16,
				)
				assert.Equal(t, want, realignExtraFeatures(engine, 16, 16))
			})
		}
	})

	t.Run("zero canonical blocks (engine BS < canonical BS)", func(t *testing.T) {
		// 1 engine block → 0 canonical blocks: tokens < canonical block size.
		// realignExtraFeatures returns an empty slice instead of panicking.
		features := []*kvblock.BlockExtraFeatures{
			{MMHashes: []kvblock.MMHash{{Hash: "img0"}}},
		}
		result := realignExtraFeatures(features, 64, 16)
		assert.Empty(t, result)
	})
}

// sglangRawExtraKeys builds per-page [label, offset, length] extra keys as the SGLang adapter emits them.
func sglangRawExtraKeys(items []kvblock.PlaceholderRange, labels []string, pageSize, numTokens int) [][]any {
	raw := make([][]any, numTokens/pageSize)
	for p := range raw {
		pageStart := p * pageSize
		for i, item := range items {
			start := max(item.Offset, pageStart)
			end := min(item.Offset+item.Length, pageStart+pageSize)
			if start >= end {
				continue
			}
			offset := start - pageStart
			if item.Offset < pageStart {
				offset = -1
			}
			raw[p] = append(raw[p], []any{labels[i], offset, end - start})
		}
	}
	return raw
}

// blockLabels lists each block's MM hashes, nil for a block without any.
func blockLabels(features []*kvblock.BlockExtraFeatures, numBlocks int) [][]string {
	out := make([][]string, numBlocks)
	for i, f := range features {
		if f == nil {
			continue
		}
		for _, h := range f.MMHashes {
			out[i] = append(out[i], h.Hash)
		}
	}
	return out
}

func TestRealignBySpanMatchesRequestSide(t *testing.T) {
	const canonicalBlockSize = 16
	rng := rand.New(rand.NewPCG(4342, 5093))
	pageSizes := []int{3, 5, 6, 7, 12, 20, 24, 40}
	for n := range 5000 {
		pageSize := pageSizes[rng.IntN(len(pageSizes))]
		numTokens := pageSize * (1 + rng.IntN(4+(canonicalBlockSize*4)/pageSize))
		var items []kvblock.PlaceholderRange
		var labels []string
		for pos := rng.IntN(20); pos < numTokens && len(items) < 3; pos += 1 + rng.IntN(20) {
			length := min(1+rng.IntN(30), numTokens-pos)
			items = append(items, kvblock.PlaceholderRange{Offset: pos, Length: length})
			labels = append(labels, fmt.Sprintf("img-%d", rng.IntN(2)))
			pos += length
		}
		engine, err := kvblock.ParseRawExtraKeys(sglangRawExtraKeys(items, labels, pageSize, numTokens), "")
		require.NoError(t, err)
		numBlocks := numTokens / canonicalBlockSize
		want := kvblock.ComputeBlockExtraFeatures(map[string][]string{"image": labels},
			map[string][]kvblock.PlaceholderRange{"image": items}, canonicalBlockSize, numTokens)
		got := realignExtraFeatures(engine, canonicalBlockSize, numTokens)
		require.Equal(t, blockLabels(want, numBlocks), blockLabels(got, numBlocks),
			"case %d: page %d, %d tokens, items %v %v", n, pageSize, numTokens, items, labels)
	}
}

func TestRealignBySpanFallsBackWithoutLengths(t *testing.T) {
	// vLLM events carry no item length, so a misaligned page keeps the per-engine-block placement.
	engine, err := kvblock.ParseRawExtraKeys([][]any{nil, nil, nil, nil, nil, {[]any{"img", int64(2)}}, nil}, "")
	require.NoError(t, err)
	got := realignExtraFeatures(engine, 16, 21)
	assert.Equal(t, [][]string{{"img"}}, blockLabels(got, 1))
}

func TestRealignBySpanCacheSalt(t *testing.T) {
	// The salt stays on canonical block 0 while the item lands only on the blocks it overlaps.
	raw := [][]any{{"salt"}, nil, nil, nil, {[]any{"img", 2, 3}}, nil, nil, nil}
	engine, err := kvblock.ParseRawExtraKeys(raw, "")
	require.NoError(t, err)
	got := realignExtraFeatures(engine, 16, 24)
	require.Len(t, got, 1)
	require.NotNil(t, got[0])
	assert.Equal(t, "salt", got[0].CacheSalt)
	assert.Equal(t, []kvblock.MMHash{{Hash: "img"}}, got[0].MMHashes)
}

func TestDropOffsetsUnlessDense(t *testing.T) {
	tupleShapes := []struct {
		name        string
		raw         [][]any
		wantLengths []int
	}{
		{name: "vllm_two_tuple", raw: [][]any{{[]any{"img", int64(4)}}, nil}},
		{name: "sglang_three_tuple", raw: [][]any{{[]any{"img", int64(4), int64(3)}}, nil}, wantLengths: []int{3}},
	}
	cases := []struct {
		name      string
		blockSize int
		numTokens int
		keep      bool
	}{
		{"one_entry_per_page", 8, 16, true},
		{"null_page_skipped", 8, 24, false},
		{"undeclared_block_size", 0, 16, false},
	}
	for _, shape := range tupleShapes {
		for _, tc := range cases {
			t.Run(shape.name+"_"+tc.name, func(t *testing.T) {
				features, err := kvblock.ParseRawExtraKeys(shape.raw, "")
				require.NoError(t, err)
				ev := &BlockStoredEvent{BlockSize: tc.blockSize, Tokens: makeTokens(tc.numTokens)}
				dropOffsetsUnlessDense(ev, features)
				if tc.keep {
					assert.Equal(t, []int{4}, features[0].MMOffsets)
					assert.Equal(t, shape.wantLengths, features[0].MMLengths)
				} else {
					assert.Nil(t, features[0].MMOffsets)
					assert.Nil(t, features[0].MMLengths)
				}
				assert.Equal(t, []kvblock.MMHash{{Hash: "img"}}, features[0].MMHashes)
			})
		}
	}
}

func TestPool_LearnsMaskMMTokensFormat(t *testing.T) {
	t.Parallel()
	ctx := logging.NewTestLoggerIntoContext(t.Context())
	pool, _, _ := newTestPool(t, 16)

	lookahead := uint32(99)
	cases := []struct {
		name   string
		podID  string
		event  *BlockStoredEvent
		expect kvblock.CacheFormat
	}{
		{
			name:  "plain_masked_store",
			podID: "pod-sglang-plain",
			event: &BlockStoredEvent{
				BlockHashes:  []uint64{101},
				Tokens:       makeTokens(16),
				BlockSize:    16,
				MaskMMTokens: true,
			},
			expect: kvblock.CacheFormat{BlockSize: 16, MaskMMTokens: true},
		},
		{
			name:  "anchored_sub_canonical_masked_store",
			podID: "pod-sglang-anchored",
			event: &BlockStoredEvent{
				BlockHashes:  []uint64{201, 202, 203, 204},
				Tokens:       makeTokens(16),
				BlockSize:    4,
				MaskMMTokens: true,
			},
			expect: kvblock.CacheFormat{BlockSize: 16, MaskMMTokens: true},
		},
		{
			name:  "bigram_masked_store",
			podID: "pod-sglang-bigram",
			event: &BlockStoredEvent{
				BlockHashes:    []uint64{301},
				Tokens:         makeTokens(4),
				LookaheadToken: &lookahead,
				BlockSize:      4,
				MaskMMTokens:   true,
			},
			expect: kvblock.CacheFormat{Bigram: true, BlockSize: 4, MaskMMTokens: true},
		},
		{
			name:  "unmasked_store",
			podID: "pod-vllm",
			event: &BlockStoredEvent{
				BlockHashes: []uint64{401},
				Tokens:      makeTokens(16),
				BlockSize:   16,
			},
			expect: kvblock.CacheFormat{BlockSize: 16},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{tc.event}}, tc.podID, "test-model")
			format, ok := pool.CacheFormats().Get(tc.podID)
			require.True(t, ok)
			assert.Equal(t, tc.expect, format)
		})
	}

	t.Run("sub_canonical_non_gpu_tier_mapped_store", func(t *testing.T) {
		// Seed the engine-to-request key mapping from another pod's GPU store,
		// then deliver an unanchored CPU_PINNED store with ExtraKeys == nil on
		// a new pod so anchoredStore enters addToMappedRequestKeys.
		tokens := makeTokens(16)
		hashes := []uint64{501, 502, 503, 504}
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes:  hashes,
				Tokens:       tokens,
				BlockSize:    4,
				DeviceTier:   "GPU",
				MaskMMTokens: true,
			},
		}}, "pod-sglang-gpu-seed", "test-model")

		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes:  hashes,
				Tokens:       tokens,
				BlockSize:    4,
				DeviceTier:   "CPU_PINNED",
				MaskMMTokens: true,
			},
		}}, "pod-sglang-cpu-mapped", "test-model")

		format, ok := pool.CacheFormats().Get("pod-sglang-cpu-mapped")
		require.True(t, ok)
		assert.Equal(t, kvblock.CacheFormat{BlockSize: 16, MaskMMTokens: true}, format)
	})
}

// TestCanonicalWritePath_ExtraKeysOneToMany verifies that events with ExtraKeys
// are correctly processed in the 1:many path (engine BS > canonical BS).
func TestCanonicalWritePath_ExtraKeysOneToMany(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16) // canonical BS = 16

	// 128 tokens, 2 engine keys → engine BS = 64
	// canonical BS = 16 → 8 canonical keys
	// 1:many ratio = 4
	tokens := makeTokens(128)
	engineKeys := makeEngineKeys(2, 300)

	// ExtraKeys: 2 entries (one per engine block), all nil content (text-only)
	extraKeys := make([][]any, 2)

	batch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      tokens,
				ParentHash:  0,
				ExtraKeys:   extraKeys,
			},
		},
	}
	pool.processEventBatch(ctx, batch, "pod-extra", "test-model")

	// Compute expected canonical keys (no extra features for text-only)
	canonicalKeys, err := tp.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 8)

	// All 8 canonical keys should be present with pod-extra
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 1, "canonical key should have pod-extra")
		assert.Equal(t, "pod-extra", result[ck][0].PodIdentifier)
	}
}

// TestCanonicalWritePath_ExtraKeysManyToOne verifies that events with ExtraKeys
// are correctly processed in the many:1 path (engine BS < canonical BS).
func TestCanonicalWritePath_ExtraKeysManyToOne(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64) // canonical BS = 64

	// 128 tokens, 8 engine keys → engine BS = 16
	// canonical BS = 64 → 2 canonical keys
	// many:1 ratio = 4
	tokens := makeTokens(128)
	engineKeys := makeEngineKeys(8, 400)

	// ExtraKeys: 8 entries (one per engine block), all nil content (text-only)
	extraKeys := make([][]any, 8)

	batch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      tokens,
				ParentHash:  0,
				ExtraKeys:   extraKeys,
			},
		},
	}
	pool.processEventBatch(ctx, batch, "pod-extra-m1", "test-model")

	// Compute expected canonical keys (no extra features for text-only)
	canonicalKeys, err := tp.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 2)

	// Both canonical keys should be present with pod-extra-m1
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 1, "canonical key should have pod-extra-m1")
		assert.Equal(t, "pod-extra-m1", result[ck][0].PodIdentifier)
	}
}

// TestBlockStoredEvent_OffloadingEmptyTokens verifies that an offloading event
// (empty Tokens, non-empty BlockHashes, DeviceTier="CPU") correctly updates
// existing index entries with the new device tier rather than being dropped.
func TestBlockStoredEvent_OffloadingEmptyTokens(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16)

	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 600)

	// Step 1: Store blocks with full tokens (simulates initial GPU event).
	gpuBatch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      tokens,
				ParentHash:  0,
			},
		},
	}
	pool.processEventBatch(ctx, gpuBatch, "pod-a", "test-model")

	canonicalKeys, err := tp.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 4)

	// Verify GPU entry exists.
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 1)
		assert.Equal(t, "gpu", result[ck][0].DeviceTier)
	}

	// Step 2: Process offloading event — same engine keys, empty tokens, CPU tier.
	cpuBatch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      nil,
				ParentHash:  0,
				DeviceTier:  "CPU",
			},
		},
	}
	pool.processEventBatch(ctx, cpuBatch, "pod-a", "test-model")

	// Verify both GPU and CPU entries now exist for each canonical key.
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 2, "should have both gpu and cpu entries")

		tiers := map[string]bool{}
		for _, pe := range result[ck] {
			tiers[pe.DeviceTier] = true
		}
		assert.True(t, tiers["gpu"], "gpu entry should be present")
		assert.True(t, tiers["cpu"], "cpu entry should be present")
	}
}

// TestBlockStoredEvent_OffloadingUnknownEngineKeys verifies that an offloading
// event with engine keys not yet in the index is a graceful no-op.
func TestBlockStoredEvent_OffloadingUnknownEngineKeys(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)

	// Offloading event for engine keys that were never stored.
	cpuBatch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: makeEngineKeys(4, 900),
				Tokens:      nil,
				ParentHash:  0,
				DeviceTier:  "CPU",
			},
		},
	}

	assert.NotPanics(t, func() {
		pool.processEventBatch(ctx, cpuBatch, "pod-x", "test-model")
	})
}

// TestBlockStoredEvent_EvictionOrderGPUThenCPU verifies the full lifecycle:
// GPU store → CPU offload → GPU evict → CPU entry survives → CPU evict → full cleanup.
func TestBlockStoredEvent_EvictionOrderGPUThenCPU(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16)

	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 700)

	// Step 1: Store blocks on GPU.
	gpuBatch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      tokens,
				ParentHash:  0,
			},
		},
	}
	pool.processEventBatch(ctx, gpuBatch, "pod-a", "test-model")

	canonicalKeys, err := tp.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 4)

	// Step 2: Offload to CPU.
	cpuBatch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      nil,
				ParentHash:  0,
				DeviceTier:  "CPU",
			},
		},
	}
	pool.processEventBatch(ctx, cpuBatch, "pod-a", "test-model")

	// Verify both tiers present.
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 2)
	}

	// Step 3: Evict from GPU.
	gpuEvict := &EventBatch{
		Events: []GenericEvent{
			&BlockRemovedEvent{
				BlockHashes: engineKeys,
			},
		},
	}
	pool.processEventBatch(ctx, gpuEvict, "pod-a", "test-model")

	// CPU entries must survive, engine→request mapping must be preserved.
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 1, "cpu entry should survive gpu eviction")
		assert.Equal(t, "cpu", result[ck][0].DeviceTier)
	}
	// Engine→request mapping must still resolve.
	_, err = idx.GetRequestKey(ctx, ModelEngineKey("test-model", engineKeys[0]))
	require.NoError(t, err, "engine→request mapping should survive gpu eviction")

	// Step 4: Evict from CPU.
	cpuEvict := &EventBatch{
		Events: []GenericEvent{
			&BlockRemovedEvent{
				BlockHashes: engineKeys,
				DeviceTier:  "CPU",
			},
		},
	}
	pool.processEventBatch(ctx, cpuEvict, "pod-a", "test-model")

	// Everything should be fully cleaned up.
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		assert.Empty(t, result[ck], "all entries should be gone after full eviction")
	}
	// Engine→request mapping should be gone.
	_, err = idx.GetRequestKey(ctx, ModelEngineKey("test-model", engineKeys[0]))
	assert.Error(t, err, "engine→request mapping should be removed after full eviction")
}

func TestHMAGroupMetadataLearnedForRejectedKind(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16)

	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 800)
	groupIdx := 0
	slidingWindow := 128

	batch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes:                  engineKeys,
				Tokens:                       tokens,
				ParentHash:                   0,
				GroupIdx:                     &groupIdx,
				KVCacheSpecKind:              KVCacheSpecKindSlidingWindow,
				KVCacheSpecSlidingWindowSize: &slidingWindow,
				BlockSize:                    16,
			},
		},
	}
	pool.processEventBatch(ctx, batch, "pod-hma", "test-model")

	meta, ok := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(0))
	require.True(t, ok)
	assert.Equal(t, string(KVCacheSpecKindSlidingWindow), meta.Kind)
	assert.Equal(t, 16, meta.BlockSize)
	require.NotNil(t, meta.SlidingWindowSize)
	assert.Equal(t, 128, *meta.SlidingWindowSize)

	canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.NotEmpty(t, canonicalKeys)

	result, err := idx.Lookup(ctx, canonicalKeys, nil)
	require.NoError(t, err)
	for _, ck := range canonicalKeys {
		assert.Empty(t, result[ck], "rejected group kind must not be indexed")
	}
}

func TestHMAGroupMetadataLearnedForSubCanonicalRejectedKinds(t *testing.T) {
	for _, kind := range []KVCacheSpecKind{KVCacheSpecKindSlidingWindow, KVCacheSpecKindMamba} {
		t.Run(string(kind), func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			pool, idx, _ := newTestPool(t, 64)
			recording := &recordingIndex{Index: idx}
			pool.index = recording
			groupIdx := 0
			metric := metrics.KVEventStoresSkipped.WithLabelValues(string(kind), "unsupported_cache_kind")
			before := counterValue(t, metric)
			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
				BlockHashes: makeEngineKeys(1, 1900), Tokens: makeTokens(4), ParentHash: 999,
				GroupIdx: &groupIdx, KVCacheSpecKind: kind, BlockSize: 4,
			}}}, "pod-hma", "test-model")

			meta, found := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
			require.True(t, found)
			assert.Equal(t, string(kind), meta.Kind)
			assert.Equal(t, 4, meta.BlockSize)
			assert.Equal(t, 1.0, counterValue(t, metric)-before)
			assert.Zero(t, recording.getRequestKeyCalls)
			_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", 1900))
			assert.Error(t, err)
		})
	}
}

// A KV-event publisher can send a kv_cache_spec_kind that is not valid UTF-8.
// The store is skipped like any other unsupported kind and counted under the
// overflow label, and the pool keeps running.
func TestUnsupportedCacheKindNotValidUTF8(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 64)
	skipped := metrics.KVEventStoresSkipped.WithLabelValues(metricsutil.OverflowValue, "unsupported_cache_kind")
	before := counterValue(t, skipped)

	groupIdx := 0
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
		BlockHashes: makeEngineKeys(1, 1950), Tokens: makeTokens(4), ParentHash: 999,
		GroupIdx: &groupIdx, KVCacheSpecKind: KVCacheSpecKind("\xff"), BlockSize: 4,
	}}}, "pod-bad-kind", "test-model")

	assert.Equal(t, 1.0, counterValue(t, skipped)-before)
}

// Bogus kinds can fill the cache_kind cap; known kinds, including unknown,
// keep their own label.
func TestCacheKindLimiterPinsKnownKinds(t *testing.T) {
	limiter := newCacheKindLimiter()
	for i := 0; i < maxCacheKindLabelValues; i++ {
		limiter.Bound(fmt.Sprintf("bogus-kind-%d", i))
	}
	assert.Equal(t, metricsutil.OverflowValue, limiter.Bound("one-more-bogus-kind"))

	for _, kind := range []KVCacheSpecKind{
		KVCacheSpecKindFullAttention,
		KVCacheSpecKindSlidingWindow,
		KVCacheSpecKindUnknown,
	} {
		assert.Equal(t, string(kind), limiter.Bound(string(kind)))
	}
}

func TestHMAGroupBackfilledKindPreservesSlidingWindowMetadata(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, _ := newTestPool(t, 64)
	recording := &recordingIndex{Index: idx}
	pool.index = recording
	groupIdx := 0
	slidingWindow := 128
	expected := kvblock.GroupMetadata{
		Kind: string(KVCacheSpecKindSlidingWindow), BlockSize: 16, SlidingWindowSize: &slidingWindow,
	}
	pool.GroupCatalog().Learn("pod-hma", kvblock.GroupID(groupIdx), expected)
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
		BlockHashes: makeEngineKeys(4, 1910), Tokens: makeTokens(64), ParentHash: 999,
		GroupIdx: &groupIdx, BlockSize: 16,
	}}}, "pod-hma", "test-model")

	meta, found := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
	require.True(t, found)
	assert.Equal(t, expected, meta)
	assert.Zero(t, recording.getRequestKeyCalls)
}

func TestHMAGroupKindFilter(t *testing.T) {
	tests := []struct {
		name    string
		kind    KVCacheSpecKind
		allowed bool
	}{
		{name: "full attention", kind: KVCacheSpecKindFullAttention, allowed: true},
		{name: "MLA attention", kind: KVCacheSpecKindMlaAttention, allowed: true},
		{name: "sink full attention", kind: KVCacheSpecKindSinkFull, allowed: true},
		{name: "sliding window", kind: KVCacheSpecKindSlidingWindow},
		{name: "sliding window MLA", kind: KVCacheSpecKindSlidingWindowMla},
		{name: "mamba", kind: KVCacheSpecKindMamba},
		{name: "chunked local attention", kind: KVCacheSpecKindChunkedLocal},
		{name: "encoder only attention", kind: KVCacheSpecKindEncoder},
		{name: "cross attention", kind: KVCacheSpecKindCross},
		{name: "unknown", kind: KVCacheSpecKindUnknown},
		{name: "missing kind"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			pool, idx, tp := newTestPool(t, 16)
			groupIdx := 0
			tokens := makeTokens(64)
			engineKeys := makeEngineKeys(4, 900)

			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
				&BlockStoredEvent{
					BlockHashes:     engineKeys,
					Tokens:          tokens,
					GroupIdx:        &groupIdx,
					KVCacheSpecKind: tt.kind,
					BlockSize:       16,
				},
			}}, "pod-hma", "test-model")

			canonicalKeys, err := tp.TokensToKVBlockKeys(
				kvblock.EmptyBlockHash, tokens, "test-model", nil)
			require.NoError(t, err)
			result, err := idx.Lookup(ctx, canonicalKeys, nil)
			require.NoError(t, err)
			for _, key := range canonicalKeys {
				if tt.allowed {
					require.Len(t, result[key], 1)
					assert.Equal(t, kvblock.GroupID(groupIdx), result[key][0].GroupIdx)
				} else {
					assert.Empty(t, result[key])
				}
			}
		})
	}
}

func TestHMAGroupFilterRejectsSparseFullAttentionBeforeParentLookup(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, _ := newTestPool(t, 16)
	recording := &recordingIndex{Index: idx}
	pool.index = recording
	groupIdx := 0

	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{
			BlockHashes:     makeEngineKeys(1, 950),
			Tokens:          makeTokens(64),
			ParentHash:      949,
			GroupIdx:        &groupIdx,
			KVCacheSpecKind: KVCacheSpecKindFullAttention,
			BlockSize:       16,
		},
	}}, "pod-hma", "test-model")

	assert.Zero(t, recording.getRequestKeyCalls)
	_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", 950))
	assert.Error(t, err)
}

func TestHMAGroupFilterRejectsConflictingBlockSizeBeforeParentLookup(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, _ := newTestPool(t, 16)
	recording := &recordingIndex{Index: idx}
	pool.index = recording
	groupIdx := 0

	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{
			BlockHashes:     makeEngineKeys(1, 960),
			Tokens:          makeTokens(16),
			GroupIdx:        &groupIdx,
			KVCacheSpecKind: KVCacheSpecKindMlaAttention,
			BlockSize:       16,
		},
	}}, "pod-hma", "test-model")

	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{
			BlockHashes:     makeEngineKeys(1, 961),
			Tokens:          makeTokens(4),
			ParentHash:      999,
			GroupIdx:        &groupIdx,
			KVCacheSpecKind: KVCacheSpecKindMlaAttention,
			BlockSize:       4,
		},
	}}, "pod-hma", "test-model")

	assert.Zero(t, recording.getRequestKeyCalls)
	meta, ok := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
	require.True(t, ok)
	assert.Equal(t, 16, meta.BlockSize)
}

func TestHMAGroupFilterRecoversCanonicalBlockSizeAfterAuxiliaryEvent(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 256)
	recording := &recordingIndex{Index: idx}
	pool.index = recording
	groupIdx := 0
	tokens := makeTokens(512)

	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{
			BlockHashes:     makeEngineKeys(1, 970),
			Tokens:          makeTokens(4),
			ParentHash:      999,
			GroupIdx:        &groupIdx,
			KVCacheSpecKind: KVCacheSpecKindMlaAttention,
			BlockSize:       4,
		},
	}}, "pod-hma", "test-model")

	_, ok := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
	require.False(t, ok, "incomplete canonical spans must not teach group geometry")
	require.Zero(t, recording.getRequestKeyCalls)

	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{
			BlockHashes:     makeEngineKeys(1, 971),
			Tokens:          tokens[:256],
			GroupIdx:        &groupIdx,
			KVCacheSpecKind: KVCacheSpecKindMlaAttention,
			BlockSize:       256,
		},
		&BlockStoredEvent{
			BlockHashes:     makeEngineKeys(1, 972),
			Tokens:          makeTokens(4),
			ParentHash:      999,
			GroupIdx:        &groupIdx,
			KVCacheSpecKind: KVCacheSpecKindMlaAttention,
			BlockSize:       4,
		},
		&BlockStoredEvent{
			BlockHashes:     makeEngineKeys(1, 973),
			Tokens:          tokens[256:],
			ParentHash:      971,
			GroupIdx:        &groupIdx,
			KVCacheSpecKind: KVCacheSpecKindMlaAttention,
			BlockSize:       256,
		},
	}}, "pod-hma", "test-model")

	assert.Equal(t, 1, recording.getRequestKeyCalls, "only the canonical child should look up its parent")
	meta, ok := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
	require.True(t, ok)
	assert.Equal(t, 256, meta.BlockSize)

	canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 2)
	result, err := idx.Lookup(ctx, canonicalKeys, nil)
	require.NoError(t, err)
	for i, key := range canonicalKeys {
		require.Len(t, result[key], 1)
		assert.Equal(t, "pod-hma", result[key][0].PodIdentifier)
		assert.Equal(t, kvblock.GroupID(groupIdx), result[key][0].GroupIdx)
		requestKey, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", uint64(971+i*2))) //#nosec G115 -- test data, i is small
		require.NoError(t, err)
		assert.Equal(t, key, requestKey)
	}
	for _, hash := range []uint64{970, 972} {
		_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", hash))
		assert.Error(t, err, "auxiliary blocks must not be indexed")
	}
}

func TestHMAGroupFilterAcceptsDenseEngineGeometryAfterIncompleteEvents(t *testing.T) {
	for _, engineBlockSize := range []int{16, 256} {
		t.Run(fmt.Sprintf("engine_block_size_%d", engineBlockSize), func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			pool, idx, tp := newTestPool(t, 64)
			recording := &recordingIndex{Index: idx}
			pool.index = recording
			groupIdx := 0
			for i := range 2 {
				pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
					BlockHashes: makeEngineKeys(1, uint64(1200+i)), Tokens: makeTokens(4),
					ParentHash: 999, GroupIdx: &groupIdx, KVCacheSpecKind: KVCacheSpecKindMlaAttention, BlockSize: 4,
				}}}, "pod-hma", "test-model")
			}
			assert.Zero(t, recording.getRequestKeyCalls)
			_, found := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
			require.False(t, found)

			// A smaller geometry learned by another producer must yield to the
			// dense engine stream, even when it differs from the router block size.
			pool.GroupCatalog().Learn("pod-hma", kvblock.GroupID(groupIdx), kvblock.GroupMetadata{
				Kind: string(KVCacheSpecKindMlaAttention), BlockSize: 4,
			})
			tokens := makeTokens(256)
			engineKeys := makeEngineKeys(len(tokens)/engineBlockSize, 1300)
			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
				BlockHashes: engineKeys, Tokens: tokens, GroupIdx: &groupIdx,
				KVCacheSpecKind: KVCacheSpecKindMlaAttention, BlockSize: engineBlockSize,
			}}}, "pod-hma", "test-model")
			meta, found := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
			require.True(t, found)
			assert.Equal(t, engineBlockSize, meta.BlockSize)
			keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
			require.NoError(t, err)
			result, err := idx.Lookup(ctx, keys, nil)
			require.NoError(t, err)
			for _, key := range keys {
				require.Len(t, result[key], 1)
				assert.Equal(t, kvblock.GroupID(groupIdx), result[key][0].GroupIdx)
			}
			for _, hash := range []uint64{1200, 1201} {
				_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", hash))
				assert.Error(t, err)
			}
		})
	}
}

func TestHMAGroupFilterChecksBackfilledKindBeforeParentLookup(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, _ := newTestPool(t, 64)
	recording := &recordingIndex{Index: idx}
	pool.index = recording
	groupIdx := 0
	pool.GroupCatalog().Learn("pod-hma", kvblock.GroupID(groupIdx), kvblock.GroupMetadata{
		Kind: string(KVCacheSpecKindMlaAttention), BlockSize: 256,
	})
	metric := metrics.KVEventStoresSkipped.WithLabelValues(string(KVCacheSpecKindMlaAttention), "conflicting_block_size")
	before := counterValue(t, metric)
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
		BlockHashes: makeEngineKeys(16, 1400), Tokens: makeTokens(64), ParentHash: 999,
		GroupIdx: &groupIdx, BlockSize: 4,
	}}}, "pod-hma", "test-model")
	assert.Zero(t, recording.getRequestKeyCalls)
	assert.Equal(t, 1.0, counterValue(t, metric)-before)
	meta, found := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
	require.True(t, found)
	assert.Equal(t, 256, meta.BlockSize)
}

func TestHMAGroupFilterInvalidGeometryDoesNotChangeMetadata(t *testing.T) {
	for _, known := range []bool{false, true} {
		for _, blockSize := range []int{0, -1} {
			t.Run(fmt.Sprintf("known_%t_block_size_%d", known, blockSize), func(t *testing.T) {
				ctx := logging.NewTestLoggerIntoContext(context.Background())
				pool, idx, _ := newTestPool(t, 64)
				recording := &recordingIndex{Index: idx}
				pool.index = recording
				groupIdx := 0
				if known {
					pool.GroupCatalog().Learn("pod-hma", kvblock.GroupID(groupIdx), kvblock.GroupMetadata{
						Kind: string(KVCacheSpecKindMlaAttention), BlockSize: 256,
					})
				}
				metric := metrics.KVEventStoresSkipped.WithLabelValues(string(KVCacheSpecKindMlaAttention), "invalid_block_size")
				before := counterValue(t, metric)
				pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
					BlockHashes: makeEngineKeys(1, 1500), Tokens: makeTokens(64), ParentHash: 999,
					GroupIdx: &groupIdx, KVCacheSpecKind: KVCacheSpecKindMlaAttention, BlockSize: blockSize,
				}}}, "pod-hma", "test-model")
				assert.Zero(t, recording.getRequestKeyCalls)
				assert.Equal(t, 1.0, counterValue(t, metric)-before)
				meta, found := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
				assert.Equal(t, known, found)
				if known {
					assert.Equal(t, 256, meta.BlockSize)
				}
			})
		}
	}
}

func TestHMAGroupOffloadPreservesGeometry(t *testing.T) {
	for _, blockSize := range []int{0, 4, 256} {
		for _, kind := range []KVCacheSpecKind{KVCacheSpecKindMlaAttention, ""} {
			t.Run(fmt.Sprintf("block_size_%d_kind_%s", blockSize, kind), func(t *testing.T) {
				ctx := logging.NewTestLoggerIntoContext(context.Background())
				pool, idx, tp := newTestPool(t, 64)
				groupIdx := 0
				engineKeys := makeEngineKeys(4, 1600)
				// Empty stores cannot establish the group's block geometry.
				pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
					BlockHashes: engineKeys, GroupIdx: &groupIdx, KVCacheSpecKind: kind,
					BlockSize: blockSize, DeviceTier: "CPU",
				}}}, "pod-hma", "test-model")
				_, found := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
				require.False(t, found)
				tokens := makeTokens(64)
				pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
					BlockHashes: engineKeys, Tokens: tokens, GroupIdx: &groupIdx,
					KVCacheSpecKind: KVCacheSpecKindMlaAttention, BlockSize: 16,
				}}}, "pod-hma", "test-model")
				pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
					BlockHashes: engineKeys, GroupIdx: &groupIdx, KVCacheSpecKind: kind,
					BlockSize: blockSize, DeviceTier: "CPU",
				}}}, "pod-hma", "test-model")
				meta, found := pool.GroupCatalog().Get("pod-hma", kvblock.GroupID(groupIdx))
				require.True(t, found)
				assert.Equal(t, 16, meta.BlockSize)
				keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
				require.NoError(t, err)
				result, err := idx.Lookup(ctx, keys, nil)
				require.NoError(t, err)
				for _, key := range keys {
					require.Len(t, result[key], 2)
					tiers := map[string]bool{}
					for _, entry := range result[key] {
						tiers[entry.DeviceTier] = true
					}
					assert.True(t, tiers["gpu"])
					assert.True(t, tiers["cpu"])
				}
			})
		}
	}
}

func TestHMAGroupFilterIgnoresRejectedGroupRemoval(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, _ := newTestPool(t, 16)
	recording := &recordingIndex{Index: idx}
	pool.index = recording
	groupIdx := 1

	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{
			BlockHashes:     makeEngineKeys(1, 980),
			Tokens:          makeTokens(64),
			GroupIdx:        &groupIdx,
			KVCacheSpecKind: KVCacheSpecKindSlidingWindowMla,
			BlockSize:       16,
		},
	}}, "pod-hma", "test-model")
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockRemovedEvent{
			BlockHashes: makeEngineKeys(1, 980),
			GroupIdx:    &groupIdx,
		},
	}}, "pod-hma", "test-model")

	assert.Zero(t, recording.evictCalls)
}

// TestHMAGroupLevelEviction_BlockRemoved verifies that a BlockRemoved event with GroupIdx
// performs a group-level eviction, leaving other groups intact.
func TestHMAGroupLevelEviction_BlockRemoved(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16)

	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 850)

	// Store two groups for the same block (simulates two BlockStored events)
	for _, g := range []int{0, 1} {
		gIdx := g
		batch := &EventBatch{
			Events: []GenericEvent{
				&BlockStoredEvent{
					BlockHashes:     engineKeys,
					Tokens:          tokens,
					ParentHash:      0,
					GroupIdx:        &gIdx,
					KVCacheSpecKind: KVCacheSpecKindFullAttention,
					BlockSize:       16,
				},
			},
		}
		pool.processEventBatch(ctx, batch, "pod-hma", "test-model")
	}

	canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)

	// Verify both groups present
	result, err := idx.Lookup(ctx, canonicalKeys, nil)
	require.NoError(t, err)
	for _, ck := range canonicalKeys {
		entries := result[ck]
		require.Len(t, entries, 2)
		assert.ElementsMatch(t, []kvblock.GroupID{0, 1}, []kvblock.GroupID{entries[0].GroupIdx, entries[1].GroupIdx})
	}

	// Evict group 0 only
	evictGroupIdx := 0
	removeBatch := &EventBatch{
		Events: []GenericEvent{
			&BlockRemovedEvent{
				BlockHashes: engineKeys,
				GroupIdx:    &evictGroupIdx,
			},
		},
	}
	pool.processEventBatch(ctx, removeBatch, "pod-hma", "test-model")

	// Group 1 should remain; group 0 should be gone
	result, err = idx.Lookup(ctx, canonicalKeys, nil)
	require.NoError(t, err)
	for _, ck := range canonicalKeys {
		entries := result[ck]
		require.Len(t, entries, 1, "pod should still be present after partial eviction")
		assert.True(t, entries[0].HasGroup)
		assert.Equal(t, kvblock.GroupID(1), entries[0].GroupIdx)
	}
}

// TestCanonicalWritePath_PartialBlockDrop verifies that tokens fewer than the canonical block
// size produce zero canonical keys and the event is silently skipped.
func TestCanonicalWritePath_PartialBlockDrop(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, _ := newTestPool(t, 64)

	// 48 tokens < canonical block size (64), so 0 canonical keys
	tokens := makeTokens(48)
	engineKeys := makeEngineKeys(3, 400) // 3 keys -> engine block size 16

	batch := &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: engineKeys,
				Tokens:      tokens,
				ParentHash:  0,
			},
		},
	}
	pool.processEventBatch(ctx, batch, "pod-partial", "test-model")

	// Verify nothing was added to the index
	result, err := idx.Lookup(ctx, []kvblock.BlockHash{kvblock.BlockHash(1)}, nil)
	require.NoError(t, err)
	assert.Empty(t, result[kvblock.BlockHash(1)])
}

// TestAllBlocksCleared_Dispatch verifies the pool wires AllBlocksCleared to
// Index.Clear: the event drops every entry for the emitting pod and leaves
// other pods untouched.
func TestAllBlocksCleared_Dispatch(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16)

	// Same tokens from two pods -> both pods land on the same canonical keys.
	tokens := makeTokens(64)
	storeBatch := func(base uint64) *EventBatch {
		return &EventBatch{
			Events: []GenericEvent{
				&BlockStoredEvent{
					BlockHashes: makeEngineKeys(4, base),
					Tokens:      tokens,
					ParentHash:  0,
				},
			},
		}
	}
	pool.processEventBatch(ctx, storeBatch(500), "pod-cleared", "test-model")
	pool.processEventBatch(ctx, storeBatch(900), "pod-kept", "test-model")

	canonicalKeys, err := tp.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.NotEmpty(t, canonicalKeys)

	clearBatch := &EventBatch{Events: []GenericEvent{&AllBlocksClearedEvent{}}}
	pool.processEventBatch(ctx, clearBatch, "pod-cleared", "test-model")

	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 1, "only the surviving pod should remain on key %s", ck)
		assert.Equal(t, "pod-kept", result[ck][0].PodIdentifier)
	}
}

// TestAllBlocksCleared_NamedTier verifies AllBlocksCleared with a device tier
// drops the pod's entries and reference counts on that tier and keeps both on
// its other tiers.
func TestAllBlocksCleared_NamedTier(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16)
	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 700)
	canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)

	store := func(tier string) GenericEvent {
		return &BlockStoredEvent{BlockHashes: engineKeys, Tokens: tokens, DeviceTier: tier}
	}
	remove := func(tier string) GenericEvent {
		return &BlockRemovedEvent{BlockHashes: engineKeys, DeviceTier: tier}
	}
	steps := []struct {
		name   string
		events []GenericEvent
		want   []string // tiers holding every block
	}{
		{"duplicate stores on two tiers", []GenericEvent{store("GPU"), store("GPU"), store("CPU"), store("CPU")}, []string{"gpu", "cpu"}},
		{"clear of one tier", []GenericEvent{&AllBlocksClearedEvent{DeviceTier: "GPU"}}, []string{"cpu"}},
		{"store on the cleared tier", []GenericEvent{store("GPU")}, []string{"gpu", "cpu"}},
		{"one remove on the cleared tier", []GenericEvent{remove("GPU")}, []string{"cpu"}},
		{"first of two removes on the kept tier", []GenericEvent{remove("CPU")}, []string{"cpu"}},
		{"second remove on the kept tier", []GenericEvent{remove("CPU")}, nil},
	}
	for _, step := range steps {
		pool.processEventBatch(ctx, &EventBatch{Events: step.events}, "pod-a", "test-model")
		for _, ck := range canonicalKeys {
			result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
			require.NoError(t, err)
			var tiers []string
			for _, entry := range result[ck] {
				tiers = append(tiers, entry.DeviceTier)
			}
			require.ElementsMatch(t, step.want, tiers, "%s: key %s", step.name, ck)
		}
	}
}

// TestPool_RetireResetDropsGroupCatalog verifies the two reset flavors differ
// in what per-pod state they keep:
//   - an in-stream reset (engine cache rebuild or snapshot reload) keeps
//     the learned group metadata
//   - a retire reset (the source's last subscriber is gone) drops it
func TestPool_RetireResetDropsGroupCatalog(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)

	groupIdx := 0
	learn := func(pod string) {
		pool.processEventBatch(ctx, &EventBatch{
			Events: []GenericEvent{
				&BlockStoredEvent{
					BlockHashes:     makeEngineKeys(1, 1),
					Tokens:          makeTokens(16),
					GroupIdx:        &groupIdx,
					KVCacheSpecKind: KVCacheSpecKindFullAttention,
					BlockSize:       16,
				},
			},
		}, pod, "test-model")
	}
	learn("pod-live")
	learn("pod-gone")

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@", SourceEndpoint: "pod-live", reset: true})
	_, ok := pool.GroupCatalog().Get("pod-live", kvblock.GroupID(0))
	require.True(t, ok, "in-stream reset must keep group metadata")

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@", SourceEndpoint: "pod-gone", reset: true, retire: true})
	_, ok = pool.GroupCatalog().Get("pod-gone", kvblock.GroupID(0))
	assert.False(t, ok, "retire reset must drop group metadata")
}

// TestPool_AllBlocksClearedResetsDedup verifies the filter is reset on
// AllBlocksCleared, so a post-clear store/remove cycle behaves freshly rather
// than carrying a stale reference that would suppress the remove. This is the
// regression guard for p.dedup.clear(); TestAllBlocksCleared_Dispatch only
// proves Index.Clear ran, not that the refcount state was reset.
func TestPool_AllBlocksClearedResetsDedup(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16)

	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 850)

	storeTwice := func() {
		for range 2 {
			pool.processEventBatch(ctx, &EventBatch{
				Events: []GenericEvent{
					&BlockStoredEvent{BlockHashes: engineKeys, Tokens: tokens, ParentHash: 0},
				},
			}, "pod-clr", "test-model")
		}
	}

	// Two stores -> reference count 2 -> would normally need two removes.
	storeTwice()

	// Clear wipes both the index and the dedup counts for the pod.
	pool.processEventBatch(ctx, &EventBatch{
		Events: []GenericEvent{&AllBlocksClearedEvent{}},
	}, "pod-clr", "test-model")

	// Re-establish a single reference after the clear.
	pool.processEventBatch(ctx, &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: engineKeys, Tokens: tokens, ParentHash: 0},
		},
	}, "pod-clr", "test-model")

	canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)

	// A single remove must now fully evict: if the pre-clear count of 2 had
	// survived, this remove would be suppressed and the blocks would linger.
	pool.processEventBatch(ctx, &EventBatch{
		Events: []GenericEvent{&BlockRemovedEvent{BlockHashes: engineKeys}},
	}, "pod-clr", "test-model")

	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		assert.Empty(t, result[ck], "single remove after clear must evict (dedup count was reset)")
	}
}

// TestPool_DuplicateStoreSurvivesFirstRemove is the end-to-end proof through
// processEventBatch with a real index: two overlapping chunks announce the same
// blocks, so the first BlockRemoved must not evict them and the second must.
func TestPool_DuplicateStoreSurvivesFirstRemove(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16)

	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 800)

	store := func() {
		pool.processEventBatch(ctx, &EventBatch{
			Events: []GenericEvent{
				&BlockStoredEvent{BlockHashes: engineKeys, Tokens: tokens, ParentHash: 0},
			},
		}, "pod-dup", "test-model")
	}
	remove := func() {
		pool.processEventBatch(ctx, &EventBatch{
			Events: []GenericEvent{
				&BlockRemovedEvent{BlockHashes: engineKeys},
			},
		}, "pod-dup", "test-model")
	}

	store() // overlapping chunk A announces these constituent hashes
	store() // overlapping chunk B re-announces the same hashes

	canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 4)

	// First remove (chunk A evicted) must NOT drop the blocks.
	remove()
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 1, "block must survive the first of two duplicate removes")
	}

	// Second remove (chunk B evicted) drops them.
	remove()
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		assert.Empty(t, result[ck], "block must be evicted after the second duplicate remove")
	}

	// Engine->request mapping should also be gone after full eviction.
	_, err = idx.GetRequestKey(ctx, ModelEngineKey("test-model", engineKeys[0]))
	assert.Error(t, err, "engine->request mapping should be removed after the second remove")
}

// TestPool_DuplicateCPUOffloadRemovalSurvivesFirstRemove exercises the
// offloading wiring end to end through processEventBatch: a CPU tier is
// established via the empty-token device-tier update path, re-announced by two
// overlapping chunks, and must require two CPU removes before the CPU entry is
// evicted — while the independently reference-counted GPU entry (never removed)
// is untouched throughout. This jointly exercises handleDeviceTierUpdate, the
// deviceTier normalization on both store and remove, and the dedup scope.
func TestPool_DuplicateCPUOffloadRemovalSurvivesFirstRemove(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16)

	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 900)

	// Step 1: GPU store with tokens establishes the engine->request mapping
	// that the empty-token CPU offload path resolves against.
	pool.processEventBatch(ctx, &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: engineKeys, Tokens: tokens, ParentHash: 0},
		},
	}, "pod-offload", "test-model")

	// Step 2: the same CPU offload (empty tokens, "CPU" tier) announced twice,
	// as two overlapping chunks would re-announce the shared constituent hashes.
	cpuStore := func() {
		pool.processEventBatch(ctx, &EventBatch{
			Events: []GenericEvent{
				&BlockStoredEvent{BlockHashes: engineKeys, Tokens: nil, ParentHash: 0, DeviceTier: "CPU"},
			},
		}, "pod-offload", "test-model")
	}
	cpuStore()
	cpuStore()

	canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, canonicalKeys, 4)

	// Both gpu and cpu entries should now exist for each canonical key.
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 2, "gpu and cpu entries should both exist after offload")
	}

	cpuRemove := func() {
		pool.processEventBatch(ctx, &EventBatch{
			Events: []GenericEvent{
				&BlockRemovedEvent{BlockHashes: engineKeys, DeviceTier: "CPU"},
			},
		}, "pod-offload", "test-model")
	}

	// Step 3: the first CPU remove (one overlapping chunk evicted) must be
	// suppressed — the cpu entry still has an outstanding reference.
	cpuRemove()
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 2, "cpu entry must survive the first of two duplicate CPU removes")
		tiers := map[string]bool{}
		for _, pe := range result[ck] {
			tiers[pe.DeviceTier] = true
		}
		assert.True(t, tiers["cpu"], "cpu entry should still be present after the first CPU remove")
		assert.True(t, tiers["gpu"], "gpu entry should be untouched")
	}

	// Step 4: the second CPU remove releases the last reference and evicts the
	// cpu entry; the gpu entry (never removed) must remain.
	cpuRemove()
	for _, ck := range canonicalKeys {
		result, err := idx.Lookup(ctx, []kvblock.BlockHash{ck}, nil)
		require.NoError(t, err)
		require.Len(t, result[ck], 1, "only the gpu entry should remain after the second CPU remove")
		assert.Equal(t, "gpu", result[ck][0].DeviceTier, "surviving entry must be the untouched gpu copy")
	}
}

// TestPool_OffloadedBlockIsRemovedByItsEngineKey offloads a block after its engine and another one have removed
// it from their GPUs. Every engine hashes the block differently, and the index keeps few unused engine keys.
func TestPool_OffloadedBlockIsRemovedByItsEngineKey(t *testing.T) {
	const canonicalBlockSize = 64
	for _, tc := range []struct {
		name                       string
		engineBlockSize, indexSize int
	}{
		{name: "equal_blocks", engineBlockSize: 64, indexSize: 3},
		{name: "smaller_engine_blocks", engineBlockSize: 16, indexSize: 12},
		{name: "larger_engine_blocks", engineBlockSize: 128, indexSize: 4},
	} {
		for _, withTokens := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s_with_tokens_%t", tc.name, withTokens), func(t *testing.T) {
				idx, err := kvblock.NewInMemoryIndex(&kvblock.InMemoryIndexConfig{Size: tc.indexSize, PodCacheSize: 5})
				require.NoError(t, err)
				tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: canonicalBlockSize, HashSeed: "test"})
				require.NoError(t, err)
				pool, err := NewPool(DefaultConfig(), idx, tp, nil)
				require.NoError(t, err)
				send := func(pod string, event GenericEvent) {
					pool.processEventBatch(t.Context(), &EventBatch{Events: []GenericEvent{event}}, pod, "test-model")
				}
				tokens := makeTokens(max(canonicalBlockSize, tc.engineBlockSize))
				hashes := func(seed uint64) []uint64 { return makeEngineKeys(len(tokens)/tc.engineBlockSize, 100*seed) }
				store := func(pod, tier string, seed uint64, tokens []uint32) {
					send(pod, &BlockStoredEvent{BlockHashes: hashes(seed), Tokens: tokens, BlockSize: tc.engineBlockSize, DeviceTier: tier})
				}

				store("pod-a", "GPU", 1, tokens)
				store("pod-b", "GPU", 2, tokens)
				store("pod-c", "GPU", 3, tokens)
				send("pod-a", &BlockRemovedEvent{BlockHashes: hashes(1), DeviceTier: "GPU"})
				send("pod-b", &BlockRemovedEvent{BlockHashes: hashes(2), DeviceTier: "GPU"})
				if withTokens {
					store("pod-a", "CPU", 1, tokens)
				} else {
					store("pod-a", "CPU", 1, nil)
				}
				other := make([]uint32, len(tokens))
				store("pod-d", "GPU", 4, other)
				store("pod-e", "GPU", 5, other)

				keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
				require.NoError(t, err)
				for _, key := range keys {
					require.Equal(t, map[string]bool{"cpu": true, "gpu": true}, entryTiers(t, idx, key))
				}
				send("pod-a", &BlockRemovedEvent{BlockHashes: hashes(1), DeviceTier: "CPU"})
				for _, key := range keys {
					require.Equal(t, map[string]bool{"gpu": true}, entryTiers(t, idx, key))
				}
			})
		}
	}
}

// TestBlockStoredEvent_TierStoreKeepsMappedRequestKeys stores an image block on
// the GPU tier, then the CPU tier stores the same blocks with tokens but without
// extra keys, as vLLM's offloading connector publishes them. The CPU store must
// add residency to the image-aware request keys, and a later GPU child of those
// blocks must chain from them.
func TestBlockStoredEvent_TierStoreKeepsMappedRequestKeys(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(192)
	engineKeys := makeEngineKeys(3, 700)
	extras := []*kvblock.BlockExtraFeatures{{MMHashes: []kvblock.MMHash{{Hash: "img-1"}}}, nil, nil}

	store := func(hashes []uint64, toks []uint32, parent uint64, extraKeys [][]any, tier string) {
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
			BlockHashes: hashes,
			Tokens:      toks,
			ParentHash:  parent,
			ExtraKeys:   extraKeys,
			DeviceTier:  tier,
		}}}, "pod-a", "test-model")
	}
	store(engineKeys[:2], tokens[:128], 0, [][]any{{"img-1"}, nil}, "GPU")
	store(engineKeys[:2], tokens[:128], 0, nil, "CPU")
	store(engineKeys[2:], tokens[128:], engineKeys[1], nil, "GPU")

	requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", extras)
	require.NoError(t, err)
	require.Len(t, requestKeys, 3)
	result, err := idx.Lookup(ctx, requestKeys, nil)
	require.NoError(t, err)
	for i, key := range requestKeys {
		tiers := map[string]bool{}
		for _, e := range result[key] {
			tiers[e.DeviceTier] = true
		}
		assert.True(t, tiers["gpu"], "block %d: image-aware key has no gpu entry", i)
		if i < 2 {
			assert.True(t, tiers["cpu"], "block %d: image-aware key has no cpu entry", i)
		}
	}

	imageless, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens[:128], "test-model", nil)
	require.NoError(t, err)
	result, err = idx.Lookup(ctx, imageless[:1], nil)
	require.NoError(t, err)
	assert.Empty(t, result[imageless[0]], "the CPU store indexed an image-less key for an image block")
}

// TestBlockStoredEvent_TierStoreForUnmappedKeysIndexesTokens checks that a CPU
// store with tokens for blocks the index has never mapped is indexed from its
// tokens.
func TestBlockStoredEvent_TierStoreForUnmappedKeysIndexesTokens(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(128)

	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
		BlockHashes: makeEngineKeys(2, 800),
		Tokens:      tokens,
		DeviceTier:  "CPU",
	}}}, "pod-a", "test-model")

	requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	result, err := idx.Lookup(ctx, requestKeys, nil)
	require.NoError(t, err)
	for i, key := range requestKeys {
		require.Len(t, result[key], 1, "block %d not indexed", i)
		assert.Equal(t, "cpu", result[key][0].DeviceTier)
	}
}

// TestBlockStoredEvent_TierStoreForPartlyMappedKeysIndexesTokens checks that a
// CPU store reaching past the blocks the index maps is indexed from its tokens,
// so the blocks the index has not seen gain an entry.
func TestBlockStoredEvent_TierStoreForPartlyMappedKeysIndexesTokens(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(128)
	engineKeys := makeEngineKeys(2, 820)

	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{BlockHashes: engineKeys[:1], Tokens: tokens[:64], DeviceTier: "GPU"},
		&BlockStoredEvent{BlockHashes: engineKeys, Tokens: tokens, DeviceTier: "CPU"},
	}}, "pod-a", "test-model")

	requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	result, err := idx.Lookup(ctx, requestKeys, nil)
	require.NoError(t, err)
	assert.Len(t, result[requestKeys[0]], 2, "mapped block: want a gpu and a cpu entry")
	require.Len(t, result[requestKeys[1]], 1, "unmapped block not indexed")
	assert.Equal(t, "cpu", result[requestKeys[1]][0].DeviceTier)
}

// TestBlockStoredEvent_TierStoreResolvesEngineKeysInOneLookup checks that a CPU
// store of mapped blocks resolves all of its engine keys in one index call.
func TestBlockStoredEvent_TierStoreResolvesEngineKeysInOneLookup(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64)
	recording := &recordingIndex{Index: idx}
	pool.index = recording
	tokens := makeTokens(256)
	engineKeys := makeEngineKeys(4, 850)

	for _, tier := range []string{"GPU", "CPU"} {
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
			BlockHashes: engineKeys,
			Tokens:      tokens,
			BlockSize:   64,
			DeviceTier:  tier,
		}}}, "pod-a", "test-model")
	}

	assert.Equal(t, 1, recording.getRequestKeysCalls)
	assert.Zero(t, recording.getRequestKeyCalls)
	requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	result, err := idx.Lookup(ctx, requestKeys, nil)
	require.NoError(t, err)
	for i, key := range requestKeys {
		assert.Len(t, result[key], 2, "block %d: want a gpu and a cpu entry", i)
	}
}

// entryTiers returns the device tiers of the entries the index holds for key.
// Lookup stops at the first key without entries, so each key is looked up alone.
func entryTiers(t *testing.T, idx kvblock.Index, key kvblock.BlockHash) map[string]bool {
	t.Helper()
	result, err := idx.Lookup(context.Background(), []kvblock.BlockHash{key}, nil)
	require.NoError(t, err)
	tiers := map[string]bool{}
	for _, e := range result[key] {
		tiers[e.DeviceTier] = true
	}
	return tiers
}

// TestBlockStoredEvent_TierStoreKeepsImageKeys stores image blocks on the GPU
// tier, replays CPU stores of some of their engine blocks without extra keys,
// then evicts the GPU blocks. The CPU stores add their entry to the image's
// request keys, none of them indexes an image-less key, and the eviction
// leaves the CPU entries.
func TestBlockStoredEvent_TierStoreKeepsImageKeys(t *testing.T) {
	const canonicalBlockSize = 64
	tests := []struct {
		name            string
		engineBlockSize int
		// gpuBlocks is the number of engine blocks the GPU store holds.
		gpuBlocks int
		// imageBlocks lists the engine blocks whose extra keys hold the image.
		// Every block holds it when empty.
		imageBlocks []int
		// cpuStores holds one [first, end) engine block range per CPU event. A
		// store that starts inside a canonical block follows the stores of that
		// block's earlier engine blocks, so the CPU tier holds every engine
		// block of a canonical block it completes.
		cpuStores [][2]int
		// wantCPU lists the canonical blocks that end with a CPU entry.
		wantCPU []int
	}{
		{name: "first_canonical_block", engineBlockSize: 64, gpuBlocks: 2, cpuStores: [][2]int{{0, 1}}, wantCPU: []int{0}},
		{name: "second_canonical_block", engineBlockSize: 64, gpuBlocks: 2, cpuStores: [][2]int{{1, 2}}, wantCPU: []int{1}},
		{name: "one_event_per_canonical_block", engineBlockSize: 64, gpuBlocks: 2, cpuStores: [][2]int{{0, 1}, {1, 2}}, wantCPU: []int{0, 1}},
		{name: "two_canonical_blocks", engineBlockSize: 64, gpuBlocks: 2, cpuStores: [][2]int{{0, 2}}, wantCPU: []int{0, 1}},
		{name: "engine_block_of_two_canonical_blocks", engineBlockSize: 128, gpuBlocks: 1, cpuStores: [][2]int{{0, 1}}, wantCPU: []int{0, 1}},
		{name: "sub_blocks_short_of_a_boundary", engineBlockSize: 16, gpuBlocks: 8, cpuStores: [][2]int{{0, 3}}},
		{name: "sub_block_ending_a_canonical_block", engineBlockSize: 16, gpuBlocks: 8, cpuStores: [][2]int{{0, 3}, {3, 4}}, wantCPU: []int{0}},
		{name: "one_event_per_sub_block", engineBlockSize: 16, gpuBlocks: 8, cpuStores: [][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 4}}, wantCPU: []int{0}},
		{name: "sub_blocks_across_a_boundary", engineBlockSize: 16, gpuBlocks: 8, cpuStores: [][2]int{{0, 2}, {2, 6}}, wantCPU: []int{0}},
		{name: "sub_blocks_of_a_canonical_block", engineBlockSize: 16, gpuBlocks: 8, cpuStores: [][2]int{{0, 4}}, wantCPU: []int{0}},
		{name: "sub_blocks_with_a_trailing_partial_block", engineBlockSize: 16, gpuBlocks: 8, cpuStores: [][2]int{{0, 6}}, wantCPU: []int{0}},
		{name: "sub_blocks_past_the_last_mapped_block", engineBlockSize: 16, gpuBlocks: 6, cpuStores: [][2]int{{0, 6}}, wantCPU: []int{0}},
		{name: "sub_blocks_with_a_leading_partial_block", engineBlockSize: 16, gpuBlocks: 8, cpuStores: [][2]int{{0, 2}, {2, 8}}, wantCPU: []int{0, 1}},
		{name: "sub_blocks_of_the_second_canonical_block", engineBlockSize: 16, gpuBlocks: 8, cpuStores: [][2]int{{4, 8}}, wantCPU: []int{1}},
		{name: "sub_blocks_of_two_canonical_blocks", engineBlockSize: 16, gpuBlocks: 8, cpuStores: [][2]int{{0, 8}}, wantCPU: []int{0, 1}},
		{
			name: "image_in_the_last_sub_block_only", engineBlockSize: 16, gpuBlocks: 8, imageBlocks: []int{3},
			cpuStores: [][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 4}}, wantCPU: []int{0},
		},
		{
			name: "image_in_the_last_sub_block_of_one_event", engineBlockSize: 16, gpuBlocks: 8, imageBlocks: []int{3},
			cpuStores: [][2]int{{0, 8}}, wantCPU: []int{0, 1},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			pool, idx, tp := newTestPool(t, canonicalBlockSize)
			tokens := makeTokens(2 * canonicalBlockSize)
			hashes := makeEngineKeys(len(tokens)/tt.engineBlockSize, 900)
			image := &kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{{Hash: "img-1"}}}
			extraKeys := make([][]any, len(hashes))
			// features holds the extra features of each canonical block.
			features := make([]*kvblock.BlockExtraFeatures, len(tokens)/canonicalBlockSize)
			for i := range extraKeys {
				if len(tt.imageBlocks) > 0 && !slices.Contains(tt.imageBlocks, i) {
					continue
				}
				extraKeys[i] = []any{"img-1"}
				first := i * tt.engineBlockSize / canonicalBlockSize
				last := ((i+1)*tt.engineBlockSize - 1) / canonicalBlockSize
				for c := first; c <= last; c++ {
					features[c] = image
				}
			}

			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
				BlockHashes: hashes[:tt.gpuBlocks],
				Tokens:      tokens[:tt.gpuBlocks*tt.engineBlockSize],
				BlockSize:   tt.engineBlockSize,
				ExtraKeys:   extraKeys[:tt.gpuBlocks],
				DeviceTier:  "GPU",
			}}}, "pod-a", "test-model")
			for _, blocks := range tt.cpuStores {
				var parent uint64
				if blocks[0] > 0 {
					parent = hashes[blocks[0]-1]
				}
				pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
					BlockHashes: hashes[blocks[0]:blocks[1]],
					Tokens:      tokens[blocks[0]*tt.engineBlockSize : blocks[1]*tt.engineBlockSize],
					ParentHash:  parent,
					BlockSize:   tt.engineBlockSize,
					DeviceTier:  "CPU",
				}}}, "pod-a", "test-model")
			}

			requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", features)
			require.NoError(t, err)
			require.Len(t, requestKeys, 2)
			imageless, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
			require.NoError(t, err)

			for i, key := range requestKeys {
				tiers := entryTiers(t, idx, key)
				gpuHolds := (i+1)*canonicalBlockSize <= tt.gpuBlocks*tt.engineBlockSize
				assert.Equal(t, gpuHolds, tiers["gpu"], "canonical block %d gpu entry", i)
				assert.Equal(t, slices.Contains(tt.wantCPU, i), tiers["cpu"], "canonical block %d cpu entry", i)
			}
			for i, key := range imageless {
				assert.Empty(t, entryTiers(t, idx, key), "a CPU store indexed the image-less key of canonical block %d", i)
			}

			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockRemovedEvent{
				BlockHashes: hashes[:tt.gpuBlocks],
				DeviceTier:  "GPU",
			}}}, "pod-a", "test-model")

			for i, key := range requestKeys {
				tiers := entryTiers(t, idx, key)
				assert.False(t, tiers["gpu"], "canonical block %d gpu entry after the GPU eviction", i)
				assert.Equal(t, slices.Contains(tt.wantCPU, i), tiers["cpu"],
					"canonical block %d cpu entry after the GPU eviction", i)
			}
		})
	}
}

// TestBlockStoredEvent_SubCanonicalTierStoreWithoutAnchorsKeepsMappedKeys
// stores image blocks smaller than the canonical block on the GPU tier, then
// replays a CPU store of them without extra keys on a pool that shares the
// index and holds no anchors, as after a restart. The CPU store adds its entry
// to the image's request key and indexes no image-less key.
func TestBlockStoredEvent_SubCanonicalTierStoreWithoutAnchorsKeepsMappedKeys(t *testing.T) {
	const (
		canonicalBlockSize = 64
		engineBlockSize    = 16
	)
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	first, idx, tp := newTestPool(t, canonicalBlockSize)
	tokens := makeTokens(canonicalBlockSize)
	hashes := makeEngineKeys(len(tokens)/engineBlockSize, 900)
	extraKeys := make([][]any, len(hashes))
	extraKeys[len(hashes)-1] = []any{"img-1"}
	first.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
		BlockHashes: hashes,
		Tokens:      tokens,
		BlockSize:   engineBlockSize,
		ExtraKeys:   extraKeys,
		DeviceTier:  "GPU",
	}}}, "pod-a", "test-model")

	restarted, err := NewPool(DefaultConfig(), idx, tp, nil)
	require.NoError(t, err)
	restarted.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
		BlockHashes: hashes,
		Tokens:      tokens,
		BlockSize:   engineBlockSize,
		DeviceTier:  "CPU",
	}}}, "pod-a", "test-model")

	image := &kvblock.BlockExtraFeatures{MMHashes: []kvblock.MMHash{{Hash: "img-1"}}}
	requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model",
		[]*kvblock.BlockExtraFeatures{image})
	require.NoError(t, err)
	require.Len(t, requestKeys, 1)
	assert.Equal(t, map[string]bool{"gpu": true, "cpu": true}, entryTiers(t, idx, requestKeys[0]))

	imageless, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, imageless, 1)
	assert.Empty(t, entryTiers(t, idx, imageless[0]), "the CPU store indexed the image-less key")
}

// TestBlockStoredEvent_TierStoreBelowACanonicalBlockSkipsTheLookup checks that
// a CPU store with fewer tokens than a canonical block, which can hold no whole
// block, does not query the index for its engine keys.
func TestBlockStoredEvent_TierStoreBelowACanonicalBlockSkipsTheLookup(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, _ := newTestPool(t, 64)
	recording := &recordingIndex{Index: idx}
	pool.index = recording

	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
		BlockHashes: makeEngineKeys(1, 870),
		Tokens:      makeTokens(40),
		BlockSize:   64,
		DeviceTier:  "CPU",
	}}}, "pod-a", "test-model")

	assert.Zero(t, recording.getRequestKeysCalls)
}

// TestPool_DeviceTierUpdateWithNoResolvedKeysDoesNotTrack pins the contract of
// handleDeviceTierUpdate's bool return: a CPU offload for engine keys that were
// never stored resolves nothing, so the store must NOT be reference-counted.
// A subsequent remove then passes straight through (forwarded, not suppressed).
func TestPool_DeviceTierUpdateWithNoResolvedKeysDoesNotTrack(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)

	engineKeys := makeEngineKeys(4, 950) // never stored -> nothing resolves
	skipped := metrics.KVEventStoresSkipped.WithLabelValues(cacheKindLabel(""), "unresolved_blocks")
	before := counterValue(t, skipped)

	// CPU offload (empty tokens) for unknown engine keys: handleDeviceTierUpdate
	// returns false, so trackStore must not be called.
	pool.processEventBatch(ctx, &EventBatch{
		Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: engineKeys, Tokens: nil, ParentHash: 0, DeviceTier: "CPU"},
		},
	}, "pod-noresolve", "test-model")
	assert.Equal(t, 1.0, counterValue(t, skipped)-before)

	// The dedup filter must hold no references for these hashes, so a remove on
	// the same scope passes through unchanged (nothing was tracked to suppress).
	scope := blockScope{
		podIdentifier:    "pod-noresolve",
		deviceTier:       "cpu",
		groupIdx:         noGroupIdx,
		dataParallelRank: noDataParallelRank,
	}
	kept, _ := pool.dedup.filterRemove(scope, engineKeys, false)
	assert.Equal(t, engineKeys, kept,
		"a device-tier update that resolved no keys must not be tracked; the remove passes through")
}

// failingAddIndex is an index whose writes fail once err is set.
type failingAddIndex struct {
	kvblock.Index
	err error
}

func (i *failingAddIndex) Add(
	ctx context.Context, engineKeys, requestKeys []kvblock.BlockHash, entries []kvblock.PodEntry,
	geometry ...kvblock.EngineGeometry,
) error {
	if i.err != nil {
		return i.err
	}
	return i.Index.Add(ctx, engineKeys, requestKeys, entries, geometry...)
}

// A CPU offload of mapped blocks whose index write fails is not an offload of
// unknown blocks.
func TestPool_DeviceTierUpdateWriteFailureIsNotUnresolved(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	_, idx, tp := newTestPool(t, 16)
	failing := &failingAddIndex{Index: idx}
	pool, err := NewPool(DefaultConfig(), failing, tp, nil)
	require.NoError(t, err)

	engineKeys := makeEngineKeys(4, 960)
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{BlockHashes: engineKeys, Tokens: makeTokens(64)},
	}}, "pod-write-failure", "test-model")
	_, err = idx.GetRequestKey(ctx, ModelEngineKey("test-model", engineKeys[0]))
	require.NoError(t, err)

	skipped := metrics.KVEventStoresSkipped.WithLabelValues(cacheKindLabel(""), "unresolved_blocks")
	before := counterValue(t, skipped)
	failing.err = errors.New("write failed")
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{BlockHashes: engineKeys, DeviceTier: "CPU"},
	}}, "pod-write-failure", "test-model")
	assert.Zero(t, counterValue(t, skipped)-before)
}

// TestPool_DedupMetricsCountBlockHashes verifies the dedup counters record the
// number of constituent block hashes (not BlockRemoved events): two stores
// establish refcount 2 over 4 hashes, so the first remove suppresses all 4 and
// the second forwards all 4. The counters are process-wide globals, so the
// assertions use deltas from a captured baseline.
func TestPool_DedupMetricsCountBlockHashes(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)

	tokens := makeTokens(64)
	engineKeys := makeEngineKeys(4, 990)

	store := func() {
		pool.processEventBatch(ctx, &EventBatch{
			Events: []GenericEvent{
				&BlockStoredEvent{BlockHashes: engineKeys, Tokens: tokens, ParentHash: 0},
			},
		}, "pod-metrics", "test-model")
	}
	remove := func() {
		pool.processEventBatch(ctx, &EventBatch{
			Events: []GenericEvent{
				&BlockRemovedEvent{BlockHashes: engineKeys},
			},
		}, "pod-metrics", "test-model")
	}

	suppressedBefore := counterValue(t, metrics.DedupRemovedHashesSuppressed)
	forwardedBefore := counterValue(t, metrics.DedupRemovedHashesForwarded)

	store()  // overlapping chunk A
	store()  // overlapping chunk B -> refcount 2 for each of the 4 hashes
	remove() // first remove: all 4 hashes suppressed (2 -> 1)
	remove() // second remove: all 4 hashes forwarded (1 -> 0)

	assert.Equal(t, 4.0, counterValue(t, metrics.DedupRemovedHashesSuppressed)-suppressedBefore,
		"first of two duplicate removes must suppress all 4 constituent block hashes")
	assert.Equal(t, 4.0, counterValue(t, metrics.DedupRemovedHashesForwarded)-forwardedBefore,
		"second remove must forward all 4 constituent block hashes")
}

// stubAdapter is a minimal EngineAdapter that shards every message onto the
// same key and decodes to an empty batch, so tasks flow through the pool
// without exercising any engine-specific parsing.
type stubAdapter struct{}

func (stubAdapter) ParseMessage(_ *RawMessage) (string, string, EventBatch, error) {
	return "pod-1", "model-1", EventBatch{}, nil
}

func (stubAdapter) ShardingKey(_ *RawMessage) string { return "pod-1" }

// skippedTagsAdapter decodes every message to a batch with no events and the
// configured skipped tags.
type skippedTagsAdapter struct {
	tags []string
}

func (a *skippedTagsAdapter) ParseMessage(*RawMessage) (string, string, EventBatch, error) {
	return "pod-1", "model-1", EventBatch{SkippedTags: a.tags}, nil
}

func (a *skippedTagsAdapter) ShardingKey(*RawMessage) string { return "pod-1" }

// TestProcessRawMessage_ReportsSkippedTags verifies that every skipped event is
// counted under its tag while the log line appears once per tag per pool.
func TestProcessRawMessage_ReportsSkippedTags(t *testing.T) {
	const tagA, tagB = "PoolTestUnknownA", "PoolTestUnknownB"

	// The default funcr verbosity drops V(1) and above, so a captured line
	// was logged at the level operators see without raising verbosity.
	var skipLogs []string
	logger := funcr.New(func(_, args string) {
		if strings.Contains(args, "Skipping KV events with an unknown tag") {
			skipLogs = append(skipLogs, args)
		}
	}, funcr.Options{})
	ctx := log.IntoContext(context.Background(), logger)

	skipped := func(tag string) float64 {
		return counterValue(t, metrics.KVEventUnknownTagsSkipped.WithLabelValues(tag))
	}
	beforeA, beforeB := skipped(tagA), skipped(tagB)

	adapter := &skippedTagsAdapter{tags: []string{tagA, tagB, tagA}}
	pool, _, _ := newTestPool(t, 4)
	pool.adapter = adapter

	msg := &RawMessage{Topic: "kv@pod-1@model-1"}
	pool.processRawMessage(ctx, msg)
	pool.processRawMessage(ctx, msg)

	assert.Equal(t, 4.0, skipped(tagA)-beforeA)
	assert.Equal(t, 2.0, skipped(tagB)-beforeB)

	require.Len(t, skipLogs, 2, "each tag is logged once across both messages")
	assert.Contains(t, skipLogs[0], `"tag"="`+tagA+`"`)
	assert.Contains(t, skipLogs[0], `"podIdentifier"="pod-1"`)
	assert.Contains(t, skipLogs[0], `"modelName"="model-1"`)
	assert.Contains(t, skipLogs[1], `"tag"="`+tagB+`"`)

	other, _, _ := newTestPool(t, 4)
	other.adapter = adapter
	other.processRawMessage(ctx, msg)
	assert.Len(t, skipLogs, 4, "a new pool logs each tag again")
}

// A non-positive worker count leaves no shard for AddTask to select; the
// first event would divide by zero in the subscriber goroutine. The
// constructor rejects such configs instead of building the pool.
func TestNewPool_RejectsNonPositiveConcurrency(t *testing.T) {
	for _, concurrency := range []int{0, -1} {
		cfg := DefaultConfig()
		cfg.Concurrency = concurrency

		_, err := NewPool(cfg, nil, nil, nil)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "concurrency")
	}
}

func TestNewPool_RejectsNegativeGRPCBasePort(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PodDiscoveryConfig.GrpcBasePort = -1

	_, err := NewPool(cfg, nil, nil, nil)
	require.ErrorContains(t, err, "podDiscoveryConfig.grpcBasePort")
}

func TestNewPool_MaxConcurrentReplays(t *testing.T) {
	cfg := DefaultConfig()
	cfg.PodDiscoveryConfig.MaxConcurrentReplays = -1
	_, err := NewPool(cfg, nil, nil, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "maxConcurrentReplays")

	for _, tc := range []struct {
		configured, slots int
	}{{0, defaultMaxConcurrentReplays}, {3, 3}} {
		cfg := DefaultConfig()
		cfg.PodDiscoveryConfig.MaxConcurrentReplays = tc.configured
		pool, err := NewPool(cfg, nil, nil, nil)
		require.NoError(t, err)
		assert.True(t, pool.replayLimiter.TryAcquire(int64(tc.slots)))
		assert.False(t, pool.replayLimiter.TryAcquire(1), "configured %d", tc.configured)
	}
}

// More subscribers than replay slots all fetch their snapshots when each
// fetch fits the snapshot timeout and the wait for a slot does not.
func TestFetchSnapshot_SlotWaitDoesNotCountAgainstTimeout(t *testing.T) {
	const (
		subscribers = 8
		slots       = 2
		loadTime    = 200 * time.Millisecond
	)
	cfg := DefaultConfig()
	cfg.PodDiscoveryConfig.MaxConcurrentReplays = slots
	p, err := NewPool(cfg, nil, nil, nil)
	require.NoError(t, err)
	// The fourth round of fetches waits longer than this for a slot.
	p.snapshotTimeout = 500 * time.Millisecond

	var inFlight, peak atomic.Int32
	errs := make([]error, subscribers)
	var wg sync.WaitGroup
	for i := range subscribers {
		rep := zmq4.NewRep(t.Context())
		require.NoError(t, rep.Listen("tcp://127.0.0.1:0"))
		t.Cleanup(func() { _ = rep.Close() })
		go func() {
			for {
				if _, err := rep.Recv(); err != nil {
					return
				}
				n := inFlight.Add(1)
				for prev := peak.Load(); n > prev && !peak.CompareAndSwap(prev, n); prev = peak.Load() {
				}
				select {
				case <-time.After(loadTime):
				case <-t.Context().Done():
					return
				}
				inFlight.Add(-1)
				if err := rep.Send(zmq4.NewMsgFrom(make([]byte, 8), make([]byte, publisherIDSize))); err != nil {
					return
				}
			}
		}()
		z := newZMQSubscriber(p, fmt.Sprintf("pod-%d", i), "", "", "tcp://"+rep.Addr().String(), "", true)
		wg.Go(func() { _, _, _, errs[i] = z.fetchSnapshot(t.Context()) })
	}
	wg.Wait()

	for i, err := range errs {
		assert.NoError(t, err, "subscriber %d", i)
	}
	assert.Equal(t, int32(slots), peak.Load(), "loads in flight must not exceed the configured slots")
}

// TestPool_QueueDepthAccounting verifies that the queue depth gauge tracks
// enqueues and dequeues, and is reset once the pool shuts down.
func TestPool_QueueDepthAccounting(t *testing.T) {
	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)

	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: 4, HashSeed: "test",
	})
	require.NoError(t, err)

	cfg := DefaultConfig()
	cfg.Concurrency = 2
	pool, err := NewPool(cfg, idx, tp, stubAdapter{})
	require.NoError(t, err)

	const tasks = 3
	for i := range uint64(tasks) {
		pool.AddTask(&RawMessage{Topic: "kv@pod-1@model-1", Sequence: i})
	}

	assert.Equal(t, int64(tasks), pool.queueDepth.Load(), "every enqueued task must be counted")
	assert.InDelta(t, float64(tasks), gaugeValue(t, metrics.PoolQueueDepth), 0.001)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	pool.Start(ctx)

	assert.Eventually(t, func() bool {
		return pool.queueDepth.Load() == 0
	}, 5*time.Second, 10*time.Millisecond, "workers must decrement the depth as tasks drain")

	pool.Shutdown(ctx)
	assert.Equal(t, int64(0), pool.queueDepth.Load())
	assert.InDelta(t, 0.0, gaugeValue(t, metrics.PoolQueueDepth), 0.001)
	assert.InDelta(t, float64(cfg.Concurrency), gaugeValue(t, metrics.PoolCapacity), 0.001)
}

// gaugeValue reads the current value of a prometheus.Gauge without touching the
// global registry.
func gaugeValue(t *testing.T, g prometheus.Gauge) float64 {
	t.Helper()
	var m dto.Metric
	require.NoError(t, g.Write(&m))
	return m.GetGauge().GetValue()
}

// counterValue reads the current value of a plain prometheus.Counter without
// touching the global registry, using the same dto.Metric.Write pattern as
// pkg/kvcache/metrics.logMetrics.
func counterValue(t *testing.T, c prometheus.Counter) float64 {
	t.Helper()
	var m dto.Metric
	require.NoError(t, c.Write(&m))
	return m.GetCounter().GetValue()
}

func TestBlockStoredEvent_LoRAExtraKeysMatchRequestKeys(t *testing.T) {
	adapter := "adapter-1"
	mm := func(hashes ...string) *kvblock.BlockExtraFeatures {
		f := &kvblock.BlockExtraFeatures{}
		for _, h := range hashes {
			f.MMHashes = append(f.MMHashes, kvblock.MMHash{Hash: h})
		}
		return f
	}

	for _, tt := range []struct {
		name          string
		loraName      *string
		extraKeys     [][]any
		requestModel  string
		requestExtras []*kvblock.BlockExtraFeatures
	}{
		{
			name:         "base model",
			requestModel: "test-model",
		},
		{
			name:         "adapter",
			loraName:     &adapter,
			extraKeys:    [][]any{{adapter}, {adapter}},
			requestModel: adapter,
		},
		{
			name:          "adapter with cache salt",
			loraName:      &adapter,
			extraKeys:     [][]any{{adapter, "salt-1"}, {adapter}},
			requestModel:  adapter,
			requestExtras: []*kvblock.BlockExtraFeatures{mm("salt-1"), nil},
		},
		{
			name:          "adapter with an image",
			loraName:      &adapter,
			extraKeys:     [][]any{{adapter, "img-1"}, {adapter}},
			requestModel:  adapter,
			requestExtras: []*kvblock.BlockExtraFeatures{mm("img-1"), nil},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			pool, idx, tp := newTestPool(t, 64)
			tokens := makeTokens(128)

			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
				BlockHashes: makeEngineKeys(2, 500),
				Tokens:      tokens,
				LoraName:    tt.loraName,
				ExtraKeys:   tt.extraKeys,
			}}}, "pod-a", "test-model")

			requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, tt.requestModel, tt.requestExtras)
			require.NoError(t, err)
			require.Len(t, requestKeys, 2)
			result, err := idx.Lookup(ctx, requestKeys, nil)
			require.NoError(t, err)
			for _, key := range requestKeys {
				require.Len(t, result[key], 1, "request key %d not indexed for pod-a", key)
				assert.Equal(t, "pod-a", result[key][0].PodIdentifier)
			}
		})
	}
}

// TestBlockStoredEvent_CacheSaltSeparatesEntries stores the same tokens under
// two salts, in the first-block extra-keys layout the SGLang and vLLM adapters
// emit, and checks that each salt's request keys resolve only to its own pod.
func TestBlockStoredEvent_CacheSaltSeparatesEntries(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 64)
	tokens := makeTokens(128)

	saltedExtras := func(salt string) []*kvblock.BlockExtraFeatures {
		return []*kvblock.BlockExtraFeatures{{MMHashes: []kvblock.MMHash{{Hash: salt}}}, nil}
	}

	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
		BlockHashes: makeEngineKeys(2, 500),
		Tokens:      tokens,
		ExtraKeys:   [][]any{{"salt-a"}, nil},
	}}}, "pod-a", "test-model")
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
		BlockHashes: makeEngineKeys(2, 600),
		Tokens:      tokens,
		ExtraKeys:   [][]any{{"salt-b"}, nil},
	}}}, "pod-b", "test-model")

	keysA, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", saltedExtras("salt-a"))
	require.NoError(t, err)
	keysB, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", saltedExtras("salt-b"))
	require.NoError(t, err)
	unsalted, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
	require.NoError(t, err)
	require.Len(t, keysA, 2)
	require.Len(t, keysB, 2)
	for i := range keysA {
		assert.NotEqual(t, keysA[i], keysB[i], "block %d shares a key across salts", i)
	}

	for pod, keys := range map[string][]kvblock.BlockHash{"pod-a": keysA, "pod-b": keysB} {
		result, err := idx.Lookup(ctx, keys, nil)
		require.NoError(t, err)
		for _, key := range keys {
			require.Len(t, result[key], 1, "request key %d for %s", key, pod)
			assert.Equal(t, pod, result[key][0].PodIdentifier)
		}
	}

	result, err := idx.Lookup(ctx, unsalted, nil)
	require.NoError(t, err)
	for _, key := range unsalted {
		assert.Empty(t, result[key], "unsalted request key %d matched a salted block", key)
	}
}

// A parent ending inside a canonical block cannot supply a residual when
// its engine page size does not divide the canonical block size.
func TestProcessEventBatch_UnresolvedSubCanonicalParent(t *testing.T) {
	groupIdx := 5
	tests := []struct {
		name       string
		events     []GenericEvent
		childHash  uint64
		wantReason string
	}{
		{
			name: "non_dividing_sub_canonical_child_of_mid_block_parent",
			events: []GenericEvent{
				&BlockStoredEvent{
					BlockHashes:     []uint64{7001},
					Tokens:          makeTokens(24),
					GroupIdx:        &groupIdx,
					KVCacheSpecKind: KVCacheSpecKindFullAttention,
					BlockSize:       24,
				},
				&BlockStoredEvent{
					BlockHashes:     []uint64{7002, 7003, 7004},
					Tokens:          makeTokens(96)[24:],
					ParentHash:      7001,
					GroupIdx:        &groupIdx,
					KVCacheSpecKind: KVCacheSpecKindFullAttention,
					BlockSize:       24,
				},
			},
			childHash:  7002,
			wantReason: "unresolved_sub_canonical_parent",
		},
		{
			name: "sub_canonical_child_of_an_unknown_parent_with_kind_from_its_group",
			events: []GenericEvent{
				&BlockStoredEvent{
					BlockHashes:     []uint64{7101, 7102, 7103, 7104},
					Tokens:          makeTokens(64),
					GroupIdx:        &groupIdx,
					KVCacheSpecKind: KVCacheSpecKindFullAttention,
					BlockSize:       16,
				},
				&BlockStoredEvent{
					BlockHashes: []uint64{7106, 7107, 7108, 7109},
					Tokens:      makeTokens(144)[80:],
					ParentHash:  7105,
					GroupIdx:    &groupIdx,
					BlockSize:   16,
				},
			},
			childHash:  7109,
			wantReason: "unresolved_sub_canonical_parent",
		},
		{
			name: "canonical-size child of an unknown parent",
			events: []GenericEvent{
				&BlockStoredEvent{
					BlockHashes:     []uint64{8002},
					Tokens:          makeTokens(64),
					ParentHash:      8001,
					GroupIdx:        &groupIdx,
					KVCacheSpecKind: KVCacheSpecKindFullAttention,
					BlockSize:       64,
				},
			},
			childHash:  8002,
			wantReason: "unresolved_parent",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			pool, idx, _ := newTestPool(t, 64)
			skipped := metrics.KVEventStoresSkipped.WithLabelValues(
				cacheKindLabel(KVCacheSpecKindFullAttention), tt.wantReason)
			before := counterValue(t, skipped)

			pool.processEventBatch(ctx, &EventBatch{Events: tt.events}, "pod-a", "test-model")

			assert.Equal(t, 1.0, counterValue(t, skipped)-before)
			_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", tt.childHash))
			assert.Error(t, err, "a store with an unresolved parent is not indexed")
		})
	}
}

func TestProcessEventBatch_LoRA(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, idx, tp := newTestPool(t, 16)

	tokensA := makeTokens(16)
	tokensB := makeTokens(32)[16:]
	tokensC := makeTokens(48)[32:]

	loraID := 1
	loraName := "sql-lora"
	emptyName := ""

	skippedMetric := metrics.KVEventStoresSkipped.WithLabelValues(
		cacheKindLabel(""), "unresolved_lora_adapter")
	beforeSkipped := counterValue(t, skippedMetric)

	// 1. Base-model event: LoraID == nil. Must be indexed under base model.
	baseEvent := &BlockStoredEvent{
		BlockHashes: []uint64{1001},
		Tokens:      tokensA,
		BlockSize:   16,
	}
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{baseEvent}}, "pod-a", "test-model")

	baseKeysA, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokensA, "test-model", nil)
	require.NoError(t, err)
	lookupA, err := idx.Lookup(ctx, baseKeysA, nil)
	require.NoError(t, err)
	assert.NotEmpty(t, lookupA[baseKeysA[0]], "base-model event must be indexed under base model")

	// 2. Unresolved LoRA events: LoraID != nil and (LoraName == nil or empty).
	// Must NOT be indexed under base model or adapter, and must increment skipped metric.
	unresolvedEvents := []GenericEvent{
		&BlockStoredEvent{
			BlockHashes: []uint64{2001},
			Tokens:      tokensB,
			BlockSize:   16,
			LoraID:      &loraID,
			LoraName:    nil,
		},
		&BlockStoredEvent{
			BlockHashes: []uint64{2002},
			Tokens:      tokensB,
			BlockSize:   16,
			LoraID:      &loraID,
			LoraName:    &emptyName,
		},
	}
	pool.processEventBatch(ctx, &EventBatch{Events: unresolvedEvents}, "pod-a", "test-model")

	assert.Equal(t, 2.0, counterValue(t, skippedMetric)-beforeSkipped,
		"unresolved LoRA events must increment skipped metric")

	_, err = idx.GetRequestKey(ctx, ModelEngineKey("test-model", 2001))
	assert.Error(t, err, "unresolved LoRA engine key must not be mapped")
	_, err = idx.GetRequestKey(ctx, ModelEngineKey("test-model", 2002))
	assert.Error(t, err, "unresolved LoRA engine key with empty name must not be mapped")

	// Base-model request for tokensB must not hit unresolved LoRA entries
	baseKeysB, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokensB, "test-model", nil)
	require.NoError(t, err)
	lookupB, err := idx.Lookup(ctx, baseKeysB, nil)
	require.NoError(t, err)
	assert.Empty(t, lookupB[baseKeysB[0]], "base-model request must not hit unresolved LoRA entry")

	// Adapter request for tokensB must also find nothing
	loraKeysB, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokensB, loraName, nil)
	require.NoError(t, err)
	lookupLoraB, err := idx.Lookup(ctx, loraKeysB, nil)
	require.NoError(t, err)
	assert.Empty(t, lookupLoraB[loraKeysB[0]], "adapter request must not hit unresolved LoRA entry")

	// 3. Valid LoRA event: LoraID != nil and valid LoraName.
	// Must be indexed under LoraName ("sql-lora"), not base model.
	validLoraEvent := &BlockStoredEvent{
		BlockHashes: []uint64{3001},
		Tokens:      tokensC,
		BlockSize:   16,
		LoraID:      &loraID,
		LoraName:    &loraName,
	}
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{validLoraEvent}}, "pod-a", "test-model")

	// Base-model request for tokensC must not hit LoRA entry
	baseKeysC, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokensC, "test-model", nil)
	require.NoError(t, err)
	lookupBaseC, err := idx.Lookup(ctx, baseKeysC, nil)
	require.NoError(t, err)
	assert.Empty(t, lookupBaseC[baseKeysC[0]], "base-model request must not hit resolved LoRA entry")

	// Adapter request for tokensC must hit
	loraKeysC, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokensC, loraName, nil)
	require.NoError(t, err)
	lookupLoraC, err := idx.Lookup(ctx, loraKeysC, nil)
	require.NoError(t, err)
	assert.NotEmpty(t, lookupLoraC[loraKeysC[0]], "adapter request must hit resolved LoRA entry")

	// 4. Removal of unresolved LoRA block must be a safe no-op.
	removeEvent := &BlockRemovedEvent{
		BlockHashes: []uint64{2001, 2002},
	}
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{removeEvent}}, "pod-a", "test-model")

	// 5. Removal events carry no adapter; removing the LoRA block must still
	// evict the adapter's entry.
	pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
		&BlockRemovedEvent{BlockHashes: []uint64{3001}},
	}}, "pod-a", "test-model")
	lookupLoraC, err = idx.Lookup(ctx, loraKeysC, nil)
	require.NoError(t, err)
	assert.Empty(t, lookupLoraC[loraKeysC[0]], "removal must evict the resolved LoRA entry")
}

// Pods of two models that share a tokenizer report the same engine hashes for
// the same prompt; each model's blocks must chain, match and evict on their own.
func TestProcessEventBatch_SameEngineHashesAcrossModels(t *testing.T) {
	server := miniredis.RunT(t)
	for name, newIndex := range map[string]func() (kvblock.Index, error){
		"in-memory": func() (kvblock.Index, error) { return kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig()) },
		"cost-aware": func() (kvblock.Index, error) {
			return kvblock.NewCostAwareMemoryIndex(kvblock.DefaultCostAwareMemoryIndexConfig())
		},
		"redis": func() (kvblock.Index, error) {
			return kvblock.NewRedisIndex(&kvblock.RedisIndexConfig{Address: server.Addr()})
		},
	} {
		t.Run(name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			server.FlushAll()
			idx, err := newIndex()
			require.NoError(t, err)
			tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{BlockSizeTokens: 16, HashSeed: "test"})
			require.NoError(t, err)
			pool, err := NewPool(DefaultConfig(), idx, tp, nil)
			require.NoError(t, err)

			type modelPod struct{ model, pod string }
			bf16 := modelPod{"llama-bf16", "10.0.0.1:8000"}
			fp8 := modelPod{"llama-fp8", "10.0.1.1:8000"}
			tokens := makeTokens(80)
			prefixHashes := makeEngineKeys(4, 100)
			const childHash uint64 = 104
			for _, mp := range []modelPod{bf16, fp8} {
				pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
					&BlockStoredEvent{BlockHashes: prefixHashes, Tokens: tokens[:64]},
				}}, mp.pod, mp.model)
			}
			for _, mp := range []modelPod{bf16, fp8} {
				pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
					&BlockStoredEvent{BlockHashes: []uint64{childHash}, Tokens: tokens[64:], ParentHash: prefixHashes[3]},
				}}, mp.pod, mp.model)
			}
			holders := func(model string) [][]kvblock.PodEntry {
				keys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, model, nil)
				require.NoError(t, err)
				require.Len(t, keys, 5)
				found, err := idx.Lookup(ctx, keys, nil)
				require.NoError(t, err)
				out := make([][]kvblock.PodEntry, len(keys))
				for i, key := range keys {
					out[i] = found[key]
				}
				return out
			}
			for _, mp := range []modelPod{bf16, fp8} {
				for i, entries := range holders(mp.model) {
					require.Equal(t, []kvblock.PodEntry{{PodIdentifier: mp.pod, DeviceTier: "gpu"}}, entries, "%s block %d", mp.model, i)
				}
			}

			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
				&BlockRemovedEvent{BlockHashes: append(slices.Clone(prefixHashes), childHash)},
			}}, bf16.pod, bf16.model)
			for i, entries := range holders(bf16.model) {
				require.Empty(t, entries, "%s block %d must be evicted", bf16.model, i)
			}
			for i, entries := range holders(fp8.model) {
				require.Equal(t, []kvblock.PodEntry{{PodIdentifier: fp8.pod, DeviceTier: "gpu"}}, entries, "%s block %d", fp8.model, i)
			}
			_, err = idx.GetRequestKey(ctx, ModelEngineKey(fp8.model, childHash))
			require.NoError(t, err, "%s mapping must survive the %s eviction", fp8.model, bf16.model)
		})
	}
}

// TestBlockStoredEvent_SaltedMMExtraKeysMatchRequestKeys feeds a salted
// BlockStored event in vLLM v0.19's extra-keys layout, with engine blocks
// smaller than the router's, and checks that the request keys, built with the
// salt on block 0 as setCacheSalt sets it, resolve to the pod.
func TestBlockStoredEvent_SaltedMMExtraKeysMatchRequestKeys(t *testing.T) {
	const (
		engineBlockSize = 16
		routerBlockSize = 64
		numTokens       = 64
		salt            = "salt-1"
		img             = "img-1"
		adapter         = "adapter-1"
	)
	lora := adapter
	for _, tt := range []struct {
		name        string
		placeholder *kvblock.PlaceholderRange
		loraName    *string
		extraKeys   [][]any // per engine block: (identifier, block-relative offset), salt last in block 0
	}{
		{
			name:      "no items",
			extraKeys: [][]any{{salt}, nil, nil, nil},
		},
		{
			name:        "image in engine block 0",
			placeholder: &kvblock.PlaceholderRange{Offset: 4, Length: 20},
			extraKeys:   [][]any{{[]any{img, 4}, salt}, {[]any{img, -12}}, nil, nil},
		},
		{
			name:        "image starting in engine block 1",
			placeholder: &kvblock.PlaceholderRange{Offset: 20, Length: 20},
			extraKeys:   [][]any{{salt}, {[]any{img, 4}}, {[]any{img, -12}}, nil},
		},
		{
			name:        "LoRA adapter, image starting in engine block 1",
			placeholder: &kvblock.PlaceholderRange{Offset: 20, Length: 20},
			loraName:    &lora,
			extraKeys:   [][]any{{adapter, salt}, {adapter, []any{img, 4}}, {adapter, []any{img, -12}}, {adapter}},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			pool, idx, tp := newTestPool(t, routerBlockSize)
			tokens := makeTokens(numTokens)

			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
				BlockHashes: makeEngineKeys(numTokens/engineBlockSize, 500),
				Tokens:      tokens,
				LoraName:    tt.loraName,
				ExtraKeys:   tt.extraKeys,
			}}}, "pod-a", "test-model")

			requestExtras := []*kvblock.BlockExtraFeatures{{}}
			if tt.placeholder != nil {
				requestExtras = kvblock.ComputeBlockExtraFeatures(
					map[string][]string{"image": {img}},
					map[string][]kvblock.PlaceholderRange{"image": {*tt.placeholder}},
					routerBlockSize, numTokens)
			}
			requestExtras[0].CacheSalt = salt
			requestModel := "test-model"
			if tt.loraName != nil {
				requestModel = *tt.loraName
			}

			requestKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, requestModel, requestExtras)
			require.NoError(t, err)
			require.Len(t, requestKeys, 1)
			result, err := idx.Lookup(ctx, requestKeys, nil)
			require.NoError(t, err)
			require.Len(t, result[requestKeys[0]], 1, "salted request key not indexed for pod-a")
			assert.Equal(t, "pod-a", result[requestKeys[0]][0].PodIdentifier)
		})
	}
}

type failingParseAdapter struct{}

func (failingParseAdapter) ParseMessage(*RawMessage) (string, string, EventBatch, error) {
	return "wire-pod-from-parse", "", EventBatch{}, fmt.Errorf("malformed msgpack")
}

func (failingParseAdapter) ShardingKey(*RawMessage) string { return "pod-shard" }

func TestProcessRawMessage_DecodeErrorIncrementsDroppedMetric(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)
	pool.adapter = failingParseAdapter{}

	const pod = "default/pod-a"
	t.Cleanup(func() { metrics.CleanupSubscriber(pod) })
	before := counterVecValue(t, metrics.EventsDropped, pod, "decode_error")
	pool.processRawMessage(ctx, &RawMessage{
		Topic:          "kv@10.0.9.1:8000@test-model",
		Payload:        []byte{0xff},
		SourceEndpoint: "10.0.9.1:8000",
		PodIdentifier:  pod,
	})
	after := counterVecValue(t, metrics.EventsDropped, pod, "decode_error")
	assert.Equal(t, before+1, after)

	// Without a subscriber-bound PodIdentifier, decode failures fall back to
	// "unknown" so series do not leak from SourceEndpoint or wire topics.
	unknownBefore := counterVecValue(t, metrics.EventsDropped, "unknown", "decode_error")
	pool.processRawMessage(ctx, &RawMessage{
		Topic:          "kv@untrusted-wire-pod:8000@test-model",
		Payload:        []byte{0xff},
		SourceEndpoint: "10.0.9.2:8000",
	})
	assert.Equal(t, unknownBefore+1, counterVecValue(t, metrics.EventsDropped, "unknown", "decode_error"))

	reg := prometheus.NewRegistry()
	reg.MustRegister(metrics.EventsDropped)
	mfs, err := reg.Gather()
	require.NoError(t, err)
	forbidden := map[string]struct{}{
		"10.0.9.1:8000":           {},
		"10.0.9.2:8000":           {},
		"untrusted-wire-pod:8000": {},
		"pod-shard":               {},
		"wire-pod-from-parse":     {},
	}
	for _, mf := range mfs {
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "pod_identifier" {
					_, bad := forbidden[l.GetValue()]
					assert.False(t, bad, "unexpected pod_identifier label %q", l.GetValue())
				}
			}
		}
	}
}

type timestampAdapter struct {
	timestamp float64
}

func (a *timestampAdapter) ParseMessage(*RawMessage) (string, string, EventBatch, error) {
	return "pod-a", "test-model", EventBatch{Timestamp: a.timestamp}, nil
}

func (a *timestampAdapter) ShardingKey(*RawMessage) string { return "pod-a" }

func TestProcessRawMessage_ProcessingLagMetric(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)
	adapter := &timestampAdapter{}
	pool.adapter = adapter

	// The subscriber key, the source endpoint and the adapter's pod are three
	// different strings here, so the series can only be read under the one the
	// label is meant to carry.
	const subscriber = "ns/pod-a"
	const endpoint = "192.0.2.1:8000"
	live := func() *RawMessage {
		return &RawMessage{Topic: "kv@pod-a@test-model", PodIdentifier: subscriber, SourceEndpoint: endpoint}
	}

	readLag := func(engineType, podIdentifier string) (uint64, float64) {
		t.Helper()
		observer, err := metrics.EventsProcessingLag.GetMetricWithLabelValues(engineType, podIdentifier)
		require.NoError(t, err)
		var m dto.Metric
		require.NoError(t, observer.(prometheus.Metric).Write(&m))
		return m.GetHistogram().GetSampleCount(), m.GetHistogram().GetSampleSum()
	}
	readDefault := func() (uint64, float64) { return readLag(EngineTypeVLLM, subscriber) }
	t.Cleanup(func() { metrics.CleanupSubscriber(subscriber) })

	countBefore, sumBefore := readDefault()

	// A batch without a timestamp carries no lag to measure.
	pool.processRawMessage(ctx, live())
	countZero, _ := readDefault()
	assert.Equal(t, countBefore, countZero)

	// A replayed batch keeps the original engine timestamp, which would report
	// the age of the snapshot rather than of live indexing.
	adapter.timestamp = float64(time.Now().Add(-time.Hour).UnixNano()) / 1e9
	replay := live()
	replay.replayed = true
	pool.processRawMessage(ctx, replay)
	countReplay, _ := readDefault()
	assert.Equal(t, countBefore, countReplay)

	// A live batch from the past observes its age under the engine and the
	// subscriber the batch arrived on.
	adapter.timestamp = float64(time.Now().Add(-200*time.Millisecond).UnixNano()) / 1e9
	pool.processRawMessage(ctx, live())
	countAfter, sumAfter := readDefault()
	assert.Equal(t, countBefore+1, countAfter)
	assert.GreaterOrEqual(t, sumAfter-sumBefore, 0.15)

	// Neither the source endpoint nor the adapter's pod labels the series:
	// CleanupSubscriber deletes by the subscriber key and reaches neither.
	endpointCount, _ := readLag(EngineTypeVLLM, endpoint)
	assert.Zero(t, endpointCount, "the endpoint must not label the series")
	adapterCount, _ := readLag(EngineTypeVLLM, "pod-a")
	assert.Zero(t, adapterCount, "the adapter's pod must not label the series")

	// A timestamp from a clock ahead of this host is dropped rather than
	// recorded as zero: a zero claims a fresh index and would pull the
	// quantiles down.
	adapter.timestamp = float64(time.Now().Add(10*time.Second).UnixNano()) / 1e9
	pool.processRawMessage(ctx, live())
	countSkew, _ := readDefault()
	assert.Equal(t, countAfter, countSkew, "clock skew must not observe")

	// The series is per pod, so another subscriber's batch does not land here.
	otherCount, _ := readLag(EngineTypeVLLM, "ns/pod-b")
	assert.Zero(t, otherCount)

	// A message with no subscriber key cannot be cleaned up under one, so it
	// falls back to the same label the decode-error path uses.
	adapter.timestamp = float64(time.Now().Add(-50*time.Millisecond).UnixNano()) / 1e9
	unknownBefore, _ := readLag(EngineTypeVLLM, "unknown")
	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model", SourceEndpoint: endpoint})
	unknownAfter, _ := readLag(EngineTypeVLLM, "unknown")
	assert.Equal(t, unknownBefore+1, unknownAfter)
	t.Cleanup(func() { metrics.CleanupSubscriber("unknown") })

	// CleanupSubscriber drops the pod's series with its subscriber.
	metrics.CleanupSubscriber(subscriber)
	countCleaned, sumCleaned := readDefault()
	assert.Zero(t, countCleaned)
	assert.Zero(t, sumCleaned)
}

// TestProcessRawMessage_ProcessingLagEngineLabel verifies the label names the
// configured engine rather than the default.
func TestProcessRawMessage_ProcessingLagEngineLabel(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)
	pool.engineType = EngineTypeSGLang
	adapter := &timestampAdapter{timestamp: float64(time.Now().Add(-50*time.Millisecond).UnixNano()) / 1e9}
	pool.adapter = adapter
	t.Cleanup(func() { metrics.CleanupSubscriber("ns/pod-a") })

	observer, err := metrics.EventsProcessingLag.GetMetricWithLabelValues(EngineTypeSGLang, "ns/pod-a")
	require.NoError(t, err)
	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model", PodIdentifier: "ns/pod-a"})

	var m dto.Metric
	require.NoError(t, observer.(prometheus.Metric).Write(&m))
	assert.Equal(t, uint64(1), m.GetHistogram().GetSampleCount())
}

// TestEngineTypeOrDefault covers the label resolution NewAdapter mirrors.
func TestEngineTypeOrDefault(t *testing.T) {
	assert.Equal(t, EngineTypeVLLM, engineTypeOrDefault(""))
	assert.Equal(t, EngineTypeSGLang, engineTypeOrDefault(EngineTypeSGLang))
}

func counterVecValue(t *testing.T, vec *prometheus.CounterVec, labels ...string) float64 {
	t.Helper()
	var m dto.Metric
	require.NoError(t, vec.WithLabelValues(labels...).Write(&m))
	return m.GetCounter().GetValue()
}

// TestCanonicalWritePath_StraddlingTailNamesTheCanonicalBlock covers a store
// whose engine keys reach past its last request key: 10 engine blocks of 48
// tokens give 480 tokens and 7 request keys, so coveredEngineKeys keeps a block
// that ends at token 384, the end of canonical block 5.
func TestCanonicalWritePath_StraddlingTailNamesTheCanonicalBlock(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())

	store := func(t *testing.T) (*Pool, kvblock.Index, kvblock.TokenProcessor, []kvblock.BlockHash, []uint32) {
		t.Helper()
		pool, idx, tp := newTestPool(t, 64)
		tokens := makeTokens(480)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{BlockHashes: makeEngineKeys(10, 100), Tokens: tokens, BlockSize: 48},
		}}, "pod-a", "test-model")
		canonicalKeys, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
		require.NoError(t, err)
		require.Len(t, canonicalKeys, 7)
		return pool, idx, tp, canonicalKeys, tokens
	}

	t.Run("a_boundary_block_names_the_canonical_block_it_ends", func(t *testing.T) {
		_, idx, _, canonicalKeys, _ := store(t)
		rk, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", 103))
		require.NoError(t, err, "engine block 3 ends at token 192")
		assert.Equal(t, canonicalKeys[2], rk)

		rk, err = idx.GetRequestKey(ctx, ModelEngineKey("test-model", 107))
		require.NoError(t, err, "engine block 7 ends at token 384")
		assert.Equal(t, canonicalKeys[5], rk)
	})

	t.Run("a_child_chained_on_the_boundary_block_continues_the_chain", func(t *testing.T) {
		pool, idx, tp, _, _ := store(t)
		fullTokens := makeTokens(576)
		expected, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, fullTokens, "test-model", nil)
		require.NoError(t, err)
		require.Len(t, expected, 9)

		childKeys := makeEngineKeys(4, 200)
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{
			&BlockStoredEvent{
				BlockHashes: childKeys, Tokens: fullTokens[384:],
				ParentHash: 107, BlockSize: 48,
			},
		}}, "pod-a", "test-model")

		rk, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", childKeys[3]))
		require.NoError(t, err, "the child's fourth block ends at token 576")
		assert.Equal(t, expected[8], rk)
	})
}

// Scoring reports index freshness whether or not event tracing is on, so the
// pool records the applied timestamp outside the tracing guard. Without
// tracing there is no span to link to.
func TestProcessRawMessage_RecordsFreshnessWithoutTracing(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)
	pool.adapter = &timestampAdapter{timestamp: float64(time.Now().Add(-4*time.Second).UnixNano()) / 1e9}

	freshness := kvcache.NewEventFreshness(0)
	pool.SetEventFreshness(freshness)

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model"})

	obs := freshness.Observe(sets.New("pod-a"))
	require.Equal(t, 1, obs.Known)
	assert.InDelta(t, 4.0, obs.MaxAge.Seconds(), 1.0)
	assert.Empty(t, obs.Links, "no span to link to with event tracing off")
}

// An engine clock ahead of the router stamps a batch in the future. Recording
// it would report the index as current and would outrank the batches behind it,
// so the owned pool leaves the tracker alone and the next live batch sets the
// age.
func TestProcessRawMessage_FutureTimestampRecordsNoFreshness(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)
	adapter := &timestampAdapter{timestamp: float64(time.Now().Add(10*time.Second).UnixNano()) / 1e9}
	pool.adapter = adapter

	freshness := kvcache.NewEventFreshness(0)
	pool.SetEventFreshness(freshness)

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model", PodIdentifier: "ns/pod-a"})
	t.Cleanup(func() { metrics.CleanupSubscriber("ns/pod-a") })
	assert.Zero(t, freshness.Observe(sets.New("pod-a")).Known, "a skewed batch reports no age")

	adapter.timestamp = float64(time.Now().Add(-2*time.Second).UnixNano()) / 1e9
	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model", PodIdentifier: "ns/pod-a"})

	obs := freshness.Observe(sets.New("pod-a"))
	require.Equal(t, 1, obs.Known)
	assert.InDelta(t, 2.0, obs.MaxAge.Seconds(), 1.0, "the live batch behind the skewed one sets the age")
}

// A clock ahead of this host leaves every batch from that pod unobserved, so
// an empty lag series and absent index freshness have a cause an operator can
// find, reported once per pod rather than once per batch.
// The subscribing pool carries the skew log in both wirings: with a consumer
// it is the only place the condition is reported, since the consumer applies
// the batch to its own index and records freshness there.
func TestProcessRawMessage_LogsClockSkewOncePerPod(t *testing.T) {
	for _, tc := range []struct {
		name     string
		consumer bool
	}{
		{name: "owned_index"},
		{name: "consumer", consumer: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// The default funcr verbosity drops V(1) and above, so a captured line
			// was logged at the level operators see without raising verbosity.
			var skewLogs []string
			logger := funcr.New(func(_, args string) {
				if strings.Contains(args, "stamped ahead of this host's clock") {
					skewLogs = append(skewLogs, args)
				}
			}, funcr.Options{})
			ctx := log.IntoContext(context.Background(), logger)

			adapter := &timestampAdapter{timestamp: float64(time.Now().Add(10*time.Second).UnixNano()) / 1e9}
			// The index, the token processor and the tracker belong to the pool
			// that applies the batch, which is the consumer where there is one.
			// newTestPool supplies them here; its own pool serves the other mode.
			pool, idx, tp := newTestPool(t, 16)
			if tc.consumer {
				consumer := NewIndexConsumer(idx, tp)
				consumer.SetEventFreshness(kvcache.NewEventFreshness(0))
				var err error
				pool, err = NewConsumerPool(DefaultConfig(), adapter, consumer)
				require.NoError(t, err)
			} else {
				pool.adapter = adapter
				pool.SetEventFreshness(kvcache.NewEventFreshness(0))
			}
			t.Cleanup(func() {
				metrics.CleanupSubscriber("ns/pod-a")
				metrics.CleanupSubscriber("ns/pod-b")
			})

			// SourceEndpoint overrides the adapter's pod, and the effective pod is
			// the identity the tracker is keyed by, so the line names that one.
			first := &RawMessage{Topic: "kv@pod-a@test-model", PodIdentifier: "ns/pod-a", SourceEndpoint: "192.0.2.1:8000"}
			pool.processRawMessage(ctx, first)
			pool.processRawMessage(ctx, first)

			require.Len(t, skewLogs, 1, "a pod's clock is reported once, not once per batch")
			assert.Contains(t, skewLogs[0], `"podIdentifier"="192.0.2.1:8000"`)
			assert.Contains(t, skewLogs[0], `"modelName"="test-model"`)
			assert.Contains(t, skewLogs[0], `"skewSeconds"=`, "the line carries how far ahead the engine is")

			second := &RawMessage{Topic: "kv@pod-b@test-model", PodIdentifier: "ns/pod-b", SourceEndpoint: "192.0.2.2:8000"}
			pool.processRawMessage(ctx, second)
			require.Len(t, skewLogs, 2, "each pod reports its own clock")

			// A publisher restart leaves the same pod behind the same clock.
			pool.processRawMessage(ctx, &RawMessage{
				Topic: "kv@pod-b@test-model", PodIdentifier: "ns/pod-b",
				SourceEndpoint: "192.0.2.2:8000", reset: true,
			})
			pool.processRawMessage(ctx, second)
			require.Len(t, skewLogs, 2, "a reset that keeps the endpoint does not report the clock again")

			pool.processRawMessage(ctx, &RawMessage{
				Topic: "kv@pod-a@test-model", PodIdentifier: "ns/pod-a",
				SourceEndpoint: "192.0.2.1:8000", reset: true, retire: true,
			})
			pool.processRawMessage(ctx, first)
			assert.Len(t, skewLogs, 3, "an endpoint that comes back at a retired address reports its own clock")
		})
	}
}

// The consumer path reaches the same tracker, so a skewed batch is dropped
// there on the same terms as on the owned pool.
func TestIndexConsumer_FutureTimestampRecordsNoFreshness(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	_, idx, tp := newTestPool(t, 16)
	consumer := NewIndexConsumer(idx, tp)

	freshness := kvcache.NewEventFreshness(0)
	consumer.SetEventFreshness(freshness)

	source := EventSource{Endpoint: "pod-a", ModelName: "test-model"}
	events := []GenericEvent{&BlockStoredEvent{BlockHashes: []uint64{10}, Tokens: makeTokens(16)}}
	require.NoError(t, consumer.ProcessEvents(ctx, source, EventBatch{
		Timestamp: float64(time.Now().Add(10*time.Second).UnixNano()) / 1e9,
		Events:    events,
	}))
	assert.Zero(t, freshness.Observe(sets.New("pod-a")).Known, "a skewed batch reports no age")

	require.NoError(t, consumer.ProcessEvents(ctx, source, EventBatch{
		Timestamp: float64(time.Now().Add(-2*time.Second).UnixNano()) / 1e9,
		Events:    events,
	}))

	obs := freshness.Observe(sets.New("pod-a"))
	require.Equal(t, 1, obs.Known)
	assert.InDelta(t, 2.0, obs.MaxAge.Seconds(), 1.0, "the live batch behind the skewed one sets the age")
}

// Each subscriber owns its own lag series, and removing one subscriber leaves
// the other reporting. The endpoints differ from the subscriber keys so a
// series labeled by the endpoint would survive the cleanup that should remove
// it.
//
// These messages carry no metrics registration, so they cover the fallback
// label. TestSubscriberMetricsLateProcessingLagIgnored covers the registered
// path a receiver's messages take.
func TestProcessRawMessage_ProcessingLagCleanupIsPerSubscriber(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)
	pool.adapter = &timestampAdapter{timestamp: float64(time.Now().Add(-100*time.Millisecond).UnixNano()) / 1e9}

	lagCount := func(subscriber string) uint64 {
		t.Helper()
		observer, err := metrics.EventsProcessingLag.GetMetricWithLabelValues(EngineTypeVLLM, subscriber)
		require.NoError(t, err)
		var m dto.Metric
		require.NoError(t, observer.(prometheus.Metric).Write(&m))
		return m.GetHistogram().GetSampleCount()
	}
	t.Cleanup(func() {
		metrics.CleanupSubscriber("ns/pod-a")
		metrics.CleanupSubscriber("ns/pod-b")
	})

	beforeA, beforeB := lagCount("ns/pod-a"), lagCount("ns/pod-b")
	pool.processRawMessage(ctx, &RawMessage{
		Topic: "kv@pod-a@test-model", PodIdentifier: "ns/pod-a", SourceEndpoint: "192.0.2.1:8000",
	})
	pool.processRawMessage(ctx, &RawMessage{
		Topic: "kv@pod-b@test-model", PodIdentifier: "ns/pod-b", SourceEndpoint: "192.0.2.2:8000",
	})
	require.Equal(t, beforeA+1, lagCount("ns/pod-a"))
	require.Equal(t, beforeB+1, lagCount("ns/pod-b"))

	metrics.CleanupSubscriber("ns/pod-a")
	assert.Zero(t, lagCount("ns/pod-a"), "the removed subscriber's series is gone")
	assert.Equal(t, beforeB+1, lagCount("ns/pod-b"), "the other subscriber still reports")

	metrics.CleanupSubscriber("ns/pod-b")
	assert.Zero(t, lagCount("ns/pod-b"))
}

// A replayed batch carries the original engine timestamp, so recording it
// would describe the age of the snapshot rather than of the live index.
func TestProcessRawMessage_ReplayedBatchRecordsNoFreshness(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)
	pool.adapter = &timestampAdapter{timestamp: float64(time.Now().Add(-time.Hour).UnixNano()) / 1e9}

	freshness := kvcache.NewEventFreshness(0)
	pool.SetEventFreshness(freshness)

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model", replayed: true})

	assert.Zero(t, freshness.Observe(sets.New("pod-a")).Known)
}

// A kv-events source subscribes with its own pool and hands each batch to the
// consumers bound to it, so the consumer, not the subscribing pool, is what
// holds the index these events land in and the freshness that describes it.
func TestIndexConsumer_RecordsFreshness(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	_, idx, tp := newTestPool(t, 16)
	consumer := NewIndexConsumer(idx, tp)

	freshness := kvcache.NewEventFreshness(0)
	consumer.SetEventFreshness(freshness)

	source := EventSource{Endpoint: "pod-a", ModelName: "test-model"}
	batch := EventBatch{
		Timestamp: float64(time.Now().Add(-4*time.Second).UnixNano()) / 1e9,
		Events:    []GenericEvent{&BlockStoredEvent{BlockHashes: []uint64{10}, Tokens: makeTokens(16)}},
	}
	require.NoError(t, consumer.ProcessEvents(ctx, source, batch))

	obs := freshness.Observe(sets.New("pod-a"))
	require.Equal(t, 1, obs.Known)
	assert.InDelta(t, 4.0, obs.MaxAge.Seconds(), 1.0)
}

// A replayed batch carries the original engine timestamp, so recording it
// would describe the age of the snapshot rather than of the live index.
func TestIndexConsumer_ReplayedBatchRecordsNoFreshness(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	_, idx, tp := newTestPool(t, 16)
	consumer := NewIndexConsumer(idx, tp)

	freshness := kvcache.NewEventFreshness(0)
	consumer.SetEventFreshness(freshness)

	source := EventSource{Endpoint: "pod-a", ModelName: "test-model", Replayed: true}
	batch := EventBatch{
		Timestamp: float64(time.Now().Add(-time.Hour).UnixNano()) / 1e9,
		Events:    []GenericEvent{&BlockStoredEvent{BlockHashes: []uint64{10}, Tokens: makeTokens(16)}},
	}
	require.NoError(t, consumer.ProcessEvents(ctx, source, batch))

	assert.Zero(t, freshness.Observe(sets.New("pod-a")).Known)
}

// The pod's blocks leave the index when it is cleared, so an entry left
// behind would report an age that only grows for blocks nothing can match.
func TestClearPod_ForgetsFreshness(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool, _, _ := newTestPool(t, 16)
	pool.adapter = &timestampAdapter{timestamp: float64(time.Now().Add(-time.Second).UnixNano()) / 1e9}

	freshness := kvcache.NewEventFreshness(0)
	pool.SetEventFreshness(freshness)

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model"})
	require.Equal(t, 1, freshness.Observe(sets.New("pod-a")).Known)

	pool.clearPod(ctx, "pod-a", true)
	assert.Zero(t, freshness.Observe(sets.New("pod-a")).Known)
}

// misalignedChain stores blocks engine blocks of 528 tokens for pod, one event
// per run of perEvent blocks, each event naming the block before it as parent.
func misalignedChain(ctx context.Context, pool *Pool, pod string, tokens []uint32, blocks, perEvent int) {
	const engineBlock = 528
	groupIdx := 0
	for from := 0; from < blocks; from += perEvent {
		hashes := make([]uint64, 0, perEvent)
		for i := from; i < from+perEvent; i++ {
			hashes = append(hashes, uint64(i+1)) //#nosec G115 -- test data, i is small
		}
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
			BlockHashes:     hashes,
			ParentHash:      uint64(from), //#nosec G115 -- test data, from is small
			Tokens:          tokens[from*engineBlock : (from+perEvent)*engineBlock],
			BlockSize:       engineBlock,
			GroupIdx:        &groupIdx,
			KVCacheSpecKind: KVCacheSpecKindFullAttention,
		}}}, pod, "test-model")
	}
}

// Bigram keys follow the engine page, not the canonical block, so a bigram
// store whose parent is missing is an unresolved parent whatever its page size.
// Neither the sub-canonical nor the misaligned skip applies to it.
func TestProcessEventBatch_BigramMissingParentIsUnresolvedParent(t *testing.T) {
	label := cacheKindLabel(KVCacheSpecKindFullAttention)
	unresolved := metrics.KVEventStoresSkipped.WithLabelValues(label, reasonUnresolvedParent)
	subCanonical := metrics.KVEventStoresSkipped.WithLabelValues(label, reasonUnresolvedSubCanonicalParent)
	misaligned := metrics.KVEventStoresSkipped.WithLabelValues(label, reasonUnresolvedMisalignedParent)
	for _, page := range []int{32, 80} {
		t.Run(fmt.Sprintf("page_%d", page), func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			pool, _, _ := newTestPool(t, 64)
			before := []float64{counterValue(t, unresolved), counterValue(t, subCanonical), counterValue(t, misaligned)}
			lookahead := uint32(7)
			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
				BlockHashes:     []uint64{901},
				ParentHash:      900,
				Tokens:          makeTokens(page),
				LookaheadToken:  &lookahead,
				BlockSize:       page,
				KVCacheSpecKind: KVCacheSpecKindFullAttention,
			}}}, "pod-a", "test-model")
			assert.Equal(t, float64(1), counterValue(t, unresolved)-before[0], "counted as an unresolved parent")
			assert.Zero(t, counterValue(t, subCanonical)-before[1], "not a sub-canonical skip")
			assert.Zero(t, counterValue(t, misaligned)-before[2], "not a misaligned skip")
		})
	}
}

// An engine block of 528 tokens is not a multiple of a 64-token canonical
// block, so only every fourth one ends on a canonical boundary. A store chained
// on one of the others cannot be placed on the request hash chain: it is
// skipped and counted, and no request key is derived from the wrong offset.
func TestProcessEventBatch_MisalignedEngineBlocks(t *testing.T) {
	const engineBlock, blocks = 528, 4
	tokens := makeTokens(engineBlock * (blocks + 1))

	holds := func(t *testing.T, ctx context.Context, idx kvblock.Index, keys []kvblock.BlockHash, pod string) int {
		t.Helper()
		n := 0
		for _, key := range keys {
			hits, err := idx.Lookup(ctx, []kvblock.BlockHash{key}, nil)
			require.NoError(t, err)
			if slices.ContainsFunc(hits[key], func(e kvblock.PodEntry) bool { return e.PodIdentifier == pod }) {
				n++
			}
		}
		return n
	}

	t.Run("one block per event", func(t *testing.T) {
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		pool, idx, tp := newTestPool(t, 64)
		skipped := metrics.KVEventStoresSkipped.WithLabelValues(
			cacheKindLabel(KVCacheSpecKindFullAttention), "unresolved_misaligned_parent")
		before := counterValue(t, skipped)

		// Block 4 ends at token 2112, a canonical boundary, but it is skipped
		// itself, so block 5, chained on it, is skipped too.
		misalignedChain(ctx, pool, "pod-a", tokens, blocks+1, 1)

		chain, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
		require.NoError(t, err)
		require.Len(t, chain, 41)
		assert.Equal(t, 8, holds(t, ctx, idx, chain, "pod-a"), "the first block is indexed up to token 512")
		assert.Equal(t, float64(blocks), counterValue(t, skipped)-before,
			"the stores chained on a skipped block or on one that ends inside a canonical block are skipped")

		// The keys a child hashed from token 512 instead of 528 would get.
		offChain, err := tp.TokensToKVBlockKeys(chain[7], tokens[engineBlock:2*engineBlock], "test-model", nil)
		require.NoError(t, err)
		assert.Zero(t, holds(t, ctx, idx, offChain, "pod-a"), "no request key is hashed from the wrong offset")
		for hash := uint64(1); hash <= blocks+1; hash++ {
			_, err := idx.GetRequestKey(ctx, ModelEngineKey("test-model", hash))
			assert.Error(t, err, "engine block %d names no parent position", hash)
		}
	})

	t.Run("the skip is logged once per engine block size", func(t *testing.T) {
		// The default funcr verbosity drops V(1) and above, so a captured line
		// was logged at the level operators see without raising verbosity.
		var skipLogs []string
		logger := funcr.New(func(_, args string) {
			if strings.Contains(args, "Skipping KV cache stores chained on a block") {
				skipLogs = append(skipLogs, args)
			}
		}, funcr.Options{})
		ctx := log.IntoContext(context.Background(), logger)
		pool, _, _ := newTestPool(t, 64)

		misalignedChain(ctx, pool, "pod-a", tokens, blocks+1, 1)
		misalignedChain(ctx, pool, "pod-b", tokens, blocks+1, 1)

		require.Len(t, skipLogs, 1, "eight skips of one engine block size log one line")
		assert.Contains(t, skipLogs[0], `"reason"="unresolved_misaligned_parent"`)
		assert.Contains(t, skipLogs[0], `"engineBlockSize"=528`)
		assert.Contains(t, skipLogs[0], `"canonicalBlockSize"=64`)
		assert.Contains(t, skipLogs[0], `"podIdentifier"="pod-a"`)

		other, _, _ := newTestPool(t, 64)
		misalignedChain(ctx, other, "pod-a", tokens, blocks+1, 1)
		assert.Len(t, skipLogs, 2, "a new pool logs it again")
	})

	t.Run("a store that ends on a canonical boundary keeps its child", func(t *testing.T) {
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		pool, idx, tp := newTestPool(t, 64)

		// Blocks 1 to 4 in one event end at token 2112, a multiple of 64.
		misalignedChain(ctx, pool, "pod-a", tokens, blocks, blocks)
		groupIdx := 0
		pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
			BlockHashes:     []uint64{blocks + 1},
			ParentHash:      blocks,
			Tokens:          tokens[engineBlock*blocks:],
			BlockSize:       engineBlock,
			GroupIdx:        &groupIdx,
			KVCacheSpecKind: KVCacheSpecKindFullAttention,
		}}}, "pod-a", "test-model")

		chain, err := tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, "test-model", nil)
		require.NoError(t, err)
		require.Len(t, chain, 41)
		assert.Equal(t, 41, holds(t, ctx, idx, chain, "pod-a"))
	})

	// The fourth block completes nine canonical blocks, 528/9 = 58 tokens each
	// by count. A CPU store of the four blocks must still reuse every request key
	// the GPU store mapped: recomputing from its tokens would drop the image the
	// GPU store carried and index other keys.
	t.Run("a tier store reuses the mapped request keys", func(t *testing.T) {
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		pool, idx, _ := newTestPool(t, 64)
		groupIdx := 0
		hashes := []uint64{1, 2, 3, 4}
		store := func(tier string, extraKeys [][]any) {
			pool.processEventBatch(ctx, &EventBatch{Events: []GenericEvent{&BlockStoredEvent{
				BlockHashes:     hashes,
				Tokens:          tokens[:engineBlock*blocks],
				BlockSize:       engineBlock,
				ExtraKeys:       extraKeys,
				DeviceTier:      tier,
				GroupIdx:        &groupIdx,
				KVCacheSpecKind: KVCacheSpecKindFullAttention,
			}}}, "pod-a", "test-model")
		}
		store("GPU", [][]any{{"img-1"}, nil, nil, nil})

		engineKeys := make([]kvblock.BlockHash, len(hashes))
		for i, hash := range hashes {
			engineKeys[i] = ModelEngineKey("test-model", hash)
		}
		groups, err := idx.GetRequestKeys(ctx, engineKeys)
		require.NoError(t, err)
		var mapped []kvblock.BlockHash
		for _, rks := range groups {
			mapped = append(mapped, rks...)
		}
		require.Len(t, mapped, engineBlock*blocks/64)

		store("CPU", nil)
		result, err := idx.Lookup(ctx, mapped, nil)
		require.NoError(t, err)
		for i, key := range mapped {
			assert.True(t, slices.ContainsFunc(result[key], func(e kvblock.PodEntry) bool {
				return e.PodIdentifier == "pod-a" && e.DeviceTier == "cpu"
			}), "request key %d has no cpu entry", i)
		}
	})
}
