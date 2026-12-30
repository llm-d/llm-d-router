// Copyright 2025 The llm-d Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package kvevents_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"net"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	zmq4 "github.com/go-zeromq/zmq4"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

// buildEventBatchPayload constructs a minimal valid msgpack EventBatch payload.
func buildEventBatchPayload(t *testing.T) []byte {
	t.Helper()

	return buildEventPayload(t, []any{string(kvevents.EventTypeAllBlocksCleared)})
}

func buildEventPayload(t *testing.T, events ...[]any) []byte {
	t.Helper()
	return buildEventPayloadAt(t, 1234567890.0, events...)
}

func buildDistinctBlockStoredPayload(t *testing.T, blockHash uint64) []byte {
	t.Helper()

	return buildEventPayload(t, []any{
		string(kvevents.EventTypeBlockStored),
		[]uint64{blockHash},
		uint64(0),
		makeTestTokens(blockHash),
		64,
	})
}

func buildBlockRemovedPayload(t *testing.T, blockHash uint64) []byte {
	t.Helper()
	return buildEventPayload(t, []any{
		string(kvevents.EventTypeBlockRemoved),
		[]uint64{blockHash},
	})
}

func buildBlockStoredEventBatchPayload(t *testing.T, blockHashBase uint64, dataParallelRank int) []byte {
	t.Helper()

	tokens := make([]uint32, 64)
	blockHashes := make([]any, 4)
	for i := range tokens {
		tokens[i] = uint32(i + 1) //#nosec G115 -- test data
	}
	for i := range blockHashes {
		blockHashes[i] = blockHashBase + uint64(i) //#nosec G115 -- test data
	}

	blockStored := []any{
		string(kvevents.EventTypeBlockStored),
		blockHashes,
		uint64(0),
		tokens,
		16,
		nil,
		"gpu",
		nil,
		nil,
	}
	payload, err := msgpack.Marshal([]any{
		1234567890.0,
		[]any{blockStored},
		dataParallelRank,
	})
	require.NoError(t, err)
	return payload
}

func availableEndpoint(t *testing.T, ctx context.Context) string {
	t.Helper()

	ln, err := (&net.ListenConfig{}).Listen(ctx, "tcp", "127.0.0.1:0")
	require.NoError(t, err)
	endpoint := fmt.Sprintf("tcp://%s", ln.Addr().String())
	require.NoError(t, ln.Close())
	return endpoint
}

// listenEphemeral binds sock to a kernel-assigned loopback port and returns its
// endpoint. Binding port 0 directly leaves no window for another process to
// take the port, unlike reserving one with availableEndpoint and binding later.
func listenEphemeral(t *testing.T, sock zmq4.Socket) string {
	t.Helper()
	require.NoError(t, sock.Listen("tcp://127.0.0.1:0"))
	return "tcp://" + sock.Addr().String()
}

func seqFrame(seq uint64) []byte {
	b := make([]byte, 8)
	binary.BigEndian.PutUint64(b, seq)
	return b
}

func newTestPool(t *testing.T, ctx context.Context) (kvblock.Index, kvblock.TokenProcessor, *kvevents.Pool) {
	t.Helper()
	index, processor, pool := newUnstartedTestPool(t, ctx, 0)
	pool.Start(ctx)
	return index, processor, pool
}

func newUnstartedTestPool(
	t *testing.T, ctx context.Context, snapshotTimeout time.Duration,
) (kvblock.Index, kvblock.TokenProcessor, *kvevents.Pool) {
	t.Helper()

	index, err := kvblock.NewIndex(ctx, kvblock.DefaultIndexConfig())
	require.NoError(t, err)
	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(kvblock.DefaultTokenProcessorConfig())
	require.NoError(t, err)
	pool, err := kvevents.NewPoolWithSnapshotTimeoutForTest(
		kvevents.DefaultConfig(), index, tokenProcessor, engineadapter.NewVLLMAdapter(), snapshotTimeout)
	require.NoError(t, err)
	t.Cleanup(func() {
		shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		pool.Shutdown(shutdownCtx)
	})
	return index, tokenProcessor, pool
}

func shutdownSubscriberManager(ctx context.Context, sm *kvevents.SubscriberManager) {
	shutdownCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
	defer cancel()
	sm.Shutdown(shutdownCtx)
}

// TestZMQPubSub verifies that the pure-Go ZMQ library correctly implements
// the PUB/SUB pattern used by the zmqSubscriber.
func TestZMQPubSub(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	filter := "kv@"

	// Subscriber binds (Listen), publisher connects (Dial).
	sub := zmq4.NewSub(ctx)
	defer sub.Close()
	endpoint := listenEphemeral(t, sub)
	require.NoError(t, sub.SetOption(zmq4.OptionSubscribe, filter))

	pub := zmq4.NewPub(ctx)
	defer pub.Close()
	require.NoError(t, pub.Dial(endpoint))

	// Build a 3-frame message: [topic, seqBytes, payload]
	topic := "kv@10.0.0.1@TestModel"
	seqBytes := make([]byte, 8)
	binary.BigEndian.PutUint64(seqBytes, 42)
	payload := []byte("hello")

	// Receive with timeout, retrying send to handle ZMQ slow-joiner propagation.
	recvDone := make(chan zmq4.Msg, 1)
	go func() {
		msg, err := sub.Recv()
		if err == nil {
			recvDone <- msg
		}
	}()

	ticker := time.NewTicker(10 * time.Millisecond)
	defer ticker.Stop()
	require.NoError(t, pub.Send(zmq4.NewMsgFrom([]byte(topic), seqBytes, payload)))
	for {
		select {
		case msg := <-recvDone:
			require.Len(t, msg.Frames, 3)
			assert.Equal(t, topic, string(msg.Frames[0]))
			assert.Equal(t, seqBytes, msg.Frames[1])
			assert.Equal(t, payload, msg.Frames[2])
			return
		case <-ticker.C:
			require.NoError(t, pub.Send(zmq4.NewMsgFrom([]byte(topic), seqBytes, payload)))
		case <-ctx.Done():
			t.Fatal("timeout waiting for ZMQ message")
		}
	}
}

// TestZMQSubscriber_ReceivesMessages verifies the full message path:
// publisher -> zmqSubscriber -> pool (end-to-end without mocks).
func TestZMQSubscriber_ReceivesMessages(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	t.Cleanup(cancel)

	index, _, pool := newTestPool(t, ctx)

	// Start subscriber - remote=false means it binds (Listen).
	endpoint := availableEndpoint(t, ctx)
	subManager := kvevents.NewSubscriberManager(pool)
	t.Cleanup(func() { shutdownSubscriberManager(ctx, subManager) })
	require.NoError(t, subManager.EnsureSubscriber(ctx, "test-pod", "", endpoint, "", "kv@", false))

	// Publisher dials into the subscriber's bound address.
	pub := zmq4.NewPub(ctx)
	t.Cleanup(func() { _ = pub.Close() })
	require.NoError(t, pub.Dial(endpoint))

	// Send a valid 3-frame ZMQ message, retrying until the subscription propagates.
	topic := []byte("kv@10.0.0.1@TestModel")
	payload := buildDistinctBlockStoredPayload(t, 100)
	var seq uint64
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		seq++
		require.NoError(c, pub.Send(zmq4.NewMsgFrom(topic, seqFrame(seq), payload)))
		key, err := index.GetRequestKey(ctx, kvevents.ModelEngineKey("TestModel", 100))
		require.NoError(c, err)
		hits, err := index.Lookup(ctx, []kvblock.BlockHash{key}, nil)
		require.NoError(c, err)
		require.Len(c, hits[key], 1)
		assert.Equal(c, "10.0.0.1", hits[key][0].PodIdentifier)
	}, 5*time.Second, 20*time.Millisecond)
}

func TestZMQSubscribers_SameTopicUsesServingEndpointIdentity(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	t.Cleanup(cancel)

	index, tokenProcessor, pool := newTestPool(t, ctx)

	subManager := kvevents.NewSubscriberManager(pool)
	t.Cleanup(func() { shutdownSubscriberManager(ctx, subManager) })

	sourceEndpoints := []string{"10.0.0.1:8000", "10.0.0.1:8003"}
	zmqEndpoints := []string{availableEndpoint(t, ctx), availableEndpoint(t, ctx)}
	for i := range sourceEndpoints {
		require.NoError(t, subManager.EnsureSubscriber(
			ctx,
			fmt.Sprintf("test-rank-%d", i),
			sourceEndpoints[i],
			zmqEndpoints[i],
			"",
			"kv@",
			false,
		))
	}

	publishers := make([]zmq4.Socket, len(zmqEndpoints))
	for i, endpoint := range zmqEndpoints {
		publishers[i] = zmq4.NewPub(ctx)
		defer publishers[i].Close()
		require.NoError(t, publishers[i].Dial(endpoint))
	}

	topic := []byte("kv@10.0.0.1:8000@TestModel")
	payloads := [][]byte{
		buildBlockStoredEventBatchPayload(t, 100, 8),
		buildBlockStoredEventBatchPayload(t, 200, 11),
	}
	tokens := make([]uint32, 64)
	for i := range tokens {
		tokens[i] = uint32(i + 1) //#nosec G115 -- test data
	}
	keys, err := tokenProcessor.TokensToKVBlockKeys(
		kvblock.EmptyBlockHash, tokens, "TestModel", nil)
	require.NoError(t, err)
	require.NotEmpty(t, keys)
	firstKey := keys[0]

	// Each publisher resends its batch with a fixed sequence until both
	// subscriptions carry messages; a repeated sequence is not a reset.
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		for i, publisher := range publishers {
			require.NoError(c, publisher.Send(zmq4.NewMsgFrom(topic, seqFrame(uint64(i+1)), payloads[i])))
		}
		result, lookupErr := index.Lookup(ctx, keys, nil)
		require.NoError(c, lookupErr)
		require.Len(c, result[firstKey], 2)
		got := []string{
			result[firstKey][0].PodIdentifier,
			result[firstKey][1].PodIdentifier,
		}
		assert.ElementsMatch(c, sourceEndpoints, got)
	}, 5*time.Second, 20*time.Millisecond, "blocks from both serving endpoints must be indexed")
}

// TestZMQSubscriber_ShortSequenceFrameSkipped verifies that a message with a
// truncated sequence frame (< 8 bytes) is skipped and the subscriber keeps
// processing the messages that follow it.
func TestZMQSubscriber_ShortSequenceFrameSkipped(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	t.Cleanup(cancel)

	index, _, pool := newTestPool(t, ctx)

	endpoint := availableEndpoint(t, ctx)
	subManager := kvevents.NewSubscriberManager(pool)
	t.Cleanup(func() { shutdownSubscriberManager(ctx, subManager) })
	require.NoError(t, subManager.EnsureSubscriber(ctx, "test-pod", "", endpoint, "", "kv@", false))

	// Publisher dials into the subscriber's bound address.
	pub := zmq4.NewPub(ctx)
	t.Cleanup(func() { _ = pub.Close() })
	require.NoError(t, pub.Dial(endpoint))

	topic := []byte("kv@10.0.0.1@TestModel")
	shortSeq := []byte{0x01, 0x02, 0x03}
	var seq uint64
	// Each tick publishes a truncated-sequence message ahead of a valid one.
	sendUntilIndexed := func(hash uint64) {
		payload := buildDistinctBlockStoredPayload(t, hash)
		require.EventuallyWithT(t, func(c *assert.CollectT) {
			seq++
			require.NoError(c, pub.Send(zmq4.NewMsgFrom(topic, shortSeq, []byte("bad"))))
			require.NoError(c, pub.Send(zmq4.NewMsgFrom(topic, seqFrame(seq), payload)))
			_, err := index.GetRequestKey(ctx, kvevents.ModelEngineKey("TestModel", hash))
			require.NoError(c, err)
		}, 5*time.Second, 20*time.Millisecond)
	}

	// Indexing the first block shows the subscription is established, so the
	// truncated messages sent for the second block reach the subscriber.
	sendUntilIndexed(100)
	sendUntilIndexed(200)
}

type subscriberHarness struct {
	ctx        context.Context
	index      kvblock.Index
	pub        zmq4.Socket
	subManager *kvevents.SubscriberManager
	topic      []byte
}

func (h *subscriberHarness) send(t *testing.T, seq uint64, payload []byte) {
	t.Helper()
	require.NoError(t, h.pub.Send(zmq4.NewMsgFrom(h.topic, seqFrame(seq), payload)))
}

func TestZMQSubscriber_SnapshotRebuildsServingEndpoint(t *testing.T) {
	h, _ := newSnapshotHarness(t, 5, buildDistinctBlockStoredPayload(t, 300))
	// The topic names another address; the snapshot is indexed under the
	// subscriber's serving endpoint.
	h.topic = []byte("kv@wire:8000@TestModel")
	h.send(t, 5, buildEventBatchPayload(t))

	require.Eventually(t, func() bool {
		key, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", 300))
		if err != nil {
			return false
		}
		hits, err := h.index.Lookup(h.ctx, []kvblock.BlockHash{key}, nil)
		return err == nil && len(hits[key]) == 1 &&
			hits[key][0].PodIdentifier == "10.0.0.1:8000"
	}, 5*time.Second, 50*time.Millisecond)
}

func TestZMQSubscriber_LiveGapPolicy(t *testing.T) {
	shared := []kvevents.SubscriberOption{kvevents.WithResetOnLoss()}
	topic := []byte("kv@10.0.0.1:8000@TestModel")
	malformed := []zmq4.Msg{zmq4.NewMsgFrom(topic, []byte{2}, []byte{1})}
	undecodable := []zmq4.Msg{zmq4.NewMsgFrom(topic, seqFrame(2), []byte{0xc1})}
	for _, tt := range []struct {
		name        string
		options     []kvevents.SubscriberOption
		before      []zmq4.Msg
		seq         uint64
		wantOldHits int
		wantGaps    float64
		wantRepeats float64
	}{
		{name: "engine", seq: 7, wantOldHits: 1},
		{name: "engine_repeat", seq: 1, wantOldHits: 1},
		{name: "engine_malformed", before: malformed, seq: 3, wantOldHits: 1},
		{name: "engine_undecodable", before: undecodable, seq: 3, wantOldHits: 1},
		{name: "shared_pool", options: shared, seq: 7, wantGaps: 1},
		{name: "shared_repeat", options: shared, seq: 1, wantRepeats: 1},
		{name: "shared_restart", options: shared, seq: 0},
		{name: "shared_malformed", options: shared, before: malformed, seq: 3},
		{name: "shared_undecodable", options: shared, before: undecodable, seq: 3},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			index, _, pool := newTestPool(t, ctx)
			pub := zmq4.NewPub(ctx)
			endpoint := listenEphemeral(t, pub)
			manager := kvevents.NewSubscriberManager(pool, tt.options...)
			defer shutdownSubscriberManager(ctx, manager)
			defer pub.Close()
			require.NoError(t, manager.EnsureSubscriber(ctx, t.Name(), "10.0.0.1:8000", endpoint, "", "kv@", true))
			require.Eventually(t, func() bool {
				return slices.Contains(pub.(zmq4.Topics).Topics(), "kv@")
			}, 5*time.Second, 10*time.Millisecond)

			h := subscriberHarness{ctx: ctx, index: index, pub: pub, topic: topic}
			h.send(t, 1, buildDistinctBlockStoredPayload(t, 100))
			require.Eventually(t, func() bool { return h.indexed(100) }, 5*time.Second, 10*time.Millisecond)
			key, err := index.GetRequestKey(ctx, kvevents.ModelEngineKey("TestModel", 100))
			require.NoError(t, err)
			gaps := readCounterVec(t, metrics.EventsSequenceGaps, t.Name())
			repeats := readCounterVec(t, metrics.EventsSequenceRepeats, t.Name())
			missed := readCounterVec(t, metrics.EventsMissed, t.Name())

			for _, msg := range tt.before {
				require.NoError(t, pub.Send(msg))
			}
			h.send(t, tt.seq, buildDistinctBlockStoredPayload(t, 200))
			require.Eventually(t, func() bool { return h.indexed(200) }, 5*time.Second, 10*time.Millisecond)
			hits, err := index.Lookup(ctx, []kvblock.BlockHash{key}, nil)
			require.NoError(t, err)
			require.Len(t, hits[key], tt.wantOldHits)
			require.Equal(t, gaps+tt.wantGaps, readCounterVec(t, metrics.EventsSequenceGaps, t.Name()))
			require.Equal(t, repeats+tt.wantRepeats, readCounterVec(t, metrics.EventsSequenceRepeats, t.Name()))
			require.Equal(t, missed+5*tt.wantGaps, readCounterVec(t, metrics.EventsMissed, t.Name()))
		})
	}
}

func TestZMQSubscriber_SequenceResetWithoutSnapshotClearsPod(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	t.Cleanup(cancel)

	index, _, pool := newTestPool(t, ctx)

	pubEndpoint := availableEndpoint(t, ctx)
	subManager := kvevents.NewSubscriberManager(pool)
	t.Cleanup(func() { shutdownSubscriberManager(ctx, subManager) })
	require.NoError(t, subManager.EnsureSubscriber(
		ctx, "test-pod", "10.0.0.1:8000", pubEndpoint, "", "kv@", false))

	pub := zmq4.NewPub(ctx)
	defer pub.Close()
	require.NoError(t, pub.Dial(pubEndpoint))

	topic := []byte("kv@10.0.0.1:8000@TestModel")
	send := func(seq uint64, payload []byte) {
		require.NoError(t, pub.Send(zmq4.NewMsgFrom(topic, seqFrame(seq), payload)))
	}
	// Resend sequence 0 until it is indexed, so the subscription is in place
	// before sequence 1; repeating the same sequence is not a reset.
	first := buildDistinctBlockStoredPayload(t, 100)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		require.NoError(c, pub.Send(zmq4.NewMsgFrom(topic, seqFrame(0), first)))
		_, err := index.GetRequestKey(ctx, kvevents.ModelEngineKey("TestModel", 100))
		require.NoError(c, err)
	}, 5*time.Second, 20*time.Millisecond)
	send(1, buildDistinctBlockStoredPayload(t, 200))
	require.Eventually(t, func() bool {
		_, err := index.GetRequestKey(ctx, kvevents.ModelEngineKey("TestModel", 200))
		return err == nil
	}, 5*time.Second, 50*time.Millisecond)
	oldRequestKey, err := index.GetRequestKey(ctx, kvevents.ModelEngineKey("TestModel", 100))
	require.NoError(t, err)

	// The engine restarted at the same address: its publisher numbers from zero again.
	send(0, buildDistinctBlockStoredPayload(t, 300))
	require.Eventually(t, func() bool {
		oldHits, lookupErr := index.Lookup(ctx, []kvblock.BlockHash{oldRequestKey}, nil)
		_, newErr := index.GetRequestKey(ctx, kvevents.ModelEngineKey("TestModel", 300))
		return lookupErr == nil && len(oldHits[oldRequestKey]) == 0 && newErr == nil
	}, 5*time.Second, 50*time.Millisecond,
		"restart must drop the pod's stale blocks without a snapshot endpoint")
}

// snapshotServer answers snapshot requests with its current cut and batches.
type snapshotServer struct {
	mu        sync.Mutex
	cut       int64
	publisher []byte
	batches   [][]byte
	// silent takes a request and never answers it.
	silent   bool
	requests atomic.Int32
}

func (s *snapshotServer) set(cut int64, batches ...[]byte) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.cut, s.batches = cut, batches
}

func (s *snapshotServer) setPublisher(publisher byte) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.publisher = publisherID(publisher)
}

// publisherID is the 16-byte identity a vLLM publisher that serves snapshots
// sends with every batch and snapshot reply.
func publisherID(publisher byte) []byte {
	return bytes.Repeat([]byte{publisher}, 16)
}

// identified appends a publisher identity to a batch, as a vLLM publisher that
// serves snapshots encodes live batches.
func identified(t *testing.T, payload []byte, publisher byte) []byte {
	t.Helper()
	var fields []msgpack.RawMessage
	require.NoError(t, msgpack.Unmarshal(payload, &fields))
	id, err := msgpack.Marshal(publisherID(publisher))
	require.NoError(t, err)
	out, err := msgpack.Marshal(append(fields, id))
	require.NoError(t, err)
	return out
}

func startSnapshotServer(t *testing.T, ctx context.Context) (*snapshotServer, string) {
	t.Helper()
	server := &snapshotServer{publisher: publisherID(0)}
	rep := zmq4.NewRep(ctx)
	endpoint := listenEphemeral(t, rep)
	t.Cleanup(func() { rep.Close() })
	go func() {
		for {
			if _, err := rep.Recv(); err != nil {
				return
			}
			server.requests.Add(1)
			server.mu.Lock()
			frames := [][]byte{seqFrame(uint64(server.cut)), server.publisher} //nolint:gosec // signed on the wire
			frames = append(frames, server.batches...)
			silent := server.silent
			server.mu.Unlock()
			if silent {
				<-ctx.Done()
				_ = rep.Close()
				return
			}
			if err := rep.Send(zmq4.NewMsgFrom(frames...)); err != nil {
				return
			}
		}
	}()
	return server, endpoint
}

func newSnapshotHarness(t *testing.T, cut int64, batches ...[]byte) (*subscriberHarness, *snapshotServer) {
	t.Helper()
	return newSnapshotHarnessWithTimers(t, kvevents.ReplayTimersForTest{}, cut, batches...)
}

func newSnapshotHarnessWithTimers(
	t *testing.T, timers kvevents.ReplayTimersForTest, cut int64, batches ...[]byte,
) (*subscriberHarness, *snapshotServer) {
	t.Helper()
	return newSnapshotHarnessWithTimeout(t, timers, 0, cut, batches...)
}

func newSnapshotHarnessWithTimeout(
	t *testing.T, timers kvevents.ReplayTimersForTest, snapshotTimeout time.Duration, cut int64, batches ...[]byte,
) (*subscriberHarness, *snapshotServer) {
	t.Helper()
	h, server, pool := newSnapshotSubscriber(t, timers, snapshotTimeout)
	server.set(cut, batches...)
	pool.Start(h.ctx)
	return h, server
}

// The caller starts the workers so a test can queue frames before decoding.
func newSnapshotSubscriber(
	t *testing.T, timers kvevents.ReplayTimersForTest, snapshotTimeout time.Duration, options ...kvevents.SubscriberOption,
) (*subscriberHarness, *snapshotServer, *kvevents.Pool) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	t.Cleanup(cancel)

	index, _, pool := newUnstartedTestPool(t, ctx, snapshotTimeout)

	pub := zmq4.NewPub(ctx)
	pubEndpoint := listenEphemeral(t, pub)
	server, snapshotEndpoint := startSnapshotServer(t, ctx)

	subManager := kvevents.NewSubscriberManagerWithReplayTimersForTest(pool, timers, options...)
	t.Cleanup(func() {
		_ = pub.Close()
		shutdownSubscriberManager(ctx, subManager)
	})
	require.NoError(t, subManager.EnsureSubscriber(
		ctx, t.Name(), "10.0.0.1:8000", pubEndpoint, snapshotEndpoint, "kv@", true))
	// The snapshot tests count frames and snapshot requests, so instead of
	// resending, wait until the publisher has the subscription: nothing sent
	// after that is dropped.
	require.Eventually(t, func() bool {
		return slices.Contains(pub.(zmq4.Topics).Topics(), "kv@")
	}, 5*time.Second, 10*time.Millisecond, "the subscriber never subscribed")

	return &subscriberHarness{
		ctx: ctx, index: index, pub: pub, subManager: subManager,
		topic: []byte("kv@10.0.0.1:8000@TestModel"),
	}, server, pool
}

func (h *subscriberHarness) indexed(hash uint64) bool {
	_, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", hash))
	return err == nil
}

// A request key can outlive the last placement. Check actual residency.
func (h *subscriberHarness) resident(hash uint64) bool {
	key, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", hash))
	if err != nil {
		return false
	}
	hits, err := h.index.Lookup(h.ctx, []kvblock.BlockHash{key}, nil)
	return err == nil && len(hits[key]) != 0
}

func TestZMQSubscriber_DecodeFailureClearsQueuedStores(t *testing.T) {
	timers := kvevents.ReplayTimersForTest{Cooldown: 200 * time.Millisecond}
	h, server, pool := newSnapshotSubscriber(t, timers, 0, kvevents.WithResetOnLoss())
	server.set(-2)
	heartbeat := identified(t, buildEventPayload(t), 0)
	bad := slices.Clone(heartbeat)
	bad[1] = 0xc1 // invalid timestamp, valid publisher ID
	h.send(t, 0, bad)
	h.send(t, 1, identified(t, buildDistinctBlockStoredPayload(t, 100), 0))
	// Hold the worker until the store is queued behind the corrupt batch.
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(metrics.PoolQueueDepth) == 2
	}, 5*time.Second, 10*time.Millisecond)
	pool.Start(h.ctx)
	require.Eventually(t, func() bool { return h.resident(100) }, 5*time.Second, 10*time.Millisecond)

	// The subscriber discovers the decode failure on the eviction. The
	// failed snapshot cannot remove the queued store on its behalf.
	h.send(t, 2, identified(t, buildBlockRemovedPayload(t, 100), 0))
	require.Eventually(t, func() bool { return server.requests.Load() == 1 && !h.resident(100) },
		3*time.Second, 10*time.Millisecond, "an evicted block survived a failed rebuild")

	// Heartbeats from the same publisher retry after cooldown.
	server.set(1000, buildDistinctBlockStoredPayload(t, 200))
	seq := uint64(3)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		require.NoError(c, h.pub.Send(zmq4.NewMsgFrom(h.topic, seqFrame(seq), heartbeat)))
		seq++
		assert.True(c, h.resident(200))
	}, 3*time.Second, 30*time.Millisecond)
	assert.False(t, h.resident(100))
}

func TestZMQSubscriber_SharedGapDuringCooldown(t *testing.T) {
	h, server, pool := newSnapshotSubscriber(t, kvevents.ReplayTimersForTest{}, 0, kvevents.WithResetOnLoss())
	pool.Start(h.ctx)
	server.set(5, buildDistinctBlockStoredPayload(t, 100))
	h.send(t, 5, identified(t, buildEventPayload(t), 0))
	require.Eventually(t, func() bool { return h.resident(100) }, 5*time.Second, 10*time.Millisecond)

	// A restarted publisher can supply a complete live stream from zero
	// even if the snapshot request fails and starts the cooldown.
	server.set(-2)
	h.send(t, 0, identified(t, buildDistinctBlockStoredPayload(t, 200), 1))
	require.Eventually(t, func() bool { return h.resident(200) && !h.resident(100) }, 5*time.Second, 10*time.Millisecond)
	// The missing batch may have evicted 200. Withhold later stores too.
	before := readCounterVec(t, metrics.EventsDropped, t.Name(), "replay_cooldown")
	h.send(t, 2, identified(t, buildEventPayload(t), 1))
	require.Eventually(t, func() bool { return !h.resident(200) }, 5*time.Second, 10*time.Millisecond)
	assert.Equal(t, before, readCounterVec(t, metrics.EventsDropped, t.Name(), "replay_cooldown"))
	h.send(t, 3, identified(t, buildDistinctBlockStoredPayload(t, 300), 1))
	require.Eventually(t, func() bool {
		return readCounterVec(t, metrics.EventsDropped, t.Name(), "replay_cooldown") == before+1 && !h.resident(200)
	}, 5*time.Second, 10*time.Millisecond)
	assert.False(t, h.resident(300))
	assert.Equal(t, int32(2), server.requests.Load())
}

func TestZMQSubscriber_SharedContiguousResume(t *testing.T) {
	for _, loss := range []string{"missing_publisher", "malformed_frame", "disconnect"} {
		t.Run(loss, func(t *testing.T) {
			timers := kvevents.ReplayTimersForTest{RetryInterval: 100 * time.Millisecond}
			h, server, pool := newSnapshotSubscriber(t, timers, 0, kvevents.WithResetOnLoss())
			pool.Start(h.ctx)
			server.set(5, buildDistinctBlockStoredPayload(t, 100))
			heartbeat := identified(t, buildEventPayload(t), 0)
			h.send(t, 5, heartbeat)
			require.Eventually(t, func() bool { return h.resident(100) }, 5*time.Second, 10*time.Millisecond)
			switch loss {
			case "missing_publisher":
				h.send(t, 6, buildEventPayload(t))
			case "malformed_frame":
				require.NoError(t, h.pub.Send(zmq4.NewMsgFrom(h.topic, seqFrame(6))))
			case "disconnect":
				endpoint := "tcp://" + h.pub.Addr().String()
				require.NoError(t, h.pub.Close())
				h.pub = zmq4.NewPub(h.ctx)
				t.Cleanup(func() { _ = h.pub.Close() })
				require.NoError(t, h.pub.Listen(endpoint))
				require.Eventually(t, func() bool {
					return slices.Contains(h.pub.(zmq4.Topics).Topics(), "kv@")
				}, 5*time.Second, 10*time.Millisecond)
			}
			require.Eventually(t, func() bool { return !h.resident(100) }, 5*time.Second, 10*time.Millisecond)
			// No gap forces a rebuild. Losing the cursor must do it.
			server.set(6, buildDistinctBlockStoredPayload(t, 200))
			h.send(t, 6, heartbeat)
			require.Eventually(t, func() bool { return h.resident(200) }, 5*time.Second, 10*time.Millisecond)
			assert.Equal(t, int32(2), server.requests.Load())
		})
	}
}

func TestZMQSubscriber_SnapshotLoadsStateAndResumesAfterCut(t *testing.T) {
	h, server := newSnapshotHarness(t, 5, buildDistinctBlockStoredPayload(t, 100))

	// The first frame is inside the snapshot: it triggers the load and is not applied.
	h.send(t, 5, buildDistinctBlockStoredPayload(t, 999))
	require.Eventually(t, func() bool { return h.indexed(100) }, 5*time.Second, 50*time.Millisecond)
	h.send(t, 6, buildDistinctBlockStoredPayload(t, 200))
	require.Eventually(t, func() bool { return h.indexed(200) }, 5*time.Second, 50*time.Millisecond)
	assert.False(t, h.indexed(999), "a frame at or before the cut is already in the snapshot")
	assert.Equal(t, int32(1), server.requests.Load())
}

func TestZMQSubscriber_SnapshotRebuildsPodOnGap(t *testing.T) {
	h, server := newSnapshotHarness(t, 5, buildDistinctBlockStoredPayload(t, 100))
	h.send(t, 5, buildEventBatchPayload(t))
	require.Eventually(t, func() bool { return h.indexed(100) }, 5*time.Second, 50*time.Millisecond)

	oldRequestKey, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", 100))
	require.NoError(t, err)

	server.set(8, buildDistinctBlockStoredPayload(t, 300))
	h.send(t, 8, buildEventBatchPayload(t))
	require.Eventually(t, func() bool {
		oldHits, lookupErr := h.index.Lookup(h.ctx, []kvblock.BlockHash{oldRequestKey}, nil)
		return lookupErr == nil && len(oldHits[oldRequestKey]) == 0 && h.indexed(300)
	}, 5*time.Second, 50*time.Millisecond, "a gap must replace the pod's state with a new snapshot")
	assert.Equal(t, int32(2), server.requests.Load())
}

func TestZMQSubscriber_UnavailableSnapshotIndexesLiveEvents(t *testing.T) {
	h, server := newSnapshotHarness(t, -2)
	h.send(t, 5, buildDistinctBlockStoredPayload(t, 100))
	h.send(t, 6, buildDistinctBlockStoredPayload(t, 200))
	require.Eventually(t, func() bool { return h.indexed(100) && h.indexed(200) },
		5*time.Second, 50*time.Millisecond, "live frames must be indexed while the snapshot is unavailable")
	assert.Equal(t, int32(1), server.requests.Load(), "the snapshot is retried only after the cooldown")
}

func TestZMQSubscriber_SilentSnapshotServerTimesOut(t *testing.T) {
	h, server := newSnapshotHarnessWithTimeout(t, kvevents.ReplayTimersForTest{}, 100*time.Millisecond, 5)
	server.mu.Lock()
	server.silent = true
	server.mu.Unlock()

	h.send(t, 5, buildDistinctBlockStoredPayload(t, 100))
	require.Eventually(t, func() bool { return h.indexed(100) }, 5*time.Second, 20*time.Millisecond,
		"live frames must be indexed once the snapshot request times out")
	assert.Equal(t, int32(1), server.requests.Load())
}

func TestZMQSubscriber_SnapshotCooldown(t *testing.T) {
	t.Run("short_cooldown_allows_retry_after_expiry", func(t *testing.T) {
		h, server := newSnapshotHarnessWithTimers(t,
			kvevents.ReplayTimersForTest{Cooldown: 150 * time.Millisecond}, -2)
		// The snapshot is unavailable, so the block is indexed from the live event.
		h.send(t, 5, buildDistinctBlockStoredPayload(t, 100))
		require.Eventually(t, func() bool { return server.requests.Load() == 1 && h.indexed(100) },
			5*time.Second, 20*time.Millisecond)
		liveKey, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", 100))
		require.NoError(t, err)

		// The retry loads a snapshot without that block. Frames sent while waiting
		// keep the block live, and the cut is above every one of them, so no gap
		// triggers another load.
		server.set(1000, buildDistinctBlockStoredPayload(t, 200))
		payload := buildDistinctBlockStoredPayload(t, 100)
		seq := uint64(6)
		require.EventuallyWithT(t, func(c *assert.CollectT) {
			require.NoError(c, h.pub.Send(zmq4.NewMsgFrom(h.topic, seqFrame(seq), payload)))
			seq++
			assert.GreaterOrEqual(c, server.requests.Load(), int32(2))
			assert.True(c, h.indexed(200))
		}, 2*time.Second, 30*time.Millisecond, "the snapshot must retry after the configured cooldown expires")
		liveHits, err := h.index.Lookup(h.ctx, []kvblock.BlockHash{liveKey}, nil)
		require.NoError(t, err)
		assert.Empty(t, liveHits[liveKey], "the snapshot replaces the live-only state")
	})

	t.Run("non_positive_cooldown_falls_back_to_default", func(t *testing.T) {
		h, server := newSnapshotHarnessWithTimers(t,
			kvevents.ReplayTimersForTest{Cooldown: -time.Second}, -2)
		h.send(t, 5, buildDistinctBlockStoredPayload(t, 100))
		h.send(t, 6, buildDistinctBlockStoredPayload(t, 200))
		require.Eventually(t, func() bool { return h.indexed(100) && h.indexed(200) },
			5*time.Second, 50*time.Millisecond)
		assert.Equal(t, int32(1), server.requests.Load(), "non-positive cooldown must fall back to default")
	})
}

func TestZMQSubscriber_SnapshotSequenceResetReloadsPod(t *testing.T) {
	h, server := newSnapshotHarness(t, 5, buildDistinctBlockStoredPayload(t, 100))
	h.send(t, 5, buildEventBatchPayload(t))
	require.Eventually(t, func() bool { return h.indexed(100) }, 5*time.Second, 50*time.Millisecond)
	oldRequestKey, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", 100))
	require.NoError(t, err)

	// The engine restarted at the same address: its publisher numbers from zero again.
	server.set(0, buildDistinctBlockStoredPayload(t, 300))
	h.send(t, 0, buildDistinctBlockStoredPayload(t, 999))
	require.Eventually(t, func() bool {
		oldHits, lookupErr := h.index.Lookup(h.ctx, []kvblock.BlockHash{oldRequestKey}, nil)
		return lookupErr == nil && len(oldHits[oldRequestKey]) == 0 && h.indexed(300)
	}, 5*time.Second, 50*time.Millisecond, "a sequence reset must replace the pod's state with a new snapshot")
	assert.False(t, h.indexed(999), "a frame at or before the cut is already in the snapshot")
	assert.Equal(t, int32(2), server.requests.Load())
}

func TestZMQSubscriber_SnapshotMetrics(t *testing.T) {
	liveOnly := func() float64 {
		var m dto.Metric
		require.NoError(t, metrics.LiveOnlySubscribers.Write(&m))
		return m.GetGauge().GetValue()
	}
	loads := func() uint64 {
		var m dto.Metric
		require.NoError(t, metrics.SnapshotLoadDuration.Write(&m))
		return m.GetHistogram().GetSampleCount()
	}
	before := loads()
	baseline := liveOnly()

	h, server := newSnapshotHarness(t, -2)
	h.send(t, 5, buildDistinctBlockStoredPayload(t, 100))
	require.Eventually(t, func() bool { return h.indexed(100) && liveOnly() == baseline+1 },
		5*time.Second, 50*time.Millisecond, "a subscriber whose snapshot failed must be counted as live-only")
	assert.Equal(t, before, loads(), "an unavailable snapshot is not a load")

	// The engine restarted and serves a snapshot.
	server.set(0, buildDistinctBlockStoredPayload(t, 300))
	h.send(t, 0, buildEventBatchPayload(t))
	require.Eventually(t, func() bool { return h.indexed(300) && liveOnly() == baseline },
		5*time.Second, 50*time.Millisecond, "a loaded snapshot must leave the live-only count")
	assert.Equal(t, before+1, loads())

	// The snapshot is unavailable when a gap rebuilds the pod.
	server.set(-2)
	h.send(t, 3, buildDistinctBlockStoredPayload(t, 400))
	require.Eventually(t, func() bool { return h.indexed(400) && liveOnly() == baseline+1 },
		5*time.Second, 50*time.Millisecond, "a failed rebuild must count the subscriber as live-only again")
	assert.Equal(t, before+1, loads())

	// A restart from sequence 0 whose rebuild fails still indexes a complete stream.
	h.send(t, 0, buildDistinctBlockStoredPayload(t, 500))
	require.Eventually(t, func() bool { return h.indexed(500) && liveOnly() == baseline },
		5*time.Second, 50*time.Millisecond, "a restart from sequence 0 must leave the live-only count")
	assert.Equal(t, before+1, loads())

	// A removed live-only subscriber leaves the count.
	h, _ = newSnapshotHarness(t, -2)
	h.send(t, 5, buildDistinctBlockStoredPayload(t, 600))
	require.Eventually(t, func() bool { return h.indexed(600) && liveOnly() == baseline+1 },
		5*time.Second, 50*time.Millisecond)
	require.True(t, h.subManager.RemoveSubscriber(h.ctx, t.Name()))
	require.Eventually(t, func() bool { return liveOnly() == baseline },
		5*time.Second, 50*time.Millisecond, "a removed live-only subscriber must leave the count")
}

func TestZMQSubscriber_PublisherChangeReloadsSnapshot(t *testing.T) {
	h, server := newSnapshotHarness(t, 5, buildDistinctBlockStoredPayload(t, 100))
	server.setPublisher(1)
	h.send(t, 5, identified(t, buildEventBatchPayload(t), 1))
	require.Eventually(t, func() bool { return h.indexed(100) }, 5*time.Second, 50*time.Millisecond)
	oldRequestKey, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", 100))
	require.NoError(t, err)

	// A restarted engine whose first frame continues the old sequence.
	server.setPublisher(2)
	server.set(6, buildDistinctBlockStoredPayload(t, 300))
	h.send(t, 6, identified(t, buildDistinctBlockStoredPayload(t, 999), 2))
	require.Eventually(t, func() bool {
		oldHits, lookupErr := h.index.Lookup(h.ctx, []kvblock.BlockHash{oldRequestKey}, nil)
		return lookupErr == nil && len(oldHits[oldRequestKey]) == 0 && h.indexed(300)
	}, 5*time.Second, 50*time.Millisecond, "a new publisher identity must replace the pod's state")
	assert.False(t, h.indexed(999), "a frame at or before the cut is already in the snapshot")
	assert.Equal(t, int32(2), server.requests.Load())
}

func TestZMQSubscriber_SnapshotFromAnotherPublisherIsNotApplied(t *testing.T) {
	// The engine restarted between the live frame and the snapshot request.
	h, server := newSnapshotHarness(t, 2, buildDistinctBlockStoredPayload(t, 100))
	server.setPublisher(2)
	h.send(t, 5, identified(t, buildDistinctBlockStoredPayload(t, 200), 1))
	require.Eventually(t, func() bool { return h.indexed(200) }, 5*time.Second, 50*time.Millisecond,
		"live frames must be indexed while no matching snapshot is loaded")
	assert.False(t, h.indexed(100), "a snapshot from another publisher must not be applied")
	oldRequestKey, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", 200))
	require.NoError(t, err)

	h.send(t, 3, identified(t, buildDistinctBlockStoredPayload(t, 300), 2))
	require.Eventually(t, func() bool {
		oldHits, lookupErr := h.index.Lookup(h.ctx, []kvblock.BlockHash{oldRequestKey}, nil)
		return lookupErr == nil && len(oldHits[oldRequestKey]) == 0 && h.indexed(100) && h.indexed(300)
	}, 5*time.Second, 50*time.Millisecond, "the restarted publisher's snapshot must replace the old blocks")
	assert.Equal(t, int32(2), server.requests.Load())
}

func readCounterVec(t *testing.T, vec *prometheus.CounterVec, labels ...string) float64 {
	t.Helper()
	var m dto.Metric
	require.NoError(t, vec.WithLabelValues(labels...).Write(&m))
	return m.GetCounter().GetValue()
}

func TestZMQSubscriber_GapAndCooldownDropMetrics(t *testing.T) {
	h, server := newSnapshotHarness(t, 5, buildDistinctBlockStoredPayload(t, 100))
	podID := t.Name()
	h.send(t, 5, buildEventBatchPayload(t))
	require.Eventually(t, func() bool { return h.indexed(100) },
		5*time.Second, 50*time.Millisecond)

	// The engine restarts and its snapshot is unavailable, so the cooldown is
	// active while the restarted stream is indexed from sequence 0.
	server.set(-2)
	h.send(t, 0, buildDistinctBlockStoredPayload(t, 200))
	require.Eventually(t, func() bool { return h.indexed(200) },
		5*time.Second, 50*time.Millisecond)
	gapsBefore := readCounterVec(t, metrics.EventsSequenceGaps, podID)
	missedBefore := readCounterVec(t, metrics.EventsMissed, podID)
	droppedBefore := readCounterVec(t, metrics.EventsDropped, podID, "replay_cooldown")

	// Sequence 4 leaves a gap of 3 missed events (1, 2, 3).
	h.send(t, 4, buildDistinctBlockStoredPayload(t, 400))
	require.Eventually(t, func() bool {
		return readCounterVec(t, metrics.EventsSequenceGaps, podID) >= gapsBefore+1
	}, 5*time.Second, 50*time.Millisecond)

	assert.Equal(t, missedBefore+3, readCounterVec(t, metrics.EventsMissed, podID))
	assert.Equal(t, droppedBefore+1, readCounterVec(t, metrics.EventsDropped, podID, "replay_cooldown"))
	assert.False(t, h.indexed(400), "an event past an unrecovered gap must not reach the index")
	assert.Equal(t, int32(2), server.requests.Load(), "the gap waits out the cooldown")

	// Seq 5 follows the dropped seq 4, so no further sequence is missed.
	h.send(t, 5, buildDistinctBlockStoredPayload(t, 500))
	require.Eventually(t, func() bool {
		return readCounterVec(t, metrics.EventsDropped, podID, "replay_cooldown") >= droppedBefore+2
	}, 5*time.Second, 50*time.Millisecond)
	assert.Equal(t, gapsBefore+1, readCounterVec(t, metrics.EventsSequenceGaps, podID))
	assert.Equal(t, missedBefore+3, readCounterVec(t, metrics.EventsMissed, podID))

	// Seq 8 misses seq 6 and 7.
	h.send(t, 8, buildDistinctBlockStoredPayload(t, 800))
	require.Eventually(t, func() bool {
		return readCounterVec(t, metrics.EventsDropped, podID, "replay_cooldown") >= droppedBefore+3
	}, 5*time.Second, 50*time.Millisecond)
	assert.Equal(t, gapsBefore+2, readCounterVec(t, metrics.EventsSequenceGaps, podID))
	assert.Equal(t, missedBefore+5, readCounterVec(t, metrics.EventsMissed, podID))

	// Seq 10 misses seq 9.
	h.send(t, 10, buildDistinctBlockStoredPayload(t, 1000))
	require.Eventually(t, func() bool {
		return readCounterVec(t, metrics.EventsDropped, podID, "replay_cooldown") >= droppedBefore+4
	}, 5*time.Second, 50*time.Millisecond)
	assert.Equal(t, gapsBefore+3, readCounterVec(t, metrics.EventsSequenceGaps, podID))
	assert.Equal(t, missedBefore+6, readCounterVec(t, metrics.EventsMissed, podID))
}

func TestZMQSubscriber_MalformedFrameIncrementsDroppedMetric(t *testing.T) {
	h, _ := newSnapshotHarness(t, -1)
	podID := t.Name()
	droppedBefore := readCounterVec(t, metrics.EventsDropped, podID, "malformed_frame")

	// Send a 2-frame message (missing payload frame) with the subscribed topic.
	require.NoError(t, h.pub.Send(zmq4.NewMsgFrom(h.topic, seqFrame(0))))
	require.Eventually(t, func() bool {
		return readCounterVec(t, metrics.EventsDropped, podID, "malformed_frame") >= droppedBefore+1
	}, 5*time.Second, 50*time.Millisecond)
}

func TestZMQSubscriber_DecodeErrorSeriesCleanedUpOnRemove(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()

	const (
		podID          = "default/pod-decode-cleanup"
		sourceEndpoint = "10.0.9.5:8000"
	)
	t.Cleanup(func() { metrics.CleanupSubscriber(podID) })

	index, err := kvblock.NewIndex(ctx, kvblock.DefaultIndexConfig())
	require.NoError(t, err)
	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(kvblock.DefaultTokenProcessorConfig())
	require.NoError(t, err)
	pool, err := kvevents.NewPool(kvevents.DefaultConfig(), index, tokenProcessor, engineadapter.NewVLLMAdapter())
	require.NoError(t, err)
	pool.Start(ctx)
	defer pool.Shutdown(ctx)

	pub := zmq4.NewPub(ctx)
	pubEndpoint := listenEphemeral(t, pub)
	defer pub.Close()

	subManager := kvevents.NewSubscriberManager(pool)
	defer subManager.Shutdown(ctx)
	require.NoError(t, subManager.EnsureSubscriber(
		ctx, podID, sourceEndpoint, pubEndpoint, "", "kv@", true))

	topic := []byte("kv@" + sourceEndpoint + "@TestModel")
	require.Eventually(t, func() bool {
		if readCounterVec(t, metrics.EventsDropped, podID, "decode_error") >= 1 {
			return true
		}
		_ = pub.Send(zmq4.NewMsgFrom(topic, seqFrame(0), []byte{0xff}))
		return false
	}, 5*time.Second, 20*time.Millisecond)

	gatherDropped := func(tb require.TestingT) map[string]map[string]float64 {
		reg := prometheus.NewRegistry()
		reg.MustRegister(metrics.EventsDropped)
		mfs, gatherErr := reg.Gather()
		require.NoError(tb, gatherErr)
		got := make(map[string]map[string]float64)
		for _, mf := range mfs {
			for _, m := range mf.GetMetric() {
				var labelPod, labelReason string
				for _, l := range m.GetLabel() {
					switch l.GetName() {
					case "pod_identifier":
						labelPod = l.GetValue()
					case "reason":
						labelReason = l.GetValue()
					}
				}
				if got[labelPod] == nil {
					got[labelPod] = make(map[string]float64)
				}
				got[labelPod][labelReason] = m.GetCounter().GetValue()
			}
		}
		return got
	}

	series := gatherDropped(t)
	assert.Equal(t, 1.0, series[podID]["decode_error"])
	assert.Empty(t, series[sourceEndpoint])

	require.True(t, subManager.RemoveSubscriber(ctx, podID))
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		assert.Empty(c, gatherDropped(c)[podID])
	}, 5*time.Second, 20*time.Millisecond)
}

// A snapshot rebuild carries the engine timestamps of the batches it replaces,
// so observing lag for it would report the age of the snapshot rather than how
// far behind live indexing is.
func TestZMQSubscriber_SnapshotSkipsProcessingLagMetric(t *testing.T) {
	// The metric is per engine and pod, so the count comes from every child.
	// An unchanged count is the whole contract: no sample was taken at all, so
	// the sum cannot have moved either.
	readLagCount := func() uint64 {
		ch := make(chan prometheus.Metric, 64)
		metrics.EventsProcessingLag.Collect(ch)
		close(ch)
		var count uint64
		for metric := range ch {
			var m dto.Metric
			require.NoError(t, metric.Write(&m))
			count += m.GetHistogram().GetSampleCount()
		}
		return count
	}

	countBefore := readLagCount()
	h, _ := newSnapshotHarness(t, 5, buildDistinctBlockStoredPayload(t, 100))

	h.send(t, 5, buildDistinctBlockStoredPayload(t, 999))
	require.Eventually(t, func() bool { return h.indexed(100) }, 5*time.Second, 50*time.Millisecond)

	assert.Equal(t, countBefore, readLagCount(), "a snapshot rebuild must not sample the lag histogram")
}

func makeTestTokens(blockHash uint64) []uint32 {
	tokens := make([]uint32, 64)
	for i := range tokens {
		tokens[i] = uint32(blockHash) + uint32(i) + 1 //#nosec G115 -- test data is small
	}
	return tokens
}

func buildEventPayloadAt(t *testing.T, timestamp float64, events ...[]any) []byte {
	t.Helper()

	rawEvents := make([]msgpack.RawMessage, 0, len(events))
	for _, event := range events {
		rawEvent, err := msgpack.Marshal(event)
		require.NoError(t, err)
		rawEvents = append(rawEvents, rawEvent)
	}

	batch := []any{
		timestamp,
		rawEvents,
		nil,
	}

	var buf bytes.Buffer
	enc := msgpack.NewEncoder(&buf)
	enc.UseArrayEncodedStructs(true)
	require.NoError(t, enc.Encode(batch))
	return buf.Bytes()
}
