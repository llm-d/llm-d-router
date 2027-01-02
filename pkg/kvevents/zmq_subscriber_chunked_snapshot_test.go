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
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-zeromq/zmq4"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

// chunkedSnapshotServer answers snapshot requests as SGLang's publisher does:
// a ROUTER socket that sends one [header, batch] message per chunk.
type chunkedSnapshotServer struct {
	mu        sync.Mutex
	status    kvevents.SnapshotStatus
	cursor    int64
	publisher []byte
	batches   [][]byte // one batch per chunk
	// busyReplies is how many snapshot requests are answered busy before the
	// snapshot is served.
	busyReplies int
	// sent bounds how many chunks go out, to cut a reply short; 0 sends all.
	sent int
	// hangUp closes the socket after a reply, as a publisher that exits
	// mid-reply.
	hangUp bool
	// gate, when set, holds each snapshot reply until it is closed.
	gate chan struct{}
	// cursorGate, when set, holds each cursor reply until it is closed.
	cursorGate chan struct{}
	// laterCursor, when set, is the cursor of every chunk after the first.
	laterCursor *int64
	// cursorStep is added to cursor after each cursor reply, as by an engine
	// that keeps publishing.
	cursorStep int64
	// topic is named in every header; the harness sets it to the live topic.
	topic string
	// withoutTopic serves six-field headers, without the topic, and ignores
	// cursor requests.
	withoutTopic bool
	requests     atomic.Int32
	cursors      atomic.Int32
	// cursorsAtRequest is the value of cursors at the last snapshot request.
	cursorsAtRequest atomic.Int32
}

// header encodes a KVSnapshotHeader. The caller holds mu.
func (s *chunkedSnapshotServer) header(
	status kvevents.SnapshotStatus, cursor int64, index, total int,
) ([]byte, error) {
	fields := []any{1, status, cursor, index, total, s.publisher}
	if !s.withoutTopic {
		fields = append(fields, s.topic)
	}
	return msgpack.Marshal(fields)
}

func startChunkedSnapshotServer(t *testing.T, ctx context.Context) (*chunkedSnapshotServer, string) {
	t.Helper()
	server := &chunkedSnapshotServer{publisher: publisherID(0)}
	router := zmq4.NewRouter(ctx)
	endpoint := listenEphemeral(t, router)
	t.Cleanup(func() { router.Close() })
	emptyBatch := buildEventPayload(t)
	go func() {
		for {
			msg, err := router.Recv()
			if err != nil {
				return
			}
			if len(msg.Frames) != 3 {
				continue
			}
			client := msg.Frames[0]
			if string(msg.Frames[2]) == "cursor" {
				server.mu.Lock()
				withoutTopic, gate := server.withoutTopic, server.cursorGate
				header, err := server.header(server.status, server.cursor, 0, 0)
				server.cursor += server.cursorStep
				server.mu.Unlock()
				if !assert.NoError(t, err) {
					return
				}
				if withoutTopic {
					continue
				}
				server.cursors.Add(1)
				if gate != nil {
					select {
					case <-gate:
					case <-ctx.Done():
						return
					}
				}
				if err := router.Send(zmq4.NewMsgFrom(client, []byte{}, header)); err != nil {
					return
				}
				continue
			}
			if string(msg.Frames[2]) != "snapshot" {
				continue
			}
			server.cursorsAtRequest.Store(server.cursors.Load())
			server.requests.Add(1)
			server.mu.Lock()
			status := server.status
			if server.busyReplies > 0 {
				server.busyReplies--
				status = kvevents.SnapshotBusy
			}
			batches := server.batches
			if status != kvevents.SnapshotOK || len(batches) == 0 {
				batches = [][]byte{emptyBatch}
			}
			total := len(batches)
			sent := total
			if server.sent > 0 {
				sent = server.sent
			}
			replies := make([]zmq4.Msg, 0, sent)
			for index, batch := range batches[:sent] {
				cursor := server.cursor
				if index > 0 && server.laterCursor != nil {
					cursor = *server.laterCursor
				}
				header, err := server.header(status, cursor, index, total)
				if !assert.NoError(t, err) {
					server.mu.Unlock()
					return
				}
				replies = append(replies, zmq4.NewMsgFrom(client, []byte{}, header, batch))
			}
			hangUp, gate := server.hangUp, server.gate
			server.mu.Unlock()
			if gate != nil {
				select {
				case <-gate:
				case <-ctx.Done():
					return
				}
			}
			for _, reply := range replies {
				if err := router.Send(reply); err != nil {
					return
				}
			}
			if hangUp {
				_ = router.Close()
				return
			}
		}
	}()
	return server, endpoint
}

// buildSGLangStoredPayload is an SGLang batch with one BlockStored of
// blockHash: [type, hashes, parent, tokens, block_size, lora_id, medium].
func buildSGLangStoredPayload(t *testing.T, blockHash uint64) []byte {
	t.Helper()
	return buildEventPayload(t, []any{
		string(kvevents.EventTypeBlockStored),
		[]uint64{blockHash},
		nil,
		makeTestTokens(blockHash),
		64,
		nil,
		"GPU",
	})
}

func newChunkedSnapshotHarness(
	t *testing.T, configure func(*chunkedSnapshotServer),
) (*subscriberHarness, *chunkedSnapshotServer) {
	t.Helper()
	return newChunkedSnapshotHarnessWithTimers(t, kvevents.SubscriberTimersForTest{}, configure)
}

func newChunkedSnapshotHarnessWithTimers(
	t *testing.T, timers kvevents.SubscriberTimersForTest,
	configure func(*chunkedSnapshotServer),
) (*subscriberHarness, *chunkedSnapshotServer) {
	t.Helper()
	return newChunkedSnapshotHarnessWithTopic(t, timers, "kv@", sglangTestTopic, configure)
}

func newChunkedSnapshotHarnessWithTopic(
	t *testing.T, timers kvevents.SubscriberTimersForTest,
	topicFilter, topic string, configure func(*chunkedSnapshotServer),
) (*subscriberHarness, *chunkedSnapshotServer) {
	t.Helper()
	return newChunkedSnapshotHarnessWithTimeout(t, timers, 0, topicFilter, topic, configure)
}

func newChunkedSnapshotHarnessWithTimeout(
	t *testing.T, timers kvevents.SubscriberTimersForTest, snapshotTimeout time.Duration,
	topicFilter, topic string, configure func(*chunkedSnapshotServer),
) (*subscriberHarness, *chunkedSnapshotServer) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)

	index, err := kvblock.NewIndex(ctx, kvblock.DefaultIndexConfig())
	require.NoError(t, err)
	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(kvblock.DefaultTokenProcessorConfig())
	require.NoError(t, err)
	pool, err := kvevents.NewPoolWithSnapshotTimeoutForTest(
		kvevents.DefaultConfig(), index, tokenProcessor, engineadapter.NewSGLangAdapter(), snapshotTimeout)
	require.NoError(t, err)
	pool.Start(ctx)

	pub := zmq4.NewPub(ctx)
	pubEndpoint := listenEphemeral(t, pub)
	server, snapshotEndpoint := startChunkedSnapshotServer(t, ctx)
	server.mu.Lock()
	server.topic = topic
	configure(server)
	server.mu.Unlock()

	subManager := kvevents.NewSubscriberManagerWithTimersForTest(pool, timers)
	require.NoError(t, subManager.EnsureSubscriber(
		ctx, t.Name(), "10.0.0.1:8000", pubEndpoint, snapshotEndpoint, topicFilter, true))
	t.Cleanup(func() {
		_ = pub.Close()
		shutdownSubscriberManager(ctx, subManager)
		pool.Shutdown(ctx)
		cancel()
	})
	topics, ok := pub.(zmq4.Topics)
	require.True(t, ok)
	require.Eventually(t, func() bool { return len(topics.Topics()) > 0 }, 5*time.Second, 10*time.Millisecond,
		"the subscription must reach the publisher before frames are sent")
	return &subscriberHarness{
		ctx: ctx, index: index, pub: pub, subManager: subManager,
		topic: []byte(topic),
	}, server
}

func TestSGLangChunkedSnapshot_LoadsEveryChunkAndResumesAfterCursor(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{
			buildSGLangStoredPayload(t, 100),
			buildSGLangStoredPayload(t, 101),
			buildSGLangStoredPayload(t, 102),
		}
	})

	// The snapshot loads on connect. The first frame is inside it and is not applied.
	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	require.Eventually(t, func() bool { return h.indexed(100) && h.indexed(101) && h.indexed(102) },
		5*time.Second, 50*time.Millisecond, "every chunk of the snapshot must be loaded")
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 200), 0))
	require.Eventually(t, func() bool { return h.indexed(200) }, 5*time.Second, 50*time.Millisecond)
	assert.False(t, h.indexed(999), "a frame at or before the cursor is already in the snapshot")
	assert.Equal(t, int32(1), server.requests.Load())
}

func TestSGLangChunkedSnapshot_EmptyPublisherResumesFromTheStart(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.cursor = -1
	})

	// A stream that starts at sequence 0 is complete: no snapshot is needed
	// beyond the one loaded on connect.
	h.send(t, 0, identified(t, buildSGLangStoredPayload(t, 300), 0))
	require.Eventually(t, func() bool { return h.indexed(300) }, 5*time.Second, 50*time.Millisecond)
	assert.Equal(t, int32(1), server.requests.Load(), "a stream that starts at 0 needs no snapshot beyond the one loaded on connect")
}

func TestSGLangChunkedSnapshot_FailedPublisherIndexesLiveEvents(t *testing.T) {
	for name, status := range map[string]kvevents.SnapshotStatus{
		"failed":         kvevents.SnapshotFailed,
		"unknown_status": 7,
	} {
		t.Run(name, func(t *testing.T) {
			h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
				s.status = status
				s.cursor = 5
			})

			h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 400), 0))
			h.send(t, 7, identified(t, buildSGLangStoredPayload(t, 401), 0))
			require.Eventually(t, func() bool { return h.indexed(400) && h.indexed(401) },
				5*time.Second, 50*time.Millisecond, "live frames must be indexed while the publisher cannot serve a snapshot")
			assert.Equal(t, int32(1), server.requests.Load(), "a failed publisher is not asked again")
		})
	}
}

func TestSGLangChunkedSnapshot_FailedPublisherIsAskedAgainAfterARestart(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.status = kvevents.SnapshotFailed
		s.cursor = 5
	})
	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 400), 0))
	require.Eventually(t, func() bool { return h.indexed(400) }, 5*time.Second, 50*time.Millisecond)

	// The engine restarts, and its live batches carry a new publisher identity.
	server.mu.Lock()
	server.status = kvevents.SnapshotOK
	server.publisher = publisherID(1)
	server.cursor = 3
	server.batches = [][]byte{buildSGLangStoredPayload(t, 901)}
	server.mu.Unlock()
	h.send(t, 3, identified(t, buildSGLangStoredPayload(t, 998), 1))
	require.Eventually(t, func() bool { return h.indexed(901) },
		5*time.Second, 50*time.Millisecond, "a restarted publisher must be asked for a snapshot")

	// A gap loads a snapshot again.
	server.mu.Lock()
	server.cursor = 6
	server.batches = [][]byte{buildSGLangStoredPayload(t, 901), buildSGLangStoredPayload(t, 902)}
	server.mu.Unlock()
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 999), 1))
	require.Eventually(t, func() bool { return h.indexed(902) }, 5*time.Second, 50*time.Millisecond)
	assert.False(t, h.indexed(999), "a frame at or before the cursor is already in the snapshot")
	assert.Equal(t, int32(3), server.requests.Load())
}

func TestSGLangChunkedSnapshot_BusyPublisherIsAskedAgain(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.busyReplies = 3
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
	})
	failures := testutil.ToFloat64(metrics.ZMQErrors.WithLabelValues(t.Name(), "snapshot"))

	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 200), 0))
	// A failed load would leave the snapshot to the 30-second cooldown.
	require.Eventually(t, func() bool { return h.indexed(100) && h.indexed(200) },
		10*time.Second, 50*time.Millisecond, "a busy publisher must be asked again within the fetch")
	assert.False(t, h.indexed(999), "a frame at or before the cursor is already in the snapshot")
	assert.Equal(t, int32(4), server.requests.Load())
	assert.Equal(t, failures, testutil.ToFloat64(metrics.ZMQErrors.WithLabelValues(t.Name(), "snapshot")),
		"a busy reply is not a failed load")
}

func TestSGLangChunkedSnapshot_BusyWaitEndsWithTheSubscriber(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.busyReplies = 100
		s.cursor = 5
	})

	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	// After the third busy reply, the subscriber waits about two seconds.
	require.Eventually(t, func() bool { return server.requests.Load() >= 3 }, 5*time.Second, 10*time.Millisecond)
	started := time.Now()
	shutdownSubscriberManager(h.ctx, h.subManager)
	assert.Less(t, time.Since(started), time.Second, "a subscriber that stops must not wait out the backoff")
}

func TestSGLangChunkedSnapshot_IncompleteReplyIsNotLoaded(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 500), buildSGLangStoredPayload(t, 501)}
		s.sent = 1
		s.hangUp = true
	})

	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 600), 0))
	require.Eventually(t, func() bool { return h.indexed(600) },
		5*time.Second, 50*time.Millisecond, "live frames must be indexed after a failed load")
	assert.False(t, h.indexed(500), "a snapshot is loaded only when every chunk is in")
	assert.Equal(t, int32(1), server.requests.Load())
}

func TestSGLangChunkedSnapshot_ChunksFromAnotherCursorAreRejected(t *testing.T) {
	later := int64(9)
	h, _ := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 700), buildSGLangStoredPayload(t, 701)}
		s.laterCursor = &later
	})

	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 800), 0))
	require.Eventually(t, func() bool { return h.indexed(800) }, 5*time.Second, 50*time.Millisecond)
	assert.False(t, h.indexed(700), "chunks of different snapshots must not be loaded")
}

func TestSGLangChunkedSnapshot_PublisherRestartReloads(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 900)}
	})

	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	require.Eventually(t, func() bool { return h.indexed(900) }, 5*time.Second, 50*time.Millisecond)
	oldRequestKey, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", 900))
	require.NoError(t, err)

	// The engine restarts.
	server.mu.Lock()
	server.publisher = publisherID(1)
	server.cursor = 3
	server.batches = [][]byte{buildSGLangStoredPayload(t, 901)}
	server.mu.Unlock()
	h.send(t, 3, identified(t, buildSGLangStoredPayload(t, 998), 1))
	require.Eventually(t, func() bool {
		oldHits, lookupErr := h.index.Lookup(h.ctx, []kvblock.BlockHash{oldRequestKey}, nil)
		return lookupErr == nil && len(oldHits[oldRequestKey]) == 0 && h.indexed(901)
	}, 5*time.Second, 50*time.Millisecond, "a restart must replace the pod's state with the new snapshot")
	assert.Equal(t, int32(2), server.requests.Load())
}

// resident reports whether the pod holds the block, as the scorer sees it.
func resident(h *subscriberHarness, hash uint64) bool {
	key, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", hash))
	if err != nil {
		return false
	}
	hits, err := h.index.Lookup(h.ctx, []kvblock.BlockHash{key}, nil)
	return err == nil && len(hits[key]) > 0
}

const sglangTestTopic = "kv@10.0.0.1:8000@TestModel"

var fastCursorPoll = kvevents.SubscriberTimersForTest{CursorPoll: 100 * time.Millisecond}

func TestSGLangChunkedSnapshot_LoadsOnConnectWithoutALiveFrame(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100), buildSGLangStoredPayload(t, 101)}
	})

	// An idle engine sends no live frame; the snapshot names the topic.
	require.Eventually(t, func() bool { return resident(h, 100) && resident(h, 101) },
		5*time.Second, 50*time.Millisecond, "the snapshot must load on connect")
	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 200), 0))
	require.Eventually(t, func() bool { return resident(h, 200) }, 5*time.Second, 50*time.Millisecond)
	assert.False(t, h.indexed(999), "a frame at or before the cursor is already in the snapshot")
	assert.Equal(t, int32(1), server.requests.Load())
}

func TestSGLangChunkedSnapshot_IdleCursorAtTheStreamChangesNothing(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
	})

	require.Eventually(t, func() bool { return server.cursors.Load() >= 3 }, 5*time.Second, 20*time.Millisecond)
	assert.True(t, resident(h, 100))
	assert.Equal(t, int32(1), server.requests.Load(), "a cursor the stream has reached needs no reload")
}

func TestSGLangChunkedSnapshot_FrameThatArrivesDuringACursorPollIsNotLost(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
	})
	require.Eventually(t, func() bool { return resident(h, 100) }, 5*time.Second, 5*time.Millisecond)

	// Each batch is in flight at a poll, and waits to be read together with
	// the next tick once the reply is released. The subscriber takes either
	// first, hence the repetition.
	for seq := uint64(6); seq < 14; seq++ {
		gate := make(chan struct{})
		server.mu.Lock()
		server.cursor = int64(seq)
		server.cursorGate = gate
		polls := server.cursors.Load()
		server.mu.Unlock()
		require.Eventually(t, func() bool { return server.cursors.Load() > polls }, 5*time.Second, 5*time.Millisecond)
		h.send(t, seq, identified(t, buildSGLangStoredPayload(t, 100+seq), 0))
		<-time.After(3 * fastCursorPoll.CursorPoll)
		close(gate)
		require.Eventually(t, func() bool { return resident(h, 100+seq) }, 5*time.Second, 5*time.Millisecond,
			"the batch must be indexed from its frame")
	}
	assert.Equal(t, int32(1), server.requests.Load(), "no batch was lost, so the snapshot on connect is the only one")
	assert.Zero(t, testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(t.Name())))
}

func TestSGLangChunkedSnapshot_IdleCursorAheadReloads(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100), buildSGLangStoredPayload(t, 101)}
	})
	require.Eventually(t, func() bool { return resident(h, 101) }, 5*time.Second, 50*time.Millisecond)

	// Batches 6 and 7 (101 evicted, 102 stored) never reach the subscriber,
	// and the engine stays idle.
	server.mu.Lock()
	server.cursor = 7
	server.batches = [][]byte{buildSGLangStoredPayload(t, 100), buildSGLangStoredPayload(t, 102)}
	server.mu.Unlock()
	require.Eventually(t, func() bool { return !resident(h, 101) && resident(h, 102) && resident(h, 100) },
		5*time.Second, 20*time.Millisecond, "a cursor that stays ahead must bring the pod up to it")
	assert.Equal(t, int32(2), server.requests.Load())

	// The stream continues after the reloaded cursor.
	h.send(t, 8, identified(t, buildSGLangStoredPayload(t, 300), 0))
	require.Eventually(t, func() bool { return resident(h, 300) }, 5*time.Second, 50*time.Millisecond)
}

func TestSGLangChunkedSnapshot_IdleCursorAheadKeepsBlocksWhenTheLoadFails(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100), buildSGLangStoredPayload(t, 101)}
	})
	require.Eventually(t, func() bool { return resident(h, 100) && resident(h, 101) },
		5*time.Second, 50*time.Millisecond)
	gaps := testutil.ToFloat64(metrics.EventsSequenceGaps.WithLabelValues(t.Name()))

	// Batches 6 and 7 never reach the subscriber, and the publisher exits in
	// the middle of the next snapshot reply.
	server.mu.Lock()
	server.cursor = 7
	server.batches = [][]byte{buildSGLangStoredPayload(t, 100), buildSGLangStoredPayload(t, 102)}
	server.sent = 1
	server.hangUp = true
	server.mu.Unlock()
	require.Eventually(t, func() bool { return server.requests.Load() == 2 }, 5*time.Second, 20*time.Millisecond)

	// A live frame queued after the failed load is indexed after anything the
	// subscriber queued before it.
	h.send(t, 8, identified(t, buildSGLangStoredPayload(t, 300), 0))
	require.Eventually(t, func() bool { return resident(h, 300) }, 5*time.Second, 50*time.Millisecond)
	assert.True(t, resident(h, 100) && resident(h, 101), "a failed load must keep the pod's blocks")
	assert.False(t, resident(h, 102))
	assert.Equal(t, gaps+1, testutil.ToFloat64(metrics.EventsSequenceGaps.WithLabelValues(t.Name())))
}

func TestSGLangChunkedSnapshot_UnreachableCursorKeepsTheStream(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
		s.hangUp = true
	})
	require.Eventually(t, func() bool { return resident(h, 100) }, 5*time.Second, 20*time.Millisecond)
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(metrics.ZMQErrors.WithLabelValues(t.Name(), "cursor")) >= 3
	}, 5*time.Second, 20*time.Millisecond, "every failed poll is counted")

	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 200), 0))
	require.Eventually(t, func() bool { return resident(h, 200) }, 5*time.Second, 20*time.Millisecond)
	assert.True(t, resident(h, 100), "a failed poll keeps the pod's blocks")
	assert.Equal(t, int32(1), server.requests.Load())
	assert.Zero(t, testutil.ToFloat64(metrics.SubscriberReconnections.WithLabelValues(t.Name())))
}

func TestSGLangChunkedSnapshot_IdleCursorShowsARestart(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 900)}
	})
	require.Eventually(t, func() bool { return resident(h, 900) }, 5*time.Second, 50*time.Millisecond)

	// The engine restarts while idle.
	server.mu.Lock()
	server.publisher = publisherID(1)
	server.cursor = 0
	server.batches = [][]byte{buildSGLangStoredPayload(t, 901)}
	server.mu.Unlock()
	require.Eventually(t, func() bool { return !resident(h, 900) && resident(h, 901) },
		5*time.Second, 20*time.Millisecond, "a restart found by the cursor must replace the pod's state")
	assert.Equal(t, int32(2), server.requests.Load())
}

func TestSGLangChunkedSnapshot_FailedPublisherIsAskedAgainOnlyAfterARestart(t *testing.T) {
	timers := kvevents.SubscriberTimersForTest{CursorPoll: 100 * time.Millisecond, Cooldown: 200 * time.Millisecond}
	h, server := newChunkedSnapshotHarnessWithTimers(t, timers, func(s *chunkedSnapshotServer) {
		s.status = kvevents.SnapshotFailed
		s.cursor = 5
	})
	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 400), 0))
	require.Eventually(t, func() bool { return resident(h, 400) }, 5*time.Second, 50*time.Millisecond)

	// The cursor is still polled, and past the cooldown no snapshot is requested.
	polls := server.cursors.Load()
	require.Eventually(t, func() bool { return server.cursors.Load() >= polls+5 }, 5*time.Second, 20*time.Millisecond)
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 401), 0))
	require.Eventually(t, func() bool { return resident(h, 401) }, 5*time.Second, 50*time.Millisecond)
	assert.Equal(t, int32(1), server.requests.Load(), "a failed publisher must not be asked again")

	// The engine restarts while idle; the cursor shows the new publisher.
	server.mu.Lock()
	server.status = kvevents.SnapshotOK
	server.publisher = publisherID(1)
	server.cursor = 3
	server.batches = [][]byte{buildSGLangStoredPayload(t, 901)}
	server.mu.Unlock()
	require.Eventually(t, func() bool { return !resident(h, 400) && resident(h, 901) },
		5*time.Second, 20*time.Millisecond, "a restarted publisher must be asked for a snapshot")

	// Its snapshots fill a gap again.
	server.mu.Lock()
	server.cursor = 5
	server.batches = [][]byte{buildSGLangStoredPayload(t, 901), buildSGLangStoredPayload(t, 902)}
	server.mu.Unlock()
	require.Eventually(t, func() bool { return resident(h, 902) }, 5*time.Second, 20*time.Millisecond)
	assert.Equal(t, int32(3), server.requests.Load())
}

func TestSGLangChunkedSnapshot_FailedPublisherIsPolledWithoutACooldown(t *testing.T) {
	_, server := newChunkedSnapshotHarnessWithTimers(t, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.status = kvevents.SnapshotFailed
		s.cursor = 5
	})

	// A cooldown after the failed load would stop the polls until it ends.
	require.Eventually(t, func() bool { return server.requests.Load() == 1 && server.cursors.Load() >= 3 },
		2*time.Second, 20*time.Millisecond, "the cursor of a publisher whose state failed must still be polled")
}

func TestSGLangChunkedSnapshot_FailedPublisherStillCountsGaps(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
	})
	require.Eventually(t, func() bool { return resident(h, 100) }, 5*time.Second, 50*time.Millisecond)
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 200), 0))
	require.Eventually(t, func() bool { return resident(h, 200) }, 5*time.Second, 50*time.Millisecond)
	gaps := func() float64 { return testutil.ToFloat64(metrics.EventsSequenceGaps.WithLabelValues(t.Name())) }
	missed := func() float64 { return testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(t.Name())) }
	gaps0, missed0 := gaps(), missed()

	// The publisher's state fails while the engine is idle.
	server.mu.Lock()
	server.status = kvevents.SnapshotFailed
	server.cursor = 6
	server.mu.Unlock()
	polls := server.cursors.Load()
	require.Eventually(t, func() bool { return server.cursors.Load() >= polls+2 }, 5*time.Second, 20*time.Millisecond)

	// Batch 7 is lost: the live gap is counted, and live events are indexed.
	h.send(t, 8, identified(t, buildSGLangStoredPayload(t, 300), 0))
	require.Eventually(t, func() bool { return resident(h, 300) }, 5*time.Second, 20*time.Millisecond)
	assert.Equal(t, gaps0+1, gaps())

	// Batches 9 and 10 are lost while the engine is idle: the cursor counts
	// them, once.
	server.mu.Lock()
	server.cursor = 10
	server.mu.Unlock()
	require.Eventually(t, func() bool { return gaps() == gaps0+2 }, 5*time.Second, 20*time.Millisecond)
	polls = server.cursors.Load()
	require.Eventually(t, func() bool { return server.cursors.Load() >= polls+3 }, 5*time.Second, 20*time.Millisecond)
	assert.Equal(t, gaps0+2, gaps(), "a gap is counted once")
	assert.Equal(t, missed0+3, missed())

	// The live stream continues after the cursor, then loses 12 and 13.
	h.send(t, 11, identified(t, buildSGLangStoredPayload(t, 301), 0))
	h.send(t, 14, identified(t, buildSGLangStoredPayload(t, 302), 0))
	require.Eventually(t, func() bool { return resident(h, 302) }, 5*time.Second, 20*time.Millisecond)
	assert.Equal(t, gaps0+3, gaps())
	assert.Equal(t, missed0+5, missed())
	assert.True(t, resident(h, 100), "without a snapshot the pod keeps its blocks")
	assert.Equal(t, int32(1), server.requests.Load(), "a failed publisher is not asked for a snapshot")

	// The engine restarts at a lower sequence, and its state fails too. Batch 5
	// is lost.
	server.mu.Lock()
	server.publisher = publisherID(1)
	server.cursor = 3
	server.mu.Unlock()
	require.Eventually(t, func() bool { return !resident(h, 100) }, 5*time.Second, 20*time.Millisecond)
	h.send(t, 4, identified(t, buildSGLangStoredPayload(t, 303), 1))
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 304), 1))
	require.Eventually(t, func() bool { return resident(h, 304) }, 5*time.Second, 20*time.Millisecond)
	assert.Equal(t, gaps0+4, gaps(), "gaps after a restart are measured in the new stream")
	assert.Equal(t, missed0+6, missed())
}

func TestSGLangChunkedSnapshot_RestartInALiveFrameMeasuresGapsInTheNewStream(t *testing.T) {
	// The restart must show in a live frame, before the next cursor poll.
	timers := kvevents.SubscriberTimersForTest{CursorPoll: time.Second}
	h, server := newChunkedSnapshotHarnessWithTimers(t, timers, func(s *chunkedSnapshotServer) {
		s.status = kvevents.SnapshotFailed
		s.cursor = 5
	})
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 200), 0))
	require.Eventually(t, func() bool { return resident(h, 200) }, 5*time.Second, 20*time.Millisecond)
	missed := func() float64 { return testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(t.Name())) }
	missed0 := missed()
	server.mu.Lock()
	server.cursor = 20
	server.mu.Unlock()
	require.Eventually(t, func() bool { return missed() == missed0+14 }, 5*time.Second, 20*time.Millisecond)

	// The new engine has published 6 batches past the first one that arrives.
	// Batch 5 is lost.
	polls := server.cursors.Load()
	server.mu.Lock()
	server.publisher = publisherID(1)
	server.cursor = 10
	server.mu.Unlock()
	h.send(t, 4, identified(t, buildSGLangStoredPayload(t, 300), 1))
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 301), 1))
	require.Eventually(t, func() bool { return resident(h, 301) }, 5*time.Second, 10*time.Millisecond)
	assert.Equal(t, polls, server.cursors.Load(), "the live frame must show the restart")
	assert.False(t, resident(h, 200))
	assert.Equal(t, missed0+15, missed())
}

func TestSGLangChunkedSnapshot_GapCountedInCooldownIsNotCountedByAPoll(t *testing.T) {
	timers := kvevents.SubscriberTimersForTest{CursorPoll: 100 * time.Millisecond, Cooldown: time.Second}
	anotherCursor := int64(9)
	h, server := newChunkedSnapshotHarnessWithTimers(t, timers, func(s *chunkedSnapshotServer) {
		// The chunks do not match, so the load on connect fails.
		s.cursor = -1
		s.laterCursor = &anotherCursor
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100), buildSGLangStoredPayload(t, 101)}
	})
	gaps := func() float64 { return testutil.ToFloat64(metrics.EventsSequenceGaps.WithLabelValues(t.Name())) }

	// Batch 2 is lost, and batch 3 is dropped in the cooldown.
	for _, seq := range []uint64{0, 1, 3} {
		h.send(t, seq, identified(t, buildSGLangStoredPayload(t, 200+seq), 0))
	}
	require.Eventually(t, func() bool { return gaps() == 1 }, 5*time.Second, 5*time.Millisecond)
	assert.Equal(t, int32(1), server.requests.Load())

	// The engine goes idle, and a poll after the cooldown loads its snapshot.
	server.mu.Lock()
	server.cursor = 3
	server.laterCursor = nil
	server.mu.Unlock()
	require.Eventually(t, func() bool { return resident(h, 101) }, 5*time.Second, 20*time.Millisecond)
	assert.Equal(t, 1.0, gaps())
	assert.Equal(t, 1.0, testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(t.Name())))
}

func TestSGLangChunkedSnapshot_GapThatFindsAFailedPublisherIsCountedOnce(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
	})
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 200), 0))
	require.Eventually(t, func() bool { return resident(h, 100) && resident(h, 200) }, 5*time.Second, 50*time.Millisecond)
	gaps := testutil.ToFloat64(metrics.EventsSequenceGaps.WithLabelValues(t.Name()))
	missed := testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(t.Name()))

	server.mu.Lock()
	server.status = kvevents.SnapshotFailed
	server.mu.Unlock()
	h.send(t, 8, identified(t, buildSGLangStoredPayload(t, 300), 0))
	require.Eventually(t, func() bool { return resident(h, 300) }, 5*time.Second, 20*time.Millisecond)
	assert.Equal(t, int32(2), server.requests.Load())
	assert.Equal(t, gaps+1, testutil.ToFloat64(metrics.EventsSequenceGaps.WithLabelValues(t.Name())))
	assert.Equal(t, missed+1, testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(t.Name())))
}

func TestSGLangChunkedSnapshot_LiveGapReloads(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100), buildSGLangStoredPayload(t, 101)}
	})
	require.Eventually(t, func() bool { return resident(h, 100) && resident(h, 101) },
		5*time.Second, 50*time.Millisecond)
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 200), 0))
	require.Eventually(t, func() bool { return resident(h, 200) }, 5*time.Second, 50*time.Millisecond)

	// Batch 7 (101 evicted, 300 stored) is lost, and batch 8 shows the gap.
	server.mu.Lock()
	server.cursor = 8
	server.batches = [][]byte{
		buildSGLangStoredPayload(t, 100), buildSGLangStoredPayload(t, 200),
		buildSGLangStoredPayload(t, 300), buildSGLangStoredPayload(t, 400),
	}
	server.mu.Unlock()
	h.send(t, 8, identified(t, buildSGLangStoredPayload(t, 400), 0))
	require.Eventually(t, func() bool { return !resident(h, 101) && resident(h, 300) && resident(h, 400) },
		5*time.Second, 20*time.Millisecond, "a gap must replace the pod's state with a new snapshot")
	assert.Equal(t, int32(2), server.requests.Load())

	// The stream continues after the reloaded cursor.
	h.send(t, 9, identified(t, buildSGLangStoredPayload(t, 500), 0))
	require.Eventually(t, func() bool { return resident(h, 500) }, 5*time.Second, 50*time.Millisecond)
}

func TestSGLangChunkedSnapshot_SilentStreamWithMovingCursorReconnects(t *testing.T) {
	timers := fastCursorPoll
	timers.RetryInterval = 500 * time.Millisecond
	h, server := newChunkedSnapshotHarnessWithTimers(t, timers, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
	})
	require.Eventually(t, func() bool { return resident(h, 100) }, 5*time.Second, 50*time.Millisecond)
	reconnects := testutil.ToFloat64(metrics.SubscriberReconnections.WithLabelValues(t.Name()))

	// The publisher keeps publishing, and none of its batches reach the
	// subscriber, as over a half-open connection: the cursor moves between
	// every two polls. The gate holds the next snapshot reply.
	gate := make(chan struct{})
	server.mu.Lock()
	server.batches = [][]byte{buildSGLangStoredPayload(t, 100), buildSGLangStoredPayload(t, 101)}
	server.gate = gate
	server.mu.Unlock()
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		ticker := time.NewTicker(timers.CursorPoll / 2)
		defer ticker.Stop()
		for {
			select {
			case <-stop:
				return
			case <-ticker.C:
				server.mu.Lock()
				server.cursor++
				server.mu.Unlock()
			}
		}
	}()
	t.Cleanup(func() {
		close(stop)
		<-done
	})

	// The next snapshot is requested on a new connection, and the pod keeps
	// its blocks until that snapshot replaces them.
	require.Eventually(t, func() bool { return server.requests.Load() >= 2 }, 3*time.Second, 20*time.Millisecond)
	assert.Greater(t, testutil.ToFloat64(metrics.SubscriberReconnections.WithLabelValues(t.Name())), reconnects,
		"a moving cursor must not reload over the silent connection")
	assert.True(t, resident(h, 100), "the pod keeps its blocks until the snapshot on connect replaces them")
	close(gate)
	require.Eventually(t, func() bool { return resident(h, 101) }, 3*time.Second, 50*time.Millisecond,
		"the snapshot on connect must load")
}

func TestSGLangChunkedSnapshot_FailedPublisherReconnectsWithoutALiveFrame(t *testing.T) {
	timers := fastCursorPoll
	timers.RetryInterval = 500 * time.Millisecond
	for name, statusWhileConnected := range map[string]kvevents.SnapshotStatus{
		"failed_while_connected":    kvevents.SnapshotFailed,
		"failed_while_reconnecting": kvevents.SnapshotOK,
	} {
		t.Run(name, func(t *testing.T) {
			h, server := newChunkedSnapshotHarnessWithTimers(t, timers, func(s *chunkedSnapshotServer) {
				s.cursor = 5
				s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
			})
			require.Eventually(t, func() bool { return resident(h, 100) }, 5*time.Second, 20*time.Millisecond)
			server.mu.Lock()
			server.status = statusWhileConnected
			server.mu.Unlock()

			loseBatchesOfAFailedPublisher(t, h, server, 5)
			assert.True(t, resident(h, 100), "without a snapshot the pod keeps its blocks")
		})
	}
}

func TestSGLangChunkedSnapshot_PublisherFailedOnConnectReconnectsWithoutALiveFrame(t *testing.T) {
	timers := fastCursorPoll
	timers.RetryInterval = 500 * time.Millisecond
	h, server := newChunkedSnapshotHarnessWithTimers(t, timers, func(s *chunkedSnapshotServer) {
		s.status = kvevents.SnapshotFailed
		s.cursor = 5
	})
	require.Eventually(t, func() bool { return server.cursors.Load() >= 3 }, 5*time.Second, 20*time.Millisecond)
	assert.Zero(t, testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(t.Name())),
		"batches published before the first reply are not missed")

	loseBatchesOfAFailedPublisher(t, h, server, 5)
}

// loseBatchesOfAFailedPublisher publishes batches after seen that never arrive,
// and checks that the subscriber reconnects and counts each of them once.
func loseBatchesOfAFailedPublisher(t *testing.T, h *subscriberHarness, server *chunkedSnapshotServer, seen int64) {
	t.Helper()
	dropConnection(t, h, server)
	server.mu.Lock()
	server.status = kvevents.SnapshotFailed
	server.cursor += 3
	cursor := server.cursor
	server.mu.Unlock()
	require.Eventually(t, func() bool { return connected(h) }, 3*time.Second, 10*time.Millisecond)

	missed := func() float64 { return testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(t.Name())) }
	require.Eventually(t, func() bool { return missed() == float64(cursor-seen) }, 3*time.Second, 20*time.Millisecond,
		"every lost batch must count as missed")
	polls := server.cursors.Load()
	require.Eventually(t, func() bool { return server.cursors.Load() >= polls+3 }, 3*time.Second, 20*time.Millisecond)
	h.send(t, uint64(cursor)+1, identified(t, buildSGLangStoredPayload(t, 300), 0))
	require.Eventually(t, func() bool { return resident(h, 300) }, 3*time.Second, 20*time.Millisecond)
	assert.Equal(t, float64(cursor-seen), missed(), "a missed batch is counted once")
}

func TestSGLangChunkedSnapshot_RestartWhileReconnectingMeasuresGapsInTheNewStream(t *testing.T) {
	timers := fastCursorPoll
	timers.RetryInterval = 500 * time.Millisecond
	h, server := newChunkedSnapshotHarnessWithTimers(t, timers, func(s *chunkedSnapshotServer) {
		s.cursor = 50
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
	})
	require.Eventually(t, func() bool { return resident(h, 100) }, 5*time.Second, 20*time.Millisecond)
	dropConnection(t, h, server)
	missed := testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(t.Name()))

	// The engine restarts before the subscriber connects again, and its state
	// fails. Batch 3 is lost.
	server.mu.Lock()
	server.status = kvevents.SnapshotFailed
	server.publisher = publisherID(1)
	server.cursor = 2
	server.mu.Unlock()
	require.Eventually(t, func() bool { return !resident(h, 100) && connected(h) }, 3*time.Second, 10*time.Millisecond)
	h.send(t, 4, identified(t, buildSGLangStoredPayload(t, 300), 1))
	require.Eventually(t, func() bool { return resident(h, 300) }, 3*time.Second, 20*time.Millisecond)
	assert.Equal(t, missed+1, testutil.ToFloat64(metrics.EventsMissed.WithLabelValues(t.Name())))
}

func TestSGLangChunkedSnapshot_RestartWhileReconnectingReloadsOnConnect(t *testing.T) {
	timers := fastCursorPoll
	timers.RetryInterval = 500 * time.Millisecond
	h, server := newChunkedSnapshotHarnessWithTimers(t, timers, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 900)}
	})
	require.Eventually(t, func() bool { return resident(h, 900) }, 5*time.Second, 50*time.Millisecond)

	// The cursor moves while the stream stays silent, so the subscriber
	// disconnects to connect again.
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		ticker := time.NewTicker(timers.CursorPoll / 2)
		defer ticker.Stop()
		for {
			select {
			case <-stop:
				return
			case <-ticker.C:
				server.mu.Lock()
				server.cursor++
				server.mu.Unlock()
			}
		}
	}()
	var once sync.Once
	stopMoving := func() { once.Do(func() { close(stop); <-done }) }
	t.Cleanup(stopMoving)
	topics, ok := h.pub.(zmq4.Topics)
	require.True(t, ok)
	require.Eventually(t, func() bool { return len(topics.Topics()) == 0 }, 3*time.Second, 10*time.Millisecond)
	stopMoving()

	// The engine restarts before the subscriber connects again.
	server.mu.Lock()
	server.publisher = publisherID(1)
	server.cursor = 2
	server.batches = [][]byte{buildSGLangStoredPayload(t, 901)}
	server.mu.Unlock()
	require.Eventually(t, func() bool { return !resident(h, 900) && resident(h, 901) },
		3*time.Second, 20*time.Millisecond, "the snapshot on connect must replace a restarted publisher's state")
}

// dropConnection moves the cursor while the stream stays silent, until the
// subscriber disconnects to connect again.
func dropConnection(t *testing.T, h *subscriberHarness, server *chunkedSnapshotServer) {
	t.Helper()
	server.mu.Lock()
	server.cursorStep = 1
	server.mu.Unlock()
	require.Eventually(t, func() bool { return !connected(h) }, 3*time.Second, 10*time.Millisecond,
		"a moving cursor on a silent stream must reconnect")
	server.mu.Lock()
	server.cursorStep = 0
	server.mu.Unlock()
}

// connected runs in the goroutine of require.Eventually, so it cannot fail the
// test. The harness has checked that the publisher lists its topics.
func connected(h *subscriberHarness) bool {
	topics, ok := h.pub.(zmq4.Topics)
	return ok && len(topics.Topics()) > 0
}

func TestSGLangChunkedSnapshot_RestartWhileReconnectingClearsBlocksWhenTheLoadFails(t *testing.T) {
	timers := fastCursorPoll
	timers.RetryInterval = 500 * time.Millisecond
	for name, tc := range map[string]struct {
		busyReplies, sent int
		hangUp            bool
	}{
		"busy_until_the_timeout": {busyReplies: 100},
		"reply_cut_short":        {sent: 1, hangUp: true},
	} {
		t.Run(name, func(t *testing.T) {
			h, server := newChunkedSnapshotHarnessWithTimeout(t, timers, time.Second, "kv@", sglangTestTopic,
				func(s *chunkedSnapshotServer) {
					s.cursor = 5
					s.batches = [][]byte{buildSGLangStoredPayload(t, 900)}
				})
			require.Eventually(t, func() bool { return resident(h, 900) }, 5*time.Second, 20*time.Millisecond)
			dropConnection(t, h, server)

			// The engine restarts before the subscriber connects again.
			server.mu.Lock()
			server.publisher = publisherID(1)
			server.cursor = 2
			server.batches = [][]byte{buildSGLangStoredPayload(t, 901), buildSGLangStoredPayload(t, 902)}
			server.busyReplies, server.sent, server.hangUp = tc.busyReplies, tc.sent, tc.hangUp
			server.mu.Unlock()
			require.Eventually(t, func() bool { return !resident(h, 900) }, 5*time.Second, 20*time.Millisecond,
				"a reply on connect must clear a restarted publisher's old blocks")
			assert.False(t, resident(h, 901), "a snapshot is loaded only when every chunk is in")
		})
	}
}

func TestSGLangChunkedSnapshot_HeaderWithoutTopicIsRejected(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, func(s *chunkedSnapshotServer) {
		s.withoutTopic = true
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
	})

	// The adapter rejects a header without the topic, so the pod is indexed
	// from live events alone, including a frame the snapshot would cover.
	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	require.Eventually(t, func() bool { return h.indexed(999) }, 5*time.Second, 50*time.Millisecond)
	assert.False(t, h.indexed(100), "a snapshot whose header has no topic must not be loaded")
	assert.Equal(t, int32(1), server.requests.Load(), "the snapshot is retried only after the cooldown")
}

func TestSGLangChunkedSnapshot_EmptyTopicLoadsOnConnectOnly(t *testing.T) {
	// With an empty topic filter and SGLang's default empty topic, the live
	// frames and the snapshot name the empty topic. The snapshot loads on
	// connect, and the frames after it follow the stream.
	h, server := newChunkedSnapshotHarnessWithTopic(t, kvevents.SubscriberTimersForTest{}, "", "",
		func(s *chunkedSnapshotServer) {
			s.cursor = 5
			s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
		})

	// Frame 16 is taken in only after frame 15 is handled, snapshot request
	// included.
	received := testutil.ToFloat64(metrics.MessagesReceived.WithLabelValues(t.Name()))
	for seq := uint64(6); seq <= 16; seq++ {
		h.send(t, seq, identified(t, buildSGLangStoredPayload(t, 200+seq), 0))
	}
	require.Eventually(t, func() bool {
		return testutil.ToFloat64(metrics.MessagesReceived.WithLabelValues(t.Name())) >= received+11
	}, 5*time.Second, 20*time.Millisecond)
	assert.Equal(t, int32(1), server.requests.Load(), "one request, on connect")
	_, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("", 100))
	assert.NoError(t, err, "the snapshot must load")
}

// topicMismatchTimers let a poll follow a failed load and a reconnect at once.
var topicMismatchTimers = kvevents.SubscriberTimersForTest{
	CursorPoll:    100 * time.Millisecond,
	Cooldown:      100 * time.Millisecond,
	RetryInterval: 100 * time.Millisecond,
}

func TestSGLangChunkedSnapshot_TopicOutsideTheFilterIsNotLoaded(t *testing.T) {
	for name, tc := range map[string]struct {
		topic      string
		cursorStep int64
	}{
		"default_topic_busy_engine": {topic: "", cursorStep: 1},
		"model_topic_idle_engine":   {topic: "kv-events@TestModel"},
	} {
		t.Run(name, func(t *testing.T) {
			h, server := newChunkedSnapshotHarnessWithTopic(t, topicMismatchTimers, "kv@", tc.topic,
				func(s *chunkedSnapshotServer) {
					s.cursor = 5
					s.cursorStep = tc.cursorStep
					s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
				})

			require.Eventually(t, func() bool { return server.cursors.Load() >= 6 }, 5*time.Second, 20*time.Millisecond,
				"the cursor must still be polled")
			assert.Equal(t, int32(1), server.requests.Load(), "the snapshot is requested on connect only")
			assert.False(t, resident(h, 100), "a snapshot that no live frame can follow must not be loaded")
			assert.Equal(t, 1.0, testutil.ToFloat64(metrics.ZMQErrors.WithLabelValues(t.Name(), "snapshot")))
			assert.GreaterOrEqual(t, testutil.ToFloat64(metrics.ZMQErrors.WithLabelValues(t.Name(), "cursor")), 5.0,
				"every poll that finds the topic outside the filter is counted")
		})
	}
}

func TestSGLangChunkedSnapshot_RestartWithAnotherTopic(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, topicMismatchTimers, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 900)}
	})
	require.Eventually(t, func() bool { return resident(h, 900) }, 5*time.Second, 20*time.Millisecond)

	// The engine restarts with a topic outside the filter.
	server.mu.Lock()
	server.publisher = publisherID(1)
	server.topic = "kv-events@TestModel"
	server.batches = [][]byte{buildSGLangStoredPayload(t, 901)}
	server.mu.Unlock()
	require.Eventually(t, func() bool { return !resident(h, 900) }, 5*time.Second, 20*time.Millisecond,
		"a restart must clear the pod's blocks whatever its topic")
	polls := server.cursors.Load()
	require.Eventually(t, func() bool { return server.cursors.Load() >= polls+4 }, 5*time.Second, 20*time.Millisecond)
	assert.False(t, resident(h, 901), "a snapshot that no live frame can follow must not be loaded")
	assert.Equal(t, int32(2), server.requests.Load())

	// The engine restarts with the topic corrected.
	server.mu.Lock()
	server.publisher = publisherID(2)
	server.topic = sglangTestTopic
	server.batches = [][]byte{buildSGLangStoredPayload(t, 902)}
	server.mu.Unlock()
	require.Eventually(t, func() bool { return resident(h, 902) }, 5*time.Second, 20*time.Millisecond,
		"a topic that starts with the filter must load again")
}
