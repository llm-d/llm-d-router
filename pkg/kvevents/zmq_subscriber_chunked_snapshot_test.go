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

	zmq4 "github.com/go-zeromq/zmq4"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/llm-d/llm-d-router/pkg/kvevents/engineadapter"
)

// chunkedSnapshotServer answers snapshot requests as SGLang's publisher does:
// a ROUTER socket that sends one [header, batch] message per chunk.
type chunkedSnapshotServer struct {
	mu        sync.Mutex
	available bool
	cursor    int64
	publisher []byte
	batches   [][]byte // one batch per chunk
	// sent bounds how many chunks go out, to cut a reply short; 0 sends all.
	sent int
	// laterCursor, when set, is the cursor of every chunk after the first.
	laterCursor *int64
	// topic, when set, is named in every header, and cursor requests are
	// answered; an empty topic is a publisher without either.
	topic    string
	requests atomic.Int32
	cursors  atomic.Int32
}

func sglangSnapshotHeader(
	available bool, cursor int64, index, total int, publisher []byte, topic string,
) ([]byte, error) {
	fields := []any{1, available, cursor, index, total, publisher}
	if topic != "" {
		fields = append(fields, topic)
	}
	return msgpack.Marshal(fields)
}

func startChunkedSnapshotServer(t *testing.T, ctx context.Context) (*chunkedSnapshotServer, string) {
	t.Helper()
	server := &chunkedSnapshotServer{available: true, publisher: publisherID(0)}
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
				topic := server.topic
				header, err := sglangSnapshotHeader(server.available, server.cursor, 0, 0, server.publisher, topic)
				server.mu.Unlock()
				if !assert.NoError(t, err) {
					return
				}
				if topic == "" {
					continue
				}
				server.cursors.Add(1)
				if err := router.Send(zmq4.NewMsgFrom(client, []byte{}, header)); err != nil {
					return
				}
				continue
			}
			if string(msg.Frames[2]) != "snapshot" {
				continue
			}
			server.requests.Add(1)
			server.mu.Lock()
			batches := server.batches
			if !server.available || len(batches) == 0 {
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
				header, err := sglangSnapshotHeader(server.available, cursor, index, total, server.publisher, server.topic)
				if !assert.NoError(t, err) {
					server.mu.Unlock()
					return
				}
				replies = append(replies, zmq4.NewMsgFrom(client, []byte{}, header, batch))
			}
			server.mu.Unlock()
			for _, reply := range replies {
				if err := router.Send(reply); err != nil {
					return
				}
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
	t *testing.T, snapshotTimeout time.Duration, configure func(*chunkedSnapshotServer),
) (*replayHarness, *chunkedSnapshotServer) {
	t.Helper()
	return newChunkedSnapshotHarnessWithTimers(t, snapshotTimeout, kvevents.ReplayTimersForTest{}, configure)
}

func newChunkedSnapshotHarnessWithTimers(
	t *testing.T, snapshotTimeout time.Duration, timers kvevents.ReplayTimersForTest,
	configure func(*chunkedSnapshotServer),
) (*replayHarness, *chunkedSnapshotServer) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)

	index, err := kvblock.NewIndex(ctx, kvblock.DefaultIndexConfig())
	require.NoError(t, err)
	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(kvblock.DefaultTokenProcessorConfig())
	require.NoError(t, err)
	pool, err := kvevents.NewPool(kvevents.DefaultConfig(), index, tokenProcessor, engineadapter.NewSGLangAdapter())
	require.NoError(t, err)
	if snapshotTimeout > 0 {
		pool.SetSnapshotTimeoutForTest(snapshotTimeout)
	}
	pool.Start(ctx)

	pub := zmq4.NewPub(ctx)
	pubEndpoint := listenEphemeral(t, pub)
	server, snapshotEndpoint := startChunkedSnapshotServer(t, ctx)
	server.mu.Lock()
	configure(server)
	server.mu.Unlock()

	subManager := kvevents.NewSubscriberManagerWithReplayTimersForTest(pool, timers)
	require.NoError(t, subManager.EnsureSubscriber(
		ctx, t.Name(), "10.0.0.1:8000", pubEndpoint, "", snapshotEndpoint, "kv@", true))
	time.Sleep(100 * time.Millisecond)

	t.Cleanup(func() {
		pub.Close()
		subManager.Shutdown(ctx)
		pool.Shutdown(ctx)
		cancel()
	})
	return &replayHarness{
		ctx: ctx, index: index, pub: pub, subManager: subManager,
		topic: []byte("kv@10.0.0.1:8000@TestModel"),
	}, server
}

func TestSGLangChunkedSnapshot_LoadsEveryChunkAndResumesAfterCursor(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, 0, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{
			buildSGLangStoredPayload(t, 100),
			buildSGLangStoredPayload(t, 101),
			buildSGLangStoredPayload(t, 102),
		}
	})

	// The first frame is inside the snapshot: it triggers the load and is not applied.
	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	require.Eventually(t, func() bool { return h.indexed(100) && h.indexed(101) && h.indexed(102) },
		5*time.Second, 50*time.Millisecond, "every chunk of the snapshot must be loaded")
	h.send(t, 6, identified(t, buildSGLangStoredPayload(t, 200), 0))
	require.Eventually(t, func() bool { return h.indexed(200) }, 5*time.Second, 50*time.Millisecond)
	assert.False(t, h.indexed(999), "a frame at or before the cursor is already in the snapshot")
	assert.Equal(t, int32(2), server.requests.Load(), "one asked on connect, which names no topic, and one at the first frame")
}

func TestSGLangChunkedSnapshot_EmptyPublisherResumesFromTheStart(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, 0, func(s *chunkedSnapshotServer) {
		s.cursor = -1
	})

	// A stream that starts at sequence 0 is complete: no snapshot is needed
	// beyond the one asked on connect, which names no topic here.
	h.send(t, 0, identified(t, buildSGLangStoredPayload(t, 300), 0))
	require.Eventually(t, func() bool { return h.indexed(300) }, 5*time.Second, 50*time.Millisecond)
	assert.Equal(t, int32(1), server.requests.Load(), "a stream that starts at 0 needs no snapshot beyond the one asked on connect")
}

func TestSGLangChunkedSnapshot_UnavailableIndexesLiveEvents(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, 0, func(s *chunkedSnapshotServer) {
		s.available = false
	})

	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 400), 0))
	require.Eventually(t, func() bool { return h.indexed(400) },
		5*time.Second, 50*time.Millisecond, "live frames must be indexed while the snapshot is unavailable")
	assert.Equal(t, int32(1), server.requests.Load(), "the snapshot is retried only after the cooldown")
}

func TestSGLangChunkedSnapshot_IncompleteReplyIsNotLoaded(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, 500*time.Millisecond, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 500), buildSGLangStoredPayload(t, 501)}
		s.sent = 1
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
	h, _ := newChunkedSnapshotHarness(t, 0, func(s *chunkedSnapshotServer) {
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
	h, server := newChunkedSnapshotHarness(t, 0, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 900)}
	})

	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	require.Eventually(t, func() bool { return h.indexed(900) }, 5*time.Second, 50*time.Millisecond)
	oldRequestKey, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", 900))
	require.NoError(t, err)

	// The engine restarts: a new publisher id, a sequence back at 3 and a new cache.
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
	assert.Equal(t, int32(3), server.requests.Load())
}

// resident reports whether the pod holds the block, as the scorer sees it.
func resident(h *replayHarness, hash uint64) bool {
	key, err := h.index.GetRequestKey(h.ctx, kvevents.ModelEngineKey("TestModel", hash))
	if err != nil {
		return false
	}
	hits, err := h.index.Lookup(h.ctx, []kvblock.BlockHash{key}, nil)
	return err == nil && len(hits[key]) > 0
}

const sglangTestTopic = "kv@10.0.0.1:8000@TestModel"

var fastCursorPoll = kvevents.ReplayTimersForTest{CursorPoll: 100 * time.Millisecond}

func TestSGLangChunkedSnapshot_LoadsOnConnectWithoutALiveFrame(t *testing.T) {
	h, server := newChunkedSnapshotHarness(t, 0, func(s *chunkedSnapshotServer) {
		s.topic = sglangTestTopic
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
	h, server := newChunkedSnapshotHarnessWithTimers(t, 0, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.topic = sglangTestTopic
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
	})

	require.Eventually(t, func() bool { return server.cursors.Load() >= 3 }, 5*time.Second, 20*time.Millisecond)
	assert.True(t, resident(h, 100))
	assert.Equal(t, int32(1), server.requests.Load(), "a cursor the stream has reached needs no reload")
}

func TestSGLangChunkedSnapshot_IdleCursorAheadReloads(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, 0, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.topic = sglangTestTopic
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

func TestSGLangChunkedSnapshot_IdleCursorShowsARestart(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, 0, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.topic = sglangTestTopic
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 900)}
	})
	require.Eventually(t, func() bool { return resident(h, 900) }, 5*time.Second, 50*time.Millisecond)

	// The engine restarts while idle: a new id, an earlier sequence, a new cache.
	server.mu.Lock()
	server.publisher = publisherID(1)
	server.cursor = 0
	server.batches = [][]byte{buildSGLangStoredPayload(t, 901)}
	server.mu.Unlock()
	require.Eventually(t, func() bool { return !resident(h, 900) && resident(h, 901) },
		5*time.Second, 20*time.Millisecond, "a restart found by the cursor must replace the pod's state")
	assert.Equal(t, int32(2), server.requests.Load())
}

func TestSGLangChunkedSnapshot_TopiclessPublisherIsNotPolled(t *testing.T) {
	h, server := newChunkedSnapshotHarnessWithTimers(t, 0, fastCursorPoll, func(s *chunkedSnapshotServer) {
		s.cursor = 5
		s.batches = [][]byte{buildSGLangStoredPayload(t, 100)}
	})

	// The load on connect finds no topic, so the first frame loads it.
	assert.Never(t, func() bool { return h.indexed(100) }, 500*time.Millisecond, 50*time.Millisecond)
	h.send(t, 5, identified(t, buildSGLangStoredPayload(t, 999), 0))
	require.Eventually(t, func() bool { return resident(h, 100) }, 5*time.Second, 50*time.Millisecond)
	assert.Equal(t, int32(2), server.requests.Load())
	assert.Equal(t, int32(0), server.cursors.Load())
}
