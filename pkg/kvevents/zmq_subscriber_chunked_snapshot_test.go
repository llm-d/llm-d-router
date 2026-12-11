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
	// laterCursor, when set, is the cursor of every chunk after the first.
	laterCursor *int64
	requests    atomic.Int32
}

func sglangSnapshotHeader(
	status kvevents.SnapshotStatus, cursor int64, index, total int, publisher []byte,
) ([]byte, error) {
	return msgpack.Marshal([]any{1, status, cursor, index, total, publisher})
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
			if len(msg.Frames) != 3 || string(msg.Frames[2]) != "snapshot" {
				continue
			}
			server.requests.Add(1)
			client := msg.Frames[0]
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
				header, err := sglangSnapshotHeader(status, cursor, index, total, server.publisher)
				if !assert.NoError(t, err) {
					server.mu.Unlock()
					return
				}
				replies = append(replies, zmq4.NewMsgFrom(client, []byte{}, header, batch))
			}
			hangUp := server.hangUp
			server.mu.Unlock()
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
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)

	index, err := kvblock.NewIndex(ctx, kvblock.DefaultIndexConfig())
	require.NoError(t, err)
	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(kvblock.DefaultTokenProcessorConfig())
	require.NoError(t, err)
	pool, err := kvevents.NewPool(kvevents.DefaultConfig(), index, tokenProcessor, engineadapter.NewSGLangAdapter())
	require.NoError(t, err)
	pool.Start(ctx)

	pub := zmq4.NewPub(ctx)
	pubEndpoint := listenEphemeral(t, pub)
	server, snapshotEndpoint := startChunkedSnapshotServer(t, ctx)
	server.mu.Lock()
	configure(server)
	server.mu.Unlock()

	subManager := kvevents.NewSubscriberManager(pool)
	require.NoError(t, subManager.EnsureSubscriber(
		ctx, t.Name(), "10.0.0.1:8000", pubEndpoint, snapshotEndpoint, "kv@", true))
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
		topic: []byte("kv@10.0.0.1:8000@TestModel"),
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

	// The first frame is inside the snapshot: it triggers the load and is not applied.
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

	// A stream that starts at sequence 0 is complete: no snapshot is needed.
	h.send(t, 0, identified(t, buildSGLangStoredPayload(t, 300), 0))
	require.Eventually(t, func() bool { return h.indexed(300) }, 5*time.Second, 50*time.Millisecond)
	assert.Equal(t, int32(0), server.requests.Load(), "a stream that starts at 0 needs no snapshot")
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
