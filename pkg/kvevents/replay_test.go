// Copyright 2026 The llm-d Authors.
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

package kvevents

import (
	"context"
	"encoding/binary"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// recordedMessages returns the messages a recording holds, in record order.
func recordedMessages(t *testing.T, path string) []*RawMessage {
	t.Helper()
	f, err := os.Open(path)
	require.NoError(t, err)
	defer f.Close()
	var msgs []*RawMessage
	require.NoError(t, forEachRecord(f, func(msg *RawMessage) error {
		msgs = append(msgs, msg)
		return nil
	}))
	return msgs
}

// recordingPath returns a fresh temp file path for a recording sink.
func recordingPath(t *testing.T) string {
	t.Helper()
	return filepath.Join(t.TempDir(), "events.rec")
}

// recordingPool builds a pool that records its received wire events to path.
func recordingPool(t *testing.T, path string, adapter EngineAdapter) *Pool {
	t.Helper()
	return boundedRecordingPool(t, path, adapter, 0)
}

func boundedRecordingPool(t *testing.T, path string, adapter EngineAdapter, maxQueueDepth int) *Pool {
	t.Helper()
	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: 16, HashSeed: "test",
	})
	require.NoError(t, err)
	cfg := DefaultConfig()
	cfg.EventRecordingPath = path
	cfg.MaxQueueDepth = maxQueueDepth
	pool, err := NewPool(cfg, idx, tp, adapter)
	require.NoError(t, err)
	return pool
}

// A recording round-trips every field of the messages the pool received,
// in order, and skips subscriber-inferred control messages.
func TestEventRecorderRoundTrip(t *testing.T) {
	path := recordingPath(t)
	pool := recordingPool(t, path, stubAdapter{})
	messages := []*RawMessage{
		{Topic: "kv@pod-1@model-1", Sequence: 7, Payload: []byte{1, 2, 3}, SourceEndpoint: "tcp://10.0.0.1:5557"},
		{Topic: "kv@pod-1@model-1", Sequence: 8, Payload: []byte{4}},
		{Topic: "kv@pod-2@model-1", Sequence: 1, Payload: []byte{5, 6}, SourceEndpoint: "tcp://10.0.0.2:5557"},
		// Control messages are transport state, not wire events.
		{Topic: "kv@", reset: true},
		{Topic: "kv@", reset: true, retire: true},
		// A resync batch repeats history the recording already holds.
		{Topic: "kv@pod-1@model-1", Sequence: 7, Payload: []byte{1, 2, 3}, resync: true},
	}
	for _, msg := range messages {
		pool.AddTask(msg)
	}
	pool.Shutdown(context.Background())

	got := recordedMessages(t, path)
	require.Len(t, got, 3, "control and resync messages must not be recorded")
	for i, want := range messages[:3] {
		assert.Equal(t, want.Topic, got[i].Topic)
		assert.Equal(t, want.Sequence, got[i].Sequence)
		assert.Equal(t, want.Payload, got[i].Payload)
		assert.Equal(t, want.SourceEndpoint, got[i].SourceEndpoint)
	}
}

// The pool has not started, so its queue stays full after two events.
func TestEventRecorderSkipsRefusedEvents(t *testing.T) {
	path := recordingPath(t)
	pool := boundedRecordingPool(t, path, stubAdapter{}, 2)
	z := newZMQSubscriber(pool, t.Name(), "10.0.0.1:8000", "", "", "kv@", true)
	for seq := range uint64(4) {
		assert.Equal(t, seq < 2, z.addTask(t.Context(), "kv@pod-1@model-1", seq, []byte{1}))
	}
	pool.Shutdown(context.Background())

	got := recordedMessages(t, path)
	require.Len(t, got, 2, "only queued events are recorded")
	assert.Equal(t, uint64(0), got[0].Sequence)
	assert.Equal(t, uint64(1), got[1].Sequence)
}

// The recorder is locked, as it is while a write is in progress.
func TestEventRecorderDoesNotDelayTheQueueDepth(t *testing.T) {
	pool := recordingPool(t, recordingPath(t), stubAdapter{})
	pool.recorder.mu.Lock()
	offered := make(chan struct{})
	go func() {
		defer close(offered)
		pool.offerLive(&RawMessage{Topic: "kv@pod-1@model-1", Payload: []byte{1}})
	}()
	assert.Eventually(t, func() bool { return pool.queueDepth.Load() == 1 },
		5*time.Second, 5*time.Millisecond, "a queued event must count before it is recorded")
	pool.recorder.mu.Unlock()
	<-offered
	pool.Shutdown(t.Context())
}

// A message appended after reopening the same sink extends the recording.
func TestEventRecorderAppendsAcrossSessions(t *testing.T) {
	path := recordingPath(t)
	pool := recordingPool(t, path, stubAdapter{})
	pool.AddTask(&RawMessage{Topic: "kv@pod-1", Sequence: 1, Payload: []byte{1}})
	pool.Shutdown(context.Background())

	pool = recordingPool(t, path, stubAdapter{})
	pool.AddTask(&RawMessage{Topic: "kv@pod-1", Sequence: 2, Payload: []byte{2}})
	pool.Shutdown(context.Background())

	got := recordedMessages(t, path)
	require.Len(t, got, 2)
	assert.Equal(t, uint64(1), got[0].Sequence)
	assert.Equal(t, uint64(2), got[1].Sequence)
}

// A write to a sink that has failed surfaces from Close.
func TestEventRecorderCloseSurfacesWriteError(t *testing.T) {
	rec, err := newEventRecorder(recordingPath(t))
	require.NoError(t, err)
	require.NoError(t, rec.f.Close())

	rec.record(&RawMessage{Topic: "kv@pod-1", Sequence: 1, Payload: []byte{1}})
	require.ErrorIs(t, rec.Close(), os.ErrClosed)
}

// record after Close must not write to the closed file or change the result
// Close reports.
func TestEventRecorderRecordAfterClose(t *testing.T) {
	rec, err := newEventRecorder(recordingPath(t))
	require.NoError(t, err)
	require.NoError(t, rec.Close())

	rec.record(&RawMessage{Topic: "kv@pod-1", Sequence: 1, Payload: []byte{1}})
	assert.NoError(t, rec.failed)
	assert.NoError(t, rec.Close(), "a second Close must return the first result")
}

// A frame the replayer would refuse to decode is rejected before it reaches
// the sink.
func TestEventRecorderRejectsOversizedRecord(t *testing.T) {
	path := recordingPath(t)
	rec, err := newEventRecorder(path)
	require.NoError(t, err)

	rec.record(&RawMessage{Topic: "kv@pod-1", Payload: make([]byte, maxRecordSize+1)})
	require.Error(t, rec.Close())

	info, err := os.Stat(path)
	require.NoError(t, err)
	assert.Zero(t, info.Size(), "an oversized record must not be written")
}

// countingAdapter counts the messages the pool decoded.
type countingAdapter struct {
	stubAdapter
	calls atomic.Int64
}

func (a *countingAdapter) ParseMessage(msg *RawMessage) (string, string, EventBatch, error) {
	a.calls.Add(1)
	return a.stubAdapter.ParseMessage(msg)
}

// ReplayFile feeds a recording back through the pool's processing path:
// every recorded message is decoded by the adapter and drained by the
// workers, and the replay itself is not re-recorded.
func TestReplayFileFeedsPool(t *testing.T) {
	path := recordingPath(t)
	pool := recordingPool(t, path, stubAdapter{})
	const messages = 5
	for i := range uint64(messages) {
		pool.AddTask(&RawMessage{Topic: "kv@pod-1@model-1", Sequence: i, Payload: []byte{byte(i)}})
	}
	pool.Shutdown(context.Background())
	sizeAfterRecording, err := os.Stat(path)
	require.NoError(t, err)

	adapter := &countingAdapter{}
	replayPool := recordingPool(t, path, adapter)
	replayPool.Start(context.Background())
	require.NoError(t, replayPool.ReplayFile(path))
	require.Eventually(t, func() bool {
		return replayPool.queueDepth.Load() == 0
	}, 5*time.Second, 10*time.Millisecond)
	replayPool.Shutdown(context.Background())

	assert.Equal(t, int64(messages), adapter.calls.Load(), "every recorded message must be processed")
	sizeAfterReplay, err := os.Stat(path)
	require.NoError(t, err)
	assert.Equal(t, sizeAfterRecording.Size(), sizeAfterReplay.Size(), "replayed messages must not be re-recorded")
}

// A recording cut short mid-record is an error, and the records before the
// cut are still processed.
func TestReplayFileTruncatedTail(t *testing.T) {
	path := recordingPath(t)
	pool := recordingPool(t, path, stubAdapter{})
	pool.AddTask(&RawMessage{Topic: "kv@pod-1", Sequence: 1, Payload: []byte{1, 2, 3}})
	pool.AddTask(&RawMessage{Topic: "kv@pod-1", Sequence: 2, Payload: []byte{4, 5, 6}})
	pool.Shutdown(context.Background())

	data, err := os.ReadFile(path)
	require.NoError(t, err)
	// Cut the last record's payload short.
	truncated := filepath.Join(t.TempDir(), "truncated.rec")
	require.NoError(t, os.WriteFile(truncated, data[:len(data)-2], 0o600))

	adapter := &countingAdapter{}
	replayPool := recordingPool(t, truncated, adapter)
	replayPool.Start(context.Background())
	require.Error(t, replayPool.ReplayFile(truncated), "a truncated final record must fail the replay")
	require.Eventually(t, func() bool {
		return replayPool.queueDepth.Load() == 0
	}, 5*time.Second, 10*time.Millisecond)
	replayPool.Shutdown(context.Background())
	assert.Equal(t, int64(1), adapter.calls.Load(), "the complete first record must still be processed")
}

// timestampedAdapter decodes batches carrying an old timestamp, so the
// processing-lag histogram would sample them unless the replay marks them
// replayed.
type timestampedAdapter struct{ stubAdapter }

func (a timestampedAdapter) ParseMessage(msg *RawMessage) (string, string, EventBatch, error) {
	pod, model, batch, err := a.stubAdapter.ParseMessage(msg)
	// Engines emit the batch timestamp as seconds since the epoch, so a date in
	// the past has to be set in seconds to read as the past.
	batch.Timestamp = float64(time.Date(2020, 1, 1, 0, 0, 0, 0, time.UTC).Unix())
	return pod, model, batch, err
}

func processingLagCount(t *testing.T) uint64 {
	t.Helper()
	// The metric is per engine and pod, so the count comes from every child.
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

// Replayed batches carry the recording's original timestamps, and the
// processing-lag histogram counts live batches only: a replay must not push
// samples as old as the recording, while a live batch with the same
// timestamp does.
func TestReplayFileDoesNotCountProcessingLag(t *testing.T) {
	recorded := recordingPath(t)
	pool := recordingPool(t, recorded, stubAdapter{})
	const messages = 3
	for i := range uint64(messages) {
		pool.AddTask(&RawMessage{Topic: "kv@pod-1@model-1", Sequence: i, Payload: []byte{byte(i)}})
	}
	pool.Shutdown(context.Background())

	lagBefore := processingLagCount(t)
	livePool := recordingPool(t, recordingPath(t), timestampedAdapter{})
	livePool.Start(context.Background())
	livePool.AddTask(&RawMessage{Topic: "kv@pod-1@model-1", Sequence: 9, Payload: []byte{9}})
	require.Eventually(t, func() bool {
		return livePool.queueDepth.Load() == 0
	}, 5*time.Second, 10*time.Millisecond)
	livePool.Shutdown(context.Background())
	lagLive := processingLagCount(t)
	assert.Equal(t, lagBefore+1, lagLive, "a live batch with an old timestamp must sample the lag histogram")

	replayPool := recordingPool(t, recorded, timestampedAdapter{})
	replayPool.Start(context.Background())
	require.NoError(t, replayPool.ReplayFile(recorded))
	require.Eventually(t, func() bool {
		return replayPool.queueDepth.Load() == 0
	}, 5*time.Second, 10*time.Millisecond)
	replayPool.Shutdown(context.Background())
	assert.Equal(t, lagLive, processingLagCount(t), "replayed batches must not sample the lag histogram")
}

// Malformed records fail the replay with the record's defect named, and the
// complete records before them are still processed.
func TestReplayFileMalformedRecords(t *testing.T) {
	uvarint := func(v uint64) []byte {
		var b [binary.MaxVarintLen64]byte
		n := binary.PutUvarint(b[:], v)
		return b[:n]
	}
	frame := func(body []byte) []byte {
		rec := make([]byte, 4, 4+len(body))
		binary.BigEndian.PutUint32(rec[:4], uint32(len(body)))
		return append(rec, body...)
	}
	goodBody := func() []byte {
		body := append(uvarint(3), "kv@"...)
		body = append(body, 1, 0, 0, 0, 0, 0, 0, 0) // sequence 1
		body = append(body, uvarint(0)...)          // empty source
		return append(body, 0x01)                   // payload
	}
	overlong := []byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01}

	cases := []struct {
		name string
		body []byte
	}{
		{"topic length past the record", append(uvarint(100), "short"...)},
		{"topic uvarint overflow", overlong},
		{"short sequence", append(uvarint(0), 1, 2, 3)},
		{"source length past the record", append(append(append(uvarint(0), make([]byte, 8)...), uvarint(100)...), 'x')},
		{"source uvarint overflow", append(append(uvarint(0), make([]byte, 8)...), overlong...)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "malformed.rec")
			require.NoError(t, os.WriteFile(path, append(frame(goodBody()), frame(tc.body)...), 0o600))

			adapter := &countingAdapter{}
			pool := recordingPool(t, recordingPath(t), adapter)
			pool.Start(context.Background())
			require.Error(t, pool.ReplayFile(path))
			require.Eventually(t, func() bool {
				return pool.queueDepth.Load() == 0
			}, 5*time.Second, 10*time.Millisecond)
			pool.Shutdown(context.Background())
			assert.Equal(t, int64(1), adapter.calls.Load(), "the complete first record must still be processed")
		})
	}

	t.Run("length above the cap", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "oversized.rec")
		rec := make([]byte, 12)
		binary.BigEndian.PutUint32(rec[:4], uint32(maxRecordSize+1))
		copy(rec[4:], goodBody())
		require.NoError(t, os.WriteFile(path, rec, 0o600))

		pool := recordingPool(t, recordingPath(t), &countingAdapter{})
		require.Error(t, pool.ReplayFile(path))
		pool.Shutdown(context.Background())
	})
}
