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

package kvevents

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	zmq4 "github.com/go-zeromq/zmq4"
	"github.com/vmihailenco/msgpack/v5/msgpcode"
	"go.opentelemetry.io/otel/attribute"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

const (
	retryInterval                   = 5 * time.Second
	defaultReplayTimeout            = 2 * time.Minute
	defaultReplayAttemptIdleTimeout = 2 * time.Second
	defaultReplayRetryBackoff       = 100 * time.Millisecond
	defaultReplayCooldown           = 30 * time.Second
	maxReplayNoProgressAttempts     = 3
	snapshotTimeout                 = 30 * time.Second
	publisherIDSize                 = 16
	cursorTimeout                   = 2 * time.Second
	defaultCursorPollInterval       = 5 * time.Second
)

// replayTimers configures the durations governing ZMQ replay attempts and cooldown.
// Zero or negative fields fall back to the package defaults.
type replayTimers struct {
	// Timeout bounds one replay request across all of its attempts.
	Timeout time.Duration
	// AttemptIdleTimeout ends a replay attempt when no message arrives for this long.
	AttemptIdleTimeout time.Duration
	// RetryBackoff is the wait between attempts of an interrupted replay.
	RetryBackoff time.Duration
	// Cooldown is the minimum interval after a failed replay or snapshot before the next
	// attempt, and between endpoint resyncs.
	Cooldown time.Duration
	// CursorPoll is how long a stream from a SnapshotCursorDecoder engine stays silent
	// before the subscriber asks the publisher for its cursor.
	CursorPoll time.Duration
}

func (t replayTimers) withDefaults() replayTimers {
	if t.Timeout <= 0 {
		t.Timeout = defaultReplayTimeout
	}
	if t.AttemptIdleTimeout <= 0 {
		t.AttemptIdleTimeout = defaultReplayAttemptIdleTimeout
	}
	if t.RetryBackoff <= 0 {
		t.RetryBackoff = defaultReplayRetryBackoff
	}
	if t.Cooldown <= 0 {
		t.Cooldown = defaultReplayCooldown
	}
	if t.CursorPoll <= 0 {
		t.CursorPoll = defaultCursorPollInterval
	}
	return t
}

// zmqSubscriber connects to a ZMQ publisher and forwards messages to a pool.
type zmqSubscriber struct {
	pool           *Pool
	podIdentifier  string
	sourceEndpoint string
	endpoint       string
	replayEndpoint string
	// snapshotEndpoint serves the publisher's current cache state, used in
	// place of a full replay.
	snapshotEndpoint string
	remote           bool
	topicFilter      string
	replayTimers     replayTimers
	queueMu          sync.Mutex
	retired          bool

	// Replay state persists across reconnections within subscriber lifetime.
	lastSeq           uint64
	hasLastSeq        bool
	lastLiveSeq       uint64
	hasLastLiveSeq    bool
	lastReplayFailure time.Time
	// liveOnly is true while live events are indexed without a snapshot or
	// replay base after a failed load. Only setLiveOnly writes it.
	liveOnly bool
	// publisherID identifies the engine process behind the live stream; it
	// changes only when the engine restarts.
	publisherID []byte
	// snapshotTopic is the topic the last chunked snapshot named.
	snapshotTopic string
	// topiclessSnapshots is set when a snapshot names no topic: such an
	// engine is loaded at its first live frame and never polled.
	topiclessSnapshots bool
	// lastFrameAt is when the last live frame arrived; the cursor is polled
	// only after a silent interval.
	lastFrameAt time.Time
	// cursorAhead is a cursor beyond lastSeq that a poll found, -1 for none.
	// The next poll acts on it if the stream has still not caught up, as
	// batches in flight at the first poll would have arrived by then.
	cursorAhead int64

	// resync is set when a consumer dropped its state for this endpoint while
	// the stream stayed continuous, so only a rebuild restores that state.
	resync     atomic.Bool
	lastResync time.Time
	// While resyncing, rebuilt batches up to resyncThrough reach only the
	// consumers that requested the resync; the others already hold them.
	// resyncOpen stays set until those consumers hold the state up to
	// resyncThrough.
	resyncing         bool
	resyncOpen        bool
	resyncResetQueued bool
	resyncThrough     uint64
}

// newZMQSubscriber creates a new ZMQ subscriber.
func newZMQSubscriber(
	pool *Pool,
	podIdentifier, sourceEndpoint, endpoint, replayEndpoint, snapshotEndpoint, topicFilter string,
	remote bool,
) *zmqSubscriber {
	return &zmqSubscriber{
		pool:             pool,
		podIdentifier:    podIdentifier,
		sourceEndpoint:   sourceEndpoint,
		endpoint:         endpoint,
		replayEndpoint:   replayEndpoint,
		snapshotEndpoint: snapshotEndpoint,
		remote:           remote,
		topicFilter:      topicFilter,
		replayTimers:     (replayTimers{}).withDefaults(),
		cursorAhead:      -1,
	}
}

// parseEventFrame validates and extracts a live or replayed event frame.
// The returned sequence number is vLLM's per-pod event counter, which never
// approaches int64 overflow.
func parseEventFrame(frames [][]byte) (string, uint64, []byte, bool) {
	if len(frames) != 3 || len(frames[1]) < 8 {
		return "", 0, nil, false
	}
	return string(frames[0]), binary.BigEndian.Uint64(frames[1]), frames[2], true
}

// batchPublisherID returns the identity a vLLM publisher that serves snapshots
// appends to each batch, [ts, events, data_parallel_rank, publisher_id], or nil
// for a batch without one. As the last element, a 16-byte publisher_id is the
// batch's final bytes, so the events are not decoded here.
func batchPublisherID(payload []byte) []byte {
	const binHeaderSize = 2
	if len(payload) < 1+binHeaderSize+publisherIDSize || payload[0] != msgpcode.FixedArrayLow|4 {
		return nil
	}
	tail := payload[len(payload)-binHeaderSize-publisherIDSize:]
	if tail[0] != msgpcode.Bin8 || tail[1] != publisherIDSize {
		return nil
	}
	return tail[binHeaderSize:]
}

// Start connects to a ZMQ PUB socket as a SUB, receives messages,
// wraps them in RawMessage structs, and pushes them into the pool.
// This loop will run until the provided context is canceled.
func (z *zmqSubscriber) Start(ctx context.Context) {
	logger := log.FromContext(ctx).WithName("zmq-subscriber")
	// A subscriber that stops leaves the live-only count.
	defer z.setLiveOnly(false)

	for {
		select {
		case <-ctx.Done():
			logger.Info("shutting down zmq-subscriber")
			return
		default:
			// We run the subscriber in a separate function to handle socket
			// setup/teardown and connection retries cleanly.
			z.runSubscriber(ctx)
			// wait before retrying, unless the context has been canceled.
			select {
			case <-time.After(retryInterval):
				metrics.SubscriberReconnections.WithLabelValues(z.podIdentifier).Inc()
				logger.Info("retrying zmq-subscriber")
			case <-ctx.Done():
				logger.Info("shutting down zmq-subscriber")
				return
			}
		}
	}
}

// runSubscriber connects to the ZMQ PUB socket, subscribes to the topic filter,
// and listens for messages.
func (z *zmqSubscriber) runSubscriber(ctx context.Context) {
	logger := log.FromContext(ctx).WithName("zmq-subscriber")

	// Disable zmq4's automatic reconnect to avoid a data race in the library:
	// when autoReconnect is true, scheduleRmConn calls Dial which writes
	// socket state without proper locking, racing with Close().
	// Reconnection is already handled by the outer retry loop in Start().
	sub := zmq4.NewSub(ctx)
	defer sub.Close()

	// Bind for local endpoints, connect for remote ones.
	if !z.remote {
		if err := sub.Listen(z.endpoint); err != nil {
			metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "bind").Inc()
			logger.Error(err, "Failed to bind subscriber socket", "endpoint", z.endpoint)
			return
		}
		logger.Info("Bound subscriber socket", "endpoint", z.endpoint)
	} else {
		if err := sub.Dial(z.endpoint); err != nil {
			metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "connect").Inc()
			logger.Error(err, "Failed to connect subscriber socket", "endpoint", z.endpoint)
			return
		}
		logger.Info("Connected subscriber socket", "endpoint", z.endpoint)
	}

	if err := sub.SetOption(zmq4.OptionSubscribe, z.topicFilter); err != nil {
		metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "subscribe").Inc()
		logger.Error(err, "Failed to subscribe to topic filter", "topic", z.topicFilter)
		return
	}

	// Rebuild the index from buffered events without waiting for live traffic.
	// A snapshot takes precedence; it needs a live frame's topic, so the first
	// frame loads it and falls back to the replay.
	if z.replayEndpoint != "" && z.snapshotEndpoint == "" && !z.hasLastSeq && z.canAttemptReplay() {
		logger.Info("Requesting proactive replay on connect",
			"endpoint", z.endpoint, "replayEndpoint", z.replayEndpoint)
		z.requestReplay(ctx, 0)
	}

	// An engine whose snapshot names its topic is loaded on connect, without
	// waiting for a live frame, which an idle engine never sends. Batches
	// published before the subscription took effect show up as a gap at the
	// first live frame or at a cursor poll.
	cursorDecoder, polls := z.pool.adapter.(SnapshotCursorDecoder)
	polls = polls && z.snapshotEndpoint != "" && !z.topiclessSnapshots
	if polls && !z.hasLastSeq && z.canAttemptReplay() {
		logger.Info("Requesting snapshot on connect",
			"endpoint", z.endpoint, "snapshotEndpoint", z.snapshotEndpoint)
		z.requestSnapshot(ctx, "")
	}

	frames := make(chan zmq4.Msg)
	recvErr := make(chan error, 1)
	stop := make(chan struct{})
	defer close(stop)
	go func() {
		for {
			msg, err := sub.Recv()
			if err != nil {
				recvErr <- err
				return
			}
			select {
			case frames <- msg:
			case <-stop:
				return
			}
		}
	}()
	var poll <-chan time.Time
	if polls {
		ticker := time.NewTicker(z.replayTimers.CursorPoll)
		defer ticker.Stop()
		poll = ticker.C
	}
	z.lastFrameAt = time.Now()

	debugLogger := logger.V(logging.DEBUG)
	for {
		var msg zmq4.Msg
		select {
		case msg = <-frames:
		case err := <-recvErr:
			if ctx.Err() != nil {
				return
			}
			metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "recv").Inc()
			debugLogger.Error(err, "Failed to receive message from zmq subscriber", "endpoint", z.endpoint)
			return
		case <-poll:
			z.pollCursor(ctx, cursorDecoder)
			continue
		case <-ctx.Done():
			return
		}
		z.lastFrameAt = time.Now()
		metrics.MessagesReceived.WithLabelValues(z.podIdentifier).Inc()
		topic, seq, payload, ok := parseEventFrame(msg.Frames)
		if !ok {
			metrics.EventsDropped.WithLabelValues(z.podIdentifier, "malformed_frame").Inc()
			debugLogger.Error(nil, "Malformed event frame",
				"frameCount", len(msg.Frames), "endpoint", z.endpoint)
			continue
		}

		if z.replayEndpoint == "" && z.snapshotEndpoint == "" {
			// A per-endpoint subscriber reads a single publisher, so a backwards
			// sequence means the engine restarted with an empty cache. The bound
			// global socket interleaves many publishers, so its sequences move
			// backwards without a restart.
			if z.sourceEndpoint != "" && z.hasLastLiveSeq && seq < z.lastLiveSeq {
				logger.Info("Detected event sequence reset, clearing pod state",
					"lastLiveSeq", z.lastLiveSeq, "currentSeq", seq,
					"endpoint", z.endpoint)
				z.resetForSource(topic)
			}
			z.lastLiveSeq = seq
			z.hasLastLiveSeq = true
			z.addTask(ctx, topic, seq, payload)
			continue
		}

		restarted := z.hasLastLiveSeq && seq < z.lastLiveSeq
		if z.snapshotEndpoint != "" {
			if id := batchPublisherID(payload); id != nil && !bytes.Equal(id, z.publisherID) {
				restarted = restarted || z.publisherID != nil
				z.publisherID = bytes.Clone(id)
			}
		}

		replayAttempted := false
		if restarted {
			logger.Info("Detected publisher restart, rebuilding index",
				"lastLiveSeq", z.lastLiveSeq, "currentSeq", seq,
				"endpoint", z.endpoint)
			z.resetForSource(topic)
			z.lastSeq = 0
			z.hasLastSeq = false
			z.hasLastLiveSeq = false
			z.lastReplayFailure = time.Time{}
			replayAttempted = true
			z.rebuild(ctx, topic)
		} else if z.takeResync() {
			logger.Info("Rebuilding endpoint state for consumers that requested a resync",
				"lastSeq", z.lastSeq, "lastLiveSeq", z.lastLiveSeq, "endpoint", z.endpoint)
			replayAttempted = true
			z.resyncConsumers(ctx, topic)
		}

		if z.hasLastLiveSeq && seq == z.lastLiveSeq {
			continue
		}
		z.lastLiveSeq = seq
		z.hasLastLiveSeq = true

		if z.hasLastSeq && seq <= z.lastSeq {
			continue
		}

		if z.hasLastSeq && seq > z.lastSeq+1 {
			missed := seq - z.lastSeq - 1
			metrics.EventsSequenceGaps.WithLabelValues(z.podIdentifier).Inc()
			metrics.EventsMissed.WithLabelValues(z.podIdentifier).Add(float64(missed))
			if !z.canAttemptReplay() {
				metrics.EventsDropped.WithLabelValues(z.podIdentifier, "replay_cooldown").Inc()
				debugLogger.Info("Dropping event while replay is in cooldown",
					"lastSeq", z.lastSeq, "currentSeq", seq, "missed", missed,
					"endpoint", z.endpoint)
				continue
			}
			logger.Info("Detected gap in event sequence, requesting replay",
				"lastSeq", z.lastSeq, "currentSeq", seq, "missed", missed,
				"endpoint", z.endpoint)
			replayAttempted = true
			if z.replayEndpoint == "" {
				// Without a replay buffer the publisher is rebuilt from its snapshot.
				z.resetForSource(topic)
				z.hasLastSeq = false
				z.rebuild(ctx, topic)
			} else if !z.requestReplay(ctx, z.lastSeq+1) {
				continue
			}
		}

		if !z.hasLastSeq && seq > 0 {
			rebuilt := false
			if !replayAttempted && z.canAttemptReplay() {
				logger.Info("Joining mid-stream, requesting full replay",
					"currentSeq", seq, "endpoint", z.endpoint)
				rebuilt = z.rebuild(ctx, topic)
			}
			if !rebuilt {
				// Without a base the pod is indexed from live events alone,
				// as it is with neither endpoint set.
				z.setLiveOnly(true)
				z.addTask(ctx, topic, seq, payload)
				continue
			}
		}

		if z.hasLastSeq {
			if seq <= z.lastSeq || seq > z.lastSeq+1 {
				continue
			}
		}

		logger.V(logging.TRACE).Info("Received message from zmq subscriber",
			"topic", topic, "seq", seq, "payloadSize", len(payload))
		z.addTask(ctx, topic, seq, payload)
		z.lastSeq = seq
		z.hasLastSeq = true
		// Every event is indexed from here on, also after a restart at
		// sequence 0 whose rebuild failed.
		z.setLiveOnly(false)
	}
}

// addTask hands a live received message to the pool, carrying the receive span's
// identity so processing rejoins this trace across the worker queue. The span
// starts after Recv returns so it measures handoff work rather than the idle
// wait for the next message.
func (z *zmqSubscriber) addTask(ctx context.Context, topic string, seq uint64, payload []byte) {
	z.enqueueTask(ctx, topic, seq, payload, false)
}

func (z *zmqSubscriber) enqueueTask(ctx context.Context, topic string, seq uint64, payload []byte, replayed bool) {
	// Spans route through the pool so a single Config.Tracing decision governs
	// every stage of the pipeline.
	_, span := z.pool.startSpan(ctx, "events_receive", consumerSpanOptions)
	defer span.End()
	if span.IsRecording() {
		//#nosec -- seq is vLLM's per-pod event counter; see parseEventFrame doc
		seqAttr := int64(seq)
		attrs := []attribute.KeyValue{
			semconv.LLMDKVCacheEventsTopic(topic),
			semconv.LLMDKVCacheEventsSequence(seqAttr),
			semconv.LLMDKVCacheEventsPayloadSizeBytes(len(payload)),
		}
		// Empty unless the subscriber was created by pod discovery.
		if z.sourceEndpoint != "" {
			attrs = append(attrs, semconv.LLMDKVCacheEventsSourceEndpoint(z.sourceEndpoint))
		}
		span.SetAttributes(attrs...)
	}

	msg := &RawMessage{
		Topic:          topic,
		Sequence:       seq,
		Payload:        payload,
		SourceEndpoint: z.sourceEndpoint,
		PodIdentifier:  z.podIdentifier,
		resync:         z.resyncing && z.resyncOpen,
		replayed:       replayed,
	}
	// carried is bound inside the branch on purpose. Taking &sc directly makes
	// sc escape, so it heap-allocates on every message including the ones the
	// disabled path never traces.
	if sc := span.SpanContext(); sc.IsValid() {
		carried := sc
		msg.SpanContext = &carried
	}
	z.enqueue(msg)
}

func (z *zmqSubscriber) enqueue(msg *RawMessage) {
	z.queueMu.Lock()
	defer z.queueMu.Unlock()
	if z.retired {
		return
	}
	z.pool.AddTask(msg)
}

// resetForSource resets every consumer of the endpoint. A pending resync is
// dropped: the reset consumers rebuild with the others.
func (z *zmqSubscriber) resetForSource(topic string) {
	z.resync.Store(false)
	z.enqueue(&RawMessage{Topic: topic, SourceEndpoint: z.sourceEndpoint, reset: true})
}

// resyncConsumers rebuilds the endpoint for the consumers that requested a
// resync. The stream is continuous, so the other consumers and the sequence
// position stay as they are. A failed rebuild requests another resync, which
// waits out the cooldown.
func (z *zmqSubscriber) resyncConsumers(ctx context.Context, topic string) {
	through := z.lastLiveSeq
	if z.hasLastSeq {
		through = z.lastSeq
	}
	z.resyncing, z.resyncOpen, z.resyncResetQueued, z.resyncThrough = true, true, false, through
	defer func() { z.resyncing = false }()
	if z.rebuild(ctx, topic) || !z.resyncOpen {
		return
	}
	if z.resyncResetQueued {
		// The resynced consumers hold a partial rebuild.
		z.enqueue(&RawMessage{
			Topic: topic, SourceEndpoint: z.sourceEndpoint,
			reset: true, resync: true, resyncAbort: true,
		})
	}
	z.resync.Store(true)
}

// queueResyncReset resets the consumers that requested a resync once, before
// the first rebuilt batch. through is the last sequence the rebuild covers.
func (z *zmqSubscriber) queueResyncReset(topic string, through uint64) {
	if z.resyncResetQueued {
		return
	}
	z.resyncResetQueued = true
	z.enqueue(&RawMessage{Topic: topic, Sequence: through, SourceEndpoint: z.sourceEndpoint, reset: true, resync: true})
}

// retire prevents any later messages from this subscriber from being queued.
// When resetSource is true, it queues a reset after all messages accepted before
// retirement. The pool shards both messages and the reset by source endpoint,
// so the worker processes them in that order.
func (z *zmqSubscriber) retire(resetSource bool) {
	z.queueMu.Lock()
	defer z.queueMu.Unlock()
	z.retired = true
	if resetSource && z.sourceEndpoint != "" {
		z.pool.AddTask(&RawMessage{
			Topic:          z.topicFilter,
			SourceEndpoint: z.sourceEndpoint,
			reset:          true,
			retire:         true,
		})
	}
}

// takeResync reports whether a requested resync runs on this frame. Requests
// wait out the replay cooldown, so a consumer that keeps failing rebuilds the
// endpoint at most once per cooldown.
func (z *zmqSubscriber) takeResync() bool {
	if !z.resync.Load() || !z.canAttemptReplay() ||
		(!z.lastResync.IsZero() && time.Since(z.lastResync) < z.replayTimers.Cooldown) {
		return false
	}
	z.resync.Store(false)
	z.lastResync = time.Now()
	return true
}

func (z *zmqSubscriber) canAttemptReplay() bool {
	return z.lastReplayFailure.IsZero() || time.Since(z.lastReplayFailure) >= z.replayTimers.Cooldown
}

func (z *zmqSubscriber) invalidateReplay(topic string) {
	z.lastReplayFailure = time.Now()
	if z.resyncing {
		// The other consumers hold a contiguous stream; resyncConsumers
		// handles the consumers being rebuilt.
		return
	}
	z.resetForSource(topic)
	z.lastSeq = 0
	z.hasLastSeq = false
}

// setLiveOnly moves LiveOnlySubscribers when liveOnly changes.
func (z *zmqSubscriber) setLiveOnly(liveOnly bool) {
	if z.liveOnly == liveOnly {
		return
	}
	z.liveOnly = liveOnly
	if liveOnly {
		metrics.LiveOnlySubscribers.Inc()
	} else {
		metrics.LiveOnlySubscribers.Dec()
	}
}

// pollCursor asks a silent publisher where its stream is. A different
// publisher identity is a restart; a cursor that stays ahead of the stream
// over two polls is a gap, filled by a new snapshot even when a replay
// endpoint is set.
func (z *zmqSubscriber) pollCursor(ctx context.Context, decoder SnapshotCursorDecoder) {
	if z.topiclessSnapshots || time.Since(z.lastFrameAt) < z.replayTimers.CursorPoll ||
		!z.canAttemptReplay() || z.resyncing {
		return
	}
	logger := log.FromContext(ctx).WithName("zmq-cursor").WithValues("podIdentifier", z.podIdentifier)
	state, err := z.fetchCursor(ctx, decoder)
	if err != nil {
		metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "cursor").Inc()
		logger.V(logging.DEBUG).Error(err, "Failed to poll cursor", "snapshotEndpoint", z.snapshotEndpoint)
		return
	}
	if !state.Available || state.Topic == "" {
		return
	}
	topic := state.Topic
	if z.publisherID != nil && !bytes.Equal(state.PublisherID, z.publisherID) {
		logger.Info("Cursor shows a restarted publisher, rebuilding index",
			"lastSeq", z.lastSeq, "cursor", state.Cut, "endpoint", z.endpoint)
		z.resetForSource(topic)
		z.lastSeq, z.hasLastSeq, z.hasLastLiveSeq = 0, false, false
		z.publisherID = nil
		z.cursorAhead = -1
		z.lastReplayFailure = time.Time{}
		z.rebuild(ctx, topic)
		return
	}
	if !z.hasLastSeq {
		// No base yet: the load on connect or after a failed replay did not
		// happen or failed, and no live frame has come since the last poll.
		switch {
		case state.Cut < 0:
			z.cursorAhead = -1
		case z.cursorAhead < 0:
			z.cursorAhead = state.Cut
		default:
			z.cursorAhead = -1
			logger.Info("Cursor found a stream without a base, rebuilding index",
				"cursor", state.Cut, "endpoint", z.endpoint)
			z.rebuild(ctx, topic)
		}
		return
	}
	if state.Cut < 0 || uint64(state.Cut) <= z.lastSeq {
		z.cursorAhead = -1
		return
	}
	if z.cursorAhead < 0 || uint64(z.cursorAhead) <= z.lastSeq {
		z.cursorAhead = state.Cut
		return
	}
	missed := uint64(state.Cut) - z.lastSeq
	z.cursorAhead = -1
	metrics.EventsSequenceGaps.WithLabelValues(z.podIdentifier).Inc()
	metrics.EventsMissed.WithLabelValues(z.podIdentifier).Add(float64(missed))
	logger.Info("Cursor is ahead of the idle stream, rebuilding index",
		"lastSeq", z.lastSeq, "cursor", state.Cut, "missed", missed, "endpoint", z.endpoint)
	z.resetForSource(topic)
	z.hasLastSeq = false
	z.rebuild(ctx, topic)
}

// rebuild loads the publisher's current state from its snapshot, and falls
// back to replaying its buffered events from the start.
func (z *zmqSubscriber) rebuild(ctx context.Context, topic string) bool {
	if z.snapshotEndpoint != "" && z.requestSnapshot(ctx, topic) {
		return true
	}
	return z.replayEndpoint != "" && z.requestReplay(ctx, 0)
}

// requestSnapshot queues the publisher's snapshot, event batches that rebuild
// its cache state up to a sequence cut, and resumes the stream after the cut.
// A failure starts the replay cooldown.
func (z *zmqSubscriber) requestSnapshot(ctx context.Context, topic string) bool {
	logger := log.FromContext(ctx).WithName("zmq-snapshot").WithValues("podIdentifier", z.podIdentifier)
	started := time.Now()
	cut, publisherID, batches, err := z.fetchSnapshot(ctx)
	if err == nil && topic == "" {
		// Loaded before any live frame: the snapshot names the topic.
		topic = z.snapshotTopic
		if topic == "" {
			// An engine that does not name it is loaded at its first live
			// frame instead, without the failure cooldown.
			z.topiclessSnapshots = true
			logger.Info("Snapshot names no topic, loading it at the first live frame",
				"snapshotEndpoint", z.snapshotEndpoint)
			return false
		}
	}
	if err == nil && z.publisherID != nil && !bytes.Equal(publisherID, z.publisherID) {
		err = fmt.Errorf("snapshot from publisher %x while the live stream is from %x", publisherID, z.publisherID)
	}
	if err == nil && z.resyncing && cut < int64(z.resyncThrough) { //nolint:gosec // wire sequences fit int64
		err = fmt.Errorf("snapshot cut %d is behind the stream at %d", cut, z.resyncThrough)
	}
	if err != nil {
		z.lastReplayFailure = time.Now()
		metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "snapshot").Inc()
		logger.Error(err, "Failed to load snapshot", "snapshotEndpoint", z.snapshotEndpoint)
		return false
	}
	z.lastReplayFailure = time.Time{}
	if z.resyncing {
		// The resynced consumers skip live batches up to the cut, which the
		// snapshot covers.
		z.queueResyncReset(topic, uint64(cut)) //nolint:gosec // cut is at least resyncThrough
		for _, batch := range batches {
			z.enqueueTask(ctx, topic, 0, batch, true)
		}
		z.resyncOpen = false
		metrics.SnapshotLoadDuration.Observe(time.Since(started).Seconds())
		logger.Info("Snapshot loaded for resync", "cut", cut, "batches", len(batches),
			"duration", time.Since(started), "snapshotEndpoint", z.snapshotEndpoint)
		return true
	}
	// The snapshot replaces events indexed while no snapshot was available.
	z.resetForSource(topic)
	z.publisherID = bytes.Clone(publisherID)
	for _, batch := range batches {
		z.enqueueTask(ctx, topic, 0, batch, true)
	}
	// A cut of -1 is a publisher that has not published yet.
	z.lastSeq, z.hasLastSeq = 0, false
	if cut >= 0 {
		z.lastSeq, z.hasLastSeq = uint64(cut), true
	}
	z.setLiveOnly(false)
	metrics.SnapshotLoadDuration.Observe(time.Since(started).Seconds())
	logger.Info("Snapshot loaded", "cut", cut, "batches", len(batches),
		"duration", time.Since(started), "snapshotEndpoint", z.snapshotEndpoint)
	return true
}

// fetchSnapshot requests the snapshot. The reply frames are an 8-byte signed
// sequence cut, the 16-byte publisher identity and the event batches; a cut
// below -1 means the publisher cannot serve one. An engine adapter that
// implements ChunkedSnapshotDecoder reads its engine's chunked reply instead.
func (z *zmqSubscriber) fetchSnapshot(ctx context.Context) (int64, []byte, [][]byte, error) {
	// The wait for a slot is bounded by the loads ahead of it, each of which
	// holds its slot for at most snapshotTimeout.
	if err := z.pool.replayLimiter.Acquire(ctx, 1); err != nil {
		return 0, nil, nil, fmt.Errorf("waiting for capacity: %w", err)
	}
	defer z.pool.replayLimiter.Release(1)
	ctx, cancel := context.WithTimeout(ctx, z.pool.snapshotTimeout)
	defer cancel()
	if decoder, ok := z.pool.adapter.(ChunkedSnapshotDecoder); ok {
		return z.fetchChunkedSnapshot(ctx, decoder)
	}

	req := zmq4.NewReq(ctx, zmq4.WithTimeout(z.pool.snapshotTimeout), zmq4.WithDialerMaxRetries(0))
	defer req.Close()
	if err := req.Dial(z.snapshotEndpoint); err != nil {
		return 0, nil, nil, err
	}
	if err := req.Send(zmq4.NewMsgString(snapshotRequest)); err != nil {
		return 0, nil, nil, err
	}
	msg, err := req.Recv()
	if err != nil {
		return 0, nil, nil, err
	}
	if len(msg.Frames) < 2 || len(msg.Frames[0]) != 8 || len(msg.Frames[1]) != publisherIDSize {
		return 0, nil, nil, fmt.Errorf("malformed snapshot reply with %d frames", len(msg.Frames))
	}
	cut := int64(binary.BigEndian.Uint64(msg.Frames[0])) //nolint:gosec // signed on the wire
	if cut < -1 {
		return 0, nil, nil, errSnapshotUnavailable
	}
	return cut, msg.Frames[1], msg.Frames[2:], nil
}

// requestReplay requests buffered events starting from startSeq.
func (z *zmqSubscriber) requestReplay(ctx context.Context, startSeq uint64) bool {
	logger := log.FromContext(ctx).WithName("zmq-replay").WithValues("podIdentifier", z.podIdentifier)
	debugLogger := logger.V(logging.DEBUG)

	replayCtx, cancel := context.WithTimeout(ctx, z.replayTimers.Timeout)
	defer cancel()

	replayed := 0
	nextSeq := startSeq
	attempt := 0
	noProgressAttempts := 0
	for {
		if replayCtx.Err() != nil {
			z.invalidateReplay(z.topicFilter)
			logger.Info("Replay timed out",
				"replayed", replayed, "attempts", attempt,
				"replayEndpoint", z.replayEndpoint)
			return false
		}
		attempt++

		attemptCtx, attemptCancel := context.WithCancel(replayCtx)
		dealer := zmq4.NewDealer(attemptCtx, zmq4.WithTimeout(z.replayTimers.AttemptIdleTimeout))
		if err := dealer.Dial(z.replayEndpoint); err != nil {
			attemptCancel()
			z.invalidateReplay(z.topicFilter)
			metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "replay-connect").Inc()
			logger.Error(err, "Failed to connect replay socket",
				"replayEndpoint", z.replayEndpoint)
			return false
		}
		if replayCtx.Err() != nil {
			_ = dealer.Close()
			attemptCancel()
			continue
		}
		waitStarted := time.Now()
		if err := z.pool.replayLimiter.Acquire(replayCtx, 1); err != nil {
			_ = dealer.Close()
			attemptCancel()
			z.invalidateReplay(z.topicFilter)
			metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "replay-capacity").Inc()
			logger.Info("Replay timed out waiting for process capacity",
				"waitDuration", time.Since(waitStarted),
				"replayEndpoint", z.replayEndpoint)
			return false
		}
		if waitDuration := time.Since(waitStarted); waitDuration >= time.Second {
			logger.Info("Replay admitted after waiting for process capacity",
				"waitDuration", waitDuration, "replayEndpoint", z.replayEndpoint)
		}

		seqBytes := make([]byte, 8)
		binary.BigEndian.PutUint64(seqBytes, nextSeq)
		if err := dealer.SendMulti(zmq4.NewMsgFrom([]byte{}, seqBytes)); err != nil {
			_ = dealer.Close()
			attemptCancel()
			z.pool.replayLimiter.Release(1)
			z.invalidateReplay(z.topicFilter)
			metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "replay-send").Inc()
			logger.Error(err, "Failed to send replay request",
				"nextSeq", nextSeq, "replayEndpoint", z.replayEndpoint)
			return false
		}

		idleTimer := time.AfterFunc(z.replayTimers.AttemptIdleTimeout, attemptCancel)
		attemptReplayed := 0
		complete := false
		expectedSeq := nextSeq
		var receiveErr error
		var terminalErr error
		for {
			msg, err := dealer.Recv()
			if err != nil {
				receiveErr = err
				break
			}
			idleTimer.Reset(z.replayTimers.AttemptIdleTimeout)

			frames := msg.Frames
			if len(frames) > 0 && len(frames[0]) == 0 {
				frames = frames[1:]
			}
			if len(frames) == 3 && len(frames[2]) == 0 {
				complete = true
				break
			}

			topic, seq, payload, ok := parseEventFrame(frames)
			if !ok {
				terminalErr = fmt.Errorf("malformed replay frame with %d frames", len(frames))
				break
			}
			// A bounded buffer may no longer contain the start of a cold stream.
			if startSeq == 0 && replayed == 0 {
				expectedSeq = seq
			}
			if seq != expectedSeq {
				terminalErr = fmt.Errorf("incomplete replay: expected sequence %d, got %d", expectedSeq, seq)
				break
			}

			if z.resyncing && seq > z.resyncThrough {
				z.resyncOpen = false
			}
			if z.resyncing && z.resyncOpen {
				z.queueResyncReset(topic, z.resyncThrough)
				z.enqueueTask(ctx, topic, seq, payload, true)
			} else {
				if z.liveOnly && startSeq == 0 && replayed == 0 && !z.resyncing {
					// A full replay replaces events indexed while no replay was available.
					z.resetForSource(topic)
				}
				z.enqueueTask(ctx, topic, seq, payload, true)
				z.lastSeq = seq
				z.hasLastSeq = true
			}
			replayed++
			attemptReplayed++
			expectedSeq++
		}

		idleTimer.Stop()
		_ = dealer.Close()
		attemptCancel()
		z.pool.replayLimiter.Release(1)
		if terminalErr != nil {
			z.invalidateReplay(z.topicFilter)
			metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "replay-incomplete").Inc()
			logger.Error(terminalErr, "Replay response is incomplete",
				"attempt", attempt, "replayed", replayed,
				"nextSeq", nextSeq, "replayEndpoint", z.replayEndpoint)
			return false
		}
		if complete {
			if replayed == 0 && startSeq > 0 {
				err := fmt.Errorf("incomplete replay: sequence %d was not available", startSeq)
				z.invalidateReplay(z.topicFilter)
				metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "replay-incomplete").Inc()
				logger.Error(err, "Replay response is incomplete",
					"attempt", attempt, "replayed", replayed,
					"nextSeq", nextSeq, "replayEndpoint", z.replayEndpoint)
				return false
			}
			z.lastReplayFailure = time.Time{}
			if !z.resyncing {
				// A resync rebuilds only the consumers that requested it.
				z.setLiveOnly(false)
			}
			logger.Info("Replay complete", "replayed", replayed,
				"attempts", attempt, "startSeq", startSeq,
				"replayEndpoint", z.replayEndpoint)
			return true
		}
		if replayCtx.Err() != nil {
			continue
		}

		if attemptReplayed == 0 {
			noProgressAttempts++
			if noProgressAttempts >= maxReplayNoProgressAttempts {
				if receiveErr == nil {
					receiveErr = fmt.Errorf("replay response ended without progress")
				}
				z.invalidateReplay(z.topicFilter)
				metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "replay-no-progress").Inc()
				logger.Error(receiveErr, "Replay stopped after no progress",
					"attempts", attempt, "replayed", replayed,
					"nextSeq", nextSeq, "replayEndpoint", z.replayEndpoint)
				return false
			}
		} else {
			noProgressAttempts = 0
			nextSeq = expectedSeq
		}
		debugLogger.Info("Replay response interrupted, resuming",
			"attempt", attempt, "attemptReplayed", attemptReplayed,
			"replayed", replayed, "nextSeq", nextSeq, "error", receiveErr,
			"replayEndpoint", z.replayEndpoint)

		select {
		case <-time.After(z.replayTimers.RetryBackoff):
		case <-replayCtx.Done():
		}
	}
}
