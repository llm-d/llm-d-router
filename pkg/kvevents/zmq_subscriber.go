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
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	zmq4 "github.com/go-zeromq/zmq4"
	"github.com/vmihailenco/msgpack/v5/msgpcode"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

const (
	retryInterval             = 5 * time.Second
	defaultReplayCooldown     = 30 * time.Second
	snapshotTimeout           = 30 * time.Second
	publisherIDSize           = 16
	defaultCursorPollInterval = 5 * time.Second

	dropReasonQueueFull      = "queue_full"
	dropReasonReplayCooldown = "replay_cooldown"
)

// replayTimers configures the snapshot cooldown, the cursor poll and the wait
// before a reconnect. Zero or negative fields fall back to the package
// defaults.
type replayTimers struct {
	// Cooldown is the minimum interval after a failed snapshot before the next
	// attempt, and between endpoint resyncs.
	Cooldown time.Duration
	// CursorPoll is how long a stream from a ChunkedSnapshotDecoder engine stays silent
	// before the subscriber asks the publisher for its cursor.
	CursorPoll time.Duration
	// RetryInterval is how long Start waits before it connects again.
	RetryInterval time.Duration
}

func (t replayTimers) withDefaults() replayTimers {
	if t.Cooldown <= 0 {
		t.Cooldown = defaultReplayCooldown
	}
	if t.CursorPoll <= 0 {
		t.CursorPoll = defaultCursorPollInterval
	}
	if t.RetryInterval <= 0 {
		t.RetryInterval = retryInterval
	}
	return t
}

// zmqSubscriber connects to a ZMQ publisher and forwards messages to a pool.
type zmqSubscriber struct {
	pool           *Pool
	podIdentifier  string
	sourceEndpoint string
	endpoint       string
	// snapshotEndpoint serves the publisher's current cache state.
	snapshotEndpoint  string
	remote            bool
	topicFilter       string
	replayTimers      replayTimers
	queueMu           sync.Mutex
	retired           bool
	resetOnLoss       bool
	decodeFailure     atomic.Bool
	subscriberMetrics *metrics.SubscriberMetrics

	// Stream state persists across reconnections within subscriber lifetime.
	lastSeq           uint64
	hasLastSeq        bool
	lastLiveSeq       uint64
	hasLastLiveSeq    bool
	lastReplayFailure time.Time
	// liveOnly is true while live events are indexed without a snapshot base,
	// after a failed load or while a load has to wait. Only setLiveOnly writes it.
	liveOnly bool
	// publisherID identifies the engine process behind the live stream; it
	// changes only when the engine restarts.
	publisherID []byte
	// failedPublisher is the last publisher that answered with SnapshotFailed.
	failedPublisher []byte
	// snapshotTopic is the topic the last chunked snapshot named.
	snapshotTopic string
	// lastFrameAt is when the last live frame arrived.
	lastFrameAt time.Time
	// cursorAhead is a cursor beyond lastSeq that a poll found, -1 for none.
	cursorAhead int64
	// countedCursor is the publisher's cursor through which batches are
	// accounted for: counted as missed by a poll, or published before a failed
	// publisher's first reply. -1 is none.
	countedCursor int64
	// cursorFailing is set from a failed cursor poll until one succeeds, so a
	// run of failures is logged once.
	cursorFailing bool

	// resync is set when a consumer dropped its state for this endpoint while
	// the stream stayed continuous, so only a rebuild restores that state.
	resync     atomic.Bool
	lastResync time.Time
	// While resyncing, snapshot batches reach only the consumers that
	// requested the resync; the others already hold that state. The snapshot
	// must cover the stream up to resyncThrough.
	resyncing     bool
	resyncThrough uint64

	// shard is the queue of sourceEndpoint, nil without one.
	shard *shardQueue
}

// newZMQSubscriber creates a new ZMQ subscriber.
func newZMQSubscriber(
	pool *Pool,
	podIdentifier, sourceEndpoint, endpoint, snapshotEndpoint, topicFilter string,
	remote bool,
) *zmqSubscriber {
	z := &zmqSubscriber{
		pool:             pool,
		podIdentifier:    podIdentifier,
		sourceEndpoint:   sourceEndpoint,
		endpoint:         endpoint,
		snapshotEndpoint: snapshotEndpoint,
		remote:           remote,
		topicFilter:      topicFilter,
		replayTimers:     (replayTimers{}).withDefaults(),
		cursorAhead:      -1,
		countedCursor:    -1,
	}
	if pool != nil && sourceEndpoint != "" {
		z.shard = pool.queueFor(&RawMessage{SourceEndpoint: sourceEndpoint})
	}
	return z
}

// parseEventFrame validates and extracts an event frame.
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

// emptyBatch reports, without decoding it, whether a batch, [ts, events, ...], has no
// events.
func emptyBatch(payload []byte) bool {
	const eventsAt = 1 + 1 + 8 // the array header, then ts as a float64
	return len(payload) > eventsAt && msgpcode.IsFixedArray(payload[0]) &&
		payload[1] == msgpcode.Double && payload[eventsAt] == msgpcode.FixedArrayLow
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
			if z.resetOnLoss && z.hasLastLiveSeq && ctx.Err() == nil {
				// A replacement publisher can resume at the expected sequence.
				z.invalidate("")
				z.hasLastLiveSeq = false
			}
			// wait before retrying, unless the context has been canceled.
			select {
			case <-time.After(z.replayTimers.RetryInterval):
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

	// A ChunkedSnapshotDecoder engine names its topic in the snapshot, so the
	// load need not wait for a live frame, which an idle engine never sends.
	// Batches published before the subscription took effect show up as a gap
	// at the first live frame or at a cursor poll.
	decoder, polls := z.pool.adapter.(ChunkedSnapshotDecoder)
	polls = polls && z.snapshotEndpoint != ""
	if polls && !z.hasLastSeq {
		z.rebuild(ctx, "", rebuildConnected)
	}

	var clearedOnRefusal bool
	frames := make(chan zmq4.Msg)
	// frameWaiting is set while a received frame waits to be taken from frames.
	// It stays unset when the cursor is not polled.
	var frameWaiting atomic.Bool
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
			if polls {
				frameWaiting.Store(true)
			}
			select {
			case frames <- msg:
				if polls {
					frameWaiting.Store(false)
				}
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
			if z.pollCursor(ctx, decoder, &frameWaiting) {
				// Start reconnects, and the snapshot loads on connect.
				return
			}
			continue
		case <-ctx.Done():
			return
		}
		z.lastFrameAt = time.Now()
		metrics.MessagesReceived.WithLabelValues(z.podIdentifier).Inc()
		topic, seq, payload, ok := parseEventFrame(msg.Frames)
		if !ok || (z.resetOnLoss && z.snapshotEndpoint != "" && batchPublisherID(payload) == nil) {
			metrics.EventsDropped.WithLabelValues(z.podIdentifier, "malformed_frame").Inc()
			if z.resetOnLoss {
				z.invalidate("")
				z.hasLastLiveSeq = false
			}
			debugLogger.Error(nil, "Malformed event frame",
				"frameCount", len(msg.Frames), "endpoint", z.endpoint)
			continue
		}

		if z.snapshotEndpoint == "" {
			// A backwards sequence signals a restart on a single publisher.
			// Contiguous streams also reset on gaps and repeats. Reapplying a
			// store twice would suppress its next removal in the dedup filter.
			// A global socket interleaves independent publishers.
			switch {
			case z.resetOnLoss && z.hasLastLiveSeq && seq > z.lastLiveSeq && seq-z.lastLiveSeq > 1:
				metrics.EventsSequenceGaps.WithLabelValues(z.podIdentifier).Inc()
				metrics.EventsMissed.WithLabelValues(z.podIdentifier).Add(float64(seq - z.lastLiveSeq - 1))
				z.resetForSource(topic)
			case z.resetOnLoss && z.hasLastLiveSeq && seq == z.lastLiveSeq:
				metrics.EventsSequenceRepeats.WithLabelValues(z.podIdentifier).Inc()
				debugLogger.Info("Repeated event sequence, clearing pod state", "seq", seq, "endpoint", z.endpoint)
				z.resetForSource(topic)
			case z.sourceEndpoint != "" && z.hasLastLiveSeq && seq < z.lastLiveSeq:
				logger.Info("Detected event sequence reset, clearing pod state",
					"lastLiveSeq", z.lastLiveSeq, "currentSeq", seq,
					"endpoint", z.endpoint)
				z.resetForSource(topic)
			}
			z.lastLiveSeq = seq
			z.hasLastLiveSeq = true
			if z.addTask(ctx, topic, seq, payload) {
				clearedOnRefusal = false
			} else if z.resetOnLoss && !clearedOnRefusal && !emptyBatch(payload) {
				// The last event can be an eviction. One reset covers all
				// refusals until another batch enters the queue.
				z.resetForSource(topic)
				clearedOnRefusal = true
			}
			continue
		}

		if z.resetOnLoss && z.decodeFailure.Swap(false) {
			// The worker cleared the source at the corrupt batch. Clear again
			// after any stores already queued behind that batch.
			z.invalidate(topic)
		}
		restarted := z.hasLastLiveSeq && seq < z.lastLiveSeq
		if id := batchPublisherID(payload); id != nil && !bytes.Equal(id, z.publisherID) {
			restarted = restarted || z.publisherID != nil
			z.publisherID = bytes.Clone(id)
		}

		snapshotAttempted := false
		if restarted {
			logger.Info("Detected publisher restart, rebuilding index",
				"lastLiveSeq", z.lastLiveSeq, "currentSeq", seq,
				"endpoint", z.endpoint)
			z.invalidate(topic)
			z.lastSeq = 0
			z.lastLiveSeq, z.hasLastLiveSeq = seq, false
			z.lastReplayFailure = time.Time{}
			snapshotAttempted = true
			z.rebuild(ctx, topic, rebuildRestarted)
			// Gaps in the new stream are measured from this frame. A failed
			// reply's cursor can be past frames that are still to arrive.
			z.countedCursor = -1
		} else if z.hasLastSeq && seq <= z.lastSeq+1 && z.resync.Load() {
			// A pod with a gap or without a base loads a snapshot below, which also
			// covers these consumers.
			snapshotAttempted, _ = z.rebuild(ctx, topic, rebuildResync)
		}

		if z.hasLastLiveSeq && seq == z.lastLiveSeq {
			continue
		}
		prevLiveSeq, hadLiveSeq := z.lastLiveSeq, z.hasLastLiveSeq
		seen, known := z.countedThrough()
		z.lastLiveSeq = seq
		z.hasLastLiveSeq = true

		if z.hasLastSeq && seq <= z.lastSeq {
			continue
		}

		if z.hasLastSeq && seq > z.lastSeq+1 {
			missed := seq - z.lastSeq - 1
			// A dropped frame leaves lastSeq behind, and the sequences up to it are
			// already counted.
			countedThrough := z.lastSeq
			if hadLiveSeq {
				countedThrough = max(countedThrough, prevLiveSeq)
			}
			if seq > countedThrough+1 {
				metrics.EventsSequenceGaps.WithLabelValues(z.podIdentifier).Inc()
				metrics.EventsMissed.WithLabelValues(z.podIdentifier).Add(float64(seq - countedThrough - 1))
			}
			if z.resetOnLoss {
				z.invalidate(topic)
			} else if z.snapshotsFailed() {
				// No snapshot can fill the gap, so the pod follows live events alone.
				z.hasLastSeq = false
				z.setLiveOnly(true)
				z.addTask(ctx, topic, seq, payload)
				continue
			}
			if requested, _ := z.rebuild(ctx, topic, rebuildGap); !requested {
				z.recordSnapshotDrop(payload)
				debugLogger.Info("Dropping event until a snapshot can load",
					"lastSeq", z.lastSeq, "currentSeq", seq, "missed", missed,
					"endpoint", z.endpoint)
				continue
			}
			snapshotAttempted = true
		}

		if !z.hasLastSeq && seq > 0 {
			rebuilt := false
			if !snapshotAttempted {
				_, rebuilt = z.rebuild(ctx, topic, rebuildJoined)
			}
			if !rebuilt {
				if z.resetOnLoss {
					// A missed eviction cannot be reconstructed from later stores.
					z.recordSnapshotDrop(payload)
					continue
				}
				// Without a base the pod is indexed from live events alone,
				// as it is without a snapshot endpoint.
				if !snapshotAttempted && z.snapshotsFailed() && known && seq > seen+1 {
					metrics.EventsSequenceGaps.WithLabelValues(z.podIdentifier).Inc()
					metrics.EventsMissed.WithLabelValues(z.podIdentifier).Add(float64(seq - seen - 1))
				}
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
		// A pool must clear even if no later frame exposes the gap.
		// Engines keep their cursor until the next frame or cursor poll.
		if !z.addTask(ctx, topic, seq, payload) && !emptyBatch(payload) {
			if z.resetOnLoss {
				z.invalidate(topic)
			}
			continue
		}
		z.lastSeq = seq
		z.hasLastSeq = true
		// Every event is indexed from here on, also after a restart at
		// sequence 0 whose rebuild failed.
		z.setLiveOnly(false)
	}
}

// recordSnapshotDrop excludes heartbeats while the subscriber waits for a snapshot.
func (z *zmqSubscriber) recordSnapshotDrop(payload []byte) {
	if emptyBatch(payload) {
		return
	}
	reason := dropReasonQueueFull
	if z.coolingDown() || z.snapshotsFailed() {
		reason = dropReasonReplayCooldown
	}
	metrics.EventsDropped.WithLabelValues(z.podIdentifier, reason).Inc()
}

// rebuildReason is why a subscriber loads a snapshot.
type rebuildReason string

const (
	rebuildConnected rebuildReason = "connected"
	rebuildJoined    rebuildReason = "joined mid-stream"
	rebuildGap       rebuildReason = "gap in the event sequence"
	rebuildCursor    rebuildReason = "cursor ahead of the stream"
	rebuildRestarted rebuildReason = "publisher restarted"
	rebuildResync    rebuildReason = "resync requested"
)

// rebuild is the only way to load a snapshot. It reports whether it requested one,
// and whether that one loaded. A restart does not wait: its reset has already
// cleared the pod. Without a reset first, a failed load keeps the pod's blocks.
func (z *zmqSubscriber) rebuild(ctx context.Context, topic string, reason rebuildReason) (requested, loaded bool) {
	if reason != rebuildRestarted && !z.canAttemptReplay() {
		return false, false
	}
	// A consumer that keeps failing rebuilds the endpoint at most once per cooldown.
	if reason == rebuildResync && !z.lastResync.IsZero() && time.Since(z.lastResync) < z.replayTimers.Cooldown {
		return false, false
	}
	log.FromContext(ctx).WithName("zmq-snapshot").Info("Requesting snapshot", "reason", reason,
		"lastSeq", z.lastSeq, "lastLiveSeq", z.lastLiveSeq, "endpoint", z.endpoint)
	if reason == rebuildResync {
		return true, z.resyncConsumers(ctx, topic)
	}
	z.hasLastSeq = false
	return true, z.requestSnapshot(ctx, topic, reason == rebuildConnected)
}

// addTask hands a live received message to the pool, carrying the receive span's
// identity so processing rejoins this trace across the worker queue. The span
// starts after Recv returns so it measures handoff work rather than the idle
// wait for the next message. It reports false when the queue is full.
func (z *zmqSubscriber) addTask(ctx context.Context, topic string, seq uint64, payload []byte) bool {
	msg, span := z.newTask(ctx, topic, seq, payload, false)
	defer span.End()
	z.queueMu.Lock()
	defer z.queueMu.Unlock()
	if z.retired {
		return true
	}
	msg.subscriberMetrics = z.subscriberMetrics
	accepted := z.pool.offerLive(msg)
	if !accepted && !emptyBatch(payload) {
		metrics.EventsDropped.WithLabelValues(z.podIdentifier, dropReasonQueueFull).Inc()
		span.SetStatus(codes.Error, "event queue full")
	}
	return accepted
}

// newTask returns a message and its receive span, which the caller ends once the
// message is queued or refused.
func (z *zmqSubscriber) newTask(
	ctx context.Context, topic string, seq uint64, payload []byte, replayed bool,
) (*RawMessage, trace.Span) {
	// Spans route through the pool so a single Config.Tracing decision governs
	// every stage of the pipeline.
	_, span := z.pool.startSpan(ctx, "events_receive", consumerSpanOptions)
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
		resync:         z.resyncing,
		replayed:       replayed,
	}
	if z.resetOnLoss {
		msg.decodeFailure = &z.decodeFailure
	}
	// carried is bound inside the branch on purpose. Taking &sc directly makes
	// sc escape, so it heap-allocates on every message including the ones the
	// disabled path never traces.
	if sc := span.SpanContext(); sc.IsValid() {
		carried := sc
		msg.SpanContext = &carried
	}
	return msg, span
}

// enqueueSnapshot queues a reset and the snapshot's batches. Like
// resetForSource, it drops a pending resync.
func (z *zmqSubscriber) enqueueSnapshot(msgs []*RawMessage) {
	z.resync.Store(false)
	z.queueMu.Lock()
	defer z.queueMu.Unlock()
	if z.retired {
		return
	}
	for _, msg := range msgs {
		msg.subscriberMetrics = z.subscriberMetrics
		z.pool.AddTask(msg)
	}
}

func (z *zmqSubscriber) enqueue(msg *RawMessage) {
	z.queueMu.Lock()
	defer z.queueMu.Unlock()
	if z.retired {
		return
	}
	msg.subscriberMetrics = z.subscriberMetrics
	z.pool.AddTask(msg)
}

// invalidate discards the cursor and the inventory it describes together.
func (z *zmqSubscriber) invalidate(topic string) {
	z.resetForSource(topic)
	z.hasLastSeq = false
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
func (z *zmqSubscriber) resyncConsumers(ctx context.Context, topic string) bool {
	z.resync.Store(false)
	z.lastResync = time.Now()
	through := z.lastLiveSeq
	if z.hasLastSeq {
		through = z.lastSeq
	}
	z.resyncing, z.resyncThrough = true, through
	defer func() { z.resyncing = false }()
	loaded := z.requestSnapshot(ctx, topic, false)
	if !loaded {
		z.resync.Store(true)
	}
	return loaded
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

// canAttemptReplay reports whether a snapshot can load. One queued behind many
// events would reach the worker late.
func (z *zmqSubscriber) canAttemptReplay() bool {
	return !z.snapshotsFailed() && !z.coolingDown() && (z.shard == nil || z.shard.belowLowWatermark())
}

func (z *zmqSubscriber) coolingDown() bool {
	return !z.lastReplayFailure.IsZero() && time.Since(z.lastReplayFailure) < z.replayTimers.Cooldown
}

// snapshotsFailed reports whether the live stream's publisher answered with
// SnapshotFailed.
func (z *zmqSubscriber) snapshotsFailed() bool {
	return z.failedPublisher != nil && bytes.Equal(z.failedPublisher, z.publisherID)
}

// markSnapshotFailed holds off snapshot requests to publisherID. A stream
// whose publisher is not known yet takes this one, so a different identity
// later shows as a restart. Gaps in a stream without a known sequence are
// measured from cut, the publisher's cursor.
func (z *zmqSubscriber) markSnapshotFailed(publisherID []byte, cut int64) {
	if z.publisherID == nil {
		z.publisherID = bytes.Clone(publisherID)
	}
	z.failedPublisher = bytes.Clone(publisherID)
	if _, known := z.countedThrough(); !known && cut >= 0 {
		z.countedCursor = cut
	}
}

// countedThrough returns the sequence through which the batches of the live
// stream's publisher are accounted for, and whether there is one.
func (z *zmqSubscriber) countedThrough() (uint64, bool) {
	seq, known := uint64(0), false
	if z.countedCursor >= 0 {
		seq, known = uint64(z.countedCursor), true
	}
	if z.hasLastSeq {
		seq, known = max(seq, z.lastSeq), true
	}
	if z.hasLastLiveSeq {
		seq, known = max(seq, z.lastLiveSeq), true
	}
	return seq, known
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

// pollCursor checks the cursor of a silent publisher. A different
// publisher identity is a restart. A cursor ahead of the stream is a gap if,
// at the next poll the publisher answers, the stream is still behind it:
// batches in flight at the first poll would have arrived by then. If the
// cursor is the same at both polls, batches were lost before the publisher
// went idle, and a new snapshot fills them. If it moved and no live frame has
// reached it, pollCursor returns true for the subscriber to reconnect. A
// publisher that cannot serve a snapshot is still polled, and its gaps are
// counted without one. A poll decides nothing while a received frame waits,
// since the cursor can be ahead by that frame's batch alone.
func (z *zmqSubscriber) pollCursor(
	ctx context.Context, decoder ChunkedSnapshotDecoder, frameWaiting *atomic.Bool,
) bool {
	failed := z.snapshotsFailed()
	// A long queue holds off a snapshot but not the poll, which can show a restart.
	if time.Since(z.lastFrameAt) < z.replayTimers.CursorPoll || (!failed && z.coolingDown()) {
		return false
	}
	logger := log.FromContext(ctx).WithName("zmq-cursor").WithValues("podIdentifier", z.podIdentifier)
	state, err := z.fetchCursor(ctx, decoder)
	restarted := err == nil && z.publisherID != nil && !bytes.Equal(state.PublisherID, z.publisherID)
	if err == nil && !restarted {
		err = z.checkTopic(state.Topic)
	}
	if err != nil {
		metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "cursor").Inc()
		if !z.cursorFailing {
			logger.Error(err, "Failed to poll cursor", "snapshotEndpoint", z.snapshotEndpoint)
		}
		z.cursorFailing = true
		return false
	}
	z.cursorFailing = false
	if frameWaiting.Load() {
		return false
	}
	topic := state.Topic
	if restarted {
		logger.Info("Cursor shows a restarted publisher, rebuilding index",
			"lastSeq", z.lastSeq, "cursor", state.Cut, "endpoint", z.endpoint)
		z.resetForSource(topic)
		z.lastSeq, z.hasLastSeq, z.hasLastLiveSeq = 0, false, false
		z.publisherID = nil
		z.cursorAhead, z.countedCursor = -1, -1
		z.lastReplayFailure = time.Time{}
		z.rebuild(ctx, topic, rebuildRestarted)
		return false
	}
	if state.Status != SnapshotOK && state.Status != SnapshotBusy {
		z.markSnapshotFailed(state.PublisherID, state.Cut)
		failed = true
	}
	if !failed && state.Status != SnapshotOK {
		return false
	}
	if !failed && !z.hasLastSeq {
		// No base yet: the load on connect did not happen or failed.
		switch {
		case state.Cut < 0:
			z.cursorAhead = -1
		case z.cursorAhead < 0:
			z.cursorAhead = state.Cut
		default:
			// If the load has to wait, the next poll tries again.
			if requested, _ := z.rebuild(ctx, topic, rebuildCursor); requested {
				z.cursorAhead = -1
			}
		}
		return false
	}
	seen, known := z.lastSeq, z.hasLastSeq
	if failed {
		// No snapshot replaces the base, so each gap is measured from the last one.
		seen, known = z.countedThrough()
	}
	if !known || state.Cut < 0 || uint64(state.Cut) <= seen {
		z.cursorAhead = -1
		return false
	}
	if z.cursorAhead < 0 || uint64(z.cursorAhead) <= seen {
		z.cursorAhead = state.Cut
		return false
	}
	missed := uint64(state.Cut) - seen
	// Dropped frames leave lastSeq behind, and the sequences up to the last of
	// them are already counted.
	counted, _ := z.countedThrough()
	z.countedCursor = state.Cut
	moved := state.Cut != z.cursorAhead && uint64(state.Cut) > counted
	z.cursorAhead = -1
	if uint64(state.Cut) > counted {
		metrics.EventsSequenceGaps.WithLabelValues(z.podIdentifier).Inc()
		metrics.EventsMissed.WithLabelValues(z.podIdentifier).Add(float64(uint64(state.Cut) - counted))
	}
	if moved {
		// A snapshot loaded over this connection would fall behind again.
		logger.Info("Cursor moved while the live stream stayed silent, reconnecting",
			"lastSeq", z.lastSeq, "cursor", state.Cut, "missed", missed, "endpoint", z.endpoint)
		z.hasLastSeq = false
		return true
	}
	if failed {
		logger.Info("Cursor is ahead of the idle stream, and the publisher cannot serve a snapshot",
			"lastLiveSeq", z.lastLiveSeq, "cursor", state.Cut, "missed", missed, "endpoint", z.endpoint)
		z.hasLastSeq = false
		return false
	}
	if requested, _ := z.rebuild(ctx, topic, rebuildCursor); !requested {
		// The next poll tries again.
		z.cursorAhead = state.Cut
	}
	return false
}

// requestSnapshot queues the publisher's snapshot, event batches that rebuild
// its cache state up to a sequence cut, and resumes the stream after the cut.
// A failure starts the cooldown; a SnapshotFailed reply marks the publisher
// instead.
func (z *zmqSubscriber) requestSnapshot(ctx context.Context, topic string, onConnect bool) bool {
	logger := log.FromContext(ctx).WithName("zmq-snapshot").WithValues("podIdentifier", z.podIdentifier)
	started := time.Now()
	cut, publisherID, batches, err := z.fetchSnapshot(ctx)
	if onConnect && len(publisherID) > 0 && z.publisherID != nil && !bytes.Equal(publisherID, z.publisherID) {
		// The engine restarted while the subscriber was away; no live frame on
		// this connection has shown it.
		logger.Info("Snapshot on connect shows a restarted publisher, rebuilding index",
			"endpoint", z.endpoint)
		z.resetForSource(z.snapshotTopic)
		z.publisherID = nil
		z.hasLastLiveSeq = false
		z.cursorAhead, z.countedCursor = -1, -1
	}
	if err == nil && onConnect {
		topic = z.snapshotTopic
	}
	if err == nil && z.publisherID != nil && !bytes.Equal(publisherID, z.publisherID) {
		err = fmt.Errorf("snapshot from publisher %x while the live stream is from %x", publisherID, z.publisherID)
	}
	if err == nil && z.resyncing && cut < int64(z.resyncThrough) { //nolint:gosec // wire sequences fit int64
		err = fmt.Errorf("snapshot cut %d is behind the stream at %d", cut, z.resyncThrough)
	}
	if err == nil && z.resetOnLoss {
		// vLLM records a batch before publishing it. A snapshot taken in
		// response to a live batch must already include that sequence.
		if cut < 0 || uint64(cut) < z.lastLiveSeq {
			err = fmt.Errorf("snapshot cut %d is behind live sequence %d", cut, z.lastLiveSeq)
		} else {
			// Validate the whole reply before queuing any part of a rebuild.
			for _, batch := range batches {
				if _, _, _, err = z.pool.adapter.ParseMessage(&RawMessage{Topic: topic, Payload: batch}); err != nil {
					break
				}
			}
		}
	}
	if errors.Is(err, errSnapshotFailed) && len(publisherID) > 0 &&
		(z.publisherID == nil || bytes.Equal(publisherID, z.publisherID)) {
		z.markSnapshotFailed(publisherID, cut)
		metrics.ZMQErrors.WithLabelValues(z.podIdentifier, "snapshot").Inc()
		logger.Error(err, "Failed to load snapshot", "snapshotEndpoint", z.snapshotEndpoint)
		return false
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
		z.enqueue(&RawMessage{
			Topic: topic, Sequence: uint64(cut), SourceEndpoint: z.sourceEndpoint, //nolint:gosec // cut is at least resyncThrough
			reset: true, resync: true,
		})
		for _, batch := range batches {
			msg, span := z.newTask(ctx, topic, 0, batch, true)
			z.enqueue(msg)
			span.End()
		}
		metrics.SnapshotLoadDuration.Observe(time.Since(started).Seconds())
		logger.Info("Snapshot loaded for resync", "cut", cut, "batches", len(batches),
			"duration", time.Since(started), "snapshotEndpoint", z.snapshotEndpoint)
		return true
	}
	// The snapshot replaces events indexed before it.
	msgs := make([]*RawMessage, 0, 1+len(batches))
	msgs = append(msgs, &RawMessage{Topic: topic, SourceEndpoint: z.sourceEndpoint, reset: true})
	z.publisherID = bytes.Clone(publisherID)
	spans := make([]trace.Span, 0, len(batches))
	for _, batch := range batches {
		msg, span := z.newTask(ctx, topic, 0, batch, true)
		msgs, spans = append(msgs, msg), append(spans, span)
	}
	z.enqueueSnapshot(msgs)
	for _, span := range spans {
		span.End()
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
	// A REQ socket's Recv ignores ctx; closing the socket ends it.
	defer context.AfterFunc(ctx, func() { _ = req.Close() })()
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
		return 0, nil, nil, fmt.Errorf("snapshot unavailable")
	}
	return cut, msg.Frames[1], msg.Frames[2:], nil
}
