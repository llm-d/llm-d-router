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

// Package loadsnapshot implements load-snapshot-source, a DataLayer plugin that
// subscribes to per-endpoint ZMQ PUB load-snapshot streams (such as SGLang's
// --load-publish-endpoint LoadStat socket) and exposes the latest frame on each
// endpoint through a lock-free DynamicAttribute under LoadSnapshotDataKey.
package loadsnapshot

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"net"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-zeromq/zmq4"
	"k8s.io/apimachinery/pkg/labels"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrloadsnapshot "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/loadsnapshot"
	sourcenotifications "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/notifications"
)

var (
	_ fwkplugin.Plugin         = (*Source)(nil)
	_ fwkplugin.ProducerPlugin = (*Source)(nil)
	_ fwkplugin.StateDumper    = (*Source)(nil)
	_ fwkdl.EndpointExtractor  = (*Source)(nil)
	_ fwkdl.Registrant         = (*Source)(nil)
)

// Source follows endpoint lifecycle events from endpoint-notification-source,
// attaches a lock-free DynamicAttribute to each matching endpoint once on
// EventAddOrUpdate, and maintains one per-endpoint ZMQ SUB goroutine that
// swaps an immutable *LoadSnapshot pointer on every received frame.
type Source struct {
	typedName           fwkplugin.TypedName
	parentCtx           context.Context
	cfg                 resolvedConfig
	loadSnapshotDataKey fwkplugin.DataKey
	slot                *fwkdl.Slot[*fwkdl.DynamicAttribute]
	metrics             boundMetrics
	nowFn               func() time.Time

	mu   sync.Mutex
	subs map[k8stypes.NamespacedName]*endpointSub
	wg   sync.WaitGroup
}

type endpointSub struct {
	endpoint     fwkdl.Endpoint // immutable after construction
	rankIndex    int
	workerHost   string
	zmqPort      int64 // immutable after construction; validated in [1, 65535]
	cancel       context.CancelFunc
	lastObserved time.Time // owned exclusively by this endpoint's subscriber goroutine
	retired      atomic.Bool
	latest       atomic.Pointer[attrloadsnapshot.LoadSnapshot]
	framesCount  atomic.Int64
}

// Factory constructs a load-snapshot-source plugin instance.
func Factory(name string, rawParameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	if handle == nil {
		return nil, errors.New("plugin handle is required")
	}
	ctx := handle.Context()
	if ctx == nil {
		ctx = context.Background()
	}

	var cfg Config
	if rawParameters != nil {
		if err := rawParameters.Decode(&cfg); err != nil {
			return nil, fmt.Errorf("failed to parse parameters for plugin %q: %w", name, err)
		}
	}

	src, err := NewSource(ctx, name, cfg)
	if err != nil {
		return nil, fmt.Errorf("invalid parameters for plugin %q: %w", name, err)
	}
	if err := registerMetrics(handle.Metrics()); err != nil {
		return nil, err
	}
	return src, nil
}

// NewSource initializes a Source bound to ctx.
func NewSource(ctx context.Context, name string, cfg Config) (*Source, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	resolved, err := cfg.resolve()
	if err != nil {
		return nil, err
	}
	if name == "" {
		name = attrloadsnapshot.LoadSnapshotSourceType
	}

	dataKey := attrloadsnapshot.LoadSnapshotDataKey.WithNonEmptyProducerName(name)
	return &Source{
		typedName:           fwkplugin.TypedName{Type: attrloadsnapshot.LoadSnapshotSourceType, Name: name},
		parentCtx:           ctx,
		cfg:                 resolved,
		loadSnapshotDataKey: dataKey,
		slot:                fwkdl.NewSlot[*fwkdl.DynamicAttribute](dataKey),
		metrics:             newBoundMetrics(name),
		nowFn:               time.Now,
		subs:                make(map[k8stypes.NamespacedName]*endpointSub),
	}, nil
}

// TypedName implements fwkplugin.Plugin.
func (s *Source) TypedName() fwkplugin.TypedName { return s.typedName }

// Produces declares the LoadSnapshot attribute attached to matching endpoints.
func (s *Source) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{
		s.loadSnapshotDataKey: attrloadsnapshot.LoadSnapshot{},
	}
}

// RegisterDependencies registers this source as an extractor of
// endpoint-notification-source so it receives endpoint lifecycle events
// without requiring an explicit dataLayer.sources entry.
func (s *Source) RegisterDependencies(r fwkdl.Registrar) error {
	return r.Register(fwkdl.PendingRegistration{
		Owner:      s.TypedName(),
		SourceType: sourcenotifications.EndpointNotificationSourceType,
		Extractor:  s,
		DefaultSource: sourcenotifications.NewEndpointDataSource(
			sourcenotifications.EndpointNotificationSourceType,
			sourcenotifications.EndpointNotificationSourceType,
		),
	})
}

// Extract manages per-endpoint ZMQ subscribers and DynamicAttribute bindings.
// On EventAddOrUpdate it attaches a DynamicAttribute once per endpoint target
// and starts a subscriber goroutine; on EventDelete it verifies endpoint
// pointer identity before cancelling the subscriber so a delayed delete cannot
// tear down a recreated endpoint carrying the same ID.
func (s *Source) Extract(ctx context.Context, event fwkdl.EndpointEvent) error {
	if event.Endpoint == nil || event.Endpoint.GetMetadata() == nil {
		return nil
	}
	md := event.Endpoint.GetMetadata()
	id := md.ID

	switch event.Type {
	case fwkdl.EventAddOrUpdate:
		if s.parentCtx.Err() != nil {
			return nil
		}
		if !s.cfg.selector.Matches(labels.Set(md.Labels)) {
			s.removeSubscriber(id, nil)
			return nil
		}

		workerHost := resolveEndpointHost(md)
		if workerHost == "" {
			s.removeSubscriber(id, nil)
			return nil
		}
		rankIndex := md.GetRankIndex()
		zmqPort := s.cfg.socketPort + rankIndex
		if zmqPort <= 0 || zmqPort > 65535 {
			s.removeSubscriber(id, nil)
			s.metrics.reconnDialErr.Inc()
			log.FromContext(ctx).WithName(attrloadsnapshot.LoadSnapshotSourceType).Info(
				"Skipping load-snapshot subscriber with out-of-range ZMQ port",
				"endpoint", id.String(), "socketPort", s.cfg.socketPort, "rankIndex", rankIndex)
			return nil
		}

		s.mu.Lock()
		if s.parentCtx.Err() != nil {
			s.mu.Unlock()
			return nil
		}
		cur, exists := s.subs[id]
		if exists &&
			cur.endpoint == event.Endpoint &&
			cur.workerHost == workerHost &&
			cur.rankIndex == rankIndex {
			s.mu.Unlock()
			return nil
		}
		if exists {
			cur.retired.Store(true)
			cur.latest.Store(nil)
			cur.cancel()
		}

		subCtx, cancel := context.WithCancel(s.parentCtx)
		sub := &endpointSub{
			endpoint:   event.Endpoint,
			rankIndex:  rankIndex,
			workerHost: workerHost,
			zmqPort:    int64(zmqPort),
			cancel:     cancel,
		}
		s.subs[id] = sub
		// Attach DynamicAttribute under s.mu so concurrent EventAddOrUpdate
		// calls cannot overwrite a newer subscriber's binding with a canceled one.
		s.slot.Put(
			event.Endpoint.GetAttributes(),
			&fwkdl.DynamicAttribute{
				Get: func() fwkdl.Cloneable {
					if sub.retired.Load() {
						return nil
					}
					snap := sub.latest.Load()
					if snap == nil {
						return nil
					}
					return snap
				},
			},
		)
		s.wg.Add(1)
		s.mu.Unlock()

		s.metrics.activeSubscribers.Inc()
		go func() {
			defer s.wg.Done()
			defer s.metrics.activeSubscribers.Dec()
			s.runSubscriber(subCtx, id, sub)
		}()

	case fwkdl.EventDelete:
		s.removeSubscriber(id, event.Endpoint)
	}
	return nil
}

func (s *Source) removeSubscriber(id k8stypes.NamespacedName, expected fwkdl.Endpoint) {
	s.mu.Lock()
	cur, exists := s.subs[id]
	if !exists || (expected != nil && cur.endpoint != expected) {
		s.mu.Unlock()
		return
	}
	delete(s.subs, id)
	s.mu.Unlock()

	cur.retired.Store(true)
	cur.latest.Store(nil)
	cur.cancel()
}

// resolveEndpointHost extracts the worker host IP from EndpointMetadata.Address
// (never MetricsHost, which may point to an independent metrics sidecar).
func resolveEndpointHost(md *fwkdl.EndpointMetadata) string {
	if md == nil {
		return ""
	}
	addr := strings.TrimSpace(md.Address)
	if addr == "" {
		return ""
	}
	if h, _, err := net.SplitHostPort(addr); err == nil {
		return h
	}
	return strings.TrimPrefix(strings.TrimSuffix(addr, "]"), "[")
}

func (s *Source) runSubscriber(ctx context.Context, id k8stypes.NamespacedName, sub *endpointSub) {
	backoff := s.cfg.reconnectMin

	topic := s.cfg.topic
	if topic == "" {
		topic = DefaultSGLangLoadTopic
	}
	zmqAddr := "tcp://" + net.JoinHostPort(sub.workerHost, strconv.FormatInt(sub.zmqPort, 10))

	for {
		if ctx.Err() != nil {
			return
		}

		receivedValid := s.subscribeOnce(ctx, id, zmqAddr, topic, sub)
		if ctx.Err() != nil {
			return
		}
		if receivedValid {
			backoff = s.cfg.reconnectMin
		}
		if !sleepWithJitter(ctx, backoff) {
			return
		}
		backoff = nextBackoff(backoff, s.cfg.reconnectMax)
	}
}

// latestFrameMailbox provides O(1) bounded-memory drain-to-latest coalescing
// between the ZMQ Recv goroutine and the decode/publish loop so router GC
// pauses or high publish rates never accumulate stale telemetry frames.
// ZMQ_CONFLATE cannot be used because it breaks 3-frame multipart messages
// (and go-zeromq/zmq4 does not implement ZMQ_CONFLATE).
type latestFrameMailbox struct {
	mu       sync.Mutex
	latest   [][]byte
	hasFrame bool
	ready    chan struct{}
	closed   bool
	closeErr error
}

func newLatestFrameMailbox() *latestFrameMailbox {
	return &latestFrameMailbox{
		ready: make(chan struct{}, 1),
	}
}

func (m *latestFrameMailbox) push(frames [][]byte) (conflated bool) {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return false
	}
	conflated = m.hasFrame
	m.latest = frames
	m.hasFrame = true
	m.mu.Unlock()
	select {
	case m.ready <- struct{}{}:
	default:
	}
	return conflated
}

func (m *latestFrameMailbox) closeWithErr(err error) {
	m.mu.Lock()
	if !m.closed {
		m.closed = true
		m.closeErr = err
	}
	m.mu.Unlock()
	select {
	case m.ready <- struct{}{}:
	default:
	}
}

func (m *latestFrameMailbox) pop() (frames [][]byte, ok bool, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.hasFrame {
		f := m.latest
		m.latest = nil
		m.hasFrame = false
		return f, true, nil
	}
	if m.closed {
		return nil, false, m.closeErr
	}
	return nil, false, nil
}

// subscribeOnce dials a single ZMQ SUB socket (without zmq4's built-in
// auto-reconnect or inner dial retries, leaving backoff to runSubscriber),
// drains frames through a single-slot conflating mailbox, and forces a
// reconnect when no frame arrives within idleTimeout (recovering half-open TCP
// connections). It returns true only if at least one valid snapshot was published.
func (s *Source) subscribeOnce(ctx context.Context, id k8stypes.NamespacedName, zmqAddr, topic string, sub *endpointSub) bool {
	logger := log.FromContext(ctx).WithName(attrloadsnapshot.LoadSnapshotSourceType).WithValues("endpoint", id.String(), "topic", topic)
	connCtx, connCancel := context.WithCancel(ctx)
	sock := zmq4.NewSub(
		connCtx,
		zmq4.WithDialerTimeout(s.cfg.dialTimeout),
		zmq4.WithDialerMaxRetries(0),
	)
	var readerDone chan struct{}
	defer func() {
		connCancel()
		_ = sock.Close()
		if readerDone != nil {
			<-readerDone
		}
	}()

	if err := sock.Dial(zmqAddr); err != nil {
		if ctx.Err() == nil {
			s.metrics.reconnDialErr.Inc()
			logger.V(logutil.DEBUG).Info("Failed to dial ZMQ load-snapshot socket", "error", err)
		}
		return false
	}
	if err := sock.SetOption(zmq4.OptionSubscribe, topic); err != nil {
		if ctx.Err() == nil {
			s.metrics.reconnDialErr.Inc()
			logger.V(logutil.DEBUG).Info("Failed to subscribe ZMQ topic", "error", err)
		}
		return false
	}

	mailbox := newLatestFrameMailbox()
	readerDone = make(chan struct{})
	go func() {
		defer close(readerDone)
		for {
			msg, err := sock.Recv()
			if err != nil {
				mailbox.closeWithErr(err)
				return
			}
			if mailbox.push(msg.Frames) {
				s.metrics.dropConflated.Inc()
			}
		}
	}()

	idleTimeout := s.cfg.idleTimeout
	idleTimer := time.NewTimer(idleTimeout)
	defer idleTimer.Stop()

	var (
		receivedValid bool
		hasLastSeq    bool
		lastSeq       uint64
	)

	for {
		frames, ok, recvErr := mailbox.pop()
		if !ok {
			if recvErr != nil {
				if ctx.Err() == nil {
					s.metrics.reconnRecvErr.Inc()
					logger.V(logutil.DEBUG).Info("ZMQ load-snapshot recv ended", "error", recvErr)
				}
				return receivedValid
			}
			select {
			case <-ctx.Done():
				return receivedValid
			case <-mailbox.ready:
				continue
			case <-idleTimer.C:
				if ctx.Err() == nil {
					s.metrics.reconnIdleTimeout.Inc()
					logger.V(logutil.DEBUG).Info("ZMQ load-snapshot connection idle timeout, reconnecting", "idleTimeout", idleTimeout)
				}
				return receivedValid
			}
		}

		idleTimer.Reset(idleTimeout)

		now := s.nowFn()
		if !sub.lastObserved.IsZero() && !now.After(sub.lastObserved) {
			now = sub.lastObserved.Add(time.Nanosecond)
		}

		snap, err := decodeSGLangLoadStat(frames, now, s.cfg.stalenessTTL)
		if err != nil {
			s.metrics.dropDecodeError.Inc()
			logger.V(logutil.DEBUG).Info("Dropped malformed load-snapshot frame", "error", err)
			continue
		}

		// Over a single TCP ZMQ PUB->SUB stream, frames arrive in publisher
		// FIFO order. Drop exact duplicate sequences; accept any strictly lower
		// sequence as a publisher restart reset so slow-joiner loss of seq 0/1
		// cannot stall updates.
		if hasLastSeq && snap.Sequence == lastSeq {
			s.metrics.dropDuplicateSeq.Inc()
			continue
		}

		hasLastSeq = true
		lastSeq = snap.Sequence
		sub.lastObserved = now
		receivedValid = true

		sub.latest.Store(snap)
		sub.framesCount.Add(1)
		s.metrics.framesReceived.Inc()
	}
}

func nextBackoff(cur, maxDelay time.Duration) time.Duration {
	next := cur * 2
	if next > maxDelay {
		return maxDelay
	}
	return next
}

func sleepWithJitter(ctx context.Context, base time.Duration) bool {
	// Add +/-20% jitter so reconnect storms desynchronize across endpoints.
	jitterSpan := base / 5
	delay := base
	if jitterSpan > 0 {
		//#nosec G404 -- reconnect backoff jitter is not security-sensitive
		offset := time.Duration(rand.Int64N(int64(2*jitterSpan+1))) - jitterSpan
		delay = max(time.Millisecond, base+offset)
	}
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

type sourceDebugState struct {
	SocketPort     int                     `json:"socketPort"`
	StalenessTTLMs int64                   `json:"stalenessTTLMs"`
	Endpoints      []endpointSubDebugState `json:"endpoints"`
	TotalEndpoints int                     `json:"totalEndpoints"`
	MaxEndpoints   int                     `json:"maxEndpoints"`
	Truncated      bool                    `json:"truncated"`
}

type endpointSubDebugState struct {
	Endpoint      string `json:"endpoint"`
	ZMQPort       int64  `json:"zmqPort,omitempty"`
	FramesCount   int64  `json:"framesCount"`
	LastSequence  uint64 `json:"lastSequence,omitempty"`
	Fresh         bool   `json:"fresh"`
	RunningReqs   int64  `json:"runningReqs,omitempty"`
	WaitingReqs   int64  `json:"waitingReqs,omitempty"`
	WaitingTokens int64  `json:"waitingUncachedTokens,omitempty"`
}

// DumpState implements fwkplugin.StateDumper for /debug/plugins/state.
// Per plugin.StateDumper conventions, raw endpoint IP addresses are omitted.
func (s *Source) DumpState() (json.RawMessage, error) {
	now := s.nowFn()

	s.mu.Lock()
	entries := make([]endpointSubDebugState, 0, len(s.subs))
	for id, sub := range s.subs {
		entry := endpointSubDebugState{
			Endpoint:    id.String(),
			ZMQPort:     sub.zmqPort,
			FramesCount: sub.framesCount.Load(),
		}
		if snap := sub.latest.Load(); snap != nil {
			entry.LastSequence = snap.Sequence
			entry.Fresh = snap.FreshAt(now)
			entry.RunningReqs = snap.RunningReqs
			entry.WaitingReqs = snap.WaitingReqs
			entry.WaitingTokens = snap.WaitingUncachedTokens
		}
		entries = append(entries, entry)
	}
	s.mu.Unlock()

	total := len(entries)
	slices.SortFunc(entries, func(a, b endpointSubDebugState) int {
		return cmp.Compare(a.Endpoint, b.Endpoint)
	})
	truncated := false
	if len(entries) > fwkplugin.MaxDebugDumpEndpoints {
		entries = entries[:fwkplugin.MaxDebugDumpEndpoints]
		truncated = true
	}

	return json.Marshal(sourceDebugState{
		SocketPort:     s.cfg.socketPort,
		StalenessTTLMs: s.cfg.stalenessTTL.Milliseconds(),
		Endpoints:      entries,
		TotalEndpoints: total,
		MaxEndpoints:   fwkplugin.MaxDebugDumpEndpoints,
		Truncated:      truncated,
	})
}
