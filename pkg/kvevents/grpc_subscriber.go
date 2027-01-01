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

package kvevents

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"sync"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/backoff"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

const maxGRPCEventBytes = 16 << 20

func validateTransport(cfg *Config) error {
	switch cfg.Transport {
	case "", "zmq":
		return nil
	case TransportGRPC:
		if engineTypeOrDefault(cfg.EngineType) != EngineTypeVLLM {
			return fmt.Errorf("KV event transport %q requires the vllm engine", cfg.Transport)
		}
		if !cfg.DiscoverPods || cfg.PodDiscoveryConfig == nil || cfg.ZMQEndpoint != "" {
			return fmt.Errorf("KV event transport %q requires per-endpoint discovery without zmqEndpoint", cfg.Transport)
		}
		if pd := cfg.PodDiscoveryConfig; pd.GrpcBasePort != 0 || pd.SnapshotSocketPort > 0 {
			return fmt.Errorf("KV event transport %q does not use grpcBasePort or snapshotSocketPort", cfg.Transport)
		}
		if cfg.EventRecordingPath != "" {
			return fmt.Errorf("KV event transport %q does not support eventRecordingPath", cfg.Transport)
		}
		return nil
	default:
		return fmt.Errorf("unsupported KV event transport %q", cfg.Transport)
	}
}

// DiscoverGRPCSource resolves the wire rank and model on the serving connection.
type DiscoverGRPCSource func(context.Context, grpc.ClientConnInterface) (rank uint32, model string, err error)

type grpcBatchDecoder interface {
	ParseGRPCResponse(*vllmpb.SubscribeKvEventsResponse) (uint64, EventBatch, error)
}

type grpcTask struct {
	ctx       context.Context
	batch     EventBatch
	modelName string
	done      chan struct{}
}

type grpcSubscriber struct {
	pool     *Pool
	decoder  grpcBatchDecoder
	discover DiscoverGRPCSource
	key      string
	source   string
	address  string
	metrics  *metrics.SubscriberMetrics
	queueMu  sync.Mutex
	retired  bool

	// Discovery and sequence state belong to the receive loop.
	rank       uint32
	model      string
	discovered bool
	last       uint64
	hasLast    bool
	// layouts maps each group to the cache kind its stores last declared.
	layouts map[int]KVCacheSpecKind

	// A new stream starts with live events, so an equal first sequence is a rewind.
	firstOnStream bool
}

func (s *grpcSubscriber) run(ctx context.Context) {
	logger := log.FromContext(ctx).WithValues("endpoint", s.address, "subscriber", s.key)
	const minRetry = 200 * time.Millisecond
	const maxRetry = 5 * time.Second
	conn, err := grpc.NewClient(s.address, grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDisableRetry(), // The receive loop owns stream reconnection.
		// Streams fail without dialing during backoff, and missed events are not replayed.
		grpc.WithConnectParams(grpc.ConnectParams{
			Backoff:           backoff.Config{BaseDelay: minRetry, Multiplier: 1.6, Jitter: 0.2, MaxDelay: maxRetry},
			MinConnectTimeout: 20 * time.Second,
		}))
	if err != nil {
		logger.Error(err, "Failed to create KV event serving connection")
		return
	}
	defer func() { _ = conn.Close() }()

	delay := minRetry
	for ctx.Err() == nil {
		delivered, err := s.receive(ctx, conn)
		if ctx.Err() != nil {
			return
		}
		logger.Error(err, "KV event stream ended")
		if delivered {
			delay = minRetry
		}
		switch status.Code(err) {
		case codes.Unimplemented, codes.PermissionDenied, codes.Unauthenticated:
			delay = maxRetry
		case codes.ResourceExhausted:
			s.metrics.RecordEventDropped("resource_exhausted")
		}
		select {
		case <-ctx.Done():
			return
		case <-time.After(delay):
			metrics.SubscriberReconnections.WithLabelValues(s.key).Inc()
			delay = min(2*delay, maxRetry)
		}
	}
}

func (s *grpcSubscriber) receive(ctx context.Context, conn *grpc.ClientConn) (bool, error) {
	rank, model, err := s.discover(ctx, conn)
	if err != nil {
		return false, fmt.Errorf("discover KV event source: %w", err)
	}
	if s.discovered && (rank != s.rank || model != s.model) {
		// The old stream has stopped. Clear its state before opening the new one.
		if !s.queue(ctx, &RawMessage{reset: true, resetGeometry: true}, EventBatch{}) {
			return false, ctx.Err()
		}
		s.last, s.hasLast = 0, false
		s.layouts = nil
	}
	s.rank, s.model, s.discovered = rank, model, true

	streamCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	stream, err := vllmpb.NewKvEventsClient(conn).SubscribeKvEvents(streamCtx,
		&vllmpb.SubscribeKvEventsRequest{DataParallelRank: rank}, grpc.MaxCallRecvMsgSize(maxGRPCEventBytes))
	if err != nil {
		return false, err
	}

	delivered, loggedRejection := false, false
	s.firstOnStream = true
	// Only the first rejection of a stream is logged; the metric counts all.
	reject := func(response *vllmpb.SubscribeKvEventsResponse, err error) {
		s.metrics.RecordEventDropped("decode_error")
		if !loggedRejection {
			loggedRejection = true
			log.FromContext(ctx).Error(err, "Rejected KV event batch",
				"endpoint", s.source, "sequence", response.GetBatch().GetSequenceNumber())
		}
	}
	for ctx.Err() == nil {
		response, err := stream.Recv()
		if err != nil {
			return delivered, err
		}
		metrics.MessagesReceived.WithLabelValues(s.key).Inc()
		seq, batch, err := s.decoder.ParseGRPCResponse(response)
		if err == nil && (math.IsNaN(batch.Timestamp) || math.IsInf(batch.Timestamp, 0)) {
			err = errors.New("batch timestamp is not finite")
		}
		if err != nil {
			reject(response, err)
			continue
		}
		if batch.DataParallelRank != nil && int64(*batch.DataParallelRank) != int64(rank) {
			s.metrics.RecordEventDropped("rank_mismatch")
			continue
		}
		// A duplicate on the same stream must not replace a learned layout.
		if s.hasLast && !s.firstOnStream && seq == s.last {
			continue
		}
		layouts, ok := s.checkLayouts(batch)
		if !ok {
			reject(response, errors.New("token_ids do not match block_size and block_hashes"))
			continue
		}
		if !s.deliver(ctx, seq, batch) {
			break
		}
		s.layouts = layouts
		delivered = true
	}
	return delivered, ctx.Err()
}

// checkLayouts applies the dense cardinality rule to group stores that omit a
// kind declared earlier. It returns the layouts to keep if the batch is accepted.
func (s *grpcSubscriber) checkLayouts(batch EventBatch) (map[int]KVCacheSpecKind, bool) {
	layouts := maps.Clone(s.layouts)
	if layouts == nil {
		layouts = map[int]KVCacheSpecKind{}
	}
	for _, event := range batch.Events {
		store, ok := event.(*BlockStoredEvent)
		if !ok || store.GroupIdx == nil {
			continue
		}
		if store.KVCacheSpecKind != "" {
			layouts[*store.GroupIdx] = store.KVCacheSpecKind
			continue
		}
		kind := layouts[*store.GroupIdx]
		if kind != "" && !kind.MayOmitBlockHashes() &&
			len(store.Tokens) > 0 && len(store.Tokens)/store.BlockSize != len(store.BlockHashes) {
			return nil, false
		}
	}
	return layouts, true
}

func (s *grpcSubscriber) deliver(ctx context.Context, seq uint64, batch EventBatch) bool {
	if s.hasLast {
		switch {
		case seq <= s.last:
			log.FromContext(ctx).Info("KV event sequence reset", "endpoint", s.source, "previous", s.last, "current", seq)
			if !s.queue(ctx, &RawMessage{reset: true}, EventBatch{}) {
				return false
			}
		case seq-s.last > 1:
			missed := seq - s.last - 1
			metrics.EventsSequenceGaps.WithLabelValues(s.key).Inc()
			metrics.EventsMissed.WithLabelValues(s.key).Add(float64(missed))
			// There is no snapshot RPC to recover the missed events.
			log.FromContext(ctx).Info("KV event stream sequence gap", "endpoint", s.source, "missed", missed)
		}
	}
	if !s.queue(ctx, &RawMessage{Sequence: seq}, batch) {
		return false
	}
	s.last, s.hasLast = seq, true
	s.firstOnStream = false
	return true
}

// Wait for the worker before reading again. This bounds in-flight work to a
// single batch per subscriber without changing the ZMQ queue policy.
func (s *grpcSubscriber) queue(ctx context.Context, msg *RawMessage, batch EventBatch) bool {
	s.queueMu.Lock()
	if s.retired || ctx.Err() != nil {
		s.queueMu.Unlock()
		return false
	}
	task := &grpcTask{ctx: ctx, batch: batch, modelName: s.model, done: make(chan struct{})}
	msg.grpc = task
	msg.SourceEndpoint = s.source
	msg.PodIdentifier = s.key
	msg.subscriberMetrics = s.metrics
	s.pool.dispatch(msg)
	s.queueMu.Unlock()

	select {
	case <-ctx.Done():
		return false
	case <-task.done:
		return ctx.Err() == nil
	}
}

func (s *grpcSubscriber) retire(resetSource bool) {
	s.queueMu.Lock()
	defer s.queueMu.Unlock()
	s.retired = true
	if resetSource {
		s.pool.dispatch(&RawMessage{SourceEndpoint: s.source, reset: true, retire: true})
	}
}
