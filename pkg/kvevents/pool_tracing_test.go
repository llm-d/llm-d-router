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

package kvevents //nolint:testpackage // tests drive unexported processRawMessage

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// setupEventSpanRecorder installs an in-memory span recorder as the global
// tracer provider and returns it, restoring the previous provider on cleanup.
func setupEventSpanRecorder(t *testing.T) *tracetest.SpanRecorder {
	t.Helper()
	recorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	origTP := otel.GetTracerProvider()
	otel.SetTracerProvider(tp)
	t.Cleanup(func() { otel.SetTracerProvider(origTP) })
	return recorder
}

func findEventSpan(t *testing.T, recorder *tracetest.SpanRecorder, name string) sdktrace.ReadOnlySpan {
	t.Helper()
	for _, s := range recorder.Ended() {
		if s.Name() == name {
			return s
		}
	}
	t.Fatalf("no %s span recorded", name)
	return nil
}

// newTracingPool builds a pool with event tracing turned on, which is what
// every test in this file exercises. Config.Tracing is off by default.
func newTracingPool(t *testing.T) *Pool {
	t.Helper()
	return newBoundedTracingPool(t, 0)
}

func newBoundedTracingPool(t *testing.T, maxQueueDepth int) *Pool {
	t.Helper()

	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: 16,
		HashSeed:        "test",
	})
	require.NoError(t, err)

	cfg := DefaultConfig()
	cfg.Tracing = true
	cfg.MaxQueueDepth = maxQueueDepth
	pool, err := NewPool(cfg, idx, tp, nil)
	require.NoError(t, err)
	return pool
}

func eventSpanAttrs(span sdktrace.ReadOnlySpan) map[attribute.Key]attribute.Value {
	attrs := make(map[attribute.Key]attribute.Value)
	for _, kv := range span.Attributes() {
		attrs[kv.Key] = kv.Value
	}
	return attrs
}

type failingAdapter struct{}

func (a *failingAdapter) ParseMessage(*RawMessage) (string, string, EventBatch, error) {
	return "", "", EventBatch{}, errors.New("decode boom")
}

func (a *failingAdapter) ShardingKey(*RawMessage) string { return "" }

func TestProcessRawMessage_EmitsProcessAndDecodeSpans(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool := newTracingPool(t)
	pool.adapter = &sourceEndpointAdapter{}

	pool.processRawMessage(ctx, &RawMessage{
		Topic:          "kv@10.0.0.1:8000@test-model",
		Payload:        []byte{1},
		SourceEndpoint: "10.0.0.1:8003",
	})

	process := findEventSpan(t, recorder, "events_process")
	pAttrs := eventSpanAttrs(process)
	assert.Equal(t, "kv@10.0.0.1:8000@test-model", pAttrs[semconv.LLMDKVCacheEventsTopicKey].AsString())
	assert.Equal(t, int64(1), pAttrs[semconv.LLMDKVCacheEventsPayloadSizeBytesKey].AsInt64())
	assert.Equal(t, int64(1), pAttrs[semconv.LLMDKVCacheEventsEventCountKey].AsInt64())
	// The subscriber's endpoint wins over the adapter-parsed one.
	assert.Equal(t, "10.0.0.1:8003", pAttrs[semconv.LLMDKVCacheEventsPodIDKey].AsString())

	decode := findEventSpan(t, recorder, "events_decode")
	dAttrs := eventSpanAttrs(decode)
	assert.Equal(t, "test-model", dAttrs[semconv.GenAIRequestModelKey].AsString())
	// pod_id carries the effective pod and belongs on events_process alone, so
	// a query on it cannot return the pre-override value.
	assert.NotContains(t, dAttrs, semconv.LLMDKVCacheEventsPodIDKey)
	assert.NotContains(t, dAttrs, semconv.LLMDKVCacheEventsEventCountKey)

	// decode nests under process
	assert.Equal(t, process.SpanContext().SpanID(), decode.Parent().SpanID())
}

// The message carries the receive span's identity across the worker queue, so
// processing must join that trace rather than start a detached one.
func TestProcessRawMessage_ParentsToReceiveSpan(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	pool := newTracingPool(t)
	pool.adapter = &sourceEndpointAdapter{}

	recvCtx, recvSpan := otel.Tracer("test").Start(context.Background(), "events_receive")
	carried := trace.SpanContextFromContext(recvCtx)
	recvSpan.End()

	// A fresh worker context, as the real worker uses.
	pool.processRawMessage(logging.NewTestLoggerIntoContext(context.Background()), &RawMessage{
		Topic:       "kv@10.0.0.1:8000@test-model",
		Payload:     []byte{1},
		SpanContext: &carried,
	})

	process := findEventSpan(t, recorder, "events_process")
	assert.Equal(t, carried.TraceID(), process.SpanContext().TraceID())
	assert.Equal(t, carried.SpanID(), process.Parent().SpanID())
	// The handoff crosses a worker queue, not a process boundary. A remote
	// parent selects a different ParentBased sampler branch.
	assert.False(t, process.Parent().IsRemote(), "queue handoff parent must be local")
}

// Without a carried span context the pipeline still traces, just as its own root.
func TestProcessRawMessage_RootsWhenNoReceiveSpan(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool := newTracingPool(t)
	pool.adapter = &sourceEndpointAdapter{}

	pool.processRawMessage(ctx, &RawMessage{
		Topic:   "kv@10.0.0.1:8000@test-model",
		Payload: []byte{1},
	})

	process := findEventSpan(t, recorder, "events_process")
	assert.False(t, process.Parent().IsValid())
}

func TestProcessRawMessage_DecodeErrorMarksBothSpans(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool := newTracingPool(t)
	pool.adapter = &failingAdapter{}

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@bad", Payload: []byte{1}})

	decode := findEventSpan(t, recorder, "events_decode")
	assert.Equal(t, codes.Error, decode.Status().Code)
	assert.Contains(t, decode.Status().Description, "decode boom")

	process := findEventSpan(t, recorder, "events_process")
	assert.Equal(t, codes.Error, process.Status().Code)
}

// A pool built the production way must emit the decode span, otherwise the
// deployed path decodes untraced however well the span works in isolation.
func TestNewPool_EmitsDecodeSpan(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(context.Background())

	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	tokenProcessor, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: 16,
		HashSeed:        "test",
	})
	require.NoError(t, err)

	cfg := DefaultConfig()
	cfg.Tracing = true
	pool, err := NewPool(cfg, idx, tokenProcessor, &sourceEndpointAdapter{})
	require.NoError(t, err)
	pool.processRawMessage(ctx, &RawMessage{
		Topic:   "kv@10.0.0.1:8000@test-model",
		Payload: []byte{1},
	})

	// Fails the test if the decode span was not emitted.
	findEventSpan(t, recorder, "events_decode")
}

// The index write is the payoff: it must land inside the message's trace
// instead of appearing as an unattributable root span.
func TestProcessRawMessage_IndexSpansNestUnderProcess(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool := newTracingPool(t)
	pool.adapter = &sourceEndpointAdapter{}
	pool.index = kvblock.NewTracedIndex(pool.index)

	pool.processRawMessage(ctx, &RawMessage{
		Topic:   "kv@10.0.0.1:8000@test-model",
		Payload: []byte{1},
	})

	process := findEventSpan(t, recorder, "events_process")
	add := findEventSpan(t, recorder, "index_add")
	require.Equal(t, process.SpanContext().TraceID(), add.SpanContext().TraceID())
	assert.Equal(t, process.SpanContext().SpanID(), add.Parent().SpanID())
}

// Event tracing is opt-in; see Config.Tracing for why.
func TestPool_NoEventSpansUnlessConfigured(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(context.Background())

	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: 16, HashSeed: "test",
	})
	require.NoError(t, err)

	require.False(t, DefaultConfig().Tracing, "event tracing must default off")

	pool, err := NewPool(DefaultConfig(), idx, tp, &sourceEndpointAdapter{})
	require.NoError(t, err)
	z := newZMQSubscriber(pool, "pod-1", "", "tcp://x", "", "kv@", false)

	z.addTask(context.Background(), "kv@10.0.0.1:8000@test-model", 1, []byte{1})
	pool.processRawMessage(ctx, drainOne(t, pool))

	assert.Empty(t, recorder.Ended(), "no event spans when Config.Tracing is false")
}

// newIndexSpanPool builds a pool over a traced index, as the precise prefix
// cache producer does, with event tracing set to tracing.
func newIndexSpanPool(t *testing.T, tracing bool) *Pool {
	t.Helper()

	idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
		BlockSizeTokens: 16, HashSeed: "test",
	})
	require.NoError(t, err)

	cfg := DefaultConfig()
	cfg.Tracing = tracing
	pool, err := NewPool(cfg, kvblock.NewTracedIndex(idx), tp, &sourceEndpointAdapter{})
	require.NoError(t, err)
	return pool
}

// KV events arrive at many times the request rate, so the index writes they
// cause are traced only with event tracing on.
func TestPool_IndexSpansFollowEventTracing(t *testing.T) {
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	msg := func() *RawMessage {
		return &RawMessage{Topic: "kv@10.0.0.1:8000@test-model", Payload: []byte{1}}
	}

	t.Run("off", func(t *testing.T) {
		recorder := setupEventSpanRecorder(t)
		newIndexSpanPool(t, false).processRawMessage(ctx, msg())
		assert.Empty(t, recorder.Ended(), "no index spans when Config.Tracing is false")
	})

	t.Run("on", func(t *testing.T) {
		recorder := setupEventSpanRecorder(t)
		newIndexSpanPool(t, true).processRawMessage(ctx, msg())
		process := findEventSpan(t, recorder, "events_process")
		add := findEventSpan(t, recorder, "index_add")
		assert.Equal(t, process.SpanContext().SpanID(), add.Parent().SpanID())
	})
}

// A kv-events-source hands its batches to an index consumer through
// ProcessEvents, and the consumer cannot read the source's tracing setting.
func TestIndexConsumer_IndexSpansFollowCallerSpan(t *testing.T) {
	newConsumer := func(t *testing.T) *Pool {
		t.Helper()
		idx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
		require.NoError(t, err)
		tp, err := kvblock.NewChunkedTokenDatabase(&kvblock.TokenProcessorConfig{
			BlockSizeTokens: 16, HashSeed: "test",
		})
		require.NoError(t, err)
		return NewIndexConsumer(kvblock.NewTracedIndex(idx), tp)
	}
	source := EventSource{Endpoint: "10.0.0.1:8000", ModelName: "test-model"}
	batch := EventBatch{Events: []GenericEvent{
		&BlockStoredEvent{BlockHashes: []uint64{10}, Tokens: makeTokens(16)},
	}}

	t.Run("no caller span", func(t *testing.T) {
		recorder := setupEventSpanRecorder(t)
		ctx := logging.NewTestLoggerIntoContext(context.Background())
		require.NoError(t, newConsumer(t).ProcessEvents(ctx, source, batch))
		assert.Empty(t, recorder.Ended(), "no index spans without a caller span")
	})

	t.Run("caller span", func(t *testing.T) {
		recorder := setupEventSpanRecorder(t)
		ctx, parent := otel.Tracer("test").Start(logging.NewTestLoggerIntoContext(context.Background()), "events_process")
		require.NoError(t, newConsumer(t).ProcessEvents(ctx, source, batch))
		parent.End()
		add := findEventSpan(t, recorder, "index_add")
		assert.Equal(t, parent.SpanContext().SpanID(), add.Parent().SpanID())
	})
}

// The default path must not pay for spans it never records.
func TestStartSpan_DisabledPathAllocatesNothing(t *testing.T) {
	pool, err := NewPool(DefaultConfig(), nil, nil, nil)
	require.NoError(t, err)
	require.Nil(t, pool.tracer, "event tracing must default off")

	ctx := context.Background()
	ctxPreserved := true
	allocs := testing.AllocsPerRun(1000, func() {
		spanCtx, span := pool.startSpan(ctx, "events_process", consumerSpanOptions)
		span.End()
		if spanCtx != ctx {
			ctxPreserved = false
		}
	})

	assert.True(t, ctxPreserved, "disabled path must return ctx untouched")
	assert.Zero(t, allocs, "disabled path must not allocate")
}

// BenchmarkPipelineSpans_Disabled measures the per-message span cost carried by
// the default configuration: one receive, one process, one decode.
func BenchmarkPipelineSpans_Disabled(b *testing.B) {
	pool, err := NewPool(DefaultConfig(), nil, nil, nil)
	require.NoError(b, err)
	ctx := context.Background()

	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_, receive := pool.startSpan(ctx, "events_receive", consumerSpanOptions)
		_ = receive.SpanContext()
		receive.End()

		processCtx, process := pool.startSpan(ctx, "events_process", consumerSpanOptions)
		_, decode := pool.startSpan(processCtx, "events_decode", internalSpanOptions)
		decode.End()
		process.End()
	}
}

// The lag the metric records is also on the span, so a trace shows how stale
// the blocks this batch added were by the time the index held them.
func TestProcessRawMessage_ApplyLagAttribute(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool := newTracingPool(t)
	adapter := &timestampAdapter{timestamp: float64(time.Now().Add(-3*time.Second).UnixNano()) / 1e9}
	pool.adapter = adapter

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model"})

	attrs := eventSpanAttrs(findEventSpan(t, recorder, "events_process"))
	assert.InDelta(t, 3.0, attrs[semconv.LLMDKVCacheEventsApplyLagSecondsKey].AsFloat64(), 1.0)
}

// A batch the engine stamped from a clock ahead of this host has no lag to
// report, and a zero would claim the index was current.
func TestProcessRawMessage_ApplyLagAttributeSkippedOnClockSkew(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool := newTracingPool(t)
	pool.adapter = &timestampAdapter{timestamp: float64(time.Now().Add(time.Hour).UnixNano()) / 1e9}

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model"})

	attrs := eventSpanAttrs(findEventSpan(t, recorder, "events_process"))
	assert.NotContains(t, attrs, semconv.LLMDKVCacheEventsApplyLagSecondsKey)
}

// A batch without an engine timestamp carries no lag at all.
func TestProcessRawMessage_ApplyLagAttributeAbsentWithoutTimestamp(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool := newTracingPool(t)
	pool.adapter = &timestampAdapter{}

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model"})

	attrs := eventSpanAttrs(findEventSpan(t, recorder, "events_process"))
	assert.NotContains(t, attrs, semconv.LLMDKVCacheEventsApplyLagSecondsKey)
}

// A consumer records freshness for its own index, and the span that applied
// the batch belongs to the subscribing pool, so the link comes from the
// caller's span rather than one the consumer opens.
func TestIndexConsumer_LinksCallerSpan(t *testing.T) {
	// The recorder installs a sampling provider, and only a sampled span can
	// be linked to.
	setupEventSpanRecorder(t)
	ctx, caller := otel.Tracer("test").Start(
		logging.NewTestLoggerIntoContext(context.Background()), "events_process")
	_, idx, tp := newTestPool(t, 16)
	consumer := NewIndexConsumer(idx, tp)

	freshness := kvcache.NewEventFreshness(0)
	consumer.SetEventFreshness(freshness)

	source := EventSource{Endpoint: "pod-a", ModelName: "test-model"}
	batch := EventBatch{
		Timestamp: float64(time.Now().Add(-time.Second).UnixNano()) / 1e9,
		Events:    []GenericEvent{&BlockStoredEvent{BlockHashes: []uint64{10}, Tokens: makeTokens(16)}},
	}
	require.NoError(t, consumer.ProcessEvents(ctx, source, batch))
	caller.End()

	obs := freshness.Observe(sets.New("pod-a"))
	assert.Equal(t, 1, obs.Known)
	require.Len(t, obs.Links, 1)
	assert.Equal(t, caller.SpanContext().SpanID(), obs.Links[0].SpanContext.SpanID())
}

// Scoring links to the span that applied the batch, so the pool records the
// span context it was processed under.
func TestProcessRawMessage_RecordsFreshnessSpanContext(t *testing.T) {
	recorder := setupEventSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(context.Background())
	pool := newTracingPool(t)
	pool.adapter = &timestampAdapter{timestamp: float64(time.Now().Add(-time.Second).UnixNano()) / 1e9}

	freshness := kvcache.NewEventFreshness(0)
	pool.SetEventFreshness(freshness)

	pool.processRawMessage(ctx, &RawMessage{Topic: "kv@pod-a@test-model"})

	process := findEventSpan(t, recorder, "events_process")
	obs := freshness.Observe(sets.New("pod-a"))
	assert.Equal(t, 1, obs.Known)
	require.Len(t, obs.Links, 1)
	assert.Equal(t, process.SpanContext().SpanID(), obs.Links[0].SpanContext.SpanID())
}
