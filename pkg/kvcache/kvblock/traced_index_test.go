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

package kvblock_test

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

func TestNewTracedIndex(t *testing.T) {
	// Create a base in-memory index
	baseIdx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)

	// Wrap it with tracing
	tracedIdx := kvblock.NewTracedIndex(baseIdx)
	require.NotNil(t, tracedIdx)
}

func TestWithoutTracing(t *testing.T) {
	walking, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)
	_, isWalker := kvblock.Index(walking).(kvblock.KeyWalker)
	require.True(t, isWalker)
	plain := &failingIndex{}
	_, isWalker = kvblock.Index(plain).(kvblock.KeyWalker)
	require.False(t, isWalker)

	for name, base := range map[string]kvblock.Index{"key walker": walking, "plain index": plain} {
		t.Run(name, func(t *testing.T) {
			assert.Same(t, base, kvblock.WithoutTracing(kvblock.NewTracedIndex(base)))
			assert.Same(t, base, kvblock.WithoutTracing(base), "an index without the wrapper is returned as is")
		})
	}
}

func TestTracedIndexBehavior(t *testing.T) {
	ctx := context.Background()

	// Create a base in-memory index
	baseIdx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)

	// Wrap it with tracing
	tracedIdx := kvblock.NewTracedIndex(baseIdx)

	// Test Add operation
	engineKey := kvblock.BlockHash(123)
	requestKey := kvblock.BlockHash(789)
	entries := []kvblock.PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "cpu"},
	}

	err = tracedIdx.Add(ctx, []kvblock.BlockHash{engineKey}, []kvblock.BlockHash{requestKey}, entries)
	require.NoError(t, err)

	// Test Lookup operation with tracing
	result, err := tracedIdx.Lookup(ctx, []kvblock.BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
	require.NotNil(t, result)
	require.Len(t, result[requestKey], 2)

	// Test Evict operation
	err = tracedIdx.Evict(ctx, kvblock.EngineKey, []kvblock.BlockHash{engineKey}, []kvblock.PodEntry{entries[0]})
	require.NoError(t, err)

	// Verify eviction worked (pod1 should be removed, pod2 should remain)
	result, err = tracedIdx.Lookup(ctx, []kvblock.BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
	require.Len(t, result[requestKey], 1)
	require.Equal(t, "pod2", result[requestKey][0].PodIdentifier)

	// Clear forwards the tiers: pod2 holds the block on cpu only.
	require.NoError(t, tracedIdx.Clear(ctx, "pod2", "gpu"))
	result, err = tracedIdx.Lookup(ctx, []kvblock.BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
	require.Len(t, result[requestKey], 1)
	require.NoError(t, tracedIdx.Clear(ctx, "pod2", "cpu"))
	result, err = tracedIdx.Lookup(ctx, []kvblock.BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
	require.Empty(t, result[requestKey])
}

func TestTracedIndexCacheHitMetrics(t *testing.T) {
	ctx := context.Background()

	baseIdx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)

	tracedIdx := kvblock.NewTracedIndex(baseIdx)

	// Add some data
	engineKeys := []kvblock.BlockHash{kvblock.BlockHash(1)}
	requestKeys := []kvblock.BlockHash{kvblock.BlockHash(2)}
	entries := []kvblock.PodEntry{{PodIdentifier: "pod1", DeviceTier: "gpu"}}

	err = tracedIdx.Add(ctx, engineKeys, requestKeys, entries)
	require.NoError(t, err)

	// Lookup should succeed and record cache hit
	result, err := tracedIdx.Lookup(ctx, requestKeys, sets.Set[string]{})
	require.NoError(t, err)
	require.Len(t, result[requestKeys[0]], 1)

	// Lookup non-existent key should record cache miss
	nonExistentKeys := []kvblock.BlockHash{kvblock.BlockHash(999)}
	result, err = tracedIdx.Lookup(ctx, nonExistentKeys, sets.Set[string]{})
	require.NoError(t, err)
	require.Len(t, result[nonExistentKeys[0]], 0)
}

func TestTracedIndexAddAndEvictSpans(t *testing.T) {
	ctx := context.Background()
	spanRecorder := setupSpanRecorder(t)

	baseIdx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)

	tracedIdx := kvblock.NewTracedIndex(baseIdx)

	engineKey := kvblock.BlockHash(123)
	requestKey := kvblock.BlockHash(789)
	entries := []kvblock.PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "cpu"},
	}

	err = tracedIdx.Add(ctx, []kvblock.BlockHash{engineKey}, []kvblock.BlockHash{requestKey}, entries)
	require.NoError(t, err)

	err = tracedIdx.Evict(ctx, kvblock.EngineKey, []kvblock.BlockHash{engineKey}, []kvblock.PodEntry{entries[0]})
	require.NoError(t, err)

	spans := spanRecorder.Ended()
	addSpan := spanByName(t, spans, "index_add")
	addAttrs := spanAttributes(addSpan)
	require.Equal(t, int64(1), addAttrs[semconv.LLMDKVCacheIndexAddEngineKeyCountKey].AsInt64())
	require.Equal(t, int64(1), addAttrs[semconv.LLMDKVCacheIndexAddRequestKeyCountKey].AsInt64())
	require.Equal(t, int64(2), addAttrs[semconv.LLMDKVCacheIndexAddPodEntryCountKey].AsInt64())
	require.Equal(t, int64(2), addAttrs[semconv.LLMDKVCacheIndexAddDeviceTierCountKey].AsInt64())

	evictSpan := spanByName(t, spans, "index_evict")
	evictAttrs := spanAttributes(evictSpan)
	require.Equal(t, "engine", evictAttrs[semconv.LLMDKVCacheIndexEvictKeyTypeKey].AsString())
	require.Equal(t, int64(1), evictAttrs[semconv.LLMDKVCacheIndexEvictKeyCountKey].AsInt64())
	require.Equal(t, int64(1), evictAttrs[semconv.LLMDKVCacheIndexEvictPodEntryCountKey].AsInt64())
	require.Equal(t, int64(1), evictAttrs[semconv.LLMDKVCacheIndexEvictDeviceTierCountKey].AsInt64())
}

func TestTracedIndexLookupSpan(t *testing.T) {
	ctx := context.Background()
	spanRecorder := setupSpanRecorder(t)

	baseIdx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)

	tracedIdx := kvblock.NewTracedIndex(baseIdx)

	engineKey := kvblock.BlockHash(123)
	requestKey := kvblock.BlockHash(789)
	entries := []kvblock.PodEntry{
		{PodIdentifier: "pod1", DeviceTier: "gpu"},
		{PodIdentifier: "pod2", DeviceTier: "cpu"},
	}

	err = tracedIdx.Add(ctx, []kvblock.BlockHash{engineKey}, []kvblock.BlockHash{requestKey}, entries)
	require.NoError(t, err)

	result, err := tracedIdx.Lookup(ctx, []kvblock.BlockHash{requestKey}, sets.Set[string]{})
	require.NoError(t, err)
	require.Len(t, result[requestKey], 2)

	spans := spanRecorder.Ended()
	lookupSpan := spanByName(t, spans, "index_lookup")
	attrs := spanAttributes(lookupSpan)
	require.Equal(t, int64(1), attrs[semconv.LLMDKVCacheIndexLookupBlockCountKey].AsInt64())
	require.Equal(t, int64(0), attrs[semconv.LLMDKVCacheLookupPodFilterCountKey].AsInt64())
	require.Equal(t, true, attrs[semconv.LLMDKVCacheLookupCacheHitKey].AsBool())
	require.Equal(t, int64(1), attrs[semconv.LLMDKVCacheLookupBlocksFoundKey].AsInt64())
}

func TestTracedIndexLookupSpanCacheMiss(t *testing.T) {
	ctx := context.Background()
	spanRecorder := setupSpanRecorder(t)

	baseIdx, err := kvblock.NewInMemoryIndex(kvblock.DefaultInMemoryIndexConfig())
	require.NoError(t, err)

	tracedIdx := kvblock.NewTracedIndex(baseIdx)

	// Lookup a key that doesn't exist
	nonExistentKey := kvblock.BlockHash(999)
	result, err := tracedIdx.Lookup(ctx, []kvblock.BlockHash{nonExistentKey}, sets.Set[string]{})
	require.NoError(t, err)
	require.Len(t, result[nonExistentKey], 0)

	spans := spanRecorder.Ended()
	lookupSpan := spanByName(t, spans, "index_lookup")
	attrs := spanAttributes(lookupSpan)
	require.Equal(t, int64(1), attrs[semconv.LLMDKVCacheIndexLookupBlockCountKey].AsInt64())
	require.Equal(t, false, attrs[semconv.LLMDKVCacheLookupCacheHitKey].AsBool())
	require.Equal(t, int64(0), attrs[semconv.LLMDKVCacheLookupBlocksFoundKey].AsInt64())
}

func TestTracedIndexLookupSpanRecordsError(t *testing.T) {
	ctx := context.Background()
	spanRecorder := setupSpanRecorder(t)

	expectedErr := errors.New("lookup failed")
	tracedIdx := kvblock.NewTracedIndex(&failingIndex{err: expectedErr})

	_, err := tracedIdx.Lookup(ctx, []kvblock.BlockHash{1}, sets.Set[string]{})
	require.ErrorIs(t, err, expectedErr)

	spans := spanRecorder.Ended()
	lookupSpan := spanByName(t, spans, "index_lookup")
	require.Equal(t, codes.Error, lookupSpan.Status().Code)
	require.Equal(t, expectedErr.Error(), lookupSpan.Status().Description)
}

func TestTracedIndexAddAndEvictSpansRecordErrors(t *testing.T) {
	ctx := context.Background()
	spanRecorder := setupSpanRecorder(t)

	expectedErr := errors.New("index operation failed")
	tracedIdx := kvblock.NewTracedIndex(&failingIndex{err: expectedErr})

	err := tracedIdx.Add(ctx, nil, []kvblock.BlockHash{1},
		[]kvblock.PodEntry{{PodIdentifier: "pod1", DeviceTier: "gpu"}})
	require.ErrorIs(t, err, expectedErr)

	err = tracedIdx.Evict(ctx, kvblock.RequestKey, []kvblock.BlockHash{1},
		[]kvblock.PodEntry{{PodIdentifier: "pod1", DeviceTier: "gpu"}})
	require.ErrorIs(t, err, expectedErr)

	spans := spanRecorder.Ended()
	addSpan := spanByName(t, spans, "index_add")
	require.Equal(t, codes.Error, addSpan.Status().Code)
	require.Equal(t, expectedErr.Error(), addSpan.Status().Description)

	evictSpan := spanByName(t, spans, "index_evict")
	require.Equal(t, codes.Error, evictSpan.Status().Code)
	require.Equal(t, expectedErr.Error(), evictSpan.Status().Description)
}

func setupSpanRecorder(t *testing.T) *tracetest.SpanRecorder {
	t.Helper()

	spanRecorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(spanRecorder))
	previous := otel.GetTracerProvider()
	otel.SetTracerProvider(provider)

	t.Cleanup(func() {
		otel.SetTracerProvider(previous)
		require.NoError(t, provider.Shutdown(context.Background()))
	})

	return spanRecorder
}

func spanByName(t *testing.T, spans []sdktrace.ReadOnlySpan, name string) sdktrace.ReadOnlySpan {
	t.Helper()

	for _, span := range spans {
		if span.Name() == name {
			return span
		}
	}

	require.Failf(t, "missing span", "span %q not found", name)
	return nil
}

func spanAttributes(span sdktrace.ReadOnlySpan) map[attribute.Key]attribute.Value {
	attrs := make(map[attribute.Key]attribute.Value)
	for _, attr := range span.Attributes() {
		attrs[attr.Key] = attr.Value
	}
	return attrs
}

type failingIndex struct {
	err error
}

func (f *failingIndex) Lookup(
	context.Context,
	[]kvblock.BlockHash,
	sets.Set[string],
) (map[kvblock.BlockHash][]kvblock.PodEntry, error) {
	return nil, f.err
}

func (f *failingIndex) Add(context.Context, []kvblock.BlockHash, []kvblock.BlockHash, []kvblock.PodEntry, ...kvblock.EngineGeometry) error {
	return f.err
}

func (f *failingIndex) Evict(context.Context, kvblock.KeyType, []kvblock.BlockHash, []kvblock.PodEntry) error {
	return f.err
}

func (f *failingIndex) GetRequestKey(context.Context, kvblock.BlockHash) (kvblock.BlockHash, error) {
	return kvblock.EmptyBlockHash, f.err
}

func (f *failingIndex) GetRequestKeys(context.Context, []kvblock.BlockHash) ([][]kvblock.BlockHash, error) {
	return nil, f.err
}

func (f *failingIndex) Clear(context.Context, string, ...string) error {
	return f.err
}
