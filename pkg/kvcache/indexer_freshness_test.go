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

package kvcache_test

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

func endedSpan(t *testing.T, recorder *tracetest.SpanRecorder, name string) sdktrace.ReadOnlySpan {
	t.Helper()
	for _, span := range recorder.Ended() {
		if span.Name() == name {
			return span
		}
	}
	require.Failf(t, "span not recorded", "no ended span named %q", name)
	return nil
}

// eventProcessSpanContext stands in for the events_process span the KV event
// pipeline records against a pod.
func eventProcessSpanContext(t *testing.T, spanByte byte) trace.SpanContext {
	t.Helper()
	var traceID trace.TraceID
	var spanID trace.SpanID
	traceID[15] = 0x2a
	spanID[7] = spanByte
	return trace.NewSpanContext(trace.SpanContextConfig{
		TraceID:    traceID,
		SpanID:     spanID,
		TraceFlags: trace.FlagsSampled,
	})
}

// The stalest candidate bounds how far behind the index could have been, so
// the matcher reports it for the set it was asked to match.
func TestMatchBlockKeysReportsCandidateFreshness(t *testing.T) {
	recorder := setupSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	indexer := newTestIndexer(t, &mockTokenProcessor{})
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
	})

	now := time.Now()
	indexer.EventFreshness().Record(testPodA, now.Add(-2*time.Second), trace.SpanContext{})
	indexer.EventFreshness().Record(testPodB, now.Add(-30*time.Second), trace.SpanContext{})

	_, err := indexer.MatchBlockKeys(ctx, u64ToBlockKeys([]uint64{10}), sets.New(testPodA, testPodB))
	require.NoError(t, err)

	attrs := spanAttributes(t, recorder, "match_block_keys")
	// pod-b is the stalest candidate even though it matched nothing.
	assert.InDelta(t, 30.0, attrs[semconv.LLMDKVCacheIndexFreshnessMaxAgeSecondsKey].AsFloat64(), 1.0)
}

// An empty filter asks the matcher to consider every pod, so the age it
// reports covers the whole tracker.
func TestMatchBlockKeysReportsFreshnessForUnfilteredMatch(t *testing.T) {
	recorder := setupSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	indexer := newTestIndexer(t, &mockTokenProcessor{})
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
	})
	indexer.EventFreshness().Record(testPodB, time.Now().Add(-30*time.Second), trace.SpanContext{})

	_, err := indexer.MatchBlockKeys(ctx, u64ToBlockKeys([]uint64{10}), nil)
	require.NoError(t, err)

	attrs := spanAttributes(t, recorder, "match_block_keys")
	assert.InDelta(t, 30.0, attrs[semconv.LLMDKVCacheIndexFreshnessMaxAgeSecondsKey].AsFloat64(), 1.0)
}

// Without the KV event pipeline there is no age to report, and a zero would
// read as an index that was just updated.
func TestMatchBlockKeysOmitsFreshnessWithoutEvents(t *testing.T) {
	recorder := setupSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	indexer := newTestIndexer(t, &mockTokenProcessor{})
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
	})

	_, err := indexer.MatchBlockKeys(ctx, u64ToBlockKeys([]uint64{10}), sets.New(testPodA))
	require.NoError(t, err)

	attrs := spanAttributes(t, recorder, "match_block_keys")
	assert.NotContains(t, attrs, semconv.LLMDKVCacheIndexFreshnessMaxAgeSecondsKey)
}

// KV events are not owned by one request, so the event processing that filled
// the index is reachable from the request trace as a link rather than as a
// parent.
func TestMatchBlockKeysLinksEventProcessingSpans(t *testing.T) {
	recorder := setupSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	indexer := newTestIndexer(t, &mockTokenProcessor{})
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
	})

	applied := eventProcessSpanContext(t, 0x11)
	indexer.EventFreshness().Record(testPodA, time.Now().Add(-time.Second), applied)

	_, err := indexer.MatchBlockKeys(ctx, u64ToBlockKeys([]uint64{10}), sets.New(testPodA))
	require.NoError(t, err)

	span := endedSpan(t, recorder, "match_block_keys")
	require.Len(t, span.Links(), 1)
	assert.Equal(t, applied.SpanID(), span.Links()[0].SpanContext.SpanID())
	assert.Equal(t, applied.TraceID(), span.Links()[0].SpanContext.TraceID())
	// A link is not a parent: matching stays in the request's own trace.
	assert.NotEqual(t, applied.TraceID(), span.SpanContext().TraceID())
}

// A pod outside the candidate set did not inform the decision, so its event
// processing is not linked from it.
func TestMatchBlockKeysLinksOnlyCandidatePods(t *testing.T) {
	recorder := setupSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	indexer := newTestIndexer(t, &mockTokenProcessor{})
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
	})

	candidate := eventProcessSpanContext(t, 0x11)
	indexer.EventFreshness().Record(testPodA, time.Now().Add(-time.Second), candidate)
	indexer.EventFreshness().Record(testPodB, time.Now().Add(-time.Second), eventProcessSpanContext(t, 0x22))

	_, err := indexer.MatchBlockKeys(ctx, u64ToBlockKeys([]uint64{10}), sets.New(testPodA))
	require.NoError(t, err)

	span := endedSpan(t, recorder, "match_block_keys")
	require.Len(t, span.Links(), 1)
	assert.Equal(t, candidate.SpanID(), span.Links()[0].SpanContext.SpanID())
}

// The pod a request is routed to is the one whose staleness explains the
// decision, and only scoring knows which that is. The candidate set's age and
// links stay on the matcher's span, so one trace carries each of them once.
func TestScoreTokensReportsTopPodAge(t *testing.T) {
	recorder := setupSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	tp := &mockTokenProcessor{blockKeys: u64ToBlockKeys([]uint64{10})}
	indexer := newTestIndexer(t, tp)
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
	})

	now := time.Now()
	indexer.EventFreshness().Record(testPodA, now.Add(-2*time.Second), eventProcessSpanContext(t, 0x11))
	indexer.EventFreshness().Record(testPodB, now.Add(-30*time.Second), eventProcessSpanContext(t, 0x22))

	scores, err := indexer.ScoreTokens(ctx, []uint32{1}, testModel, []string{testPodA, testPodB}, nil)
	require.NoError(t, err)
	require.Equal(t, map[string]float64{testPodA: 1.0}, scores)

	scoreSpan := endedSpan(t, recorder, "score_tokens")
	scoreAttrs := spanAttributes(t, recorder, "score_tokens")
	// pod-a is the only scored pod, so it is the top one.
	assert.InDelta(t, 2.0, scoreAttrs[semconv.LLMDKVCacheIndexFreshnessTopPodAgeSecondsKey].AsFloat64(), 1.0)
	assert.NotContains(t, scoreAttrs, semconv.LLMDKVCacheIndexFreshnessMaxAgeSecondsKey)
	assert.Empty(t, scoreSpan.Links())

	matchAttrs := spanAttributes(t, recorder, "match_block_keys")
	assert.InDelta(t, 30.0, matchAttrs[semconv.LLMDKVCacheIndexFreshnessMaxAgeSecondsKey].AsFloat64(), 1.0)
	assert.Len(t, endedSpan(t, recorder, "match_block_keys").Links(), 2)
}

// A pod that has applied no event has no age, and a zero would read as an
// index that was just updated.
func TestScoreTokensOmitsTopPodAgeWithoutEvents(t *testing.T) {
	recorder := setupSpanRecorder(t)
	ctx := logging.NewTestLoggerIntoContext(t.Context())

	tp := &mockTokenProcessor{blockKeys: u64ToBlockKeys([]uint64{10})}
	indexer := newTestIndexer(t, tp)
	populateIndex(t, indexer.KVBlockIndex(), map[kvblock.BlockHash][]kvblock.PodEntry{
		10: {{PodIdentifier: testPodA, DeviceTier: "gpu"}},
	})

	_, err := indexer.ScoreTokens(ctx, []uint32{1}, testModel, []string{testPodA}, nil)
	require.NoError(t, err)

	attrs := spanAttributes(t, recorder, "score_tokens")
	assert.NotContains(t, attrs, semconv.LLMDKVCacheIndexFreshnessTopPodAgeSecondsKey)
}

func TestSharedCPUReaderFreshness(t *testing.T) {
	recorder := setupSpanRecorder(t)
	indexer := newTestIndexer(t, &mockTokenProcessor{})
	now := time.Now()
	indexer.EventFreshness().Record(testPodA, now.Add(-time.Second), trace.SpanContext{})
	indexer.EventFreshness().Record("pool", now.Add(-30*time.Second), trace.SpanContext{})
	indexer.EventFreshness().Record("other", now.Add(-time.Minute), trace.SpanContext{})
	readers := map[string]kvcache.SharedCPUReader{
		testPodA: {Pool: "pool", BlocksPerChunk: 1, MinLoadBlocks: 1},
		testPodB: {Pool: "other", BlocksPerChunk: 1, MinLoadBlocks: 1},
	}
	_, err := indexer.MatchBlockKeysWithSharedCPU(logging.NewTestLoggerIntoContext(t.Context()), []kvblock.BlockHash{10}, 1, sets.New(testPodA), readers)
	require.NoError(t, err)
	attrs := spanAttributes(t, recorder, "match_block_keys")
	assert.InDelta(t, 30.0, attrs[semconv.LLMDKVCacheIndexFreshnessMaxAgeSecondsKey].AsFloat64(), 1.0)
}
