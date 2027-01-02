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

package kvblock_test

import (
	"math/rand/v2"
	"testing"

	"github.com/alicebob/miniredis/v2"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel/codes"

	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	. "github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

func newRedisIndexOn(t *testing.T, server *miniredis.Miniredis) Index {
	t.Helper()
	index, err := NewRedisIndex(&RedisIndexConfig{Address: server.Addr()})
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, index.(*RedisIndex).RedisClient.Close()) })
	return index
}

// TestBatchWritesMatchesUnbatchedWrites applies one random sequence of index
// calls to a batched and an unbatched index. Few keys and pods make the calls
// collide: engine keys get remapped, evicted while other pods hold them, stored
// again after an eviction, and read in between.
func TestBatchWritesMatchesUnbatchedWrites(t *testing.T) {
	const seeds, steps = 40, 40
	for seed := range uint64(seeds) {
		rng := rand.New(rand.NewPCG(seed, 0))
		plainServer, batchServer := miniredis.RunT(t), miniredis.RunT(t)
		plain, batched := newRedisIndexOn(t, plainServer), newRedisIndexOn(t, batchServer)
		view, flush := BatchWrites(batched)
		require.NotNil(t, flush)

		keys := func(base BlockHash, n int) []BlockHash {
			out := make([]BlockHash, n)
			for i, j := range rng.Perm(6)[:n] {
				out[i] = base + BlockHash(j)
			}
			return out
		}
		both := func(call func(Index) error) {
			require.NoError(t, call(plain), "seed %d", seed)
			require.NoError(t, call(view), "seed %d", seed)
		}
		for range steps {
			pods := []PodEntry{{PodIdentifier: string(rune('a' + rng.IntN(2))), DeviceTier: "gpu"}}
			switch op := rng.IntN(20); {
			case op < 7:
				// 1:1, many:1 and 1:many mappings.
				counts := [][2]int{{1, 1}, {2, 2}, {4, 1}, {4, 2}, {1, 3}}[rng.IntN(5)]
				engineKeys, requestKeys := keys(100, counts[0]), keys(1, counts[1])
				if rng.IntN(2) == 0 {
					engineKeys[len(engineKeys)-1] = engineKeys[0]
				}
				both(func(i Index) error { return i.Add(t.Context(), engineKeys, requestKeys, pods) })
			case op < 13:
				engineKeys := keys(100, 1+rng.IntN(3))
				both(func(i Index) error { return i.Evict(t.Context(), EngineKey, engineKeys, pods) })
			case op < 15:
				requestKeys := keys(1, 1)
				both(func(i Index) error { return i.Evict(t.Context(), RequestKey, requestKeys, pods) })
			case op < 17:
				engineKeys := keys(100, 4)
				want, err := plain.GetRequestKeys(t.Context(), engineKeys)
				require.NoError(t, err)
				got, err := view.GetRequestKeys(t.Context(), engineKeys)
				require.NoError(t, err)
				for i := range engineKeys {
					require.ElementsMatch(t, want[i], got[i], "seed %d", seed)
				}
				wantLast, wantErr := plain.GetRequestKey(t.Context(), engineKeys[0])
				gotLast, gotErr := view.GetRequestKey(t.Context(), engineKeys[0])
				require.Equal(t, wantErr, gotErr, "seed %d", seed)
				require.Equal(t, wantLast, gotLast, "seed %d", seed)
			case op < 18:
				requestKeys := keys(1, 3)
				want, err := plain.Lookup(t.Context(), requestKeys, nil)
				require.NoError(t, err)
				got, err := view.Lookup(t.Context(), requestKeys, nil)
				require.NoError(t, err)
				require.Equal(t, want, got, "seed %d", seed)
			case op < 19:
				both(func(i Index) error { return i.Clear(t.Context(), pods[0].PodIdentifier) })
			default:
				require.NoError(t, flush(t.Context()))
				require.Equal(t, plainServer.Dump(), batchServer.Dump(), "seed %d", seed)
			}
		}
		require.NoError(t, flush(t.Context()))
		require.Equal(t, plainServer.Dump(), batchServer.Dump(), "seed %d", seed)
	}
}

func TestBatchWritesHoldsWritesUntilFlush(t *testing.T) {
	server := miniredis.RunT(t)
	index := newRedisIndexOn(t, server)
	pods := []PodEntry{{PodIdentifier: "a", DeviceTier: "gpu"}}

	// The decorators stay on the view.
	view, flush := BatchWrites(NewTracedIndex(NewInstrumentedIndex(index)))
	require.NotNil(t, flush)
	require.NoError(t, view.Add(t.Context(), []BlockHash{101}, []BlockHash{1}, pods))
	require.Empty(t, server.Keys())

	require.NoError(t, flush(t.Context()))
	require.ElementsMatch(t, []string{"1", "engine:101"}, server.Keys())
}

// The admission and eviction counters count writes that reached Redis.
func TestBatchWritesCountsSentWrites(t *testing.T) {
	server := miniredis.RunT(t)
	view, flush := BatchWrites(NewInstrumentedIndex(newRedisIndexOn(t, server)))
	pods := []PodEntry{{PodIdentifier: "a", DeviceTier: "gpu"}}
	admissions, evictions := testutil.ToFloat64(metrics.Admissions), testutil.ToFloat64(metrics.Evictions)
	queue := func() {
		require.NoError(t, view.Add(t.Context(), []BlockHash{101, 102}, []BlockHash{1, 2}, pods))
		require.NoError(t, view.Evict(t.Context(), RequestKey, []BlockHash{2}, pods))
	}

	server.SetError("LOADING")
	queue()
	require.Error(t, flush(t.Context()))
	server.SetError("")
	require.InDelta(t, admissions, testutil.ToFloat64(metrics.Admissions), 0)
	require.InDelta(t, evictions, testutil.ToFloat64(metrics.Evictions), 0)

	queue()
	require.InDelta(t, admissions, testutil.ToFloat64(metrics.Admissions), 0)
	require.NoError(t, flush(t.Context()))
	require.InDelta(t, admissions+2, testutil.ToFloat64(metrics.Admissions), 0)
	require.InDelta(t, evictions+1, testutil.ToFloat64(metrics.Evictions), 0)
}

func TestBatchWritesSendsLargeBatchBeforeFlush(t *testing.T) {
	server := miniredis.RunT(t)
	view, flush := BatchWrites(newRedisIndexOn(t, server))
	requestKeys := make([]BlockHash, 5000)
	for i := range requestKeys {
		requestKeys[i] = BlockHash(i + 1)
	}

	require.NoError(t, view.Add(t.Context(), nil, requestKeys, []PodEntry{{PodIdentifier: "a", DeviceTier: "gpu"}}))
	require.Len(t, server.Keys(), len(requestKeys))
	require.NoError(t, flush(t.Context()))
}

func histogramCount(t *testing.T, histogram prometheus.Observer) int {
	t.Helper()
	var m dto.Metric
	require.NoError(t, histogram.(prometheus.Metric).Write(&m))
	return int(m.GetHistogram().GetSampleCount())
}

// Every read and every batch sent is observed, also one that fails and a batch
// sent before the flush. Every failure is counted. A clear is observed when it
// completes.
func TestBatchWritesObservesDurations(t *testing.T) {
	type counts struct{ reads, writes, clears, readErrors, writeErrors, clearErrors int }
	metrics.IndexRedisErrors.Reset()
	server := miniredis.RunT(t)
	view, flush := BatchWrites(newRedisIndexOn(t, server))
	require.Equal(t, 3, testutil.CollectAndCount(metrics.IndexRedisErrors), "every operation starts at zero")
	pods := []PodEntry{{PodIdentifier: "a", DeviceTier: "gpu"}}
	observed := func() counts {
		errorCount := func(operation string) int {
			return int(testutil.ToFloat64(metrics.IndexRedisErrors.WithLabelValues(operation)))
		}
		return counts{
			reads:       histogramCount(t, metrics.IndexRedisDuration.WithLabelValues(metrics.OperationResolve)),
			writes:      histogramCount(t, metrics.IndexRedisDuration.WithLabelValues(metrics.OperationWrite)),
			clears:      histogramCount(t, metrics.IndexClearDuration),
			readErrors:  errorCount(metrics.OperationResolve),
			writeErrors: errorCount(metrics.OperationWrite),
			clearErrors: errorCount(metrics.OperationClear),
		}
	}
	last := observed()
	requireObserved := func(want counts) {
		t.Helper()
		now := observed()
		require.Equal(t, want, counts{
			reads:       now.reads - last.reads,
			writes:      now.writes - last.writes,
			clears:      now.clears - last.clears,
			readErrors:  now.readErrors - last.readErrors,
			writeErrors: now.writeErrors - last.writeErrors,
			clearErrors: now.clearErrors - last.clearErrors,
		})
		last = now
	}

	requestKeys := make([]BlockHash, 5000)
	for i := range requestKeys {
		requestKeys[i] = BlockHash(i + 1)
	}
	require.NoError(t, view.Add(t.Context(), nil, requestKeys, pods))
	requireObserved(counts{writes: 1})
	require.NoError(t, flush(t.Context()))
	requireObserved(counts{})

	require.NoError(t, view.Add(t.Context(), []BlockHash{7000}, []BlockHash{1}, pods))
	require.NoError(t, flush(t.Context()))
	requireObserved(counts{writes: 1})

	// The batch reads a mapping once.
	for _, want := range []counts{{reads: 1}, {}} {
		_, err := view.GetRequestKey(t.Context(), 7000)
		require.NoError(t, err)
		requireObserved(want)
	}

	require.NoError(t, server.Set("6000", "not a hash"))
	require.NoError(t, view.Add(t.Context(), nil, []BlockHash{1, 6000}, pods))
	require.Error(t, flush(t.Context()))
	requireObserved(counts{writes: 1, writeErrors: 1})

	require.NoError(t, view.Clear(t.Context(), "a"))
	requireObserved(counts{clears: 1})

	// A removal reads its mappings first, so it fails with nothing queued.
	server.Close()
	require.Error(t, view.Evict(t.Context(), EngineKey, []BlockHash{7000}, pods))
	require.NoError(t, flush(t.Context()))
	requireObserved(counts{reads: 1, readErrors: 1})

	require.Error(t, view.Clear(t.Context(), "a"))
	requireObserved(counts{clearErrors: 1})
}

func TestBatchWritesWithoutBackendSupport(t *testing.T) {
	index, err := NewInMemoryIndex(DefaultInMemoryIndexConfig())
	require.NoError(t, err)

	view, flush := BatchWrites(index)
	require.Nil(t, flush)
	require.Same(t, index, view)
}

// A store that fails on one key must not take the other stores with it, and the
// view must be usable after the failure.
func TestBatchWritesFlushReportsFailedWrites(t *testing.T) {
	server := miniredis.RunT(t)
	index := newRedisIndexOn(t, server)
	pods := []PodEntry{{PodIdentifier: "a", DeviceTier: "gpu"}}
	require.NoError(t, server.Set("1", "not a hash"))

	view, flush := BatchWrites(index)
	require.NoError(t, view.Add(t.Context(), []BlockHash{101}, []BlockHash{1}, pods))
	require.NoError(t, view.Add(t.Context(), []BlockHash{102}, []BlockHash{2}, pods))
	require.True(t, redis.HasErrorPrefix(flush(t.Context()), "WRONGTYPE"))

	found, err := index.Lookup(t.Context(), []BlockHash{2}, nil)
	require.NoError(t, err)
	require.Equal(t, pods, found[2])
	require.NoError(t, flush(t.Context()), "a reported failure must not be reported again")

	server.Close()
	require.NoError(t, view.Add(t.Context(), []BlockHash{103}, []BlockHash{3}, pods))
	require.Error(t, flush(t.Context()))
}

// A view of a traced index has a span for every read and send, under the call
// that caused it.
func TestBatchWritesSpans(t *testing.T) {
	recorder := setupSpanRecorder(t)
	server := miniredis.RunT(t)
	index := newRedisIndexOn(t, server)
	pods := []PodEntry{{PodIdentifier: "a", DeviceTier: "gpu"}}

	view, flush := BatchWrites(index)
	require.NoError(t, view.Add(t.Context(), []BlockHash{100}, []BlockHash{1}, pods))
	require.NoError(t, view.Evict(t.Context(), EngineKey, []BlockHash{100}, pods))
	require.NoError(t, flush(t.Context()))
	require.Empty(t, recorder.Ended(), "no spans without a traced index")

	view, flush = BatchWrites(NewTracedIndex(NewInstrumentedIndex(index)))
	require.NoError(t, view.Add(t.Context(), []BlockHash{101}, []BlockHash{1}, pods))
	// The batch does not know 102 and 103, so it sends the queued HSET and ZADD
	// before it reads them.
	require.NoError(t, view.Evict(t.Context(), EngineKey, []BlockHash{102, 103}, pods))
	require.NoError(t, flush(t.Context()))
	spans := recorder.Ended()
	require.Len(t, spans, 4, "a flush with nothing queued has no span")
	evict := spanByName(t, spans, "index_evict")
	sent, read := spanByName(t, spans, "index_flush"), spanByName(t, spans, "index_resolve")
	require.Equal(t, evict.SpanContext().SpanID(), sent.Parent().SpanID())
	require.Equal(t, evict.SpanContext().SpanID(), read.Parent().SpanID())
	require.EqualValues(t, 2, spanAttributes(sent)[semconv.LLMDKVCacheIndexFlushCommandCountKey].AsInt64())
	require.EqualValues(t, 2, spanAttributes(read)[semconv.LLMDKVCacheIndexResolveEngineKeyCountKey].AsInt64())
	require.NotContains(t, spanAttributes(sent), semconv.LLMDKVCacheIndexFlushFailedCommandCountKey)
	require.Equal(t, codes.Unset, sent.Status().Code)

	require.NoError(t, server.Set("2", "not a hash"))
	require.NoError(t, view.Add(t.Context(), nil, []BlockHash{2, 3, 4}, pods))
	require.Error(t, flush(t.Context()))
	failed := spanByName(t, recorder.Ended()[len(spans):], "index_flush")
	require.Equal(t, codes.Error, failed.Status().Code)
	require.EqualValues(t, 3, spanAttributes(failed)[semconv.LLMDKVCacheIndexFlushCommandCountKey].AsInt64())
	require.EqualValues(t, 1, spanAttributes(failed)[semconv.LLMDKVCacheIndexFlushFailedCommandCountKey].AsInt64())

	server.SetError("LOADING")
	_, err := view.GetRequestKeys(t.Context(), []BlockHash{104})
	require.Error(t, err)
	reads := recorder.Ended()
	require.Equal(t, "index_resolve", reads[len(reads)-1].Name())
	require.Equal(t, codes.Error, reads[len(reads)-1].Status().Code)
}
