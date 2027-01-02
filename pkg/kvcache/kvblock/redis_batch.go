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

package kvblock

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/redis/go-redis/v9"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	tracenoop "go.opentelemetry.io/otel/trace/noop"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
)

// redisBatchMaxCommands is the number of queued commands at which a write batch
// sends its pipeline without waiting for the flush.
const redisBatchMaxCommands = 4096

// BatchWrites returns a view of index that queues the writes of Add and Evict,
// and the function that sends them. Queued writes reach the backend in call
// order, and GetRequestKey and GetRequestKeys on the view reflect them. A nil
// error from Add or Evict means the write is queued. flush reports the writes
// that failed since the last flush.
//
// flush is nil when the backend does not batch, and the view is then index
// itself. A view belongs to one goroutine. Flush it before writing to the same
// keys through index.
func BatchWrites(index Index) (view Index, flush func(context.Context) error) {
	return batchWrites(index, false)
}

func batchWrites(index Index, traced bool) (view Index, flush func(context.Context) error) {
	switch t := index.(type) {
	case *RedisIndex:
		batch := newRedisWriteBatch(t)
		batch.traced = traced
		return batch, batch.flush
	case *instrumentedIndex:
		if next, flush := batchWrites(t.next, traced); flush != nil {
			batch := &instrumentedBatch{instrumentedIndex: &instrumentedIndex{next: next}, send: flush}
			return batch, batch.flush
		}
	case *tracedIndex:
		if next, flush := batchWrites(t.next, true); flush != nil {
			return &tracedIndex{next: next}, flush
		}
	}
	return index, nil
}

// redisWriteBatch is the BatchWrites view of a RedisIndex.
type redisWriteBatch struct {
	index *RedisIndex
	pipe  redis.Pipeliner
	// mappings holds the engine key mappings as the queued writes leave them.
	// A key that is absent has to be read from Redis after sending the queue.
	mappings map[BlockHash]batchMapping
	// scriptQueued reports whether the pipeline already carries the source of
	// pruneEngineKeyScript.
	scriptQueued bool
	// err collects the failures of pipelines sent before the flush.
	err error
	// traced adds a span to every read and send. The spans of Add and Evict on
	// the view cover queueing the writes.
	traced bool
}

type batchMapping struct {
	// members are the sorted set members in score order.
	members []BlockHash
	// evicted is set once a prune of the engine key is queued. Redis decides
	// whether the mapping goes, so it holds either members or nothing.
	evicted bool
}

var _ Index = &redisWriteBatch{}

func newRedisWriteBatch(index *RedisIndex) *redisWriteBatch {
	return &redisWriteBatch{
		index:    index,
		pipe:     index.RedisClient.Pipeline(),
		mappings: make(map[BlockHash]batchMapping),
	}
}

func (b *redisWriteBatch) Add(ctx context.Context, engineKeys, requestKeys []BlockHash, entries []PodEntry, geometry ...EngineGeometry) error {
	added, err := queueRedisAdd(ctx, b.pipe, engineKeys, requestKeys, entries, geometry...)
	if err != nil {
		return err
	}
	for ek, members := range added {
		known, ok := b.mappings[ek]
		if !ok {
			continue
		}
		members = slices.Compact(members)
		if slices.Equal(known.members, members) || (len(known.members) == 0 && !known.evicted) {
			b.mappings[ek] = batchMapping{members: members}
			continue
		}
		// ZADD merges members into whatever the sorted set still holds.
		delete(b.mappings, ek)
	}
	b.sendIfFull(ctx)
	return nil
}

func (b *redisWriteBatch) Evict(ctx context.Context, keyType KeyType, keys []BlockHash, entries []PodEntry) error {
	if len(keys) == 0 || len(entries) == 0 {
		return errNothingToEvict
	}

	switch keyType {
	case EngineKey:
		groups, err := b.GetRequestKeys(ctx, keys)
		if err != nil {
			return err
		}
		requestKeys := slices.Concat(groups...)
		if len(requestKeys) == 0 {
			return nil
		}
		if err := queueRedisEvict(ctx, b.pipe, requestKeys, entries); err != nil {
			return err
		}
		b.queuePrune(ctx, keys, groups)
	case RequestKey:
		if err := queueRedisEvict(ctx, b.pipe, keys, entries); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unknown key type: %d", keyType)
	}
	b.sendIfFull(ctx)
	return nil
}

func (b *redisWriteBatch) queuePrune(ctx context.Context, engineKeys []BlockHash, groups [][]BlockHash) {
	scriptKeys, scriptArgs := pruneScriptInput(engineKeys, groups)
	// A pipeline cannot retry EVALSHA with EVAL after NOSCRIPT, so the first
	// call carries the source, which also caches it for the calls behind it.
	if b.scriptQueued {
		pruneEngineKeyScript.EvalSha(ctx, b.pipe, scriptKeys, scriptArgs...)
	} else {
		pruneEngineKeyScript.Eval(ctx, b.pipe, scriptKeys, scriptArgs...)
		b.scriptQueued = true
	}
	for i, ek := range engineKeys {
		if len(groups[i]) > 0 {
			b.mappings[ek] = batchMapping{members: b.mappings[ek].members, evicted: true}
		}
	}
}

// GetRequestKeys reads the mappings the batch does not know in one pipeline.
func (b *redisWriteBatch) GetRequestKeys(ctx context.Context, engineKeys []BlockHash) ([][]BlockHash, error) {
	if err := b.load(ctx, engineKeys); err != nil {
		return nil, err
	}
	groups := make([][]BlockHash, len(engineKeys))
	for i, ek := range engineKeys {
		groups[i] = trimInteriorMark(b.mappings[ek].members)
	}
	return groups, nil
}

func (b *redisWriteBatch) GetRequestKey(ctx context.Context, engineKey BlockHash) (BlockHash, error) {
	if err := b.load(ctx, []BlockHash{engineKey}); err != nil {
		return EmptyBlockHash, err
	}
	return lastRequestKey(engineKey, b.mappings[engineKey].members)
}

func (b *redisWriteBatch) load(ctx context.Context, engineKeys []BlockHash) error {
	var unknown []BlockHash
	for _, ek := range engineKeys {
		if known, ok := b.mappings[ek]; !ok || known.evicted {
			unknown = append(unknown, ek)
		}
	}
	if len(unknown) == 0 {
		return nil
	}
	b.send(ctx)
	mappings, err := b.resolve(ctx, unknown)
	if err != nil {
		return err
	}
	for i, ek := range unknown {
		b.mappings[ek] = batchMapping{members: mappings[i]}
	}
	return nil
}

func (b *redisWriteBatch) resolve(ctx context.Context, engineKeys []BlockHash) ([][]BlockHash, error) {
	ctx, span := b.startSpan(ctx, semconv.LLMDKVCacheSpanIndexResolve)
	defer span.End()
	span.SetAttributes(semconv.LLMDKVCacheIndexResolveEngineKeyCount(len(engineKeys)))

	start := time.Now()
	mappings, err := b.index.readMappings(ctx, engineKeys)
	observeRedis(metrics.OperationResolve, start, err)
	if err != nil {
		span.SetStatus(codes.Error, err.Error())
	}
	return mappings, err
}

func observeRedis(operation string, start time.Time, err error) {
	metrics.IndexRedisDuration.WithLabelValues(operation).Observe(time.Since(start).Seconds())
	if err != nil {
		metrics.IndexRedisErrors.WithLabelValues(operation).Inc()
	}
}

func (b *redisWriteBatch) startSpan(ctx context.Context, name string) (context.Context, trace.Span) {
	if !b.traced {
		return ctx, tracenoop.Span{}
	}
	return tracing.Tracer(TracerScope).Start(ctx, name, trace.WithSpanKind(trace.SpanKindInternal))
}

func (b *redisWriteBatch) Lookup(ctx context.Context, requestKeys []BlockHash,
	podIdentifierSet sets.Set[string],
) (map[BlockHash][]PodEntry, error) {
	b.send(ctx)
	return b.index.Lookup(ctx, requestKeys, podIdentifierSet)
}

func (b *redisWriteBatch) Clear(ctx context.Context, podIdentifier string, deviceTiers ...string) error {
	b.send(ctx)
	clear(b.mappings)
	return b.index.Clear(ctx, podIdentifier, deviceTiers...)
}

func (b *redisWriteBatch) sendIfFull(ctx context.Context) {
	if b.pipe.Len() >= redisBatchMaxCommands {
		b.send(ctx)
	}
}

// send executes the queued commands and keeps their first error for flush.
func (b *redisWriteBatch) send(ctx context.Context) {
	if b.pipe.Len() == 0 {
		return
	}
	ctx, span := b.startSpan(ctx, semconv.LLMDKVCacheSpanIndexFlush)
	defer span.End()
	span.SetAttributes(semconv.LLMDKVCacheIndexFlushCommandCount(b.pipe.Len()))

	start := time.Now()
	cmds, err := b.pipe.Exec(ctx)
	observeRedis(metrics.OperationWrite, start, err)
	if err != nil {
		b.err = errors.Join(b.err, err)
		failed := 0
		for _, cmd := range cmds {
			if cmd.Err() != nil {
				failed++
			}
		}
		span.SetAttributes(semconv.LLMDKVCacheIndexFlushFailedCommandCount(failed))
		span.SetStatus(codes.Error, err.Error())
	}
	b.scriptQueued = false
}

// flush also forgets the mappings, which other writers can change after it.
func (b *redisWriteBatch) flush(ctx context.Context) error {
	b.send(ctx)
	clear(b.mappings)
	err := b.err
	b.err = nil
	if err != nil {
		return fmt.Errorf("failed to write batch to Redis: %w", err)
	}
	return nil
}
