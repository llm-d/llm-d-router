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

package kvblock

import (
	"context"

	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
)

type tracedIndex struct {
	next Index
}

// tracedWalker carries the wrapped index's KeyWalker capability.
type tracedWalker struct {
	*tracedIndex
	walker KeyWalker
}

// tracedWalkerResolver adds ordinal resolution when the wrapped index
// resolves ordinals, so the decorator's capability set matches the wrapped
// index's exactly: a walker without a resolver keeps the matcher on the
// materialized lookup path instead of walking against a nil resolver.
type tracedWalkerResolver struct {
	tracedWalker
	OrdinalResolver
}

// NewTracedIndex wraps an Index and emits OpenTelemetry traces for index
// operations. The wrapper is a KeyWalker exactly when next is one. It is an
// OrdinalResolver only when next is both a KeyWalker and an OrdinalResolver:
// a walker without a resolver does not advertise one, so the matcher falls
// back to materialized Lookup rather than walking with ordinals it cannot
// interpret.
func NewTracedIndex(next Index) Index {
	t := &tracedIndex{next: next}
	if walker, ok := next.(KeyWalker); ok {
		if resolver, ok := next.(OrdinalResolver); ok {
			return &tracedWalkerResolver{tracedWalker{tracedIndex: t, walker: walker}, resolver}
		}
		return &tracedWalker{tracedIndex: t, walker: walker}
	}
	return t
}

// WalkKeys forwards the walk under a span reporting the keys requested and
// the keys present.
func (t *tracedWalker) WalkKeys(ctx context.Context, requestKeys []BlockHash,
	visit func(pos int, found bool, entries []WalkEntry) bool,
) error {
	tracer := tracing.Tracer(TracerScope)
	ctx, span := tracer.Start(ctx, "index_walk",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer span.End()
	span.SetAttributes(semconv.LLMDKVCacheIndexWalkKeyCount(len(requestKeys)))

	present := 0
	err := t.walker.WalkKeys(ctx, requestKeys, func(pos int, found bool, entries []WalkEntry) bool {
		if found {
			present++
		}
		return visit(pos, found, entries)
	})
	if err != nil {
		span.SetStatus(codes.Error, err.Error())
		return err
	}
	span.SetAttributes(semconv.LLMDKVCacheIndexWalkKeysPresent(present))
	return nil
}

func (t *tracedIndex) Add(ctx context.Context, engineKeys, requestKeys []BlockHash, entries []PodEntry, geometry ...EngineGeometry) error {
	tracer := tracing.Tracer(TracerScope)
	ctx, span := tracer.Start(ctx, "index_add",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer span.End()

	span.SetAttributes(
		semconv.LLMDKVCacheIndexAddEngineKeyCount(len(engineKeys)),
		semconv.LLMDKVCacheIndexAddRequestKeyCount(len(requestKeys)),
		semconv.LLMDKVCacheIndexAddPodEntryCount(len(entries)),
		semconv.LLMDKVCacheIndexAddDeviceTierCount(deviceTierCount(entries)),
	)

	err := t.next.Add(ctx, engineKeys, requestKeys, entries, geometry...)
	if err != nil {
		span.SetStatus(codes.Error, err.Error())
		return err
	}

	return nil
}

func (t *tracedIndex) Evict(ctx context.Context, keyType KeyType, keys []BlockHash, entries []PodEntry) error {
	tracer := tracing.Tracer(TracerScope)
	ctx, span := tracer.Start(ctx, "index_evict",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer span.End()

	span.SetAttributes(
		semconv.LLMDKVCacheIndexEvictKeyType(keyTypeLabel(keyType)),
		semconv.LLMDKVCacheIndexEvictKeyCount(len(keys)),
		semconv.LLMDKVCacheIndexEvictPodEntryCount(len(entries)),
		semconv.LLMDKVCacheIndexEvictDeviceTierCount(deviceTierCount(entries)),
	)

	err := t.next.Evict(ctx, keyType, keys, entries)
	if err != nil {
		span.SetStatus(codes.Error, err.Error())
		return err
	}

	return nil
}

func (t *tracedIndex) Lookup(
	ctx context.Context,
	requestKeys []BlockHash,
	podIdentifierSet sets.Set[string],
) (map[BlockHash][]PodEntry, error) {
	tracer := tracing.Tracer(TracerScope)
	ctx, span := tracer.Start(ctx, "index_lookup",
		trace.WithSpanKind(trace.SpanKindInternal),
	)
	defer span.End()

	span.SetAttributes(
		semconv.LLMDKVCacheIndexLookupBlockCount(len(requestKeys)),
		semconv.LLMDKVCacheLookupPodFilterCount(podIdentifierSet.Len()),
	)

	result, err := t.next.Lookup(ctx, requestKeys, podIdentifierSet)
	if err != nil {
		span.SetStatus(codes.Error, err.Error())
		return nil, err
	}

	// Calculate cache hit metrics
	blocksFound := 0
	for _, pods := range result {
		if len(pods) > 0 {
			blocksFound++
		}
	}
	cacheHit := blocksFound > 0

	span.SetAttributes(
		semconv.LLMDKVCacheLookupCacheHit(cacheHit),
		semconv.LLMDKVCacheLookupBlocksFound(blocksFound),
	)

	return result, nil
}

func (t *tracedIndex) GetRequestKey(ctx context.Context, engineKey BlockHash) (BlockHash, error) {
	return t.next.GetRequestKey(ctx, engineKey)
}

func (t *tracedIndex) GetRequestKeys(ctx context.Context, engineKeys []BlockHash) ([][]BlockHash, error) {
	return t.next.GetRequestKeys(ctx, engineKeys)
}

func (t *tracedIndex) Clear(ctx context.Context, podIdentifier string) error {
	return t.next.Clear(ctx, podIdentifier)
}

func keyTypeLabel(keyType KeyType) string {
	switch keyType {
	case EngineKey:
		return "engine"
	case RequestKey:
		return "request"
	default:
		return "unknown"
	}
}

func deviceTierCount(entries []PodEntry) int {
	deviceTiers := make(map[string]struct{})
	for _, entry := range entries {
		if entry.DeviceTier == "" {
			continue
		}
		deviceTiers[entry.DeviceTier] = struct{}{}
	}
	return len(deviceTiers)
}
