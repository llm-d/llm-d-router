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
	"time"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvcache/metrics"
	"k8s.io/apimachinery/pkg/util/sets"
)

type instrumentedIndex struct {
	next Index
}

// instrumentedWalker carries the wrapped index's KeyWalker capability.
type instrumentedWalker struct {
	*instrumentedIndex
	walker KeyWalker
}

// instrumentedWalkerResolver adds ordinal resolution when the wrapped index
// resolves ordinals, so the decorator's capability set matches the wrapped
// index's exactly: a walker without a resolver keeps the matcher on the
// materialized lookup path instead of walking against a nil resolver.
type instrumentedWalkerResolver struct {
	instrumentedWalker
	OrdinalResolver
}

// NewInstrumentedIndex wraps an Index and emits metrics for Add, Evict,
// Lookup, and WalkKeys. The wrapper is a KeyWalker exactly when next is one.
// It is an OrdinalResolver only when next is both a KeyWalker and an
// OrdinalResolver: a walker without a resolver does not advertise one, so
// the matcher falls back to materialized Lookup rather than walking with
// ordinals it cannot interpret.
// Read metrics count and time Lookup and WalkKeys calls; contiguous-chain
// hit metrics are recorded by the kvcache matcher.
func NewInstrumentedIndex(next Index) Index {
	m := &instrumentedIndex{next: next}
	if walker, ok := next.(KeyWalker); ok {
		if resolver, ok := next.(OrdinalResolver); ok {
			return &instrumentedWalkerResolver{instrumentedWalker{instrumentedIndex: m, walker: walker}, resolver}
		}
		return &instrumentedWalker{instrumentedIndex: m, walker: walker}
	}
	return m
}

func (m *instrumentedIndex) Add(ctx context.Context, engineKeys, requestKeys []BlockHash, entries []PodEntry, geometry ...EngineGeometry) error {
	err := m.next.Add(ctx, engineKeys, requestKeys, entries, geometry...)
	if err == nil {
		metrics.Admissions.Add(float64(len(requestKeys)))
	}
	return err
}

func (m *instrumentedIndex) Evict(ctx context.Context, keyType KeyType, keys []BlockHash, entries []PodEntry) error {
	err := m.next.Evict(ctx, keyType, keys, entries)
	if err == nil {
		metrics.Evictions.Add(float64(len(keys) * len(entries)))
	}
	return err
}

func (m *instrumentedIndex) Lookup(
	ctx context.Context,
	requestKeys []BlockHash,
	podIdentifierSet sets.Set[string],
) (map[BlockHash][]PodEntry, error) {
	defer observeLookup(ctx, time.Now())

	metrics.LookupRequests.Inc()

	return m.next.Lookup(ctx, requestKeys, podIdentifierSet)
}

// WalkKeys forwards the walk as a lookup request.
func (m *instrumentedWalker) WalkKeys(ctx context.Context, requestKeys []BlockHash,
	visit func(pos int, found bool, entries []WalkEntry) bool,
) error {
	defer observeLookup(ctx, time.Now())

	metrics.LookupRequests.Inc()

	return m.walker.WalkKeys(ctx, requestKeys, visit)
}

// observeLookup records a Lookup or WalkKeys duration with the request's trace
// as an exemplar.
func observeLookup(ctx context.Context, start time.Time) {
	metricsutil.ObserveWithTraceExemplar(ctx, metrics.LookupLatency, time.Since(start).Seconds())
}

func (m *instrumentedIndex) GetRequestKey(ctx context.Context, engineKey BlockHash) (BlockHash, error) {
	return m.next.GetRequestKey(ctx, engineKey)
}

func (m *instrumentedIndex) GetRequestKeys(ctx context.Context, engineKeys []BlockHash) ([][]BlockHash, error) {
	return m.next.GetRequestKeys(ctx, engineKeys)
}

func (m *instrumentedIndex) Clear(ctx context.Context, podIdentifier string) error {
	return m.next.Clear(ctx, podIdentifier)
}
