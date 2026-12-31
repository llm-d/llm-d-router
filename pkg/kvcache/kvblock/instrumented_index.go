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

// instrumentedWalker carries the KeyWalker capability of the wrapped index.
type instrumentedWalker struct {
	*instrumentedIndex
	walker KeyWalker
}

// NewInstrumentedIndex wraps an Index and emits metrics for Add, Evict,
// Lookup, and WalkKeys. The wrapper is a KeyWalker exactly when next is one.
// Read metrics count and time Lookup and WalkKeys calls; contiguous-chain
// hit metrics are recorded by the kvcache matcher.
func NewInstrumentedIndex(next Index) Index {
	m := &instrumentedIndex{next: next}
	if walker, ok := next.(KeyWalker); ok {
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

// instrumentedBatch is the instrumentedIndex over a BatchWrites view. It holds
// back the counts of queued writes until flush has sent them, and drops them
// when a write failed.
type instrumentedBatch struct {
	*instrumentedIndex
	send       func(context.Context) error
	admissions int
	evictions  int
}

func (m *instrumentedBatch) Add(ctx context.Context, engineKeys, requestKeys []BlockHash, entries []PodEntry, geometry ...EngineGeometry) error {
	err := m.next.Add(ctx, engineKeys, requestKeys, entries, geometry...)
	if err == nil {
		m.admissions += len(requestKeys)
	}
	return err
}

func (m *instrumentedBatch) Evict(ctx context.Context, keyType KeyType, keys []BlockHash, entries []PodEntry) error {
	err := m.next.Evict(ctx, keyType, keys, entries)
	if err == nil {
		m.evictions += len(keys) * len(entries)
	}
	return err
}

func (m *instrumentedBatch) flush(ctx context.Context) error {
	err := m.send(ctx)
	if err == nil {
		metrics.Admissions.Add(float64(m.admissions))
		metrics.Evictions.Add(float64(m.evictions))
	}
	m.admissions, m.evictions = 0, 0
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
	visit func(pos int, found bool, entries []EntryRef) bool,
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

func (m *instrumentedIndex) Clear(ctx context.Context, podIdentifier string, deviceTiers ...string) error {
	return m.next.Clear(ctx, podIdentifier, deviceTiers...)
}
