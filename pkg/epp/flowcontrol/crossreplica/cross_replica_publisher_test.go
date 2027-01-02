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

package crossreplica

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/clock"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	key100 = "flowcontrol-priorityband-demand:ns/pool:100"
	key0   = "flowcontrol-priorityband-demand:ns/pool:0"
	bands  = "flowcontrol-priorityband-snapshot:ns/pool:all"
)

type fakeBandRegistry struct {
	mu    sync.Mutex
	bands map[int]contracts.CapacityDimension
}

func (r *fakeBandRegistry) AllOrderedPriorityLevels() []int {
	r.mu.Lock()
	defer r.mu.Unlock()
	priorities := make([]int, 0, len(r.bands))
	for priority := range r.bands {
		priorities = append(priorities, priority)
	}
	slices.Sort(priorities)
	slices.Reverse(priorities)
	return priorities
}

func (r *fakeBandRegistry) CapacitySnapshot(priority int) (contracts.CapacitySnapshot, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	band, ok := r.bands[priority]
	if !ok {
		return contracts.CapacitySnapshot{}, contracts.ErrPriorityBandNotFound
	}
	return contracts.CapacitySnapshot{Band: band}, nil
}

func (r *fakeBandRegistry) removeBand(priority int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.bands, priority)
}

func twoBands() *fakeBandRegistry {
	return &fakeBandRegistry{bands: map[int]contracts.CapacityDimension{
		100: {Len: 3, ByteSize: 300},
		0:   {},
	}}
}

// fakeDemandSyncer records writes keyed like RedisSyncer: StateKey + ":" + id.
type fakeDemandSyncer struct {
	mu      sync.Mutex
	sets    map[string]any
	batches [][]string
	setErr  error
}

func newFakeDemandSyncer() *fakeDemandSyncer {
	return &fakeDemandSyncer{sets: map[string]any{}}
}

func (s *fakeDemandSyncer) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "fake-syncer", Name: "fake-syncer"}
}

func (s *fakeDemandSyncer) Set(_ context.Context, spec fwkdl.CrossReplicaSpec, id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.setErr != nil {
		return s.setErr
	}
	s.sets[string(spec.StateKey)+":"+id] = spec.Read(id)
	return nil
}

func (s *fakeDemandSyncer) Get(context.Context, fwkdl.CrossReplicaSpec, string) (any, bool, error) {
	return nil, false, nil
}

func (s *fakeDemandSyncer) Delete(context.Context, fwkdl.StateKey, string) error {
	return errors.New("not implemented")
}

func (s *fakeDemandSyncer) GetOrSet(context.Context, fwkdl.StateKey, string, any) (any, bool, error) {
	return nil, false, errors.New("not implemented")
}

func (s *fakeDemandSyncer) setKeys() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	keys := make([]string, 0, len(s.sets))
	for k := range s.sets {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	return keys
}

type fakeBatchDemandSyncer struct {
	*fakeDemandSyncer
	failures map[string]error
}

func (s *fakeBatchDemandSyncer) SetBatch(ctx context.Context, spec fwkdl.CrossReplicaSpec, ids []string, _ time.Duration) map[string]error {
	s.mu.Lock()
	s.batches = append(s.batches, slices.Clone(ids))
	s.mu.Unlock()
	for _, id := range ids {
		if _, failed := s.failures[id]; !failed {
			_ = s.Set(ctx, spec, id)
		}
	}
	return s.failures
}

func newTestPublisher(syncer fwkdl.CrossReplicaSyncer, registry bandOccupancy, interval time.Duration) *Publisher {
	return NewPublisher(syncer, registry, "ns/pool", "pool", interval, time.Second, clock.RealClock{})
}

func TestPublisher_PublishesEveryBandIncludingIdle(t *testing.T) {
	t.Parallel()
	syncer := newFakeDemandSyncer()
	p := newTestPublisher(syncer, twoBands(), time.Hour)

	p.publishAll(context.Background())

	assert.Equal(t, []string{key0, key100, bands}, syncer.setKeys())
	assert.Equal(t, &bandDemand{Requests: 3, Bytes: 300}, syncer.sets[key100])
	assert.Equal(t, &bandDemand{}, syncer.sets[key0], "an idle band publishes zero")
}

func TestPublisher_UsesBatchWhenSupported(t *testing.T) {
	t.Parallel()
	syncer := &fakeBatchDemandSyncer{fakeDemandSyncer: newFakeDemandSyncer()}
	p := newTestPublisher(syncer, twoBands(), time.Hour)

	p.publishAll(context.Background())

	require.Len(t, syncer.batches, 2, "one batch per source")
	assert.Equal(t, []string{"100", "0"}, syncer.batches[0])
	assert.Equal(t, []string{"all"}, syncer.batches[1])
}

// blockedSetSyncer holds every Set until its context ends.
type blockedSetSyncer struct {
	*fakeDemandSyncer
}

func (s *blockedSetSyncer) Set(ctx context.Context, _ fwkdl.CrossReplicaSpec, _ string) error {
	<-ctx.Done()
	return ctx.Err()
}

func TestPublisher_LogsFailuresExceptAtShutdown(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name     string
		syncer   fwkdl.CrossReplicaSyncer
		shutdown bool
		want     []string
	}{
		{"write_timeout", &blockedSetSyncer{newFakeDemandSyncer()}, false, []string{"cross-replica publish failed"}},
		{"write_at_shutdown", &blockedSetSyncer{newFakeDemandSyncer()}, true, nil},
		{"read_timeout", &blockedGetSyncer{newFakeDemandSyncer()}, false, []string{"cross-replica read after publish failed"}},
		{"read_at_shutdown", &blockedGetSyncer{newFakeDemandSyncer()}, true, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var got []string
				ctx, cancel := context.WithCancel(log.IntoContext(t.Context(), funcr.NewJSON(func(line string) {
					var entry struct{ Msg string }
					assert.NoError(t, json.Unmarshal([]byte(line), &entry))
					got = append(got, entry.Msg)
				}, funcr.Options{})))
				defer cancel()
				if tc.shutdown {
					time.AfterFunc(time.Millisecond, cancel)
				}

				NewPublisher(tc.syncer, twoBands(), "ns/pool", "pool", time.Hour, time.Second, clock.RealClock{}).publishAll(ctx)

				assert.Equal(t, tc.want, got)
			})
		})
	}
}

func TestPublisher_StopsPublishingRemovedBands(t *testing.T) {
	t.Parallel()
	syncer := newFakeDemandSyncer()
	registry := twoBands()
	p := newTestPublisher(syncer, registry, time.Hour)

	registry.removeBand(0)
	p.publishAll(context.Background())

	assert.Equal(t, []string{key100, bands}, syncer.setKeys())
}

func TestPublisher_PublishesEverySource(t *testing.T) {
	t.Parallel()
	syncer := newFakeDemandSyncer()
	other := &crossReplicaSource{
		spec: fwkdl.CrossReplicaSpec{
			StateKey:  "other",
			Read:      func(string) fwkdl.Cloneable { return &bandDemand{} },
			Aggregate: aggregateBandDemand,
		},
		ids: func() []string { return []string{"a", "b"} },
	}
	p := newPublisher(syncer, []*crossReplicaSource{newPriorityBandDemandSource(twoBands(), "ns/pool", nil), other},
		time.Hour, time.Second, clock.RealClock{})

	p.publishAll(context.Background())

	assert.Equal(t, []string{key0, key100, "other:a", "other:b"}, syncer.setKeys())
}

func TestPublisher_NonPositiveDurationsUseDefaults(t *testing.T) {
	t.Parallel()
	p := NewPublisher(newFakeDemandSyncer(), twoBands(), "ns/pool", "pool", 0, -time.Second, clock.RealClock{})

	assert.Equal(t, 200*time.Millisecond, p.interval)
	assert.Equal(t, time.Second, p.publishTimeout)
}

func TestPublisher_AggregateSumsReplicas(t *testing.T) {
	t.Parallel()
	got := aggregateBandDemand([]any{&bandDemand{Requests: 3, Bytes: 300, Dispatching: 1},
		&bandDemand{Requests: 5, Bytes: 500, Dispatching: 2}, "ignored"})

	assert.Equal(t, &bandDemand{Requests: 8, Bytes: 800, Dispatching: 3}, got)
}

func TestPublisher_AggregateSaturates(t *testing.T) {
	t.Parallel()
	got := aggregateBandDemand([]any{&bandDemand{Requests: math.MaxUint64, Bytes: math.MaxUint64 - 1, Dispatching: 7},
		&bandDemand{Requests: 1, Bytes: 2, Dispatching: math.MaxUint64}})

	assert.Equal(t, &bandDemand{Requests: math.MaxUint64, Bytes: math.MaxUint64, Dispatching: math.MaxUint64}, got)

	snapshot := aggregateBandSnapshot([]any{&bandSnapshot{Bands: []bandState{{Requests: math.MaxUint64, WaitCount: 1}}},
		&bandSnapshot{Bands: []bandState{{Requests: 1, WaitCount: math.MaxUint64}}}})
	assert.Equal(t, &bandSnapshot{Bands: []bandState{{Requests: math.MaxUint64, WaitCount: math.MaxUint64}}}, snapshot)
}
