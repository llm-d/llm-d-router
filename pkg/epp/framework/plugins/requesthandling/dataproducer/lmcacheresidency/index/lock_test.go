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

package index

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/lmcacheresidency/coord"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// slowKV is a KV-block index whose Lookup or Add calls wait, as a network
// call does. It counts the calls.
type slowKV struct {
	kvblock.Index
	// holdLookup and holdAdd, when not nil, stop a call until they are closed
	// or until the context of the call ends.
	holdLookup, holdAdd chan struct{}
	// entered gets one value when a call starts to wait.
	entered                 chan struct{}
	lookups, adds, evicts   atomic.Int64
	lookupKeys, addKeys     atomic.Int64
	evictKeys, longestBatch atomic.Int64
}

func (s *slowKV) wait(ctx context.Context, hold chan struct{}) error {
	if hold == nil {
		return nil
	}
	select {
	case s.entered <- struct{}{}:
	default:
	}
	select {
	case <-hold:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (s *slowKV) batch(n int) {
	if int64(n) > s.longestBatch.Load() {
		s.longestBatch.Store(int64(n))
	}
}

func (s *slowKV) Lookup(ctx context.Context, keys []kvblock.BlockHash, pods sets.Set[string]) (map[kvblock.BlockHash][]kvblock.PodEntry, error) {
	s.lookups.Add(1)
	s.lookupKeys.Add(int64(len(keys)))
	s.batch(len(keys))
	if err := s.wait(ctx, s.holdLookup); err != nil {
		return nil, err
	}
	return s.Index.Lookup(ctx, keys, pods)
}

func (s *slowKV) Add(ctx context.Context, engineKeys, requestKeys []kvblock.BlockHash, entries []kvblock.PodEntry, geometry ...kvblock.EngineGeometry) error {
	s.adds.Add(1)
	s.addKeys.Add(int64(len(requestKeys)))
	s.batch(len(requestKeys))
	if err := s.wait(ctx, s.holdAdd); err != nil {
		return err
	}
	return s.Index.Add(ctx, engineKeys, requestKeys, entries, geometry...)
}

func (s *slowKV) Evict(ctx context.Context, keyType kvblock.KeyType, keys []kvblock.BlockHash, entries []kvblock.PodEntry) error {
	s.evicts.Add(1)
	s.evictKeys.Add(int64(len(keys)))
	s.batch(len(keys))
	return s.Index.Evict(ctx, keyType, keys, entries)
}

func newSlowIndex(t *testing.T) (*Index, *slowKV) {
	t.Helper()
	kv := &slowKV{Index: newKV(t), entered: make(chan struct{}, 1)}
	ix := New(kv, TierNames{})
	return ix, kv
}

// within fails the test when f does not return in one second.
func within(t *testing.T, what string, f func()) {
	t.Helper()
	done := make(chan struct{})
	go func() { f(); close(done) }()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatalf("%s did not return: a lock is held during a call of the store", what)
	}
}

// keysOf returns n keys and their store entries.
func keysOf(n int) ([]Key, []coord.EventEntry) {
	keys := make([]Key, n)
	entries := make([]coord.EventEntry, n)
	for i := range n {
		var d [32]byte
		d[0], d[1], d[2] = byte(i), byte(i>>8), 1
		keys[i] = Key{ModelName: model, KVRank: rank1, Hash: d}
		entries[i] = coord.EventEntry{Key: coord.ObjectKey{ChunkHashHex: keys[i].Hash.Hex(), ModelName: model, KVRank: rank1}, SizeBytes: 1}
	}
	return keys, entries
}

// A lookup that waits in the store does not stop the feed or other readers
// of the server state, and it ends with its context.
func TestLookupHoldsNoLockDuringTheStoreCall(t *testing.T) {
	ix, kv := newSlowIndex(t)
	a := "ns:e:a"
	ix.ApplyBatch(batch(a, 1, 1, coord.EventStore, coord.TierL1, "", false, entry(1, 1)))
	kv.holdLookup = make(chan struct{})

	ctx, cancel := context.WithCancel(context.Background())
	result := make(chan error, 1)
	go func() {
		_, err := ix.LookupByTier(ctx, Query{Keys: [][]Key{{key(1)}}, Servers: []string{a}})
		result <- err
	}()
	<-kv.entered // the lookup waits in the store

	within(t, "SetInstances", func() { ix.SetInstances([]coord.Instance{{InstanceID: a, IP: "10.0.0.1"}}) })
	within(t, "ApplyBatch", func() {
		ix.ApplyBatch(batch(a, 1, 2, coord.EventStore, coord.TierL1, "", false, entry(2, 1)))
	})
	within(t, "Server", func() { _ = ix.Server(a) })

	cancel()
	select {
	case err := <-result:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("lookup error = %v, want the error of the context", err)
		}
	case <-time.After(time.Second):
		t.Fatal("the lookup did not end with its context")
	}
}

// A batch that waits in the store does not stop the lookups.
func TestWriteHoldsNoLockThatALookupTakes(t *testing.T) {
	ix, kv := newSlowIndex(t)
	a := "ns:e:a"
	ix.ApplyBatch(batch(a, 1, 1, coord.EventStore, coord.TierL1, "", false, entry(1, 1)))
	kv.holdAdd = make(chan struct{})

	applied := make(chan ApplyResult, 1)
	go func() {
		applied <- ix.ApplyBatch(batch(a, 1, 2, coord.EventStore, coord.TierL1, "", false, entry(2, 1)))
	}()
	<-kv.entered // the batch waits in the store

	within(t, "LookupByTier", func() {
		m := ix.tiers(t, Query{Keys: [][]Key{{key(1)}, {key(2)}}, Servers: []string{a}})
		if m[a].Chunks["cpu"] != 1 {
			t.Errorf("lookup during the write = %+v, want 1 chunk in cpu", m[a])
		}
	})

	close(kv.holdAdd)
	if r := <-applied; r != Applied {
		t.Fatalf("batch = %s", r)
	}
	if m := ix.tiers(t, Query{Keys: [][]Key{{key(1)}, {key(2)}}, Servers: []string{a}}); m[a].Chunks["cpu"] != 2 {
		t.Errorf("lookup after the write = %+v, want 2 chunks in cpu", m[a])
	}
}

// The store gets the keys in batches, not one call for each key.
func TestStoreCallsAreBatched(t *testing.T) {
	ix, kv := newSlowIndex(t)
	a := "ns:e:a"
	const n = 2500
	keys, entries := keysOf(n)

	ix.ApplyBatch(batch(a, 1, 1, coord.EventStore, coord.TierL1, "", false, entries...))
	if adds, total := kv.adds.Load(), kv.addKeys.Load(); adds != 3 || total != n {
		t.Fatalf("a store batch of %d keys: %d Add calls with %d keys, want 3 calls", n, adds, total)
	}
	if kv.longestBatch.Load() > storeBatch {
		t.Fatalf("longest call = %d keys, want at most %d", kv.longestBatch.Load(), storeBatch)
	}

	// one lookup for a request, with all keys of the prompt
	chunks := make([][]Key, 100)
	for i := range chunks {
		chunks[i] = []Key{keys[i]}
	}
	kv.lookups.Store(0)
	if m := ix.tiers(t, Query{Keys: chunks, Servers: []string{a}}); m[a].Chunks["cpu"] != 100 {
		t.Fatalf("lookup = %+v, want 100 chunks", m[a])
	}
	if got := kv.lookups.Load(); got != 1 {
		t.Fatalf("a request made %d Lookup calls, want 1", got)
	}

	// a snapshot with the same keys: the Add calls are in batches, and the
	// check of the old keys is in batches
	snap := make([]coord.KeyPlacements, n)
	for i := range snap {
		snap[i] = coord.KeyPlacements{Key: entries[i].Key, Placements: []coord.Placement{{InstanceID: a, Incarnation: 1, Tier: coord.TierL1}}}
	}
	kv.adds.Store(0)
	kv.lookups.Store(0)
	ix.ApplySnapshot(snap)
	if adds, lookups := kv.adds.Load(), kv.lookups.Load(); adds != 3 || lookups != 3 {
		t.Fatalf("a snapshot of %d keys: %d Add calls and %d Lookup calls, want 3 and 3", n, adds, lookups)
	}
	if st := ix.Stats(); st.Keys != n {
		t.Fatalf("keys = %d, want %d", st.Keys, n)
	}

	// a delete batch: one Evict call for each batch of keys
	kv.evicts.Store(0)
	ix.ApplyBatch(batch(a, 1, 2, coord.EventDelete, coord.TierL1, "", false, entries[:1000]...))
	if got := kv.evicts.Load(); got != 1 {
		t.Fatalf("a delete batch of 1000 keys made %d Evict calls, want 1", got)
	}
	if st := ix.Stats(); st.Keys != n-1000 {
		t.Fatalf("keys = %d after the delete, want %d", st.Keys, n-1000)
	}
}

// A lookup with no usable server makes no call of the store.
func TestLookupWithNoUsableServerMakesNoStoreCall(t *testing.T) {
	ix, kv := newSlowIndex(t)
	m := ix.tiers(t, Query{Keys: [][]Key{{key(1)}}, Servers: []string{"ns:e:none"}})
	if !m["ns:e:none"].Unknown || kv.lookups.Load() != 0 {
		t.Fatalf("match = %+v, Lookup calls = %d", m, kv.lookups.Load())
	}
}
