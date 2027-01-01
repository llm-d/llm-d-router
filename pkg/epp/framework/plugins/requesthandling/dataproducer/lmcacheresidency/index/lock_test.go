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

// keysOf returns n keys and a snapshot that has each key in the L1 of server.
func keysOf(n int, server string) ([]Key, []coord.KeyPlacements) {
	keys := make([]Key, n)
	snap := make([]coord.KeyPlacements, n)
	for i := range n {
		var d [32]byte
		d[0], d[1], d[2] = byte(i), byte(i>>8), 1
		keys[i] = Key{ModelName: model, KVRank: rank1, Hash: d}
		snap[i] = coord.KeyPlacements{Key: coord.ObjectKey{ChunkHashHex: keys[i].Hash.Hex(), ModelName: model, KVRank: rank1}, Placements: []coord.Placement{onL1(server)}}
	}
	return keys, snap
}

// A lookup that waits in the store does not stop the snapshots or other
// readers of the server state, and it ends with its context.
func TestLookupHoldsNoLockDuringTheStoreCall(t *testing.T) {
	ix, kv := newSlowIndex(t)
	a := "ns:e:a"
	ix.ApplySnapshot([]coord.KeyPlacements{held(1, onL1(a))})
	kv.holdLookup = make(chan struct{})

	ctx, cancel := context.WithCancel(context.Background())
	result := make(chan error, 1)
	go func() {
		_, err := ix.LookupPlacements(ctx, Query{Keys: [][]Key{{key(1)}}, Servers: []string{a}})
		result <- err
	}()
	<-kv.entered // the lookup waits in the store

	within(t, "SetInstances", func() { ix.SetInstances([]coord.Instance{{InstanceID: a, IP: "10.0.0.1"}}) })
	within(t, "Server", func() { _ = ix.Server(a) })
	within(t, "Stats", func() { _ = ix.Stats() })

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

// A snapshot that waits in the store does not stop the lookups.
func TestWriteHoldsNoLockThatALookupTakes(t *testing.T) {
	ix, kv := newSlowIndex(t)
	a := "ns:e:a"
	ix.ApplySnapshot([]coord.KeyPlacements{held(1, onL1(a))})
	kv.holdAdd = make(chan struct{})

	applied := make(chan struct{})
	go func() {
		ix.ApplySnapshot([]coord.KeyPlacements{held(1, onL1(a)), held(2, onL1(a))})
		close(applied)
	}()
	<-kv.entered // the snapshot waits in the store

	within(t, "LookupPlacements", func() {
		r := ix.read(t, Query{Keys: [][]Key{{key(1)}, {key(2)}}, Servers: []string{a}})
		if r.runs(l1Location(a)) != "0-1" {
			t.Errorf("lookup during the write = %+v, want 1 chunk in cpu", r)
		}
	})

	close(kv.holdAdd)
	<-applied
	if r := ix.read(t, Query{Keys: [][]Key{{key(1)}, {key(2)}}, Servers: []string{a}}); r.runs(l1Location(a)) != "0-2" {
		t.Errorf("lookup after the write = %+v, want 2 chunks in cpu", r.Runs)
	}
}

// The store gets the keys in batches, not one call for each key.
func TestStoreCallsAreBatched(t *testing.T) {
	ix, kv := newSlowIndex(t)
	a := "ns:e:a"
	const n = 2500
	keys, snap := keysOf(n, a)

	ix.ApplySnapshot(snap)
	if adds, total := kv.adds.Load(), kv.addKeys.Load(); adds != 3 || total != n {
		t.Fatalf("a snapshot of %d keys: %d Add calls with %d keys, want 3 calls", n, adds, total)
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
	if r := ix.read(t, Query{Keys: chunks, Servers: []string{a}}); r.runs(l1Location(a)) != "0-100" {
		t.Fatalf("lookup = %+v, want 100 chunks", r.Runs)
	}
	if got := kv.lookups.Load(); got != 1 {
		t.Fatalf("a request made %d Lookup calls, want 1", got)
	}

	// a second snapshot with the same keys makes no call of the store
	kv.adds.Store(0)
	kv.lookups.Store(0)
	ix.ApplySnapshot(snap)
	if adds, evicts, lookups := kv.adds.Load(), kv.evicts.Load(), kv.lookups.Load(); adds != 0 || evicts != 0 || lookups != 0 {
		t.Fatalf("an equal snapshot of %d keys: %d Add, %d Evict and %d Lookup calls, want 0", n, adds, evicts, lookups)
	}
	if st := ix.Stats(); st.Keys != n {
		t.Fatalf("keys = %d, want %d", st.Keys, n)
	}

	// a snapshot without the first 1000 keys removes them, in one call
	ix.ApplySnapshot(snap[1000:])
	if evicts, total := kv.evicts.Load(), kv.evictKeys.Load(); evicts != 1 || total != 1000 {
		t.Fatalf("a snapshot with 1000 keys less: %d Evict calls with %d keys, want 1 call with 1000 keys", evicts, total)
	}
	if st := ix.Stats(); st.Keys != n-1000 {
		t.Fatalf("keys = %d after the smaller snapshot, want %d", st.Keys, n-1000)
	}
	if r := ix.read(t, Query{Keys: [][]Key{{keys[0]}}, Servers: []string{a}}); len(r.Runs) != 0 {
		t.Fatalf("a key that the snapshot does not have stays: %+v", r.Runs)
	}
}

// A lookup with no usable server makes no call of the store.
func TestLookupWithNoUsableServerMakesNoStoreCall(t *testing.T) {
	ix, kv := newSlowIndex(t)
	r := ix.read(t, Query{Keys: [][]Key{{key(1)}}, Servers: []string{"ns:e:none"}})
	if !r.Servers["ns:e:none"].Unknown || kv.lookups.Load() != 0 {
		t.Fatalf("result = %+v, Lookup calls = %d", r, kv.lookups.Load())
	}
}
