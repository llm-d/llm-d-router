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

package stickytable

import (
	"bytes"
	"context"
	"encoding/gob"
	"sync"
	"testing"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
)

type clock struct{ t time.Time }

func newClock() *clock                   { return &clock{t: time.Unix(1000, 0)} }
func (c *clock) now() time.Time          { return c.t }
func (c *clock) advance(d time.Duration) { c.t = c.t.Add(d) }

// newTable returns a table with an IdleTTL of 1m, a Timeout of 1s and the
// default RefreshInterval of 1s, so a decision replaces an assignment 64s
// after its last use.
func newTable(now func() time.Time, replica uint64, maxSessions int) *Table {
	return New(Config{StateKey: "test", Replica: replica, IdleTTL: time.Minute, MaxSessions: maxSessions, Timeout: time.Second, Now: now})
}

// madeAt returns an assignment made and last used at at.
func madeAt(at time.Time, revision string, generation, replica uint64) Entry {
	return Entry{Revision: revision, Generation: generation, AssignedAt: at.UnixNano(), Replica: replica, UsedAt: at.UnixNano()}
}

func always(string) bool { return true }

func except(revision string) func(string) bool {
	return func(r string) bool { return r != revision }
}

func pick(revision string) func() string { return func() string { return revision } }

// pickEach returns a pick of each revision in turn.
func pickEach(revisions ...string) func() string {
	return func() string {
		next := revisions[0]
		revisions = revisions[1:]
		return next
	}
}

// mustAssign assigns key, with picked as its pick, and fails the test unless
// it gets want without an error.
// It returns whether an existing assignment was reused.
func mustAssign(t testing.TB, table *Table, syncer fwkdl.CrossReplicaSyncer, key uint64, covered func(string) bool, picked, want string) bool {
	t.Helper()
	revision, reused, err := table.Assign(context.Background(), syncer, key, covered, pick(picked))
	if revision != want || err != nil {
		t.Fatalf("key %d got %q %v, want %s", key, revision, err, want)
	}
	return reused
}

func mustPublish(t testing.TB, table *Table, syncer fwkdl.CrossReplicaSyncer) {
	t.Helper()
	if err := table.Publish(context.Background(), syncer); err != nil {
		t.Fatal(err)
	}
}

// lookup returns the live assignment of key, merging this replica's entry with
// the peers' shard the syncer last received.
func lookup(table *Table, syncer fwkdl.CrossReplicaSyncer, key uint64) (Entry, bool) {
	peer, hasPeer := table.peerEntry(syncer, key)
	return table.current(key, peer, hasPeer, table.now(), table.cfg.IdleTTL)
}

// wantStored checks the live assignment this replica holds for key.
func wantStored(t *testing.T, table *Table, key uint64, revision string, generation uint64) {
	t.Helper()
	if entry, ok := lookup(table, nil, key); !ok || entry.Revision != revision || entry.Generation != generation {
		t.Fatalf("the table holds %+v %v for key %d, want %s at generation %d", entry, ok, key, revision, generation)
	}
}

// wantNotStored checks that this replica holds no live assignment for key.
func wantNotStored(t *testing.T, table *Table, key uint64) {
	t.Helper()
	if entry, ok := lookup(table, nil, key); ok {
		t.Fatalf("the table holds %+v for key %d, want nothing", entry, key)
	}
}

// fakeSyncer is a syncer whose replicas share a store.
// It sends with Set, and batchSyncer adds SetBatch.
type fakeSyncer struct {
	*local.LocalSyncer
	mu sync.Mutex
	// peers holds the peers' shards by shard ID.
	peers map[string]Shard
	// names are the names GetOrSet was called with.
	names []string
	// during, when set, runs inside GetOrSet before the store is read, and an
	// error it returns fails the call.
	during func(ctx context.Context) error
	// sent holds the shard IDs of each send.
	sent [][]string
	// wire holds the last value sent of each shard, as a syncer encodes it.
	wire map[string][]byte
	// bytes counts what was sent.
	bytes int
	// sending, when set, runs inside each send after the shards are read, and
	// an error it returns for a shard fails that shard.
	sending func(ctx context.Context, id string) error
}

func newFakeSyncer() *fakeSyncer {
	return &fakeSyncer{LocalSyncer: local.NewLocalSyncer("fake", "fake"), wire: map[string][]byte{}}
}

// setPeer has a peer publish entries, in every shard.
func (s *fakeSyncer) setPeer(entries Shard) {
	peers := map[string]Shard{}
	for i := range Shards {
		peers[shardID(i)] = Shard{}
	}
	for key, entry := range entries {
		peers[ShardID(key)][key] = entry
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.peers = peers
}

func (s *fakeSyncer) PeerSnapshot(spec fwkdl.CrossReplicaSpec, id string) (any, uint64, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if shard, ok := s.peers[id]; ok {
		return shard, 1, true
	}
	return spec.Aggregate(nil), 1, true
}

func (s *fakeSyncer) GetOrSet(ctx context.Context, key fwkdl.StateKey, name string, candidate any) (any, bool, error) {
	s.mu.Lock()
	s.names = append(s.names, name)
	during := s.during
	s.mu.Unlock()
	if during != nil {
		if err := during(ctx); err != nil {
			return nil, false, err
		}
	}
	return s.LocalSyncer.GetOrSet(ctx, key, name, candidate)
}

// send reads the shards, runs sending, and then stores what it read.
func (s *fakeSyncer) send(ctx context.Context, spec fwkdl.CrossReplicaSpec, ids []string) map[string]error {
	read, failed := map[string][]byte{}, map[string]error{}
	for _, id := range ids {
		var buf bytes.Buffer
		if err := gob.NewEncoder(&buf).Encode(spec.Read(id)); err != nil {
			failed[id] = err
			continue
		}
		read[id] = buf.Bytes()
	}
	s.mu.Lock()
	s.sent = append(s.sent, ids)
	sending := s.sending
	s.mu.Unlock()
	for _, id := range ids {
		if sending != nil {
			if err := sending(ctx, id); err != nil {
				failed[id] = err
				continue
			}
		}
		s.mu.Lock()
		s.wire[id] = read[id]
		s.bytes += len(read[id])
		s.mu.Unlock()
	}
	return failed
}

func (s *fakeSyncer) Set(ctx context.Context, spec fwkdl.CrossReplicaSpec, id string) error {
	return s.send(ctx, spec, []string{id})[id]
}

// takeSent returns the shard IDs sent since the last call.
func (s *fakeSyncer) takeSent() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	var ids []string
	for _, batch := range s.sent {
		ids = append(ids, batch...)
	}
	s.sent = nil
	return ids
}

// received returns what a peer decodes from the shards sent.
func (s *fakeSyncer) received(t *testing.T) Shard {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	all := Shard{}
	for id, encoded := range s.wire {
		var shard Shard
		if err := gob.NewDecoder(bytes.NewReader(encoded)).Decode(&shard); err != nil {
			t.Fatal(err)
		}
		for key, entry := range shard {
			if ShardID(key) != id {
				t.Fatalf("shard %s was sent with key %d", id, key)
			}
			all[key] = entry
		}
	}
	return all
}

// batchSyncer is a fakeSyncer that sends with SetBatch.
type batchSyncer struct{ *fakeSyncer }

func (s batchSyncer) SetBatch(ctx context.Context, spec fwkdl.CrossReplicaSpec, ids []string, timeout time.Duration) map[string]error {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	return s.send(ctx, spec, ids)
}
