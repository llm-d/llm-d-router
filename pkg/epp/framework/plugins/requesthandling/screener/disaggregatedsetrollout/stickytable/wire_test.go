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

// What Publish sends, read back by another table.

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

// wire keeps what a table sent, encoded and decoded as a syncer sends it.
type wire struct {
	mu       sync.Mutex
	stateKey fwkdl.StateKey
	stateTTL time.Duration
	sent     map[string]Shard
}

func (w *wire) record(spec fwkdl.CrossReplicaSpec, id string) error {
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(spec.Read(id)); err != nil {
		return err
	}
	var shard Shard
	if err := gob.NewDecoder(&buf).Decode(&shard); err != nil {
		return err
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.sent == nil {
		w.sent = map[string]Shard{}
	}
	w.stateKey, w.stateTTL, w.sent[id] = spec.StateKey, spec.StateTTL, shard
	return nil
}

// PeerSnapshot serves what was sent to a peer that reads it.
func (w *wire) PeerSnapshot(_ fwkdl.CrossReplicaSpec, id string) (any, uint64, bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	shard, ok := w.sent[id]
	return shard, 1, ok
}

// batchWire sends with SetBatch, and its peers hold peer.
type batchWire struct {
	*local.LocalSyncer
	w    *wire
	peer Shard
}

func (s *batchWire) SetBatch(_ context.Context, spec fwkdl.CrossReplicaSpec, ids []string, _ time.Duration) map[string]error {
	failures := map[string]error{}
	for _, id := range ids {
		if err := s.w.record(spec, id); err != nil {
			failures[id] = err
		}
	}
	return failures
}

func (s *batchWire) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return s.peer, 1, true
}

// setWire sends with Set, and its peers hold peer.
type setWire struct {
	*local.LocalSyncer
	w    *wire
	peer Shard
}

func (s *setWire) Set(_ context.Context, spec fwkdl.CrossReplicaSpec, id string) error {
	return s.w.record(spec, id)
}

func (s *setWire) PeerSnapshot(fwkdl.CrossReplicaSpec, string) (any, uint64, bool) {
	return s.peer, 1, true
}

// receiver reads what a wire carried as its peers' shards.
type receiver struct {
	*local.LocalSyncer
	*wire
}

func TestPublishSendsTheTableToAnotherTable(t *testing.T) {
	for name, newSyncer := range map[string]func(w *wire, peer Shard) fwkdl.CrossReplicaSyncer{
		"set_batch": func(w *wire, peer Shard) fwkdl.CrossReplicaSyncer {
			return &batchWire{LocalSyncer: local.NewLocalSyncer("l", "a"), w: w, peer: peer}
		},
		"set": func(w *wire, peer Shard) fwkdl.CrossReplicaSyncer {
			return &setWire{LocalSyncer: local.NewLocalSyncer("l", "a"), w: w, peer: peer}
		},
	} {
		t.Run(name, func(t *testing.T) {
			c := &clock{t: time.Unix(1000, 0)}
			a, b := newTable(c, 'a', 1024), newTable(c, 'b', 1024)
			mustAssign(t, a, 7, always, pick("v1"))
			// A third replica holds key 9, and a adopts it on its first
			// publish.
			now := c.t.UnixNano()
			var w wire
			syncer := newSyncer(&w, Shard{9: {Revision: "v2", AssignedAt: now, Replica: 'c', UsedAt: now}})
			ctx := context.Background()
			if err := a.Publish(ctx, syncer); err != nil {
				t.Fatal(err)
			}
			// The next refresh sends the adopted entry too.
			c.advance(time.Second)
			if err := a.Publish(ctx, syncer); err != nil {
				t.Fatal(err)
			}
			if w.stateKey != "test" || w.stateTTL != 3*time.Second {
				t.Fatalf("sent under %q with state TTL %s, want %q and 3s", w.stateKey, w.stateTTL, "test")
			}
			got := &receiver{LocalSyncer: local.NewLocalSyncer("l", "b"), wire: &w}
			for key, want := range map[uint64]string{7: "v1", 9: "v2"} {
				if entry, ok := b.Lookup(got, key); !ok || entry.Revision != want {
					t.Fatalf("another table read key %d as %+v %v from what was sent, want %s", key, entry, ok, want)
				}
			}
		})
	}
}
