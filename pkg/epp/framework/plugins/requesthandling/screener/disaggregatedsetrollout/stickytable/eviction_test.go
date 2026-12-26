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

// A full shard and a key whose assignment a peer holds.

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
)

// peerHolds returns a syncer whose peers hold key on v2, last used at usedAt.
func peerHolds(key uint64, usedAt time.Time) peerSyncer {
	return peerSyncer{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		peer:        Shard{key: {Revision: "v2", AssignedAt: usedAt.UnixNano(), Replica: 'b', UsedAt: usedAt.UnixNano()}},
	}
}

func TestAPeerAssignedSessionInUseOnAFullShardStaysLive(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	mustAssign(t, table, 0, always, pick("v1"))
	c.advance(10 * time.Second)
	// The peer never sees the session again, so its copy expires after one
	// idle TTL.
	syncer := peerHolds(Shards, c.t)
	if rev, _, err := table.Assign(context.Background(), syncer, Shards, always, pick("v3")); rev != "v2" || err != nil {
		t.Fatalf("the first use of a session in use got %q %v, want the peer's v2 stored", rev, err)
	}
	if _, ok := table.Lookup(nil, 0); ok || table.Len() != 1 {
		t.Fatalf("the shard holds key 0 or %d entries beside the session in use, past its capacity", table.Len())
	}
	// The session is used on this replica only, every 20s for three idle
	// TTLs.
	for i := range 9 {
		rev, reused, err := table.Assign(context.Background(), syncer, Shards, always, pick("v3"))
		if rev != "v2" || !reused || err != nil {
			t.Fatalf("use %d of a session in use got %q reused=%v %v, want the peer's v2 reused", i, rev, reused, err)
		}
		c.advance(20 * time.Second)
	}
}

func TestARepickOnAFullShardIsStoredAndDoesNotRevert(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	mustAssign(t, table, 0, always, pick("v1"))
	c.advance(10 * time.Second)
	ctx := context.Background()
	// v2 loses coverage, so the peer's assignment is picked again.
	rev, reused, err := table.Assign(ctx, peerHolds(Shards, c.t), Shards, except("v2"), pick("v3"))
	if rev != "v3" || reused || err != nil {
		t.Fatalf("the re-pick got %q reused=%v %v, want v3 stored", rev, reused, err)
	}
	// v2 is covered again, and the peer still uses its own copy.
	c.advance(time.Second)
	rev, reused, err = table.Assign(ctx, peerHolds(Shards, c.t), Shards, always, pick("v4"))
	if rev != "v3" || !reused || err != nil {
		t.Fatalf("after the re-pick the key got %q reused=%v %v, want the re-pick v3 kept", rev, reused, err)
	}
}

func TestANewKeyOnAFullShardDoesNotEvict(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', Shards) // one entry per shard
	mustAssign(t, table, 0, always, pick("v1"))
	c.advance(30 * time.Second)
	for name, covered := range map[string]func(string) bool{"first assignment": always, "re-pick of no entry": except("v1")} {
		if rev, _, err := table.Assign(context.Background(), nil, Shards, covered, pick("v2")); rev != "v2" || !errors.Is(err, ErrFull) {
			t.Fatalf("%s: a new key got %q %v, want v2 and ErrFull", name, rev, err)
		}
		if _, ok := table.Lookup(nil, 0); !ok {
			t.Fatalf("%s: a new key evicted key 0", name)
		}
	}
}

func TestEvictionTakesTheLeastRecentlyUsedEntry(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 2*Shards) // two entries per shard
	mustAssign(t, table, Shards, always, pick("v1"))
	c.advance(5 * time.Second)
	mustAssign(t, table, 0, always, pick("v1"))
	c.advance(5 * time.Second)
	if _, _, err := table.Assign(context.Background(), peerHolds(2*Shards, c.t), 2*Shards, always, pick("v3")); err != nil {
		t.Fatalf("a session in use did not take the least recently used slot: %v", err)
	}
	if _, ok := table.Lookup(nil, Shards); ok {
		t.Fatal("the least recently used entry was kept")
	}
	if _, ok := table.Lookup(nil, 0); !ok {
		t.Fatal("an entry used more recently than another was evicted")
	}
}

func TestEvictionAmongEntriesUsedTogetherTakesTheSmallestKey(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 2*Shards) // two entries per shard
	mustAssign(t, table, Shards, always, pick("v1"))
	mustAssign(t, table, 0, always, pick("v1"))
	c.advance(5 * time.Second)
	if _, _, err := table.Assign(context.Background(), peerHolds(2*Shards, c.t), 2*Shards, always, pick("v3")); err != nil {
		t.Fatal(err)
	}
	if _, ok := table.Lookup(nil, 0); ok {
		t.Fatal("of two entries used together, key 0 was kept")
	}
	if _, ok := table.Lookup(nil, Shards); !ok {
		t.Fatalf("of two entries used together, key %d was evicted", Shards)
	}
}

func TestAShardWithNoCapacityStoresNoPeerAssignment(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	// The remainder of 63 sessions gives shards 00 to 3e one slot each and
	// shard 3f none.
	table := newTable(c, 'a', Shards-1)
	const key = Shards - 1
	rev, reused, err := table.Assign(context.Background(), peerHolds(key, c.t), key, always, pick("v3"))
	if rev != "v2" || !reused || !errors.Is(err, ErrFull) || table.Len() != 0 {
		t.Fatalf("key %d got %q reused=%v %v with %d entries stored, want the peer's v2, ErrFull and nothing stored",
			key, rev, reused, err, table.Len())
	}
}
