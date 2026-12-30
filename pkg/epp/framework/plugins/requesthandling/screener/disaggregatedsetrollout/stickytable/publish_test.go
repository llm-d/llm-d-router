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

// What Publish sends to peers and adopts from them.

import (
	"context"
	"errors"
	"slices"
	"testing"
	"testing/synctest"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// eachSender runs test with a syncer that sends with Set and with one that
// sends with SetBatch.
func eachSender(t *testing.T, test func(t *testing.T, fake *fakeSyncer, syncer fwkdl.CrossReplicaSyncer)) {
	t.Run("set", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			fake := newFakeSyncer()
			test(t, fake, fake)
		})
	})
	t.Run("set_batch", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			fake := newFakeSyncer()
			test(t, fake, batchSyncer{fake})
		})
	})
}

func TestPublishSendsTheTableToAnotherTable(t *testing.T) {
	eachSender(t, func(t *testing.T, fake *fakeSyncer, syncer fwkdl.CrossReplicaSyncer) {
		a, b := newTable(time.Now, 1, 1024), newTable(time.Now, 2, 1024)
		mustAssign(t, a, nil, 7, always, "v1", "v1")
		// A third replica holds key 9.
		fake.setPeer(Shard{9: madeAt(time.Now(), "v2", 0, 3)})
		mustPublish(t, a, syncer)
		// The next refresh passes the adopted entry on, so it survives the
		// replica that made it.
		time.Sleep(time.Second)
		mustPublish(t, a, syncer)
		// A peer keeps the shards through two missed refreshes.
		if ttl := a.Spec().StateTTL; ttl != 3*time.Second {
			t.Fatalf("the shards were sent with a state TTL of %s, want 3s", ttl)
		}
		received := newFakeSyncer()
		received.setPeer(fake.received(t))
		mustPublish(t, b, received)
		wantStored(t, b, 7, "v1", 0)
		wantStored(t, b, 9, "v2", 0)
	})
}

func TestPublishSendsChangedShardsBetweenRefreshes(t *testing.T) {
	eachSender(t, func(t *testing.T, fake *fakeSyncer, syncer fwkdl.CrossReplicaSyncer) {
		table := newTable(time.Now, 1, 1024) // RefreshInterval is 1s
		mustAssign(t, table, nil, 1, always, "v1", "v1")
		publish := func(step string, want ...string) {
			t.Helper()
			mustPublish(t, table, syncer)
			sent := fake.takeSent()
			if slices.Sort(sent); !slices.Equal(sent, want) {
				t.Fatalf("%s sent the shards %v, want %v", step, sent, want)
			}
			time.Sleep(250 * time.Millisecond)
		}
		publish("the first publish", table.shardIDs...)
		// Traffic of known sessions must not resend their shards.
		mustAssign(t, table, nil, 1, always, "v2", "v1")
		fake.setPeer(Shard{5: madeAt(time.Now(), "v1", 0, 2)})
		publish("a use and an adoption")
		mustAssign(t, table, nil, 7, always, "v1", "v1")
		mustAssign(t, table, nil, 1, except("v1"), "v2", "v2")
		publish("a new session and a re-pick", ShardID(1), ShardID(7))
		publish("a publish with nothing new")
		publish("the refresh after 1s", table.shardIDs...)
	})
}

// TestAShardThatWasNotSentIsSentAgain covers a failed send, a send that hangs
// until the Timeout or until the publish is cancelled, and a change made
// while its shard is sent.
func TestAShardThatWasNotSentIsSentAgain(t *testing.T) {
	for _, tc := range []struct {
		name    string
		sending func(ctx context.Context, table *Table) error
		elapsed time.Duration
		want    error
	}{
		{name: "failed", sending: func(context.Context, *Table) error { return errDown }, want: errDown},
		{name: "timeout", elapsed: time.Second, want: context.DeadlineExceeded, sending: func(ctx context.Context, _ *Table) error {
			<-ctx.Done()
			return ctx.Err()
		}},
		{name: "cancelled", elapsed: 100 * time.Millisecond, want: context.Canceled, sending: func(ctx context.Context, _ *Table) error {
			<-ctx.Done()
			return ctx.Err()
		}},
		{name: "changed_meanwhile", sending: func(_ context.Context, table *Table) error {
			_, _, err := table.Assign(context.Background(), nil, 7, except("v1"), pick("v2"))
			return err
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			eachSender(t, func(t *testing.T, fake *fakeSyncer, syncer fwkdl.CrossReplicaSyncer) {
				table := newTable(time.Now, 1, 1024) // Timeout is 1s
				mustAssign(t, table, nil, 7, always, "v1", "v1")
				fake.sending = func(ctx context.Context, id string) error {
					// Two shards share the fate, and their sends share one Timeout.
					if id == ShardID(7) || id == ShardID(8) {
						return tc.sending(ctx, table)
					}
					return nil
				}
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				if errors.Is(tc.want, context.Canceled) {
					time.AfterFunc(tc.elapsed, cancel)
				}
				start := time.Now()
				if err := table.Publish(ctx, syncer); !errors.Is(err, tc.want) || time.Since(start) != tc.elapsed {
					t.Fatalf("Publish = %v after %s, want %v after %s", err, time.Since(start), tc.want, tc.elapsed)
				}
				fake.sending = nil
				fake.takeSent()
				want, _ := lookup(table, nil, 7)
				// Less than a RefreshInterval may have passed, and the shard is
				// due all the same.
				mustPublish(t, table, syncer)
				if got := fake.received(t)[7]; got != want || !slices.Contains(fake.takeSent(), ShardID(7)) {
					t.Fatalf("the next publish left peers with %+v, want %+v", got, want)
				}
			})
		})
	}
}

// TestALaterPublishIsNotOverwrittenByAnEarlierOne starts a second publish
// while the first one still sends the shard it read before a re-pick.
func TestALaterPublishIsNotOverwrittenByAnEarlierOne(t *testing.T) {
	eachSender(t, func(t *testing.T, fake *fakeSyncer, syncer fwkdl.CrossReplicaSyncer) {
		table := newTable(time.Now, 1, 1024)
		mustAssign(t, table, nil, 7, always, "v1", "v1")
		fake.sending = func(context.Context, string) error {
			time.Sleep(time.Millisecond)
			return nil
		}
		first := make(chan error, 1)
		go func() { first <- table.Publish(context.Background(), syncer) }()
		synctest.Wait()
		fake.mu.Lock()
		fake.sending = nil
		fake.mu.Unlock()
		mustAssign(t, table, nil, 7, except("v1"), "v2", "v2")
		mustPublish(t, table, syncer)
		if err := <-first; err != nil {
			t.Fatal(err)
		}
		if got := fake.received(t)[7]; got.Revision != "v2" {
			t.Fatalf("peers read %+v after both publishes, want the re-pick v2", got)
		}
	})
}

// TestLoadedOnceEveryShardOfAPeerHasArrived follows a replica that joins.
func TestLoadedOnceEveryShardOfAPeerHasArrived(t *testing.T) {
	c := newClock()
	table := newTable(c.now, 1, 1024)
	syncer := newFakeSyncer()
	refresh := func(step string, want bool) {
		t.Helper()
		_ = table.Publish(context.Background(), syncer)
		if table.Loaded() != want {
			t.Fatalf("%s: loaded=%v, want %v", step, !want, want)
		}
		c.advance(time.Second)
	}
	refresh("a refresh that reached no peer", false)
	refresh("a second one", false)
	syncer.setPeer(nil)
	delete(syncer.peers, ShardID(3))
	refresh("a peer behind every shard but one", false)
	syncer.setPeer(nil)
	refresh("a peer behind every shard", true)
	syncer.peers = nil
	refresh("the peer has left", true)
}

// TestLoadedNeedsTwoRefreshes has a peer behind every shard from the start.
// A p2p peer's shards can be older than this replica's first refresh, so one
// refresh is not enough.
func TestLoadedNeedsTwoRefreshes(t *testing.T) {
	c := newClock()
	table := newTable(c.now, 1, 1024)
	syncer := newFakeSyncer()
	syncer.setPeer(nil)
	mustPublish(t, table, syncer)
	c.advance(250 * time.Millisecond)
	mustPublish(t, table, syncer)
	if table.Loaded() {
		t.Fatal("loaded after one refresh and a publish between refreshes")
	}
	c.advance(time.Second)
	syncer.sending = func(context.Context, string) error { return errDown }
	_ = table.Publish(context.Background(), syncer)
	if table.Loaded() {
		t.Fatal("a refresh that failed was counted")
	}
	c.advance(time.Second)
	syncer.sending = nil
	mustPublish(t, table, syncer)
	if !table.Loaded() {
		t.Fatal("not loaded after two refreshes")
	}
}

// TestAPublishGivesUpOnHeldShards has slow decisions hold shards 07 and 08.
func TestAPublishGivesUpOnHeldShards(t *testing.T) {
	for _, tc := range []struct {
		name    string
		elapsed time.Duration
		want    error
		// later reports whether the shards after the held ones are adopted.
		later bool
	}{
		// The wait is one Timeout for both shards, so the next refresh is not
		// held up.
		{name: "timeout", elapsed: time.Second, want: context.DeadlineExceeded, later: true},
		{name: "cancelled", elapsed: 100 * time.Millisecond, want: context.Canceled},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				table := newTable(time.Now, 1, 1024) // Timeout is 1s
				syncer := newFakeSyncer()
				mustPublish(t, table, syncer)
				time.Sleep(time.Second)
				now := time.Now()
				syncer.setPeer(Shard{6: madeAt(now, "v1", 0, 2), 7: madeAt(now, "v1", 0, 2), 9: madeAt(now, "v1", 0, 2)})
				table.decide[7] <- struct{}{}
				table.decide[8] <- struct{}{}
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				if !tc.later {
					time.AfterFunc(tc.elapsed, cancel)
				}
				if err := table.Publish(ctx, syncer); !errors.Is(err, tc.want) || time.Since(now) != tc.elapsed {
					t.Fatalf("Publish = %v after %s, want %v after %s", err, time.Since(now), tc.want, tc.elapsed)
				}
				wantStored(t, table, 6, "v1", 0)
				wantNotStored(t, table, 7)
				if _, ok := lookup(table, nil, 9); ok != tc.later {
					t.Fatalf("the shard after the held ones is adopted=%v, want %v", ok, tc.later)
				}
				if table.Loaded() {
					t.Fatal("loaded although two shards were not adopted")
				}
				table.decide[7].unlock()
				table.decide[8].unlock()
				mustPublish(t, table, syncer)
				wantStored(t, table, 7, "v1", 0)
			})
		})
	}
}

// TestAdoptionWaitsForADecision has a peer's higher generation on the
// uncovered v3 arrive while a request picks.
// The request must not get v3.
func TestAdoptionWaitsForADecision(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		table := newTable(time.Now, 1, 1024)
		syncer := newFakeSyncer()
		syncer.setPeer(Shard{7: madeAt(time.Now(), "v3", 5, 2)})
		revision, _, err := table.Assign(context.Background(), nil, 7, except("v3"), func() string {
			go func() { _ = table.Publish(context.Background(), syncer) }()
			synctest.Wait()
			return "v2"
		})
		if revision != "v2" || err != nil {
			t.Fatalf("got %q %v, want the covered v2", revision, err)
		}
		synctest.Wait()
		wantStored(t, table, 7, "v3", 5)
	})
}
