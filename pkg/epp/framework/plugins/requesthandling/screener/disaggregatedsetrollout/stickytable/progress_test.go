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
	"context"
	"errors"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr/funcr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
)

// logLines records debug log lines with the time they were written.
type logLines struct {
	mu    sync.Mutex
	lines []string
	at    []time.Time
}

func (l *logLines) context() context.Context {
	logger := funcr.New(func(_, args string) {
		l.mu.Lock()
		defer l.mu.Unlock()
		l.lines = append(l.lines, args)
		l.at = append(l.at, time.Now())
	}, funcr.Options{Verbosity: logutil.DEFAULT}) // a production logger's default
	return log.IntoContext(context.Background(), logger)
}

// only returns the one line, and when it was written, or fails the test.
func (l *logLines) only(t *testing.T, want string) time.Time {
	t.Helper()
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.lines) != 1 || !strings.Contains(l.lines[0], want) {
		t.Fatalf("logged %q, want one line with %q", l.lines, want)
	}
	return l.at[0]
}

// slowBatchSyncer is a recordingSyncer whose SetBatch takes its whole timeout.
type slowBatchSyncer struct{ *recordingSyncer }

func (s *slowBatchSyncer) SetBatch(ctx context.Context, spec fwkdl.CrossReplicaSpec, ids []string, timeout time.Duration) map[string]error {
	time.Sleep(timeout)
	return s.recordingSyncer.SetBatch(ctx, spec, ids, timeout)
}

// assertLoggedAfterASecond checks that logs holds one line containing want,
// written one second after start.
func assertLoggedAfterASecond(t *testing.T, logs *logLines, start time.Time, want string) {
	t.Helper()
	if at := logs.only(t, want).Sub(start); at != time.Second {
		t.Fatalf("the line was logged after %s, want 1s", at)
	}
}

// progressTable has a Timeout longer than the second after which progress is
// logged.
func progressTable() *Table {
	return New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: 3 * time.Second})
}

func TestAGetOrSetStillRunningAfterASecondIsLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var logs logLines
		start := time.Now()
		_, _, _ = progressTable().Assign(logs.context(), &ctxStore{sharedStore: newSharedStore()}, 7, always, pick("v1"))
		assertLoggedAfterASecond(t, &logs, start, "still waiting for GetOrSet")
	})
}

func TestADecisionStillRunningAfterASecondIsLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var logs logLines
		start := time.Now()
		slow := func() string {
			time.Sleep(1500 * time.Millisecond)
			return "v1"
		}
		_, _, _ = progressTable().Assign(logs.context(), nil, 7, always, slow)
		assertLoggedAfterASecond(t, &logs, start, "sticky assignment is still deciding")
	})
}

func TestASettlementStillRunningAfterASecondIsLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var logs logLines
		start := time.Now()
		slow := func(string) bool {
			time.Sleep(1500 * time.Millisecond)
			return true
		}
		_, _, _ = progressTable().Assign(logs.context(), newSharedStore(), 7, slow, pick("v1"))
		assertLoggedAfterASecond(t, &logs, start, "sticky assignment is still settling")
	})
}

func TestASetBatchPublishStillRunningAfterASecondIsLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var logs logLines
		start := time.Now()
		_ = progressTable().Publish(logs.context(), &slowBatchSyncer{recordingSyncer: &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}})
		assertLoggedAfterASecond(t, &logs, start, "publish is still sending shards")
	})
}

func TestASetPublishStillRunningAfterASecondIsLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var logs logLines
		start := time.Now()
		_ = progressTable().Publish(logs.context(), &setSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), block: true})
		assertLoggedAfterASecond(t, &logs, start, "publish is still sending shards")
	})
}

func TestOperationsEndingWithinASecondAreNotLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: 3 * time.Second})
		var logs logLines
		ctx := logs.context()
		_, _, _ = table.Assign(ctx, newSharedStore(), 7, always, pick("v1"))
		_ = table.Publish(ctx, &setSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")})
		time.Sleep(time.Minute)
		if len(logs.lines) != 0 {
			t.Fatalf("operations that ended at once logged %q", logs.lines)
		}
	})
}

func TestAPublishStalledOnAdoptionIsLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		// The adoption waits up to 3s, so the line is logged before it ends.
		table := progressTable()
		g := newGate()
		decided := make(chan struct{})
		go func() {
			defer close(decided)
			_, _, _ = table.Assign(context.Background(), nil, 7, always, g.pick("v1"))
		}()
		// The decision on key 7 holds shard 07 until the test releases it.
		<-g.entered
		var logs logLines
		published := make(chan struct{})
		start := time.Now()
		go func() {
			defer close(published)
			_ = table.Publish(logs.context(), &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")})
		}()
		time.Sleep(time.Second)
		synctest.Wait()
		close(g.release)
		<-decided
		<-published
		if at := logs.only(t, "publish is still adopting peer entries").Sub(start); at != time.Second {
			t.Fatalf("the line was logged after %s, want 1s", at)
		}
	})
}

func TestAnAssignmentWaitingToDecideIsLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: 3 * time.Second})
		var logs logLines
		start := time.Now()
		waiting, g, holder := decideBehindAHeldShard(logs.context(), table)
		time.Sleep(time.Second)
		synctest.Wait()
		close(g.release)
		<-holder
		if r := <-waiting; r.rev != "v2" || r.err != nil {
			t.Fatalf("the waiting request got %q %v, want v2", r.rev, r.err)
		}
		assertLoggedAfterASecond(t, &logs, start, "sticky assignment is still waiting for the shard's decision lock")
	})
}

func TestAnAssignmentWaitingToSettleIsLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: 3 * time.Second})
		var logs logLines
		start := time.Now()
		waiting, g, holder := settleBehindAHeldShard(logs.context(), table, newCallGatedStore(nil))
		time.Sleep(time.Second)
		synctest.Wait()
		close(g.release)
		<-holder
		if r := <-waiting; r.rev != "v2" || r.err != nil {
			t.Fatalf("the waiting request got %q %v, want v2", r.rev, r.err)
		}
		assertLoggedAfterASecond(t, &logs, start, "sticky assignment is still waiting for the shard's decision lock to settle")
	})
}

func TestAPublishStopsWaitingForAHeldShard(t *testing.T) {
	for _, tc := range []struct {
		name string
		// cancelAt ends the publish's context.
		// An hour is past the end of the test, which leaves the wait to the 1s
		// Timeout of each shard.
		cancelAt time.Duration
		elapsed  time.Duration
		want     error
		// adopted08 reports whether the shard after the held one is adopted.
		adopted08 bool
	}{
		{name: "cancel", cancelAt: 100 * time.Millisecond, elapsed: 100 * time.Millisecond, want: context.Canceled},
		{name: "timeout", cancelAt: time.Hour, elapsed: time.Second, want: context.DeadlineExceeded, adopted08: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second})
				// Two refreshes that reach no peer leave only the peer shards
				// missing for the table to load.
				noPeer := &recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}
				for range 2 {
					if err := table.Publish(context.Background(), noPeer); err != nil {
						t.Fatal(err)
					}
					time.Sleep(time.Second)
				}
				g := newGate()
				holder := assignAsync(table, nil, 7, always, g.pick("v1"))
				// The decision on key 7 holds shard 07 until the test releases it.
				<-g.entered
				defer func() {
					close(g.release)
					<-holder
				}()
				now := time.Now().UnixNano()
				live := Entry{Revision: "v2", AssignedAt: now, Replica: 'b', UsedAt: now}
				syncer := &recordingSyncer{
					LocalSyncer: local.NewLocalSyncer("l", "a"),
					peer: func(_ fwkdl.CrossReplicaSpec, id string) any {
						switch id {
						case ShardID(6):
							return Shard{6: live}
						case ShardID(8):
							return Shard{8: live}
						}
						return Shard{}
					},
				}
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				defer time.AfterFunc(tc.cancelAt, cancel).Stop()
				published := make(chan error, 1)
				start := time.Now()
				go func() { published <- table.Publish(ctx, syncer) }()
				select {
				case err := <-published:
					if elapsed := time.Since(start); elapsed != tc.elapsed || !errors.Is(err, tc.want) {
						t.Fatalf("the publish ended after %s with %v, want %s and %v", elapsed, err, tc.elapsed, tc.want)
					}
				case <-time.After(time.Minute):
					t.Fatal("the publish was still waiting for shard 07 after a minute")
				}
				if _, ok := table.Lookup(nil, 6); !ok {
					t.Fatal("the shard before the held one was not adopted")
				}
				if _, ok := table.Lookup(nil, 8); ok != tc.adopted08 {
					t.Fatalf("shard 08 adopted=%v, want %v", ok, tc.adopted08)
				}
				if table.Loaded() {
					t.Fatal("a publish that skipped a shard loaded the table")
				}
			})
		})
	}
}

func TestAPublishWaitsForHeldShardsForOneTimeoutInAll(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		table := New(Config{StateKey: "test", Replica: 'a', IdleTTL: time.Minute, MaxSessions: 1024, Timeout: time.Second})
		// Decisions on keys 7 and 8 hold shards 07 and 08 until the test
		// releases them.
		g7, holder7 := holdShard07(table)
		g8 := newGate()
		holder8 := assignAsync(table, nil, 8, always, g8.pick("v1"))
		<-g8.entered
		defer func() {
			close(g7.release)
			close(g8.release)
			<-holder7
			<-holder8
		}()
		now := time.Now()
		syncer := &setSyncer{LocalSyncer: local.NewLocalSyncer("l", "a"), peer: livePeer(now, 9)}
		start := time.Now()
		err := table.Publish(context.Background(), syncer)
		if elapsed := time.Since(start); elapsed != time.Second || !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("a publish with two held shards ended after %s with %v, want one Timeout of 1s and context.DeadlineExceeded", elapsed, err)
		}
		if _, ok := table.Lookup(nil, 9); !ok {
			t.Fatal("the free shard after the held ones was not adopted")
		}
	})
}
