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
	"sync"
	"testing"
	"testing/synctest"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/cross_plugin/local"
)

// lastWriteStore keeps the last shard each SetBatch wrote, as a store keeps
// a replica's field.
// A shard is read when SetBatch is called and written when it returns, and
// the first call waits for release between the two.
type lastWriteStore struct {
	*local.LocalSyncer
	mu      sync.Mutex
	calls   int
	stored  map[string]Shard
	entered chan struct{}
	release chan struct{}
}

func (s *lastWriteStore) SetBatch(_ context.Context, spec fwkdl.CrossReplicaSpec, ids []string, _ time.Duration) map[string]error {
	read := map[string]Shard{}
	for _, id := range ids {
		read[id] = spec.Read(id).(Shard)
	}
	s.mu.Lock()
	s.calls++
	first := s.calls == 1
	s.mu.Unlock()
	if first {
		close(s.entered)
		<-s.release
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for id, shard := range read {
		s.stored[id] = shard
	}
	return nil
}

func TestConcurrentPublishesDoNotOverwriteANewerShard(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := &lastWriteStore{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		stored:      map[string]Shard{},
		entered:     make(chan struct{}),
		release:     make(chan struct{}),
	}
	ctx := context.Background()
	mustAssign(t, table, 7, always, pick("v1"))
	// The first publish reads v1 and stalls before it writes.
	first := make(chan struct{})
	go func() {
		defer close(first)
		_ = table.Publish(ctx, store)
	}()
	<-store.entered
	// The session is re-picked to v2, and a second publish starts.
	if rev, _, err := table.Assign(ctx, nil, 7, except("v1"), pick("v2")); rev != "v2" || err != nil {
		t.Fatalf("the re-pick returned %q %v", rev, err)
	}
	second := make(chan struct{})
	go func() {
		defer close(second)
		_ = table.Publish(ctx, store)
	}()
	waitForAPublishToWait(t, second)
	close(store.release)
	<-first
	<-second
	if got := store.stored[ShardID(7)][7]; got.Revision != "v2" {
		t.Fatalf("the store holds %+v for key 7 after both publishes, want the re-pick v2", got)
	}
}

func TestAPublishWaitingForAnotherIsLogged(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		// Each send takes the 3s Timeout, so the second publish waits for
		// the first longer than a second.
		table := progressTable()
		syncer := &slowBatchSyncer{&recordingSyncer{LocalSyncer: local.NewLocalSyncer("l", "a")}}
		first := make(chan struct{})
		go func() {
			defer close(first)
			_ = table.Publish(context.Background(), syncer)
		}()
		synctest.Wait()
		var logs logLines
		start := time.Now()
		second := make(chan struct{})
		go func() {
			defer close(second)
			_ = table.Publish(logs.context(), syncer)
		}()
		<-first
		<-second
		// A timer started only once the lock is taken would fire at 4s, while
		// the second publish sends.
		assertLoggedAfterASecond(t, &logs, start, "publish is still waiting for another publish")
	})
}

func TestAPublishWhoseContextEndsWhileItWaitsForAnotherSendsNothing(t *testing.T) {
	c := &clock{t: time.Unix(1000, 0)}
	table := newTable(c, 'a', 1024)
	store := &lastWriteStore{
		LocalSyncer: local.NewLocalSyncer("l", "a"),
		stored:      map[string]Shard{},
		entered:     make(chan struct{}),
		release:     make(chan struct{}),
	}
	first := make(chan struct{})
	go func() {
		defer close(first)
		_ = table.Publish(context.Background(), store)
	}()
	<-store.entered
	mustAssign(t, table, 7, always, pick("v1"))
	ctx, cancel := context.WithCancel(context.Background())
	second := make(chan error, 1)
	go func() { second <- table.Publish(ctx, store) }()
	waitForAPublishToWait(t, nil)
	cancel()
	if err := <-second; !errors.Is(err, context.Canceled) {
		t.Fatalf("the waiting publish returned %v, want context.Canceled", err)
	}
	close(store.release)
	<-first
	if store.calls != 1 {
		t.Fatalf("SetBatch ran %d times, want only the first publish's send", store.calls)
	}
	// The change stays marked, so the next publish sends it.
	if err := table.Publish(context.Background(), store); err != nil {
		t.Fatal(err)
	}
	if got := store.stored[ShardID(7)][7]; got.Revision != "v1" {
		t.Fatalf("the store holds %+v for key 7, want v1 sent by the next publish", got)
	}
}
