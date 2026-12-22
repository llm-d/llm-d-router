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

package asyncbroker

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"github.com/redis/go-redis/v9"
)

// channelWaiters holds the wake channels and subscription state for a single
// Redis keyspace channel.
type channelWaiters struct {
	// subMu serializes Subscribe and Unsubscribe for this channel so w.mu
	// never blocks on network I/O and concurrent waiters on the same key wait
	// until subscription commits or take over if an earlier attempt fails.
	subMu      sync.Mutex
	subscribed bool

	// refs and waiters are guarded by asyncResultWaiter.mu. refs keeps the
	// entry pinned in channels while any waiter or in-flight register/cleanup
	// holds it, so concurrent operations on the same channel share one subMu.
	refs    int
	waiters []chan struct{}
}

// removeWaiter drops wake from cw.waiters and reports how many waiters remain.
// The caller holds asyncResultWaiter.mu.
func (cw *channelWaiters) removeWaiter(wake chan struct{}) int {
	for i, c := range cw.waiters {
		if c == wake {
			cw.waiters = append(cw.waiters[:i], cw.waiters[i+1:]...)
			break
		}
	}
	return len(cw.waiters)
}

// asyncResultWaiter implements the multiplexed wait-mode wake-up: one Redis
// pub/sub connection per coordinator replica, on which each waiting handler
// subscribes to its own result key's keyspace-notification channel before
// parking. Same-replica delivery is structural: the only replica subscribed
// to a request's channel is the one holding its connection. Notifications
// are fire and forget, so waiters keep a slow backup poll.
type asyncResultWaiter struct {
	rdb    *redis.Client
	pubsub *redis.PubSub
	prefix string // keyspace channel prefix, "__keyspace@<db>__:"

	// mu guards channels and each entry's refs and waiters slices. It is held
	// only for in-memory map/slice operations, never across network I/O.
	// Lock ordering: channelWaiters.subMu before asyncResultWaiter.mu.
	mu sync.Mutex
	// channels holds per-channel wake lists and subscription coordination.
	// Concurrent waits on the same key are legal (a client may retry a wait
	// by id), so each channel keeps a list and the pub/sub subscription is
	// held until the last waiter leaves.
	channels map[string]*channelWaiters
}

// asyncNotificationsEnabled reports whether the Redis server's keyspace
// notifications cover list events on keyspace channels (flags K and l, or
// the A alias for all classes).
func asyncNotificationsEnabled(ctx context.Context, rdb *redis.Client) bool {
	res, err := rdb.ConfigGet(ctx, "notify-keyspace-events").Result()
	if err != nil {
		return false
	}
	flags := res["notify-keyspace-events"]
	return strings.Contains(flags, "K") && (strings.Contains(flags, "l") || strings.Contains(flags, "A"))
}

func newAsyncResultWaiter(ctx context.Context, rdb *redis.Client, db int, logger logr.Logger) *asyncResultWaiter {
	w := &asyncResultWaiter{
		rdb:      rdb,
		prefix:   fmt.Sprintf("__keyspace@%d__:", db),
		channels: make(map[string]*channelWaiters),
	}
	w.pubsub = rdb.Subscribe(ctx)
	go w.receive(ctx, logger)
	return w
}

func (w *asyncResultWaiter) receive(ctx context.Context, logger logr.Logger) {
	ch := w.pubsub.Channel()
	for {
		select {
		case <-ctx.Done():
			_ = w.pubsub.Close()
			return
		case msg, ok := <-ch:
			if !ok {
				logger.Info("result waiter pub/sub channel closed")
				return
			}
			w.notify(msg.Channel)
		}
	}
}

func (w *asyncResultWaiter) notify(channel string) {
	w.mu.Lock()
	if entry := w.channels[channel]; entry != nil {
		for _, wake := range entry.waiters {
			select {
			case wake <- struct{}{}:
			default: // waiter already signaled
			}
		}
	}
	w.mu.Unlock()
}

// register subscribes to the key's notification channel and returns a wake
// channel plus a cleanup func. Callers must check the key AFTER register
// returns: a result that landed before the subscription is only found by
// that check.
func (w *asyncResultWaiter) register(ctx context.Context, key string) (<-chan struct{}, func(), error) {
	channel := w.prefix + key
	wake := make(chan struct{}, 1)

	w.mu.Lock()
	entry, ok := w.channels[channel]
	if !ok {
		entry = &channelWaiters{}
		w.channels[channel] = entry
	}
	entry.refs++
	entry.waiters = append(entry.waiters, wake)
	w.mu.Unlock()

	entry.subMu.Lock()
	if !entry.subscribed {
		if err := w.pubsub.Subscribe(ctx, channel); err != nil {
			w.mu.Lock()
			entry.removeWaiter(wake)
			w.releaseChannelLocked(channel, entry)
			w.mu.Unlock()
			entry.subMu.Unlock()
			return nil, nil, err
		}
		entry.subscribed = true
	}
	entry.subMu.Unlock()

	var once sync.Once
	cleanup := func() {
		once.Do(func() {
			entry.subMu.Lock()
			defer entry.subMu.Unlock()

			w.mu.Lock()
			remaining := entry.removeWaiter(wake)
			shouldUnsub := remaining == 0 && entry.subscribed
			if !shouldUnsub {
				w.releaseChannelLocked(channel, entry)
			}
			w.mu.Unlock()

			if !shouldUnsub {
				return
			}

			// Unsubscribe with a fresh context: cleanup runs on request exit,
			// when the request context may already be canceled. Holding
			// entry.subMu serializes this with any concurrent waiter on the
			// same channel while keeping w.mu free for receive() and unrelated
			// channels.
			unsubCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_ = w.pubsub.Unsubscribe(unsubCtx, channel)
			entry.subscribed = false

			w.mu.Lock()
			w.releaseChannelLocked(channel, entry)
			w.mu.Unlock()
		})
	}
	return wake, cleanup, nil
}

// releaseChannelLocked decrements entry.refs and removes the entry from
// w.channels once no waiter or in-flight operation references it. The caller
// holds w.mu.
func (w *asyncResultWaiter) releaseChannelLocked(channel string, entry *channelWaiters) {
	entry.refs--
	if entry.refs == 0 && w.channels[channel] == entry {
		delete(w.channels, channel)
	}
}
