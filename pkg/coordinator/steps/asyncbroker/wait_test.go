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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-async/api"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// miniredis does not emit keyspace notifications, so these tests publish the
// notification an LPUSH would fire themselves. That covers the waiter's own
// plumbing (multiplexing, registration, refcounted unsubscribe); Redis's
// event generation is the e2e side of the contract.
func TestAsyncResultWaiterMultiplexesWaiters(t *testing.T) {
	mr := miniredis.RunT(t)
	rdb := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = rdb.Close() })
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	w := newAsyncResultWaiter(ctx, rdb, 0, logr.Discard())

	const key = "results:req:team-a:job-1"
	wake1, cleanup1, err := w.register(ctx, key)
	require.NoError(t, err)
	wake2, cleanup2, err := w.register(ctx, key)
	require.NoError(t, err)

	// Publish until the wake fires: the subscription lands on a separate
	// connection, so a single publish could race it.
	waitWake := func(ch <-chan struct{}, name string) {
		t.Helper()
		deadline := time.After(2 * time.Second)
		for {
			require.NoError(t, rdb.Publish(ctx, w.prefix+key, "lpush").Err())
			select {
			case <-ch:
				return
			case <-deadline:
				t.Fatalf("%s did not wake", name)
			case <-time.After(20 * time.Millisecond):
			}
		}
	}

	// One notification wakes every waiter parked on the key.
	waitWake(wake1, "first waiter")
	waitWake(wake2, "second waiter")

	// The first waiter leaving must not tear down the subscription the
	// second still needs.
	cleanup1()
	waitWake(wake2, "second waiter after first cleanup")
	cleanup2()
}

func TestAsyncBrokerWaitNotifyDeliversResult(t *testing.T) {
	step, rdb := newAsyncTestStep(t, map[string]any{"wakeup_mode": "notify"})
	reqCtx, rec := asyncReqCtx(t, `{"model":"test-model"}`, map[string]string{
		defaultModeHeader: "wait", defaultTenantHeader: "team-a",
	})
	start := time.Now()
	done := make(chan error, 1)
	go func() { done <- step.Execute(t.Context(), reqCtx) }()

	res, err := json.Marshal(api.ResultMessage{StatusCode: 200, Payload: `{"done":true}`})
	require.NoError(t, err)
	key := resultKey("team-a", "req-test-1")
	require.NoError(t, rdb.LPush(t.Context(), key, string(res)).Err())

	deadline := time.After(3 * time.Second)
	for {
		select {
		case err := <-done:
			require.True(t, errors.Is(err, pipeline.ErrPipelineDone))
			require.Equal(t, http.StatusOK, rec.Code, rec.Body.String())
			assert.Contains(t, rec.Body.String(), "done")
			// Well under the 2s backup poll proves the wake-up delivered,
			// not the fallback ticker.
			assert.Less(t, time.Since(start), waitBackupPollInterval)
			return
		case <-deadline:
			t.Fatal("wait did not deliver the result")
		case <-time.After(20 * time.Millisecond):
			require.NoError(t, rdb.Publish(t.Context(), "__keyspace@0__:"+key, "lpush").Err())
		}
	}
}

// interceptConn wraps a net.Conn so tests can pause or fail specific Redis
// pub/sub commands on the wire without adding test hooks to production types.
type interceptConn struct {
	net.Conn
	onWrite func(p []byte) error
}

func (c *interceptConn) Write(p []byte) (int, error) {
	if c.onWrite != nil {
		if err := c.onWrite(p); err != nil {
			return 0, err
		}
	}
	return c.Conn.Write(p)
}

func newInterceptedRedisClient(t *testing.T, addr string, onWrite func(p []byte) error) *redis.Client {
	t.Helper()
	rdb := redis.NewClient(&redis.Options{
		Addr: addr,
		Dialer: func(ctx context.Context, network, address string) (net.Conn, error) {
			conn, err := (&net.Dialer{}).DialContext(ctx, network, address)
			if err != nil {
				return nil, err
			}
			return &interceptConn{Conn: conn, onWrite: onWrite}, nil
		},
	})
	t.Cleanup(func() { _ = rdb.Close() })
	return rdb
}

func TestAsyncResultWaiterConcurrentRegisterWaitsAndRecovers(t *testing.T) {
	mr := miniredis.RunT(t)
	pubClient := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = pubClient.Close() })

	const key = "results:req:team-a:job-race"
	var (
		subAttempts atomic.Int32
		sub1Started = make(chan struct{})
		releaseSub1 = make(chan struct{})
		startOnce   sync.Once
	)
	rdb := newInterceptedRedisClient(t, mr.Addr(), func(p []byte) error {
		if bytes.Contains(bytes.ToLower(p), []byte("subscribe")) &&
			!bytes.Contains(bytes.ToLower(p), []byte("unsubscribe")) &&
			bytes.Contains(p, []byte(key)) {
			if subAttempts.Add(1) == 1 {
				startOnce.Do(func() { close(sub1Started) })
				<-releaseSub1
				return context.Canceled
			}
		}
		return nil
	})

	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	w := newAsyncResultWaiter(ctx, rdb, 0, logr.Discard())

	// Waiter 1 starts subscribing and blocks on the first SUBSCRIBE write.
	ctx1, cancel1 := context.WithCancel(ctx)
	t.Cleanup(cancel1)
	type regResult struct {
		wake    <-chan struct{}
		cleanup func()
		err     error
	}
	res1Ch := make(chan regResult, 1)
	go func() {
		wake, cleanup, err := w.register(ctx1, key)
		res1Ch <- regResult{wake: wake, cleanup: cleanup, err: err}
	}()

	select {
	case <-sub1Started:
	case <-time.After(2 * time.Second):
		t.Fatal("first waiter did not reach Subscribe")
	}

	// Waiter 2 registers concurrently on the same key. It must wait until
	// Subscribe commits rather than returning early while Subscribe is in flight.
	res2Ch := make(chan regResult, 1)
	go func() {
		wake, cleanup, err := w.register(ctx, key)
		res2Ch <- regResult{wake: wake, cleanup: cleanup, err: err}
	}()

	select {
	case r2 := <-res2Ch:
		if r2.cleanup != nil {
			r2.cleanup()
		}
		close(releaseSub1)
		t.Fatalf("second waiter returned before first waiter's Subscribe completed (err=%v)", r2.err)
	case <-time.After(100 * time.Millisecond):
	}

	// Cancel Waiter 1 and release its blocked SUBSCRIBE with an error.
	// Waiter 2 must take over subscribing and receive notifications.
	cancel1()
	close(releaseSub1)

	res1 := <-res1Ch
	require.Error(t, res1.err, "first waiter must fail when its Subscribe fails")

	var res2 regResult
	select {
	case res2 = <-res2Ch:
	case <-time.After(3 * time.Second):
		t.Fatal("second waiter did not complete after first waiter failed")
	}
	require.NoError(t, res2.err, "second waiter must take over subscribing and succeed")
	t.Cleanup(res2.cleanup)
	assert.GreaterOrEqual(t, subAttempts.Load(), int32(2), "second waiter must issue a Subscribe after first failed")

	deadline := time.After(2 * time.Second)
	for {
		require.NoError(t, pubClient.Publish(ctx, w.prefix+key, "lpush").Err())
		select {
		case <-res2.wake:
			return
		case <-deadline:
			t.Fatal("second waiter did not wake after taking over subscription")
		case <-time.After(20 * time.Millisecond):
		}
	}
}

func TestAsyncResultWaiterSlowUnsubscribeDoesNotBlockOtherChannels(t *testing.T) {
	mr := miniredis.RunT(t)
	pubClient := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = pubClient.Close() })

	const (
		keyA = "results:req:team-a:job-a"
		keyB = "results:req:team-b:job-b"
	)

	var (
		blockUnsubA  atomic.Bool
		unsubStarted = make(chan struct{})
		releaseUnsub = make(chan struct{})
		unsubOnce    sync.Once
	)
	rdb := newInterceptedRedisClient(t, mr.Addr(), func(p []byte) error {
		if blockUnsubA.Load() &&
			bytes.Contains(bytes.ToLower(p), []byte("unsubscribe")) &&
			bytes.Contains(p, []byte(keyA)) {
			unsubOnce.Do(func() { close(unsubStarted) })
			<-releaseUnsub
		}
		return nil
	})

	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	w := newAsyncResultWaiter(ctx, rdb, 0, logr.Discard())

	_, cleanupA, err := w.register(ctx, keyA)
	require.NoError(t, err)
	wakeB1, cleanupB1, err := w.register(ctx, keyB)
	require.NoError(t, err)
	t.Cleanup(cleanupB1)

	// Confirm channel B subscription is live before stalling channel A's unsubscribe.
	waitWake := func(ch <-chan struct{}, label string) {
		t.Helper()
		deadline := time.After(2 * time.Second)
		for {
			require.NoError(t, pubClient.Publish(ctx, w.prefix+keyB, "lpush").Err())
			select {
			case <-ch:
				return
			case <-deadline:
				t.Fatalf("%s did not wake", label)
			case <-time.After(20 * time.Millisecond):
			}
		}
	}
	waitWake(wakeB1, "initial channel B wake")

	// Start a slow Unsubscribe on channel A.
	blockUnsubA.Store(true)
	cleanupADone := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseUnsub) }) }
	go func() {
		defer close(cleanupADone)
		cleanupA()
	}()
	t.Cleanup(func() {
		release()
		<-cleanupADone
	})

	select {
	case <-unsubStarted:
	case <-time.After(2 * time.Second):
		t.Fatal("channel A cleanup did not reach Unsubscribe")
	}

	// While channel A's Unsubscribe is blocked, receive()'s notify path must still
	// wake channel B without blocking on channel A's network I/O.
	notifyDone := make(chan struct{})
	go func() {
		defer close(notifyDone)
		w.notify(w.prefix + keyB)
	}()
	select {
	case <-notifyDone:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("notify on channel B blocked while channel A Unsubscribe was in flight")
	}
	select {
	case <-wakeB1:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("channel B waiter did not wake during slow channel A unsubscribe")
	}

	// While channel A's Unsubscribe is blocked, registering another waiter on channel B
	// must not block on channel A's network I/O.
	type regB2Result struct {
		wake    <-chan struct{}
		cleanup func()
		err     error
	}
	regB2Ch := make(chan regB2Result, 1)
	go func() {
		wake, c, regErr := w.register(ctx, keyB)
		regB2Ch <- regB2Result{wake: wake, cleanup: c, err: regErr}
	}()
	var (
		wakeB2    <-chan struct{}
		cleanupB2 func()
	)
	select {
	case res := <-regB2Ch:
		require.NoError(t, res.err)
		wakeB2 = res.wake
		cleanupB2 = res.cleanup
	case <-time.After(500 * time.Millisecond):
		t.Fatal("register on channel B blocked while channel A Unsubscribe was in flight")
	}

	release()
	select {
	case <-cleanupADone:
	case <-time.After(2 * time.Second):
		t.Fatal("channel A cleanup did not finish after unblocking Unsubscribe")
	}

	// Confirm both waiters on channel B still receive live Redis notifications.
	waitWake(wakeB1, "channel B first waiter after channel A unsubscribe")
	waitWake(wakeB2, "channel B second waiter after channel A unsubscribe")

	cleanupB2()
	cleanupB1()
	w.mu.Lock()
	remainingChannels := len(w.channels)
	w.mu.Unlock()
	assert.Zero(t, remainingChannels, "all channel entries must be removed after cleanup")
}
