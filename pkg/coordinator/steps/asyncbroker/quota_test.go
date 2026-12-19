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
	"io"
	"net"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-logr/logr"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/require"
)

const quotaTestKey = "quota:userid:team-a"

// dropScriptReplyConn fails the reply read of the first EVALSHA written on it
// with io.EOF after the server has answered, as a connection reset after the
// script ran would. go-redis then retries the EVALSHA.
type dropScriptReplyConn struct {
	net.Conn
	armed *atomic.Bool
	drop  bool
}

func (c *dropScriptReplyConn) Write(b []byte) (int, error) {
	if bytes.Contains(bytes.ToLower(b), []byte("\r\nevalsha\r\n")) && c.armed.CompareAndSwap(true, false) {
		c.drop = true
	}
	return c.Conn.Write(b)
}

func (c *dropScriptReplyConn) Read(b []byte) (int, error) {
	if c.drop {
		_, _ = c.Conn.Read(b) // the reply arrived, so the script ran
		_ = c.Close()
		return 0, io.EOF
	}
	return c.Conn.Read(b)
}

// failOnErrorSink fails the test on every error log.
type failOnErrorSink struct {
	t *testing.T
}

func (s failOnErrorSink) Init(_ logr.RuntimeInfo)        {}
func (s failOnErrorSink) Enabled(_ int) bool             { return false }
func (s failOnErrorSink) Info(_ int, _ string, _ ...any) {}
func (s failOnErrorSink) Error(err error, msg string, _ ...any) {
	s.t.Errorf("unexpected error log %q: %v", msg, err)
}
func (s failOnErrorSink) WithValues(_ ...any) logr.LogSink { return s }
func (s failOnErrorSink) WithName(_ string) logr.LogSink   { return s }

// newLosingReplyClassifier returns a classifier for team-a with the given
// limit. The reply to the next script run after armed is set is lost. The
// scripts are loaded up front so Script.Run executes them through EVALSHA
// instead of answering NOSCRIPT first.
func newLosingReplyClassifier(t *testing.T, limit int) (*asyncQuotaClassifier, *miniredis.Miniredis, *atomic.Bool) {
	t.Helper()
	mr := miniredis.RunT(t)
	armed := &atomic.Bool{}
	rdb := redis.NewClient(&redis.Options{
		Addr: mr.Addr(),
		Dialer: func(ctx context.Context, network, addr string) (net.Conn, error) {
			conn, err := (&net.Dialer{}).DialContext(ctx, network, addr)
			if err != nil {
				return nil, err
			}
			return &dropScriptReplyConn{Conn: conn, armed: armed}, nil
		},
	})
	t.Cleanup(func() { _ = rdb.Close() })
	require.NoError(t, quotaAcquireScript.Load(t.Context(), rdb).Err())
	require.NoError(t, quotaReleaseScript.Load(t.Context(), rdb).Err())
	return &asyncQuotaClassifier{
		rdb: rdb,
		cfg: asyncQuotaConfig{
			Prefix: "quota:", Attribute: "userid",
			Limits: map[string]int{"team-a": limit}, WindowSeconds: 60,
		},
		logger: logr.New(failOnErrorSink{t: t}),
	}, mr, armed
}

func requireQuotaCount(t *testing.T, mr *miniredis.Miniredis, want string, msg string) {
	t.Helper()
	got, err := mr.Get(quotaTestKey)
	require.NoError(t, err)
	require.Equal(t, want, got, msg)
}

func TestAsyncQuotaClassifyRetryAfterLostReplyTakesOneSlot(t *testing.T) {
	q, mr, armed := newLosingReplyClassifier(t, 5)

	armed.Store(true)
	class, release, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.False(t, armed.Load(), "the classify reply was dropped")
	require.Equal(t, asyncClassificationReserved, class)
	require.NotNil(t, release)
	requireQuotaCount(t, mr, "1", "one classify takes one slot")

	release()
	requireQuotaCount(t, mr, "0", "no slot is held after the release")
}

func TestAsyncQuotaClassifyRetryAfterLostReplyAtTheLastSlotIsReserved(t *testing.T) {
	q, mr, armed := newLosingReplyClassifier(t, 1)

	armed.Store(true)
	class, release, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.False(t, armed.Load(), "the classify reply was dropped")
	require.Equal(t, asyncClassificationReserved, class, "the first attempt took the slot, so the retry must report it")
	require.NotNil(t, release)
	requireQuotaCount(t, mr, "1", "one classify takes one slot")
}

func TestAsyncQuotaReleaseRetryAfterLostReplyReturnsOneSlot(t *testing.T) {
	q, mr, armed := newLosingReplyClassifier(t, 2)

	_, release1, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.NotNil(t, release1)
	_, release2, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.NotNil(t, release2)

	armed.Store(true)
	release1()
	require.False(t, armed.Load(), "the release reply was dropped")
	requireQuotaCount(t, mr, "1", "the other holder keeps its slot")
}

// scriptDeadlineHook records the time left before the context deadline of
// each script call, or -1 when the call has no deadline.
type scriptDeadlineHook struct {
	remaining []time.Duration
}

func (h *scriptDeadlineHook) DialHook(next redis.DialHook) redis.DialHook { return next }

func (h *scriptDeadlineHook) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return next
}

func (h *scriptDeadlineHook) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return func(ctx context.Context, cmd redis.Cmder) error {
		if strings.HasPrefix(cmd.Name(), "eval") {
			remaining := time.Duration(-1)
			if deadline, ok := ctx.Deadline(); ok {
				remaining = time.Until(deadline)
			}
			h.remaining = append(h.remaining, remaining)
		}
		return next(ctx, cmd)
	}
}

func TestAsyncQuotaScriptCallsHaveADeadline(t *testing.T) {
	q, _, _ := newLosingReplyClassifier(t, 2)
	hook := &scriptDeadlineHook{}
	q.rdb.AddHook(hook)

	_, release, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.NotNil(t, release)
	release()

	require.Len(t, hook.remaining, 2, "one acquire and one release")
	for _, remaining := range hook.remaining {
		require.Positive(t, remaining, "the script call has a deadline")
		require.LessOrEqual(t, remaining, quotaCallTimeout)
	}
}

func TestAsyncQuotaCallGuardsExpire(t *testing.T) {
	q, mr, _ := newLosingReplyClassifier(t, 2)

	_, release, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.NotNil(t, release)
	release()

	guards := 0
	for _, key := range mr.Keys() {
		if key == quotaTestKey {
			continue
		}
		guards++
		require.True(t, strings.HasPrefix(key, "quota-call:"+quotaTestKey+":"), key)
		require.Equal(t, quotaCallGuardTTL, mr.TTL(key), key)
	}
	require.Equal(t, 2, guards, "one guard for the acquire and one for the release")
}

// dropAcquireRepliesConn drops the reply of every EVALSHA whose command carries
// dropHash while armed is true. Other scripts (such as release and rollback)
// pass through unchanged.
type dropAcquireRepliesConn struct {
	net.Conn
	armed    *atomic.Bool
	dropHash []byte
	drop     bool
}

func (c *dropAcquireRepliesConn) Write(b []byte) (int, error) {
	lower := bytes.ToLower(b)
	if bytes.Contains(lower, []byte("\r\nevalsha\r\n")) && bytes.Contains(lower, c.dropHash) && c.armed.Load() {
		c.drop = true
	}
	return c.Conn.Write(b)
}

func (c *dropAcquireRepliesConn) Read(b []byte) (int, error) {
	if c.drop {
		_, _ = c.Conn.Read(b) // the reply arrived, so the script ran
		_ = c.Close()
		return 0, io.EOF
	}
	return c.Conn.Read(b)
}

// processHook adapts a ProcessHook function into a redis.Hook.
type processHook struct {
	fn func(redis.ProcessHook) redis.ProcessHook
}

func (h processHook) DialHook(next redis.DialHook) redis.DialHook { return next }

func (h processHook) ProcessPipelineHook(next redis.ProcessPipelineHook) redis.ProcessPipelineHook {
	return next
}

func (h processHook) ProcessHook(next redis.ProcessHook) redis.ProcessHook {
	return h.fn(next)
}

func newTestQuotaClassifier(rdb *redis.Client, windowSeconds int, logger logr.Logger) *asyncQuotaClassifier {
	return &asyncQuotaClassifier{
		rdb: rdb,
		cfg: asyncQuotaConfig{
			Prefix: "quota:", Attribute: "userid",
			Limits: map[string]int{"team-a": 2}, WindowSeconds: windowSeconds,
		},
		logger: logger,
	}
}

func isEvalCmd(cmd redis.Cmder) bool {
	name := cmd.Name()
	return name == "eval" || name == "evalsha"
}

func isNoScriptErr(err error) bool {
	return err != nil && redis.HasErrorPrefix(err, "NOSCRIPT")
}

func TestAsyncQuotaClassifyLostAllRepliesRollsBackSlot(t *testing.T) {
	mr := miniredis.RunT(t)
	armed := &atomic.Bool{}
	dropHash := []byte(strings.ToLower(quotaAcquireScript.Hash()))
	rdb := redis.NewClient(&redis.Options{
		Addr:            mr.Addr(),
		MinRetryBackoff: time.Millisecond,
		MaxRetryBackoff: 5 * time.Millisecond,
		Dialer: func(ctx context.Context, network, addr string) (net.Conn, error) {
			conn, err := (&net.Dialer{}).DialContext(ctx, network, addr)
			if err != nil {
				return nil, err
			}
			return &dropAcquireRepliesConn{Conn: conn, armed: armed, dropHash: dropHash}, nil
		},
	})
	t.Cleanup(func() { _ = rdb.Close() })
	require.NoError(t, quotaAcquireScript.Load(t.Context(), rdb).Err())
	require.NoError(t, quotaReleaseScript.Load(t.Context(), rdb).Err())
	q := newTestQuotaClassifier(rdb, 60, logr.New(failOnErrorSink{t: t}))

	class1, release1, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.Equal(t, asyncClassificationReserved, class1)
	require.NotNil(t, release1)
	requireQuotaCount(t, mr, "1", "first holder takes one slot")

	armed.Store(true)
	class2, release2, err := q.classify(t.Context(), "team-a")
	require.Error(t, err)
	require.Equal(t, asyncClassificationReserved, class2)
	require.Nil(t, release2)
	requireQuotaCount(t, mr, "1", "lost-reply acquire rolls back its slot and leaves the other holder intact")

	armed.Store(false)
	class3, release3, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.Equal(t, asyncClassificationReserved, class3)
	require.NotNil(t, release3)
	requireQuotaCount(t, mr, "2", "full limit remains usable after rollback")

	release1()
	release3()
	requireQuotaCount(t, mr, "0", "all slots are returned after release")
}

func TestAsyncQuotaCanceledClassifySkipsRedis(t *testing.T) {
	mr := miniredis.RunT(t)
	rdb := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = rdb.Close() })

	evals := 0
	rdb.AddHook(processHook{fn: func(next redis.ProcessHook) redis.ProcessHook {
		return func(ctx context.Context, cmd redis.Cmder) error {
			if isEvalCmd(cmd) {
				evals++
			}
			return next(ctx, cmd)
		}
	}})
	q := newTestQuotaClassifier(rdb, 60, logr.New(failOnErrorSink{t: t}))

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	class, release, err := q.classify(ctx, "team-a")
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, asyncClassificationReserved, class)
	require.Nil(t, release)
	require.Zero(t, evals, "neither acquire nor rollback should call Redis")
}

func TestAsyncQuotaFailedIncrementMarksGuardAborted(t *testing.T) {
	mr := miniredis.RunT(t)
	// Parses as a Lua number below the limit, but Redis INCR rejects it.
	require.NoError(t, mr.Set(quotaTestKey, "1.5"))

	rdb := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = rdb.Close() })
	require.NoError(t, quotaAcquireScript.Load(t.Context(), rdb).Err())

	var (
		evals             int
		guardAfterAcquire string
		guardErr          error
	)
	rdb.AddHook(processHook{fn: func(next redis.ProcessHook) redis.ProcessHook {
		return func(ctx context.Context, cmd redis.Cmder) error {
			if !isEvalCmd(cmd) {
				return next(ctx, cmd)
			}
			err := next(ctx, cmd)
			if isNoScriptErr(err) {
				return err
			}
			evals++
			if evals == 1 {
				args := cmd.Args()
				if len(args) > 4 {
					if guardKey, ok := args[4].(string); ok {
						guardAfterAcquire, guardErr = mr.Get(guardKey)
					}
				}
			}
			return err
		}
	}})
	q := newTestQuotaClassifier(rdb, 60, logr.New(failOnErrorSink{t: t}))

	class, release, err := q.classify(t.Context(), "team-a")
	require.Error(t, err)
	require.Equal(t, asyncClassificationReserved, class)
	require.Nil(t, release)
	require.Equal(t, 2, evals, "one acquire and one rollback")
	require.NoError(t, guardErr)
	require.Equal(t, "0", guardAfterAcquire, "acquire aborts its guard before rollback")
	requireQuotaCount(t, mr, "1.5", "non-integer counter stays unchanged")
}

func TestAsyncQuotaFailedClassifyRollsBackOnlyItsSlot(t *testing.T) {
	const windowSeconds = 10
	tests := []struct {
		name    string
		applied bool
		expired bool
	}{
		{name: "grant", applied: true},
		{name: "no_grant"},
		{name: "expired_counter", applied: true, expired: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			mr := miniredis.RunT(t)
			directRdb := redis.NewClient(&redis.Options{Addr: mr.Addr()})
			t.Cleanup(func() { _ = directRdb.Close() })
			require.NoError(t, quotaAcquireScript.Load(t.Context(), directRdb).Err())
			directQ := newTestQuotaClassifier(directRdb, windowSeconds, logr.New(failOnErrorSink{t: t}))

			class1, release1, err := directQ.classify(t.Context(), "team-a")
			require.NoError(t, err)
			require.Equal(t, asyncClassificationReserved, class1)
			require.NotNil(t, release1)

			rdb := redis.NewClient(&redis.Options{Addr: mr.Addr()})
			t.Cleanup(func() { _ = rdb.Close() })
			require.NoError(t, quotaAcquireScript.Load(t.Context(), rdb).Err())
			q := newTestQuotaClassifier(rdb, windowSeconds, logr.New(failOnErrorSink{t: t}))

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()

			var (
				acquireKeys         []string
				setupErr            error
				rollbackCalled      bool
				rollbackCtxErr      error
				rollbackHasDeadline bool
				rollbackRemaining   time.Duration
				rollbackErr         error
				rollbackRetryErr    error
			)
			acquireHash := quotaAcquireScript.Hash()
			rdb.AddHook(processHook{fn: func(next redis.ProcessHook) redis.ProcessHook {
				return func(callCtx context.Context, cmd redis.Cmder) error {
					if !isEvalCmd(cmd) {
						return next(callCtx, cmd)
					}
					args := cmd.Args()
					scriptID, _ := args[1].(string)
					if scriptID == acquireHash {
						if len(args) > 4 {
							k0, _ := args[3].(string)
							k1, _ := args[4].(string)
							acquireKeys = []string{k0, k1}
						}
						if tc.applied {
							setupErr = next(t.Context(), cmd)
						}
						if tc.expired {
							mr.FastForward(windowSeconds * time.Second)
							_, _, err := directQ.classify(t.Context(), "team-a")
							if err != nil {
								setupErr = err
							}
						}
						cancel()
						cmd.SetErr(context.Canceled)
						return context.Canceled
					}

					err := next(callCtx, cmd)
					if isNoScriptErr(err) {
						return err
					}
					rollbackCalled = true
					rollbackCtxErr = callCtx.Err()
					var deadline time.Time
					deadline, rollbackHasDeadline = callCtx.Deadline()
					rollbackRemaining = time.Until(deadline)
					rollbackErr = err
					rollbackRetryErr = directRdb.Do(t.Context(), args...).Err()
					return err
				}
			}})

			class, release, err := q.classify(ctx, "team-a")
			require.NoError(t, setupErr)
			require.ErrorIs(t, err, context.Canceled)
			require.Equal(t, asyncClassificationReserved, class)
			require.Nil(t, release)
			require.True(t, rollbackCalled)
			require.NoError(t, rollbackCtxErr, "cleanup must outlive the canceled acquire")
			require.True(t, rollbackHasDeadline, "cleanup must have its own deadline")
			require.Positive(t, rollbackRemaining)
			require.LessOrEqual(t, rollbackRemaining, quotaRollbackTimeout)
			require.NoError(t, rollbackErr)
			require.NoError(t, rollbackRetryErr, "cleanup can be retried")

			if !tc.applied {
				res, err := quotaAcquireScript.Run(t.Context(), directRdb, acquireKeys, 2, windowSeconds, quotaCallGuardTTL.Milliseconds()).Int64()
				require.NoError(t, err)
				require.Zero(t, res, "a late acquire must not take a slot")
			}
			requireQuotaCount(t, mr, "1", "the other holder keeps its slot")
		})
	}
}
