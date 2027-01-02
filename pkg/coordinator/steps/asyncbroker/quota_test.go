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
	"errors"
	"io"
	"net"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/go-logr/logr"
	"github.com/redis/go-redis/v9"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
)

const quotaTestKey = "quota:userid:team-a"

// dropScriptReplyConn fails the reply read of matching EVALSHA commands with
// io.EOF after the server has answered, as a connection reset after the
// script ran would. go-redis then retries the EVALSHA. An empty dropHash
// matches any EVALSHA; dropAll keeps dropping while armed instead of disarming
// after the first drop.
type dropScriptReplyConn struct {
	net.Conn
	armed    *atomic.Bool
	dropHash []byte
	dropAll  bool
	drop     bool
}

func (c *dropScriptReplyConn) Write(b []byte) (int, error) {
	lower := bytes.ToLower(b)
	if bytes.Contains(lower, []byte("\r\nevalsha\r\n")) &&
		(len(c.dropHash) == 0 || bytes.Contains(lower, c.dropHash)) {
		if (c.dropAll && c.armed.Load()) || (!c.dropAll && c.armed.CompareAndSwap(true, false)) {
			c.drop = true
		}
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

func isEvalCmd(cmd redis.Cmder) bool {
	name := cmd.Name()
	return name == "eval" || name == "evalsha"
}

func newQuotaClassifier(rdb *redis.Client, limit, windowSeconds int, logger logr.Logger) *asyncQuotaClassifier {
	return &asyncQuotaClassifier{
		rdb: rdb,
		cfg: asyncQuotaConfig{
			Prefix: "quota:", Attribute: "userid",
			Limits: map[string]int{"team-a": limit}, WindowSeconds: windowSeconds,
		},
		logger: logger,
	}
}

func newQuotaTestClient(t *testing.T, mr *miniredis.Miniredis) *redis.Client {
	t.Helper()
	rdb := redis.NewClient(&redis.Options{Addr: mr.Addr()})
	t.Cleanup(func() { _ = rdb.Close() })
	require.NoError(t, quotaAcquireScript.Load(t.Context(), rdb).Err())
	require.NoError(t, quotaRollbackScript.Load(t.Context(), rdb).Err())
	require.NoError(t, quotaReleaseScript.Load(t.Context(), rdb).Err())
	return rdb
}

// newLosingReplyClassifier returns a classifier for team-a with the given
// limit. The reply to the next script run after armed is set is lost. The
// scripts are loaded up front so Script.Run executes them through EVALSHA
// instead of answering NOSCRIPT first.
func newLosingReplyClassifier(t *testing.T, limit int) (*asyncQuotaClassifier, *miniredis.Miniredis, *atomic.Bool) {
	t.Helper()
	return newDropReplyClassifier(t, limit, nil, false)
}

func newDropReplyClassifier(t *testing.T, limit int, dropHash []byte, dropAll bool) (*asyncQuotaClassifier, *miniredis.Miniredis, *atomic.Bool) {
	t.Helper()
	mr := miniredis.RunT(t)
	armed := &atomic.Bool{}
	opts := &redis.Options{
		Addr: mr.Addr(),
		Dialer: func(ctx context.Context, network, addr string) (net.Conn, error) {
			conn, err := (&net.Dialer{}).DialContext(ctx, network, addr)
			if err != nil {
				return nil, err
			}
			return &dropScriptReplyConn{Conn: conn, armed: armed, dropHash: dropHash, dropAll: dropAll}, nil
		},
	}
	if dropAll {
		opts.MinRetryBackoff = time.Millisecond
		opts.MaxRetryBackoff = 5 * time.Millisecond
	}
	rdb := redis.NewClient(opts)
	t.Cleanup(func() { _ = rdb.Close() })
	require.NoError(t, quotaAcquireScript.Load(t.Context(), rdb).Err())
	require.NoError(t, quotaRollbackScript.Load(t.Context(), rdb).Err())
	require.NoError(t, quotaReleaseScript.Load(t.Context(), rdb).Err())
	return newQuotaClassifier(rdb, limit, 60, logr.New(failOnErrorSink{t: t})), mr, armed
}

func requireQuotaCount(t *testing.T, mr *miniredis.Miniredis, want string, msg string) {
	t.Helper()
	got, err := mr.Get(quotaTestKey)
	require.NoError(t, err)
	require.Equal(t, want, got, msg)
}

func quotaGuardKeys(mr *miniredis.Miniredis) []string {
	const prefix = "quota-call:" + quotaTestKey + ":"
	var guards []string
	for _, key := range mr.Keys() {
		if strings.HasPrefix(key, prefix) {
			guards = append(guards, key)
		}
	}
	return guards
}

func quotaGuardKeySet(mr *miniredis.Miniredis) map[string]struct{} {
	keys := quotaGuardKeys(mr)
	set := make(map[string]struct{}, len(keys))
	for _, key := range keys {
		set[key] = struct{}{}
	}
	return set
}

func newQuotaGuardKey(mr *miniredis.Miniredis, existing map[string]struct{}) string {
	for _, key := range quotaGuardKeys(mr) {
		if _, seen := existing[key]; !seen {
			return key
		}
	}
	return ""
}

func waitRollback(t *testing.T, done <-chan struct{}) {
	t.Helper()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		require.FailNow(t, "timed out waiting for async quota rollback")
	}
}

type logEntry struct {
	level int
	msg   string
	kvs   []any
}

type recordLogsSink struct {
	mu     sync.Mutex
	infos  []logEntry
	errors []string
}

func (s *recordLogsSink) Init(_ logr.RuntimeInfo) {}
func (s *recordLogsSink) Enabled(level int) bool  { return level <= logutil.DEBUG }
func (s *recordLogsSink) Info(level int, msg string, keysAndValues ...any) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.infos = append(s.infos, logEntry{
		level: level,
		msg:   msg,
		kvs:   append([]any(nil), keysAndValues...),
	})
}

func (s *recordLogsSink) Error(_ error, msg string, _ ...any) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.errors = append(s.errors, msg)
}
func (s *recordLogsSink) WithValues(_ ...any) logr.LogSink { return s }
func (s *recordLogsSink) WithName(_ string) logr.LogSink   { return s }

func (s *recordLogsSink) snapshot() ([]logEntry, []string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]logEntry(nil), s.infos...), append([]string(nil), s.errors...)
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

func TestAsyncQuotaScriptCallsHaveADeadline(t *testing.T) {
	q, _, _ := newLosingReplyClassifier(t, 2)
	var remaining []time.Duration
	q.rdb.AddHook(processHook{fn: func(next redis.ProcessHook) redis.ProcessHook {
		return func(ctx context.Context, cmd redis.Cmder) error {
			if isEvalCmd(cmd) {
				rem := time.Duration(-1)
				if deadline, ok := ctx.Deadline(); ok {
					rem = time.Until(deadline)
				}
				remaining = append(remaining, rem)
			}
			return next(ctx, cmd)
		}
	}})

	_, release, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.NotNil(t, release)
	release()

	require.Len(t, remaining, 2, "one acquire and one release")
	for _, rem := range remaining {
		require.Positive(t, rem, "the script call has a deadline")
		require.LessOrEqual(t, rem, quotaCallTimeout)
	}
}

func TestAsyncQuotaCallGuardsExpire(t *testing.T) {
	q, mr, _ := newLosingReplyClassifier(t, 2)

	_, release, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.NotNil(t, release)
	release()

	guards := quotaGuardKeys(mr)
	require.Len(t, guards, 2, "one guard for the acquire and one for the release")
	for _, key := range guards {
		require.Equal(t, quotaCallGuardTTL, mr.TTL(key), key)
	}
}

func TestAsyncQuotaClassifyLostAllRepliesRollsBackSlot(t *testing.T) {
	dropHash := []byte(strings.ToLower(quotaAcquireScript.Hash()))
	q, mr, armed := newDropReplyClassifier(t, 2, dropHash, true)

	class1, release1, err := q.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.Equal(t, asyncClassificationReserved, class1)
	require.NotNil(t, release1)
	requireQuotaCount(t, mr, "1", "first holder takes one slot")

	existingGuards := quotaGuardKeySet(mr)
	armed.Store(true)
	class2, release2, err := q.classify(t.Context(), "team-a")
	require.Error(t, err)
	require.Equal(t, asyncClassificationReserved, class2)
	require.Nil(t, release2)

	require.EventuallyWithT(t, func(c *assert.CollectT) {
		got, getErr := mr.Get(quotaTestKey)
		assert.NoError(c, getErr)
		assert.Equal(c, "1", got)
		guardKey := newQuotaGuardKey(mr, existingGuards)
		if assert.NotEmpty(c, guardKey) {
			val, gErr := mr.Get(guardKey)
			assert.NoError(c, gErr)
			assert.Equal(c, "0", val)
		}
	}, 2*time.Second, 10*time.Millisecond, "lost-reply acquire rolls back its slot and leaves the other holder intact")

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
	rdb := newQuotaTestClient(t, mr)

	var evals atomic.Int32
	rdb.AddHook(processHook{fn: func(next redis.ProcessHook) redis.ProcessHook {
		return func(ctx context.Context, cmd redis.Cmder) error {
			if isEvalCmd(cmd) {
				evals.Add(1)
			}
			return next(ctx, cmd)
		}
	}})
	q := newQuotaClassifier(rdb, 2, 60, logr.New(failOnErrorSink{t: t}))

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	class, release, err := q.classify(ctx, "team-a")
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, asyncClassificationReserved, class)
	require.Nil(t, release)
	require.Zero(t, evals.Load(), "neither acquire nor rollback should call Redis")
}

func TestAsyncQuotaFailedIncrementLeavesGuardAbsent(t *testing.T) {
	mr := miniredis.RunT(t)
	// Parses as a Lua number below the limit, but Redis INCR rejects it.
	require.NoError(t, mr.Set(quotaTestKey, "1.5"))

	rdb := newQuotaTestClient(t, mr)

	var (
		evals              atomic.Int32
		guardsAfterAcquire []string
		rollbackDone       = make(chan struct{})
	)
	rdb.AddHook(processHook{fn: func(next redis.ProcessHook) redis.ProcessHook {
		return func(ctx context.Context, cmd redis.Cmder) error {
			err := next(ctx, cmd)
			if !isEvalCmd(cmd) {
				return err
			}
			switch evals.Add(1) {
			case 1:
				guardsAfterAcquire = quotaGuardKeys(mr)
			case 2:
				close(rollbackDone)
			}
			return err
		}
	}})
	q := newQuotaClassifier(rdb, 2, 60, logr.New(failOnErrorSink{t: t}))

	class, release, err := q.classify(t.Context(), "team-a")
	require.Error(t, err)
	require.Equal(t, asyncClassificationReserved, class)
	require.Nil(t, release)

	waitRollback(t, rollbackDone)
	require.Equal(t, int32(2), evals.Load(), "one acquire and one rollback")
	require.Empty(t, guardsAfterAcquire, "failed INCR must abort before setting the guard")
	guards := quotaGuardKeys(mr)
	require.Len(t, guards, 1, "rollback fences the failed acquire token")
	val, err := mr.Get(guards[0])
	require.NoError(t, err)
	require.Equal(t, "0", val)
	requireQuotaCount(t, mr, "1.5", "non-integer counter stays unchanged")
}

func TestAsyncQuotaFailedClassifyRollsBackGrant(t *testing.T) {
	tests := []struct {
		name          string
		windowSeconds int
	}{
		{name: "short_window", windowSeconds: 10},
		{name: "window_exceeds_guard_ttl", windowSeconds: 300},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			mr := miniredis.RunT(t)
			directRdb := newQuotaTestClient(t, mr)
			directQ := newQuotaClassifier(directRdb, 2, tc.windowSeconds, logr.New(failOnErrorSink{t: t}))

			class1, release1, err := directQ.classify(t.Context(), "team-a")
			require.NoError(t, err)
			require.Equal(t, asyncClassificationReserved, class1)
			require.NotNil(t, release1)

			existingGuards := quotaGuardKeySet(mr)
			rdb := newQuotaTestClient(t, mr)
			q := newQuotaClassifier(rdb, 2, tc.windowSeconds, logr.New(failOnErrorSink{t: t}))

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()

			var (
				evals               atomic.Int32
				setupErr            error
				rollbackCtxErr      error
				rollbackHasDeadline bool
				rollbackRemaining   time.Duration
				rollbackErr         error
				rollbackDone        = make(chan struct{})
			)
			rdb.AddHook(processHook{fn: func(next redis.ProcessHook) redis.ProcessHook {
				return func(callCtx context.Context, cmd redis.Cmder) error {
					if !isEvalCmd(cmd) {
						return next(callCtx, cmd)
					}
					switch evals.Add(1) {
					case 1:
						setupErr = next(t.Context(), cmd)
						cancel()
						cmd.SetErr(context.Canceled)
						return context.Canceled
					case 2:
						rollbackCtxErr = callCtx.Err()
						var deadline time.Time
						deadline, rollbackHasDeadline = callCtx.Deadline()
						rollbackRemaining = time.Until(deadline)
						rollbackErr = next(callCtx, cmd)
						close(rollbackDone)
						return rollbackErr
					default:
						return next(callCtx, cmd)
					}
				}
			}})

			class, release, err := q.classify(ctx, "team-a")
			require.NoError(t, setupErr)
			require.ErrorIs(t, err, context.Canceled)
			require.Equal(t, asyncClassificationReserved, class)
			require.Nil(t, release)

			waitRollback(t, rollbackDone)
			require.NoError(t, rollbackCtxErr, "cleanup must outlive the canceled acquire")
			require.True(t, rollbackHasDeadline, "cleanup must have its own deadline")
			require.Positive(t, rollbackRemaining)
			require.LessOrEqual(t, rollbackRemaining, quotaRollbackTimeout)
			require.NoError(t, rollbackErr)
			requireQuotaCount(t, mr, "1", "the other holder keeps its slot")

			guardKey := newQuotaGuardKey(mr, existingGuards)
			require.NotEmpty(t, guardKey)
			require.NoError(t, quotaRollbackScript.Run(t.Context(), directRdb, []string{quotaTestKey, guardKey}, tc.windowSeconds, quotaCallGuardTTL.Milliseconds()).Err())
			requireQuotaCount(t, mr, "1", "retrying rollback must not decrement another holder's slot")
		})
	}
}

func TestAsyncQuotaRollbackFencesLateAcquire(t *testing.T) {
	const windowSeconds = 10
	mr := miniredis.RunT(t)
	directRdb := newQuotaTestClient(t, mr)
	directQ := newQuotaClassifier(directRdb, 2, windowSeconds, logr.New(failOnErrorSink{t: t}))

	class1, release1, err := directQ.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.Equal(t, asyncClassificationReserved, class1)
	require.NotNil(t, release1)

	existingGuards := quotaGuardKeySet(mr)
	rdb := newQuotaTestClient(t, mr)
	q := newQuotaClassifier(rdb, 2, windowSeconds, logr.New(failOnErrorSink{t: t}))

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	var (
		evals        atomic.Int32
		rollbackErr  error
		rollbackDone = make(chan struct{})
	)
	rdb.AddHook(processHook{fn: func(next redis.ProcessHook) redis.ProcessHook {
		return func(callCtx context.Context, cmd redis.Cmder) error {
			if !isEvalCmd(cmd) {
				return next(callCtx, cmd)
			}
			switch evals.Add(1) {
			case 1:
				cancel()
				cmd.SetErr(context.Canceled)
				return context.Canceled
			case 2:
				rollbackErr = next(callCtx, cmd)
				close(rollbackDone)
				return rollbackErr
			default:
				return next(callCtx, cmd)
			}
		}
	}})

	class, release, err := q.classify(ctx, "team-a")
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, asyncClassificationReserved, class)
	require.Nil(t, release)

	waitRollback(t, rollbackDone)
	require.NoError(t, rollbackErr)
	requireQuotaCount(t, mr, "1", "rollback without a grant must leave the other holder intact")

	guardKey := newQuotaGuardKey(mr, existingGuards)
	require.NotEmpty(t, guardKey)
	require.NoError(t, quotaRollbackScript.Run(t.Context(), directRdb, []string{quotaTestKey, guardKey}, windowSeconds, quotaCallGuardTTL.Milliseconds()).Err())
	requireQuotaCount(t, mr, "1", "retrying rollback must leave the counter unchanged")

	res, err := quotaAcquireScript.Run(t.Context(), directRdb, []string{quotaTestKey, guardKey}, 2, windowSeconds, quotaCallGuardTTL.Milliseconds()).Int64()
	require.NoError(t, err)
	require.Zero(t, res, "a late acquire must not take a slot")
	requireQuotaCount(t, mr, "1", "fenced late acquire must not increment the counter")
}

func TestAsyncQuotaRollbackSkipsExpiredCounter(t *testing.T) {
	const windowSeconds = 10
	mr := miniredis.RunT(t)
	directRdb := newQuotaTestClient(t, mr)
	directQ := newQuotaClassifier(directRdb, 2, windowSeconds, logr.New(failOnErrorSink{t: t}))

	class1, release1, err := directQ.classify(t.Context(), "team-a")
	require.NoError(t, err)
	require.Equal(t, asyncClassificationReserved, class1)
	require.NotNil(t, release1)

	rdb := newQuotaTestClient(t, mr)
	q := newQuotaClassifier(rdb, 2, windowSeconds, logr.New(failOnErrorSink{t: t}))

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	var (
		evals        atomic.Int32
		setupErr     error
		rollbackErr  error
		rollbackDone = make(chan struct{})
	)
	rdb.AddHook(processHook{fn: func(next redis.ProcessHook) redis.ProcessHook {
		return func(callCtx context.Context, cmd redis.Cmder) error {
			if !isEvalCmd(cmd) {
				return next(callCtx, cmd)
			}
			switch evals.Add(1) {
			case 1:
				setupErr = next(t.Context(), cmd)
				mr.FastForward(windowSeconds * time.Second)
				if _, _, err := directQ.classify(t.Context(), "team-a"); err != nil {
					setupErr = err
				}
				cancel()
				cmd.SetErr(context.Canceled)
				return context.Canceled
			case 2:
				rollbackErr = next(callCtx, cmd)
				close(rollbackDone)
				return rollbackErr
			default:
				return next(callCtx, cmd)
			}
		}
	}})

	class, release, err := q.classify(ctx, "team-a")
	require.NoError(t, setupErr)
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, asyncClassificationReserved, class)
	require.Nil(t, release)

	waitRollback(t, rollbackDone)
	require.NoError(t, rollbackErr)
	requireQuotaCount(t, mr, "1", "rollback must not decrement a counter recreated after window expiry")
}

func TestAsyncQuotaRollbackFailureStillFailsOpen(t *testing.T) {
	mr := miniredis.RunT(t)
	rdb := redis.NewClient(&redis.Options{Addr: mr.Addr(), MaxRetries: -1})
	t.Cleanup(func() { _ = rdb.Close() })
	require.NoError(t, quotaAcquireScript.Load(t.Context(), rdb).Err())
	require.NoError(t, quotaRollbackScript.Load(t.Context(), rdb).Err())
	sink := &recordLogsSink{}
	q := newQuotaClassifier(rdb, 2, 60, logr.New(sink))

	acquireErr := errors.New("acquire failed")
	rollbackErr := errors.New("rollback failed")
	allowRollback := make(chan struct{})
	var evals atomic.Int32
	rdb.AddHook(processHook{fn: func(next redis.ProcessHook) redis.ProcessHook {
		return func(callCtx context.Context, cmd redis.Cmder) error {
			if !isEvalCmd(cmd) {
				return next(callCtx, cmd)
			}
			switch evals.Add(1) {
			case 1:
				cmd.SetErr(acquireErr)
				return acquireErr
			default:
				select {
				case <-allowRollback:
				case <-callCtx.Done():
					cmd.SetErr(callCtx.Err())
					return callCtx.Err()
				}
				cmd.SetErr(rollbackErr)
				return rollbackErr
			}
		}
	}})

	class, release, err := q.classify(t.Context(), "team-a")
	require.ErrorIs(t, err, acquireErr)
	require.Equal(t, asyncClassificationReserved, class)
	require.Nil(t, release)

	close(allowRollback)
	require.EventuallyWithT(t, func(c *assert.CollectT) {
		infos, errMsgs := sink.snapshot()
		assert.Empty(c, errMsgs, "rollback failure must not emit a duplicate error log")
		if assert.Len(c, infos, 1) {
			assert.Equal(c, logutil.DEBUG, infos[0].level)
			assert.Contains(c, infos[0].msg, "quota rollback failed")
			assert.Contains(c, infos[0].kvs, "team-a")
			assert.Contains(c, infos[0].kvs, rollbackErr)
		}
	}, 2*time.Second, 10*time.Millisecond)
}
