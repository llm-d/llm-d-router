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

package hosting

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	testclock "k8s.io/utils/clock/testing"
)

var (
	errDeadlineCause = errors.New("deadline cause")
	errParentCause   = errors.New("parent cause")
)

func waitDone(t *testing.T, done <-chan struct{}) {
	t.Helper()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for the context to end")
	}
}

// TestWithDeadlineCauseEndsOnClock checks that a deadline on a FakeClock ends when the clock reaches it, with
// DeadlineExceeded and the cause, and not by wall time.
func TestWithDeadlineCauseEndsOnClock(t *testing.T) {
	t.Parallel()
	start := time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC)
	clk := testclock.NewFakeClock(start)
	ctx, cancel := WithDeadlineCauseOn(t.Context(), clk, start.Add(time.Minute), errDeadlineCause)
	defer cancel()

	d, ok := ctx.Deadline()
	assert.True(t, ok)
	assert.Equal(t, start.Add(time.Minute), d)
	require.Eventually(t, clk.HasWaiters, time.Second, time.Millisecond, "the deadline should wait on a timer of clk")
	assert.NoError(t, ctx.Err(), "the deadline should not end before clk reaches it")

	clk.Step(time.Minute)
	waitDone(t, ctx.Done())
	assert.ErrorIs(t, ctx.Err(), context.DeadlineExceeded)
	assert.ErrorIs(t, context.Cause(ctx), errDeadlineCause)
}

// TestWithDeadlineCauseEndsWithParent checks that a context whose parent ends first keeps the parent's error and
// cause when clk later reaches the deadline.
func TestWithDeadlineCauseEndsWithParent(t *testing.T) {
	t.Parallel()
	start := time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC)
	clk := testclock.NewFakeClock(start)
	parent, cancelParent := context.WithCancelCause(t.Context())
	ctx, cancel := WithDeadlineCauseOn(parent, clk, start.Add(time.Minute), errDeadlineCause)
	defer cancel()

	cancelParent(errParentCause)
	waitDone(t, ctx.Done())
	clk.Step(time.Minute)
	assert.ErrorIs(t, ctx.Err(), context.Canceled)
	assert.ErrorIs(t, context.Cause(ctx), errParentCause)
	require.Eventually(t, func() bool { return !clk.HasWaiters() }, time.Second, time.Millisecond,
		"the timer of the deadline should stop when the parent ends")
}

// TestWithDeadlineCauseEndsWithCancel checks that the cancel function ends the context with Canceled and stops the
// timer, and that the deadline does not change the error after it.
func TestWithDeadlineCauseEndsWithCancel(t *testing.T) {
	t.Parallel()
	start := time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC)
	clk := testclock.NewFakeClock(start)
	ctx, cancel := WithDeadlineCauseOn(t.Context(), clk, start.Add(time.Minute), errDeadlineCause)

	cancel()
	waitDone(t, ctx.Done())
	clk.Step(time.Minute)
	assert.ErrorIs(t, ctx.Err(), context.Canceled)
	assert.ErrorIs(t, context.Cause(ctx), context.Canceled)
	require.Eventually(t, func() bool { return !clk.HasWaiters() }, time.Second, time.Millisecond,
		"the timer of the deadline should stop when the context is cancelled")
}

// TestWithDeadlineCausePastDeadline checks that a deadline that clk has passed ends the context at once, with no timer.
func TestWithDeadlineCausePastDeadline(t *testing.T) {
	t.Parallel()
	start := time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC)
	clk := testclock.NewFakeClock(start)
	ctx, cancel := WithDeadlineCauseOn(t.Context(), clk, start, errDeadlineCause)
	defer cancel()

	assert.ErrorIs(t, ctx.Err(), context.DeadlineExceeded)
	assert.ErrorIs(t, context.Cause(ctx), errDeadlineCause)
	assert.False(t, clk.HasWaiters())
}
