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
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/utils/clock"
	testclock "k8s.io/utils/clock/testing"
)

var epoch = time.Date(2000, 1, 1, 0, 0, 0, 0, time.UTC)

// TestFromGivesTheHostOfInto checks that Now and Since read the host that the context carries.
func TestFromGivesTheHostOfInto(t *testing.T) {
	clk := testclock.NewFakeClock(epoch)
	ctx := Into(context.Background(), OnClock(clk))

	assert.Equal(t, epoch, Now(ctx))
	clk.Step(time.Minute)
	assert.Equal(t, time.Minute, Since(ctx, epoch))
	assert.Equal(t, clock.WithTicker(clk), From(ctx).Clock())
}

// TestOnClockWithTimeoutEndsOnClock checks that WithTimeout of OnClock ends when the clock passes the timeout, with
// DeadlineExceeded as its error and cause, as context.WithTimeout does.
func TestOnClockWithTimeoutEndsOnClock(t *testing.T) {
	clk := testclock.NewFakeClock(epoch)
	ctx, cancel := OnClock(clk).WithTimeout(t.Context(), time.Minute)
	defer cancel()

	d, ok := ctx.Deadline()
	assert.True(t, ok)
	assert.Equal(t, epoch.Add(time.Minute), d)
	require.Eventually(t, clk.HasWaiters, time.Second, time.Millisecond)
	assert.NoError(t, ctx.Err())

	clk.Step(time.Minute)
	waitDone(t, ctx.Done())
	assert.ErrorIs(t, ctx.Err(), context.DeadlineExceeded)
	assert.ErrorIs(t, context.Cause(ctx), context.DeadlineExceeded)
}

// recordingHost is a host on a fake clock whose deadlines record their time and end only with their parent or their
// cancel function.
// TestOnClockEveryRunsOnTicks checks that Every calls fn at each tick of the host's clock, and not after the context
// ends.
func TestOnClockEveryRunsOnTicks(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		clk := testclock.NewFakeClock(epoch)
		ctx, cancel := context.WithCancel(t.Context())
		var calls []time.Time
		OnClock(clk).Every(ctx, "test", time.Second, func(context.Context) { calls = append(calls, clk.Now()) })

		synctest.Wait()
		assert.Empty(t, calls, "the first call should wait one interval")
		clk.Step(time.Second)
		synctest.Wait()
		clk.Step(time.Second)
		synctest.Wait()
		assert.Equal(t, []time.Time{epoch.Add(time.Second), epoch.Add(2 * time.Second)}, calls)

		cancel()
		synctest.Wait()
		clk.Step(time.Second)
		synctest.Wait()
		assert.Len(t, calls, 2, "Every should not run after the context ends")
	})
}

type recordingHost struct {
	Host
	deadlines []time.Time
}

func (h *recordingHost) WithDeadlineCause(
	parent context.Context,
	d time.Time,
	_ error,
) (context.Context, context.CancelFunc) {
	h.deadlines = append(h.deadlines, d)
	return context.WithCancel(parent)
}

// TestDeadlineClockMakesDeadlinesOnTheHost checks that WithDeadlineCauseOn with the clock of DeadlineClock makes the
// deadline with the host's WithDeadlineCause, and no timer of the host's clock.
func TestDeadlineClockMakesDeadlinesOnTheHost(t *testing.T) {
	clk := testclock.NewFakeClock(epoch)
	h := &recordingHost{Host: OnClock(clk)}
	ctx, cancel := WithDeadlineCauseOn(t.Context(), DeadlineClock(h), epoch.Add(time.Minute), errors.New("cause"))
	defer cancel()

	assert.Equal(t, []time.Time{epoch.Add(time.Minute)}, h.deadlines)
	assert.False(t, clk.HasWaiters())
	assert.NoError(t, ctx.Err())
}
