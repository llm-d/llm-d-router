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
	"sync"
	"time"

	"k8s.io/utils/clock"
)

// deadliner is a clock that makes its own context deadlines, such as the clock of DeadlineClock. A host that moves its
// clock only at points it controls gives one, so that a deadline ends when the host decides and makes no timer of the
// host's clock.
type deadliner interface {
	WithDeadlineCause(parent context.Context, deadline time.Time, cause error) (context.Context, context.CancelFunc)
}

// WithDeadlineCauseOn is context.WithDeadlineCause with the deadline d on clk. A nil cause means
// context.DeadlineExceeded, as in context.WithDeadlineCause.
//   - The wall clock (also a nil clk) uses context.WithDeadlineCause itself.
//   - A clk with a WithDeadlineCause method makes the deadline itself.
//   - Another clock ends the context with a timer of that clock, because the timers of package context always run on
//     the wall clock. Err reports what ended the context, as context.WithDeadlineCause does, but a context derived from
//     it reports context.Canceled after the deadline; context.Cause reports cause on both.
func WithDeadlineCauseOn(
	parent context.Context,
	clk clock.WithTicker,
	d time.Time,
	cause error,
) (context.Context, context.CancelFunc) {
	switch c := clk.(type) {
	case nil, clock.RealClock, *clock.RealClock:
		return context.WithDeadlineCause(parent, d, cause)
	case deadliner:
		return c.WithDeadlineCause(parent, d, cause)
	}
	if cause == nil {
		cause = context.DeadlineExceeded
	}
	if cur, ok := parent.Deadline(); ok && cur.Before(d) {
		// The parent ends first, as context.WithDeadlineCause also decides.
		return context.WithCancel(parent)
	}
	// inner ends only through end, so the first of the parent, the deadline and the cancel function sets err.
	inner, cancelInner := context.WithCancelCause(context.WithoutCancel(parent))
	ctx := &clockDeadlineCtx{Context: inner, deadline: d}
	end := func(err, cause error) {
		ctx.mu.Lock()
		defer ctx.mu.Unlock()
		if ctx.err == nil {
			ctx.err = err
			cancelInner(cause)
		}
	}
	stop := func() { end(context.Canceled, context.Canceled) }
	if err := parent.Err(); err != nil {
		end(err, context.Cause(parent))
		return ctx, stop
	}
	wait := d.Sub(clk.Now())
	if wait <= 0 {
		end(context.DeadlineExceeded, cause)
		return ctx, stop
	}
	stopParent := context.AfterFunc(parent, func() { end(parent.Err(), context.Cause(parent)) })
	timer := clk.NewTimer(wait)
	go func() {
		defer stopParent()
		select {
		case <-timer.C():
			end(context.DeadlineExceeded, cause)
		case <-inner.Done():
			timer.Stop()
		}
	}()
	return ctx, stop
}

// clockDeadlineCtx is the context of WithDeadlineCauseOn on a clock that has no WithDeadlineCause method.
type clockDeadlineCtx struct {
	context.Context
	deadline time.Time

	mu  sync.Mutex
	err error
}

func (c *clockDeadlineCtx) Deadline() (time.Time, bool) { return c.deadline, true }

func (c *clockDeadlineCtx) Err() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.err
}
