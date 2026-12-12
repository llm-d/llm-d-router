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

package controller

import (
	"context"
	"sync/atomic"
	"time"

	"k8s.io/utils/clock"
)

// withDeadlineCause is context.WithDeadlineCause with the deadline d on clk.
// The wall clock (also a nil clk) uses context.WithDeadlineCause itself. Another clock ends the context with a timer of
// that clock, because the timers of package context always run on the wall clock.
func withDeadlineCause(
	parent context.Context,
	clk clock.WithTicker,
	d time.Time,
	cause error,
) (context.Context, context.CancelFunc) {
	switch clk.(type) {
	case nil, clock.RealClock, *clock.RealClock:
		return context.WithDeadlineCause(parent, d, cause)
	}
	if cur, ok := parent.Deadline(); ok && cur.Before(d) {
		// The parent ends first, as context.WithDeadlineCause also decides.
		return context.WithCancel(parent)
	}
	inner, cancel := context.WithCancelCause(parent)
	ctx := &clockDeadlineCtx{Context: inner, deadline: d}
	stop := func() { cancel(nil) }
	wait := d.Sub(clk.Now())
	if wait <= 0 {
		ctx.expired.Store(true)
		cancel(cause)
		return ctx, stop
	}
	timer := clk.NewTimer(wait)
	go func() {
		select {
		case <-timer.C():
			if inner.Err() == nil {
				ctx.expired.Store(true)
				cancel(cause)
			}
		case <-inner.Done():
			timer.Stop()
		}
	}()
	return ctx, stop
}

// clockDeadlineCtx reports the deadline of withDeadlineCause and, after that deadline,
// context.DeadlineExceeded from Err.
type clockDeadlineCtx struct {
	context.Context
	deadline time.Time
	expired  atomic.Bool
}

func (c *clockDeadlineCtx) Deadline() (time.Time, bool) { return c.deadline, true }

func (c *clockDeadlineCtx) Err() error {
	err := c.Context.Err()
	if err != nil && c.expired.Load() {
		return context.DeadlineExceeded
	}
	return err
}
