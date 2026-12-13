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

// Package hosting is the seam through which a program that embeds EPP, such as a simulator, hosts it: the clock that
// EPP reads and the context deadlines it makes. The host travels in the context that EPP is given (Into), and EPP reads
// it with From. A context without a host gives the wall clock (Real), so EPP behaves as it does without this package.
//
// Building with the tag hostingstrict makes From panic on a context without a host, so a host's tests find a code path
// that lost the host and would read the wall clock.
package hosting

import (
	"context"
	"time"

	"k8s.io/utils/clock"
)

// Host is the environment that EPP runs in.
type Host interface {
	// Now returns the current time of the host's clock.
	Now() time.Time

	// Clock returns the host's clock, for code that takes a clock.WithTicker.
	Clock() clock.WithTicker

	// WithTimeout is context.WithTimeout on the host's clock.
	WithTimeout(parent context.Context, timeout time.Duration) (context.Context, context.CancelFunc)

	// WithDeadlineCause is context.WithDeadlineCause on the host's clock.
	WithDeadlineCause(parent context.Context, deadline time.Time, cause error) (context.Context, context.CancelFunc)
}

type hostKey struct{}

// Into returns a copy of ctx that carries h.
func Into(ctx context.Context, h Host) context.Context {
	return context.WithValue(ctx, hostKey{}, h)
}

// From returns the host that ctx carries, or Real when it carries none.
func From(ctx context.Context) Host {
	if h, ok := ctx.Value(hostKey{}).(Host); ok {
		return h
	}
	return missingHost()
}

// Now returns the current time of the host that ctx carries.
func Now(ctx context.Context) time.Time {
	return From(ctx).Now()
}

// Since returns the time elapsed since t on the clock of the host that ctx carries.
func Since(ctx context.Context, t time.Time) time.Duration {
	return From(ctx).Now().Sub(t)
}

// Real returns the host of a process that runs EPP on its own: the wall clock and the deadlines of package context.
func Real() Host { return realHost{} }

type realHost struct{}

func (realHost) Now() time.Time          { return time.Now() }
func (realHost) Clock() clock.WithTicker { return clock.RealClock{} }

func (realHost) WithTimeout(parent context.Context, timeout time.Duration) (context.Context, context.CancelFunc) {
	return context.WithTimeout(parent, timeout)
}

func (realHost) WithDeadlineCause(
	parent context.Context,
	deadline time.Time,
	cause error,
) (context.Context, context.CancelFunc) {
	return context.WithDeadlineCause(parent, deadline, cause)
}

// OnClock returns a host on clk: its time, and deadlines that a timer of clk ends (WithDeadlineCauseOn).
// Tests use it with a fake clock.
func OnClock(clk clock.WithTicker) Host { return clockHost{clk: clk} }

type clockHost struct{ clk clock.WithTicker }

func (h clockHost) Now() time.Time          { return h.clk.Now() }
func (h clockHost) Clock() clock.WithTicker { return h.clk }

func (h clockHost) WithTimeout(parent context.Context, timeout time.Duration) (context.Context, context.CancelFunc) {
	return WithDeadlineCauseOn(parent, h.clk, h.clk.Now().Add(timeout), nil)
}

func (h clockHost) WithDeadlineCause(
	parent context.Context,
	deadline time.Time,
	cause error,
) (context.Context, context.CancelFunc) {
	return WithDeadlineCauseOn(parent, h.clk, deadline, cause)
}

// DeadlineClock returns h's clock with h's WithDeadlineCause, for code that takes a clock and makes its context
// deadlines on it (WithDeadlineCauseOn), such as flow control.
func DeadlineClock(h Host) clock.WithTicker {
	return deadlineClock{WithTicker: h.Clock(), host: h}
}

type deadlineClock struct {
	clock.WithTicker
	host Host
}

func (c deadlineClock) WithDeadlineCause(
	parent context.Context,
	deadline time.Time,
	cause error,
) (context.Context, context.CancelFunc) {
	return c.host.WithDeadlineCause(parent, deadline, cause)
}
