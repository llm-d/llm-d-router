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

package sessionstate

import (
	"cmp"
	"context"
	"fmt"
	"runtime/debug"
	"slices"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	defaultEventBufferSize        = 1024
	defaultEventSubscriberTimeout = 5 * time.Second
)

// SessionEventType discriminates between session lifecycle status transitions
// and endpoint footprint changes.
type SessionEventType string

const (
	// EventSessionStatusChanged fires when a session transitions between
	// lifecycle statuses (for example Running -> Acting, Acting -> Idle, or
	// Idle -> Archived).
	EventSessionStatusChanged SessionEventType = "SessionStatusChanged"

	// EventSessionFootprintTransferred fires when a session's KV footprint is
	// placed on a new endpoint, transferred out of band, or unbound by endpoint
	// deletion.
	EventSessionFootprintTransferred SessionEventType = "SessionFootprintTransferred"
)

// SessionEvent is an immutable point-in-time notification emitted after a
// session state mutation commits.
type SessionEvent struct {
	Type           SessionEventType
	Reason         SessionEventReason
	Timestamp      time.Time
	SessionID      string
	PrevStatus     LifecycleStatus
	CurrStatus     LifecycleStatus
	SourceEndpoint string
	TargetEndpoint string
	Snapshot       SessionState
}

// SessionEventSubscriber is implemented by plugins that react asynchronously
// to session lifecycle status changes and endpoint footprint updates.
type SessionEventSubscriber interface {
	fwkplugin.Plugin
	OnSessionEvent(ctx context.Context, event SessionEvent)
}

func cloneSessionEvent(ev SessionEvent) SessionEvent {
	ev.Snapshot = cloneSessionState(ev.Snapshot)
	return ev
}

type namedSubscriber struct {
	name string
	sub  SessionEventSubscriber
}

// eventDispatcher drains committed SessionEvents on a single background
// goroutine and delivers each event to discovered SessionEventSubscriber
// plugins with a per-call timeout.
type eventDispatcher struct {
	ctx               context.Context
	handle            fwkplugin.Handle
	ch                chan SessionEvent
	subscriberTimeout time.Duration
	subOnce           sync.Once
	subscribers       []namedSubscriber
	onNoSubscribers   func()
	onDrop            func(reason string)
}

func newEventDispatcher(
	ctx context.Context,
	handle fwkplugin.Handle,
	bufferSize int,
	subscriberTimeout time.Duration,
) *eventDispatcher {
	if bufferSize <= 0 {
		bufferSize = defaultEventBufferSize
	}
	if subscriberTimeout <= 0 {
		subscriberTimeout = defaultEventSubscriberTimeout
	}
	return &eventDispatcher{
		ctx:               ctx,
		handle:            handle,
		ch:                make(chan SessionEvent, bufferSize),
		subscriberTimeout: subscriberTimeout,
	}
}

func (d *eventDispatcher) recordDrop(reason string) {
	if d.onDrop != nil {
		d.onDrop(reason)
		return
	}
	recordSessionEventDropped(reason)
}

// enqueue performs a non-blocking send onto the bounded event channel. When
// the dispatcher has stopped or the buffer is full, the event is dropped and
// llm_d_epp_session_events_dropped_total is incremented.
func (d *eventDispatcher) enqueue(ev SessionEvent) {
	if d == nil {
		return
	}
	if d.ctx != nil && d.ctx.Err() != nil {
		d.recordDrop(dropReasonDispatcherStopped)
		return
	}
	select {
	case d.ch <- ev:
	default:
		d.recordDrop(dropReasonBufferFull)
	}
}

func (d *eventDispatcher) run(ctx context.Context) {
	if d == nil || ctx == nil {
		return
	}
	for {
		select {
		case <-ctx.Done():
			return
		case ev := <-d.ch:
			d.dispatch(ctx, ev)
		}
	}
}

func (d *eventDispatcher) dispatch(ctx context.Context, ev SessionEvent) {
	subscribers := d.discoverSubscribers()
	for i := range subscribers {
		if ctx.Err() != nil {
			return
		}
		d.invokeSubscriber(ctx, subscribers[i], ev)
	}
}

func (d *eventDispatcher) invokeSubscriber(ctx context.Context, sub namedSubscriber, ev SessionEvent) {
	callCtx, cancel := context.WithTimeout(ctx, d.subscriberTimeout)
	defer cancel()
	defer func() {
		if r := recover(); r != nil {
			log.FromContext(ctx).Error(
				fmt.Errorf("%v", r),
				"SessionEventSubscriber panicked",
				"subscriber", sub.name,
				"eventType", ev.Type,
				"reason", ev.Reason,
				"sessionId", ev.SessionID,
				"stack", string(debug.Stack()),
			)
		}
	}()

	sub.sub.OnSessionEvent(callCtx, cloneSessionEvent(ev))
	if callErr := callCtx.Err(); callErr != nil && ctx.Err() == nil {
		log.FromContext(ctx).Error(
			callErr,
			"SessionEventSubscriber call timed out",
			"subscriber", sub.name,
			"eventType", ev.Type,
			"reason", ev.Reason,
			"sessionId", ev.SessionID,
		)
	}
}

// discoverSubscribers reads and sorts the handle's SessionEventSubscriber
// plugins once on the first dispatched event. EPP adds all plugins to the
// handle during startup before traffic arrives. When zero subscribers exist,
// onNoSubscribers clears the registry sink so steady-state turns pay zero
// event-cloning or flushing overhead.
func (d *eventDispatcher) discoverSubscribers() []namedSubscriber {
	d.subOnce.Do(func() {
		if d.handle == nil {
			if d.onNoSubscribers != nil {
				d.onNoSubscribers()
			}
			return
		}
		all := d.handle.GetAllPluginsWithNames()
		var subs []namedSubscriber
		for name, plg := range all {
			if sub, ok := plg.(SessionEventSubscriber); ok {
				subs = append(subs, namedSubscriber{name: name, sub: sub})
			}
		}
		slices.SortFunc(subs, func(a, b namedSubscriber) int {
			return cmp.Compare(a.name, b.name)
		})
		d.subscribers = subs
		if len(subs) == 0 && d.onNoSubscribers != nil {
			d.onNoSubscribers()
		}
	})
	return d.subscribers
}
