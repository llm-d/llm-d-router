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

package http

import (
	"context"
	"strconv"
	"sync"
	"time"

	"golang.org/x/sync/singleflight"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
)

// sharedScrape lets the endpoints of one source that resolve to the same URL
// share a response, so a model server split into several endpoints (one per
// data-parallel rank behind one port) is fetched once per ttl instead of once
// per endpoint. With a zero ttl it is fetched once per scrape slot
// (fwkdl.ScrapeSlot), and again for a poll whose slot is Fresh.
//
// With a ttl, each endpoint's collector ticks on its own schedule, so the
// endpoints of one server do not poll at the same instant. A result is
// therefore kept for ttl. With slots they poll together, and a result serves
// the polls of its slot and older ones until the slot ends. Concurrent misses
// for the same URL, and the same slot, are coalesced into one request.
// Errors are shared too, so a failing server is not fetched once per endpoint.
//
// Consumers must treat a shared result as read-only: other endpoints that poll
// the same URL within ttl, or in one slot, can receive the same parsed value.
type sharedScrape struct {
	ttl   time.Duration
	now   func() time.Time
	group singleflight.Group

	mu         sync.Mutex
	entries    map[string]sharedEntry
	nextSweep  time.Time
	sweepTimer *time.Timer
}

type sharedEntry struct {
	value   any
	err     error
	fetched time.Time
	expires time.Time
	slot    int64 // always 0 with a ttl
}

func newSharedScrape(ttl time.Duration) *sharedScrape {
	return &sharedScrape{ttl: ttl, now: time.Now, entries: map[string]sharedEntry{}}
}

// shares reports whether a poll of meta shares its scrape. With a zero ttl, a
// poll without a slot, or with a slot for other metadata, does not.
func (s *sharedScrape) shares(ctx context.Context, meta *fwkdl.EndpointMetadata) bool {
	if s.ttl > 0 {
		return true
	}
	slot, ok := fwkdl.ScrapeSlotFrom(ctx)
	return ok && (slot.Metadata == nil || slot.Metadata == meta)
}

// get returns the cached result for key if it has not expired, and otherwise
// runs fetch once for all concurrent callers. fetch runs detached from the
// caller that started it, bounded by defaultStepTimeout, so one endpoint's
// cancelled poll does not fail the endpoints waiting on the same request. Each
// caller still stops waiting when its own ctx is done. A fetch in flight at
// shutdown can therefore run for up to defaultStepTimeout after it.
//
// Call it only for a poll that shares (see shares). A poll with a Fresh slot
// joins a fetch in flight or fetches, and does not read the cached result.
//
// The returned time is when the result was fetched, so a cached result keeps
// the time of its fetch, not the time it is read.
func (s *sharedScrape) get(ctx context.Context, key string, fetch func(context.Context) (any, error)) (any, time.Time, error) {
	// A cancelled caller gets neither a cached result nor a detached fetch.
	if err := ctx.Err(); err != nil {
		return nil, time.Time{}, err
	}
	var slot fwkdl.ScrapeSlot
	if s.ttl == 0 {
		slot, _ = fwkdl.ScrapeSlotFrom(ctx)
	}
	if !slot.Fresh {
		if e, ok := s.lookup(key, slot.Index); ok {
			return e.value, e.fetched, e.err
		}
	}
	flight := key
	if s.ttl == 0 {
		// A poll never waits for the fetch of an earlier slot, so a lone endpoint
		// fetches on every poll, as it does without sharing.
		flight = strconv.FormatInt(slot.Index, 10) + " " + key
	}
	ch := s.group.DoChan(flight, func() (any, error) {
		// A flight that finished between lookup and DoChan already stored it.
		if !slot.Fresh {
			if e, ok := s.lookup(key, slot.Index); ok {
				return e, nil
			}
		}
		fetchCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), defaultStepTimeout)
		defer cancel()
		v, err := fetch(fetchCtx)
		return s.store(key, slot, v, err), nil
	})
	select {
	case r := <-ch:
		e, _ := r.Val.(sharedEntry)
		return e.value, e.fetched, e.err
	case <-ctx.Done():
		return nil, time.Time{}, ctx.Err()
	}
}

func (s *sharedScrape) lookup(key string, slot int64) (sharedEntry, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	e, ok := s.entries[key]
	if !ok || e.slot < slot || !s.now().Before(e.expires) {
		return sharedEntry{}, false
	}
	return e, true
}

// store records a result fetched now and returns its entry. A result fetched for
// an older slot does not replace that of a newer one, and an error fetched for a
// Fresh slot does not replace a good result of that slot. At most once per
// sweepEvery it also drops expired entries, so URLs of removed endpoints do
// not accumulate.
func (s *sharedScrape) store(key string, slot fwkdl.ScrapeSlot, v any, err error) sharedEntry {
	now := s.now()
	entry := sharedEntry{value: v, err: err, fetched: now, expires: now.Add(s.ttl), slot: slot.Index}
	if s.ttl == 0 {
		entry.expires = slot.End
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	old, ok := s.entries[key]
	keepGood := slot.Fresh && err != nil && old.slot == slot.Index && old.err == nil
	if !ok || old.slot <= slot.Index && !keepGood {
		s.entries[key] = entry
	}
	if now.Before(s.nextSweep) {
		s.scheduleSweepLocked(now)
		return entry
	}
	for k, e := range s.entries {
		if !now.Before(e.expires) {
			delete(s.entries, k)
		}
	}
	s.nextSweep = now.Add(s.sweepEvery())
	s.scheduleSweepLocked(now)
	return entry
}

func (s *sharedScrape) sweepEvery() time.Duration {
	return max(10*s.ttl, time.Second)
}

// sweepDelayLocked returns how long to wait until the next sweep.
func (s *sharedScrape) sweepDelayLocked(now time.Time) time.Duration {
	if s.nextSweep.IsZero() {
		return s.sweepEvery()
	}
	return max(s.nextSweep.Sub(now), 0)
}

// scheduleSweepLocked arms the sweep timer unless one is already running, and
// stops it when no entries remain to drop.
func (s *sharedScrape) scheduleSweepLocked(now time.Time) {
	if len(s.entries) == 0 {
		if s.sweepTimer != nil {
			s.sweepTimer.Stop()
			s.sweepTimer = nil
		}
		return
	}
	if s.sweepTimer == nil {
		s.sweepTimer = time.AfterFunc(s.sweepDelayLocked(now), s.sweep)
	}
}

// sweep drops expired entries and reschedules itself while entries remain.
func (s *sharedScrape) sweep() {
	now := s.now()
	s.mu.Lock()
	defer s.mu.Unlock()
	for k, e := range s.entries {
		if !now.Before(e.expires) {
			delete(s.entries, k)
		}
	}
	s.nextSweep = now.Add(s.sweepEvery())
	s.sweepTimer = nil
	s.scheduleSweepLocked(now)
}

func (s *sharedScrape) len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.entries)
}
