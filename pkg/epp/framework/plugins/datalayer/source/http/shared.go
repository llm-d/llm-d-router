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
	"sync"
	"time"

	"golang.org/x/sync/singleflight"
)

// sharedScrape lets the endpoints of one source that resolve to the same URL
// share a response, so a model server split into several endpoints (one per
// data-parallel rank behind one port) is fetched once per ttl instead of once
// per endpoint.
//
// Each endpoint's collector ticks on its own schedule, so the endpoints of one
// server do not poll at the same instant. A result is therefore kept for ttl,
// and concurrent misses for the same URL are coalesced into one request.
// Errors are shared too, so a failing server is not fetched once per endpoint.
//
// Consumers must treat a shared result as read-only: every endpoint that polls
// the same URL within ttl receives the same parsed value.
type sharedScrape struct {
	ttl   time.Duration
	now   func() time.Time
	group singleflight.Group

	mu        sync.Mutex
	entries   map[string]sharedEntry
	nextSweep time.Time
}

type scrapeResult struct {
	value     any
	fetchedAt time.Time
}

type sharedEntry struct {
	scrapeResult
	err     error
	expires time.Time
}

func newSharedScrape(ttl time.Duration) *sharedScrape {
	return &sharedScrape{ttl: ttl, now: time.Now, entries: map[string]sharedEntry{}}
}

// get returns the cached result for key if it has not expired, and otherwise
// runs fetch once for all concurrent callers. fetch runs detached from the
// caller that started it, bounded by defaultStepTimeout, so one endpoint's
// cancelled poll does not fail the endpoints waiting on the same request. Each
// caller still stops waiting when its own ctx is done. A fetch in flight at
// shutdown can therefore run for up to defaultStepTimeout after it.
func (s *sharedScrape) get(ctx context.Context, key string, fetch func(context.Context) (any, error)) (scrapeResult, error) {
	// A cancelled caller gets neither a cached result nor a detached fetch.
	if err := ctx.Err(); err != nil {
		return scrapeResult{}, err
	}
	if e, ok := s.lookup(key); ok {
		return e.scrapeResult, e.err
	}
	ch := s.group.DoChan(key, func() (any, error) {
		// A flight that finished between lookup and DoChan already stored it.
		if e, ok := s.lookup(key); ok {
			return e.scrapeResult, e.err
		}
		fetchCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), defaultStepTimeout)
		defer cancel()
		v, err := fetch(fetchCtx)
		result := scrapeResult{value: v, fetchedAt: s.now()}
		s.store(key, result, err)
		return result, err
	})
	select {
	case r := <-ch:
		return r.Val.(scrapeResult), r.Err
	case <-ctx.Done():
		return scrapeResult{}, ctx.Err()
	}
}

func (s *sharedScrape) lookup(key string) (sharedEntry, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	e, ok := s.entries[key]
	if !ok || !s.now().Before(e.expires) {
		return sharedEntry{}, false
	}
	return e, true
}

// store records a result and, at most once per sweepEvery, drops expired
// entries so URLs of removed endpoints do not accumulate.
func (s *sharedScrape) store(key string, result scrapeResult, err error) {
	now := result.fetchedAt
	s.mu.Lock()
	defer s.mu.Unlock()
	s.entries[key] = sharedEntry{scrapeResult: result, err: err, expires: now.Add(s.ttl)}
	if now.Before(s.nextSweep) {
		return
	}
	for k, e := range s.entries {
		if !now.Before(e.expires) {
			delete(s.entries, k)
		}
	}
	s.nextSweep = now.Add(s.sweepEvery())
}

func (s *sharedScrape) sweepEvery() time.Duration {
	return max(10*s.ttl, time.Second)
}

func (s *sharedScrape) len() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.entries)
}
