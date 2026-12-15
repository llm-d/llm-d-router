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

package kvcache

import (
	"context"
	"sort"
	"sync"
	"time"

	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// SpeculativeIndex records routing decisions as hints: per request block key,
// the pods a request carrying that block was routed to and when each hint
// expires. The matcher reads it next to the KV-block index and scores a hint
// as a speculative entry, so a request sharing a prefix with one routed
// moments earlier matches that pod before the engine's KV-events confirm the
// blocks. Hints are held outside kvblock.Index: they take no room in a key's
// pod cache, expire without an index write, and are local to the process.
//
// Hints live in two generations. Add writes the current one. Run retires it
// once per TTL and drops the one retired before it, whose hints have all
// expired by then, so reclaiming memory does not scan the hints.
type SpeculativeIndex struct {
	ttl time.Duration

	mu                      sync.RWMutex
	current, previous       map[kvblock.BlockHash][]speculativeHint
	reqCurrent, reqPrevious map[string][]speculativeRequest
}

// speculativeHint is one pod's hint for a block.
type speculativeHint struct {
	pod       string
	expiresAt time.Time
	leases    int
}

// speculativeRequest records the keys hinted for one request on one pod so
// Release can withdraw them before TTL expiry.
type speculativeRequest struct {
	pod  string
	keys []kvblock.BlockHash
}

// NewSpeculativeIndex builds an index whose hints live for ttl. With a
// non-positive ttl the index records no hints.
func NewSpeculativeIndex(ttl time.Duration) *SpeculativeIndex {
	return &SpeculativeIndex{
		ttl:     ttl,
		current: make(map[kvblock.BlockHash][]speculativeHint),
	}
}

// Add hints keys, the leading block keys of a prompt, as held by pod until the
// TTL elapses. A pod already hinted for a key has its hint renewed.
//
// A block key hashes its block and every block before it, so a pod hinted for
// a key was hinted for the keys leading to it by the same Add or a later one.
// Its live hints along any prompt are therefore a leading run of the prompt's
// keys, which Match relies on.
func (s *SpeculativeIndex) Add(keys []kvblock.BlockHash, pod string) {
	if len(keys) == 0 || s.ttl <= 0 {
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.addLocked(keys, pod)
}

// AddForRequest behaves like Add and associates the hints with requestID so
// Release can withdraw them before TTL expiry if the request aborts. When
// requestID is empty, it falls back to Add.
func (s *SpeculativeIndex) AddForRequest(requestID string, keys []kvblock.BlockHash, pod string) {
	if len(keys) == 0 || s.ttl <= 0 {
		return
	}
	if requestID == "" {
		s.Add(keys, pod)
		return
	}

	copied := append([]kvblock.BlockHash(nil), keys...)

	s.mu.Lock()
	defer s.mu.Unlock()
	s.addLocked(keys, pod)
	if s.reqCurrent == nil {
		s.reqCurrent = make(map[string][]speculativeRequest)
	}
	s.reqCurrent[requestID] = append(s.reqCurrent[requestID], speculativeRequest{
		pod:  pod,
		keys: copied,
	})
}

func (s *SpeculativeIndex) addLocked(keys []kvblock.BlockHash, pod string) {
	// Read under mu, so an Add that writes later never sets an earlier expiry
	// and a renewed prefix does not expire before the keys past it.
	expiresAt := time.Now().Add(s.ttl)
	for _, key := range keys {
		hints := s.current[key]
		renewed := false
		for i := range hints {
			if hints[i].pod == pod {
				hints[i].expiresAt = expiresAt
				hints[i].leases++
				renewed = true
				break
			}
		}
		if !renewed {
			s.current[key] = append(hints, speculativeHint{pod: pod, expiresAt: expiresAt, leases: 1})
		}
	}
}

// Release withdraws the speculative hints recorded for requestID before their
// TTL elapses. Hints shared with another live request in the same generation
// stay active until all their leases are released or the TTL expires. Release
// is idempotent and safe for unknown or already-expired requestIDs. It reports
// whether any tracked hints were withdrawn.
func (s *SpeculativeIndex) Release(requestID string) bool {
	return s.release(requestID, "")
}

// ReleasePod withdraws the speculative hints recorded for requestID on pod
// before their TTL elapses, leaving any hints recorded for requestID on other
// pods intact. It reports whether any tracked hints were withdrawn.
func (s *SpeculativeIndex) ReleasePod(requestID, pod string) bool {
	if pod == "" {
		return false
	}
	return s.release(requestID, pod)
}

func (s *SpeculativeIndex) release(requestID, pod string) bool {
	if requestID == "" {
		return false
	}

	s.mu.RLock()
	_, inCurrent := s.reqCurrent[requestID]
	_, inPrevious := s.reqPrevious[requestID]
	s.mu.RUnlock()
	if !inCurrent && !inPrevious {
		return false
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now()
	released := releaseFromGeneration(s.current, s.reqCurrent, requestID, pod, now)
	if releaseFromGeneration(s.previous, s.reqPrevious, requestID, pod, now) {
		released = true
	}
	return released
}

func releaseFromGeneration(gen map[kvblock.BlockHash][]speculativeHint, reqMap map[string][]speculativeRequest, requestID, pod string, now time.Time) bool {
	reqs, ok := reqMap[requestID]
	if !ok {
		return false
	}
	if pod == "" {
		delete(reqMap, requestID)
		return releaseGeneration(gen, reqs, now)
	}
	found := false
	for _, req := range reqs {
		if req.pod == pod {
			found = true
			break
		}
	}
	if !found {
		return false
	}
	var toRelease, keep []speculativeRequest
	for _, req := range reqs {
		if req.pod == pod {
			toRelease = append(toRelease, req)
		} else {
			keep = append(keep, req)
		}
	}
	if len(keep) == 0 {
		delete(reqMap, requestID)
	} else {
		reqMap[requestID] = keep
	}
	return releaseGeneration(gen, toRelease, now)
}

func releaseGeneration(gen map[kvblock.BlockHash][]speculativeHint, reqs []speculativeRequest, now time.Time) bool {
	releasedLive := false
	for _, req := range reqs {
		for _, key := range req.keys {
			hints := gen[key]
			for i := range hints {
				if hints[i].pod != req.pod {
					continue
				}
				if hints[i].expiresAt.After(now) {
					releasedLive = true
				}
				if hints[i].leases > 1 {
					hints[i].leases--
				} else {
					last := len(hints) - 1
					hints[i] = hints[last]
					hints[last] = speculativeHint{}
					hints = hints[:last]
					if len(hints) == 0 {
						delete(gen, key)
					} else {
						gen[key] = hints
					}
				}
				break
			}
		}
	}
	return releasedLive
}

// Match returns, per pod, the number of leading keys it is hinted for.
// Candidates are the pods hinted for the first key, restricted to podFilter
// when it is non-empty, and a pod's chain ends at the first key it is not
// hinted for. The result is nil when no candidate exists.
func (s *SpeculativeIndex) Match(keys []kvblock.BlockHash, podFilter sets.Set[string]) map[string]int {
	if len(keys) == 0 {
		return nil
	}
	now := time.Now()

	s.mu.RLock()
	defer s.mu.RUnlock()
	var chains map[string]int
	for _, generation := range [...]map[kvblock.BlockHash][]speculativeHint{s.current, s.previous} {
		for _, h := range generation[keys[0]] {
			if !h.expiresAt.After(now) || (podFilter.Len() > 0 && !podFilter.Has(h.pod)) {
				continue
			}
			if _, matched := chains[h.pod]; matched {
				continue
			}
			if chains == nil {
				chains = make(map[string]int)
			}
			// The pod's hinted keys are a leading run, so bisection finds
			// the first key past it.
			chains[h.pod] = 1 + sort.Search(len(keys)-1, func(i int) bool {
				return !s.hinted(keys[i+1], h.pod, now)
			})
		}
	}
	return chains
}

// hinted reports whether pod holds a live hint for key. The caller holds mu.
func (s *SpeculativeIndex) hinted(key kvblock.BlockHash, pod string, now time.Time) bool {
	for _, generation := range [...]map[kvblock.BlockHash][]speculativeHint{s.current, s.previous} {
		for _, h := range generation[key] {
			if h.pod == pod && h.expiresAt.After(now) {
				return true
			}
		}
	}
	return false
}

// rotate retires the current generation and drops the previous one. The new
// generation is sized like the one it replaces, so steady traffic does not
// regrow the map after every rotation. It is allocated before the write lock
// is taken, so Add and Match do not wait on the allocation.
func (s *SpeculativeIndex) rotate() {
	s.mu.RLock()
	size := len(s.current)
	reqSize := len(s.reqCurrent)
	s.mu.RUnlock()
	next := make(map[kvblock.BlockHash][]speculativeHint, size)
	var nextReqs map[string][]speculativeRequest
	if reqSize > 0 {
		nextReqs = make(map[string][]speculativeRequest, reqSize)
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.previous = s.current
	s.current = next
	s.reqPrevious = s.reqCurrent
	s.reqCurrent = nextReqs
}

// Run rotates the generations once per TTL until ctx is done. Rotations are
// at least a TTL apart, so a generation is dropped only after the last hint
// written to it has expired. With a non-positive TTL there is nothing to
// rotate, and Run only waits for ctx.
func (s *SpeculativeIndex) Run(ctx context.Context) {
	if s.ttl <= 0 {
		<-ctx.Done()
		return
	}
	timer := time.NewTimer(s.ttl)
	defer timer.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-timer.C:
			s.rotate()
			timer.Reset(s.ttl)
		}
	}
}

// Len reports the number of block keys held in the two generations. A key
// hinted in both counts twice, and an expired hint counts until its
// generation is dropped.
func (s *SpeculativeIndex) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.current) + len(s.previous)
}

// TrackedRequests reports the number of distinct request IDs currently tracked
// across both generations for lifecycle release. Expired entries remain counted
// until their generation is dropped.
func (s *SpeculativeIndex) TrackedRequests() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	n := len(s.reqCurrent)
	for id := range s.reqPrevious {
		if _, inCurrent := s.reqCurrent[id]; !inCurrent {
			n++
		}
	}
	return n
}
