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
	"sync/atomic"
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
	ttl   time.Duration
	epoch time.Time

	mu                sync.RWMutex
	lastNowNanos      int64
	current, previous map[kvblock.BlockHash][]speculativeHint
	reqCurrent        map[string]*speculativeLease
	reqPrevious       map[string]*speculativeLease
}

// speculativeLease tracks a single AddForRequest call so Release can tombstone
// it in O(1) without copying or retaining the request's block keys.
type speculativeLease struct {
	expiresNanos int64
	released     atomic.Bool
	next         *speculativeLease
}

// leaseNode forms an immutable, singly-linked fallback chain of prior live
// leases on a (key, pod) pair, shared across keys of the same request renewal.
type leaseNode struct {
	lease *speculativeLease
	prev  *leaseNode
}

// speculativeHint is one pod's hint for a block.
type speculativeHint struct {
	pod          string
	untrackedExp int64 // nanoseconds since epoch for untracked Add; 0 if none
	lease        *speculativeLease
	prev         *leaseNode
}

// NewSpeculativeIndex builds an index whose hints live for ttl. With a
// non-positive ttl the index records no hints.
func NewSpeculativeIndex(ttl time.Duration) *SpeculativeIndex {
	return &SpeculativeIndex{
		ttl:     ttl,
		epoch:   time.Now(),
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
	s.addLocked(keys, pod, nil)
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

	lease := &speculativeLease{}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.addLocked(keys, pod, lease)
	if s.reqCurrent == nil {
		s.reqCurrent = make(map[string]*speculativeLease)
	}
	head := s.reqCurrent[requestID]
	for head != nil && head.released.Load() {
		head = head.next
	}
	lease.next = head
	s.reqCurrent[requestID] = lease
}

func (s *SpeculativeIndex) nowNanosLocked() int64 {
	nowNanos := time.Since(s.epoch).Nanoseconds()
	if nowNanos < s.lastNowNanos {
		return s.lastNowNanos
	}
	s.lastNowNanos = nowNanos
	return nowNanos
}

func (s *SpeculativeIndex) addLocked(keys []kvblock.BlockHash, pod string, lease *speculativeLease) {
	// Read under mu, so an Add that writes later never sets an earlier expiry
	// and a renewed prefix does not expire before the keys past it.
	nowNanos := s.nowNanosLocked()
	expNanos := nowNanos + s.ttl.Nanoseconds()
	if lease != nil {
		lease.expiresNanos = expNanos
	}

	// Coalesce leaseNode allocations across consecutive keys sharing the same
	// prior (lease, prev) pair on this request renewal.
	var cachedLease *speculativeLease
	var cachedPrev *leaseNode
	var cachedNode *leaseNode

	for _, key := range keys {
		hints := s.current[key]
		renewed := false
		for i := range hints {
			if hints[i].pod != pod {
				continue
			}
			renewed = true
			if lease == nil {
				// Untracked Add dominates any prior tracked leases in this
				// generation because expNanos >= all earlier expiries.
				hints[i].untrackedExp = expNanos
				if hints[i].lease != nil {
					hints[i].lease = nil
					hints[i].prev = nil
				}
				break
			}

			if hints[i].untrackedExp <= nowNanos {
				hints[i].untrackedExp = 0
			}
			oldLease := hints[i].lease
			if oldLease == nil {
				hints[i].lease = lease
				break
			}
			if oldLease == lease {
				break
			}
			if oldLease.expiresNanos <= nowNanos {
				hints[i].lease = lease
				hints[i].prev = nil
				break
			}
			if oldLease.released.Load() {
				prev := hints[i].prev
				for prev != nil {
					if prev.lease.expiresNanos <= nowNanos {
						prev = nil
						break
					}
					if !prev.lease.released.Load() {
						break
					}
					prev = prev.prev
				}
				hints[i].lease = lease
				hints[i].prev = prev
				break
			}
			oldPrev := hints[i].prev
			if cachedNode == nil || cachedLease != oldLease || cachedPrev != oldPrev {
				cachedLease = oldLease
				cachedPrev = oldPrev
				cachedNode = &leaseNode{lease: oldLease, prev: oldPrev}
			}
			hints[i].prev = cachedNode
			hints[i].lease = lease
			break
		}
		if !renewed {
			if lease == nil {
				s.current[key] = append(hints, speculativeHint{pod: pod, untrackedExp: expNanos})
			} else {
				s.current[key] = append(hints, speculativeHint{pod: pod, lease: lease})
			}
		}
	}
}

// Release withdraws the speculative hints recorded for requestID before their
// TTL elapses. Hints shared with another live request in the same generation
// stay active until all their leases are released or the TTL expires. Release
// is idempotent and safe for unknown or already-expired requestIDs.
func (s *SpeculativeIndex) Release(requestID string) {
	if requestID == "" {
		return
	}

	s.mu.RLock()
	if l := s.reqCurrent[requestID]; l != nil {
		markLeaseChainReleased(l)
	}
	if l := s.reqPrevious[requestID]; l != nil {
		markLeaseChainReleased(l)
	}
	s.mu.RUnlock()
}

func markLeaseChainReleased(l *speculativeLease) {
	for ; l != nil; l = l.next {
		if !l.released.Load() {
			l.released.Store(true)
		}
	}
}

func (h *speculativeHint) isLive(nowNanos int64) bool {
	if h.untrackedExp > nowNanos {
		return true
	}
	if h.lease == nil || h.lease.expiresNanos <= nowNanos {
		return false
	}
	if !h.lease.released.Load() {
		return true
	}
	for n := h.prev; n != nil; n = n.prev {
		if n.lease.expiresNanos <= nowNanos {
			return false
		}
		if !n.lease.released.Load() {
			return true
		}
	}
	return false
}

func (h *speculativeHint) hasUnreleased() bool {
	if h.untrackedExp > 0 {
		return true
	}
	if h.lease == nil {
		return false
	}
	if !h.lease.released.Load() {
		return true
	}
	for n := h.prev; n != nil; n = n.prev {
		if !n.lease.released.Load() {
			return true
		}
	}
	return false
}

// Match returns, per pod, the number of leading keys it is hinted for.
// Candidates are the pods hinted for the first key, restricted to podFilter
// when it is non-empty, and a pod's chain ends at the first key it is not
// hinted for. The result is nil when no candidate exists.
func (s *SpeculativeIndex) Match(keys []kvblock.BlockHash, podFilter sets.Set[string]) map[string]int {
	if len(keys) == 0 {
		return nil
	}
	nowNanos := time.Since(s.epoch).Nanoseconds()

	s.mu.RLock()
	defer s.mu.RUnlock()
	var chains map[string]int
	for _, generation := range [...]map[kvblock.BlockHash][]speculativeHint{s.current, s.previous} {
		for i := range generation[keys[0]] {
			h := &generation[keys[0]][i]
			if !h.isLive(nowNanos) || (podFilter.Len() > 0 && !podFilter.Has(h.pod)) {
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
			chains[h.pod] = 1 + sort.Search(len(keys)-1, func(j int) bool {
				return !s.hinted(keys[j+1], h.pod, nowNanos)
			})
		}
	}
	return chains
}

// hinted reports whether pod holds a live hint for key. The caller holds mu.
func (s *SpeculativeIndex) hinted(key kvblock.BlockHash, pod string, nowNanos int64) bool {
	for _, generation := range [...]map[kvblock.BlockHash][]speculativeHint{s.current, s.previous} {
		hints := generation[key]
		for i := range hints {
			if hints[i].pod == pod && hints[i].isLive(nowNanos) {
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
	var nextReqs map[string]*speculativeLease
	if reqSize > 0 {
		nextReqs = make(map[string]*speculativeLease, reqSize)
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

// Len reports the number of block keys held in the two generations that still
// have at least one unreleased hint. A key hinted in both counts twice, and an
// expired unreleased hint counts until its generation is dropped.
func (s *SpeculativeIndex) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return countUnreleasedKeys(s.current) + countUnreleasedKeys(s.previous)
}

func countUnreleasedKeys(gen map[kvblock.BlockHash][]speculativeHint) int {
	n := 0
	for _, hints := range gen {
		for i := range hints {
			if hints[i].hasUnreleased() {
				n++
				break
			}
		}
	}
	return n
}
