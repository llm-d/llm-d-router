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

package kvblock

import (
	"context"
	"sync"
	"sync/atomic"
)

// EntryRef is one indexed entry with the ordinals the index assigned to its
// pod identifier and device tier. Two entries share a PodOrdinal exactly
// when they share a PodIdentifier, and a TierOrdinal exactly when they share
// a DeviceTier. An ordinal is assigned on the first Add of its name and
// belongs to that name for the index lifetime: Evict and Clear never reclaim
// or reassign one, and an Add whose new names would exceed the index's caps
// fails before writing anything. Live entries hold a sparse subset of the
// assigned range, so consumers key request-local tables by ordinals and
// never size state by them.
type EntryRef struct {
	EntryAttrs
	PodOrdinal  uint32
	TierOrdinal uint32
	// mapping is the engine mapping the entry is stored under, or nil.
	mapping *engineMapping
}

// sameEntry reports whether e and other identify the same indexed entry.
// mapping is storage bookkeeping and is not part of entry identity.
func (e EntryRef) sameEntry(other EntryRef) bool {
	return e.PodOrdinal == other.PodOrdinal &&
		e.TierOrdinal == other.TierOrdinal &&
		e.EntryAttrs == other.EntryAttrs
}

// OrdinalResolver maps the pod and device-tier ordinals carried by EntryRef
// back to the names the index assigned them.
type OrdinalResolver interface {
	PodName(ordinal uint32) string
	TierName(ordinal uint32) string
}

// KeyWalker is an optional Index capability: visit requestKeys in input
// order without materializing per-key entry slices.
//
// The walk contract:
//
//   - visit runs once per position of requestKeys, in order, until it
//     returns false, the keys run out, or ctx is cancelled. A key listed
//     twice is visited at both positions, each visit reading the index anew.
//   - found reports whether the index held a generation of the key when the
//     position was looked up. A miss is visited with found=false and no
//     entries; the walk continues.
//   - entries is every unfiltered record in that generation, in an order the
//     consumer must not rely on. It is read-only: other readers share it, and
//     a write publishes a new slice and leaves this one unchanged.
//   - visit runs without an index lock, so it does not hold up writers or
//     other readers.
//   - A visit sees an internally consistent generation. Capacity eviction may
//     detach it and a later Add may install a new generation of the same key
//     while visit runs. There is no snapshot across positions: a concurrent
//     Add, Evict, or Clear may be visible at some positions and not at others.
//   - Cancellation is polled at the first position, every 256th position
//     after it, and once more when the walk ends, so a cancelled ctx always
//     yields ctx.Err(); visits may run between the cancellation and the
//     next poll.
//   - Each key found is marked visited as the walk reaches it, before
//     its visit, so a walk that stops early or is cancelled marks only the
//     keys it reached.
//     The mark lands on the generation found, so it is lost if that
//     generation is evicted meanwhile.
//     Eviction passes over a visited key once and clears its mark, so a
//     prefix that is read between evictions stays resident under capacity
//     pressure.
//     Recency is approximate: the mark does not record when or in which
//     position order the keys were read.
//     Lookup marks keys the same way.
//
// PodName and TierName return the name an ordinal of a visited entry was
// assigned to. They may be called from visit.
type KeyWalker interface {
	OrdinalResolver
	WalkKeys(ctx context.Context, requestKeys []BlockHash,
		visit func(pos int, found bool, entries []EntryRef) bool) error
}

// Walk batches start small and double, so a walk that stops early peeks at
// most walkBatchMin keys or about twice the keys it visits, whichever is more.
const (
	walkBatchMin = 8
	walkBatchMax = 256
)

// WalkKeys implements KeyWalker. Keys are peeked in batches under one
// acquisition of the store's shared lock, and each key's entries are visited
// after that lock is released.
// Each key found is marked on the node the batch returned, without taking
// the shared lock again.
func (m *InMemoryIndex) WalkKeys(ctx context.Context, requestKeys []BlockHash,
	visit func(pos int, found bool, entries []EntryRef) bool,
) error {
	var buf [walkBatchMax]peeked
	batch := walkBatchMin
	for start := 0; start < len(requestKeys); {
		end := min(start+batch, len(requestKeys))
		for i, p := range m.data.PeekInto(requestKeys[start:end], buf[:]) {
			pos := start + i
			if pos&cancellationCheckMask == 0 && ctx.Err() != nil {
				return ctx.Err()
			}
			if p.pc == nil {
				if !visit(pos, false, nil) {
					return ctx.Err()
				}
				continue
			}
			p.node.markVisited()
			if !visit(pos, true, p.pc.load()) {
				return ctx.Err()
			}
		}
		start = end
		batch = min(2*batch, walkBatchMax)
	}
	return ctx.Err()
}

// PodName implements KeyWalker.
func (m *InMemoryIndex) PodName(ordinal uint32) string {
	return m.pods.name(ordinal)
}

// TierName implements KeyWalker.
func (m *InMemoryIndex) TierName(ordinal uint32) string {
	return m.tiers.name(ordinal)
}

// interner assigns dense uint32 ordinals to strings, stable for its lifetime
// and never reused, up to a fixed number of distinct strings. Callers hold mu
// across a whole batch so a batch is assigned all or nothing.
type interner struct {
	mu  sync.Mutex
	ids map[string]uint32
	// names maps each ordinal to its string. It is only appended to, so
	// readers index it without taking mu.
	names atomic.Pointer[[]string]
	limit int
}

func newInterner(limit int) *interner {
	in := &interner{ids: make(map[string]uint32), limit: limit}
	in.names.Store(&[]string{})
	return in
}

// name returns the string assigned ordinal id.
func (in *interner) name(id uint32) string {
	return (*in.names.Load())[id]
}

// lookup returns the ordinal assigned to s, if any.
func (in *interner) lookup(s string) (uint32, bool) {
	in.mu.Lock()
	defer in.mu.Unlock()
	return in.lookupLocked(s)
}

// lookupLocked returns the ordinal assigned to s, if any. Called with mu held.
func (in *interner) lookupLocked(s string) (uint32, bool) {
	id, ok := in.ids[s]
	return id, ok
}

// fitsLocked reports whether the names not yet interned fit under the
// limit. Called with mu held.
func (in *interner) fitsLocked(names func(yield func(string))) bool {
	pending := 0
	seen := map[string]struct{}{}
	names(func(s string) {
		if _, ok := in.ids[s]; ok {
			return
		}
		if _, dup := seen[s]; dup {
			return
		}
		seen[s] = struct{}{}
		pending++
	})
	return len(in.ids)+pending <= in.limit
}

// internLocked returns the ordinal for s, assigning the next free one on
// first use. Called with mu held, after fitsLocked.
func (in *interner) internLocked(s string) uint32 {
	if id, ok := in.ids[s]; ok {
		return id
	}
	id := uint32(len(in.ids)) //#nosec G115 -- fitsLocked caps len(in.ids) at the interner limit, at most 1<<20
	in.ids[s] = id
	names := append(*in.names.Load(), s)
	in.names.Store(&names)
	return id
}
