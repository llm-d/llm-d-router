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

package implicitidentity

import (
	"context"
	"slices"
	"sort"
	"time"

	"github.com/cespare/xxhash/v2"
	"github.com/google/uuid"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// ResolveRequest returns the content-derived thread of a request and records
// the request as that thread's tip. The request continues the thread whose tip
// it extends, or starts a new thread with a random id. A content-derived id
// cannot be stable, because the conversations of one harness start with the
// same system prompt. Harnesses send one request at a time per conversation,
// so a request extending a tip is that conversation's next turn, and a request
// arriving while the thread's previous request is still in flight is a
// different conversation that starts with the same content: it starts a
// thread of its own. RequestDone reports the completion that makes the thread
// available again.
//
// It returns "" for a request it does not record: one without tokens, one
// shorter than one block, which nothing could ever match, or one that
// continues no thread while the table holds MaxThreads threads.
func (ix *Index) ResolveRequest(ctx context.Context, request *scheduling.InferenceRequest) string {
	// Hashing is the costly step, so it runs before the lock.
	rc := getChainHashes(ctx, request, ix.cfg.BlockSizeTokens)
	if rc.fullBlocks == 0 {
		return ""
	}

	ix.mu.Lock()
	defer ix.mu.Unlock()

	rec := ix.findContinuedThreadLocked(rc)
	if rec != nil {
		// A match within the slack can be shorter than the tip. The tip only
		// moves forward, so a thread never shrinks onto another thread's
		// prefix; the shorter request already holds the tip's prefix.
		if ix.requiredPrefixLen(rc) >= rec.prefixLen {
			ix.setTipLocked(rec, rc)
		}
	} else {
		if len(ix.threads) >= ix.cfg.MaxThreads {
			return ""
		}
		rec = &threadRecord{id: uuid.NewString()}
		ix.threads[rec.id] = rec
		ix.setTipLocked(rec, rc)
	}
	rec.inFlight = true
	rec.requestID = request.RequestID
	rec.lastSeen = time.Now()
	return rec.id
}

// RequestDone reports that the request ResolveRequest assigned to the thread
// has finished, at end of stream or by leaving the director before dispatch,
// so the conversation's next turn can join the thread again. The request id
// scopes the report: only the request that marked the thread in flight
// clears it, so a duplicate report, such as the forced end of stream after a
// pre-dispatch failure, changes nothing. A thread id the index does not
// hold, such as one from a header or an evicted thread, is a no-op.
func (ix *Index) RequestDone(id, requestID string) {
	if id == "" {
		return
	}
	ix.mu.Lock()
	defer ix.mu.Unlock()
	if rec := ix.threads[id]; rec != nil && rec.inFlight && rec.requestID == requestID {
		rec.inFlight = false
		ix.seq++
		rec.doneSeq = ix.seq
		// The eviction TTL counts from the end of the response, not the
		// request, so a response longer than the TTL does not evict a thread
		// mid-flight.
		rec.lastSeen = time.Now()
	}
}

// findContinuedThreadLocked returns the idle thread whose tip the request
// continues, or nil. The indexed prefix lengths have gaps, so every length
// is probed, longest first.
//
// At the first length whose key matches by content, the best idle candidate
// is returned: earliest completion first, because the conversation that
// finished first tends to send its next turn first. When every content
// match at that length is in flight, nil is returned and the request starts
// a new thread — the probe does not descend to a shorter length. A busy
// thread's conversation cannot have sent this request, and the only other
// conversation whose content matches is a byte-identical twin; joining a
// shorter thread instead would take a thread from another conversation that
// merely shares the prefix. Descending continues only when nothing matches
// at a length, which is the normal path for a next turn of a shorter tip.
func (ix *Index) findContinuedThreadLocked(rc requestChain) *threadRecord {
	for k := rc.fullBlocks; k >= 1; k-- {
		var best *threadRecord
		found := false
		for _, rec := range ix.byPrefix[rc.hashes[k-1]] {
			// The length check rejects a hash collision between lengths, and
			// the tail check rejects a candidate whose tokens differ beyond
			// the last required block.
			if rec.prefixLen != k || !ix.tailMatches(rc, rec) {
				continue
			}
			found = true
			if rec.inFlight {
				continue
			}
			if best == nil || rec.doneSeq < best.doneSeq {
				best = rec
			}
		}
		if found {
			return best
		}
	}
	return nil
}

// setTipLocked makes the request the record's tip and updates byPrefix.
//
// The next request must match every full block that ends before the tip's
// last ContinuationSlackTokens tokens, and the tokens between the last
// required block and the slack as one tail hash. The end of a prompt is not
// always rendered the same way once it becomes history (the generation
// prompt, empty think tags, token merges at the boundary); the slack covers
// those, and the tail hash keeps the region below it distinguishing. At
// least one block must always match, so an empty prefix never matches every
// request.
func (ix *Index) setTipLocked(rec *threadRecord, rc requestChain) {
	ix.removePrefixLocked(rec)
	rec.prefixLen = ix.requiredPrefixLen(rc)
	rec.prefixKey = rc.hashes[rec.prefixLen-1]
	ix.byPrefix[rec.prefixKey] = append(ix.byPrefix[rec.prefixKey], rec)
	// The tail is everything after the last required block, below the
	// slack: it can be part of a partial block, or most of a full block that
	// ends inside the slack.
	rec.tailStart = rc.blockEnds[rec.prefixLen-1]
	end := max(rec.tailStart, rc.tokens-ix.slackTokens)
	rec.tailLen = end - rec.tailStart
	rec.tailHash = hashTokens(rc.flat[rec.tailStart:end])
}

// tailMatches reports whether the request's tokens in the record's tail
// region equal the tip's. A match at the block key already aligned the
// positions, so the same absolute range of the request is compared. The
// tail hash covers token ids only; multimodal feature hashes are compared
// through the block hashes.
func (ix *Index) tailMatches(rc requestChain, rec *threadRecord) bool {
	if rec.tailLen == 0 {
		return true
	}
	if rc.tokens < rec.tailStart+rec.tailLen {
		return false
	}
	return hashTokens(rc.flat[rec.tailStart:rec.tailStart+rec.tailLen]) == rec.tailHash
}

// hashTokens hashes a token sequence as one value.
func hashTokens(ts []uint32) uint64 {
	// The tail is usually shorter than a block, so a stack buffer covers it
	// without allocating; blocks larger than the buffer fall back to the
	// heap.
	var stack [1024]byte
	var b []byte
	if n := 4 * len(ts); n <= len(stack) {
		b = stack[:n]
	} else {
		b = make([]byte, n)
	}
	for i, t := range ts {
		b[4*i], b[4*i+1], b[4*i+2], b[4*i+3] = byte(t), byte(t>>8), byte(t>>16), byte(t>>24)
	}
	return xxhash.Sum64(b)
}

// requiredPrefixLen is how many leading blocks of a tip the next request
// must match: the full blocks that end at or before the tip's total token
// count minus ContinuationSlackTokens. Block ends are absolute token
// positions, so unaligned prompt boundaries cannot make a block inside the
// slack required.
func (ix *Index) requiredPrefixLen(rc requestChain) int {
	limit := rc.tokens - ix.slackTokens
	// blockEnds is increasing, so Search finds the number of blocks that end
	// at or before the limit.
	required := sort.Search(len(rc.blockEnds), func(i int) bool {
		return rc.blockEnds[i] > limit
	})
	return min(max(required, 1), rc.fullBlocks)
}

// removePrefixLocked removes the record from byPrefix. A key no thread
// holds anymore is deleted, so evicted and re-tipped threads leave no empty
// entries behind.
func (ix *Index) removePrefixLocked(rec *threadRecord) {
	candidates := ix.byPrefix[rec.prefixKey]
	for i, r := range candidates {
		if r != rec {
			continue
		}
		candidates = slices.Delete(candidates, i, i+1)
		if len(candidates) == 0 {
			delete(ix.byPrefix, rec.prefixKey)
		} else {
			ix.byPrefix[rec.prefixKey] = candidates
		}
		return
	}
}
