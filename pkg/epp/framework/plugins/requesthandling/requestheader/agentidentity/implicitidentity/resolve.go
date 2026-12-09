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
	"sort"
	"time"

	"github.com/google/uuid"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// ResolveRequest returns the content-derived thread of a request and records
// the request as that thread's tip. The request continues the thread whose tip
// it extends, or starts a new thread with a random id. A content-derived id
// cannot be stable, because the conversations of one harness start with the
// same system prompt. Harnesses send one request at a time per conversation,
// so a request extending a tip is that conversation's next turn.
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
	rec.lastSeen = time.Now()
	return rec.id
}

// findContinuedThreadLocked returns the thread whose tip prefix is the
// longest prefix of the request's chain. The indexed prefix lengths have gaps,
// so every length is probed, longest first.
func (ix *Index) findContinuedThreadLocked(rc requestChain) *threadRecord {
	for k := rc.fullBlocks; k >= 1; k-- {
		// The length check rejects a hash collision between lengths.
		if rec := ix.byPrefix[rc.hashes[k-1]]; rec != nil && rec.prefixLen == k {
			return rec
		}
	}
	return nil
}

// setTipLocked makes the request the record's tip and updates byPrefix.
//
// The next request must match every full block that ends before the tip's
// last ContinuationSlackTokens tokens. The end of a prompt is not always
// rendered the same way once it becomes history (the generation prompt,
// empty think tags, token merges at the boundary), and those differences are
// only a few tokens, so the slack is counted in tokens, not whole blocks. At
// least one block must always match, so an empty prefix never matches every
// request.
func (ix *Index) setTipLocked(rec *threadRecord, rc requestChain) {
	ix.removePrefixLocked(rec)
	rec.prefixLen = ix.requiredPrefixLen(rc)
	rec.prefixKey = rc.hashes[rec.prefixLen-1]
	ix.byPrefix[rec.prefixKey] = rec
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

// removePrefixLocked removes the record from byPrefix, unless a newer tip has
// taken its key through a hash collision.
func (ix *Index) removePrefixLocked(rec *threadRecord) {
	if ix.byPrefix[rec.prefixKey] == rec {
		delete(ix.byPrefix, rec.prefixKey)
	}
}
