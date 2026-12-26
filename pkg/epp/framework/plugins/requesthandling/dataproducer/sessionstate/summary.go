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
	"context"
	"time"

	"k8s.io/apimachinery/pkg/util/sets"

	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

type summaryBlockKey struct {
	producer string
	hash     uint64
}

// summaryStatusPriority orders lifecycle statuses from highest to lowest
// activity so a prefix block shared across sessions is attributed once to the
// most active status referencing it and never double-counted in idle or
// archived totals.
var summaryStatusPriority = [...]LifecycleStatus{
	LifecycleStatusRunning,
	LifecycleStatusActing,
	LifecycleStatusIdle,
	LifecycleStatusArchived,
}

// ComputeEndpointSessionSummary computes the block-deduplicated session rollup
// for endpointID across sessions. Shared prefix blocks are credited at most
// once in priority order: running, acting, idle, archived. Running sessions
// claim shared blocks so they are not counted as acting, idle, or archived
// capacity. Sessions whose issuing prefix producer is absent or unsupported
// fall back to ContextTokens on their bound endpoint.
func ComputeEndpointSessionSummary(
	endpointID string,
	sessions []SessionState,
	resolve PrefixPeekerResolver,
	now time.Time,
) *EndpointSessionSummary {
	if endpointID == "" || len(sessions) == 0 {
		return &EndpointSessionSummary{RefreshedAt: now}
	}
	seenBlocks := make(map[summaryBlockKey]struct{})
	ptrs := make([]*SessionState, len(sessions))
	for i := range sessions {
		ptrs[i] = &sessions[i]
	}
	return computeEndpointSessionSummary(endpointID, ptrs, resolve, now, seenBlocks)
}

func computeEndpointSessionSummary(
	endpointID string,
	sessions []*SessionState,
	resolve PrefixPeekerResolver,
	now time.Time,
	seenBlocks map[summaryBlockKey]struct{},
) *EndpointSessionSummary {
	summary := &EndpointSessionSummary{RefreshedAt: now}
	if endpointID == "" || len(sessions) == 0 {
		return summary
	}

	clear(seenBlocks)
	var sessionIDs sets.Set[string]

	for _, status := range summaryStatusPriority {
		for _, s := range sessions {
			if s == nil || s.Status != status {
				continue
			}
			var peeker attrprefix.PrefixCachePeeker
			if resolve != nil && s.PromptBlockHashes.ProducerName != "" && len(s.PromptBlockHashes.Hashes) > 0 {
				peeker = resolve(s.PromptBlockHashes.ProducerName)
			}
			var tokens int64
			present := s.Endpoint == endpointID
			usedPeeker := false
			if peeker != nil {
				if matched, blockSize, ok := peeker.PeekPrefixMatch(s.PromptBlockHashes.Hashes, endpointID); ok {
					usedPeeker = true
					if blockSize <= 0 {
						blockSize = s.PromptBlockHashes.BlockSizeTokens
					}
					matched = max(0, min(matched, len(s.PromptBlockHashes.Hashes)))
					if matched > 0 && blockSize > 0 {
						present = true
						newBlocks := 0
						for _, h := range s.PromptBlockHashes.Hashes[:matched] {
							k := summaryBlockKey{producer: s.PromptBlockHashes.ProducerName, hash: h}
							if _, exists := seenBlocks[k]; !exists {
								seenBlocks[k] = struct{}{}
								newBlocks++
							}
						}
						tokens = int64(newBlocks) * int64(blockSize)
						if s.LastCompletionEndpoint == endpointID {
							tokens += max(s.LastCompletionTokens, 0)
						}
					}
					if s.Endpoint == endpointID {
						tokens += s.siblingThreadTokens()
					}
				}
			}
			if !usedPeeker && s.Endpoint == endpointID {
				tokens = s.ContextTokens
			}
			if present && s.SessionID != "" {
				if sessionIDs == nil {
					sessionIDs = make(sets.Set[string], len(sessions))
				}
				sessionIDs.Insert(s.SessionID)
			}
			switch status {
			case LifecycleStatusActing:
				summary.ActingTokens += tokens
			case LifecycleStatusIdle:
				summary.IdleTokens += tokens
			case LifecycleStatusArchived:
				summary.ArchivedTokens += tokens
			case LifecycleStatusRunning, LifecycleStatusNew:
				// Running sessions claim shared blocks in seenBlocks so lower
				// tiers do not count active blocks as acting, idle, or archived.
			}
		}
	}

	summary.Sessions = sessionIDs
	return summary
}

// RefreshEndpointSummaries recomputes every registered endpoint's
// EndpointSessionSummary off the dispatch path and publishes each snapshot
// atomically behind its EndpointSessionSummaryDataKey DynamicAttribute.
func (p *Producer) RefreshEndpointSummaries() {
	sessions, bases, buckets := p.registry.snapshotForSummary()
	if len(buckets) == 0 {
		return
	}

	counts := make(map[string]int, len(buckets))
	totalRefs := 0
	for i := range sessions {
		s := &sessions[i]
		if len(s.VisitedEndpoints) > 0 {
			for _, epID := range s.VisitedEndpoints {
				if _, active := buckets[epID]; active {
					counts[epID]++
					totalRefs++
				}
			}
			continue
		}
		if s.Endpoint != "" {
			if _, active := buckets[s.Endpoint]; active {
				counts[s.Endpoint]++
				totalRefs++
			}
		}
	}

	byEndpoint := make(map[string][]*SessionState, len(counts))
	if totalRefs > 0 {
		backing := make([]*SessionState, 0, totalRefs)
		offset := 0
		for epID, n := range counts {
			byEndpoint[epID] = backing[offset : offset : offset+n]
			offset += n
		}
		for i := range sessions {
			s := &sessions[i]
			if len(s.VisitedEndpoints) > 0 {
				for _, epID := range s.VisitedEndpoints {
					if list, ok := byEndpoint[epID]; ok {
						byEndpoint[epID] = append(list, s)
					}
				}
				continue
			}
			if s.Endpoint != "" {
				if list, ok := byEndpoint[s.Endpoint]; ok {
					byEndpoint[s.Endpoint] = append(list, s)
				}
			}
		}
	}

	now := p.registry.clockNow()
	seenBlocks := make(map[summaryBlockKey]struct{})
	for epID, bucket := range buckets {
		summary := computeEndpointSessionSummary(epID, byEndpoint[epID], p.resolvePrefixPeeker, now, seenBlocks)
		if bucket.alive.Load() {
			bucket.summary.Store(summary)
		}
	}
	p.registry.applyEvictionCredits(p.evictionCredits(sessions, bases, buckets))
}

// evictionCredits joins each quiescent bound session against the issuing
// prefix producer and returns the part of its working set evicted from its
// bound endpoint. Only blocks an earlier refresh saw there count as evicted: a
// block never seen may be waiting to be indexed. The hashes can cover less of
// the prompt than the engine holds, so the tokens are the session's size
// scaled by the evicted share of its hashed blocks. Running, archived, and
// unhashed sessions get none.
func (p *Producer) evictionCredits(sessions []SessionState, bases []creditBasis, buckets map[string]*endpointBucket) []evictionCredit {
	var credits []evictionCredit
	for i := range sessions {
		s := &sessions[i]
		if s.Endpoint == "" || s.InFlightRequests > 0 || s.TurnsTaken == 0 ||
			(s.Status != LifecycleStatusIdle && s.Status != LifecycleStatusActing) {
			continue
		}
		if _, active := buckets[s.Endpoint]; !active {
			continue
		}
		basis := bases[i]
		var evicted int64
		if est := EstimateSessionEndpointResidency(*s, s.Endpoint, p.resolvePrefixPeeker); est.FromPrefixPeeker {
			basis.seenResident = max(basis.seenResident, est.MatchedBlocks)
			hashed := max(s.ContextSize()-s.siblingThreadTokens(), 0)
			evicted = hashed * int64(basis.seenResident-est.MatchedBlocks) / int64(len(s.PromptBlockHashes.Hashes))
		}
		if evicted == s.EvictedTokens && basis == bases[i] {
			continue
		}
		credits = append(credits, evictionCredit{identity: s.SessionID, basis: basis, tokens: evicted})
	}
	return credits
}

func (p *Producer) runSummaryRefresh(ctx context.Context) {
	if ctx == nil {
		return
	}
	ticker := time.NewTicker(p.summaryRefreshInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			p.RefreshEndpointSummaries()
		}
	}
}
