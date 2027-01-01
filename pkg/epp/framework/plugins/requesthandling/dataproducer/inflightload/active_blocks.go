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

package inflightload

import (
	"sync"
	"time"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

type activeBlockKey struct {
	model     string
	blockSize int
	hash      kvblock.BlockHash
}

type activeBlockLedger struct {
	reservations map[*activeBlockReservation]time.Time
	mu           sync.Mutex
	refs         map[activeBlockKey]int64
	sizes        map[int]int64
	private      int64
	requests     int64
	unknown      int64
}

type activeBlockReservation struct {
	ledger              *activeBlockLedger
	keys                []activeBlockKey
	private             int64
	blockSize           int
	maxOutputTokens     *int64
	firstStreamedEvents int64
	streamedEvents      int64
	firstStreamedAt     time.Time
	lastStreamedAt      time.Time
	unknown             bool
	released            bool // protected by ledger.mu
}

// Request-state clones share a lease so every termination path releases once.
func (r *activeBlockReservation) Clone() fwkplugin.StateData {
	return r
}

func (r *activeBlockReservation) OnEvicted(_ string, _ fwkplugin.StateKey) {
	r.release()
}

func (r *activeBlockReservation) updateStreamProgress(events int, at time.Time) {
	if r == nil || r.ledger == nil || at.IsZero() || events <= 0 {
		return
	}
	r.ledger.mu.Lock()
	defer r.ledger.mu.Unlock()
	if r.released {
		return
	}
	if int64(events) <= r.streamedEvents {
		return
	}
	if r.firstStreamedAt.IsZero() {
		r.firstStreamedEvents = int64(events)
		r.firstStreamedAt = at
	}
	r.streamedEvents = int64(events)
	r.lastStreamedAt = at
}

func (p *InFlightLoadProducer) updateActiveBlocksStreamProgress(
	request *fwksched.InferenceRequest,
	result *fwksched.SchedulingResult,
	events int,
	at time.Time,
) {
	if request == nil || result == nil || request.RequestID == "" || p.PluginState == nil ||
		events <= 0 {
		return
	}
	for profileName, profileResult := range result.ProfileResults {
		if profileResult == nil || len(profileResult.TargetEndpoints) == 0 {
			continue
		}
		endpoint := profileResult.TargetEndpoints[0]
		if endpoint == nil || endpoint.GetMetadata() == nil {
			continue
		}
		key := activeBlocksKey(endpoint.GetMetadata().ID.String(), profileName)
		reservation, err := fwkplugin.ReadPluginStateKey[*activeBlockReservation](p.PluginState, request.RequestID, key)
		if err == nil {
			reservation.updateStreamProgress(events, at)
		}
	}
}

func activeBlocksKey(endpointID, profile string) fwkplugin.StateKey {
	return fwkplugin.StateKey(endpointID + "|" + profile + "|active-blocks")
}

func (r *activeBlockReservation) release() {
	if r == nil {
		return
	}
	l := r.ledger
	l.mu.Lock()
	defer l.mu.Unlock()
	if r.released {
		return
	}
	r.released = true
	delete(l.reservations, r)
	l.requests--
	if r.unknown {
		l.unknown--
	}
	l.private -= r.private
	if r.blockSize > 0 {
		l.sizes[r.blockSize]--
		if l.sizes[r.blockSize] == 0 {
			delete(l.sizes, r.blockSize)
		}
	}
	for _, key := range r.keys {
		l.refs[key]--
		if l.refs[key] == 0 {
			delete(l.refs, key)
		}
	}
}

func (p *InFlightLoadProducer) activePrompt(endpoint fwksched.Endpoint, request *fwksched.InferenceRequest) (*attrprefix.PromptBlocks, string) {
	if request == nil || request.Body == nil || request.Body.TokenizedRequest == nil {
		return nil, "missing_tokenized_prompt"
	}
	if endpointHasDecodeOnlyRole(endpoint) || endpointHasPrefillOnlyRole(endpoint) {
		return nil, "unsupported_disaggregated_endpoint"
	}
	raw, _ := endpoint.Get(p.prefixMatchInfoDK)
	info, ok := raw.(*attrprefix.PrefixCacheMatchInfo)
	if !ok || info == nil || info.PromptBlocks() == nil {
		return nil, "missing_prompt_blocks"
	}
	blocks := info.PromptBlocks()
	if blocks.Reason != "" {
		return nil, blocks.Reason
	}
	tp := request.Body.TokenizedRequest
	if tp.LegacyTranslated || len(tp.Prompts) != 1 || len(tp.Prompts[0].MultiModalFeatures) != 0 {
		return nil, "unsupported_prompt_format"
	}
	if blocks.BlockSizeTokens <= 0 || blocks.InputTokens <= 0 ||
		blocks.InputTokens != len(tp.Prompts[0].TokenIDs) ||
		len(blocks.Keys) != blocks.InputTokens/blocks.BlockSizeTokens ||
		blocks.CachedGPUBlocks < 0 || blocks.CachedGPUBlocks > len(blocks.Keys) {
		return nil, "incomplete_or_invalid_prompt_blocks"
	}
	return blocks, ""
}

func (p *InFlightLoadProducer) reserveActiveBlocks(eid string, request *fwksched.InferenceRequest, endpoint fwksched.Endpoint) *activeBlockReservation {
	raw, _ := p.activeBlocks.LoadOrStore(eid, &activeBlockLedger{
		refs: make(map[activeBlockKey]int64), sizes: make(map[int]int64),
		reservations: make(map[*activeBlockReservation]time.Time),
	})
	l := raw.(*activeBlockLedger)
	blocks, reason := p.activePrompt(endpoint, request)
	r := &activeBlockReservation{ledger: l, unknown: reason != ""}
	if request != nil && request.Body != nil && request.Body.MaxOutputTokens != nil {
		maxOutputTokens := *request.Body.MaxOutputTokens
		r.maxOutputTokens = &maxOutputTokens
	}
	if blocks != nil {
		r.blockSize = blocks.BlockSizeTokens
		if requestSkipsPrefixCache(request) && endpointRunsVLLM(endpoint) {
			r.private = int64(blocks.InputTokens / blocks.BlockSizeTokens)
			if blocks.InputTokens%blocks.BlockSizeTokens != 0 {
				r.private++
			}
		} else {
			r.keys = make([]activeBlockKey, len(blocks.Keys))
			for i, hash := range blocks.Keys {
				r.keys[i] = activeBlockKey{request.TargetModel, blocks.BlockSizeTokens, hash}
			}
			if blocks.InputTokens%blocks.BlockSizeTokens != 0 {
				r.private = 1
			}
		}
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	l.requests++
	l.reservations[r] = time.Now()
	if r.unknown {
		l.unknown++
	}
	l.private += r.private
	if r.blockSize > 0 {
		l.sizes[r.blockSize]++
	}
	for _, key := range r.keys {
		l.refs[key]++
	}
	return r
}

func (p *InFlightLoadProducer) observeActiveBlocks(endpoint fwksched.Endpoint, request *fwksched.InferenceRequest) *attrconcurrency.ActiveBlockShadow {
	result := &attrconcurrency.ActiveBlockShadow{}
	blocks, reason := p.activePrompt(endpoint, request)
	result.Reason = reason
	var l *activeBlockLedger
	if raw, ok := p.activeBlocks.Load(endpoint.GetMetadata().ID.String()); ok {
		l = raw.(*activeBlockLedger)
		l.mu.Lock()
		defer l.mu.Unlock()
		result.TrackedRequests = l.requests
		result.UnknownRequests = l.unknown
		result.ActiveInputBlocks = int64(len(l.refs)) + l.private
		for reservation, reservedAt := range l.reservations {
			if result.OldestReservationAt.IsZero() || reservedAt.Before(result.OldestReservationAt) {
				result.OldestReservationAt = reservedAt
			}
			if l.requests == 1 && len(l.reservations) == 1 && reservation.maxOutputTokens != nil {
				maxOutputTokens := *reservation.maxOutputTokens
				result.SoleRequestMaxOutputTokens = &maxOutputTokens
				result.SoleRequestFirstStreamedEvents = reservation.firstStreamedEvents
				result.SoleRequestStreamedEvents = reservation.streamedEvents
				result.SoleRequestFirstStreamedAt = reservation.firstStreamedAt
				result.SoleRequestLastStreamedAt = reservation.lastStreamedAt
			}
		}
	}
	if blocks == nil {
		return result
	}
	result.BlockSizeTokens = blocks.BlockSizeTokens
	// Input identities from another block format cannot be compared in block units.
	if l != nil {
		for size := range l.sizes {
			if size != blocks.BlockSizeTokens {
				result.Reason = "mixed_block_sizes"
				return result
			}
		}
	}
	result.RequestInputBlocks = int64(blocks.InputTokens / blocks.BlockSizeTokens)
	if blocks.InputTokens%blocks.BlockSizeTokens != 0 {
		result.RequestInputBlocks++
	}
	skipsCache := requestSkipsPrefixCache(request) && endpointRunsVLLM(endpoint)
	if !skipsCache {
		result.CachedBlocks = int64(blocks.CachedGPUBlocks)
	}
	result.CachedNotActiveBlocks = result.CachedBlocks
	for i, hash := range blocks.Keys {
		if !skipsCache && l != nil && l.refs[activeBlockKey{request.TargetModel, blocks.BlockSizeTokens, hash}] > 0 {
			result.SharedInputBlocks++
			if i < blocks.CachedGPUBlocks {
				result.CachedNotActiveBlocks--
			}
		}
	}
	result.AdditionalInputBlocks = result.RequestInputBlocks - result.SharedInputBlocks
	if result.UnknownRequests > 0 {
		result.Reason = "unknown_inflight_requests"
	}
	return result
}
