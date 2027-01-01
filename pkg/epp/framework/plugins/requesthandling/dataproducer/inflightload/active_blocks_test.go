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
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	testutils "github.com/llm-d/llm-d-router/test/utils"
	"github.com/stretchr/testify/require"
)

func shadowPrompt(keys []kvblock.BlockHash, tokens, cached int) *attrprefix.PromptBlocks {
	return &attrprefix.PromptBlocks{
		Keys: keys, InputTokens: tokens, BlockSizeTokens: 16, CachedGPUBlocks: cached,
	}
}

func TestActiveBlocksIdleCacheAndSharedBlocks(t *testing.T) {
	p := newTestProducer(t)
	p.trackActiveBlockShadow = true
	ep := newStubSchedulingEndpoint("shadow")
	req := makeTokenRequest("a", 65*16)
	keys := make([]kvblock.BlockHash, 65)
	for i := range keys {
		keys[i] = kvblock.BlockHash(i + 1)
	}
	ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(0, 65, 16).
		WithPromptBlocks(shadowPrompt(keys, 65*16, 0)))
	lease := p.reserveActiveBlocks(ep.GetMetadata().ID.String(), req, ep)
	t.Cleanup(lease.release)

	newKeys := make([]kvblock.BlockHash, 40)
	for i := range newKeys {
		newKeys[i] = kvblock.BlockHash(i + 100)
	}
	incoming := makeTokenRequest("b", 40*16)
	ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(30, 40, 16).
		WithPromptBlocks(shadowPrompt(newKeys, 40*16, 30)))
	snapshot := p.observeActiveBlocks(ep, incoming)
	require.Empty(t, snapshot.Reason)
	require.Equal(t, int64(65), snapshot.ActiveInputBlocks)
	require.Equal(t, int64(30), snapshot.CachedNotActiveBlocks)
	require.Equal(t, int64(40), snapshot.AdditionalInputBlocks)

	copy(newKeys[:30], keys[:30])
	ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(30, 40, 16).
		WithPromptBlocks(shadowPrompt(newKeys, 40*16, 30)))
	snapshot = p.observeActiveBlocks(ep, incoming)
	require.Equal(t, int64(30), snapshot.SharedInputBlocks)
	require.Zero(t, snapshot.CachedNotActiveBlocks)
	require.Equal(t, int64(10), snapshot.AdditionalInputBlocks)

	incoming.TargetModel = "different-model"
	snapshot = p.observeActiveBlocks(ep, incoming)
	require.Zero(t, snapshot.SharedInputBlocks, "hashes from distinct models cannot share capacity")
	require.Equal(t, int64(40), snapshot.AdditionalInputBlocks)
}

func TestActiveBlocksSkipPrefixCacheChargesFullPrompt(t *testing.T) {
	p := newTestProducer(t)
	p.trackActiveBlockShadow = true
	p.addEstimatedOutputTokens = false
	ep := newStubSchedulingEndpoint("shadow")
	ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(2, 2, 16).
		WithPromptBlocks(shadowPrompt([]kvblock.BlockHash{1, 2}, 32, 2)))
	first := makeTokenRequest("first", 32)
	lease := p.reserveActiveBlocks(ep.GetMetadata().ID.String(), first, ep)
	t.Cleanup(lease.release)

	incoming := makeBodyRequest("incoming", 32, reqcommon.APITypeVLLMGenerate, fwkrequest.PayloadMap{
		reqcommon.FieldSamplingParams: map[string]any{reqcommon.FieldSkipReadingPrefixCache: true},
	})
	require.True(t, requestSkipsPrefixCache(incoming))
	require.NoError(t, p.Produce(context.Background(), incoming, []fwksched.Endpoint{ep}))
	raw, ok := ep.Get(p.uncachedRequestTokensDk)
	require.True(t, ok)
	impact := raw.(*attrconcurrency.UncachedRequestTokens)
	require.Equal(t, int64(32), impact.Tokens)
	require.Empty(t, impact.ActiveBlockShadow.Reason)
	require.Equal(t, int64(2), impact.ActiveBlockShadow.AdditionalInputBlocks)
	skipped := p.reserveActiveBlocks(ep.GetMetadata().ID.String(), incoming, ep)
	t.Cleanup(skipped.release)
	require.Equal(t, int64(4), p.observeActiveBlocks(ep, makeTokenRequest("next", 32)).ActiveInputBlocks)
	skipped.release()
	require.Equal(t, int64(2), p.observeActiveBlocks(ep, makeTokenRequest("next", 32)).ActiveInputBlocks)
}

func TestActiveBlocksLifecycle(t *testing.T) {
	for _, estimatedOutput := range []bool{false, true} {
		t.Run(map[bool]string{false: "input-only", true: "estimated-output"}[estimatedOutput], func(t *testing.T) {
			p := newTestProducer(t)
			p.trackActiveBlockShadow = true
			p.addEstimatedOutputTokens = estimatedOutput
			ep := newStubSchedulingEndpoint("shadow")
			eid := ep.GetMetadata().ID.String()
			ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(1, 2, 16).
				WithPromptBlocks(shadowPrompt([]kvblock.BlockHash{1, 2}, 33, 1)))
			req := makeTokenRequest("a", 33)
			maxOutputTokens := int64(1000)
			req.Body.MaxOutputTokens = &maxOutputTokens
			result := &fwksched.SchedulingResult{ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {TargetEndpoints: []fwksched.Endpoint{ep}},
			}}
			req.SchedulingResult = result
			require.NoError(t, p.Produce(context.Background(), req, []fwksched.Endpoint{ep}))
			raw, ok := ep.Get(p.uncachedRequestTokensDk)
			require.True(t, ok)
			impact := raw.(*attrconcurrency.UncachedRequestTokens)
			require.Equal(t, int64(3), impact.ActiveBlockShadow.AdditionalInputBlocks)
			clonedImpact := impact.Clone().(*attrconcurrency.UncachedRequestTokens)
			clonedImpact.ActiveBlockShadow.AdditionalInputBlocks = 999
			require.Equal(t, int64(3), impact.ActiveBlockShadow.AdditionalInputBlocks)
			require.NoError(t, p.PreRequest(context.Background(), req, result))
			p.ResponseBody(context.Background(), req, &fwkrh.Response{StartOfStream: true, StreamedEvents: 1}, nil)
			snapshot := p.observeActiveBlocks(ep, req)
			require.Equal(t, int64(3), snapshot.ActiveInputBlocks, "partial blocks remain private")
			require.Equal(t, int64(2), snapshot.SharedInputBlocks)
			require.Equal(t, int64(1), snapshot.AdditionalInputBlocks)
			require.Equal(t, int64(1), snapshot.SoleRequestFirstStreamedEvents)
			require.Equal(t, int64(1), snapshot.SoleRequestStreamedEvents)
			require.False(t, snapshot.SoleRequestFirstStreamedAt.IsZero())
			p.ResponseBody(context.Background(), req, &fwkrh.Response{StreamedEvents: 2}, nil)
			snapshot = p.observeActiveBlocks(ep, req)
			require.Equal(t, int64(2), snapshot.SoleRequestStreamedEvents)
			require.True(t, snapshot.SoleRequestLastStreamedAt.After(snapshot.SoleRequestFirstStreamedAt))
			entry, err := fwkplugin.ReadPluginStateKey[*activeBlockReservation](p.PluginState, req.RequestID, activeBlocksKey(eid, "default"))
			require.NoError(t, err)
			clone := entry.Clone().(*activeBlockReservation)
			p.ResponseBody(context.Background(), req, &fwkrh.Response{EndOfStream: true}, nil)
			clone.OnEvicted(req.RequestID, activeBlocksKey(eid, "default"))
			snapshot = p.observeActiveBlocks(ep, req)
			require.Zero(t, snapshot.ActiveInputBlocks)
			require.Zero(t, snapshot.TrackedRequests)
		})
	}
}

func TestActiveBlocksUnknownAndEndpointReplacement(t *testing.T) {
	p := newTestProducer(t)
	p.trackActiveBlockShadow = true
	ep := newStubSchedulingEndpoint("shadow")
	eid := ep.GetMetadata().ID.String()
	req := makeTokenRequest("a", 32)
	require.Equal(t, "missing_prompt_blocks", p.observeActiveBlocks(ep, req).Reason)
	unknown := p.reserveActiveBlocks(eid, req, ep)
	ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(0, 2, 16).
		WithPromptBlocks(shadowPrompt([]kvblock.BlockHash{1, 2}, 32, 0)))
	snapshot := p.observeActiveBlocks(ep, req)
	require.Equal(t, "unknown_inflight_requests", snapshot.Reason)
	require.Equal(t, int64(1), snapshot.UnknownRequests)
	unknown.release()
	old := p.reserveActiveBlocks(eid, req, ep)
	p.DeleteEndpoint(eid)
	replacement := p.reserveActiveBlocks(eid, req, ep)
	old.release()
	require.Equal(t, int64(2), p.observeActiveBlocks(ep, req).ActiveInputBlocks)
	replacement.release()
	require.Zero(t, p.observeActiveBlocks(ep, req).ActiveInputBlocks)
}

func TestActiveBlocksConcurrentLeases(t *testing.T) {
	p := newTestProducer(t)
	p.trackActiveBlockShadow = true
	ep := newStubSchedulingEndpoint("shadow")
	req := makeTokenRequest("a", 32)
	ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(0, 2, 16).
		WithPromptBlocks(shadowPrompt([]kvblock.BlockHash{1, 2}, 32, 0)))
	var wg sync.WaitGroup
	for range 20 {
		wg.Go(func() {
			for range 20 {
				lease := p.reserveActiveBlocks(ep.GetMetadata().ID.String(), req, ep)
				p.observeActiveBlocks(ep, req)
				lease.release()
				lease.release()
			}

		})
	}
	wg.Wait()
	require.Zero(t, p.observeActiveBlocks(ep, req).TrackedRequests)
	require.Zero(t, p.observeActiveBlocks(ep, req).ActiveInputBlocks)
}

func TestActiveBlocksOldestReservation(t *testing.T) {
	p := newTestProducer(t)
	ep := newStubSchedulingEndpoint("shadow")
	req := makeTokenRequest("a", 32)
	ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(0, 2, 16).
		WithPromptBlocks(shadowPrompt([]kvblock.BlockHash{1, 2}, 32, 0)))
	eid := ep.GetMetadata().ID.String()
	first := p.reserveActiveBlocks(eid, req, ep)
	t.Cleanup(first.release)
	older := time.Now().Add(-time.Minute)
	first.ledger.reservations[first] = older
	second := p.reserveActiveBlocks(eid, req, ep)
	t.Cleanup(second.release)
	newer := second.ledger.reservations[second]
	require.Equal(t, older, p.observeActiveBlocks(ep, req).OldestReservationAt)
	first.release()
	require.Equal(t, newer, p.observeActiveBlocks(ep, req).OldestReservationAt)
	second.release()
	require.True(t, p.observeActiveBlocks(ep, req).OldestReservationAt.IsZero())
}

func TestActiveBlocksSoleRequestOutputCap(t *testing.T) {
	p := newTestProducer(t)
	ep := newStubSchedulingEndpoint("shadow")
	ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(0, 2, 16).
		WithPromptBlocks(shadowPrompt([]kvblock.BlockHash{1, 2}, 32, 0)))

	firstRequest := makeTokenRequest("first", 32)
	firstCap := int64(1200)
	firstRequest.Body.MaxOutputTokens = &firstCap
	first := p.reserveActiveBlocks(ep.GetMetadata().ID.String(), firstRequest, ep)
	t.Cleanup(first.release)

	snapshot := p.observeActiveBlocks(ep, firstRequest)
	require.Equal(t, int64(1), snapshot.TrackedRequests)
	require.Equal(t, int64(1200), *snapshot.SoleRequestMaxOutputTokens)

	cloned := (&attrconcurrency.UncachedRequestTokens{ActiveBlockShadow: snapshot}).Clone().(*attrconcurrency.UncachedRequestTokens)
	*cloned.ActiveBlockShadow.SoleRequestMaxOutputTokens = 900
	require.Equal(t, int64(1200), *snapshot.SoleRequestMaxOutputTokens)

	secondRequest := makeTokenRequest("second", 32)
	secondCap := int64(600)
	secondRequest.Body.MaxOutputTokens = &secondCap
	second := p.reserveActiveBlocks(ep.GetMetadata().ID.String(), secondRequest, ep)
	t.Cleanup(second.release)
	snapshot = p.observeActiveBlocks(ep, firstRequest)
	require.Equal(t, int64(2), snapshot.TrackedRequests)
	require.Nil(t, snapshot.SoleRequestMaxOutputTokens)
}

func TestActiveBlocksConfigRequiresLocalState(t *testing.T) {
	for _, raw := range []string{
		`{"trackActiveBlockShadow":true}`,
		`{"trackActiveBlockShadow":true,"syncCrossReplicaState":true}`,
	} {
		_, err := InFlightLoadProducerFactory("shadow", json.NewDecoder(strings.NewReader(raw)), testutils.NewTestHandle(t.Context()))
		require.ErrorContains(t, err, "syncCrossReplicaState=false")
	}
	plugin, err := InFlightLoadProducerFactory("shadow",
		json.NewDecoder(strings.NewReader(`{"trackActiveBlockShadow":true,"syncCrossReplicaState":false}`)),
		testutils.NewTestHandle(t.Context()))
	require.NoError(t, err)
	require.True(t, plugin.(*InFlightLoadProducer).trackActiveBlockShadow)
	require.True(t, plugin.(*InFlightLoadProducer).CrossReplicaState().SyncDisabled)
}

func TestActiveBlocksSharedReferencesAndInvalidInput(t *testing.T) {
	p := newTestProducer(t)
	p.trackActiveBlockShadow = true
	ep := newStubSchedulingEndpoint("shadow")
	req := makeTokenRequest("a", 32)
	valid := shadowPrompt([]kvblock.BlockHash{1, 2}, 32, 1)
	setBlocks := func(blocks *attrprefix.PromptBlocks) {
		ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(1, 2, 16).WithPromptBlocks(blocks))
	}
	setBlocks(valid)
	first := p.reserveActiveBlocks(ep.GetMetadata().ID.String(), req, ep)
	second := p.reserveActiveBlocks(ep.GetMetadata().ID.String(), req, ep)
	snapshot := p.observeActiveBlocks(ep, req)
	require.Equal(t, int64(2), snapshot.ActiveInputBlocks)
	require.Equal(t, int64(2), snapshot.TrackedRequests)
	first.release()
	require.Equal(t, int64(2), p.observeActiveBlocks(ep, req).ActiveInputBlocks)
	second.release()
	require.Zero(t, p.observeActiveBlocks(ep, req).ActiveInputBlocks)

	for _, test := range []struct {
		name   string
		blocks *attrprefix.PromptBlocks
		reason string
	}{
		{"truncated", shadowPrompt([]kvblock.BlockHash{1}, 32, 1), "incomplete_or_invalid_prompt_blocks"},
		{"invalid-size", &attrprefix.PromptBlocks{InputTokens: 32}, "incomplete_or_invalid_prompt_blocks"},
		{"invalid-cache", shadowPrompt([]kvblock.BlockHash{1, 2}, 32, 3), "incomplete_or_invalid_prompt_blocks"},
		{"unsupported", &attrprefix.PromptBlocks{Reason: "non_gpu_or_speculative_cache"}, "non_gpu_or_speculative_cache"},
	} {
		t.Run(test.name, func(t *testing.T) {
			setBlocks(test.blocks)
			require.Equal(t, test.reason, p.observeActiveBlocks(ep, req).Reason)
			lease := p.reserveActiveBlocks(ep.GetMetadata().ID.String(), req, ep)
			setBlocks(valid)
			require.Equal(t, int64(1), p.observeActiveBlocks(ep, req).UnknownRequests)
			lease.release()
		})
	}
	ep.Put(p.prefixMatchInfoDK, attrprefix.NewPrefixCacheMatchInfo(0, 1, 32).
		WithPromptBlocks(&attrprefix.PromptBlocks{Keys: []kvblock.BlockHash{1}, InputTokens: 32, BlockSizeTokens: 32}))
	differentSize := p.reserveActiveBlocks(ep.GetMetadata().ID.String(), req, ep)
	setBlocks(valid)
	require.Equal(t, "mixed_block_sizes", p.observeActiveBlocks(ep, req).Reason)
	differentSize.release()
}
