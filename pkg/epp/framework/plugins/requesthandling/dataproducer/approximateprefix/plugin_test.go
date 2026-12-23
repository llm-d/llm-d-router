/*
Copyright 2026 The Kubernetes Authors.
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

package approximateprefix

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg"
)

func testHandle() plugin.Handle {
	return plugin.NewEppHandle(context.Background(), nil, plugin.WithMetricsRecorder(prometheus.NewRegistry()))
}

// disableMinBlockSizeClamp lowers the runtime block-size floor to 1 for tests
// that exercise prefix-match logic with deliberately small block sizes. The
// production default (64) would clamp tiny test inputs, hiding the behavior
// under test. Restores the previous value on cleanup.
func disableMinBlockSizeClamp(t *testing.T) {
	t.Helper()
	prev := minBlockSizeTokens
	minBlockSizeTokens = 1
	t.Cleanup(func() { minBlockSizeTokens = prev })
}

// tokenizedBody returns a request body carrying only a tokenized prompt.
func tokenizedBody(tokenIDs []uint32) *fwkrequest.InferenceRequestBody {
	return &fwkrequest.InferenceRequestBody{
		TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokenIDs}}},
	}
}

func TestProduce(t *testing.T) {
	disableMinBlockSizeClamp(t)
	config := config{
		BlockSizeTokens:        1,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	// Test the "initialize if nil" pattern
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config, testHandle())
	assert.NoError(t, err)
	assert.NotNil(t, p.PluginState())

	endpoint1 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	endpoint2 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	endpoints := []fwksched.Endpoint{endpoint1, endpoint2}

	// First request to populate cache.
	req1 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model1",
		Body:        tokenizedBody([]uint32{1, 2}),
	}

	// We need to simulate the PreRequest logic since Produce only reads from the indexer.
	// But first let's see if Produce correctly handles an empty indexer.
	err = p.Produce(context.Background(), req1, endpoints)
	assert.NoError(t, err)

	// Verify state was written to PluginState
	state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req1.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
	assert.NoError(t, err)
	assert.NotNil(t, state)
	assert.Equal(t, 2, len(state.PerPromptHashes[0])) // 2 token IDs at blockSize 1 -> 2 blocks

	// Verify pod match info was set (should be 0 match since indexer is empty)
	key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
	for _, ep := range endpoints {
		info, ok := ep.Get(key)
		assert.True(t, ok)
		prefixInfo := info.(*attrprefix.PrefixCacheMatchInfo)
		assert.Equal(t, 0, prefixInfo.MatchBlocks())
		assert.Equal(t, 2, prefixInfo.TotalBlocks())
	}
}

func TestPreRequest(t *testing.T) {
	disableMinBlockSizeClamp(t)
	t.Run("Basic cache update", func(t *testing.T) {
		config := config{
			BlockSizeTokens:        1,
			MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
			LRUCapacityPerServer:   defaultLRUCapacityPerServer,
		}
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config, testHandle())

		endpoint1 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1", Namespace: "default"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
		req1 := &fwksched.InferenceRequest{
			RequestID:   uuid.NewString(),
			TargetModel: "test-model1",
			Body:        tokenizedBody([]uint32{1, 2}),
		}

		// 1. Produce data (this saves state)
		_ = p.Produce(context.Background(), req1, []fwksched.Endpoint{endpoint1})

		// 2. Simulate scheduling result
		res := &fwksched.SchedulingResult{
			PrimaryProfileName: "default",
			ProfileResults: map[string]*fwksched.ProfileRunResult{
				"default": {
					TargetEndpoints: []fwksched.Endpoint{endpoint1},
				},
			},
		}

		// 3. Call PreRequest
		_ = p.PreRequest(context.Background(), req1, res)

		// Wait for async update
		p.wg.Wait()

		// 4. Verify indexer was updated
		perPromptHashes := prefixhash.GetBlockHashes(context.Background(), req1, config.BlockSizeTokens, defaultMaxPrefixBlocks)
		for _, promptHashes := range perPromptHashes {
			for _, hash := range promptHashes {
				pods := p.indexer().(*indexer).Get(hash)
				assert.Contains(t, pods, ServerID(endpoint1.GetMetadata().ID))
			}
		}
	})

	t.Run("Respects LRUCapacityPerServer config", func(t *testing.T) {
		config := config{
			AutoTune:               false,
			BlockSizeTokens:        1,
			MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
			LRUCapacityPerServer:   2,
		}
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config, testHandle())

		endpoint1 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1", Namespace: "default"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())

		// Three requests with distinct token IDs generate distinct hashes.
		// BlockSizeTokens is 1, so each single-token request yields one block.
		tokenSets := [][]uint32{{1}, {2}, {3}}
		allHashes := make([][]blockHash, 0, len(tokenSets))

		for _, tokenIDs := range tokenSets {
			req := &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "test-model1",
				Body:        tokenizedBody(tokenIDs),
			}
			_ = p.Produce(context.Background(), req, []fwksched.Endpoint{endpoint1})

			res := &fwksched.SchedulingResult{
				PrimaryProfileName: "default",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"default": {
						TargetEndpoints: []fwksched.Endpoint{endpoint1},
					},
				},
			}
			_ = p.PreRequest(context.Background(), req, res)
			p.wg.Wait()

			perPromptHashes := prefixhash.GetBlockHashes(context.Background(), req, config.BlockSizeTokens, defaultMaxPrefixBlocks)
			allHashes = append(allHashes, perPromptHashes[0])
		}

		// Since capacity is 2, the first request's hash should have been evicted.
		// The latter two should still be present.
		assert.Empty(t, p.indexer().(*indexer).Get(allHashes[0][0]))
		assert.NotEmpty(t, p.indexer().(*indexer).Get(allHashes[1][0]))
		assert.NotEmpty(t, p.indexer().(*indexer).Get(allHashes[2][0]))
	})
}

// dispatchPrompt runs Produce and PreRequest for tokenIDs against a decode
// endpoint and a prefill endpoint, mirroring a P/D scheduling result, and
// returns the request with its per-prompt block hashes.
func dispatchPrompt(p *dataProducer, cfg config, decode, prefill fwksched.Endpoint, tokenIDs []uint32) (*fwksched.InferenceRequest, [][]blockHash) {
	req := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model1",
		Body:        tokenizedBody(tokenIDs),
	}
	_ = p.Produce(context.Background(), req, []fwksched.Endpoint{decode, prefill})
	res := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{decode}},
			"prefill": {TargetEndpoints: []fwksched.Endpoint{prefill}},
		},
	}
	_ = p.PreRequest(context.Background(), req, res)
	return req, prefixhash.GetBlockHashes(context.Background(), req, cfg.BlockSizeTokens, defaultMaxPrefixBlocks)
}

// failedResponse is a response delivered in full that carries an error status.
func failedResponse(requestID string) *fwkrh.Response {
	return &fwkrh.Response{
		RequestID:        requestID,
		EndOfStream:      true,
		TerminationCause: fwkrh.TerminationCauseNatural,
		Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "503"},
	}
}

func TestPreRequestFailedResponseRollback(t *testing.T) {
	disableMinBlockSizeClamp(t)
	cfg := config{
		BlockSizeTokens:        1,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	decode := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "decode", Namespace: "default"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	prefill := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "prefill", Namespace: "default"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	decodeID := ServerID(decode.GetMetadata().ID)
	prefillID := ServerID(prefill.GetMetadata().ID)
	candidates := []ServerID{decodeID, prefillID}

	t.Run("error status removes the entries from both endpoints", func(t *testing.T) {
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
		req, hashes := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()

		assert.Equal(t, []int{3, 3}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates),
			"both endpoints hold the prompt before the response")

		p.ResponseBody(context.Background(), req, failedResponse(req.RequestID), nil)

		assert.Equal(t, []int{0, 0}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates),
			"a request that failed leaves no cached prefix on either endpoint")
		_, err := plugin.ReadPluginStateKey[*indexUpdateRecord](p.PluginState(), req.RequestID, indexUpdateStateKey)
		assert.Error(t, err, "the index-update record is released at end of stream")
	})

	t.Run("stream terminated before its first chunk removes the entries", func(t *testing.T) {
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
		req, hashes := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()

		p.ResponseBody(context.Background(), req, &fwkrh.Response{
			RequestID:        req.RequestID,
			StartOfStream:    true,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseClientDisconnect,
		}, nil)

		assert.Equal(t, []int{0, 0}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates),
			"a stream torn down before its first chunk leaves no cached prefix")
	})

	t.Run("answered_request_removes_the_entries", func(t *testing.T) {
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
		req, hashes := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()

		// The EPP answered the request itself, so no endpoint received the prompt.
		p.ResponseBody(context.Background(), req, &fwkrh.Response{
			RequestID:        req.RequestID,
			StartOfStream:    true,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseAnswered,
		}, nil)

		assert.Equal(t, []int{0, 0}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates),
			"a request the EPP answered leaves no cached prefix on either endpoint")
	})

	t.Run("stream terminated after its first chunk keeps the entries", func(t *testing.T) {
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
		req, hashes := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()

		// StartOfStream is false on the final call of a stream that already
		// delivered a chunk; the model server ran prefill and keeps the blocks.
		p.ResponseBody(context.Background(), req, &fwkrh.Response{
			RequestID:        req.RequestID,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseClientDisconnect,
		}, nil)

		assert.Equal(t, []int{3, 3}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates),
			"a client disconnect after the first chunk leaves the prefilled prefix indexed")
	})

	t.Run("error_status_after_first_chunk_removes_the_entries", func(t *testing.T) {
		p, _ := newDataProducer(t.Context(), ApproxPrefixCachePluginType, cfg, testHandle())
		req, hashes := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()

		p.ResponseBody(t.Context(), req, &fwkrh.Response{
			RequestID:        req.RequestID,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseError,
			Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "502"},
		}, nil)

		assert.Equal(t, []int{0, 0}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates),
			"an error status removes the entries even after the first chunk")
	})

	t.Run("rollback keeps blocks an earlier request contributed", func(t *testing.T) {
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
		_, hashesA := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()
		reqB, hashesB := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 9})
		p.wg.Wait()
		// The prompts share their first two blocks, so request B's Add inserts
		// only its third block on each endpoint.
		assert.Equal(t, hashesA[0][0], hashesB[0][0])
		assert.Equal(t, hashesA[0][1], hashesB[0][1])

		p.ResponseBody(context.Background(), reqB, failedResponse(reqB.RequestID), nil)

		assert.Equal(t, []int{3, 3}, p.indexerInst.MatchLongestPrefix(hashesA[0], candidates),
			"the earlier request's full prefix stays indexed")
		assert.Equal(t, []int{2, 2}, p.indexerInst.MatchLongestPrefix(hashesB[0], candidates),
			"only the failed request's own block is removed")
	})

	t.Run("successful response keeps the entries", func(t *testing.T) {
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
		req, hashes := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()

		p.ResponseBody(context.Background(), req, &fwkrh.Response{
			RequestID:        req.RequestID,
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
			Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200"},
		}, nil)

		assert.Equal(t, []int{3, 3}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates),
			"a successful response keeps the indexed prefix")
	})

	t.Run("rollback wins the race with the async add", func(t *testing.T) {
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
		req, hashes := dispatchPrompt(p, cfg, decode, prefill, []uint32{7, 8})
		// No wg.Wait: whether the queued add runs before the rollback or after
		// it, the prompt must not stay indexed.
		p.ResponseBody(context.Background(), req, failedResponse(req.RequestID), nil)
		p.wg.Wait()

		assert.Equal(t, []int{0, 0}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates))
	})

	t.Run("a distinct prompt keeps its entries", func(t *testing.T) {
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
		_, hashesA := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		reqB, _ := dispatchPrompt(p, cfg, decode, prefill, []uint32{9, 8, 7})
		p.wg.Wait()

		p.ResponseBody(context.Background(), reqB, failedResponse(reqB.RequestID), nil)

		assert.Equal(t, []int{3, 3}, p.indexerInst.MatchLongestPrefix(hashesA[0], candidates),
			"rolling back one prompt leaves a distinct prompt indexed")
	})

	t.Run("synced recent window drops the prompt", func(t *testing.T) {
		p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
		req, _ := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()
		assert.NotEmpty(t, p.recent.snapshot(decodeID.String()))

		p.ResponseBody(context.Background(), req, failedResponse(req.RequestID), nil)

		assert.Empty(t, p.recent.snapshot(decodeID.String()), "a failed request stops being published to peers")
		assert.Empty(t, p.recent.snapshot(prefillID.String()))
	})
}

// TestRequestAbandonedRollback checks that abandonment before PreRequest
// leaves the index intact and abandonment afterward undoes the optimistic update.
func TestRequestAbandonedRollback(t *testing.T) {
	disableMinBlockSizeClamp(t)
	cfg := config{
		BlockSizeTokens:        1,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	decode, prefill := namedEndpoint("decode"), namedEndpoint("prefill")
	decodeID := ServerID(decode.GetMetadata().ID)
	prefillID := ServerID(prefill.GetMetadata().ID)
	candidates := []ServerID{decodeID, prefillID}

	newProducer := func(t *testing.T, handle plugin.Handle) *dataProducer {
		t.Helper()
		p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, cfg, handle)
		require.NoError(t, err)
		return p
	}

	t.Run("abandon_after_async_add_removes_the_entries", func(t *testing.T) {
		p := newProducer(t, testHandle())
		req, hashes := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()
		require.Equal(t, []int{3, 3}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates),
			"both endpoints hold the prompt after PreRequest")

		p.RequestAbandoned(t.Context(), req)
		// The handler still forces an end of stream because the target pod is set.
		p.ResponseBody(t.Context(), req, failedResponse(req.RequestID), nil)

		assert.Equal(t, []int{0, 0}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates),
			"a request rejected after PreRequest leaves no cached prefix on either endpoint")
		_, err := plugin.ReadPluginStateKey[*indexUpdateRecord](p.PluginState(), req.RequestID, indexUpdateStateKey)
		assert.Error(t, err, "the index-update record is released")
	})

	t.Run("abandonment_races_the_queued_add", func(t *testing.T) {
		p := newProducer(t, testHandle())
		req, hashes := dispatchPrompt(p, cfg, decode, prefill, []uint32{7, 8})
		p.RequestAbandoned(t.Context(), req)
		p.wg.Wait()

		assert.Equal(t, []int{0, 0}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates))
	})

	t.Run("abandon_keeps_blocks_an_earlier_request_contributed", func(t *testing.T) {
		p := newProducer(t, testHandle())
		_, hashesA := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()
		reqB, hashesB := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 9})
		p.wg.Wait()

		p.RequestAbandoned(t.Context(), reqB)

		assert.Equal(t, []int{3, 3}, p.indexerInst.MatchLongestPrefix(hashesA[0], candidates),
			"the earlier request's full prefix stays indexed")
		assert.Equal(t, []int{2, 2}, p.indexerInst.MatchLongestPrefix(hashesB[0], candidates),
			"only the abandoned request's own block is removed")
	})

	t.Run("abandon_drops_the_prompt_from_the_synced_recent_window", func(t *testing.T) {
		p := newProducer(t, testHandleWithSyncer())
		req, _ := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()
		require.NotEmpty(t, p.recent.snapshot(decodeID.String()))

		p.RequestAbandoned(t.Context(), req)

		assert.Empty(t, p.recent.snapshot(decodeID.String()), "an abandoned request stops being published to peers")
		assert.Empty(t, p.recent.snapshot(prefillID.String()))
	})

	t.Run("abandon_before_pre_request_keeps_the_index", func(t *testing.T) {
		p := newProducer(t, testHandle())
		_, hashes := dispatchPrompt(p, cfg, decode, prefill, []uint32{1, 2, 3})
		p.wg.Wait()

		abandoned := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "test-model1", Body: tokenizedBody([]uint32{1, 2, 3})}
		require.NoError(t, p.Produce(t.Context(), abandoned, []fwksched.Endpoint{decode, prefill}))
		p.RequestAbandoned(t.Context(), abandoned)

		assert.Equal(t, []int{3, 3}, p.indexerInst.MatchLongestPrefix(hashes[0], candidates))
	})
}

func TestDataProducerValidation(t *testing.T) {
	validConfigs := []config{{
		AutoTune:        false,
		BlockSizeTokens: 1,
	}, {
		AutoTune:        false,
		BlockSize:       1,
		BlockSizeTokens: 1,
	}, {
		AutoTune:        true,
		BlockSizeTokens: 0,
	}}
	invalidConfigs := []config{{
		AutoTune:  false,
		BlockSize: 1,
	}, {
		AutoTune:        false,
		BlockSizeTokens: 0,
	}, {
		AutoTune:               false,
		BlockSizeTokens:        1,
		MaxPrefixBlocksToMatch: -1,
	}}

	for _, config := range validConfigs {
		_, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config, testHandle())
		assert.NoError(t, err)
	}

	for _, config := range invalidConfigs {
		_, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config, testHandle())
		assert.Error(t, err)
	}
}

func TestPrefixPluginPartialPrefixMatch(t *testing.T) {
	disableMinBlockSizeClamp(t)
	config := config{
		BlockSizeTokens:        1,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config, testHandle())

	endpoint1 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	endpoint2 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod2"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	endpoint3 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod3"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	endpoints := []fwksched.Endpoint{endpoint1, endpoint2, endpoint3}

	// First request: tokens [1, 2].
	req1 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model1",
		Body:        tokenizedBody([]uint32{1, 2}),
	}
	_ = p.Produce(context.Background(), req1, endpoints)
	state, _ := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req1.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
	assert.Equal(t, 2, len(state.PerPromptHashes[0]))

	// Simulate pod1 was picked and pod3 was picked as a prefill node.
	schedulingResult := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		PrefillProfileName: "prefill",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint1}},
			"prefill": {TargetEndpoints: []fwksched.Endpoint{endpoint3}},
		},
	}
	_ = p.PreRequest(context.Background(), req1, schedulingResult)
	p.wg.Wait()

	// Second request shares the first token but diverges on the second.
	req3 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model1",
		Body:        tokenizedBody([]uint32{1, 3}),
	}
	_ = p.Produce(context.Background(), req3, endpoints)

	key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
	// Verify pod1 has the correct prefix match info
	info1, _ := endpoint1.Get(key)
	prefixInfo1 := info1.(*attrprefix.PrefixCacheMatchInfo)
	assert.Equal(t, 1, prefixInfo1.MatchBlocks()) // one block (token 1) matches
	assert.Equal(t, 2, prefixInfo1.TotalBlocks()) // [1, 3] -> 2 blocks

	// Verify pod3 (prefill node) also has the match
	info3, _ := endpoint3.Get(key)
	prefixInfo3 := info3.(*attrprefix.PrefixCacheMatchInfo)
	assert.Equal(t, 1, prefixInfo3.MatchBlocks())

	// Verify pod2 has no match info
	info2, _ := endpoint2.Get(key)
	prefixInfo2 := info2.(*attrprefix.PrefixCacheMatchInfo)
	assert.Equal(t, 0, prefixInfo2.MatchBlocks())
}

func TestPrefixPluginExcludeDecodeWhenDisaggregated(t *testing.T) {
	disableMinBlockSizeClamp(t)
	for _, exclude := range []bool{false, true} {
		t.Run(fmt.Sprintf("exclude=%v", exclude), func(t *testing.T) {
			p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config{
				BlockSizeTokens:                1,
				MaxPrefixBlocksToMatch:         defaultMaxPrefixBlocks,
				LRUCapacityPerServer:           defaultLRUCapacityPerServer,
				ExcludeDecodeWhenDisaggregated: exclude,
			}, testHandle())
			decode := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "decode"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
			prefill := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "prefill"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
			endpoints := []fwksched.Endpoint{decode, prefill}
			key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
			matches := func(tokens []uint32) (int, int) {
				req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "m", Body: tokenizedBody(tokens)}
				_ = p.Produce(context.Background(), req, endpoints)
				d, _ := decode.Get(key)
				f, _ := prefill.Get(key)
				return d.(*attrprefix.PrefixCacheMatchInfo).MatchBlocks(), f.(*attrprefix.PrefixCacheMatchInfo).MatchBlocks()
			}
			send := func(tokens []uint32, withPrefill bool) {
				req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "m", Body: tokenizedBody(tokens)}
				_ = p.Produce(context.Background(), req, endpoints)
				results := map[string]*fwksched.ProfileRunResult{"decode": {TargetEndpoints: []fwksched.Endpoint{decode}}}
				if withPrefill {
					results["prefill"] = &fwksched.ProfileRunResult{TargetEndpoints: []fwksched.Endpoint{prefill}}
				}
				result := &fwksched.SchedulingResult{PrimaryProfileName: "decode", ProfileResults: results}
				if withPrefill {
					result.PrefillProfileName = "prefill"
				}
				_ = p.PreRequest(context.Background(), req, result)
				p.wg.Wait()
			}

			// A disaggregated request: the prefill endpoint is always credited.
			send([]uint32{1, 2, 3}, true)
			dm, pm := matches([]uint32{1, 2, 3})
			assert.Equal(t, 3, pm)
			if exclude {
				assert.Equal(t, 0, dm, "decode must not be credited with a prefix it received over the handoff")
			} else {
				assert.Equal(t, 3, dm)
			}

			// A decode-only request computes the prompt on decode, so decode is credited either way.
			send([]uint32{4, 5}, false)
			dm, _ = matches([]uint32{4, 5})
			assert.Equal(t, 2, dm)
		})
	}
}

func TestPrefixPluginPrefixGrowth(t *testing.T) {
	disableMinBlockSizeClamp(t)
	config := config{
		BlockSizeTokens:        2,
		AutoTune:               false,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config, testHandle())

	endpoint1 := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, &fwkdl.Metrics{}, fwkdl.NewAttributes())
	endpoints := []fwksched.Endpoint{endpoint1}

	// First request with an initial token prefix.
	req1 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model1",
		Body:        tokenizedBody([]uint32{1, 2, 3, 4, 5, 6}),
	}
	_ = p.Produce(context.Background(), req1, endpoints)
	state1, _ := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req1.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
	initialHashCount := len(state1.PerPromptHashes[0])
	assert.Greater(t, initialHashCount, 0)

	// Simulate pod1 was picked
	schedulingResult := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint1}},
		},
	}
	_ = p.PreRequest(context.Background(), req1, schedulingResult)
	p.wg.Wait()

	// Second request extends the first one's token prefix.
	req2 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model1",
		Body:        tokenizedBody([]uint32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}),
	}
	_ = p.Produce(context.Background(), req2, endpoints)
	state2, _ := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req2.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
	extendedHashCount := len(state2.PerPromptHashes[0])
	assert.Greater(t, extendedHashCount, initialHashCount)

	key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
	info, _ := endpoint1.Get(key)
	prefixInfo := info.(*attrprefix.PrefixCacheMatchInfo)
	assert.Greater(t, prefixInfo.MatchBlocks(), 0, "should have prefix cache hit")
	assert.Equal(t, extendedHashCount, prefixInfo.TotalBlocks())
}

func TestPrefixPluginAutoTune(t *testing.T) {
	podName := "pod-autotune"
	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: podName}},
		&fwkdl.Metrics{
			// Pod reports a block size above minBlockSizeTokens so the autotune
			// path passes the metric through unclamped. (Metric values below the
			// minimum are clamped per #1158; see TestGetBlockSize_AutotuneClampsBelowMinimum.)
			CacheBlockSize: 128,  // 128 tokens per block
			CacheNumBlocks: 1000, // 1000 blocks capacity
		}, fwkdl.NewAttributes())
	endpoints := []fwksched.Endpoint{endpoint}

	// 192 token IDs at the pod's block size of 128 -> 2 blocks.
	tokenIDs := make([]uint32, 192)
	for i := range tokenIDs {
		tokenIDs[i] = uint32(i + 1)
	}
	req := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body:        tokenizedBody(tokenIDs),
	}

	config := config{
		AutoTune:               true,
		BlockSizeTokens:        256, // Should be ignored in favor of pod metrics (128)
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   1,
	}
	p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config, testHandle())

	_ = p.Produce(context.Background(), req, endpoints)
	state, _ := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
	// 192 tokens / 128 tokens per block = 2 blocks.
	assert.Equal(t, 2, len(state.PerPromptHashes[0]), "Should use pod block size (128 tokens) -> 2 blocks")

	schedulingResult := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}},
		},
	}
	_ = p.PreRequest(context.Background(), req, schedulingResult)
	p.wg.Wait()

	// Check indexer state - should be in tracked pods
	assert.Contains(t, p.indexer().Pods(), ServerID(endpoint.GetMetadata().ID))
}

// TestProduceAutoTuneBlockSizeIgnoresCandidateOrder verifies that an endpoint
// whose metrics have not been scraped yet does not change the block size used
// to hash the prompt when it happens to be the first candidate. See #5491.
func TestProduceAutoTuneBlockSizeIgnoresCandidateOrder(t *testing.T) {
	// 2048 tokens at the engine block size of 256 -> 8 blocks.
	tokenIDs := make([]uint32, 2048)
	for i := range tokenIDs {
		tokenIDs[i] = uint32(i + 1)
	}

	tests := []struct {
		name         string
		unscrapedIdx int
	}{
		{name: "warm_endpoint_first", unscrapedIdx: 1},
		{name: "unscraped_endpoint_first", unscrapedIdx: 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := config{
				AutoTune:               true,
				BlockSizeTokens:        defaultBlockSizeTokens,
				MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
				LRUCapacityPerServer:   defaultLRUCapacityPerServer,
			}
			p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, cfg, testHandle())
			require.NoError(t, err)

			warm := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "warm"}},
				&fwkdl.Metrics{CacheBlockSize: 256, CacheNumBlocks: 1000}, fwkdl.NewAttributes())
			unscraped := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "unscraped"}},
				fwkdl.NewMetrics(), fwkdl.NewAttributes())

			// Seed the index: the prompt is served by the warm endpoint.
			seed := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "test-model", Body: tokenizedBody(tokenIDs)}
			require.NoError(t, p.Produce(t.Context(), seed, []fwksched.Endpoint{warm}))
			require.NoError(t, p.PreRequest(t.Context(), seed, &fwksched.SchedulingResult{
				PrimaryProfileName: "default",
				ProfileResults: map[string]*fwksched.ProfileRunResult{
					"default": {TargetEndpoints: []fwksched.Endpoint{warm}},
				},
			}))
			p.wg.Wait()

			candidates := []fwksched.Endpoint{warm}
			candidates = slices.Insert(candidates, tc.unscrapedIdx, unscraped)
			req := &fwksched.InferenceRequest{RequestID: uuid.NewString(), TargetModel: "test-model", Body: tokenizedBody(tokenIDs)}
			require.NoError(t, p.Produce(t.Context(), req, candidates))

			key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
			info, ok := warm.Get(key)
			require.True(t, ok)
			matchInfo := info.(*attrprefix.PrefixCacheMatchInfo)
			assert.Equal(t, 8, matchInfo.MatchBlocks(), "warm endpoint should match the whole prompt")
			assert.Equal(t, 8, matchInfo.TotalBlocks(), "prompt should be hashed at the warm endpoint's block size")
		})
	}
}

// TestMakeserver_AutotuneCapacityInRouterBlocks verifies that the autotuned LRU
// holds as many tokens as the model server's KV cache.
func TestMakeserver_AutotuneCapacityInRouterBlocks(t *testing.T) {
	tests := []struct {
		name    string
		metrics *fwkdl.Metrics
		want    int
	}{
		{name: "engine block below the floor", metrics: &fwkdl.Metrics{CacheBlockSize: 16, CacheNumBlocks: 31250}, want: 7812},
		{name: "engine block at the floor", metrics: &fwkdl.Metrics{CacheBlockSize: 64, CacheNumBlocks: 1000}, want: 1000},
		{name: "engine block above the floor", metrics: &fwkdl.Metrics{CacheBlockSize: 128, CacheNumBlocks: 1000}, want: 1000},
		{name: "cache smaller than one router block", metrics: &fwkdl.Metrics{CacheBlockSize: 16, CacheNumBlocks: 2}, want: 1},
		{name: "engine block size not reported", metrics: &fwkdl.Metrics{CacheNumBlocks: 1000}, want: 1000},
		{name: "prefix match unit below the engine block", metrics: &fwkdl.Metrics{CacheBlockSize: 4096, CachePrefixMatchUnit: 32, CacheNumBlocks: 1000}, want: 64000},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := config{
				AutoTune:             true,
				BlockSizeTokens:      defaultBlockSizeTokens,
				LRUCapacityPerServer: defaultLRUCapacityPerServer,
			}
			p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
			assert.NoError(t, err)

			endpoint := fwksched.NewEndpoint(
				&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
				tc.metrics, fwkdl.NewAttributes(),
			)
			assert.Equal(t, tc.want, p.makeserver(endpoint).NumOfGPUBlocks)
		})
	}
}

// TestMakeserver_CapacityFromMetrics checks that only a capacity derived from
// endpoint metrics is marked as such, so the indexer never lets a fallback
// capacity replace it.
func TestMakeserver_CapacityFromMetrics(t *testing.T) {
	tests := []struct {
		name     string
		autoTune bool
		metrics  *fwkdl.Metrics
		want     server
	}{
		{name: "autotune with blocks", autoTune: true, metrics: &fwkdl.Metrics{CacheBlockSize: 64, CacheNumBlocks: 1000},
			want: server{NumOfGPUBlocks: 1000, CapacityFromMetrics: true}},
		{name: "autotune before first scrape", autoTune: true, metrics: &fwkdl.Metrics{},
			want: server{NumOfGPUBlocks: 500}},
		{name: "autotune off ignores metrics", autoTune: false, metrics: &fwkdl.Metrics{CacheBlockSize: 64, CacheNumBlocks: 1000},
			want: server{NumOfGPUBlocks: 500}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := config{AutoTune: tc.autoTune, BlockSizeTokens: defaultBlockSizeTokens, LRUCapacityPerServer: 500}
			p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
			assert.NoError(t, err)

			id := k8stypes.NamespacedName{Name: "pod1"}
			endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, tc.metrics, fwkdl.NewAttributes())
			tc.want.ServerID = ServerID(id)
			assert.Equal(t, tc.want, p.makeserver(endpoint))
		})
	}
}

// TestMakeserver_OffloadTier checks how the offload-extended capacity an
// engine reports in tokens combines with its HBM block count under each
// capacityTiers, and when the undercount warning is raised.
func TestMakeserver_OffloadTier(t *testing.T) {
	hbmOnly := []string{capacityTierHBM}
	cpuOnly := []string{capacityTierCPU}
	tests := []struct {
		name    string
		tiers   []string
		metrics *fwkdl.Metrics
		want    server
	}{
		{
			// SGLang v0.5.16, --hicache-ratio 2, 200000 one-token pages: the host
			// pool wins and converts at the 64-token router block, not the page.
			name:    "sglang hicache",
			metrics: &fwkdl.Metrics{CacheBlockSize: 1, CacheNumBlocks: 200000, KvCacheMaxTokenCapacity: 400001},
			want:    server{NumOfGPUBlocks: 6250, CapacityFromMetrics: true},
		},
		{
			name:    "sglang hicache with hbm tier",
			tiers:   hbmOnly,
			metrics: &fwkdl.Metrics{CacheBlockSize: 1, CacheNumBlocks: 200000, KvCacheMaxTokenCapacity: 400001},
			want:    server{NumOfGPUBlocks: 3125, CapacityFromMetrics: true},
		},
		{
			name:    "sglang hicache with cpu tier",
			tiers:   cpuOnly,
			metrics: &fwkdl.Metrics{CacheBlockSize: 1, CacheNumBlocks: 200000, KvCacheMaxTokenCapacity: 400001},
			want:    server{NumOfGPUBlocks: 6250, CapacityFromMetrics: true},
		},
		{
			// The HBM block count is larger but not listed, so it is not used.
			name:    "vllm cpu tier smaller than hbm with cpu tier",
			tiers:   cpuOnly,
			metrics: &fwkdl.Metrics{CacheBlockSize: 16, CacheNumBlocks: 74272, KvCacheMaxTokenCapacity: 1048576, KvCacheOffloadDetected: true},
			want:    server{NumOfGPUBlocks: 16384, CapacityFromMetrics: true},
		},
		{
			// Without a reported CPU capacity the configured capacity applies.
			name:    "vllm offloading without a capacity with cpu tier",
			tiers:   cpuOnly,
			metrics: &fwkdl.Metrics{CacheBlockSize: 16, CacheNumBlocks: 1024, KvCacheOffloadDetected: true},
			want:    server{NumOfGPUBlocks: 500},
		},
		{
			name:    "both tiers listed",
			tiers:   []string{capacityTierHBM, capacityTierCPU},
			metrics: &fwkdl.Metrics{CacheBlockSize: 1, CacheNumBlocks: 200000, KvCacheMaxTokenCapacity: 400001},
			want:    server{NumOfGPUBlocks: 6250, CapacityFromMetrics: true},
		},
		{
			name:    "vllm cpu tier larger than hbm",
			metrics: &fwkdl.Metrics{CacheBlockSize: 16, CacheNumBlocks: 1024, KvCacheMaxTokenCapacity: 1048576, KvCacheOffloadDetected: true},
			want:    server{NumOfGPUBlocks: 16384, CapacityFromMetrics: true},
		},
		{
			// The CPU tier holds a copy of the HBM tier, so the larger one is the
			// cache's capacity, never the sum.
			name:    "vllm cpu tier smaller than hbm",
			metrics: &fwkdl.Metrics{CacheBlockSize: 16, CacheNumBlocks: 74272, KvCacheMaxTokenCapacity: 1048576, KvCacheOffloadDetected: true},
			want:    server{NumOfGPUBlocks: 18568, CapacityFromMetrics: true},
		},
		{
			name:    "vllm offloading without a capacity",
			metrics: &fwkdl.Metrics{CacheBlockSize: 16, CacheNumBlocks: 1024, KvCacheOffloadDetected: true},
			want:    server{NumOfGPUBlocks: 256, CapacityFromMetrics: true, OffloadCapacityUnknown: true},
		},
		{
			name:    "vllm offloading without a capacity with hbm tier",
			tiers:   hbmOnly,
			metrics: &fwkdl.Metrics{CacheBlockSize: 16, CacheNumBlocks: 1024, KvCacheOffloadDetected: true},
			want:    server{NumOfGPUBlocks: 256, CapacityFromMetrics: true},
		},
		{
			name:    "offloading detected before the cache metrics",
			metrics: &fwkdl.Metrics{KvCacheOffloadDetected: true},
			want:    server{NumOfGPUBlocks: 500},
		},
		{
			name:    "token capacity without a block count",
			metrics: &fwkdl.Metrics{KvCacheMaxTokenCapacity: 6400},
			want:    server{NumOfGPUBlocks: 100, CapacityFromMetrics: true},
		},
		{
			name:    "token capacity below one router block",
			metrics: &fwkdl.Metrics{KvCacheMaxTokenCapacity: 10},
			want:    server{NumOfGPUBlocks: 1, CapacityFromMetrics: true},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := config{AutoTune: true, BlockSizeTokens: defaultBlockSizeTokens, LRUCapacityPerServer: 500, CapacityTiers: tc.tiers}
			p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
			require.NoError(t, err)

			id := k8stypes.NamespacedName{Name: "pod1"}
			endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, tc.metrics, fwkdl.NewAttributes())
			tc.want.ServerID = ServerID(id)
			assert.Equal(t, tc.want, p.makeserver(endpoint))
		})
	}
}

func TestNewDataProducer_CapacityTiers(t *testing.T) {
	for _, tiers := range [][]string{nil, {capacityTierHBM}, {capacityTierCPU}, {capacityTierHBM, capacityTierCPU}} {
		_, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config{AutoTune: true, CapacityTiers: tiers}, testHandle())
		assert.NoError(t, err, "capacityTiers %v", tiers)
	}
	_, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config{AutoTune: true, CapacityTiers: []string{capacityTierHBM, "all"}}, testHandle())
	require.Error(t, err)
	assert.Contains(t, err.Error(), "CapacityTiers")
}

// TestFactory_CapacityTiers checks that the factory decodes a configured list
// and that an unconfigured producer covers both tiers.
func TestFactory_CapacityTiers(t *testing.T) {
	got, err := ApproxPrefixCacheFactory("test", json.NewDecoder(strings.NewReader(`{"capacityTiers":["cpu"]}`)), testHandle())
	require.NoError(t, err)
	p := got.(*dataProducer)
	assert.True(t, p.coversTier(capacityTierCPU))
	assert.False(t, p.coversTier(capacityTierHBM))

	got, err = ApproxPrefixCacheFactory("test", nil, testHandle())
	require.NoError(t, err)
	p = got.(*dataProducer)
	assert.True(t, p.coversTier(capacityTierCPU))
	assert.True(t, p.coversTier(capacityTierHBM))
}

// TestPreRequest_ResizesLRUWhenMetricsArriveLate checks that a pod first
// indexed before its metrics were scraped is resized to the metrics-derived
// capacity on a later request, and keeps it when the metrics then disappear.
func TestPreRequest_ResizesLRUWhenMetricsArriveLate(t *testing.T) {
	cfg := config{AutoTune: true, BlockSizeTokens: defaultBlockSizeTokens, LRUCapacityPerServer: 500}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err)

	id := k8stypes.NamespacedName{Name: "pod1"}
	add := func(m *fwkdl.Metrics) {
		endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: id}, m, fwkdl.NewAttributes())
		p.indexerInst.Add([]blockHash{1}, p.makeserver(endpoint))
	}
	capacity := func() int {
		idx := p.indexerInst.(*indexer)
		pc := idx.pods[ServerID(id)]
		pc.mu.RLock()
		defer pc.mu.RUnlock()
		return pc.lru.Cap()
	}

	add(&fwkdl.Metrics{})
	assert.Equal(t, 500, capacity(), "before the first scrape the configured capacity applies")

	add(&fwkdl.Metrics{CacheBlockSize: 64, CacheNumBlocks: 1000})
	assert.Equal(t, 1000, capacity(), "metrics-derived capacity replaces the fallback")

	add(&fwkdl.Metrics{})
	assert.Equal(t, 1000, capacity(), "a scrape missing the metric must not shrink the LRU")
}

func TestMaxPrefixTokensToMatch(t *testing.T) {
	disableMinBlockSizeClamp(t)
	// BlockSizeTokens=1, MaxPrefixTokensToMatch=2 -> maxBlocks = 2/1 = 2.
	// Only the first 2 token blocks of the prompt should be hashed.
	cfg := config{
		BlockSizeTokens:        1,
		MaxPrefixTokensToMatch: 2,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err)

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)

	// 4 token IDs = 4 blocks at blockSize 1, but should be capped to 2.
	req := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body:        tokenizedBody([]uint32{1, 2, 3, 4}),
	}

	err = p.Produce(context.Background(), req, []fwksched.Endpoint{endpoint})
	assert.NoError(t, err)

	state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
	assert.NoError(t, err)
	assert.Equal(t, 2, len(state.PerPromptHashes[0]), "should cap at MaxPrefixTokensToMatch/BlockSizeTokens = 2 blocks")

	// When MaxPrefixTokensToMatch is 0 (unset), fall back to MaxPrefixBlocksToMatch.
	cfg2 := config{
		BlockSizeTokens:        1,
		MaxPrefixTokensToMatch: 0,
		MaxPrefixBlocksToMatch: 3,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	p2, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg2, testHandle())
	assert.NoError(t, err)

	req2 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body:        tokenizedBody([]uint32{1, 2, 3, 4}),
	}

	err = p2.Produce(context.Background(), req2, []fwksched.Endpoint{endpoint})
	assert.NoError(t, err)

	state2, err := plugin.ReadPluginStateKey[*SchedulingContextState](p2.PluginState(), req2.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
	assert.NoError(t, err)
	assert.Equal(t, 3, len(state2.PerPromptHashes[0]), "should fall back to MaxPrefixBlocksToMatch when MaxPrefixTokensToMatch is 0")
}

// TestMaxPrefixBothCapsZeroMatchesEverything verifies that zeroing both caps
// hashes the whole prompt rather than nothing. The prompt length is already
// bounded by the model server's context window, so an absent cap is an implicit
// max_model_len cap.
func TestMaxPrefixBothCapsZeroMatchesEverything(t *testing.T) {
	disableMinBlockSizeClamp(t)
	cfg := config{
		BlockSizeTokens:        1,
		MaxPrefixTokensToMatch: 0,
		MaxPrefixBlocksToMatch: 0,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err)

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)

	req := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body:        tokenizedBody([]uint32{1, 2, 3, 4}),
	}

	err = p.Produce(context.Background(), req, []fwksched.Endpoint{endpoint})
	assert.NoError(t, err)

	state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
	assert.NoError(t, err)
	assert.Equal(t, 4, len(state.PerPromptHashes[0]), "both caps at 0 should hash every block in the prompt")
}

// TestGetBlockSize_AutotuneClampsBelowMinimum verifies that when AutoTune is on and
// the endpoint reports a small CacheBlockSize, GetBlockSize floors the result at
// minBlockSizeTokens to bound EPP indexer memory. See issue #1158.
func TestGetBlockSize_AutotuneClampsBelowMinimum(t *testing.T) {
	cfg := config{
		AutoTune:        true,
		BlockSizeTokens: 16, // also small; metric should override but clamp wins
	}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err)

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
		&fwkdl.Metrics{CacheBlockSize: 16}, // model server uses small blocks
		fwkdl.NewAttributes(),
	)

	got := p.GetBlockSize([]fwksched.Endpoint{endpoint})
	assert.Equal(t, minBlockSizeTokens, got,
		"autotuned block size below the minimum should be clamped to minBlockSizeTokens")
}

// TestGetBlockSize_AutotuneAboveMinimumPassesThrough verifies the clamp is one-sided —
// metric values at or above the minimum are returned unchanged.
func TestGetBlockSize_AutotuneAboveMinimumPassesThrough(t *testing.T) {
	cfg := config{AutoTune: true, BlockSizeTokens: 16}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err)

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
		&fwkdl.Metrics{CacheBlockSize: 128},
		fwkdl.NewAttributes(),
	)

	got := p.GetBlockSize([]fwksched.Endpoint{endpoint})
	assert.Equal(t, 128, got, "autotuned block size at or above minimum should not be clamped")
}

func TestGetBlockSize_AutotunePrefersPrefixMatchUnitOverBlockSize(t *testing.T) {
	cfg := config{AutoTune: true, BlockSizeTokens: 16}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err)

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
		&fwkdl.Metrics{CacheBlockSize: 4096, CachePrefixMatchUnit: 128},
		fwkdl.NewAttributes(),
	)

	got := p.GetBlockSize([]fwksched.Endpoint{endpoint})
	assert.Equal(t, 128, got,
		"prefix_match_unit should be preferred over block_size when both are present")
}

// TestGetBlockSize_ManualConfigClampedBelowMinimum verifies that the floor
// applies to manual configuration as well — configured BlockSizeTokens below
// minBlockSizeTokens is silently raised so the indexer memory bound holds
// across both manual and autotune paths.
func TestGetBlockSize_ManualConfigClampedBelowMinimum(t *testing.T) {
	cfg := config{AutoTune: false, BlockSizeTokens: 32}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err)

	got := p.GetBlockSize(nil)
	assert.Equal(t, minBlockSizeTokens, got,
		"manual BlockSizeTokens below the minimum should be clamped to the floor")
}

// TestGetBlockSize_AutotuneFallbackClampsLowConfig verifies that the floor applies
// to the autotune fallback path too — when AutoTune is on but no endpoint metric is
// available, the configured BlockSizeTokens still gets clamped.
func TestGetBlockSize_AutotuneFallbackClampsLowConfig(t *testing.T) {
	cfg := config{AutoTune: true, BlockSizeTokens: 16}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err)

	// No endpoints passed — exercise the autotune fallback path.
	got := p.GetBlockSize(nil)
	assert.Equal(t, minBlockSizeTokens, got,
		"autotune fallback should clamp BlockSizeTokens to the floor when below minimum")
}

// TestNewDataProducer_AcceptsLowManualBlockSize verifies that a low
// BlockSizeTokens with AutoTune off does not cause initialization to fail —
// GetBlockSize clamps the effective value to minBlockSizeTokens at request
// time, but the producer construction itself accepts any positive
// BlockSizeTokens.
func TestNewDataProducer_AcceptsLowManualBlockSize(t *testing.T) {
	cfg := config{AutoTune: false, BlockSizeTokens: 32}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err, "low manual BlockSizeTokens should not error at init")
	assert.NotNil(t, p)
}

// BenchmarkPrefixPluginStress is a stress test using token prompts of increasing length.
func BenchmarkPrefixPluginStress(b *testing.B) {
	config := config{
		BlockSizeTokens:        16,
		MaxPrefixBlocksToMatch: 50000,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config, testHandle())

	promptLen := []int{1024, 4096, 10000, 50000}

	for _, v := range promptLen {
		b.Run(fmt.Sprintf("length_%d", v), func(b *testing.B) {
			b.ReportAllocs()
			tokenIDs := make([]uint32, v)
			for i := range tokenIDs {
				tokenIDs[i] = uint32(i)
			}
			endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{
				ID: k8stypes.NamespacedName{Name: "pod1"},
			}, nil, fwkdl.NewAttributes())
			endpoints := []fwksched.Endpoint{endpoint}
			req := &fwksched.InferenceRequest{
				RequestID:   uuid.NewString(),
				TargetModel: "model-stress",
				Body:        tokenizedBody(tokenIDs),
			}

			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				_ = p.Produce(context.Background(), req, endpoints)
				p.PluginState().Delete(req.RequestID)
			}
		})
	}
}

// TestFactory_RejectsUnknownField verifies that strict JSON parsing rejects
// unknown fields in the plugin config. Encodes the strict-parsing policy
// from issue #1068.
func TestFactory_RejectsUnknownField(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	handle := plugin.NewEppHandle(ctx, func() []k8stypes.NamespacedName { return nil }, plugin.WithMetricsRecorder(prometheus.NewRegistry()))

	dec := plugin.StrictDecoder(json.RawMessage(`{"unknownField": "value"}`))
	_, err := ApproxPrefixCacheFactory("test", dec, handle)

	assert.Error(t, err, "factory must reject unknown config fields")
	if err != nil {
		assert.Contains(t, err.Error(), "unknownField",
			"error message should name the offending field")
	}
}

func TestFactory_CrossReplicaStateTTL(t *testing.T) {
	for _, tc := range []struct {
		name    string
		params  string
		want    time.Duration
		wantErr string
	}{
		{name: "unset", params: `{}`},
		{name: "zero", params: `{"crossReplicaStateTTL": "0s"}`},
		{name: "set", params: `{"crossReplicaStateTTL": "15s"}`, want: 15 * time.Second},
		{name: "negative", params: `{"crossReplicaStateTTL": "-1s"}`, wantErr: "CrossReplicaStateTTL"},
		{name: "not a duration", params: `{"crossReplicaStateTTL": "abc"}`, wantErr: "abc"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			handle := plugin.NewEppHandle(ctx, func() []k8stypes.NamespacedName { return nil }, plugin.WithMetricsRecorder(prometheus.NewRegistry()))

			p, err := ApproxPrefixCacheFactory("test", plugin.StrictDecoder(json.RawMessage(tc.params)), handle)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			require.Equal(t, tc.want, p.(*dataProducer).CrossReplicaState().StateTTL)
		})
	}
}

// TestFactory_DeprecatedBlockSizeMapped verifies that the deprecated
// 'blockSize' field is accepted (with a warning) and maps to
// 'blockSizeTokens'. Encodes the two-pass deprecation policy from #1068:
// deprecated fields are valid configuration, not errors.
func TestFactory_DeprecatedBlockSizeMapped(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	handle := plugin.NewEppHandle(ctx, func() []k8stypes.NamespacedName { return nil }, plugin.WithMetricsRecorder(prometheus.NewRegistry()))

	// User supplies only the deprecated field. AutoTune=false forces
	// BlockSizeTokens to be a meaningful value (no auto-tune fallback).
	dec := plugin.StrictDecoder(json.RawMessage(`{"autoTune": false, "blockSize": 24}`))
	p, err := ApproxPrefixCacheFactory("test", dec, handle)

	assert.NoError(t, err, "deprecated blockSize should be accepted, not rejected")
	if err != nil {
		return
	}

	dp, ok := p.(*dataProducer)
	if !ok {
		t.Fatalf("expected *dataProducer, got %T", p)
	}

	assert.Equal(t, 24, dp.config.BlockSizeTokens,
		"deprecated 'blockSize' should map to BlockSizeTokens")
	assert.Equal(t, 0, dp.config.BlockSize,
		"deprecated 'blockSize' should be cleared after mapping")
}

// TestFactory_BlockSizeWarningOnlyForLowConfiguredValue verifies that the
// below-minimum startup warning fires for a configured blockSizeTokens below
// minBlockSizeTokens and not for the default. See #3174.
func TestFactory_BlockSizeWarningOnlyForLowConfiguredValue(t *testing.T) {
	tests := []struct {
		name        string
		params      string
		wantWarning bool
	}{
		{name: "no parameters", params: "", wantWarning: false},
		{name: "empty parameters", params: `{}`, wantWarning: false},
		{name: "configured at minimum", params: `{"blockSizeTokens": 64}`, wantWarning: false},
		{name: "configured below minimum", params: `{"blockSizeTokens": 16}`, wantWarning: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var logged []string
			logger := funcr.New(func(_, args string) {
				logged = append(logged, args)
			}, funcr.Options{})
			ctx, cancel := context.WithCancel(log.IntoContext(context.Background(), logger))
			defer cancel()
			handle := plugin.NewEppHandle(ctx, func() []k8stypes.NamespacedName { return nil }, plugin.WithMetricsRecorder(prometheus.NewRegistry()))

			var dec *json.Decoder
			if tc.params != "" {
				dec = plugin.StrictDecoder(json.RawMessage(tc.params))
			}
			_, err := ApproxPrefixCacheFactory("test", dec, handle)
			assert.NoError(t, err)

			warned := false
			for _, rec := range logged {
				if strings.Contains(rec, "blockSizeTokens is below the recommended minimum") {
					warned = true
				}
			}
			assert.Equal(t, tc.wantWarning, warned, "logged: %v", logged)
		})
	}
}

func TestProduce_MultiPrompt(t *testing.T) {
	disableMinBlockSizeClamp(t)
	cfg := config{
		BlockSizeTokens:        1,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err)

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	endpoints := []fwksched.Endpoint{endpoint}

	req := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{1, 2, 3}}, {TokenIDs: []uint32{4, 5}}},
			},
		},
	}

	err = p.Produce(context.Background(), req, endpoints)
	assert.NoError(t, err)

	state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
	assert.NoError(t, err)
	assert.Equal(t, 2, len(state.PerPromptHashes), "should have hashes for 2 prompts")
	assert.Equal(t, 3, len(state.PerPromptHashes[0]), "first prompt: 3 tokens at blockSize 1")
	assert.Equal(t, 2, len(state.PerPromptHashes[1]), "second prompt: 2 tokens at blockSize 1")

	key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
	info, ok := endpoint.Get(key)
	assert.True(t, ok)
	prefixInfo := info.(*attrprefix.PrefixCacheMatchInfo)
	assert.Equal(t, 0, prefixInfo.MatchBlocks(), "empty indexer -> no match")
	assert.Equal(t, 5, prefixInfo.TotalBlocks(), "total blocks = 3 + 2")
}

func TestMultiPromptMatchAggregation(t *testing.T) {
	disableMinBlockSizeClamp(t)
	cfg := config{
		BlockSizeTokens:        1,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1", Namespace: "default"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	endpoints := []fwksched.Endpoint{endpoint}

	// Seed the indexer with a multi-prompt request.
	req1 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{1, 2, 3}}, {TokenIDs: []uint32{4, 5}}},
			},
		},
	}
	_ = p.Produce(context.Background(), req1, endpoints)
	_ = p.PreRequest(context.Background(), req1, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: endpoints},
		},
	})
	p.wg.Wait()

	// Second request with the same two prompts — all blocks should match.
	req2 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{1, 2, 3}}, {TokenIDs: []uint32{4, 5}}},
			},
		},
	}
	_ = p.Produce(context.Background(), req2, endpoints)

	key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
	info, _ := endpoint.Get(key)
	prefixInfo := info.(*attrprefix.PrefixCacheMatchInfo)
	assert.Equal(t, 5, prefixInfo.MatchBlocks(), "all 5 blocks (3+2) should match")
	assert.Equal(t, 5, prefixInfo.TotalBlocks())
}

func TestMultiPromptPartialMatch(t *testing.T) {
	disableMinBlockSizeClamp(t)
	cfg := config{
		BlockSizeTokens:        1,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1", Namespace: "default"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	endpoints := []fwksched.Endpoint{endpoint}

	// Seed with two prompts: [1,2] and [3,4].
	req1 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{1, 2}}, {TokenIDs: []uint32{3, 4}}},
			},
		},
	}
	_ = p.Produce(context.Background(), req1, endpoints)
	_ = p.PreRequest(context.Background(), req1, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: endpoints},
		},
	})
	p.wg.Wait()

	// Query with [1,2] (matches) and [5,6] (no match).
	req2 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: []uint32{1, 2}}, {TokenIDs: []uint32{5, 6}}},
			},
		},
	}
	_ = p.Produce(context.Background(), req2, endpoints)

	key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
	info, _ := endpoint.Get(key)
	prefixInfo := info.(*attrprefix.PrefixCacheMatchInfo)
	assert.Equal(t, 2, prefixInfo.MatchBlocks(), "only first prompt's 2 blocks should match")
	assert.Equal(t, 4, prefixInfo.TotalBlocks(), "total blocks = 2 + 2")
}

func TestPrefixPluginTokenizedRequest(t *testing.T) {
	disableMinBlockSizeClamp(t)
	cfg := config{
		BlockSizeTokens:        1,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())
	assert.NoError(t, err)

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	endpoints := []fwksched.Endpoint{endpoint}

	// 4 token IDs -> 4 blocks at blockSize 1.
	req := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body:        tokenizedBody([]uint32{10, 20, 30, 40}),
	}

	err = p.Produce(context.Background(), req, endpoints)
	assert.NoError(t, err)

	state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
	assert.NoError(t, err)
	assert.NotNil(t, state)
	assert.Equal(t, 4, len(state.PerPromptHashes[0]))

	// Verify match info was set on the endpoint (0 match since indexer is empty).
	key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
	info, ok := endpoint.Get(key)
	assert.True(t, ok)
	prefixInfo := info.(*attrprefix.PrefixCacheMatchInfo)
	assert.Equal(t, 0, prefixInfo.MatchBlocks())
	assert.Equal(t, 4, prefixInfo.TotalBlocks())
}

func TestPrefixPluginMatchesSameTokens(t *testing.T) {
	// Two requests with identical token IDs should produce the same hashes.
	cfg := config{
		BlockSizeTokens:      1,
		LRUCapacityPerServer: defaultLRUCapacityPerServer,
	}
	p, _ := newDataProducer(context.Background(), ApproxPrefixCachePluginType, cfg, testHandle())

	endpoint := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1", Namespace: "default"}},
		fwkdl.NewMetrics(), fwkdl.NewAttributes(),
	)
	endpoints := []fwksched.Endpoint{endpoint}

	tokenIDs := []uint32{1, 2, 3, 4, 5, 6, 7, 8}

	req1 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body:        tokenizedBody(tokenIDs),
	}
	req2 := &fwksched.InferenceRequest{
		RequestID:   uuid.NewString(),
		TargetModel: "test-model",
		Body:        tokenizedBody(tokenIDs),
	}

	_ = p.Produce(context.Background(), req1, endpoints)
	state1, _ := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req1.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))

	_ = p.Produce(context.Background(), req2, endpoints)
	state2, _ := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req2.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))

	assert.Equal(t, state1.PerPromptHashes, state2.PerPromptHashes, "identical token IDs must produce identical hashes")
}

func TestDumpState(t *testing.T) {
	idx := newIndexer(context.Background(), 100, "test-name", "test-type")
	podA := server{ServerID: ServerID{Namespace: "ns", Name: "pod-a"}}
	podB := server{ServerID: ServerID{Namespace: "ns", Name: "pod-b"}}
	idx.Add([]blockHash{1001, 1002, 1003}, podA)
	idx.Add([]blockHash{2001, 2002}, podB)

	p := &dataProducer{indexerInst: idx}
	payload, err := p.DumpState()
	assert.NoError(t, err)
	// Block hashes are derived from prompt content and must never reach the dump.
	assert.NotContains(t, string(payload), "1001")

	var got prefixIndexState
	assert.NoError(t, json.Unmarshal(payload, &got))
	assert.Equal(t, prefixIndexState{
		Pods: []podBlockCount{
			{Pod: "ns/pod-a", Blocks: 3},
			{Pod: "ns/pod-b", Blocks: 2},
		},
		TotalPods: 2,
		MaxPods:   maxDebugDumpPods,
	}, got)
}

func TestDumpStateCapsPods(t *testing.T) {
	idx := newIndexer(context.Background(), 1000, "test-name", "test-type")
	const extra = 5
	for i := 0; i < maxDebugDumpPods+extra; i++ {
		pod := server{ServerID: ServerID{Namespace: "ns", Name: fmt.Sprintf("pod-%03d", i)}}
		hashes := make([]blockHash, i+1)
		for j := range hashes {
			hashes[j] = blockHash(i*1000 + j)
		}
		idx.Add(hashes, pod)
	}

	p := &dataProducer{indexerInst: idx}
	payload, err := p.DumpState()
	assert.NoError(t, err)

	var got prefixIndexState
	assert.NoError(t, json.Unmarshal(payload, &got))
	// The dump is partial: TotalPods exceeds the returned count, capped at MaxPods.
	assert.Equal(t, maxDebugDumpPods+extra, got.TotalPods)
	assert.Greater(t, got.TotalPods, got.MaxPods)
	assert.Len(t, got.Pods, maxDebugDumpPods)
	// The pod holding the most blocks is listed first.
	assert.Equal(t, "ns/pod-104", got.Pods[0].Pod)
	assert.Equal(t, maxDebugDumpPods+extra, got.Pods[0].Blocks)
}

func TestDumpStateEmpty(t *testing.T) {
	// A nil indexer should still produce valid JSON instead of panicking.
	p := &dataProducer{}
	payload, err := p.DumpState()
	assert.NoError(t, err)
	assert.True(t, json.Valid(payload))

	var got prefixIndexState
	assert.NoError(t, json.Unmarshal(payload, &got))
	assert.Empty(t, got.Pods)
	assert.Equal(t, maxDebugDumpPods, got.MaxPods)

	// A live indexer with nothing tracked yet reports zero pods.
	p.indexerInst = newIndexer(context.Background(), 100, "test-name", "test-type")
	payload, err = p.DumpState()
	assert.NoError(t, err)

	got = prefixIndexState{}
	assert.NoError(t, json.Unmarshal(payload, &got))
	assert.Equal(t, 0, got.TotalPods)
	assert.Empty(t, got.Pods)
}

// TestPrefixPluginMultiModalPrefixMatch covers prompts rendered by vLLM, where
// every same-size image is the same run of placeholder token IDs and only the
// feature hash identifies the image. Adopted from #4089.
func TestPrefixPluginMultiModalPrefixMatch(t *testing.T) {
	disableMinBlockSizeClamp(t)
	p, err := newDataProducer(context.Background(), ApproxPrefixCachePluginType, config{
		BlockSizeTokens:        4,
		MaxPrefixBlocksToMatch: defaultMaxPrefixBlocks,
		LRUCapacityPerServer:   defaultLRUCapacityPerServer,
	}, testHandle())
	assert.NoError(t, err)

	endpoint := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "pod1"}}, fwkdl.NewMetrics(), fwkdl.NewAttributes())
	endpoints := []fwksched.Endpoint{endpoint}

	// Three 4-token blocks: text in tokens 0-3, a 6-token image in tokens 4-9,
	// and text in tokens 10-11.
	const placeholder = 9
	newReq := func(imageHash string) *fwksched.InferenceRequest {
		return &fwksched.InferenceRequest{
			RequestID:   uuid.NewString(),
			TargetModel: "test-model",
			Body: &fwkrequest.InferenceRequestBody{
				TokenizedRequest: &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
					TokenIDs: []uint32{1, 2, 3, 4, placeholder, placeholder, placeholder, placeholder, placeholder, placeholder, 5, 6},
					MultiModalFeatures: []fwkrequest.MultiModalFeature{
						{Modality: reqcommon.ModalityImage, Hash: imageHash, Offset: 4, Length: 6},
					},
				}}},
			},
		}
	}

	req1 := newReq("image-a")
	_ = p.Produce(context.Background(), req1, endpoints)
	_ = p.PreRequest(context.Background(), req1, &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults:     map[string]*fwksched.ProfileRunResult{"default": {TargetEndpoints: []fwksched.Endpoint{endpoint}}},
	})
	p.wg.Wait()

	key := attrprefix.PrefixCacheMatchInfoDataKey.WithNonEmptyProducerName(ApproxPrefixCachePluginType)
	for _, tc := range []struct {
		name        string
		imageHash   string
		wantMatched int
	}{
		{name: "same image matches every block", imageHash: "image-a", wantMatched: 3},
		{name: "different image matches only the text before it", imageHash: "image-b", wantMatched: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_ = p.Produce(context.Background(), newReq(tc.imageHash), endpoints)
			info, ok := endpoint.Get(key)
			assert.True(t, ok)
			prefixInfo := info.(*attrprefix.PrefixCacheMatchInfo)
			assert.Equal(t, tc.wantMatched, prefixInfo.MatchBlocks())
			assert.Equal(t, 3, prefixInfo.TotalBlocks())
		})
	}
}

func TestProduce_ExceedsStackCandidateLimitAndColdCache(t *testing.T) {
	for _, tc := range []struct {
		name    string
		numPods int
	}{
		{name: "at_stack_limit", numPods: stackCandidateLimit},
		{name: "one_over_stack_limit", numPods: stackCandidateLimit + 1},
		{name: "above_stack_limit", numPods: stackCandidateLimit + 12},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, defaultConfig, testHandle())
			assert.NoError(t, err)

			pods, endpoints := benchPods(tc.numPods)
			tokens := benchTokens(7, 4*benchBlockSize)
			req := &fwksched.InferenceRequest{
				RequestID:   "cold-then-warm-" + tc.name,
				TargetModel: "bench-model",
				Body:        tokenizedBody(tokens),
			}

			// Cold cache: every endpoint receives 0-block match info and maps stay nil.
			assert.NoError(t, p.Produce(t.Context(), req, endpoints))
			state, err := plugin.ReadPluginStateKey[*SchedulingContextState](p.PluginState(), req.RequestID, plugin.StateKey(ApproxPrefixCachePluginType))
			assert.NoError(t, err)
			assert.Empty(t, state.PrefixCacheServers)
			assert.Empty(t, state.PredictedCachedTokens)
			for i, ep := range endpoints {
				raw, ok := ep.Get(p.dk)
				assert.True(t, ok, "endpoint %d missing match info", i)
				info := raw.(*attrprefix.PrefixCacheMatchInfo)
				assert.Equal(t, 0, info.MatchBlocks())
				assert.Equal(t, 4, info.TotalBlocks())
			}

			// Warm two pods across the candidate slice with distinct prefix depths.
			hashes := benchHashes(p, tokens)
			p.indexerInst.Add(hashes[:2], pods[1])
			p.indexerInst.Add(hashes[:4], pods[tc.numPods-1])

			req2 := &fwksched.InferenceRequest{
				RequestID:   "warm-boundary-" + tc.name,
				TargetModel: "bench-model",
				Body:        tokenizedBody(tokens),
			}
			assert.NoError(t, p.Produce(t.Context(), req2, endpoints))
			for i, ep := range endpoints {
				raw, ok := ep.Get(p.dk)
				assert.True(t, ok)
				info := raw.(*attrprefix.PrefixCacheMatchInfo)
				want := 0
				switch i {
				case 1:
					want = 2
				case tc.numPods - 1:
					want = 4
				}
				assert.Equal(t, want, info.MatchBlocks(), "endpoint %d match blocks", i)
				assert.Equal(t, 4, info.TotalBlocks())
			}
		})
	}
}

func TestBatchedPromptPrefillDecision(t *testing.T) {
	p := producerForPrediction(t, ApproxPrefixCachePluginType, 64)
	tokens, err := tokenizer.PluginFactory(tokenizer.PluginType, nil, testHandle())
	require.NoError(t, err)
	decider, err := disagg.NewPrefixBasedPDDecider(disagg.PrefixBasedPDDeciderConfig{
		NonCachedTokens: 32, PrefixMatchInfoProducerName: p.TypedName().Name,
	})
	require.NoError(t, err)

	endpoints := []fwksched.Endpoint{namedEndpoint("short"), namedEndpoint("long")}
	prompts := [][]uint32{{7}, make([]uint32, 64)}
	produce := func(t *testing.T, id string, prompts [][]uint32) *fwksched.InferenceRequest {
		t.Helper()
		req := &fwksched.InferenceRequest{
			RequestID: id, TargetModel: "m",
			Headers: map[string]string{routing.PreferHeader: routing.PreferIfAvailable},
			Body: &fwkrequest.InferenceRequestBody{
				ParsedPath:  reqcommon.PathCompletions,
				Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{TokenIDs: prompts}},
			},
		}
		require.NoError(t, tokens.(*tokenizer.Plugin).Produce(t.Context(), req, endpoints))
		require.NoError(t, p.Produce(t.Context(), req, endpoints))
		return req
	}
	for i, endpoint := range endpoints {
		req := produce(t, "seed-"+endpoint.GetMetadata().ID.Name, [][]uint32{prompts[i]})
		require.NoError(t, p.PreRequest(t.Context(), req, resultWith(endpoint)))
		p.wg.Wait()
	}
	for i, want := range []fwkrh.ConditionalDecodeDecision{fwkrh.ConditionalDecodeMiss, fwkrh.ConditionalDecodeForward} {
		endpoint := endpoints[i]
		t.Run(endpoint.GetMetadata().ID.Name, func(t *testing.T) {
			req := produce(t, t.Name(), prompts)
			require.Equal(t, 65, req.Body.TokenizedRequest.TokenCount())
			raw, ok := endpoint.Get(p.dk)
			require.True(t, ok)
			info := raw.(*attrprefix.PrefixCacheMatchInfo)
			assert.Equal(t, len(prompts[i]), info.CachedTokens())
			assert.Equal(t, 1, info.MatchBlocks())
			assert.Equal(t, 2, info.TotalBlocks())
			result := resultWith(endpoint)
			handler := disagg.NewDisaggProfileHandler(result.PrimaryProfileName, fwksched.DefaultPrefillProfile, "", decider, nil)
			profiles := map[string]fwksched.SchedulerProfile{fwksched.DefaultPrefillProfile: nil}
			next := handler.Pick(t.Context(), req, profiles, result.ProfileResults)
			_, prefill := next[fwksched.DefaultPrefillProfile]
			assert.Equal(t, want == fwkrh.ConditionalDecodeMiss, prefill)
			require.NoError(t, decider.PreRequest(t.Context(), req, result))
			got, ok := req.GetAttribute(fwkrh.ConditionalDecodeHandledAttributeKey)
			require.True(t, ok)
			assert.Equal(t, want, got)
		})
	}
}

type matchCancelingIndexer struct {
	indexerInterface
	cancelAfter int
	cancel      context.CancelFunc
	matches     int
}

func (m *matchCancelingIndexer) MatchLongestPrefix(hashes []blockHash, candidates []ServerID) []int {
	m.matches++
	res := m.indexerInterface.MatchLongestPrefix(hashes, candidates)
	if m.matches == m.cancelAfter {
		m.cancel()
	}
	return res
}

type putCancelingEndpoint struct {
	fwksched.Endpoint
	cancel context.CancelFunc
}

func (e *putCancelingEndpoint) Put(key plugin.DataKey, val fwkdl.Cloneable) {
	e.Endpoint.Put(key, val)
	e.cancel()
}

func TestProduceRespectsContextCancellation(t *testing.T) {
	disableMinBlockSizeClamp(t)

	newMultiPromptReq := func(id string) *fwksched.InferenceRequest {
		return &fwksched.InferenceRequest{
			RequestID:   id,
			TargetModel: "m",
			Body: &fwkrequest.InferenceRequestBody{
				TokenizedRequest: &fwkrequest.TokenizedRequest{
					Prompts: []fwkrequest.PromptTokens{
						{TokenIDs: []uint32{1, 2, 3, 4}},
						{TokenIDs: []uint32{5, 6, 7, 8}},
					},
				},
			},
		}
	}

	newEndpoint := func(name string) fwksched.Endpoint {
		return fwksched.NewEndpoint(
			&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Namespace: "ns", Name: name}},
			fwkdl.NewMetrics(),
			fwkdl.NewAttributes(),
		)
	}

	t.Run("already_canceled", func(t *testing.T) {
		p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, defaultConfig, testHandle())
		require.NoError(t, err)
		wrapped := &matchCancelingIndexer{indexerInterface: p.indexerInst}
		p.indexerInst = wrapped

		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		ep := newEndpoint("pod-0")
		req := newMultiPromptReq("req-already-canceled")
		err = p.Produce(ctx, req, []fwksched.Endpoint{ep})
		require.ErrorIs(t, err, context.Canceled)
		require.Zero(t, wrapped.matches)
		_, hasAttr := ep.Get(p.dk)
		require.False(t, hasAttr)
		_, err = plugin.ReadPluginStateKey[*SchedulingContextState](p.pluginState, req.RequestID, plugin.StateKey(p.typedName.Name))
		require.Error(t, err)
	})

	t.Run("canceled_during_match", func(t *testing.T) {
		p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, defaultConfig, testHandle())
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(t.Context())
		wrapped := &matchCancelingIndexer{
			indexerInterface: p.indexerInst,
			cancelAfter:      1,
			cancel:           cancel,
		}
		p.indexerInst = wrapped

		ep := newEndpoint("pod-0")
		req := newMultiPromptReq("req-during-match")
		err = p.Produce(ctx, req, []fwksched.Endpoint{ep})
		require.ErrorIs(t, err, context.Canceled)
		require.Equal(t, 1, wrapped.matches, "must stop matching remaining prompts after cancellation")
		_, hasAttr := ep.Get(p.dk)
		require.False(t, hasAttr, "must not write endpoint attributes after cancellation")
		_, err = plugin.ReadPluginStateKey[*SchedulingContextState](p.pluginState, req.RequestID, plugin.StateKey(p.typedName.Name))
		require.Error(t, err, "must not write plugin state after cancellation")
	})

	t.Run("canceled_during_peer_merge", func(t *testing.T) {
		syncOn := true
		cfg := defaultConfig
		cfg.SyncCrossReplicaState = &syncOn
		cfg.AutoTune = false
		cfg.BlockSizeTokens = 64
		cfg.LRUCapacityPerServer = 100
		p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, cfg, testHandleWithSyncer())
		require.NoError(t, err)
		require.False(t, p.peerImportOffPath())

		ctx, cancel := context.WithCancel(t.Context())
		wrapped := &cancelingIndexer{
			indexerInterface: p.indexerInst,
			cancelAfter:      1,
			cancel:           cancel,
		}
		p.indexerInst = wrapped

		ep := newEndpoint("pod-0")
		prompts := [][]uint64{{101, 102}, {201, 202}, {301, 302}}
		peerSet := &attrprefix.PrefixHashSet{Prompts: prompts}
		ep.Put(p.syncHashDK, peerSet)

		req := newMultiPromptReq("req-during-merge")
		err = p.Produce(ctx, req, []fwksched.Endpoint{ep})
		require.ErrorIs(t, err, context.Canceled)
		require.False(t, p.peerMergedDigestMatches(ep.GetMetadata().ID.String(), peerSet.ContentDigest()),
			"cancelled peer merge must not remember the digest")
		_, hasAttr := ep.Get(p.dk)
		require.False(t, hasAttr)
		_, err = plugin.ReadPluginStateKey[*SchedulingContextState](p.pluginState, req.RequestID, plugin.StateKey(p.typedName.Name))
		require.Error(t, err)

		// A later request with a live context imports the remaining prompts cleanly.
		p.indexerInst = wrapped.indexerInterface
		require.NoError(t, p.Produce(t.Context(), newMultiPromptReq("req-retry-merge"), []fwksched.Endpoint{ep}))
		require.True(t, p.peerMergedDigestMatches(ep.GetMetadata().ID.String(), peerSet.ContentDigest()))
		require.Equal(t, len(prompts), peerMergedSize(t, p, ep.GetMetadata().ID.String()))
	})

	t.Run("canceled_during_attribute_publish", func(t *testing.T) {
		p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, defaultConfig, testHandle())
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(t.Context())

		ep0 := &putCancelingEndpoint{Endpoint: newEndpoint("pod-0"), cancel: cancel}
		ep1 := newEndpoint("pod-1")
		req := newMultiPromptReq("req-during-publish")
		err = p.Produce(ctx, req, []fwksched.Endpoint{ep0, ep1})
		require.ErrorIs(t, err, context.Canceled)
		_, hasSecondAttr := ep1.Get(p.dk)
		require.False(t, hasSecondAttr, "must stop writing remaining endpoint attributes after cancellation")
		_, err = plugin.ReadPluginStateKey[*SchedulingContextState](p.pluginState, req.RequestID, plugin.StateKey(p.typedName.Name))
		require.Error(t, err, "must not write plugin state after cancellation")
	})

	t.Run("canceled_before_plugin_state_write", func(t *testing.T) {
		p, err := newDataProducer(t.Context(), ApproxPrefixCachePluginType, defaultConfig, testHandle())
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(t.Context())

		ep := &putCancelingEndpoint{Endpoint: newEndpoint("pod-0"), cancel: cancel}
		req := newMultiPromptReq("req-before-state-write")
		err = p.Produce(ctx, req, []fwksched.Endpoint{ep})
		require.ErrorIs(t, err, context.Canceled)
		_, err = plugin.ReadPluginStateKey[*SchedulingContextState](p.pluginState, req.RequestID, plugin.StateKey(p.typedName.Name))
		require.Error(t, err, "must not write plugin state when context is cancelled before Write")
	})
}
