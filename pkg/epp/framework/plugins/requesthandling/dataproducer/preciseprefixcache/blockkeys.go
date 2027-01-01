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

package preciseprefixcache

import (
	"context"
	"slices"
	"sort"

	"go.opentelemetry.io/otel/attribute"

	"github.com/llm-d/llm-d-router/pkg/kvcache"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"k8s.io/apimachinery/pkg/util/sets"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

// Span attributes for multimodal block matching, emitted by Produce (maximum
// across endpoints) and PreRequest (chosen endpoint) when the request carries
// MM block attribution.
const (
	mmMatchedBlocksKey = attribute.Key("mm.matched_blocks")
	mmTotalBlocksKey   = attribute.Key("mm.total_blocks")
)

// kvCacheIndexer is the subset of kvcache.Indexer that the producer relies on.
type kvCacheIndexer interface {
	ComputeBlockKeysForFormat(ctx context.Context, tokens []uint32, modelName string, extraFeatures []*kvblock.BlockExtraFeatures, format kvblock.CacheFormat) ([]kvblock.BlockHash, error)
	CacheFormat(podID string) kvblock.CacheFormat
	KVBlockIndex() kvblock.Index
	MatchBlockKeys(ctx context.Context, keys []kvblock.BlockHash, podFilter sets.Set[string]) (map[string]kvcache.PodMatch, error)
	MatchBlockKeysWithSharedCPU(ctx context.Context, keys []kvblock.BlockHash, servable int, candidates sets.Set[string], readers map[string]kvcache.SharedCPUReader) (map[string]kvcache.PodMatch, error)
}

// mmPromptContent carries one prompt's multimodal content for match
// attribution: the blocks its features span and the features' token spans.
type mmPromptContent struct {
	blockIndices []int
	features     []fwkrequest.MultiModalFeature
}

// computeBlockKeys hashes the request's TokenizedRequest into per-prompt
// KV-block keys, folding CacheSalt into each prompt's first block. The second
// return value holds one MM content value per returned prompt (nil for
// text-only prompts), aligned positionally with the keys.
//
// The third return value holds, per returned prompt, how many leading keys an
// engine can serve from cache. vLLM caps a prefix hit at prompt_len - 1 tokens
// because it must compute the last prompt token's logits, so a prompt that ends
// on a block boundary never gets its last block from cache; SGLang caps at
// prompt_len - 1 raw tokens before taking the bigram view (see
// servableBlockKeys).
func computeBlockKeys(ctx context.Context, idx kvCacheIndexer,
	request *scheduling.InferenceRequest, format kvblock.CacheFormat,
) ([][]kvblock.BlockHash, []*mmPromptContent, []int, error) {
	if request == nil || request.Body == nil {
		return nil, nil, nil, nil
	}
	tp := request.Body.TokenizedRequest
	if tp == nil || len(tp.Prompts) == 0 {
		return nil, nil, nil, nil
	}

	result := make([][]kvblock.BlockHash, 0, len(tp.Prompts))
	mmContent := make([]*mmPromptContent, 0, len(tp.Prompts))
	servable := make([]int, 0, len(tp.Prompts))
	for _, p := range tp.Prompts {
		if len(p.TokenIDs) == 0 {
			continue
		}
		keys, mm, err := computeBlockKeysForTokens(ctx, idx, p.TokenIDs, p.MultiModalFeatures, tp.CacheSalt, request.TargetModel, format)
		if err != nil {
			return nil, nil, nil, err
		}
		if len(keys) == 0 {
			continue
		}
		result = append(result, keys)
		mmContent = append(mmContent, mm)
		servable = append(servable, servableBlockKeys(len(keys), len(p.TokenIDs), format))
	}
	return result, mmContent, servable, nil
}

// servableBlockKeys returns how many of a prompt's numKeys leading block keys
// an engine can serve from cache. Both engines cap a prefix hit one token short
// of the prompt, so the last prompt token is always recomputed. For plain keys
// that drops the last block only when the prompt is exactly numKeys whole
// blocks. For bigram keys (SGLang with EAGLE) the cap applies to raw tokens
// before the bigram view, so the match covers numTokens-2 bigram positions and
// the last key goes whenever numTokens-1 is a whole number of blocks. vLLM
// lookahead hashing caps the hit at numTokens-1 positions, and a page over
// those positions has its lookahead token inside the prompt, so every bigram
// key is servable.
func servableBlockKeys(numKeys, numTokens int, format kvblock.CacheFormat) int {
	if format.BlockSize <= 0 || numKeys == 0 {
		return numKeys
	}
	if format.Bigram {
		if format.LookaheadHashed {
			return min(numKeys, max(0, numTokens-1)/format.BlockSize)
		}
		return min(numKeys, max(0, numTokens-2)/format.BlockSize)
	}
	if numTokens == numKeys*format.BlockSize {
		return numKeys - 1
	}
	return numKeys
}

// keysAfterTrailingBlockDrop returns how many of matchedKeys leading keys of
// blockSize tokens an engine still serves when it drops the last matched
// engine block of engineBlockSize tokens, as vLLM up to 0.34 does with
// EAGLE/MTP. An engineBlockSize of 0, from an endpoint that reports no block
// size, leaves the match alone.
func keysAfterTrailingBlockDrop(matchedKeys, blockSize, engineBlockSize int) int {
	if engineBlockSize <= 0 || blockSize <= 0 {
		return matchedKeys
	}
	wholeBlocks := matchedKeys * blockSize / engineBlockSize
	keptBlocks := max(0, wholeBlocks-1)
	return keptBlocks * engineBlockSize / blockSize
}

func computeBlockKeysForTokens(ctx context.Context, idx kvCacheIndexer,
	tokens []uint32, mmFeatures []fwkrequest.MultiModalFeature, cacheSalt, model string, format kvblock.CacheFormat,
) ([]kvblock.BlockHash, *mmPromptContent, error) {
	blockSizeTokens := format.BlockSize
	cachedPositions := len(tokens)
	if format.Bigram {
		cachedPositions = max(0, cachedPositions-1)
	}
	var extraFeatures []*kvblock.BlockExtraFeatures
	var mm *mmPromptContent
	if len(mmFeatures) > 0 {
		mmHashes, mmPlaceholders := tokenizer.ConvertMMFeaturesFromUpstream(mmFeatures)
		// vLLM lookahead hashing covers the token after each block, so an item
		// starting at a block boundary taints the block before it too. SGLang
		// bigram pages keep the plain per-block window.
		lookahead := 0
		if format.LookaheadHashed {
			lookahead = 1
		}
		extraFeatures = kvblock.ComputeBlockExtraFeaturesWithLookahead(
			mmHashes, mmPlaceholders, blockSizeTokens, cachedPositions, lookahead)
		if blockIndices := multimodalBlockIndices(mmFeatures, blockSizeTokens, len(tokens)); len(blockIndices) > 0 {
			mm = &mmPromptContent{blockIndices: blockIndices, features: mmFeatures}
		}
		if format.MaskMMTokens {
			tokens = maskLabeledMMTokens(tokens, mmFeatures)
		}
	}
	extraFeatures = setCacheSalt(extraFeatures, cacheSalt, cachedPositions/blockSizeTokens)
	keys, err := idx.ComputeBlockKeysForFormat(ctx, tokens, model, extraFeatures, format)
	return keys, mm, err
}

// hasLabeledMMFeatures reports whether any prompt in request carries a labeled
// multimodal span that MaskMMTokens could rewrite. When false, masked and
// unmasked formats hash identically and can share one group.
func hasLabeledMMFeatures(request *scheduling.InferenceRequest) bool {
	if request == nil || request.Body == nil || request.Body.TokenizedRequest == nil {
		return false
	}
	for _, p := range request.Body.TokenizedRequest.Prompts {
		for _, f := range p.MultiModalFeatures {
			if f.Hash != "" && f.Length > 0 {
				return true
			}
		}
	}
	return false
}

// maskLabeledMMTokens replaces token positions inside labeled multimodal spans
// with kvblock.CanonicalMMToken on a cloned slice, leaving the caller's tokens
// unchanged. Engines that emit content-derived pad sentinels in KV events match
// through this canonical value without affecting engines that emit raw
// placeholder token IDs.
func maskLabeledMMTokens(tokens []uint32, mmFeatures []fwkrequest.MultiModalFeature) []uint32 {
	var masked []uint32
	for _, f := range mmFeatures {
		if f.Hash == "" || f.Length <= 0 || f.Offset >= len(tokens) {
			continue
		}
		start := max(f.Offset, 0)
		end := len(tokens)
		if f.Offset <= len(tokens)-f.Length {
			end = f.Offset + f.Length
		}
		if start >= end {
			continue
		}
		if masked == nil {
			masked = slices.Clone(tokens)
		}
		for i := start; i < end; i++ {
			masked[i] = kvblock.CanonicalMMToken
		}
	}
	if masked != nil {
		return masked
	}
	return tokens
}

// countMMMatchedBlocks counts entries in (sorted) mmBlockIndices that are
// strictly less than matchLen.
func countMMMatchedBlocks(mmBlockIndices []int, matchLen int) int {
	if matchLen <= 0 || len(mmBlockIndices) == 0 {
		return 0
	}
	for i, idx := range mmBlockIndices {
		if idx >= matchLen {
			return i
		}
	}
	return len(mmBlockIndices)
}

// countMMMatchedTokens sums each feature's tokens inside the matched prefix
// [0, matchLen*blockSizeTokens): a feature's overlap with that prefix, clamped
// to its span, so a feature that starts or ends mid-block contributes only the
// tokens it holds.
func countMMMatchedTokens(mmFeatures []fwkrequest.MultiModalFeature, matchLen, blockSizeTokens int) int {
	if matchLen <= 0 || len(mmFeatures) == 0 {
		return 0
	}
	matchedPrefixTokens := matchLen * blockSizeTokens
	total := 0
	for _, f := range mmFeatures {
		if f.Length <= 0 {
			continue
		}
		total += min(f.Length, max(0, matchedPrefixTokens-f.Offset))
	}
	return total
}

// multimodalBlockIndices returns the sorted unique block indices spanned by
// any of the given features, with each span clamped to the prompt's numTokens.
// Offsets and lengths are client-supplied on the gRPC path.
func multimodalBlockIndices(features []fwkrequest.MultiModalFeature, blockSizeTokens, numTokens int) []int {
	if blockSizeTokens <= 0 || len(features) == 0 {
		return nil
	}
	seen := map[int]struct{}{}
	for _, f := range features {
		if f.Length <= 0 || f.Offset < 0 || f.Offset >= numTokens {
			continue
		}
		start := f.Offset / blockSizeTokens
		end := (min(f.Offset+f.Length, numTokens) - 1) / blockSizeTokens
		for i := start; i <= end; i++ {
			seen[i] = struct{}{}
		}
	}
	if len(seen) == 0 {
		return nil
	}
	out := make([]int, 0, len(seen))
	for i := range seen {
		out = append(out, i)
	}
	sort.Ints(out)
	return out
}

// totalMMBlocks counts the request's blocks spanned by any multimodal
// feature, summed across prompts.
func totalMMBlocks(request *scheduling.InferenceRequest, blockSizeTokens int) int {
	if request == nil || request.Body == nil || request.Body.TokenizedRequest == nil {
		return 0
	}
	total := 0
	for _, prompt := range request.Body.TokenizedRequest.Prompts {
		total += len(multimodalBlockIndices(prompt.MultiModalFeatures, blockSizeTokens, len(prompt.TokenIDs)))
	}
	return total
}

// setCacheSalt sets the cache salt on the first block's extra features (see
// kvblock.BlockExtraFeatures.CacheSalt). No-op without a salt or a full first
// block.
func setCacheSalt(extraFeatures []*kvblock.BlockExtraFeatures, salt string, numBlocks int) []*kvblock.BlockExtraFeatures {
	if salt == "" || numBlocks == 0 {
		return extraFeatures
	}
	if extraFeatures == nil {
		extraFeatures = make([]*kvblock.BlockExtraFeatures, numBlocks)
	}
	if extraFeatures[0] == nil {
		extraFeatures[0] = &kvblock.BlockExtraFeatures{}
	}
	extraFeatures[0].CacheSalt = salt
	return extraFeatures
}
