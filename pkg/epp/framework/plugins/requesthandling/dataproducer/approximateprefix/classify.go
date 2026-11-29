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

package approximateprefix

import (
	"context"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

const (
	cacheClassAttribute = "cache-class"
)

// CacheClass is the pre-admission prefix-cache class of one request, measured
// against this producer's indexer. MatchRatio is matched blocks over hashed
// blocks. Hit is true when MatchRatio reaches hitMatchRatio and MatchedTokens
// reaches minMatchedTokens. MatchedTokens is the longest per-prompt match in
// the pool, summed across prompts and capped at each prompt's token count.
// Ready is false until Produce has recorded a block size on the estimate path.
type CacheClass struct {
	MatchRatio    float64
	Hit           bool
	MatchedBlocks int
	TotalBlocks   int
	MatchedTokens int
	Ready         bool
}

// cacheClassHeader publishes the cache class before flow control. It is not a
// DataProducer and does not consume the token-producer output. The producer
// that owns the indexer does, and a RequestHeaderProcessor is ordered before
// that output exists.
type cacheClassHeader struct {
	producer *dataProducer
	name     string
}

var (
	_ fwkrh.RequestHeaderProcessor = &cacheClassHeader{}
	_ plugin.ProducerPlugin        = &cacheClassHeader{}
)

func (h *cacheClassHeader) TypedName() plugin.TypedName {
	return plugin.TypedName{Type: ApproxPrefixCachePluginType, Name: h.name}
}

func (h *cacheClassHeader) Produces() map[plugin.DataKey]any {
	return map[plugin.DataKey]any{h.producer.classKey: CacheClass{}}
}

// RequestHeader publishes a CacheClass attribute when the consumed
// token-producer is the estimate backend. A non-estimate backend leaves the
// indexer holding real token hashes, which pseudo-token lookups cannot hit,
// so this method publishes nothing in that case.
func (h *cacheClassHeader) RequestHeader(ctx context.Context, request *fwksched.InferenceRequest) error {
	p := h.producer
	if request == nil || !p.estimateTokens.Load() {
		return nil
	}
	blockSize := int(p.lastBlockSize.Load())
	if blockSize <= 0 {
		request.PutAttribute(p.classKey, fwksched.DynamicRequestAttribute{Get: func() any {
			return CacheClass{}
		}})
		return nil
	}
	hashes, promptTokens, err := p.classificationHashes(ctx, request, blockSize)
	if err != nil {
		request.PutAttribute(p.classKey, fwksched.DynamicRequestAttribute{Get: func() any {
			return CacheClass{}
		}})
		return nil
	}
	// Hashes are fixed for this request. The getter re-reads the indexer so a
	// prefix admitted while this request waits is visible at admission.
	request.PutAttribute(p.classKey, fwksched.DynamicRequestAttribute{Get: func() any {
		return p.classFromHashes(hashes, promptTokens, blockSize)
	}})
	return nil
}

// classificationHashes estimates the prompt and hashes it with the block size
// and block cap Produce used. The shadow request carries only the estimate, so
// a TokenizedRequest already attached to the live request is not hashed.
func (p *dataProducer) classificationHashes(ctx context.Context, request *fwksched.InferenceRequest, blockSize int) ([][]blockHash, []int, error) {
	if request == nil || request.Body == nil {
		return nil, nil, nil
	}
	estimated, err := tokenproducer.EstimatePromptTokens(ctx, request.Body)
	if err != nil || estimated == nil {
		return nil, nil, err
	}
	shadow := &fwksched.InferenceRequest{
		RequestID:   request.RequestID,
		TargetModel: request.TargetModel,
		Body:        &fwkrequest.InferenceRequestBody{TokenizedRequest: estimated},
	}
	hashes, tokens := prefixhash.GetBlockHashesWithPromptTokens(ctx, shadow, blockSize, p.resolveMaxBlocks(blockSize))
	return hashes, tokens, nil
}

// classFromHashes takes, per prompt, the longest match any indexed pod holds,
// then sums those matches. A prompt's final block may be partial, so the token
// count is capped at that prompt's length.
func (p *dataProducer) classFromHashes(hashes [][]blockHash, promptTokens []int, blockSize int) CacheClass {
	pods := p.indexerInst.Pods()
	class := CacheClass{Ready: true}
	for i, promptHashes := range hashes {
		class.TotalBlocks += len(promptHashes)
		best := 0
		if len(pods) > 0 {
			for _, n := range p.indexerInst.MatchLongestPrefix(promptHashes, pods) {
				if n > best {
					best = n
				}
			}
		}
		if best > len(promptHashes) {
			best = len(promptHashes)
		}
		tokens := best * blockSize
		if i < len(promptTokens) && promptTokens[i] < tokens {
			tokens = promptTokens[i]
		}
		class.MatchedBlocks += best
		class.MatchedTokens += tokens
	}
	if class.TotalBlocks > 0 {
		class.MatchRatio = float64(class.MatchedBlocks) / float64(class.TotalBlocks)
	}
	class.Hit = class.MatchRatio >= p.hitMatchRatio && class.MatchedTokens >= p.minMatchedTokens
	return class
}

// observeClassification records the block size Produce just used. The estimate
// backend is recorded separately, by recordTokenBackend, at startup.
func (p *dataProducer) observeClassification(blockSize int) {
	if !p.config.Classify || blockSize <= 0 {
		return
	}
	p.lastBlockSize.Store(int64(blockSize))
}
