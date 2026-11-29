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
	"math"
	"sync/atomic"

	"sigs.k8s.io/controller-runtime/pkg/log"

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
// reaches minMatchedTokens. PromptTokens is the estimated length of the prompt.
// MatchedTokens is the longest per-prompt match in the pool, summed across
// prompts and capped at each prompt's length. The uncached remainder is
// PromptTokens minus MatchedTokens. Ready is false until Produce has recorded
// a block size on the estimate path.
type CacheClass struct {
	MatchRatio    float64
	Hit           bool
	MatchedBlocks int
	TotalBlocks   int
	MatchedTokens int
	PromptTokens  int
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
	estimator := p.estimator.Load()
	if estimator == nil {
		return nil
	}
	blockSize := int(p.lastBlockSize.Load())
	if blockSize <= 0 {
		class := CacheClass{}
		p.recordClassAdmission(class)
		request.PutAttribute(p.classKey, fwksched.DynamicRequestAttribute{Get: func() any {
			return class
		}})
		return nil
	}
	hashes, promptTokens, err := p.classificationHashes(ctx, estimator, request, blockSize)
	if err != nil {
		class := CacheClass{}
		p.recordClassAdmission(class)
		request.PutAttribute(p.classKey, fwksched.DynamicRequestAttribute{Get: func() any {
			return class
		}})
		return nil
	}
	// Hashes are fixed for this request. The getter re-reads the indexer so a
	// prefix admitted while this request waits is visible at admission, and
	// reuses the last result while the indexer is unchanged. The admission
	// counter records the class at this call.
	version := p.indexerInst.Version()
	class := p.classFromHashes(hashes, promptTokens, blockSize)
	p.recordClassAdmission(class)
	latest := new(atomic.Pointer[classAtVersion])
	latest.Store(&classAtVersion{version: version, class: class})
	request.PutAttribute(p.classKey, fwksched.DynamicRequestAttribute{Get: func() any {
		version := p.indexerInst.Version()
		if cached := latest.Load(); cached.version == version {
			return cached.class
		}
		class := p.classFromHashes(hashes, promptTokens, blockSize)
		latest.Store(&classAtVersion{version: version, class: class})
		return class
	}})
	return nil
}

// classAtVersion is a class computed while the indexer was at version.
type classAtVersion struct {
	version uint64
	class   CacheClass
}

// classificationHashes estimates the prompt as the consumed token-producer
// would and hashes it with the block size and block cap Produce used. Tokens
// past the block cap cannot change those hashes, so they are not packed;
// promptTokens still holds each hashed prompt's full length.
func (p *dataProducer) classificationHashes(ctx context.Context, estimator *tokenproducer.Plugin, request *fwksched.InferenceRequest, blockSize int) ([][]blockHash, []int, error) {
	if request == nil || request.Body == nil {
		return nil, nil, nil
	}
	maxBlocks := p.resolveMaxBlocks(blockSize)
	if maxBlocks <= 0 {
		return nil, nil, nil
	}
	maxTokens := 0
	if maxBlocks <= math.MaxInt/blockSize {
		maxTokens = maxBlocks * blockSize
	}
	estimated, counts, err := estimator.EstimatePrompt(ctx, request, maxTokens)
	if err != nil || estimated == nil {
		return nil, nil, err
	}
	shadow := &fwksched.InferenceRequest{
		RequestID:   request.RequestID,
		TargetModel: request.TargetModel,
		Body:        &fwkrequest.InferenceRequestBody{TokenizedRequest: estimated},
	}
	hashes := prefixhash.GetBlockHashes(ctx, shadow, blockSize, maxBlocks)
	if len(hashes) == 0 {
		return nil, nil, nil
	}
	// Prompts without tokens yield no hashes, so align counts with hashes.
	promptTokens := make([]int, 0, len(hashes))
	for i, prompt := range estimated.Prompts {
		if len(prompt.TokenIDs) > 0 {
			promptTokens = append(promptTokens, counts[i])
		}
	}
	return hashes, promptTokens, nil
}

// resolveEstimator looks up the token-producer this plugin consumes. Its data
// key names the producer, so the lookup is by that name.
func (p *dataProducer) resolveEstimator() {
	if !p.config.Classify || p.handle == nil {
		return
	}
	estimator, err := plugin.PluginByType[*tokenproducer.Plugin](p.handle, tokenproducer.PluginType)
	if err != nil {
		log.FromContext(p.handle.Context()).Error(err, "Cache classification disabled: consumed token-producer not found",
			"plugin", p.typedName.String())
		return
	}
	p.estimator.Store(estimator)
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
		if i < len(promptTokens) {
			class.PromptTokens += promptTokens[i]
		}
	}
	if class.TotalBlocks > 0 {
		class.MatchRatio = float64(class.MatchedBlocks) / float64(class.TotalBlocks)
	}
	class.Hit = class.MatchRatio >= p.hitMatchRatio && class.MatchedTokens >= p.minMatchedTokens
	return class
}

// classPrediction is the selected endpoint's match, kept until the response
// reports usage.
type classPrediction struct {
	matchedTokens int
	promptTokens  int
	class         string
}

// noteClassPrediction stores the selected endpoint's predicted match until the
// response arrives. The class is that endpoint's prediction, so the accuracy
// sample compares the pod that served the request.
func (p *dataProducer) noteClassPrediction(requestID string, matchedTokens, promptTokens int) {
	if !p.config.Classify || !p.estimateTokens.Load() || promptTokens <= 0 {
		return
	}
	fraction := float64(matchedTokens) / float64(promptTokens)
	class := cacheClassMiss
	if fraction >= p.hitMatchRatio && matchedTokens >= p.minMatchedTokens {
		class = cacheClassHit
	}
	p.classPredictions.Store(requestID, classPrediction{
		matchedTokens: matchedTokens,
		promptTokens:  promptTokens,
		class:         class,
	})
}

// observeClassAccuracy records the predicted and engine fractions for one
// finished request. A response without cache usage drops the prediction and
// records nothing.
func (p *dataProducer) observeClassAccuracy(response *fwkrh.Response, requestID string) {
	if !p.config.Classify {
		return
	}
	v, ok := p.classPredictions.LoadAndDelete(requestID)
	if !ok {
		return
	}
	pred := v.(classPrediction)
	if response.Usage.PromptTokenDetails == nil || pred.promptTokens <= 0 {
		return
	}
	predicted := float64(pred.matchedTokens) / float64(pred.promptTokens)
	observed := float64(response.Usage.PromptTokenDetails.CachedTokens) / float64(pred.promptTokens)
	recordClassFractions(p.typedName, pred.class, predicted, observed)
}

// recordClassTurnedAway counts a classified request that left before dispatch.
func (p *dataProducer) recordClassTurnedAway(request *fwksched.InferenceRequest) {
	if !p.config.Classify || request == nil {
		return
	}
	class, ok := fwksched.ReadRequestAttribute[CacheClass](request, p.classKey)
	if !ok {
		return
	}
	recordTurnedAway(p.typedName, class)
}

// observeClassification records the block size Produce just used. The estimate
// backend is recorded separately, by recordTokenBackend, at startup.
func (p *dataProducer) observeClassification(blockSize int) {
	if !p.config.Classify || blockSize <= 0 {
		return
	}
	p.lastBlockSize.Store(int64(blockSize))
}
