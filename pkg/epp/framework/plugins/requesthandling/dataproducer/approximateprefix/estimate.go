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

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
	tokenproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
)

// EstimateCachedTokens returns the most tokens of prompt, the rendered prompt of request, that the index places on
// any one of endpoints, counted as Produce counts them. It only reads the index: it records nothing for the request
// and folds in no peer state, so a caller can ask before the request is admitted and before the token producer has
// run. It hashes prompt as Produce hashes the token producer's output for the same request.
//
// The index is optimistic: it records a prompt on the endpoint a request was sent to before the engine computes
// it, and it drops blocks by its own capacity model rather than by the engine's evictions. The estimate is
// therefore an upper bound on what the endpoints hold.
func (p *dataProducer) EstimateCachedTokens(ctx context.Context, request *fwksched.InferenceRequest, prompt *reqcommon.PromptTokens,
	endpoints []fwksched.Endpoint) int {
	if p.indexerInst == nil || request == nil || request.Body == nil || prompt == nil || len(prompt.TokenIDs) == 0 || len(endpoints) == 0 {
		return 0
	}
	hashed := &fwksched.InferenceRequest{
		TargetModel: request.TargetModel,
		Body: &fwkrequest.InferenceRequestBody{TokenizedRequest: &fwkrequest.TokenizedRequest{
			Prompts:   []fwkrequest.PromptTokens{*prompt},
			CacheSalt: tokenproducer.CacheSaltFromBody(request.Body),
		}},
	}
	blockSize := p.GetBlockSize(endpoints)
	perPromptHashes, perPromptTokens := prefixhash.GetBlockHashesWithPromptTokens(ctx, hashed, blockSize, p.resolveMaxBlocks(blockSize))
	if len(perPromptHashes) == 0 {
		return 0
	}
	var stackCandidates [stackCandidateLimit]ServerID
	var stackCached, stackMatched [stackCandidateLimit]int
	candidates, cached, matched := stackCandidates[:0], stackCached[:0], stackMatched[:0]
	if len(endpoints) > stackCandidateLimit {
		candidates, cached, matched = make([]ServerID, 0, len(endpoints)), make([]int, 0, len(endpoints)), make([]int, 0, len(endpoints))
	}
	for _, ep := range endpoints {
		if ep == nil || ep.GetMetadata() == nil {
			continue
		}
		candidates = append(candidates, ServerID(ep.GetMetadata().ID))
	}
	cached, matched = cached[:len(candidates)], matched[:len(candidates)]
	concrete, isConcrete := p.indexerInst.(*indexer)
	for i, hashes := range perPromptHashes {
		lens := matched
		if isConcrete {
			concrete.matchLongestPrefixInto(hashes, candidates, matched)
		} else {
			lens = p.indexerInst.MatchLongestPrefix(hashes, candidates)
		}
		for j, blocks := range lens {
			if blocks > 0 {
				cached[j] += min(blocks*blockSize, perPromptTokens[i])
			}
		}
	}
	best := 0
	for _, tokens := range cached {
		best = max(best, tokens)
	}
	return best
}
