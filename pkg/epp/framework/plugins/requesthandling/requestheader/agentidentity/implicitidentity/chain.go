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

// Package implicitidentity derives a request's thread identity from its
// content. The agentidentity plugin uses it for requests whose headers name
// neither a session nor a thread.
package implicitidentity

import (
	"context"

	"github.com/cespare/xxhash/v2"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

// maxBlocks bounds the chain length passed to prefixhash. It is high enough
// to never truncate a real prompt; truncation would make long prompts look
// alike.
const maxBlocks = 1 << 20

// requestChain is a request's tokens hashed into one chain of block hashes.
type requestChain struct {
	// hashes holds one hash per block; each covers every block before it.
	hashes []prefixhash.BlockHash
	// blockEnds holds, parallel to hashes, the absolute token position at
	// which each block ends, counted over all prompts.
	blockEnds []int
	// fullBlocks counts the blocks a later request can be matched on: every
	// block except a trailing partial block of the last prompt.
	fullBlocks int
	// tokens is the total number of prompt tokens.
	tokens int
	// flat is the request's tokens in one sequence, in absolute positions
	// that match blockEnds. The tail check compares tokens beyond the last
	// required block at a finer granularity than blocks.
	flat []uint32
}

// getChainHashes hashes the request's tokens into one chain of block
// hashes. A request without tokens yields an empty requestChain.
//
// The first prompt keeps its prefixhash block keys. prefixhash hashes each
// prompt from its own start, so blocks of later prompts are chained onto the
// block before them; otherwise two requests sharing a later prompt would
// share its keys and could be taken for one conversation.
func getChainHashes(ctx context.Context, request *scheduling.InferenceRequest, blockSize int) requestChain {
	perPrompt, promptTokens := prefixhash.GetBlockHashesWithPromptTokens(ctx, request, blockSize, maxBlocks)
	if len(perPrompt) == 0 {
		return requestChain{}
	}
	totalTokens := 0
	total := 0
	for _, prompt := range perPrompt {
		total += len(prompt)
	}
	for _, n := range promptTokens {
		totalTokens += n
	}
	hashes := make([]prefixhash.BlockHash, 0, total)
	blockEnds := make([]int, 0, total)
	// promptStart is the absolute token position at which the current prompt
	// begins. Blocks are aligned to their own prompt's start, and a prompt's
	// last block may be partial, ending at the prompt's end rather than a
	// block boundary, so a block's end position cannot be recovered from its
	// index alone.
	promptStart := 0
	for i, prompt := range perPrompt {
		for j, h := range prompt {
			if i > 0 {
				h = rechainHash(h, hashes[len(hashes)-1])
			}
			hashes = append(hashes, h)
			blockEnds = append(blockEnds, promptStart+min((j+1)*blockSize, promptTokens[i]))
		}
		promptStart += promptTokens[i]
	}
	fullBlocks := len(hashes)
	if promptTokens[len(promptTokens)-1]%blockSize != 0 {
		fullBlocks--
	}
	var flat []uint32
	if ps := request.Body.TokenizedRequest.Prompts; len(ps) == 1 {
		// Read-only alias: no copy for the common single-prompt request.
		flat = ps[0].TokenIDs
	} else {
		flat = make([]uint32, 0, totalTokens)
		for _, p := range ps {
			flat = append(flat, p.TokenIDs...)
		}
	}
	return requestChain{hashes: hashes, blockEnds: blockEnds, fullBlocks: fullBlocks, tokens: totalTokens, flat: flat}
}

// rechainHash chains a block hash onto the previous one, with the same
// serialization prefixhash uses between two blocks of one prompt.
func rechainHash(h, prev prefixhash.BlockHash) prefixhash.BlockHash {
	var buf [16]byte
	prefixhash.PutBlockHash(buf[:8], h)
	prefixhash.PutBlockHash(buf[8:], prev)
	return prefixhash.BlockHash(xxhash.Sum64(buf[:]))
}
