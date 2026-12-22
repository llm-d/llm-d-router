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
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

// PrefixPeekerResolver maps an opaque producer name to its PrefixCachePeeker.
type PrefixPeekerResolver func(producerName string) attrprefix.PrefixCachePeeker

// EndpointResidencyEstimate holds the estimated KV cache tokens held by a
// session on one endpoint.
type EndpointResidencyEstimate struct {
	EndpointID       string
	MatchedBlocks    int
	BlockSizeTokens  int
	ResidentTokens   int64
	FromPrefixPeeker bool
}

// EstimateSessionEndpointResidency joins a session's opaque PromptBlockHashes
// against the issuing prefix producer via resolve, falling back to
// ContextTokens when the producer or hashes are unavailable on the session's
// bound endpoint.
func EstimateSessionEndpointResidency(state SessionState, endpointID string, resolve PrefixPeekerResolver) EndpointResidencyEstimate {
	est := EndpointResidencyEstimate{EndpointID: endpointID}
	if endpointID == "" {
		return est
	}
	if resolve != nil && state.PromptBlockHashes.ProducerName != "" && len(state.PromptBlockHashes.Hashes) > 0 {
		if peeker := resolve(state.PromptBlockHashes.ProducerName); peeker != nil {
			if matched, blockSize, ok := peeker.PeekPrefixMatch(state.PromptBlockHashes.Hashes, endpointID); ok {
				if blockSize <= 0 {
					blockSize = state.PromptBlockHashes.BlockSizeTokens
				}
				matched = max(0, min(matched, len(state.PromptBlockHashes.Hashes)))
				est.MatchedBlocks = matched
				est.BlockSizeTokens = blockSize
				est.FromPrefixPeeker = true
				if matched > 0 && blockSize > 0 {
					est.ResidentTokens = int64(matched) * int64(blockSize)
					if state.LastCompletionEndpoint == endpointID {
						est.ResidentTokens += max(state.LastCompletionTokens, 0)
					}
				}
				if state.Endpoint == endpointID {
					est.ResidentTokens += state.siblingThreadTokens()
				}
				return est
			}
		}
	}
	// Fallback when no prefix producer, no block hashes, or an unsupported KV
	// index backend is used: credit ContextTokens only on the bound endpoint.
	if state.Endpoint == endpointID {
		est.ResidentTokens = state.ContextTokens
	}
	return est
}

// DeduplicatedEndpointTokens computes the total KV tokens resident on
// endpointID across sessions without double-counting shared prefix blocks.
// Sessions whose issuing producer is absent or unsupported fall back to their
// ContextTokens when bound to endpointID.
func DeduplicatedEndpointTokens(sessions []SessionState, endpointID string, resolve PrefixPeekerResolver) int64 {
	if endpointID == "" || len(sessions) == 0 {
		return 0
	}
	type blockKey struct {
		producer string
		hash     uint64
	}
	seenBlocks := make(map[blockKey]struct{})
	var total int64
	for i := range sessions {
		s := &sessions[i]
		var peeker attrprefix.PrefixCachePeeker
		if resolve != nil && s.PromptBlockHashes.ProducerName != "" && len(s.PromptBlockHashes.Hashes) > 0 {
			peeker = resolve(s.PromptBlockHashes.ProducerName)
		}
		if peeker != nil {
			matched, blockSize, ok := peeker.PeekPrefixMatch(s.PromptBlockHashes.Hashes, endpointID)
			if ok {
				if blockSize <= 0 {
					blockSize = s.PromptBlockHashes.BlockSizeTokens
				}
				matched = max(0, min(matched, len(s.PromptBlockHashes.Hashes)))
				if s.Endpoint == endpointID {
					total += s.siblingThreadTokens()
				}
				if matched <= 0 || blockSize <= 0 {
					continue
				}
				newBlocks := 0
				for _, h := range s.PromptBlockHashes.Hashes[:matched] {
					k := blockKey{producer: s.PromptBlockHashes.ProducerName, hash: h}
					if _, exists := seenBlocks[k]; !exists {
						seenBlocks[k] = struct{}{}
						newBlocks++
					}
				}
				total += int64(newBlocks) * int64(blockSize)
				if s.LastCompletionEndpoint == endpointID {
					total += max(s.LastCompletionTokens, 0)
				}
				continue
			}
		}
		if s.Endpoint == endpointID {
			total += s.ContextTokens
		}
	}
	return total
}
