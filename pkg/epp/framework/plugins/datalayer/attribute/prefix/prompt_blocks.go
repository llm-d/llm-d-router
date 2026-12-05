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

package prefix

import (
	"slices"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// PromptBlocks describes full input blocks, including cache misses. The final
// partial block has no shareable key and is accounted for separately.
type PromptBlocks struct {
	Keys            []kvblock.BlockHash
	BlockSizeTokens int
	InputTokens     int
	CachedGPUBlocks int
	Reason          string
}

func (p *PrefixCacheMatchInfo) WithPromptBlocks(blocks *PromptBlocks) *PrefixCacheMatchInfo {
	p.promptBlocks = blocks
	return p
}

// PromptBlocks returns immutable request-scoped block identities, if published.
func (p *PrefixCacheMatchInfo) PromptBlocks() *PromptBlocks {
	return p.promptBlocks
}

func (p *PromptBlocks) clone() *PromptBlocks {
	if p == nil {
		return nil
	}
	cp := *p
	cp.Keys = slices.Clone(p.Keys)
	return &cp
}
