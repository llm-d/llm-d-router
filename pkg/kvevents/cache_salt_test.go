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

package kvevents_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// TestVLLMCacheSaltMatchesRequestKeys publishes a salted text prompt as vLLM does, the salt as a bare string in
// block 0, and checks that a request with the same salt finds every router block.
func TestVLLMCacheSaltMatchesRequestKeys(t *testing.T) {
	const (
		pod     = "pod-a"
		adapter = "adapter-1"
		salt    = "salt-1"
	)
	tokens := kvcrTokens(128)
	routerBlocks := len(tokens) / kvcrBlockSize
	for _, tt := range []struct {
		name            string
		engineBlockSize int
		loraName        string
	}{
		{name: "engine_blocks_smaller", engineBlockSize: 8},
		{name: "engine_blocks_equal", engineBlockSize: 16},
		{name: "engine_blocks_larger", engineBlockSize: 64},
		{name: "one_engine_block", engineBlockSize: 128},
		{name: "engine_blocks_larger_with_lora", engineBlockSize: 64, loraName: adapter},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := logging.NewTestLoggerIntoContext(context.Background())
			h := newKVCRHarness(t, ctx)
			hashes := make([]uint64, len(tokens)/tt.engineBlockSize)
			extraKeys := make([][]any, len(hashes))
			for i := range hashes {
				hashes[i] = uint64(100 + i) //#nosec G115 -- test data is small
				if tt.loraName != "" {
					extraKeys[i] = []any{tt.loraName}
				}
			}
			extraKeys[0] = append(extraKeys[0], salt)
			event := kvcrBlockStored(hashes, nil, tokens, tt.engineBlockSize, "GPU", "")
			event["extra_keys"] = extraKeys
			model := kvcrModel
			if tt.loraName != "" {
				event["lora_name"] = tt.loraName
				model = tt.loraName
			}
			h.publish(t, ctx, pod, event)

			for _, request := range []struct {
				salt string
				want int
			}{{salt, routerBlocks}, {"salt-2", 0}} {
				features := make([]*kvblock.BlockExtraFeatures, routerBlocks)
				features[0] = &kvblock.BlockExtraFeatures{CacheSalt: request.salt}
				keys, err := h.tp.TokensToKVBlockKeys(kvblock.EmptyBlockHash, tokens, model, features)
				require.NoError(t, err)
				matches, err := h.indexer.MatchBlockKeys(ctx, keys, nil)
				require.NoError(t, err)
				assert.Equal(t, request.want, matches[pod].ConfirmedBlocks, "router blocks found with %s", request.salt)
			}
		})
	}
}
