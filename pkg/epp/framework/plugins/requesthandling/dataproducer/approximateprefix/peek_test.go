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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/prefix"
)

func TestApproxPrefixProducer_PeekPrefixMatch_DoesNotMutateLRU(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	cfg := defaultConfig
	cfg.AutoTune = false
	cfg.BlockSizeTokens = 64
	cfg.LRUCapacityPerServer = 3

	p, err := newDataProducer(ctx, "approx-test", cfg, testHandle())
	require.NoError(t, err)

	pod := server{ServerID: ServerID(k8stypes.NamespacedName{Namespace: "default", Name: "pod-a"}), NumOfGPUBlocks: 3}
	// Add inserts tail-first, so [10, 20] leaves 10 at head and 20 at tail.
	// Adding [30] puts 30 at head -> order (head->tail): 30, 10, 20.
	p.indexerInst.Add([]blockHash{10, 20}, pod)
	p.indexerInst.Add([]blockHash{30}, pod)

	matched, blockSize, ok := p.PeekPrefixMatch([]uint64{10, 20}, "default/pod-a")
	require.True(t, ok)
	assert.Equal(t, 2, matched)
	assert.Equal(t, 64, blockSize)

	// Peeking [10, 20] must not have refreshed 20; adding 40 evicts tail (20).
	p.indexerInst.Add([]blockHash{40}, pod)
	matched, _, ok = p.PeekPrefixMatch([]uint64{10, 20}, "default/pod-a")
	require.True(t, ok)
	assert.Equal(t, 1, matched, "block 20 must remain tail and be evicted after non-promoting peek")
	matched, _, ok = p.PeekPrefixMatch([]uint64{30}, "default/pod-a")
	require.True(t, ok)
	assert.Equal(t, 1, matched)

	// Boundary checks.
	matched, _, ok = p.PeekPrefixMatch(nil, "default/pod-a")
	require.True(t, ok)
	assert.Zero(t, matched)
	matched, _, ok = p.PeekPrefixMatch([]uint64{10}, "")
	require.True(t, ok)
	assert.Zero(t, matched)
	matched, _, ok = p.PeekPrefixMatch([]uint64{10}, "default/unknown")
	require.True(t, ok)
	assert.Zero(t, matched)
}

func TestApproxPrefixProducer_ProducePublishesPromptBlockHashes(t *testing.T) {
	t.Parallel()

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	cfg := defaultConfig
	cfg.AutoTune = false
	cfg.BlockSizeTokens = 64

	p, err := newDataProducer(ctx, "approx-pub", cfg, testHandle())
	require.NoError(t, err)

	tokens := make([]uint32, 128)
	for i := range tokens {
		tokens[i] = uint32(i + 1)
	}
	req := &fwksched.InferenceRequest{
		RequestID:   "req-1",
		TargetModel: "test-model",
		Body: &fwkrequest.InferenceRequestBody{
			TokenizedRequest: &fwkrequest.TokenizedRequest{
				Prompts: []fwkrequest.PromptTokens{{TokenIDs: tokens}},
			},
		},
	}
	ep := fwksched.NewEndpoint(
		&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Namespace: "default", Name: "pod-a"}},
		fwkdl.NewMetrics(),
		fwkdl.NewAttributes(),
	)

	require.NoError(t, p.Produce(ctx, req, []fwksched.Endpoint{ep}))

	got, ok := attrprefix.ReadPromptBlockHashes(req, attrprefix.PromptBlockHashesDataKey.WithNonEmptyProducerName("approx-pub"))
	require.True(t, ok)
	assert.Equal(t, "approx-pub", got.ProducerName)
	assert.Equal(t, 64, got.BlockSizeTokens)
	assert.Len(t, got.Hashes, 2)
}
