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

package inflightload

import (
	"context"
	"maps"
	"math"
	"sync"
	"sync/atomic"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixhash"
)

// minKVChunkTokens is the least number of token ids one hash covers. An engine can report a very
// small block, such as the one-token pages SGLang uses by default, and hashing each would cost a
// hash and a map entry per prompt token.
const minKVChunkTokens = 64

func kvBlocksKey(endpointID string) fwkplugin.StateKey {
	return fwkplugin.StateKey(endpointID + "|kv-blocks")
}

// kvBlocksRequest is a request in flight on an endpoint. Its prompt counts in engine tokens: token
// ids a token-producer estimated count by its prompt token scale.
type kvBlocksRequest struct {
	blockSize int64
	// chunkTokens is the engine tokens one hash covers, a whole number of blocks for exact ids.
	chunkTokens int64
	// shared holds, per prompt, the chained hashes of the chunks another request with the same
	// prefix uses too. The engine always computes the last prompt token, so the chunk holding it
	// is not among them.
	shared [][]prefixhash.BlockHash
	// tails is, per prompt, the engine tokens after its shared chunks. Each sequence of the prompt
	// holds them and its output in blocks of its own.
	tails []int64
	// perPrompt is how many sequences the request generates for each prompt.
	perPrompt int64
	// output is the tokens generated so far over all sequences.
	output atomic.Int64
}

// newKVBlocksRequest returns request in blocks of blockSize tokens. recomputed is set when the
// engine computes the whole prompt in blocks of the request's own. A request without a tokenized
// prompt holds its output only.
func newKVBlocksRequest(ctx context.Context, request *fwksched.InferenceRequest, blockSize int, recomputed bool) *kvBlocksRequest {
	size := int64(blockSize)
	chunk := (minKVChunkTokens + size - 1) / size * size
	scale := requestPromptTokenScale(request)
	r := &kvBlocksRequest{blockSize: size, chunkTokens: scalePromptTokens(chunk, scale)}
	hashes, tokens := prefixhash.GetBlockHashesWithPromptTokens(ctx, request, int(chunk), math.MaxInt)
	for i, prompt := range hashes {
		length := int64(tokens[i])
		full := (length - 1) / chunk
		if recomputed {
			full = 0
		}
		r.shared = append(r.shared, prompt[:full])
		r.tails = append(r.tails, scalePromptTokens(length-full*chunk, scale))
	}
	if len(hashes) == 0 {
		r.tails = []int64{0}
	}
	r.perPrompt = min(maxEstimatedChoices, max(1, requestedSequences(request)/int64(len(r.tails))))
	return r
}

// private returns the blocks no other request uses: the tail and the output of each sequence.
// The output is taken to be spread evenly over the sequences.
func (r *kvBlocksRequest) private() int64 {
	sequences := r.perPrompt * int64(len(r.tails))
	output := (r.output.Load() + sequences - 1) / sequences
	var blocks int64
	for _, tail := range r.tails {
		blocks += r.perPrompt * ((tail + output + r.blockSize - 1) / r.blockSize)
	}
	return blocks
}

// kvChunk is a prompt chunk that requests in flight hold.
type kvChunk struct {
	requests int64
	// tokens is the engine tokens of the chunk at the prompt token scale of the request dispatched
	// last. Calibration changes the scale while a prefix stays in use.
	tokens int64
}

// endpointKVBlocks counts the blocks of blockSize tokens the requests in flight on one endpoint
// hold. A chunk several of them share counts once, for as long as one of them is in flight.
type endpointKVBlocks struct {
	blockSize int64
	mu        sync.Mutex
	chunks    map[prefixhash.BlockHash]kvChunk
	// sharedTokens is the tokens of chunks.
	sharedTokens int64
	requests     map[*kvBlocksRequest]struct{}
}

func (b *endpointKVBlocks) add(r *kvBlocksRequest) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.requests[r] = struct{}{}
	for _, prompt := range r.shared {
		for _, hash := range prompt {
			chunk := b.chunks[hash]
			chunk.requests++
			b.sharedTokens += r.chunkTokens - chunk.tokens
			chunk.tokens = r.chunkTokens
			b.chunks[hash] = chunk
		}
	}
}

func (b *endpointKVBlocks) remove(r *kvBlocksRequest) {
	b.mu.Lock()
	defer b.mu.Unlock()
	delete(b.requests, r)
	for _, prompt := range r.shared {
		for _, hash := range prompt {
			chunk := b.chunks[hash]
			if chunk.requests--; chunk.requests > 0 {
				b.chunks[hash] = chunk
				continue
			}
			delete(b.chunks, hash)
			b.sharedTokens -= chunk.tokens
		}
	}
}

func (b *endpointKVBlocks) blocks() int64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	blocks := (b.sharedTokens + b.blockSize - 1) / b.blockSize
	for r := range b.requests {
		blocks += r.private()
	}
	return blocks
}

// kvBlocksEntry is a request's PluginState entry: evicting it, at the end of the stream or by the
// janitor, returns the request's blocks to its endpoint.
type kvBlocksEntry struct {
	endpoint *endpointKVBlocks
	request  *kvBlocksRequest
}

var _ fwkplugin.EvictableStateData = (*kvBlocksEntry)(nil)

func (e *kvBlocksEntry) Clone() fwkplugin.StateData {
	return &kvBlocksEntry{endpoint: e.endpoint, request: e.request}
}

func (e *kvBlocksEntry) OnEvicted(_ string, _ fwkplugin.StateKey) { e.endpoint.remove(e.request) }

// kvBlocksCount names a count: an endpoint and the block size its engine reported.
type kvBlocksCount struct {
	endpointID string
	blockSize  int64
}

// kvBlocksTracker holds an endpointKVBlocks per endpoint and block size. An engine restarted with
// another block size thus starts an empty count, and a request scheduled on the metrics of the
// engine before it, which can be dispatched later, leaves that count alone.
type kvBlocksTracker struct {
	mu     sync.RWMutex
	counts map[kvBlocksCount]*endpointKVBlocks
}

func newKVBlocksTracker() *kvBlocksTracker {
	return &kvBlocksTracker{counts: map[kvBlocksCount]*endpointKVBlocks{}}
}

func (t *kvBlocksTracker) blocks(endpointID string, blockSize int) int64 {
	t.mu.RLock()
	b, ok := t.counts[kvBlocksCount{endpointID: endpointID, blockSize: int64(blockSize)}]
	t.mu.RUnlock()
	if !ok {
		return 0
	}
	return b.blocks()
}

func (t *kvBlocksTracker) delete(endpointID string) {
	t.mu.Lock()
	defer t.mu.Unlock()
	maps.DeleteFunc(t.counts, func(c kvBlocksCount, _ *endpointKVBlocks) bool { return c.endpointID == endpointID })
}

func (t *kvBlocksTracker) add(endpointID string, r *kvBlocksRequest) *kvBlocksEntry {
	count := kvBlocksCount{endpointID: endpointID, blockSize: r.blockSize}
	t.mu.Lock()
	b, ok := t.counts[count]
	if !ok {
		b = &endpointKVBlocks{blockSize: r.blockSize, chunks: map[prefixhash.BlockHash]kvChunk{}, requests: map[*kvBlocksRequest]struct{}{}}
		t.counts[count] = b
	}
	t.mu.Unlock()
	b.add(r)
	return &kvBlocksEntry{endpoint: b, request: r}
}
