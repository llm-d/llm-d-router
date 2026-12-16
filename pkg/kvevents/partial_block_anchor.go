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

package kvevents

import (
	"slices"
	"sync"
	"sync/atomic"

	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// anchorNode holds what a later store needs to continue the canonical hash
// chain from any engine block of one BlockStored event whose engine blocks are
// smaller than the canonical block.
type anchorNode struct {
	// tokens are the event's tokens, blockSize per engine block, and engineKeys
	// its engine keys.
	tokens     []uint32
	blockSize  int
	engineKeys []kvblock.BlockHash
	// features are the event's extra features per engine block, cut after the
	// last non-nil entry.
	features []*kvblock.BlockExtraFeatures
	// head is the residual the event chains from: the engine blocks between the
	// last canonical boundary before the event and its first engine block.
	head residual
	// keys are the request keys of the canonical blocks completed by head and tokens.
	keys []kvblock.BlockHash
	// mapped marks the anchor of a store that was indexed under the request
	// keys the index maps its engine keys to. The extra features of its blocks
	// are unknown, not empty.
	mapped bool
	// tail is the request key the index mapped the engine blocks after the
	// last canonical boundary to when a mapped store was anchored, or
	// EmptyBlockHash when those blocks had no mapping.
	tail kvblock.BlockHash
}

// residual is a run of engine blocks that follows a canonical boundary and
// ends before the next one.
type residual struct {
	// key is the request key of the canonical block ending at the boundary.
	key kvblock.BlockHash
	// tokens, engineKeys and features describe the run's engine blocks.
	tokens     []uint32
	engineKeys []kvblock.BlockHash
	features   []*kvblock.BlockExtraFeatures
	// unverified is set when a mapped store holds part of the run, whose extra
	// features are then unknown. A request key computed over the run yields to
	// the one the index maps the same engine blocks to.
	unverified bool
	// expected is the request key the index mapped the run's engine blocks to
	// when their mapped store was anchored, or EmptyBlockHash if none. It
	// stands in for that mapping once the index has evicted it.
	expected kvblock.BlockHash
}

// headBlocks returns how many of the event's leading engine blocks fall in the
// canonical block that head starts, or 0 when the event does not complete it.
func (n *anchorNode) headBlocks(canonicalBlockSize int) int {
	if len(n.head.tokens) == 0 || len(n.keys) == 0 {
		return 0
	}
	return (canonicalBlockSize - len(n.head.tokens)) / n.blockSize
}

// anchorRef locates one engine block within its event.
type anchorRef struct {
	node  *anchorNode
	block int32
}

// resume returns the residual a store chains from when its parent is the
// referenced engine block. The residual holds copies, so a node keeping it
// does not hold the parent event's arrays.
func (r anchorRef) resume(canonicalBlockSize int) residual {
	n := r.node
	blocks := int(r.block) + 1
	end := blocks * n.blockSize
	span := len(n.head.tokens) + end
	if completed := span / canonicalBlockSize; completed > 0 {
		first := blocks - span%canonicalBlockSize/n.blockSize
		return residual{
			key:        n.keys[completed-1],
			tokens:     slices.Clone(n.tokens[first*n.blockSize : end]),
			engineKeys: slices.Clone(n.engineKeys[first:blocks]),
			features:   trimFeatures(featureRange(n.features, first, blocks)),
			unverified: n.mapped && first < blocks,
			expected:   n.expectedKey(completed),
		}
	}
	if len(n.head.tokens) == 0 {
		return residual{
			key:        n.head.key,
			tokens:     slices.Clone(n.tokens[:end]),
			engineKeys: slices.Clone(n.engineKeys[:blocks]),
			features:   trimFeatures(featureRange(n.features, 0, blocks)),
			unverified: n.mapped,
			expected:   n.expectedKey(0),
		}
	}
	return residual{
		key:        n.head.key,
		tokens:     slices.Concat(n.head.tokens, n.tokens[:end]),
		engineKeys: slices.Concat(n.head.engineKeys, n.engineKeys[:blocks]),
		features: trimFeatures(joinFeatures(n.head.features, len(n.head.engineKeys),
			featureRange(n.features, 0, blocks), blocks)),
		unverified: n.head.unverified || n.mapped,
		expected:   n.expectedKey(0),
	}
}

// expectedKey returns the request key the index mapped canonical block i of a
// mapped node to, counted from the boundary head starts at: one of its keys,
// or tail for the block it leaves incomplete. A node that is not mapped passes
// on what its head expects.
func (n *anchorNode) expectedKey(i int) kvblock.BlockHash {
	switch {
	case !n.mapped:
		return n.head.expected
	case i < len(n.keys):
		return n.keys[i]
	default:
		return n.tail
	}
}

// featureRange returns features[from:to] padded with nil to to-from entries,
// or nil when the range holds no extra features.
func featureRange(features []*kvblock.BlockExtraFeatures, from, to int) []*kvblock.BlockExtraFeatures {
	if from >= len(features) || !slices.ContainsFunc(features[from:min(to, len(features))],
		func(f *kvblock.BlockExtraFeatures) bool { return f != nil }) {
		return nil
	}
	out := make([]*kvblock.BlockExtraFeatures, to-from)
	copy(out, features[from:min(to, len(features))])
	return out
}

// joinFeatures concatenates the extra features of two runs of engine blocks,
// either of which may be nil or shorter than its block count.
func joinFeatures(a []*kvblock.BlockExtraFeatures, aBlocks int,
	b []*kvblock.BlockExtraFeatures, bBlocks int,
) []*kvblock.BlockExtraFeatures {
	if a == nil && b == nil {
		return nil
	}
	out := make([]*kvblock.BlockExtraFeatures, aBlocks+bBlocks)
	copy(out, a)
	copy(out[aBlocks:], b)
	return out
}

// trimFeatures cuts features after its last non-nil entry.
func trimFeatures(features []*kvblock.BlockExtraFeatures) []*kvblock.BlockExtraFeatures {
	for i := len(features) - 1; i >= 0; i-- {
		if features[i] != nil {
			return features[:i+1]
		}
	}
	return nil
}

// podAnchors holds one pod's anchors.
type podAnchors struct {
	entries map[kvblock.BlockHash]anchorRef
	// dependents maps an engine block to the request keys that later stores
	// completed over it. Such a request key is mapped in the index from the
	// later store's engine keys only, so removing the block has to evict it by
	// request key.
	dependents map[kvblock.BlockHash]map[kvblock.BlockHash]struct{}
}

// partialBlockAnchors maps each engine block of a sub-canonical store to its
// position on the canonical hash chain, per pod. An anchor depends only on the
// hash chain, so one entry serves every device tier and KV-cache group holding
// the block. It lives until the dedup filter releases the block's last
// reference in any scope of the pod, or the pod is cleared. An event's tokens
// stay in memory while any of its blocks is anchored.
type partialBlockAnchors struct {
	mu   sync.Mutex
	pods map[string]*podAnchors
	// podCount is len(pods), read without mu so a table with no anchors, as in
	// a pool whose engines use the canonical block size, costs its callers no
	// lock. A pod's events run on one worker, so a caller that reads 0 misses
	// only another pod's first anchor.
	podCount atomic.Int32
}

func newPartialBlockAnchors() *partialBlockAnchors {
	return &partialBlockAnchors{pods: make(map[string]*podAnchors)}
}

func (a *partialBlockAnchors) lookup(podIdentifier string, engineKey kvblock.BlockHash) (anchorRef, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	pod := a.pods[podIdentifier]
	if pod == nil {
		return anchorRef{}, false
	}
	ref, ok := pod.entries[engineKey]
	return ref, ok
}

// record anchors the engine blocks of node. A block that is already anchored
// keeps its anchor: the same engine hash is the same position on the chain. Only
// the anchor of a mapped store gives way, to a store that knows the features.
// The request key node completes over its head is registered on the head's
// engine blocks.
func (a *partialBlockAnchors) record(podIdentifier string, node *anchorNode, canonicalBlockSize int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	pod := a.pods[podIdentifier]
	if pod == nil {
		pod = &podAnchors{entries: make(map[kvblock.BlockHash]anchorRef, len(node.engineKeys))}
		a.pods[podIdentifier] = pod
		a.podCount.Add(1)
	}
	for i, key := range node.engineKeys {
		if ref, ok := pod.entries[key]; !ok || (ref.node.mapped && !node.mapped) {
			pod.entries[key] = anchorRef{node: node, block: int32(i)} //#nosec G115 -- bounded by the event's block count
		}
	}
	if node.headBlocks(canonicalBlockSize) == 0 {
		return
	}
	if pod.dependents == nil {
		pod.dependents = make(map[kvblock.BlockHash]map[kvblock.BlockHash]struct{})
	}
	for _, key := range node.head.engineKeys {
		requestKeys := pod.dependents[key]
		if requestKeys == nil {
			requestKeys = make(map[kvblock.BlockHash]struct{}, 1)
			pod.dependents[key] = requestKeys
		}
		requestKeys[node.keys[0]] = struct{}{}
	}
}

// hasPod reports whether the pod has any anchor.
func (a *partialBlockAnchors) hasPod(podIdentifier string) bool {
	if a.podCount.Load() == 0 {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.pods[podIdentifier] != nil
}

// hasAny reports whether any of engineKeys is anchored.
func (a *partialBlockAnchors) hasAny(podIdentifier string, engineKeys []kvblock.BlockHash) bool {
	if a.podCount.Load() == 0 {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	pod := a.pods[podIdentifier]
	if pod == nil {
		return false
	}
	for _, key := range engineKeys {
		if _, ok := pod.entries[key]; ok {
			return true
		}
	}
	return false
}

// features returns the extra features recorded for each of engineKeys, nil
// when none carries any, and whether any of the keys is anchored. A key
// anchored by a mapped store, whose features are unknown, makes the keys
// count as not anchored.
func (a *partialBlockAnchors) features(
	podIdentifier string, engineKeys []kvblock.BlockHash,
) ([]*kvblock.BlockExtraFeatures, bool) {
	if a.podCount.Load() == 0 {
		return nil, false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	pod := a.pods[podIdentifier]
	if pod == nil {
		return nil, false
	}
	var features []*kvblock.BlockExtraFeatures
	anchored := false
	for i, key := range engineKeys {
		ref, ok := pod.entries[key]
		if !ok {
			continue
		}
		if ref.node.mapped {
			// The features of this block are unknown, so the store has to
			// take the mapped request keys again.
			return nil, false
		}
		anchored = true
		if block := int(ref.block); block < len(ref.node.features) && ref.node.features[block] != nil {
			if features == nil {
				features = make([]*kvblock.BlockExtraFeatures, len(engineKeys))
			}
			features[i] = ref.node.features[block]
		}
	}
	return features, anchored
}

// remove mirrors one BlockRemoved event after the dedup filter. The anchors of
// the hashes in released, which no scope of the pod references any longer, are
// dropped. It returns the request keys that later stores completed over the
// blocks in evicted, which the caller evicts from the index for the event's
// scope.
func (a *partialBlockAnchors) remove(
	podIdentifier string, modelSeed uint64, released, evicted []uint64, canonicalBlockSize int,
) []kvblock.BlockHash {
	a.mu.Lock()
	defer a.mu.Unlock()
	pod := a.pods[podIdentifier]
	if pod == nil {
		return nil
	}

	var dependents []kvblock.BlockHash
	if len(pod.dependents) > 0 {
		seen := make(map[kvblock.BlockHash]struct{})
		for _, hash := range evicted {
			for requestKey := range pod.dependents[namespacedEngineKey(modelSeed, hash)] {
				if _, ok := seen[requestKey]; !ok {
					seen[requestKey] = struct{}{}
					dependents = append(dependents, requestKey)
				}
			}
		}
	}

	// The blocks of one event are released together, so remembering the last
	// node avoids forgetting its head once per block.
	var lastForgotten *anchorNode
	for _, hash := range released {
		key := namespacedEngineKey(modelSeed, hash)
		ref, ok := pod.entries[key]
		if !ok {
			continue
		}
		delete(pod.entries, key)
		delete(pod.dependents, key)
		// The request key this event completed over its head is mapped from its
		// first engine blocks and leaves the index with them.
		if n := ref.node; n != lastForgotten && int(ref.block) < n.headBlocks(canonicalBlockSize) {
			for _, headKey := range n.head.engineKeys {
				pod.forget(headKey, n.keys[0])
			}
			lastForgotten = n
		}
	}
	if len(pod.entries) == 0 {
		delete(a.pods, podIdentifier)
		a.podCount.Add(-1)
	}
	return dependents
}

// forget drops requestKey from the dependents of engineKey.
func (p *podAnchors) forget(engineKey, requestKey kvblock.BlockHash) {
	requestKeys := p.dependents[engineKey]
	delete(requestKeys, requestKey)
	if len(requestKeys) == 0 {
		delete(p.dependents, engineKey)
	}
}

func (a *partialBlockAnchors) clear(podIdentifier string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if _, ok := a.pods[podIdentifier]; ok {
		delete(a.pods, podIdentifier)
		a.podCount.Add(-1)
	}
}
