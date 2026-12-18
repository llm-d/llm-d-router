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
// chain from any engine block of one BlockStored event.
type anchorNode struct {
	// tokens are the event's tokens, blockSize per engine block. Keep the raw
	// hashes so the dedup filter can check which group holds the pages.
	tokens     []uint32
	blockSize  int
	pageHashes []uint64
	// features are the event's extra features per engine block, cut after the
	// last non-nil entry.
	features []*kvblock.BlockExtraFeatures
	// head is the residual the event chains from: the engine blocks between the
	// last canonical boundary before the event and its first engine block.
	head residual
	// keys are the request keys of the canonical blocks completed by head and tokens.
	keys []kvblock.BlockHash
	// snapshots hold the bounded residual after each large engine block.
	snapshots []residual
	// dependencies records which engine blocks own request keys completed over
	// residuals from earlier engine blocks.
	dependencies []anchorDependency
}

// residual is a run of engine blocks that follows a canonical boundary and
// ends before the next one.
type residual struct {
	// key is the request key of the canonical block ending at the boundary.
	key kvblock.BlockHash
	// tokens, pageHashes and features describe the run's engine blocks.
	tokens     []uint32
	pageHashes []uint64
	features   []*kvblock.BlockExtraFeatures
}

type anchorDependency struct {
	requestKey kvblock.BlockHash
	sourceKeys []kvblock.BlockHash
	ownerKeys  []kvblock.BlockHash
}

type anchorDependencyRef struct {
	sourceKey  kvblock.BlockHash
	requestKey kvblock.BlockHash
}

// headBlocks returns how many of the event's leading engine blocks fall in the
// canonical block that head starts, or 0 when the event does not complete it.
func (n *anchorNode) headBlocks(canonicalBlockSize int) int {
	if len(n.head.tokens) == 0 || len(n.keys) == 0 || n.blockSize <= 0 {
		return 0
	}
	needed := canonicalBlockSize - len(n.head.tokens)
	return min((needed+n.blockSize-1)/n.blockSize, len(n.pageHashes))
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
	if int(r.block) < len(n.snapshots) {
		return n.snapshots[r.block]
	}
	blocks := int(r.block) + 1
	end := blocks * n.blockSize
	span := len(n.head.tokens) + end
	if completed := span / canonicalBlockSize; completed > 0 {
		first := blocks - span%canonicalBlockSize/n.blockSize
		return residual{
			key:        n.keys[completed-1],
			tokens:     slices.Clone(n.tokens[first*n.blockSize : end]),
			pageHashes: slices.Clone(n.pageHashes[first:blocks]),
			features:   trimFeatures(featureRange(n.features, first, blocks)),
		}
	}
	if len(n.head.tokens) == 0 {
		return residual{
			key:        n.head.key,
			tokens:     slices.Clone(n.tokens[:end]),
			pageHashes: slices.Clone(n.pageHashes[:blocks]),
			features:   trimFeatures(featureRange(n.features, 0, blocks)),
		}
	}
	return residual{
		key:        n.head.key,
		tokens:     slices.Concat(n.head.tokens, n.tokens[:end]),
		pageHashes: slices.Concat(n.head.pageHashes, n.pageHashes[:blocks]),
		features: trimFeatures(joinFeatures(n.head.features, len(n.head.pageHashes),
			featureRange(n.features, 0, blocks), blocks)),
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

func cloneResidual(r residual) residual {
	r.tokens = slices.Clone(r.tokens)
	r.pageHashes = slices.Clone(r.pageHashes)
	r.features = cloneFeatures(r.features)
	return r
}

func cloneFeatures(features []*kvblock.BlockExtraFeatures) []*kvblock.BlockExtraFeatures {
	if features == nil {
		return nil
	}
	cloned := make([]*kvblock.BlockExtraFeatures, len(features))
	for i, feature := range features {
		if feature == nil {
			continue
		}
		copy := *feature
		copy.MMHashes = slices.Clone(feature.MMHashes)
		copy.MMOffsets = slices.Clone(feature.MMOffsets)
		copy.MMLengths = slices.Clone(feature.MMLengths)
		cloned[i] = &copy
	}
	return trimFeatures(cloned)
}

// anchorSourceKeys namespaces raw page hashes into engine keys.
func anchorSourceKeys(modelSeed uint64, hashes []uint64) []kvblock.BlockHash {
	keys := make([]kvblock.BlockHash, len(hashes))
	for i, hash := range hashes {
		keys[i] = namespacedEngineKey(modelSeed, hash)
	}
	return keys
}

// podAnchors holds one pod's anchors.
type podAnchors struct {
	entries map[kvblock.BlockHash]anchorRef
	// dependents maps an engine block to the request keys that later stores
	// completed over it. Such a request key is mapped in the index from the
	// later store's engine keys only, so removing the block has to evict it by
	// request key.
	dependents map[kvblock.BlockHash]map[kvblock.BlockHash]map[kvblock.BlockHash]struct{}
	// ownerDependencies provides the reverse links needed to discard stale
	// dependencies when either endpoint is released.
	ownerDependencies map[kvblock.BlockHash]map[anchorDependencyRef]struct{}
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
// keeps its anchor: the same engine hash is the same position on the chain.
// The request key node completes over its head is registered on the head's
// engine blocks.
func (a *partialBlockAnchors) record(
	podIdentifier string, modelSeed uint64, engineKeys []kvblock.BlockHash, node *anchorNode, canonicalBlockSize int,
) {
	a.mu.Lock()
	defer a.mu.Unlock()
	pod := a.pods[podIdentifier]
	if pod == nil {
		pod = &podAnchors{entries: make(map[kvblock.BlockHash]anchorRef, len(engineKeys))}
		a.pods[podIdentifier] = pod
		a.podCount.Add(1)
	}
	for i, key := range engineKeys {
		if _, ok := pod.entries[key]; !ok {
			pod.entries[key] = anchorRef{node: node, block: int32(i)} //#nosec G115 -- bounded by the event's block count
		}
	}
	dependencies := node.dependencies
	if len(dependencies) == 0 && node.headBlocks(canonicalBlockSize) > 0 {
		dependencies = []anchorDependency{{
			requestKey: node.keys[0],
			sourceKeys: anchorSourceKeys(modelSeed, node.head.pageHashes),
			ownerKeys:  engineKeys[:node.headBlocks(canonicalBlockSize)],
		}}
	}
	for _, dependency := range dependencies {
		if pod.dependents == nil {
			pod.dependents = make(map[kvblock.BlockHash]map[kvblock.BlockHash]map[kvblock.BlockHash]struct{})
		}
		for _, source := range dependency.sourceKeys {
			owners := pod.dependents[source]
			var matchingOwners []kvblock.BlockHash
			for _, owner := range dependency.ownerKeys {
				if _, ok := pod.entries[owner]; ok {
					matchingOwners = append(matchingOwners, owner)
				}
			}
			if len(matchingOwners) == 0 {
				continue
			}
			if owners == nil {
				owners = make(map[kvblock.BlockHash]map[kvblock.BlockHash]struct{})
				pod.dependents[source] = owners
			}
			ownerKeys := owners[dependency.requestKey]
			if ownerKeys == nil {
				ownerKeys = make(map[kvblock.BlockHash]struct{})
				owners[dependency.requestKey] = ownerKeys
			}
			for _, owner := range matchingOwners {
				ownerKeys[owner] = struct{}{}
				if pod.ownerDependencies == nil {
					pod.ownerDependencies = make(map[kvblock.BlockHash]map[anchorDependencyRef]struct{})
				}
				refs := pod.ownerDependencies[owner]
				if refs == nil {
					refs = make(map[anchorDependencyRef]struct{})
					pod.ownerDependencies[owner] = refs
				}
				refs[anchorDependencyRef{sourceKey: source, requestKey: dependency.requestKey}] = struct{}{}
			}
		}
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
// when none carries any, and whether any of the keys is anchored.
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
	podIdentifier string, modelSeed uint64, released, evicted []uint64,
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

	for _, hash := range released {
		key := namespacedEngineKey(modelSeed, hash)
		if _, ok := pod.entries[key]; !ok {
			continue
		}
		delete(pod.entries, key)
		pod.forgetOwner(key)
		pod.forgetSource(key)
	}
	if len(pod.entries) == 0 {
		delete(a.pods, podIdentifier)
		a.podCount.Add(-1)
	}
	return dependents
}

// forgetOwner drops every dependency held by an engine block that is released.
func (p *podAnchors) forgetOwner(ownerKey kvblock.BlockHash) {
	for ref := range p.ownerDependencies[ownerKey] {
		p.forgetDependency(ref.sourceKey, ref.requestKey, ownerKey)
	}
	delete(p.ownerDependencies, ownerKey)
}

// forgetSource drops every dependency that requires a released engine block.
func (p *podAnchors) forgetSource(sourceKey kvblock.BlockHash) {
	for requestKey, owners := range p.dependents[sourceKey] {
		for ownerKey := range owners {
			refs := p.ownerDependencies[ownerKey]
			delete(refs, anchorDependencyRef{sourceKey: sourceKey, requestKey: requestKey})
			if len(refs) == 0 {
				delete(p.ownerDependencies, ownerKey)
			}
		}
	}
	delete(p.dependents, sourceKey)
}

func (p *podAnchors) forgetDependency(sourceKey, requestKey, ownerKey kvblock.BlockHash) {
	requestKeys := p.dependents[sourceKey]
	owners := requestKeys[requestKey]
	delete(owners, ownerKey)
	if len(owners) == 0 {
		delete(requestKeys, requestKey)
	}
	if len(requestKeys) == 0 {
		delete(p.dependents, sourceKey)
	}
	delete(p.ownerDependencies[ownerKey], anchorDependencyRef{sourceKey: sourceKey, requestKey: requestKey})
}

func (a *partialBlockAnchors) clear(podIdentifier string) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if _, ok := a.pods[podIdentifier]; ok {
		delete(a.pods, podIdentifier)
		a.podCount.Add(-1)
	}
}
