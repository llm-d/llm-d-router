/*
Copyright 2025 The llm-d Authors.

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

package kvcache

import "strings"

// GPUTier is the tier name of blocks resident in GPU memory. KV events that
// carry no medium are indexed under it.
const GPUTier = "gpu"

// CPUTier is the tier name of blocks resident in host CPU memory.
const CPUTier = "cpu"

// NodeCPUTier identifies a CPU pool shared by endpoints on one node.
// p2psource serves pulls from an endpoint's private CPUTier prefix.
const NodeCPUTier = "node_cpu"

type KVCacheBackendConfig struct {
	// Name is the identifier for this medium (e.g., "gpu", "cpu", "disk")
	Name string `json:"name"`
	// Weight is the scoring weight for blocks stored on this medium
	Weight float64 `json:"weight"`
	// TailOnly scores this medium's blocks only at positions past the
	// longest chain, from the first block, that any candidate pod holds in
	// a configured medium without TailOnly or speculatively. Set it on media
	// that are slower to load from than memory, such as storage, so they
	// steer requests no pod holds in memory without drawing requests away
	// from pods that do.
	TailOnly bool `json:"tailOnly,omitempty"`
}

// DefaultKVCacheBackendConfig returns the default backend weights, tunable
// via IndexerConfig.BackendConfigs.
func DefaultKVCacheBackendConfig() []*KVCacheBackendConfig {
	return []*KVCacheBackendConfig{
		{Name: GPUTier, Weight: 1.0},
		{Name: CPUTier, Weight: 0.8},
		{Name: NodeCPUTier, Weight: 0.8},
		// SGLang reports blocks in its host-memory (HiCache) tier as CPU_PINNED.
		{Name: "cpu_pinned", Weight: 0.8},
		{Name: "storage", Weight: 0.6},
		{Name: "shared_storage", Weight: 0.4},
		{Name: "object_store", Weight: 0.2},
		// SGLang's DISK and EXTERNAL storage media. SGLang reports every
		// HiCache storage backend's blocks as EXTERNAL.
		{Name: "disk", Weight: 0.6},
		{Name: "external", Weight: 0.4},
	}
}

// tierScoring is the matcher's per-tier configuration.
type tierScoring struct {
	// weights maps each configured device tier to its scoring weight.
	weights map[string]float64
	// tailOnly holds the configured tiers with TailOnly set.
	tailOnly map[string]bool
}

// weight returns the scoring weight of a device tier and whether the tier is
// primary. known is false for a tier that is neither configured nor
// SpeculativeTier, which has a default weight.
func (ts tierScoring) weight(tier string) (w float64, primary, known bool) {
	if configured, ok := ts.weights[tier]; ok {
		return configured, !ts.tailOnly[tier], true
	}
	if tier == SpeculativeTier {
		return speculativeTierWeight, true, true
	}
	return unknownTierWeight, false, false
}

// tierScoringFromBackends resolves each configured backend's device tier.
func tierScoringFromBackends(backends []*KVCacheBackendConfig) tierScoring {
	ts := tierScoring{weights: make(map[string]float64, len(backends))}
	for _, medium := range backends {
		tier := strings.ToLower(medium.Name)
		ts.weights[tier] = medium.Weight
		if medium.TailOnly {
			if ts.tailOnly == nil {
				ts.tailOnly = map[string]bool{}
			}
			ts.tailOnly[tier] = true
		}
	}
	return ts
}
