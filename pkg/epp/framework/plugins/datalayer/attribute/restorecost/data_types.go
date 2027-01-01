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

// Package restorecost declares the RestoreCost attribute: the time an endpoint
// takes to bring offloaded KV cache back into GPU memory, measured from the
// engine's transfer counters.
package restorecost

import (
	"maps"
	"time"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

// RestoreCostExtractorType is the plugin type of the KV restore cost extractor.
const RestoreCostExtractorType = "kv-restore-cost-extractor"

// RestoreCostDataKey identifies the RestoreCost attribute stored on each endpoint.
var RestoreCostDataKey = plugin.NewDataKey("KVRestoreCost", RestoreCostExtractorType)

// RestoreCost is an endpoint's measured cost of restoring offloaded KV cache.
type RestoreCost struct {
	// BytesPerToken is the size of one token's KV in CPU memory, for all GPU
	// workers of the engine. It is zero while the engine does not report it.
	BytesPerToken float64
	// Tiers holds the loads from CPU memory into GPU memory under
	// kvcache.CPUTier, and the reads from each secondary tier into CPU memory
	// under the engine's tier label, such as "1:fs".
	Tiers map[string]TierTransfer
}

// TierTransfer averages one tier's finished transfers.
type TierTransfer struct {
	// Bytes and Seconds are the engine's cumulative counters at UpdatedAt, the
	// last scrape that added transfers to the average.
	Bytes     float64
	Seconds   float64
	UpdatedAt time.Time
	// WeightedBytes and WeightedSeconds sum the transfers, each weighted by its
	// age at UpdatedAt. WeightedBytes is the amount of data behind the average.
	WeightedBytes   float64
	WeightedSeconds float64
}

// SecondsPerByte returns the average transfer time per byte, and false until a
// transfer has been counted. For kvcache.CPUTier it is the speed of one GPU
// worker's copy, because the engine adds up the seconds of all workers.
func (t TierTransfer) SecondsPerByte() (float64, bool) {
	if t.WeightedBytes <= 0 {
		return 0, false
	}
	return t.WeightedSeconds / t.WeightedBytes, true
}

// SecondsPerToken returns the time to bring one token of KV from tier into GPU
// memory, and false when a part of it has not been measured. A hit in a
// secondary tier is read into CPU memory and then loaded.
//
// shards is the number of GPU workers that load a part of each token at the
// same time: the tensor-parallel size times the pipeline-parallel size, or 1
// when the workers share one copy in CPU memory, as vLLM's do for MLA models on
// one host. The engine's metrics do not report it.
func (r *RestoreCost) SecondsPerToken(tier string, shards int) (float64, bool) {
	if r == nil || r.BytesPerToken <= 0 || shards < 1 {
		return 0, false
	}
	load, ok := r.Tiers[kvcache.CPUTier].SecondsPerByte()
	if !ok {
		return 0, false
	}
	perByte := load / float64(shards)
	if tier != kvcache.CPUTier {
		read, ok := r.Tiers[tier].SecondsPerByte()
		if !ok {
			return 0, false
		}
		perByte += read
	}
	return perByte * r.BytesPerToken, true
}

// Clone returns an independent copy of the RestoreCost.
func (r *RestoreCost) Clone() fwkdl.Cloneable {
	if r == nil {
		return nil
	}
	cp := *r
	cp.Tiers = maps.Clone(r.Tiers)
	return &cp
}
