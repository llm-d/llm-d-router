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

package preciseprefixcache

import (
	"context"
	"slices"
	"sync"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixmetrics"
)

type endpointBlockSizeObservation struct {
	effective int
	raw       int
	reported  int
}

// blockSizeTracker tracks per-endpoint effective KV block sizes reported in
// endpoint metrics, drives auto derivation when blockSizeTokens is unset/auto,
// and emits once-per-endpoint warnings and mismatch counts when blockSizeTokens
// is smaller than an endpoint's event block size.
type blockSizeTracker struct {
	mu                  sync.RWMutex
	auto                bool
	activeBlockSize     int
	endpoints           map[string]endpointBlockSizeObservation
	warnedBelowEngine   map[string]int
	warnedHeterogeneous bool
	mismatchCount       int
}

func newBlockSizeTracker(auto bool, initialBlockSize int) *blockSizeTracker {
	return &blockSizeTracker{
		auto:              auto,
		activeBlockSize:   initialBlockSize,
		endpoints:         make(map[string]endpointBlockSizeObservation),
		warnedBelowEngine: make(map[string]int),
	}
}

func (p *Producer) currentBlockSize() int {
	return int(p.blockSizeTokens.Load())
}

// reconcileEndpointBlockSizes observes each candidate endpoint's reported
// effective KV block size. On the steady-state hot path where no endpoint has
// changed its reported block size, it only takes an RLock with zero allocations.
func (p *Producer) reconcileEndpointBlockSizes(ctx context.Context, endpoints []scheduling.Endpoint) {
	t := p.blockSizeTracker
	if t == nil || len(endpoints) == 0 {
		return
	}

	changed := false
	t.mu.RLock()
	for _, ep := range endpoints {
		md := ep.GetMetadata()
		if md == nil {
			continue
		}
		m := ep.GetMetrics()
		eff := m.EffectiveCacheBlockSize()
		if eff <= 0 {
			continue
		}
		podID := p.indexPodIdentifier(md)
		prev, ok := t.endpoints[podID]
		if !ok || prev.effective != eff || prev.raw != m.CacheBlockSize || prev.reported != m.CacheEffectiveBlockSize {
			changed = true
			break
		}
	}
	t.mu.RUnlock()
	if !changed {
		return
	}

	t.mu.Lock()
	defer t.mu.Unlock()
	for _, ep := range endpoints {
		md := ep.GetMetadata()
		if md == nil {
			continue
		}
		m := ep.GetMetrics()
		eff := m.EffectiveCacheBlockSize()
		if eff <= 0 {
			continue
		}
		podID := p.indexPodIdentifier(md)
		t.endpoints[podID] = endpointBlockSizeObservation{
			effective: eff,
			raw:       m.CacheBlockSize,
			reported:  m.CacheEffectiveBlockSize,
		}
	}
	p.evaluateBlockSizeLocked(ctx)
}

func (p *Producer) observeEndpointBlockSize(ctx context.Context, podID string, m *fwkdl.Metrics) {
	t := p.blockSizeTracker
	if t == nil || podID == "" {
		return
	}
	eff := m.EffectiveCacheBlockSize()
	if eff <= 0 {
		return
	}
	obs := endpointBlockSizeObservation{
		effective: eff,
		raw:       m.CacheBlockSize,
		reported:  m.CacheEffectiveBlockSize,
	}

	t.mu.Lock()
	defer t.mu.Unlock()
	if prev, ok := t.endpoints[podID]; ok && prev == obs {
		return
	}
	t.endpoints[podID] = obs
	p.evaluateBlockSizeLocked(ctx)
}

func (p *Producer) removeEndpointBlockSize(ctx context.Context, podID string) {
	t := p.blockSizeTracker
	if t == nil || podID == "" {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if _, ok := t.endpoints[podID]; !ok {
		return
	}
	delete(t.endpoints, podID)
	delete(t.warnedBelowEngine, podID)
	p.evaluateBlockSizeLocked(ctx)
}

func (p *Producer) evaluateBlockSizeLocked(ctx context.Context) {
	t := p.blockSizeTracker
	var minSize, maxSize int
	for _, obs := range t.endpoints {
		if minSize == 0 || obs.effective < minSize {
			minSize = obs.effective
		}
		if obs.effective > maxSize {
			maxSize = obs.effective
		}
	}

	logger := log.FromContext(ctx).WithName(p.typedName.String())

	if minSize > 0 && minSize != maxSize {
		if !t.warnedHeterogeneous {
			t.warnedHeterogeneous = true
			logger.Info("WARNING: endpoints report different effective KV block sizes; keeping current blockSizeTokens",
				"blockSizeTokens", t.activeBlockSize,
				"observedBlockSizes", distinctObservedBlockSizes(t.endpoints),
			)
		}
	} else {
		t.warnedHeterogeneous = false
		if t.auto && minSize > 0 && minSize != t.activeBlockSize {
			prev := t.activeBlockSize
			if p.applyDerivedBlockSizeLocked(ctx, minSize) {
				t.activeBlockSize = minSize
				logger.Info("Derived blockSizeTokens from endpoint metrics",
					"blockSizeTokens", minSize,
					"previousBlockSizeTokens", prev,
				)
			}
		}
	}

	mismatch := 0
	for podID, obs := range t.endpoints {
		if t.activeBlockSize < obs.effective {
			mismatch++
			if t.warnedBelowEngine[podID] != obs.effective {
				t.warnedBelowEngine[podID] = obs.effective
				logger.Info("WARNING: blockSizeTokens is below endpoint effective KV block size; index will use 1:many block mapping",
					"endpoint", podID,
					"blockSizeTokens", t.activeBlockSize,
					"engineBlockSize", obs.effective,
					"cacheBlockSize", obs.raw,
					"effectiveAttentionBlockSize", obs.reported,
				)
			}
		} else {
			delete(t.warnedBelowEngine, podID)
		}
	}

	if mismatch != t.mismatchCount {
		t.mismatchCount = mismatch
		prefixmetrics.SetBlockSizeMismatchEndpoints(p.typedName.Name, p.typedName.Type, mismatch)
	}
}

func (p *Producer) applyDerivedBlockSizeLocked(ctx context.Context, newSize int) bool {
	if p.tokenProcessor != nil {
		if err := p.tokenProcessor.SetBlockSize(newSize); err != nil {
			return false
		}
	}
	p.blockSizeTokens.Store(int64(newSize))

	// Clear any index entries hashed under the prior block size so lookups do
	// not mix keys from two geometries.
	for podID := range p.blockSizeTracker.endpoints {
		if p.ownedPool != nil {
			p.ownedPool.ResetPod(podID)
		} else if p.kvCacheIndexer != nil {
			if idx := p.kvCacheIndexer.KVBlockIndex(); idx != nil {
				if err := idx.Clear(ctx, podID); err != nil {
					log.FromContext(ctx).V(logging.DEBUG).Error(err, "Failed to clear pod from index", "podIdentifier", podID)
				}
			}
		}
	}
	return true
}

func distinctObservedBlockSizes(endpoints map[string]endpointBlockSizeObservation) []int {
	seen := make(map[int]struct{}, len(endpoints))
	out := make([]int, 0, len(endpoints))
	for _, obs := range endpoints {
		if _, ok := seen[obs.effective]; ok {
			continue
		}
		seen[obs.effective] = struct{}{}
		out = append(out, obs.effective)
	}
	slices.Sort(out)
	return out
}
