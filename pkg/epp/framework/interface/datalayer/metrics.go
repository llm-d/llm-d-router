/*
Copyright 2025 The Kubernetes Authors.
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

package datalayer

import (
	"fmt"
	"maps"
	"time"
)

// Metrics holds the latest metrics snapshot scraped from a pod.
type Metrics struct {
	// ActiveModels holds only adapters that have at least one running or queued request.
	ActiveModels map[string]int
	// WaitingModels is intended to track adapters with only queued requests,
	// but current vLLM populates it with the same adapters as in ActiveModels.
	// Not useful until vLLM replaces it with a residency signal.
	WaitingModels map[string]int
	// MaxActiveModels is the maximum number of adapters the model server can load (max_lora).
	// It is 0 until the model server has reported it.
	MaxActiveModels     int
	RunningRequestsSize int
	WaitingQueueSize    int
	KVCacheUsagePercent float64
	// KvCacheMaxTokenCapacity is the KV cache capacity in tokens that the model
	// server reports for its offload-extended cache, for example SGLang's
	// HiCache host pool or vLLM's CPU offload tier. It is 0 until the model
	// server has reported it; servers without an offload tier never do.
	KvCacheMaxTokenCapacity int
	// KvCacheOffloadDetected is true when the model server reports that it has
	// offloaded KV cache, whether or not it also reports the offload tier's
	// capacity in KvCacheMaxTokenCapacity.
	KvCacheOffloadDetected  bool
	CacheBlockSize          int
	CacheEffectiveBlockSize int
	CachePrefixMatchUnit    int
	// Number of GPU blocks in the model server for KV Cache.
	CacheNumBlocks int

	// UpdateTime records the last time when the metrics were updated.
	// The zero value means no scrape has written this snapshot.
	UpdateTime time.Time

	// ScalarSamples records when each scalar metric was last observed. Read it
	// through ScalarSample and CustomScalarSample. Nil means no sample.
	ScalarSamples *ScalarSamples
}

// EffectiveCacheBlockSize returns the engine's effective KV block size in
// tokens, preferring CacheEffectiveBlockSize over CacheBlockSize.
func (m *Metrics) EffectiveCacheBlockSize() int {
	if m == nil {
		return 0
	}
	if m.CacheEffectiveBlockSize > 0 {
		return m.CacheEffectiveBlockSize
	}
	return m.CacheBlockSize
}

// Updated reports whether a scrape has written this snapshot.
func (m *Metrics) Updated() bool {
	return m != nil && !m.UpdateTime.IsZero()
}

// NewMetrics initializes a new empty Metrics object.
func NewMetrics() *Metrics {
	return &Metrics{
		ActiveModels:  make(map[string]int),
		WaitingModels: make(map[string]int),
	}
}

// String returns a string with all Metric information
func (m *Metrics) String() string {
	if m == nil {
		return ""
	}
	return fmt.Sprintf("%+v", *m)
}

// Clone creates a copy of Metrics and returns its pointer.
// Clone returns nil if the object being cloned is nil.
func (m *Metrics) Clone() *Metrics {
	if m == nil {
		return nil
	}
	activeModels := make(map[string]int, len(m.ActiveModels))
	maps.Copy(activeModels, m.ActiveModels)
	waitingModels := make(map[string]int, len(m.WaitingModels))
	maps.Copy(waitingModels, m.WaitingModels)
	return &Metrics{
		ActiveModels:            activeModels,
		WaitingModels:           waitingModels,
		MaxActiveModels:         m.MaxActiveModels,
		RunningRequestsSize:     m.RunningRequestsSize,
		WaitingQueueSize:        m.WaitingQueueSize,
		KVCacheUsagePercent:     m.KVCacheUsagePercent,
		KvCacheMaxTokenCapacity: m.KvCacheMaxTokenCapacity,
		KvCacheOffloadDetected:  m.KvCacheOffloadDetected,
		CacheBlockSize:          m.CacheBlockSize,
		CacheEffectiveBlockSize: m.CacheEffectiveBlockSize,
		CachePrefixMatchUnit:    m.CachePrefixMatchUnit,
		CacheNumBlocks:          m.CacheNumBlocks,
		UpdateTime:              m.UpdateTime,
		ScalarSamples:           m.ScalarSamples,
	}
}
