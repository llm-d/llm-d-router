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

package kvcache

import (
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

// NewIndexerForTest constructs an Indexer with injected dependencies and hit
// metrics enabled. Exported only for testing via the export_test.go pattern.
func NewIndexerForTest(tp kvblock.TokenProcessor, idx kvblock.Index, backends []*KVCacheBackendConfig) *Indexer {
	return newIndexer(tp, idx, backends, true)
}

// NewIndexerForTestWithoutMetrics is NewIndexerForTest with hit metrics
// disabled, as a deployment without EnableMetrics runs.
func NewIndexerForTestWithoutMetrics(tp kvblock.TokenProcessor, idx kvblock.Index, backends []*KVCacheBackendConfig) *Indexer {
	return newIndexer(tp, idx, backends, false)
}

// Rotate retires the current hint generation and drops the previous one, as
// Run does once per TTL.
func (s *SpeculativeIndex) Rotate() { s.rotate() }

// NewSampledIndexerForTest is NewIndexerForTest with the matcher's request-key
// sampling modulus set, matching an index configured with the same modulus.
func NewSampledIndexerForTest(tp kvblock.TokenProcessor, idx kvblock.Index, backends []*KVCacheBackendConfig, sampleModulus int) *Indexer {
	k := newIndexer(tp, idx, backends, true)
	k.sampleModulus = sampleModulus
	return k
}
