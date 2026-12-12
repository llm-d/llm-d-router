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
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/stretchr/testify/assert"
)

func TestMetricsClone(t *testing.T) {
	m := &Metrics{
		ActiveModels:            map[string]int{"modelA": 1},
		WaitingModels:           map[string]int{"modelB": 2},
		MaxActiveModels:         5,
		RunningRequestsSize:     3,
		WaitingQueueSize:        7,
		KVCacheUsagePercent:     42.5,
		KvCacheMaxTokenCapacity: 2048,
		CacheBlockSize:          64,
		CacheEffectiveBlockSize: 256,
		CachePrefixMatchUnit:    32,
		CacheNumBlocks:          1000,
		UpdateTime:              time.Now(),
	}

	clone := m.Clone()
	if diff := cmp.Diff(m, clone); diff != "" {
		t.Errorf("Unexpected output (-want +got): %v", diff)
	}

	// ensure maps are cloned and not sharing pointers
	clone.ActiveModels["modelA"] = 42
	assert.Equal(t, 1, m.ActiveModels["modelA"], "mutating clone should not affect original")
	clone.WaitingModels["modelB"] = 99
	assert.Equal(t, 2, m.WaitingModels["modelB"], "mutating clone should not affect original")
}

func TestMetricsCloneOfNil(t *testing.T) {
	var m *Metrics
	assert.Nil(t, m.Clone())
}

func TestMetricsToString(t *testing.T) {
	m := NewMetrics()
	assert.NotEmpty(t, m.String())

	var none *Metrics
	assert.Equal(t, "", none.String())
}

func TestMetricsUpdated(t *testing.T) {
	var none *Metrics
	assert.False(t, none.Updated())
	assert.False(t, NewMetrics().Updated())

	m := NewMetrics()
	m.UpdateTime = time.Now()
	assert.True(t, m.Updated())
}

func TestMetricsEffectiveCacheBlockSize(t *testing.T) {
	tests := []struct {
		name    string
		metrics *Metrics
		want    int
	}{
		{name: "nil_metrics", metrics: nil, want: 0},
		{name: "neither_set", metrics: &Metrics{}, want: 0},
		{name: "block_size_only", metrics: &Metrics{CacheBlockSize: 64}, want: 64},
		{name: "effective_overrides_block_size", metrics: &Metrics{CacheBlockSize: 64, CacheEffectiveBlockSize: 256}, want: 256},
		{name: "effective_only", metrics: &Metrics{CacheEffectiveBlockSize: 128}, want: 128},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, tc.metrics.EffectiveCacheBlockSize())
		})
	}
}
