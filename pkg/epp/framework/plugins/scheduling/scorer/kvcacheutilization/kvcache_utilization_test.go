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

package kvcacheutilization

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

// scraped returns m as a scrape that reported the scorer's metric.
func scraped(m fwkdl.Metrics) *fwkdl.Metrics {
	m.UpdateTime = time.Now()
	samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", m.UpdateTime, 0)
	samples.Observe(fwkdl.ScalarFieldKVCacheUsagePercent, m.KVCacheUsagePercent)
	m.ScalarSamples = samples.Result()
	return &m
}

// scrapedWithoutMetric returns prev after a later scrape that reported another
// metric but not the scorer's.
func scrapedWithoutMetric(prev *fwkdl.Metrics) *fwkdl.Metrics {
	m := prev.Clone()
	m.UpdateTime = prev.UpdateTime.Add(time.Second)
	samples := fwkdl.NewScalarSampleUpdate(m.ScalarSamples, "vllm", m.UpdateTime, 0)
	samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, 7)
	m.ScalarSamples = samples.Result()
	return m
}

func TestKvCacheUtilizationScorer(t *testing.T) {
	tests := []struct {
		name                   string
		endpoints              []fwksched.Endpoint
		expectedScoresEndpoint map[int]float64 // Map of endpoint index to expected score
	}{
		{
			name: "Different KV cache utilization",
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.8}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.5}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.0}), nil),
			},
			expectedScoresEndpoint: map[int]float64{
				0: 0.2, // Highest KV cache usage (0.8) gets lowest score (1-0.8=0.2)
				1: 0.5, // Medium KV cache usage (0.5) gets medium score (1-0.5=0.5)
				2: 1.0, // No KV cache usage (0.0) gets highest score (1-0=1.0)
			},
		},
		{
			name: "Same KV cache utilization",
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.6}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.6}), nil),
			},
			expectedScoresEndpoint: map[int]float64{
				0: 0.4, // Both get same score (1-0.6=0.4)
				1: 0.4,
			},
		},
		{
			name: "Zero KV cache utilization",
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.0}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.0}), nil),
			},
			expectedScoresEndpoint: map[int]float64{
				0: 1.0, // No KV cache usage gets highest score
				1: 1.0,
			},
		},
		{
			name: "Full KV cache utilization",
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 1.0}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.5}), nil),
			},
			expectedScoresEndpoint: map[int]float64{
				0: 0.0, // Full KV cache (1.0) gets lowest score (1-1=0)
				1: 0.5, // Half KV cache (0.5) gets medium score (1-0.5=0.5)
			},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			scores := NewKVCacheUtilizationScorer().Score(context.Background(), &fwksched.InferenceRequest{}, test.endpoints)

			for i, endpoint := range test.endpoints {
				expectedScore := test.expectedScoresEndpoint[i]
				assert.InDelta(t, expectedScore, scores[endpoint], 0.0001, "Endpoint %d should have score %f", i, expectedScore)
			}
		})
	}
}

func TestKvCacheUtilizationScorerOmitsNeverScraped(t *testing.T) {
	idle := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.1}), nil)
	ghost := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, nil)
	busy := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.8}), nil)
	nilMetrics := fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, nil, nil)

	scores := NewKVCacheUtilizationScorer().Score(context.Background(), &fwksched.InferenceRequest{}, []fwksched.Endpoint{idle, ghost, busy, nilMetrics})

	_, ghostScored := scores[ghost]
	assert.False(t, ghostScored, "never-scraped endpoint should be unscored")
	_, nilScored := scores[nilMetrics]
	assert.False(t, nilScored, "nil metrics should be unscored")
	assert.InDelta(t, 0.9, scores[idle], 1e-9)
	assert.InDelta(t, 0.2, scores[busy], 1e-9)
	assert.Len(t, scores, 2)
}

func TestKVCacheScorerNeedsReportedMetric(t *testing.T) {
	light := scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.25})
	heavy := scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.75})
	// A scrape that reported only another metric: the field keeps its zero value.
	partial := &fwkdl.Metrics{UpdateTime: time.Now()}
	samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", partial.UpdateTime, 0)
	samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, 7)
	partial.ScalarSamples = samples.Result()
	// A scrape with a fresh UpdateTime and no scalar samples at all, such as one
	// that carried only vllm:cache_config_info.
	configOnly := &fwkdl.Metrics{UpdateTime: time.Now()}
	// The metric was reported once, then a later scrape left it out.
	stale := scrapedWithoutMetric(scraped(fwkdl.Metrics{KVCacheUsagePercent: 0.75}))

	endpoints := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, light, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, heavy, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, partial, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, stale, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, configOnly, nil),
	}
	scores := NewKVCacheUtilizationScorer().Score(context.Background(), &fwksched.InferenceRequest{}, endpoints)

	assert.Len(t, scores, 2, "partial, stale and config-only scrapes are unscored")
	assert.NotContains(t, scores, endpoints[2])
	assert.NotContains(t, scores, endpoints[3])
	assert.NotContains(t, scores, endpoints[4])
	assert.InDelta(t, 0.75, scores[endpoints[0]], 1e-9, "unscored endpoints stay out of the normalization range")
	assert.InDelta(t, 0.25, scores[endpoints[1]], 1e-9)
}
