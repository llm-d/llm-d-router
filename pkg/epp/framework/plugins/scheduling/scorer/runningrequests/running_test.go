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

package runningrequests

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
	samples.Observe(fwkdl.ScalarFieldRunningRequestsSize, float64(m.RunningRequestsSize))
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

func TestRunningRequestsSizeScorer(t *testing.T) {
	tests := []struct {
		name              string
		endpoints         []fwksched.Endpoint
		expectedScoresPod map[int]float64 // Map of pod index to expected score
	}{
		{
			name: "Different running queue sizes",
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 10}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 5}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 0}), nil),
			},
			expectedScoresPod: map[int]float64{
				0: 0.0, // Longest queue (10) gets lowest score
				1: 0.5, // Medium queue (5) gets medium score
				2: 1.0, // Shortest queue (0) gets highest score
			},
		},
		{
			name: "Same running queue sizes",
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 5}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 5}), nil),
			},
			expectedScoresPod: map[int]float64{
				0: 1.0, // When all pods have the same queue size, they get the same neutral score
				1: 1.0,
			},
		},
		{
			name: "Zero running queue sizes",
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 0}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 0}), nil),
			},
			expectedScoresPod: map[int]float64{
				0: 1.0,
				1: 1.0,
			},
		},
	}

	scorer := &RunningRequestsSizeScorer{}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			scores := scorer.Score(context.Background(), &fwksched.InferenceRequest{}, test.endpoints)

			for i, endpoint := range test.endpoints {
				expectedScore := test.expectedScoresPod[i]
				assert.InDelta(t, expectedScore, scores[endpoint], 0.0001, "Endpoint %d should have score %f", i, expectedScore)
			}
		})
	}
}

func TestRunningRequestsSizeScorerOmitsNeverScraped(t *testing.T) {
	score := func(v float64) *float64 { return &v }
	tests := []struct {
		name      string
		endpoints []fwksched.Endpoint
		want      []*float64
	}{
		{
			name: "never-scraped endpoint is unscored and ignored in normalization",
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 1}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 9}), nil),
			},
			want: []*float64{score(1.0), nil, score(0.0)},
		},
		{
			name: "equal observed sizes stay neutral when a never-scraped endpoint is present",
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 5}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, &fwkdl.Metrics{}, nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 5}), nil),
			},
			want: []*float64{score(1.0), nil, score(1.0)},
		},
		{
			name: "nil metrics are unscored",
			endpoints: []fwksched.Endpoint{
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, scraped(fwkdl.Metrics{RunningRequestsSize: 0}), nil),
				fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, nil, nil),
			},
			want: []*float64{score(1.0), nil},
		},
	}

	scorer := &RunningRequestsSizeScorer{}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			scores := scorer.Score(context.Background(), &fwksched.InferenceRequest{}, test.endpoints)
			for i, want := range test.want {
				got, ok := scores[test.endpoints[i]]
				if want == nil {
					assert.False(t, ok, "endpoint %d should be unscored", i)
					continue
				}
				assert.True(t, ok, "endpoint %d should be scored", i)
				assert.InDelta(t, *want, got, 1e-9)
			}
		})
	}
}

func TestRunningRequestsScorerNeedsReportedMetric(t *testing.T) {
	light := scraped(fwkdl.Metrics{RunningRequestsSize: 1})
	heavy := scraped(fwkdl.Metrics{RunningRequestsSize: 9})
	// A scrape that reported only another metric: the field keeps its zero value.
	partial := &fwkdl.Metrics{UpdateTime: time.Now()}
	samples := fwkdl.NewScalarSampleUpdate(nil, "vllm", partial.UpdateTime, 0)
	samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, 7)
	partial.ScalarSamples = samples.Result()
	// A scrape with a fresh UpdateTime and no scalar samples at all, such as one
	// that carried only vllm:cache_config_info.
	configOnly := &fwkdl.Metrics{UpdateTime: time.Now()}
	// The metric was reported once, then a later scrape left it out.
	stale := scrapedWithoutMetric(scraped(fwkdl.Metrics{RunningRequestsSize: 9}))

	endpoints := []fwksched.Endpoint{
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, light, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, heavy, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, partial, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, stale, nil),
		fwksched.NewEndpoint(&fwkdl.EndpointMetadata{}, configOnly, nil),
	}
	scores := NewRunningRequestsSizeScorer().Score(context.Background(), &fwksched.InferenceRequest{}, endpoints)

	assert.Len(t, scores, 2, "partial, stale and config-only scrapes are unscored")
	assert.NotContains(t, scores, endpoints[2])
	assert.NotContains(t, scores, endpoints[3])
	assert.NotContains(t, scores, endpoints[4])
	assert.InDelta(t, 1.0, scores[endpoints[0]], 1e-9, "unscored endpoints stay out of the normalization range")
	assert.InDelta(t, 0.0, scores[endpoints[1]], 1e-9)
}
