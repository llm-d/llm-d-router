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
	"encoding/json"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
)

const (
	KvCacheUtilizationScorerType = "kv-cache-utilization-scorer"
)

// compile-time type assertion
var (
	_ fwksched.Scorer          = &KVCacheUtilizationScorer{}
	_ fwkplugin.ConsumerPlugin = &KVCacheUtilizationScorer{}
)

// KvCacheUtilizationScorerFactory defines the factory function for KVCacheUtilizationScorer.
func KvCacheUtilizationScorerFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return NewKVCacheUtilizationScorer().WithName(name), nil
}

// NewKVCacheUtilizationScorer initializes a new KVCacheUtilizationScorer and returns its pointer.
func NewKVCacheUtilizationScorer() *KVCacheUtilizationScorer {
	return &KVCacheUtilizationScorer{
		typedName: fwkplugin.TypedName{Type: KvCacheUtilizationScorerType, Name: KvCacheUtilizationScorerType},
	}
}

// KVCacheUtilizationScorer scores list of candidate endpoints based on KV cache utilization.
type KVCacheUtilizationScorer struct {
	typedName fwkplugin.TypedName
}

// TypedName returns the type and name tuple of this plugin instance.
func (s *KVCacheUtilizationScorer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

// Category returns the preference the scorer applies when scoring candidate endpoints.
func (s *KVCacheUtilizationScorer) Category() fwksched.ScorerCategory {
	return fwksched.Distribution
}

// Consumes declares that the scorer reads KV-cache utilization published by
// the core-metrics-extractor; the registry validates the consumer's declared
// type against the producer's declaration.
func (s *KVCacheUtilizationScorer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			attrmetrics.ScalarMetricDataKey(metrics.KVCacheUsagePercentKey):       attrmetrics.ScalarMetricValue(0),
			attrmetrics.ScalarSampleDataKey(fwkdl.ScalarFieldKVCacheUsagePercent): fwkdl.ScalarSample{},
		},
	}
}

// WithName sets the name of the scorer.
func (s *KVCacheUtilizationScorer) WithName(name string) *KVCacheUtilizationScorer {
	s.typedName.Name = name
	return s
}

// Score scores each endpoint as 1 minus its KV-cache usage.
// Endpoints whose latest scrape did not report KV-cache usage are left unscored.
func (s *KVCacheUtilizationScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	scores := make(map[fwksched.Endpoint]float64, len(endpoints))
	for _, endpoint := range endpoints {
		podMetrics := endpoint.GetMetrics()
		// A scrape that reported other metrics still advances UpdateTime and leaves this field at zero or its
		// last value, so require a sample from the latest scrape.
		sample, ok := podMetrics.ScalarSample(fwkdl.ScalarFieldKVCacheUsagePercent)
		if !ok || !sample.ScrapeTime.Equal(podMetrics.UpdateTime) {
			continue
		}
		scores[endpoint] = 1 - podMetrics.KVCacheUsagePercent
	}
	return scores
}
