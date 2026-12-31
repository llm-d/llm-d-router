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

package queuedepth

import (
	"context"
	"encoding/json"
	"math"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
)

const (
	QueueScorerType = "queue-scorer"
)

// compile-time type assertion
var (
	_ fwksched.Scorer          = &QueueScorer{}
	_ fwkplugin.ConsumerPlugin = &QueueScorer{}
)

// QueueScorerFactory defines the factory function for QueueScorer.
func QueueScorerFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return NewQueueScorer().WithName(name), nil
}

// NewQueueScorer initializes a new QueueScorer and returns its pointer.
func NewQueueScorer() *QueueScorer {
	return &QueueScorer{
		typedName: fwkplugin.TypedName{Type: QueueScorerType, Name: QueueScorerType},
	}
}

// QueueScorer scores list of candidate pods based on the pod's waiting queue size.
// the less waiting queue size the pod has, the higher score it will get (since it's more available to serve new request).
type QueueScorer struct {
	typedName fwkplugin.TypedName
}

// TypedName returns the type and name tuple of this plugin instance.
func (s *QueueScorer) TypedName() fwkplugin.TypedName {
	return s.typedName
}

// Category returns the preference the scorer applies when scoring candidate endpoints.
func (s *QueueScorer) Category() fwksched.ScorerCategory {
	return fwksched.Distribution
}

// Consumes declares the scorer reads the waiting queue size published by the
// core-metrics-extractor.
func (s *QueueScorer) Consumes() fwkplugin.DataDependencies {
	return fwkplugin.DataDependencies{
		Required: map[fwkplugin.DataKey]any{
			attrmetrics.ScalarMetricDataKey(metrics.WaitingQueueSizeKey):       attrmetrics.ScalarMetricValue(0),
			attrmetrics.ScalarSampleDataKey(fwkdl.ScalarFieldWaitingQueueSize): fwkdl.ScalarSample{},
		},
	}
}

// WithName sets the name of the scorer.
func (s *QueueScorer) WithName(name string) *QueueScorer {
	s.typedName.Name = name
	return s
}

const stackEndpointLimit = 128

// Score scores each endpoint by waiting-queue depth, min-max normalized across
// endpoints whose latest scrape reported the queue size: the shortest queue scores 1, the longest
// 0, and equal queues score a neutral 1. Other endpoints are
// left unscored and do not participate in the range.
func (s *QueueScorer) Score(_ context.Context, _ *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) map[fwksched.Endpoint]float64 {
	var stackQueues [stackEndpointLimit]int
	var stackUpdated [stackEndpointLimit]bool
	var queues []int
	var updated []bool
	if len(endpoints) <= stackEndpointLimit {
		queues = stackQueues[:len(endpoints)]
		updated = stackUpdated[:len(endpoints)]
	} else {
		queues = make([]int, len(endpoints))
		updated = make([]bool, len(endpoints))
	}

	minQueueSize := math.MaxInt
	maxQueueSize := math.MinInt
	updatedCount := 0

	for i, endpoint := range endpoints {
		podMetrics := endpoint.GetMetrics()
		// A scrape that reported other metrics still advances UpdateTime and leaves this field at zero or its
		// last value, so require a sample from the latest scrape.
		sample, ok := podMetrics.ScalarSample(fwkdl.ScalarFieldWaitingQueueSize)
		if !ok || !sample.ScrapeTime.Equal(podMetrics.UpdateTime) {
			continue
		}
		queueSize := podMetrics.WaitingQueueSize
		queues[i] = queueSize
		updated[i] = true
		updatedCount++
		if queueSize < minQueueSize {
			minQueueSize = queueSize
		}
		if queueSize > maxQueueSize {
			maxQueueSize = queueSize
		}
	}

	scores := make(map[fwksched.Endpoint]float64, updatedCount)
	if updatedCount == 0 {
		return scores
	}
	if maxQueueSize == minQueueSize {
		for i, endpoint := range endpoints {
			if updated[i] {
				scores[endpoint] = 1.0
			}
		}
		return scores
	}
	span := float64(maxQueueSize - minQueueSize)
	for i, endpoint := range endpoints {
		if updated[i] {
			scores[endpoint] = float64(maxQueueSize-queues[i]) / span
		}
	}
	return scores
}
