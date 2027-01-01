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

package utilization

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
)

const (
	// UtilizationFilterType is the type of the UtilizationFilter.
	UtilizationFilterType = "utilization-filter"

	// MetricActiveRequests is the in-flight request count tracked by the EPP:
	// every request routed to the endpoint and not yet seen complete, covering
	// both running and queued requests.
	MetricActiveRequests = "active-requests"
	// MetricHeavyPrefills is the number of in-flight heavy prefills on the
	// endpoint: requests whose uncached prompt tokens reached the in-flight
	// load producer's heavyPrefillTokenThreshold, counted until their prefill
	// completes.
	MetricHeavyPrefills = "heavy-prefills"
	// MetricRunningRequests is the running request count reported by the model server.
	MetricRunningRequests = "running-requests"
	// MetricWaitingQueue is the waiting queue size reported by the model
	// server, less the DeferredQueueSize attribute when the extractor
	// publishes one.
	MetricWaitingQueue = "waiting-queue"
	// MetricTotalRequests is the sum of the running request count and the raw
	// waiting queue size reported by the model server, without subtracting
	// DeferredQueueSize.
	MetricTotalRequests = "total-requests"
	// MetricKVCacheUtilization is the KV cache usage fraction (0 to 1) reported
	// by the model server.
	MetricKVCacheUtilization = "kv-cache-utilization"
)

// condition caps a single utilization metric. An endpoint passes the
// condition when its metric value is at most MaxValue.
type condition struct {
	// Metric selects the utilization signal compared against MaxValue.
	Metric string `json:"metric"`

	// MaxValue is the maximum metric value an endpoint may have and still
	// pass the condition.
	MaxValue *float64 `json:"maxValue"`
}

// parameters defines the parameters for UtilizationFilter.
type parameters struct {
	// Conditions lists the metric caps an endpoint must all satisfy to be
	// kept. An endpoint is dropped when any condition's metric exceeds its
	// MaxValue.
	Conditions []condition `json:"conditions"`

	// MetricsStalenessThreshold, when set, also drops endpoints whose
	// model-server metrics are missing or older than this duration.
	MetricsStalenessThreshold *metav1.Duration `json:"metricsStalenessThreshold,omitempty"`

	// FallbackOnEmpty returns the unfiltered candidates when every endpoint
	// was filtered out, so the request can still be routed somewhere.
	FallbackOnEmpty bool `json:"fallbackOnEmpty"`

	// InFlightLoadProducerName applies to the active-requests and
	// heavy-prefills metrics only.
	InFlightLoadProducerName string `json:"inFlightLoadProducerName,omitempty"`
}

// compile-time type assertion
var _ scheduling.Filter = &UtilizationFilter{}
var _ plugin.ConsumerPlugin = &UtilizationFilter{}

// Factory defines the factory function for UtilizationFilter. Like the
// utilization-detector factory, it warns when the metrics refresh interval
// exceeds the metrics staleness threshold.
func Factory(name string, rawParameters *json.Decoder, handle plugin.Handle) (plugin.Plugin, error) {
	params := parameters{}
	if rawParameters != nil {
		if err := rawParameters.Decode(&params); err != nil {
			return nil, fmt.Errorf("failed to parse the parameters of the '%s' filter - %w", UtilizationFilterType, err)
		}
	}

	f, err := NewUtilizationFilter(name, params)
	if err != nil {
		return nil, err
	}
	if threshold := f.metricsStalenessThreshold; threshold > 0 {
		if refresh := handle.RefreshMetricsInterval(); refresh > threshold {
			log.FromContext(handle.Context()).Info("Warning: refresh-metrics-interval exceeds metricsStalenessThreshold; "+
				"metrics will be stale between polls",
				"filter", f.typedName.Name,
				"refreshMetricsInterval", refresh.String(),
				"metricsStalenessThreshold", threshold.String())
		}
	}
	return f, nil
}

// NewUtilizationFilter validates the given parameters and returns a new
// UtilizationFilter with the given name.
func NewUtilizationFilter(name string, params parameters) (*UtilizationFilter, error) {
	if name == "" {
		name = UtilizationFilterType
	}
	if len(params.Conditions) == 0 {
		return nil, errors.New("utilization filter requires at least one condition")
	}
	for _, cond := range params.Conditions {
		switch cond.Metric {
		case MetricActiveRequests, MetricHeavyPrefills, MetricRunningRequests, MetricWaitingQueue, MetricTotalRequests, MetricKVCacheUtilization:
		default:
			return nil, fmt.Errorf("utilization filter condition metric must be one of %q, %q, %q, %q, %q, %q, got %q",
				MetricActiveRequests, MetricHeavyPrefills, MetricRunningRequests, MetricWaitingQueue, MetricTotalRequests,
				MetricKVCacheUtilization, cond.Metric)
		}
		if cond.MaxValue == nil {
			return nil, fmt.Errorf("utilization filter condition for %q requires maxValue", cond.Metric)
		}
		if *cond.MaxValue < 0 {
			return nil, fmt.Errorf("utilization filter condition for %q requires a non-negative maxValue, got %v",
				cond.Metric, *cond.MaxValue)
		}
		if cond.Metric == MetricKVCacheUtilization && *cond.MaxValue > 1 {
			return nil, fmt.Errorf("utilization filter maxValue for %q is a fraction and must be at most 1, got %v",
				MetricKVCacheUtilization, *cond.MaxValue)
		}
	}

	var stalenessThreshold time.Duration
	if params.MetricsStalenessThreshold != nil {
		stalenessThreshold = params.MetricsStalenessThreshold.Duration
		if stalenessThreshold <= 0 {
			return nil, fmt.Errorf("utilization filter metricsStalenessThreshold must be strictly positive, got %v",
				stalenessThreshold)
		}
	}

	return &UtilizationFilter{
		typedName:                 plugin.TypedName{Type: UtilizationFilterType, Name: name},
		conditions:                params.Conditions,
		metricsStalenessThreshold: stalenessThreshold,
		fallbackOnEmpty:           params.FallbackOnEmpty,
		inFlightLoadDataKey:       attrconcurrency.InFlightLoadDataKey.WithNonEmptyProducerName(params.InFlightLoadProducerName),
	}, nil
}

// UtilizationFilter filters candidate endpoints by utilization metrics. An
// endpoint is kept only when it satisfies every configured condition; it is
// dropped when any condition's metric exceeds its maximum. The metrics are
// the in-flight request and heavy-prefill counts tracked by the EPP (produced
// by the inflight-load-producer data producer) and the model-server-reported
// running requests, waiting queue size, their sum, and KV cache utilization.
// Endpoints missing a metric are treated as having a zero value for it. With a
// metrics staleness threshold, an endpoint whose model-server metrics are
// missing or older than the threshold is dropped.
type UtilizationFilter struct {
	typedName           plugin.TypedName
	inFlightLoadDataKey plugin.DataKey

	// conditions lists the metric caps an endpoint must all satisfy to be kept.
	conditions []condition
	// metricsStalenessThreshold is zero when the staleness check is off.
	metricsStalenessThreshold time.Duration
	// fallbackOnEmpty returns the unfiltered candidates when every endpoint
	// was filtered out.
	fallbackOnEmpty bool
}

// TypedName returns the typed name of the plugin.
func (f *UtilizationFilter) TypedName() plugin.TypedName {
	return f.typedName
}

// MetricsStalenessThreshold returns how old an endpoint's metrics can be before the filter drops
// the endpoint. Zero means that the filter does not check.
func (f *UtilizationFilter) MetricsStalenessThreshold() time.Duration {
	return f.metricsStalenessThreshold
}

// Consumes returns the in-flight load attribute when a condition uses the
// active-requests or heavy-prefills metric, and the optional DeferredQueueSize
// attribute when one uses waiting-queue. Model-server metrics are read
// directly from the endpoint and need no producer.
func (f *UtilizationFilter) Consumes() plugin.DataDependencies {
	var deps plugin.DataDependencies
	for _, cond := range f.conditions {
		switch cond.Metric {
		case MetricActiveRequests, MetricHeavyPrefills:
			deps.Required = map[plugin.DataKey]any{f.inFlightLoadDataKey: attrconcurrency.InFlightLoad{}}
		case MetricWaitingQueue:
			deps.Optional = map[plugin.DataKey]any{attrmetrics.DeferredQueueSizeDataKey: attrmetrics.ScalarMetricValue(0)}
		}
	}
	return deps
}

// Filter keeps the endpoints that satisfy every condition. With a metrics
// staleness threshold, it also drops the endpoints whose model-server metrics
// are missing or older than the threshold. When all endpoints are filtered out
// and fallbackOnEmpty is set, the original candidates are returned.
func (f *UtilizationFilter) Filter(ctx context.Context, _ *scheduling.InferenceRequest,
	endpoints []scheduling.Endpoint) []scheduling.Endpoint {
	filtered := make([]scheduling.Endpoint, 0, len(endpoints))
	for _, endpoint := range endpoints {
		if !f.metricsStale(endpoint) && f.satisfiesAll(ctx, endpoint) {
			filtered = append(filtered, endpoint)
		}
	}

	log.FromContext(ctx).V(logutil.TRACE).Info("Filtered endpoints by utilization",
		"conditions", len(f.conditions), "candidates", len(endpoints), "kept", len(filtered))

	if len(filtered) == 0 && f.fallbackOnEmpty {
		return endpoints
	}
	return filtered
}

func (f *UtilizationFilter) satisfiesAll(ctx context.Context, endpoint scheduling.Endpoint) bool {
	for _, cond := range f.conditions {
		if f.metricValue(ctx, endpoint, cond.Metric) > *cond.MaxValue {
			return false
		}
	}
	return true
}

// metricsStale matches the staleness rule of the utilization-detector filter.
func (f *UtilizationFilter) metricsStale(endpoint scheduling.Endpoint) bool {
	if f.metricsStalenessThreshold == 0 {
		return false
	}
	metrics := endpoint.GetMetrics()
	return metrics == nil || time.Since(metrics.UpdateTime) > f.metricsStalenessThreshold
}

func (f *UtilizationFilter) metricValue(ctx context.Context, endpoint scheduling.Endpoint, metric string) float64 {
	if metric == MetricActiveRequests || metric == MetricHeavyPrefills {
		load := f.inFlightLoad(ctx, endpoint)
		if load == nil {
			return 0
		}
		if metric == MetricHeavyPrefills {
			return float64(load.HeavyPrefills)
		}
		return float64(load.Requests)
	}

	metrics := endpoint.GetMetrics()
	if metrics == nil {
		return 0
	}
	switch metric {
	case MetricRunningRequests:
		return float64(metrics.RunningRequestsSize)
	case MetricWaitingQueue:
		return attrmetrics.EffectiveWaitingQueueSize(metrics.WaitingQueueSize, endpoint)
	case MetricTotalRequests:
		return float64(metrics.WaitingQueueSize) + float64(metrics.RunningRequestsSize)
	case MetricKVCacheUtilization:
		return metrics.KVCacheUsagePercent
	default:
		// Unreachable: the metric is validated at construction time.
		return 0
	}
}

func (f *UtilizationFilter) inFlightLoad(ctx context.Context, endpoint scheduling.Endpoint) *attrconcurrency.InFlightLoad {
	val, ok := endpoint.Get(f.inFlightLoadDataKey)
	if !ok {
		return nil
	}

	switch load := val.(type) {
	case *attrconcurrency.InFlightLoad:
		if load == nil {
			log.FromContext(ctx).V(logutil.TRACE).Info("Ignoring nil in-flight load attribute",
				"endpoint", endpoint.GetMetadata().ID.String())
			return nil
		}
		return load
	default:
		log.FromContext(ctx).V(logutil.TRACE).Info("Ignoring in-flight load attribute with unexpected type",
			"endpoint", endpoint.GetMetadata().ID.String(),
			"attributeType", fmt.Sprintf("%T", val))
		return nil
	}
}
