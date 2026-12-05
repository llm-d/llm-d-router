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

package logger

import (
	"context"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/models"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const debugPrintInterval = 5 * time.Second

// StartMetricsLogger starts background goroutines for:
// 1. Refreshing Prometheus metrics periodically
// 2. Debug logging (if DEBUG level enabled)
func StartMetricsLogger(ctx context.Context, datastore datalayer.PoolInfo, refreshInterval, stalenessThreshold time.Duration) {
	logger := log.FromContext(ctx)

	go runPrometheusRefresher(ctx, logger, datastore, refreshInterval, stalenessThreshold)

	if logger.V(logutil.DEBUG).Enabled() {
		go runDebugLogger(ctx, logger, datastore, stalenessThreshold)
	}
}

func runPrometheusRefresher(ctx context.Context, logger logr.Logger, datastore datalayer.PoolInfo, interval, stalenessThreshold time.Duration) {
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	mismatchedPools := map[string]bool{}

	for {
		select {
		case <-ctx.Done():
			logger.V(logutil.DEFAULT).Info("Shutting down prometheus metrics thread")
			return
		case <-ticker.C:
			refreshPrometheusMetrics(logger, datastore, stalenessThreshold, mismatchedPools)
		}
	}
}

func runDebugLogger(ctx context.Context, logger logr.Logger, datastore datalayer.PoolInfo, stalenessThreshold time.Duration) {
	ticker := time.NewTicker(debugPrintInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			logger.V(logutil.DEFAULT).Info("Shutting down metrics logger thread")
			return
		case <-ticker.C:
			printDebugMetrics(logger, datastore, stalenessThreshold)
		}
	}
}

func podsWithFreshMetrics(stalenessThreshold time.Duration) func(fwkdl.Endpoint) bool {
	return func(ep fwkdl.Endpoint) bool {
		if ep == nil {
			return false // Skip nil pods
		}
		return time.Since(ep.GetMetrics().UpdateTime) <= stalenessThreshold
	}
}

func podsWithStaleMetrics(stalenessThreshold time.Duration) func(fwkdl.Endpoint) bool {
	return func(ep fwkdl.Endpoint) bool {
		if ep == nil {
			return false // Skip nil pods
		}
		return time.Since(ep.GetMetrics().UpdateTime) > stalenessThreshold
	}
}

func printDebugMetrics(logger logr.Logger, datastore datalayer.PoolInfo, stalenessThreshold time.Duration) {
	freshPods := datastore.PodList(podsWithFreshMetrics(stalenessThreshold))
	stalePods := datastore.PodList(podsWithStaleMetrics(stalenessThreshold))

	logger.V(logutil.TRACE).Info("Current Pods and metrics gathered",
		"Fresh metrics", fmt.Sprintf("%+v", freshPods), "Stale metrics", fmt.Sprintf("%+v", stalePods))
}

// refreshPrometheusMetrics sets the pool gauges. mismatchedPools holds the pools
// currently logged as mixing base models and is owned by the caller.
func refreshPrometheusMetrics(logger logr.Logger, datastore datalayer.PoolInfo, stalenessThreshold time.Duration, mismatchedPools map[string]bool) {
	pool, err := datastore.PoolGet()
	if err != nil {
		logger.V(logutil.DEFAULT).Info("Pool is not initialized, skipping refreshing metrics")
		// A pool recreated under the same name must warn again.
		clear(mismatchedPools)
		return
	}

	podMetrics := datastore.PodList(podsWithFreshMetrics(stalenessThreshold))
	logger.V(logutil.TRACE).Info("Refreshing Prometheus Metrics", "ReadyPods", len(podMetrics))
	podCount := len(podMetrics)
	metrics.RecordInferencePoolReadyPods(pool.Name, float64(podCount))
	recordPoolBaseModels(logger, pool.Name, podMetrics, mismatchedPools)

	// With no fresh pod the summary is all zeros, so the pool gauges drop to 0 instead of keeping stale values.
	summary := calculateSummary(podMetrics)

	metrics.RecordInferencePoolAvgKVCache(pool.Name, summary.kvCache.mean)
	metrics.RecordInferencePoolAvgQueueSize(pool.Name, summary.queueSize.mean)
	metrics.RecordInferencePoolAvgRunningRequests(pool.Name, summary.runningRequests.mean)
	metrics.RecordInferencePoolStdDevKVCache(pool.Name, summary.kvCache.stdv)
	metrics.RecordInferencePoolStdDevQueueSize(pool.Name, summary.queueSize.stdv)
	metrics.RecordInferencePoolStdDevRunningRequests(pool.Name, summary.runningRequests.stdv)
}

// maxLoggedEndpoints caps the endpoints named in the base model mismatch warning.
const maxLoggedEndpoints = 10

// recordPoolBaseModels sets the distinct base model gauge for the pool and logs
// once when endpoints start disagreeing on the base model and once when they
// agree again. Cards sharing a Root (served-name aliases) count once, falling
// back to the ID when Root is empty. Entries with a Parent are LoRA adapters
// and endpoints without /v1/models data are skipped. With no base model reported at all the mismatch
// state is kept, since nothing shows it was resolved.
func recordPoolBaseModels(logger logr.Logger, poolName string, endpoints []fwkdl.Endpoint, mismatchedPools map[string]bool) {
	bases := map[string]struct{}{}
	perEndpoint := map[string][]string{} // endpoint name -> its base models
	for _, ep := range endpoints {
		models, _ := fwkdl.ReadAttribute[attrmodels.ModelDataCollection](ep.GetAttributes(), attrmodels.ModelsAttributeKey)
		var epBases []string
		for _, m := range models {
			if m.ID != "" && m.Parent == "" {
				// vLLM returns one card per served name, all sharing the root.
				key := m.Root
				if key == "" {
					key = m.ID
				}
				bases[key] = struct{}{}
				epBases = append(epBases, m.ID)
			}
		}
		if len(epBases) > 0 {
			perEndpoint[ep.GetMetadata().GetNamespacedName().String()] = epBases
		}
	}
	metrics.RecordInferencePoolBaseModels(poolName, float64(len(bases)))
	if len(bases) == 0 {
		return
	}

	mismatch := len(bases) > 1
	if mismatch == mismatchedPools[poolName] {
		return
	}
	if mismatch {
		epNames := slices.Sorted(maps.Keys(perEndpoint))
		listed := make([]string, 0, min(len(epNames), maxLoggedEndpoints)+1)
		for _, name := range epNames[:min(len(epNames), maxLoggedEndpoints)] {
			epBases := perEndpoint[name]
			slices.Sort(epBases)
			epBases = slices.Compact(epBases)
			listed = append(listed, name+"="+strings.Join(epBases, ","))
		}
		if extra := len(epNames) - maxLoggedEndpoints; extra > 0 {
			listed = append(listed, fmt.Sprintf("and %d more", extra))
		}
		logger.Info("Warning: endpoints in the pool report different base models", "pool", poolName, "baseModels", slices.Sorted(maps.Keys(bases)), "endpoints", listed)
		mismatchedPools[poolName] = true
	} else {
		logger.Info("Endpoints in the pool report the same base model again", "pool", poolName)
		delete(mismatchedPools, poolName)
	}
}

// stats holds aggregated metric values
type stats struct {
	mean float64 // average
	stdv float64 // standard deviation
}

type summary struct {
	kvCache         stats
	queueSize       stats
	runningRequests stats
}

func calculateSummary(endpoints []fwkdl.Endpoint) (result summary) {
	if len(endpoints) == 0 {
		return result
	}

	var kvSum, queueSum, reqSum float64

	for _, pod := range endpoints {
		metrics := pod.GetMetrics()
		kvSum += float64(metrics.KVCacheUsagePercent)
		queueSum += float64(metrics.WaitingQueueSize)
		reqSum += float64(metrics.RunningRequestsSize)
	}

	size := float64(len(endpoints))

	result.kvCache.mean = kvSum / size
	result.queueSize.mean = queueSum / size
	result.runningRequests.mean = reqSum / size

	var kvSS, queueSS, reqSS float64

	for _, pod := range endpoints {
		metrics := pod.GetMetrics()
		kvSS += (metrics.KVCacheUsagePercent - result.kvCache.mean) * (metrics.KVCacheUsagePercent - result.kvCache.mean)
		queueSS += (float64(metrics.WaitingQueueSize) - result.queueSize.mean) * (float64(metrics.WaitingQueueSize) - result.queueSize.mean)
		reqSS += (float64(metrics.RunningRequestsSize) - result.runningRequests.mean) * (float64(metrics.RunningRequestsSize) - result.runningRequests.mean)
	}

	sampleSize := math.Max(1.0, size-1)

	// Round the count stats to two decimal places. KV cache usage is a 0-1
	// fraction, so it keeps full precision.
	result.queueSize.mean = round2(result.queueSize.mean)
	result.runningRequests.mean = round2(result.runningRequests.mean)

	result.kvCache.stdv = math.Sqrt(kvSS / sampleSize)
	result.queueSize.stdv = round2(math.Sqrt(queueSS / sampleSize))
	result.runningRequests.stdv = round2(math.Sqrt(reqSS / sampleSize))

	return result
}

func round2(x float64) float64 { return math.Round(x*100) / 100 }
