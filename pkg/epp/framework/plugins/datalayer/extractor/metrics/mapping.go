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

package metrics

import (
	"errors"
	"fmt"
	"strings"

	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
)

// Mapping holds specifications for the well-known metrics defined
// in the Model Server Protocol.
type Mapping struct {
	TotalQueuedRequests *Spec
	// DeferredQueuedRequests is the deferredRequestsSpec of the engine config. Optional.
	DeferredQueuedRequests *Spec
	TotalRunningRequests   *Spec
	KVCacheUtilization     *Spec
	LoraRequestInfo        *LoRASpec
	// CacheInfo is used for info-style gauge metrics where block_size and
	// num_gpu_blocks are exposed as label values.
	CacheInfo *Spec
	// CacheBlockSizeLabel and CacheNumBlocksLabel allow engines to use different
	// label names for the CacheInfo metric. If empty, defaults to "block_size"
	// and "num_gpu_blocks".
	CacheBlockSizeLabel string
	CacheNumBlocksLabel string
	// CacheBlockSize and CacheNumBlocks are used for engines that expose cache
	// config as separate gauge values rather than labels on an info metric.
	CacheBlockSize *Spec
	CacheNumBlocks *Spec
	// CacheTotalTokens reads the KV cache capacity in tokens of the engine's
	// offload-extended cache. Optional: a scrape without the metric is not an
	// error and leaves the endpoint's KvCacheMaxTokenCapacity unchanged. When
	// CacheTotalTokensLabel is set, the value is read from that label of the
	// matching series instead of the gauge value.
	CacheTotalTokens      *Spec
	CacheTotalTokensLabel string
	// CacheOffloadDetection is a metric whose value above zero reports that the
	// engine has offloaded KV cache to another tier. Optional.
	CacheOffloadDetection *Spec
	CustomMetrics         []CustomMetric
	// RankLabel is the label naming the data-parallel rank of a series. An
	// endpoint with several ranks behind its port reads only the series of
	// its own rank. Empty disables the filtering.
	RankLabel string
	// dedupReplicas collapses intra-shard parallelism replicas (pp_rank, tp_rank,
	// moe_ep_rank) to the lowest rank tuple when summing built-in request counts
	// for series that carry RankLabel.
	dedupReplicas bool
}

// MappingConfig holds configuration used to build a Mapping.
type MappingConfig struct {
	Queue                 string
	Deferred              string
	Running               string
	KVUsage               string
	Lora                  string
	CacheInfo             string
	CacheBlockSizeLabel   string
	CacheNumBlocksLabel   string
	CacheBlockSize        string
	CacheNumBlocks        string
	CacheTotalTokens      string
	CacheTotalTokensLabel string
	CacheOffloadDetection string
	CustomMetrics         []CustomMetric
	RankLabel             string
	dedupReplicas         bool
}

func (m *Mapping) dedupShardLabel() string {
	if m == nil || !m.dedupReplicas {
		return ""
	}
	return m.RankLabel
}

type metricAggregation string

const (
	metricAggregationSum metricAggregation = "sum"
)

// CustomMetric pairs a metric spec with the endpoint attribute key where its extracted value is stored.
type CustomMetric struct {
	AttributeKey string
	Spec         *Spec
	Aggregation  metricAggregation
	Optional     bool
}

type namedSpec struct {
	name    string
	spec    *Spec
	enabled bool
}

func (m *Mapping) specs() []namedSpec {
	var loraSpec *Spec
	if m.LoraRequestInfo != nil {
		loraSpec = m.LoraRequestInfo.Spec
	}
	specs := make([]namedSpec, 0, 5+len(m.CustomMetrics))
	specs = append(specs,
		namedSpec{"queue", m.TotalQueuedRequests, m.TotalQueuedRequests != nil},
		namedSpec{"running", m.TotalRunningRequests, m.TotalRunningRequests != nil},
		namedSpec{"kv", m.KVCacheUtilization, m.KVCacheUtilization != nil},
		namedSpec{"lora", loraSpec, m.LoraRequestInfo != nil},
		namedSpec{"cacheInfo", m.CacheInfo, m.CacheInfo != nil},
	)
	if m.DeferredQueuedRequests != nil {
		specs = append(specs, namedSpec{"deferred", m.DeferredQueuedRequests, true})
	}
	for _, custom := range m.CustomMetrics {
		specs = append(specs, namedSpec{
			name:    custom.AttributeKey,
			spec:    custom.Spec,
			enabled: custom.Spec != nil,
		})
	}
	return specs
}

// String returns a human-readable representation of the Mapping, listing which specs are disabled (nil).
func (m *Mapping) String() string {
	var disabled []string
	for _, s := range m.specs() {
		if !s.enabled {
			disabled = append(disabled, s.name)
		}
	}
	if len(disabled) == 0 {
		return "Mapping{all specs enabled}"
	}
	return fmt.Sprintf("Mapping{disabled: [%s]}", strings.Join(disabled, ", "))
}

// MetricNames returns the Prometheus metric names for all enabled specs.
func (m *Mapping) MetricNames() []string {
	var names []string
	for _, s := range m.specs() {
		if s.enabled {
			names = append(names, s.spec.Name)
		}
	}
	return names
}

// hasCustomMetric reports whether CustomMetrics defines an enabled entry for attributeKey.
func (m *Mapping) hasCustomMetric(attributeKey string) bool {
	for _, custom := range m.CustomMetrics {
		if custom.Spec != nil && custom.AttributeKey == attributeKey {
			return true
		}
	}
	return false
}

// NewMapping creates a metrics.Mapping from the input specification strings.
func NewMapping(queue, running, kvusage, lora, cacheInfo string) (*Mapping, error) {
	return NewMappingFromConfig(MappingConfig{
		Queue:     queue,
		Running:   running,
		KVUsage:   kvusage,
		Lora:      lora,
		CacheInfo: cacheInfo,
	})
}

// NewMappingFromConfig creates a metrics.Mapping from a MappingConfig.
func NewMappingFromConfig(cfg MappingConfig) (*Mapping, error) {
	var errs []error

	queueSpec, err := parseStringToSpec(cfg.Queue)
	if err != nil {
		errs = append(errs, err)
	}
	deferredSpec, err := parseStringToSpec(cfg.Deferred)
	if err != nil {
		errs = append(errs, err)
	}
	runningSpec, err := parseStringToSpec(cfg.Running)
	if err != nil {
		errs = append(errs, err)
	}
	kvusageSpec, err := parseStringToSpec(cfg.KVUsage)
	if err != nil {
		errs = append(errs, err)
	}
	loraSpec, err := parseStringToLoRASpec(cfg.Lora)
	if err != nil {
		errs = append(errs, err)
	}
	cacheInfoSpec, err := parseStringToSpec(cfg.CacheInfo)
	if err != nil {
		errs = append(errs, err)
	}
	cacheBlockSizeSpec, err := parseStringToSpec(cfg.CacheBlockSize)
	if err != nil {
		errs = append(errs, err)
	}
	cacheNumBlocksSpec, err := parseStringToSpec(cfg.CacheNumBlocks)
	if err != nil {
		errs = append(errs, err)
	}
	cacheTotalTokensSpec, err := parseStringToSpec(cfg.CacheTotalTokens)
	if err != nil {
		errs = append(errs, err)
	}
	if cacheTotalTokensSpec == nil && cfg.CacheTotalTokensLabel != "" {
		errs = append(errs, errors.New("cacheTotalTokensLabelName requires cacheTotalTokensSpec"))
	}
	cacheOffloadDetectionSpec, err := parseStringToSpec(cfg.CacheOffloadDetection)
	if err != nil {
		errs = append(errs, err)
	}
	customMetrics, customErrs := parseCustomMetrics(cfg.CustomMetrics)
	errs = append(errs, customErrs...)

	if len(errs) != 0 {
		return nil, errors.Join(errs...)
	}
	return &Mapping{
		TotalQueuedRequests:    queueSpec,
		DeferredQueuedRequests: deferredSpec,
		TotalRunningRequests:   runningSpec,
		KVCacheUtilization:     kvusageSpec,
		LoraRequestInfo:        loraSpec,
		CacheInfo:              cacheInfoSpec,
		CacheBlockSizeLabel:    cfg.CacheBlockSizeLabel,
		CacheNumBlocksLabel:    cfg.CacheNumBlocksLabel,
		CacheBlockSize:         cacheBlockSizeSpec,
		CacheNumBlocks:         cacheNumBlocksSpec,
		CacheTotalTokens:       cacheTotalTokensSpec,
		CacheTotalTokensLabel:  cfg.CacheTotalTokensLabel,
		CacheOffloadDetection:  cacheOffloadDetectionSpec,
		CustomMetrics:          customMetrics,
		RankLabel:              cfg.RankLabel,
		dedupReplicas:          cfg.dedupReplicas,
	}, nil
}

func parseCustomMetrics(configs []CustomMetric) ([]CustomMetric, []error) {
	metrics := make([]CustomMetric, 0, len(configs))
	var errs []error
	seenKeys := make(map[string]struct{}, len(configs))
	for _, cfg := range configs {
		if cfg.AttributeKey == "" {
			errs = append(errs, errors.New("customMetrics entry attributeKey cannot be empty"))
			continue
		}
		if attrmetrics.IsReservedAttributeKey(cfg.AttributeKey) {
			errs = append(errs, fmt.Errorf(
				"customMetrics entry attributeKey %q uses a prefix reserved for scalar sample keys", cfg.AttributeKey))
			continue
		}
		if _, ok := seenKeys[cfg.AttributeKey]; ok {
			errs = append(errs, fmt.Errorf("customMetrics entry attributeKey %q is duplicated", cfg.AttributeKey))
			continue
		}
		seenKeys[cfg.AttributeKey] = struct{}{}
		if cfg.Spec == nil {
			errs = append(errs, fmt.Errorf("customMetrics entry %q metricSpec cannot be empty", cfg.AttributeKey))
			continue
		}
		if cfg.Aggregation != "" && cfg.Aggregation != metricAggregationSum {
			errs = append(errs, fmt.Errorf(
				"customMetrics entry %q has unsupported aggregation %q; use %q or omit aggregation",
				cfg.AttributeKey,
				cfg.Aggregation,
				metricAggregationSum,
			))
			continue
		}
		metrics = append(metrics, CustomMetric{
			AttributeKey: cfg.AttributeKey,
			Spec:         cfg.Spec,
			Aggregation:  cfg.Aggregation,
			Optional:     cfg.Optional,
		})
	}
	return metrics, errs
}
