/*
Copyright 2026 The Kubernetes Authors.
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
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
)

const (
	MetricsExtractorType = attrmetrics.MetricsExtractorType
)

// Configuration parameters for metrics data source and extractor.
type (
	// engineConfigParams holds metric specifications for a specific engine type.
	engineConfigParams struct {
		// Name is the engine type identifier.
		Name string `json:"name"`
		// QueuedRequestsSpec defines the metric specification string for retrieving queued request count.
		QueuedRequestsSpec string `json:"queuedRequestsSpec"`
		// DeferredRequestsSpec defines the metric specification string for the queued requests that
		// wait on a KV transfer in progress. Published as the DeferredQueueSize attribute. Optional:
		// an absent family or unmatched series logs once at default verbosity.
		DeferredRequestsSpec string `json:"deferredRequestsSpec,omitempty"`
		// RunningRequestsSpec defines the metric specification string for retrieving running requests count.
		RunningRequestsSpec string `json:"runningRequestsSpec"`
		// KVUsageSpec defines the metric specification string for retrieving KV cache usage.
		KVUsageSpec string `json:"kvUsageSpec"`
		// LoRASpec defines the metric specification string for retrieving LoRA availability.
		LoRASpec string `json:"loraSpec"`
		// CacheInfoSpec defines the metric specification string for retrieving KV cache configuration
		// from an info-style gauge where block_size and num_gpu_blocks are label values. Optional:
		// an absent family or unmatched series leaves cache config fields unchanged without emitting
		// an extraction error (logged once at default verbosity).
		CacheInfoSpec string `json:"cacheInfoSpec"`
		// CacheBlockSizeLabelName overrides the label name used to extract block size from CacheInfoSpec.
		// Defaults to "block_size" if empty.
		CacheBlockSizeLabelName string `json:"cacheBlockSizeLabelName,omitempty"`
		// CacheNumBlocksLabelName overrides the label name used to extract num GPU blocks from CacheInfoSpec.
		// Defaults to "num_gpu_blocks" if empty.
		CacheNumBlocksLabelName string `json:"cacheNumBlocksLabelName,omitempty"`
		// CacheBlockSizeSpec defines the metric specification string for retrieving block size directly
		// as a gauge value (alternative to CacheInfoSpec labels). Optional: an absent family or
		// unmatched series leaves CacheBlockSize unchanged without emitting an extraction error
		// (logged once at default verbosity).
		CacheBlockSizeSpec string `json:"cacheBlockSizeSpec,omitempty"`
		// CacheNumBlocksSpec defines the metric specification string for retrieving num GPU blocks directly
		// as a gauge value (alternative to CacheInfoSpec labels). Optional: an absent family or
		// unmatched series leaves CacheNumBlocks unchanged without emitting an extraction error
		// (logged once at default verbosity).
		CacheNumBlocksSpec string `json:"cacheNumBlocksSpec,omitempty"`
		// CacheTotalTokensSpec defines the metric specification string for the KV cache capacity in
		// tokens of the engine's offload-extended cache (e.g. SGLang's HiCache host pool). Optional:
		// an absent family or unmatched series leaves KvCacheMaxTokenCapacity unchanged without
		// emitting an extraction error (logged once at default verbosity).
		CacheTotalTokensSpec string `json:"cacheTotalTokensSpec,omitempty"`
		// CacheTotalTokensLabelName names a label on the CacheTotalTokensSpec metric that carries the
		// capacity (e.g. vLLM's cpu_kv_cache_size_tokens on vllm:kv_offload_config_info). Empty reads
		// the gauge value.
		CacheTotalTokensLabelName string `json:"cacheTotalTokensLabelName,omitempty"`
		// CacheOffloadDetectionSpec defines a metric whose value above zero reports that the engine has
		// offloaded KV cache to another tier (e.g. vLLM's OffloadingConnector transfer counters).
		// Optional: an absent family or unmatched series logs once at default verbosity.
		CacheOffloadDetectionSpec string `json:"cacheOffloadDetectionSpec,omitempty"`
		// CustomMetrics defines engine-specific scalar metrics to extract as endpoint attributes.
		CustomMetrics []customMetricConfigParams `json:"customMetrics,omitempty"`
		// RankLabelName is the label naming the data-parallel rank of a series. An endpoint
		// with several ranks behind its port reads only the series of its own rank.
		RankLabelName string `json:"rankLabelName,omitempty"`
		// dedupReplicas is set only on built-in engine configs that emit per-worker
		// replicas for the same logical scheduler shard (not exposed in JSON config).
		dedupReplicas bool
	}

	customMetricConfigParams struct {
		// AttributeKey is the endpoint attribute key where the scalar value is stored.
		AttributeKey string `json:"attributeKey"`
		// MetricSpec defines the source metric specification string.
		MetricSpec string `json:"metricSpec"`
		// Aggregation selects how matching series produce one value. Empty reads
		// the latest matching series. "sum" adds the values of every matching
		// series and is the only supported aggregation.
		Aggregation metricAggregation `json:"aggregation,omitempty"`
		// Optional skips the metric, without an extraction error, on a scrape
		// where the endpoint does not report it.
		Optional bool `json:"optional,omitempty"`
	}

	// modelServerExtractorParams holds the configuration parameters for the core metrics extractor plugin.
	modelServerExtractorParams struct {
		// EngineLabelKey is the Pod label key used to identify the engine type.
		// Defaults to "llm-d.ai/engine-type".
		EngineLabelKey string `json:"engineLabelKey"`
		// DefaultEngine specifies which engine to use as the default for unlabeled Pods.
		// Can be any engine name from EngineConfigs. Defaults to "vllm".
		DefaultEngine string `json:"defaultEngine"`
		// FilterByRank filters scraped families to each endpoint's RankIndex using
		// the engine's rankLabelName even when RankByHeader is false. Enable this
		// for multi-port pools whose ranks share one scraped /metrics port.
		FilterByRank bool `json:"filterByRank,omitempty"`
		// SyncCrossReplicaState publishes the metrics this replica scrapes to the other
		// EPP replicas and applies theirs, when a cross-replica syncer is configured.
		SyncCrossReplicaState bool `json:"syncCrossReplicaState,omitempty"`
		// EngineConfigs defines metric specifications for specific engine types.
		// Built-in configs (vLLM, SGLang, ATOM, TokenSpeed, trtllm-serve, triton-tensorrt-llm, triton) are automatically appended if not explicitly defined.
		EngineConfigs []engineConfigParams `json:"engineConfigs"`
	}
)

// Default engine configurations for vLLM, SGLang, ATOM, TokenSpeed, trtllm-serve, triton-tensorrt-llm, and triton.
var defaultEngineConfigs = []engineConfigParams{
	{ //#nosec G101 -- CacheTotalTokensSpec names a metric, not a credential
		Name:                 "vllm",
		QueuedRequestsSpec:   "vllm:num_requests_waiting",
		DeferredRequestsSpec: `vllm:num_requests_kv_fetch_by_stage{stage="in_progress"}`,
		RunningRequestsSpec:  "vllm:num_requests_running",
		KVUsageSpec:          "vllm:kv_cache_usage_perc",
		LoRASpec:             "vllm:lora_requests_info",
		CacheInfoSpec:        "vllm:cache_config_info",
		RankLabelName:        "engine",
		// The CPU offload tier reports its capacity as a label of
		// vllm:kv_offload_config_info (vLLM after v0.32.0, from the engine's first
		// scheduler step). With TieringOffloadingSpec the label is on the
		// tier="0:primary" series. The connector registers the transfer counters at
		// zero on startup, before that label exists, so offloading is detected
		// from a counter above zero. total_bytes is the one name that exists on
		// releases both before and after the counters were renamed to load_bytes
		// and store_bytes. It is deprecated upstream; remove
		// CacheOffloadDetectionSpec once the oldest supported vLLM reports
		// kv_offload_config_info, since the warning it drives has nothing to say
		// on those releases.
		CacheTotalTokensSpec:      "vllm:kv_offload_config_info",
		CacheTotalTokensLabelName: "cpu_kv_cache_size_tokens",
		CacheOffloadDetectionSpec: "vllm:kv_offload_total_bytes_total",
		// vLLM reports the tiering counters only when it runs with TieringOffloadingSpec,
		// and creates each series on its first event.
		CustomMetrics: []customMetricConfigParams{
			{AttributeKey: "tiering_chunk_hits", MetricSpec: `vllm:kv_offload_tiering_chunk_hits_total{tier!="0:primary"}`, Aggregation: metricAggregationSum, Optional: true},
			{AttributeKey: "tiering_chunk_queries", MetricSpec: `vllm:kv_offload_tiering_chunk_queries_total{tier!="0:primary"}`, Aggregation: metricAggregationSum, Optional: true},
			{AttributeKey: "tiering_read_bytes", MetricSpec: `vllm:kv_offload_tiering_read_bytes_total{tier!="0:primary"}`, Aggregation: metricAggregationSum, Optional: true},
			{AttributeKey: "tiering_read_time", MetricSpec: `vllm:kv_offload_tiering_read_time_total{tier!="0:primary"}`, Aggregation: metricAggregationSum, Optional: true},
			{AttributeKey: "tiering_promotion_failures", MetricSpec: `vllm:kv_offload_tiering_promotion_job_failures_total{tier!="0:primary"}`, Aggregation: metricAggregationSum, Optional: true},
			{AttributeKey: "tiering_allocation_failures", MetricSpec: "vllm:kv_offload_tiering_promotion_allocation_failures_total", Aggregation: metricAggregationSum, Optional: true},
			// vLLM reports these only when it runs with the NixlConnector.
			{AttributeKey: attrmetrics.NixlFailedTransfersKey, MetricSpec: "vllm:nixl_num_failed_transfers_total", Aggregation: metricAggregationSum, Optional: true},
			{AttributeKey: attrmetrics.NixlFailedNotificationsKey, MetricSpec: "vllm:nixl_num_failed_notifications_total", Aggregation: metricAggregationSum, Optional: true},
			{AttributeKey: attrmetrics.NixlKVExpiredRequestsKey, MetricSpec: "vllm:nixl_num_kv_expired_reqs_total", Aggregation: metricAggregationSum, Optional: true},
			// vLLM reports this only when the served model supports the realtime task, which exposes /v1/realtime.
			{AttributeKey: attrmetrics.ActiveWebSocketsKey, MetricSpec: "vllm:websocket_connections_active", Optional: true},
			// Prompt and prefix-cache counters for exact uncached-token estimation in predictive autoscaling.
			{AttributeKey: "prompt_tokens_local_compute", MetricSpec: `vllm:prompt_tokens_by_source_total{source="local_compute"}`, Aggregation: metricAggregationSum, Optional: true},
			{AttributeKey: "prompt_tokens_total", MetricSpec: "vllm:prompt_tokens_total", Aggregation: metricAggregationSum, Optional: true},
			{AttributeKey: "prefix_cache_hits", MetricSpec: "vllm:prefix_cache_hits_total", Aggregation: metricAggregationSum, Optional: true},
			{AttributeKey: "prefix_cache_queries", MetricSpec: "vllm:prefix_cache_queries_total", Aggregation: metricAggregationSum, Optional: true},
		},
	},
	{
		Name:                "vllm-omni",
		QueuedRequestsSpec:  "vllm_omni:num_requests_waiting",
		RunningRequestsSpec: "vllm_omni:num_requests_running",
		// vLLM-Omni's diffusion stages have no KV cache, and this mapping serves
		// both its audio and image pools. The per-stage vllm:* families exist
		// only on autoregressive stages.
		KVUsageSpec:   "",
		LoRASpec:      "",
		CacheInfoSpec: "",
		CustomMetrics: []customMetricConfigParams{
			{AttributeKey: attrmetrics.VLLMOmniStageWaitingRequestsKey, MetricSpec: "vllm_omni:stage_waiting_requests", Aggregation: metricAggregationSum, Optional: true},
		},
	},
	{ //#nosec G101 -- CacheTotalTokensSpec names a metric, not a credential
		Name: "sglang",
		// With --enable-priority-scheduling, SGLang reports the total under
		// priority="" and adds one series per request priority.
		QueuedRequestsSpec:  `sglang:num_queue_reqs{priority=""}`,
		RunningRequestsSpec: `sglang:num_running_reqs{priority=""}`,
		KVUsageSpec:         "sglang:token_usage",
		LoRASpec:            "",
		CacheInfoSpec:       "",
		CacheBlockSizeSpec:  "sglang:page_size",
		CacheNumBlocksSpec:  "sglang:num_pages",
		// SGLang v0.5.10 and later report the HiCache host pool capacity when
		// hierarchical caching is enabled. SGLang requires the host pool to be
		// larger than the device pool, and the host pool holds a copy of every
		// device page, so this gauge alone is the cache's total capacity.
		CacheTotalTokensSpec: "sglang:hicache_host_total_tokens",
		// SGLang disaggregated workers report role-specific queue gauges;
		// unified workers and workers of the opposite role omit them.
		// All three use priority="" to match the total series under
		// --enable-priority-scheduling without double-counting per-priority series.
		CustomMetrics: []customMetricConfigParams{
			{
				AttributeKey: attrmetrics.SGLangDecodePreallocQueueReqsKey,
				MetricSpec:   `sglang:num_decode_prealloc_queue_reqs{priority=""}`,
				Aggregation:  metricAggregationSum,
				Optional:     true,
			},
			{
				AttributeKey: attrmetrics.SGLangPrefillBootstrapQueueReqsKey,
				MetricSpec:   `sglang:num_prefill_bootstrap_queue_reqs{priority=""}`,
				Aggregation:  metricAggregationSum,
				Optional:     true,
			},
			{
				AttributeKey: attrmetrics.SGLangPrefillInflightQueueReqsKey,
				MetricSpec:   `sglang:num_prefill_inflight_queue_reqs{priority=""}`,
				Aggregation:  metricAggregationSum,
				Optional:     true,
			},
		},
		RankLabelName: "dp_rank",
		dedupReplicas: true,
	},
	{
		Name:                "atom",
		QueuedRequestsSpec:  "atom:requests_waiting",
		RunningRequestsSpec: "atom:requests_running",
		KVUsageSpec:         "atom:kv_cache_usage_ratio",
		LoRASpec:            "",
		// ATOM exports no cache_config_info family and no block-size gauge.
		CacheInfoSpec: "",
	},
	{
		Name:                "trtllm-serve",
		QueuedRequestsSpec:  "trtllm_num_requests_waiting",
		RunningRequestsSpec: "trtllm_num_requests_running",
		KVUsageSpec:         "trtllm_kv_cache_utilization",
		LoRASpec:            "",
		CacheInfoSpec:       "",
		CacheBlockSizeSpec:  "trtllm_kv_cache_tokens_per_block",
		CacheNumBlocksSpec:  "trtllm_kv_cache_max_blocks",
	},
	{
		Name:                "triton-tensorrt-llm",
		QueuedRequestsSpec:  "nv_trt_llm_request_metrics{request_type=waiting}",
		RunningRequestsSpec: "nv_trt_llm_request_metrics{request_type=scheduled}",
		KVUsageSpec:         "nv_trt_llm_kv_cache_block_metrics{kv_cache_block_type=fraction}",
		LoRASpec:            "",
		CacheInfoSpec:       "",
		CacheBlockSizeSpec:  "nv_trt_llm_kv_cache_block_metrics{kv_cache_block_type=tokens_per}",
		CacheNumBlocksSpec:  "nv_trt_llm_kv_cache_block_metrics{kv_cache_block_type=max}",
	},
	{
		Name:                "tokenspeed",
		QueuedRequestsSpec:  "tokenspeed:num_requests_waiting",
		RunningRequestsSpec: "tokenspeed:num_requests_running",
		KVUsageSpec:         "tokenspeed:kv_cache_usage_perc",
		// TokenSpeed does not expose a cache_config_info family, a tokens-per-block
		// gauge, or any LoRA metrics, so all four optional specs stay empty and the
		// prefix cache scorer falls back to its configured block size.
		LoRASpec:      "",
		CacheInfoSpec: "",
		// TokenSpeed describes kv_cache_usage_perc as a 0-1 fraction
		// (collector.py:190-193), which is the unit KVCacheUtilizationScorer
		// assumes when it scores 1 - KVCacheUsagePercent.
	},
	// "triton" defines standard Triton Inference Server metrics configuration for non-LLM workloads
	// (e.g. classic ML/DL models serving KServe v2 protocols).
	//
	// In contrast:
	// - "triton-tensorrt-llm" is for Triton deployments specifically using the TensorRT-LLM backend for LLMs,
	//   which exposes LLM-specific metrics like KV Cache and token metrics.
	// - "trtllm-serve" is for TensorRT-LLM's standalone C++ server orchestrator, which exposes similar
	//   LLM-specific metrics under different names.
	{
		Name:               "triton",
		QueuedRequestsSpec: "nv_inference_pending_request_count",
		// Triton has no gauge of executing requests; nv_inference_exec_count is a
		// lifetime counter of batch executions, not a running-request count.
		RunningRequestsSpec: "",
		KVUsageSpec:         "",
		LoRASpec:            "",
		CacheInfoSpec:       "",
		CacheBlockSizeSpec:  "",
		CacheNumBlocksSpec:  "",
	},
}

// defaultEngineName is the default engine used when defaultEngine is not specified.
const defaultEngineName = "vllm"

// CoreMetricsExtractorFactory is a factory function used to instantiate data layer's metrics
// Extractor plugins specified in a configuration.
func CoreMetricsExtractorFactory(name string, parameters *json.Decoder, handle fwkplugin.Handle) (fwkplugin.Plugin, error) {
	params := defaultExtractorParams()

	if parameters != nil { // overlay the defaults with configured values
		if err := parameters.Decode(params); err != nil {
			return nil, err
		}
	}

	ctx := context.Background()
	if handle != nil {
		ctx = handle.Context()
	}
	return newCoreMetricsExtractorPlugin(ctx, name, params)
}

// newCoreMetricsExtractorPlugin constructs a CoreMetricsExtractor from the given parameters.
// It applies defaults, validates engine configs, builds the mapping registry, and logs any
// disabled metric specs. Use this function directly in tests to bypass JSON marshaling.
func newCoreMetricsExtractorPlugin(ctx context.Context, name string, params *modelServerExtractorParams) (*Extractor, error) {
	if params == nil {
		params = defaultExtractorParams()
	}

	// Apply defaults for unset fields
	if params.DefaultEngine == "" {
		params.DefaultEngine = defaultEngineName
	}
	if params.EngineLabelKey == "" {
		params.EngineLabelKey = DefaultEngineTypeLabelKey
	}

	// Append default engine configs if not explicitly defined by user
	userDefinedEngines := make(map[string]bool)
	for _, ec := range params.EngineConfigs {
		userDefinedEngines[ec.Name] = true
	}
	for _, defaultCfg := range defaultEngineConfigs {
		if !userDefinedEngines[defaultCfg.Name] {
			params.EngineConfigs = append(params.EngineConfigs, defaultCfg)
		}
	}

	logger := log.FromContext(ctx)
	registry := NewMappingRegistry()

	// Validate and register engine configurations
	var defaultMapping *Mapping
	for _, engineConfig := range params.EngineConfigs {
		if engineConfig.Name == "" {
			return nil, errors.New("engine config name cannot be empty")
		}
		if engineConfig.Name == DefaultEngineType {
			return nil, fmt.Errorf("engine config name cannot be %q (reserved)", DefaultEngineType)
		}

		customMetrics, customMetricErrs := parseCustomMetricConfigs(engineConfig.CustomMetrics)
		if len(customMetricErrs) != 0 {
			return nil, fmt.Errorf("failed to create mapping for engine %q: %w", engineConfig.Name, errors.Join(customMetricErrs...))
		}

		mapping, err := NewMappingFromConfig(MappingConfig{
			Queue:                 engineConfig.QueuedRequestsSpec,
			Deferred:              engineConfig.DeferredRequestsSpec,
			Running:               engineConfig.RunningRequestsSpec,
			KVUsage:               engineConfig.KVUsageSpec,
			Lora:                  engineConfig.LoRASpec,
			CacheInfo:             engineConfig.CacheInfoSpec,
			CacheBlockSizeLabel:   engineConfig.CacheBlockSizeLabelName,
			CacheNumBlocksLabel:   engineConfig.CacheNumBlocksLabelName,
			CacheBlockSize:        engineConfig.CacheBlockSizeSpec,
			CacheNumBlocks:        engineConfig.CacheNumBlocksSpec,
			CacheTotalTokens:      engineConfig.CacheTotalTokensSpec,
			CacheTotalTokensLabel: engineConfig.CacheTotalTokensLabelName,
			CacheOffloadDetection: engineConfig.CacheOffloadDetectionSpec,
			CustomMetrics:         customMetrics,
			RankLabel:             engineConfig.RankLabelName,
			dedupReplicas:         engineConfig.dedupReplicas,
		})
		if err != nil {
			return nil, fmt.Errorf("failed to create mapping for engine %q: %w", engineConfig.Name, err)
		}

		logger.Info("Registered engine mapping", "engine", engineConfig.Name, "mapping", mapping)

		// Register by engine name
		if err := registry.Register(engineConfig.Name, mapping); err != nil {
			return nil, fmt.Errorf("failed to register engine mapping for %q: %w", engineConfig.Name, err)
		}

		// Track the default engine mapping
		if engineConfig.Name == params.DefaultEngine {
			defaultMapping = mapping
		}
	}

	// Validate and register the default engine
	if defaultMapping == nil {
		return nil, fmt.Errorf("defaultEngine %q not found in engineConfigs", params.DefaultEngine)
	}
	if err := registry.Register(DefaultEngineType, defaultMapping); err != nil {
		return nil, fmt.Errorf("failed to register default mapping: %w", err)
	}

	extractor, err := NewCoreMetricsExtractor(registry, params.EngineLabelKey)
	if err != nil {
		return nil, err
	}
	extractor.typedName.Name = name
	extractor.filterByRank = params.FilterByRank
	if params.SyncCrossReplicaState {
		if extractor.exchange, err = newExchange(registry, params.FilterByRank); err != nil {
			return nil, err
		}
	}
	return extractor, nil
}

func parseCustomMetricConfigs(configs []customMetricConfigParams) ([]CustomMetric, []error) {
	metrics := make([]CustomMetric, 0, len(configs))
	var errs []error
	for _, cfg := range configs {
		spec, err := parseStringToSpec(cfg.MetricSpec)
		if err != nil {
			errs = append(errs, fmt.Errorf("customMetrics entry %q metricSpec: %w", cfg.AttributeKey, err))
			continue
		}
		metrics = append(metrics, CustomMetric{
			AttributeKey: cfg.AttributeKey,
			Spec:         spec,
			Aggregation:  cfg.Aggregation,
			Optional:     cfg.Optional,
		})
	}
	return metrics, errs
}

func defaultExtractorParams() *modelServerExtractorParams {
	return &modelServerExtractorParams{
		EngineLabelKey: DefaultEngineTypeLabelKey,
	}
}
