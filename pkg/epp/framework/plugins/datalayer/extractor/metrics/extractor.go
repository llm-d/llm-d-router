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
	"context"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/go-logr/logr"
	dto "github.com/prometheus/client_model/go"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

const (

	// --- Internal Keys (for Legacy/Gauge Usage) ---
	KVCacheUsagePercentKey = "KVCacheUsagePercent"
	WaitingQueueSizeKey    = "WaitingQueueSize"
	RunningRequestsSizeKey = "RunningRequestsSize"
	ActiveModelsKey        = "ActiveModels"
	WaitingModelsKey       = "WaitingModels"

	// LoRA metrics based on MSP
	LoraInfoRunningAdaptersMetricName = "running_lora_adapters"
	LoraInfoWaitingAdaptersMetricName = "waiting_lora_adapters"
	LoraInfoMaxAdaptersMetricName     = "max_lora"

	CacheConfigBlockSizeInfoMetricName   = "block_size"
	CacheConfigNumGPUBlocksMetricName    = "num_gpu_blocks"
	CacheConfigPrefixMatchUnitMetricName = "prefix_match_unit"
)

var builtinScalarKeys = [...]string{
	WaitingQueueSizeKey,
	attrmetrics.DeferredQueueSizeKey,
	attrmetrics.EffectiveWaitingQueueSizeKey,
	RunningRequestsSizeKey,
	KVCacheUsagePercentKey,
}

// Extractor implements the metrics extraction based on the model
// server protocol standard.
type Extractor struct {
	typedName      fwkplugin.TypedName
	registry       *MappingRegistry
	engineLabelKey string
	filterByRank   bool
	// exchange is nil unless this extractor shares its scrapes across replicas.
	exchange *exchange
	// skippedMetricLogged deduplicates the first V(logutil.DEFAULT) log per
	// configured optional *Spec so missing optional metrics surface config
	// typos without per-scrape log spam or unbounded pod-churn memory growth.
	skippedMetricLogged sync.Map
}

// NewCoreMetricsExtractor returns a new model server protocol (MSP) metrics extractor,
// configured with the given metrics' registry.
func NewCoreMetricsExtractor(registry *MappingRegistry, engineLabelKey string) (*Extractor, error) {
	if registry == nil {
		return nil, errors.New("mapping registry cannot be nil")
	}
	if engineLabelKey == "" {
		engineLabelKey = DefaultEngineTypeLabelKey
	}
	return &Extractor{
		typedName: fwkplugin.TypedName{
			Type: MetricsExtractorType,
			Name: MetricsExtractorType,
		},
		registry:       registry,
		engineLabelKey: engineLabelKey,
	}, nil
}

// TypedName returns the type and name of the metrics.Extractor.
func (ext *Extractor) TypedName() fwkplugin.TypedName {
	return ext.typedName
}

var _ fwkplugin.ProducerPlugin = &Extractor{}

// Produces declares the built-in and custom scalar metric attributes stored in
// the endpoint's AttributeMap as ScalarMetricValue, plus the LoRA adapter maps
// and the scalar samples written into the endpoint's Metrics struct that
// scorers declare as Consumes() dependencies. Declaring all of them lets the
// data-attribute registry and the DAG builder validate the scorers and filters
// that read them.
func (ext *Extractor) Produces() map[fwkplugin.DataKey]any {
	produced := map[fwkplugin.DataKey]any{
		fwkplugin.NewDataKey(ActiveModelsKey, MetricsExtractorType):  map[string]int{},
		fwkplugin.NewDataKey(WaitingModelsKey, MetricsExtractorType): map[string]int{},

		attrmetrics.ScalarSampleDataKey(fwkdl.ScalarFieldWaitingQueueSize):    fwkdl.ScalarSample{},
		attrmetrics.ScalarSampleDataKey(fwkdl.ScalarFieldRunningRequestsSize): fwkdl.ScalarSample{},
		attrmetrics.ScalarSampleDataKey(fwkdl.ScalarFieldKVCacheUsagePercent): fwkdl.ScalarSample{},
	}
	for _, key := range builtinScalarKeys {
		produced[attrmetrics.ScalarMetricDataKey(key)] = attrmetrics.ScalarMetricValue(0)
	}
	for _, mapping := range ext.registry.Mappings() {
		for _, custom := range mapping.CustomMetrics {
			produced[attrmetrics.ScalarMetricDataKey(custom.AttributeKey)] = attrmetrics.ScalarMetricValue(0)
			produced[attrmetrics.CustomScalarSampleDataKey(custom.AttributeKey)] = fwkdl.ScalarSample{}
		}
	}
	return produced
}

var _ sourcemetrics.EngineFamilyReader = &Extractor{}

// MetricFamilies lists the families of every registered engine mapping.
func (ext *Extractor) MetricFamilies() []string {
	mappings := ext.registry.Mappings()
	names := make([]string, 0, len(mappings))
	for _, mapping := range mappings {
		names = append(names, mappingFamilies(mapping)...)
	}
	return names
}

// EngineFamilies lists the families of each registered engine mapping, keyed as Extract
// resolves an endpoint's engine. The default mapping's families are returned as defaults,
// non-nil even when that mapping reads nothing.
func (ext *Extractor) EngineFamilies() (string, []string, map[string][]string) {
	defaults, byEngine := ext.perEngine(mappingFamilies)
	return ext.engineLabelKey, defaults, byEngine
}

// EngineRequiredFamilies lists, per engine as EngineFamilies does, the families of the
// values whose absence fails Extract: queue depth, running requests, KV usage, the
// configured cache info, block size and block count, and the custom metrics not marked
// optional.
func (ext *Extractor) EngineRequiredFamilies() ([]string, map[string][]string) {
	return ext.perEngine(func(m *Mapping) []string {
		var names []string
		for _, spec := range []*Spec{m.TotalQueuedRequests, m.TotalRunningRequests, m.KVCacheUtilization, m.CacheInfo, m.CacheBlockSize, m.CacheNumBlocks} {
			if spec != nil {
				names = append(names, spec.Name)
			}
		}
		for _, custom := range m.CustomMetrics {
			if custom.Spec != nil && !custom.Optional {
				names = append(names, custom.Spec.Name)
			}
		}
		return names
	})
}

// perEngine applies names to each registered mapping. The default mapping's result is returned
// as a non-nil defaults, and nil defaults means no default mapping is registered.
func (ext *Extractor) perEngine(names func(*Mapping) []string) ([]string, map[string][]string) {
	var defaults []string
	engines := ext.registry.ListEngineTypes()
	byEngine := make(map[string][]string, len(engines))
	for _, engine := range engines {
		mapping, ok := ext.registry.Get(engine)
		if !ok {
			continue
		}
		if engine == DefaultEngineType {
			defaults = append([]string{}, names(mapping)...)
			continue
		}
		byEngine[engine] = names(mapping)
	}
	return defaults, byEngine
}

// mappingFamilies lists the families one mapping reads.
func mappingFamilies(mapping *Mapping) []string {
	names := mapping.MetricNames()
	for _, spec := range []*Spec{mapping.CacheBlockSize, mapping.CacheNumBlocks, mapping.CacheTotalTokens, mapping.CacheOffloadDetection} {
		if spec != nil {
			names = append(names, spec.Name)
		}
	}
	return names
}

// Extract transforms the typed metrics payload into endpoint attributes.
func (ext *Extractor) Extract(ctx context.Context, in fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]) error {
	families := in.Payload
	ep := in.Endpoint

	engineType := getEngineTypeFromEndpoint(ep, ext.engineLabelKey)
	mapping, ok := ext.registry.Get(engineType)
	if !ok {
		return fmt.Errorf("no mapping found for engine type %q and no default mapping registered", engineType)
	}
	var rank rankFilter
	if meta := ep.GetMetadata(); meta != nil && (meta.RankByHeader || ext.filterByRank) && mapping.RankLabel != "" {
		rank = rankFilter{label: mapping.RankLabel, value: strconv.Itoa(meta.RankIndex)}
	}

	// UpdateTime and every sample this scrape observes share one timestamp:
	// when the payload was fetched, which a scrape shared between endpoints
	// (sharedScrapeTTL) puts before this extraction.
	scrapeTime := in.ScrapeTime
	if scrapeTime.IsZero() {
		scrapeTime = time.Now()
	}
	var shared *sharedEndpoint
	var observed []observation
	if ext.exchange != nil {
		if shared = ext.exchange.lockEndpoint(ep); shared != nil {
			defer shared.mu.Unlock()
			if scrapeTime.Before(ep.GetMetrics().UpdateTime) {
				return nil // a peer's later scrape was applied
			}
			observed = make([]observation, valueCount(mapping))
		}
	}
	observe := func(metric builtinMetric, value float64) {
		if observed != nil {
			observed[metric] = observation{Valid: true, Value: value}
		}
	}

	var errs []error
	current := ep.GetMetrics()
	// Published maps are read-only. populateLoRAMetrics replaces both
	// maps before writing any adapters.
	clone := *current
	updated := false
	samples := fwkdl.NewScalarSampleUpdate(clone.ScalarSamples, mapping, scrapeTime, len(mapping.CustomMetrics))

	dedupShardLabel := mapping.dedupShardLabel()
	logger := log.FromContext(ctx)
	trace := logger.V(logutil.TRACE)

	if spec := mapping.TotalQueuedRequests; spec != nil { // extract queued requests
		if value, err := spec.aggregateSeries(families, aggregateSum, rank, dedupShardLabel); err != nil {
			errs = append(errs, err)
		} else {
			clone.WaitingQueueSize = int(value)
			ext.putBuiltinScalarAttribute(ep, mapping, WaitingQueueSizeKey, value)
			samples.Observe(fwkdl.ScalarFieldWaitingQueueSize, value)
			observe(waitingQueue, value)
			if deferred := mapping.DeferredQueuedRequests; deferred != nil {
				deferredValue, err := deferred.aggregateSeries(families, aggregateSum, rank, dedupShardLabel)
				if err != nil {
					deferredValue = 0
					ext.logSkippedOptionalMetric(logger, trace, ep, engineType, "DeferredQueuedRequests", deferred, err)
				}
				ext.putBuiltinScalarAttribute(ep, mapping, attrmetrics.DeferredQueueSizeKey, deferredValue)
				observe(deferredQueue, deferredValue)
			}
			updated = true
		}
	}

	if spec := mapping.TotalRunningRequests; spec != nil { // extract running requests
		if value, err := spec.aggregateSeries(families, aggregateSum, rank, dedupShardLabel); err != nil {
			errs = append(errs, err)
		} else {
			clone.RunningRequestsSize = int(value)
			ext.putBuiltinScalarAttribute(ep, mapping, RunningRequestsSizeKey, value)
			samples.Observe(fwkdl.ScalarFieldRunningRequestsSize, value)
			observe(runningRequests, value)
			updated = true
		}
	}

	if spec := mapping.KVCacheUtilization; spec != nil { // extract KV cache usage
		if value, err := spec.aggregateMetric(families, aggregateMax, rank); err != nil {
			errs = append(errs, err)
		} else {
			clone.KVCacheUsagePercent = value
			ext.putBuiltinScalarAttribute(ep, mapping, KVCacheUsagePercentKey, value)
			samples.Observe(fwkdl.ScalarFieldKVCacheUsagePercent, value)
			observe(kvCacheUsage, value)
			updated = true
		}
	}

	if spec := mapping.LoraRequestInfo; spec != nil { // extract LoRA-specific metrics
		if metric := spec.getLatestMetric(families, rank); metric != nil {
			populateLoRAMetrics(&clone, metric, &errs)
			observe(adapters, float64(clone.MaxActiveModels))
			updated = true
		}
	}

	// Cache capacity metrics (CacheInfo, CacheBlockSize, CacheNumBlocks) are
	// optional across engine versions: an absent family or unmatched series
	// leaves existing fields unchanged without emitting an extraction error
	// (logging once at DEFAULT verbosity to aid config debugging), while
	// malformed values (such as NaN/Inf, unsupported types, or invalid labels)
	// still fail extraction.
	if spec := mapping.CacheInfo; spec != nil { // extract CacheInfo-specific metrics (labels)
		metric, err := spec.getLatestMetric(families, rank)
		if err != nil {
			if !errors.Is(err, errMetricNotFound) {
				errs = append(errs, err)
			} else {
				ext.logSkippedOptionalMetric(logger, trace, ep, engineType, "CacheInfo", spec, err)
			}
		} else if metric != nil {
			blockSizeLabel := mapping.CacheBlockSizeLabel
			if blockSizeLabel == "" {
				blockSizeLabel = CacheConfigBlockSizeInfoMetricName
			}
			numBlocksLabel := mapping.CacheNumBlocksLabel
			if numBlocksLabel == "" {
				numBlocksLabel = CacheConfigNumGPUBlocksMetricName
			}
			populateCacheInfoMetrics(&clone, metric, blockSizeLabel, numBlocksLabel, &errs)
			observe(blockSize, float64(clone.CacheBlockSize))
			observe(prefixMatchUnit, float64(clone.CachePrefixMatchUnit))
			observe(numBlocks, float64(clone.CacheNumBlocks))
			updated = true
		}
	}

	if spec := mapping.CacheBlockSize; spec != nil { // extract block size as direct gauge value
		if metric, err := spec.getLatestMetric(families, rank); err != nil {
			if !errors.Is(err, errMetricNotFound) {
				errs = append(errs, err)
			} else {
				ext.logSkippedOptionalMetric(logger, trace, ep, engineType, "CacheBlockSize", spec, err)
			}
		} else {
			clone.CacheBlockSize = int(extractValue(metric))
			observe(blockSize, float64(clone.CacheBlockSize))
			updated = true
		}
	}

	if spec := mapping.CacheNumBlocks; spec != nil { // extract num GPU blocks as direct gauge value
		if metric, err := spec.getLatestMetric(families, rank); err != nil {
			if !errors.Is(err, errMetricNotFound) {
				errs = append(errs, err)
			} else {
				ext.logSkippedOptionalMetric(logger, trace, ep, engineType, "CacheNumBlocks", spec, err)
			}
		} else {
			clone.CacheNumBlocks = int(extractValue(metric))
			observe(numBlocks, float64(clone.CacheNumBlocks))
			updated = true
		}
	}

	// The offload tier's capacity and the offload signal are optional: an engine
	// reports them only when offloading is configured, and some only after the
	// first request, so an absent family is neither an error nor a reset.
	if spec := mapping.CacheTotalTokens; spec != nil {
		if tokens, ok, skipErr := spec.maxValueReason(families, mapping.CacheTotalTokensLabel, rank); ok {
			clone.KvCacheMaxTokenCapacity = tokens
			observe(tokenCapacity, float64(tokens))
			updated = true
		} else if skipErr != nil {
			ext.logSkippedOptionalMetric(logger, trace, ep, engineType, "CacheTotalTokens", spec, skipErr)
		}
	}

	if spec := mapping.CacheOffloadDetection; spec != nil {
		// A positive value rather than the family's presence: vLLM registers its
		// transfer counters at zero on startup, before the capacity label exists.
		detected, ok, skipErr := spec.hasPositiveValueReason(families, rank)
		if skipErr != nil {
			ext.logSkippedOptionalMetric(logger, trace, ep, engineType, "CacheOffloadDetection", spec, skipErr)
		}
		if ok {
			if detected {
				observe(offloadDetected, 1)
			} else {
				observe(offloadDetected, 0)
			}
			if detected != clone.KvCacheOffloadDetected {
				clone.KvCacheOffloadDetected = detected
				updated = true
			}
		}
	}

	for i, custom := range mapping.CustomMetrics {
		var value float64
		var err error
		if custom.Aggregation == metricAggregationSum {
			value, err = custom.Spec.aggregateMetric(families, aggregateSum, rank)
		} else {
			var metric *dto.Metric
			metric, err = custom.Spec.getLatestMetric(families, rank)
			if err == nil {
				value = extractValue(metric)
			}
		}
		if err != nil {
			if !custom.Optional {
				errs = append(errs, fmt.Errorf("customMetrics entry %q: %w", custom.AttributeKey, err))
			} else {
				ext.logSkippedOptionalMetric(logger, trace, ep, engineType, custom.AttributeKey, custom.Spec, err)
			}
			continue
		}
		ext.putScalarAttribute(ep, custom.AttributeKey, value)
		samples.ObserveCustom(custom.AttributeKey, value)
		observe(builtinMetrics+builtinMetric(i), value)
		updated = true
	}

	// A mapping change discards the samples even when the scrape observed
	// nothing, so they never describe the metrics of another mapping.
	clone.ScalarSamples = samples.Result()
	ext.putEffectiveWaitingQueueSize(ep, mapping, &clone)
	if updated {
		// A new observation keeps an endpoint fresh even when its values match.
		clone.UpdateTime = scrapeTime
		// Guarded: this runs per endpoint per scrape tick, and the logger
		// construction, MetricNames slice, and boxed args all allocate even
		// when TRACE is off.
		if trace.Enabled() {
			trace.Info("Refreshed metrics",
				"endpoint", ep.GetMetadata().ID,
				"metrics", mapping.MetricNames(),
				"updated", &clone,
			)
		}
	}
	if updated || clone.ScalarSamples != current.ScalarSamples {
		ep.UpdateMetrics(&clone)
	}
	if shared != nil {
		if updated {
			shared.publish(ext.exchange, mapping, &clone, observed)
		} else if clone.ScalarSamples != current.ScalarSamples {
			shared.use(mapping)
		}
	}

	if len(errs) != 0 {
		return errors.Join(errs...)
	}
	return nil
}

// logSkippedOptionalMetric logs the first skip for a given configured optional
// *Spec at DEFAULT verbosity so config typos (metric name/label mismatches) are
// visible without per-scrape log spam; subsequent skips log at TRACE.
func (ext *Extractor) logSkippedOptionalMetric(
	logger, trace logr.Logger,
	ep fwkdl.Endpoint,
	engineType, field string,
	spec *Spec,
	err error,
) {
	if spec != nil {
		if _, loaded := ext.skippedMetricLogged.LoadOrStore(spec, struct{}{}); !loaded {
			if defaultLog := logger.V(logutil.DEFAULT); defaultLog.Enabled() {
				endpointID := ""
				if md := ep.GetMetadata(); md != nil {
					endpointID = md.ID.String()
				}
				defaultLog.Info("Optional metric not extracted; suppressing further logs at this verbosity for this spec",
					"engine", engineType,
					"endpoint", endpointID,
					"field", field,
					"spec", spec.Name,
					"reason", err.Error(),
				)
			}
			return
		}
	}
	if trace.Enabled() {
		specName := ""
		if spec != nil {
			specName = spec.Name
		}
		trace.Info("Skipped optional metric", "field", field, "spec", specName, "reason", err.Error())
	}
}

// putBuiltinScalarAttribute writes a built-in scalar metric to the endpoint's
// attribute map unless a customMetrics entry owns that attributeKey. Skipping
// the built-in write keeps a failed custom scrape from falling back to the
// built-in value and overwriting the custom metric's last-known value.
func (ext *Extractor) putBuiltinScalarAttribute(ep fwkdl.Endpoint, mapping *Mapping, key string, value float64) {
	if mapping.hasCustomMetric(key) {
		return
	}
	ext.putScalarAttribute(ep, key, value)
}

// putEffectiveWaitingQueueSize derives the attribute from m and the published
// DeferredQueueSize, so call it after both are up to date. It writes nothing
// until the current mapping has observed the waiting queue.
func (ext *Extractor) putEffectiveWaitingQueueSize(ep fwkdl.Endpoint, mapping *Mapping, m *fwkdl.Metrics) {
	if _, observed := m.ScalarSample(fwkdl.ScalarFieldWaitingQueueSize); !observed {
		return
	}
	ext.putBuiltinScalarAttribute(ep, mapping, attrmetrics.EffectiveWaitingQueueSizeKey,
		attrmetrics.EffectiveWaitingQueueSize(m.WaitingQueueSize, ep.GetAttributes()))
}

func (ext *Extractor) putScalarAttribute(ep fwkdl.Endpoint, key string, value float64) {
	attrs := ep.GetAttributes()
	dk := attrmetrics.ScalarMetricDataKey(key)
	if prev, ok := attrmetrics.ReadScalarMetricValue(attrs, dk); ok && math.Float64bits(float64(prev)) == math.Float64bits(value) {
		return
	}
	slot := ext.registry.scalarSlots[key]
	if slot == nil {
		// A mapping can be edited after registration. Keep the shared table read-only.
		slot = fwkdl.NewSlot[attrmetrics.ScalarMetricValue](dk)
	}
	slot.Put(attrs, attrmetrics.ScalarMetricValue(value))
}

// getEngineTypeFromEndpoint extracts the engine type from endpoint metadata labels.
func getEngineTypeFromEndpoint(ep fwkdl.Endpoint, labelKey string) string {
	meta := ep.GetMetadata()
	if meta == nil || meta.Labels == nil {
		return DefaultEngineType
	}

	engineType, ok := meta.Labels[labelKey]
	if !ok || engineType == "" {
		return DefaultEngineType
	}

	return engineType
}

// populateLoRAMetrics updates the metrics with LoRA adapter info from the metric labels.
func populateLoRAMetrics(clone *fwkdl.Metrics, metric *dto.Metric, errs *[]error) {
	clone.ActiveModels = map[string]int{}
	clone.WaitingModels = map[string]int{}

	for _, label := range metric.GetLabel() {
		switch label.GetName() {
		case LoraInfoRunningAdaptersMetricName:
			addAdapters(clone.ActiveModels, label.GetValue())
		case LoraInfoWaitingAdaptersMetricName:
			addAdapters(clone.WaitingModels, label.GetValue())
		case LoraInfoMaxAdaptersMetricName:
			if label.GetValue() != "" {
				if val, err := strconv.Atoi(label.GetValue()); err == nil {
					clone.MaxActiveModels = val
				} else {
					*errs = append(*errs, err)
				}
			}
		}
	}
}

// populateCacheInfoMetrics updates the metrics with cache info from the metric labels.
// blockSizeLabelName and numBlocksLabelName allow engines to carry the values under
// label names other than "block_size" and "num_gpu_blocks".
func populateCacheInfoMetrics(clone *fwkdl.Metrics, metric *dto.Metric, blockSizeLabelName, numBlocksLabelName string, errs *[]error) {
	clone.CacheBlockSize = 0
	clone.CachePrefixMatchUnit = 0
	for _, label := range metric.GetLabel() {
		switch label.GetName() {
		case blockSizeLabelName:
			if label.GetValue() != "" {
				if val, err := strconv.Atoi(label.GetValue()); err == nil {
					clone.CacheBlockSize = val
				} else {
					*errs = append(*errs, err)
				}
			}
		case numBlocksLabelName:
			if label.GetValue() != "" {
				if val, err := strconv.Atoi(label.GetValue()); err == nil {
					clone.CacheNumBlocks = val
				} else {
					*errs = append(*errs, err)
				}
			}
		case CacheConfigPrefixMatchUnitMetricName:
			if label.GetValue() != "" && label.GetValue() != "None" {
				if val, err := strconv.Atoi(label.GetValue()); err == nil {
					clone.CachePrefixMatchUnit = val
				} else {
					*errs = append(*errs, err)
				}
			}
		}
	}
}

// addAdapters splits a comma-separated adapter list and stores keys with default value 0.
func addAdapters(m map[string]int, csv string) {
	for name := range strings.SplitSeq(csv, ",") {
		if trimmed := strings.TrimSpace(name); trimmed != "" {
			m[trimmed] = 0
		}
	}
}
