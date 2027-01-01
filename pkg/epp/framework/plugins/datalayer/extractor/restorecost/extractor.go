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

// Package restorecost measures how long each endpoint takes to restore
// offloaded KV cache, from vLLM's KV offload transfer counters.
package restorecost

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"time"

	dto "github.com/prometheus/client_model/go"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrrestorecost "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/restorecost"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/kvcache"
)

const (
	// Each GPU worker adds the bytes and seconds of its part of a finished load
	// from CPU memory into GPU memory.
	loadBytesFamily = "vllm:kv_offload_load_bytes_total"
	loadTimeFamily  = "vllm:kv_offload_load_time_total"
	// Each finished read from a secondary tier into CPU memory, by tier.
	readBytesFamily = "vllm:kv_offload_tiering_read_bytes_total"
	readTimeFamily  = "vllm:kv_offload_tiering_read_time_total"
	tierLabel       = "tier"
	// The size of the CPU tier in bytes and in tokens, as labels.
	configInfoFamily = "vllm:kv_offload_config_info"
	sizeBytesLabel   = "cpu_kv_cache_size_bytes"
	sizeTokensLabel  = "cpu_kv_cache_size_tokens" //#nosec G101 -- metric label name, not a credential

	// decayWindow is the time constant of the averages: a transfer one window
	// older than the latest one weighs e^-1 as much.
	decayWindow = time.Minute
)

var (
	_ fwkplugin.ProducerPlugin                                  = &Extractor{}
	_ fwkdl.PollingExtractor[sourcemetrics.PrometheusMetricMap] = &Extractor{}
	_ sourcemetrics.FamilyReader                                = &Extractor{}
)

// Extractor turns vLLM's KV offload transfer counters into a RestoreCost
// attribute on each endpoint.
type Extractor struct {
	typedName fwkplugin.TypedName
	slot      *fwkdl.Slot[*attrrestorecost.RestoreCost]
}

// Factory instantiates a kv-restore-cost-extractor plugin. It takes no parameters.
func Factory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return &Extractor{
		typedName: fwkplugin.TypedName{Type: attrrestorecost.RestoreCostExtractorType, Name: name},
		slot:      fwkdl.NewSlot[*attrrestorecost.RestoreCost](attrrestorecost.RestoreCostDataKey.WithNonEmptyProducerName(name)),
	}, nil
}

// TypedName returns the type and name of the plugin instance.
func (e *Extractor) TypedName() fwkplugin.TypedName {
	return e.typedName
}

// Produces declares the attribute this extractor publishes.
func (e *Extractor) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{e.slot.DataKey(): attrrestorecost.RestoreCost{}}
}

// MetricFamilies declares the families this extractor reads.
func (e *Extractor) MetricFamilies() []string {
	return []string{loadBytesFamily, loadTimeFamily, readBytesFamily, readTimeFamily, configInfoFamily}
}

// Extract adds the transfers finished since the last scrape to the endpoint's
// RestoreCost. It writes nothing when the scrape holds no change, so an endpoint
// without KV offloading gets no attribute.
func (e *Extractor) Extract(_ context.Context, in fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]) error {
	bytes, err := sumByTier(in.Payload, loadBytesFamily, readBytesFamily)
	if err != nil {
		return err
	}
	seconds, err := sumByTier(in.Payload, loadTimeFamily, readTimeFamily)
	if err != nil {
		return err
	}

	attrs := in.Endpoint.GetAttributes()
	cost, ok := fwkdl.ReadAttribute[*attrrestorecost.RestoreCost](attrs, e.slot.DataKey())
	if !ok {
		cost = &attrrestorecost.RestoreCost{Tiers: map[string]attrrestorecost.TierTransfer{}}
	}
	changed := false
	if perToken, ok := bytesPerToken(in.Payload[configInfoFamily]); ok && perToken != cost.BytesPerToken {
		cost.BytesPerToken = perToken
		changed = true
	}
	scrapeTime := in.ScrapeTime
	if scrapeTime.IsZero() {
		scrapeTime = time.Now()
	}
	for tier, tierSeconds := range seconds {
		if transfer, ok := observe(cost.Tiers[tier], bytes[tier], tierSeconds, scrapeTime); ok {
			cost.Tiers[tier] = transfer
			changed = true
		}
	}
	if changed {
		e.slot.Put(attrs, cost)
	}
	return nil
}

// observe adds the increase of a tier's counters to its average, and reports
// false when there is nothing to add. An increase counts once both counters show
// it, so a scrape that falls between their updates loses nothing. Counters lower
// than the last ones mean that the engine restarted and counts from zero.
func observe(t attrrestorecost.TierTransfer, bytes, seconds float64, scrapeTime time.Time) (attrrestorecost.TierTransfer, bool) {
	addedBytes, addedSeconds := bytes-t.Bytes, seconds-t.Seconds
	if addedBytes < 0 || addedSeconds < 0 {
		addedBytes, addedSeconds = bytes, seconds
	}
	if addedBytes == 0 || addedSeconds == 0 {
		return t, false
	}
	weight := math.Exp(-scrapeTime.Sub(t.UpdatedAt).Seconds() / decayWindow.Seconds())
	return attrrestorecost.TierTransfer{
		Bytes:           bytes,
		Seconds:         seconds,
		UpdatedAt:       scrapeTime,
		WeightedBytes:   weight*t.WeightedBytes + addedBytes,
		WeightedSeconds: weight*t.WeightedSeconds + addedSeconds,
	}, true
}

// sumByTier adds up the samples of all engines: those of the load family under
// kvcache.CPUTier, those of the read family under their tier label.
func sumByTier(families sourcemetrics.PrometheusMetricMap, loadFamily, readFamily string) (map[string]float64, error) {
	sums := map[string]float64{}
	for _, name := range []string{loadFamily, readFamily} {
		for _, m := range families[name].GetMetric() {
			// OpenMetrics text leaves _total out of the TYPE line, so the parser
			// files the sample as untyped. The one that is nil reads zero.
			value := m.GetCounter().GetValue() + m.GetUntyped().GetValue()
			if math.IsNaN(value) || math.IsInf(value, 0) {
				return nil, fmt.Errorf("non-finite metric value %v for %q", value, name)
			}
			tier := kvcache.CPUTier
			if name == readFamily {
				tier = labelValue(m, tierLabel)
			}
			sums[tier] += value
		}
	}
	return sums, nil
}

// bytesPerToken divides the CPU tier's size in bytes by its size in tokens. The
// labels are empty on the series of a secondary tier, and the token label is
// "None" when vLLM does not know it.
func bytesPerToken(configInfo *dto.MetricFamily) (float64, bool) {
	for _, m := range configInfo.GetMetric() {
		bytes, errBytes := strconv.ParseFloat(labelValue(m, sizeBytesLabel), 64)
		tokens, errTokens := strconv.ParseFloat(labelValue(m, sizeTokensLabel), 64)
		if errBytes == nil && errTokens == nil && bytes > 0 && tokens > 0 {
			return bytes / tokens, true
		}
	}
	return 0, false
}

// labelValue returns the value of a label, or "" without it.
func labelValue(m *dto.Metric, name string) string {
	for _, l := range m.GetLabel() {
		if l.GetName() == name {
			return l.GetValue()
		}
	}
	return ""
}
