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

package metrics

import (
	"math"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

const (
	sampleCustomKey      = "custom_gauge"
	sampleCustomMetric   = "vllm:custom_gauge"
	sampleOptionalKey    = "optional_gauge"
	sampleOptionalMetric = "vllm:optional_gauge"
)

func newSampleExtractor(t *testing.T) *Extractor {
	t.Helper()
	registry := NewMappingRegistry()
	mapping, err := NewMappingFromConfig(MappingConfig{
		Queue:   defaultTotalQueuedRequestsMetric,
		Running: defaultTotalRunningRequestsMetric,
		KVUsage: defaultKvCacheUsagePercentageMetric,
		CustomMetrics: []CustomMetric{
			{AttributeKey: sampleCustomKey, Spec: mustSpec(t, sampleCustomMetric)},
			{AttributeKey: sampleOptionalKey, Spec: mustSpec(t, sampleOptionalMetric), Optional: true},
		},
	})
	require.NoError(t, err)
	require.NoError(t, registry.Register(DefaultEngineType, mapping))
	extractor, err := NewCoreMetricsExtractor(registry, "")
	require.NoError(t, err)
	return extractor
}

// extractAfterTick runs one scrape after the wall clock has advanced, so
// consecutive scrapes have distinct times.
func extractAfterTick(t *testing.T, extractor *Extractor, ep fwkdl.Endpoint, data sourcemetrics.PrometheusMetricMap) error {
	t.Helper()
	if prev := ep.GetMetrics().UpdateTime; !prev.IsZero() {
		for !time.Now().After(prev) {
			time.Sleep(time.Millisecond)
		}
	}
	return extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep})
}

func scalarSample(t *testing.T, ep fwkdl.Endpoint, field fwkdl.ScalarField) fwkdl.ScalarSample {
	t.Helper()
	sample, ok := ep.GetMetrics().ScalarSample(field)
	require.True(t, ok, "expected a sample for %v", field)
	return sample
}

func customSample(t *testing.T, ep fwkdl.Endpoint, attributeKey string) fwkdl.ScalarSample {
	t.Helper()
	sample, ok := ep.GetMetrics().CustomScalarSample(attributeKey)
	require.True(t, ok, "expected a custom sample for %q", attributeKey)
	return sample
}

func TestExtractorRecordsScalarSamples(t *testing.T) {
	extractor := newSampleExtractor(t)
	ep := fwkdl.NewEndpoint(nil, nil)
	full := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    gaugeFamily(5),
		defaultTotalRunningRequestsMetric:   gaugeFamily(2),
		defaultKvCacheUsagePercentageMetric: gaugeFamily(0.4),
		sampleCustomMetric:                  gaugeFamily(9),
	}

	// Present: each observed metric records its value and the scrape time.
	require.NoError(t, extractAfterTick(t, extractor, ep, full))
	first := ep.GetMetrics().UpdateTime
	require.False(t, first.IsZero())
	assert.Equal(t, fwkdl.ScalarSample{Value: 5, ScrapeTime: first}, scalarSample(t, ep, fwkdl.ScalarFieldWaitingQueueSize))
	assert.Equal(t, fwkdl.ScalarSample{Value: 2, ScrapeTime: first}, scalarSample(t, ep, fwkdl.ScalarFieldRunningRequestsSize))
	assert.Equal(t, fwkdl.ScalarSample{Value: 0.4, ScrapeTime: first}, scalarSample(t, ep, fwkdl.ScalarFieldKVCacheUsagePercent))
	assert.Equal(t, fwkdl.ScalarSample{Value: 9, ScrapeTime: first}, customSample(t, ep, sampleCustomKey))
	_, ok := ep.GetMetrics().CustomScalarSample(sampleOptionalKey)
	assert.False(t, ok, "a configured metric never observed has no sample")

	// Unchanged but present: the value is the same and the scrape time advances.
	require.NoError(t, extractAfterTick(t, extractor, ep, full))
	second := ep.GetMetrics().UpdateTime
	require.True(t, second.After(first))
	assert.Equal(t, fwkdl.ScalarSample{Value: 5, ScrapeTime: second}, scalarSample(t, ep, fwkdl.ScalarFieldWaitingQueueSize))
	assert.Equal(t, fwkdl.ScalarSample{Value: 9, ScrapeTime: second}, customSample(t, ep, sampleCustomKey))

	// Partial scrape: the queue and custom metrics are missing and KV usage is
	// NaN. Only the running-request sample advances.
	partial := sourcemetrics.PrometheusMetricMap{
		defaultTotalRunningRequestsMetric:   gaugeFamily(3),
		defaultKvCacheUsagePercentageMetric: gaugeFamily(math.NaN()),
	}
	require.Error(t, extractAfterTick(t, extractor, ep, partial))
	third := ep.GetMetrics().UpdateTime
	require.True(t, third.After(second))
	queue := scalarSample(t, ep, fwkdl.ScalarFieldWaitingQueueSize)
	assert.Equal(t, fwkdl.ScalarSample{Value: 5, ScrapeTime: second}, queue)
	assert.True(t, queue.ScrapeTime.Before(third), "a sample older than UpdateTime shows a later scrape lacked it")
	assert.Equal(t, fwkdl.ScalarSample{Value: 3, ScrapeTime: third}, scalarSample(t, ep, fwkdl.ScalarFieldRunningRequestsSize))
	assert.Equal(t, fwkdl.ScalarSample{Value: 0.4, ScrapeTime: second}, scalarSample(t, ep, fwkdl.ScalarFieldKVCacheUsagePercent))
	assert.Equal(t, fwkdl.ScalarSample{Value: 9, ScrapeTime: second}, customSample(t, ep, sampleCustomKey))
	// Existing fields and attributes keep their last-known value.
	assert.Equal(t, 5, ep.GetMetrics().WaitingQueueSize)
	assertScalarMetric(t, ep, WaitingQueueSizeKey, 5)
	assertScalarMetric(t, ep, sampleCustomKey, 9)

	// Invalid values: infinities and a family with no series leave every
	// sample, and UpdateTime, unchanged.
	before := ep.GetMetrics().ScalarSamples
	invalid := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    {Type: dto.MetricType_GAUGE.Enum()},
		defaultTotalRunningRequestsMetric:   gaugeFamily(math.Inf(1)),
		defaultKvCacheUsagePercentageMetric: gaugeFamily(math.Inf(-1)),
		sampleCustomMetric:                  gaugeFamily(math.NaN()),
	}
	require.Error(t, extractAfterTick(t, extractor, ep, invalid))
	assert.Equal(t, third, ep.GetMetrics().UpdateTime)
	assert.Same(t, before, ep.GetMetrics().ScalarSamples)

	// Missing after present and failed polls age out the same way: neither
	// advances the queue sample, so it stops being fresh once maxAge passes.
	maxAge := 20 * time.Millisecond
	time.Sleep(maxAge)
	queue = scalarSample(t, ep, fwkdl.ScalarFieldWaitingQueueSize)
	assert.False(t, queue.FreshWithin(maxAge))
	assert.True(t, queue.FreshWithin(time.Hour))
	running := scalarSample(t, ep, fwkdl.ScalarFieldRunningRequestsSize)
	assert.Equal(t, third, running.ScrapeTime)
	assert.False(t, running.FreshWithin(maxAge))
}

func TestExtractorDiscardsScalarSamplesOnMappingChange(t *testing.T) {
	registry := NewMappingRegistry()
	vllm, err := NewMapping(defaultTotalQueuedRequestsMetric, defaultTotalRunningRequestsMetric, "", "", "")
	require.NoError(t, err)
	require.NoError(t, registry.Register(DefaultEngineType, vllm))
	sglang, err := NewMapping("sglang:num_queue_reqs", "sglang:num_running_reqs", "", "", "")
	require.NoError(t, err)
	require.NoError(t, registry.Register("sglang", sglang))
	extractor, err := NewCoreMetricsExtractor(registry, "")
	require.NoError(t, err)

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Labels: map[string]string{DefaultEngineTypeLabelKey: "vllm"},
	}, nil)
	vllmData := sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:  gaugeFamily(4),
		defaultTotalRunningRequestsMetric: gaugeFamily(1),
	}
	require.NoError(t, extractAfterTick(t, extractor, ep, vllmData))
	scalarSample(t, ep, fwkdl.ScalarFieldWaitingQueueSize)

	// An engine type without a mapping falls back to the same default mapping,
	// so its samples are kept.
	ep.UpdateMetadata(&fwkdl.EndpointMetadata{Labels: map[string]string{DefaultEngineTypeLabelKey: "unknown"}})
	require.Error(t, extractAfterTick(t, extractor, ep, sourcemetrics.PrometheusMetricMap{}))
	scalarSample(t, ep, fwkdl.ScalarFieldWaitingQueueSize)

	// A different mapping discards the samples even when its scrape observes
	// nothing, and leaves UpdateTime unchanged.
	updated := ep.GetMetrics().UpdateTime
	ep.UpdateMetadata(&fwkdl.EndpointMetadata{Labels: map[string]string{DefaultEngineTypeLabelKey: "sglang"}})
	require.Error(t, extractAfterTick(t, extractor, ep, vllmData))
	assert.Nil(t, ep.GetMetrics().ScalarSamples)
	assert.Equal(t, updated, ep.GetMetrics().UpdateTime)

	require.Error(t, extractAfterTick(t, extractor, ep, sourcemetrics.PrometheusMetricMap{
		"sglang:num_queue_reqs": gaugeFamily(7),
	}))
	assert.Equal(t, 7.0, scalarSample(t, ep, fwkdl.ScalarFieldWaitingQueueSize).Value)
	_, ok := ep.GetMetrics().ScalarSample(fwkdl.ScalarFieldRunningRequestsSize)
	assert.False(t, ok, "a sample recorded under the previous mapping is gone")
}

func TestExtractorKeepsStandardAndCustomSamplesApart(t *testing.T) {
	// A customMetrics entry that reuses a built-in attributeKey owns the
	// attribute, while the built-in spec keeps its own sample.
	registry := NewMappingRegistry()
	mapping, err := NewMappingFromConfig(MappingConfig{
		Queue: defaultTotalQueuedRequestsMetric,
		CustomMetrics: []CustomMetric{
			{AttributeKey: WaitingQueueSizeKey, Spec: mustSpec(t, sampleCustomMetric)},
		},
	})
	require.NoError(t, err)
	require.NoError(t, registry.Register(DefaultEngineType, mapping))
	extractor, err := NewCoreMetricsExtractor(registry, "")
	require.NoError(t, err)

	ep := fwkdl.NewEndpoint(nil, nil)
	require.NoError(t, extractAfterTick(t, extractor, ep, sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric: gaugeFamily(3),
		sampleCustomMetric:               gaugeFamily(11),
	}))
	assert.Equal(t, 3.0, scalarSample(t, ep, fwkdl.ScalarFieldWaitingQueueSize).Value)
	assert.Equal(t, 11.0, customSample(t, ep, WaitingQueueSizeKey).Value)
	assert.NotEqual(t, attrmetrics.ScalarSampleDataKey(fwkdl.ScalarFieldWaitingQueueSize),
		attrmetrics.CustomScalarSampleDataKey(WaitingQueueSizeKey))
}

func TestExtractorProducesScalarSampleKeys(t *testing.T) {
	produced := newSampleExtractor(t).Produces()
	for _, field := range []fwkdl.ScalarField{
		fwkdl.ScalarFieldWaitingQueueSize,
		fwkdl.ScalarFieldRunningRequestsSize,
		fwkdl.ScalarFieldKVCacheUsagePercent,
	} {
		assert.IsType(t, fwkdl.ScalarSample{}, produced[attrmetrics.ScalarSampleDataKey(field)], field.String())
	}
	for _, key := range []string{sampleCustomKey, sampleOptionalKey} {
		assert.IsType(t, fwkdl.ScalarSample{}, produced[attrmetrics.CustomScalarSampleDataKey(key)], key)
		assert.IsType(t, attrmetrics.ScalarMetricValue(0), produced[attrmetrics.ScalarMetricDataKey(key)], key)
	}
}

func TestExtractorRecordsNoSampleForNonScalarCustomMetric(t *testing.T) {
	// A customMetrics entry naming a histogram or summary family is an extract
	// error, so it records no sample and keeps the last valid one.
	extractor := newSampleExtractor(t)
	ep := fwkdl.NewEndpoint(nil, nil)
	require.NoError(t, extractAfterTick(t, extractor, ep, sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    gaugeFamily(5),
		defaultTotalRunningRequestsMetric:   gaugeFamily(2),
		defaultKvCacheUsagePercentageMetric: gaugeFamily(0.4),
		sampleCustomMetric:                  gaugeFamily(9),
	}))
	first := ep.GetMetrics().UpdateTime

	histogram := &dto.MetricFamily{
		Type:   dto.MetricType_HISTOGRAM.Enum(),
		Metric: []*dto.Metric{{Histogram: &dto.Histogram{}}},
	}
	summary := &dto.MetricFamily{
		Type:   dto.MetricType_SUMMARY.Enum(),
		Metric: []*dto.Metric{{Summary: &dto.Summary{}}},
	}
	err := extractAfterTick(t, extractor, ep, sourcemetrics.PrometheusMetricMap{
		defaultTotalQueuedRequestsMetric:    gaugeFamily(6),
		defaultTotalRunningRequestsMetric:   gaugeFamily(2),
		defaultKvCacheUsagePercentageMetric: gaugeFamily(0.4),
		sampleCustomMetric:                  histogram,
		sampleOptionalMetric:                summary,
	})
	require.ErrorContains(t, err, "unsupported metric type HISTOGRAM")
	require.True(t, ep.GetMetrics().UpdateTime.After(first))
	assert.Equal(t, fwkdl.ScalarSample{Value: 9, ScrapeTime: first}, customSample(t, ep, sampleCustomKey))
	assertScalarMetric(t, ep, sampleCustomKey, 9)
	_, ok := ep.GetMetrics().CustomScalarSample(sampleOptionalKey)
	assert.False(t, ok, "an optional summary family records no sample")
}

func TestExtractorScalarSamplesConcurrentReads(t *testing.T) {
	// Request paths read the snapshot while a scrape builds the next one from
	// it. Run with -race: a scrape that writes into the custom samples it
	// shares with the published snapshot is a data race.
	extractor := newSampleExtractor(t)
	ep := fwkdl.NewEndpoint(nil, nil)
	const scrapes = 300

	var wg sync.WaitGroup
	done := make(chan struct{})
	wg.Add(1)
	go func() {
		defer wg.Done()
		defer close(done)
		for i := range scrapes {
			_ = extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Endpoint: ep,
				Payload: sourcemetrics.PrometheusMetricMap{
					defaultTotalQueuedRequestsMetric: gaugeFamily(float64(i)),
					sampleCustomMetric:               gaugeFamily(float64(i)),
					sampleOptionalMetric:             gaugeFamily(float64(i)),
				},
			})
		}
	}()

	reads := 0
	for running := true; running; {
		select {
		case <-done:
			running = false
		default:
		}
		metrics := ep.GetMetrics()
		custom, okCustom := metrics.CustomScalarSample(sampleCustomKey)
		optional, okOptional := metrics.Clone().CustomScalarSample(sampleOptionalKey)
		queue, _ := metrics.ScalarSample(fwkdl.ScalarFieldWaitingQueueSize)
		_ = metrics.ScalarSamples.String()
		if okCustom && okOptional {
			// One snapshot holds the values of one scrape.
			require.Equal(t, custom, optional)
			require.Equal(t, custom, queue)
			reads++
		}
	}
	wg.Wait()
	assert.Equal(t, float64(scrapes-1), customSample(t, ep, sampleCustomKey).Value)
	t.Logf("%d consistent snapshot reads", reads)
}

type recordingEndpoint struct {
	fwkdl.Endpoint
	fwkdl.AttributeMap
	writes int
}

func (ep *recordingEndpoint) GetAttributes() fwkdl.AttributeMap { return ep }

func (ep *recordingEndpoint) Put(key fwkplugin.DataKey, value fwkdl.Cloneable) {
	ep.writes++
	fwkdl.NewRawSlot(key).Put(ep.AttributeMap, value)
}

func TestExtractorUnchangedScrapeFreshness(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		extractor := newSampleExtractor(t)
		server := fwkdl.NewEndpoint(nil, nil)
		ep := &recordingEndpoint{Endpoint: server, AttributeMap: server.GetAttributes()}
		in := fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Endpoint: ep,
			Payload: sourcemetrics.PrometheusMetricMap{
				defaultTotalQueuedRequestsMetric:    gaugeFamily(5),
				defaultTotalRunningRequestsMetric:   gaugeFamily(2),
				defaultKvCacheUsagePercentageMetric: gaugeFamily(0.4),
				sampleCustomMetric:                  gaugeFamily(0),
			},
		}
		require.NoError(t, extractor.Extract(t.Context(), in))
		first := ep.GetMetrics()
		require.Equal(t, 4, ep.writes)
		assertScalarMetric(t, ep, sampleCustomKey, 0)

		<-time.After(2 * time.Second)
		require.Greater(t, time.Since(first.UpdateTime), time.Second)
		ep.writes = 0
		require.NoError(t, extractor.Extract(t.Context(), in))
		require.Zero(t, ep.writes)
		fresh := ep.GetMetrics()
		require.True(t, fresh.UpdateTime.Equal(time.Now()))
		require.True(t, fresh.UpdateTime.After(first.UpdateTime))
		queue := scalarSample(t, ep, fwkdl.ScalarFieldWaitingQueueSize)
		require.True(t, queue.ScrapeTime.Equal(fresh.UpdateTime))
		require.True(t, queue.FreshWithin(time.Second))
		require.True(t, customSample(t, ep, sampleCustomKey).FreshWithin(time.Second))
		old, ok := first.ScalarSample(fwkdl.ScalarFieldWaitingQueueSize)
		require.True(t, ok)
		require.False(t, old.FreshWithin(time.Second))

		in.Payload[sampleCustomMetric] = gaugeFamily(math.Copysign(0, -1))
		require.NoError(t, extractor.Extract(t.Context(), in))
		require.Equal(t, 1, ep.writes)
		value, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.ScalarMetricDataKey(sampleCustomKey))
		require.True(t, ok)
		require.True(t, math.Signbit(float64(value)))
		require.True(t, math.Signbit(customSample(t, ep, sampleCustomKey).Value))

		in.Payload = nil
		before := ep.GetMetrics()
		require.Error(t, extractor.Extract(t.Context(), in))
		require.Same(t, before, ep.GetMetrics())
	})
}

func TestExtractorPreservesPublishedAdapters(t *testing.T) {
	mapping, err := NewMapping(defaultTotalQueuedRequestsMetric, "", "", defaultLoraInfoMetric, "")
	require.NoError(t, err)
	registry := NewMappingRegistry()
	require.NoError(t, registry.Register(DefaultEngineType, mapping))
	extractor, err := NewCoreMetricsExtractor(registry, "")
	require.NoError(t, err)
	ep := fwkdl.NewEndpoint(nil, nil)
	in := fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Endpoint: ep,
		Payload: sourcemetrics.PrometheusMetricMap{
			defaultTotalQueuedRequestsMetric: gaugeFamily(1),
			defaultLoraInfoMetric:            familyOf(labeledGauge(1, LoraInfoRunningAdaptersMetricName, "a", LoraInfoWaitingAdaptersMetricName, "b")),
		},
	}
	require.NoError(t, extractor.Extract(t.Context(), in))
	first := ep.GetMetrics()
	delete(in.Payload, defaultLoraInfoMetric)
	require.NoError(t, extractor.Extract(t.Context(), in))
	require.Contains(t, ep.GetMetrics().ActiveModels, "a")
	require.Contains(t, ep.GetMetrics().WaitingModels, "b")

	in.Payload[defaultLoraInfoMetric] = familyOf(labeledGauge(2, LoraInfoRunningAdaptersMetricName, "c"))
	require.NoError(t, extractor.Extract(t.Context(), in))
	require.Equal(t, map[string]int{"c": 0}, ep.GetMetrics().ActiveModels)
	require.Empty(t, ep.GetMetrics().WaitingModels)
	require.Equal(t, map[string]int{"a": 0}, first.ActiveModels)
	require.Equal(t, map[string]int{"b": 0}, first.WaitingModels)
}

func TestExtractorPrebuildsScalarSlots(t *testing.T) {
	extractor := newSampleExtractor(t)
	// A successful write alone cannot detect a missing slot because of the fallback.
	var declared []fwkplugin.DataKey
	for key, value := range extractor.Produces() {
		if _, ok := value.(attrmetrics.ScalarMetricValue); ok {
			declared = append(declared, key)
		}
	}
	prepared := make([]fwkplugin.DataKey, 0, len(extractor.registry.scalarSlots))
	for key, slot := range extractor.registry.scalarSlots {
		require.Equal(t, attrmetrics.ScalarMetricDataKey(key), slot.DataKey())
		prepared = append(prepared, slot.DataKey())
	}
	assert.ElementsMatch(t, declared, prepared)
}

func TestExtractorCustomKeyChangedAfterRegistration(t *testing.T) {
	registry := NewMappingRegistry()
	mapping, err := NewMappingFromConfig(MappingConfig{
		Queue:         defaultTotalQueuedRequestsMetric,
		CustomMetrics: []CustomMetric{{AttributeKey: sampleCustomKey, Spec: mustSpec(t, sampleCustomMetric)}},
	})
	require.NoError(t, err)
	require.NoError(t, registry.Register(DefaultEngineType, mapping))
	extractor, err := NewCoreMetricsExtractor(registry, "")
	require.NoError(t, err)

	mapping.CustomMetrics[0].AttributeKey = sampleOptionalKey
	t.Cleanup(func() {
		assert.NotContains(t, registry.scalarSlots, sampleOptionalKey)
	})
	for _, tc := range []struct {
		name          string
		queue, custom float64
	}{
		{"first_endpoint", 2, 9},
		{"second_endpoint", 5, 11},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ep := fwkdl.NewEndpoint(nil, nil)
			require.NoError(t, extractor.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Endpoint: ep,
				Payload: sourcemetrics.PrometheusMetricMap{
					defaultTotalQueuedRequestsMetric: gaugeFamily(tc.queue),
					sampleCustomMetric:               gaugeFamily(tc.custom),
				},
			}))
			assertScalarMetric(t, ep, WaitingQueueSizeKey, tc.queue)
			assertScalarMetric(t, ep, sampleOptionalKey, tc.custom)
			assertNoScalarMetric(t, ep, sampleCustomKey)
		})
	}
}

func BenchmarkExtractScalarAttributes(b *testing.B) {
	mapping, err := NewMappingFromConfig(MappingConfig{
		Queue:   defaultTotalQueuedRequestsMetric,
		Running: defaultTotalRunningRequestsMetric,
		KVUsage: defaultKvCacheUsagePercentageMetric,
		CustomMetrics: []CustomMetric{
			{AttributeKey: sampleCustomKey, Spec: &Spec{Name: sampleCustomMetric}},
		},
	})
	require.NoError(b, err)
	registry := NewMappingRegistry()
	require.NoError(b, registry.Register(DefaultEngineType, mapping))
	extractor, err := NewCoreMetricsExtractor(registry, "")
	require.NoError(b, err)

	payload := func(queue, running, usage, custom float64) sourcemetrics.PrometheusMetricMap {
		return sourcemetrics.PrometheusMetricMap{
			defaultTotalQueuedRequestsMetric:    gaugeFamily(queue),
			defaultTotalRunningRequestsMetric:   gaugeFamily(running),
			defaultKvCacheUsagePercentageMetric: gaugeFamily(usage),
			sampleCustomMetric:                  gaugeFamily(custom),
		}
	}
	first := payload(5, 2, 0.4, 9)
	for _, tc := range []struct {
		name string
		next sourcemetrics.PrometheusMetricMap
	}{
		{"unchanged", first},
		{"queue_changed", payload(6, 2, 0.4, 9)},
		{"all_changed", payload(6, 3, 0.5, 10)},
	} {
		b.Run(tc.name, func(b *testing.B) {
			ctx := log.IntoContext(b.Context(), logr.Discard())
			in := fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Endpoint: fwkdl.NewEndpoint(nil, nil), Payload: first}
			require.NoError(b, extractor.Extract(ctx, in))
			next := tc.next
			b.ReportAllocs()
			for b.Loop() {
				in.Payload, next = next, in.Payload
				if err := extractor.Extract(ctx, in); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
