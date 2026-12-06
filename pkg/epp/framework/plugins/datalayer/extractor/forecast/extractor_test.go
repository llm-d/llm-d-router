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

package forecast

import (
	"context"
	"os"
	"strconv"
	"testing"
	"time"

	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"
	"github.com/prometheus/common/model"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrforecast "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/forecast"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

type sample struct {
	newTokens, cachedTokens int
	value                   float64
}

func knotGauge(name string, samples ...sample) *dto.MetricFamily {
	gaugeType := dto.MetricType_GAUGE
	fam := &dto.MetricFamily{Name: proto.String(name), Type: &gaugeType}
	for _, s := range samples {
		fam.Metric = append(fam.Metric, &dto.Metric{
			Label: []*dto.LabelPair{
				{Name: proto.String(newTokensLabel), Value: proto.String(strconv.Itoa(s.newTokens))},
				{Name: proto.String(cachedTokensLabel), Value: proto.String(strconv.Itoa(s.cachedTokens))},
			},
			Gauge: &dto.Gauge{Value: proto.Float64(s.value)},
		})
	}
	return fam
}

func scalar(name string, value float64) *dto.MetricFamily {
	gaugeType := dto.MetricType_GAUGE
	return &dto.MetricFamily{
		Name:   proto.String(name),
		Type:   &gaugeType,
		Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: proto.Float64(value)}}},
	}
}

func extract(t *testing.T, data sourcemetrics.PrometheusMetricMap) (*attrforecast.TTFTForecast, error) {
	t.Helper()
	ext := NewExtractor()
	readAt := time.Unix(1000, 0)
	ext.now = func() time.Time { return readAt }
	endpoint := fwkdl.NewEndpoint(nil, nil)
	err := ext.Extract(context.Background(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: endpoint})
	v, ok := endpoint.GetAttributes().Get(attrforecast.TTFTForecastDataKey)
	if !ok {
		return nil, err
	}
	return v.(*attrforecast.TTFTForecast), err
}

func TestExtract(t *testing.T) {
	// Samples arrive unordered; a knot the idle series lacks is dropped.
	forecast, err := extract(t, sourcemetrics.PrometheusMetricMap{
		forecastMetricName: knotGauge(forecastMetricName,
			sample{8192, 0, 1.4}, sample{16, 0, 1.0}, sample{16, 250000, 2.0}, sample{32, 250000, 2.1}),
		idleMetricName: knotGauge(idleMetricName,
			sample{16, 250000, 0.6}, sample{16, 0, 0.4}, sample{8192, 0, 0.4}),
		restoreMetricName: scalar(restoreMetricName, 0.8),
		busyMetricName:    scalar(busyMetricName, 0.25),
	})
	require.NoError(t, err)
	require.NotNil(t, forecast)
	assert.Equal(t, time.Unix(1000, 0), forecast.ReadAt)
	assert.Equal(t, 0.8, forecast.RestoreSeconds)
	assert.Equal(t, 0.25, forecast.BusyShare)
	assert.Equal(t, []attrforecast.Curve{
		{CachedTokens: 0, NewTokens: []int{16, 8192}, Seconds: []float64{1.0, 1.4}, IdleSeconds: []float64{0.4, 0.4}},
		{CachedTokens: 250000, NewTokens: []int{16}, Seconds: []float64{2.0}, IdleSeconds: []float64{0.6}},
	}, forecast.Curves)
}

func TestExtractWithoutOptionalGauges(t *testing.T) {
	forecast, err := extract(t, sourcemetrics.PrometheusMetricMap{
		forecastMetricName: knotGauge(forecastMetricName, sample{16, 0, 1.0}),
		idleMetricName:     knotGauge(idleMetricName, sample{16, 0, 0.4}),
	})
	require.NoError(t, err)
	assert.Zero(t, forecast.RestoreSeconds)
	assert.Zero(t, forecast.BusyShare)
}

// An engine that is slow to answer its scrape serves the gauges it last
// computed with their age: the read is dated back by it.
func TestExtractDatesTheReadByThePublishedAge(t *testing.T) {
	forecast, err := extract(t, sourcemetrics.PrometheusMetricMap{
		forecastMetricName: knotGauge(forecastMetricName, sample{16, 0, 1.0}),
		idleMetricName:     knotGauge(idleMetricName, sample{16, 0, 0.4}),
		ageMetricName:      scalar(ageMetricName, 3.5),
	})
	require.NoError(t, err)
	assert.Equal(t, time.Unix(1000, 0).Add(-3500*time.Millisecond), forecast.ReadAt)
}

// An engine that has not timed enough of its own steps publishes the unlabeled
// gauges alone: the text parser drops its curve families, which have no samples.
func TestExtractBeforeTheEngineHasACurve(t *testing.T) {
	forecast, err := extract(t, sourcemetrics.PrometheusMetricMap{
		restoreMetricName: scalar(restoreMetricName, 0),
		busyMetricName:    scalar(busyMetricName, 0),
	})
	require.NoError(t, err)
	require.NotNil(t, forecast)
	assert.Equal(t, time.Unix(1000, 0), forecast.ReadAt)
	assert.Empty(t, forecast.Curves)
}

func TestExtractErrors(t *testing.T) {
	tests := []struct {
		name        string
		data        sourcemetrics.PrometheusMetricMap
		errContains string
	}{
		{"engine without the forecast", sourcemetrics.PrometheusMetricMap{}, forecastMetricName},
		{"idle series missing", sourcemetrics.PrometheusMetricMap{
			forecastMetricName: knotGauge(forecastMetricName, sample{16, 0, 1.0}),
		}, idleMetricName},
		{"unlabeled sample", sourcemetrics.PrometheusMetricMap{
			forecastMetricName: scalar(forecastMetricName, 1.0),
			idleMetricName:     knotGauge(idleMetricName, sample{16, 0, 0.4}),
		}, "labels"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			forecast, err := extract(t, tt.data)
			require.ErrorContains(t, err, tt.errContains)
			assert.Nil(t, forecast)
		})
	}
}

// TestExtractEngineScrape reads the forecast families of a scrape taken from
// one GLM 5.3 prefill rank (--max-num-batched-tokens 8192).
func TestExtractEngineScrape(t *testing.T) {
	f, err := os.Open("testdata/glm_prefill_rank.prom")
	require.NoError(t, err)
	defer f.Close()
	parser := expfmt.NewTextParser(model.LegacyValidation)
	families, err := parser.TextToMetricFamilies(f)
	require.NoError(t, err)

	forecast, err := extract(t, families)
	require.NoError(t, err)
	require.Len(t, forecast.Curves, 3)
	assert.Equal(t, []int{0, 262144, 524288},
		[]int{forecast.Curves[0].CachedTokens, forecast.Curves[1].CachedTokens, forecast.Curves[2].CachedTokens})
	assert.Len(t, forecast.Curves[0].NewTokens, 29)
	assert.IsIncreasing(t, forecast.Curves[0].NewTokens)

	// A prompt one token over the step budget takes one more step.
	atBudget, idleAtBudget, _ := forecast.At(8192, 0)
	overBudget, idleOverBudget, _ := forecast.At(8193, 0)
	assert.InDelta(t, 0.6517, atBudget, 1e-4)
	assert.InDelta(t, 0.9712, overBudget, 1e-4)
	assert.InDelta(t, 0.3194, idleOverBudget-idleAtBudget, 1e-4)
}
