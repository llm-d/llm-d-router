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

package runahead

import (
	"context"
	"math"
	"testing"
	"time"

	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
)

func makeSampledEndpoint(
	name, addr string,
	role string,
	hasRole bool,
	scrapeTime time.Time,
	running float64,
) fwkdl.Endpoint {
	var labels map[string]string
	if hasRole {
		labels = map[string]string{bylabel.RoleLabel: role}
	}
	update := fwkdl.NewScalarSampleUpdate(nil, "test-origin", scrapeTime, 0)
	update.Observe(fwkdl.ScalarFieldRunningRequestsSize, running)
	return fwkdl.NewEndpoint(
		&fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Namespace: "default", Name: name},
			Address: addr,
			Port:    "8000",
			Labels:  labels,
		},
		&fwkdl.Metrics{
			RunningRequestsSize: int(running),
			UpdateTime:          scrapeTime,
			ScalarSamples:       update.Result(),
		},
	)
}

func TestNewDatalayerTelemetrySourceValidation(t *testing.T) {
	t.Parallel()
	eps := func(context.Context) []fwkdl.Endpoint { return nil }

	tests := []struct {
		name string
		cfg  DatalayerSourceConfig
	}{
		{name: "nil_endpoints", cfg: DatalayerSourceConfig{MaxTelemetryAge: time.Second}},
		{name: "zero_max_age", cfg: DatalayerSourceConfig{Endpoints: eps, MaxTelemetryAge: 0}},
		{name: "negative_max_age", cfg: DatalayerSourceConfig{Endpoints: eps, MaxTelemetryAge: -time.Second}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			_, err := NewDatalayerTelemetrySource(tt.cfg)
			require.Error(t, err)
		})
	}
}

func TestDatalayerTelemetrySourcePartition(t *testing.T) {
	t.Parallel()
	now := time.Date(2026, 12, 27, 1, 0, 0, 0, time.UTC)
	eps := []fwkdl.Endpoint{
		nil,
		makeSampledEndpoint("p1", "10.0.0.1", bylabel.RolePrefill, true, now, 10),
		makeSampledEndpoint("ep1", "10.0.0.2", bylabel.RoleEncodePrefill, true, now, 10),
		makeSampledEndpoint("d1", "10.0.0.3", bylabel.RoleDecode, true, now, 2),
		makeSampledEndpoint("unlabeled", "10.0.0.4", "", false, now, 3),
		makeSampledEndpoint("pd1", "10.0.0.5", bylabel.RolePrefillDecode, true, now, 1),
		makeSampledEndpoint("epd1", "10.0.0.6", bylabel.RoleEncodePrefillDecode, true, now, 2),
		makeSampledEndpoint("enc1", "10.0.0.7", bylabel.RoleEncode, true, now, 99),
		makeSampledEndpoint("unk1", "10.0.0.8", "other", true, now, 99),
	}

	src, err := NewDatalayerTelemetrySource(DatalayerSourceConfig{
		Endpoints:       func(context.Context) []fwkdl.Endpoint { return eps },
		MaxTelemetryAge: 2 * time.Second,
	})
	require.NoError(t, err)

	obs, err := src.Sample(t.Context(), now)
	require.NoError(t, err)
	assert.True(t, obs.TelemetryFresh)
	assert.Equal(t, 4, obs.DecodeEndpointCount)
	assert.Equal(t, int64(8), obs.ActiveDecode)
}

func TestDatalayerTelemetrySourceFreshnessAndInvalidValues(t *testing.T) {
	t.Parallel()
	now := time.Date(2026, 12, 27, 1, 0, 0, 0, time.UTC)
	stale := now.Add(-3 * time.Second)

	tests := []struct {
		name string
		eps  []fwkdl.Endpoint
	}{
		{name: "empty_decode_pool", eps: nil},
		{
			name: "stale_decode_sample",
			eps: []fwkdl.Endpoint{
				makeSampledEndpoint("d1", "10.0.0.1", bylabel.RoleDecode, true, stale, 1),
			},
		},
		{
			name: "nan_running_sample",
			eps: []fwkdl.Endpoint{
				makeSampledEndpoint("d1", "10.0.0.1", bylabel.RoleDecode, true, now, math.NaN()),
			},
		},
		{
			name: "negative_running_sample",
			eps: []fwkdl.Endpoint{
				makeSampledEndpoint("d1", "10.0.0.1", bylabel.RoleDecode, true, now, -1),
			},
		},
		{
			name: "running_requests_overflow",
			eps: []fwkdl.Endpoint{
				makeSampledEndpoint("a", "10.0.0.1", "", false, now, math.Exp2(62)),
				makeSampledEndpoint("b", "10.0.0.2", "", false, now, math.Exp2(62)),
			},
		},
		{
			name: "nil_metrics",
			eps: []fwkdl.Endpoint{
				fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, nil),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			src, err := NewDatalayerTelemetrySource(DatalayerSourceConfig{
				Endpoints:       func(context.Context) []fwkdl.Endpoint { return tt.eps },
				MaxTelemetryAge: 2 * time.Second,
			})
			require.NoError(t, err)
			obs, err := src.Sample(t.Context(), now)
			require.NoError(t, err)
			assert.False(t, obs.TelemetryFresh)
		})
	}
}

func TestDatalayerTelemetrySourceMappingReset(t *testing.T) {
	t.Parallel()
	plugin, err := extractormetrics.CoreMetricsExtractorFactory("core", nil, nil)
	require.NoError(t, err)
	ext := plugin.(*extractormetrics.Extractor)

	vllmPayload := sourcemetrics.PrometheusMetricMap{
		"vllm:num_requests_waiting": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(1.0)}}}},
		"vllm:num_requests_running": {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(2.0)}}}},
		"vllm:kv_cache_usage_perc":  {Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(0.25)}}}},
	}

	decodeEp := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		Address: "10.0.0.1",
		Port:    "8000",
		Labels: map[string]string{
			extractormetrics.DefaultEngineTypeLabelKey: "vllm",
			bylabel.RoleLabel:                          bylabel.RoleDecode,
		},
	}, nil)

	now := time.Now()
	ctx := t.Context()
	require.NoError(t, ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: vllmPayload, Endpoint: decodeEp, ScrapeTime: now}))

	src, err := NewDatalayerTelemetrySource(DatalayerSourceConfig{
		Endpoints:       func(context.Context) []fwkdl.Endpoint { return []fwkdl.Endpoint{decodeEp} },
		MaxTelemetryAge: 2 * time.Second,
	})
	require.NoError(t, err)

	before, err := src.Sample(ctx, now)
	require.NoError(t, err)
	assert.True(t, before.TelemetryFresh)
	assert.Equal(t, int64(2), before.ActiveDecode)

	// Switching engine mapping clears ScalarSamples while leaving stale aggregate fields.
	later := now.Add(time.Second)
	meta := *decodeEp.GetMetadata()
	meta.Labels = map[string]string{extractormetrics.DefaultEngineTypeLabelKey: "sglang", bylabel.RoleLabel: bylabel.RoleDecode}
	decodeEp.UpdateMetadata(&meta)
	_ = ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: sourcemetrics.PrometheusMetricMap{}, Endpoint: decodeEp, ScrapeTime: later})
	require.Nil(t, decodeEp.GetMetrics().ScalarSamples)

	after, err := src.Sample(ctx, later)
	require.NoError(t, err)
	assert.False(t, after.TelemetryFresh)
}

func TestDatalayerTelemetrySourceLegacyOptInAndZeroNow(t *testing.T) {
	t.Parallel()
	now := time.Now()
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, &fwkdl.Metrics{
		RunningRequestsSize: 2,
		UpdateTime:          now,
	})
	eps := []fwkdl.Endpoint{nil, ep}

	defaultSrc, err := NewDatalayerTelemetrySource(DatalayerSourceConfig{
		Endpoints:       func(context.Context) []fwkdl.Endpoint { return eps },
		MaxTelemetryAge: time.Second,
	})
	require.NoError(t, err)
	obs, err := defaultSrc.Sample(t.Context(), now)
	require.NoError(t, err)
	assert.False(t, obs.TelemetryFresh, "nil ScalarSamples must fail closed by default")

	legacySrc, err := NewDatalayerTelemetrySource(DatalayerSourceConfig{
		Endpoints:                      func(context.Context) []fwkdl.Endpoint { return eps },
		MaxTelemetryAge:                time.Second,
		AllowLegacyAggregateTimestamps: true,
	})
	require.NoError(t, err)

	obs, err = legacySrc.Sample(t.Context(), now)
	require.NoError(t, err)
	assert.True(t, obs.TelemetryFresh)
	assert.Equal(t, int64(2), obs.ActiveDecode)

	// Zero now must not fail open on an hour-old legacy scrape.
	ep.UpdateMetrics(&fwkdl.Metrics{RunningRequestsSize: 2, UpdateTime: now.Add(-time.Hour)})
	obs, err = legacySrc.Sample(t.Context(), time.Time{})
	require.NoError(t, err)
	assert.False(t, obs.TelemetryFresh)

	// Zero UpdateTime, negative RunningRequestsSize, and nil Metrics fail closed.
	for _, bad := range []*fwkdl.Metrics{
		{RunningRequestsSize: 2},
		{RunningRequestsSize: -1, UpdateTime: now},
		nil,
	} {
		ep.UpdateMetrics(bad)
		obs, err = legacySrc.Sample(t.Context(), now)
		require.NoError(t, err)
		assert.False(t, obs.TelemetryFresh)
	}

	// Nil Metadata defaults to decode and remains valid when metrics are fresh.
	eps = []fwkdl.Endpoint{fwkdl.NewEndpoint(nil, &fwkdl.Metrics{RunningRequestsSize: 1, UpdateTime: now})}
	obs, err = legacySrc.Sample(t.Context(), now)
	require.NoError(t, err)
	assert.True(t, obs.TelemetryFresh)
	assert.Equal(t, int64(1), obs.ActiveDecode)
}
