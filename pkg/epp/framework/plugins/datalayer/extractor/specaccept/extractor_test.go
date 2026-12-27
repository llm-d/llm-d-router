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

package specaccept

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	attrspecaccept "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/specaccept"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/discovery/file"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	filterattr "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/endpointattribute"
	scorerattr "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/endpointattribute"
)

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock(start time.Time) *fakeClock {
	return &fakeClock{now: start}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = c.now.Add(d)
	return c.now
}

func newTestExtractor(t *testing.T, name, rawJSON string, clock *fakeClock) *Extractor {
	t.Helper()
	var dec *json.Decoder
	if rawJSON != "" {
		dec = json.NewDecoder(strings.NewReader(rawJSON))
	}
	cfg, err := decodeAndValidateConfig(dec)
	require.NoError(t, err)
	return newExtractor(name, cfg, clock.Now)
}

func counterFamily(name string, samples ...*dto.Metric) *dto.MetricFamily {
	metricType := dto.MetricType_COUNTER
	return &dto.MetricFamily{
		Name:   proto.String(name),
		Type:   &metricType,
		Metric: samples,
	}
}

func labeledCounter(val float64, labels ...string) *dto.Metric {
	m := &dto.Metric{Counter: &dto.Counter{Value: proto.Float64(val)}}
	for i := 0; i+1 < len(labels); i += 2 {
		m.Label = append(m.Label, &dto.LabelPair{
			Name:  proto.String(labels[i]),
			Value: proto.String(labels[i+1]),
		})
	}
	return m
}

func specPayload(accepted, draft float64) sourcemetrics.PrometheusMetricMap {
	return sourcemetrics.PrometheusMetricMap{
		DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(accepted)),
		DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(draft)),
	}
}

func newTestEndpoint(name, addr string) *fwkdl.ModelServer {
	return fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID:      fwkdl.ID{Namespace: "default", Name: name},
		Name:    name,
		Address: addr,
		Port:    "8000",
	}, nil)
}

func readRate(ep fwkdl.Endpoint, dk fwkplugin.DataKey) (float64, bool) {
	v, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), dk)
	return float64(v), ok
}

func newSpecMetricsServer(t *testing.T, bodyFunc func(r *http.Request) string) (*url.URL, int) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		_, _ = fmt.Fprint(w, bodyFunc(r))
	}))
	t.Cleanup(srv.Close)
	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	port, err := strconv.Atoi(u.Port())
	require.NoError(t, err)
	return u, port
}

func TestProducesAndMetricFamiliesContract(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))

	cases := []struct {
		name         string
		instanceName string
		wantProducer string
		raw          string
		wantFamilies []string
	}{
		{
			name:         "default_name_and_families",
			instanceName: "",
			wantProducer: attrspecaccept.SpecAcceptRateExtractorType,
			wantFamilies: []string{DefaultAcceptedTokensMetric, DefaultDraftTokensMetric},
		},
		{
			name:         "custom_name_and_families",
			instanceName: "spec-custom",
			wantProducer: "spec-custom",
			raw:          `{"acceptedTokensMetric":"custom_acc_total{kind=\"a\"}","draftTokensMetric":"custom_draft_total"}`,
			wantFamilies: []string{"custom_acc_total", "custom_draft_total"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ext := newTestExtractor(t, tc.instanceName, tc.raw, clk)
			wantKey := attrspecaccept.SpecAcceptRateWindowDataKey.WithNonEmptyProducerName(tc.wantProducer)
			assert.Equal(t, map[fwkplugin.DataKey]any{wantKey: attrmetrics.ScalarMetricValue(0)}, ext.Produces())
			assert.Equal(t, tc.wantFamilies, ext.MetricFamilies())
		})
	}
}

func TestWindowedAcceptRateEWMAConvergence(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	ep := newTestEndpoint("pod-a", "10.0.0.1")

	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	_, ok := readRate(ep, ext.dk)
	assert.False(t, ok)

	for _, step := range []struct {
		acc, draft, want float64
	}{
		{160, 200, 0.8},
		{240, 400, 0.6},
		{280, 600, 0.4},
	} {
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(step.acc, step.draft), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, step.want, got, 1e-9)
	}
}

func TestTinyWarmupSamplePooling(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	ep := newTestEndpoint("pod-a", "10.0.0.1")

	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	for _, step := range [][2]float64{{30, 50}, {60, 100}, {90, 150}, {119, 199}} {
		clk.Advance(200 * time.Millisecond)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(step[0], step[1]), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		_, ok := readRate(ep, ext.dk)
		assert.False(t, ok, "expected unset while pending draft=%v < 200", step[1])
	}

	clk.Advance(200 * time.Millisecond)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(120, 200), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	got, ok := readRate(ep, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.6, got, 1e-9)
}

func TestGenuineZeroAcceptanceWindow(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	ep := newTestEndpoint("pod-zero", "10.0.0.1")

	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(0, 200), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	got, ok := readRate(ep, ext.dk)
	require.True(t, ok, "genuine 0.0 window must be present")
	assert.Equal(t, 0.0, got)

	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(200, 400), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	got, ok = readRate(ep, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.5, got, 1e-9)
}

func TestStaleWindowExpiryAndLockoutReopen(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	ep := newTestEndpoint("pod-low", "10.0.0.1")

	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(500, 2000), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	got, ok := readRate(ep, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.25, got, 1e-9)

	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(540, 2200), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	got, ok = readRate(ep, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.20, got, 1e-9)

	clk.Advance(11 * time.Second)
	_, ok = readRate(ep, ext.dk)
	assert.False(t, ok, "read-time expiry must unset stale window even without scrapes")

	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(540, 2200), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	_, ok = readRate(ep, ext.dk)
	assert.False(t, ok, "expired pod with low lifetime acceptance must remain unset to reopen gate")

	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(720, 2400), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	got, ok = readRate(ep, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.9, got, 1e-9)
}

func TestColdStartExpiryDoesNotRelockDuringWarmup(t *testing.T) {
	t.Parallel()

	t.Run("published_cold_fallback_expires_to_phase_expired", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-warm", "10.0.0.1")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(300, 1200), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.25, got, 1e-9)

		clk.Advance(11 * time.Second)
		_, ok = readRate(ep, ext.dk)
		assert.False(t, ok)

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(340, 1250), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		_, ok = readRate(ep, ext.dk)
		assert.False(t, ok, "cold fallback must not re-lock during probe warmup after expiry")

		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(460, 1400), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		got, ok = readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.8, got, 1e-9)
	})

	t.Run("unpublished_cold_expiry_crossing_stays_unset", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-cold-cross", "10.0.0.2")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(99, 990), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		_, ok := readRate(ep, ext.dk)
		assert.False(t, ok)

		clk.Advance(11 * time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(109, 1000), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		_, ok = readRate(ep, ext.dk)
		assert.False(t, ok, "expired unpublished cold state must not publish 0.109 on 10 fresh drafts")

		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(299, 1190), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 1.0, got, 1e-9)
	})

	t.Run("active_cold_crossing_within_stale_after_publishes", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-cold-active", "10.0.0.3")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(99, 990), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(109, 1000), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.109, got, 1e-9)
	})
}

func TestNegativeDeltaClearsPendingAndPreRestartEWMA(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name      string
		resetAcc  float64
		resetDrft float64
	}{
		{name: "both_counters_reset", resetAcc: 2, resetDrft: 10},
		{name: "accepted_counter_reset_only", resetAcc: 5, resetDrft: 350},
		{name: "draft_counter_reset_only", resetAcc: 80, resetDrft: 250},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			clk := newFakeClock(time.Unix(1000, 0))
			ext := newTestExtractor(t, "", "", clk)
			ep := newTestEndpoint("pod-reset", "10.0.0.1")

			require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
			}))
			clk.Advance(time.Second)
			require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: specPayload(40, 200), Endpoint: ep, ScrapeTime: clk.Now(),
			}))
			got, ok := readRate(ep, ext.dk)
			require.True(t, ok)
			assert.InDelta(t, 0.2, got, 1e-9)

			clk.Advance(time.Second)
			require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: specPayload(60, 300), Endpoint: ep, ScrapeTime: clk.Now(),
			}))

			clk.Advance(time.Second)
			require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: specPayload(tc.resetAcc, tc.resetDrft), Endpoint: ep, ScrapeTime: clk.Now(),
			}))
			_, ok = readRate(ep, ext.dk)
			assert.False(t, ok, "post-reset rate must be unset")

			clk.Advance(time.Second)
			require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: specPayload(tc.resetAcc+180, tc.resetDrft+200), Endpoint: ep, ScrapeTime: clk.Now(),
			}))
			got, ok = readRate(ep, ext.dk)
			require.True(t, ok)
			assert.InDelta(t, 0.9, got, 1e-9)
		})
	}
}

func TestExpiryFirstAndFourthQuadrantSkew(t *testing.T) {
	t.Parallel()

	t.Run("fresh_skew_folds_without_advancing_progress", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-skew", "10.0.0.1")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(40, 100), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(6 * time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(60, 100), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(5 * time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(100, 200), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		_, ok := readRate(ep, ext.dk)
		assert.False(t, ok)
	})

	t.Run("fresh_skew_included_when_window_completes_before_expiry", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-skew-live", "10.0.0.1")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(40, 100), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(60, 100), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(120, 200), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.6, got, 1e-9)
	})

	t.Run("stale_skew_is_discarded_after_idle", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-skew-stale", "10.0.0.1")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(11 * time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(50, 0), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(50, 200), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.Equal(t, 0.0, got)
	})

	t.Run("expiry_before_pooling_clears_old_partial_pool", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-partial-exp", "10.0.0.1")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(100, 150), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(11 * time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(150, 210), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		_, ok := readRate(ep, ext.dk)
		assert.False(t, ok)
	})

	t.Run("fresh_window_expiry_with_recent_partial_clears_partial", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-recent-partial", "10.0.0.1")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(40, 200), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.2, got, 1e-9)

		clk.Advance(9 * time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(190, 350), Endpoint: ep, ScrapeTime: clk.Now(),
		}))

		clk.Advance(time.Second + time.Nanosecond)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(244, 410), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		_, ok = readRate(ep, ext.dk)
		assert.False(t, ok, "recent 150-draft partial must clear when fresh window expires")

		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(370, 550), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		got, ok = readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.9, got, 1e-9)
	})
}

func TestClampingMalformedOverflowAndMissingFamilies(t *testing.T) {
	t.Parallel()

	t.Run("accepted_delta_exceeds_draft_delta_clamped", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-clamp", "10.0.0.1")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(250, 200), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.Equal(t, 1.0, got)
	})

	t.Run("malformed_and_overflow_sums_preserve_prior_state", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-bad", "10.0.0.1")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(160, 200), Endpoint: ep, ScrapeTime: clk.Now(),
		}))

		histType := dto.MetricType_HISTOGRAM
		badPayloads := []sourcemetrics.PrometheusMetricMap{
			specPayload(math.NaN(), 250),
			specPayload(math.Inf(1), 250),
			specPayload(math.Inf(-1), 250),
			specPayload(-1, 250),
			{
				DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric,
					labeledCounter(1e308, "engine", "0"), labeledCounter(1e308, "engine", "1")),
				DefaultDraftTokensMetric: counterFamily(DefaultDraftTokensMetric, labeledCounter(1000)),
			},
			{
				DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(1000)),
				DefaultDraftTokensMetric: counterFamily(DefaultDraftTokensMetric,
					labeledCounter(1e308, "engine", "0"), labeledCounter(1e308, "engine", "1")),
			},
			{
				DefaultAcceptedTokensMetric: {Name: proto.String(DefaultAcceptedTokensMetric), Type: &histType, Metric: []*dto.Metric{{Histogram: &dto.Histogram{}}}},
				DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(250)),
			},
		}
		for _, payload := range badPayloads {
			clk.Advance(100 * time.Millisecond)
			err := ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: payload, Endpoint: ep, ScrapeTime: clk.Now(),
			})
			assert.Error(t, err)
			got, ok := readRate(ep, ext.dk)
			require.True(t, ok)
			assert.InDelta(t, 0.8, got, 1e-9)
		}
	})

	t.Run("missing_families_no_error_and_lazy_bind", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-nospec", "10.0.0.1")

		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: sourcemetrics.PrometheusMetricMap{}, Endpoint: ep, ScrapeTime: clk.Now(),
		}))
		assert.NotContains(t, ep.GetAttributes().Keys(), ext.dk)
	})
}

func TestScrapeTimeOrderingCapAndZeroFallback(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	ep := newTestEndpoint("pod-time", "10.0.0.1")

	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(0, 0), Endpoint: ep,
	}))
	clk.Advance(2 * time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(160, 200), Endpoint: ep, ScrapeTime: clk.Now().Add(2 * time.Second),
	}))
	got, ok := readRate(ep, ext.dk)
	require.True(t, ok, "future ScrapeTime must be capped to local arrival so rate is immediately visible")
	assert.InDelta(t, 0.8, got, 1e-9)

	// Older shared-fetch timestamp (-500ms after +1s advance) is preserved and accepted.
	clk.Advance(time.Second)
	sharedTS := clk.Now().Add(-500 * time.Millisecond)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(200, 400), Endpoint: ep, ScrapeTime: sharedTS,
	}))
	got, ok = readRate(ep, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.5, got, 1e-9)

	// Reset at +1s after the capped future scrape must NOT be discarded.
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(2, 10), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	_, ok = readRate(ep, ext.dk)
	assert.False(t, ok)

	// Out-of-order older timestamp is ignored.
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(200, 400), Endpoint: ep, ScrapeTime: sharedTS.Add(-time.Second),
	}))
	_, ok = readRate(ep, ext.dk)
	assert.False(t, ok)

	// Clock moving behind refTime fails open to nil.
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(162, 210), Endpoint: ep, ScrapeTime: clk.Now(),
	}))
	older := clk.Now().Add(-time.Second)
	ext.now = func() time.Time { return older }
	_, ok = readRate(ep, ext.dk)
	assert.False(t, ok)
}

func TestRankSelectionIdentityAndModeTransitions(t *testing.T) {
	t.Parallel()
	mixed0 := sourcemetrics.PrometheusMetricMap{
		DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric,
			labeledCounter(20, "engine", "0"), labeledCounter(200, "engine", "1")),
		DefaultDraftTokensMetric: counterFamily(DefaultDraftTokensMetric,
			labeledCounter(200, "engine", "0"), labeledCounter(200, "engine", "1")),
	}

	t.Run("rank_by_header_true_to_false_rebases", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp"}, Address: "10.0.0.1", Port: "8000", RankIndex: 0, RankByHeader: true,
		}, nil)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: mixed0, Endpoint: ep, ScrapeTime: clk.Now()}))
		clk.Advance(time.Second)
		ep.UpdateMetadata(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp"}, Address: "10.0.0.1", Port: "8000", RankIndex: 0, RankByHeader: false,
		})
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: mixed0, Endpoint: ep, ScrapeTime: clk.Now()}))
		_, ok := readRate(ep, ext.dk)
		assert.False(t, ok, "disabling RankByHeader must rebase instead of publishing 1.0 from rank delta")
	})

	t.Run("rank_by_header_false_to_true_rebases", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp"}, Address: "10.0.0.1", Port: "8000", RankIndex: 1, RankByHeader: false,
		}, nil)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: mixed0, Endpoint: ep, ScrapeTime: clk.Now()}))
		clk.Advance(time.Second)
		ep.UpdateMetadata(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp"}, Address: "10.0.0.1", Port: "8000", RankIndex: 1, RankByHeader: true,
		})
		// Rank-1 counters grow above the prior 220/400 aggregate (+160/+200):
		// preserving aggregate state would publish 0.8 instead of rebasing to unset.
		growing := sourcemetrics.PrometheusMetricMap{
			DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(20, "engine", "0"), labeledCounter(380, "engine", "1")),
			DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(200, "engine", "0"), labeledCounter(600, "engine", "1")),
		}
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: growing, Endpoint: ep, ScrapeTime: clk.Now()}))
		_, ok := readRate(ep, ext.dk)
		assert.False(t, ok, "enabling RankByHeader with growing counters must rebase instead of publishing 0.8")

		clk.Advance(time.Second)
		next := sourcemetrics.PrometheusMetricMap{
			DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(20, "engine", "0"), labeledCounter(540, "engine", "1")),
			DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(200, "engine", "0"), labeledCounter(800, "engine", "1")),
		}
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: next, Endpoint: ep, ScrapeTime: clk.Now()}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.8, got, 1e-9)
	})

	t.Run("filter_by_rank_true_preserves_state_on_header_toggle", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", `{"filterByRank": true}`, clk)
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp"}, Address: "10.0.0.1", Port: "8000", RankIndex: 0, RankByHeader: true,
		}, nil)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: mixed0, Endpoint: ep, ScrapeTime: clk.Now()}))
		clk.Advance(time.Second)
		ep.UpdateMetadata(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp"}, Address: "10.0.0.1", Port: "8000", RankIndex: 0, RankByHeader: false,
		})
		next := sourcemetrics.PrometheusMetricMap{
			DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(180, "engine", "0")),
			DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(400, "engine", "0")),
		}
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: next, Endpoint: ep, ScrapeTime: clk.Now()}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.8, got, 1e-9)
	})

	t.Run("empty_rank_label_preserves_state_on_rank_changes", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", `{"rankLabelName": ""}`, clk)
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp"}, Address: "10.0.0.1", Port: "8000", RankIndex: 0, RankByHeader: false,
		}, nil)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now()}))
		clk.Advance(time.Second)
		ep.UpdateMetadata(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp"}, Address: "10.0.0.1", Port: "8000", RankIndex: 1, RankByHeader: true,
		})
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(160, 200), Endpoint: ep, ScrapeTime: clk.Now()}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.8, got, 1e-9)
	})
}

func TestMultiSeriesSumLabelSelectorsAndRankByHeader(t *testing.T) {
	t.Parallel()

	t.Run("unfiltered_multi_series_sums_all_series", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("pod-sum", "10.0.0.1")

		p0 := sourcemetrics.PrometheusMetricMap{
			DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(0, "engine", "0"), labeledCounter(0, "engine", "1")),
			DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(0, "engine", "0"), labeledCounter(0, "engine", "1")),
		}
		p1 := sourcemetrics.PrometheusMetricMap{
			DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(150, "engine", "0"), labeledCounter(50, "engine", "1")),
			DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(200, "engine", "0"), labeledCounter(200, "engine", "1")),
		}
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: p0, Endpoint: ep, ScrapeTime: clk.Now()}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: p1, Endpoint: ep, ScrapeTime: clk.Now()}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.5, got, 1e-9)
	})

	t.Run("explicit_label_selectors_exclude_non_matching_series", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		raw := `{"acceptedTokensMetric":"tokens_total{kind=\"acc\",drop=\"\"}","draftTokensMetric":"tokens_total{kind!=\"acc\",drop!=\"\"}"}`
		ext := newTestExtractor(t, "", raw, clk)
		ep := newTestEndpoint("pod-sel", "10.0.0.1")

		p0 := sourcemetrics.PrometheusMetricMap{
			"tokens_total": counterFamily("tokens_total",
				labeledCounter(0, "kind", "acc"),
				labeledCounter(0, "kind", "acc", "drop", "x"),
				labeledCounter(0, "kind", "draft", "drop", "y"),
				labeledCounter(0, "kind", "draft")),
		}
		p1 := sourcemetrics.PrometheusMetricMap{
			"tokens_total": counterFamily("tokens_total",
				labeledCounter(120, "kind", "acc"),
				labeledCounter(999, "kind", "acc", "drop", "x"),
				labeledCounter(200, "kind", "draft", "drop", "y"),
				labeledCounter(999, "kind", "draft")),
		}
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: p0, Endpoint: ep, ScrapeTime: clk.Now()}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: p1, Endpoint: ep, ScrapeTime: clk.Now()}))
		got, ok := readRate(ep, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.6, got, 1e-9)
	})

	t.Run("rank_by_header_filters_without_filter_by_rank", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep1 := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp-1"}, Address: "10.0.0.1", Port: "8000", RankIndex: 1, RankByHeader: true,
		}, nil)
		p0 := sourcemetrics.PrometheusMetricMap{
			DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(0, "engine", "0"), labeledCounter(0, "engine", "1")),
			DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(0, "engine", "0"), labeledCounter(0, "engine", "1")),
		}
		p1 := sourcemetrics.PrometheusMetricMap{
			DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(20, "engine", "0"), labeledCounter(180, "engine", "1")),
			DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(200, "engine", "0"), labeledCounter(200, "engine", "1")),
		}
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: p0, Endpoint: ep1, ScrapeTime: clk.Now()}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: p1, Endpoint: ep1, ScrapeTime: clk.Now()}))
		got, ok := readRate(ep1, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.9, got, 1e-9)
	})
}

func TestConfigValidationStrictness(t *testing.T) {
	t.Parallel()
	invalid := []struct {
		name string
		raw  string
	}{
		{name: "unknown_field", raw: `{"bogus": 1}`},
		{name: "trailing_json", raw: `{} {}`},
		{name: "bare_integer_stale_after", raw: `{"staleAfter": 10}`},
		{name: "zero_stale_after", raw: `{"staleAfter": "0s"}`},
		{name: "negative_stale_after", raw: `{"staleAfter": "-5s"}`},
		{name: "zero_min_draft", raw: `{"minDraftTokensPerUpdate": 0}`},
		{name: "zero_min_since_boot", raw: `{"minSinceBootDrafts": 0}`},
		{name: "ewma_alpha_zero", raw: `{"ewmaAlpha": 0}`},
		{name: "ewma_alpha_above_one", raw: `{"ewmaAlpha": 1.1}`},
		{name: "identical_metrics", raw: `{"acceptedTokensMetric": "m_total", "draftTokensMetric": "m_total"}`},
		{name: "contradictory_nonempty", raw: `{"acceptedTokensMetric": "m_total{k=\"a\",k!=\"a\"}"}`},
		{name: "contradictory_empty", raw: `{"acceptedTokensMetric": "m_total{k=\"\",k!=\"\"}"}`},
		{name: "multiple_required_values", raw: `{"acceptedTokensMetric": "m_total{k=\"a\",k=\"b\"}"}`},
		{name: "overlapping_bare_and_filtered", raw: `{"acceptedTokensMetric": "m_total", "draftTokensMetric": "m_total{k=\"a\"}"}`},
		{name: "overlapping_inequality_subset", raw: `{"acceptedTokensMetric": "m_total{k=\"a\",k!=\"b\"}", "draftTokensMetric": "m_total{k=\"a\"}"}`},
		{name: "overlapping_two_exclusions", raw: `{"acceptedTokensMetric": "m_total{k!=\"a\"}", "draftTokensMetric": "m_total{k!=\"b\"}"}`},
		{name: "invalid_selector_regex", raw: `{"acceptedTokensMetric": "m_total{foo=~\"bar\"}"}`},
		{name: "invalid_rank_label", raw: `{"rankLabelName": "bad-label"}`},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := Factory("test", json.NewDecoder(strings.NewReader(tc.raw)), nil)
			require.Error(t, err)
		})
	}

	valid := []struct {
		name string
		raw  string
	}{
		{name: "disjoint_equal_values", raw: `{"acceptedTokensMetric": "m_total{kind=\"acc\"}", "draftTokensMetric": "m_total{kind=\"draft\"}"}`},
		{name: "disjoint_equal_and_not_equal", raw: `{"acceptedTokensMetric": "m_total{kind=\"acc\"}", "draftTokensMetric": "m_total{kind!=\"acc\"}"}`},
		{name: "disjoint_empty_and_non_empty", raw: `{"acceptedTokensMetric": "m_total{a=\"\"}", "draftTokensMetric": "m_total{a!=\"\"}"}`},
	}
	for _, tc := range valid {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := Factory("test", json.NewDecoder(strings.NewReader(tc.raw)), nil)
			require.NoError(t, err)
		})
	}
}

func TestDoubleSourceBindingRejected(t *testing.T) {
	_, portA := newSpecMetricsServer(t, func(*http.Request) string { return "" })
	_, portB := newSpecMetricsServer(t, func(*http.Request) string { return "" })
	newSrc := func(name string, port int) fwkdl.DataSource {
		raw := fmt.Sprintf(`{"scheme":"http","path":"/metrics","port":%d}`, port)
		p, err := sourcemetrics.MetricsDataSourceFactory(name, json.NewDecoder(strings.NewReader(raw)), nil)
		require.NoError(t, err)
		return p.(fwkdl.DataSource)
	}

	t.Run("same_instance_on_two_sources_rejected", func(t *testing.T) {
		clk := newFakeClock(time.Unix(1000, 0))
		shared := newTestExtractor(t, "spec-shared", "", clk)
		rt := datalayer.NewRuntime(50 * time.Millisecond)
		err := rt.Configure(&datalayer.Config{
			Sources: []datalayer.DataSourceConfig{
				{Plugin: newSrc("metrics-a", portA), Extractors: []fwkplugin.Plugin{shared}},
				{Plugin: newSrc("metrics-b", portB), Extractors: []fwkplugin.Plugin{shared}},
			},
		}, logr.Discard())
		require.ErrorIs(t, err, datalayer.ErrDuplicateExtractorBinding)
	})

	t.Run("separate_named_instances_allowed", func(t *testing.T) {
		clk := newFakeClock(time.Unix(1000, 0))
		extA := newTestExtractor(t, "spec-a", "", clk)
		extB := newTestExtractor(t, "spec-b", "", clk)
		rt := datalayer.NewRuntime(50 * time.Millisecond)
		require.NoError(t, rt.Configure(&datalayer.Config{
			Sources: []datalayer.DataSourceConfig{
				{Plugin: newSrc("metrics-a", portA), Extractors: []fwkplugin.Plugin{extA}},
				{Plugin: newSrc("metrics-b", portB), Extractors: []fwkplugin.Plugin{extB}},
			},
		}, logr.Discard()))
		assert.NotEqual(t, extA.dk, extB.dk)
	})
}

func TestEndpointLifecycleDeleteReplacementFenceAndIdleTTL(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	lifecycle := &endpointLifecycleHandler{ext: ext}

	ep1 := newTestEndpoint("pod-churn", "10.0.0.1")
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(0, 0), Endpoint: ep1, ScrapeTime: clk.Now(),
	}))
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(180, 200), Endpoint: ep1, ScrapeTime: clk.Now(),
	}))
	got, ok := readRate(ep1, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.9, got, 1e-9)

	// Matching EventDelete immediately invalidates ep1 BEFORE any replacement arrives.
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep1}))
	_, ok = readRate(ep1, ext.dk)
	assert.False(t, ok)
	ext.mu.RLock()
	_, exists := ext.states[ep1.GetMetadata().ID]
	ext.mu.RUnlock()
	assert.False(t, exists)

	// Delayed Extract(ep1) must NOT resurrect retired endpoint state.
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(360, 400), Endpoint: ep1, ScrapeTime: clk.Now(),
	}))
	_, ok = readRate(ep1, ext.dk)
	assert.False(t, ok)
	ext.mu.RLock()
	_, exists = ext.states[ep1.GetMetadata().ID]
	ext.mu.RUnlock()
	assert.False(t, exists)

	// Replacement reusing same ID and IP starts fresh.
	ep2 := newTestEndpoint("pod-churn", "10.0.0.1")
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep2}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(2, 10), Endpoint: ep2, ScrapeTime: clk.Now(),
	}))
	_, ok = readRate(ep2, ext.dk)
	assert.False(t, ok)

	// Stale EventDelete carrying ep1 pointer must NOT delete ep2 state.
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep1}))
	ext.mu.RLock()
	_, exists = ext.states[ep2.GetMetadata().ID]
	ext.mu.RUnlock()
	assert.True(t, exists)

	// Idle TTL sweep drops ep2 after > 10m.
	epOther := newTestEndpoint("pod-other", "10.0.0.2")
	clk.Advance(11 * time.Minute)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(0, 0), Endpoint: epOther, ScrapeTime: clk.Now(),
	}))
	ext.mu.RLock()
	_, stillExists := ext.states[ep2.GetMetadata().ID]
	ext.mu.RUnlock()
	assert.False(t, stillExists)

	// Saturating idleTTL prevents overflow on huge staleAfter.
	hugeExt := newTestExtractor(t, "", `{"staleAfter":"300000h"}`, newFakeClock(time.Unix(1000, 0)))
	assert.Equal(t, time.Duration(math.MaxInt64), hugeExt.idleTTL)
}

// nonComparableEndpoint embeds a slice so Go interface == would panic.
type nonComparableEndpoint struct {
	pad   []byte
	meta  *fwkdl.EndpointMetadata
	attrs fwkdl.AttributeMap
}

func (e nonComparableEndpoint) String() string                           { return fmt.Sprintf("%s:%d", e.meta.Name, len(e.pad)) }
func (e nonComparableEndpoint) GetMetadata() *fwkdl.EndpointMetadata     { return e.meta }
func (e nonComparableEndpoint) UpdateMetadata(m *fwkdl.EndpointMetadata) { _ = m }
func (e nonComparableEndpoint) GetAttributes() fwkdl.AttributeMap        { return e.attrs }
func (e nonComparableEndpoint) GetMetrics() *fwkdl.Metrics               { return nil }
func (e nonComparableEndpoint) UpdateMetrics(m *fwkdl.Metrics)           { _ = m }

type hookAttributeMap struct {
	fwkdl.AttributeMap
	onPut func(fwkplugin.DataKey, fwkdl.Cloneable)
}

func (m *hookAttributeMap) Put(k fwkplugin.DataKey, v fwkdl.Cloneable) {
	if m.onPut != nil {
		m.onPut(k, v)
	}
	m.AttributeMap.Put(k, v)
}

func TestCustomAttributeMapsTypedNilAndPanicSafety(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	lifecycle := &endpointLifecycleHandler{ext: ext}

	// Delayed delete on custom NewOverlayAttributes(nil) must NOT drop live replacement.
	meta := &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "nc"}, Address: "10.0.0.9", Port: "8000"}
	oldEP := nonComparableEndpoint{meta: meta, attrs: fwkdl.NewOverlayAttributes(nil)}
	newEP := nonComparableEndpoint{meta: meta.Clone(), attrs: fwkdl.NewOverlayAttributes(nil)}
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: oldEP, ScrapeTime: clk.Now()}))
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: newEP}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: newEP, ScrapeTime: clk.Now()}))
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(180, 200), Endpoint: newEP, ScrapeTime: clk.Now()}))
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: oldEP}))
	got, ok := readRate(newEP, ext.dk)
	require.True(t, ok, "ambiguous custom-map delete must preserve live replacement")
	assert.InDelta(t, 0.9, got, 1e-9)

	// Typed-nil *fwkdl.Attributes must not panic or strand entry.mu.
	var typedNil *fwkdl.Attributes
	typedNilEP := nonComparableEndpoint{
		meta:  &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "typed-nil"}, Address: "10.0.0.10", Port: "8000"},
		attrs: typedNil,
	}
	require.NotPanics(t, func() {
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: typedNilEP, ScrapeTime: clk.Now()}))
	})
	ext.mu.RLock()
	st := ext.states[typedNilEP.meta.ID]
	ext.mu.RUnlock()
	require.NotNil(t, st)
	require.True(t, st.mu.TryLock(), "entry.mu must remain unlocked after typed-nil attrs")
	st.mu.Unlock()

	// Panicking custom AttributeMap.Put on ownerKey must release ext.mu via defer.
	ownerPanicEP := nonComparableEndpoint{
		meta: &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "panic-owner"}, Address: "10.0.0.11", Port: "8000"},
		attrs: &hookAttributeMap{
			AttributeMap: fwkdl.NewAttributes(),
			onPut: func(k fwkplugin.DataKey, _ fwkdl.Cloneable) {
				if k == ext.ownerKey {
					panic("boom-owner")
				}
			},
		},
	}
	assert.PanicsWithValue(t, "boom-owner", func() {
		_ = ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: ownerPanicEP, ScrapeTime: clk.Now()})
	})
	require.True(t, ext.mu.TryLock(), "defer must unlock ext.mu on ownerKey Put panic")
	ext.mu.Unlock()

	// Panicking custom AttributeMap.Put on dk must release entry.mu via defer.
	panicEP := nonComparableEndpoint{
		meta: &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "panic-put"}, Address: "10.0.0.12", Port: "8000"},
		attrs: &hookAttributeMap{
			AttributeMap: fwkdl.NewAttributes(),
			onPut: func(k fwkplugin.DataKey, _ fwkdl.Cloneable) {
				if k == ext.dk {
					panic("boom")
				}
			},
		},
	}
	assert.PanicsWithValue(t, "boom", func() {
		_ = ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: panicEP, ScrapeTime: clk.Now()})
	})
	ext.mu.RLock()
	panicState := ext.states[panicEP.meta.ID]
	ext.mu.RUnlock()
	require.NotNil(t, panicState)
	require.True(t, panicState.mu.TryLock(), "defer must unlock entry.mu on Put panic")
	panicState.mu.Unlock()
}

func TestCustomOverlayDelayedWritePreservesReplacement(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	lifecycle := &endpointLifecycleHandler{ext: ext}

	meta := &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "overlay-stale"}, Address: "10.0.0.9", Port: "8000"}
	oldEP := nonComparableEndpoint{meta: meta, attrs: fwkdl.NewOverlayAttributes(nil)}
	newEP := nonComparableEndpoint{meta: meta.Clone(), attrs: fwkdl.NewOverlayAttributes(nil)}

	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: oldEP, ScrapeTime: clk.Now()}))
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: oldEP}))
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: newEP}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(900, 1000), Endpoint: newEP, ScrapeTime: clk.Now()}))
	got, ok := readRate(newEP, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.9, got, 1e-9)

	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(900, 1200), Endpoint: oldEP, ScrapeTime: clk.Now()}))
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: oldEP}))

	got, ok = readRate(newEP, ext.dk)
	require.True(t, ok, "delayed write and delete from old overlay must preserve replacement")
	assert.InDelta(t, 0.9, got, 1e-9)
	_, oldOK := readRate(oldEP, ext.dk)
	assert.False(t, oldOK)
}

type readOnlyAttributeMap struct {
	fwkdl.AttributeMap
}

func (readOnlyAttributeMap) Put(fwkplugin.DataKey, fwkdl.Cloneable) {}

func TestReadOnlyCustomMapAddOrUpdatePreservesLiveOwner(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	lifecycle := &endpointLifecycleHandler{ext: ext}

	liveEP := newTestEndpoint("live-owner", "10.0.0.1")
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: liveEP}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: liveEP, ScrapeTime: clk.Now()}))
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(180, 200), Endpoint: liveEP, ScrapeTime: clk.Now()}))

	var typedNil *fwkdl.Attributes
	cases := []struct {
		name  string
		attrs fwkdl.AttributeMap
	}{
		{name: "read_only_custom_map", attrs: readOnlyAttributeMap{AttributeMap: fwkdl.NewAttributes()}},
		{name: "untyped_nil_map", attrs: nil},
		{name: "typed_nil_attributes", attrs: typedNil},
	}
	for _, tc := range cases {
		badEP := nonComparableEndpoint{meta: liveEP.GetMetadata().Clone(), attrs: tc.attrs}
		require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: badEP}), tc.name)
	}

	got, ok := readRate(liveEP, ext.dk)
	require.True(t, ok, "unwritable or nil EventAddOrUpdate must not displace live owner")
	assert.InDelta(t, 0.9, got, 1e-9)

	liveOwner := ownerID{ptr: liveEP.GetAttributes().(*fwkdl.Attributes)}
	ext.mu.RLock()
	assert.Equal(t, liveOwner, ext.liveOwner[liveEP.GetMetadata().ID])
	assert.NotNil(t, ext.states[liveEP.GetMetadata().ID])
	assert.False(t, ext.isRetiredLocked(liveOwner))
	ext.mu.RUnlock()

	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(260, 400), Endpoint: liveEP, ScrapeTime: clk.Now()}))
	got, ok = readRate(liveEP, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.65, got, 1e-9)
}

func TestCrossExtractorGenTokenIsolation(t *testing.T) {
	t.Parallel()

	t.Run("same_name_handoff_restamps_and_isolates", func(t *testing.T) {
		t.Parallel()
		clkA := newFakeClock(time.Unix(1000, 0))
		clkB := newFakeClock(time.Unix(2000, 0))
		extA := newTestExtractor(t, "", "", clkA)
		extB := newTestExtractor(t, "", "", clkB)
		lcA := &endpointLifecycleHandler{ext: extA}
		lcB := &endpointLifecycleHandler{ext: extB}

		ep := nonComparableEndpoint{
			meta:  &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "handoff"}, Address: "10.0.0.9", Port: "8000"},
			attrs: fwkdl.NewOverlayAttributes(nil),
		}
		require.NoError(t, lcA.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
		require.NoError(t, extA.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clkA.Now()}))
		clkA.Advance(time.Second)
		require.NoError(t, extA.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(180, 200), Endpoint: ep, ScrapeTime: clkA.Now()}))
		gotA, okA := readRate(ep, extA.dk)
		require.True(t, okA)
		assert.InDelta(t, 0.9, gotA, 1e-9)
		require.NoError(t, lcA.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep}))

		// Retire customGen 1 in extB on an unrelated overlay so a leaked token from extA would collide.
		other := nonComparableEndpoint{
			meta:  &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "other"}, Address: "10.0.0.10", Port: "8000"},
			attrs: fwkdl.NewOverlayAttributes(nil),
		}
		require.NoError(t, lcB.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: other}))
		require.NoError(t, lcB.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: other}))

		// Hand ep to extB; extB must ignore extA's token and stamp its own fresh generation.
		require.NoError(t, lcB.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
		require.NoError(t, extB.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clkB.Now()}))
		clkB.Advance(time.Second)
		require.NoError(t, extB.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(160, 200), Endpoint: ep, ScrapeTime: clkB.Now()}))
		gotB, okB := readRate(ep, extB.dk)
		require.True(t, okB, "extB must ignore extA genToken and track ep under its own generation")
		assert.InDelta(t, 0.8, gotB, 1e-9)

		clkB.Advance(11 * time.Second)
		_, okB = readRate(ep, extB.dk)
		assert.False(t, okB)
	})

	t.Run("delayed_callbacks_from_same_name_extractor_preserve_new_owner", func(t *testing.T) {
		t.Parallel()
		clkA := newFakeClock(time.Unix(1000, 0))
		clkB := newFakeClock(time.Unix(2000, 0))
		extA := newTestExtractor(t, "", "", clkA)
		extB := newTestExtractor(t, "", "", clkB)
		assert.Equal(t, extA.TypedName(), extB.TypedName())
		assert.NotEqual(t, extA.ownerKey, extB.ownerKey)

		rtA := datalayer.NewRuntime(time.Hour)
		rtB := datalayer.NewRuntime(time.Hour)
		require.NoError(t, extA.RegisterDependencies(rtA))
		require.NoError(t, rtA.Configure(nil, logr.Discard()))
		require.NoError(t, extB.RegisterDependencies(rtB))
		require.NoError(t, rtB.Configure(nil, logr.Discard()))

		ep := nonComparableEndpoint{
			meta:  &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "handoff-delayed"}, Address: "10.0.0.9", Port: "8000"},
			attrs: fwkdl.NewOverlayAttributes(nil),
		}
		rtA.UpdateEndpoint(t.Context(), ep)
		require.NoError(t, extA.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(500, 1000), Endpoint: ep, ScrapeTime: clkA.Now()}))
		rtA.ReleaseEndpoint(ep)

		rtB.UpdateEndpoint(t.Context(), ep)
		require.NoError(t, extB.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clkB.Now()}))
		clkB.Advance(time.Second)
		require.NoError(t, extB.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(160, 200), Endpoint: ep, ScrapeTime: clkB.Now()}))
		gotB, okB := readRate(ep, extB.dk)
		require.True(t, okB)
		assert.InDelta(t, 0.8, gotB, 1e-9)

		// Delayed delete, add/update, and extract from extA must not disturb extB.
		rtA.ReleaseEndpoint(ep)
		gotB, okB = readRate(ep, extB.dk)
		require.True(t, okB)
		assert.InDelta(t, 0.8, gotB, 1e-9)

		rtA.UpdateEndpoint(t.Context(), ep)
		gotB, okB = readRate(ep, extB.dk)
		require.True(t, okB)
		assert.InDelta(t, 0.8, gotB, 1e-9)

		require.NoError(t, extA.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(100, 1000), Endpoint: ep, ScrapeTime: clkA.Now()}))
		gotB, okB = readRate(ep, extB.dk)
		require.True(t, okB)
		assert.InDelta(t, 0.8, gotB, 1e-9)

		clkB.Advance(time.Second)
		require.NoError(t, extB.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(200, 400), Endpoint: ep, ScrapeTime: clkB.Now()}))
		gotB, okB = readRate(ep, extB.dk)
		require.True(t, okB)
		assert.InDelta(t, 0.5, gotB, 1e-9)
	})

	t.Run("delete_on_unseen_custom_overlay_is_read_only", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		lifecycle := &endpointLifecycleHandler{ext: ext}

		liveEP := newTestEndpoint("live-std", "10.0.0.1")
		require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: liveEP}))
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: liveEP, ScrapeTime: clk.Now()}))
		clk.Advance(time.Second)
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(160, 200), Endpoint: liveEP, ScrapeTime: clk.Now()}))

		unseen := nonComparableEndpoint{meta: liveEP.GetMetadata().Clone(), attrs: fwkdl.NewOverlayAttributes(nil)}
		require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: unseen}))
		assert.Empty(t, unseen.GetAttributes().Keys(), "EventDelete must not stamp ownerKey onto an unseen custom map")

		got, ok := readRate(liveEP, ext.dk)
		require.True(t, ok)
		assert.InDelta(t, 0.8, got, 1e-9)
	})

	t.Run("distinct_names_coexist_on_same_overlay", func(t *testing.T) {
		t.Parallel()
		clkA := newFakeClock(time.Unix(1000, 0))
		clkB := newFakeClock(time.Unix(1000, 0))
		extA := newTestExtractor(t, "spec-a", "", clkA)
		extB := newTestExtractor(t, "spec-b", "", clkB)
		ep := nonComparableEndpoint{
			meta:  &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "coexist"}, Address: "10.0.0.9", Port: "8000"},
			attrs: fwkdl.NewOverlayAttributes(nil),
		}

		require.NoError(t, extA.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clkA.Now()}))
		require.NoError(t, extB.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clkB.Now()}))
		clkA.Advance(time.Second)
		clkB.Advance(time.Second)
		require.NoError(t, extA.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(160, 200), Endpoint: ep, ScrapeTime: clkA.Now()}))
		require.NoError(t, extB.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(80, 200), Endpoint: ep, ScrapeTime: clkB.Now()}))

		gotA, okA := readRate(ep, extA.dk)
		gotB, okB := readRate(ep, extB.dk)
		require.True(t, okA)
		require.True(t, okB)
		assert.InDelta(t, 0.8, gotA, 1e-9)
		assert.InDelta(t, 0.4, gotB, 1e-9)

		clkA.Advance(11 * time.Second)
		_, okA = readRate(ep, extA.dk)
		gotB, okB = readRate(ep, extB.dk)
		assert.False(t, okA)
		require.True(t, okB)
		assert.InDelta(t, 0.4, gotB, 1e-9)
	})
}

func TestRuntimeHTTPDataSourceDispatchAndReplacement(t *testing.T) {
	var accepted, draft atomic.Int64
	var sawNameQuery atomic.Int32
	parsedURL, port := newSpecMetricsServer(t, func(r *http.Request) string {
		if len(r.URL.Query()["name[]"]) > 0 {
			sawNameQuery.Add(1)
		}
		return fmt.Sprintf(
			"# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting 0\n"+
				"# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running 0\n"+
				"# TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc 0.1\n"+
				"# TYPE %s counter\n%s %d\n"+
				"# TYPE %s counter\n%s %d\n",
			DefaultAcceptedTokensMetric, DefaultAcceptedTokensMetric, accepted.Load(),
			DefaultDraftTokensMetric, DefaultDraftTokensMetric, draft.Load(),
		)
	})

	srcRaw := fmt.Sprintf(`{"scheme":"http","path":"/metrics","port":%d,"filterByQueryParam":true}`, port)
	srcPlugin, err := sourcemetrics.MetricsDataSourceFactory("metrics-data-source", json.NewDecoder(strings.NewReader(srcRaw)), nil)
	require.NoError(t, err)
	corePlugin, err := extractormetrics.CoreMetricsExtractorFactory("core-metrics-extractor", nil, nil)
	require.NoError(t, err)

	clk := newFakeClock(time.Unix(2000, 0))
	ext := newTestExtractor(t, "", "", clk)
	rt := datalayer.NewRuntime(50 * time.Millisecond)
	require.NoError(t, ext.RegisterDependencies(rt))
	require.NoError(t, rt.Configure(&datalayer.Config{
		Sources: []datalayer.DataSourceConfig{{
			Plugin:     srcPlugin.(fwkdl.DataSource),
			Extractors: []fwkplugin.Plugin{corePlugin, ext},
		}},
	}, logr.Discard()))

	meta := &fwkdl.EndpointMetadata{
		ID: fwkdl.ID{Namespace: "default", Name: "live-pod"}, Name: "live-pod",
		Address: parsedURL.Hostname(), Port: parsedURL.Port(), MetricsHost: parsedURL.Host,
	}
	ep := rt.NewEndpoint(t.Context(), meta)
	require.NotNil(t, ep)

	disp := srcPlugin.(fwkdl.PollingDispatcher)
	require.NoError(t, disp.Dispatch(t.Context(), ep))
	accepted.Store(160)
	draft.Store(200)
	clk.Advance(time.Second)
	require.NoError(t, disp.Dispatch(t.Context(), ep))
	got, ok := readRate(ep, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.8, got, 1e-9)
	assert.Positive(t, sawNameQuery.Load())

	// Release must immediately clear live attribute and state BEFORE replacement arrives.
	rt.ReleaseEndpoint(ep)
	_, ok = readRate(ep, ext.dk)
	assert.False(t, ok)
	ext.mu.RLock()
	_, exists := ext.states[meta.ID]
	ext.mu.RUnlock()
	assert.False(t, exists)

	// Replacement with higher counters (< 1000) must stay unset instead of diffing against ep.
	accepted.Store(200)
	draft.Store(400)
	epReplaced := rt.NewEndpoint(t.Context(), meta.Clone())
	require.NotNil(t, epReplaced)
	t.Cleanup(func() { rt.ReleaseEndpoint(epReplaced) })
	clk.Advance(time.Second)
	require.NoError(t, disp.Dispatch(t.Context(), epReplaced))
	_, ok = readRate(epReplaced, ext.dk)
	assert.False(t, ok)
}

func TestMetricsDataSourceNoUnfilteredRetryWhenSpecMetricsAbsent(t *testing.T) {
	var totalRequests atomic.Int32
	parsedURL, port := newSpecMetricsServer(t, func(*http.Request) string {
		totalRequests.Add(1)
		return "# TYPE vllm:num_requests_waiting gauge\nvllm:num_requests_waiting 1\n" +
			"# TYPE vllm:num_requests_running gauge\nvllm:num_requests_running 2\n" +
			"# TYPE vllm:kv_cache_usage_perc gauge\nvllm:kv_cache_usage_perc 0.3\n" +
			"# TYPE vllm:cache_config_info gauge\nvllm:cache_config_info{block_size=\"16\",num_gpu_blocks=\"100\"} 1\n"
	})

	srcRaw := fmt.Sprintf(`{"scheme":"http","path":"/metrics","port":%d,"filterByQueryParam":true}`, port)
	srcPlugin, err := sourcemetrics.MetricsDataSourceFactory("metrics-data-source", json.NewDecoder(strings.NewReader(srcRaw)), nil)
	require.NoError(t, err)
	corePlugin, err := extractormetrics.CoreMetricsExtractorFactory("core-metrics-extractor", nil, nil)
	require.NoError(t, err)
	ext := newTestExtractor(t, "", "", newFakeClock(time.Unix(3000, 0)))

	disp := srcPlugin.(fwkdl.PollingDispatcher)
	require.NoError(t, disp.AppendExtractor(corePlugin))
	require.NoError(t, disp.AppendExtractor(ext))

	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: fwkdl.ID{Namespace: "default", Name: "plain-pod"}, Name: "plain-pod",
		Address: parsedURL.Hostname(), Port: parsedURL.Port(), MetricsHost: parsedURL.Host,
	}, nil)
	require.NoError(t, disp.Dispatch(t.Context(), ep))
	assert.Equal(t, int32(1), totalRequests.Load())
	assert.NotContains(t, ep.GetAttributes().Keys(), ext.dk)
	_, ok := readRate(ep, ext.dk)
	assert.False(t, ok)
}

func TestFilterAndScorerEndToEndContract(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, attrspecaccept.SpecAcceptRateExtractorType, "", clk)

	filterRaw := `{"attributeKey":"SpecAcceptRateWindow","producer":"spec-accept-rate-extractor","onMissing":"Pass","fallbackOnEmpty":true,"algorithm":{"type":"threshold","threshold":{"operator":"GreaterThanOrEqual","value":0.4}}}`
	filterPlugin, err := filterattr.EndpointAttributeFilterFactory("spec-gate", fwkplugin.StrictDecoder(json.RawMessage(filterRaw)), nil)
	require.NoError(t, err)
	fixedRaw := `{"attributeKey":"SpecAcceptRateWindow","producer":"spec-accept-rate-extractor","algorithm":{"type":"linear_higher_is_better","normalization":{"fixedRange":{"min":0.0,"max":1.0}}}}`
	fixedScorerPlugin, err := scorerattr.EndpointAttributeScorerFactory("spec-scorer-fixed", fwkplugin.StrictDecoder(json.RawMessage(fixedRaw)), nil)
	require.NoError(t, err)
	adaptiveRaw := `{"attributeKey":"SpecAcceptRateWindow","producer":"spec-accept-rate-extractor","algorithm":{"type":"linear_higher_is_better","normalization":{"adaptiveRange":{}}}}`
	adaptiveScorerPlugin, err := scorerattr.EndpointAttributeScorerFactory("spec-scorer-adaptive", fwkplugin.StrictDecoder(json.RawMessage(adaptiveRaw)), nil)
	require.NoError(t, err)

	_, err = datalayer.ValidateAndOrderDataDependencies([]fwkplugin.Plugin{ext, filterPlugin, fixedScorerPlugin, adaptiveScorerPlugin})
	require.NoError(t, err)

	epMissing := newTestEndpoint("ep-missing", "10.0.0.1")
	epZero := newTestEndpoint("ep-zero", "10.0.0.2")
	epMid := newTestEndpoint("ep-mid", "10.0.0.3")
	epHigh := newTestEndpoint("ep-high", "10.0.0.4")
	epStale := newTestEndpoint("ep-stale", "10.0.0.5")
	epPostReset := newTestEndpoint("ep-reset", "10.0.0.6")

	for _, ep := range []*fwkdl.ModelServer{epZero, epMid, epHigh, epStale, epPostReset} {
		require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now()}))
	}
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(40, 200), Endpoint: epStale, ScrapeTime: clk.Now()}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(40, 200), Endpoint: epPostReset, ScrapeTime: clk.Now()}))

	clk.Advance(11 * time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 200), Endpoint: epZero, ScrapeTime: clk.Now()}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(80, 200), Endpoint: epMid, ScrapeTime: clk.Now()}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(160, 200), Endpoint: epHigh, ScrapeTime: clk.Now()}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(2, 10), Endpoint: epPostReset, ScrapeTime: clk.Now()}))

	toSched := func(ep *fwkdl.ModelServer) fwksched.Endpoint {
		return fwksched.NewEndpointFromSnapshot(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
	}
	sMissing, sZero, sMid, sHigh, sStale, sReset := toSched(epMissing), toSched(epZero), toSched(epMid), toSched(epHigh), toSched(epStale), toSched(epPostReset)
	all := []fwksched.Endpoint{sMissing, sZero, sMid, sHigh, sStale, sReset}

	kept := filterPlugin.(fwksched.Filter).Filter(t.Context(), nil, all)
	assert.ElementsMatch(t, []fwksched.Endpoint{sMissing, sMid, sHigh, sStale, sReset}, kept)

	fixedScores := fixedScorerPlugin.(fwksched.Scorer).Score(t.Context(), nil, all)
	for ep, want := range map[fwksched.Endpoint]float64{
		sMissing: 0.0, sZero: 0.0, sMid: 0.4, sHigh: 0.8, sStale: 0.0, sReset: 0.0,
	} {
		score, exists := fixedScores[ep]
		require.True(t, exists)
		assert.InDelta(t, want, score, 1e-9)
	}

	// Two positive present rates (0.4, 0.8) plus absent endpoint verify absent
	// values do not pull adaptive minimum down to 0.0 and remain present in map.
	adaptiveSubset := []fwksched.Endpoint{sMissing, sMid, sHigh}
	adaptiveScores := adaptiveScorerPlugin.(fwksched.Scorer).Score(t.Context(), nil, adaptiveSubset)
	for ep, want := range map[fwksched.Endpoint]float64{
		sMissing: 0.0, sMid: 0.0, sHigh: 1.0,
	} {
		score, exists := adaptiveScores[ep]
		require.True(t, exists)
		assert.InDelta(t, want, score, 1e-9)
	}
}

func TestRaceInPlaceRankChangeMidScrape(t *testing.T) {
	t.Parallel()
	// Both ranks have >= 1000 drafts so skipping either metadata recheck publishes 0.1 on rank 1.
	p0 := sourcemetrics.PrometheusMetricMap{
		DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(100, "engine", "0"), labeledCounter(900, "engine", "1")),
		DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(1000, "engine", "0"), labeledCounter(1000, "engine", "1")),
	}

	t.Run("rank_change_before_acquire", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp-race-a"}, Address: "10.0.0.1", Port: "8000", RankIndex: 0, RankByHeader: true,
		}, nil)

		paused := make(chan struct{})
		resume := make(chan struct{})
		var pauseOnce atomic.Bool
		ext.now = func() time.Time {
			if pauseOnce.CompareAndSwap(false, true) {
				close(paused)
				<-resume
			}
			return clk.Now()
		}

		errCh := make(chan error, 1)
		go func() {
			errCh <- ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: p0, Endpoint: ep, ScrapeTime: clk.Now()})
		}()

		<-paused
		ep.UpdateMetadata(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp-race-a"}, Address: "10.0.0.1", Port: "8000", RankIndex: 1, RankByHeader: true,
		})
		close(resume)

		require.NoError(t, <-errCh)
		_, ok := readRate(ep, ext.dk)
		assert.False(t, ok, "rank-0 sample extracted before in-place rank change must be dropped")
		ext.mu.RLock()
		assert.Empty(t, ext.states)
		ext.mu.RUnlock()
	})

	t.Run("rank_change_between_acquire_and_observe", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp-race-b"}, Address: "10.0.0.1", Port: "8000", RankIndex: 0, RankByHeader: true,
		}, nil)
		id, key := ext.metaIdentity(ep.GetMetadata())
		now := clk.Now()

		entry, attrs, bindable := ext.acquireState(t.Context(), ep, id, key, now, now)
		require.NotNil(t, entry)
		ep.UpdateMetadata(&fwkdl.EndpointMetadata{
			ID: fwkdl.ID{Namespace: "default", Name: "dp-race-b"}, Address: "10.0.0.1", Port: "8000", RankIndex: 1, RankByHeader: true,
		})

		_, _, _, _, ok := ext.observeAndBind(t.Context(), entry, ep, id, key, attrs, bindable, now, now, 100, 1000)
		assert.False(t, ok, "observeAndBind must drop rank-0 sample after in-place rank change")
		_, live := readRate(ep, ext.dk)
		assert.False(t, live)
	})
}

func TestRaceDeleteVsInFlightObserve(t *testing.T) {
	t.Parallel()

	t.Run("replace_while_observe_holds_entry_lock", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		lifecycle := &endpointLifecycleHandler{ext: ext}

		inPut := make(chan struct{})
		releasePut := make(chan struct{})
		ep := nonComparableEndpoint{
			meta: &fwkdl.EndpointMetadata{ID: fwkdl.ID{Namespace: "default", Name: "del-race"}, Address: "10.0.0.1", Port: "8000"},
			attrs: &hookAttributeMap{
				AttributeMap: fwkdl.NewAttributes(),
				onPut: func(k fwkplugin.DataKey, _ fwkdl.Cloneable) {
					if k == ext.dk {
						close(inPut)
						<-releasePut
					}
				},
			},
		}
		epReplacement := newTestEndpoint("del-race", "10.0.0.1")

		var wg sync.WaitGroup
		wg.Go(func() {
			_ = ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: specPayload(180, 200), Endpoint: ep, ScrapeTime: clk.Now(),
			})
		})
		<-inPut
		ext.mu.RLock()
		inFlight := ext.states[ep.meta.ID]
		ext.mu.RUnlock()
		require.NotNil(t, inFlight)

		replaceDone := make(chan struct{})
		wg.Go(func() {
			_ = lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: epReplacement})
			close(replaceDone)
		})
		close(releasePut)
		<-replaceDone
		wg.Wait()

		_, ok := readRate(ep, ext.dk)
		assert.False(t, ok, "retired in-flight observe must remain unset after replacement")
		ext.mu.RLock()
		assert.Empty(t, ext.states)
		ext.mu.RUnlock()
		require.True(t, inFlight.mu.TryLock())
		assert.True(t, inFlight.retired)
		inFlight.mu.Unlock()
	})

	t.Run("delete_between_acquire_and_observe_drops_write", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		lifecycle := &endpointLifecycleHandler{ext: ext}
		ep := newTestEndpoint("gap-del", "10.0.0.1")
		id, key := ext.metaIdentity(ep.GetMetadata())
		now := clk.Now()

		entry, attrs, bindable := ext.acquireState(t.Context(), ep, id, key, now, now)
		require.NotNil(t, entry)
		require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep}))

		_, _, _, _, ok := ext.observeAndBind(t.Context(), entry, ep, id, key, attrs, bindable, now, now, 180, 200)
		assert.False(t, ok, "observeAndBind must drop writes after entry retirement")
		_, live := readRate(ep, ext.dk)
		assert.False(t, live)
		ext.mu.RLock()
		assert.Empty(t, ext.states)
		ext.mu.RUnlock()
		require.True(t, entry.mu.TryLock())
		entry.mu.Unlock()
	})
}

func TestRaceFirstScrapeCollectorShutdownDoesNotFenceReplacement(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name   string
		cancel bool
	}{
		{name: "cancelled_first_scrape_does_not_fence_replacement", cancel: true},
		{name: "uncancelled_stale_first_scrape_blocked_by_live_owner", cancel: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			clk := newFakeClock(time.Unix(1000, 0))
			ext := newTestExtractor(t, "", "", clk)
			lifecycle := &endpointLifecycleHandler{ext: ext}
			ep1 := newTestEndpoint("pod-shutdown", "10.0.0.1")
			ep2 := newTestEndpoint("pod-shutdown", "10.0.0.1")

			require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))

			paused := make(chan struct{})
			resume := make(chan struct{})
			var pauseOnce atomic.Bool
			ext.now = func() time.Time {
				if pauseOnce.CompareAndSwap(false, true) {
					close(paused)
					<-resume
				}
				return clk.Now()
			}

			ctx1, cancel1 := context.WithCancel(t.Context())
			defer cancel1()
			errCh := make(chan error, 1)
			go func() {
				errCh <- ext.Extract(ctx1, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
					Payload: specPayload(100, 1000), Endpoint: ep1, ScrapeTime: clk.Now(),
				})
			}()

			<-paused
			if tc.cancel {
				cancel1()
			}
			require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep2}))
			require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: specPayload(900, 1000), Endpoint: ep2, ScrapeTime: clk.Now(),
			}))
			close(resume)

			require.NoError(t, <-errCh)
			require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep1}))

			got2, ok2 := readRate(ep2, ext.dk)
			require.True(t, ok2, "live replacement must not be fenced by retiring first scrape")
			assert.InDelta(t, 0.9, got2, 1e-9)
			ep2Owner := ownerID{ptr: ep2.GetAttributes().(*fwkdl.Attributes)}
			ext.mu.RLock()
			assert.False(t, ext.isRetiredLocked(ep2Owner))
			ext.mu.RUnlock()

			clk.Advance(time.Second)
			require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: specPayload(1080, 1200), Endpoint: ep2, ScrapeTime: clk.Now(),
			}))
			got2, ok2 = readRate(ep2, ext.dk)
			require.True(t, ok2)
			assert.InDelta(t, 0.9, got2, 1e-9)
		})
	}
}

func TestRetiredCacheRenewalSurvivesSparseSweep(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	lifecycle := &endpointLifecycleHandler{ext: ext}

	eps := make([]*fwkdl.ModelServer, maxRetiredAttrs)
	for i := range eps {
		eps[i] = newTestEndpoint(fmt.Sprintf("pod-%d", i), "10.0.0.1")
		require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: eps[i]}))
	}

	// Refresh slot 0 at +9m so it remains younger than idleTTL (10m) at +11m.
	clk.Advance(9 * time.Minute)
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: eps[0]}))

	// Sparse sweep at +11m prunes the other 4095 expired entries; 1 new delete must not evict eps[0].
	clk.Advance(2 * time.Minute)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(0, 0), Endpoint: newTestEndpoint("sweeper", "10.0.0.2"), ScrapeTime: clk.Now(),
	}))
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: newTestEndpoint("pod-new", "10.0.0.3")}))

	p0Owner := ownerID{ptr: eps[0].GetAttributes().(*fwkdl.Attributes)}
	ext.mu.RLock()
	stillRetired := ext.isRetiredLocked(p0Owner)
	ext.mu.RUnlock()
	assert.True(t, stillRetired, "renewed retirement entry must survive sparse sweep and new delete")

	liveReplacement := newTestEndpoint("pod-0", "10.0.0.1")
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: liveReplacement}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(900, 1000), Endpoint: liveReplacement, ScrapeTime: clk.Now(),
	}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(100, 1000), Endpoint: eps[0], ScrapeTime: clk.Now(),
	}))
	got, ok := readRate(liveReplacement, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.9, got, 1e-9)
}

func TestRaceDelayedAddOrUpdatePreservesCurrentRankWindow(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	lifecycle := &endpointLifecycleHandler{ext: ext}
	ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{
		ID: fwkdl.ID{Namespace: "default", Name: "dp-order"}, Address: "10.0.0.1", Port: "8000", RankIndex: 1, RankByHeader: true,
	}, nil)

	paused := make(chan struct{})
	resume := make(chan struct{})
	var pauseOnce atomic.Bool
	ext.now = func() time.Time {
		if pauseOnce.CompareAndSwap(false, true) {
			close(paused)
			<-resume
		}
		return clk.Now()
	}

	errCh := make(chan error, 1)
	go func() {
		errCh <- lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep})
	}()

	<-paused
	ep.UpdateMetadata(&fwkdl.EndpointMetadata{
		ID: fwkdl.ID{Namespace: "default", Name: "dp-order"}, Address: "10.0.0.1", Port: "8000", RankIndex: 2, RankByHeader: true,
	})
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
	p0 := sourcemetrics.PrometheusMetricMap{
		DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(0, "engine", "2")),
		DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(0, "engine", "2")),
	}
	p1 := sourcemetrics.PrometheusMetricMap{
		DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(180, "engine", "2")),
		DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(200, "engine", "2")),
	}
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: p0, Endpoint: ep, ScrapeTime: clk.Now()}))
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: p1, Endpoint: ep, ScrapeTime: clk.Now()}))
	got, ok := readRate(ep, ext.dk)
	require.True(t, ok)
	assert.InDelta(t, 0.9, got, 1e-9)

	close(resume)
	require.NoError(t, <-errCh)
	got, ok = readRate(ep, ext.dk)
	require.True(t, ok, "delayed EventAddOrUpdate must re-read live rank-2 metadata and preserve fresh window")
	assert.InDelta(t, 0.9, got, 1e-9)
}

func TestRaceDelayedExtractAfterReplacement(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	lifecycle := &endpointLifecycleHandler{ext: ext}

	ep1 := newTestEndpoint("pod-replace-race", "10.0.0.1")
	ep2 := newTestEndpoint("pod-replace-race", "10.0.0.1")

	paused := make(chan struct{})
	resume := make(chan struct{})
	var pauseOnce atomic.Bool
	ext.now = func() time.Time {
		if pauseOnce.CompareAndSwap(false, true) {
			close(paused)
			<-resume
		}
		return clk.Now()
	}

	errCh := make(chan error, 1)
	go func() {
		errCh <- ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
			Payload: specPayload(20, 200), Endpoint: ep1, ScrapeTime: clk.Now(),
		})
	}()

	<-paused
	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventDelete, Endpoint: ep1}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(0, 0), Endpoint: ep2, ScrapeTime: clk.Now(),
	}))
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: specPayload(180, 200), Endpoint: ep2, ScrapeTime: clk.Now(),
	}))
	close(resume)

	require.NoError(t, <-errCh)
	_, ok1 := readRate(ep1, ext.dk)
	assert.False(t, ok1, "delayed extract for retired ep1 must stay unset")
	got2, ok2 := readRate(ep2, ext.dk)
	require.True(t, ok2, "live replacement ep2 must remain intact")
	assert.InDelta(t, 0.9, got2, 1e-9)
}

func TestConcurrentExtractReadAndLifecycleRace(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	lifecycle := &endpointLifecycleHandler{ext: ext}
	ep := newTestEndpoint("pod-race", "10.0.0.1")

	errCh := make(chan error, 300)
	var invalidRate atomic.Bool
	var wg sync.WaitGroup
	wg.Go(func() {
		for i := range 200 {
			now := clk.Advance(100 * time.Millisecond)
			if err := ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: specPayload(float64(i*40), float64(i*50)), Endpoint: ep, ScrapeTime: now,
			}); err != nil {
				errCh <- err
			}
		}
	})
	wg.Go(func() {
		for range 400 {
			if v, ok := readRate(ep, ext.dk); ok && (math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v > 1) {
				invalidRate.Store(true)
			}
		}
	})
	wg.Go(func() {
		for i := range 50 {
			evType := fwkdl.EventAddOrUpdate
			if i%2 == 0 {
				evType = fwkdl.EventDelete
			}
			if err := lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: evType, Endpoint: ep}); err != nil {
				errCh <- err
			}
		}
	})
	wg.Wait()
	close(errCh)

	for err := range errCh {
		assert.NoError(t, err)
	}
	assert.False(t, invalidRate.Load())
	ext.mu.RLock()
	for _, st := range ext.states {
		assert.True(t, st.mu.TryLock(), "every remaining state lock must be free")
		assert.False(t, st.retired, "retired entries must not remain in ext.states")
		st.mu.Unlock()
	}
	ext.mu.RUnlock()
}

type testEndpointNotifier struct {
	ds      datastore.Datastore
	ctx     context.Context
	updates chan string
}

func (n testEndpointNotifier) Upsert(m *fwkdl.EndpointMetadata) {
	n.ds.EndpointUpsert(n.ctx, m)
	n.updates <- m.MetricsHost
}

func (n testEndpointNotifier) Delete(id fwkdl.ID) { n.ds.EndpointDelete(id) }

func TestMetricsHostReloadInvalidatesAndRebases(t *testing.T) {
	t.Parallel()
	newCounterServer := func(t *testing.T) (*url.URL, *atomic.Int64, *atomic.Int64) {
		t.Helper()
		var acc, draft atomic.Int64
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			fmt.Fprintf(w, "# TYPE %s counter\n%s %d\n# TYPE %s counter\n%s %d\n",
				DefaultAcceptedTokensMetric, DefaultAcceptedTokensMetric, acc.Load(),
				DefaultDraftTokensMetric, DefaultDraftTokensMetric, draft.Load())
		}))
		t.Cleanup(srv.Close)
		u, err := url.Parse(srv.URL)
		require.NoError(t, err)
		return u, &acc, &draft
	}

	cases := []struct {
		name              string
		serverAWindows    [][2]int64
		expectAPublished  bool
		expectARate       float64
		serverBFirst      [2]int64
		serverBSecond     [2]int64
		expectBSecondRate float64
	}{
		{
			name:              "below_cold_threshold_no_fabricated_window",
			serverAWindows:    [][2]int64{{10, 100}},
			expectAPublished:  false,
			serverBFirst:      [2]int64{190, 300},
			serverBSecond:     [2]int64{350, 500},
			expectBSecondRate: 0.8,
		},
		{
			name:              "published_window_invalidated_immediately_on_reload",
			serverAWindows:    [][2]int64{{0, 0}, {160, 200}},
			expectAPublished:  true,
			expectARate:       0.8,
			serverBFirst:      [2]int64{190, 300},
			serverBSecond:     [2]int64{390, 500},
			expectBSecondRate: 1.0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			uA, accA, draftA := newCounterServer(t)
			uB, accB, draftB := newCounterServer(t)
			accA.Store(tc.serverAWindows[0][0])
			draftA.Store(tc.serverAWindows[0][1])
			accB.Store(tc.serverBFirst[0])
			draftB.Store(tc.serverBFirst[1])

			peersPath := filepath.Join(t.TempDir(), "peers.yaml")
			publish := func(u *url.URL) {
				raw := fmt.Sprintf("endpoints:\n  - name: demo\n    address: 10.0.0.1\n    port: \"8000\"\n    labels: {metricsAddress: %q, metricsPort: %q}\n", u.Hostname(), u.Port())
				require.NoError(t, os.WriteFile(peersPath, []byte(raw), 0o600))
			}
			publish(uA)

			rt := datalayer.NewRuntime(time.Hour)
			extPlugin, err := Factory("", nil, nil)
			require.NoError(t, err)
			ext := extPlugin.(*Extractor)
			src, err := sourcemetrics.MetricsDataSourceFactory("metrics", nil, nil)
			require.NoError(t, err)
			require.NoError(t, ext.RegisterDependencies(rt))
			require.NoError(t, rt.Configure(&datalayer.Config{
				Sources: []datalayer.DataSourceConfig{{Plugin: src, Extractors: []fwkplugin.Plugin{ext}}},
			}, logr.Discard()))

			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			ds := datastore.NewDatastore(ctx, rt)
			defer ds.Clear()

			disc, err := file.MultiClusterFactory("", json.NewDecoder(strings.NewReader(fmt.Sprintf(`{"path":%q,"watchFile":true}`, peersPath))), nil)
			require.NoError(t, err)
			n := testEndpointNotifier{ds: ds, ctx: ctx, updates: make(chan string, 16)}
			done := make(chan error, 1)
			go func() { done <- disc.(fwkdl.EndpointDiscovery).Start(ctx, n) }()

			waitForHost := func(u *url.URL) fwkdl.Endpoint {
				t.Helper()
				timeout := time.NewTimer(15 * time.Second)
				defer timeout.Stop()
				for {
					select {
					case host := <-n.updates:
						if host != u.Host {
							continue
						}
						eps := ds.PodList(datastore.AllPodsPredicate)
						require.Len(t, eps, 1)
						return eps[0]
					case err := <-done:
						t.Fatalf("discoverer ended early: %v", err)
					case <-timeout.C:
						t.Fatalf("timed out waiting for metricsHost %s", u.Host)
					}
				}
			}

			disp := src.(fwkdl.PollingDispatcher)
			epA := waitForHost(uA)
			for i, w := range tc.serverAWindows {
				if i > 0 {
					accA.Store(w[0])
					draftA.Store(w[1])
				}
				require.NoError(t, disp.Dispatch(ctx, epA))
			}
			gotA, okA := readRate(epA, ext.dk)
			require.Equal(t, tc.expectAPublished, okA)
			if tc.expectAPublished {
				assert.InDelta(t, tc.expectARate, gotA, 1e-9)
			}

			publish(uB)
			epB := waitForHost(uB)
			assert.Same(t, epA, epB, "datastore updates metricsHost in place on the same endpoint pointer")
			_, okReload := readRate(epB, ext.dk)
			assert.False(t, okReload, "prior window must be invalidated immediately when MetricsHost changes")

			require.NoError(t, disp.Dispatch(ctx, epB))
			_, okBFirst := readRate(epB, ext.dk)
			assert.False(t, okBFirst, "first scrape from new MetricsHost must establish a cold baseline")

			accB.Store(tc.serverBSecond[0])
			draftB.Store(tc.serverBSecond[1])
			require.NoError(t, disp.Dispatch(ctx, epB))
			gotBSecond, okBSecond := readRate(epB, ext.dk)
			require.True(t, okBSecond)
			assert.InDelta(t, tc.expectBSecondRate, gotBSecond, 1e-9)

			cancel()
			require.NoError(t, <-done)
		})
	}
}

func TestIsolatedGuardCancelledContext(t *testing.T) {
	t.Parallel()

	t.Run("cancelled_before_extract", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("ctx-pre", "10.0.0.1")
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		nanPayload := sourcemetrics.PrometheusMetricMap{
			DefaultAcceptedTokensMetric: counterFamily(DefaultAcceptedTokensMetric, labeledCounter(math.NaN())),
			DefaultDraftTokensMetric:    counterFamily(DefaultDraftTokensMetric, labeledCounter(200)),
		}
		require.NoError(t, ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: nanPayload, Endpoint: ep, ScrapeTime: clk.Now()}))
		ext.mu.RLock()
		assert.Empty(t, ext.states)
		ext.mu.RUnlock()
	})

	t.Run("cancelled_between_metadata_and_acquire", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("ctx-mid", "10.0.0.1")
		ctx, cancel := context.WithCancel(t.Context())
		ext.now = func() time.Time {
			cancel()
			return clk.Now()
		}

		require.NoError(t, ext.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(900, 1000), Endpoint: ep, ScrapeTime: clk.Now()}))
		_, ok := readRate(ep, ext.dk)
		assert.False(t, ok)
		ext.mu.RLock()
		assert.Empty(t, ext.states)
		ext.mu.RUnlock()
	})

	t.Run("cancelled_between_acquire_and_observe", func(t *testing.T) {
		t.Parallel()
		clk := newFakeClock(time.Unix(1000, 0))
		ext := newTestExtractor(t, "", "", clk)
		ep := newTestEndpoint("ctx-obs", "10.0.0.1")
		id, key := ext.metaIdentity(ep.GetMetadata())
		now := clk.Now()
		ctx, cancel := context.WithCancel(t.Context())

		entry, attrs, bindable := ext.acquireState(ctx, ep, id, key, now, now)
		require.NotNil(t, entry)
		cancel()
		_, _, _, _, ok := ext.observeAndBind(ctx, entry, ep, id, key, attrs, bindable, now, now, 900, 1000)
		assert.False(t, ok)
		_, live := readRate(ep, ext.dk)
		assert.False(t, live)
	})
}

func TestIsolatedGuardLiveOwnerBlocksUnretiredMap(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	lifecycle := &endpointLifecycleHandler{ext: ext}
	ep1 := newTestEndpoint("live-guard", "10.0.0.1")
	ep2 := newTestEndpoint("live-guard", "10.0.0.1")

	require.NoError(t, lifecycle.Extract(t.Context(), fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep1}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: ep1, ScrapeTime: clk.Now()}))
	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(180, 200), Endpoint: ep1, ScrapeTime: clk.Now()}))

	clk.Advance(time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(100, 1000), Endpoint: ep2, ScrapeTime: clk.Now()}))

	got1, ok1 := readRate(ep1, ext.dk)
	require.True(t, ok1)
	assert.InDelta(t, 0.9, got1, 1e-9)
	_, ok2 := readRate(ep2, ext.dk)
	assert.False(t, ok2)

	owner1 := ownerID{ptr: ep1.GetAttributes().(*fwkdl.Attributes)}
	ext.mu.RLock()
	require.NotNil(t, ext.states[ep1.GetMetadata().ID])
	assert.Equal(t, owner1, ext.states[ep1.GetMetadata().ID].owner)
	assert.False(t, ext.isRetiredLocked(owner1))
	ext.mu.RUnlock()
}

func TestIsolatedGuardDirectOlderScrapeFromOtherMap(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1002, 0))
	ext := newTestExtractor(t, "", "", clk)
	ep1 := newTestEndpoint("older-guard", "10.0.0.1")
	ep2 := newTestEndpoint("older-guard", "10.0.0.1")

	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(900, 1000), Endpoint: ep1, ScrapeTime: clk.Now()}))
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(100, 1000), Endpoint: ep2, ScrapeTime: clk.Now().Add(-time.Second)}))

	got1, ok1 := readRate(ep1, ext.dk)
	require.True(t, ok1)
	assert.InDelta(t, 0.9, got1, 1e-9)
	_, ok2 := readRate(ep2, ext.dk)
	assert.False(t, ok2)

	owner1 := ownerID{ptr: ep1.GetAttributes().(*fwkdl.Attributes)}
	ext.mu.RLock()
	assert.Empty(t, ext.liveOwner)
	require.NotNil(t, ext.states[ep1.GetMetadata().ID])
	assert.Equal(t, owner1, ext.states[ep1.GetMetadata().ID].owner)
	assert.False(t, ext.isRetiredLocked(owner1))
	ext.mu.RUnlock()
}

func TestIsolatedGuardLRUCapacityBoundary(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	now := clk.Now()

	ext.mu.Lock()
	for i := 1; i <= maxRetiredAttrs+1; i++ {
		ext.recordRetiredLocked(ownerID{customGen: uint64(i)}, now)
	}
	assert.Len(t, ext.retiredByOwner, maxRetiredAttrs)
	assert.Equal(t, maxRetiredAttrs, ext.retiredOrder.Len())
	assert.False(t, ext.isRetiredLocked(ownerID{customGen: 1}))
	assert.True(t, ext.isRetiredLocked(ownerID{customGen: maxRetiredAttrs + 1}))
	ext.mu.Unlock()
}

func TestIsolatedGuardStaleAcceptedOnlySkewDoesNotPool(t *testing.T) {
	t.Parallel()
	clk := newFakeClock(time.Unix(1000, 0))
	ext := newTestExtractor(t, "", "", clk)
	ep := newTestEndpoint("skew-stale", "10.0.0.1")

	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(0, 0), Endpoint: ep, ScrapeTime: clk.Now()}))
	clk.Advance(11 * time.Second)
	require.NoError(t, ext.Extract(t.Context(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: specPayload(50, 0), Endpoint: ep, ScrapeTime: clk.Now()}))

	ext.mu.RLock()
	st := ext.states[ep.GetMetadata().ID]
	ext.mu.RUnlock()
	require.NotNil(t, st)
	st.mu.Lock()
	assert.Equal(t, 0.0, st.pendingAccepted)
	assert.Equal(t, 0.0, st.pendingDraft)
	st.mu.Unlock()
}
