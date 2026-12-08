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
	"context"
	"net/url"
	"strconv"
	"testing"
	"time"

	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
	k8stypes "k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

// TestMultiClusterMetricsPipeline is the end-to-end path: a peer cluster's pool
// aggregates, served over httptest, flow through the multicluster source and
// extractor into the pool attributes the multicluster scorers read. Turning those
// attributes into scores is covered by the scorers' own tests.
func TestMultiClusterMetricsPipeline(t *testing.T) {
	srv := createMockServer([]MetricMock{
		{Name: defaultKVCacheUtilizationMetric, Value: 0.62},
		{Name: defaultQueueSizeMetric, Value: 4},
	})
	defer srv.Close()

	u, err := url.Parse(srv.URL)
	require.NoError(t, err)
	source, err := sourcemetrics.NewHTTPMultiClusterMetricsDataSource(u.Scheme, u.Path, "mc-source")
	require.NoError(t, err)
	ext, err := NewMultiClusterMetricsExtractor("mc-extractor", nil)
	require.NoError(t, err)
	require.NoError(t, source.AppendExtractor(ext))

	ep := newEndpointAt(mustHost(t, srv.URL), nil)
	require.NoError(t, source.Dispatch(context.Background(), ep))

	kv, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.MultiClusterKVCacheUtilizationDataKey)
	require.True(t, ok, "pool KV-cache utilization attribute")
	require.InDelta(t, 0.62, float64(kv), 1e-9)
	q, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.MultiClusterQueueSizeDataKey)
	require.True(t, ok, "pool queue size attribute")
	require.InDelta(t, 4, float64(q), 1e-9)
}

func gauge(v float64) *dto.MetricFamily {
	return &dto.MetricFamily{
		Type:   dto.MetricType_GAUGE.Enum(),
		Metric: []*dto.Metric{{Gauge: &dto.Gauge{Value: ptr.To(v)}}},
	}
}

func TestMultiClusterMetricsExtractor(t *testing.T) {
	tests := []struct {
		name    string
		data    sourcemetrics.PrometheusMetricMap
		wantErr bool
		wantKV  *float64 // nil = attribute expected absent
		wantQ   *float64
		// wantStamp: the scrape time is written when any aggregate was read.
		wantStamp *float64
	}{
		{
			name: "both aggregates present",
			data: sourcemetrics.PrometheusMetricMap{
				defaultKVCacheUtilizationMetric: gauge(0.42),
				defaultQueueSizeMetric:          gauge(7),
			},
			wantKV:    ptr.To(0.42),
			wantQ:     ptr.To(7.0),
			wantStamp: ptr.To(1_800_000_000.0),
		},
		{
			name: "missing queue still writes kv, the stamp, and errors",
			data: sourcemetrics.PrometheusMetricMap{
				defaultKVCacheUtilizationMetric: gauge(0.9),
			},
			wantErr:   true,
			wantKV:    ptr.To(0.9),
			wantStamp: ptr.To(1_800_000_000.0),
		},
		{
			name:    "empty map errors and writes nothing",
			data:    sourcemetrics.PrometheusMetricMap{},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ext, err := NewMultiClusterMetricsExtractor("multicluster-metrics", nil)
			require.NoError(t, err)
			require.Equal(t, MultiClusterMetricsExtractorType, ext.TypedName().Type)
			ext.now = func() time.Time { return time.Unix(1_800_000_000, 0) }

			ep := fwkdl.NewEndpoint(nil, nil)
			err = ext.Extract(context.Background(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: tc.data, Endpoint: ep})
			if tc.wantErr {
				require.Error(t, err)
			} else {
				require.NoError(t, err)
			}

			assertAttr(t, ep, attrmetrics.MultiClusterKVCacheUtilizationDataKey, tc.wantKV)
			assertAttr(t, ep, attrmetrics.MultiClusterQueueSizeDataKey, tc.wantQ)
			assertAttr(t, ep, attrmetrics.MultiClusterMetricsUpdatedAtDataKey, tc.wantStamp)
			if _, ok := fwkdl.ReadAttribute[attrmetrics.MultiClusterFlowControl](ep.GetAttributes(), attrmetrics.MultiClusterFlowControlDataKey); ok {
				t.Fatal("flow-control bands written for a pool without flow control")
			}
		})
	}
}

func assertAttr(t *testing.T, ep fwkdl.Endpoint, key fwkplugin.DataKey, want *float64) {
	t.Helper()
	got, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), key)
	if want == nil {
		require.False(t, ok, "expected %s absent", key)
		return
	}
	require.True(t, ok, "expected %s present", key)
	require.InDelta(t, *want, float64(got), 1e-9)
}

// A custom metric name resolves to the same attribute key.
func TestMultiClusterMetricsExtractorCustomNames(t *testing.T) {
	ext, err := NewMultiClusterMetricsExtractor("multicluster-metrics", &multiClusterMetricsExtractorParams{
		KVCacheUtilizationMetric: "custom_kv",
		QueueSizeMetric:          "custom_queue",
	})
	require.NoError(t, err)

	ep := fwkdl.NewEndpoint(nil, nil)
	data := sourcemetrics.PrometheusMetricMap{"custom_kv": gauge(0.3), "custom_queue": gauge(2)}
	require.NoError(t, ext.Extract(context.Background(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: data, Endpoint: ep}))

	kv, ok := attrmetrics.ReadScalarMetricValue(ep.GetAttributes(), attrmetrics.MultiClusterKVCacheUtilizationDataKey)
	require.True(t, ok)
	require.InDelta(t, 0.3, float64(kv), 1e-9)
}

func TestMultiClusterMetricsExtractorInvalidMetricName(t *testing.T) {
	_, err := NewMultiClusterMetricsExtractor("multicluster-metrics", &multiClusterMetricsExtractorParams{KVCacheUtilizationMetric: "1_bad"})
	require.Error(t, err)
}

func labeled(priority string, labels ...string) []*dto.LabelPair {
	pairs := []*dto.LabelPair{{Name: ptr.To("priority"), Value: ptr.To(priority)}}
	for i := 0; i+1 < len(labels); i += 2 {
		pairs = append(pairs, &dto.LabelPair{Name: ptr.To(labels[i]), Value: ptr.To(labels[i+1])})
	}
	return pairs
}

func flowPayload(held map[string]float64, waits map[string][2]float64) sourcemetrics.PrometheusMetricMap {
	heldFamily := &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum()}
	for p, v := range held {
		// Two tenants per priority, summed by the extractor.
		heldFamily.Metric = append(heldFamily.Metric,
			&dto.Metric{Label: labeled(p, "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(v / 2)}},
			&dto.Metric{Label: labeled(p, "fairness_id", "y"), Gauge: &dto.Gauge{Value: ptr.To(v / 2)}})
	}
	waitFamily := &dto.MetricFamily{Type: dto.MetricType_HISTOGRAM.Enum()}
	for p, sc := range waits {
		waitFamily.Metric = append(waitFamily.Metric, &dto.Metric{Label: labeled(p, "outcome", "Dispatched"),
			Histogram: &dto.Histogram{SampleSum: ptr.To(sc[0]), SampleCount: ptr.To(uint64(sc[1]))}})
	}
	return sourcemetrics.PrometheusMetricMap{
		defaultKVCacheUtilizationMetric: gauge(0.5),
		defaultQueueSizeMetric:          gauge(1),
		defaultFlowControlQueueMetric:   heldFamily,
		defaultFlowControlWaitMetric:    waitFamily,
	}
}

func waitSeries(priority, tenant string, sum, count float64) *dto.Metric {
	return &dto.Metric{Label: labeled(priority, "fairness_id", tenant, "outcome", "Dispatched"),
		Histogram: &dto.Histogram{SampleSum: ptr.To(sum), SampleCount: ptr.To(uint64(count))}}
}

// flowScraper scrapes one endpoint with a settable clock.
type flowScraper struct {
	t     *testing.T
	ext   *MultiClusterMetricsExtractor
	ep    fwkdl.Endpoint
	clock time.Time
}

func newFlowScraper(t *testing.T) *flowScraper {
	ext, err := NewMultiClusterMetricsExtractor("multicluster-metrics", nil)
	require.NoError(t, err)
	s := &flowScraper{t: t, ext: ext, ep: fwkdl.NewEndpoint(nil, nil), clock: time.Unix(1_800_000_000, 0)}
	ext.now = func() time.Time { return s.clock }
	return s
}

// scrape advances the clock and scrapes; nil families are left out of the payload.
func (s *flowScraper) scrape(after time.Duration, held []*dto.Metric, waits []*dto.Metric) (attrmetrics.MultiClusterFlowControl, bool) {
	payload := sourcemetrics.PrometheusMetricMap{defaultKVCacheUtilizationMetric: gauge(0.5), defaultQueueSizeMetric: gauge(1)}
	if held != nil {
		payload[defaultFlowControlQueueMetric] = &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum(), Metric: held}
	}
	if waits != nil {
		payload[defaultFlowControlWaitMetric] = &dto.MetricFamily{Type: dto.MetricType_HISTOGRAM.Enum(), Metric: waits}
	}
	return s.extract(after, payload)
}

// extract advances the clock, extracts payload and returns the bands.
func (s *flowScraper) extract(after time.Duration, payload sourcemetrics.PrometheusMetricMap) (attrmetrics.MultiClusterFlowControl, bool) {
	s.clock = s.clock.Add(after)
	require.NoError(s.t, s.ext.Extract(context.Background(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{Payload: payload, Endpoint: s.ep}))
	return fwkdl.ReadAttribute[attrmetrics.MultiClusterFlowControl](s.ep.GetAttributes(), attrmetrics.MultiClusterFlowControlDataKey)
}

// TestFlowControlIdleTenantIsNotAReset: when one tenant's series is deleted, the
// priority's summed count drops. Read as a reset, RecentWait would turn into the
// other tenant's lifetime mean (10 s) instead of the recent 1 s.
func TestFlowControlIdleTenantIsNotAReset(t *testing.T) {
	s := newFlowScraper(t)
	s.scrape(0, nil, []*dto.Metric{waitSeries("40", "x", 1000, 100), waitSeries("40", "y", 1000, 100)})
	b, _ := s.scrape(10*time.Second, nil, []*dto.Metric{waitSeries("40", "x", 1001, 101), waitSeries("40", "y", 1001, 101)})
	require.InDelta(t, 1.0, b[40].RecentWait, 1e-9)
	b, _ = s.scrape(10*time.Second, nil, []*dto.Metric{waitSeries("40", "y", 1002, 102)})
	require.InDelta(t, 1.0, b[40].RecentWait, 1e-9, "x went idle; the window still reads 1 s")
	require.InDelta(t, float64(s.clock.Unix()), b[40].LastProgress, 1e-6)
}

// TestFlowControlBandsClearedWhenFamiliesVanish: once every flow is deleted the
// pool reports no families; old bands must not stay on the endpoint.
func TestFlowControlBandsClearedWhenFamiliesVanish(t *testing.T) {
	s := newFlowScraper(t)
	s.scrape(0, nil, []*dto.Metric{waitSeries("60", "x", 0, 0)})
	b, _ := s.scrape(10*time.Second, nil, []*dto.Metric{waitSeries("60", "x", 50, 2)})
	require.InDelta(t, 25, b[60].RecentWait, 1e-9, "a spike")
	b, ok := s.scrape(10*time.Second, nil, nil)
	require.True(t, ok)
	require.Empty(t, b, "no flows left: no bands")
}

// TestFlowControlIdleBandStartsFresh: a priority whose series were deleted is
// forgotten, so a new request that is only held (no histogram yet) does not
// inherit the last progress of minutes ago and look stalled.
func TestFlowControlIdleBandStartsFresh(t *testing.T) {
	s := newFlowScraper(t)
	held := func(n float64) []*dto.Metric {
		return []*dto.Metric{{Label: labeled("60", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(n)}}}
	}
	s.scrape(0, held(0), []*dto.Metric{waitSeries("60", "x", 10, 5)})
	s.scrape(10*time.Second, held(0), []*dto.Metric{waitSeries("60", "x", 12, 6)})
	s.scrape(5*time.Minute, held(0), []*dto.Metric{}) // series deleted while idle
	b, _ := s.scrape(10*time.Second, held(1), []*dto.Metric{})
	require.InDelta(t, float64(s.clock.Unix()), b[60].LastProgress, 1e-6, "first sight of the new request")
	require.Zero(t, b[60].RecentWait)

	// A held band that never progresses still ages, so a real stall shows.
	b, _ = s.scrape(20*time.Second, held(1), []*dto.Metric{})
	require.InDelta(t, float64(s.clock.Unix()-20), b[60].LastProgress, 1e-6)
}

// TestFlowControlStallClockStartsWhenHeld: a band whose series outlives an idle
// spell keeps its last departure time; when it starts holding again, the stall
// clock starts then, or its first held request reads as a long stall.
func TestFlowControlStallClockStartsWhenHeld(t *testing.T) {
	s := newFlowScraper(t)
	held := func(n float64) []*dto.Metric {
		return []*dto.Metric{{Label: labeled("40", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(n)}}}
	}
	s.scrape(0, held(0), []*dto.Metric{waitSeries("40", "x", 10, 5)})
	s.scrape(10*time.Second, held(0), []*dto.Metric{waitSeries("40", "x", 12, 6)}) // last departure
	s.scrape(time.Minute, held(0), []*dto.Metric{waitSeries("40", "x", 12, 6)})    // idle, series kept
	b, _ := s.scrape(10*time.Second, held(3), []*dto.Metric{waitSeries("40", "x", 12, 6)})
	require.InDelta(t, float64(s.clock.Unix()), b[40].LastProgress, 1e-6, "holding again starts the stall clock")
	b, _ = s.scrape(20*time.Second, held(3), []*dto.Metric{waitSeries("40", "x", 12, 6)})
	require.InDelta(t, float64(s.clock.Unix()-20), b[40].LastProgress, 1e-6, "still held, no departure: it ages")
}

// TestFlowControlPartialScrapeKeepsBaseline: a scrape that lost only the wait
// family must not wipe the per-series baseline, or the next scrape would count
// lifetime totals as recent.
func TestFlowControlPartialScrapeKeepsBaseline(t *testing.T) {
	s := newFlowScraper(t)
	held := []*dto.Metric{{Label: labeled("40", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(0.0)}}}
	s.scrape(0, held, []*dto.Metric{waitSeries("40", "x", 10000, 100)}) // lifetime mean 100 s
	b, _ := s.scrape(10*time.Second, held, []*dto.Metric{waitSeries("40", "x", 10001, 101)})
	require.InDelta(t, 1.0, b[40].RecentWait, 1e-9)
	s.scrape(5*time.Second, held, nil) // wait family missing from this scrape
	b, _ = s.scrape(5*time.Second, held, []*dto.Metric{waitSeries("40", "x", 10002, 102)})
	require.InDelta(t, 1.0, b[40].RecentWait, 1e-9, "the window still reads 1 s, not the lifetime 100 s")
}

// TestFlowControlBothFamiliesMissingKeepsBaseline: a scrape without either
// flow-control family clears the bands but keeps the per-series baseline, so a
// series that comes back with its counters intact is not read as recent.
func TestFlowControlBothFamiliesMissingKeepsBaseline(t *testing.T) {
	s := newFlowScraper(t)
	s.scrape(0, nil, []*dto.Metric{waitSeries("40", "x", 10000, 100)}) // lifetime mean 100 s
	b, _ := s.scrape(10*time.Second, nil, []*dto.Metric{waitSeries("40", "x", 10001, 101)})
	require.InDelta(t, 1.0, b[40].RecentWait, 1e-9)
	b, _ = s.scrape(5*time.Second, nil, nil)
	require.Empty(t, b, "no families: no bands")
	b, _ = s.scrape(5*time.Second, nil, []*dto.Metric{waitSeries("40", "x", 10002, 102)})
	require.InDelta(t, 1.0, b[40].RecentWait, 1e-9, "the returning series reads 1 s, not the lifetime 100 s")
}

// TestEndpointStatePruned: the state of an endpoint not scraped for
// endpointStateTTL (a removed cluster) is dropped.
func TestEndpointStatePruned(t *testing.T) {
	s := newFlowScraper(t)
	s.scrape(0, nil, []*dto.Metric{waitSeries("40", "x", 1, 1)})
	other := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: k8stypes.NamespacedName{Name: "other"}}, nil)
	s.clock = s.clock.Add(endpointStateTTL + time.Minute)
	require.NoError(t, s.ext.Extract(context.Background(), fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
		Payload: sourcemetrics.PrometheusMetricMap{defaultKVCacheUtilizationMetric: gauge(0.5), defaultQueueSizeMetric: gauge(1)}, Endpoint: other}))
	require.Len(t, s.ext.waits, 0, "the first endpoint's history was dropped")
	require.Contains(t, s.ext.seen, "/other")
}

// TestFlowControlPartialScrapeExpires: a pool that keeps reporting the held
// family without the wait family for a whole window has lost its series; its
// bands stop being kept active.
func TestFlowControlPartialScrapeExpires(t *testing.T) {
	s := newFlowScraper(t)
	held := []*dto.Metric{{Label: labeled("40", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(0.0)}}}
	s.scrape(0, held, []*dto.Metric{waitSeries("40", "x", 10, 5)})
	b, _ := s.scrape(10*time.Second, held, nil)
	require.Contains(t, b, 40, "a brief partial scrape keeps the band")
	s.scrape(types.RecentWaitWindow, held, nil)
	b, _ = s.scrape(10*time.Second, held, nil)
	require.NotContains(t, b, 40, "partial for over a window: the band expires")
}

// TestFlowControlIgnoresRejections: fast rejections must not pull a band's
// recent wait down or count as progress.
func TestFlowControlIgnoresRejections(t *testing.T) {
	s := newFlowScraper(t)
	rejected := func(sum, count float64) *dto.Metric {
		return &dto.Metric{Label: labeled("40", "fairness_id", "x", "outcome", "RejectedCapacity"),
			Histogram: &dto.Histogram{SampleSum: ptr.To(sum), SampleCount: ptr.To(uint64(count))}}
	}
	held := []*dto.Metric{{Label: labeled("40", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(5.0)}}}
	s.scrape(0, held, []*dto.Metric{waitSeries("40", "x", 0, 0), rejected(0, 0)})
	b, _ := s.scrape(10*time.Second, held, []*dto.Metric{waitSeries("40", "x", 30, 1), rejected(1, 100)})
	require.InDelta(t, 30, b[40].RecentWait, 1e-9, "100 instant rejections do not dilute a 30 s wait")
	first := b[40].LastProgress
	b, _ = s.scrape(20*time.Second, held, []*dto.Metric{waitSeries("40", "x", 30, 1), rejected(2, 200)})
	require.InDelta(t, first, b[40].LastProgress, 1e-6, "rejections are not progress")
}

// TestFlowControlCountsExpired: under overload most requests expire after their
// TTL, or are cancelled by clients that give up first, while a few dispatch
// fast. Both count in the wait, so it goes over the default 10 s
// maxWaitSeconds, but only a dispatch is progress.
func TestFlowControlCountsExpired(t *testing.T) {
	s := newFlowScraper(t)
	left := func(outcome string, sum, count float64) *dto.Metric {
		return &dto.Metric{Label: labeled("40", "fairness_id", "x", "outcome", outcome),
			Histogram: &dto.Histogram{SampleSum: ptr.To(sum), SampleCount: ptr.To(uint64(count))}}
	}
	held := []*dto.Metric{{Label: labeled("40", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(50.0)}}}
	s.scrape(0, held, []*dto.Metric{waitSeries("40", "x", 0, 0), left("EvictedTTL", 0, 0), left("EvictedContextCancelled", 0, 0)})
	b, _ := s.scrape(10*time.Second, held, []*dto.Metric{waitSeries("40", "x", 5, 10),
		left("EvictedTTL", 1200, 60), left("EvictedContextCancelled", 600, 30)})
	require.InDelta(t, 18.05, b[40].RecentWait, 1e-9, "(90*20 + 10*0.5)/100")
	first := b[40].LastProgress
	b, _ = s.scrape(10*time.Second, held, []*dto.Metric{waitSeries("40", "x", 5, 10),
		left("EvictedTTL", 1400, 70), left("EvictedContextCancelled", 800, 40)})
	require.InDelta(t, first, b[40].LastProgress, 1e-6, "an expiry or a cancellation is not progress")
}

func TestMultiClusterFlowControlBands(t *testing.T) {
	s := newFlowScraper(t)
	start := float64(s.clock.Unix())

	// First scrape: held per priority, no history yet.
	b, ok := s.extract(0, flowPayload(map[string]float64{"60": 4, "40": 200}, map[string][2]float64{"60": {10, 100}, "40": {500, 50}}))
	require.True(t, ok)
	require.InDelta(t, 4, b[60].Held, 1e-9)
	require.InDelta(t, 200, b[40].Held, 1e-9)
	require.Zero(t, b[60].RecentWait)
	require.InDelta(t, start, b[60].LastProgress, 1e-6)

	// 10 s later: 60 moved 20 requests that waited 1 s each; 40 moved none.
	b, _ = s.extract(10*time.Second, flowPayload(map[string]float64{"60": 2, "40": 230}, map[string][2]float64{"60": {30, 120}, "40": {500, 50}}))
	require.InDelta(t, 1.0, b[60].RecentWait, 1e-9)
	require.InDelta(t, start+10, b[60].LastProgress, 1e-6)
	require.Zero(t, b[40].RecentWait)
	require.InDelta(t, start, b[40].LastProgress, 1e-6, "a band with no departures keeps its last progress")

	// Counter reset (pool EPP restarted): the new totals are growth, not
	// negative waits. The window still holds the 20 requests of 10 s ago.
	b, _ = s.extract(10*time.Second, flowPayload(map[string]float64{"60": 1}, map[string][2]float64{"60": {1, 2}}))
	require.InDelta(t, 21.0/22, b[60].RecentWait, 1e-9, "20 requests waited 1 s, then 2 waited 1 s in total")
	require.InDelta(t, start+20, b[60].LastProgress, 1e-6)
}

// TestFlowControlWaitBetweenDepartures: scrapes are seconds apart and a
// backed-up band lets a request go only every few scrapes, so a per-scrape
// mean would read 0 between departures and show room. The 30 s window keeps
// the wait visible.
func TestFlowControlWaitBetweenDepartures(t *testing.T) {
	s := newFlowScraper(t)
	start := float64(s.clock.Unix())
	wait := func(after time.Duration, sum, count float64) attrmetrics.FlowControlBand {
		b, ok := s.extract(after, flowPayload(map[string]float64{"40": 18}, map[string][2]float64{"40": {sum, count}}))
		require.True(t, ok)
		return b[40]
	}
	wait(0, 0, 0)
	require.InDelta(t, 15, wait(2*time.Second, 15, 1).RecentWait, 1e-9, "a request left after 15 s")
	require.InDelta(t, 15, wait(2*time.Second, 15, 1).RecentWait, 1e-9, "no departure this scrape: still 15 s")
	require.InDelta(t, 15, wait(2*time.Second, 15, 1).RecentWait, 1e-9)
	require.InDelta(t, 15, wait(2*time.Second, 30, 2).RecentWait, 1e-9, "a second one, also 15 s")
	// Past the window with no departure: the wait ages out, and the stall rule
	// takes over from the last progress at 8 s.
	b := wait(52*time.Second, 30, 2)
	require.Zero(t, b.RecentWait)
	require.InDelta(t, start+8, b.LastProgress, 1e-6)
}

// TestFlowControlNewBandCountsFirstWaits: a priority's wait series appears only
// when its first request leaves the queue. On a pool already tracked its first
// waits must count, or a high-priority band stuck behind full slots stays
// invisible until a second request leaves. On the very first scrape of a pool
// nothing is known about the past: no wait.
func TestFlowControlNewBandCountsFirstWaits(t *testing.T) {
	s := newFlowScraper(t)
	s.extract(0, flowPayload(map[string]float64{"40": 18}, map[string][2]float64{"40": {100, 10}})) // no priority-60 series yet
	b, _ := s.extract(2*time.Second, flowPayload(map[string]float64{"40": 18}, map[string][2]float64{"40": {100, 10}, "60": {14, 1}}))
	require.InDelta(t, 14, b[60].RecentWait, 1e-9, "the new band's first request waited 14 s")

	b, _ = newFlowScraper(t).extract(0, flowPayload(nil, map[string][2]float64{"60": {500, 10}}))
	require.Zero(t, b[60].RecentWait)
}

// TestReadyEndpoints: the cluster weight is its ready pods. A new count applies
// once it held for readyEndpointsHold (readyFromZeroHold from 0), so a pod
// restart moves nothing; a drop to 0 applies at once; a count that stops being
// reported is kept for the hold, then becomes readyNotReported.
func TestReadyEndpoints(t *testing.T) {
	const absent = -100.0 // no attribute
	n := func(v float64) *float64 { return &v }
	type step struct {
		after time.Duration
		ready *float64 // nil: not in the payload
		want  float64
		why   string
	}
	for name, steps := range map[string][]step{
		"hold": {
			{0, nil, absent, "never reported: no attribute"},
			{0, n(5), 5, "first count applies at once"},
			{10 * time.Second, n(4), 5, "a pod restarting: held"},
			{10 * time.Second, n(5), 5, "back before the hold: never applied"},
			{10 * time.Second, n(4), 5, "down again: the hold restarts"},
			{4 * time.Minute, n(4), 5, "still held"},
			{time.Minute, n(4), 4, "held 5 min: applies"},
			{10 * time.Second, n(0), 0, "no pods: at once"},
			{10 * time.Second, n(4), 0, "back up: held"},
			{5 * time.Minute, n(4), 4, "applies"},
		},
		"from zero": {
			{0, n(4), 4, "first count"},
			{time.Second, n(0), 0, "drop to 0 at once"},
			{time.Second, n(2), 0, "back up: held"},
			{30 * time.Second, n(2), 2, "from 0 the short hold (30 s) applies"},
		},
		"stops reported": {
			{0, n(8), 8, "first count"},
			{0, nil, 8, "one missing scrape keeps the count"},
			{readyEndpointsHold, nil, readyNotReported, "missing for the hold: no stale count"},
			{0, n(6), 6, "reported again: first count applies at once"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			s := newFlowScraper(t)
			for i, st := range steps {
				payload := sourcemetrics.PrometheusMetricMap{defaultKVCacheUtilizationMetric: gauge(0.5), defaultQueueSizeMetric: gauge(1)}
				if st.ready != nil {
					payload[defaultReadyEndpointsMetric] = gauge(*st.ready)
				}
				s.extract(st.after, payload)
				got := absent
				if v, ok := attrmetrics.ReadScalarMetricValue(s.ep.GetAttributes(), attrmetrics.MultiClusterReadyEndpointsDataKey); ok {
					got = float64(v)
				}
				require.InDelta(t, st.want, got, 0, "step %d: %s", i, st.why)
			}
		})
	}
}

// TestFlowControlFromReplicasGauges: a pool whose replicas export the shared
// gauges reads the same bands from any replica. A band progresses when the last
// dispatch time changes, on the hub's clock, and ages while it is held without one.
func TestFlowControlFromReplicasGauges(t *testing.T) {
	s := newFlowScraper(t)
	replicas := func(held, wait, last float64) sourcemetrics.PrometheusMetricMap {
		g := func(v float64) *dto.MetricFamily {
			return &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{
				{Label: labeled("60", "inference_pool", "p"), Gauge: &dto.Gauge{Value: ptr.To(v)}}}}
		}
		return sourcemetrics.PrometheusMetricMap{
			defaultKVCacheUtilizationMetric: gauge(0.5), defaultQueueSizeMetric: gauge(1),
			// A replica's own histogram differs per replica and must be ignored.
			defaultFlowControlWaitMetric: {Type: dto.MetricType_HISTOGRAM.Enum(), Metric: []*dto.Metric{waitSeries("60", "x", held*100, held*10)}},
			replicasQueueMetric:          g(held), replicasWaitMetric: g(wait), replicasLastDispatchMetric: g(last),
		}
	}
	start := float64(s.clock.Unix())
	b, _ := s.extract(0, replicas(7, 10, 100))
	require.Equal(t, attrmetrics.FlowControlBand{Held: 7, RecentWait: 10, LastProgress: start}, b[60])

	b, _ = s.extract(10*time.Second, replicas(7, 10, 100))
	require.InDelta(t, start, b[60].LastProgress, 1e-6, "held, no dispatch: it ages")
	b, _ = s.extract(10*time.Second, replicas(7, 12, 105))
	require.InDelta(t, start+20, b[60].LastProgress, 1e-6, "a dispatch on any replica is progress")
	require.InDelta(t, 12, b[60].RecentWait, 1e-9)
	b, _ = s.extract(10*time.Second, replicas(7, 12, 95))
	require.InDelta(t, start+20, b[60].LastProgress, 1e-6, "the last dispatcher went away: not progress")
	b, _ = s.extract(10*time.Second, replicas(7, 12, 105))
	require.InDelta(t, start+20, b[60].LastProgress, 1e-6, "a replica back to 105 after a lagging one: not progress")

	// The registry omits a family with no series, so the last band going away removes them all.
	b, _ = s.extract(10*time.Second, sourcemetrics.PrometheusMetricMap{defaultKVCacheUtilizationMetric: gauge(0.5), defaultQueueSizeMetric: gauge(1)})
	require.Empty(t, b, "no bands reported: none kept")
}

// TestFlowControlFromGaugesBackToHistogram: when a scrape loses one of the
// replicas gauges, the histogram takes over from the baseline it kept while the
// gauges ran: no panic, and its lifetime totals do not read as a recent wait.
func TestFlowControlFromGaugesBackToHistogram(t *testing.T) {
	s := newFlowScraper(t)
	g := func(v float64) *dto.MetricFamily {
		return &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{
			{Label: labeled("60", "inference_pool", "p"), Gauge: &dto.Gauge{Value: ptr.To(v)}}}}
	}
	histogram := &dto.MetricFamily{Type: dto.MetricType_HISTOGRAM.Enum(), Metric: []*dto.Metric{waitSeries("60", "x", 700, 70)}}
	b, _ := s.extract(0, sourcemetrics.PrometheusMetricMap{
		defaultKVCacheUtilizationMetric: gauge(0.5), defaultQueueSizeMetric: gauge(1),
		defaultFlowControlQueueMetric: g(7), defaultFlowControlWaitMetric: histogram,
		replicasQueueMetric: g(7), replicasWaitMetric: g(10), replicasLastDispatchMetric: g(100),
	})
	require.InDelta(t, 10, b[60].RecentWait, 1e-9)

	b, _ = s.extract(time.Second, sourcemetrics.PrometheusMetricMap{
		defaultKVCacheUtilizationMetric: gauge(0.5), defaultQueueSizeMetric: gauge(1),
		defaultFlowControlQueueMetric: g(7), defaultFlowControlWaitMetric: histogram,
		replicasQueueMetric: g(7), replicasWaitMetric: g(10),
	})
	require.Equal(t, 7.0, b[60].Held)
	require.Zero(t, b[60].RecentWait, "the histogram's lifetime totals are a baseline")
}

// TestFlowControlReplicasGaugesKeepPredictedWait: the gauges carry no dispatch count, so a
// band from them keeps the predicted wait of the scraped replica's own queue and histogram.
func TestFlowControlReplicasGaugesKeepPredictedWait(t *testing.T) {
	s := newFlowScraper(t)
	family := func(typ dto.MetricType, metric *dto.Metric) *dto.MetricFamily {
		metric.Label = append(metric.Label, &dto.LabelPair{Name: ptr.To("inference_pool"), Value: ptr.To("p")})
		return &dto.MetricFamily{Type: typ.Enum(), Metric: []*dto.Metric{metric}}
	}
	scrape := func(after time.Duration, ownHeld, dispatched float64) attrmetrics.FlowControlBand {
		g := func(v float64) *dto.MetricFamily {
			return family(dto.MetricType_GAUGE, &dto.Metric{Label: labeled("40"), Gauge: &dto.Gauge{Value: ptr.To(v)}})
		}
		b, _ := s.extract(after, sourcemetrics.PrometheusMetricMap{
			defaultKVCacheUtilizationMetric: gauge(0.5), defaultQueueSizeMetric: gauge(1),
			defaultFlowControlQueueMetric: g(ownHeld),
			defaultFlowControlWaitMetric:  family(dto.MetricType_HISTOGRAM, waitSeries("40", "x", dispatched, dispatched)),
			replicasQueueMetric:           g(2 * ownHeld), replicasWaitMetric: g(3), replicasLastDispatchMetric: g(dispatched),
		})
		return b[40]
	}
	scrape(0, 30, 100)
	scrape(time.Second, 30, 105)
	b := scrape(time.Second, 30, 110)
	require.InDelta(t, 60, b.Held, 1e-9, "held summed over the replicas")
	require.InDelta(t, 3, b.RecentWait, 1e-9)
	require.InDelta(t, 6, b.PredictedWait, 1e-9, "this replica's 30 held at its 5/s")
}

// TestFlowControlReplicasDrainRate: with the drain rate gauge the predicted wait is the replicas'
// held requests divided by their summed drain rate, so a scrape that moves to another replica,
// whose own counters jump, does not read low.
func TestFlowControlReplicasDrainRate(t *testing.T) {
	s := newFlowScraper(t)
	family := func(typ dto.MetricType, metric *dto.Metric) *dto.MetricFamily {
		metric.Label = append(metric.Label, &dto.LabelPair{Name: ptr.To("inference_pool"), Value: ptr.To("p")})
		return &dto.MetricFamily{Type: typ.Enum(), Metric: []*dto.Metric{metric}}
	}
	scrape := func(after time.Duration, dispatched, held, rate float64) attrmetrics.FlowControlBand {
		g := func(v float64) *dto.MetricFamily {
			return family(dto.MetricType_GAUGE, &dto.Metric{Label: labeled("40"), Gauge: &dto.Gauge{Value: ptr.To(v)}})
		}
		b, _ := s.extract(after, sourcemetrics.PrometheusMetricMap{
			defaultKVCacheUtilizationMetric: gauge(0.5), defaultQueueSizeMetric: gauge(1),
			defaultFlowControlQueueMetric: g(30),
			defaultFlowControlWaitMetric:  family(dto.MetricType_HISTOGRAM, waitSeries("40", "x", dispatched, dispatched)),
			replicasQueueMetric:           g(held), replicasWaitMetric: g(3), replicasLastDispatchMetric: g(dispatched),
			replicasDrainRateMetric: g(rate),
		})
		return b[40]
	}
	scrape(0, 100, 60, 10)
	scrape(time.Second, 105, 60, 10)
	require.InDelta(t, 6, scrape(time.Second, 110, 60, 10).PredictedWait, 1e-9, "60 held at 10/s")
	require.InDelta(t, 6, scrape(time.Second, 510, 60, 10).PredictedWait, 1e-9, "another replica's counters")
	require.Zero(t, scrape(time.Second, 515, 60, 0).PredictedWait, "no drain rate, no prediction")
	require.Zero(t, scrape(time.Second, 520, 0, 10).PredictedWait, "holds none")
}

// TestFlowControlPoolsMergeToWorse: a cluster scraped for two pools (P/D prefill and decode EPPs)
// reads as the worse pool. Pooled together, decode's 15 s waits would average to about 2.6 s with
// prefill's many fast ones and show room.
func TestFlowControlPoolsMergeToWorse(t *testing.T) {
	s := newFlowScraper(t)
	start := float64(s.clock.Unix())
	scrape := func(after time.Duration,
		prefillSum, prefillN, decodeHeld, decodeSum, decodeN float64) attrmetrics.FlowControlBand {
		pool := func(name string, held, sum, n float64) (*dto.Metric, *dto.Metric) {
			// Named by path: both EPPs report an empty inference_pool.
			path := sourcemetrics.MetricsPathSeriesLabel
			return &dto.Metric{Label: labeled("0", "inference_pool", "", path, name), Gauge: &dto.Gauge{Value: ptr.To(held)}},
				&dto.Metric{Label: labeled("0", "inference_pool", "", path, name, "outcome", "Dispatched"),
					Histogram: &dto.Histogram{SampleSum: ptr.To(sum), SampleCount: ptr.To(uint64(n))}}
		}
		ph, pw := pool("prefill", 0, prefillSum, prefillN)
		dh, dw := pool("decode", decodeHeld, decodeSum, decodeN)
		b, _ := s.scrape(after, []*dto.Metric{ph, dh}, []*dto.Metric{pw, dw})
		return b[0]
	}

	scrape(0, 0, 100, 0, 0, 100)
	// Prefill moved 50 requests that waited 0.1 s; decode moved 10 that waited 15 s and holds 8.
	b := scrape(10*time.Second, 5, 150, 8, 150, 110)
	require.InDelta(t, 15.0, b.RecentWait, 1e-9)
	require.InDelta(t, 8, b.Held, 1e-9)
	// Prefill keeps moving, decode holds 8 and moves none: its stall shows.
	b = scrape(15*time.Second, 6, 160, 8, 150, 110)
	require.InDelta(t, start+10, b.LastProgress, 1e-6)

	// Each pool's history goes with its endpoint.
	require.Len(t, s.ext.waits, 2)
	s.clock, s.ext.lastPrune = s.clock.Add(endpointStateTTL+2*time.Minute), 0
	s.ext.prune("another-endpoint")
	require.Empty(t, s.ext.waits)
}

// TestFlowControlPoolQuietAndGone: a pool that skips a scrape keeps its history, and the bands
// of pools that stop reporting expire instead of staying backed up.
func TestFlowControlPoolQuietAndGone(t *testing.T) {
	s := newFlowScraper(t)
	wait := func(pool string, sum, n float64) *dto.Metric {
		return &dto.Metric{Label: labeled("0", "inference_pool", pool, "outcome", "Dispatched"),
			Histogram: &dto.Histogram{SampleSum: ptr.To(sum), SampleCount: ptr.To(uint64(n))}}
	}
	s.scrape(0, []*dto.Metric{}, []*dto.Metric{wait("prefill", 0, 10), wait("decode", 0, 10)})
	b, _ := s.scrape(10*time.Second, []*dto.Metric{}, []*dto.Metric{wait("decode", 150, 20)}) // prefill quiet
	require.InDelta(t, 15.0, b[0].RecentWait, 1e-9)
	b, ok := s.scrape(time.Minute, nil, nil)
	require.True(t, ok)
	require.Empty(t, b)
}

// TestMultiClusterPoolScalars: across pools, KV and queue take the fullest pool, ready pods the smallest.
func TestMultiClusterPoolScalars(t *testing.T) {
	two := func(a, b float64) *dto.MetricFamily {
		path := sourcemetrics.MetricsPathSeriesLabel
		return &dto.MetricFamily{Type: dto.MetricType_GAUGE.Enum(), Metric: []*dto.Metric{
			{Label: labeled("x", path, "/metrics/prefill"), Gauge: &dto.Gauge{Value: ptr.To(a)}},
			{Label: labeled("x", path, "/metrics/decode"), Gauge: &dto.Gauge{Value: ptr.To(b)}}}}
	}
	s := newFlowScraper(t)
	s.extract(0, sourcemetrics.PrometheusMetricMap{defaultKVCacheUtilizationMetric: two(0.2, 0.9),
		defaultQueueSizeMetric: two(4, 1), defaultReadyEndpointsMetric: two(2, 3)})
	assertAttr(t, s.ep, attrmetrics.MultiClusterKVCacheUtilizationDataKey, ptr.To(0.9))
	assertAttr(t, s.ep, attrmetrics.MultiClusterQueueSizeDataKey, ptr.To(4.0))
	assertAttr(t, s.ep, attrmetrics.MultiClusterReadyEndpointsDataKey, ptr.To(2.0))
	// The decode pool drops to 0: the cluster has no room at once.
	s.extract(time.Second, sourcemetrics.PrometheusMetricMap{defaultKVCacheUtilizationMetric: two(0.2, 0.9),
		defaultQueueSizeMetric: two(4, 1), defaultReadyEndpointsMetric: two(2, 0)})
	assertAttr(t, s.ep, attrmetrics.MultiClusterReadyEndpointsDataKey, ptr.To(0.0))
}

// TestFlowControlPredictedWait: a new request waits about held / drain rate, the
// rate counted only while the band held requests and the wait family was scraped.
func TestFlowControlPredictedWait(t *testing.T) {
	s := newFlowScraper(t)
	band := func(after time.Duration, held, dispatched float64) attrmetrics.FlowControlBand {
		b, ok := s.extract(after, flowPayload(map[string]float64{"40": held}, map[string][2]float64{"40": {dispatched, dispatched}}))
		require.True(t, ok)
		return b[40]
	}
	band(0, 0, 100)
	require.Zero(t, band(time.Second, 10, 104).PredictedWait, "dispatches while the queue was empty are not drain rate")
	require.Zero(t, band(time.Second, 20, 109).PredictedWait, "held for 1 s: too short for a rate")
	require.InDelta(t, 6, band(time.Second, 30, 114).PredictedWait, 1e-9, "30 held at 5/s")
	held := []*dto.Metric{{Label: labeled("40", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(30.0)}}}
	b, _ := s.scrape(10*time.Second, held, nil)
	require.InDelta(t, 6, b[40].PredictedWait, 1e-9, "a scrape without the wait family leaves the span open")
	require.InDelta(t, 6, band(time.Second, 30, 169).PredictedWait, 1e-9, "the next one counts the gap: 55 in 11 s")
	require.Zero(t, band(time.Second, 0, 170).PredictedWait, "queue drained")
}

// TestFlowControlPredictedWaitExpiredNotDrained: requests that expire or are cancelled leave the
// queue without being served, so they are not counted in the drain rate.
func TestFlowControlPredictedWaitExpiredNotDrained(t *testing.T) {
	s := newFlowScraper(t)
	held := []*dto.Metric{{Label: labeled("40", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(30.0)}}}
	expired := func(n float64) *dto.Metric {
		return &dto.Metric{Label: labeled("40", "fairness_id", "x", "outcome", "EvictedTTL"),
			Histogram: &dto.Histogram{SampleSum: ptr.To(60 * n), SampleCount: ptr.To(uint64(n))}}
	}
	var b attrmetrics.MultiClusterFlowControl
	for i := range 4 {
		b, _ = s.scrape(time.Second, held, []*dto.Metric{waitSeries("40", "x", float64(5*i), float64(5*i)), expired(float64(20 * i))})
	}
	require.InDelta(t, 6, b[40].PredictedWait, 1e-9, "30 held at 5/s dispatched; 20/s expired are not drain (else 30/25)")
}

// TestFlowControlPredictedWaitWindow: the rate covers the last 30 s only, so it follows a change.
func TestFlowControlPredictedWaitWindow(t *testing.T) {
	s := newFlowScraper(t)
	held := []*dto.Metric{{Label: labeled("40", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(30.0)}}}
	var b attrmetrics.MultiClusterFlowControl
	n := 0.0
	for i := range 76 {
		switch {
		case i > 40:
			n += 5
		case i > 0:
			n += 10
		}
		b, _ = s.scrape(time.Second, held, []*dto.Metric{waitSeries("40", "x", n, n)})
		if i == 40 {
			require.InDelta(t, 3, b[40].PredictedWait, 1e-9, "30 held at 10/s")
		}
	}
	require.InDelta(t, 6, b[40].PredictedWait, 1e-9, "35 s later at 5/s: the 10/s period is out of the window")
}

// TestFlowControlPredictedWaitReturningSeries: a series that misses a scrape (a P/D pool, a router
// replica behind one Service) comes back with its whole totals. Read as one interval's dispatches,
// they would make the band drain fast and its queue look empty; they are left out of the rate.
func TestFlowControlPredictedWaitReturningSeries(t *testing.T) {
	s := newFlowScraper(t)
	held := []*dto.Metric{{Label: labeled("40", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(30.0)}}}
	scrape := func(n float64, both bool) attrmetrics.FlowControlBand {
		waits := []*dto.Metric{waitSeries("40", "x", n, n)}
		if both {
			waits = append(waits, waitSeries("40", "y", n, n))
		}
		b, _ := s.scrape(time.Second, held, waits)
		return b[40]
	}
	scrape(0, true)
	scrape(5, true)
	scrape(10, true)
	require.InDelta(t, 3, scrape(15, true).PredictedWait, 1e-9, "30 held at 10/s")
	require.InDelta(t, 30*4.0/35, scrape(20, false).PredictedWait, 1e-9, "y missed a scrape: only x's 5")
	require.InDelta(t, 30*5.0/40, scrape(25, true).PredictedWait, 1e-9, "only x's 5: y's whole totals are not one interval's (else 30*5/65)")
}

// TestFlowControlPredictedWaitNewFlows: a new flow on every scrape (many tenants, idle flows
// recreated) keeps its own totals out of the rate without dropping the other flows' dispatches.
func TestFlowControlPredictedWaitNewFlows(t *testing.T) {
	s := newFlowScraper(t)
	held := []*dto.Metric{{Label: labeled("40", "fairness_id", "x"), Gauge: &dto.Gauge{Value: ptr.To(30.0)}}}
	var b attrmetrics.MultiClusterFlowControl
	for i := range 6 {
		waits := []*dto.Metric{waitSeries("40", "x", float64(5*i), float64(5*i))}
		for j := 1; j <= i; j++ {
			waits = append(waits, waitSeries("40", "new-"+strconv.Itoa(j), 3, 3))
		}
		b, _ = s.scrape(time.Second, held, waits)
	}
	require.InDelta(t, 6, b[40].PredictedWait, 1e-9, "30 held at x's 5/s")
}

// TestFlowControlPredictedWaitMergesToWorse: a P/D cluster is as full as its fuller pool.
func TestFlowControlPredictedWaitMergesToWorse(t *testing.T) {
	merged := mergeBands(attrmetrics.MultiClusterFlowControl{0: {Held: 4, PredictedWait: 2}},
		attrmetrics.MultiClusterFlowControl{0: {Held: 30, PredictedWait: 15}})
	require.InDelta(t, 15, merged[0].PredictedWait, 1e-9, "prefill 2 s, decode 15 s")
}
