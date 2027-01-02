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

package utilization

import (
	"encoding/json"
	"math"
	"strconv"
	"sync"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrenginecapacity "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/enginecapacity"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
)

var (
	testQueueThresholdKey = attrmetrics.ScalarMetricDataKey("MaxWaitingRequests")
	testKVThresholdKey    = attrmetrics.ScalarMetricDataKey("MaxKVCacheUsage")
)

func thresholdDetector(t *testing.T, config string, logger logr.Logger) *Detector {
	t.Helper()
	p, err := UtilizationDetectorFactory("test", fwkplugin.StrictDecoder([]byte(config)),
		fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil }))
	require.NoError(t, err)
	d := p.(*Detector)
	d.logger = logger.WithName(d.typedName.String())
	return d
}

const thresholdConfig = `{"queueDepthThreshold":4,"kvCacheUtilThreshold":0.8,"headroom":0.25,
"metricsStalenessThreshold":"1h","queueDepthThresholdAttribute":"MaxWaitingRequests",
"kvCacheUtilThresholdAttribute":"MaxKVCacheUsage"}`

func thresholdEndpoint(queue int, kv float64, queueThreshold, kvThreshold fwkdl.Cloneable) fwksched.Endpoint {
	e := makeSchedulingEndpoint("target", queue, kv, time.Now())
	if queueThreshold != nil {
		e.Put(testQueueThresholdKey, queueThreshold)
	}
	if kvThreshold != nil {
		e.Put(testKVThresholdKey, kvThreshold)
	}
	return e
}

func thresholdDataEndpoint(e fwksched.Endpoint) fwkdl.Endpoint {
	d := fwkdl.NewEndpoint(e.GetMetadata(), e.GetMetrics())
	for _, k := range e.Keys() {
		v, _ := e.Get(k)
		d.GetAttributes().Put(k, v)
	}
	return d
}

func TestDetector_EndpointThresholdAttributes(t *testing.T) {
	t.Parallel()
	v := func(f float64) attrmetrics.ScalarMetricValue { return attrmetrics.ScalarMetricValue(f) }

	tests := []struct {
		name                        string
		queueThreshold, kvThreshold fwkdl.Cloneable
		wantQueue, wantKV           float64
	}{
		{name: "published", queueThreshold: v(10), kvThreshold: v(0.5), wantQueue: 10, wantKV: 0.5},
		{name: "fractional_queue", queueThreshold: v(2.5), kvThreshold: v(1), wantQueue: 2.5, wantKV: 1},
		{name: "only_queue", queueThreshold: v(10), wantQueue: 10, wantKV: 0.8},
		{name: "only_kv", kvThreshold: v(0.5), wantQueue: 4, wantKV: 0.5},
		{name: "missing", wantQueue: 4, wantKV: 0.8},
		{name: "zero", queueThreshold: v(0), kvThreshold: v(0), wantQueue: 4, wantKV: 0.8},
		{name: "negative", queueThreshold: v(-1), kvThreshold: v(-0.5), wantQueue: 4, wantKV: 0.8},
		{name: "nan", queueThreshold: v(math.NaN()), kvThreshold: v(math.NaN()), wantQueue: 4, wantKV: 0.8},
		{name: "positive_inf", queueThreshold: v(math.Inf(1)), kvThreshold: v(math.Inf(1)), wantQueue: 4, wantKV: 0.8},
		{name: "negative_inf", queueThreshold: v(math.Inf(-1)), kvThreshold: v(math.Inf(-1)), wantQueue: 4, wantKV: 0.8},
		{name: "wrong_type", queueThreshold: &attrenginecapacity.EngineCapacity{}, kvThreshold: &attrenginecapacity.EngineCapacity{}, wantQueue: 4, wantKV: 0.8},
		{name: "kv_above_one", queueThreshold: v(10), kvThreshold: v(1.01), wantQueue: 10, wantKV: 0.8},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := thresholdDetector(t, thresholdConfig, logr.Discard())
			data := thresholdDataEndpoint(thresholdEndpoint(2, 0.25, tc.queueThreshold, tc.kvThreshold))
			require.InDelta(t, max(2/tc.wantQueue, 0.25/tc.wantKV), d.Saturation(t.Context(), []fwkdl.Endpoint{data}), 1e-9)

			anchor := makeSchedulingEndpoint("anchor", 0, 0, time.Now())
			keptQueue := thresholdEndpoint(int(math.Ceil(tc.wantQueue*1.25))-1, 0, tc.queueThreshold, tc.kvThreshold)
			droppedQueue := thresholdEndpoint(int(math.Ceil(tc.wantQueue*1.25)), 0, tc.queueThreshold, tc.kvThreshold)
			kvLimit := min(1, tc.wantKV*1.25)
			keptKV := thresholdEndpoint(0, kvLimit-0.01, tc.queueThreshold, tc.kvThreshold)
			droppedKV := thresholdEndpoint(0, kvLimit, tc.queueThreshold, tc.kvThreshold)

			require.Equal(t, []fwksched.Endpoint{anchor, keptQueue}, d.Filter(t.Context(), nil, []fwksched.Endpoint{anchor, keptQueue}))
			require.Equal(t, []fwksched.Endpoint{anchor}, d.Filter(t.Context(), nil, []fwksched.Endpoint{anchor, droppedQueue}))
			require.Equal(t, []fwksched.Endpoint{anchor, keptKV}, d.Filter(t.Context(), nil, []fwksched.Endpoint{anchor, keptKV}))
			require.Equal(t, []fwksched.Endpoint{anchor}, d.Filter(t.Context(), nil, []fwksched.Endpoint{anchor, droppedKV}))
		})
	}
}

func TestDetector_EndpointThresholdDefaultsAndDependencies(t *testing.T) {
	t.Parallel()
	v := func(f float64) attrmetrics.ScalarMetricValue { return attrmetrics.ScalarMetricValue(f) }

	defaults := thresholdDetector(t, `{"metricsStalenessThreshold":"1h","queueDepthThresholdAttribute":"MaxWaitingRequests","kvCacheUtilThresholdAttribute":"MaxKVCacheUsage"}`, logr.Discard())
	missing := thresholdDataEndpoint(thresholdEndpoint(5, 0.1, nil, nil))
	require.InDelta(t, 1.0, defaults.Saturation(t.Context(), []fwkdl.Endpoint{missing}), 1e-9)
	missingKV := thresholdDataEndpoint(thresholdEndpoint(0, 0.95, nil, nil))
	require.InDelta(t, 1.0, defaults.Saturation(t.Context(), []fwkdl.Endpoint{missingKV}), 1e-9)

	deps := defaults.Consumes()
	require.Contains(t, deps.Optional, testQueueThresholdKey)
	require.Contains(t, deps.Optional, testKVThresholdKey)
	require.NotContains(t, deps.Required, testQueueThresholdKey)
	require.NotContains(t, deps.Required, testKVThresholdKey)

	disabled := thresholdDetector(t, `{"metricsStalenessThreshold":"1h"}`, logr.Discard())
	published := thresholdDataEndpoint(thresholdEndpoint(5, 0.1, v(100), v(0.2)))
	require.InDelta(t, 1.0, disabled.Saturation(t.Context(), []fwkdl.Endpoint{published}), 1e-9)
	require.NotContains(t, disabled.Consumes().Optional, testQueueThresholdKey)
	require.NotContains(t, disabled.Consumes().Optional, testKVThresholdKey)

	otherProducer := makeSchedulingEndpoint("other", 5, 0, time.Now())
	otherProducer.Put(fwkplugin.NewDataKey("MaxWaitingRequests", "other-producer"), v(100))
	require.InDelta(t, 1.0, defaults.Saturation(t.Context(), []fwkdl.Endpoint{thresholdDataEndpoint(otherProducer)}), 1e-9)

	updated := thresholdDataEndpoint(thresholdEndpoint(5, 0, v(10), v(1)))
	require.InDelta(t, 0.5, defaults.Saturation(t.Context(), []fwkdl.Endpoint{updated}), 1e-9)
	updated.GetAttributes().Put(testQueueThresholdKey, v(20))
	require.InDelta(t, 0.25, defaults.Saturation(t.Context(), []fwkdl.Endpoint{updated}), 1e-9)
}

func TestDetector_EndpointThresholdsUseCorrectedQueueDepth(t *testing.T) {
	t.Parallel()
	d := thresholdDetector(t, `{"queueDepthThreshold":2,"headroom":0.1,"metricsStalenessThreshold":"1h","queueDepthThresholdAttribute":"MaxWaitingRequests"}`, logr.Discard())

	// Corrected depth is 12 - 2 deferred + 3 in-flight = 13, below 14.
	e := thresholdEndpoint(12, 0, attrmetrics.ScalarMetricValue(14), nil)
	e.Put(attrmetrics.DeferredQueueSizeDataKey, attrmetrics.ScalarMetricValue(2))
	data := withInFlightLoad(thresholdDataEndpoint(e), 15)
	require.InDelta(t, 13.0/14.0, d.Saturation(t.Context(), []fwkdl.Endpoint{data}), 1e-9)

	inflight := thresholdDataEndpoint(thresholdEndpoint(0, 0, attrmetrics.ScalarMetricValue(14), nil))
	withInFlightLoad(inflight, 3)
	require.InDelta(t, 3.0/14.0, d.Saturation(t.Context(), []fwkdl.Endpoint{inflight}), 1e-9)

	anchor := makeSchedulingEndpoint("anchor", 0, 0, time.Now())
	// 100 * (1 + 0.1) must be exactly 110.
	below := thresholdEndpoint(109, 0, attrmetrics.ScalarMetricValue(100), nil)
	at := thresholdEndpoint(110, 0, attrmetrics.ScalarMetricValue(100), nil)
	require.Equal(t, []fwksched.Endpoint{anchor, below}, d.Filter(t.Context(), nil, []fwksched.Endpoint{anchor, below, at}))
}

func TestDetector_EndpointThresholdsPendingDispatches(t *testing.T) {
	t.Parallel()
	v := func(f float64) attrmetrics.ScalarMetricValue { return attrmetrics.ScalarMetricValue(f) }
	tests := []struct {
		name    string
		pool    []fwksched.Endpoint
		pending int
		want    float64
	}{
		{
			name:    "uniform_attribute_exceeds_configured_threshold",
			pool:    []fwksched.Endpoint{thresholdEndpoint(1, 0, v(10), v(1)), thresholdEndpoint(1, 0, v(10), v(1))},
			pending: 18,
			want:    1,
		},
		{
			name:    "heterogeneous",
			pool:    []fwksched.Endpoint{thresholdEndpoint(2, 0, v(4), v(1)), thresholdEndpoint(3, 0, v(12), v(1))},
			pending: 4,
			// (0.5 + 0.25 + 4/8) / 2
			want: 0.625,
		},
		{
			name:    "heterogeneous_pool_fills_at_sum_of_thresholds",
			pool:    []fwksched.Endpoint{thresholdEndpoint(0, 0, v(4), v(1)), thresholdEndpoint(0, 0, v(12), v(1))},
			pending: 16,
			want:    1,
		},
		{
			name: "kv_attribute_excludes_endpoint",
			// The first endpoint is excluded because 0.7 >= its KV limit 0.5*(1+0.25), while the
			// configured KV limit is 1. Its KV score 0.7/0.5 = 1.4 exceeds its queue score.
			pool:    []fwksched.Endpoint{thresholdEndpoint(1, 0.7, v(10), v(0.5)), thresholdEndpoint(0, 0, v(10), v(1))},
			pending: 10,
			want:    (1.4 + 1.0) / 2,
		},
		{
			name: "heterogeneous_queue_excludes_endpoint",
			// The second endpoint is full: 60 >= 45*(1+0.25). Only the first can take the
			// pending requests, which spread over its threshold of 5.
			pool:    []fwksched.Endpoint{thresholdEndpoint(0, 0, v(5), v(1)), thresholdEndpoint(60, 0, v(45), v(1))},
			pending: 5,
			want:    (60.0/45.0 + 5.0/5.0) / 2,
		},
		{
			name: "heterogeneous_kv_excludes_endpoint",
			// The second endpoint is blocked by its KV cache. The pending requests still go
			// only to the first endpoint.
			pool:    []fwksched.Endpoint{thresholdEndpoint(0, 0, v(5), v(1)), thresholdEndpoint(0, 1, v(45), v(0.5))},
			pending: 20,
			want:    (2.0 + 20.0/5.0) / 2,
		},
		{
			name: "heterogeneous_two_routable_endpoints",
			pool: []fwksched.Endpoint{
				thresholdEndpoint(0, 0, v(4), v(1)),
				thresholdEndpoint(0, 0, v(12), v(1)),
				thresholdEndpoint(60, 0, v(40), v(1)),
			},
			pending: 8,
			want:    (60.0/40.0 + 8.0/8.0) / 3,
		},
		{
			name: "heterogeneous_fail_open",
			// Both endpoints are blocked by KV cache. With no routable endpoint the queues of both count.
			pool:    []fwksched.Endpoint{thresholdEndpoint(0, 0.9, v(4), v(0.5)), thresholdEndpoint(0, 0.9, v(12), v(0.5))},
			pending: 40,
			want:    2.5,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := thresholdDetector(t, thresholdConfig, logr.Discard())
			pool := make([]fwkdl.Endpoint, len(tc.pool))
			for i, e := range tc.pool {
				pool[i] = thresholdDataEndpoint(e)
			}
			for i := range tc.pending {
				require.True(t, d.ReserveDispatch(strconv.Itoa(i)))
			}
			require.InDelta(t, tc.want, d.Saturation(t.Context(), pool), 1e-9)
		})
	}
}

func TestDetector_EndpointThresholdsPeerDispatches(t *testing.T) {
	t.Parallel()
	d := thresholdDetector(t, thresholdConfig, logr.Discard())
	d.SetPeerDemand(&fakePeers{dispatching: 20, current: true})
	pool := []fwkdl.Endpoint{
		thresholdDataEndpoint(thresholdEndpoint(0, 0, attrmetrics.ScalarMetricValue(20), attrmetrics.ScalarMetricValue(1))),
	}
	require.InDelta(t, 1.0, d.Saturation(t.Context(), pool), 1e-9)
}

func TestDetector_EndpointThresholdsQueueCapWarning(t *testing.T) {
	t.Parallel()
	d, warnings := queueCapDetector(0)
	d.config.QueueDepthThresholdAttribute = "MaxWaitingRequests"
	d.queueThresholdKey = testQueueThresholdKey
	e := makeQueueCapEndpoint("published", ptr.To[int64](8))
	e.Put(testQueueThresholdKey, attrmetrics.ScalarMetricValue(10))
	d.Filter(t.Context(), nil, []fwksched.Endpoint{e})
	require.Equal(t, []string{"ns1/published 8 10"}, warnings())
}

func TestDetector_EndpointThresholdFallbackLoggedOnce(t *testing.T) {
	t.Parallel()
	var mu sync.Mutex
	var lines int
	logger := funcr.NewJSON(func(obj string) {
		var line map[string]any
		if json.Unmarshal([]byte(obj), &line) == nil && line["msg"] == "Endpoint threshold attribute is missing or invalid; using the detector threshold" {
			mu.Lock()
			lines++
			mu.Unlock()
		}
	}, funcr.Options{Verbosity: logutil.DEFAULT})
	d := thresholdDetector(t, thresholdConfig, logger)
	valid := thresholdDataEndpoint(thresholdEndpoint(0, 0, attrmetrics.ScalarMetricValue(10), attrmetrics.ScalarMetricValue(1)))
	d.Saturation(t.Context(), []fwkdl.Endpoint{valid})
	require.Zero(t, lines)

	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			e := thresholdEndpoint(0, 0, nil, nil)
			d.Saturation(t.Context(), []fwkdl.Endpoint{thresholdDataEndpoint(e)})
			d.Filter(t.Context(), nil, []fwksched.Endpoint{e})
		}()
	}
	wg.Wait()
	require.Equal(t, 1, lines)
}

func TestDetector_RejectsReservedThresholdAttributes(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ name, config string }{
		{name: "queue", config: `{"queueDepthThresholdAttribute":"ScalarSample:queue"}`},
		{name: "kv", config: `{"kvCacheUtilThresholdAttribute":"CustomScalarSample:kv"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := UtilizationDetectorFactory("test", fwkplugin.StrictDecoder([]byte(tc.config)),
				fwkplugin.NewEppHandle(t.Context(), func() []types.NamespacedName { return nil }))
			require.Error(t, err)
		})
	}
}
