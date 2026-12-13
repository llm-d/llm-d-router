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
	"bytes"
	"encoding/json"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8stypes "k8s.io/apimachinery/pkg/types"

	eppdatalayer "github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func float64Ptr(v float64) *float64 { return &v }

func condCap(metric string, maxValue float64) condition {
	return condition{Metric: metric, MaxValue: float64Ptr(maxValue)}
}

type stubEndpoint struct {
	metadata *datalayer.EndpointMetadata
	metrics  *datalayer.Metrics
	attr     datalayer.AttributeMap
}

func newStubEndpoint(name string) *stubEndpoint {
	return &stubEndpoint{
		metadata: &datalayer.EndpointMetadata{ID: k8stypes.NamespacedName{Name: name, Namespace: "default"}},
		metrics:  &datalayer.Metrics{},
		attr:     datalayer.NewAttributes(),
	}
}

func (f *stubEndpoint) GetMetadata() *datalayer.EndpointMetadata           { return f.metadata }
func (f *stubEndpoint) UpdateMetadata(*datalayer.EndpointMetadata)         {}
func (f *stubEndpoint) GetMetrics() *datalayer.Metrics                     { return f.metrics }
func (f *stubEndpoint) UpdateMetrics(*datalayer.Metrics)                   {}
func (f *stubEndpoint) GetAttributes() datalayer.AttributeMap              { return f.attr }
func (f *stubEndpoint) String() string                                     { return f.metadata.ID.String() }
func (f *stubEndpoint) Put(key fwkplugin.DataKey, val datalayer.Cloneable) { f.attr.Put(key, val) }
func (f *stubEndpoint) Get(key fwkplugin.DataKey) (datalayer.Cloneable, bool) {
	return f.attr.Get(key)
}
func (f *stubEndpoint) Keys() []fwkplugin.DataKey     { return f.attr.Keys() }
func (f *stubEndpoint) Clone() datalayer.AttributeMap { return f.attr.Clone() }

func newTestEndpoint(name string) scheduling.Endpoint {
	return newStubEndpoint(name)
}

func newTestEndpointWithLoad(name string, requests int64) scheduling.Endpoint {
	ep := newStubEndpoint(name)
	ep.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: requests})
	return ep
}

func newTestEndpointWithMetrics(name string, metrics datalayer.Metrics) scheduling.Endpoint {
	ep := newStubEndpoint(name)
	ep.metrics = &metrics
	return ep
}

func endpointNames(endpoints []scheduling.Endpoint) []string {
	names := make([]string, 0, len(endpoints))
	for _, ep := range endpoints {
		names = append(names, ep.GetMetadata().ID.Name)
	}
	return names
}

func TestUtilizationFilter_Filter(t *testing.T) {
	tests := []struct {
		name      string
		params    parameters
		endpoints func() []scheduling.Endpoint
		want      []string
	}{
		{
			name:   "active-requests keeps endpoints at or below maxValue",
			params: parameters{Conditions: []condition{condCap(MetricActiveRequests, 2)}},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpointWithLoad("pod-a", 1),
					newTestEndpointWithLoad("pod-b", 2),
					newTestEndpointWithLoad("pod-c", 3),
				}
			},
			want: []string{"pod-a", "pod-b"},
		},
		{
			name:   "active-requests endpoints without load attribute are kept",
			params: parameters{Conditions: []condition{condCap(MetricActiveRequests, 1)}},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpoint("pod-a"),
					newTestEndpointWithLoad("pod-b", 5),
				}
			},
			want: []string{"pod-a"},
		},
		{
			name:   "running-requests keeps endpoints at or below maxValue",
			params: parameters{Conditions: []condition{condCap(MetricRunningRequests, 4)}},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpointWithMetrics("pod-a", datalayer.Metrics{RunningRequestsSize: 4}),
					newTestEndpointWithMetrics("pod-b", datalayer.Metrics{RunningRequestsSize: 5}),
				}
			},
			want: []string{"pod-a"},
		},
		{
			name:   "waiting-queue keeps endpoints at or below maxValue",
			params: parameters{Conditions: []condition{condCap(MetricWaitingQueue, 0)}},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpointWithMetrics("pod-a", datalayer.Metrics{WaitingQueueSize: 0}),
					newTestEndpointWithMetrics("pod-b", datalayer.Metrics{WaitingQueueSize: 3}),
				}
			},
			want: []string{"pod-a"},
		},
		{
			name:   "kv-cache-utilization keeps endpoints at or below maxValue",
			params: parameters{Conditions: []condition{condCap(MetricKVCacheUtilization, 0.8)}},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpointWithMetrics("pod-a", datalayer.Metrics{KVCacheUsagePercent: 0.5}),
					newTestEndpointWithMetrics("pod-b", datalayer.Metrics{KVCacheUsagePercent: 0.9}),
				}
			},
			want: []string{"pod-a"},
		},
		{
			name: "multiple conditions drop endpoints exceeding any cap",
			params: parameters{Conditions: []condition{
				condCap(MetricRunningRequests, 40),
				condCap(MetricWaitingQueue, 0),
			}},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpointWithMetrics("pod-a", datalayer.Metrics{RunningRequestsSize: 10, WaitingQueueSize: 0}),
					newTestEndpointWithMetrics("pod-b", datalayer.Metrics{RunningRequestsSize: 41, WaitingQueueSize: 0}),
					newTestEndpointWithMetrics("pod-c", datalayer.Metrics{RunningRequestsSize: 10, WaitingQueueSize: 1}),
				}
			},
			want: []string{"pod-a"},
		},
		{
			name: "conditions mix EPP-tracked and model-server metrics",
			params: parameters{Conditions: []condition{
				condCap(MetricActiveRequests, 10),
				condCap(MetricKVCacheUtilization, 0.8),
			}},
			endpoints: func() []scheduling.Endpoint {
				busy := newStubEndpoint("pod-b")
				busy.Put(attrconcurrency.InFlightLoadDataKey, &attrconcurrency.InFlightLoad{Requests: 11})
				full := newStubEndpoint("pod-c")
				full.metrics = &datalayer.Metrics{KVCacheUsagePercent: 0.9}
				return []scheduling.Endpoint{
					newTestEndpointWithLoad("pod-a", 5),
					busy,
					full,
				}
			},
			want: []string{"pod-a"},
		},
		{
			name:   "all filtered out without fallback returns empty",
			params: parameters{Conditions: []condition{condCap(MetricActiveRequests, 1)}},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpointWithLoad("pod-a", 2),
					newTestEndpointWithLoad("pod-b", 3),
				}
			},
			want: []string{},
		},
		{
			name: "all filtered out with fallback returns original candidates",
			params: parameters{
				Conditions:      []condition{condCap(MetricActiveRequests, 1)},
				FallbackOnEmpty: true,
			},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{
					newTestEndpointWithLoad("pod-a", 2),
					newTestEndpointWithLoad("pod-b", 3),
				}
			},
			want: []string{"pod-a", "pod-b"},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			ctx := testutils.NewTestContext(t)
			filter, err := NewUtilizationFilter("", test.params)
			require.NoError(t, err)

			got := filter.Filter(ctx, nil, test.endpoints())

			assert.Equal(t, test.want, endpointNames(got))
		})
	}
}

// TestUtilizationFilter_WaitingQueueLeavesDeferredOut filters the way the
// scheduler does: the endpoints are scoped to the filter's declarations before
// Filter.
func TestUtilizationFilter_WaitingQueueLeavesDeferredOut(t *testing.T) {
	ctx := testutils.NewTestContext(t)
	filter, err := NewUtilizationFilter("", parameters{Conditions: []condition{condCap(MetricWaitingQueue, 1)}})
	require.NoError(t, err)

	endpoint := func(name string, waiting int, deferred float64) scheduling.Endpoint {
		ep := newStubEndpoint(name)
		ep.metrics = &datalayer.Metrics{WaitingQueueSize: waiting}
		ep.Put(attrmetrics.ScalarMetricDataKey("DeferredQueueSize"), attrmetrics.ScalarMetricValue(deferred))
		return ep
	}
	eppdatalayer.RegisterScopeSpecs([]fwkplugin.Plugin{filter})
	scoped, _ := eppdatalayer.Scope(logr.Discard(), "Filter", filter, []scheduling.Endpoint{
		endpoint("all-deferred", 2, 2),
		endpoint("one-of-two-deferred", 2, 1),
		endpoint("one-of-three-deferred", 3, 1),
		endpoint("deferred-above-waiting", 2, 3),
		endpoint("negative-deferred", 1, -1),
	})

	got := filter.Filter(ctx, nil, scoped)

	assert.Equal(t, []string{"all-deferred", "one-of-two-deferred", "negative-deferred"}, endpointNames(got))
}

func TestUtilizationFilter_MetricsStaleness(t *testing.T) {
	kvCap := []condition{condCap(MetricKVCacheUtilization, 0.95)}
	threshold := &metav1.Duration{Duration: 2 * time.Second}
	withKV := func(name string, kvCache float64, age time.Duration) scheduling.Endpoint {
		return newTestEndpointWithMetrics(name, datalayer.Metrics{
			KVCacheUsagePercent: kvCache,
			UpdateTime:          time.Now().Add(-age),
		})
	}
	withoutMetrics := func(name string) scheduling.Endpoint {
		ep := newStubEndpoint(name)
		ep.metrics = nil
		return ep
	}

	tests := []struct {
		name      string
		params    parameters
		endpoints func() []scheduling.Endpoint
		want      []string
	}{
		{
			name:   "endpoint with stale metrics is dropped",
			params: parameters{Conditions: kvCap, MetricsStalenessThreshold: threshold},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{withKV("stale", 0.30, 10*time.Second), withKV("fresh", 0.40, 0)}
			},
			want: []string{"fresh"},
		},
		{
			name:   "endpoint without metrics is dropped",
			params: parameters{Conditions: kvCap, MetricsStalenessThreshold: threshold},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{withoutMetrics("no-metrics"), withKV("fresh", 0.40, 0)}
			},
			want: []string{"fresh"},
		},
		{
			name:   "endpoint never scraped is dropped",
			params: parameters{Conditions: kvCap, MetricsStalenessThreshold: threshold},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{newTestEndpoint("never-scraped"), withKV("fresh", 0.40, 0)}
			},
			want: []string{"fresh"},
		},
		{
			name:   "fresh endpoints are judged by the conditions only",
			params: parameters{Conditions: kvCap, MetricsStalenessThreshold: threshold},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{withKV("full", 0.96, 0), withKV("fresh", 0.40, 0)}
			},
			want: []string{"fresh"},
		},
		{
			name:   "unset threshold keeps stale endpoints",
			params: parameters{Conditions: kvCap},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{withKV("stale", 0.30, 10*time.Second), withoutMetrics("no-metrics")}
			},
			want: []string{"stale", "no-metrics"},
		},
		{
			name:   "all stale without fallback returns no endpoints",
			params: parameters{Conditions: kvCap, MetricsStalenessThreshold: threshold},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{withKV("stale-a", 0.30, 10*time.Second), withKV("stale-b", 0.10, 3*time.Second)}
			},
			want: []string{},
		},
		{
			name:   "all stale with fallback returns the candidates",
			params: parameters{Conditions: kvCap, MetricsStalenessThreshold: threshold, FallbackOnEmpty: true},
			endpoints: func() []scheduling.Endpoint {
				return []scheduling.Endpoint{withKV("stale-a", 0.30, 10*time.Second), withKV("stale-b", 0.10, 3*time.Second)}
			},
			want: []string{"stale-a", "stale-b"},
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			ctx := testutils.NewTestContext(t)
			filter, err := NewUtilizationFilter("", test.params)
			require.NoError(t, err)

			got := filter.Filter(ctx, nil, test.endpoints())

			assert.Equal(t, test.want, endpointNames(got))
		})
	}
}

func TestNewUtilizationFilter_InvalidParameters(t *testing.T) {
	tests := []struct {
		name   string
		params parameters
	}{
		{name: "no conditions", params: parameters{}},
		{name: "missing metric", params: parameters{Conditions: []condition{{MaxValue: float64Ptr(1)}}}},
		{name: "unknown metric", params: parameters{Conditions: []condition{condCap("unknown", 1)}}},
		{name: "missing maxValue", params: parameters{Conditions: []condition{{Metric: MetricActiveRequests}}}},
		{name: "negative maxValue", params: parameters{Conditions: []condition{condCap(MetricActiveRequests, -1)}}},
		{name: "kv-cache maxValue above 1", params: parameters{Conditions: []condition{condCap(MetricKVCacheUtilization, 80)}}},
		{name: "zero metricsStalenessThreshold", params: parameters{
			Conditions:                []condition{condCap(MetricKVCacheUtilization, 0.95)},
			MetricsStalenessThreshold: &metav1.Duration{},
		}},
		{name: "negative metricsStalenessThreshold", params: parameters{
			Conditions:                []condition{condCap(MetricKVCacheUtilization, 0.95)},
			MetricsStalenessThreshold: &metav1.Duration{Duration: -time.Second},
		}},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			_, err := NewUtilizationFilter("", test.params)
			assert.Error(t, err)
		})
	}
}

func TestUtilizationFilter_Factory(t *testing.T) {
	ctx := testutils.NewTestContext(t)

	decoder := json.NewDecoder(bytes.NewBufferString(
		`{"conditions": [{"metric": "running-requests", "maxValue": 40}, {"metric": "waiting-queue", "maxValue": 0}]}`))
	p, err := Factory("test-filter", decoder, testutils.NewTestHandle(ctx))
	require.NoError(t, err)

	filter, ok := p.(*UtilizationFilter)
	require.True(t, ok)
	assert.Equal(t, UtilizationFilterType, filter.TypedName().Type)
	assert.Equal(t, "test-filter", filter.TypedName().Name)
	require.Len(t, filter.conditions, 2)
	assert.Equal(t, MetricRunningRequests, filter.conditions[0].Metric)
	assert.Equal(t, 40.0, *filter.conditions[0].MaxValue)
}

// TestUtilizationFilter_FactoryMetricsStalenessThreshold decodes the
// parameters the way the config loader does.
func TestUtilizationFilter_FactoryMetricsStalenessThreshold(t *testing.T) {
	ctx := testutils.NewTestContext(t)

	p, err := Factory("pre-affinity-guard", fwkplugin.StrictDecoder(json.RawMessage(
		`{"conditions": [{"metric": "kv-cache-utilization", "maxValue": 0.95}], "metricsStalenessThreshold": "2s"}`)),
		testutils.NewTestHandle(ctx))
	require.NoError(t, err)
	filter, ok := p.(*UtilizationFilter)
	require.True(t, ok)

	got := filter.Filter(ctx, nil, []scheduling.Endpoint{
		newTestEndpointWithMetrics("stale", datalayer.Metrics{KVCacheUsagePercent: 0.30, UpdateTime: time.Now().Add(-3 * time.Second)}),
		newTestEndpointWithMetrics("fresh", datalayer.Metrics{KVCacheUsagePercent: 0.40, UpdateTime: time.Now()}),
	})

	assert.Equal(t, []string{"fresh"}, endpointNames(got))
}

func TestUtilizationFilter_FactoryRejectsMissingParameters(t *testing.T) {
	ctx := testutils.NewTestContext(t)

	_, err := Factory("test-filter", nil, testutils.NewTestHandle(ctx))
	assert.Error(t, err)
}

func TestUtilizationFilter_Consumes(t *testing.T) {
	t.Run("active-requests requires the in-flight load attribute", func(t *testing.T) {
		filter, err := NewUtilizationFilter("", parameters{Conditions: []condition{
			condCap(MetricWaitingQueue, 0),
			condCap(MetricActiveRequests, 1),
		}})
		require.NoError(t, err)

		consumes := filter.Consumes()

		require.Len(t, consumes.Required, 1)
		assert.Equal(t, attrconcurrency.InFlightLoad{}, consumes.Required[attrconcurrency.InFlightLoadDataKey])
		assert.Contains(t, consumes.Optional, attrmetrics.ScalarMetricDataKey("DeferredQueueSize"))
	})

	t.Run("waiting-queue reads the deferred count as optional", func(t *testing.T) {
		filter, err := NewUtilizationFilter("", parameters{Conditions: []condition{condCap(MetricWaitingQueue, 0)}})
		require.NoError(t, err)

		consumes := filter.Consumes()

		assert.Empty(t, consumes.Required)
		assert.Equal(t, map[fwkplugin.DataKey]any{
			attrmetrics.ScalarMetricDataKey("DeferredQueueSize"): attrmetrics.ScalarMetricValue(0),
		}, consumes.Optional)
	})

	t.Run("model-server metrics require no producer", func(t *testing.T) {
		for _, metric := range []string{MetricRunningRequests, MetricKVCacheUtilization} {
			filter, err := NewUtilizationFilter("", parameters{Conditions: []condition{condCap(metric, 1)}})
			require.NoError(t, err)

			consumes := filter.Consumes()

			assert.Empty(t, consumes.Required, "metric %s", metric)
			assert.Empty(t, consumes.Optional, "metric %s", metric)
		}
	})
}
