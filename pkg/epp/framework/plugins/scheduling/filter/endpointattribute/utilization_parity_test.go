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

package endpointattribute_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/go-logr/logr"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	attrconcurrency "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/concurrency"
	extractormetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/extractor/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/endpointattribute"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/utilization"
	testutils "github.com/llm-d/llm-d-router/test/utils"
)

func gauge(value float64, labels ...*dto.LabelPair) *dto.MetricFamily {
	return &dto.MetricFamily{
		Type:   dto.MetricType_GAUGE.Enum(),
		Metric: []*dto.Metric{{Label: labels, Gauge: &dto.Gauge{Value: ptr.To(value)}}},
	}
}

// TestLoadSignalParityWithUtilizationFilter runs both filters on endpoints that
// the real core-metrics-extractor and inflight-load-producer populate.
func TestLoadSignalParityWithUtilizationFilter(t *testing.T) {
	const threshold = `"algorithm": {"type": "threshold", "threshold": {"operator": "LessThanOrEqual", "value": 2}}`
	tests := []struct {
		name        string
		utilization string
		attribute   string
		want        []string
	}{
		{
			name:        "waiting_queue",
			utilization: `{"conditions": [{"metric": "waiting-queue", "maxValue": 2}]}`,
			attribute:   `{"attributeKey": "EffectiveWaitingQueueSize", ` + threshold + `}`,
			want:        []string{"idle", "transferring"},
		},
		{
			name:        "active_requests",
			utilization: `{"conditions": [{"metric": "active-requests", "maxValue": 2}]}`,
			attribute:   `{"attributeKey": "ActiveRequests", "producer": "inflight-load-producer", ` + threshold + `}`,
			want:        []string{"idle", "queued"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			handle := testutils.NewTestHandle(ctx)
			rawExtractor, err := extractormetrics.CoreMetricsExtractorFactory("core-metrics-extractor", nil, handle)
			require.NoError(t, err)
			extractor := rawExtractor.(*extractormetrics.Extractor)
			rawProducer, err := inflightload.InFlightLoadProducerFactory("inflight-load-producer", nil, handle)
			require.NoError(t, err)
			producer := rawProducer.(*inflightload.InFlightLoadProducer)

			endpoints := make([]scheduling.Endpoint, 0, 3)
			for _, load := range []struct {
				name              string
				waiting, deferred float64
				active            int
			}{
				{name: "idle"},
				{name: "transferring", waiting: 5, deferred: 4, active: 5},
				{name: "queued", waiting: 5, active: 1},
			} {
				ep := fwkdl.NewEndpoint(&fwkdl.EndpointMetadata{ID: types.NamespacedName{Namespace: "ns", Name: load.name}}, nil)
				require.NoError(t, extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
					Endpoint: ep,
					Payload: sourcemetrics.PrometheusMetricMap{
						"vllm:num_requests_waiting": gauge(load.waiting),
						"vllm:num_requests_kv_fetch_by_stage": gauge(load.deferred,
							&dto.LabelPair{Name: ptr.To("stage"), Value: ptr.To("in_progress")}),
						"vllm:num_requests_running": gauge(0),
						"vllm:kv_cache_usage_perc":  gauge(0),
					},
				}))
				require.NoError(t, producer.Extract(ctx, fwkdl.EndpointEvent{Type: fwkdl.EventAddOrUpdate, Endpoint: ep}))
				endpoint := scheduling.NewEndpoint(ep.GetMetadata(), ep.GetMetrics(), ep.GetAttributes())
				for i := range load.active {
					require.NoError(t, producer.PreRequest(ctx,
						&scheduling.InferenceRequest{RequestID: load.name + string(rune('0'+i))},
						&scheduling.SchedulingResult{
							PrimaryProfileName: "default",
							ProfileResults: map[string]*scheduling.ProfileRunResult{
								"default": {TargetEndpoints: []scheduling.Endpoint{endpoint}},
							},
						}))
				}
				endpoints = append(endpoints, endpoint)
			}

			for _, filter := range []struct {
				factory fwkplugin.FactoryFunc
				params  string
			}{
				{utilization.Factory, tt.utilization},
				{endpointattribute.EndpointAttributeFilterFactory, tt.attribute},
			} {
				// The scope registry is keyed by plugin type and name.
				plg, err := filter.factory(tt.name, json.NewDecoder(strings.NewReader(filter.params)), handle)
				require.NoError(t, err)
				scoped, _ := datalayer.Scope(logr.Discard(), "Filter", plg, endpoints)
				var kept []string
				for _, ep := range plg.(scheduling.Filter).Filter(ctx, nil, scoped) {
					kept = append(kept, ep.GetMetadata().ID.Name)
				}
				assert.Equal(t, tt.want, kept, plg.TypedName().Type)
			}
		})
	}
}

// TestActiveRequestsDoesNotCreateProducer pins the difference that the README
// warns about: the EPP creates inflight-load-producer for utilization-filter,
// and leaves endpoint-attribute-filter without it, keeping every endpoint.
func TestActiveRequestsDoesNotCreateProducer(t *testing.T) {
	const producerType = inflightload.InFlightLoadProducerType
	tests := []struct {
		name        string
		factory     fwkplugin.FactoryFunc
		params      string
		wantCreated bool
	}{
		{
			name:        "utilization_filter",
			factory:     utilization.Factory,
			params:      `{"conditions": [{"metric": "active-requests", "maxValue": 0}]}`,
			wantCreated: true,
		},
		{
			name:    "endpoint_attribute_filter",
			factory: endpointattribute.EndpointAttributeFilterFactory,
			params: `{"attributeKey": "ActiveRequests", "producer": "inflight-load-producer",
				"algorithm": {"type": "threshold", "threshold": {"operator": "LessThan", "value": 0}}}`,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			handle := testutils.NewTestHandle(ctx)
			plg, err := tt.factory(tt.name, json.NewDecoder(strings.NewReader(tt.params)), handle)
			require.NoError(t, err)
			handle.AddPlugin(tt.name, plg)
			require.NoError(t, datalayer.CreateMissingDataProducers(ctx,
				map[string]string{
					attrconcurrency.InFlightLoadDataKey.String(): producerType,
					"ActiveRequests/inflight-load-producer":      producerType,
					tokenizer.TokenizedPromptDataKey.String():    tokenizer.PluginType,
				},
				map[string]fwkplugin.FactoryFunc{
					producerType:         inflightload.InFlightLoadProducerFactory,
					tokenizer.PluginType: tokenizer.PluginFactory,
				}, handle))
			assert.Equal(t, tt.wantCreated, handle.Plugin(producerType) != nil)

			endpoints := []scheduling.Endpoint{scheduling.NewEndpoint(&fwkdl.EndpointMetadata{}, nil, fwkdl.NewAttributes())}
			assert.Len(t, plg.(scheduling.Filter).Filter(ctx, nil, endpoints), 1)
		})
	}
}
