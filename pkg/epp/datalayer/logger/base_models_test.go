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
package logger

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/go-logr/logr/funcr"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/types"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	attrmodels "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/models"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	poolutil "github.com/llm-d/llm-d-router/pkg/epp/util/pool"
)

const baseModelsGauge = "llm_d_epp_pool_base_models"

// reported is the /v1/models list of one endpoint; nil means it has not reported.
type reported []attrmodels.ModelData

// poolDeleted as a refresh step makes PoolGet fail, as when the pool is deleted.
var poolDeleted []reported

type baseModelsDataStore struct {
	name      string
	endpoints []reported
}

func (d *baseModelsDataStore) PoolGet() (*datalayer.EndpointPool, error) {
	if d.endpoints == nil {
		return nil, errors.New("pool not found")
	}
	pool := &v1.InferencePool{Spec: v1.InferencePoolSpec{TargetPorts: []v1.Port{{Number: 8000}}}}
	pool.Name = d.name
	return poolutil.InferencePoolToEndpointPool(pool), nil
}

func (d *baseModelsDataStore) PodList(predicate func(fwkdl.Endpoint) bool) []fwkdl.Endpoint {
	slot := fwkdl.NewSlot[attrmodels.ModelDataCollection](attrmodels.ModelsAttributeKey)
	var res []fwkdl.Endpoint
	for i, models := range d.endpoints {
		meta := &fwkdl.EndpointMetadata{
			ID:      types.NamespacedName{Name: fmt.Sprintf("pod%d", i), Namespace: "default"},
			Address: fmt.Sprintf("10.0.0.%d:8000", i),
		}
		ep := fwkdl.NewEndpoint(meta, &fwkdl.Metrics{UpdateTime: time.Now()})
		if models != nil {
			slot.Put(ep.GetAttributes(), attrmodels.ModelDataCollection(models))
		}
		if predicate(ep) {
			res = append(res, ep)
		}
	}
	return res
}

func TestRefreshPrometheusMetricsPoolBaseModels(t *testing.T) {
	llama := attrmodels.ModelData{ID: "llama"}
	qwen := attrmodels.ModelData{ID: "qwen"}
	noID := attrmodels.ModelData{}
	loraOnLlama := attrmodels.ModelData{ID: "sql-lora", Parent: "llama"}
	loraOnQwen := attrmodels.ModelData{ID: "chat-lora", Parent: "qwen"}

	// card decodes a /v1/models entry the way the extractor does, so root is
	// only visible if ModelData keeps it.
	card := func(js string) attrmodels.ModelData {
		var m attrmodels.ModelData
		require.NoError(t, json.Unmarshal([]byte(js), &m))
		return m
	}
	llamaR1 := card(`{"id":"llama","root":"r1"}`)
	llamaProdR1 := card(`{"id":"llama-prod","root":"r1"}`)
	qwenR2 := card(`{"id":"qwen","root":"r2"}`)
	loraR1 := card(`{"id":"sql-lora","root":"adapter-path","parent":"llama"}`)

	// alternating returns n endpoints reporting llama, qwen, llama, ...
	alternating := func(n int) []reported {
		eps := make([]reported, n)
		for i := range eps {
			eps[i] = reported{llama}
			if i%2 == 1 {
				eps[i] = reported{qwen}
			}
		}
		return eps
	}

	const info = `"level"=0 "msg"="Endpoints in the pool report the same base model again" "pool"="test-pool"`
	warn := warnLine("default/pod0=llama", "default/pod1=qwen")

	tests := []struct {
		name      string
		steps     [][]reported // ready endpoints seen on each refresh
		wantGauge float64
		wantLogs  []string // base model log lines over all steps, in order
	}{
		{
			name:      "endpoints_on_different_base_models",
			steps:     [][]reported{{{llama}, {qwen}}, {{llama}, {qwen}}},
			wantGauge: 2,
			wantLogs:  []string{warn},
		},
		{
			name:      "uniform_pool_with_served_name_aliases_is_one_base_model",
			steps:     [][]reported{{{llamaR1, llamaProdR1}, {llamaR1, llamaProdR1}}},
			wantGauge: 1,
		},
		{
			name:      "alias_pool_with_another_root_still_mismatches",
			steps:     [][]reported{{{llamaR1, llamaProdR1}, {qwenR2}}},
			wantGauge: 2,
			wantLogs:  []string{warnLineBases(`"r1" "r2"`, "default/pod0=llama,llama-prod", "default/pod1=qwen")},
		},
		{
			name:      "cards_without_root_fall_back_to_id",
			steps:     [][]reported{{{llama}, {llama}}},
			wantGauge: 1,
		},
		{
			// Known limit: one endpoint reporting root and another omitting it count as two.
			name:      "root_on_one_endpoint_and_none_on_another_counts_two",
			steps:     [][]reported{{{llamaR1}, {llama}}},
			wantGauge: 2,
			wantLogs:  []string{warnLineBases(`"llama" "r1"`, "default/pod0=llama", "default/pod1=llama")},
		},
		{
			name:      "lora_adapter_with_root_does_not_count",
			steps:     [][]reported{{{llamaR1, loraR1}}},
			wantGauge: 1,
		},
		{
			name:      "lora_adapters_do_not_count",
			steps:     [][]reported{{{llama, loraOnLlama}, {llama, loraOnQwen}}},
			wantGauge: 1,
		},
		{
			name:      "different_loras_on_different_bases_still_mismatch",
			steps:     [][]reported{{{llama, loraOnLlama}, {qwen, loraOnQwen}}},
			wantGauge: 2,
			wantLogs:  []string{warn},
		},
		{
			name:      "unreported_endpoint_is_ignored",
			steps:     [][]reported{{{llama}, nil}},
			wantGauge: 1,
		},
		{
			name:      "entry_without_id_is_ignored",
			steps:     [][]reported{{{llama}, {noID}}},
			wantGauge: 1,
		},
		{
			name:      "mismatch_clears",
			steps:     [][]reported{{{llama}, {qwen}}, {{llama}, {llama}}},
			wantGauge: 1,
			wantLogs:  []string{warn, info},
		},
		{
			name:      "mismatch_then_no_ready_endpoints",
			steps:     [][]reported{{{llama}, {qwen}}, {}},
			wantGauge: 0,
			wantLogs:  []string{warn},
		},
		{
			name:      "mismatch_survives_endpoints_going_away_and_back",
			steps:     [][]reported{{{llama}, {qwen}}, {}, {{llama}, {qwen}}},
			wantGauge: 2,
			wantLogs:  []string{warn},
		},
		{
			name:      "warning_names_endpoints_with_all_their_base_models",
			steps:     [][]reported{{{qwen, llama}, {llama}, nil, {loraOnLlama}}},
			wantGauge: 2,
			wantLogs:  []string{warnLine("default/pod0=llama,qwen", "default/pod1=llama")},
		},
		{
			name:      "warning_caps_endpoint_list",
			steps:     [][]reported{alternating(12)},
			wantGauge: 2,
			wantLogs: []string{warnLine(
				"default/pod0=llama", "default/pod1=qwen", "default/pod10=llama", "default/pod11=qwen",
				"default/pod2=llama", "default/pod3=qwen", "default/pod4=llama", "default/pod5=qwen",
				"default/pod6=llama", "default/pod7=qwen", "and 2 more")},
		},
		{
			name:      "warning_lists_exactly_ten_endpoints_without_remainder",
			steps:     [][]reported{alternating(10)},
			wantGauge: 2,
			wantLogs: []string{warnLine(
				"default/pod0=llama", "default/pod1=qwen", "default/pod2=llama", "default/pod3=qwen",
				"default/pod4=llama", "default/pod5=qwen", "default/pod6=llama", "default/pod7=qwen",
				"default/pod8=llama", "default/pod9=qwen")},
		},
		{
			name:      "warns_again_after_mismatch_clears",
			steps:     [][]reported{{{llama}, {qwen}}, {{llama}, {llama}}, {{llama}, {qwen}}},
			wantGauge: 2,
			wantLogs:  []string{warn, info, warn},
		},
		{
			name:      "pool_recreated_with_same_mismatch_warns_again",
			steps:     [][]reported{{{llama}, {qwen}}, poolDeleted, {{llama}, {qwen}}},
			wantGauge: 2,
			wantLogs:  []string{warn, warn},
		},
		{
			name:      "repeated_base_model_on_one_endpoint_is_listed_once",
			steps:     [][]reported{{{llama, llama}, {qwen}}},
			wantGauge: 2,
			wantLogs:  []string{warn},
		},
		{
			name:      "clear_logs_once_across_steady_ticks",
			steps:     [][]reported{{{llama}, {qwen}}, {{llama}, {llama}}, {{llama}, {llama}}, {{llama}, {llama}}},
			wantGauge: 1,
			wantLogs:  []string{warn, info},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			metrics.Register()
			metrics.Reset()

			var lines []string
			logger := funcr.New(func(prefix, args string) {
				if strings.Contains(args, "base model") {
					lines = append(lines, args)
				}
			}, funcr.Options{Verbosity: 5})

			// Fresh state per case, the way runPrometheusRefresher owns it.
			mismatched := map[string]bool{}
			ds := &baseModelsDataStore{name: "test-pool"}
			for _, step := range tt.steps {
				ds.endpoints = step
				refreshPrometheusMetrics(logger, ds, time.Minute, mismatched)
			}

			families, err := ctrlmetrics.Registry.Gather()
			require.NoError(t, err)
			var series []*dto.Metric
			for _, f := range families {
				if f.GetName() == baseModelsGauge {
					series = f.GetMetric()
				}
			}
			require.Len(t, series, 1, "metric %s series", baseModelsGauge)
			require.Len(t, series[0].GetLabel(), 1)
			assert.Equal(t, "name", series[0].GetLabel()[0].GetName())
			assert.Equal(t, "test-pool", series[0].GetLabel()[0].GetValue())
			assert.Equal(t, tt.wantGauge, series[0].GetGauge().GetValue())

			assert.Equal(t, tt.wantLogs, lines)
		})
	}
}

// warnLine is the mismatch warning funcr renders for test-pool on llama and qwen.
func warnLine(endpoints ...string) string {
	return warnLineBases(`"llama" "qwen"`, endpoints...)
}

// warnLineBases is the mismatch warning for test-pool with the given rendered baseModels.
func warnLineBases(baseModels string, endpoints ...string) string {
	quoted := make([]string, len(endpoints))
	for i, e := range endpoints {
		quoted[i] = fmt.Sprintf("%q", e)
	}
	return `"level"=0 "msg"="Warning: endpoints in the pool report different base models" "pool"="test-pool" "baseModels"=[` + baseModels + `] "endpoints"=[` +
		strings.Join(quoted, " ") + "]"
}
