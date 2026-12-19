/*
Copyright 2025 The Kubernetes Authors.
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
	"strconv"
	"strings"
	"testing"

	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"k8s.io/utils/ptr"

	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

// --- Test Helpers ---

func makeMetric(labels map[string]string, value float64, timestampMs int64) *dto.Metric {
	labelPairs := make([]*dto.LabelPair, 0, len(labels))
	for k, v := range labels {
		labelPairs = append(labelPairs, &dto.LabelPair{Name: proto.String(k), Value: proto.String(v)})
	}
	return &dto.Metric{
		Label:       labelPairs,
		Gauge:       &dto.Gauge{Value: &value},
		TimestampMs: &timestampMs,
	}
}

func makeMetricFamily(name string, metrics ...*dto.Metric) *dto.MetricFamily {
	return &dto.MetricFamily{
		Name:   &name,
		Type:   dto.MetricType_GAUGE.Enum(),
		Metric: metrics,
	}
}

// TestStringToMetricSpec determines parsing of metric's specification.
func TestStringToMetricSpec(t *testing.T) {
	tests := []struct {
		name            string
		input           string
		want            *Spec
		wantErr         bool
		wantErrContains string
	}{
		{
			name:    "empty string",
			input:   "",
			want:    nil,
			wantErr: false,
		},
		{
			name:  "no labels",
			input: "my_metric",
			want: &Spec{
				Name:   "my_metric",
				Labels: map[string]string{},
			},
			wantErr: false,
		},
		{
			name:  "one label",
			input: "my_metric{label1=value1}",
			want: &Spec{
				Name: "my_metric",
				Labels: map[string]string{
					"label1": "value1",
				},
			},
			wantErr: false,
		},
		{
			name:  "label with quoted value",
			input: "my_metric{label1=\"value1\"}",
			want: &Spec{
				Name: "my_metric",
				Labels: map[string]string{
					"label1": "value1",
				},
			},
			wantErr: false,
		},
		{
			name:  "label with single-quoted value",
			input: "my_metric{label1='value1'}",
			want: &Spec{
				Name: "my_metric",
				Labels: map[string]string{
					"label1": "value1",
				},
			},
			wantErr: false,
		},
		{
			name:  "label with comma inside quoted value",
			input: "my_metric{label1=\"a,b\"}",
			want: &Spec{
				Name: "my_metric",
				Labels: map[string]string{
					"label1": "a,b",
				},
			},
			wantErr: false,
		},
		{
			name:  "label with equals sign inside quoted value",
			input: "my_metric{label1=\"a=b\"}",
			want: &Spec{
				Name: "my_metric",
				Labels: map[string]string{
					"label1": "a=b",
				},
			},
			wantErr: false,
		},
		{
			name:  "label with empty quoted value",
			input: "my_metric{label1=\"\"}",
			want: &Spec{
				Name: "my_metric",
				Labels: map[string]string{
					"label1": "",
				},
			},
			wantErr: false,
		},
		{
			name:  "label with single-quoted negative matcher",
			input: "my_metric{label1!='value1'}",
			want: &Spec{
				Name:      "my_metric",
				Labels:    map[string]string{},
				NotLabels: map[string]string{"label1": "value1"},
			},
			wantErr: false,
		},
		{
			name:  "label with negative matcher",
			input: "my_metric{label1!=\"value1\"}",
			want: &Spec{
				Name:      "my_metric",
				Labels:    map[string]string{},
				NotLabels: map[string]string{"label1": "value1"},
			},
			wantErr: false,
		},
		{
			name:  "label with unquoted negative matcher",
			input: "my_metric{label1!=value1}",
			want: &Spec{
				Name:      "my_metric",
				Labels:    map[string]string{},
				NotLabels: map[string]string{"label1": "value1"},
			},
			wantErr: false,
		},
		{
			name:            "distinct_exclusions_for_same_label",
			input:           `queued{state!="deferred",state!="paused"}`,
			wantErrContains: `multiple excluded values for label "state"`,
		},
		{
			name:            "empty_and_nonempty_exclusions_for_same_label",
			input:           `queued{state!="",state!=paused}`,
			wantErrContains: `multiple excluded values for label "state"`,
		},
		{
			name:  "repeated_exclusion_with_another_label",
			input: `queued{state!="paused",pool!="b",state!=paused}`,
			want: &Spec{
				Name:      "queued",
				Labels:    map[string]string{},
				NotLabels: map[string]string{"state": "paused", "pool": "b"},
			},
		},
		{
			name:            "distinct_exact_matches_for_same_label",
			input:           `queued{state="deferred",state="waiting"}`,
			wantErrContains: `multiple required values for label "state"`,
		},
		{
			name:            "empty_and_nonempty_exact_matches_for_same_label",
			input:           `queued{state="",state=waiting}`,
			wantErrContains: `multiple required values for label "state"`,
		},
		{
			name:  "repeated_exact_match_with_another_label",
			input: `queued{state="waiting",pool="a",state=waiting}`,
			want: &Spec{
				Name:   "queued",
				Labels: map[string]string{"state": "waiting", "pool": "a"},
			},
		},
		{
			name:  "exact_match_and_exclusion_for_same_label",
			input: `queued{state="waiting",state!="paused"}`,
			want: &Spec{
				Name:      "queued",
				Labels:    map[string]string{"state": "waiting"},
				NotLabels: map[string]string{"state": "paused"},
			},
		},
		{
			name:  "multiple labels",
			input: "my_metric{label1=value1,label2=value2}",
			want: &Spec{
				Name: "my_metric",
				Labels: map[string]string{
					"label1": "value1",
					"label2": "value2",
				},
			},
			wantErr: false,
		},
		{
			name:  "extra whitespace",
			input: "  my_metric  {  label1  =  value1  ,  label2  =  value2  }  ",
			want: &Spec{
				Name: "my_metric",
				Labels: map[string]string{
					"label1": "value1",
					"label2": "value2",
				},
			},
			wantErr: false,
		},
		{
			name:    "missing closing brace",
			input:   "my_metric{label1=value1",
			want:    nil,
			wantErr: true,
		},
		{
			name:    "missing opening brace",
			input:   "my_metriclabel1=value1}",
			want:    nil,
			wantErr: true,
		},
		{
			name:    "invalid label pair",
			input:   "my_metric{label1}",
			want:    nil,
			wantErr: true,
		},
		{
			name:    "empty label name",
			input:   "my_metric{=value1}",
			want:    nil,
			wantErr: true,
		},
		{
			name:    "empty label value",
			input:   "my_metric{label1=}",
			want:    nil,
			wantErr: true,
		},
		{
			name:    "empty label name and value with spaces",
			input:   "my_metric{  =  }",
			want:    nil,
			wantErr: true,
		},
		{
			name:    "characters after closing brace",
			input:   "my_metric{label=val}extra",
			want:    nil,
			wantErr: true,
		},
		{
			name:            "unclosed double-quoted value",
			input:           `my_metric{label1="value1}`,
			wantErrContains: "invalid label pair",
		},
		{
			name:            "unclosed single-quoted value",
			input:           "my_metric{label1='value1}",
			wantErrContains: "invalid label pair",
		},
		{
			name:            "trailing comma after quoted value",
			input:           `my_metric{label1="v",}`,
			wantErrContains: "invalid label pair",
		},
		{
			name:            "characters after quoted value",
			input:           `my_metric{label1="v"x}`,
			wantErrContains: "invalid label pair",
		},
		{
			name:    "empty metric name",
			input:   "{label=val}",
			want:    nil,
			wantErr: true,
		},
		{
			name:  "no labels and just metric name with space",
			input: "my_metric ",
			want: &Spec{
				Name:   "my_metric",
				Labels: map[string]string{},
			},
			wantErr: false,
		},
		{
			name:  "no labels and just metric name with space before and after",
			input: "  my_metric  ",
			want: &Spec{
				Name:   "my_metric",
				Labels: map[string]string{},
			},
			wantErr: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseStringToSpec(tt.input)

			switch {
			case tt.wantErrContains != "":
				require.ErrorContains(t, err, tt.wantErrContains)
				assert.ErrorContains(t, err, strconv.Quote(tt.input))
			case tt.wantErr:
				assert.Error(t, err, "expected error but got none")
			default:
				assert.NoError(t, err, "unexpected error from parseStringToSpec")
				if tt.want != nil && got != nil {
					assert.Equal(t, tt.want, got)
				} else {
					assert.Equal(t, tt.want, got, "expected and actual values don't match")
				}
			}
		})
	}
}

// TestParseStringToSpec_PromQLSelectorSemantics checks that valid PromQL
// selectors parse to the series PromQL selects.
func TestParseStringToSpec_PromQLSelectorSemantics(t *testing.T) {
	series := func(kv ...string) []*dto.LabelPair {
		var out []*dto.LabelPair
		for i := 0; i < len(kv); i += 2 {
			out = append(out, &dto.LabelPair{Name: proto.String(kv[i]), Value: proto.String(kv[i+1])})
		}
		return out
	}
	tests := []struct {
		name    string
		spec    string
		labels  []*dto.LabelPair
		matches bool
	}{
		{name: "double_quoted_value_matches", spec: `vllm:num_requests_waiting{engine="0"}`, labels: series("engine", "0"), matches: true},
		{name: "single_quoted_value_matches", spec: `vllm:num_requests_waiting{engine='0'}`, labels: series("engine", "0"), matches: true},
		{name: "comma_inside_quoted_value", spec: `vllm:num_requests_waiting{model_name="a,b"}`, labels: series("model_name", "a,b"), matches: true},
		{name: "equals_sign_inside_quoted_value", spec: `vllm:num_requests_waiting{model_name="a=b"}`, labels: series("model_name", "a=b"), matches: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spec, err := parseStringToSpec(tc.spec)
			require.NoError(t, err, "valid PromQL selector rejected")
			require.Equal(t, tc.matches, spec.labelsMatch(tc.labels), "parsed spec: %+v", spec)
		})
	}
}

// TestGetMetric checks retrieving of standard metrics from a metric families.
func TestGetMetric(t *testing.T) {
	metricFamilies := sourcemetrics.PrometheusMetricMap{
		"metric1": makeMetricFamily("metric1",
			makeMetric(map[string]string{"label1": "value1"}, 1.0, 1000),
			makeMetric(map[string]string{"label1": "value2"}, 2.0, 2000),
		),
		"metric2": makeMetricFamily("metric2",
			makeMetric(map[string]string{"labelA": "A1", "labelB": "B1"}, 3.0, 1500),
			makeMetric(map[string]string{"labelA": "A2", "labelB": "B2"}, 4.0, 2500),
		),
		"metric3": makeMetricFamily("metric3",
			makeMetric(map[string]string{}, 5.0, 3000),
			makeMetric(map[string]string{}, 6.0, 1000),
		),
		"metric_nan": makeMetricFamily("metric_nan",
			makeMetric(map[string]string{}, math.NaN(), 1000),
		),
		"metric_pos_inf": makeMetricFamily("metric_pos_inf",
			makeMetric(map[string]string{}, math.Inf(1), 1000),
		),
		"metric_neg_inf": makeMetricFamily("metric_neg_inf",
			makeMetric(map[string]string{}, math.Inf(-1), 1000),
		),
	}

	tests := []struct {
		name      string
		spec      Spec
		expected  float64
		wantError bool
	}{
		{
			name: "get labeled metric, exists",
			spec: Spec{
				Name:   "metric1",
				Labels: map[string]string{"label1": "value1"},
			},
			expected:  1.0,
			wantError: false,
		},
		{
			name: "get labeled metric, wrong value",
			spec: Spec{
				Name:   "metric1",
				Labels: map[string]string{"label1": "value3"},
			},
			expected:  -1, // Expect an error, not a specific value
			wantError: true,
		},
		{
			name: "get labeled metric, missing label",
			spec: Spec{
				Name:   "metric1",
				Labels: map[string]string{"label2": "value2"},
			},
			expected:  -1,
			wantError: true,
		},
		{
			name: "get labeled metric, extra label present",
			spec: Spec{
				Name:   "metric2",
				Labels: map[string]string{"labelA": "A1"},
			},
			expected:  3.0,
			wantError: false,
		},
		{
			name: "get unlabeled metric, exists",
			spec: Spec{
				Name:   "metric3",
				Labels: nil, // Explicitly nil
			},
			expected:  5.0, // latest metric, which occurs first in our test data
			wantError: false,
		},
		{
			name: "get unlabeled metric, metric family not found",
			spec: Spec{
				Name:   "metric4",
				Labels: nil,
			},
			expected:  -1,
			wantError: true,
		},
		{
			name: "get labeled metric, metric family not found",
			spec: Spec{
				Name:   "metric4",
				Labels: map[string]string{"label1": "value1"},
			},
			expected:  -1,
			wantError: true,
		},
		{
			name: "get metric, no metrics available",
			spec: Spec{
				Name: "empty_metric",
			},
			expected:  -1,
			wantError: true,
		},
		{
			name: "get latest metric",
			spec: Spec{
				Name:   "metric3",
				Labels: map[string]string{}, // Empty map, not nil
			},
			expected:  5.0,
			wantError: false,
		},
		{
			name:      "get NaN metric, rejected",
			spec:      Spec{Name: "metric_nan"},
			expected:  -1,
			wantError: true,
		},
		{
			name:      "get +Inf metric, rejected",
			spec:      Spec{Name: "metric_pos_inf"},
			expected:  -1,
			wantError: true,
		},
		{
			name:      "get -Inf metric, rejected",
			spec:      Spec{Name: "metric_neg_inf"},
			expected:  -1,
			wantError: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			metric, err := tt.spec.getLatestMetric(metricFamilies, rankFilter{})
			if tt.wantError {
				assert.Error(t, err, "expected error but got nil")
			} else {
				require.NoError(t, err, "unexpected error from getLatestMetric")
				value := extractValue(metric)
				assert.Equal(t, tt.expected, value, "metric value mismatch")
			}
		})
	}
}

func TestGetLoRAMetric(t *testing.T) {
	loraSpec := &LoRASpec{
		Spec: &Spec{
			Name: "vllm:lora_requests_info",
		},
	}

	testCases := []struct {
		name             string
		metricFamilies   sourcemetrics.PrometheusMetricMap
		expectedAdapters map[string]int
		expectedMax      int
		spec             *LoRASpec
	}{
		{
			// vLLM only emits vllm:lora_requests_info once at least one LoRA
			// adapter has been loaded. A vanilla deployment with no LoRA must
			// be treated as "no adapters" rather than a scrape error so the
			// EPP doesn't spam LlmdDataLayerExtractErrorsTotal on every poll
			// (#926).
			name: "missing family treated as no adapters",
			metricFamilies: sourcemetrics.PrometheusMetricMap{
				"some_other_metric": makeMetricFamily("some_other_metric",
					makeMetric(nil, 1.0, 1000),
				),
			},
			expectedAdapters: nil,
			expectedMax:      0,
			spec:             loraSpec,
		},
		{
			name: "basic lora metrics",
			metricFamilies: sourcemetrics.PrometheusMetricMap{
				"vllm:lora_requests_info": makeMetricFamily("vllm:lora_requests_info",
					makeMetric(map[string]string{"running_lora_adapters": "lora1", "max_lora": "2"}, 3000.0, 1000),       // Newer
					makeMetric(map[string]string{"running_lora_adapters": "lora2,lora3", "max_lora": "4"}, 1000.0, 1000), // Older

				),
			},
			expectedAdapters: map[string]int{"lora1": 0},
			expectedMax:      2,
			spec:             loraSpec,
		},
		{
			name: "no matching lora metrics",
			metricFamilies: sourcemetrics.PrometheusMetricMap{
				"vllm:lora_requests_info": makeMetricFamily("vllm:lora_requests_info",
					makeMetric(map[string]string{"other_label": "value"}, 5.0, 3000),
				),
			},
			expectedAdapters: map[string]int{},
			expectedMax:      0,
			spec:             loraSpec,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			metric := tc.spec.getLatestMetric(tc.metricFamilies, rankFilter{})

			if tc.spec == nil {
				assert.Nil(t, metric)
				return
			}

			if tc.expectedAdapters == nil && metric == nil {
				return
			}

			require.NotNil(t, metric, "expected non-nil metric")

			adaptersFound := make(map[string]int)
			maxLora := 0

			for _, label := range metric.GetLabel() {
				switch label.GetName() {
				case "running_lora_adapters", "waiting_lora_adapters":
					if label.GetValue() != "" {
						for adapter := range strings.SplitSeq(label.GetValue(), ",") {
							adaptersFound[adapter] = 0
						}
					}
				case "max_lora":
					parsed, parseErr := strconv.Atoi(label.GetValue())
					require.NoError(t, parseErr, "failed to parse max_lora")
					maxLora = parsed
				}
			}

			assert.Equal(t, tc.expectedAdapters, adaptersFound, "adapters mismatch")
			assert.Equal(t, tc.expectedMax, maxLora, "maxLora mismatch")
		})
	}
}

func TestLabelsMatch(t *testing.T) {
	tests := []struct {
		name         string
		metricLabels []*dto.LabelPair
		spec         *Spec
		want         bool
	}{
		{
			name:         "empty spec labels, should match",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}},
			spec:         &Spec{Labels: map[string]string{}},
			want:         true,
		},
		{
			name:         "nil spec labels, should match",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}},
			spec:         &Spec{},
			want:         true,
		},
		{
			name:         "exact match",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}},
			spec:         &Spec{Labels: map[string]string{"a": "b"}},
			want:         true,
		},
		{
			name:         "extra labels in metric",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}, {Name: proto.String("c"), Value: proto.String("d")}},
			spec:         &Spec{Labels: map[string]string{"a": "b"}},
			want:         true,
		},
		{
			name:         "missing label in metric",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}},
			spec:         &Spec{Labels: map[string]string{"a": "b", "c": "d"}},
			want:         false,
		},
		{
			name:         "missing label in metric and empty required value",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}},
			spec:         &Spec{Labels: map[string]string{"c": ""}},
			want:         true,
		},
		{
			name:         "value mismatch",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}},
			spec:         &Spec{Labels: map[string]string{"a": "c"}},
			want:         false,
		},
		{
			name:         "negative matcher with another value",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}},
			spec:         &Spec{NotLabels: map[string]string{"a": "c"}},
			want:         true,
		},
		{
			name:         "negative matcher with excluded value",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}},
			spec:         &Spec{NotLabels: map[string]string{"a": "b"}},
			want:         false,
		},
		{
			name:         "negative matcher with missing label",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}},
			spec:         &Spec{NotLabels: map[string]string{"c": "d"}},
			want:         true,
		},
		{
			name:         "negative matcher with missing label and empty excluded value",
			metricLabels: []*dto.LabelPair{{Name: proto.String("a"), Value: proto.String("b")}},
			spec:         &Spec{NotLabels: map[string]string{"c": ""}},
			want:         false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.spec.labelsMatch(tt.metricLabels)
			assert.Equal(t, tt.want, got, "labelsMatch() mismatch")
		})
	}
}

func TestNoMatchingMetricErrorIncludesLabelMatchers(t *testing.T) {
	spec := &Spec{
		Name: "metric",
		NotLabels: map[string]string{
			"tier": "0:primary",
		},
	}
	families := sourcemetrics.PrometheusMetricMap{
		"metric": makeMetricFamily(
			"metric",
			makeMetric(map[string]string{"tier": "0:primary"}, 1, 0),
		),
	}

	_, err := spec.getLatestMetric(families, rankFilter{})
	require.ErrorContains(t, err, "excluded label values map[tier:0:primary]")

	_, err = spec.aggregateMetric(families, aggregateSum, rankFilter{})
	require.ErrorContains(t, err, "excluded label values map[tier:0:primary]")
}

func TestExtractValue(t *testing.T) {
	tests := []struct {
		name   string
		metric *dto.Metric
		want   float64
	}{
		{
			name:   "nil metric",
			metric: nil,
			want:   0.0,
		},
		{
			name: "unsupported metric type",
			metric: &dto.Metric{
				Summary: &dto.Summary{},
			},
			want: 0.0,
		},
		{
			name: "gauge metric",
			metric: &dto.Metric{
				Gauge: &dto.Gauge{Value: ptr.To(42.5)},
			},
			want: 42.5,
		},
		{
			name: "counter metric",
			metric: &dto.Metric{
				Counter: &dto.Counter{Value: ptr.To(99.9)},
			},
			want: 99.9,
		},
		{
			name: "untyped metric",
			metric: &dto.Metric{
				Untyped: &dto.Untyped{Value: ptr.To(7.5)},
			},
			want: 7.5,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("extractValue panicked for test %q: %v", tt.name, r)
				}
			}()
			got := extractValue(tt.metric)
			assert.Equal(t, tt.want, got)
		})
	}
}

// labelsMatch runs per series per scrape tick; keep it allocation-free.
func BenchmarkLabelsMatch(b *testing.B) {
	spec := &Spec{
		Name:   "vllm:lora_requests_info",
		Labels: map[string]string{"engine": "0", "model_name": "m1"},
	}
	// A realistic series: the two matched labels plus unrelated ones.
	metric := makeMetric(map[string]string{
		"engine": "0", "model_name": "m1", "pod": "p0", "namespace": "ns", "gpu": "3",
	}, 1.0, 1)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if !spec.labelsMatch(metric.GetLabel()) {
			b.Fatal("expected match")
		}
	}
}

// TestAggregateMetric determines how a family exposing one series per engine is folded into one value.
func TestAggregateMetric(t *testing.T) {
	engines := makeMetricFamily("vllm:num_requests_waiting",
		makeMetric(map[string]string{"engine": "0"}, 6, 0),
		makeMetric(map[string]string{"engine": "1"}, 10, 0),
		makeMetric(map[string]string{"engine": "2"}, 11, 0),
		makeMetric(map[string]string{"engine": "3"}, 7, 0),
	)
	requestTypes := makeMetricFamily("nv_trt_llm_request_metrics",
		makeMetric(map[string]string{"request_type": "waiting", "gpu": "0"}, 3, 0),
		makeMetric(map[string]string{"request_type": "active", "gpu": "0"}, 50, 0),
		makeMetric(map[string]string{"request_type": "waiting", "gpu": "1"}, 4, 0),
		makeMetric(map[string]string{"request_type": "active", "gpu": "1"}, 60, 0),
		makeMetric(map[string]string{"gpu": "2"}, 9, 0),
	)
	nonFinite := func(v float64) *dto.MetricFamily {
		return makeMetricFamily("non_finite",
			makeMetric(map[string]string{"engine": "0"}, 3, 0),
			makeMetric(map[string]string{"engine": "1"}, v, 0),
		)
	}
	families := sourcemetrics.PrometheusMetricMap{
		"vllm:num_requests_waiting":  engines,
		"nv_trt_llm_request_metrics": requestTypes,
		"single":                     makeMetricFamily("single", makeMetric(nil, 5, 0)),
		"nan":                        nonFinite(math.NaN()),
		"pos_inf":                    nonFinite(math.Inf(1)),
		"neg_inf":                    nonFinite(math.Inf(-1)),
	}

	tests := []struct {
		name    string
		spec    *Spec
		agg     aggregation
		want    float64
		wantErr bool
	}{
		{name: "sum over every engine", spec: &Spec{Name: "vllm:num_requests_waiting"}, agg: aggregateSum, want: 34},
		{name: "max over every engine", spec: &Spec{Name: "vllm:num_requests_waiting"}, agg: aggregateMax, want: 11},
		{
			name: "sum only label-matching series",
			spec: &Spec{Name: "nv_trt_llm_request_metrics", Labels: map[string]string{"request_type": "waiting"}},
			agg:  aggregateSum, want: 7,
		},
		{
			name: "sum series excluding one label value",
			spec: &Spec{Name: "nv_trt_llm_request_metrics", NotLabels: map[string]string{"request_type": "active"}},
			agg:  aggregateSum, want: 16,
		},
		{
			name: "max only label-matching series",
			spec: &Spec{Name: "nv_trt_llm_request_metrics", Labels: map[string]string{"request_type": "waiting"}},
			agg:  aggregateMax, want: 4,
		},
		{name: "single series sum", spec: &Spec{Name: "single"}, agg: aggregateSum, want: 5},
		{name: "single series max", spec: &Spec{Name: "single"}, agg: aggregateMax, want: 5},
		{
			name: "no matching series",
			spec: &Spec{Name: "vllm:num_requests_waiting", Labels: map[string]string{"engine": "9"}},
			agg:  aggregateSum, wantErr: true,
		},
		{name: "family not found", spec: &Spec{Name: "absent"}, agg: aggregateSum, wantErr: true},
		{name: "nil spec", spec: nil, agg: aggregateSum, wantErr: true},
		{name: "NaN series sum", spec: &Spec{Name: "nan"}, agg: aggregateSum, wantErr: true},
		{name: "NaN series max", spec: &Spec{Name: "nan"}, agg: aggregateMax, wantErr: true},
		{name: "+Inf series sum", spec: &Spec{Name: "pos_inf"}, agg: aggregateSum, wantErr: true},
		{name: "+Inf series max", spec: &Spec{Name: "pos_inf"}, agg: aggregateMax, wantErr: true},
		{name: "-Inf series sum", spec: &Spec{Name: "neg_inf"}, agg: aggregateSum, wantErr: true},
		{name: "-Inf series max", spec: &Spec{Name: "neg_inf"}, agg: aggregateMax, wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.spec.aggregateMetric(families, tt.agg, rankFilter{})
			if tt.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			assert.InDelta(t, tt.want, got, 1e-9)
		})
	}
}

// TestHasPositiveValue determines when a detection metric reports a value above zero.
func TestHasPositiveValue(t *testing.T) {
	nonFinite := func(v float64) *dto.MetricFamily {
		return makeMetricFamily("non_finite",
			makeMetric(map[string]string{"engine": "0"}, 4096, 0),
			makeMetric(map[string]string{"engine": "1"}, v, 0),
		)
	}
	families := sourcemetrics.PrometheusMetricMap{
		"bytes": makeMetricFamily("bytes",
			makeMetric(map[string]string{"transfer_type": "CPU_to_GPU"}, 0, 0),
			makeMetric(map[string]string{"transfer_type": "GPU_to_CPU"}, 4096, 0),
		),
		"ratio":   makeMetricFamily("ratio", makeMetric(nil, 0.25, 0)),
		"idle":    makeMetricFamily("idle", makeMetric(nil, 0, 0)),
		"nan":     nonFinite(math.NaN()),
		"pos_inf": nonFinite(math.Inf(1)),
		"neg_inf": nonFinite(math.Inf(-1)),
	}

	tests := []struct {
		name         string
		spec         *Spec
		wantDetected bool
		wantOK       bool
	}{
		{name: "one series above zero", spec: &Spec{Name: "bytes"}, wantDetected: true, wantOK: true},
		{name: "fraction below one", spec: &Spec{Name: "ratio"}, wantDetected: true, wantOK: true},
		{name: "every series at zero", spec: &Spec{Name: "idle"}, wantOK: true},
		{
			name:   "only label-matching series",
			spec:   &Spec{Name: "bytes", Labels: map[string]string{"transfer_type": "CPU_to_GPU"}},
			wantOK: true,
		},
		{name: "family not found", spec: &Spec{Name: "absent"}, wantOK: true},
		{name: "NaN series", spec: &Spec{Name: "nan"}},
		{name: "+Inf series", spec: &Spec{Name: "pos_inf"}},
		{name: "-Inf series", spec: &Spec{Name: "neg_inf"}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			detected, ok := tt.spec.hasPositiveValue(families, rankFilter{})
			assert.Equal(t, tt.wantDetected, detected, "detected")
			assert.Equal(t, tt.wantOK, ok, "ok")
		})
	}
}
