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

package dcgm

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	dto "github.com/prometheus/client_model/go"
	"google.golang.org/protobuf/proto"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrgpu "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/gpu"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

func makeGauge(values ...float64) *dto.MetricFamily {
	gaugeType := dto.MetricType_GAUGE
	fam := &dto.MetricFamily{
		Name: proto.String(gpuUtilMetricName),
		Type: &gaugeType,
	}
	for _, v := range values {
		fam.Metric = append(fam.Metric, &dto.Metric{
			Gauge: &dto.Gauge{Value: &v},
		})
	}
	return fam
}

type labeledSample struct {
	pod       string
	value     float64
	namespace string
}

func makeLabeledGauge(samples ...labeledSample) *dto.MetricFamily {
	gaugeType := dto.MetricType_GAUGE
	fam := &dto.MetricFamily{
		Name: proto.String(gpuUtilMetricName),
		Type: &gaugeType,
	}
	for _, s := range samples {
		m := &dto.Metric{
			Gauge: &dto.Gauge{Value: &s.value},
		}
		if s.pod != "" {
			m.Label = append(m.Label, &dto.LabelPair{
				Name:  proto.String(podLabelName),
				Value: proto.String(s.pod),
			})
		}
		if s.namespace != "" {
			m.Label = append(m.Label, &dto.LabelPair{
				Name:  proto.String(namespaceLabelName),
				Value: proto.String(s.namespace),
			})
		}
		fam.Metric = append(fam.Metric, m)
	}
	return fam
}

func TestExtractorExtract(t *testing.T) {
	ctx := context.Background()

	extPlugin, err := DCGMExtractorFactory("test-extractor", nil, nil)
	if err != nil {
		t.Fatalf("failed to create extractor: %v", err)
	}
	extractor := extPlugin.(*Extractor)

	if exType := extPlugin.TypedName().Type; exType == "" {
		t.Error("empty extractor type")
	}
	if exName := extPlugin.TypedName().Name; exName == "" {
		t.Error("empty extractor name")
	}

	key := attrgpu.GPUUtilizationDataKey.WithNonEmptyProducerName(attrgpu.DCGMExtractorType)
	gaugeType := dto.MetricType_GAUGE

	tests := []struct {
		name         string
		podName      string
		podNamespace string
		data         sourcemetrics.PrometheusMetricMap
		wantErr      bool
		errContains  string
		updated      bool
		wantUtil     float64
	}{
		{
			name:        "missing metric",
			data:        sourcemetrics.PrometheusMetricMap{},
			wantErr:     true,
			errContains: gpuUtilMetricName,
		},
		{
			name: "empty samples",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: &dto.MetricFamily{
					Name:   proto.String(gpuUtilMetricName),
					Type:   &gaugeType,
					Metric: []*dto.Metric{},
				},
			},
			wantErr:     true,
			errContains: "no samples",
		},
		{
			name: "nan_value",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeGauge(math.NaN()),
			},
			wantErr:     true,
			errContains: "non-finite",
		},
		{
			name: "pos_inf_value",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeGauge(math.Inf(1)),
			},
			wantErr:     true,
			errContains: "non-finite",
		},
		{
			name: "neg_inf_value",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeGauge(math.Inf(-1)),
			},
			wantErr:     true,
			errContains: "non-finite",
		},
		{
			name: "multi_gpu_with_nan",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeGauge(50, math.NaN()),
			},
			wantErr:     true,
			errContains: "non-finite",
		},
		{
			name: "single GPU",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeGauge(73),
			},
			updated:  true,
			wantUtil: 0.73,
		},
		{
			name: "multi-GPU takes max",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeGauge(73, 81, 65),
			},
			updated:  true,
			wantUtil: 0.81,
		},
		{
			name:    "DaemonSet payload filters by pod label",
			podName: "vllm-pod-2",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeLabeledGauge(
					labeledSample{pod: "vllm-pod-1", value: 25},
					labeledSample{pod: "vllm-pod-2", value: 80},
					labeledSample{pod: "vllm-pod-3", value: 10},
				),
			},
			updated:  true,
			wantUtil: 0.80,
		},
		{
			name:    "daemonset_ignores_unrelated_pod_nan",
			podName: "vllm-pod-2",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeLabeledGauge(
					labeledSample{pod: "vllm-pod-1", value: math.NaN()},
					labeledSample{pod: "vllm-pod-2", value: 40},
				),
			},
			updated:  true,
			wantUtil: 0.40,
		},
		{
			name:    "DaemonSet multi-GPU for same pod takes max",
			podName: "vllm-pod-1",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeLabeledGauge(
					labeledSample{pod: "vllm-pod-1", value: 40},
					labeledSample{pod: "vllm-pod-1", value: 70},
					labeledSample{pod: "vllm-pod-2", value: 99},
				),
			},
			updated:  true,
			wantUtil: 0.70,
		},
		{
			name:         "DaemonSet payload filters by pod namespace",
			podName:      "vllm-0",
			podNamespace: "team-a",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeLabeledGauge(
					labeledSample{pod: "vllm-0", value: 95, namespace: "team-b"},
					labeledSample{pod: "vllm-0", value: 10, namespace: "team-a"},
				),
			},
			updated:  true,
			wantUtil: 0.10,
		},
		{
			name:         "samples without a namespace label match by pod",
			podName:      "vllm-0",
			podNamespace: "team-a",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeLabeledGauge(
					labeledSample{pod: "vllm-0", value: 35},
					labeledSample{pod: "vllm-1", value: 90},
				),
			},
			updated:  true,
			wantUtil: 0.35,
		},
		{
			name:         "same pod name in another namespace only returns error",
			podName:      "vllm-0",
			podNamespace: "team-a",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeLabeledGauge(
					labeledSample{pod: "vllm-0", value: 95, namespace: "team-b"},
				),
			},
			wantErr:     true,
			errContains: "vllm-0",
		},
		{
			name:    "no matching pod label returns error",
			podName: "missing-pod",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeLabeledGauge(
					labeledSample{pod: "vllm-pod-1", value: 50},
				),
			},
			wantErr:     true,
			errContains: "missing-pod",
		},
		{
			name:    "unlabeled samples kept when podName set (sidecar compat)",
			podName: "vllm-pod-1",
			data: sourcemetrics.PrometheusMetricMap{
				gpuUtilMetricName: makeGauge(55),
			},
			updated:  true,
			wantUtil: 0.55,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("Extract panicked: %v", r)
				}
			}()

			meta := &fwkdl.EndpointMetadata{
				ID:   fwkdl.ID{Namespace: tt.podNamespace, Name: tt.podName},
				Name: tt.podName,
			}
			ep := fwkdl.NewEndpoint(meta, nil)
			attr := ep.GetAttributes()
			before, _ := attr.Get(key)

			err := extractor.Extract(ctx, fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]{
				Payload: tt.data, Endpoint: ep,
			})
			after, _ := attr.Get(key)

			if tt.wantErr && err == nil {
				t.Error("expected error but got nil")
			}
			if !tt.wantErr && err != nil {
				t.Errorf("unexpected error: %v", err)
			}
			if tt.wantErr && err != nil && tt.errContains != "" {
				if !strings.Contains(err.Error(), tt.errContains) {
					t.Errorf("error %q does not contain %q", err.Error(), tt.errContains)
				}
			}

			if tt.updated {
				if diff := cmp.Diff(before, after); diff == "" {
					t.Error("expected attribute to be updated, but no change detected")
				}
				val, ok := attrmetrics.ReadScalarMetricValue(attr, key)
				if !ok {
					t.Fatal("GPU utilization not found in attributes after extract")
				}
				if math.Abs(float64(val)-tt.wantUtil) > 0.001 {
					t.Errorf("expected utilization %.3f, got %.3f", tt.wantUtil, float64(val))
				}
			} else {
				if diff := cmp.Diff(before, after); diff != "" {
					t.Errorf("expected no attribute update, but got changes:\n%s", diff)
				}
			}
		})
	}
}

func TestFactory_SetsName(t *testing.T) {
	p, err := DCGMExtractorFactory("my-dcgm", nil, nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := p.TypedName().Type; got != attrgpu.DCGMExtractorType {
		t.Errorf("Type = %q, want %q", got, attrgpu.DCGMExtractorType)
	}
	if got := p.TypedName().Name; got != "my-dcgm" {
		t.Errorf("Name = %q, want %q", got, "my-dcgm")
	}
}

func TestProduces_DeclaresGPUUtilization(t *testing.T) {
	ext := NewDCGMExtractor()
	produced := ext.Produces()
	val, ok := produced[attrgpu.GPUUtilizationDataKey]
	if !ok {
		t.Error("Produces must declare GPUUtilizationDataKey")
	}
	if _, isScalar := val.(attrmetrics.ScalarMetricValue); !isScalar {
		t.Errorf("Produces value type = %T, want ScalarMetricValue", val)
	}
}

// TestAttributeKeyContract verifies that the attribute key string stored by
// the extractor matches the value that generic endpoint-attribute-filter and
// endpoint-attribute-scorer expect in their YAML config. A mismatch means
// the filter/scorer silently skip all endpoints (attribute not found).
func TestAttributeKeyContract(t *testing.T) {
	want := fwkplugin.NewDataKey("GPUUtilization", attrgpu.DCGMExtractorType)
	if got := attrgpu.GPUUtilizationDataKey; got != want {
		t.Errorf("GPUUtilizationDataKey = %s, want %s (must match the attribute/producer YAML config)", got, want)
	}
}
