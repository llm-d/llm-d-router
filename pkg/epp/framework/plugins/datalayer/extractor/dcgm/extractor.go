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
	"encoding/json"
	"fmt"
	"math"

	dto "github.com/prometheus/client_model/go"

	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	attrgpu "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/gpu"
	attrmetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/attribute/metrics"
	sourcemetrics "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/datalayer/source/metrics"
)

const (
	gpuUtilMetricName  = "DCGM_FI_DEV_GPU_UTIL"
	podLabelName       = "pod"
	namespaceLabelName = "namespace"
)

var _ fwkplugin.ProducerPlugin = &Extractor{}

var _ fwkdl.PollingExtractor[sourcemetrics.PrometheusMetricMap] = &Extractor{}

var _ sourcemetrics.FamilyReader = &Extractor{}

// Extractor reads DCGM Exporter metrics and stores aggregated GPU
// utilization in the endpoint's AttributeMap.
type Extractor struct {
	typedName fwkplugin.TypedName
	dk        fwkplugin.DataKey
	slot      *fwkdl.Slot[attrmetrics.ScalarMetricValue]
}

// NewDCGMExtractor returns a new DCGM metrics extractor.
func NewDCGMExtractor() *Extractor {
	dk := attrgpu.GPUUtilizationDataKey
	return &Extractor{
		typedName: fwkplugin.TypedName{
			Type: attrgpu.DCGMExtractorType,
			Name: attrgpu.DCGMExtractorType,
		},
		dk:   dk,
		slot: fwkdl.NewSlot[attrmetrics.ScalarMetricValue](dk),
	}
}

func (e *Extractor) TypedName() fwkplugin.TypedName {
	return e.typedName
}

// DCGMExtractorFactory instantiates a dcgm-extractor plugin from configuration.
func DCGMExtractorFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	ext := NewDCGMExtractor()
	ext.typedName.Name = name
	return ext, nil
}

// MetricFamilies declares the metric family used for GPU utilization.
func (e *Extractor) MetricFamilies() []string {
	return []string{gpuUtilMetricName}
}

// Extract parses DCGM_FI_DEV_GPU_UTIL from the Prometheus families,
// keeps samples for this endpoint's pod (when the pod and namespace labels are present),
// aggregates across matching GPUs (max), normalizes to [0.0, 1.0], and
// stores the result in the endpoint's AttributeMap.
func (e *Extractor) Extract(_ context.Context, in fwkdl.PollInput[sourcemetrics.PrometheusMetricMap]) error {
	family, ok := in.Payload[gpuUtilMetricName]
	if !ok {
		return fmt.Errorf("metric %q not found in DCGM response", gpuUtilMetricName)
	}

	podName, podNamespace := "", ""
	if meta := in.Endpoint.GetMetadata(); meta != nil {
		podName, podNamespace = meta.Name, meta.ID.Namespace
	}

	maxUtil := 0.0
	found := false
	for _, m := range family.GetMetric() {
		if !sampleBelongsToPod(m, podName, podNamespace) {
			continue
		}
		val, err := gaugeValue(m)
		if err != nil {
			return err
		}
		if math.IsNaN(val) || math.IsInf(val, 0) {
			return fmt.Errorf("non-finite metric value %v for %q", val, gpuUtilMetricName)
		}
		if val > maxUtil {
			maxUtil = val
		}
		found = true
	}
	if !found {
		return fmt.Errorf("metric %q present but has no samples for pod %q", gpuUtilMetricName, podName)
	}

	normalized := attrmetrics.ScalarMetricValue(maxUtil / 100.0)
	e.slot.Put(in.Endpoint.GetAttributes(), normalized)
	return nil
}

// Produces declares the data key this extractor publishes.
func (e *Extractor) Produces() map[fwkplugin.DataKey]any {
	return map[fwkplugin.DataKey]any{e.dk: attrmetrics.ScalarMetricValue(0)}
}

// sampleBelongsToPod reports whether m should contribute to this endpoint's
// utilization. When podName is empty, or the sample has no pod label, the
// sample is kept (sidecar / single-tenant payloads). When both are set, only
// matching samples are kept (DaemonSet multi-pod payloads), and a sample's
// namespace label, when present, must also match, since pod names repeat
// across namespaces on one node.
func sampleBelongsToPod(m *dto.Metric, podName, podNamespace string) bool {
	if podName == "" {
		return true
	}
	samplePod, ok := labelValue(m, podLabelName)
	if !ok {
		return true
	}
	if samplePod != podName {
		return false
	}
	sampleNamespace, ok := labelValue(m, namespaceLabelName)
	return !ok || podNamespace == "" || sampleNamespace == podNamespace
}

func labelValue(m *dto.Metric, name string) (string, bool) {
	for _, l := range m.GetLabel() {
		if l.GetName() == name {
			return l.GetValue(), true
		}
	}
	return "", false
}

func gaugeValue(m *dto.Metric) (float64, error) {
	if g := m.GetGauge(); g != nil {
		return g.GetValue(), nil
	}
	return 0, fmt.Errorf("expected gauge metric for %s", gpuUtilMetricName)
}
