/*
Copyright 2027 The llm-d Authors.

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

package semconv

import (
	"os"
	"testing"

	"github.com/stretchr/testify/require"
	"sigs.k8s.io/yaml"
)

type capacityGroup struct {
	ID, Type, Brief, Instrument, Unit, Stability string
	MetricName                                   string `json:"metric_name"`
	Annotations                                  map[string]string
	Attributes                                   []struct {
		ID, Type, Brief, Stability string
		Requirement                string `json:"requirement_level"`
		Examples                   []string
		Annotations                map[string]string
	}
}

func TestFlowControlCapacityContract(t *testing.T) {
	data, err := os.ReadFile("registry/flowcontrol-capacity.yaml")
	require.NoError(t, err)
	var registry struct{ Groups []capacityGroup }
	require.NoError(t, yaml.UnmarshalStrict(data, &registry))
	var metrics, headers []string
	ids := map[string]bool{}
	for _, group := range registry.Groups {
		checkCapacityID(t, ids, group.ID)
		if group.Type == "metric" {
			checkCapacityMetric(t, group)
			metrics = append(metrics, group.MetricName)
		} else {
			headers = append(headers, capacityHeaders(t, ids, group)...)
		}
	}
	require.ElementsMatch(t, []string{
		"llm_d_epp_flow_control_pool_saturation", "llm_d_epp_flow_control_queue_size", "llm_d_epp_per_endpoint_queue_size",
		"llm_d_epp_ready_endpoints", "llm_d_epp_ready_endpoints_by_role", "llm_d_epp_average_queue_size", "llm_d_epp_average_running_requests",
	}, metrics)
	require.ElementsMatch(t, []string{
		"x-llm-d-flow-queue-duration-ms", "x-llm-d-flow-saturation-stage", "x-llm-d-request-dropped-reason",
		"retry-after", "x-llm-d-async-queue-wait-ms",
	}, headers)
}

func checkCapacityID(t *testing.T, ids map[string]bool, id string) {
	t.Helper()
	require.NotEmpty(t, id)
	require.False(t, ids[id], "duplicate id %q", id)
	ids[id] = true
}

func checkCapacityMetric(t *testing.T, group capacityGroup) {
	t.Helper()
	require.Equal(t, "gauge", group.Instrument)
	require.NotEmpty(t, group.Unit)
	labels := map[string][]string{}
	for _, label := range group.Attributes {
		require.NotEmpty(t, label.ID)
		require.NotContains(t, labels, label.ID)
		require.Equal(t, "required", label.Requirement)
		labels[label.ID] = label.Examples
	}
	if group.MetricName == "llm_d_epp_ready_endpoints_by_role" {
		require.Len(t, labels, 2)
		require.Contains(t, labels, "name")
		require.ElementsMatch(t, []string{"prefill", "decode", "both", "unknown"}, labels["role"])
	}
}

func capacityHeaders(t *testing.T, ids map[string]bool, group capacityGroup) []string {
	t.Helper()
	require.Equal(t, "attribute_group", group.Type)
	require.Equal(t, "llm-d.ai/v1", group.Annotations["version"])
	headers := make([]string, 0, len(group.Attributes))
	for _, field := range group.Attributes {
		checkCapacityID(t, ids, field.ID)
		name := field.Annotations["http.name"]
		headers = append(headers, name)
		if name == "x-llm-d-request-dropped-reason" {
			require.Equal(t, "response_header_or_trailer", field.Annotations["http.carrier"])
			require.ElementsMatch(t, []string{"evicted", "evicted-queue-pressure", "evicted-priority"}, field.Examples)
		}
	}
	return headers
}
