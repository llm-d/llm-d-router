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
	"fmt"
	"testing"

	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/require"
	ctrlmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	eppmetrics "github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const vllmServedModelExposition = `# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="fake-model"} 0
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="fake-model"} 0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="fake-model"} 0
# TYPE vllm:cache_config_info gauge
vllm:cache_config_info{engine="0",model_name="fake-model",block_size="16",num_gpu_blocks="1024"} 1
`

// A model server reports its served model on its metrics. The extractor pins
// that name so a flood of request-body names cannot fold the served model to
// other and hide its queue and running series.
func TestExtractorPinsServedModelName(t *testing.T) {
	eppmetrics.Register()
	eppmetrics.Reset()
	t.Cleanup(eppmetrics.Reset)

	const servedModel = "fake-model"
	_, err := scrapeText(t, "vllm", vllmServedModelExposition, nil)
	require.NoError(t, err)

	for i := 0; ; i++ {
		if eppmetrics.BoundModelName(fmt.Sprintf("junk-%d", i)) == metricsutil.OverflowValue {
			break
		}
	}

	queue := eppmetrics.TrackFlowControlQueue("default-flow", "0", "pool", servedModel, servedModel, 16)
	t.Cleanup(queue.Stop)
	running := eppmetrics.TrackRunningRequest(servedModel, servedModel, reqcommon.APISurfaceUnknown, "default-flow", "0")
	require.NotNil(t, running)
	t.Cleanup(running.Dec)

	families, err := ctrlmetrics.Registry.Gather()
	require.NoError(t, err)
	require.Equal(t, 1.0, gaugeValue(t, families, "llm_d_epp_flow_control_queue_size", servedModel))
	require.Equal(t, 1.0, gaugeValue(t, families, "llm_d_epp_request_running", servedModel))
}

func gaugeValue(t *testing.T, families []*dto.MetricFamily, familyName, modelName string) float64 {
	t.Helper()
	for _, family := range families {
		if family.GetName() != familyName {
			continue
		}
		for _, metric := range family.GetMetric() {
			if model, _ := labelValue(metric, "model_name"); model == modelName {
				return metric.GetGauge().GetValue()
			}
		}
	}
	t.Fatalf("no %s series with model_name=%q", familyName, modelName)
	return 0
}
