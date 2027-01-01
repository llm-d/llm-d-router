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

package runner

import "testing"

func TestSelfCalibratingLatencyConfigValidation(t *testing.T) {
	tests := []struct {
		name string
		yaml string
	}{
		{
			name: "minimal_slo_stack",
			yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: self-calibrating-latency
    type: self-calibrating-latency-producer
    parameters:
      defaultSLOTTFT: 2s
  - name: slo-tier
    type: slo-headroom-tier-filter
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
  - name: lat-scorer
    type: latency-scorer
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
      tpotWeight: 0
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: slo-tier
      - pluginRef: lat-scorer
        weight: 1
`,
		},
		{
			name: "sglang_zmq_push_example",
			yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: sglang-load-push
    type: load-snapshot-source
    parameters:
      socketPort: 5561
      stalenessTTL: 3s
      podLabelSelector: llm-d.ai/engine-type=sglang
  - name: metrics-source
    type: metrics-data-source
  - name: metrics-extractor
    type: core-metrics-extractor
    parameters:
      defaultEngine: sglang
  - name: self-calibrating-latency
    type: self-calibrating-latency-producer
    parameters:
      loadSnapshotProducerName: sglang-load-push
      defaultSLOTTFT: 2s
  - name: slo-tier
    type: slo-headroom-tier-filter
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
  - name: lat-scorer
    type: latency-scorer
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
      tpotWeight: 0
dataLayer:
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: slo-tier
      - pluginRef: lat-scorer
        weight: 1
`,
		},
		{
			name: "sglang_v1_loads_example",
			yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: metrics-source
    type: metrics-data-source
    parameters:
      path: "/v1/loads?format=prometheus&include=core,disagg"
  - name: metrics-extractor
    type: core-metrics-extractor
    parameters:
      defaultEngine: sglang
      engineConfigs:
        - name: sglang
          queuedRequestsSpec: "sglang_num_waiting_reqs"
          runningRequestsSpec: "sglang_num_running_reqs"
          kvUsageSpec: "sglang_token_usage"
          rankLabelName: "dp_rank"
          customMetrics:
            - attributeKey: prefill_waiting_uncached_tokens
              metricSpec: sglang_num_waiting_uncached_tokens
              aggregation: sum
              optional: true
            - attributeKey: prefill_unreceived_uncached_tokens
              metricSpec: sglang_num_unreceived_uncached_tokens
              aggregation: sum
              optional: true
            - attributeKey: prefill_uncached_tokens_total
              metricSpec: sglang_total_prefill_uncached_tokens
              aggregation: sum
              optional: true
            - attributeKey: prefill_busy_us_total
              metricSpec: sglang_total_prefill_busy_us
              aggregation: sum
              optional: true
            - attributeKey: sglang_prefill_bootstrap_queue_reqs
              metricSpec: sglang_disagg_prefill_bootstrap_queue_reqs
              aggregation: sum
              optional: true
  - name: self-calibrating-latency
    type: self-calibrating-latency-producer
    parameters:
      defaultSLOTTFT: 2s
  - name: slo-tier
    type: slo-headroom-tier-filter
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
  - name: lat-scorer
    type: latency-scorer
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
      tpotWeight: 0
dataLayer:
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: slo-tier
      - pluginRef: lat-scorer
        weight: 1
`,
		},
		{
			name: "vllm_metrics_with_inflight_example",
			yaml: `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
  - name: metrics-source
    type: metrics-data-source
  - name: metrics-extractor
    type: core-metrics-extractor
    parameters:
      defaultEngine: vllm
      engineConfigs:
        - name: vllm
          queuedRequestsSpec: "vllm:num_requests_waiting"
          deferredRequestsSpec: 'vllm:num_requests_kv_fetch_by_stage{stage="in_progress"}'
          runningRequestsSpec: "vllm:num_requests_running"
          kvUsageSpec: "vllm:kv_cache_usage_perc"
          cacheInfoSpec: "vllm:cache_config_info"
          rankLabelName: "engine"
          customMetrics:
            - attributeKey: prefill_prompt_tokens_total
              metricSpec: vllm:prompt_tokens_total
              aggregation: sum
              optional: true
            - attributeKey: prefill_cached_prompt_tokens_total
              metricSpec: vllm:prompt_tokens_cached_total
              aggregation: sum
              optional: true
            - attributeKey: prefill_completed_requests_total
              metricSpec: vllm:time_to_first_token_seconds_count
              aggregation: sum
              optional: true
  - name: inflight-load-producer
    type: inflight-load-producer
  - name: self-calibrating-latency
    type: self-calibrating-latency-producer
    parameters:
      inFlightBlindWindowWeight: 1.0
      defaultSLOTTFT: 2s
  - name: slo-tier
    type: slo-headroom-tier-filter
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
  - name: lat-scorer
    type: latency-scorer
    parameters:
      latencyPredictionInfoProducerName: self-calibrating-latency
      tpotWeight: 0
dataLayer:
  sources:
    - pluginRef: metrics-source
      extractors:
        - pluginRef: metrics-extractor
schedulingProfiles:
  - name: default
    plugins:
      - pluginRef: slo-tier
      - pluginRef: lat-scorer
        weight: 1
`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			validateConfigText(t, tc.yaml)
		})
	}
}
