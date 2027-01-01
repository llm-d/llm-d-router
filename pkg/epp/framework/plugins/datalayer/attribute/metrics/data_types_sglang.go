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

// Attribute keys for SGLang-specific scalar metrics extracted as optional
// custom metrics by the built-in SGLang engine mapping.
const (
	// SGLangDecodePreallocQueueReqsKey holds the number of decode requests
	// waiting for KV-cache preallocation in SGLang disaggregated serving.
	SGLangDecodePreallocQueueReqsKey = "sglang_decode_prealloc_queue_reqs"

	// SGLangPrefillBootstrapQueueReqsKey holds the number of prefill requests
	// waiting in the bootstrap handshake queue in SGLang disaggregated serving.
	SGLangPrefillBootstrapQueueReqsKey = "sglang_prefill_bootstrap_queue_reqs"

	// SGLangPrefillInflightQueueReqsKey holds the number of prefill requests
	// with KV-cache transfer in flight in SGLang disaggregated serving.
	SGLangPrefillInflightQueueReqsKey = "sglang_prefill_inflight_queue_reqs"
)

var (
	// SGLangDecodePreallocQueueReqsDataKey reads the summed decode prealloc queue
	// count extracted for an SGLang disaggregated decode endpoint.
	SGLangDecodePreallocQueueReqsDataKey = ScalarMetricDataKey(SGLangDecodePreallocQueueReqsKey)

	// SGLangPrefillBootstrapQueueReqsDataKey reads the summed prefill bootstrap
	// queue count extracted for an SGLang disaggregated prefill endpoint.
	SGLangPrefillBootstrapQueueReqsDataKey = ScalarMetricDataKey(SGLangPrefillBootstrapQueueReqsKey)

	// SGLangPrefillInflightQueueReqsDataKey reads the summed prefill inflight
	// queue count extracted for an SGLang disaggregated prefill endpoint.
	SGLangPrefillInflightQueueReqsDataKey = ScalarMetricDataKey(SGLangPrefillInflightQueueReqsKey)
)
