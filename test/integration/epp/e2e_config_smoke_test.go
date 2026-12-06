/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0
*/

package epp

import (
	"testing"

	eppharness "github.com/llm-d/llm-d-router/test/framework/epp/harness"
)

// e2eConfigsForSmoke mirrors the YAML strings in test/e2e/configs_test.go so
// the hermetic harness validates that the e2e fixtures actually parse +
// instantiate plugins. Required because the real e2e suite only runs in CI
// with a kind cluster, and an EPP-startup parse error there manifests as an
// opaque pod CrashLoopBackOff + Ginkgo timeout (#1134 review feedback). This
// keeps the same orphan-field-mismatch loop short.
//
// When the fixtures in test/e2e/configs_test.go are updated, mirror them here.
var e2eConfigsForSmoke = map[string]string{
	"simpleConfig": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
  parameters:
    maxPrefixTokensToMatch: 16384
    lruCapacityPerServer: 256
- type: prefix-cache-scorer
- type: decode-filter
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
`,
	"pdConfig": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
  parameters:
    blockSizeTokens: 16
    maxPrefixTokensToMatch: 16384
    lruCapacityPerServer: 256
- type: prefix-cache-scorer
- type: prefill-filter
- type: decode-filter
- type: max-score-picker
- type: prefix-based-pd-decider
  parameters:
    nonCachedTokens: 16
- type: disagg-profile-handler
  parameters:
    deciders:
      prefill: prefix-based-pd-decider
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
`,
	"pdTopologyConfig": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
  parameters:
    maxPrefixTokensToMatch: 16384
    lruCapacityPerServer: 31250
- type: prefix-cache-scorer
- type: queue-scorer
- type: prefill-filter
- type: decode-filter
- type: max-score-picker
- type: topology-extractor
- type: topology-affinity-filter
- type: topology-affinity-scorer
- type: disagg-profile-handler
  parameters:
    deciders:
      prefill: prefix-based-pd-decider
- type: prefix-based-pd-decider
  parameters:
    nonCachedTokens: 16
schedulingProfiles:
- name: prefill
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: topology-affinity-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
  - pluginRef: queue-scorer
    weight: 1
  - pluginRef: topology-affinity-scorer
    weight: 1
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
  - pluginRef: queue-scorer
    weight: 1
`,
	"coordinatorPrefillTopologyConfig": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: prefill-filter
- type: max-score-picker
- type: topology-extractor
- type: topology-stamp-handler
  parameters:
    profileName: default
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: max-score-picker
`,
	"coordinatorDecodeTopologyConfig": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: decode-filter
- type: max-score-picker
- type: topology-extractor
- type: topology-affinity-filter
  parameters:
    peerTopologyHeader: x-llm-d-peer-topology
- type: topology-affinity-scorer
  parameters:
    peerTopologyHeader: x-llm-d-peer-topology
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: decode-filter
  - pluginRef: topology-affinity-filter
  - pluginRef: max-score-picker
  - pluginRef: topology-affinity-scorer
    weight: 1
`,
	"epdConfig": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: encode-filter
- type: prefill-filter
- type: decode-filter
- type: approx-prefix-cache-producer
  parameters:
    blockSizeTokens: 16
    maxPrefixTokensToMatch: 16384
    lruCapacityPerServer: 256
- type: prefix-cache-scorer
- type: max-score-picker
- type: always-disagg-multimodal-decider
- type: prefix-based-pd-decider
  parameters:
    nonCachedTokens: 16
- type: disagg-profile-handler
  parameters:
    deciders:
      encode: always-disagg-multimodal-decider
      prefill: prefix-based-pd-decider
schedulingProfiles:
- name: encode
  plugins:
  - pluginRef: encode-filter
- name: prefill
  plugins:
  - pluginRef: prefill-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
`,
	// Regression test for #1471: a precise-prefix-cache-producer paired with
	// an explicit vllm-backed token-producer must load cleanly through the full
	// runner path, which is where ValidateAndOrderDataDependencies runs Level-2
	// attribute validation (after auto-defaults, order-independent). The mirror
	// case (no token-producer or estimate-backed) is covered by the unit test
	// TestTokenProducerDependencyValidation in the preciseprefixcache producer package.
	"preciseConfigWithVLLMTokenProducer": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
  parameters:
    modelName: test-model
    vllm:
      url: http://localhost:9999
- type: precise-prefix-cache-producer
- type: prefix-cache-scorer
  parameters:
    prefixMatchInfoProducerName: precise-prefix-cache-producer
- type: decode-filter
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
`,
	// Regression test for #3982: a token-only pool can pair
	// precise-prefix-cache-producer with a passthrough token-producer without
	// configuring an unused HTTP render endpoint.
	"preciseConfigWithPassthroughTokenProducer": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
  parameters:
    backend: passthrough
- type: precise-prefix-cache-producer
- type: prefix-cache-scorer
  parameters:
    prefixMatchInfoProducerName: precise-prefix-cache-producer
- type: decode-filter
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
`,
	// kvConfig in test/e2e/configs_test.go: KV events in pull mode, with the
	// producer wired as the endpoint-notification-source extractor that
	// subscribes to each endpoint's socket.
	"kvConfig": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: token-producer
  parameters:
    modelName: Qwen/Qwen2.5-1.5B-Instruct
    vllm:
      url: http://localhost:9999
- type: endpoint-notification-source
- type: precise-prefix-cache-producer
  parameters:
    tokenProcessorConfig:
      blockSizeTokens: 16
      hashSeed: "42"
    kvEventsConfig:
      podDiscoveryConfig:
        socketPort: 5557
    indexerConfig:
      kvBlockIndexConfig:
        enableMetrics: false
- type: prefix-cache-scorer
  parameters:
    prefixMatchInfoProducerName: precise-prefix-cache-producer
- type: decode-filter
- type: max-score-picker
- type: disagg-profile-handler
dataLayer:
  sources:
  - pluginRef: endpoint-notification-source
    extractors:
    - pluginRef: precise-prefix-cache-producer
schedulingProfiles:
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 10
`,
	"decodeOnlyConfig": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: approx-prefix-cache-producer
  parameters:
    maxPrefixTokensToMatch: 16384
    lruCapacityPerServer: 256
- type: prefix-cache-scorer
- type: encode-filter
- type: prefill-filter
- type: decode-filter
- type: max-score-picker
- type: disagg-profile-handler
schedulingProfiles:
- name: decode
  plugins:
  - pluginRef: decode-filter
  - pluginRef: max-score-picker
  - pluginRef: prefix-cache-scorer
    weight: 2
`,
	"gpuUtilConfig": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: dcgm-data-source
  name: dcgm-source
  parameters:
    port: 9400
- type: dcgm-extractor
  name: dcgm-extractor
- type: endpoint-attribute-filter
  name: gpu-utilization-filter
  parameters:
    attribute: "GPUUtilization"
    producer: "dcgm-extractor"
    onMissing: "Pass"
    fallbackOnEmpty: true
    algorithm:
      type: "threshold"
      threshold:
        operator: "LessThanOrEqual"
        value: 0.90
- type: endpoint-attribute-scorer
  name: gpu-utilization-scorer
  parameters:
    attributeKey: "GPUUtilization"
    producer: "dcgm-extractor"
    algorithm:
      type: "linear_lower_is_better"
      normalization:
        fixedRange:
          min: 0.0
          max: 1.0
- type: kv-cache-utilization-scorer
- type: max-score-picker
- type: single-profile-handler
- type: decode-filter
dataLayer:
  sources:
  - pluginRef: dcgm-source
    extractors:
    - pluginRef: dcgm-extractor
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: decode-filter
  - pluginRef: gpu-utilization-filter
  - pluginRef: gpu-utilization-scorer
    weight: 2.0
  - pluginRef: kv-cache-utilization-scorer
    weight: 1.0
  - pluginRef: max-score-picker
`,
	"endpointAttributeBuiltinMetricsConfig": `apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: endpoint-attribute-filter
  name: running-requests-filter
  parameters:
    attribute: RunningRequestsSize
    onMissing: Pass
    algorithm:
      type: threshold
      threshold:
        operator: LessThan
        value: 64
- type: endpoint-attribute-scorer
  name: ea-queue-scorer
  parameters:
    attributeKey: WaitingQueueSize
    algorithm:
      type: linear_lower_is_better
      normalization:
        adaptiveRange: {}
- type: endpoint-attribute-scorer
  name: ea-kv-cache-scorer
  parameters:
    attributeKey: KVCacheUsagePercent
    algorithm:
      type: linear_lower_is_better
      normalization:
        fixedRange:
          min: 0.0
          max: 1.0
- type: queue-scorer
- type: running-requests-size-scorer
- type: kv-cache-utilization-scorer
- type: max-score-picker
- type: single-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: running-requests-filter
  - pluginRef: ea-queue-scorer
    weight: 2
  - pluginRef: ea-kv-cache-scorer
    weight: 2
  - pluginRef: queue-scorer
    weight: 1
  - pluginRef: running-requests-size-scorer
    weight: 1
  - pluginRef: kv-cache-utilization-scorer
    weight: 1
  - pluginRef: max-score-picker
`,
}

func TestE2EConfigs_StartupParseSmoke(t *testing.T) {
	for name, yaml := range e2eConfigsForSmoke {
		t.Run(name, func(t *testing.T) {
			// eppharness.NewTestHarness fails the test if config-parse / plugin-init
			// errors — exactly what we want to catch before pushing.
			_ = eppharness.NewTestHarness(t.Context(), t, eppharness.WithConfigText(yaml))
		})
	}
}
