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

package loader

// --- Valid Configurations ---

// successConfigText represents a fully populated, valid configuration.
// It uses a mix of explicit names and type-derived names.
const successConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-plugin
  parameters:
    threshold: 10
- name: profileHandler
  type: test-profile-handler
- type: test-scorer
  parameters:
    blockSize: 32
- name: testPicker
  type: test-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: test1
  - pluginRef: test-scorer
    weight: 50
  - pluginRef: testPicker
featureGates:
- test-feature-gate
- flowControl
flowControl:
  saturationDetector:
    pluginRef: utilization-detector
`

// pluginsInOrderText represents a valid config with a plugin that is dependent
// on another plugin. In this case the dependency is before the dependent plugin
const pluginsInOrderText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-plugin
- type: test-with-dependencies
  parameters:
    dependency: test1
`

// pluginsOutOfOrderText represents a valid config with a plugin that is dependent
// on another plugin. In this case the dependent plugin is before the dependency
const pluginsOutOfOrderText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: test-with-dependencies
  parameters:
    dependency: test1
- name: test1
  type: test-plugin
`

// maxSaturationDetectorSortsBeforeChildrenText represents a valid config with a composite
// saturation detector whose name sorts before the names of the detectors it references
const maxSaturationDetectorSortsBeforeChildrenText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: decode-concurrency
  type: utilization-detector
- name: prefill-queue
  type: utilization-detector
- name: admission-split
  type: max-saturation-detector
  parameters:
    detectors: [decode-concurrency, prefill-queue]
`

// cacheAwareAdmitterBeforeDetectorText lists the prefix-cache-aware admitter before the detector it
// references; the loader must instantiate the detector first.
const cacheAwareAdmitterBeforeDetectorText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: shed
  type: prefix-cache-aware-admitter
  parameters:
    saturationDetectorRef: pool-concurrency
    shedThreshold: 0.8
    minHitRatio: 0.6
- name: pool-concurrency
  type: concurrency-detector
  parameters:
    concurrencyMode: hybrid
    maxConcurrency: 4
    maxTokenConcurrency: 1000
`

// cacheAwareAdmitterMissingDetectorText references a detector that is not configured.
const cacheAwareAdmitterMissingDetectorText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: shed
  type: prefix-cache-aware-admitter
  parameters:
    saturationDetectorRef: nowhere
    shedThreshold: 0.8
    minHitRatio: 0.6
`

// maxSaturationDetectorStageScopedText represents a valid config with a composite saturation
// detector whose children are restricted to pipeline stages
const maxSaturationDetectorStageScopedText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: decode-concurrency
  type: utilization-detector
- name: prefill-queue
  type: utilization-detector
- name: admission-split
  type: max-saturation-detector
  parameters:
    detectors: [decode-concurrency, prefill-queue]
    stages:
      decode-concurrency: [decode]
      prefill-queue: [prefill]
`

// pluginsRefedByPointerText represents a valid config with a plugin that is dependent
// on another plugin. In this case the dependent plugin is before the dependency and is
// referenced via a pointer
const pluginsRefedByPointerText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: test-with-dependencies
  parameters:
    dependency: test1
    pointedTo:  test2
- name: test1
  type: test-plugin
- name: test2
  type: test-scorer
`

// pluginsRefedByPointerText represents a valid config with a plugin that is dependent
// on another plugin. In this case the dependent plugin is before the dependency and is
// referenced via a pointer
const pluginsRefedInNestedingText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: test-with-nested-dependencies
  parameters:
    nested:
      dependency: test1
    pointedTo:  test2
    nestedPtr:
      dependency: test2
    extras:
    - test4
    - test3
- name: test1
  type: test-plugin
- name: test2
  type: test-scorer
- name: test3
  type: test-source
- name: test4
  type: test-extractor
`

// successNoProfilesText represents a valid config with plugins but no profiles.
// The loader should apply the system default profile automatically.
const successNoProfilesText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-plugin
  parameters:
    threshold: 10
featureGates:
- test-feature-gate=false
`

// successCrossReplicaAndPolicyKeysText pins the v1 JSON names of the fields it sets.
const successCrossReplicaAndPolicyKeysText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
dataLayer:
  crossReplica:
    syncerPluginRef: syncer
    syncInterval: 500ms
    publishTimeout: 2s
flowControl:
  maxRequests: 100
  bandSelectionPolicyPluginRef: band-selector
  usageLimitPolicyPluginRef: usage-limit
  priorityBands:
  - {priority: 1, maxBytes: 1Ki, maxRequests: 10}
requestHandler:
  propagatePriority: true
`

// successSchedulerConfigText represents a complex scheduler setup.
const successSchedulerConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: testScorer
  type: test-scorer
  parameters:
    blockSize: 32
- name: maxScorePicker
  type: max-score-picker
- name: profileHandler
  type: single-profile-handler
- name: testSource
  type: test-source
- name: testExtractor
  type: test-extractor
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: testScorer
    weight: 50
  - pluginRef: maxScorePicker
dataLayer:
  sources:
  - pluginRef: testSource
    extractors:
    - pluginRef: testExtractor
featureGates:
- test-feature-gate
- flowControl
`

// successWithNoWeightText tests that scorers receive the default weight if unspecified.
const successWithNoWeightText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: single-profile-handler
- name: testScorer
  type: test-scorer
  parameters:
    blockSize: 32
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: testScorer
`

// successWithNoProfileHandlersText tests that a default profile handler is injected.
const successWithNoProfileHandlersText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
`

// successPickerBeforeScorerText tests the regression case where a Picker appears before a Scorer (without weight) in
// the plugin list.
const successPickerBeforeScorerText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: single-profile-handler
- type: test-picker
- type: test-scorer
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: test-picker
  - pluginRef: test-scorer
`

// successFlowControlConfigText tests that Flow Control configuration is correctly loaded.
const successFlowControlConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
featureGates:
- flowControl
flowControl:
  maxBytes: "1024"
  defaultRequestTTL: 1m
  noEndpointRequestTTL: 5m
`

// successFlowControlInheritedTTLText covers a config that names only defaultRequestTTL: the no-endpoint budget follows
// it, so disabling the TTL is not silently narrowed to the regime where the pool has endpoints.
const successFlowControlInheritedTTLText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
featureGates:
- flowControl
flowControl:
  defaultRequestTTL: 0s
`

const successflowControlConfigDisabledText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
featureGates: ["flowControl=false"] # Explicit opt-out.
flowControl:
  maxBytes: "1024"
`

// successFlowControlConfigNoGatesText carries flowControl settings with no featureGates stanza, so
// the section is ignored under the gate's disabled default.
const successFlowControlConfigNoGatesText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
flowControl:
  maxBytes: "1024"
`

// successFlowControlDisabledNoSectionText is the plain legacy-path config: an explicit opt-out with
// nothing for the loader to report as ignored.
const successFlowControlDisabledNoSectionText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
featureGates: ["flowControl=false"]
`

// successFlowControlDisabledSaturationDetectorText pairs an explicit opt-out with a saturation
// detector, which the legacy admission path honors and so must not be reported as ignored.
const successFlowControlDisabledSaturationDetectorText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
featureGates: ["flowControl=false"]
flowControl:
  saturationDetector:
    pluginRef: utilization-detector
`

// successComplexFlowControlConfigText tests that Flow Control configuration with custom plugins is correctly loaded.
const successComplexFlowControlConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- name: customFCFS
  type: fcfs-ordering-policy
- name: customFairness
  type: global-strict-fairness-policy
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
featureGates:
- flowControl
flowControl:
  defaultRequestTTL: 1m
  priorityBands:
  - priority: 100
    defaultRequestTTL: 5m
    orderingPolicyRef: customFCFS
    fairnessPolicyRef: customFairness
  - priority: -1
    defaultRequestTTL: 0s
`

// successParserConfigText tests that configuration with parser plugin is correctly loaded.
const successParserConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- type: openai-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: openai-parser
`

// successWithNoParserConfigText tests that a default openaiParser is injected when no parser is configured.
const successWithNoParserConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
`

// successParserWithNameConfigText tests that configuration with parser plugin with custom name is correctly loaded.
const successParserWithNameConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- name: openaiParser
  type: openai-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: openaiParser
`

// successMultipleParsersConfigText tests that multiple parser plugins are correctly loaded.
const successMultipleParsersConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- type: openai-parser
- name: secondParser
  type: anthropic-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: openai-parser
  - pluginRef: secondParser
`

// successExplicitPassthroughConfigText configures a fallback explicitly under a
// custom name, alongside a claimed-path parser.
//
// #nosec G101 -- identifier contains "Passthrough", not a credential
const successExplicitPassthroughConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- type: openai-parser
- name: myFallback
  type: passthrough-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: openai-parser
  - pluginRef: myFallback
`

// successDataLayerAutoDefaultText has the datalayer enabled without data config.
// The loader should auto-populate default datalayer plugins.
// successDataLayerAutoDefaultText has NO featureGates — datalayer is enabled by default.
const successDataLayerAutoDefaultText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
`

// successDataLayerNoSourcesText has an explicit empty dataLayer section with no sources.
// The loader should additively inject the default metrics source because InjectDefaults is unset (default: true).
const successDataLayerNoSourcesText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
dataLayer: {}
`

// successDataLayerOptOutText has dataLayer with injectDefaults: false, disabling automatic injection.
const successDataLayerOptOutText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
dataLayer:
  injectDefaults: false
`

// successDataLayerExplicitConfigText has the datalayer enabled with an explicit non-metrics source.
// The loader should inject the default metrics source in addition to the user's source (additive).
const successDataLayerExplicitConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- name: testSource
  type: test-source
- name: testExtractor
  type: test-extractor
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
dataLayer:
  sources:
  - pluginRef: testSource
    extractors:
    - pluginRef: testExtractor
`

// --- Invalid Configurations (Syntax/Structure) ---

// errorRemovedGroupText is successConfigText under apiVersion
// inference.networking.x-k8s.io/v1alpha1, which the scheme does not register.
// Its apiVersion alone makes it unloadable.
const errorRemovedGroupText = `
apiVersion: inference.networking.x-k8s.io/v1alpha1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-plugin
  parameters:
    threshold: 10
- name: profileHandler
  type: test-profile-handler
- type: test-scorer
  parameters:
    blockSize: 32
- name: testPicker
  type: test-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: test1
  - pluginRef: test-scorer
    weight: 50
  - pluginRef: testPicker
featureGates:
- test-feature-gate
- flowControl
flowControl:
  saturationDetector:
    pluginRef: utilization-detector
`

// errorRemovedV1alpha1Text is successConfigText under apiVersion
// llm-d.ai/v1alpha1, which the scheme does not register.
// Its apiVersion alone makes it unloadable.
const errorRemovedV1alpha1Text = `
apiVersion: llm-d.ai/v1alpha1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-plugin
  parameters:
    threshold: 10
- name: profileHandler
  type: test-profile-handler
- type: test-scorer
  parameters:
    blockSize: 32
- name: testPicker
  type: test-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: test1
  - pluginRef: test-scorer
    weight: 50
  - pluginRef: testPicker
featureGates:
- test-feature-gate
- flowControl
flowControl:
  saturationDetector:
    pluginRef: utilization-detector
`

// errorBadYamlText contains invalid YAML syntax.
const errorBadYamlText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- testing 1 2 3
`

// errorBadPluginReferenceText is missing the required 'type' field.
const errorBadPluginReferenceText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- parameters:
    a: 1234
`

// errorBadPluginReferencePluginText references a plugin type that does not exist in the registry.
const errorBadPluginReferencePluginText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: testx
  type: unknown-plugin-type
- name: profileHandler
  type: test-profile-handler
`

// errorBadPluginJSONText has invalid JSON in parameters (string where int expected).
const errorBadPluginJSONText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: single-profile-handler
- name: testScorer
  type: test-scorer
  parameters:
    blockSize: asdf
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: testScorer
    weight: 50
`

// errorUnknownFeatureGateText includes a feature gate not defined in the code.
const errorUnknownFeatureGateText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-plugin
  parameters:
    threshold: 10
featureGates:
- unknown-gate
`

// errorBadFeatureGateText includes a feature gate with an invalid value
const errorBadFeatureGateText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-plugin
  parameters:
    threshold: 10
featureGates:
- flowControl=qwerty
`

// --- Invalid Configurations (Logical/Architectural) ---

// errorNoProfileNameText is missing the required profile name.
const errorNoProfileNameText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-plugin
  parameters:
    threshold: 10
- name: profileHandler
  type: test-profile-handler
schedulingProfiles:
- plugins:
  - pluginRef: test1
`

// errorBadProfilePluginText is missing the required pluginRef.
const errorBadProfilePluginText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: test-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - weight: 10
`

// errorBadProfilePluginRefText references a plugin name that wasn't defined.
const errorBadProfilePluginRefText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: test-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: non-existent-plugin
`

// errorPluginReferencesUndefinedProfileText has a plugin whose parameters name a profile that wasn't defined.
const errorPluginReferencesUndefinedProfileText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profile-filter
  type: test-profile-name-filter
  parameters:
    profileName: prefill
- name: profileHandler
  type: test-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: profile-filter
`

// successPluginReferencesDefinedProfileText has a plugin whose parameters name a defined profile.
const successPluginReferencesDefinedProfileText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profile-filter
  type: test-profile-name-filter
  parameters:
    profileName: default
- name: profileHandler
  type: test-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: profile-filter
`

// successPluginOmitsProfileText has a plugin that leaves profileName unset.
const successPluginOmitsProfileText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profile-filter
  type: test-profile-name-filter
- name: profileHandler
  type: test-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: profile-filter
`

// successPluginReferencesImplicitDefaultProfileText names the profile the loader
// creates when the config defines none.
const successPluginReferencesImplicitDefaultProfileText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profile-filter
  type: test-profile-name-filter
  parameters:
    profileName: default
`

// errorDuplicatePluginText defines the same plugin name twice.
const errorDuplicatePluginText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-plugin
  parameters:
    threshold: 10
- name: test1
  type: test-plugin
  parameters:
    threshold: 20
- name: profileHandler
  type: test-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: test1
`

// errorDuplicateProfileText defines the same profile name twice.
const errorDuplicateProfileText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-plugin
  parameters:
    threshold: 10
- name: test2
  type: test-plugin
  parameters:
    threshold: 20
- name: profileHandler
  type: test-profile-handler
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: test1
- name: default
  plugins:
  - pluginRef: test2
`

// errorTwoPickersText defines multiple pickers in a single profile (invalid).
const errorTwoPickersText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: single-profile-handler
- name: maxScore
  type: max-score-picker
- name: random
  type: test-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
  - pluginRef: random
`

// errorDuplicatePluginRefInProfileText lists the same scorer twice in one profile.
const errorDuplicatePluginRefInProfileText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: single-profile-handler
- name: testScorer
  type: test-scorer
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: testScorer
    weight: 2
  - pluginRef: testScorer
    weight: 1
  - pluginRef: maxScore
`

// errorTwoProfileHandlersText defines multiple profile handlers (global singleton).
const errorTwoProfileHandlersText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: single-profile-handler
- name: secondProfileHandler
  type: single-profile-handler
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
`

// errorNoProfileHandlersText fails to define any profile handler.
const errorNoProfileHandlersText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
- name: prof2
  plugins:
  - pluginRef: maxScore
`

// errorMultiProfilesUseSingleProfileHandlerText uses SingleProfileHandler with multiple profiles.
const errorMultiProfilesUseSingleProfileHandlerText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: profileHandler
  type: single-profile-handler
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
- name: prof2
  plugins:
  - pluginRef: maxScore
`

// errorPluginsRefedInLoopText has a cycle in the plugin dependencies and should fail due to cycle detection
const errorPluginsRefedInLoopText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- type: test-with-dependencies
  parameters:
    dependency: test1
    pointedTo:  test2
- name: test1
  type: test-with-dependencies
  parameters:
    dependency: test1
- name: test2
  type: test-scorer
`

// errorBadSourceReferenceText has a bad DataSource plugin reference
const errorBadSourceReferenceText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-one
  parameters:
    threshold: 10
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: test1
dataLayer:
  sources:
  - pluginRef: test-one
featureGates:
- test-feature-gate
- flowControl
`

// errorBadExtractorReferenceText has a bad Extractor plugin reference
const errorBadExtractorReferenceText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: test1
  type: test-one
  parameters:
    threshold: 10
- type: test-source
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: test1
dataLayer:
  sources:
  - pluginRef: test-source
    extractors:
    - test-one
featureGates:
- test-feature-gate
- flowControl
`

// errorFlowControlMissingPluginText references a policy that does not exist.
const errorFlowControlMissingPluginText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
featureGates:
- flowControl
flowControl:
  priorityBands:
  - priority: 100
    orderingPolicyRef: non-existent-policy
`

// errorFlowControlWrongPluginTypeText references a plugin of the wrong type (Scorer instead of Policy).
const errorFlowControlWrongPluginTypeText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- name: testScorer
  type: test-scorer
  parameters:
    blockSize: 32
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
featureGates:
- flowControl
flowControl:
  priorityBands:
  - priority: 100
    orderingPolicyRef: testScorer # Wrong type
`

// errorParserWrongPluginTypeText references a plugin of the wrong type (Scorer instead of Parser).
const errorParserWrongPluginTypeText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- name: openaiParser
  type: openai-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: maxScore # Wrong type
`

// errorParserWrongPluginNameText references a plugin of the wrong name.
const errorParserWrongPluginNameText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- name: openaiParser
  type: openai-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
requestHandler:
  parsers:
  - pluginRef: wrongParser # Wrong name
`

// successFilterOrderConfigText defines filters and scorers in a specific order.
// Used to verify that the full YAML→config→profile pipeline preserves
// plugin declaration order.
const successFilterOrderConfigText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: filter-A
  type: test-order-filter
- name: filter-B
  type: test-order-filter
- name: filter-C
  type: test-order-filter
- name: scorer-X
  type: test-scorer
- name: scorer-Y
  type: test-scorer
- name: profileHandler
  type: single-profile-handler
- name: maxScorePicker
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: filter-A
  - pluginRef: filter-B
  - pluginRef: filter-C
  - pluginRef: scorer-X
    weight: 10
  - pluginRef: scorer-Y
    weight: 20
  - pluginRef: maxScorePicker
`

// errorRemovedTopLevelSaturationDetectorText tests that the removed top-level saturationDetector field is rejected.
const errorRemovedTopLevelSaturationDetectorText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
featureGates:
- flowControl
saturationDetector:
  pluginRef: utilization-detector
`

// errorRemovedTopLevelParserText tests that the removed top-level parser field is rejected.
const errorRemovedTopLevelParserText = `
apiVersion: llm-d.ai/v1
kind: EndpointPickerConfig
plugins:
- name: maxScore
  type: max-score-picker
- type: openai-parser
schedulingProfiles:
- name: default
  plugins:
  - pluginRef: maxScore
parser:
  pluginRef: openai-parser
`
