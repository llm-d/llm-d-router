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

package metadata

import (
	"math"
	"strings"
)

const (
	// SubsetFilterNamespace is the key for the outer namespace struct in the metadata field of the extproc request that is used to wrap the subset filter.
	// Endpoint subsetting is deprecated and will be removed.
	SubsetFilterNamespace = "envoy.lb.subset_hint"
	// SubsetFilterKey is the metadata key used by Envoy to specify an array candidate pods for serving the request.
	// If not specified, all the pods that are associated with the pool are candidates.
	// Endpoint subsetting is deprecated and will be removed.
	SubsetFilterKey = "x-gateway-destination-endpoint-subset"
	// DestinationEndpointNamespace is the key for the outer namespace struct in the metadata field of the extproc response that is used to wrap the target endpoint.
	DestinationEndpointNamespace = "envoy.lb"
	// DestinationEndpointKey is the header and response metadata key used by Envoy to route to the appropriate pod.
	DestinationEndpointKey = "x-gateway-destination-endpoint"
	// DestinationEndpointScoresKey is the response metadata key holding a struct that maps each endpoint listed in
	// DestinationEndpointKey to the scheduler's score for it. Emitted only when the EPP is started with
	// --emit-endpoint-scores and the picker surfaced scores.
	DestinationEndpointScoresKey = "x-gateway-destination-endpoint-scores"
	// DestinationEndpointServedKey is the metadata key used by Envoy to specify the endpoint that served the request.
	DestinationEndpointServedKey = "x-gateway-destination-endpoint-served"
	// FlowFairnessIDKey is the header key used to pass the fairness ID to be used in Flow Control.
	FlowFairnessIDKey = "x-llm-d-inference-fairness-id"

	// FlowUserIDKey is the header key carrying the user identity inside the tenant that
	// FlowFairnessIDKey names. Heavy-hitter tracking keys on the pair.
	FlowUserIDKey = "x-llm-d-user-id"
	// InferenceTTLHeaderKey is the header key used to set a request-specific flow control queue TTL.
	InferenceTTLHeaderKey = "x-llm-d-inference-ttl"
	// OldFlowFairnessIDKey is the deprecated alias for FlowFairnessIDKey.
	OldFlowFairnessIDKey = "x-gateway-inference-fairness-id"
	// ObjectiveKey is the header key used to specify the objective of an incoming request.
	ObjectiveKey = "x-llm-d-inference-objective"
	// OldObjectiveKey is the deprecated alias for ObjectiveKey.
	OldObjectiveKey = "x-gateway-inference-objective"
	// ModelNameRewriteKey is the header key used to specify the model name to be used when the request is forwarded to the model server.
	ModelNameRewriteKey = "x-llm-d-model-name-rewrite"
	// OldModelNameRewriteKey is the deprecated alias for ModelNameRewriteKey.
	OldModelNameRewriteKey = "x-gateway-model-name-rewrite"
	// TTFTSLOHeaderKey is the header key used to specify the time-to-first-token SLO in milliseconds.
	TTFTSLOHeaderKey = "x-llm-d-slo-ttft-ms"
	// OldTTFTSLOHeaderKey is the deprecated alias for TTFTSLOHeaderKey.
	OldTTFTSLOHeaderKey = "x-slo-ttft-ms"
	// TPOTSLOHeaderKey is the header key used to specify the time-per-output-token SLO in milliseconds.
	TPOTSLOHeaderKey = "x-llm-d-slo-tpot-ms"
	// OldTPOTSLOHeaderKey is the deprecated alias for TPOTSLOHeaderKey.
	OldTPOTSLOHeaderKey = "x-slo-tpot-ms"
	// PriorityClassKey is the header a requesting layer uses to label a request
	// critical (within quota) or sheddable (over quota). It is a scheduling hint.
	PriorityClassKey = "x-llm-d-inference-priority-class"
	// PriorityClassCritical is the within-quota priority class.
	PriorityClassCritical = "critical"
	// PriorityClassSheddable is the over-quota priority class.
	PriorityClassSheddable = "sheddable"
	// SheddableAdmissionPriority is the flow-control band for a sheddable request.
	// Any priority below zero is already sheddable. Every over-quota request shares this one band,
	// so the control plane keeps it provisioned even when no InferenceObjective uses it.
	SheddableAdmissionPriority = -1

	// DefaultFairnessID is the default fairness ID used when no ID is provided in the request.
	// This ensures that requests without explicit fairness identifiers are still grouped and managed by the Flow Control
	// system.
	DefaultFairnessID = "default-flow"
	// VideoFPSHeaderKey is the header key used to specify a request's source video frame rate (frames per second).
	VideoFPSHeaderKey = "x-llm-d-video-fps"
	// VideoDurationHeaderKey is the header key used to specify a request's video length in seconds.
	VideoDurationHeaderKey = "x-llm-d-video-duration-seconds"
	// VideoResolutionHeaderKey is the header key used to specify a request's video frame resolution as "WIDTHxHEIGHT".
	VideoResolutionHeaderKey = "x-llm-d-video-resolution"
	// AudioDurationHeaderKey is the header key used to specify a request's audio length in seconds.
	AudioDurationHeaderKey = "x-llm-d-audio-duration-seconds"
	// AudioBytesPerSecondHeaderKey is the header key used to specify the byte rate of a request's
	// audio payload, from which its length is derived when the payload does not declare one.
	AudioBytesPerSecondHeaderKey = "x-llm-d-audio-bytes-per-second"
	// FlowQueueDurationHeaderKey is the response header carrying the time a request spent in flow control admission,
	// as integer milliseconds. It is absent when flow control did not process the request.
	FlowQueueDurationHeaderKey = "x-llm-d-flow-queue-duration-ms"
	// FairnessIDTenantSeparator separates the tenant prefix from the program/session
	// identity in a composed fairness ID: "<tenant>/<session>". The Director builds such
	// IDs when requestHandler.composeFairnessIDs is enabled and the request carries a
	// fairness-ID header (the tenant part); the agent-identity attribute (the session
	// part) is appended when present. Composition keeps the tenant visible for isolation
	// and metric labels while flow control keys one queue per session. In a composed ID
	// the tenant part is percent-encoded: "%" becomes "%25" and the separator becomes
	// "%2F", so the first segment is always the whole tenant. Session IDs may contain
	// the separator unencoded.
	FairnessIDTenantSeparator = "/"
)

// All headerAliases keys and values must be lower case.
var headerAliases = map[string][]string{
	FlowFairnessIDKey:   {FlowFairnessIDKey, OldFlowFairnessIDKey},
	ObjectiveKey:        {ObjectiveKey, OldObjectiveKey},
	ModelNameRewriteKey: {ModelNameRewriteKey, OldModelNameRewriteKey},
	TTFTSLOHeaderKey:    {TTFTSLOHeaderKey, OldTTFTSLOHeaderKey},
	TPOTSLOHeaderKey:    {TPOTSLOHeaderKey, OldTPOTSLOHeaderKey},
	PriorityClassKey:    {PriorityClassKey},
}

// HeaderNames returns the current header name followed by deprecated aliases.
func HeaderNames(key string) []string {
	key = strings.ToLower(key)
	if names, ok := headerAliases[key]; ok {
		return names
	}
	return []string{key}
}

// GetLowerCaseHeaderValue returns the first non-empty value, trying the current name before deprecated aliases.
// A header sent only with empty values is reported as present with an empty value, the same as a header without aliases.
func GetLowerCaseHeaderValue(headers map[string]string, key string) (string, bool) {
	key = strings.ToLower(key)
	if aliases, ok := headerAliases[key]; ok {
		present := false
		for _, alias := range aliases {
			if value, ok := headers[alias]; ok {
				if value != "" {
					return value, true
				}
				present = true
			}
		}
		return "", present
	}
	value, ok := headers[key]
	return value, ok
}

// IsFiniteFloat reports whether a value is neither NaN nor infinite.
func IsFiniteFloat(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

// ServedEndpoint returns the host:port of the endpoint the proxy reports it sent
// the request to, read from the response-phase dynamic metadata. ok is false when
// the proxy reports none.
func ServedEndpoint(reqMetadata map[string]any) (served string, ok bool) {
	lb, ok := reqMetadata[DestinationEndpointNamespace].(map[string]any)
	if !ok {
		return "", false
	}
	served, ok = lb[DestinationEndpointServedKey].(string)
	return served, ok
}
