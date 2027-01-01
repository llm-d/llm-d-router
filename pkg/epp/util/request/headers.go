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

package request

import (
	"strings"

	"k8s.io/apimachinery/pkg/util/sets"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// VllmPriorityHeader is vLLM's per-request priority header. vLLM reads it ahead
// of the body "priority" field, so EPP removes a client copy whenever
// requestHandler.propagatePriority is on.
const VllmPriorityHeader = "x-vllm-priority"

// SGLangOverridePriorityHeader is SGLang's priority override header, read ahead
// of body "priority" when SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES is set. Kept
// outside InternalRoutingHeaders so it is stripped only when propagatePriority is on.
const SGLangOverridePriorityHeader = "x-override-priority"

var (
	// InputControlHeaders are sent by the Gateway/User to control EPP behavior.
	// We must extract these, then strip them so they don't leak to the backend.
	InputControlHeaders = lowerHeaderNames(
		metadata.FlowFairnessIDKey,
		metadata.FlowUserIDKey,
		metadata.InferenceTTLHeaderKey,
		metadata.ObjectiveKey,
		metadata.ModelNameRewriteKey,
		metadata.SubsetFilterKey,
		metadata.TTFTSLOHeaderKey,
		metadata.TPOTSLOHeaderKey,
		metadata.VideoFPSHeaderKey,
		metadata.VideoDurationHeaderKey,
		metadata.VideoResolutionHeaderKey,
		metadata.AudioDurationHeaderKey,
		metadata.AudioBytesPerSecondHeaderKey,
		reqcommon.RevisionDecisionIDHeaderKey,
		reqcommon.UnsanitizedBodyHeaderKey,
		reqcommon.MMPlaceholderSpansHeaderKey,
	)

	// OutputInjectionHeaders are headers EPP injects for the backend.
	// If the user sends these, they must be stripped to prevent ambiguity.
	OutputInjectionHeaders = addLowerHeaders(
		lowerHeaderNames(
			metadata.DestinationEndpointKey,
			metadata.DestinationEndpointServedKey,
			metadata.FlowQueueDurationHeaderKey,
		),
		errcommon.RequestDroppedReasonHeaderKey,
		tracing.FairnessIDHandoffHeader,
		tracing.FairnessSourceHandoffHeader,
	)

	// InternalRoutingHeaders carry worker addresses and ports that the P/D
	// sidecar connects to or forwards to the model server, and the SGLang
	// headers that override the bootstrap and rank fields of the request body.
	// Only EPP plugins may set them: client values are dropped on ingress and
	// removed from the forwarded request when no plugin sets them. Deprecated
	// aliases and retired names are included, so no spelling can be supplied by
	// a client.
	InternalRoutingHeaders = sets.New(routing.AllHeaderNames(
		routing.PrefillEndpointHeader,
		routing.KVCachePrefillHeader,
		routing.KVCacheSourceHeader,
		routing.PrefillDataParallelRankHeader,
		routing.EncoderEndpointsHeader,
		routing.DataParallelEndpointHeader,
	)...).Insert(reqcommon.SGLangOverrideHeaderKeys...)

	// ScreeningHeaders are client headers that screener plugins read. They stay
	// on the request on ingress, unlike InternalRoutingHeaders. EPP does not
	// re-set them and removes them from the forwarded request, so the model
	// server does not see them.
	ScreeningHeaders = sets.New(
		routing.EndpointPinHeader,
	)

	// CallerAuthHeaders carry per-hop caller authentication tokens verified by
	// EPP. They stay on the request on ingress for verification and are always
	// removed before forwarding upstream, even when ForwardInputControlHeaders
	// is enabled on a multi-cluster hub.
	CallerAuthHeaders = sets.New(
		reqcommon.TrustedCallerAuthHeaderKey,
		reqcommon.TrustedRoutingAuthHeaderKey,
	)

	// TracePropagationHeaders are the W3C Trace Context and Baggage headers.
	// generateHeaders sets them from the propagator, and EPP removes a client
	// copy that the propagator does not re-inject.
	TracePropagationHeaders = sets.New(
		reqcommon.TraceparentHeaderKey,
		"tracestate",
		"baggage",
	)

	// ProtocolHeaders are managed by the proxy layer (Envoy/EPP).
	ProtocolHeaders = sets.New("content-length").Union(TracePropagationHeaders)

	// systemOwnedHeaders is the precomputed union checked by IsSystemOwnedHeader.
	systemOwnedHeaders = InputControlHeaders.
				Union(ScreeningHeaders).
				Union(CallerAuthHeaders).
				Union(OutputInjectionHeaders).
				Union(ProtocolHeaders)
)

func IsSystemOwnedHeader(key string) bool {
	return systemOwnedHeaders.Has(strings.ToLower(key))
}

func lowerHeaderNames(keys ...string) sets.Set[string] {
	headers := sets.New[string]()
	for _, key := range keys {
		for _, name := range metadata.HeaderNames(key) {
			headers.Insert(strings.ToLower(name))
		}
	}
	return headers
}

func addLowerHeaders(headers sets.Set[string], keys ...string) sets.Set[string] {
	for _, key := range keys {
		headers.Insert(strings.ToLower(key))
	}
	return headers
}
