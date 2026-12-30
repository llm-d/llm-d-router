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

package requesthandling

import (
	"context"
	"strings"
	"time"

	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

const (
	RequestHeaderExtensionPoint     = "RequestHeader"
	ScreenerExtensionPoint          = "Screener"
	AdmissionExtensionPoint         = "Admission"
	DataProducerExtensionPoint      = "DataProducer"
	PreRequestExtensionPoint        = "PreRequest"
	ResponseReceivedExtensionPoint  = "ResponseReceived"
	ResponseStreamingExtensionPoint = "ResponseStreaming"
	ResponseCompleteExtensionPoint  = "ResponseComplete"
)

// RequestHandlingDataProducerExtensionPoint names DataProducers that run in
// DataProducerPhaseRequestHandling.
const RequestHandlingDataProducerExtensionPoint = "RequestHandlingDataProducer"

// TrustedRoutingHeaderScreener declares a header that requires caller trust
// before the Director lets it reach scheduling.
type TrustedRoutingHeaderScreener interface {
	TrustedRoutingHeaderName() string
}

// ConditionalDecodeHandledAttributeKey is the request-attribute key a
// PreRequest plugin sets, to a ConditionalDecodeDecision, when it has
// evaluated the "Prefer: if-available" preference for a request. The director
// consults this after PreRequest plugins run: a conditional-decode request
// that no plugin claimed is rejected with 412 so misconfigurations (gate
// plugin forgotten) surface as a fast fallback rather than a silent forward.
// A claimed request is forwarded unless the value is ConditionalDecodeMiss.
// Plugins write the decision with PutConditionalDecodeDecision.
var ConditionalDecodeHandledAttributeKey = plugin.NewDataKey("conditional-decode.handled", "")

// ConditionalDecodeDecision is the value of ConditionalDecodeHandledAttributeKey.
type ConditionalDecodeDecision string

const (
	// ConditionalDecodeForward forwards the request to the chosen decode worker.
	ConditionalDecodeForward ConditionalDecodeDecision = "forward"
	// ConditionalDecodeMiss reports that no decode worker can serve the request
	// from its KV cache. The director answers the caller with 204 and forwards
	// nothing.
	ConditionalDecodeMiss ConditionalDecodeDecision = "miss"
)

// PutConditionalDecodeDecision records a plugin's decision under
// ConditionalDecodeHandledAttributeKey. It keeps a ConditionalDecodeMiss that
// an earlier plugin recorded, so one miss among several deciding plugins is
// enough for the director to answer 204. The plugin declares the key in
// Produces(), which also lets it read the earlier decision.
func PutConditionalDecodeDecision(request *fwksched.InferenceRequest, decision ConditionalDecodeDecision) {
	if prior, _ := request.GetAttribute(ConditionalDecodeHandledAttributeKey); prior == ConditionalDecodeMiss {
		return
	}
	request.PutAttribute(ConditionalDecodeHandledAttributeKey, decision)
}

// Screener performs preliminary filtering of located endpoints after
// DataProducerPhaseRequestHandling producers and before DataProducerPhaseScheduling
// producers, admission, and scheduling profiles run. Every screener sees the
// same input set, and the framework intersects their results.
// Do not retain the endpoints slice or its Endpoint elements after Screen
// returns. The framework may reuse them across invocations.
type Screener interface {
	plugin.Plugin
	Screen(ctx context.Context, request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) []fwksched.Endpoint
}

// PreRequest is called by the director after a getting result from scheduling layer and
// before a request is sent to the selected model server.
// A non-nil error indicates the plugin could not complete its work; the director runs
// every registered PreRequest plugin and aggregates their errors before failing the request.
//
// Return a github.com/llm-d/llm-d-router/pkg/common/error.Error so the director can map
// the failure to the intended HTTP status; any other error type is reported to the client
// as an Internal error.
//
// Every registered plugin runs even when a peer has already failed the request.
// Plugins must ensure side effects are cleaned up on abort by the end of
// HandleResponseBody, which the handler forces for incomplete requests that
// picked a pod. Otherwise the plugin must not have side effects at this
// extension point. A plugin whose PreRequest side effects outlive a later
// rejection must undo them in RequestAbandoned, which runs before the forced
// end of stream.
type PreRequest interface {
	plugin.Plugin
	PreRequest(ctx context.Context, request *fwksched.InferenceRequest, schedulingResult *fwksched.SchedulingResult) error
}

type responseHeaderTrackerKey struct{}

// ResponseHeaderTracker records response header names that a
// ResponseHeaderProcessor explicitly rewrote for the current response.
// Callers attach a tracker when they need to replace repeated inbound header
// values with a single header even if the rewritten value matches the last
// inbound occurrence.
type ResponseHeaderTracker struct {
	replaced []string
}

// WithResponseHeaderTracker returns a derived context carrying tracker.
func WithResponseHeaderTracker(ctx context.Context, tracker *ResponseHeaderTracker) context.Context {
	if tracker == nil {
		return ctx
	}
	return context.WithValue(ctx, responseHeaderTrackerKey{}, tracker)
}

// MarkResponseHeaderReplaced records name on the context's
// ResponseHeaderTracker, if one is attached. Matching is case-insensitive.
func MarkResponseHeaderReplaced(ctx context.Context, name string) {
	if ctx == nil || name == "" {
		return
	}
	tracker, ok := ctx.Value(responseHeaderTrackerKey{}).(*ResponseHeaderTracker)
	if !ok || tracker == nil || tracker.Has(name) {
		return
	}
	tracker.replaced = append(tracker.replaced, name)
}

// Has reports whether name was recorded as replaced. Matching is
// case-insensitive.
func (t *ResponseHeaderTracker) Has(name string) bool {
	if t == nil || name == "" {
		return false
	}
	for _, entry := range t.replaced {
		if strings.EqualFold(entry, name) {
			return true
		}
	}
	return false
}

// ResponseHeaderProcessor is called by the director after the response headers are successfully received
// which indicates the beginning of the response handling by the model server.
// The given pod argument is the pod that served the request.
// The request content has been released by then: request.Body holds only Model,
// Stream, MaxOutputTokens, OutputChoiceCount and TokenizedRequest.
type ResponseHeaderProcessor interface {
	plugin.Plugin
	ResponseHeader(ctx context.Context, request *fwksched.InferenceRequest, response *Response, targetEndpoint *datalayer.EndpointMetadata)
}

// ImmediateResponseHeaderProcessor is an optional interface a
// ResponseHeaderProcessor may implement to stamp headers on responses the EPP
// sends itself after scheduling picks a target pod (such as conditional-decode
// 204 answers and post-scheduling 412 rejections) without forwarding to the
// model server.
//
// Unlike ResponseHeader, this hook runs when no upstream pod served the
// request, so plugins that assume an upstream response (such as health
// tracking or session affinity) do not implement it.
type ImmediateResponseHeaderProcessor interface {
	ImmediateResponseHeader(ctx context.Context, request *fwksched.InferenceRequest, headers map[string]string, targetEndpoint *datalayer.EndpointMetadata)
}

// ResponseBodyProcessor is the primary hook for processing response data.
// It is called by the director for every data chunk in a streaming response, or exactly once
// for non-streaming responses.
//
// Lifecycle & Termination:
//   - For streams: Invoked multiple times. The final call will have response.EndOfStream set to true.
//   - For non-streaming: Invoked once with response.EndOfStream set to true.
//   - Plugins must treat the call where response.EndOfStream == true as the final lifecycle hook
//     to perform cleanup or final logging.
//   - The end-of-stream call carries response.TerminationCause; earlier calls leave it empty.
//
// The request content has been released by then: request.Body holds only Model,
// Stream, MaxOutputTokens, OutputChoiceCount and TokenizedRequest.
//
// TODO(https://github.com/kubernetes-sigs/gateway-api-inference-extension/issues/2079):
// Upstream proposes passing error/termination state through the signature. Response.TerminationCause
// carries the termination state without a signature change; it does not distinguish success from
// an error response.
type ResponseBodyProcessor interface {
	plugin.Plugin
	ResponseBody(ctx context.Context, request *fwksched.InferenceRequest, response *Response, targetEndpoint *datalayer.EndpointMetadata)
}

// ResponseBodyEndOfStreamOnly is an optional capability interface a
// ResponseBodyProcessor may implement to declare that it only acts on
// EndOfStream callbacks. When every registered ResponseBodyProcessor returns
// true, the director skips creating the per-request async queue and goroutine
// on intermediate chunks and invokes plugins synchronously at EndOfStream.
// The return value is evaluated at plugin registration time and must remain
// constant for the lifetime of the plugin.
type ResponseBodyEndOfStreamOnly interface {
	ResponseBodyEndOfStreamOnly() bool
}

// DataProducer is implemented by data producers which produce data from different sources.
// Produce is called by the director before scheduling requests, in the phase
// the producer is assigned to; see DataProducerPhase.
// Produce implementations must treat request.Headers and request.Body.Payload as
// read-only. Producers publish data through declared attributes; PreRequest
// plugins edit headers and payloads for forwarding.
// Do not retain the pods slice or its Endpoint elements after Produce returns.
// The framework may reuse them across invocations.
type DataProducer interface {
	plugin.ProducerPlugin
	Produce(ctx context.Context, request *fwksched.InferenceRequest, pods []fwksched.Endpoint) error
}

// DataProducerPhase selects when the director runs a DataProducer.
type DataProducerPhase string

const (
	// DataProducerPhaseRequestHandling runs the producer during request
	// handling, on the located endpoints before screeners, so screeners can
	// consume its data.
	DataProducerPhaseRequestHandling DataProducerPhase = "RequestHandling"
	// DataProducerPhaseScheduling runs the producer on the screened endpoints
	// before admission and scheduling.
	DataProducerPhaseScheduling DataProducerPhase = "Scheduling"
)

// TimeoutAwareProducer is an optional interface a DataProducer may implement to
// declare its own execution timeout, overriding the default. A non-positive
// value selects the default.
type TimeoutAwareProducer interface {
	ProduceTimeout() time.Duration
}

// RequestAbandoned is an optional interface for DataProducer and
// RequestHeaderProcessor implementations that keep per-request state.
// The director calls it when HandleRequest exits during or after RequestHeader
// without successfully completing prepareRequest. This includes flow-control
// rejections and failures after PreRequest plugins ran. If a target pod was
// selected, the handler still forces end-of-stream processing after abandonment.
type RequestAbandoned interface {
	// RequestAbandoned releases state for an undispatched request. It must be
	// safe to call more than once and when no state exists.
	RequestAbandoned(ctx context.Context, request *fwksched.InferenceRequest)
}

// Admitter is called by the director after the data producer and before scheduling.
// When a request has to go through multiple Admitter,
// the request is admitted only if all plugins say that the request should be admitted.
// Do not retain the pods slice or its Endpoint elements after Admit returns.
// The framework may reuse them across invocations.
type Admitter interface {
	plugin.Plugin
	// Admit returns the denial reason, wrapped as error if the request is denied.
	// If the request is allowed, it returns nil.
	Admit(ctx context.Context, request *fwksched.InferenceRequest, pods []fwksched.Endpoint) error
}

// RequestHeaderProcessor runs after InferenceRequest creation but before admission control.
// It processes request metadata (headers, path, method) to attach attributes to the request
// via request.PutAttribute(). A processor changes the request priority or tenant only by
// producing PriorityKey or TenantKey; it cannot reassign Objectives or FairnessID directly. The
// processors run one after another, ordered by the data keys they declare (Produces and
// Consumes) and then by plugin name. A processor that relies on another's priority or tenant
// must consume the key, which orders it after the producer.
type RequestHeaderProcessor interface {
	plugin.Plugin
	RequestHeader(ctx context.Context, request *fwksched.InferenceRequest) error
}

// PriorityDeclarer is implemented by a plugin that produces PriorityKey from a fixed set of
// priorities known when the configuration loads. Flow control provisions a priority band for each
// declared priority at startup and keeps it for the life of the registry.
type PriorityDeclarer interface {
	DeclaredPriorities() []int
}

// RequestLine identifies a request before any endpoint has been selected. It carries what
// the ext-proc request headers phase provides, which is all a Responder can rely on: a
// request answered here may have no body.
type RequestLine struct {
	Method string
	// Path excludes the query string.
	Path string
}

// LocalResponse is a complete HTTP response produced by a Responder.
type LocalResponse struct {
	// StatusCode is the HTTP status code. Zero means http.StatusOK.
	StatusCode int
	Headers    map[string]string
	Body       []byte
}

// Responder answers a request before it is matched to a model server. The first non-nil
// response wins. Responders are asked in the order of the slice supplied to the handler.
// The order in which plugins are discovered is not guaranteed. The handler offers only GET
// requests to responders.
type Responder interface {
	plugin.Plugin
	// Respond returns a non-nil LocalResponse to answer the request directly; the request
	// is never routed and no endpoint is selected. Return nil to decline, deferring to the
	// remaining Responders and to normal routing once all decline. A non-nil error fails
	// the request through the standard error path.
	Respond(ctx context.Context, request *RequestLine, endpoints []datalayer.Endpoint) (*LocalResponse, error)
}
