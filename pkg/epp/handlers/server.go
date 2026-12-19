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

package handlers

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/baggage"
	otelcodes "go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

// EvictChannelLookup is an optional interface for looking up eviction channels by request ID.
// When set on the StreamingServer, the Process() loop will select on the eviction channel
// to support eviction of in-flight requests via ext_proc ImmediateResponse.
type EvictChannelLookup interface {
	Get(requestID string) chan struct{}
	GetReason(requestID string) errcommon.RequestDroppedReason
	Deregister(requestID string)
}

func NewStreamingServer(datastore Datastore, director Director, parserRegistry *parsing.ParserRegistry, maxPoolBufferSize int) *StreamingServer {
	return &StreamingServer{
		director:          director,
		datastore:         datastore,
		parserRegistry:    parserRegistry,
		maxPoolBufferSize: maxPoolBufferSize,
		bufferPool: sync.Pool{
			New: func() any {
				return new(bytes.Buffer)
			},
		},
	}
}

// SetEvictChannelLookup sets the eviction channel lookup for eviction support.
func (s *StreamingServer) SetEvictChannelLookup(lookup EvictChannelLookup) {
	s.evictionLookup = lookup
}

// SetTraceBaggageKeys sets the W3C Baggage keys whose entries are recorded as
// attributes on the request span. Empty by default, which records none.
func (s *StreamingServer) SetTraceBaggageKeys(keys []string) {
	s.traceBaggageKeys = nil
	for _, key := range keys {
		if key = strings.TrimSpace(key); key != "" {
			s.traceBaggageKeys = append(s.traceBaggageKeys, key)
		}
	}
}

// SetEmitEndpointScores controls whether the per-endpoint scheduler scores are emitted in the
// request-path dynamic metadata under metadata.DestinationEndpointScoresKey. Off by default.
func (s *StreamingServer) SetEmitEndpointScores(enabled bool) {
	s.emitEndpointScores = enabled
}

// SetToolCallingTelemetryEnabled controls tool-specific request and response observations.
func (s *StreamingServer) SetToolCallingTelemetryEnabled(enabled bool) {
	s.toolCallingTelemetryEnabled = enabled
}

// SetMaxRequestBodySize caps the request body in bytes. A larger body is answered with 413.
// Zero disables the cap.
func (s *StreamingServer) SetMaxRequestBodySize(n int) {
	s.maxRequestBodySize = n
}

// SetRequestBodyMemoryLimit caps total buffered request body bytes across concurrent streams.
// Zero disables the shared budget.
func (s *StreamingServer) SetRequestBodyMemoryLimit(limit int64) {
	s.requestBodyBudget = newRequestBodyBudget(limit)
	if s.requestBodyBudget != nil {
		metrics.SetRequestBodyBufferedBytesProvider(s.requestBodyBudget.usedBytes)
	} else {
		metrics.SetRequestBodyBufferedBytesProvider(nil)
	}
}

// SetRequestBodyTimeout rejects a request with 408 when the full request body does not arrive
// within d, releasing any buffered bytes it holds. Zero disables the timeout.
func (s *StreamingServer) SetRequestBodyTimeout(d time.Duration) {
	s.requestBodyTimeout = d
}

// SetResponders sets the plugins that may answer a request instead of routing it. They are
// asked in the given order.
func (s *StreamingServer) SetResponders(responders []fwkrh.Responder) {
	s.responders = responders
}

type Director interface {
	HandleRequest(ctx context.Context, reqCtx *RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) (*RequestContext, error)
	HandleResponseHeader(ctx context.Context, reqCtx *RequestContext) *RequestContext
	HandleResponseBody(ctx context.Context, reqCtx *RequestContext, endOfStream bool) *RequestContext
	GetRandomEndpoint() *fwkdl.EndpointMetadata
}

type Datastore interface {
	PoolGet() (*datalayer.EndpointPool, error)
	PodList(predicate func(fwkdl.Endpoint) bool) []fwkdl.Endpoint
}

// Server implements the Envoy external processing server.
// https://www.envoyproxy.io/docs/envoy/latest/api-v3/service/ext_proc/v3/external_processor.proto
type StreamingServer struct {
	datastore         Datastore
	director          Director
	parserRegistry    *parsing.ParserRegistry
	evictionLookup    EvictChannelLookup // optional, set for eviction support
	bufferPool        sync.Pool
	maxPoolBufferSize int
	// emitEndpointScores enables emitting per-endpoint scheduler scores in the request-path
	// dynamic metadata. Off by default; set via SetEmitEndpointScores.
	emitEndpointScores          bool
	toolCallingTelemetryEnabled bool
	// traceBaggageKeys allowlists the W3C Baggage entries recorded on the request
	// span. Empty unless set via SetTraceBaggageKeys.
	traceBaggageKeys []string
	// maxRequestBodySize caps the buffered request body in bytes; 0 disables the cap.
	maxRequestBodySize int
	requestBodyBudget  *requestBodyBudget
	// requestBodyTimeout bounds total time to receive the full request body; 0 disables it.
	requestBodyTimeout time.Duration
	// responders may answer a request instead of routing it. Empty unless set via SetResponders.
	responders []fwkrh.Responder
	// forwardInputControlHeaders passes the client's input-control headers
	// (objective, fairness ID, ...) to the chosen endpoint instead of stripping
	// them. Set on a multi-cluster hub, whose endpoints are other EPPs that read
	// them. Off by default: a model server has no use for them.
	forwardInputControlHeaders bool
}

// SetForwardInputControlHeaders makes the server forward the client's
// input-control headers to the chosen endpoint.
func (s *StreamingServer) SetForwardInputControlHeaders(forward bool) {
	s.forwardInputControlHeaders = forward
}

// RequestContext stores context information during the life time of an HTTP request.
//
// Exported fields are read and written by the request-control layers (director and
// admission control). Unexported fields are private to this package.
type RequestContext struct {
	// AnswerStatus, when set after HandleRequest, is the status of a bodiless
	// immediate response sent to the caller in place of forwarding the request.
	// The handler sends each answer with the conditional-decode contract: gRPC
	// status FAILED_PRECONDITION and outcome "deferred" on
	// llm_d_epp_request_outcome_total. A second use of AnswerStatus must first
	// carry these two values with the answer.
	AnswerStatus envoyTypePb.StatusCode
	// AnswerReason says why the EPP answers. It is the reason label of the
	// deferred outcome on llm_d_epp_request_outcome_total.
	AnswerReason string
	// answered reports that the AnswerStatus response reached Envoy.
	answered bool

	TargetPod      *fwkdl.EndpointMetadata
	TargetEndpoint string
	// TargetEndpointScores maps endpoint address to the scheduler's score for it, covering
	// every endpoint the primary profile scored rather than only those in TargetEndpoint.
	// Nil when the primary profile ran no scorers or EmitEndpointScores is false.
	TargetEndpointScores     map[string]float64
	IncomingModelName        string
	TargetModelName          string
	ObjectiveKey             string
	Priority                 int
	RequestReceivedTimestamp time.Time
	RequestSize              int
	Usage                    fwkrequest.Usage
	StreamedEvents           int
	// Completion is set at end of stream from a response with a 200 status.
	Completion *fwkrh.Completion
	// StreamUsageRequested is set when the director asked the model server for
	// usage the client did not ask for; the usage-only frame is then removed
	// from the streamed response before it reaches the client.
	StreamUsageRequested bool
	// ResponseBodyStarted is maintained by the director for start-of-stream detection.
	ResponseBodyStarted bool
	// EmitEndpointScores controls whether the director populates TargetEndpointScores.
	// StreamingServer copies it from emitEndpointScores. Off by default.
	EmitEndpointScores bool
	Request            *Request
	Response           *Response
	Parser             fwkrh.Parser
	SchedulingRequest  *fwksched.InferenceRequest

	// TerminationCause is set only when the stream ends without completing; the end-of-stream
	// response record defaults an unset cause to a natural completion.
	TerminationCause fwkrh.TerminationCause

	// FlowControlAdmitted reports whether flow control processed this request. It gates emission of the
	// FlowQueueDuration response header, distinguishing a genuine zero-wait dispatch from flow control
	// not running.
	FlowControlAdmitted bool
	// FlowControlQueueDuration is the wall-clock time the request spent in flow control admission
	// (enqueue-and-wait). Meaningful only when FlowControlAdmitted is true.
	FlowControlQueueDuration time.Duration

	// xRequestID is the client's x-request-id, or the generated one when the
	// client sent none. It is set when the request headers arrive, before any
	// early reply.
	xRequestID string

	// Lifecycle bookkeeping.
	apiSurface reqcommon.APISurface
	// FirstTokenTimestamp is when the first response body bytes were received; zero if none were.
	// The handler sets it.
	FirstTokenTimestamp        time.Time
	lastChunkReceivedTimestamp time.Time
	// ResponseCompleteTimestamp is when the response completed; zero until it does. The handler
	// sets it.
	ResponseCompleteTimestamp time.Time
	// ResponseSize is the number of response body bytes received from the model server so far.
	// The handler sets it.
	ResponseSize       int
	responseComplete   bool
	responseStatusCode string
	// ResponseGRPCStatus is the grpc-status the response carried, in its
	// headers for a trailers-only response or in its trailers otherwise. The
	// director writes it onto the end-of-stream response headers, after the
	// streaming plugins' async queue drains, so response plugins can classify
	// a gRPC stream by its final status.
	ResponseGRPCStatus string
	// ResponseStreamErrorStatus is the HTTP status named by the error event
	// that a 2xx event-stream response carried, or 0. The director writes it
	// as the status on the end-of-stream response headers, so response
	// plugins classify the request as they would a response with that status.
	ResponseStreamErrorStatus int
	runningRequestsGauge      prometheus.Gauge
	// bodyReceived is set once the full request body is buffered; only such requests get an outcome.
	bodyReceived bool

	// disjointInput holds the input token buckets folded from the response chunks
	// whose parser reports them separately; Usage.PromptTokens is their sum.
	disjointInput fwkrh.DisjointInputTokens
	// sampleCompletionTokens holds the completion tokens of each finished sample,
	// keyed by sample index, for parsers that report SampleCompletionTokens;
	// Usage.CompletionTokens is their sum.
	sampleCompletionTokens map[int]int

	// sseLineCarry is the partial last SSE line of the previous response chunk.
	sseLineCarry      []byte
	sseLineDiscarding bool
	// sseSalvage scans the bytes of the oversized SSE line being dropped for
	// its usage object, which is merged when the line ends.
	sseSalvage *usageSalvager
	// salvagedUsage accumulates usage folded out of dropped oversized SSE lines
	// this chunk. It is merged into Usage after the parser runs so a dropped
	// line that follows a parsed usage line still wins (last usage event in a
	// chunk wins), rather than being clobbered by the earlier parser merge.
	salvagedUsage *fwkrequest.Usage
	// salvagedCompletionTokens sums the completion tokens of every usage object
	// salvaged from a dropped line. A dropped sample event loses its index, so
	// mergeSampleCompletionTokens adds this to the indexed samples.
	salvagedCompletionTokens int

	// usageFrames removes the usage-only frame when StreamUsageRequested is set.
	usageFrames usageFrameFilter

	// modelRewriter caches model-name needles and a scratch buffer across response chunks.
	modelRewriter modelNameRewriter

	// grpcFrameCarry holds trailing bytes of an incomplete gRPC frame across response chunks.
	grpcFrameCarry         []byte
	grpcFrameSkipRemaining uint64
	grpcStreamCorrupted    bool

	// modelNameRewriteCarry is the tail of the previous streamed response chunk that
	// could be the start of a model-name occurrence split across chunks.
	modelNameRewriteCarry []byte

	toolCallingSurface             reqcommon.APIType
	toolCallingRequest             bool
	toolCallingResponseEventStream bool
	toolCallingUpstreamDetector    *toolcalling.ResponseDetector
	toolCallingForwardedDetector   *toolcalling.ResponseDetector
	toolCallingUpstreamPresent     bool
	toolCallingForwardedPresent    bool
	toolCallingForwardedComplete   bool
	toolCallingResponseRecorded    bool

	// responseProcessingDuration is the EPP cost of handling the response. For a
	// streamed or opaque response it is the sum of the per-chunk handler slices, since the
	// gaps between chunks are model server generation time. For a non-streaming
	// response it is the single interval from responseHeadersReceivedAt onward,
	// during which the response is entirely in EPP's hands.
	responseProcessingDuration time.Duration
	responseHeadersReceivedAt  time.Time

	// Per-request metric observers cached across streaming chunks; scoped to
	// RequestContext so metrics.Reset does not leave stale series references.
	itlObserver                   prometheus.Observer
	responseParserLatencyObserver prometheus.Observer

	// Envoy ext_proc protocol state.
	requestState         streamRequestState
	requestDroppedReason errcommon.RequestDroppedReason
	// ModelServerStreaming reports whether the model server answered with an event stream. The
	// handler sets it.
	ModelServerStreaming bool
	// opaqueResponse is set when the parser declared ParseResult.OpaqueResponse.
	opaqueResponse bool
	// Only the stream handler updates the parser's per-request progress.
	observeBatchPrefill func([]byte) bool
	batchPrefill        fwkrh.BatchPrefillProgress

	reqHeaderResp *extProcPb.ProcessingResponse
	reqBodyResp   []*extProcPb.ProcessingResponse

	respHeaderResp  *extProcPb.ProcessingResponse
	respBodyResp    []*extProcPb.ProcessingResponse
	respTrailerResp *extProcPb.ProcessingResponse
	localResp       *extProcPb.ProcessingResponse
}

// logKeyEPPRequestID is the log key for Request.ID.
const logKeyEPPRequestID = "eppRequestID"

type Request struct {
	// ID is assigned by the EPP and unique per ext_proc stream. It keys per-request state, so
	// requests sharing a client-supplied x-request-id (kept in Headers) do not collide.
	ID       string
	Headers  map[string]string
	RawBody  []byte // This field will be updated when request body is modified (e.g. model mutation in requestBody)
	Metadata map[string]any

	// inboundHeaders snapshots the normalized client headers received from Envoy
	// (excluding InternalRoutingHeaders, which are dropped on ingress). Nil when
	// Request is constructed directly without populating from Envoy headers.
	inboundHeaders map[string]string
	// duplicateInbound records lowercased header keys that appeared more than
	// once in the inbound frame so SetHeaders still collapses them with OVERWRITE.
	duplicateInbound sets.Set[string]
	// inboundPopulated avoids scanning and lowercasing the same RequestHeaders frame twice.
	inboundPopulated bool
	// webSocketUpgrade records RFC 6455 §4.1 WebSocket upgrade detection from the
	// single inbound pass, including multi-line Connection/Upgrade headers.
	webSocketUpgrade bool
	// grpcContentType and grpcTETrailers record gRPC header detection from the
	// single inbound pass so duplicate header lines cannot bypass the method allowlist.
	grpcContentType bool
	grpcTETrailers  bool
	// traceHeaders lazily collects inbound W3C trace/baggage headers preserving
	// multi-line ordering for propagation.HeaderCarrier extraction.
	traceHeaders http.Header
}
type Response struct {
	Headers         map[string]string
	DynamicMetadata *structpb.Struct

	// inboundHeaders snapshots the upstream response headers received from Envoy.
	// Nil when Response is constructed directly without HandleResponseHeaders.
	inboundHeaders   map[string]string
	duplicateInbound sets.Set[string]
	inboundPopulated bool
}

// HasAnswer reports whether the EPP answers the caller itself in place of
// forwarding the request to a model server.
func (r *RequestContext) HasAnswer() bool {
	return r.AnswerStatus != envoyTypePb.StatusCode_Empty
}

type streamRequestState int

const (
	requestReceived streamRequestState = iota
	headerRequestResponseComplete
	bodyRequestResponsesComplete
	responseReceived
	headerResponseResponseComplete
	bodyResponseResponsesComplete
	// requestEvicted indicates the request was evicted by flow control.
	// The state machine sends an ImmediateResponse(429) to the proxy.
	requestEvicted
	// requestResponseProcessingSkipped indicates that EPP response-phase stream interception was skipped for this request.
	// The state machine sends the RequestHeadersResponse, and a RequestBodyResponse when the request has a body,
	// with the routing decision to the proxy, and then gracefully closes the stream to stop further external processing.
	requestResponseProcessingSkipped
	// requestAnsweredLocal indicates a Responder answered the request itself with an
	// ImmediateResponse rather than routing it to a model server. The state machine sends the
	// stored response and gracefully closes the stream.
	requestAnsweredLocal
)

// recvResult holds the result of a srv.Recv() call from the reader goroutine.
type recvResult struct {
	req *extProcPb.ProcessingRequest
	err error
}

func (s *StreamingServer) getOrResolveParser(reqCtx *RequestContext) (fwkrh.Parser, error) {
	if reqCtx.Parser != nil {
		return reqCtx.Parser, nil
	}

	var headers map[string]string
	if reqCtx.Request != nil {
		headers = reqCtx.Request.Headers
	}
	path := fwkrequest.GetRequestPath(headers)
	parser, err := s.parserRegistry.Resolve(path)
	if err != nil {
		return nil, err
	}

	reqCtx.Parser = parser
	return parser, nil
}

// apiType classifies the request by its path. A request rejected before its
// headers are copied has no path and classifies as chat completions.
func (r *RequestContext) apiType() reqcommon.APIType {
	var headers map[string]string
	if r.Request != nil {
		headers = r.Request.Headers
	}
	return reqcommon.DetectAPIType(fwkrequest.GetRequestPath(headers))
}

// requestID returns the ID an error response carries: xRequestID, or the EPP's
// own request ID when xRequestID fails reqcommon.ValidRequestID. It returns ""
// before the request headers arrive.
func (r *RequestContext) requestID() string {
	if reqcommon.ValidRequestID(r.xRequestID) {
		return r.xRequestID
	}
	if r.Request == nil {
		return ""
	}
	return r.Request.ID
}

// releaseRequestBody drops the request body once it has been forwarded, because
// a streamed response can last for the whole generation. Body is replaced rather
// than cleared: a DataProducer that outlived its timeout can still hold a copy of
// the request and read the original body.
func (r *RequestContext) releaseRequestBody() {
	r.Request.RawBody = nil
	if r.SchedulingRequest != nil && r.SchedulingRequest.Body != nil {
		r.SchedulingRequest.Body = r.SchedulingRequest.Body.ResponsePhaseView()
	}
}

func toolCallingAPIForPath(path string) (reqcommon.APIType, bool) {
	apiType, ok := reqcommon.MatchAPIType(path)
	if !ok {
		return 0, false
	}
	switch apiType {
	case reqcommon.APITypeChatCompletions, reqcommon.APITypeMessages, reqcommon.APITypeResponses:
		return apiType, true
	}
	return 0, false
}

func compareEPPToolCallingSnapshotToBody(surface reqcommon.APIType, inbound toolcalling.RequestSnapshot, inboundBody, outboundBody []byte) ([]toolcalling.FieldStatus, error) {
	// Reuse the ingress fields when the body is unchanged or cannot contain supported keys.
	if bytes.Equal(inboundBody, outboundBody) || inbound.CanSkipCapture(outboundBody) {
		return toolcalling.CompareRequests(inbound, inbound)
	}
	outbound, err := toolcalling.CaptureRequestJSON(surface, outboundBody)
	if err != nil {
		return nil, err
	}
	statuses, err := toolcalling.CompareRequests(inbound, outbound)
	if err != nil {
		return nil, err
	}
	return statuses, nil
}

// extractTraceContextFromRequest returns ctx augmented with the upstream trace
// context carried in the incoming ext_proc gRPC metadata and normalized Envoy
// request headers (e.g. the traceparent set by the client or the Gateway), using
// the globally configured text map propagator. Header extraction happens last so
// an explicitly supplied client trace context takes precedence over the proxy's
// context.
//
// The header wire format is the W3C Trace Context spec:
// https://www.w3.org/TR/trace-context/
// Extraction uses OpenTelemetry context propagation:
// https://opentelemetry.io/docs/concepts/context-propagation/
func extractTraceContextFromRequest(ctx context.Context, r *Request) context.Context {
	ctx = tracing.ExtractGRPCMetadata(ctx)
	if r == nil {
		return tracing.BeginRequestAttribution(ctx, "")
	}
	if len(r.traceHeaders) > 0 {
		ctx = otel.GetTextMapPropagator().Extract(ctx, propagation.HeaderCarrier(r.traceHeaders))
	}
	id, _ := metadata.GetLowerCaseHeaderValue(r.Headers, metadata.FlowFairnessIDKey)
	return tracing.BeginRequestAttribution(ctx, id)
}

// maxBaggageAttributeValueLen caps a recorded baggage value in bytes. Baggage is
// client-controlled, and the W3C limit applies to the whole header, not one entry.
const maxBaggageAttributeValueLen = 256

// baggageAttributes returns the baggage entries in ctx whose key is in keys as
// span attributes named after the key.
func baggageAttributes(ctx context.Context, keys []string) []attribute.KeyValue {
	if len(keys) == 0 {
		return nil
	}

	bag := baggage.FromContext(ctx)
	var attrs []attribute.KeyValue
	for _, key := range keys {
		member := bag.Member(key)
		if member.Key() == "" {
			continue
		}
		value := member.Value()
		if len(value) > maxBaggageAttributeValueLen {
			end := maxBaggageAttributeValueLen
			for end > 0 && !utf8.RuneStart(value[end]) {
				end--
			}
			value = value[:end]
		}
		attrs = append(attrs, attribute.String(key, value))
	}
	return attrs
}

// terminationCause classifies a stream that ended without completing. ctxErr is the request
// context's error, which is non-nil once Envoy has torn the stream down under the EPP.
func terminationCause(reqCtx *RequestContext, ctxErr error) fwkrh.TerminationCause {
	switch {
	case reqCtx.requestState == requestEvicted:
		return fwkrh.TerminationCauseEvicted
	case reqCtx.answered:
		return fwkrh.TerminationCauseAnswered
	case reqCtx.requestState == requestResponseProcessingSkipped:
		return fwkrh.TerminationCauseNotObserved
	case ctxErr != nil:
		return fwkrh.TerminationCauseClientDisconnect
	default:
		return fwkrh.TerminationCauseError
	}
}

// sendImmediateResponse sends resp, which ends the request at Envoy. A send that fails on a
// cancelled stream returns the context error. Any other failure is logged and returned as
// an Unknown status.
func sendImmediateResponse(ctx context.Context, srv extProcPb.ExternalProcessor_ProcessServer, logger logr.Logger, resp *extProcPb.ProcessingResponse) error {
	if err := srv.Send(resp); err != nil {
		if ctx.Err() == context.Canceled {
			logger.V(logutil.DEBUG).Info("Request stream cancelled while sending response")
			return ctx.Err()
		}
		logger.Error(err, "Send failed")
		return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
	}
	return nil
}

// grpcStatusFromTrailers returns the grpc-status value the response trailers
// carry, or "" when they carry none.
func grpcStatusFromTrailers(trailers *extProcPb.HttpTrailers) string {
	for _, header := range trailers.GetTrailers().GetHeaders() {
		if header.GetKey() == grpcframe.HeaderStatus {
			return envoy.GetHeaderValue(header)
		}
	}
	return ""
}

// setGRPCStatusError records a non-OK grpc-status the way an HTTP error status
// is recorded: the mapped HTTP status classifies the request's error code, and
// the stream's termination is an error rather than a natural end.
func setGRPCStatusError(reqCtx *RequestContext, grpcStatus string) {
	if reqCtx.responseStatusCode == "" {
		reqCtx.responseStatusCode = errcommon.ModelServerStatusCode(
			strconv.Itoa(grpcframe.HTTPStatus(grpcStatus)))
	}
	reqCtx.TerminationCause = fwkrh.TerminationCauseError
}

// Values of the outcome label on llm_d_epp_request_outcome_total.
const (
	outcomeCompleted = "completed"
	outcomeRejected  = "rejected"
	outcomeEvicted   = "evicted"
	outcomeCancelled = "cancelled"
	outcomeFailed    = "failed"
	outcomeDeferred  = "deferred"
)

// AnswerReasonCacheMiss is the AnswerReason of a conditional-decode request
// that no decode worker can serve from its KV cache.
const AnswerReasonCacheMiss = "cache_miss"

// requestOutcome reports how a request ended. ok is false when the EPP did not
// see the ending: no body was received, or the route skipped response processing.
// A request dropped before dispatch carries a rejected-* reason header, so its
// reason label matches what the client received.
func requestOutcome(reqCtx *RequestContext, err, ctxErr error) (outcome, reason string, ok bool) {
	if !reqCtx.bodyReceived || reqCtx.requestState == requestResponseProcessingSkipped {
		return "", "", false
	}
	switch {
	case reqCtx.requestState == requestEvicted:
		return outcomeEvicted, string(reqCtx.requestDroppedReason), true
	case err != nil:
		if e, isErr := err.(errcommon.Error); isErr {
			if dropped := e.Headers[errcommon.RequestDroppedReasonHeaderKey]; dropped != "" {
				if dropped == string(errcommon.RequestDroppedReasonContextCancelled) {
					return outcomeCancelled, dropped, true
				}
				return outcomeRejected, dropped, true
			}
		}
		return outcomeFailed, errcommon.CanonicalCode(err), true
	case reqCtx.responseStatusCode != "":
		return outcomeFailed, reqCtx.responseStatusCode, true
	case reqCtx.answered:
		return outcomeDeferred, reqCtx.AnswerReason, true
	case reqCtx.responseComplete:
		if reqCtx.TerminationCause == fwkrh.TerminationCauseError {
			return outcomeFailed, errcommon.ModelServerError, true
		}
		return outcomeCompleted, "", true
	case ctxErr != nil:
		return outcomeCancelled, "", true
	default:
		return outcomeFailed, errcommon.Unknown, true
	}
}

func extractFairnessAndPriority(reqCtx *RequestContext) (string, string) {
	if reqCtx == nil {
		return reqcommon.DefaultFairnessID, "0"
	}
	fairnessID := reqcommon.DefaultFairnessID
	if reqCtx.SchedulingRequest != nil && reqCtx.SchedulingRequest.FairnessID != "" {
		fairnessID = reqCtx.SchedulingRequest.FairnessID
	}
	priority := strconv.Itoa(reqCtx.Priority)
	return fairnessID, priority
}

func (s *StreamingServer) putBuffer(buf *bytes.Buffer) {
	buf.Reset()
	if s.poolKeeps(buf) {
		s.bufferPool.Put(buf)
	}
}

// poolKeeps reports whether putBuffer returns buf to the pool. The request body
// handler relies on this rule: RawBody takes the memory of a buffer the pool
// does not keep, so such a buffer must never be reused.
func (s *StreamingServer) poolKeeps(buf *bytes.Buffer) bool {
	return s.maxPoolBufferSize == 0 || buf.Cap() <= s.maxPoolBufferSize
}

func (s *StreamingServer) Process(srv extProcPb.ExternalProcessor_ProcessServer) error {
	ctx := srv.Context()

	// Start tracing span for the request
	tracer := tracing.Tracer("llm-d-router/pkg/epp/handlers")
	// The server span is started in the RequestHeaders branch, once the upstream
	// trace context carried in the incoming headers is available, so the EPP span
	// joins the caller's trace instead of starting a disconnected root.
	var span trace.Span
	defer func() {
		if span != nil {
			span.End()
		}
	}()

	logger := log.FromContext(ctx)
	loggerTrace := logger.V(logutil.TRACE)
	loggerTrace.Info("Processing")

	// Create request context to share states during life time of an HTTP request.
	// See https://github.com/envoyproxy/envoy/issues/17540.
	reqCtx := &RequestContext{
		EmitEndpointScores: s.emitEndpointScores,
		requestState:       requestReceived,
		apiSurface:         reqcommon.APISurfaceUnknown,
		Request: &Request{
			Metadata: make(map[string]any),
		},
		Response: &Response{},
	}
	defer func() {
		// Finalize observations before detector cleanup and span.End.
		if !reqCtx.responseHeadersReceivedAt.IsZero() {
			reqCtx.recordToolCallingResponse(span)
		}
		reqCtx.clearToolCallingResponseDetectors()
	}()

	// Request-phase failures (parser resolution, body parsing, admission
	// rejection) leave the switch before the success path, so both call this.
	// Flow-control rejections carry the queue wait and are the slowest samples;
	// dropping them would bias the histogram low.
	recordRequestProcessing := sync.OnceFunc(func() {
		if !reqCtx.RequestReceivedTimestamp.IsZero() {
			metrics.RecordRequestProcessingLatency(reqCtx.apiSurface, time.Since(reqCtx.RequestReceivedTimestamp))
		}
	})

	// Record EPP response processing latency once when the stream ends. Using a
	// defer (rather than emitting on end-of-stream) ensures aborted streams
	// (client cancel or upstream error before EOS) are also recorded, so the
	// metric is not biased toward fully streamed responses. The guard skips
	// requests that never reached the response phase.
	defer func() {
		if reqCtx.responseProcessingDuration > 0 {
			metrics.RecordResponseProcessingLatency(reqCtx.apiSurface, reqCtx.responseProcessingDuration)
		}
	}()

	var buf *bytes.Buffer
	defer func() {
		if buf != nil {
			s.putBuffer(buf)
		}
	}()
	var reserved int64
	var reservation *requestBodyReservation
	releaseBody := func() {
		if reservation != nil {
			reservation.release()
			reservation = nil
		}
		if reserved > 0 && s.requestBodyBudget != nil {
			s.requestBodyBudget.release(reserved)
			reserved = 0
		}
	}
	defer releaseBody()

	var bodyTimer *time.Timer
	var bodyTimeoutC <-chan time.Time
	if s.requestBodyTimeout > 0 {
		bodyTimer = time.NewTimer(s.requestBodyTimeout)
		bodyTimeoutC = bodyTimer.C
	}
	stopBodyTimer := func() {
		if bodyTimer != nil {
			bodyTimer.Stop()
			bodyTimer = nil
		}
		bodyTimeoutC = nil
	}
	defer stopBodyTimer()

	var headersReceived bool
	var requestEnded bool
	var respBody []byte
	var evictionRequestID string

	// Start a single reader goroutine for the lifetime of the stream.
	// Using an unbuffered handoff bounds in-flight decoded chunks to one per stream
	// so bursts of large uploads cannot pile up extra frames ahead of budget checks.
	recvCh := make(chan recvResult)
	readerDone := make(chan struct{})
	defer close(readerDone)
	streamDone := srv.Context().Done()
	go func() {
		for {
			req, err := srv.Recv()
			select {
			case recvCh <- recvResult{req: req, err: err}:
			case <-readerDone:
				return
			case <-streamDone:
				return
			}
			if err != nil {
				return
			}
		}
	}()

	// evictCh starts nil — selecting on a nil channel blocks forever.
	// After scheduling, it is set to the eviction channel, dynamically
	// enabling eviction listening.
	var evictCh chan struct{}

	// Create error handling var as each request should only report once for
	// error metrics. This doesn't cover the error "Cannot receive stream request" because
	// such errors might happen even though response is processed.
	var err error
	defer func() {
		// Clean up eviction channel registration on exit.
		if s.evictionLookup != nil && evictionRequestID != "" {
			s.evictionLookup.Deregister(evictionRequestID)
		}
		fairnessID, priority := extractFairnessAndPriority(reqCtx)
		if reqCtx.responseStatusCode != "" {
			metrics.RecordRequestErrCounter(ctx, reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, reqCtx.responseStatusCode)
		} else if err != nil {
			metrics.RecordRequestErrCounter(ctx, reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, errcommon.CanonicalCode(err))
		}
		if outcome, reason, ok := requestOutcome(reqCtx, err, ctx.Err()); ok {
			metrics.RecordRequestOutcome(reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, outcome, reason)
		}
		if span != nil {
			if err != nil {
				span.RecordError(err)
				span.SetStatus(otelcodes.Error, err.Error())
			} else if reqCtx.responseStatusCode != "" {
				span.SetStatus(otelcodes.Error, reqCtx.responseStatusCode)
			}
		}
		if reqCtx.runningRequestsGauge != nil {
			reqCtx.runningRequestsGauge.Dec()
		}

		// If we scheduled a pod (TargetPod != nil) but never marked the response  as complete (e.g. error, disconnect,
		// panic), force the completion hooks to run.
		if reqCtx.TargetPod != nil && !reqCtx.responseComplete {
			reqCtx.TerminationCause = terminationCause(reqCtx, ctx.Err())
			// Use a fresh context as the request context might be canceled (Client Disconnect).
			// We only need logging from the original context.
			cleanupCtx := log.IntoContext(context.Background(), logger)
			s.director.HandleResponseBody(cleanupCtx, reqCtx, true)
		}
	}()

	for {
		var req *extProcPb.ProcessingRequest
		var recvErr error

		// Main select: listen for incoming messages, eviction signals, and context cancellation.
		// evictCh is nil until scheduling completes, so the eviction case blocks forever until then.
		select {
		case result := <-recvCh:
			req = result.req
			recvErr = result.err
		case <-bodyTimeoutC:
			stopBodyTimer()
			err = errcommon.Error{
				Code: errcommon.RequestTimeout,
				Msg:  fmt.Sprintf("request body not received within %s", s.requestBodyTimeout),
			}
			recordRequestProcessing()
			return sendRequestError(ctx, srv, reqCtx, logger, err)
		case <-evictCh:
			// Skip if the response already completed — sending ImmediateResponse
			// after the final body chunk would be a protocol violation.
			if reqCtx.responseComplete {
				logger.V(logutil.DEBUG).Info("Eviction signal received but response already complete, ignoring",
					"requestID", evictionRequestID)
				evictCh = nil // prevent closed channel from firing repeatedly
				continue
			}
			// Eviction triggered — transition to evicted state and let the state machine send the response.
			logger.Info("Request evicted by flow control", "requestID", evictionRequestID)
			reqCtx.requestState = requestEvicted
			if s.evictionLookup != nil {
				reqCtx.requestDroppedReason = s.evictionLookup.GetReason(evictionRequestID)
			}
			if sendErr := reqCtx.updateStateAndSendIfNeeded(srv, logger, span); sendErr != nil {
				return sendErr
			}
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}

		if recvErr == io.EOF || status.Code(recvErr) == codes.Canceled {
			return nil
		}
		if recvErr != nil {
			return status.Errorf(codes.Unknown, "cannot receive stream request: %v", recvErr)
		}

		// An in-process caller can pass a typed nil in the request oneof.
		switch req.GetRequest() {
		case (*extProcPb.ProcessingRequest_RequestHeaders)(nil), (*extProcPb.ProcessingRequest_RequestBody)(nil),
			(*extProcPb.ProcessingRequest_RequestTrailers)(nil), (*extProcPb.ProcessingRequest_ResponseHeaders)(nil),
			(*extProcPb.ProcessingRequest_ResponseBody)(nil), (*extProcPb.ProcessingRequest_ResponseTrailers)(nil):
			return status.Error(codes.InvalidArgument, "missing ext-proc request message")
		}

		switch v := req.GetRequest().(type) {
		case *extProcPb.ProcessingRequest_RequestHeaders:
			if headersReceived || requestEnded || buf != nil {
				err = errcommon.Error{Code: errcommon.BadRequest, Msg: "unexpected request headers"}
				break
			}
			headersReceived = true
			reqCtx.Request.populateFromEnvoyHeaders(v)
			// Capture the client API before routing or rendering can rewrite the path.
			reqCtx.apiSurface = reqcommon.DetectAPISurface(reqCtx.Request.Headers[":path"])
			reqCtx.Request.ID = uuid.NewString()
			requestID := reqCtx.Request.Headers[reqcommon.RequestIDHeaderKey]
			if len(requestID) == 0 {
				requestID = reqCtx.Request.ID
				loggerTrace.Info("RequestID header is not found in the request, generated a request id")
				reqCtx.Request.Headers[reqcommon.RequestIDHeaderKey] = requestID
			}
			reqCtx.xRequestID = requestID
			logger = logger.WithValues(reqcommon.RequestIDHeaderKey, requestID, logKeyEPPRequestID, reqCtx.Request.ID)
			ctx = log.IntoContext(ctx, logger)

			// Re-parent the server span to the upstream trace context (e.g. the
			// traceparent set by the client or the Gateway) carried in the incoming
			// headers, then start it. The headers are only available here, so the span
			// cannot be started at the top of Process without orphaning the trace.
			ctx = extractTraceContextFromRequest(ctx, reqCtx.Request)
			reqCtx.Request.traceHeaders = nil
			ctx, span = tracer.Start(ctx, "request",
				trace.WithSpanKind(trace.SpanKindServer),
			)
			if span.IsRecording() {
				// Baggage attributes go first: a later duplicate key wins, so a client
				// cannot replace an attribute the EPP sets.
				if attrs := baggageAttributes(ctx, s.traceBaggageKeys); len(attrs) > 0 {
					span.SetAttributes(attrs...)
				}
				span.SetAttributes(semconv.LLMDEPPAPISurface(reqCtx.apiSurface.String()))
				tracing.AttributeRequest(ctx, span)
			}

			// Tag every log line of this request with the trace it belongs to.
			ctx = tracing.LoggerWithSpanContext(ctx, span)
			logger = log.FromContext(ctx)
			loggerTrace = logger.V(logutil.TRACE)
			logger.V(logutil.DEFAULT).Info("EPP received request") // Request ID and trace fields are logged as logger context values.

			if v.RequestHeaders.GetEndOfStream() {
				requestEnded = true
				stopBodyTimer()
			}
			err = s.HandleRequestHeaders(ctx, reqCtx, v)
		case *extProcPb.ProcessingRequest_RequestBody, *extProcPb.ProcessingRequest_RequestTrailers:
			if requestEnded {
				err = errcommon.Error{Code: errcommon.BadRequest, Msg: "unexpected request message after end of body"}
				break
			}
			// Request trailers end the body: Envoy then sends the last body chunk without EndOfStream.
			trailers := req.GetRequestTrailers() != nil
			chunk := req.GetRequestBody().GetBody()
			loggerTrace.Info("Incoming body chunk", "EoS", req.GetRequestBody().GetEndOfStream(), "trailers", trailers)
			if buf == nil {
				buf = s.bufferPool.Get().(*bytes.Buffer)
				buf.Reset()
			}
			if s.maxRequestBodySize > 0 && len(chunk) > s.maxRequestBodySize-buf.Len() {
				err = errcommon.Error{
					Code: errcommon.PayloadTooLarge,
					Msg:  fmt.Sprintf("request body exceeds the %d-byte limit", s.maxRequestBodySize),
				}
				break
			}
			if s.requestBodyBudget != nil && len(chunk) > 0 {
				if !s.requestBodyBudget.tryReserve(int64(len(chunk))) {
					err = rejectRequestBodyBudget()
					break
				}
				reserved += int64(len(chunk))
			}
			// In the stream case, we can receive multiple request bodies.
			buf.Write(chunk)
			if rb := req.GetRequestBody(); rb != nil {
				rb.Body = nil
			}

			// Message is buffered, we can read and decode.
			if req.GetRequestBody().GetEndOfStream() || trailers {
				requestEnded = true
				stopBodyTimer()
				loggerTrace.Info("decoding")
				reqCtx.Request.Metadata = envoy.ExtractMetadataValues(req)
				inboundBody := buf.Bytes()
				if !s.poolKeeps(buf) {
					// putBuffer drops this buffer, so RawBody takes its memory.
					// Parsers and the Director replace RawBody on a rewrite and never
					// write into it, so inboundBody stays the comparison baseline.
					reqCtx.Request.RawBody = inboundBody
					buf = nil
				} else {
					// RawBody is a copy so the pooled buffer can be reused.
					reqCtx.Request.RawBody = make([]byte, len(inboundBody))
					copy(reqCtx.Request.RawBody, inboundBody)
				}

				// Body stream complete. Capture raw size for flow control.
				reqCtx.RequestSize = len(inboundBody)
				reqCtx.bodyReceived = true

				parser, resolveErr := s.getOrResolveParser(reqCtx)
				if resolveErr != nil {
					err = errcommon.Error{Code: errcommon.BadRequest, Msg: resolveErr.Error()}
					break
				}
				var apiType reqcommon.APIType
				hasToolCallingAPI := false
				if s.toolCallingTelemetryEnabled {
					apiType, hasToolCallingAPI = toolCallingAPIForPath(fwkrequest.GetRequestPath(reqCtx.Request.Headers))
				}
				before := time.Now()
				parseResult, parseErr := parser.ParseRequest(ctx, reqCtx.Request.RawBody, reqCtx.Request.Headers)
				metrics.RecordPluginProcessingLatency(fwkrh.RequestParsingExtensionPoint, parser.TypedName().Type, parser.TypedName().Name, time.Since(before))
				var inboundToolSnapshot toolcalling.RequestSnapshot
				hasInboundToolSnapshot := false
				if hasToolCallingAPI {
					if parseErr == nil && parseResult.JSONValidated {
						inboundToolSnapshot, err = toolcalling.CaptureValidatedRequestJSON(apiType, inboundBody)
					} else {
						inboundToolSnapshot, err = toolcalling.CaptureRequestJSON(apiType, inboundBody)
					}
					if err != nil {
						// A malformed body has no trustworthy field snapshot. The
						// request parser controls the client error response.
						hasToolCallingAPI = false
					} else {
						hasInboundToolSnapshot = true
					}
				}
				if parseErr != nil {
					err = errcommon.Error{Code: errcommon.BadRequest, Msg: parseErr.Error()}
					if hasInboundToolSnapshot {
						var statuses []toolcalling.FieldStatus
						var fieldErr *fwkrh.RequestFieldError
						if errors.As(parseErr, &fieldErr) {
							field, _, _ := strings.Cut(fieldErr.Field, ".")
							statuses = toolcalling.RejectedFieldStatuses(inboundToolSnapshot, toolcalling.Field(field))
						}
						metrics.RecordToolCallingFieldStatuses(toolcalling.ComponentEPP, toolcalling.DirectionRequest, statuses)
						if span != nil {
							span.SetAttributes(inboundToolSnapshot.SpanAttributes(statuses)...)
						}
					}
					break
				}

				if s.toolCallingTelemetryEnabled {
					ctx = toolcalling.WithTelemetryEnabled(ctx)
				}
				directorCtx := ctx
				if hasInboundToolSnapshot {
					directorCtx = toolcalling.WithRequestSnapshot(directorCtx, inboundBody, inboundToolSnapshot)
				}
				if reserved > 0 && s.requestBodyBudget != nil {
					reservation = s.requestBodyBudget.newReservation(reserved)
					reserved = 0
					directorCtx = fwkrequest.WithRequestBodyRetention(directorCtx, reservation.retain)
				}
				reqCtx, err = s.director.HandleRequest(directorCtx, reqCtx, parseResult.Body)
				// The Director may resolve agent identity after this request span opened.
				tracing.AttributeRequest(ctx, span)
				if err != nil {
					if hasInboundToolSnapshot && span != nil {
						span.SetAttributes(inboundToolSnapshot.SpanAttributes(nil)...)
					}
					break
				}

				if hasToolCallingAPI && hasInboundToolSnapshot {
					reqCtx.toolCallingSurface = apiType
					reqCtx.toolCallingRequest = inboundToolSnapshot.Summary().ToolCallingPresent &&
						(apiType == reqcommon.APITypeChatCompletions || apiType == reqcommon.APITypeMessages)
					statuses, compareErr := compareEPPToolCallingSnapshotToBody(apiType, inboundToolSnapshot, inboundBody, reqCtx.Request.RawBody)
					if compareErr != nil {
						logger.Error(compareErr, "Error comparing tool-calling request fields")
					}
					metrics.RecordToolCallingFieldStatuses(toolcalling.ComponentEPP, toolcalling.DirectionRequest, statuses)
					if span != nil {
						span.SetAttributes(inboundToolSnapshot.SpanAttributes(statuses)...)
					}
				}
				// The response phase can last for the whole generation, so return
				// the buffer here unless the tool-calling snapshot in ctx still
				// references its bytes. A buffer above the pool cap is already nil.
				if buf != nil {
					if hasInboundToolSnapshot {
						buf.Reset()
					} else {
						s.putBuffer(buf)
						buf = nil
					}
				}

				if reqCtx.HasAnswer() {
					recordRequestProcessing()
					// TargetPod stays set and the response is not marked complete, so the
					// deferred cleanup releases per-request plugin state on return, with
					// TerminationCauseAnswered. request_total does not count the answer.
					// Envoy applies grpc_status to a gRPC request only. Without it Envoy
					// derives UNKNOWN from the HTTP status, which a gRPC caller reads as a
					// failure.
					resp := envoy.BuildImmediateResponse(reqCtx.AnswerStatus, nil, nil,
						&extProcPb.GrpcStatus{Status: uint32(codes.FailedPrecondition)})
					if sendErr := sendImmediateResponse(ctx, srv, logger, resp); sendErr != nil {
						// A cancelled stream ends as cancelled, so it is not a request error.
						if !errors.Is(sendErr, context.Canceled) {
							err = sendErr
						}
						return sendErr
					}
					reqCtx.answered = true
					logger.V(logutil.DEFAULT).Info("Answered request without forwarding", "status", reqCtx.AnswerStatus, "reason", reqCtx.AnswerReason)
					return nil
				}

				// After scheduling, look up the eviction channel for eviction support.
				// Setting evictCh from nil to a real channel dynamically enables the
				// eviction case in the main select.
				if s.evictionLookup != nil {
					evictionRequestID = reqCtx.Request.ID
					evictCh = s.evictionLookup.Get(evictionRequestID)
				}

				if reqCtx.SchedulingRequest != nil && reqCtx.SchedulingRequest.Body != nil {
					reqCtx.ModelServerStreaming = reqCtx.SchedulingRequest.Body.Stream
				}
				reqCtx.opaqueResponse = parseResult.OpaqueResponse
				reqCtx.observeBatchPrefill = parseResult.ObserveBatchPrefill

				reqCtx.reqHeaderResp = s.generateRequestHeaderResponse(ctx, reqCtx)
				reqCtx.Request.inboundHeaders = nil
				reqCtx.Request.duplicateInbound = nil
				reqCtx.reqBodyResp = envoy.GenerateRequestBodyResponses(reqCtx.Request.RawBody, !trailers)
				if trailers {
					reqCtx.reqBodyResp = append(reqCtx.reqBodyResp, &extProcPb.ProcessingResponse{
						Response: &extProcPb.ProcessingResponse_RequestTrailers{RequestTrailers: &extProcPb.TrailersResponse{}},
					})
				}
				fairnessID, priority := extractFairnessAndPriority(reqCtx)
				metrics.RecordRequestCounter(reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, reqCtx.Priority)
				metrics.RecordRequestSizes(reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, reqCtx.RequestSize)

				if parseResult.SkipResponseProcessing {
					reqCtx.requestState = requestResponseProcessingSkipped
				}

				recordRequestProcessing()
			}
		case *extProcPb.ProcessingRequest_ResponseHeaders:
			// Overwrites the request-phase value on purpose. Response-received plugins
			// read this through Response.ReqMetadata to learn which endpoint actually
			// served the request, and Envoy only reports that at the response phase.
			reqCtx.Request.Metadata = envoy.ExtractMetadataValues(req)
			respHeadersReceivedAt := time.Now()
			reqCtx.Response.inboundPopulated = false
			meta := reqCtx.Response.populateFromEnvoyHeaders(v, loggerTrace)
			if meta.statusCode != "" {
				reqCtx.responseStatusCode = meta.statusCode
			}
			if meta.isEventStream {
				reqCtx.ModelServerStreaming = true
				reqCtx.toolCallingResponseEventStream = true
				if loggerTrace.Enabled() {
					loggerTrace.Info("model server is streaming response")
				}
			}
			// A gRPC response that fails before streaming a frame is
			// trailers-only: its grpc-status arrives in the headers, and no
			// trailers message follows. Classify it here so the request is
			// counted like the HTTP status the code maps to.
			if meta.grpcStatus != "" {
				reqCtx.ResponseGRPCStatus = meta.grpcStatus
				if meta.grpcStatus != grpcframe.StatusOK {
					setGRPCStatusError(reqCtx, meta.grpcStatus)
				}
			}
			reqCtx.requestState = responseReceived
			reqCtx = s.HandleResponseHeaders(ctx, reqCtx, v)
			reqCtx.respHeaderResp = s.generateResponseHeaderResponse(reqCtx)
			reqCtx.Response.inboundHeaders = nil
			reqCtx.Response.duplicateInbound = nil
			reqCtx.responseHeadersReceivedAt = respHeadersReceivedAt
			// A trailers-only response, such as a gRPC error, ends with its headers and no body message follows.
			// An opaque response completes here so its parser still gets the final call with an empty body.
			if v.ResponseHeaders.GetEndOfStream() && reqCtx.opaqueResponse {
				reqCtx.responseComplete = true
				reqCtx.ResponseCompleteTimestamp = respHeadersReceivedAt
				s.HandleResponseBody(ctx, reqCtx, nil, true)
				// No body response follows, so the headers response carries the final dynamic metadata.
				reqCtx.respHeaderResp.DynamicMetadata = reqCtx.Response.DynamicMetadata
			}
			reqCtx.responseProcessingDuration += time.Since(respHeadersReceivedAt)

		case *extProcPb.ProcessingRequest_ResponseBody:
			endOfStream := v.ResponseBody.GetEndOfStream()
			chunk := v.ResponseBody.GetBody()

			switch {
			case reqCtx.ModelServerStreaming:
				upstreamChunk := chunk
				respBodyStart := time.Now()
				if endOfStream {
					reqCtx.responseComplete = true
					reqCtx.ResponseCompleteTimestamp = time.Now()
				}
				reqCtx.observeToolCallingResponse(upstreamChunk, endOfStream, false, span)
				s.HandleResponseBody(ctx, reqCtx, chunk, endOfStream)
				chunk = reqCtx.dropRequestedUsageFrame(upstreamChunk, endOfStream)
				// Rewrite the model name in response body back to the original client-facing name.
				chunk = reqCtx.rewriteStreamedModelName(chunk, endOfStream)
				// For streaming response, we send response chunk back to envoy every time we received it.
				reqCtx.respBodyResp = generateResponseBodyResponses(chunk, endOfStream, reqCtx.Response.DynamicMetadata)
				reqCtx.responseProcessingDuration += time.Since(respBodyStart)
			case reqCtx.opaqueResponse:
				respBodyStart := time.Now()
				reqCtx.ResponseSize += len(chunk)
				if reqCtx.FirstTokenTimestamp.IsZero() && len(chunk) > 0 {
					reqCtx.FirstTokenTimestamp = respBodyStart
				}
				reqCtx.observeToolCallingResponse(chunk, endOfStream, false, span)
				if endOfStream {
					reqCtx.responseComplete = true
					reqCtx.ResponseCompleteTimestamp = respBodyStart
					s.HandleResponseBody(ctx, reqCtx, nil, true)
				}
				reqCtx.respBodyResp = generateResponseBodyResponses(chunk, endOfStream, reqCtx.Response.DynamicMetadata)
				reqCtx.responseProcessingDuration += time.Since(respBodyStart)
			default:
				respBody = append(respBody, chunk...)
				if endOfStream {
					s.finishResponse(ctx, reqCtx, respBody, reqCtx.ModelServerStreaming, true, span)
				}
			}
		case *extProcPb.ProcessingRequest_ResponseTrailers:
			// A non-zero grpc-status indicates a gRPC error. Record the error cause and
			// the mapped HTTP status before finishResponse marks the response complete,
			// so the end-of-stream record is not reported as a natural termination and
			// the request is counted like the HTTP status the code maps to.
			// More info: https://chromium.googlesource.com/external/github.com/grpc/grpc/+/HEAD/doc/PROTOCOL-HTTP2.md#responses
			if grpcStatus := grpcStatusFromTrailers(v.ResponseTrailers); grpcStatus != "" {
				reqCtx.ResponseGRPCStatus = grpcStatus
				if grpcStatus != grpcframe.StatusOK {
					setGRPCStatusError(reqCtx, grpcStatus)
				}
			}
			wasComplete := reqCtx.responseComplete
			s.finishResponse(ctx, reqCtx, respBody, reqCtx.ModelServerStreaming, false, span)
			// Trailers end a stream whose last body chunk had no end of stream, so
			// the line dropRequestedUsageFrame still holds is forwarded here, behind
			// any model-name prefix held back from the chunk before it.
			if reqCtx.ModelServerStreaming {
				held := reqCtx.dropRequestedUsageFrame(nil, true)
				if len(held) > 0 || len(reqCtx.modelNameRewriteCarry) > 0 {
					pending := reqCtx.rewriteStreamedModelName(held, true)
					reqCtx.respBodyResp = generateResponseBodyResponses(pending, false, reqCtx.Response.DynamicMetadata)
				}
			}
			reqCtx.respTrailerResp = &extProcPb.ProcessingResponse{
				Response: &extProcPb.ProcessingResponse_ResponseTrailers{
					ResponseTrailers: &extProcPb.TrailersResponse{},
				},
			}
			// Streaming responses ended by trailers with no held body bytes emit no
			// body response here, so carry end-of-stream dynamic metadata on trailers.
			if !wasComplete && len(reqCtx.respBodyResp) == 0 && reqCtx.Response.DynamicMetadata != nil {
				reqCtx.respTrailerResp.DynamicMetadata = reqCtx.Response.DynamicMetadata
			}
		default:
			return status.Error(codes.InvalidArgument, "missing ext-proc request message")
		}

		// Handle the err and fire an immediate response.
		if err != nil {
			recordRequestProcessing()
			return sendRequestError(ctx, srv, reqCtx, logger, err)
		}
		loggerTrace.Info("checking", "request state", reqCtx.requestState)
		if err := reqCtx.updateStateAndSendIfNeeded(srv, logger, span); err != nil {
			return err
		}
		if reqCtx.requestState == bodyRequestResponsesComplete {
			releaseBody()
		}
		if reqCtx.requestState == requestResponseProcessingSkipped {
			// A header-time skip (e.g. a WebSocket upgrade) never reaches the body
			// phase, so the request-processing latency is recorded here. OnceFunc
			// keeps the body-phase skip from recording twice.
			recordRequestProcessing()
			logger.V(logutil.DEFAULT).Info("EPP skipped response interception, routed request",
				"targetEndpoint", reqCtx.TargetEndpoint,
				"targetModel", reqCtx.TargetModelName)
			// Gracefully close the gRPC stream to stop external processing for this request.
			// This ensures Envoy continues with the request without calling further phases.
			// See: https://github.com/envoyproxy/envoy/blob/0533de0acca281110945e5726bbb306fbb12bde5/api/envoy/service/ext_proc/v3/external_processor.proto#L40-L41
			return nil
		}
		if reqCtx.requestState == requestAnsweredLocal {
			// Request fully answered locally (e.g. GET /v1/models); close the gRPC stream without routing.
			// The inference request counter and size histogram are not recorded: the request
			// carries no model name or body, so the samples would not describe inference traffic.
			recordRequestProcessing()
			return nil
		}
	}
}

func sendRequestError(ctx context.Context, srv extProcPb.ExternalProcessor_ProcessServer, reqCtx *RequestContext, logger logr.Logger, requestErr error) error {
	if ctx.Err() == context.Canceled {
		logger.V(logutil.DEBUG).Info("Request stream cancelled")
		return ctx.Err()
	}
	logger.Error(requestErr, "Failed to process request")
	resp, err := envoy.BuildErrResponse(requestErr, reqCtx.apiType(), reqCtx.requestID())
	if err != nil {
		return err
	}
	return sendImmediateResponse(ctx, srv, logger, resp)
}

// finishResponse ensures all post-response logic, such as metric recording
// and state updates, is executed exactly once for the request lifecycle.
func (s *StreamingServer) finishResponse(ctx context.Context, reqCtx *RequestContext, body []byte, modelStreaming bool, setEos bool, span trace.Span) {
	// Return early if the response has already been finished to prevent
	// duplicate execution of side effects and metrics.
	if reqCtx.responseComplete {
		return
	}

	start := time.Now()
	reqCtx.responseComplete = true
	reqCtx.ResponseCompleteTimestamp = time.Now()
	reqCtx.observeToolCallingResponse(body, true, false, span)
	reqCtx = s.HandleResponseBody(ctx, reqCtx, body, true)
	if !modelStreaming {
		// Rewrite the model name in response body back to the original client-facing name.
		body, _ = reqCtx.rewriteModelName(body)
		// For non-streaming response, we send response back to envoy after receiving all the response body.
		reqCtx.respBodyResp = generateResponseBodyResponses(body, setEos, reqCtx.Response.DynamicMetadata)
	}
	if modelStreaming || reqCtx.opaqueResponse || reqCtx.responseHeadersReceivedAt.IsZero() {
		reqCtx.responseProcessingDuration += time.Since(start)
	} else {
		// Supersedes the header slice already accumulated: the interval since the
		// response headers arrived covers it and the body wait in between.
		reqCtx.responseProcessingDuration = time.Since(reqCtx.responseHeadersReceivedAt)
	}
}

func (r *RequestContext) observeToolCallingResponse(body []byte, endOfStream, forwarded bool, span trace.Span) {
	if r == nil || !r.toolCallingRequest || r.toolCallingResponseRecorded || span == nil || !span.IsRecording() {
		return
	}
	detector, present := &r.toolCallingUpstreamDetector, &r.toolCallingUpstreamPresent
	if forwarded {
		// Include inspection cost in response processing without timing the Send call.
		start := time.Now()
		defer func() { r.responseProcessingDuration += time.Since(start) }()
		detector, present = &r.toolCallingForwardedDetector, &r.toolCallingForwardedPresent
	}
	if *detector == nil {
		responseDetector, err := toolcalling.NewResponseDetector(r.toolCallingSurface, r.toolCallingResponseEventStream)
		if err != nil {
			return
		}
		*detector = responseDetector
	}
	*present = (*detector).Observe(body, endOfStream)
}

func (r *RequestContext) recordToolCallingResponse(span trace.Span) {
	if r == nil || !r.toolCallingRequest || r.toolCallingResponseRecorded || span == nil || !span.IsRecording() {
		return
	}
	r.toolCallingResponseRecorded = true
	span.SetAttributes((toolcalling.ResponseSummary{
		ToolCallingRequested:         true,
		UpstreamToolCallPresent:      r.toolCallingUpstreamPresent,
		ForwardedToolCallPresent:     r.toolCallingForwardedPresent,
		UpstreamDetectionIncomplete:  !r.responseComplete || r.toolCallingUpstreamDetector.DetectionIncomplete(),
		ForwardedDetectionIncomplete: !r.toolCallingForwardedComplete || r.toolCallingForwardedDetector.DetectionIncomplete(),
	}).SpanAttributes()...)
}

func (r *RequestContext) clearToolCallingResponseDetectors() {
	if r == nil {
		return
	}
	if r.toolCallingUpstreamDetector != nil {
		r.toolCallingUpstreamDetector.Close()
		r.toolCallingUpstreamDetector = nil
	}
	if r.toolCallingForwardedDetector != nil {
		r.toolCallingForwardedDetector.Close()
		r.toolCallingForwardedDetector = nil
	}
}

// modelNameRewriter precomputes the JSON model-field needles for one request and
// reuses a scratch buffer across response chunks when target and incoming names differ
// in length. Returned slices may alias body or the scratch buffer and stay valid until
// the next rewrite call.
type modelNameRewriter struct {
	targetModel   string
	incomingModel string
	compactOld    []byte
	compactNew    []byte
	spacedOld     []byte
	spacedNew     []byte
	buf           []byte
}

func (r *modelNameRewriter) init(targetModel, incomingModel string) {
	r.targetModel = targetModel
	r.incomingModel = incomingModel
	r.compactOld = []byte(`"model":"` + targetModel + `"`)
	r.compactNew = []byte(`"model":"` + incomingModel + `"`)
	r.spacedOld = []byte(`"model": "` + targetModel + `"`)
	r.spacedNew = []byte(`"model": "` + incomingModel + `"`)
}

func (r *modelNameRewriter) rewrite(body []byte, targetModel, incomingModel string) ([]byte, bool) {
	if targetModel == "" || incomingModel == "" || targetModel == incomingModel || len(body) == 0 {
		return body, false
	}
	if r.targetModel != targetModel || r.incomingModel != incomingModel {
		r.init(targetModel, incomingModel)
	}
	if out, ok := r.replace(body, r.compactOld, r.compactNew); ok {
		return out, true
	}
	if out, ok := r.replace(body, r.spacedOld, r.spacedNew); ok {
		return out, true
	}
	return body, false
}

func (r *modelNameRewriter) replace(body, from, to []byte) ([]byte, bool) {
	idx := bytes.Index(body, from)
	if idx < 0 {
		return body, false
	}
	if len(from) == len(to) {
		for {
			copy(body[idx:], to)
			next := idx + len(from)
			rel := bytes.Index(body[next:], from)
			if rel < 0 {
				return body, true
			}
			idx = next + rel
		}
	}
	needed := len(body) + len(to) - len(from)
	if cap(r.buf) < needed {
		r.buf = make([]byte, 0, needed)
	} else {
		r.buf = r.buf[:0]
	}
	start := 0
	for {
		r.buf = append(r.buf, body[start:idx]...)
		r.buf = append(r.buf, to...)
		start = idx + len(from)
		rel := bytes.Index(body[start:], from)
		if rel < 0 {
			r.buf = append(r.buf, body[start:]...)
			return r.buf, true
		}
		idx = start + rel
	}
}

// canRewriteResponseModelName reports whether the response body can safely undergo
// JSON model-name byte replacement.
func (r *RequestContext) canRewriteResponseModelName() bool {
	if r.TargetModelName == "" || r.IncomingModelName == "" || r.TargetModelName == r.IncomingModelName {
		return false
	}
	if r.Response != nil {
		if enc := strings.TrimSpace(r.Response.Headers["content-encoding"]); enc != "" && !strings.EqualFold(enc, "identity") {
			return false
		}
		if ct := r.Response.Headers[reqcommon.HeaderContentType]; ct != "" {
			return isModelNameRewritableContentType(ct)
		}
	}
	if r.ResponseGRPCStatus != "" {
		return false
	}
	if r.Request != nil && isGRPCMediaType(r.Request.Headers[reqcommon.HeaderContentType]) {
		return false
	}
	return true
}

// isModelNameRewritableContentType reports whether contentType is a JSON
// (including +json subtypes) or SSE media type. Length-prefixed RPC framing
// (gRPC, gRPC-Web, Connect) and binary media types are excluded so frame
// headers and opaque payloads stay intact.
func isModelNameRewritableContentType(contentType string) bool {
	mediaType, _, _ := strings.Cut(contentType, ";")
	mediaType = strings.TrimSpace(mediaType)
	if strings.EqualFold(mediaType, reqcommon.ContentTypeJSON) || strings.EqualFold(mediaType, reqcommon.MediaTypeEventStream) {
		return true
	}
	if isFramedMediaType(mediaType) {
		return false
	}
	const jsonSuffix = "+json"
	slash := strings.IndexByte(mediaType, '/')
	return slash > 0 && slash < len(mediaType)-len(jsonSuffix)-1 &&
		strings.EqualFold(mediaType[len(mediaType)-len(jsonSuffix):], jsonSuffix)
}

// isGRPCMediaType reports whether contentType is "application/grpc" or
// "application/grpc+<subtype>" without allocating on uppercase input.
func isGRPCMediaType(contentType string) bool {
	mediaType, _, _ := strings.Cut(contentType, ";")
	mediaType = strings.TrimSpace(mediaType)
	return len(mediaType) >= len(grpcframe.MediaType) &&
		strings.EqualFold(mediaType[:len(grpcframe.MediaType)], grpcframe.MediaType) &&
		(len(mediaType) == len(grpcframe.MediaType) || mediaType[len(grpcframe.MediaType)] == '+')
}

// isFramedMediaType reports whether mediaType (already trimmed and stripped of
// parameters) carries length-prefixed RPC framing rather than plain JSON.
func isFramedMediaType(mediaType string) bool {
	if len(mediaType) >= len(grpcframe.MediaType) &&
		strings.EqualFold(mediaType[:len(grpcframe.MediaType)], grpcframe.MediaType) &&
		(len(mediaType) == len(grpcframe.MediaType) || mediaType[len(grpcframe.MediaType)] == '+' || mediaType[len(grpcframe.MediaType)] == '-') {
		return true
	}
	return strings.EqualFold(mediaType, "application/connect+json")
}

// rewriteModelName replaces the target model name with the client-facing incoming model
// name in body. It reports whether body changed.
func (r *RequestContext) rewriteModelName(body []byte) ([]byte, bool) {
	if !r.canRewriteResponseModelName() {
		return body, false
	}
	return r.modelRewriter.rewrite(body, r.TargetModelName, r.IncomingModelName)
}

// carryLen returns the length of the longest suffix of body that is a proper prefix of
// a model-name occurrence, so a streamed caller can hold those bytes back: they may
// complete a match once the next chunk arrives. It initializes the needles itself so the
// result does not depend on rewrite having run for these names first.
func (r *modelNameRewriter) carryLen(body []byte, targetModel, incomingModel string) int {
	if r.targetModel != targetModel || r.incomingModel != incomingModel {
		r.init(targetModel, incomingModel)
	}
	carry := 0
	for _, pattern := range [][]byte{r.compactOld, r.spacedOld} {
		for n := min(len(body), len(pattern)-1); n > carry; n-- {
			if bytes.Equal(body[len(body)-n:], pattern[:n]) {
				carry = n
				break
			}
		}
	}
	return carry
}

// rewriteStreamedModelName applies the model-name rewrite to one streamed response chunk.
// Envoy splits a streamed body at arbitrary offsets, so an occurrence can straddle two
// chunks; the suffix that could start one is held back and prepended to the next chunk,
// and flushed on the end-of-stream chunk.
func (r *RequestContext) rewriteStreamedModelName(chunk []byte, endOfStream bool) []byte {
	if !r.canRewriteResponseModelName() {
		return chunk
	}
	body := chunk
	if len(r.modelNameRewriteCarry) > 0 {
		body = append(append([]byte(nil), r.modelNameRewriteCarry...), chunk...)
		r.modelNameRewriteCarry = nil
	}
	rewritten, _ := r.modelRewriter.rewrite(body, r.TargetModelName, r.IncomingModelName)
	if endOfStream {
		return rewritten
	}
	// Hold back the tail that could still become an occurrence once the next chunk
	// arrives. Rewriting first keeps a complete occurrence at the boundary intact.
	if carry := r.modelRewriter.carryLen(rewritten, r.TargetModelName, r.IncomingModelName); carry > 0 {
		r.modelNameRewriteCarry = append([]byte(nil), rewritten[len(rewritten)-carry:]...)
		return rewritten[:len(rewritten)-carry]
	}
	return rewritten
}

// updateStateAndSendIfNeeded checks state and can send multiple responses in a single pass, but only if ordered properly.
// Order of requests matter in FULL_DUPLEX_STREAMING. For both request and response, the order of response sent back MUST be: Header->Body->Trailer, with trailer being optional.
func (r *RequestContext) updateStateAndSendIfNeeded(srv extProcPb.ExternalProcessor_ProcessServer, logger logr.Logger, span trace.Span) error {
	loggerTrace := logger.V(logutil.TRACE)

	// Handle eviction — send ImmediateResponse(429) to Envoy to reset the upstream connection.
	if r.requestState == requestEvicted {
		loggerTrace.Info("Sending ImmediateResponse for evicted request")
		evicted := errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "request evicted by flow control"}
		// Counted by Process's deferred error metric.
		r.responseStatusCode = evicted.Code
		if r.requestDroppedReason != "" {
			evicted.Headers = map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(r.requestDroppedReason)}
		}
		resp, err := envoy.BuildErrResponse(evicted, r.apiType(), r.requestID())
		if err != nil {
			return err
		}
		return srv.Send(resp)
	}

	// Handle skip — send response with the director's routing decision to the proxy.
	if r.requestState == requestResponseProcessingSkipped {
		if r.reqHeaderResp != nil {
			if err := srv.Send(r.reqHeaderResp); err != nil {
				logger.Error(err, "error sending response")
				return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
			}
		}
		if r.reqBodyResp != nil {
			for _, response := range r.reqBodyResp {
				if err := srv.Send(response); err != nil {
					logger.Error(err, "error sending response")
					return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
				}
			}
		}
		return nil
	}

	// EPP produced the full response itself (e.g. GET /v1/models).
	if r.requestState == requestAnsweredLocal {
		loggerTrace.Info("Sending ImmediateResponse for locally-answered request", "obj", r.localResp)
		return srv.Send(r.localResp)
	}

	// No switch statement as we could send multiple responses in one pass.
	if r.requestState == requestReceived && r.reqHeaderResp != nil {
		loggerTrace.Info("Sending request header response", "obj", r.reqHeaderResp)
		if err := srv.Send(r.reqHeaderResp); err != nil {
			logger.Error(err, "error sending response")
			return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
		}
		r.requestState = headerRequestResponseComplete
	}
	if r.requestState == headerRequestResponseComplete && len(r.reqBodyResp) > 0 {
		loggerTrace.Info("Sending request body response(s)")

		for _, response := range r.reqBodyResp {
			if err := srv.Send(response); err != nil {
				return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
			}
		}
		logger.V(logutil.DEFAULT).Info("EPP sent request body response(s) to proxy", "modelName", r.IncomingModelName, "targetModelName", r.TargetModelName)
		r.requestState = bodyRequestResponsesComplete
		fairnessID, priority := extractFairnessAndPriority(r)
		r.runningRequestsGauge = metrics.TrackRunningRequest(r.IncomingModelName, r.TargetModelName, r.apiSurface, fairnessID, priority)
		// Dump the response so a new stream message can begin
		r.reqBodyResp = nil
		r.releaseRequestBody()
	}
	if r.requestState == responseReceived && r.respHeaderResp != nil {
		loggerTrace.Info("Sending response header response", "obj", r.respHeaderResp)
		if err := srv.Send(r.respHeaderResp); err != nil {
			return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
		}
		r.requestState = headerResponseResponseComplete
		if r.responseComplete {
			// The headers ended the response, so the forwarded response is complete with no body.
			r.toolCallingForwardedComplete = true
		}
	}
	if r.requestState == headerResponseResponseComplete {
		loggerTrace.Info("Sending response body response(s)")
		for _, response := range r.respBodyResp {
			if err := srv.Send(response); err != nil {
				return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
			}
			body := response.GetResponseBody().GetResponse().GetBodyMutation().GetStreamedResponse()
			r.observeToolCallingResponse(body.GetBody(), body.GetEndOfStream(), true, span)
			if body.GetEndOfStream() {
				r.toolCallingForwardedComplete = true
			}
		}
		if r.responseComplete {
			logger.V(logutil.DEFAULT).Info("EPP sent response body back to proxy")
			r.requestState = bodyResponseResponsesComplete
		}
		// Dump the response so a new stream message can begin
		r.respBodyResp = nil
	}
	if r.requestState == bodyResponseResponsesComplete && r.respTrailerResp != nil {
		// Trailers in responses are not guaranteed
		r.observeToolCallingResponse(nil, true, true, span)
		if err := srv.Send(r.respTrailerResp); err != nil {
			return status.Errorf(codes.Unknown, "failed to send response back to Envoy: %v", err)
		}
		r.toolCallingForwardedComplete = true
		logger.V(logutil.DEBUG).Info("EPP sent trailer back to proxy")
	}
	return nil
}
