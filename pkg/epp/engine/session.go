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

package engine

import (
	"bytes"
	"context"
	"errors"
	"maps"
	"net"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/baggage"
	otelcodes "go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"golang.org/x/net/http/httpguts"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/sglangwire"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/toolcalling"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

const (
	// MaxBaggageAttributeValueLen caps a recorded baggage attribute value in bytes.
	// Baggage is client-controlled, and the W3C limit applies to the whole header.
	MaxBaggageAttributeValueLen = 256

	// LogKeyEPPRequestID is the log key for Request.ID.
	LogKeyEPPRequestID = "eppRequestID"
	tracerScope        = "llm-d-router/pkg/epp/handlers"
)

// Values of the outcome label on llm_d_epp_request_outcome_total.
const (
	OutcomeCompleted = "completed"
	OutcomeRejected  = "rejected"
	OutcomeEvicted   = "evicted"
	OutcomeCancelled = "cancelled"
	OutcomeFailed    = "failed"
	OutcomeDeferred  = "deferred"
)

var errEvicted = errors.New("request evicted by flow control")

// eppOwnedHeaders reach the forwarded request only with a value EPP set.
var (
	eppOwnedHeaders = request.InputControlHeaders.
			Union(request.ScreeningHeaders).
			Union(request.CallerAuthHeaders).
			Union(request.OutputInjectionHeaders).
			Union(request.InternalRoutingHeaders).
			Union(request.TracePropagationHeaders)
	eppOwnedHeaderList        = sets.List(eppOwnedHeaders)
	internalRoutingHeaderList = sets.List(request.InternalRoutingHeaders)

	serverSpanStartOpts   = []trace.SpanStartOption{trace.WithSpanKind(trace.SpanKindServer)}
	internalSpanStartOpts = []trace.SpanStartOption{trace.WithSpanKind(trace.SpanKindInternal)}
	sessionTracerCache    atomic.Pointer[cachedTracer]
)

type cachedTracer struct {
	provider trace.TracerProvider
	tracer   trace.Tracer
}

func sessionTracer() trace.Tracer {
	provider := otel.GetTracerProvider()
	if cached := sessionTracerCache.Load(); cached != nil && cached.provider == provider {
		return cached.tracer
	}
	tracer := tracing.Tracer(tracerScope)
	if provider != nil && reflect.ValueOf(provider).Comparable() && otel.GetTracerProvider() == provider {
		sessionTracerCache.Store(&cachedTracer{provider: provider, tracer: tracer})
	}
	return tracer
}

// Director drives request scheduling and response lifecycle hooks.
type Director interface {
	HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error)
	HandleResponseHeader(ctx context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext
	HandleResponseBody(ctx context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext
	GetRandomEndpoint() *fwkdl.EndpointMetadata
}

// Datastore provides read access to the InferencePool and its endpoints.
type Datastore interface {
	PoolGet() (*datalayer.EndpointPool, error)
	PodList(predicate func(fwkdl.Endpoint) bool) []fwkdl.Endpoint
}

// EvictionLookup binds a session cancel hook to an in-flight request's eviction entry.
type EvictionLookup interface {
	BindCancel(requestID string, cancel func())
	GetReason(requestID string) errcommon.RequestDroppedReason
	Deregister(requestID string)
}

// SessionDeps holds the immutable dependencies and flags for one Session.
type SessionDeps struct {
	Datastore                   Datastore
	Director                    Director
	ParserRegistry              *parsing.ParserRegistry
	EvictionLookup              EvictionLookup
	Responders                  []fwkrh.Responder
	TraceBaggageKeys            []string
	SpanKind                    trace.SpanKind
	EmitEndpointScores          bool
	ToolCallingTelemetryEnabled bool
	ForwardInputControlHeaders  bool
	RequestIDResponseHeader     bool
	TraceparentResponseHeader   bool
}

// RequestHeadersInput carries the transport-neutral view of incoming request headers.
type RequestHeadersInput struct {
	Method        string
	Path          string            // raw path including query string
	Headers       map[string]string // lowercase keys, one value for each key
	TraceHeaders  http.Header       // optional multi-value traceparent/tracestate/baggage headers
	Duplicates    sets.Set[string]  // optional lowercased keys that appeared more than once
	Metadata      map[string]any    // optional subset filter metadata (e.g. from Envoy)
	HasBody       bool
	IsWebSocket   bool // takes precedence over HasBody == false
	IsGRPC        bool // true when the transport detected a gRPC request across all header lines
	TrustedCaller bool // true when the transport adapter vouches for caller trust

	// OmitRoutingTargets leaves RoutingDecision.Targets nil for adapters
	// that route using the destination header.
	OmitRoutingTargets bool
}

// HeaderAction reports whether the session needs the request body before routing.
type HeaderAction struct {
	NeedBody bool
	Decision *RoutingDecision // non-nil when NeedBody is false
}

// LocalReply describes a response produced directly by the engine without forwarding.
type LocalReply struct {
	StatusCode int
	GRPCCode   codes.Code // codes.OK derives the status from StatusCode on gRPC calls
	Headers    map[string]string
	Body       []byte
}

// EndpointTarget identifies one upstream endpoint chosen for a request.
type EndpointTarget struct {
	HostPort string
	Metadata *fwkdl.EndpointMetadata
}

// HeaderMutations describes header additions/overwrites and removals to apply.
type HeaderMutations struct {
	Set    map[string]string
	Remove []string
}

// DecisionKind classifies a RoutingDecision.
type DecisionKind int

const (
	DecisionRoute DecisionKind = iota
	DecisionLocalReply
)

// RoutingDecision is the engine's outcome for a request.
type RoutingDecision struct {
	Kind                   DecisionKind
	LocalReply             *LocalReply // set when Kind == DecisionLocalReply
	Targets                []EndpointTarget
	EndpointScores         map[string]float64
	HeaderMutations        HeaderMutations
	MutatedBody            []byte // nil when the body did not change
	SkipResponseProcessing bool
	DynamicMetadata        *structpb.Struct // protobuf type, no Envoy import
}

// ResponseHeadersInput carries the transport-neutral view of upstream response headers.
type ResponseHeadersInput struct {
	StatusCode     int
	Headers        map[string]string
	Duplicates     sets.Set[string] // optional keys that appeared more than once
	GRPCStatus     string           // first grpc-status header value when HasGRPCStatus is true
	HasGRPCStatus  bool
	ServedEndpoint string // actual host:port dialed by the proxy
	Metadata       map[string]any
	EndOfStream    bool // the transport reports that no body follows
}

// BodyMode instructs the adapter how to feed response body bytes to the session.
type BodyMode int

const (
	BodyModeStream BodyMode = iota // process each chunk (SSE, gRPC)
	// BodyModeBuffer means the session buffers chunks until endOfStream.
	// The adapter withholds output until io.EOF only when LengthChanges is true.
	BodyModeBuffer
	BodyModeOpaque // forward with no copy and no parse
)

// ResponseHeaderAction describes header mutations and body handling for a response.
type ResponseHeaderAction struct {
	Mutations       HeaderMutations
	BodyMode        BodyMode
	LengthChanges   bool // the engine rewrites the body, so Content-Length is stale
	EvictionTrailer bool // an eviction can terminate this stream with a trailer
	FinishOnClose   bool // defer end-of-stream completion until caller closes the response body
	DynamicMetadata *structpb.Struct
}

// Session is the transport-neutral state machine for one inference request.
// Only one goroutine may call methods on a Session at a time. Create one with
// Engine.NewSession or NewSession; the zero value is not usable.
type Session struct {
	requestcontrol.RequestContext

	// Inline backing structs keep NewSession to one heap allocation.
	req  requestcontrol.Request
	resp requestcontrol.Response

	// deps is shared by every Session of an Engine and is never written.
	deps *SessionDeps

	ctx         context.Context
	cancelCause context.CancelCauseFunc
	baseCtx     context.Context
	callCtx     context.Context
	logger      logr.Logger
	span        trace.Span

	xRequestID string
	lastErr    error

	lastChunkReceivedTimestamp time.Time
	responseStatusCode         string
	requestDroppedReason       *errcommon.RequestDroppedReason // allocated only on eviction
	runningRequestsGauge       prometheus.Gauge

	disjointInput            fwkrh.DisjointInputTokens
	sampleCompletionTokens   map[int]int
	sseLineCarry             []byte
	sseSalvage               *usageSalvager
	salvagedUsage            *fwkrequest.Usage
	salvagedCompletionTokens int
	sseObserver              *usage.SSEResponseObserver

	usageFrames            usageFrameFilter
	modelRewriter          *modelNameRewriter
	grpcFrameCarry         []byte
	grpcFrameSkipRemaining uint64
	modelNameRewriteCarry  []byte
	respBody               []byte

	toolCallingSurface           reqcommon.APIType
	toolCallingUpstreamDetector  *toolcalling.ResponseDetector
	toolCallingForwardedDetector *toolcalling.ResponseDetector

	responseProcessingDuration time.Duration
	responseHeadersReceivedAt  time.Time

	itlObserver                   prometheus.Observer
	responseParserLatencyObserver prometheus.Observer

	inboundReqHeaders    map[string]string
	inboundReqDuplicates sets.Set[string]
	synthesizedReqMethod string
	synthesizedReqPath   string

	// Pack fields smaller than a word together to keep Session compact.
	apiSurface                     reqcommon.APISurface
	headersReceived                bool
	omitRoutingTargets             bool
	bodyReceived                   bool
	answered                       bool
	answeredLocal                  bool
	responseProcessingSkipped      bool
	evicted                        bool
	evictionIgnoredLogged          bool
	responseComplete               bool
	requestProcessingRecorded      bool
	closed                         bool
	evictionBound                  bool
	sseLineDiscarding              bool
	sseOpening                     reqcommon.SSEOpening
	grpcStreamCorrupted            bool
	toolCallingRequest             bool
	toolCallingResponseEventStream bool
	toolCallingUpstreamPresent     bool
	toolCallingForwardedPresent    bool
	toolCallingForwardedComplete   bool
	toolCallingResponseRecorded    bool
	opaqueResponse                 bool
	requestIsGRPC                  bool
	responseStatusFromTrailer      bool
	responseRewriteState           uint8
}

// NewSession creates a Session whose Context derives from ctx. When
// deps.EvictionLookup is non-nil, Context is cancelled on eviction or when
// Close runs; otherwise Context returns ctx directly to avoid per-stream
// cancelCtx overhead.
//
// NewSession copies deps to the heap. On a request path use
// Engine.NewSession, which shares the engine's copy.
func NewSession(ctx context.Context, deps SessionDeps) *Session {
	return newSession(ctx, &deps)
}

// newSession creates a Session that reads deps in place. The caller must not
// change deps afterwards.
func newSession(ctx context.Context, deps *SessionDeps) *Session {
	s := &Session{
		RequestContext: requestcontrol.RequestContext{
			EmitEndpointScores: deps.EmitEndpointScores,
		},
		deps:       deps,
		ctx:        ctx,
		apiSurface: reqcommon.APISurfaceUnknown,
	}
	s.Request = &s.req
	s.Response = &s.resp
	return s
}

// Context returns the session context. When EvictionLookup is non-nil, the
// engine cancels it on eviction while response processing is active, or when
// Close runs. Otherwise Context returns the parent context passed to NewSession.
func (s *Session) Context() context.Context {
	if s.deps.EvictionLookup != nil {
		s.ensureEvictionContext()
	}
	return s.ctx
}

// An adapter can request Context before admission and keep it through eviction.
func (s *Session) ensureEvictionContext() {
	if s.cancelCause == nil {
		s.ctx, s.cancelCause = context.WithCancelCause(s.ctx)
		if s.closed {
			s.cancelCause(nil)
		}
	}
}

// CallContext returns the context enriched by OnRequestHeaders with the request
// span, attribution, and logger. It returns nil before OnRequestHeaders enriches
// a context. It derives from the caller context passed to OnRequestHeaders,
// independent of Session.Context.
//
// Subsequent request-body and response calls reuse CallContext when given nil or
// that exact original context. Pass the request context to Close so it records
// caller cancellation. Derive child contexts from CallContext to keep the span,
// attribution, and logger. Keep the OnRequestBody context active for the full
// request lifetime, because eviction tracking attaches cleanup to it.
func (s *Session) CallContext() context.Context {
	return s.callCtx
}

// Logger returns the request-scoped logger enriched by OnRequestHeaders,
// or logr.Discard() before headers are processed.
func (s *Session) Logger() logr.Logger {
	if s.logger.GetSink() != nil {
		return s.logger
	}
	return logr.Discard()
}

// APIType classifies the request by its path. A request rejected before its
// headers are copied has no path and classifies as chat completions.
func (s *Session) APIType() reqcommon.APIType {
	var headers map[string]string
	if s.Request != nil {
		headers = s.Request.Headers
	}
	return reqcommon.DetectAPIType(fwkrequest.GetRequestPath(headers))
}

// RequestID returns the validated x-request-id, or the EPP request ID when the
// client value fails reqcommon.ValidRequestID. It returns "" before headers arrive.
func (s *Session) RequestID() string {
	if reqcommon.ValidRequestID(s.xRequestID) {
		return s.xRequestID
	}
	if s.Request == nil {
		return ""
	}
	return s.Request.ID
}

// ResponseComplete reports whether the response has reached end-of-stream.
func (s *Session) ResponseComplete() bool {
	return s.responseComplete
}

// RecordError records a transport-level request error and finalizes request
// processing latency once.
func (s *Session) RecordError(err error) {
	if err != nil {
		s.lastErr = err
	}
	s.recordRequestProcessing()
}

// MarkAnswered records that a HasAnswer local reply was delivered to the caller.
func (s *Session) MarkAnswered() {
	s.answered = true
}

// MarkRequestSent starts tracking the request in the running-requests gauge and
// releases the buffered request body once the adapter forwards it upstream.
func (s *Session) MarkRequestSent() {
	fairnessID, priority := s.extractFairnessAndPriority()
	s.runningRequestsGauge = metrics.TrackRunningRequest(s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority)
	s.releaseRequestBody()
}

// ObserveForwardedResponse feeds forwarded response body bytes to the tool-calling
// response detector.
func (s *Session) ObserveForwardedResponse(body []byte, endOfStream bool) {
	s.observeToolCallingResponse(body, endOfStream, true)
}

// MarkForwardedResponseComplete records that the adapter finished forwarding the response.
func (s *Session) MarkForwardedResponseComplete() {
	s.toolCallingForwardedComplete = true
}

func (s *Session) cancelOnEviction() {
	if s.cancelCause != nil {
		s.cancelCause(errEvicted)
	}
}

func (s *Session) apply(updated *requestcontrol.RequestContext) {
	if updated != nil && updated != &s.RequestContext {
		s.RequestContext = *updated
	}
}

func (s *Session) activeContext(ctx context.Context) context.Context {
	if s.callCtx != nil && (ctx == nil || ctx == s.baseCtx) {
		return s.callCtx
	}
	return ctx
}

func (s *Session) sessionLogger(ctx context.Context) logr.Logger {
	if s.logger.GetSink() != nil {
		return s.logger
	}
	if s.callCtx != nil {
		return log.FromContext(s.callCtx)
	}
	if ctx != nil {
		return log.FromContext(ctx)
	}
	return logr.Discard()
}

func (s *Session) loggerFor(ctx context.Context) logr.Logger {
	if s.logger.GetSink() != nil && (ctx == nil || ctx == s.callCtx || ctx == s.baseCtx) {
		return s.logger
	}
	if ctx != nil {
		logger := log.FromContext(ctx)
		if s.logger.GetSink() == nil && (s.baseCtx == nil || ctx == s.baseCtx) {
			s.baseCtx = ctx
			s.logger = logger
		}
		return logger
	}
	return logr.Discard()
}

func (s *Session) recordRequestProcessing() {
	if s.requestProcessingRecorded {
		return
	}
	s.requestProcessingRecorded = true
	if !s.RequestReceivedTimestamp.IsZero() {
		metrics.RecordRequestProcessingLatency(s.apiSurface, time.Since(s.RequestReceivedTimestamp))
	}
}

func (s *Session) releaseRequestBody() {
	if s.Request != nil {
		s.Request.RawBody = nil
	}
	if s.SchedulingRequest != nil && s.SchedulingRequest.Body != nil {
		s.SchedulingRequest.Body = s.SchedulingRequest.Body.ResponsePhaseView()
	}
}

func (s *Session) getOrResolveParser() (fwkrh.Parser, error) {
	if s.Parser != nil {
		return s.Parser, nil
	}
	var headers map[string]string
	if s.Request != nil {
		headers = s.Request.Headers
	}
	parser, err := s.deps.ParserRegistry.Resolve(fwkrequest.GetRequestPath(headers))
	if err != nil {
		return nil, err
	}
	s.Parser = parser
	return parser, nil
}

func (s *Session) extractFairnessAndPriority() (string, string) {
	fairnessID := reqcommon.DefaultFairnessID
	if s.SchedulingRequest != nil && s.SchedulingRequest.FairnessID != "" {
		fairnessID = s.SchedulingRequest.FairnessID
	}
	return fairnessID, strconv.Itoa(s.Priority)
}

func hasTraceHeader(headers map[string]string) bool {
	if _, ok := headers["traceparent"]; ok {
		return true
	}
	if _, ok := headers["tracestate"]; ok {
		return true
	}
	_, ok := headers["baggage"]
	return ok
}

func (s *Session) populateRequestHeaders(in RequestHeadersInput) {
	if s.Request == nil {
		s.Request = &s.req
	}
	if len(s.Request.Headers) == 0 {
		if len(in.Headers) > len(internalRoutingHeaderList) {
			s.Request.Headers = maps.Clone(in.Headers)
			for _, k := range internalRoutingHeaderList {
				delete(s.Request.Headers, k)
			}
		} else {
			s.Request.Headers = make(map[string]string, len(in.Headers))
			for k, v := range in.Headers {
				if request.InternalRoutingHeaders.Has(k) {
					continue
				}
				s.Request.Headers[k] = v
			}
		}
	} else {
		for k, v := range in.Headers {
			if request.InternalRoutingHeaders.Has(k) {
				continue
			}
			s.Request.Headers[k] = v
		}
	}
	if in.Method != "" && s.Request.Headers[":method"] == "" {
		s.Request.Headers[":method"] = in.Method
		s.synthesizedReqMethod = in.Method
	}
	if in.Path != "" && s.Request.Headers[":path"] == "" {
		s.Request.Headers[":path"] = in.Path
		s.synthesizedReqPath = in.Path
	}
	s.TrustedCaller = in.TrustedCaller
	s.omitRoutingTargets = in.OmitRoutingTargets
	s.inboundReqHeaders = in.Headers
	s.inboundReqDuplicates = in.Duplicates
	if in.Metadata != nil {
		s.Request.Metadata = in.Metadata
	}
}

// OnRequestHeaders processes incoming request headers, starts the request span,
// checks allowlists and local responders, and routes bodyless or WebSocket requests.
func (s *Session) OnRequestHeaders(ctx context.Context, in RequestHeadersInput) (HeaderAction, error) {
	if s.headersReceived || s.bodyReceived {
		err := errcommon.Error{Code: errcommon.BadRequest, Msg: "unexpected request headers"}
		s.RecordError(err)
		return HeaderAction{}, err
	}
	s.headersReceived = true
	s.RequestReceivedTimestamp = time.Now()
	s.populateRequestHeaders(in)

	// Capture the client API before routing or rendering can rewrite the path.
	s.apiSurface = reqcommon.DetectAPISurface(s.Request.Headers[":path"])
	if s.Request.ID == "" {
		s.Request.ID = uuid.NewString()
	}
	logger := log.FromContext(ctx)
	requestID := s.Request.Headers[reqcommon.RequestIDHeaderKey]
	if len(requestID) == 0 {
		requestID = s.Request.ID
		logger.V(logutil.TRACE).Info("RequestID header is not found in the request, generated a request id")
		s.Request.Headers[reqcommon.RequestIDHeaderKey] = requestID
	}
	s.xRequestID = requestID
	logger = logger.WithValues(reqcommon.RequestIDHeaderKey, requestID, LogKeyEPPRequestID, s.Request.ID)
	origCtx := ctx
	ctx = log.IntoContext(ctx, logger)

	if len(in.TraceHeaders) > 0 {
		ctx = otel.GetTextMapPropagator().Extract(ctx, propagation.HeaderCarrier(in.TraceHeaders))
	} else if hasTraceHeader(in.Headers) {
		ctx = otel.GetTextMapPropagator().Extract(ctx, propagation.MapCarrier(in.Headers))
	}
	fairnessID, _ := metadata.GetLowerCaseHeaderValue(s.Request.Headers, metadata.FlowFairnessIDKey)
	ctx = tracing.BeginRequestAttribution(ctx, fairnessID)

	spanOpts := serverSpanStartOpts
	switch s.deps.SpanKind {
	case trace.SpanKindUnspecified, trace.SpanKindServer:
	case trace.SpanKindInternal:
		spanOpts = internalSpanStartOpts
	default:
		spanOpts = []trace.SpanStartOption{trace.WithSpanKind(s.deps.SpanKind)}
	}
	ctx, span := sessionTracer().Start(ctx, "request", spanOpts...)
	if span.IsRecording() {
		// Baggage attributes go first so a client cannot replace an attribute the EPP sets.
		if attrs := baggageAttributes(ctx, s.deps.TraceBaggageKeys); len(attrs) > 0 {
			span.SetAttributes(attrs...)
		}
		// The request ID lands on the root span, not only on the scheduling
		// children, so searching it in a trace backend reaches the trace. It is
		// the validated ID, the one a reply and an error body quote; a client
		// header that fails validation stays on the children alone.
		span.SetAttributes(
			semconv.LLMDEPPAPISurface(s.apiSurface.String()),
			semconv.GenAIRequestID(s.RequestID()),
		)
		tracing.AttributeRequest(ctx, span)
	}
	if enrichedCtx := tracing.LoggerWithSpanContext(ctx, span); enrichedCtx != ctx {
		ctx = enrichedCtx
		logger = log.FromContext(ctx)
	}
	s.baseCtx = origCtx
	s.callCtx = ctx
	s.logger = logger
	s.span = span
	logger.V(logutil.DEFAULT).Info("EPP received request")

	action, err := s.routeRequestHeaders(ctx, in)
	if err != nil {
		s.RecordError(err)
		return HeaderAction{}, err
	}
	if !action.NeedBody && action.Decision != nil &&
		(action.Decision.Kind == DecisionLocalReply || action.Decision.SkipResponseProcessing) {
		s.recordRequestProcessing()
	}
	return action, nil
}

func (s *Session) routeRequestHeaders(ctx context.Context, in RequestHeadersInput) (HeaderAction, error) {
	path, _, _ := strings.Cut(s.Request.Headers[":path"], "?")
	isGRPC := in.IsGRPC ||
		grpcframe.IsContentType(s.Request.Headers[reqcommon.HeaderContentType]) ||
		(grpcframe.HasTETrailers(s.Request.Headers[grpcframe.HeaderTE]) && grpcframe.HasPackageQualifiedMethodPath(path))
	s.requestIsGRPC = isGRPC
	if isGRPC && !s.deps.ParserRegistry.AllowsGRPCMethod(path) {
		log.FromContext(ctx).V(logutil.DEFAULT).Info("rejected gRPC method outside the allowlist", "path", path)
		return HeaderAction{}, errcommon.Error{Code: errcommon.Forbidden, Msg: "gRPC method is not allowed"}
	}

	// Responders run before the bodyless fallback so they can intercept GETs (e.g. /v1/models).
	if reply, handled, err := s.tryRespondLocally(ctx); handled {
		if err != nil {
			return HeaderAction{}, err
		}
		s.answeredLocal = true
		return HeaderAction{
			NeedBody: false,
			Decision: &RoutingDecision{
				Kind:       DecisionLocalReply,
				LocalReply: reply,
			},
		}, nil
	}

	if !isGRPC && !s.deps.ParserRegistry.AllowsHTTPPath(fwkrequest.GetRequestPath(s.Request.Headers)) {
		return HeaderAction{}, errcommon.Error{Code: errcommon.Forbidden, Msg: "HTTP path is not allowed"}
	}

	if in.IsWebSocket {
		if s.Request.Headers[":method"] != http.MethodGet {
			return HeaderAction{}, errcommon.Error{Code: errcommon.BadRequest, Msg: "WebSocket upgrade requires the GET method"}
		}
		s.ObjectiveKey, _ = metadata.GetLowerCaseHeaderValue(s.Request.Headers, metadata.ObjectiveKey)
		s.TargetModelName, _ = metadata.GetLowerCaseHeaderValue(s.Request.Headers, metadata.ModelNameRewriteKey)
		body := &fwkrequest.InferenceRequestBody{Model: s.websocketUpgradeModel()}
		s.SkipResponseProcessing = true
		updated, directorErr := s.deps.Director.HandleRequest(ctx, &s.RequestContext, body)
		s.apply(updated)
		if directorErr != nil {
			return HeaderAction{}, directorErr
		}
		decision := s.buildRoutingDecision(ctx, s.TargetPod, nil, true)
		s.clearInboundRequestHeaders()
		fairnessID, _ := s.extractFairnessAndPriority()
		metrics.RecordRequestCounter(s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, s.Priority)
		s.responseProcessingSkipped = true
		return HeaderAction{NeedBody: false, Decision: &decision}, nil
	}

	if !in.HasBody {
		decision, err := s.fallbackToRandomEndpoint(ctx)
		if err != nil {
			return HeaderAction{}, err
		}
		return HeaderAction{NeedBody: false, Decision: &decision}, nil
	}

	s.ObjectiveKey, _ = metadata.GetLowerCaseHeaderValue(s.Request.Headers, metadata.ObjectiveKey)
	s.TargetModelName, _ = metadata.GetLowerCaseHeaderValue(s.Request.Headers, metadata.ModelNameRewriteKey)
	return HeaderAction{NeedBody: true}, nil
}

func (s *Session) tryRespondLocally(ctx context.Context) (*LocalReply, bool, error) {
	if len(s.deps.Responders) == 0 {
		return nil, false, nil
	}
	if s.Request.Headers[":method"] != http.MethodGet {
		return nil, false, nil
	}

	path, _, _ := strings.Cut(s.Request.Headers[":path"], "?")
	reqLine := &fwkrh.RequestLine{
		Method: http.MethodGet,
		Path:   path,
	}

	var endpoints []fwkdl.Endpoint
	if s.deps.Datastore != nil {
		endpoints = s.deps.Datastore.PodList(func(_ fwkdl.Endpoint) bool { return true })
	}
	for _, responder := range s.deps.Responders {
		resp, err := responder.Respond(ctx, reqLine, endpoints)
		if err != nil {
			return nil, true, err
		}
		if resp == nil {
			continue
		}
		statusCode := resp.StatusCode
		if statusCode == 0 {
			statusCode = http.StatusOK
		}
		log.FromContext(ctx).V(logutil.DEFAULT).Info("EPP answered request locally",
			"responder", responder.TypedName(), "path", reqLine.Path)
		return &LocalReply{
			StatusCode: statusCode,
			Headers:    s.withCorrelationHeaders(resp.Headers),
			Body:       resp.Body,
		}, true, nil
	}
	return nil, false, nil
}

func (s *Session) websocketUpgradeModel() string {
	rawPath := s.Request.Headers[":path"]
	if rawPath == "" {
		return ""
	}
	parsed, err := url.Parse(rawPath)
	if err != nil {
		return ""
	}
	return parsed.Query().Get("model")
}

// fallbackToRandomEndpoint selects a random endpoint and builds a routing decision.
func (s *Session) fallbackToRandomEndpoint(ctx context.Context) (RoutingDecision, error) {
	endpoint := s.deps.Director.GetRandomEndpoint()
	if endpoint == nil {
		return RoutingDecision{}, errcommon.Error{
			Code:    errcommon.ServiceUnavailable,
			Msg:     "no pods available in datastore",
			Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
		}
	}
	if s.Request == nil {
		s.Request = &s.req
	}
	if endpoint.RankByHeader {
		if s.Request.Headers == nil {
			s.Request.Headers = map[string]string{}
		}
		rank := strconv.Itoa(endpoint.RankIndex)
		s.Request.Headers[routing.DataParallelRankHeader] = rank
		s.Request.Headers[reqcommon.SGLangOverrideRoutedDPRankHeaderKey] = rank
	}
	s.TargetEndpoint = net.JoinHostPort(endpoint.GetIPAddress(), endpoint.GetPort())
	s.RequestSize = 0
	decision := s.buildRoutingDecision(s.activeContext(ctx), endpoint, nil, false)
	s.clearInboundRequestHeaders()
	return decision, nil
}

// OnRequestBody parses the complete request body, invokes the Director, binds
// eviction cancellation, and returns the RoutingDecision.
func (s *Session) OnRequestBody(ctx context.Context, body []byte, reqMetadata map[string]any) (RoutingDecision, error) {
	return s.onRequestBody(ctx, body, body, nil, reqMetadata)
}

// ParsedSegments is a request body that ParseSegments read.
type ParsedSegments struct {
	result *fwkrh.ParseResult
	size   int
}

// ParseSegments reads the body that a trusted in-process caller split with
// reqcommon.MarshalRequestBodySegments, without joining the segments. It returns
// nil when the caller must join them and call OnRequestBody.
func (s *Session) ParseSegments(segments [][]byte) *ParsedSegments {
	// The tool-calling telemetry compares the whole inbound body.
	if len(segments) < 2 || !s.TrustedCaller || s.deps.ToolCallingTelemetryEnabled {
		return nil
	}
	parser, err := s.getOrResolveParser()
	if err != nil {
		return nil
	}
	before := time.Now()
	var result *fwkrh.ParseResult
	var ok bool
	switch p := parser.(type) {
	case *openai.OpenAIParser:
		result, ok = p.ParseSegments(segments, s.Request.Headers)
	case *anthropic.AnthropicParser:
		result, ok = p.ParseSegments(segments, s.Request.Headers)
	}
	if !ok {
		return nil
	}
	metrics.RecordPluginProcessingLatency(fwkrh.RequestParsingExtensionPoint, parser.TypedName().Type, parser.TypedName().Name, time.Since(before))
	return &ParsedSegments{result: result, size: int(reqcommon.SegmentsLen(segments))}
}

// OnParsedSegments is OnRequestBody for a body that ParseSegments read. Plugins
// get the same typed body and payload, but no RawBody. When no plugin changes the
// body, the decision's MutatedBody is nil and the caller forwards its segments.
func (s *Session) OnParsedSegments(ctx context.Context, parsed *ParsedSegments, reqMetadata map[string]any) (RoutingDecision, error) {
	return s.onRequestBody(ctx, nil, nil, parsed, reqMetadata)
}

// OnRequestBodyWithBaseline behaves like OnRequestBody while preserving baseline
// as the unmodified comparison slice for tool-calling integrity telemetry when
// the caller already holds a separate copy.
func (s *Session) OnRequestBodyWithBaseline(ctx context.Context, body, baseline []byte, reqMetadata map[string]any) (RoutingDecision, error) {
	return s.onRequestBody(ctx, body, baseline, nil, reqMetadata)
}

func (s *Session) onRequestBody(ctx context.Context, body, inboundBody []byte, parsed *ParsedSegments, reqMetadata map[string]any) (RoutingDecision, error) {
	ctx = s.activeContext(ctx)
	logger := s.sessionLogger(ctx)

	if s.Request == nil {
		s.Request = &requestcontrol.Request{}
	}
	if s.Request.ID == "" {
		s.Request.ID = uuid.NewString()
	}
	s.Request.Metadata = reqMetadata
	s.Request.RawBody = body
	s.RequestSize = len(inboundBody)
	if parsed != nil {
		s.RequestSize = parsed.size
	}
	s.bodyReceived = true

	parser, resolveErr := s.getOrResolveParser()
	if resolveErr != nil {
		err := errcommon.Error{Code: errcommon.BadRequest, Msg: resolveErr.Error()}
		s.RecordError(err)
		return RoutingDecision{}, err
	}

	var apiType reqcommon.APIType
	hasToolCallingAPI := false
	if s.deps.ToolCallingTelemetryEnabled {
		// Parsers and the Director replace s.Request.RawBody on rewrite instead of
		// mutating it in place, so inboundBody safely aliases body without copying.
		apiType, hasToolCallingAPI = toolCallingAPIForPath(fwkrequest.GetRequestPath(s.Request.Headers))
	}
	var parseResult *fwkrh.ParseResult
	var parseErr error
	if parsed != nil {
		parseResult = parsed.result
	} else {
		before := time.Now()
		parseResult, parseErr = parser.ParseRequest(ctx, s.Request.RawBody, s.Request.Headers)
		metrics.RecordPluginProcessingLatency(fwkrh.RequestParsingExtensionPoint, parser.TypedName().Type, parser.TypedName().Name, time.Since(before))
	}

	var inboundToolSnapshot toolcalling.RequestSnapshot
	hasInboundToolSnapshot := false
	if hasToolCallingAPI {
		var snapErr error
		if parseErr == nil && parseResult.JSONValidated {
			inboundToolSnapshot, snapErr = toolcalling.CaptureValidatedRequestJSON(apiType, inboundBody)
		} else {
			inboundToolSnapshot, snapErr = toolcalling.CaptureRequestJSON(apiType, inboundBody)
		}
		if snapErr != nil {
			hasToolCallingAPI = false
		} else {
			hasInboundToolSnapshot = true
		}
	}
	if parseErr != nil {
		err := errcommon.Error{Code: errcommon.BadRequest, Msg: parseErr.Error()}
		if hasInboundToolSnapshot {
			var statuses []toolcalling.FieldStatus
			var fieldErr *fwkrh.RequestFieldError
			if errors.As(parseErr, &fieldErr) {
				field, _, _ := strings.Cut(fieldErr.Field, ".")
				statuses = toolcalling.RejectedFieldStatuses(inboundToolSnapshot, toolcalling.Field(field))
			}
			metrics.RecordToolCallingFieldStatuses(toolcalling.ComponentEPP, toolcalling.DirectionRequest, statuses)
			if s.span != nil {
				s.span.SetAttributes(inboundToolSnapshot.SpanAttributes(statuses)...)
			}
		}
		s.RecordError(err)
		return RoutingDecision{}, err
	}

	if s.deps.ToolCallingTelemetryEnabled {
		ctx = toolcalling.WithTelemetryEnabled(ctx)
	}
	// Pass the parent-derived ctx (not s.ctx) so RequestEvictor's context.AfterFunc
	// does not fire on eviction and race with GetReason in EvictionReply or Close.
	directorCtx := ctx
	if hasInboundToolSnapshot {
		// body, not inboundBody: a caller may pool the inbound buffer once this
		// call returns, while a data producer can still read the snapshot.
		directorCtx = toolcalling.WithRequestSnapshot(directorCtx, body, inboundToolSnapshot)
	}
	s.SkipResponseProcessing = parseResult.SkipResponseProcessing
	updated, err := s.deps.Director.HandleRequest(directorCtx, &s.RequestContext, parseResult.Body)
	s.apply(updated)
	tracing.AttributeRequest(ctx, s.span)
	if err != nil {
		if hasInboundToolSnapshot && s.span != nil {
			s.span.SetAttributes(inboundToolSnapshot.SpanAttributes(nil)...)
		}
		s.RecordError(err)
		return RoutingDecision{}, err
	}

	if hasToolCallingAPI && hasInboundToolSnapshot {
		s.toolCallingSurface = apiType
		s.toolCallingRequest = inboundToolSnapshot.Summary().ToolCallingPresent &&
			(apiType == reqcommon.APITypeChatCompletions || apiType == reqcommon.APITypeMessages)
		statuses, compareErr := compareEPPToolCallingSnapshotToBody(apiType, inboundToolSnapshot, inboundBody, s.Request.RawBody)
		if compareErr != nil {
			logger.Error(compareErr, "Error comparing tool-calling request fields")
		}
		metrics.RecordToolCallingFieldStatuses(toolcalling.ComponentEPP, toolcalling.DirectionRequest, statuses)
		if s.span != nil {
			s.span.SetAttributes(inboundToolSnapshot.SpanAttributes(statuses)...)
		}
	}

	if s.HasAnswer() {
		s.recordRequestProcessing()
		return RoutingDecision{
			Kind: DecisionLocalReply,
			LocalReply: &LocalReply{
				StatusCode: s.AnswerStatus,
				GRPCCode:   codes.FailedPrecondition,
				Headers:    s.withCorrelationHeaders(s.AnswerHeaders),
			},
		}, nil
	}

	if s.deps.EvictionLookup != nil && s.Request.ID != "" {
		if parseResult.SkipResponseProcessing {
			// The default Director skips RequestEvictor tracking when
			// SkipResponseProcessing is true. Deregister defensively in case a
			// custom Director registered an entry anyway, without binding cancel.
			s.deps.EvictionLookup.Deregister(s.Request.ID)
		} else {
			s.ensureEvictionContext()
			s.evictionBound = true
			s.deps.EvictionLookup.BindCancel(s.Request.ID, s.cancelOnEviction)
		}
	}

	if s.SchedulingRequest != nil && s.SchedulingRequest.Body != nil {
		s.ModelServerStreaming = s.SchedulingRequest.Body.Stream
	}
	s.opaqueResponse = parseResult.OpaqueResponse
	s.ObserveBatchPrefill = parseResult.ObserveBatchPrefill

	var mutatedBody []byte
	if !sameSlice(body, s.Request.RawBody) {
		mutatedBody = s.Request.RawBody
	}
	decision := s.buildRoutingDecision(ctx, s.TargetPod, mutatedBody, parseResult.SkipResponseProcessing)
	s.clearInboundRequestHeaders()

	fairnessID, priority := s.extractFairnessAndPriority()
	metrics.RecordRequestCounter(s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, s.Priority)
	metrics.RecordRequestSizes(s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, s.RequestSize)

	if parseResult.SkipResponseProcessing {
		s.responseProcessingSkipped = true
	}
	s.recordRequestProcessing()
	return decision, nil
}

func sameSlice(a, b []byte) bool {
	return len(a) == len(b) && (len(a) == 0 || &a[0] == &b[0])
}

func (s *Session) buildRoutingDecision(ctx context.Context, targetPod *fwkdl.EndpointMetadata, mutatedBody []byte, skipResponse bool) RoutingDecision {
	var targets []EndpointTarget
	if !s.omitRoutingTargets {
		targets = s.routingTargets(targetPod)
	}
	var endpointScores map[string]float64
	if s.deps.EmitEndpointScores {
		endpointScores = s.TargetEndpointScores
	}
	return RoutingDecision{
		Kind:                   DecisionRoute,
		Targets:                targets,
		EndpointScores:         endpointScores,
		HeaderMutations:        s.buildRequestHeaderMutations(ctx, s.inboundReqHeaders, s.inboundReqDuplicates),
		MutatedBody:            mutatedBody,
		SkipResponseProcessing: skipResponse,
		DynamicMetadata:        s.buildRequestDynamicMetadata(),
	}
}

func (s *Session) routingTargets(targetPod *fwkdl.EndpointMetadata) []EndpointTarget {
	if s.SchedulingRequest != nil && s.SchedulingRequest.SchedulingResult != nil {
		res := s.SchedulingRequest.SchedulingResult
		if primary := res.ProfileResults[res.PrimaryProfileName]; primary != nil && len(primary.TargetEndpoints) > 0 {
			targets := make([]EndpointTarget, 0, len(primary.TargetEndpoints))
			for _, ep := range primary.TargetEndpoints {
				if ep == nil {
					continue
				}
				md := ep.GetMetadata()
				if md == nil {
					continue
				}
				targets = append(targets, EndpointTarget{
					HostPort: net.JoinHostPort(md.GetIPAddress(), md.GetPort()),
					Metadata: md,
				})
			}
			if len(targets) > 0 {
				return targets
			}
		}
	}
	if s.TargetEndpoint != "" {
		return []EndpointTarget{{HostPort: s.TargetEndpoint, Metadata: targetPod}}
	}
	return nil
}

func (s *Session) clearInboundRequestHeaders() {
	s.inboundReqHeaders = nil
	s.inboundReqDuplicates = nil
	s.synthesizedReqMethod = ""
	s.synthesizedReqPath = ""
}

func (s *Session) isSynthesizedRequestHeader(key, value string) bool {
	return (key == ":method" && s.synthesizedReqMethod != "" && value == s.synthesizedReqMethod) ||
		(key == ":path" && s.synthesizedReqPath != "" && value == s.synthesizedReqPath)
}

// buildRequestHeaderMutations computes the request header additions and removals
// relative to the given inbound request header snapshot.
func (s *Session) buildRequestHeaderMutations(ctx context.Context, inbound map[string]string, duplicates sets.Set[string]) HeaderMutations {
	set := make(map[string]string, 4)
	set[metadata.DestinationEndpointKey] = s.TargetEndpoint
	if s.RequestSize > 0 {
		set["Content-Length"] = strconv.Itoa(s.RequestSize)
	}

	otel.GetTextMapPropagator().Inject(ctx, propagation.MapCarrier(set))

	if id, source, ok := tracing.AttributionHandoff(ctx); ok {
		set[tracing.FairnessIDHandoffHeader] = id
		set[tracing.FairnessSourceHandoffHeader] = source
	}

	var reqHeaders map[string]string
	if s.Request != nil {
		reqHeaders = s.Request.Headers
	}
	for key, value := range reqHeaders {
		if origVal, ok := inbound[key]; ok && origVal == value && !duplicates.Has(key) {
			continue
		}
		if s.isSynthesizedRequestHeader(key, value) && !duplicates.Has(key) {
			continue
		}
		forwarded := s.deps.ForwardInputControlHeaders && request.InputControlHeaders.Has(key)
		if request.IsSystemOwnedHeader(key) && !forwarded {
			continue
		}
		set[key] = value
	}
	return HeaderMutations{
		Set:    set,
		Remove: unsetRoutingHeaders(reqHeaders, inbound, set, s.deps.ForwardInputControlHeaders),
	}
}

// buildRequestDynamicMetadata constructs the envoy.lb dynamic metadata struct
// merged with any Response.DynamicMetadata fields set by request-phase plugins.
func (s *Session) buildRequestDynamicMetadata() *structpb.Struct {
	var endpointScores map[string]float64
	if s.deps.EmitEndpointScores {
		endpointScores = s.TargetEndpointScores
	}
	endpointFields := map[string]*structpb.Value{
		metadata.DestinationEndpointKey: {
			Kind: &structpb.Value_StringValue{StringValue: s.TargetEndpoint},
		},
	}
	if len(endpointScores) > 0 {
		scoreFields := make(map[string]*structpb.Value, len(endpointScores))
		for endpointAddress, score := range endpointScores {
			scoreFields[endpointAddress] = structpb.NewNumberValue(score)
		}
		endpointFields[metadata.DestinationEndpointScoresKey] = structpb.NewStructValue(&structpb.Struct{Fields: scoreFields})
	}
	dynamicMetadata := &structpb.Struct{
		Fields: map[string]*structpb.Value{
			metadata.DestinationEndpointNamespace: {
				Kind: &structpb.Value_StructValue{
					StructValue: &structpb.Struct{Fields: endpointFields},
				},
			},
		},
	}
	if s.Response != nil && s.Response.DynamicMetadata != nil {
		maps.Copy(dynamicMetadata.Fields, s.Response.DynamicMetadata.Fields)
	}
	return dynamicMetadata
}

func hasASCIIUpper(s string) bool {
	for i := range len(s) {
		if s[i] >= 'A' && s[i] <= 'Z' {
			return true
		}
	}
	return false
}

func hasSetHeader(set map[string]string, mixedCase []string, lowerKey string) bool {
	if _, ok := set[lowerKey]; ok {
		return true
	}
	for _, k := range mixedCase {
		if strings.EqualFold(k, lowerKey) {
			return true
		}
	}
	return false
}

func unsetRoutingHeaders(reqHeaders, inbound, setHeaders map[string]string, forwardInputControlHeaders bool) []string {
	var mixedBuf [4]string
	mixedCase := mixedBuf[:0]
	for k := range setHeaders {
		if hasASCIIUpper(k) {
			mixedCase = append(mixedCase, k)
		}
	}
	var extraBuf [8]string
	extras := extraBuf[:0]
	for key := range inbound {
		if strings.HasPrefix(key, ":") || key == "host" {
			continue
		}
		if _, ok := reqHeaders[key]; !ok && !eppOwnedHeaders.Has(key) && !request.IsSystemOwnedHeader(key) && !hasSetHeader(setHeaders, mixedCase, key) {
			extras = append(extras, key)
		}
	}
	// The destination header is always set, so it never needs a slot.
	remove := make([]string, 0, len(eppOwnedHeaderList)-1+len(extras))
	for _, key := range eppOwnedHeaderList {
		if hasSetHeader(setHeaders, mixedCase, key) {
			continue
		}
		if forwardInputControlHeaders && request.InputControlHeaders.Has(key) {
			if _, ok := reqHeaders[key]; ok {
				continue
			}
		}
		remove = append(remove, key)
	}
	if len(extras) > 0 {
		remove = append(remove, extras...)
		slices.Sort(remove)
	}
	return remove
}

// OnResponseHeaders processes upstream response headers, updates streaming and
// error status state, invokes the Director, and selects the response BodyMode.
func (s *Session) OnResponseHeaders(ctx context.Context, in ResponseHeadersInput) ResponseHeaderAction {
	ctx = s.activeContext(ctx)
	loggerTrace := s.sessionLogger(ctx).V(logutil.TRACE)
	respHeadersReceivedAt := time.Now()

	if s.Request == nil {
		s.Request = &requestcontrol.Request{}
	}
	// Overwrites the request-phase metadata so response plugins read the endpoint
	// the proxy reports for the response phase.
	s.Request.Metadata = in.Metadata
	if in.ServedEndpoint != "" {
		metaCopy := maps.Clone(in.Metadata)
		if metaCopy == nil {
			metaCopy = make(map[string]any, 1)
		}
		origLB, _ := metaCopy[metadata.DestinationEndpointNamespace].(map[string]any)
		if _, exists := origLB[metadata.DestinationEndpointServedKey]; !exists {
			lbCopy := maps.Clone(origLB)
			if lbCopy == nil {
				lbCopy = make(map[string]any, 1)
			}
			lbCopy[metadata.DestinationEndpointServedKey] = in.ServedEndpoint
			metaCopy[metadata.DestinationEndpointNamespace] = lbCopy
			s.Request.Metadata = metaCopy
		}
	}

	if s.Response == nil {
		s.Response = &s.resp
	}
	if len(s.Response.Headers) == 0 && len(in.Headers) > 0 {
		s.Response.Headers = maps.Clone(in.Headers)
	} else {
		if s.Response.Headers == nil {
			s.Response.Headers = make(map[string]string, len(in.Headers))
		} else {
			clear(s.Response.Headers)
		}
		maps.Copy(s.Response.Headers, in.Headers)
	}
	var synthesizedStatus string
	if in.StatusCode != 0 && s.Response.Headers[reqcommon.PseudoHeaderStatus] == "" {
		synthesizedStatus = strconv.Itoa(in.StatusCode)
		s.Response.Headers[reqcommon.PseudoHeaderStatus] = synthesizedStatus
	}

	if val, ok := s.Response.Headers[reqcommon.PseudoHeaderStatus]; ok {
		if code := errcommon.ModelServerStatusCode(val); code != "" {
			s.responseStatusCode = code
		}
	}
	if val, ok := s.Response.Headers[reqcommon.HeaderStatus]; ok {
		if code := errcommon.ModelServerStatusCode(val); code != "" {
			s.responseStatusCode = code
		}
	}

	isEventStream := reqcommon.IsEventStream(s.Response.Headers[reqcommon.HeaderContentType])
	if isEventStream {
		s.ModelServerStreaming = true
		s.toolCallingResponseEventStream = true
		if loggerTrace.Enabled() {
			loggerTrace.Info("model server is streaming response")
		}
	}

	var grpcStatus string
	if in.HasGRPCStatus {
		grpcStatus = in.GRPCStatus
	} else {
		grpcStatus = s.Response.Headers[grpcframe.HeaderStatus]
	}
	if grpcStatus != "" {
		s.ResponseGRPCStatus = grpcStatus
		if grpcStatus != grpcframe.StatusOK {
			s.setGRPCStatusError(grpcStatus)
		}
	}

	s.apply(s.deps.Director.HandleResponseHeader(ctx, &s.RequestContext))
	mutations := s.buildResponseHeaderMutations(in.Headers, in.Duplicates, synthesizedStatus)
	s.responseHeadersReceivedAt = respHeadersReceivedAt

	if s.TargetModelName != "" && s.IncomingModelName != "" && s.TargetModelName != s.IncomingModelName {
		s.responseRewriteState = s.evalResponseRewriteState(in.Duplicates)
	} else {
		s.responseRewriteState = responseRewriteUnset
	}

	action := ResponseHeaderAction{
		Mutations: mutations,
		EvictionTrailer: s.evictionBound && s.ModelServerStreaming && !in.EndOfStream &&
			s.Response.Headers[reqcommon.PseudoHeaderStatus] == "200",
	}
	if action.EvictionTrailer {
		trailers := s.Response.Headers[metadata.TrailerHeaderKey]
		if !httpguts.HeaderValuesContainsToken([]string{trailers}, errcommon.RequestDroppedReasonHeaderKey) {
			if trailers != "" {
				trailers += ", "
			}
			action.Mutations.Set[metadata.TrailerHeaderKey] = trailers + errcommon.RequestDroppedReasonHeaderKey
		}
	}
	switch {
	case s.ModelServerStreaming:
		action.BodyMode = BodyModeStream
	case s.opaqueResponse:
		action.BodyMode = BodyModeOpaque
	default:
		action.BodyMode = BodyModeBuffer
	}
	action.LengthChanges = action.BodyMode != BodyModeOpaque &&
		(s.canRewriteResponseModelName() || (s.StreamUsageRequested && isEventStream))

	s.sseObserver = s.selectSSEResponseObserver(ctx, in, isEventStream, action)
	action.FinishOnClose = s.sseObserver != nil

	if in.EndOfStream && s.opaqueResponse {
		s.responseComplete = true
		s.ResponseCompleteTimestamp = respHeadersReceivedAt
		s.handleResponseBodyAt(ctx, nil, true, respHeadersReceivedAt)
		action.DynamicMetadata = s.Response.DynamicMetadata
	}
	s.responseProcessingDuration += time.Since(respHeadersReceivedAt)
	return action
}

// buildResponseHeaderMutations computes response header additions and removals
// relative to the inbound snapshot. The adapters join Trailer declarations
// and keep the last value for other repeated names. Unchanged headers pass
// through with their original values.
func (s *Session) buildResponseHeaderMutations(inbound map[string]string, duplicates sets.Set[string], synthesizedStatus string) HeaderMutations {
	set := make(map[string]string, 4)
	set["x-went-into-resp-headers"] = "true"
	if s.FlowControlAdmitted {
		set[metadata.FlowQueueDurationHeaderKey] = strconv.FormatInt(s.FlowControlQueueDuration.Milliseconds(), 10)
	}
	if sample := s.FlowControlSaturation; s.FlowControlAdmitted && sample != nil && metadata.IsFiniteFloat(sample.Value) {
		switch sample.Stage {
		case flowcontrol.SaturationStagePrefill, flowcontrol.SaturationStageDecode, types.SaturationStageEffective:
			value := min(9.99, max(0.0, sample.Value))
			set[metadata.FlowSaturationStageHeaderKey] = sample.Stage + ";sat=" + strconv.FormatFloat(value, 'f', 2, 64)
		}
	}
	var respHeaders map[string]string
	if s.Response != nil {
		respHeaders = s.Response.Headers
	}
	for key, value := range respHeaders {
		if origVal, ok := inbound[key]; ok && origVal == value {
			continue
		}
		if key == reqcommon.PseudoHeaderStatus && synthesizedStatus != "" && value == synthesizedStatus && !duplicates.Has(key) {
			continue
		}
		if request.IsSystemOwnedHeader(key) || key == routing.FailedStageHeader {
			continue
		}
		set[key] = value
	}
	// After the upstream headers, so a request ID the model server set in its own
	// response is replaced by the one the EPP returns.
	if requestID, traceparent := s.CorrelationHeaders(); requestID != "" || traceparent != "" {
		setCorrelationHeaders(set, requestID, traceparent)
	}
	var remove []string
	if _, ok := respHeaders[routing.FailedStageHeader]; ok {
		remove = []string{routing.FailedStageHeader}
	}
	if _, upstream := inbound[metadata.FlowSaturationStageHeaderKey]; upstream && set[metadata.FlowSaturationStageHeaderKey] == "" {
		remove = append(remove, metadata.FlowSaturationStageHeaderKey)
	}
	return HeaderMutations{Set: set, Remove: remove}
}

// OnResponseBodyChunk processes one response body chunk according to the active
// BodyMode and returns the bytes to forward and any dynamic metadata.
func (s *Session) OnResponseBodyChunk(ctx context.Context, chunk []byte, endOfStream bool) ([]byte, *structpb.Struct) {
	if s.responseComplete {
		return nil, nil
	}
	ctx = s.activeContext(ctx)

	switch {
	case s.ModelServerStreaming:
		respBodyStart := time.Now()
		out := s.handleStreamingChunkAt(ctx, chunk, endOfStream, respBodyStart, respBodyStart)
		return out, s.Response.DynamicMetadata
	case s.opaqueResponse:
		respBodyStart := time.Now()
		s.ResponseSize += len(chunk)
		if s.FirstTokenTimestamp.IsZero() && len(chunk) > 0 {
			s.FirstTokenTimestamp = respBodyStart
		}
		s.observeToolCallingResponse(chunk, endOfStream, false)
		if endOfStream {
			s.responseComplete = true
			s.ResponseCompleteTimestamp = respBodyStart
			s.handleResponseBodyAt(ctx, nil, true, respBodyStart)
		}
		s.responseProcessingDuration += time.Since(respBodyStart)
		return chunk, s.Response.DynamicMetadata
	default:
		if !endOfStream {
			s.respBody = append(s.respBody, chunk...)
			return nil, nil
		}
		body := chunk
		if len(s.respBody) > 0 {
			s.respBody = append(s.respBody, chunk...)
			body = s.respBody
			s.respBody = nil
		}
		start := time.Now()
		s.responseComplete = true
		s.ResponseCompleteTimestamp = start
		s.observeToolCallingResponse(body, true, false)
		s.handleResponseBodyAt(ctx, body, true, start)
		body, _ = s.rewriteModelName(body)
		if s.responseHeadersReceivedAt.IsZero() {
			s.responseProcessingDuration += time.Since(start)
		} else {
			s.responseProcessingDuration = time.Since(s.responseHeadersReceivedAt)
		}
		return body, s.Response.DynamicMetadata
	}
}

// OnResponseBodyCompleteAt finalizes a streaming response using a caller-captured
// EOF timestamp. Used when FinishOnClose defers end-of-stream completion until
// the caller has processed the final chunk and closed the response body.
func (s *Session) OnResponseBodyCompleteAt(ctx context.Context, completedAt time.Time) ([]byte, *structpb.Struct) {
	if s.responseComplete {
		return nil, nil
	}
	if !s.ModelServerStreaming {
		return s.OnResponseBodyChunk(ctx, nil, true)
	}
	ctx = s.activeContext(ctx)
	start := time.Now()
	if completedAt.IsZero() {
		completedAt = start
	}
	out := s.handleStreamingChunkAt(ctx, nil, true, completedAt, start)
	return out, s.Response.DynamicMetadata
}

// handleStreamingChunkAt processes one chunk of a streaming response received
// at at, and returns the bytes to forward. An end-of-stream chunk completes the
// response at at. start is when the session began processing the chunk.
func (s *Session) handleStreamingChunkAt(ctx context.Context, chunk []byte, endOfStream bool, at, start time.Time) []byte {
	if endOfStream {
		s.responseComplete = true
		s.ResponseCompleteTimestamp = at
	}
	s.observeToolCallingResponse(chunk, endOfStream, false)
	s.handleResponseBodyAt(ctx, chunk, endOfStream, at)
	out := s.dropRequestedUsageFrame(chunk, endOfStream)
	out = s.rewriteStreamedModelName(out, endOfStream)
	s.responseProcessingDuration += time.Since(start)
	return out
}

// OnResponseTrailers records upstream response trailers without ending the response.
func (s *Session) OnResponseTrailers(_ context.Context, trailers map[string]string) {
	if grpcStatus := trailers[grpcframe.HeaderStatus]; grpcStatus != "" {
		s.ResponseGRPCStatus = grpcStatus
		if grpcStatus != grpcframe.StatusOK {
			wasEmpty := s.responseStatusCode == ""
			s.setGRPCStatusError(grpcStatus)
			if wasEmpty {
				s.responseStatusFromTrailer = s.responseStatusCode != ""
			}
		}
	}
}

// handleResponseBody parses response bytes, merges usage, records response
// metrics on end-of-stream, and invokes Director.HandleResponseBody.
func (s *Session) handleResponseBody(ctx context.Context, responseBytes []byte, endOfStream bool) {
	s.handleResponseBodyAt(ctx, responseBytes, endOfStream, time.Now())
}

// isPrefillProgress reports whether chunk holds only prefill progress frames, which vLLM sends
// before the first output. A frame split across two chunks counts as content.
func (s *Session) isPrefillProgress(contentType string, chunk []byte) bool {
	return s.FirstTokenTimestamp.IsZero() &&
		s.apiSurface == reqcommon.APITypeVLLMGenerate.Surface() &&
		grpcframe.IsContentType(contentType) && vllmwire.OnlyPrefillProgress(chunk)
}

func (s *Session) handleResponseBodyAt(ctx context.Context, responseBytes []byte, endOfStream bool, now time.Time) {
	if s.apiSurface == reqcommon.APISurfaceUnknown && !s.headersReceived && s.Request != nil {
		if path := s.Request.Headers[":path"]; path != "" {
			s.apiSurface = reqcommon.DetectAPISurface(path)
		}
	}
	logger := s.loggerFor(ctx)
	if debug := logger.V(logutil.DEBUG); debug.Enabled() {
		debug.Info("HandleResponseBody is triggered", "len(responseBytes)", len(responseBytes), "endOfStream", endOfStream)
	}

	s.ResponseSize += len(responseBytes)
	contentType := s.Response.Headers[reqcommon.HeaderContentType]
	// beforeContent reports a chunk that a stream opens with while prefill runs, such as the keepalives of the P/D
	// sidecar. It carries no response content, so it is not the first response byte.
	beforeContent := reqcommon.IsEventStream(contentType) && s.sseOpening.OnlyComments(responseBytes) ||
		s.isPrefillProgress(contentType, responseBytes)
	if !beforeContent && s.FirstTokenTimestamp.IsZero() && len(responseBytes) > 0 {
		s.FirstTokenTimestamp = now
	}

	if !beforeContent && s.ModelServerStreaming && len(responseBytes) > 0 {
		if !s.lastChunkReceivedTimestamp.IsZero() {
			itl := now.Sub(s.lastChunkReceivedTimestamp).Seconds()
			if itl >= 0 && s.itlObserver == nil {
				fairnessID, priority := s.extractFairnessAndPriority()
				s.itlObserver = metrics.InterTokenLatencyObserver(s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority)
			}
			metrics.ObserveInterTokenLatency(ctx, s.itlObserver, itl)
		}
		s.lastChunkReceivedTimestamp = now
	}

	if s.sseObserver != nil {
		s.syncSSEResponseObserver(endOfStream)
	} else {
		parser, err := s.getOrResolveParser()
		var parsedResp *fwkrh.ParsedResponse
		parseBytes := responseBytes
		if reqcommon.IsEventStream(contentType) {
			parseBytes = completeSSELines(ctx, s, responseBytes, endOfStream)
			if len(parseBytes) > 0 && !endOfStream {
				s.AdvanceBatchPrefill(parseBytes)
			}
			if s.responseStatusCode == "" {
				status := reqcommon.SSEChunkErrorStatus(parseBytes)
				if status == 0 && s.apiSurface == reqcommon.APITypeSGLangGenerate.Surface() {
					status = reqcommon.SGLangGenerateAbortStatus(parseBytes)
				}
				if status != 0 {
					s.ResponseStreamErrorStatus = status
					s.responseStatusCode = errcommon.ModelServerStatusCode(strconv.Itoa(status))
				}
			}
		} else if grpcframe.IsContentType(contentType) {
			parseBytes = completeGRPCFrames(ctx, s, responseBytes, endOfStream)
			// SGLang's gRPC stream reports a failure after its headers in a
			// GenerateStreamItem error item, and its grpc-status can stay OK.
			// vLLM's gRPC messages reuse the item's field numbers, so only SGLang
			// streams are scanned. A buffered body is parsed after the trailers, so
			// the item's status replaces the one a grpc-status trailer set.
			if s.apiSurface == reqcommon.APITypeSGLangGenerate.Surface() && len(parseBytes) > 0 &&
				(s.responseStatusCode == "" || (s.responseStatusFromTrailer && !s.evicted)) {
				if status := sglangwire.StreamErrorStatus(parseBytes); status != 0 {
					s.ResponseStreamErrorStatus = status
					s.responseStatusCode = errcommon.ModelServerStatusCode(strconv.Itoa(status))
					s.responseStatusFromTrailer = false
				}
			}
		}

		if err != nil {
			logger.Error(err, "parsing response: failed to resolve parser")
		} else if len(parseBytes) > 0 || endOfStream {
			before := time.Now()
			parsedResp, err = parser.ParseResponse(ctx, parseBytes, s.Response.Headers, endOfStream)
			elapsed := time.Since(before).Seconds()
			if s.responseParserLatencyObserver == nil {
				name := parser.TypedName()
				s.responseParserLatencyObserver = metrics.PluginProcessingLatencyObserver(fwkrh.ResponseParsingExtensionPoint, name.Type, name.Name)
			}
			s.responseParserLatencyObserver.Observe(elapsed)
			if err != nil {
				logger.Error(err, "parsing response")
			}
		}
		if parsedResp != nil {
			s.StreamedEvents += parsedResp.StreamedEvents
		}
		if parsedResp != nil && parsedResp.Usage != nil {
			mergeUsage(&s.Usage, *parsedResp.Usage)
			if parsedResp.DisjointInputTokens != nil {
				mergeDisjointInput(&s.Usage, &s.disjointInput, *parsedResp.DisjointInputTokens)
			}
		}
		// Merge salvaged usage after the parser so a dropped line after a parsed line wins.
		if s.salvagedUsage != nil {
			mergeUsage(&s.Usage, *s.salvagedUsage)
			s.salvagedUsage = nil
		}
		var samples map[int]int
		if parsedResp != nil {
			samples = parsedResp.SampleCompletionTokens
		}
		if len(samples) > 0 || s.sampleCompletionTokens != nil {
			mergeSampleCompletionTokens(&s.Usage, &s.sampleCompletionTokens, samples, s.salvagedCompletionTokens)
		}
		if endOfStream && parsedResp != nil && s.responseStatusCode == "" {
			s.Completion = parsedResp.Completion
		}
	}
	if endOfStream {
		fairnessID, priority := s.extractFairnessAndPriority()
		metrics.RecordInputTokens(s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, s.Usage.PromptTokens)
		metrics.RecordOutputTokens(s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, s.Usage.CompletionTokens)
		if s.Usage.PromptTokenDetails != nil {
			metrics.RecordPromptCachedTokens(s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, s.Usage.PromptTokenDetails.CachedTokens)
		}
		metrics.RecordNormalizedTimePerOutputToken(ctx, s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, s.RequestReceivedTimestamp, s.ResponseCompleteTimestamp, s.Usage.CompletionTokens)
		metrics.RecordRequestLatencies(ctx, s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, s.RequestReceivedTimestamp, s.ResponseCompleteTimestamp)
		metrics.RecordResponseSizes(s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, s.ResponseSize)
		ttftRecorded := metrics.RecordRequestTTFT(ctx, s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, s.ModelServerStreaming, s.RequestReceivedTimestamp, s.FirstTokenTimestamp)
		metrics.RecordRequestTPOT(ctx, s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, s.ModelServerStreaming, s.RequestReceivedTimestamp, s.FirstTokenTimestamp, s.ResponseCompleteTimestamp, s.Usage.CompletionTokens)
		recordUsageOnSpan(trace.SpanFromContext(ctx), s, ttftRecorded)
	}
	// Plugins treat their first body call as the first response byte, so a chunk
	// before the content reaches them only when it ends the stream.
	if !endOfStream && (len(responseBytes) == 0 || beforeContent) {
		return
	}
	s.apply(s.deps.Director.HandleResponseBody(ctx, &s.RequestContext, endOfStream))
}

func recordUsageOnSpan(span trace.Span, s *Session, ttftRecorded bool) {
	if !span.IsRecording() {
		return
	}
	attrs := make([]attribute.KeyValue, 0, 4)
	if s.Usage.PromptTokens > 0 {
		attrs = append(attrs, semconv.GenAIUsageInputTokens(s.Usage.PromptTokens))
	}
	if s.Usage.CompletionTokens > 0 {
		attrs = append(attrs, semconv.GenAIUsageOutputTokens(s.Usage.CompletionTokens))
	}
	if s.Usage.PromptTokenDetails != nil {
		attrs = append(attrs, semconv.GenAIUsageCacheReadInputTokens(s.Usage.PromptTokenDetails.CachedTokens))
	}
	if ttftRecorded && s.ModelServerStreaming {
		attrs = append(attrs, semconv.LLMDEPPTTFTMs(float64(s.FirstTokenTimestamp.Sub(s.RequestReceivedTimestamp))/float64(time.Millisecond)))
	}
	span.SetAttributes(attrs...)
}

// EvictionTrailerReason reports an eviction after the adapter sent headers
// announcing an eviction trailer. The adapter owns all session calls.
func (s *Session) EvictionTrailerReason() errcommon.RequestDroppedReason {
	if s.responseComplete || context.Cause(s.ctx) != errEvicted {
		return ""
	}
	if !s.evicted {
		s.recordEviction(s.Request.ID)
	}
	if s.droppedReason() == "" {
		return errcommon.RequestDroppedReasonEvicted
	}
	return s.droppedReason()
}

// EvictionReply returns the LocalReply for an evicted session, or nil when the
// session was not evicted, skips response processing, or already completed its
// response.
func (s *Session) EvictionReply() *LocalReply {
	if !s.evicted && context.Cause(s.ctx) != errEvicted {
		return nil
	}
	if s.responseComplete || s.responseProcessingSkipped {
		if !s.evictionIgnoredLogged {
			s.evictionIgnoredLogged = true
			msg := "Eviction signal received but response already complete, ignoring"
			if !s.responseComplete {
				msg = "Eviction signal received but response processing is skipped, ignoring"
			}
			s.sessionLogger(s.callCtx).V(logutil.DEBUG).Info(msg, "requestID", s.RequestID())
		}
		return nil
	}
	if !s.evicted {
		var reqID string
		if s.Request != nil {
			reqID = s.Request.ID
		}
		s.recordEviction(reqID)
		s.sessionLogger(s.callCtx).Info("Request evicted by flow control", "requestID", reqID)
	}
	return s.formatEvictionReply()
}

func (s *Session) recordEviction(reqID string) {
	s.evicted = true
	if s.responseStatusCode == "" {
		s.responseStatusCode = errcommon.ResourceExhausted
	}
	if s.deps.EvictionLookup != nil && s.evictionBound && reqID != "" {
		s.requestDroppedReason = new(s.deps.EvictionLookup.GetReason(reqID))
	}
}

func (s *Session) droppedReason() errcommon.RequestDroppedReason {
	if s.requestDroppedReason == nil {
		return ""
	}
	return *s.requestDroppedReason
}

func (s *Session) formatEvictionReply() *LocalReply {
	evicted := errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "request evicted by flow control"}
	s.responseStatusCode = evicted.Code
	if reason := s.droppedReason(); reason != "" {
		evicted.Headers = map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(reason)}
	}
	formatted, err := errcommon.FormatError(evicted, s.APIType(), s.RequestID())
	if err != nil {
		headers := maps.Clone(evicted.Headers)
		if headers == nil {
			headers = make(map[string]string, 1)
		}
		headers[reqcommon.HeaderContentType] = "text/plain; charset=utf-8"
		return &LocalReply{
			StatusCode: http.StatusTooManyRequests,
			GRPCCode:   codes.ResourceExhausted,
			Headers:    s.withCorrelationHeaders(headers),
			Body:       []byte(evicted.Msg),
		}
	}
	headers := formatted.Headers
	if headers == nil {
		headers = make(map[string]string, 1)
	}
	headers[reqcommon.HeaderContentType] = reqcommon.ContentTypeJSON
	return &LocalReply{
		StatusCode: formatted.StatusCode,
		GRPCCode:   formatted.GRPCCode,
		Headers:    s.withCorrelationHeaders(headers),
		Body:       formatted.Body,
	}
}

// Close releases eviction state, records terminal metrics and span status, runs
// abnormal-termination cleanup when a target pod was selected without reaching
// end-of-stream, closes tool-calling detectors, ends the span, and cancels Context.
// Close is idempotent.
func (s *Session) Close(ctx context.Context) {
	if s.closed {
		return
	}
	s.closed = true

	var reqID string
	if s.Request != nil {
		reqID = s.Request.ID
	}
	if !s.evicted && !s.responseComplete && !s.responseProcessingSkipped && context.Cause(s.ctx) == errEvicted {
		s.recordEviction(reqID)
	}
	if s.deps.EvictionLookup != nil && s.evictionBound && reqID != "" {
		s.deps.EvictionLookup.Deregister(reqID)
	}
	if s.cancelCause != nil {
		s.cancelCause(nil)
	}

	var ctxErr error
	if ctx != nil {
		ctxErr = ctx.Err()
	}
	metricCtx := s.callCtx
	if metricCtx == nil {
		metricCtx = ctx
	}
	if metricCtx == nil {
		metricCtx = context.Background()
	}

	if s.sseObserver != nil && !s.responseComplete {
		s.syncSSEResponseObserver(true)
	}

	fairnessID, priority := s.extractFairnessAndPriority()
	if s.responseStatusCode != "" {
		metrics.RecordRequestErrCounter(metricCtx, s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, s.responseStatusCode)
	} else if s.lastErr != nil {
		metrics.RecordRequestErrCounter(metricCtx, s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, errcommon.CanonicalCode(s.lastErr))
	}
	if outcome, reason, ok := s.requestOutcome(s.lastErr, ctxErr); ok {
		metrics.RecordRequestOutcome(s.IncomingModelName, s.TargetModelName, s.apiSurface, fairnessID, priority, outcome, reason)
	}
	if s.span != nil {
		if s.lastErr != nil {
			s.span.RecordError(s.lastErr)
			s.span.SetStatus(otelcodes.Error, s.lastErr.Error())
		} else if s.responseStatusCode != "" {
			s.span.SetStatus(otelcodes.Error, s.responseStatusCode)
		}
	}
	if s.runningRequestsGauge != nil {
		s.runningRequestsGauge.Dec()
	}

	if s.TargetPod != nil && !s.responseComplete && s.deps.Director != nil {
		s.TerminationCause = s.terminationCause(ctxErr)
		cleanupCtx := log.IntoContext(context.Background(), s.sessionLogger(ctx))
		s.deps.Director.HandleResponseBody(cleanupCtx, &s.RequestContext, true)
	}

	if s.responseProcessingDuration > 0 {
		metrics.RecordResponseProcessingLatency(s.apiSurface, s.responseProcessingDuration)
	}
	if !s.responseHeadersReceivedAt.IsZero() {
		s.recordToolCallingResponse()
	}
	s.clearToolCallingResponseDetectors()
	if s.span != nil {
		s.span.End()
	}
}

func (s *Session) setGRPCStatusError(grpcStatus string) {
	if s.responseStatusCode == "" {
		s.responseStatusCode = errcommon.ModelServerStatusCode(strconv.Itoa(grpcframe.HTTPStatus(grpcStatus)))
	}
	s.TerminationCause = fwkrh.TerminationCauseError
}

func (s *Session) terminationCause(ctxErr error) fwkrh.TerminationCause {
	switch {
	case s.evicted:
		return fwkrh.TerminationCauseEvicted
	case s.answered:
		return fwkrh.TerminationCauseAnswered
	case s.responseProcessingSkipped:
		return fwkrh.TerminationCauseNotObserved
	case ctxErr != nil:
		return fwkrh.TerminationCauseClientDisconnect
	default:
		return fwkrh.TerminationCauseError
	}
}

func (s *Session) requestOutcome(err, ctxErr error) (outcome, reason string, ok bool) {
	if !s.bodyReceived || s.responseProcessingSkipped {
		return "", "", false
	}
	switch {
	case s.evicted:
		return OutcomeEvicted, string(s.droppedReason()), true
	case err != nil:
		if e, isErr := err.(errcommon.Error); isErr {
			if dropped := e.Headers[errcommon.RequestDroppedReasonHeaderKey]; dropped != "" {
				if dropped == string(errcommon.RequestDroppedReasonContextCancelled) {
					return OutcomeCancelled, dropped, true
				}
				return OutcomeRejected, dropped, true
			}
		}
		return OutcomeFailed, errcommon.CanonicalCode(err), true
	case s.responseStatusCode != "":
		return OutcomeFailed, s.responseStatusCode, true
	case s.answered:
		return OutcomeDeferred, s.AnswerReason, true
	case s.responseComplete:
		if s.TerminationCause == fwkrh.TerminationCauseError {
			return OutcomeFailed, errcommon.ModelServerError, true
		}
		return OutcomeCompleted, "", true
	case ctxErr != nil:
		return OutcomeCancelled, "", true
	default:
		return OutcomeFailed, errcommon.Unknown, true
	}
}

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
		if len(value) > MaxBaggageAttributeValueLen {
			end := MaxBaggageAttributeValueLen
			for end > 0 && !utf8.RuneStart(value[end]) {
				end--
			}
			value = value[:end]
		}
		attrs = append(attrs, attribute.String(key, value))
	}
	return attrs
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
	if bytes.Equal(inboundBody, outboundBody) || inbound.CanSkipCapture(outboundBody) {
		return toolcalling.CompareRequests(inbound, inbound)
	}
	outbound, err := toolcalling.CaptureRequestJSON(surface, outboundBody)
	if err != nil {
		return nil, err
	}
	return toolcalling.CompareRequests(inbound, outbound)
}

func (s *Session) observeToolCallingResponse(body []byte, endOfStream, forwarded bool) {
	if s == nil || !s.toolCallingRequest || s.toolCallingResponseRecorded || s.span == nil || !s.span.IsRecording() {
		return
	}
	detector, present := &s.toolCallingUpstreamDetector, &s.toolCallingUpstreamPresent
	if forwarded {
		start := time.Now()
		defer func() { s.responseProcessingDuration += time.Since(start) }()
		detector, present = &s.toolCallingForwardedDetector, &s.toolCallingForwardedPresent
	}
	if *detector == nil {
		responseDetector, err := toolcalling.NewResponseDetector(s.toolCallingSurface, s.toolCallingResponseEventStream)
		if err != nil {
			return
		}
		*detector = responseDetector
	}
	*present = (*detector).Observe(body, endOfStream)
}

func (s *Session) recordToolCallingResponse() {
	if s == nil || !s.toolCallingRequest || s.toolCallingResponseRecorded || s.span == nil || !s.span.IsRecording() {
		return
	}
	s.toolCallingResponseRecorded = true
	s.span.SetAttributes((toolcalling.ResponseSummary{
		ToolCallingRequested:         true,
		UpstreamToolCallPresent:      s.toolCallingUpstreamPresent,
		ForwardedToolCallPresent:     s.toolCallingForwardedPresent,
		UpstreamDetectionIncomplete:  !s.responseComplete || s.toolCallingUpstreamDetector.DetectionIncomplete(),
		ForwardedDetectionIncomplete: !s.toolCallingForwardedComplete || s.toolCallingForwardedDetector.DetectionIncomplete(),
	}).SpanAttributes()...)
}

func (s *Session) clearToolCallingResponseDetectors() {
	if s == nil {
		return
	}
	if s.toolCallingUpstreamDetector != nil {
		s.toolCallingUpstreamDetector.Close()
		s.toolCallingUpstreamDetector = nil
	}
	if s.toolCallingForwardedDetector != nil {
		s.toolCallingForwardedDetector.Close()
		s.toolCallingForwardedDetector = nil
	}
}
