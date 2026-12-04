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

// Package requestcontrol defines the Director component responsible for orchestrating request processing after initial
// parsing.
package requestcontrol

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"math/rand"
	"net"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/cespare/xxhash/v2"
	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genproto/googleapis/api/httpbody"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	apixv1 "github.com/llm-d/llm-d-router/apix/v1"
	"github.com/llm-d/llm-d-router/apix/v1alpha2"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/epp/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/datastore"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/prefixmetrics"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentidentity"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/agentlineage"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/util/rendezvous"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
	requtil "github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

const (
	// dataProducerTimeout is the default per-producer execution timeout. A
	// producer overrides it by implementing requesthandling.TimeoutAwareProducer.
	dataProducerTimeout       = 400 * time.Millisecond
	responseBodyQueueCapacity = 100
)

// Datastore defines the interface required by the Director.
type Datastore interface {
	PoolGet() (*datalayer.EndpointPool, error)
	ObjectiveGet(objectiveName string) *apixv1.InferenceObjective
	PodList(predicate func(fwkdl.Endpoint) bool) []fwkdl.Endpoint
	// ModelRewriteGet returns the highest-precedence rewrite rule for a given
	// model name (prioritizing exact matches over generic wildcard rules) and
	// the name of the InferenceModelRewrite object.
	ModelRewriteGet(modelName string) (*v1alpha2.InferenceModelRewriteRule, string)
}

// Scheduler defines the interface required by the Director for scheduling.
type Scheduler interface {
	Schedule(ctx context.Context, request *fwksched.InferenceRequest, candidateEndpoints []fwksched.Endpoint) (result *fwksched.SchedulingResult, err error)
}

// NewDirectorWithConfig creates a new Director instance with all dependencies.
func NewDirectorWithConfig(
	datastore Datastore,
	scheduler Scheduler,
	admissionController AdmissionController,
	endpointCandidates contracts.EndpointCandidates,
	config *Config,
	poolName string,
) *Director {
	return &Director{
		datastore:             datastore,
		scheduler:             scheduler,
		admissionController:   admissionController,
		endpointCandidates:    endpointCandidates,
		requestControlPlugins: *config,
		defaultPriority:       0, // define default priority explicitly
		poolName:              poolName,
		scheduleSem:           make(chan struct{}, 1),
	}
}

// responseBodyWork represents a unit of work to be processed by the async response body queue.
type responseBodyWork struct {
	ctx            context.Context
	response       *fwkrh.Response
	targetEndpoint *fwkdl.EndpointMetadata
}

type scopedResponseStreamingPlugin struct {
	request         *fwksched.InferenceRequest
	latencyObserver prometheus.Observer
	// panicked is set once the plugin has panicked on this response.
	panicked bool
}

// responseBodyQueue is a per-request async queue for processing response body plugin calls.
// It ensures chunks are processed in order via a channel while keeping plugin execution
// off the critical streaming path.
type responseBodyQueue struct {
	ch     chan responseBodyWork
	done   chan struct{} // closed when the processing goroutine exits
	mu     sync.Mutex
	closed bool
	// plugins holds the per-request scoped input and metric observer for each
	// ResponseStreaming plugin, in plugin order, for every chunk of the response.
	plugins []scopedResponseStreamingPlugin
}

func newResponseBodyQueue() *responseBodyQueue {
	return &responseBodyQueue{
		ch:   make(chan responseBodyWork, responseBodyQueueCapacity),
		done: make(chan struct{}),
	}
}

func (q *responseBodyQueue) enqueue(work responseBodyWork) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.closed {
		return false
	}
	q.ch <- work
	return true
}

func (q *responseBodyQueue) closeAndWait() {
	q.mu.Lock()
	if !q.closed {
		q.closed = true
		close(q.ch)
	}
	q.mu.Unlock()
	<-q.done
}

// Director orchestrates the request handling flow after initial parsing by the handler.
// Its responsibilities include:
// - Retrieving request metadata and relevant objectives.
// - Determining candidate pods.
// - Performing admission control via the AdmissionController.
// - Scheduling the request to target pod(s) via the Scheduler.
// - Running PreRequest plugins.
// - Preparing the request context for the Envoy ext_proc filter to route the request.
// - Running PostResponse plugins.
type Director struct {
	datastore             Datastore
	scheduler             Scheduler
	admissionController   AdmissionController
	endpointCandidates    contracts.EndpointCandidates
	requestControlPlugins Config
	// We just need a pointer to an int32 variable since Priority is a pointer in InferenceObjective.
	// No need to set this in the constructor, since the value we want is the default (0)
	// and value types cannot be nil.
	defaultPriority int32

	// responseBodyQueues maps request contexts to their async processing channels.
	// Each request gets a dedicated channel and goroutine to ensure chunks are processed in order while not blocking the
	// streaming response path. The request context key avoids coupling independent streams that reuse the same
	// x-request-id header.
	responseBodyQueues sync.Map

	// requestEvictor, when set, tracks dispatched requests for demand-driven in-flight eviction.
	requestEvictor *eviction.RequestEvictor

	// spanKind is the kind of the request_orchestration span. Zero selects
	// trace.SpanKindServer.
	spanKind trace.SpanKind

	// captureRecorder samples scheduling decisions for the scheduling capture
	// endpoints; nil when they are disabled.
	captureRecorder *capture.Recorder

	// poolName is the inference_pool label on per-request metrics. It must match the name the
	// runner passes to metrics.InitFairnessIDResolutionMetrics.
	poolName string

	// warnedCoordinatorStrip tracks a bitmask of distinct misconfiguration
	// reasons already warned for sanitized Coordinator transfer parameters and
	// dropped routing headers, ensuring each reason logs at most once per
	// Director.
	warnedCoordinatorStrip atomic.Uint32

	// serializedPlanOnce caches the producer and PreRequest partitioning for
	// requestControlPlugins.serializeSchedulingProducers so HandleRequest avoids
	// per-request partition allocations on the hot path.
	serializedPlanOnce sync.Once
	serializedPlan     serializedPlan

	// scheduleSem is a 1-buffered semaphore that serializes the
	// Produce -> Admit -> Schedule -> PreRequest critical section for
	// configured serializeSchedulingProducers while honoring ctx.Done().
	scheduleSemOnce sync.Once
	scheduleSem     chan struct{}
}

// getInferenceObjective fetches the inferenceObjective from the datastore otherwise creates a new one based on reqCtx.
func (d *Director) getInferenceObjective(ctx context.Context, reqCtx *RequestContext) *apixv1.InferenceObjective {
	infObjective := d.datastore.ObjectiveGet(reqCtx.ObjectiveKey)
	if infObjective == nil {
		log.FromContext(ctx).V(logutil.VERBOSE).Info("No associated InferenceObjective found, using default", "objectiveKey", reqCtx.ObjectiveKey)
		infObjective = &apixv1.InferenceObjective{
			Spec: apixv1.InferenceObjectiveSpec{
				Priority: &d.defaultPriority,
			},
		}
	} else if infObjective.Spec.Priority == nil {
		// The API defines an unset priority as 0. Copy before defaulting:
		// stored objectives are shared with concurrent readers.
		copied := *infObjective
		copied.Spec.Priority = ptr.To(int32(0))
		infObjective = &copied
	}
	return infObjective
}

// HandleRequest orchestrates the request lifecycle.
// It always returns the requestContext even in the error case, as the request context is used in error handling.
func (d *Director) HandleRequest(ctx context.Context, reqCtx *RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) (_ *RequestContext, err error) {
	tracer := tracing.Tracer("llm-d-router/pkg/epp/requestcontrol")
	spanKind := d.spanKind
	if spanKind == trace.SpanKindUnspecified {
		spanKind = trace.SpanKindServer
	}
	ctx, span := tracer.Start(ctx, "request_orchestration", trace.WithSpanKind(spanKind))
	// An error while admitting (admission controller, candidate lookup, screeners, Admitter plugins)
	// is the admission rejection. Later failures leave the decision as admitted.
	admitting := false
	// untypedDenier is the type of an Admitter whose untyped denial is returned as Internal.
	var untypedDenier string
	defer func() {
		if err != nil {
			span.RecordError(err)
			span.SetStatus(codes.Error, err.Error())
			if admitting && span.IsRecording() {
				reason := admissionReason(err)
				if untypedDenier != "" {
					reason = "admitter:" + untypedDenier
				}
				span.SetAttributes(
					semconv.LLMDEPPAdmissionDecision("rejected"),
					semconv.LLMDEPPAdmissionReason(reason),
				)
			}
		}
		span.End()
	}()

	logger := log.FromContext(ctx)

	// Record the client-facing model for every request, including forwarded-unchanged ones.
	reqCtx.IncomingModelName = inferenceRequestBody.Model

	// Remove untrusted client fields before model rewrite, token-producer, and
	// PreRequest plugins (p2psource, forwardtokens, selectivekv) run so
	// untrusted caller fields cannot steer tokenization or KV transfer.
	//
	// Both checks verify a proof over the wire body and share its digest. The
	// digest stays local, because the session drops RawBody before it ends.
	bodyDigest := reqcommon.NewBodyDigest(reqCtx.Request.RawBody)
	if err := d.sanitizeClientFields(ctx, reqCtx, inferenceRequestBody, bodyDigest); err != nil {
		return reqCtx, err
	}
	d.sanitizeRoutingHeaders(ctx, reqCtx, bodyDigest)

	if err := d.modelRewriteIfNeeded(ctx, reqCtx, inferenceRequestBody); err != nil {
		return reqCtx, err
	}
	// Before any DataProducer runs, so the payload is not written while a
	// timed-out producer can still read it.
	d.streamUsageRequestIfNeeded(reqCtx, inferenceRequestBody)

	infObjective := d.getInferenceObjective(ctx, reqCtx)
	priority := int(*infObjective.Spec.Priority)
	reqCtx.Priority = priority
	requestObjectives := fwksched.RequestObjectives{Priority: priority}

	span.SetAttributes(
		attribute.String("target_model", reqCtx.TargetModelName),
		attribute.Int("request_prio", priority),
	)

	if reqCtx.Request.Headers == nil {
		reqCtx.Request.Headers = map[string]string{}
	}
	fairnessID, _ := metadata.GetLowerCaseHeaderValue(reqCtx.Request.Headers, metadata.FlowFairnessIDKey)

	// Prepare InferenceRequest (needed for both saturation detection and Scheduler)
	reqCtx.SchedulingRequest = &fwksched.InferenceRequest{
		RequestID:         reqCtx.Request.ID,
		TargetModel:       reqCtx.TargetModelName,
		Body:              inferenceRequestBody,
		Headers:           reqCtx.Request.Headers,
		FairnessID:        fairnessID,
		Objectives:        requestObjectives,
		RequestSizeBytes:  reqCtx.RequestSize,
		ReceivedTimestamp: reqCtx.RequestReceivedTimestamp,
	}

	// The served priority is bound before admission, after the RequestHeader phase and the
	// resolved band, which may change it.
	logger = logger.WithValues("objectiveKey", reqCtx.ObjectiveKey, "incomingModelName", reqCtx.IncomingModelName, "targetModelName", reqCtx.TargetModelName, "seededPriority", infObjective.Spec.Priority)
	ctx = log.IntoContext(ctx, logger)
	logger.V(logutil.DEBUG).Info("LLM request assembled")

	// Producers may hold per-request state between RequestHeader or Produce and
	// PreRequest, where they normally release it. Release it here for every path
	// that leaves HandleRequest before prepareRequest succeeds, including a
	// RequestHeader error, a flow-control rejection, no endpoint candidates, a
	// producer panic, screeners eliminating every candidate, an Admitter denial,
	// a scheduler error, or a prepareRequest failure even after PreRequest
	// plugins ran.
	reachedPreRequest := false
	defer func() {
		if !reachedPreRequest {
			d.releaseProducerState(ctx, reqCtx.SchedulingRequest)
		}
	}()

	tenantFromKey, err := d.runRequestHeaderProcessors(ctx, reqCtx.SchedulingRequest)
	if err != nil {
		return reqCtx, err
	}
	// A RequestHeaderProcessor may set the priority through PriorityKey (e.g. a QoS class
	// downgrade); admission, metrics, logs and the body priority rewrite all follow it.
	if p := reqCtx.SchedulingRequest.Objectives.Priority; p != priority {
		priority = p
		reqCtx.Priority = p
		span.SetAttributes(attribute.Int("request_prio", p))
	}
	// Derive the FairnessID from the fairness-ID header (tenant identity) and
	// the derived-root or agent-identity attribute (program/session identity).
	// The derived root, published by the agent-lineage plugin, is the session
	// ID of the root request of the request's tree and takes precedence over
	// the raw agent identity. Composition is opt-in through
	// requestHandler.composeFairnessIDs. When enabled, the tenant is
	// percent-encoded and joined with the root or session as
	// "<tenant>/<root>", so flow control keys one queue per program while the
	// tenant stays visible for isolation and metric labels. Encoding "%" and
	// "/" keeps the first segment exactly the tenant, so a tenant carrying
	// either character cannot collide with another tenant's composed key, and
	// root or session IDs stay free to contain the separator. A request with
	// a root but no fairness header composes onto the default tenant
	// ("<default-tenant>/<root>"). When disabled, the fairness-ID header keys
	// the flow as sent, a headerless request keys on its root or session
	// alone, and a request carrying neither identity falls back to the
	// default flow.
	source := tracing.AttributionSourceHeader
	if tenantFromKey {
		source = tracing.AttributionSourceTenantKey
	}
	tenantID := reqCtx.SchedulingRequest.FairnessID
	root, _ := fwksched.ReadRequestAttribute[string](reqCtx.SchedulingRequest, agentlineage.DerivedRootKey)
	agentID, _ := fwksched.ReadRequestAttribute[string](reqCtx.SchedulingRequest, agentidentity.AgentIdentityKey)
	programID := root
	if programID == "" {
		programID = agentID
	}
	switch {
	case tenantID != "" && d.requestControlPlugins.ComposeFairnessIDs():
		tenantID = metadata.EscapeTenantID(tenantID)
		if programID != "" {
			reqCtx.SchedulingRequest.FairnessID = tenantID + metadata.FairnessIDTenantSeparator + programID
		} else {
			reqCtx.SchedulingRequest.FairnessID = tenantID
		}
	case tenantID != "":
		// A tenant-only request keys the flow on the fairness ID as sent.
	case root != "":
		if d.requestControlPlugins.ComposeFairnessIDs() {
			reqCtx.SchedulingRequest.FairnessID = reqcommon.DefaultTenantID + metadata.FairnessIDTenantSeparator + root
		} else {
			reqCtx.SchedulingRequest.FairnessID = root
		}
		source = tracing.AttributionSourceDerivedRoot
	case agentID != "":
		reqCtx.SchedulingRequest.FairnessID = agentID
		source = tracing.AttributionSourceAgentIdentity
	default:
		reqCtx.SchedulingRequest.FairnessID = reqcommon.DefaultFairnessID
		source = tracing.AttributionSourceDefault
	}
	// Flow control keeps one flow, holding the ID, per distinct fairness ID
	// until GC, so a client-chosen ID must not set the size of that state.
	reqCtx.SchedulingRequest.FairnessID = boundFairnessID(reqCtx.SchedulingRequest.FairnessID)
	tracing.SetRequestAttribution(ctx, reqCtx.SchedulingRequest.FairnessID, source)
	tracing.AttributeRequest(ctx, span)
	metrics.RecordFairnessIDResolution(d.poolName, reqCtx.SchedulingRequest.FairnessID, source)

	// A plugin may publish a resolved band: the seeded objective priority, a
	// parent's band, or the minimum of the two. A priority a RequestHeader
	// processor declared through PriorityKey (e.g. a qos-contract downgrade) is
	// a ceiling on that band: the band may lower it, never raise it, so a
	// declared downgrade holds whatever band a resolver computes. With no
	// declared priority the band replaces the seeded objective priority, so
	// inheritance can still raise a child above its own objective. Applying the
	// result here, before admission, finalizes the request's band: bands resolve
	// once and queued requests never migrate across them.
	if resolvedBand, ok := fwksched.ReadRequestAttribute[int](reqCtx.SchedulingRequest, agentlineage.ResolvedBandKey); ok {
		if declared, ok := fwksched.ReadRequestAttribute[int](reqCtx.SchedulingRequest, fwkrh.PriorityKey); ok {
			// The resolver records the uncapped band for this session, and its
			// children inherit that band. The cap holds across a tree only
			// because each child is capped again by its own declared priority,
			// as qos-contract declares one on every request in enforce-limits.
			resolvedBand = min(resolvedBand, declared)
		}
		priority = resolvedBand
		reqCtx.Priority = resolvedBand
		reqCtx.SchedulingRequest.Objectives.Priority = resolvedBand
		span.SetAttributes(attribute.Int("request_prio", priority))
	}
	logger = logger.WithValues("priority", priority)
	ctx = log.IntoContext(ctx, logger)

	admitting = true
	// Admit may block until flow control admits the request.
	if err := d.admissionController.Admit(ctx, reqCtx, priority); err != nil {
		return reqCtx, err
	}
	// IsRecording guards keep the tracing-disabled path allocation-free.
	if reqCtx.FlowControlAdmitted && span.IsRecording() {
		// Fractional milliseconds: queue waits are often below 1ms.
		span.SetAttributes(semconv.LLMDEPPAdmissionQueueDurationMs(float64(reqCtx.FlowControlQueueDuration) / float64(time.Millisecond)))
	}
	reservationPending := false
	reservationReleaser, hasReservationReleaser := d.admissionController.(dispatchReservationReleaser)
	releaseReservation := func() {
		if reservationPending {
			reservationReleaser.ReleaseDispatchReservation(reqCtx.SchedulingRequest.RequestID)
			reservationPending = false
		}
	}
	if hasReservationReleaser {
		reservationPending = true
		defer releaseReservation()
	}

	endpointCandidates := d.endpointCandidates.Locate(ctx, reqCtx.Request.Metadata)
	if len(endpointCandidates) == 0 {
		return reqCtx, errcommon.Error{
			Code:    errcommon.ServiceUnavailable,
			Msg:     "failed to find endpoint candidates for serving the request",
			Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
		}
	}

	snapshotOfCandidatePods := d.toSchedulerEndpoints(endpointCandidates)
	// A producer whose RequestHandling run fails leaves its keys missing for the
	// Scheduling phase too, so producers requiring them are skipped there.
	missingKeys := map[string]struct{}{}
	if err := d.runDataProducers(ctx, fwkrh.RequestHandlingDataProducerExtensionPoint, d.requestControlPlugins.requestHandlingDataProducers,
		reqCtx.SchedulingRequest, snapshotOfCandidatePods, missingKeys); err != nil {
		var panicked *producerPanicError
		if errors.As(err, &panicked) {
			return reqCtx, panicked.err
		}
		// Don't fail the request if DataProducer plugins return an error.
		logger.Error(err, "failed to prepare request handling data")
	}
	snapshotOfCandidatePods, err = d.runScreeners(ctx, reqCtx.SchedulingRequest, snapshotOfCandidatePods)
	if err != nil {
		return reqCtx, err
	}
	if len(snapshotOfCandidatePods) == 0 {
		return reqCtx, errcommon.Error{
			Code:    errcommon.ServiceUnavailable,
			Msg:     "screeners eliminated all endpoint candidates",
			Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
		}
	}
	// Prepare per request data by running DataProducer plugins. Producers named
	// in requestHandler.serializeSchedulingProducers (that are not TimeoutAware
	// and have no non-serialized downstream DataProducer consumers) run
	// atomically with admission, scheduling, and PreRequest under scheduleSem so
	// concurrent bursts observe each preceding dispatch, while all other
	// producers remain concurrent beforehand.
	plan := d.getSerializedPlan(logger)
	if err := d.runDataProducers(ctx, fwkrh.DataProducerExtensionPoint, plan.unlockedProducers,
		reqCtx.SchedulingRequest, snapshotOfCandidatePods, missingKeys); err != nil {
		var panicked *producerPanicError
		if errors.As(err, &panicked) {
			return reqCtx, panicked.err
		}
		// Don't fail the request if DataProducer plugins return an error.
		logger.Error(err, "failed to prepare per request data")
	}

	// A producer timeout can detach the scheduling headers. Keep forwarding
	// pointed at the map that PreRequest will update.
	reqCtx.Request.Headers = reqCtx.SchedulingRequest.Headers

	reqCtx, untypedDenier, admitting, err = d.scheduleAndPrepare(
		ctx, reqCtx, snapshotOfCandidatePods, plan, missingKeys, span, releaseReservation,
	)
	if err != nil {
		return reqCtx, err
	}
	// A producer timeout can detach the scheduling body. Keep forwarding
	// pointed at the copy that PreRequest and repackage update.
	inferenceRequestBody = reqCtx.SchedulingRequest.Body
	releaseReservation()
	reachedPreRequest = true
	// An answered request is not forwarded, so its body is not rewritten.
	if reqCtx.HasAnswer() {
		return reqCtx, nil
	}
	if err := d.priorityRewriteIfNeeded(ctx, reqCtx, inferenceRequestBody); err != nil {
		return reqCtx, err
	}
	if err := d.dataParallelRankRewriteIfNeeded(reqCtx, inferenceRequestBody); err != nil {
		return reqCtx, err
	}
	if err := d.repackage(ctx, reqCtx, inferenceRequestBody); err != nil {
		return reqCtx, err
	}
	return reqCtx, nil
}

// callerTrusted reports whether the request bypasses body-field and protected
// routing-header sanitization without HMAC verification. Requests marked with
// x-llm-d-unsanitized-body: true are never trusted.
func (d *Director) callerTrusted(reqCtx *RequestContext) bool {
	if !reqCtx.TrustedCaller &&
		d.requestControlPlugins.BodyFieldsSanitizationPolicy() != reqcommon.BodyFieldsSanitizationPolicyTrustCaller {
		return false
	}
	return !hasUnsanitizedBodyHeader(reqCtx.Request.Headers)
}

// sanitizeClientFields removes request fields that only a trusted caller may
// set, before token-producer or PreRequest plugins run. An EPP behind a
// Coordinator preserves Coordinator-written fields when the transport adapter
// sets RequestContext.TrustedCaller or when requestHandler.trustedCallerAuth
// verifies x-llm-d-trusted-caller-auth, while keeping sanitization active for
// untrusted callers. Alternatively,
// requestHandler.bodyFieldsSanitizationPolicy: trustCaller disables
// sanitization globally when clients cannot reach the EPP directly. Under all
// three modes, requests marked with x-llm-d-unsanitized-body: true (passthrough)
// are always sanitized.
//
// On external text routes it strips the client-supplied prompt-token,
// fingerprint, KV-transfer, and EC-transfer fields, or rejects the request
// with 400 when bodyFieldsSanitizationPolicy is reject. On all other non-render JSON
// PayloadMap routes (token routes, audio, embeddings, images, conversations,
// count_tokens) it keeps any client token IDs and drops kv_transfer_params,
// ec_transfer_params, and the SGLang bootstrap fields. On native gRPC generate
// routes it drops the transfer and rank fields that the parser names:
// kv.kv_transfer_params, kv.ec_transfer_params, kv.kv_transfer_params_json,
// kv.ec_transfer_params_json, and kv_hints on vllm.Inference, and bootstrap_host,
// bootstrap_port, bootstrap_room, routed_dp_rank, and disagg_prefill_dp_rank on
// sglang.api.v1.
func (d *Director) sanitizeClientFields(ctx context.Context, reqCtx *RequestContext, body *fwkrequest.InferenceRequestBody, bodyDigest *reqcommon.BodyDigest) error {
	if d.callerTrusted(reqCtx) {
		return nil
	}
	headers := reqCtx.Request.Headers
	policy := d.requestControlPlugins.BodyFieldsSanitizationPolicy()
	route, ok := externalTextRouteName(body)
	if !ok {
		return d.dropTransferParams(ctx, reqCtx, body, bodyDigest)
	}
	payload, ok := body.Payload.(fwkrequest.PayloadMap)
	if !ok {
		return d.rejectHTTPBodyFields(ctx, reqCtx, route, body, bodyDigest)
	}
	found := reqcommon.FindExternalTextFields(payload)
	if len(found) == 0 {
		return nil
	}
	trusted, authErr := d.verifyTrustedCaller(reqCtx, bodyDigest)
	if trusted {
		return nil
	}
	d.warnIfCoordinatorTransferSanitized(ctx, headers, found, authErr)
	if policy == reqcommon.BodyFieldsSanitizationPolicyReject {
		return rejectClientFields(ctx, route, found, authErr)
	}
	body.MutatePayloadMap(func(m fwkrequest.PayloadMap) {
		reqcommon.StripExternalTextFields(m)
	})
	metrics.RecordBodyFieldsSanitized(route, metricsutil.SanitizeActionStripped)
	// Field names only: the values are client-controlled.
	logSanitizedClientFields(ctx, "dropped client-supplied fields", route, found, authErr)
	return nil
}

func (d *Director) sanitizeRoutingHeaders(ctx context.Context, reqCtx *RequestContext, bodyDigest *reqcommon.BodyDigest) {
	if d.callerTrusted(reqCtx) {
		return
	}
	headers := reqCtx.Request.Headers
	unsanitized := hasUnsanitizedBodyHeader(headers)

	var verified url.Values
	auth := d.requestControlPlugins.TrustedCallerAuth()
	proof := headers[reqcommon.TrustedRoutingAuthHeaderKey]
	hasProof := proof != ""
	var (
		verifyAttempted bool
		recordedFailure bool
		dropped         []string
	)
	// Several screeners can protect headers on one request; count one failure.
	recordFailure := func(reason string) {
		if recordedFailure {
			return
		}
		recordedFailure = true
		metrics.RecordTrustedCallerAuthFailure(metrics.TrustedCallerAuthCheckRoutingHeaders, reason)
	}
	sanitize := func(name string) {
		if name == "" || headers[name] == "" {
			return
		}
		if !unsanitized && auth != nil && !verifyAttempted {
			verifyAttempted = true
			if !hasProof {
				recordFailure(metrics.TrustedCallerAuthFailureMissing)
			} else {
				var err error
				verified, err = auth.VerifyRoutingHeadersDigest(proof, headers[reqcommon.EPPProfileHeaderKey], bodyDigest)
				if err != nil {
					recordFailure(trustedCallerAuthFailureReason(err))
					verified = nil
				}
			}
		}
		if headers[name] != verified.Get(name) {
			delete(headers, name)
			dropped = append(dropped, name)
			if !unsanitized && auth != nil {
				// Also covers a valid proof signed for a different value.
				recordFailure(metrics.TrustedCallerAuthFailureInvalid)
			}
		}
	}
	// The token-producer reads the placeholder spans, so no screener names them.
	sanitize(reqcommon.MMPlaceholderSpansHeaderKey)
	for _, screener := range d.requestControlPlugins.screeners {
		if protected, ok := screener.(fwkrh.TrustedRoutingHeaderScreener); ok {
			sanitize(protected.TrustedRoutingHeaderName())
		}
	}
	if len(dropped) > 0 && !unsanitized && auth != nil && !hasProof {
		d.emitCoordinatorRoutingAuthMissingWarning(ctx, headers, dropped)
	}
}

// verifyTrustedCaller checks x-llm-d-trusted-caller-auth against the request's
// profile and unmodified wire body when trustedCallerAuth is configured and the
// caller did not mark the body as unsanitized passthrough traffic. It runs only
// after protected fields are detected so clean client requests pay no HMAC cost.
func (d *Director) verifyTrustedCaller(reqCtx *RequestContext, bodyDigest *reqcommon.BodyDigest) (bool, error) {
	auth := d.requestControlPlugins.TrustedCallerAuth()
	if auth == nil || hasUnsanitizedBodyHeader(reqCtx.Request.Headers) {
		return false, nil
	}
	err := auth.VerifyDigest(
		reqCtx.Request.Headers[reqcommon.TrustedCallerAuthHeaderKey],
		reqCtx.Request.Headers[reqcommon.EPPProfileHeaderKey],
		bodyDigest,
	)
	if err != nil {
		metrics.RecordTrustedCallerAuthFailure(metrics.TrustedCallerAuthCheckBodyFields, trustedCallerAuthFailureReason(err))
		return false, err
	}
	return true, nil
}

func trustedCallerAuthFailureReason(err error) string {
	switch {
	case errors.Is(err, reqcommon.ErrTrustedCallerAuthMissing):
		return metrics.TrustedCallerAuthFailureMissing
	case errors.Is(err, reqcommon.ErrTrustedCallerAuthMalformed):
		return metrics.TrustedCallerAuthFailureMalformed
	case errors.Is(err, reqcommon.ErrTrustedCallerAuthExpired):
		return metrics.TrustedCallerAuthFailureExpired
	case errors.Is(err, reqcommon.ErrTrustedCallerAuthInvalid):
		return metrics.TrustedCallerAuthFailureInvalid
	default:
		return metrics.TrustedCallerAuthFailureUnknown
	}
}

const (
	warnCoordinatorUnconfigured uint32 = 1 << iota
	warnCoordinatorAuthMissing
	warnCoordinatorAuthMalformed
	warnCoordinatorAuthExpired
	warnCoordinatorAuthInvalid
	warnCoordinatorAuthOther
	warnCoordinatorRoutingAuthMissing
)

func coordinatorStripWarnBit(authErr error) uint32 {
	switch {
	case authErr == nil:
		return warnCoordinatorUnconfigured
	case errors.Is(authErr, reqcommon.ErrTrustedCallerAuthMissing):
		return warnCoordinatorAuthMissing
	case errors.Is(authErr, reqcommon.ErrTrustedCallerAuthMalformed):
		return warnCoordinatorAuthMalformed
	case errors.Is(authErr, reqcommon.ErrTrustedCallerAuthExpired):
		return warnCoordinatorAuthExpired
	case errors.Is(authErr, reqcommon.ErrTrustedCallerAuthInvalid):
		return warnCoordinatorAuthInvalid
	default:
		return warnCoordinatorAuthOther
	}
}

func logSanitizedClientFields(ctx context.Context, msg, route string, found []string, authErr error) {
	kvs := make([]any, 0, 6)
	if route != "" {
		kvs = append(kvs, "route", route)
	}
	kvs = append(kvs, "fields", found)
	if authErr != nil {
		kvs = append(kvs, "trustedCallerAuthError", authErr.Error())
	}
	log.FromContext(ctx).V(logutil.DEFAULT).Info(msg, kvs...)
}

func hasTransferParam(fields []string) bool {
	for _, f := range fields {
		if f == reqcommon.FieldKVTransferParams ||
			f == reqcommon.FieldECTransferParams ||
			strings.HasSuffix(f, "."+reqcommon.FieldKVTransferParams) ||
			strings.HasSuffix(f, "."+reqcommon.FieldECTransferParams) {
			return true
		}
	}
	return false
}

// warnIfCoordinatorTransferSanitized emits a warning at most once per distinct
// failure reason when EPP strips or rejects transfer fields on a request that
// carries x-llm-d-epp-profile without x-llm-d-unsanitized-body: true. Keying
// by reason ensures an unauthenticated direct client cannot suppress a later
// warning for a key mismatch or clock skew.
func (d *Director) warnIfCoordinatorTransferSanitized(ctx context.Context, headers map[string]string, found []string, authErr error) {
	if !hasTransferParam(found) {
		return
	}
	d.emitCoordinatorTransferSanitizedWarning(ctx, headers, found, authErr)
}

func (d *Director) emitCoordinatorTransferSanitizedWarning(ctx context.Context, headers map[string]string, found []string, authErr error) {
	if len(headers) == 0 || headers[reqcommon.EPPProfileHeaderKey] == "" || hasUnsanitizedBodyHeader(headers) {
		return
	}
	bit := coordinatorStripWarnBit(authErr)
	if d.warnedCoordinatorStrip.Or(bit)&bit != 0 {
		return
	}
	logger := log.FromContext(ctx)
	if authErr != nil {
		logger.Info("WARNING: sanitized transfer fields on a request carrying x-llm-d-epp-profile because trusted caller authentication failed. Check gateway.auth_secret_env or gateway.auth_secret_file on Coordinator, requestHandler.trustedCallerAuth on EPP, and clock synchronization.",
			"fields", found,
			"reason", authErr.Error())
		return
	}
	logger.Info("WARNING: sanitized transfer fields on a request carrying x-llm-d-epp-profile. Disaggregated transfer handoffs fail unless EPP trusts Coordinator calls. Configure requestHandler.trustedCallerAuth with the shared secret configured on Coordinator, or set requestHandler.bodyFieldsSanitizationPolicy to trustCaller when clients cannot reach EPP directly.",
		"fields", found)
}

// emitCoordinatorRoutingAuthMissingWarning logs at most once per Director when
// a protected routing header on a request carrying x-llm-d-epp-profile is
// dropped because x-llm-d-trusted-routing-auth is missing. Only header names
// are logged: the values are caller-controlled.
func (d *Director) emitCoordinatorRoutingAuthMissingWarning(ctx context.Context, headers map[string]string, dropped []string) {
	if len(dropped) == 0 || len(headers) == 0 || headers[reqcommon.EPPProfileHeaderKey] == "" || hasUnsanitizedBodyHeader(headers) {
		return
	}
	if d.warnedCoordinatorStrip.Or(warnCoordinatorRoutingAuthMissing)&warnCoordinatorRoutingAuthMissing != 0 {
		return
	}
	log.FromContext(ctx).Info("WARNING: dropped protected routing headers on a request carrying x-llm-d-epp-profile because x-llm-d-trusted-routing-auth is missing. Upgrade Coordinator before EPP so it signs forwarded routing headers, and check gateway.auth_secret_env or gateway.auth_secret_file on Coordinator.",
		"headers", dropped)
}

// rejectClientFields records the rejection metric, logs the field names and
// any caller authentication error, and returns the 400 error. The error
// message names a field from a fixed list, so it reflects no client-controlled
// content.
func rejectClientFields(ctx context.Context, route string, found []string, authErr error) error {
	metrics.RecordBodyFieldsSanitized(route, metricsutil.SanitizeActionRejected)
	// Field names only: the values are client-controlled.
	logSanitizedClientFields(ctx, "rejected client-supplied fields", route, found, authErr)
	return errcommon.Error{
		Code: errcommon.BadRequest,
		Msg:  fmt.Sprintf("client-supplied field %q is not allowed on %s", found[0], route),
	}
}

// httpBodyCarrier is a gRPC request that wraps a JSON body in a
// google.api.HttpBody, as the Vertex AI ChatCompletions and RawPredict requests
// do.
type httpBodyCarrier interface {
	GetHttpBody() *httpbody.HttpBody
}

// rejectHTTPBodyFields rejects a gRPC text request whose wrapped JSON body
// carries a forbidden field. The parser keeps such a request as a proto, and
// the director strips fields from a PayloadMap only. It therefore rejects the
// request under both strip and reject unless the request carries a valid
// trusted caller signature.
func (d *Director) rejectHTTPBodyFields(ctx context.Context, reqCtx *RequestContext, route string, body *fwkrequest.InferenceRequestBody, bodyDigest *reqcommon.BodyDigest) error {
	payload, ok := body.Payload.(fwkrequest.PayloadProto)
	if !ok {
		return nil
	}
	carrier, ok := payload.Message.(httpBodyCarrier)
	if !ok || carrier.GetHttpBody() == nil {
		return nil
	}
	// The parser does not keep its decode of this JSON, so the top-level fields
	// are decoded again. The large string fields stay raw to avoid a copy.
	fields, err := parserutil.UnmarshalEnvelope(carrier.GetHttpBody().GetData(),
		reqcommon.FieldPrompt, reqcommon.FieldInput, reqcommon.FieldInstructions)
	if err != nil {
		return errcommon.Error{Code: errcommon.BadRequest, Msg: "request body is not a JSON object"}
	}
	found := reqcommon.FindExternalTextFields(fields)
	if len(found) == 0 {
		return nil
	}
	trusted, authErr := d.verifyTrustedCaller(reqCtx, bodyDigest)
	if trusted {
		return nil
	}
	d.warnIfCoordinatorTransferSanitized(ctx, reqCtx.Request.Headers, found, authErr)
	return rejectClientFields(ctx, route, found, authErr)
}

// externalTextRouteName returns the bounded route label when body represents
// an external text route (/v1/chat/completions, string /v1/completions,
// /v1/messages, or /v1/responses).
func externalTextRouteName(body *fwkrequest.InferenceRequestBody) (string, bool) {
	if body == nil || body.RenderRequest {
		return "", false
	}
	switch {
	case body.ChatCompletions != nil:
		return reqcommon.APITypeChatCompletions.String(), true
	case body.Messages != nil:
		return reqcommon.APITypeMessages.String(), true
	case body.Responses != nil:
		return reqcommon.APITypeResponses.String(), true
	case body.Completions != nil && len(body.Completions.Prompt.TokenIDs) == 0:
		return reqcommon.APITypeCompletions.String(), true
	default:
		return "", false
	}
}

// hasUnsanitizedBodyHeader reports whether the caller marked the request body
// as unsanitized passthrough traffic via x-llm-d-unsanitized-body.
func hasUnsanitizedBodyHeader(headers map[string]string) bool {
	if len(headers) == 0 {
		return false
	}
	v, ok := headers[reqcommon.UnsanitizedBodyHeaderKey]
	return ok && strings.EqualFold(strings.TrimSpace(v), "true")
}

// dropTransferParams removes each client-supplied copy of kv_transfer_params
// and ec_transfer_params on non-render JSON PayloadMap routes: the top-level
// fields and the copies in vllm_xargs and sampling_params, from which a vLLM
// worker also reads them. It also removes the top-level SGLang bootstrap
// fields. On dedicated token routes, client token IDs stay because sending
// them is the purpose of the route. The transfer fields tell a model server
// which pod to pull KV blocks or encoder outputs from, so only the
// Coordinator, the EPP plugins, and the sidecar may write them. The fields are
// dropped and never rejected, as in the Coordinator. A payload that is not a
// map goes to the parser when it implements TransferFieldsDropper.
func (d *Director) dropTransferParams(ctx context.Context, reqCtx *RequestContext, body *fwkrequest.InferenceRequestBody, bodyDigest *reqcommon.BodyDigest) error {
	if body == nil || body.RenderRequest {
		return nil
	}
	payload, ok := body.Payload.(fwkrequest.PayloadMap)
	if !ok {
		return d.dropWireTransferFields(ctx, reqCtx, body, bodyDigest)
	}
	found := reqcommon.FindTransferParams(payload)
	if len(found) == 0 {
		return nil
	}
	trusted, authErr := d.verifyTrustedCaller(reqCtx, bodyDigest)
	if trusted {
		return nil
	}
	d.warnIfCoordinatorTransferSanitized(ctx, reqCtx.Request.Headers, found, authErr)
	body.MutatePayloadMap(func(m fwkrequest.PayloadMap) {
		reqcommon.StripTransferParams(m)
	})
	// Field names only: the values carry a host, a port and a request id.
	logSanitizedClientFields(ctx, "dropped client-supplied fields", "", found, authErr)
	return nil
}

// dropWireTransferFields removes the client's transfer fields from a native
// gRPC generate request through the parser that owns its wire format.
func (d *Director) dropWireTransferFields(ctx context.Context, reqCtx *RequestContext, body *fwkrequest.InferenceRequestBody, bodyDigest *reqcommon.BodyDigest) error {
	dropper, ok := reqCtx.Parser.(fwkrh.TransferFieldsDropper)
	if !ok {
		return nil
	}
	payload, ok := body.Payload.(fwkrequest.MarshalablePayload)
	if !ok {
		return nil
	}
	rewritten, dropped, err := dropper.DropTransferFields(payload)
	if err != nil {
		var e errcommon.Error
		if errors.As(err, &e) {
			return e
		}
		log.FromContext(ctx).Error(err, "failed to drop client-supplied transfer fields", "parser", reqCtx.Parser.TypedName().Type)
		return errcommon.Error{Code: errcommon.Internal, Msg: "failed to sanitize request body"}
	}
	if len(dropped) == 0 {
		return nil
	}
	trusted, authErr := d.verifyTrustedCaller(reqCtx, bodyDigest)
	if trusted {
		return nil
	}
	parserType := reqCtx.Parser.TypedName().Type
	d.emitCoordinatorTransferSanitizedWarning(ctx, reqCtx.Request.Headers, dropped, authErr)
	body.Payload = rewritten
	body.Mutated = true
	kvs := make([]any, 0, 6)
	kvs = append(kvs, "parser", parserType, "fields", dropped)
	if authErr != nil {
		kvs = append(kvs, "trustedCallerAuthError", authErr.Error())
	}
	log.FromContext(ctx).V(logutil.DEFAULT).Info("dropped client-supplied transfer fields", kvs...)
	return nil
}

type serializedProducerDemotion struct {
	producer fwkplugin.TypedName
	consumer fwkplugin.TypedName
	key      fwkplugin.DataKey
}

type serializedPlan struct {
	unlockedProducers []fwkrh.DataProducer
	lockedProducers   []fwkrh.DataProducer
	preBeforeLocked   []fwkrh.PreRequest
	lockedPre         []fwkrh.PreRequest
	preAfterLocked    []fwkrh.PreRequest
	demoted           []serializedProducerDemotion
}

func (d *Director) getSerializedPlan(logger logr.Logger) *serializedPlan {
	d.serializedPlanOnce.Do(func() {
		unlocked, locked, demoted := splitSchedulingProducers(
			d.requestControlPlugins.dataProducerPlugins,
			d.requestControlPlugins.serializeSchedulingProducers,
		)
		preBefore, lockedPre, preAfter := splitPreRequestPlugins(
			d.requestControlPlugins.preRequestPlugins,
			locked,
		)
		d.serializedPlan = serializedPlan{
			unlockedProducers: unlocked,
			lockedProducers:   locked,
			preBeforeLocked:   preBefore,
			lockedPre:         lockedPre,
			preAfterLocked:    preAfter,
			demoted:           demoted,
		}
		for _, dm := range demoted {
			logger.Info("Warning: serialized scheduling producer demoted to unlocked execution because a non-serialized producer consumes its output",
				"producer", dm.producer.String(),
				"consumer", dm.consumer.String(),
				"dataKey", dm.key.String())
		}
	})
	return &d.serializedPlan
}

func scheduleLockContextError(err error) error {
	if errors.Is(err, context.DeadlineExceeded) {
		return errcommon.Error{
			Code: errcommon.RequestTimeout,
			Msg:  "request timed out while waiting for scheduling lock: " + err.Error(),
			Headers: map[string]string{
				errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonTTLExpired),
			},
		}
	}
	return errcommon.Error{
		Code: errcommon.ServiceUnavailable,
		Msg:  "request canceled while waiting for scheduling lock: " + err.Error(),
		Headers: map[string]string{
			errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonContextCancelled),
		},
	}
}

func (d *Director) acquireScheduleLock(ctx context.Context) error {
	d.scheduleSemOnce.Do(func() {
		if d.scheduleSem == nil {
			d.scheduleSem = make(chan struct{}, 1)
		}
	})
	if err := ctx.Err(); err != nil {
		return scheduleLockContextError(err)
	}
	select {
	case d.scheduleSem <- struct{}{}:
		return nil
	case <-ctx.Done():
		return scheduleLockContextError(ctx.Err())
	}
}

func (d *Director) releaseScheduleLock() {
	<-d.scheduleSem
}

func isSerializedEligible(p fwkrh.DataProducer, optInNames map[string]struct{}) bool {
	if len(optInNames) == 0 {
		return false
	}
	if _, isTimeoutAware := p.(fwkrh.TimeoutAwareProducer); isTimeoutAware {
		return false
	}
	_, ok := optInNames[p.TypedName().Name]
	return ok
}

// splitSchedulingProducers partitions topologically ordered
// DataProducerPhaseScheduling plugins into concurrent (unlocked) and atomic
// (locked) slices while preserving all data dependencies and relative order.
//
// Any plugin named in serializeNames (that does not implement
// fwkrh.TimeoutAwareProducer) is placed in locked unless a non-serialized (or
// already-demoted) downstream DataProducer consumes one of its produced keys
// (Required or Optional). Independent non-serialized producers that merely
// sort after an opted-in producer remain unlocked without disabling
// serialization.
func splitSchedulingProducers(plugins []fwkrh.DataProducer, serializeNames []string) (unlocked, locked []fwkrh.DataProducer, demoted []serializedProducerDemotion) {
	if len(serializeNames) == 0 || len(plugins) == 0 {
		return plugins, nil, nil
	}
	optInNames := make(map[string]struct{}, len(serializeNames))
	for _, name := range serializeNames {
		optInNames[name] = struct{}{}
	}

	hasEligible := false
	for _, p := range plugins {
		if isSerializedEligible(p, optInNames) {
			hasEligible = true
			break
		}
	}
	if !hasEligible {
		return plugins, nil, nil
	}

	isLocked := make([]bool, len(plugins))
	unlockedConsumed := make(map[fwkplugin.DataKey]fwkplugin.TypedName)

	for i := len(plugins) - 1; i >= 0; i-- {
		p := plugins[i]
		if isSerializedEligible(p, optInNames) {
			var (
				blocked     bool
				blockingKey fwkplugin.DataKey
				blocker     fwkplugin.TypedName
			)
			for key := range p.Produces() {
				if c, ok := unlockedConsumed[key]; ok {
					if !blocked || key.String() < blockingKey.String() {
						blocked = true
						blockingKey = key
						blocker = c
					}
				}
			}
			if !blocked {
				isLocked[i] = true
				continue
			}
			demoted = append(demoted, serializedProducerDemotion{
				producer: p.TypedName(),
				consumer: blocker,
				key:      blockingKey,
			})
		}

		if consumer, ok := p.(fwkplugin.ConsumerPlugin); ok {
			deps := consumer.Consumes()
			for key := range deps.Required {
				unlockedConsumed[key] = p.TypedName()
			}
			for key := range deps.Optional {
				unlockedConsumed[key] = p.TypedName()
			}
		}
	}

	slices.Reverse(demoted)

	lockedCount := 0
	for _, l := range isLocked {
		if l {
			lockedCount++
		}
	}
	if lockedCount == 0 {
		return plugins, nil, demoted
	}

	unlocked = make([]fwkrh.DataProducer, 0, len(plugins)-lockedCount)
	locked = make([]fwkrh.DataProducer, 0, lockedCount)
	for i, p := range plugins {
		if isLocked[i] {
			locked = append(locked, p)
		} else {
			unlocked = append(unlocked, p)
		}
	}
	return unlocked, locked, demoted
}

// splitPreRequestPlugins partitions registered PreRequest plugins into three
// contiguous slices preserving exact configured order:
//   - before: plugins before the first locked producer's PreRequest
//   - locked: plugins from the first through the last locked producer's PreRequest
//   - after:  plugins after the last locked producer's PreRequest (run outside scheduleSem)
func splitPreRequestPlugins(plugins []fwkrh.PreRequest, lockedProducers []fwkrh.DataProducer) (before, locked, after []fwkrh.PreRequest) {
	if len(lockedProducers) == 0 || len(plugins) == 0 {
		return nil, nil, plugins
	}
	lockedNames := make(map[fwkplugin.TypedName]struct{}, len(lockedProducers))
	for _, lp := range lockedProducers {
		lockedNames[lp.TypedName()] = struct{}{}
	}
	firstLocked, lastLocked := -1, -1
	for i, pr := range plugins {
		if _, ok := lockedNames[pr.TypedName()]; ok {
			if firstLocked < 0 {
				firstLocked = i
			}
			lastLocked = i
		}
	}
	if firstLocked < 0 {
		return nil, nil, plugins
	}
	return plugins[:firstLocked], plugins[firstLocked : lastLocked+1], plugins[lastLocked+1:]
}

func (d *Director) scheduleAndPrepare(
	ctx context.Context,
	reqCtx *RequestContext,
	snapshotOfCandidatePods []fwksched.Endpoint,
	plan *serializedPlan,
	missingKeys map[string]struct{},
	span trace.Span,
	releaseReservation func(),
) (*RequestContext, string, bool, error) {
	var (
		result              *fwksched.SchedulingResult
		primaryRankByHeader bool
		lockedPreErrs       []error
		untypedDenier       string
		admitting           = true
		err                 error
	)

	runLocked := func() {
		if len(plan.lockedProducers) > 0 {
			if lockErr := d.acquireScheduleLock(ctx); lockErr != nil {
				err = lockErr
				return
			}
			defer d.releaseScheduleLock()
			if prodErr := d.runDataProducers(ctx, fwkrh.DataProducerExtensionPoint, plan.lockedProducers,
				reqCtx.SchedulingRequest, snapshotOfCandidatePods, missingKeys); prodErr != nil {
				var panicked *producerPanicError
				if errors.As(prodErr, &panicked) {
					err = panicked.err
					return
				}
				// Don't fail the request if DataProducer plugins return an error.
				log.FromContext(ctx).Error(prodErr, "failed to prepare per request data")
			}
			reqCtx.Request.Headers = reqCtx.SchedulingRequest.Headers
		}

		// Run admit request plugins
		if denier, denyReason := d.runAdmissionPlugins(ctx, reqCtx.SchedulingRequest, snapshotOfCandidatePods); denyReason != nil {
			// Preserve a typed errcommon.Error from the denying Admitter so the
			// status code it chose (e.g. ResourceExhausted for a shed) and its
			// headers (the x-llm-d-request-dropped-reason) reach Envoy intact.
			// An untyped denial keeps collapsing to Internal, as before, so the
			// span names the Admitter to tell it apart from an internal error.
			var e errcommon.Error
			if errors.As(denyReason, &e) {
				err = e
				return
			}
			untypedDenier = denier.Type
			err = errcommon.Error{Code: errcommon.Internal, Msg: fmt.Errorf("request cannot be admitted: %w", denyReason).Error()}
			return
		}
		admitting = false
		if span.IsRecording() {
			span.SetAttributes(semconv.LLMDEPPAdmissionDecision("admitted"))
		}

		var schedErr error
		result, schedErr = d.scheduler.Schedule(ctx, reqCtx.SchedulingRequest, snapshotOfCandidatePods)
		if schedErr != nil {
			// Preserve typed errcommon.Error from the scheduler so its status code
			// (e.g. PreconditionFailed) reaches Envoy intact, even if the error
			// has been wrapped (fmt.Errorf("...: %w", err)) on its way up. Other
			// errors fall through to ResourceExhausted, the legacy "no endpoint"
			// status.
			var e errcommon.Error
			if errors.As(schedErr, &e) {
				err = e
				return
			}
			err = errcommon.Error{Code: errcommon.ResourceExhausted, Msg: fmt.Errorf("failed to find target endpoint: %w", schedErr).Error()}
			return
		}

		reqCtx.SchedulingRequest.SchedulingResult = result
		var normErr error
		primaryRankByHeader, normErr = normalizeSchedulingResult(result)
		if normErr != nil {
			err = normErr
			return
		}

		if len(plan.lockedPre) > 0 {
			if len(plan.preBeforeLocked) > 0 {
				lockedPreErrs = append(lockedPreErrs, d.runPreRequestPluginList(ctx, plan.preBeforeLocked, reqCtx.SchedulingRequest, result)...)
			}
			lockedPreErrs = append(lockedPreErrs, d.runPreRequestPluginList(ctx, plan.lockedPre, reqCtx.SchedulingRequest, result)...)
			// Release the flow-control dispatch reservation inside scheduleSem right
			// after lockedPre commits in-flight load, eliminating the double-counting
			// window while preAfterLocked runs or the next request acquires scheduleSem.
			if releaseReservation != nil {
				releaseReservation()
			}
		}
	}

	runLocked()
	if err != nil {
		return reqCtx, untypedDenier, admitting, err
	}

	reqCtx.Capture = d.captureDecision(ctx, reqCtx.SchedulingRequest, result)

	// Build target metadata outside scheduleSem: PreRequest plugins do not read
	// reqCtx, so keeping metadata formatting and TargetEndpointScores allocation
	// outside the lock minimizes lock hold time.
	d.populateTargetMetadata(ctx, reqCtx, result)

	// Run remaining PreRequest plugins and post-PreRequest finalization outside
	// scheduleSem so heavier hooks (e.g. speculative prefix-cache seeding) do
	// not serialize concurrent burst arrivals behind the scheduling lock.
	var allPreErrs []error
	if len(lockedPreErrs) > 0 {
		allPreErrs = append(allPreErrs, lockedPreErrs...)
	}
	if len(plan.preAfterLocked) > 0 {
		allPreErrs = append(allPreErrs, d.runPreRequestPluginList(ctx, plan.preAfterLocked, reqCtx.SchedulingRequest, result)...)
	}
	reqCtx, err = d.finalizePreparedRequest(ctx, reqCtx, result, primaryRankByHeader, allPreErrs)
	if err != nil {
		return reqCtx, "", false, err
	}
	return reqCtx, "", false, nil
}

// maxFairnessIDBytes is the longest fairness ID flow control keys a flow on.
// It matches the metric label limit, so a bounded ID keeps its own label.
const maxFairnessIDBytes = metricsutil.MaxLabelValueLength

// fairnessIDDigestMarker joins the kept prefix of an over-long fairness ID to
// the digest of the whole ID.
const fairnessIDDigestMarker = "~sha256:"

// boundFairnessID returns id unchanged when it is at most maxFairnessIDBytes
// long. A longer ID is replaced by a prefix of it (cut on a rune boundary)
// followed by the SHA-256 of the whole ID, so the result is at most
// maxFairnessIDBytes long, distinct long IDs keep distinct flows, and the
// tenant at the start of a composed ID stays readable.
func boundFairnessID(id string) string {
	if len(id) <= maxFairnessIDBytes {
		return id
	}
	sum := sha256.Sum256([]byte(id))
	digest := hex.EncodeToString(sum[:])
	keep := maxFairnessIDBytes - len(fairnessIDDigestMarker) - len(digest)
	for keep > 0 && !utf8.RuneStart(id[keep]) {
		keep--
	}
	return id[:keep] + fairnessIDDigestMarker + digest
}

// modelRewriteIfNeeded rewrites the model name in the payload when the resolved target
// differs from the model the parser read out of the body, marking the body Mutated so
// repackage can skip re-marshaling when nothing changed.
func (d *Director) modelRewriteIfNeeded(ctx context.Context, reqCtx *RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) error {
	if reqCtx.TargetModelName == "" {
		reqCtx.TargetModelName = reqCtx.IncomingModelName
	}
	logger := log.FromContext(ctx)
	if reqCtx.Parser == nil {
		// A bodyless request (e.g. a WebSocket upgrade) resolves no parser
		// and has no payload to rewrite; this is expected, not a config gap.
		logger.V(logutil.DEBUG).Info("No parser resolved; skipping model rewrite")
		return nil
	}
	rewriter, ok := reqCtx.Parser.(fwkrh.ModelNameRewriter)
	if !ok {
		logger.Info("Warning: parser does not implement ModelNameRewriter, skipping model rewrite")
		return nil
	}
	payload, ok := inferenceRequestBody.Payload.(fwkrequest.MarshalablePayload)
	if !ok {
		logger.Info("Warning: payload does not implement MarshalablePayload, skipping model rewrite")
		return nil
	}
	d.applyWeightedModelRewrite(ctx, reqCtx)
	// Native generate APIs allow requests without a model.
	if reqCtx.TargetModelName == "" && inferenceRequestBody.Generate == nil {
		return errcommon.Error{Code: errcommon.BadRequest, Msg: "model not found in request body"}
	}
	if reqCtx.TargetModelName == inferenceRequestBody.Model {
		return nil
	}
	rewritten, err := rewriter.RewriteModelName(payload, reqCtx.TargetModelName)
	if err != nil {
		return err
	}
	inferenceRequestBody.Payload = rewritten
	inferenceRequestBody.Mutated = true
	return nil
}

// streamUsageRequestIfNeeded asks for usage in a streamed response whose client
// did not ask for it, when requestHandler.requestStreamUsage is enabled, and
// marks the request so the usage-only frame is removed from the response.
func (d *Director) streamUsageRequestIfNeeded(reqCtx *RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) {
	if !d.requestControlPlugins.requestStreamUsage {
		return
	}
	requester, ok := reqCtx.Parser.(fwkrh.StreamUsageRequester)
	if !ok {
		return
	}
	payload, ok := inferenceRequestBody.Payload.(fwkrequest.MarshalablePayload)
	if !ok {
		return
	}
	requested, changed := requester.RequestStreamUsage(fwkrequest.GetRequestPath(reqCtx.Request.Headers), payload)
	if !changed {
		return
	}
	inferenceRequestBody.Payload = requested
	inferenceRequestBody.Mutated = true
	reqCtx.StreamUsageRequested = true
}

func (d *Director) priorityRewriteIfNeeded(ctx context.Context, reqCtx *RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) error {
	logger := log.FromContext(ctx)
	// Priority propagation is an explicit opt-in policy; when disabled the request
	// body is forwarded unchanged.
	if !d.requestControlPlugins.propagatePriority {
		return nil
	}
	// EPP owns priority here. vLLM reads this header ahead of the body field,
	// so a client copy would override it, including on routes where the parser
	// leaves the body unchanged.
	delete(reqCtx.Request.Headers, requtil.VllmPriorityHeader)
	rewriter, ok := reqCtx.Parser.(fwkrh.PriorityRewriter)
	if !ok {
		logger.V(logutil.DEBUG).Info("parser does not implement PriorityRewriter, skipping priority rewrite")
		return nil
	}
	payload, ok := inferenceRequestBody.Payload.(fwkrequest.MarshalablePayload)
	if !ok {
		logger.V(logutil.DEBUG).Info("payload does not implement MarshalablePayload, skipping priority rewrite")
		return nil
	}
	mutatedPayload, mutated, err := rewriter.RewritePriority(fwkrh.PriorityRewriteContext{
		TargetEndpoint: reqCtx.TargetPod,
		RequestPath:    fwkrequest.GetRequestPath(reqCtx.Request.Headers),
	}, payload, reqCtx.Priority)
	if err != nil {
		return err
	}
	if mutated {
		// Store the result back so repackage serializes the mutated payload.
		inferenceRequestBody.Payload = mutatedPayload
		inferenceRequestBody.Mutated = true
	}
	return nil
}

// dataParallelRankRewriteIfNeeded writes the rank of a data-parallel rank
// endpoint into a body whose model server reads the rank only from the body.
// The P/D sidecar sets the rank on each leg itself, so a request through its
// prefill or encode stage is not rewritten.
func (d *Director) dataParallelRankRewriteIfNeeded(reqCtx *RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) error {
	if reqCtx.TargetPod == nil || !reqCtx.TargetPod.RankByHeader || sidecarRouted(reqCtx.Request.Headers) {
		return nil
	}
	rewriter, ok := reqCtx.Parser.(fwkrh.DataParallelRankRewriter)
	if !ok {
		return nil
	}
	payload, ok := inferenceRequestBody.Payload.(fwkrequest.MarshalablePayload)
	if !ok {
		return nil
	}
	rewritten, mutated, err := rewriter.RewriteDataParallelRank(payload, reqCtx.TargetPod.RankIndex)
	if err != nil {
		return err
	}
	if mutated {
		inferenceRequestBody.Payload = rewritten
		inferenceRequestBody.Mutated = true
	}
	return nil
}

// repackage re-serializes the request body when inferenceRequestBody was mutated since
// parsing (see InferenceRequestBody.Mutated), skipping the marshal otherwise so the
// originally received bytes are forwarded unchanged.
func (d *Director) repackage(ctx context.Context, reqCtx *RequestContext, inferenceRequestBody *fwkrequest.InferenceRequestBody) error {
	if !inferenceRequestBody.Mutated {
		reqCtx.RequestSize = len(reqCtx.Request.RawBody)
		return nil
	}
	marshaler, ok := inferenceRequestBody.WirePayload().(fwkrequest.Marshaler)
	if !ok {
		// Payload forwarded unchanged.
		reqCtx.RequestSize = len(reqCtx.Request.RawBody)
		return nil
	}
	requestBodyBytes, err := marshaler.Marshal()
	if err != nil {
		log.FromContext(ctx).Error(err, "Error marshalling request body")
		return errcommon.Error{Code: errcommon.Internal, Msg: "Error marshalling request body"}
	}
	reqCtx.Request.RawBody = requestBodyBytes
	reqCtx.RequestSize = len(requestBodyBytes)
	return nil
}

func (d *Director) applyWeightedModelRewrite(ctx context.Context, reqCtx *RequestContext) {
	rewriteRule, modelRewriteName := d.datastore.ModelRewriteGet(reqCtx.IncomingModelName)
	if rewriteRule == nil {
		return
	}
	decisionID := reqCtx.Request.Headers[reqcommon.RevisionDecisionIDHeaderKey]
	reqCtx.TargetModelName = d.selectWeightedModel(ctx, rewriteRule.Targets, decisionID)
	metrics.RecordInferenceModelRewriteDecision(modelRewriteName, reqCtx.IncomingModelName, reqCtx.TargetModelName)
}

var rewriteSharesPool = sync.Pool{New: func() any { return make(map[string]float64) }}

func (d *Director) selectWeightedModel(ctx context.Context, models []v1alpha2.TargetModel, decisionID string) string {
	switch len(models) {
	case 0:
		return ""
	case 1:
		return models[0].ModelRewrite
	}

	var totalWeight, weightedTargets, targets int
	for _, model := range models {
		if model.ModelRewrite == "" {
			continue
		}
		targets++
		if model.Weight != nil {
			weightedTargets++
			totalWeight += int(*model.Weight)
		}
	}
	if targets == 0 {
		return ""
	}
	if weightedTargets > 0 && weightedTargets < targets {
		log.FromContext(ctx).Info("Warning: model rewrite target weights are mixed; targets without weights will not be selected",
			"weightedTargets", weightedTargets,
			"unweightedTargets", targets-weightedTargets,
		)
	}

	weight := func(model v1alpha2.TargetModel) int {
		if totalWeight == 0 {
			return 1
		}
		if model.Weight == nil {
			return 0
		}
		return int(*model.Weight)
	}
	if decisionID == "" {
		total := totalWeight
		if total == 0 {
			total = targets
		}
		draw := rand.Intn(total) //#nosec G404 -- model traffic split, not security-sensitive
		for _, model := range models {
			if model.ModelRewrite != "" {
				draw -= weight(model)
				if draw < 0 {
					return model.ModelRewrite
				}
			}
		}
		return ""
	}

	key := xxhash.Sum64String(decisionID)
	// Bound the duplicate-name scan for large rules.
	if len(models) > 8 {
		shares := rewriteSharesPool.Get().(map[string]float64)
		for _, model := range models {
			if model.ModelRewrite != "" {
				shares[model.ModelRewrite] += float64(weight(model))
			}
		}
		target := rendezvous.Pick(shares, key)
		clear(shares)
		rewriteSharesPool.Put(shares)
		return target
	}

	var best string
	var bestScore float64
	for i, model := range models {
		name := model.ModelRewrite
		share := weight(model)
		if name == "" || share == 0 {
			continue
		}
		// The last occurrence scores the combined weight and beats earlier occurrences.
		for _, prev := range models[:i] {
			if prev.ModelRewrite == name {
				share += weight(prev)
			}
		}
		score := rendezvous.Score(key, name, float64(share))
		if best == "" || score < bestScore || (score == bestScore && name < best) {
			best, bestScore = name, score
		}
	}
	return best
}

// prepareRequest populates the RequestContext and calls the registered PreRequest plugins
// for allowing plugging customized logic based on the scheduling result.
func (d *Director) prepareRequest(ctx context.Context, reqCtx *RequestContext, result *fwksched.SchedulingResult) (*RequestContext, error) {
	primaryRankByHeader, err := normalizeSchedulingResult(result)
	if err != nil {
		return reqCtx, err
	}
	d.populateTargetMetadata(ctx, reqCtx, result)
	errs := d.runPreRequestPluginList(ctx, d.requestControlPlugins.preRequestPlugins, reqCtx.SchedulingRequest, result)
	return d.finalizePreparedRequest(ctx, reqCtx, result, primaryRankByHeader, errs)
}

// normalizeSchedulingResult validates result and filters RankByHeader fallback
// and duplicate rank endpoints in place so PreRequest plugins (including
// locked PreRequest phases) and response hooks see only the endpoints that
// actually receive the request.
func normalizeSchedulingResult(result *fwksched.SchedulingResult) (bool, error) {
	if result == nil || len(result.ProfileResults) == 0 {
		return false, errcommon.Error{Code: errcommon.Internal, Msg: "results must be greater than zero"}
	}
	// primary profile is used to set destination
	primaryResult := result.ProfileResults[result.PrimaryProfileName]

	targets := primaryResult.TargetEndpoints
	// A data-parallel rank endpoint is reached through its pod's shared port and
	// the rank header.
	rankByHeader := func(endpoint fwksched.Endpoint) bool { return endpoint.GetMetadata().RankByHeader }
	primaryRankByHeader := len(targets) > 0 && rankByHeader(targets[0])
	switch {
	case primaryRankByHeader:
		// The header applies to every destination, so a fallback would run the
		// request on a rank the scheduler did not pick.
		targets = targets[:1:1]
	case slices.ContainsFunc(targets, rankByHeader):
		// Without a rank from the EPP, a rank endpoint as fallback would run the
		// request on the rank the client named, or on a rank its server rejects.
		targets = slices.DeleteFunc(slices.Clone(targets), rankByHeader)
	}
	// PreRequest plugins and the response hooks read the result, so it lists
	// only the endpoints that get the request.
	primaryResult.TargetEndpoints = targets
	for profileName, profileResult := range result.ProfileResults {
		if profileName == result.PrimaryProfileName || profileResult == nil || !slices.ContainsFunc(profileResult.TargetEndpoints, rankByHeader) {
			continue
		}
		// Ranks of one pod share an address, so deduplicate secondary profiles by
		// host:port to avoid duplicate addresses in headers such as encoder fan-out.
		seen := make(map[string]struct{}, len(profileResult.TargetEndpoints))
		deduped := make([]fwksched.Endpoint, 0, len(profileResult.TargetEndpoints))
		for _, ep := range profileResult.TargetEndpoints {
			md := ep.GetMetadata()
			addr := net.JoinHostPort(md.GetIPAddress(), md.GetPort())
			if _, dup := seen[addr]; dup {
				continue
			}
			seen[addr] = struct{}{}
			deduped = append(deduped, ep)
		}
		profileResult.TargetEndpoints = deduped
	}
	return primaryRankByHeader, nil
}

func (d *Director) populateTargetMetadata(ctx context.Context, reqCtx *RequestContext, result *fwksched.SchedulingResult) {
	logger := log.FromContext(ctx)
	primaryResult := result.ProfileResults[result.PrimaryProfileName]
	targets := primaryResult.TargetEndpoints
	targetEndpoints := make([]string, 0, len(targets))
	for _, pod := range targets {
		curMetadata := pod.GetMetadata()
		targetEndpoints = append(targetEndpoints, net.JoinHostPort(curMetadata.GetIPAddress(), curMetadata.GetPort()))
	}

	multiEndpointString := strings.Join(targetEndpoints, ",")
	// Guarded because prepareRequest runs on every request, and
	// profileEndpointsForLog allocates even when VERBOSE is off.
	if verbose := logger.V(logutil.VERBOSE); verbose.Enabled() {
		verbose.Info("Request handled", "objectiveKey", reqCtx.ObjectiveKey, "incomingModelName", reqCtx.IncomingModelName, "targetModel", reqCtx.TargetModelName, "endpoint", multiEndpointString,
			"profileEndpoints", profileEndpointsForLog(result))
	}

	reqCtx.TargetPod = targets[0].GetMetadata()
	reqCtx.TargetEndpoint = multiEndpointString

	if reqCtx.EmitEndpointScores && len(primaryResult.ScoredCandidates) > 0 {
		scores := make(map[string]float64, len(primaryResult.ScoredCandidates))
		for _, scoredEndpoint := range primaryResult.ScoredCandidates {
			curMetadata := scoredEndpoint.GetMetadata()
			address := net.JoinHostPort(curMetadata.GetIPAddress(), curMetadata.GetPort())
			// The proxy routes by address, so an address shared by data-parallel ranks takes its best rank's score.
			if score, ok := scores[address]; !ok || scoredEndpoint.Score > score {
				scores[address] = scoredEndpoint.Score
			}
		}
		reqCtx.TargetEndpointScores = scores
	}
}

func (d *Director) finalizePreparedRequest(
	ctx context.Context,
	reqCtx *RequestContext,
	result *fwksched.SchedulingResult,
	primaryRankByHeader bool,
	preReqErrs []error,
) (*RequestContext, error) {
	prefixmetrics.RecordOutcomes(reqCtx.SchedulingRequest, result, d.requestControlPlugins.preRequestPlugins)
	if err := errors.Join(preReqErrs...); err != nil {
		// Preserve a typed errcommon.Error from a single failing plugin so its
		// status code (e.g. PreconditionFailed) reaches Envoy intact, even
		// after the wrapping applied by runPreRequestPluginList (fmt.Errorf +
		// errors.Join). Multiple failures collapse to Internal so all their
		// messages reach the client via the joined error text; picking one
		// typed code arbitrarily would drop the others. Untyped failures also
		// collapse to Internal so response building does not fall through to
		// Unknown in BuildErrResponse.
		if u, ok := err.(interface{ Unwrap() []error }); ok && len(u.Unwrap()) == 1 {
			var e errcommon.Error
			if errors.As(err, &e) {
				return reqCtx, d.withImmediateResponseHeaders(ctx, reqCtx, e)
			}
		}
		return reqCtx, d.withImmediateResponseHeaders(ctx, reqCtx, errcommon.Error{Code: errcommon.Internal, Msg: err.Error()})
	}

	if primaryRankByHeader {
		// Set the rank after the PreRequest plugins, so that a plugin that stamps
		// or deletes this header cannot change the rank the scheduler picked. The
		// header mutation is built from Request.Headers. HandleRequest shares that
		// map with SchedulingRequest.Headers.
		if reqCtx.Request.Headers == nil {
			if reqCtx.SchedulingRequest != nil && reqCtx.SchedulingRequest.Headers != nil {
				reqCtx.Request.Headers = reqCtx.SchedulingRequest.Headers
			} else {
				reqCtx.Request.Headers = map[string]string{}
				if reqCtx.SchedulingRequest != nil {
					reqCtx.SchedulingRequest.Headers = reqCtx.Request.Headers
				}
			}
		}
		rank := strconv.Itoa(reqCtx.TargetPod.RankIndex)
		reqCtx.Request.Headers[routing.DataParallelRankHeader] = rank
		// SGLang's native /generate reads only the override, not
		// x-data-parallel-rank. The P/D sidecar writes the rank into each leg's
		// body, and a sidecar that copies the override onto the prefill request
		// would send it the decode rank.
		if sidecarRouted(reqCtx.Request.Headers) {
			delete(reqCtx.Request.Headers, reqcommon.SGLangOverrideRoutedDPRankHeaderKey)
		} else {
			reqCtx.Request.Headers[reqcommon.SGLangOverrideRoutedDPRankHeaderKey] = rank
		}
	}

	// Default-deny for "Prefer: if-available" when no PreRequest plugin
	// claimed the header. Ensures a missing gate plugin surfaces as a 412 so
	// the coordinator's cache-miss fallback runs, instead of a silent forward.
	if routing.IsConditionalDecode(reqCtx.SchedulingRequest.Headers) {
		decision, handled := reqCtx.SchedulingRequest.GetAttribute(fwkrh.ConditionalDecodeHandledAttributeKey)
		if !handled {
			return reqCtx, d.withImmediateResponseHeaders(ctx, reqCtx, errcommon.Error{
				Code: errcommon.PreconditionFailed,
				Msg:  "conditional-decode request received but no gate plugin is configured",
			})
		}
		if decision == fwkrh.ConditionalDecodeMiss {
			// An answered request is not forwarded, so it is not tracked for eviction.
			reqCtx.AnswerStatus = http.StatusNoContent
			reqCtx.AnswerReason = AnswerReasonCacheMiss
			reqCtx.AnswerHeaders = d.collectImmediateResponseHeaders(ctx, reqCtx.SchedulingRequest, reqCtx.TargetPod)
			return reqCtx, nil
		}
	}

	if d.requestEvictor != nil && !reqCtx.SkipResponseProcessing {
		// A tracking failure only costs evictability, so the request still proceeds.
		if err := d.requestEvictor.PreRequest(ctx, reqCtx.SchedulingRequest, result); err != nil {
			log.FromContext(ctx).Error(err, "Failed to track request for in-flight eviction")
		}
	}

	return reqCtx, nil
}

// sidecarStageHeaders are the headers that send a request through the P/D
// sidecar's prefill or encode stage.
var sidecarStageHeaders = routing.HeaderNames(routing.PrefillEndpointHeader, routing.EncoderEndpointsHeader)

// sidecarRouted reports whether headers send the request through the P/D
// sidecar's prefill or encode stage.
func sidecarRouted(headers map[string]string) bool {
	for _, name := range sidecarStageHeaders {
		if headers[name] != "" {
			return true
		}
	}
	return false
}

// SetRequestEvictor wires the in-flight eviction tracker into the request lifecycle.
// Must be called before the Director serves traffic.
func (d *Director) SetRequestEvictor(re *eviction.RequestEvictor) {
	d.requestEvictor = re
}

// SetSpanKind sets the kind of the request_orchestration span. Must be called
// before the Director serves traffic.
func (d *Director) SetSpanKind(kind trace.SpanKind) {
	d.spanKind = kind
}

func (d *Director) toSchedulerEndpoints(endpoints []fwkdl.Endpoint) []fwksched.Endpoint {
	result := make([]fwksched.Endpoint, len(endpoints))
	for i, endpoint := range endpoints {
		result[i] = fwksched.NewEndpointFromSnapshot(endpoint.GetMetadata(), endpoint.GetMetrics(), endpoint.GetAttributes())
	}

	return result
}

// HandleResponseHeader is called when the response headers are received.
func (d *Director) HandleResponseHeader(ctx context.Context, reqCtx *RequestContext) *RequestContext {
	if len(d.requestControlPlugins.responseReceivedPlugins) == 0 {
		return reqCtx
	}
	response := &fwkrh.Response{
		RequestID:   reqCtx.Request.ID,
		Headers:     reqCtx.Response.Headers,
		ReqMetadata: reqCtx.Request.Metadata,
	}
	// TODO: to extend fallback functionality, handle cases where target pod is unavailable
	// https://github.com/kubernetes-sigs/gateway-api-inference-extension/issues/1224
	d.runResponseHeaderPlugins(ctx, reqCtx.SchedulingRequest, response, reqCtx.TargetPod)
	return reqCtx
}

// HandleResponseBody is invoked by the director for every chunk received in a streaming
// response, or exactly once for a non-streaming response.
//
// For intermediate streaming chunks (endOfStream=false), the work is sent to a per-request
// async queue (channel + goroutine) so plugins run off the critical path while preserving
// chunk ordering. For the final chunk (endOfStream=true), the queue is drained first, then
// plugins run synchronously because they may produce DynamicMetadata that must be attached
// to the ext_proc response sent back to Envoy.
func (d *Director) HandleResponseBody(ctx context.Context, reqCtx *RequestContext, endOfStream bool) *RequestContext {
	// Resolved once so every end-of-stream Response carries the same cause.
	var cause fwkrh.TerminationCause
	if endOfStream {
		cause = reqCtx.TerminationCause
		if cause == "" {
			cause = fwkrh.TerminationCauseNatural
		}
	}

	// The eviction tracker must observe stream termination even when no streaming plugins are
	// registered, so this runs before the early return below. It does not track an answered
	// or skipped-response request.
	if endOfStream && d.requestEvictor != nil && !reqCtx.HasAnswer() && !reqCtx.SkipResponseProcessing {
		d.requestEvictor.ResponseBody(ctx, reqCtx.SchedulingRequest, &fwkrh.Response{
			RequestID:        reqCtx.Request.ID,
			EndOfStream:      true,
			TerminationCause: cause,
		}, reqCtx.TargetPod)
	}

	if endOfStream && reqCtx.Capture != nil {
		reqCtx.Capture.Finish(engineCachedTokens(reqCtx.Usage))
		reqCtx.Capture = nil
	}

	if len(d.requestControlPlugins.responseStreamingPlugins) == 0 {
		return reqCtx
	}

	startOfStream := !reqCtx.ResponseBodyStarted
	reqCtx.ResponseBodyStarted = true
	if !endOfStream && len(d.requestControlPlugins.perChunkResponseStreamingIdx) == 0 {
		return reqCtx
	}
	response := &fwkrh.Response{
		BatchPrefill:   reqCtx.TakeBatchPrefillProgress(endOfStream),
		RequestID:      reqCtx.Request.ID,
		Headers:        reqCtx.Response.Headers,
		ReqMetadata:    reqCtx.Request.Metadata,
		StartOfStream:  startOfStream,
		EndOfStream:    endOfStream,
		Usage:          reqCtx.Usage,
		StreamedEvents: reqCtx.StreamedEvents,
	}

	if endOfStream {
		response.TerminationCause = cause
		response.ResponseSizeBytes = reqCtx.ResponseSize
		response.Completion = reqCtx.Completion
		response.ReceivedTimestamp = reqCtx.RequestReceivedTimestamp
		response.FirstTokenTimestamp = reqCtx.FirstTokenTimestamp
		response.CompleteTimestamp = reqCtx.ResponseCompleteTimestamp
		response.Streaming = reqCtx.ModelServerStreaming
		// Drain the async queue: close the channel and wait for the goroutine to finish
		// processing all previously queued chunks before running the final chunk synchronously.
		var plugins []scopedResponseStreamingPlugin
		if len(d.requestControlPlugins.perChunkResponseStreamingIdx) > 0 {
			if val, ok := d.responseBodyQueues.LoadAndDelete(reqCtx); ok {
				q := val.(*responseBodyQueue)
				q.closeAndWait()
				plugins = q.plugins
			}
		}
		if plugins == nil {
			plugins = d.scopeResponseStreamingPlugins(ctx, reqCtx.SchedulingRequest)
		}
		// A gRPC response's final status arrives in trailers, after the headers
		// were already reported to the plugins. Write it onto the response
		// headers here, once the async queue has drained, so the plugins that
		// classify a response by its status see the final one. The header
		// response to Envoy is already built, so the write cannot reach the
		// client.
		if reqCtx.ResponseGRPCStatus != "" {
			if response.Headers == nil {
				response.Headers = map[string]string{}
			}
			response.Headers[grpcframe.HeaderStatus] = reqCtx.ResponseGRPCStatus
		}
		// See fwkrh.Response.Headers. The copy leaves the request's headers
		// with the status the client received.
		if status := reqCtx.ResponseStreamErrorStatus; status != 0 {
			headers := maps.Clone(response.Headers)
			if headers == nil {
				headers = map[string]string{}
			}
			headers[reqcommon.PseudoHeaderStatus] = strconv.Itoa(status)
			response.Headers = headers
		}
		// Run the final chunk synchronously so DynamicMetadata is available for the response.
		d.runResponseBodyPlugins(ctx, plugins, response, reqCtx.TargetPod)
		reqCtx.Response.DynamicMetadata = response.DynamicMetadata
	} else {
		// Get or create the async queue for this request.
		work := responseBodyWork{
			ctx:            ctx,
			response:       response,
			targetEndpoint: reqCtx.TargetPod,
		}
		q := d.loadOrCreateResponseBodyQueue(ctx, reqCtx)
		if !q.enqueue(work) {
			// Built here rather than at function entry: this path is per-chunk, and
			// deriving a logger allocates whether or not anything is emitted.
			log.FromContext(ctx).V(logutil.DEBUG).Info("Skipping response body chunk because the async queue is closed",
				"stage", "bodyChunk", "requestID", reqCtx.Request.ID)
		}
	}
	return reqCtx
}

func (d *Director) loadOrCreateResponseBodyQueue(ctx context.Context, reqCtx *RequestContext) *responseBodyQueue {
	if val, ok := d.responseBodyQueues.Load(reqCtx); ok {
		return val.(*responseBodyQueue)
	}
	q := newResponseBodyQueue()
	q.plugins = d.scopeResponseStreamingPlugins(ctx, reqCtx.SchedulingRequest)
	val, loaded := d.responseBodyQueues.LoadOrStore(reqCtx, q)
	if loaded {
		return val.(*responseBodyQueue)
	}
	go d.processResponseBodyQueue(q)
	return q
}

func (d *Director) GetRandomEndpoint() *fwkdl.EndpointMetadata {
	pods := d.datastore.PodList(datastore.AllPodsPredicate)
	if len(pods) == 0 {
		return nil
	}
	number := rand.Intn(len(pods)) //#nosec G404 -- load spreading across pods, not security-sensitive
	pod := pods[number]
	return pod.GetMetadata()
}

// runPreRequestPlugins invokes every registered PreRequest plugin, wraps each non-nil
// error with the plugin's typed name, and returns the joined result. Plugins are not
// short-circuited: a failure in one does not skip the rest, so every plugin still runs
// its side effects and the caller sees all failures.
func (d *Director) runPreRequestPlugins(ctx context.Context, request *fwksched.InferenceRequest,
	schedulingResult *fwksched.SchedulingResult) error {
	errs := d.runPreRequestPluginList(ctx, d.requestControlPlugins.preRequestPlugins, request, schedulingResult)
	prefixmetrics.RecordOutcomes(request, schedulingResult, d.requestControlPlugins.preRequestPlugins)
	return errors.Join(errs...)
}

func (d *Director) runPreRequestPluginList(ctx context.Context, plugins []fwkrh.PreRequest,
	request *fwksched.InferenceRequest, schedulingResult *fwksched.SchedulingResult) []error {
	logger := log.FromContext(ctx)
	loggerDebug := logger.V(logutil.DEBUG)
	debugEnabled := loggerDebug.Enabled()
	var errs []error
	for _, plugin := range plugins {
		name := plugin.TypedName()
		if debugEnabled {
			loggerDebug.Info("Running PreRequest plugin", "plugin", name)
		}
		scopedRequest, violations := datalayer.ScopeRequest(logger, fwkrh.PreRequestExtensionPoint, plugin, request)
		before := time.Now()
		err := callPreRequest(ctx, plugin, scopedRequest, schedulingResult)
		metrics.RecordPluginProcessingLatency(fwkrh.PreRequestExtensionPoint, name.Type, name.Name, time.Since(before))
		if err == nil {
			err = violations.Write()
		}
		if err != nil {
			if debugEnabled {
				loggerDebug.Info("PreRequest plugin failed", "plugin", name, "error", err.Error())
			}
			errs = append(errs, fmt.Errorf("PreRequest %q failed: %w", name.String(), err))
			continue
		}
		if debugEnabled {
			loggerDebug.Info("Completed running PreRequest plugin successfully", "plugin", name)
		}
	}
	return errs
}

// runRequestHeaderProcessors runs the RequestHeaderProcessor plugins. It reports whether one of
// them set the request's fairness ID by producing a TenantKey.
func (d *Director) runRequestHeaderProcessors(ctx context.Context, request *fwksched.InferenceRequest) (bool, error) {
	if len(d.requestControlPlugins.requestHeaderPlugins) == 0 {
		return false, nil
	}
	logger := log.FromContext(ctx)
	loggerDebug := logger.V(logutil.DEBUG)
	debugEnabled := loggerDebug.Enabled()
	// The fairness-ID header takes precedence over a produced TenantKey.
	hadHeaderTenant := request.FairnessID != ""
	tenantFromKey := false
	for _, plugin := range d.requestControlPlugins.requestHeaderPlugins {
		name := plugin.TypedName()
		if debugEnabled {
			loggerDebug.Info("Running RequestHeaderProcessor plugin", "plugin", name)
		}
		scopedRequest, violations := datalayer.ScopeRequest(logger, fwkrh.RequestHeaderExtensionPoint, plugin, request)
		before := time.Now()
		if err := callRequestHeader(ctx, plugin, scopedRequest); err != nil {
			return tenantFromKey, err
		}
		metrics.RecordPluginProcessingLatency(fwkrh.RequestHeaderExtensionPoint, name.Type, name.Name, time.Since(before))
		if err := violations.Write(); err != nil {
			return tenantFromKey, errcommon.Error{Code: errcommon.Internal, Msg: fmt.Errorf("RequestHeader %q failed: %w", name.String(), err).Error()}
		}
		if applyDeclaredOverrides(logger, request, hadHeaderTenant) {
			tenantFromKey = true
		}
		if debugEnabled {
			loggerDebug.Info("Completed running RequestHeaderProcessor plugin successfully", "plugin", name)
		}
	}
	return tenantFromKey, nil
}

// applyDeclaredOverrides copies the priority and tenant that RequestHeaderProcessors produced
// through PriorityKey and TenantKey onto the request, so later processors and flow control see
// them. The scope already rejected undeclared writes. The tenant applies only to a request that
// arrived without a fairness-ID header. A value of the wrong type is ignored. It reports whether
// a non-empty tenant was copied from TenantKey.
func applyDeclaredOverrides(logger logr.Logger, request *fwksched.InferenceRequest, hadHeaderTenant bool) bool {
	if v, ok := request.GetAttribute(fwkrh.PriorityKey); ok {
		if priority, ok := v.(int); ok {
			request.Objectives.Priority = priority
		} else {
			logger.Info("Warning: ignoring a request priority that is not an int", "dataKey", fwkrh.PriorityKey.String(), "type", fmt.Sprintf("%T", v))
		}
	}
	if hadHeaderTenant {
		return false
	}
	if v, ok := request.GetAttribute(fwkrh.TenantKey); ok {
		if tenant, ok := v.(string); ok {
			request.FairnessID = tenant
			return tenant != ""
		}
		logger.Info("Warning: ignoring a request tenant that is not a string", "dataKey", fwkrh.TenantKey.String(), "type", fmt.Sprintf("%T", v))
	}
	return false
}

// runDataProducers runs one phase's producers. missing holds the keys of
// producers that failed or were skipped, across phases.
func (d *Director) runDataProducers(ctx context.Context, extensionPoint string, plugins []fwkrh.DataProducer,
	request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint, missing map[string]struct{}) error {
	if len(plugins) == 0 {
		return nil
	}
	// Each producer runs under its own timeout so a slow one does not extend the
	// budget of the others. A failed producer does not stop the ones after it;
	// only producers that require a key it would have produced are skipped, and
	// their own keys count as missing in turn. The errors are returned joined.
	// A producer that panicked fails the request, so its error is returned at once.
	// Once the request's context is done, no further producer is started.
	var errs []error
	logger := log.FromContext(ctx)
	var scopeBuf datalayer.ScopeBuffer
	markMissing := func(p fwkrh.DataProducer) {
		for key := range p.Produces() {
			missing[key.String()] = struct{}{}
		}
	}
	for _, p := range plugins {
		if err := ctx.Err(); err != nil {
			errs = append(errs, err)
			break
		}
		if key, ok := missingRequiredInput(p, missing); ok {
			errs = append(errs, fmt.Errorf("DataProducer %q skipped: required input %s was not produced", p.TypedName().String(), key))
			markMissing(p)
			continue
		}
		if err := dataProducerPluginsWithTimeout(ctx, logger, extensionPoint, producerTimeout(p), &scopeBuf, []fwkrh.DataProducer{p}, request, endpoints); err != nil {
			var panicked *producerPanicError
			if errors.As(err, &panicked) {
				return err
			}
			errs = append(errs, err)
			if ctx.Err() != nil {
				break
			}
			markMissing(p)
		}
	}
	return errors.Join(errs...)
}

// missingRequiredInput returns a key that p requires and that is in missing.
func missingRequiredInput(p fwkrh.DataProducer, missing map[string]struct{}) (string, bool) {
	if len(missing) == 0 {
		return "", false
	}
	consumer, ok := p.(fwkplugin.ConsumerPlugin)
	if !ok {
		return "", false
	}
	for key := range consumer.Consumes().Required {
		if _, ok := missing[key.String()]; ok {
			return key.String(), true
		}
	}
	return "", false
}

func (d *Director) runScreeners(ctx context.Context,
	request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) ([]fwksched.Endpoint, error) {
	logger := log.FromContext(ctx)
	loggerDebug := logger.V(logutil.DEBUG)
	debugEnabled := loggerDebug.Enabled()
	filteredEndpoints := endpoints
	var scopeBuf datalayer.ScopeBuffer
	for _, plugin := range d.requestControlPlugins.screeners {
		name := plugin.TypedName()
		if debugEnabled {
			loggerDebug.Info("Running Screener plugin", "plugin", name)
		}
		// Violations dropped: Screen has no error return, so the scope's counter
		// is the only signal. ScopeInvocation refreshes the buffer from the
		// untouched endpoints slice before each screener, so no screener sees
		// another's edits to its input.
		scopedRequest, scopedEndpoints, _ := scopeBuf.ScopeInvocation(logger, fwkrh.ScreenerExtensionPoint, plugin, request, endpoints)
		before := time.Now()
		screened, err := callScreen(ctx, plugin, scopedRequest, scopedEndpoints)
		if err != nil {
			return nil, err
		}
		pluginEndpoints := scopeBuf.Unscope(screened)
		metrics.RecordPluginProcessingLatency(fwkrh.ScreenerExtensionPoint,
			name.Type, name.Name, time.Since(before))
		allowed := make(map[fwksched.Endpoint]struct{}, len(pluginEndpoints))
		for _, endpoint := range pluginEndpoints {
			allowed[endpoint] = struct{}{}
		}
		intersection := make([]fwksched.Endpoint, 0, min(len(filteredEndpoints), len(allowed)))
		for _, endpoint := range filteredEndpoints {
			if _, ok := allowed[endpoint]; ok {
				intersection = append(intersection, endpoint)
			}
		}
		filteredEndpoints = intersection
		if debugEnabled {
			loggerDebug.Info("Completed running Screener plugin successfully",
				"plugin", name, "remainingEndpoints", len(filteredEndpoints))
		}
	}
	return filteredEndpoints, nil
}

func (d *Director) runAdmissionPlugins(ctx context.Context,
	request *fwksched.InferenceRequest, endpoints []fwksched.Endpoint) (fwkplugin.TypedName, error) {
	logger := log.FromContext(ctx)
	loggerDebug := logger.V(logutil.DEBUG)
	debugEnabled := loggerDebug.Enabled()
	var scopeBuf datalayer.ScopeBuffer
	for _, plugin := range d.requestControlPlugins.admissionPlugins {
		name := plugin.TypedName()
		if debugEnabled {
			loggerDebug.Info("Running Admit plugin", "plugin", name)
		}
		// Violations dropped: Admit returns a denial reason rather than a plugin
		// error, so a rejected write is not grounds to deny the request.
		scopedRequest, scopedEndpoints, _ := scopeBuf.ScopeInvocation(logger, fwkrh.AdmissionExtensionPoint, plugin, request, endpoints)
		before := time.Now()
		denyReason := callAdmit(ctx, plugin, scopedRequest, scopedEndpoints)
		metrics.RecordPluginProcessingLatency(fwkrh.AdmissionExtensionPoint, name.Type, name.Name, time.Since(before))
		if denyReason != nil {
			if debugEnabled {
				loggerDebug.Info("Admit plugin denied the request", "plugin", name, "reason", denyReason.Error())
			}
			return name, denyReason
		}
		if debugEnabled {
			loggerDebug.Info("Completed running Admit plugin successfully", "plugin", name)
		}
	}
	return fwkplugin.TypedName{}, nil
}

// admissionReason returns the reason for an admission rejection: the dropped-reason header
// when the rejecting component set one, otherwise the EPP error code.
func admissionReason(err error) string {
	var e errcommon.Error
	if !errors.As(err, &e) {
		return errcommon.Internal
	}
	if reason := e.Headers[errcommon.RequestDroppedReasonHeaderKey]; reason != "" {
		return reason
	}
	return e.Code
}

func (d *Director) runResponseHeaderPlugins(ctx context.Context, request *fwksched.InferenceRequest, response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	logger := log.FromContext(ctx)
	loggerDebug := logger.V(logutil.DEBUG)
	debugEnabled := loggerDebug.Enabled()
	for _, plugin := range d.requestControlPlugins.responseReceivedPlugins {
		name := plugin.TypedName()
		if debugEnabled {
			loggerDebug.Info("Running ResponseReceived plugin", "plugin", name)
		}
		// Violations dropped: ResponseHeader has no error return.
		scopedRequest, _ := datalayer.ScopeRequest(logger, fwkrh.ResponseReceivedExtensionPoint, plugin, request)
		before := time.Now()
		callResponseHeader(ctx, plugin, scopedRequest, response, targetEndpoint)
		metrics.RecordPluginProcessingLatency(fwkrh.ResponseReceivedExtensionPoint, name.Type, name.Name, time.Since(before))
		if debugEnabled {
			loggerDebug.Info("Completed running ResponseReceived plugin successfully", "plugin", name)
		}
	}
}

// collectImmediateResponseHeaders invokes every ResponseHeaderProcessor that
// opts into ImmediateResponseHeaderProcessor to stamp headers for a response
// the EPP sends itself after scheduling picks targetEndpoint.
func (d *Director) collectImmediateResponseHeaders(ctx context.Context, request *fwksched.InferenceRequest, targetEndpoint *fwkdl.EndpointMetadata) map[string]string {
	if targetEndpoint == nil || len(d.requestControlPlugins.responseReceivedPlugins) == 0 {
		return nil
	}
	var headers map[string]string
	logger := log.FromContext(ctx)
	for _, plugin := range d.requestControlPlugins.responseReceivedPlugins {
		processor, ok := plugin.(fwkrh.ImmediateResponseHeaderProcessor)
		if !ok {
			continue
		}
		if headers == nil {
			headers = make(map[string]string)
		}
		// Violations dropped: ImmediateResponseHeader has no error return.
		scopedRequest, _ := datalayer.ScopeRequest(logger, fwkrh.ResponseReceivedExtensionPoint, plugin, request)
		callImmediateResponseHeader(ctx, plugin, processor, scopedRequest, headers, targetEndpoint)
	}
	if len(headers) == 0 {
		return nil
	}
	return headers
}

// withImmediateResponseHeaders merges headers stamped by opt-in
// ImmediateResponseHeaderProcessor plugins into e without overwriting the
// error's own headers or mutating e.Headers in place.
func (d *Director) withImmediateResponseHeaders(ctx context.Context, reqCtx *RequestContext, e errcommon.Error) errcommon.Error {
	stamped := d.collectImmediateResponseHeaders(ctx, reqCtx.SchedulingRequest, reqCtx.TargetPod)
	if len(stamped) == 0 {
		return e
	}
	maps.Copy(stamped, e.Headers)
	e.Headers = stamped
	return e
}

// releaseProducerState calls RequestAbandoned on every DataProducer and RequestHeaderProcessor
// that implements it. A plugin registered at both is called twice, which RequestAbandoned allows.
func (d *Director) releaseProducerState(ctx context.Context, request *fwksched.InferenceRequest) {
	release := func(p fwkplugin.Plugin) {
		if abandoner, ok := p.(fwkrh.RequestAbandoned); ok {
			callRequestAbandoned(ctx, p, abandoner, request)
		}
	}
	for _, plugins := range [][]fwkrh.DataProducer{d.requestControlPlugins.requestHandlingDataProducers, d.requestControlPlugins.dataProducerPlugins} {
		for _, p := range plugins {
			release(p)
		}
	}
	for _, p := range d.requestControlPlugins.requestHeaderPlugins {
		release(p)
	}
}

// scopeResponseStreamingPlugins confines each ResponseStreaming plugin to its
// declarations and resolves its latency observer once per response. No request
// field is written after scheduling, so one scoped entry per plugin serves
// every chunk without per-chunk allocations or metric vector lookups.
// Violations are dropped: ResponseBody has no error return.
func (d *Director) scopeResponseStreamingPlugins(ctx context.Context, request *fwksched.InferenceRequest) []scopedResponseStreamingPlugin {
	logger := log.FromContext(ctx)
	plugins := d.requestControlPlugins.responseStreamingPlugins
	scoped := make([]scopedResponseStreamingPlugin, len(plugins))
	for i, plugin := range plugins {
		name := plugin.TypedName()
		scopedReq, _ := datalayer.ScopeRequest(logger, fwkrh.ResponseStreamingExtensionPoint, plugin, request)
		scoped[i] = scopedResponseStreamingPlugin{
			request:         scopedReq,
			latencyObserver: metrics.PluginProcessingLatencyObserver(fwkrh.ResponseStreamingExtensionPoint, name.Type, name.Name),
		}
	}
	return scoped
}

// runResponseBodyPlugins runs each ResponseStreaming plugin with its scoped
// state from scopeResponseStreamingPlugins.
func (d *Director) runResponseBodyPlugins(ctx context.Context, scoped []scopedResponseStreamingPlugin, response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	loggerTrace := log.FromContext(ctx).V(logutil.TRACE)
	traceEnabled := loggerTrace.Enabled()
	if !response.EndOfStream {
		for _, i := range d.requestControlPlugins.perChunkResponseStreamingIdx {
			d.runResponseBodyPlugin(ctx, loggerTrace, traceEnabled, d.requestControlPlugins.responseStreamingPlugins[i], &scoped[i], response, targetEndpoint)
		}
		return
	}
	for i, plugin := range d.requestControlPlugins.responseStreamingPlugins {
		d.runResponseBodyPlugin(ctx, loggerTrace, traceEnabled, plugin, &scoped[i], response, targetEndpoint)
	}
}

func (d *Director) runResponseBodyPlugin(ctx context.Context, loggerTrace logr.Logger, traceEnabled bool,
	plugin fwkrh.ResponseBodyProcessor, scoped *scopedResponseStreamingPlugin,
	response *fwkrh.Response, targetEndpoint *fwkdl.EndpointMetadata) {
	var name fwkplugin.TypedName
	if traceEnabled {
		name = plugin.TypedName()
		loggerTrace.Info("Running ResponseStreaming plugin", "plugin", name)
	}
	before := time.Now()
	callResponseBody(ctx, plugin, scoped, response, targetEndpoint)
	scoped.latencyObserver.Observe(time.Since(before).Seconds())
	if traceEnabled {
		loggerTrace.Info("Completed running ResponseStreaming plugin successfully", "plugin", name)
	}
}

// processResponseBodyQueue reads work items from the queue channel and runs response body
// plugins for each one sequentially. It exits when the channel is closed and signals
// completion by closing q.done.
func (d *Director) processResponseBodyQueue(q *responseBodyQueue) {
	defer close(q.done)
	for work := range q.ch {
		d.runResponseBodyPlugins(work.ctx, q.plugins, work.response, work.targetEndpoint)
	}
}

// profileEndpointsForLog names each profile's target endpoints by endpoint ID
// rather than address. Data-parallel ranks behind one port share an address, so
// the address alone does not tell which rank was picked; a rank endpoint also
// shows its rank.
func profileEndpointsForLog(result *fwksched.SchedulingResult) map[string][]string {
	out := make(map[string][]string, len(result.ProfileResults))
	for name, profileResult := range result.ProfileResults {
		if profileResult == nil {
			continue
		}
		names := make([]string, 0, len(profileResult.TargetEndpoints))
		for _, endpoint := range profileResult.TargetEndpoints {
			if endpoint == nil {
				continue
			}
			md := endpoint.GetMetadata()
			if md == nil {
				continue
			}
			id := md.ID.String()
			if md.RankByHeader {
				id += " (dataParallelRank=" + strconv.Itoa(md.RankIndex) + ")"
			}
			names = append(names, id)
		}
		out[name] = names
	}
	return out
}
