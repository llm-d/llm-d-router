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

package requestcontrol

import (
	"context"
	"errors"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/clamp"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/contracts"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/types"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/bylabel"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	requtil "github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

// AdmissionController defines the interface for making admission control decisions.
// Implementations of this interface determine whether an incoming inference request should be accepted or rejected
// based on various criteria such as system load, fairness, priority, and available capacity.
type AdmissionController interface {
	// Admit determines if a request should be admitted.
	// It is called by the Director for each incoming request.
	//
	// Args:
	//   ctx: The request context, carrying deadlines, cancellation signals, and logger.
	//   reqCtx: The RequestContext containing details about the incoming request.
	//   priority: The priority level of the request, as determined by the InferenceObjective.
	//
	// Returns:
	//   - nil: If the request is admitted and should proceed to scheduling.
	//   - errcommon.Error: If the request is rejected.
	Admit(
		ctx context.Context,
		reqCtx *RequestContext,
		priority int,
	) error
}

// flowController defines the minimal interface required by FlowControlAdmissionController for enqueuing requests and
// waiting for an admission outcome.
type flowController interface {
	EnqueueAndWait(ctx context.Context, req flowcontrol.FlowControlRequest) (types.QueueOutcome, error)
}

type dispatchReservationReleaser interface {
	ReleaseDispatchReservation(requestID string)
}

// rejectIfSheddableAndSaturated checks if a request should be immediately rejected.
func rejectIfSheddableAndSaturated(
	ctx context.Context,
	sd flowcontrol.SaturationDetector,
	endpointCandidates contracts.EndpointCandidates,
	reqCtx *RequestContext,
	priority int,
	logger logr.Logger,
) error {
	if requtil.IsSheddable(priority) {
		if stageSaturation(ctx, sd, endpointCandidates.Locate(ctx, reqCtx.Request.Metadata)) >= 1.0 {
			logger.V(logutil.TRACE).Info("Request rejected: system saturated and request is sheddable",
				"requestID", reqCtx.SchedulingRequest.RequestID)
			return errcommon.Error{
				Code:    errcommon.ResourceExhausted,
				Msg:     "system saturated, sheddable request dropped",
				Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
			}
		}
	}
	return nil
}

// stageSaturation returns the saturation the admission decision uses. Each pipeline stage that has endpoints is
// evaluated on its own, tagged with its stage, and the larger value wins, so an idle stage does not hide a saturated
// one. A pool with no endpoint in either stage is evaluated whole. Stage membership and evaluation follow the
// dispatch cycle in pkg/epp/flowcontrol/controller/internal/processor.go.
//
// The check runs for every sheddable request, so membership is counted before anything is allocated: a pool that is
// a single stage is passed as is, and a pool split across stages uses one backing array.
func stageSaturation(ctx context.Context, sd flowcontrol.SaturationDetector, pool []fwkdl.Endpoint) float64 {
	var prefillN, decodeN int
	for _, ep := range pool {
		inPrefill, inDecode := endpointStages(ep)
		if inPrefill {
			prefillN++
		}
		if inDecode {
			decodeN++
		}
	}
	switch {
	case prefillN == 0 && decodeN == 0:
		return sd.Saturation(ctx, pool)
	case prefillN == 0 && decodeN == len(pool):
		return sd.Saturation(flowcontrol.WithSaturationStage(ctx, flowcontrol.SaturationStageDecode), pool)
	case decodeN == 0 && prefillN == len(pool):
		return sd.Saturation(flowcontrol.WithSaturationStage(ctx, flowcontrol.SaturationStagePrefill), pool)
	}

	buf := make([]fwkdl.Endpoint, 0, prefillN+decodeN)
	prefill, decode := buf[:0:prefillN], buf[prefillN:prefillN]
	for _, ep := range pool {
		inPrefill, inDecode := endpointStages(ep)
		if inPrefill {
			prefill = append(prefill, ep)
		}
		if inDecode {
			decode = append(decode, ep)
		}
	}
	if prefillN == 0 {
		return sd.Saturation(flowcontrol.WithSaturationStage(ctx, flowcontrol.SaturationStageDecode), decode)
	}
	saturation := sd.Saturation(flowcontrol.WithSaturationStage(ctx, flowcontrol.SaturationStagePrefill), prefill)
	if decodeN == 0 {
		return saturation
	}
	return max(saturation, sd.Saturation(flowcontrol.WithSaturationStage(ctx, flowcontrol.SaturationStageDecode), decode))
}

// endpointStages reports which pipeline stages an endpoint serves, from its llm-d.ai/role label. An endpoint without
// the label serves decode, as decode-filter accepts it. An encode-only, empty or unrecognized role serves neither
// stage: no prefill or decode request is routed to it, so counting it would dilute the stage.
func endpointStages(ep fwkdl.Endpoint) (prefill, decode bool) {
	if ep == nil {
		return false, false
	}
	return bylabel.EndpointServesStages(ep.GetMetadata())
}

// --- LegacyAdmissionController ---

// LegacyAdmissionController implements saturation-based admission control.
// It rejects sheddable requests (priority < 0) if the saturationDetector indicates that the system is currently
// saturated. Non-sheddable requests always bypass the saturation check.
type LegacyAdmissionController struct {
	saturationDetector flowcontrol.SaturationDetector
	endpointCandidates contracts.EndpointCandidates
}

// NewLegacyAdmissionController creates a new LegacyAdmissionController.
func NewLegacyAdmissionController(
	sd flowcontrol.SaturationDetector,
	endpointCandidates contracts.EndpointCandidates,
) *LegacyAdmissionController {
	return &LegacyAdmissionController{
		saturationDetector: sd,
		endpointCandidates: endpointCandidates,
	}
}

// Admit implements the AdmissionController interface for the legacy strategy.
// It checks for saturation only for requests with priority < 0.
func (lac *LegacyAdmissionController) Admit(
	ctx context.Context,
	reqCtx *RequestContext,
	priority int,
) error {
	logger := log.FromContext(ctx)
	logger.V(logutil.TRACE).Info("Executing LegacyAdmissionController",
		"priority", priority, "fairnessID", reqCtx.SchedulingRequest.FairnessID)
	if err := rejectIfSheddableAndSaturated(
		ctx,
		lac.saturationDetector,
		lac.endpointCandidates,
		reqCtx, priority,
		logger,
	); err != nil {
		return err
	}
	logger.V(logutil.TRACE).Info("Request admitted", "requestID", reqCtx.SchedulingRequest.RequestID)
	return nil
}

// --- FlowControlAdmissionController ---

// FlowControlAdmissionController delegates admission decisions to the Flow Control layer.
// It uses the provided Flow Controller to enqueue the request and await an outcome.
type FlowControlAdmissionController struct {
	flowController     flowController
	poolName           string
	endpointCandidates contracts.EndpointCandidates
}

// NewFlowControlAdmissionController creates a new FlowControlAdmissionController.
func NewFlowControlAdmissionController(
	fc flowController,
	poolName string,
	endpointCandidates contracts.EndpointCandidates,
) *FlowControlAdmissionController {
	return &FlowControlAdmissionController{
		flowController:     fc,
		poolName:           poolName,
		endpointCandidates: endpointCandidates,
	}
}

// Admit implements the AdmissionController interface by deferring the admission decision to the Flow Control system
// via EnqueueAndWait. Saturation is enforced downstream by the dispatch cycle, which gates lower-priority bands as
// pool saturation approaches their usage limits; queued requests may be rejected on capacity or evicted on TTL expiry.
func (fcac *FlowControlAdmissionController) Admit(
	ctx context.Context,
	reqCtx *RequestContext,
	priority int,
) error {
	logger := log.FromContext(ctx)
	logger.V(logutil.TRACE).Info("Executing FlowControlAdmissionController",
		"requestID", reqCtx.SchedulingRequest.RequestID, "priority", priority, "fairnessID", reqCtx.SchedulingRequest.FairnessID)

	initialEffectiveTTL := time.Duration(0)
	if rawTTL, ok := metadata.GetLowerCaseHeaderValue(reqCtx.Request.Headers, metadata.InferenceTTLHeaderKey); ok {
		parsedTTL, err := time.ParseDuration(strings.TrimSpace(rawTTL))
		if err == nil && parsedTTL > 0 {
			initialEffectiveTTL = parsedTTL
		} else {
			logger.V(logutil.DEBUG).Info("Ignoring invalid request TTL header",
				"requestID", reqCtx.SchedulingRequest.RequestID, "value", rawTTL, "err", err)
		}
	}

	fcReq := &flowControlRequest{
		fairnessID:          reqCtx.SchedulingRequest.FairnessID,
		priority:            priority,
		requestByteSize:     clamp.Uint64(reqCtx.RequestSize),
		inferenceRequest:    reqCtx.SchedulingRequest,
		receivedTimestamp:   reqCtx.RequestReceivedTimestamp,
		reqMetadata:         reqCtx.Request.Metadata,
		inferencePoolName:   fcac.poolName,
		modelName:           reqCtx.IncomingModelName,
		initialEffectiveTTL: initialEffectiveTTL,
	}

	// Measure at the admission boundary: wall time around enqueue-and-wait covers queue residency plus
	// dispatch handoff. Stamped on reqCtx for emission as the FlowQueueDuration response header, only on
	// dispatch: rejections short-circuit into an immediate error response that never reads these fields,
	// and their durations carry no signal (a capacity rejection is ~0, a TTL eviction is the configured
	// TTL, a cancellation is the client's disconnect time).
	start := time.Now()
	outcome, err := fcac.flowController.EnqueueAndWait(ctx, fcReq)
	if outcome == types.QueueOutcomeDispatched {
		reqCtx.FlowControlQueueDuration = time.Since(start)
		reqCtx.FlowControlAdmitted = true
	}
	logger.V(logutil.DEBUG).Info("Flow control outcome",
		"requestID", reqCtx.SchedulingRequest.RequestID, "outcome", outcome, "error", err)
	// Pool emptiness (nil metadata = whole pool) is a live probe, so it is passed lazily and runs only when the
	// mapping consults it: a TTL expiry whose regime is not already established by ErrNoEndpoints.
	poolEmpty := func() bool { return len(fcac.endpointCandidates.Locate(ctx, nil)) == 0 }
	return translateFlowControlError(err, poolEmpty)
}

// ReleaseDispatchReservation forwards completion of the post-admission accounting window when
// the configured flow controller supports dispatch reservations.
func (fcac *FlowControlAdmissionController) ReleaseDispatchReservation(requestID string) {
	if releaser, ok := fcac.flowController.(dispatchReservationReleaser); ok {
		releaser.ReleaseDispatchReservation(requestID)
	}
}

// flowControlRequest is an adapter that implements the FlowControlRequest interface.
type flowControlRequest struct {
	fairnessID          string
	priority            int
	requestByteSize     uint64
	inferenceRequest    *scheduling.InferenceRequest
	receivedTimestamp   time.Time
	reqMetadata         map[string]any
	inferencePoolName   string
	modelName           string
	initialEffectiveTTL time.Duration
	resumed             bool
}

var _ flowcontrol.FlowControlRequest = &flowControlRequest{}

func (r *flowControlRequest) ID() string {
	if r.inferenceRequest == nil {
		return ""
	}
	return r.inferenceRequest.RequestID
}

func (r *flowControlRequest) InitialEffectiveTTL() time.Duration { return r.initialEffectiveTTL }
func (r *flowControlRequest) Resumed() bool                      { return r.resumed }
func (r *flowControlRequest) ByteSize() uint64                   { return r.requestByteSize }

func (r *flowControlRequest) InferenceRequest() *scheduling.InferenceRequest {
	return r.inferenceRequest
}
func (r *flowControlRequest) ReceivedTimestamp() time.Time { return r.receivedTimestamp }
func (r *flowControlRequest) GetMetadata() map[string]any  { return r.reqMetadata }
func (r *flowControlRequest) InferencePoolName() string    { return r.inferencePoolName }
func (r *flowControlRequest) ModelName() string            { return r.modelName }
func (r *flowControlRequest) TargetModelName() string {
	if r.inferenceRequest == nil {
		return ""
	}
	return r.inferenceRequest.TargetModel
}

func (r *flowControlRequest) FlowKey() flowcontrol.FlowKey {
	return flowcontrol.FlowKey{ID: r.fairnessID, Priority: r.priority}
}

// translateFlowControlError maps the finalization error of the Flow Control layer to the public errcommon.Error
// contract used by the Director. The error is the authoritative encoding of the final state, so the mapping switches
// on its sentinels; the Rejected/Evicted family only refines the message text. Pre- and post-admission terminations
// with the same cause (e.g. a TTL expiry while buffered vs. while queued) therefore agree by construction.
//
// Error codes encode availability: ResourceExhausted (429) means capacity exists but is contended (backpressure),
// ServiceUnavailable (503) means no serving capacity exists right now. A queue-wait TTL expiry is therefore 429
// when the pool has endpoints and 503 when it does not; poolEmpty is the live probe deciding that split, invoked
// only when the TTL case is reached.
func translateFlowControlError(err error, poolEmpty func() bool) error {
	if err == nil {
		return nil
	}
	msg := err.Error()

	switch {
	case errors.Is(err, types.ErrFlowControllerNotRunning):
		return errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "flow controller shutting down: " + msg, Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonShuttingDown)}}
	case errors.Is(err, types.ErrNoEndpoints):
		// No serving capacity exists (e.g. pool scaled to zero): signal genuine unavailability rather than backpressure.
		// An eviction additionally spent its queue-wait budget waiting for an endpoint to appear.
		if errors.Is(err, types.ErrEvicted) {
			return errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "request timed out in queue and no endpoints are available: " + msg, Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)}}
		}
		return errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "no endpoints available: " + msg, Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)}}
	case errors.Is(err, types.ErrFlowAtCapacity):
		return errcommon.Error{Code: errcommon.ResourceExhausted, Msg: msg, Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonFlowLimit)}}
	case errors.Is(err, types.ErrQueueAtCapacity):
		headers := map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)}
		var capErr *types.QueueCapacityError
		if errors.As(err, &capErr) {
			if secs := int64(capErr.RetryAfterHint / time.Second); secs > 0 {
				headers[errcommon.RetryAfterHeaderKey] = strconv.FormatInt(secs, 10)
			}
		}
		return errcommon.Error{Code: errcommon.ResourceExhausted, Msg: msg, Headers: headers}
	case errors.Is(err, types.ErrTTLExpired):
		if poolEmpty() {
			return errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "request timed out in queue and no endpoints are available: " + msg, Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)}}
		}
		return errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "request timed out in queue: " + msg, Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonTTLExpired)}}
	case errors.Is(err, types.ErrContextCancelled):
		return errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "client disconnected: " + msg, Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonContextCancelled)}}
	default:
		return errcommon.Error{Code: errcommon.Internal, Msg: "internal flow control error: " + msg, Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonInternal)}}
	}
}

// AuthoritativeLoadReader identifies when a specific request leaves a mixed pod.
type AuthoritativeLoadReader interface {
	fwkdl.LocalInFlightLoadReader
	HasInFlightRequest(requestID string) bool
}

type scopeState uint8

const (
	scopeUnadmitted scopeState = iota
	scopeAdmitting
	scopeAdmittedAhead
	scopeDecodeReserved
	scopeDecoding
	scopeDone
	scopeReleased
)

type admitAttempt struct {
	done chan struct{}
	err  error
}

// RequestScope shares one admission across parallel worker calls and retries.
// Lock order is scope.mu, WithLoadTransition, then producer locks.
type RequestScope struct {
	pipelineCtx                               context.Context
	holdID, decodeSessionID                   string
	tracker                                   flowcontrol.StageHoldTracker
	mu                                        sync.Mutex
	state                                     scopeState
	mixedNonDecodeSessions                    map[string]bool
	admit                                     *admitAttempt
	holdHeld, canRerun, decodeFallbackPending bool
	admitErr                                  error
}

// NewRequestScope binds request-level admission and decode stage holds to t, or returns nil when t is nil.
func NewRequestScope(ctx context.Context, t flowcontrol.StageHoldTracker) *RequestScope {
	if t == nil {
		return nil
	}
	return &RequestScope{pipelineCtx: ctx, tracker: t}
}

type scopeKey struct{}

// WithRequestScope shares the pipeline admission with worker sessions.
func WithRequestScope(ctx context.Context, s *RequestScope) context.Context {
	return context.WithValue(ctx, scopeKey{}, s)
}

// SetRerunsRemaining starts a pipeline attempt with the remaining retry budget.
func (s *RequestScope) SetRerunsRemaining(n int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.canRerun = n > 0
	if s.state == scopeUnadmitted {
		s.admitErr = nil
	}
}

// BeginDecodeFallback preserves capacity until the coordinator parses the forced stream.
func (s *RequestScope) BeginDecodeFallback() {
	s.mu.Lock()
	s.decodeFallbackPending = true
	s.mu.Unlock()
}

// EndDecodeFallback keeps the admission for a replay or cache miss.
func (s *RequestScope) EndDecodeFallback(keepScope bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.decodeFallbackPending = false
	if !keepScope && s.state == scopeAdmittedAhead {
		s.state = scopeDone
		s.release()
	}
}

func (s *RequestScope) enterLeg(ctx context.Context, decode bool) (leader, continuation bool, err error) {
	s.mu.Lock()
	if att := s.admit; att != nil {
		s.mu.Unlock()
		select {
		case <-ctx.Done():
			return false, false, ctx.Err()
		case <-att.done:
			if att.err != nil {
				return false, false, att.err
			}
		}
		s.mu.Lock()
	}
	defer s.mu.Unlock()
	if s.admitErr != nil {
		return false, false, s.admitErr
	}
	switch s.state {
	case scopeUnadmitted:
		s.admit, s.state = &admitAttempt{done: make(chan struct{})}, scopeAdmitting
		return true, false, nil
	case scopeAdmittedAhead:
		if decode {
			s.state = scopeDecodeReserved
		}
		return false, decode, nil
	default:
		return false, false, errors.New("request scope cannot start another worker leg")
	}
}

func (s *RequestScope) commitLeader() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.finishAdmission(nil)
}

func (s *RequestScope) finishAdmission(err error) {
	if s.admit != nil {
		s.admit.err = err
		close(s.admit.done)
		s.admit = nil
	}
}

func (s *RequestScope) onLegAdmissionFailed(leader, decode bool, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if leader && s.admit != nil {
		s.release()
		delete(s.mixedNonDecodeSessions, s.holdID)
		s.state, s.admitErr = scopeUnadmitted, err
		s.finishAdmission(err)
	} else if decode && s.state == scopeDecodeReserved {
		s.state = scopeAdmittedAhead
		s.resume()
	}
}

func (s *RequestScope) resume() {
	if !s.holdHeld && len(s.mixedNonDecodeSessions) == 0 && (s.state == scopeAdmittedAhead || s.state == scopeDecodeReserved) {
		s.tracker.AcquireHold(s.holdID, flowcontrol.SaturationStageDecode)
		s.holdHeld = true
	}
}

func (s *RequestScope) release() {
	if s.holdHeld {
		s.tracker.ReleaseHold(s.holdID, flowcontrol.SaturationStageDecode)
		s.holdHeld = false
	}
}

func (s *RequestScope) withTransition(fn func()) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.tracker.WithLoadTransition(fn)
}

func (s *RequestScope) wrapPreRequestLoad(id string, decode bool, meta *fwkdl.EndpointMetadata, fn func() error) error {
	var err error
	s.withTransition(func() {
		if s.state == scopeReleased {
			err = context.Canceled
			return
		}
		if err = fn(); err != nil {
			return
		}
		leader := s.state == scopeAdmitting
		_, capable := bylabel.EndpointServesStages(meta)
		s.state = scopeAdmittedAhead
		if leader {
			s.holdID = id
			if !capable {
				s.resume()
			}
			s.tracker.ReleaseDispatch(id)
		}
		if capable {
			s.release()
			if decode {
				s.decodeSessionID, s.state = id, scopeDecoding
			} else {
				if s.mixedNonDecodeSessions == nil {
					s.mixedNonDecodeSessions = make(map[string]bool)
				}
				s.mixedNonDecodeSessions[id] = true
			}
		}
	})
	return err
}

func (s *RequestScope) hasMixedNonDecodeSession(id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.mixedNonDecodeSessions[id]
}

func (s *RequestScope) wrapMixedResponseChunk(id string, reader AuthoritativeLoadReader, fn func()) {
	if reader == nil {
		fn()
		return
	}
	s.withTransition(func() {
		fn()
		if !reader.HasInFlightRequest(id) {
			delete(s.mixedNonDecodeSessions, id)
			s.resume()
		}
	})
}

func (s *RequestScope) wrapResponseComplete(id string, c *RequestContext, fn func()) {
	s.withTransition(func() {
		fn()
		delete(s.mixedNonDecodeSessions, id)
		if s.state == scopeDecoding && id == s.decodeSessionID {
			s.decodeSessionID, s.state = "", scopeDone
			if s.shouldRetryDecode(c) {
				s.state = scopeAdmittedAhead
			}
		}
		s.resume()
	})
}

func (s *RequestScope) shouldRetryDecode(c *RequestContext) bool {
	status := c.workerStatus()
	return c.TerminationCause != fwkrh.TerminationCauseEvicted && (s.pipelineCtx == nil || s.pipelineCtx.Err() == nil) &&
		(s.decodeFallbackPending || c.conditionalDecodeMissed() || s.canRerun &&
			(c.TerminationCause == fwkrh.TerminationCauseClientDisconnect || c.TerminationCause == fwkrh.TerminationCauseError ||
				status == "502" || status == "503" || status == "504" || c.ResponseGRPCStatus == "14"))
}

// Close releases outstanding capacity and cancels admission waiters. It is idempotent.
func (s *RequestScope) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.finishAdmission(context.Canceled)
	s.release()
	s.state = scopeReleased
}

func isDecodeProfile(headers map[string]string) bool {
	name := strings.TrimSpace(headers[reqcommon.EPPProfileHeaderKey])
	return name == "" || name == flowcontrol.SaturationStageDecode
}

// Group producer updates once per scope. Other plugins may perform I/O.
func runWithLoadGroup[P any](scope *RequestScope, plugins []P, run func(int), wrap func(func())) {
	grouped := false
	for i, p := range plugins {
		if _, load := any(p).(fwkdl.LocalInFlightLoadReader); scope == nil || !load {
			run(i)
		} else if !grouped {
			grouped = true
			wrap(func() {
				for j := i; j < len(plugins); j++ {
					if _, load := any(plugins[j]).(fwkdl.LocalInFlightLoadReader); load {
						run(j)
					}
				}
			})
		}
	}
	if scope != nil && !grouped {
		wrap(func() {})
	}
}
