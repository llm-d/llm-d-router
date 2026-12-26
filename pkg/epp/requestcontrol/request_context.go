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
	"time"

	"google.golang.org/protobuf/types/known/structpb"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/scheduling/capture"
)

// AnswerReasonCacheMiss is the AnswerReason of a conditional-decode request
// that no decode worker can serve from its KV cache.
const AnswerReasonCacheMiss = "cache_miss"

// RequestContext holds transport-neutral request state shared across the
// transport handler, director, and admission control during a request lifetime.
type RequestContext struct {
	// AnswerStatus, when set after HandleRequest, is the HTTP status of a bodiless
	// immediate response sent to the caller in place of forwarding the request.
	// The handler sends each answer with the conditional-decode contract: gRPC
	// status FAILED_PRECONDITION and outcome "deferred" on
	// llm_d_epp_request_outcome_total. A second use of AnswerStatus must first
	// carry these two values with the answer.
	AnswerStatus int
	// AnswerReason says why the EPP answers. It is the reason label of the
	// deferred outcome on llm_d_epp_request_outcome_total.
	AnswerReason string
	// AnswerHeaders carries plugin-stamped headers for a HasAnswer immediate
	// response (for example the rollout revision selected for a conditional-decode
	// probe). Nil when no plugin stamped headers.
	AnswerHeaders map[string]string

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
	Completion         *fwkrh.Completion
	stopReason         stopReasonState
	stopReasonTerminal bool
	// StreamUsageRequested is set when the director asked the model server for
	// usage the client did not ask for; the usage-only frame is then removed
	// from the streamed response before it reaches the client.
	StreamUsageRequested bool
	// ResponseBodyStarted is maintained by the director for start-of-stream detection.
	ResponseBodyStarted bool
	// EmitEndpointScores controls whether the director populates TargetEndpointScores.
	// StreamingServer copies it from emitEndpointScores. Off by default.
	EmitEndpointScores bool
	// FlowControlAdmitted reports whether flow control processed this request. It gates emission of the
	// FlowQueueDuration response header, distinguishing a genuine zero-wait dispatch from flow control
	// not running.
	FlowControlAdmitted bool
	// ModelServerStreaming reports whether the model server answered with an event stream. The
	// handler sets it.
	ModelServerStreaming bool
	// TrustedCaller reports that the transport adapter vouches for caller trust
	// on this request. The director then keeps router-owned body fields and
	// protected routing headers without HMAC verification, unless
	// x-llm-d-unsanitized-body is true.
	TrustedCaller bool
	// SkipResponseProcessing reports that the caller will not process response
	// frames for this request. The director skips RequestEvictor tracking so a
	// skipped request never enters the eviction victim queue.
	SkipResponseProcessing bool
	batchPrefill           fwkrh.BatchPrefillProgress
	Request                *Request
	Response               *Response
	Parser                 fwkrh.Parser
	SchedulingRequest      *fwksched.InferenceRequest
	// Capture holds the records of a scheduling decision that a running
	// scheduling capture sampled, until the response ends; nil otherwise.
	Capture *capture.Pending

	// TerminationCause is set only when the stream ends without completing; the end-of-stream
	// response record defaults an unset cause to a natural completion.
	TerminationCause fwkrh.TerminationCause

	// FlowControlQueueDuration is the wall-clock time the request spent in flow control admission
	// (enqueue-and-wait). Meaningful only when FlowControlAdmitted is true.
	FlowControlQueueDuration time.Duration

	// FirstTokenTimestamp is when the first response body bytes were received; zero if none were.
	// The handler sets it.
	FirstTokenTimestamp time.Time
	// ResponseCompleteTimestamp is when the response completed; zero until it does. The handler
	// sets it.
	ResponseCompleteTimestamp time.Time
	// ResponseSize is the number of response body bytes received from the model server so far.
	// The handler sets it.
	ResponseSize int
	// ResponseGRPCStatus is the grpc-status the response carried, in its
	// headers for a trailers-only response or in its trailers otherwise. The
	// director writes it onto the end-of-stream response headers, after the
	// streaming plugins' async queue drains, so response plugins can classify
	// a gRPC stream by its final status.
	ResponseGRPCStatus string
	// ResponseStreamErrorStatus is the HTTP status named by the error event
	// that a 2xx event-stream response carried, or by the error item of an
	// SGLang gRPC stream, or 0. The director writes it as the status on the
	// end-of-stream response headers, so response plugins classify the
	// request as they would a response with that status.
	ResponseStreamErrorStatus int
	// ObserveBatchPrefill updates the parser's per-request batch prefill progress.
	// The handler sets it from ParseResult.ObserveBatchPrefill and drives it via
	// AdvanceBatchPrefill.
	ObserveBatchPrefill func([]byte) bool
}

// Request carries transport-neutral incoming request metadata and raw body bytes.
type Request struct {
	// ID is assigned by the EPP and unique per request stream. It keys per-request state, so
	// requests sharing a client-supplied x-request-id (kept in Headers) do not collide.
	ID       string
	Headers  map[string]string
	RawBody  []byte // Updated when request body is modified (e.g. model mutation in requestBody)
	Metadata map[string]any
}

// Response carries transport-neutral outgoing response headers and dynamic metadata.
type Response struct {
	Headers         map[string]string
	DynamicMetadata *structpb.Struct
}

// HasAnswer reports whether the EPP answers the caller itself in place of
// forwarding the request to a model server.
func (r *RequestContext) HasAnswer() bool {
	return r.AnswerStatus != 0
}

type stopReasonState uint8

const (
	stopReasonEmpty stopReasonState = iota
	stopReasonToolCall
	stopReasonTurnEnded
	stopReasonUnknown
)

func stopReasonCode(reason fwkrh.StopReason) stopReasonState {
	switch reason {
	case fwkrh.StopReasonToolCall:
		return stopReasonToolCall
	case fwkrh.StopReasonTurnEnded:
		return stopReasonTurnEnded
	case fwkrh.StopReasonUnknown:
		return stopReasonUnknown
	default:
		return stopReasonEmpty
	}
}

// StopReason returns the last normalized stop reason observed on the response
// stream, or empty when none was observed.
func (r *RequestContext) StopReason() fwkrh.StopReason {
	switch r.stopReason {
	case stopReasonToolCall:
		return fwkrh.StopReasonToolCall
	case stopReasonTurnEnded:
		return fwkrh.StopReasonTurnEnded
	case stopReasonUnknown:
		return fwkrh.StopReasonUnknown
	default:
		return ""
	}
}

// RecordParsedStopReason merges one parsed response chunk's stop reason into
// the request. A terminal failed or incomplete response is sticky: a later
// chunk cannot turn it back into a completed tool call.
func (r *RequestContext) RecordParsedStopReason(reason fwkrh.StopReason, terminal bool) {
	if r.stopReasonTerminal {
		return
	}
	r.stopReason = stopReasonCode(fwkrh.MergeStopReason(r.StopReason(), reason, terminal))
	r.stopReasonTerminal = terminal
}

// AdvanceBatchPrefill passes a parsed response chunk to ObserveBatchPrefill and
// marks batch prefill done when the observer returns true.
func (r *RequestContext) AdvanceBatchPrefill(chunk []byte) {
	if r.ObserveBatchPrefill != nil && r.ObserveBatchPrefill(chunk) {
		r.ObserveBatchPrefill = nil
		r.batchPrefill = fwkrh.BatchPrefillDone
	}
}

// TakeBatchPrefillProgress snapshots progress before asynchronous dispatch.
// A disconnect can reach the director without a final parsed body.
func (r *RequestContext) TakeBatchPrefillProgress(endOfStream bool) fwkrh.BatchPrefillProgress {
	if r.ObserveBatchPrefill != nil {
		if !endOfStream {
			return fwkrh.BatchPrefillPending
		}
		r.ObserveBatchPrefill = nil
		r.batchPrefill = fwkrh.BatchPrefillDone
	}
	progress := r.batchPrefill
	if progress == fwkrh.BatchPrefillDone {
		r.batchPrefill = fwkrh.BatchPrefillReported
	}
	return progress
}
