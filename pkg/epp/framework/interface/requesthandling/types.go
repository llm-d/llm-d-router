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
	"strconv"
	"time"

	"google.golang.org/protobuf/types/known/structpb"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
)

// TerminationCause labels how a request that reached PreRequest ended. Observers that learn from
// response records need it to tell a complete observation from a truncated one: a stream cut
// short by a disconnect or an eviction reports only the tokens emitted before the cut. Requests
// whose response processing is skipped never observe completion, so their records always carry
// TerminationCauseNotObserved. A request the EPP answered itself was not dispatched, so its
// record carries TerminationCauseAnswered and no response data.
type TerminationCause string

const (
	// TerminationCauseNatural is a stream the model server ended on its own, including responses
	// that deliver an error status in full.
	TerminationCauseNatural TerminationCause = "natural"
	// TerminationCauseClientDisconnect is a stream torn down under the EPP while the response was
	// in flight. A client disconnect is the most common reason; any teardown the EPP observes only
	// as a cancelled stream (Envoy drain or restart, an upstream reset, the EPP's own drain)
	// produces the same value, because the EPP cannot distinguish the reasons from its side of
	// the stream.
	TerminationCauseClientDisconnect TerminationCause = "client-disconnect"
	// TerminationCauseEvicted is a stream the EPP terminated to reclaim capacity.
	TerminationCauseEvicted TerminationCause = "evicted"
	// TerminationCauseError is a stream that ended without completing for any reason not otherwise
	// classified: a half-close that reaches the EPP before its cancellation propagates, or an
	// EPP-side failure.
	TerminationCauseError TerminationCause = "error"
	// TerminationCauseAnswered is a request the EPP answered itself without forwarding it to a
	// model server, such as a conditional-decode cache miss.
	TerminationCauseAnswered TerminationCause = "answered"
	// TerminationCauseNotObserved is a request whose route skips response processing: the EPP
	// stops processing the stream after routing and never sees the response.
	TerminationCauseNotObserved TerminationCause = "not-observed"
)

// BatchPrefillProgress is a per-frame snapshot of a multi-prompt stream.
type BatchPrefillProgress uint8

const (
	// BatchPrefillUntracked means the parser supplied no progress observer.
	BatchPrefillUntracked BatchPrefillProgress = iota
	// BatchPrefillPending means at least one prompt still lacks output.
	BatchPrefillPending
	// BatchPrefillDone marks the first frame covering all prompts, or the
	// terminal frame if the batch could not be resolved earlier.
	BatchPrefillDone
	// BatchPrefillReported means an earlier frame already signaled completion.
	BatchPrefillReported
)

// Response contains information from the response received to be passed to the Response requesthandling plugins
type Response struct {
	// RequestID is the unique identifier for the request; see scheduling.InferenceRequest.RequestID.
	RequestID string
	// Headers is a map of the response headers.
	// At end of stream, a 2xx event stream that carried an error event, or an SGLang gRPC stream
	// that carried an error item, reports that status as :status, so a plugin classifies it as it
	// would the same failure without streaming.
	Headers map[string]string
	// StartOfStream when true indicates that this invocation contains the first chunk of the response.
	// The chunks a stream opens with before any content are not a chunk of the response: the SSE
	// comment lines of an event stream, such as P/D sidecar keepalives, and the prefill progress
	// frames of vLLM's gRPC stream.
	StartOfStream bool
	BatchPrefill  BatchPrefillProgress
	// EndOfStream when true indicates that this invocation contains the last chunk of the response
	EndOfStream bool
	// ReqMetadata is a map of metadata that can be passed from Envoy.
	// It is populated with Envoy's dynamic metadata when ext_proc is processing ProcessingRequest_ResponseHeaders.
	// Currently, this is only used by conformance test.
	ReqMetadata map[string]any
	// Token usage counts parsed from the response body.
	Usage fwkrequest.Usage
	// StreamedEvents is the running count of stream data events observed so far. It is the only
	// length signal this record carries for a truncated stream, since a stream that never
	// completes carries no usage block. Consumers must not treat zero as evidence that nothing
	// was generated; ParsedResponse documents which parsers count and how the
	// count deviates from the token count.
	StreamedEvents int
	// ResponseSizeBytes is the number of response body bytes received from the model server,
	// before any rewriting. Set only at end of stream. A stream that ends early reports the
	// bytes received before it ended.
	ResponseSizeBytes int
	// TerminationCause labels how the stream ended.
	TerminationCause TerminationCause
	// Completion is set only on the end-of-stream call; see ParsedResponse.
	Completion *Completion
	// FinishReason is the model server's stop or finish reason for the response
	// (for example "stop", "length", "tool_calls", "end_turn", or "tool_use").
	// Set only at end of stream.
	FinishReason string
	// HasToolCalls reports whether the response contained at least one tool or
	// function call. Set only at end of stream.
	HasToolCalls bool
	// ReceivedTimestamp is when the EPP received the request. Set only at end of stream.
	ReceivedTimestamp time.Time
	// FirstTokenTimestamp is when the first response body bytes were received, past the chunks a
	// stream opens with before any content (see StartOfStream); zero if none were. Set only at end
	// of stream.
	FirstTokenTimestamp time.Time
	// CompleteTimestamp is when the response completed; zero for a stream that ended without
	// completing. Set only at end of stream.
	CompleteTimestamp time.Time
	// Streaming reports whether the model server answered with an event stream. Set only at
	// end of stream.
	Streaming bool
	// DynamicMetadata is a map of metadata that can be passed to the Envoy. It is populated into the dynamic
	// metadata when processing ProcessingResponse_RequestHeaders.
	DynamicMetadata *structpb.Struct
}

// ChargedTokens returns the prompt and completion token counts that usage-based accounting
// charges for this response. Reported usage is used when present, with a negative count read
// as absent. When the completion count is missing and the response streamed events, the event
// count stands in for it and, if the prompt count is missing too, so does the tokenized prompt
// count that body carries. A response no parser reads, such as one on a passthrough route,
// reports neither usage nor events: its observed size stands in for the output and the request
// size for the prompt, unless it is an error response, whose body is not output. A nil response
// charges no tokens.
//
// The tokenized count is read from the body rather than declared as a data dependency: the token
// producer runs after flow control, so a flow-control policy cannot declare it. The body carries
// the count at end of stream when a token producer ran.
func (r *Response) ChargedTokens(body *fwkrequest.InferenceRequestBody, requestSizeBytes int) (promptTokens, completionTokens int) {
	if r == nil {
		return 0, 0
	}
	promptTokens, completionTokens = max(r.Usage.PromptTokens, 0), max(r.Usage.CompletionTokens, 0)
	if completionTokens == 0 && r.StreamedEvents > 0 {
		completionTokens = r.StreamedEvents
		if promptTokens == 0 && body != nil {
			promptTokens = body.TokenizedRequest.TokenCount()
		}
	} else if promptTokens == 0 && completionTokens == 0 && r.ResponseSizeBytes > 0 && !r.IsErrorResponse() {
		completionTokens = max(r.ResponseSizeBytes/fwkrequest.BytesPerToken, 1)
		if body != nil {
			promptTokens = body.TokenizedRequest.TokenCount()
		}
		if promptTokens == 0 && requestSizeBytes > 0 {
			promptTokens = max(requestSizeBytes/fwkrequest.BytesPerToken, 1)
		}
	}
	return promptTokens, completionTokens
}

// IsErrorResponse reports whether the response headers carry a status other than a 2xx HTTP
// status or an OK gRPC status. A status that is not a number counts as an error.
func (r *Response) IsErrorResponse() bool {
	if r == nil {
		return false
	}
	status := r.Headers[reqcommon.PseudoHeaderStatus]
	if status == "" {
		status = r.Headers[reqcommon.HeaderStatus]
	}
	if status != "" {
		if code, err := strconv.Atoi(status); err != nil || code < 200 || code >= 300 {
			return true
		}
	}
	grpcStatus := r.Headers[grpcframe.HeaderStatus]
	return grpcStatus != "" && grpcStatus != grpcframe.StatusOK
}
