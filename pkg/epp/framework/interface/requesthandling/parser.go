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

	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
)

const (
	RequestParsingExtensionPoint  = "RequestParsing"
	ResponseParsingExtensionPoint = "ResponseParsing"
)

// Parser defines the interface for parsing payload(requests and responses).
type Parser interface {
	fwkplugin.Plugin
	// ParseRequest parses the request body and headers and returns the parsed result.
	// There are three outcomes based on the return values:
	// 1. err != nil: The request is invalid or cannot be parsed. The framework will fail the request early.
	// 2. err == nil and result.SkipResponseProcessing == true: The request is valid but EPP should stop intercepting the stream
	//    after the request phase. The scheduling director will still route the request, but subsequent
	//    response interception phases will be skipped.
	// 3. err == nil and result.SkipResponseProcessing == false: The request is valid and will be processed by the scheduling framework.
	ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*ParseResult, error)

	// ParseResponse parses the response payload.
	// For streaming responses , this method is invoked multiple times (once per chunk),
	// where 'endOfStream' is set to true only for the final chunk.
	// For non-streaming responses, this method is invoked exactly once with the full
	// buffered response body and 'endOfStream' set to true.
	// For a request whose ParseResult set OpaqueResponse, see ParseResult.OpaqueResponse.
	ParseResponse(ctx context.Context, body []byte, headers map[string]string, endofStream bool) (*ParsedResponse, error)

	// Claims returns the paths and protocols claimed by this parser.
	Claims() Claims
}

// RequestFieldError identifies the JSON field path responsible for a parser failure.
// Err preserves the client-facing error message.
type RequestFieldError struct {
	Field string
	Err   error
}

func (e *RequestFieldError) Error() string {
	return e.Err.Error()
}

func (e *RequestFieldError) Unwrap() error {
	return e.Err
}

// ModelNameRewriter is implemented by parsers whose forwarded body can carry a model name.
type ModelNameRewriter interface {
	// RewriteModelName writes model into the payload and returns it. Taking and
	// returning a MarshalablePayload guarantees the result is repackageable.
	RewriteModelName(payload fwkrequest.MarshalablePayload, model string) (fwkrequest.MarshalablePayload, error)
}

// PriorityRewriteContext carries target-specific information a parser may need
// when translating EPP priority semantics into backend wire fields.
type PriorityRewriteContext struct {
	TargetEndpoint *fwkdl.EndpointMetadata
	// RequestPath is the request path without its query string.
	RequestPath string
}

// PriorityRewriter is implemented by parsers whose forwarded body can carry a
// backend-native priority field.
type PriorityRewriter interface {
	// RewritePriority removes any client-supplied priority field and may write the
	// EPP-resolved priority into the payload. Taking and returning a
	// MarshalablePayload guarantees the result is repackageable. The returned bool
	// reports whether the payload was changed, so callers can flag it for
	// repackaging without re-inspecting the body.
	RewritePriority(ctx PriorityRewriteContext, payload fwkrequest.MarshalablePayload, priority int) (fwkrequest.MarshalablePayload, bool, error)
}

// DataParallelRankRewriter is implemented by parsers of a wire format whose
// model server reads the data-parallel rank from the request body rather than
// from the x-data-parallel-rank header.
type DataParallelRankRewriter interface {
	// RewriteDataParallelRank removes any rank field and writes rank, the rank
	// of the endpoint the scheduler picked, into the payload. Taking and
	// returning a MarshalablePayload guarantees the result is repackageable. The
	// returned bool reports whether the payload was changed.
	RewriteDataParallelRank(payload fwkrequest.MarshalablePayload, rank int) (fwkrequest.MarshalablePayload, bool, error)
}

// TransferFieldsDropper is implemented by parsers of a wire format that names
// the peer of a KV or encoder transfer in fields that are not part of a JSON
// payload map.
type TransferFieldsDropper interface {
	// DropTransferFields removes the transfer fields that only a trusted caller
	// may set. Taking and returning a MarshalablePayload guarantees the result
	// is repackageable. Implementations must not mutate payload in place. The
	// returned slice holds the canonical names of the dropped fields, or is
	// empty when payload was unchanged.
	DropTransferFields(payload fwkrequest.MarshalablePayload) (fwkrequest.MarshalablePayload, []string, error)
}

// StreamUsageRequester is implemented by parsers whose API reports token usage
// in a streamed response only when the request asks for it.
type StreamUsageRequester interface {
	// RequestStreamUsage asks the model server to report usage in the streamed
	// response of a request whose client did not ask for it. requestPath is the
	// request path without its query string. Taking and returning a
	// MarshalablePayload guarantees the result is repackageable. The returned
	// bool reports whether the payload was changed; the EPP then removes the
	// usage-only frame the server adds before the response reaches the client.
	RequestStreamUsage(requestPath string, payload fwkrequest.MarshalablePayload) (fwkrequest.MarshalablePayload, bool)
}

// SSEUsageSalvager is implemented by parsers that recover token usage from
// a parser-specific field in an oversized SSE line.
type SSEUsageSalvager interface {
	// SSEUsageSalvage returns the top-level JSON field to scan in place of
	// the default usage field and the decoder for its bounded object value.
	// The decoder returns nil when the object does not report usable counts.
	SSEUsageSalvage() (field string, decode func([]byte) *fwkrequest.Usage)
}

// OversizedGRPCUsageSalvager is implemented by parsers that recover token
// usage from a gRPC message too large to buffer for ParseResponse.
type OversizedGRPCUsageSalvager interface {
	// NewOversizedGRPCUsageScanner returns a scanner for one message payload.
	NewOversizedGRPCUsageScanner() OversizedGRPCUsageScanner
}

// OversizedGRPCUsageScanner reads one gRPC message payload fed in order
// without retaining it.
type OversizedGRPCUsageScanner interface {
	// Feed consumes the next payload bytes. It must not retain data or panic
	// on malformed input.
	Feed(data []byte)
	// Finish returns the StreamedEvents, Usage, and SampleCompletionTokens that
	// ParseResponse would report for the payload, or nil when the payload holds
	// no event or is malformed or incomplete.
	Finish() *ParsedResponse
}

// Claims defines the matching criteria for a parser.
type Claims struct {
	Paths     []string         // path patterns this parser claims (e.g., "chat/completions")
	Protocols []v1.AppProtocol // protocols this parser supports (e.g., "h2c")
}

// ParseResult contains the result of parsing the request.
type ParseResult struct {
	// Body contains the parsed inference request body.
	Body *fwkrequest.InferenceRequestBody
	// JSONValidated reports that the original input bytes passed JSON syntax validation.
	// Parsers accepting unvalidated or non-JSON input must leave it false.
	JSONValidated bool
	// SkipResponseProcessing indicates whether to skip EPP stream interception for this request.
	// When set to true, the request will still go through the scheduling director
	// (allowing routing decisions, profiles, and admission control to run),
	// but the EPP will stop intercepting the stream after the request phase completes
	// (e.g., response headers and body will not be processed).
	//
	// This allows fallback or non-standard requests to be routed using the configured
	// policies without paying the overhead of response-phase interception.
	SkipResponseProcessing bool
	// OpaqueResponse reports that the parser neither reads nor rewrites the response body.
	// The EPP then forwards each response body chunk unchanged as it arrives instead of buffering the body,
	// and calls ParseResponse once, at the end of the response, with an empty body.
	// A response the EPP already streams, such as text/event-stream, is handled as a stream.
	OpaqueResponse bool
	// ObserveBatchPrefill consumes complete SSE lines for one request until every
	// prompt has produced output. A nil observer provides no per-prompt signal.
	ObserveBatchPrefill func([]byte) bool
}

type ParsedResponse struct {
	// Usage is only populate when the raw response has usage.
	Usage *fwkrequest.Usage
	// StreamedEvents is how many stream data events this parse observed, zero for a non-streamed
	// response or a parser that does not count. For servers that stream one content delta per
	// token the count approximates the tokens in the parsed chunk, but protocol events (role
	// deltas, finish reasons, usage-only events, Responses API lifecycle events) inflate it, a
	// server that batches tokens into one event deflates it, and the scan recognizes only the
	// data-field framing (multi-line data fields and keep-alive data lines skew it further).
	StreamedEvents int
	// DisjointInputTokens is set by parsers of protocols that report the uncached,
	// cache-read, and cache-creation input counts separately and may spread them
	// over several stream chunks. Nil when Usage.PromptTokens is complete on its own.
	DisjointInputTokens *DisjointInputTokens
	// SampleCompletionTokens is set by parsers of protocols that stream the samples
	// of one request (sampling_params.n above 1) as separate sequences, each
	// reporting only its own completion count on its final event. It maps the index
	// of every sample that finished in this parse to that count, and the EPP sums the
	// samples across chunks into Usage.CompletionTokens. Nil when no sample finished.
	SampleCompletionTokens map[int]int
	// Completion is the generated text of a non-streamed /v1/completions response with
	// exactly one choice that finished with "stop" or "length". Nil otherwise, including
	// when the response body exceeds the parser's size limit.
	Completion *Completion
}

// DisjointInputTokens holds the input token counts one parse observed, split by
// prompt cache outcome. A zero is a count the parse did not report. The prompt is
// the sum of the three.
type DisjointInputTokens struct {
	Uncached      int
	CacheRead     int
	CacheCreation int
}

// Completion is the text generated for a single-choice completions response.
type Completion struct {
	Text         string
	FinishReason string
}
