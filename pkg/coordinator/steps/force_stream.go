/*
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

package steps

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"strconv"
	"time"
	"unicode/utf8"

	"github.com/dustin/go-humanize"
	"github.com/go-logr/logr"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"

	"github.com/llm-d/llm-d-router/pkg/coordinator/common/httplog"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// defaultForceStreamBufferSize is the budget applied when force_stream is on but
// force_stream_buffer_size is unset. 1GiB of buffered responses is negligible on
// a node that runs GPU inference, so an operator overrides it only to tune.
const defaultForceStreamBufferSize = "1GiB"

// defaultForceStreamMaxRequestBytes caps one forced request's reservation when
// force_stream_max_request_size is unset. 256KiB holds roughly 16k output tokens
// for a single choice, enough for a large reply while keeping one request from
// claiming a large share of the shared budget. It is a fixed size rather than a
// fraction of the budget: the cap bounds a single reply, not a slice of the
// aggregate. Capped to the budget when that is smaller.
const defaultForceStreamMaxRequestBytes int64 = 256 << 10

const (
	// forceStreamBytesPerToken is the per-token byte unit the reservation and the
	// ceiling both derive from, so a response that honors its token limit is never
	// aborted and an upstream that ignores it still trips the ceiling. It bounds the
	// two encodings a token can take. As text it spans a few code points at up to
	// four UTF-8 bytes each, so 16 is an upper bound with margin. As a generate-shape
	// token id it bounds the id's JSON encoding (decimal digits and a separator),
	// which stays under 16 bytes for any realistic vocabulary. Because the
	// reservation uses this same unit, the generate ceiling trips at the token limit
	// regardless of the exact per-id width.
	forceStreamBytesPerToken = 16
	// forceStreamPerChoiceOverheadBytes covers one choice's JSON envelope (its
	// index, finish_reason, and message or text keys) so a request asking for
	// many short completions still reserves enough for their structure.
	forceStreamPerChoiceOverheadBytes = 256
	// forceStreamBaseOverheadBytes covers the top-level envelope shared by every
	// reply: id, model, created, object, and the usage block.
	forceStreamBaseOverheadBytes = 2 << 10
	// forceStreamMaxFrameBytes is the upper bound on one SSE line for the chunk
	// shapes, whose relayed-content ceiling is usually smaller and binds first.
	// Streaming chunks are small (one token delta), so this rejects a single
	// malformed or oversized frame rather than a whole reply.
	forceStreamMaxFrameBytes = 1 << 20
	// forceStreamScanStartBytes is the SSE scanner's initial buffer size; it
	// grows as needed toward the per-request frame cap.
	forceStreamScanStartBytes = 64 << 10
	// forceStreamFrameBytes is the content an incremental reply accumulates
	// before it sends it, and the content such a reply reserves (see
	// frameReservation). It is not the scanner's wire-line cap: that follows the
	// relayed-content ceiling (see scanForcedResponse), so an incremental reply
	// accepts every line buffered delivery accepts. The tests pin byte identity
	// between the deliveries, not any wire framing.
	forceStreamFrameBytes = 16 << 10
	// forceStreamFrameScanStartBytes is the initial scanner buffer of an
	// incremental reply that holds one frame, so a reply whose chunks stay small
	// allocates no more than a chunk needs; the buffer grows toward the frame cap
	// only for a larger frame.
	forceStreamFrameScanStartBytes = 4 << 10
)

// errForceStreamCeiling marks a forced request aborted because its buffered
// response exceeded the bytes reserved for it, usually a per-token byte estimate
// that came up short rather than a pod ignoring the limit. Nothing was written to
// the client, so the decode step falls back to the pass-through (recording
// error_ceiling) rather than failing a conforming reply.
var errForceStreamCeiling = errors.New("force-stream: buffered response exceeded its reserved budget")

// errForceStreamOversize marks a Responses forced reply whose terminal frame did
// not fit even the reservation plus the request body size, the allowance that
// covers the generated text plus the request fields (tools, instructions, schema,
// metadata) a terminal frame echoes. A frame past that carries bytes neither
// accounts for, a coordinator estimate miss rather than a pod fault. Nothing has
// reached the client, so the decode step falls back to the pass-through rather
// than failing a reply the pod returned intact.
var errForceStreamOversize = errors.New("force-stream: responses reply exceeded its reserved budget; falling back to pass-through")

// errForceStreamUnreadable marks a forced request whose upstream returned 200 but
// a stream the coordinator could not parse or read before any bytes reached the
// client. The non-forced pass-through may serve it from a different pod code path,
// so the decode step falls back to it rather than failing. The underlying parse or
// read error is logged where this is returned, so the fallback stays diagnosable.
var errForceStreamUnreadable = errors.New("force-stream: upstream stream unreadable; falling back to pass-through")

// errForceStreamTruncated marks a forced stream that ended with a clean EOF before
// any terminal marker: no data: [DONE] line and no shape terminal (a Responses
// terminal event or a finish_reason on every choice). The reassembly would look complete
// but omit the cut-off tail, so the request falls back to the pass-through rather
// than return a truncated reply as a 200. It is handled like errForceStreamUnreadable.
var errForceStreamTruncated = errors.New("force-stream: upstream stream ended before a terminal marker")

// errForceStreamLossyFrame marks a stream that carried data the reassembler does
// not fold: a chat delta field beyond role and content (reasoning, tool_calls,
// refusal), a choice or frame field outside the folded set (token_ids returned
// alongside text, routed_experts, prompt_token_ids), a non-text Messages block, or
// a choice index past the declared n. forceStreamLossy diverts a request that
// declares such a feature up front, but a server-side default (a reasoning parser,
// routed experts) emits these with no request-side signal. Detecting it on the
// frame falls back to the pass-through, which preserves the data, rather than
// dropping it from a forced reply. Nothing has reached the client, so it is
// handled like errForceStreamUnreadable.
var errForceStreamLossyFrame = errors.New("force-stream: stream carried data the reassembler drops; falling back to pass-through")

// errForceStreamAborted marks an incremental reply that failed after it began
// reaching the client (see finishCommitted). The 200 and part of the body are on
// the wire, so the step records its own outcome and then calls abortCommitted.
var errForceStreamAborted = errors.New("force-stream: reply failed after it began reaching the client")

// errForceStreamEncode marks a reply that could not be encoded. Nothing has
// reached the client, so the server answers a 502, as it does for a buffered
// reply that fails to encode.
var errForceStreamEncode = errors.New("force-stream: encode reply")

// errForceStreamUpstreamRead marks a failure to read the upstream stream, and
// errForceStreamClientWrite a failure to send a reply piece to the client: the
// two faults a client that left mid-reply can cause, which finishCommitted
// classifies as a cancellation when the context ended.
var (
	errForceStreamUpstreamRead = errors.New("force-stream: read upstream")
	errForceStreamClientWrite  = errors.New("force-stream: write reply")
)

// abortCommitted aborts the connection when err is errForceStreamAborted, as
// the decode pass-through does when its body copy fails, so the client sees the
// body cut off and can tell the reply is incomplete.
func abortCommitted(err error) {
	if errors.Is(err, errForceStreamAborted) {
		panic(http.ErrAbortHandler)
	}
}

// forceStreamUpstreamError marks a forced stream that carried an error frame.
// The pod has answered the request, so the decode step forwards payload, the
// frame as streamed, with status and does not fall back: a re-send would repeat
// the request to the pod that just failed it, possibly for being overloaded.
// payload is not re-enveloped, so the client gets the frame's own shape: the
// OpenAI error envelope for chat, text, and generate, a type "error" event for
// Responses and Messages.
type forceStreamUpstreamError struct {
	status  int
	payload []byte
}

func (e *forceStreamUpstreamError) Error() string {
	return fmt.Sprintf("force-stream: upstream streamed an error (HTTP %d)", e.status)
}

// EnableForceStream turns on force-streaming for every step in steps that
// supports it (decode and conditional-decode), sharing one budget built from the
// pipeline's force_stream_buffer_size and force_stream_max_request_size and the
// delivery force_stream_delivery names. An empty value takes its default. A
// value that fails validation is an error, so a mistyped setting fails config
// load; with no steps it only validates the settings.
func EnableForceStream(steps []pipeline.Step, bufferSize, maxRequestSize, delivery string) error {
	budget, err := parseForceStreamBudget(bufferSize, maxRequestSize)
	if err != nil {
		return err
	}
	mode, err := parseForceStreamDelivery(delivery)
	if err != nil {
		return err
	}
	for _, step := range steps {
		if fs, ok := step.(forceStreamer); ok {
			fs.enableForceStream(budget, mode)
		}
	}
	return nil
}

// forceStreamer is a step that can force-stream, given the shared budget and
// the delivery.
type forceStreamer interface {
	enableForceStream(*forceStreamBudget, forceStreamDelivery)
}

// forceStreamDelivery is how a forced reply reaches the client (see
// ParamForceStreamDelivery).
type forceStreamDelivery string

const (
	forceStreamDeliveryBuffered    forceStreamDelivery = "buffered"
	forceStreamDeliveryIncremental forceStreamDelivery = "incremental"
)

// parseForceStreamDelivery reads force_stream_delivery, applying buffered when
// it is unset.
func parseForceStreamDelivery(s string) (forceStreamDelivery, error) {
	switch d := forceStreamDelivery(s); d {
	case "":
		return forceStreamDeliveryBuffered, nil
	case forceStreamDeliveryBuffered, forceStreamDeliveryIncremental:
		return d, nil
	default:
		return "", fmt.Errorf("%s: must be %q or %q, got %q", ParamForceStreamDelivery, forceStreamDeliveryBuffered, forceStreamDeliveryIncremental, s)
	}
}

// rejectForceStreamParams returns an error if params sets a force-stream key.
// They are pipeline settings, so a step-level value would otherwise be ignored
// and the step would not force-stream.
func rejectForceStreamParams(step string, params map[string]any) error {
	for _, key := range []string{ParamForceStream, ParamForceStreamBufferSize, ParamForceStreamMaxRequestSize, ParamForceStreamDelivery} {
		if _, ok := params[key]; ok {
			return fmt.Errorf("%s: %s is not a step parameter; set pipeline.%s", step, key, key)
		}
	}
	return nil
}

// parseForceStreamBudget reads force_stream_buffer_size into a byte budget,
// applying defaultForceStreamBufferSize when the operator leaves it unset. The
// value is a human-readable size ("512MiB", "1GiB"); a string that fails to
// parse, is zero, or exceeds int64 is a configuration error rather than a silent
// fallback, so a mistyped budget fails config load instead of running a default.
func parseForceStreamBudget(sizeStr, perRequestStr string) (*forceStreamBudget, error) {
	if sizeStr == "" {
		sizeStr = defaultForceStreamBufferSize
	}
	size, err := humanize.ParseBytes(sizeStr)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", ParamForceStreamBufferSize, err)
	}
	if size == 0 {
		return nil, fmt.Errorf("%s: must be greater than zero", ParamForceStreamBufferSize)
	}
	if size > math.MaxInt64 {
		return nil, fmt.Errorf("%s: %q exceeds the maximum budget", ParamForceStreamBufferSize, sizeStr)
	}
	budgetMax := int64(size)
	if budgetMax <= forceStreamBaseOverheadBytes {
		return nil, fmt.Errorf("%s: %q does not exceed the %d-byte reply-envelope overhead, so no request could buffer output", ParamForceStreamBufferSize, sizeStr, forceStreamBaseOverheadBytes)
	}

	perRequest, err := parseForceStreamPerRequest(perRequestStr, budgetMax)
	if err != nil {
		return nil, err
	}
	return newForceStreamBudget(budgetMax, perRequest), nil
}

// parseForceStreamPerRequest reads force_stream_max_request_size into the
// per-request reservation cap. Unset defaults to defaultForceStreamMaxRequestBytes
// (capped to the shared budget when that is smaller), so one request cannot claim
// a large share of the budget without the operator opting in. An explicit value
// must leave room for output above the reply envelope and must not exceed the
// shared budget: a cap at or below the envelope overhead would force-stream
// nothing, and one above the budget could never bind, so either fails config load
// rather than silently degrading.
func parseForceStreamPerRequest(sizeStr string, budgetMax int64) (int64, error) {
	if sizeStr == "" {
		if budgetMax < defaultForceStreamMaxRequestBytes {
			return budgetMax, nil
		}
		return defaultForceStreamMaxRequestBytes, nil
	}
	size, err := humanize.ParseBytes(sizeStr)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", ParamForceStreamMaxRequestSize, err)
	}
	if size == 0 {
		return 0, fmt.Errorf("%s: must be greater than zero", ParamForceStreamMaxRequestSize)
	}
	if size > math.MaxInt64 {
		return 0, fmt.Errorf("%s: %q exceeds the maximum budget", ParamForceStreamMaxRequestSize, sizeStr)
	}
	perRequest := int64(size)
	if perRequest > budgetMax {
		return 0, fmt.Errorf("%s: %q exceeds %s", ParamForceStreamMaxRequestSize, sizeStr, ParamForceStreamBufferSize)
	}
	if perRequest <= forceStreamBaseOverheadBytes {
		return 0, fmt.Errorf("%s: %q does not exceed the %d-byte reply-envelope overhead, so no output could be buffered", ParamForceStreamMaxRequestSize, sizeStr, forceStreamBaseOverheadBytes)
	}
	return perRequest, nil
}

// estimateReservation sizes the buffer one forced request may hold and reports
// whether force-streaming it is safe. A request with no declared output token
// limit reserves the whole per-request cap: most chat clients send none, so
// refusing them would leave the common case unforced, and the cap bounds the
// reservation either way. ok is false when the estimate exceeds the per-request
// cap, so one request never claims more than its share of the shared budget: a
// declared limit's n completions, or with no limit an n whose per-choice envelopes
// alone would not fit. The estimate covers the generated reply only; a Responses
// request adds its echoed body on top (see responsesEchoBytes). The estimate reserves n completions, each tokenLimit
// tokens, plus the reply envelope; over-reserving only sends more requests to the
// pass-through, never past the budget.
func (b *forceStreamBudget) estimateReservation(reqCtx *pipeline.RequestContext) (int64, bool) {
	apiType := reqcommon.DetectAPIType(reqCtx.OriginalPath)
	tokenLimit, ok := reqcommon.OutputTokenLimit(reqCtx.Body, apiType)
	return b.reservationFor(int64(reqcommon.OutputChoiceCount(reqCtx.Body, apiType)), int64(tokenLimit), ok)
}

// estimateVLLMReservation is estimateReservation for a vLLM gRPC request, whose
// stopping.max_new_tokens and sampling.num_sequences stand in for the token limit
// and n. Each token is charged two units: the merge counts frame payloads, and a
// stream of one token per frame repeats up to 15 bytes of protobuf framing, index,
// num_tokens and a varint token id next to the token's text.
func (b *forceStreamBudget) estimateVLLMReservation(req *vllmwire.Request) (int64, bool) {
	n := int64(1)
	if seqs, ok := req.NumSequences(); ok && seqs > 0 {
		n = int64(seqs)
	}
	tokenLimit, ok := req.MaxNewTokens()
	// proto3 max_new_tokens 0 means the server default, not a zero limit.
	return b.reservationFor(n, 2*int64(tokenLimit), ok && tokenLimit > 0)
}

func (b *forceStreamBudget) reservationFor(n, tokenLimit int64, hasLimit bool) (int64, bool) {
	maxBytes := b.perRequestMax
	// parseForceStreamPerRequest rejects a cap at or below the envelope overhead,
	// so contentBudget is always positive once the budget is built.
	contentBudget := maxBytes - forceStreamBaseOverheadBytes

	if !hasLimit {
		// No declared limit, so reserve the whole per-request budget and let the
		// ceiling abort a reply that runs past it. The choice count is still
		// guarded: each choice the reassembler keeps is charged its envelope
		// overhead, so an n the cap cannot hold at that rate is refused.
		if n > contentBudget/forceStreamPerChoiceOverheadBytes {
			return 0, false
		}
		return maxBytes, true
	}

	// Each guard below both enforces the budget ceiling and keeps the following
	// multiplication inside int64: a client-supplied tokenLimit or n large
	// enough to overflow first exceeds contentBudget here and returns false.
	if tokenLimit > (contentBudget-forceStreamPerChoiceOverheadBytes)/forceStreamBytesPerToken {
		return 0, false
	}
	perChoice := tokenLimit*forceStreamBytesPerToken + forceStreamPerChoiceOverheadBytes
	if n > contentBudget/perChoice {
		return 0, false
	}
	return n*perChoice + forceStreamBaseOverheadBytes, true
}

// holdsOneFrame reports whether an incremental reply of shape with n choices
// sends all its content as it folds, holding at most one frame
// (forceStreamFrameBytes) of it: a single-choice chat, text, or generate reply,
// and a Messages reply. With several choices the choices after the first are
// held until the stream ends, and a Responses reply arrives whole in its
// terminal frame, so those reserve the buffered estimate.
func holdsOneFrame(shape sseShape, n int) bool {
	switch shape {
	case sseShapeMessages:
		return true
	case sseShapeChat, sseShapeText, sseShapeGenerate:
		return n <= 1
	default:
		return false
	}
}

// frameReservation is what an incremental reply that holds one frame reserves:
// the content it accumulates before sending, up to forceStreamFrameBytes, and the
// fold state kept beside it (the reply envelope and usage block, and the streamed
// choice's overhead). The reply never holds more than a buffered one would, so a
// smaller buffered estimate is reserved instead, and the per-request cap bounds
// it like any reservation. The reservation is not the scanner's line cap or the
// relayed-content ceiling: both follow the buffered estimate (see
// scanForcedResponse and tryForceStream), which is why an incremental reply
// accepts the same upstream lines buffered delivery does.
func (b *forceStreamBudget) frameReservation(estimate int64, estimated bool) int64 {
	hold := int64(forceStreamFrameBytes + forceStreamBaseOverheadBytes + forceStreamPerChoiceOverheadBytes)
	if estimated && estimate < hold {
		hold = estimate
	}
	return min(hold, b.perRequestMax)
}

// responsesEchoBytes is the share of a forced request's reservation set aside for
// the request fields the Responses terminal frame echoes back (tools,
// instructions, schema): the forced body's size for the Responses shape, zero for
// the others. It is reserved from the shared budget but not bounded by the
// per-request cap, which caps the generated part only, so a large tool list does
// not on its own keep a request from being force-streamed.
func responsesEchoBytes(shape sseShape, bodyLen int64) int64 {
	if shape != sseShapeResponses {
		return 0
	}
	return bodyLen
}

// forceStreamLeg is what differs between the steps that force-stream: the step
// name their errors and metrics carry, the upstream label of the call, headers
// added to the forced request, and onResponse, which inspects the response
// headers before anything is read (conditional-decode reads its probe outcome
// there). An onResponse error is returned as is, with nothing written.
type forceStreamLeg struct {
	step       string
	upstream   string
	headers    map[string]string
	onResponse func(*http.Response) error
	// headerTimeout bounds the wait for the response headers. Zero leaves it to
	// gateway.timeout.
	headerTimeout time.Duration
}

// tryForceStream force-streams reqCtx's request with body, the step's prepared
// request body, if it can. Its result is a decline or fallback outcome, so the
// caller sends body through its pass-through and records result when that
// counts; sent reports whether the forced request was sent. An empty result
// means the forced attempt is done: err is nil once the forced reply is
// written, and otherwise the onResponse error or the error to return; for
// errForceStreamAborted the caller records its own outcome and then calls
// abortCommitted. The terminal outcomes (forced, error_upstream,
// error_transport, error_after_commit) are recorded here.
func tryForceStream(ctx context.Context, logger logr.Logger, gwClient *gateway.Client, budget *forceStreamBudget, delivery forceStreamDelivery,
	leg forceStreamLeg, reqCtx *pipeline.RequestContext, body map[string]any, shape sseShape, parity *parityCheck) (result string, sent bool, err error) {
	if forceStreamLossy(shape, body) {
		return coordmetrics.ForceStreamResultFallbackUnsupported, false, nil
	}
	generated, ok := budget.estimateReservation(reqCtx)
	// ceiling bounds the content a reply has relayed, held or already sent:
	// incremental delivery releases what it sends, so a held-bytes check alone
	// would let a stream of small frames relay without bound. The buffered
	// estimate is that bound. A declared estimate past the per-request cap,
	// which buffered delivery refuses as fallback_unbounded, is instead bounded
	// by the cap: an incremental reply holds one frame rather than the body, so
	// it can serve within the cap.
	ceiling := generated
	if !ok {
		ceiling = budget.perRequestMax
	}
	// incremental is decided once here, so the reservation and the delivery
	// cannot disagree (see holdsOneFrame).
	incremental := delivery == forceStreamDeliveryIncremental
	if incremental {
		n := reqcommon.OutputChoiceCount(reqCtx.Body, reqcommon.DetectAPIType(reqCtx.OriginalPath))
		if incremental = holdsOneFrame(shape, n); incremental {
			// The reply sends its first content as it folds and a frame at a time after
			// that, so it holds at most one frame of content whatever its token limit.
			generated, ok = budget.frameReservation(generated, ok), true
		}
	}
	if !ok {
		return coordmetrics.ForceStreamResultFallbackUnbounded, false, nil
	}
	// The forced body is built before the reservation because the Responses
	// reservation includes its size (see responsesEchoBytes).
	bodySegments, err := reqcommon.MarshalRequestBodySegments(forceStreamBody(body, shape))
	if err != nil {
		return "", false, fmt.Errorf("%s: force-stream marshal: %w", leg.step, err)
	}
	bodyLen := reqcommon.SegmentsLen(bodySegments)
	reserved := generated + responsesEchoBytes(shape, bodyLen)
	if !budget.tryReserve(leg.step, reserved) {
		return coordmetrics.ForceStreamResultFallbackBudget, false, nil
	}
	sizes := forceStreamSizes{bodyLen: bodyLen, reserved: reserved, ceiling: ceiling}
	err = executeForceStream(ctx, logger, gwClient, budget, incremental, sizes, leg, reqCtx, shape, bodySegments, parity)
	if fallback, isFallback := forceStreamFallbackResult(err); isFallback {
		// The attempt failed with nothing written to the client, so the caller's
		// pass-through re-sends the request and the pod may run it twice.
		return fallback, true, nil
	}
	return "", true, err
}

// forceStreamFallbackResult classifies a force-stream error as fallback-eligible,
// returning the outcome label to record when the request takes the pass-through. It
// leaves the client uncommitted, so the caller may fall back; nil (a forced
// success) and every other error are not fallbacks, so ok is false and the caller
// returns them directly.
func forceStreamFallbackResult(err error) (result string, ok bool) {
	switch {
	case errors.Is(err, errForceStreamAborted):
		// The reply is on the wire, so it cannot fall back, whatever fault ended
		// it; errForceStreamAborted wraps that fault, which may be a fallback
		// sentinel.
		return "", false
	case errors.Is(err, errForceStreamOversize):
		return coordmetrics.ForceStreamResultFallbackOversize, true
	case errors.Is(err, errForceStreamUnreadable):
		return coordmetrics.ForceStreamResultFallbackUnreadable, true
	case errors.Is(err, errForceStreamLossyFrame):
		// Its own label: unlike fallback_unsupported, which declines before any
		// upstream call, the pod already ran one attempt, and a non-replay-safe
		// handoff makes the fallback recompute the prompt.
		return coordmetrics.ForceStreamResultFallbackLossyFrame, true
	case errors.Is(err, errForceStreamCeiling):
		// A ceiling abort falls back like the others; it keeps the error_ceiling
		// label so the byte-estimate shortfall stays visible for alerting.
		return coordmetrics.ForceStreamResultErrorCeiling, true
	default:
		return "", false
	}
}

// forceStreamSizes are the byte bounds one forced attempt works within, named so
// a call site cannot transpose them: bodyLen is the request body's length, for
// the Responses echo allowance; reserved is released when the attempt ends; and
// ceiling bounds the content the reply relays, held or already sent, and so the
// scanner's frame cap.
type forceStreamSizes struct {
	bodyLen  int64
	reserved int64
	ceiling  int64
}

// executeForceStream sends the forced body upstream, reassembles the streamed
// frames into one non-streaming reply, and writes that reply to the client. It
// releases sizes.reserved, the whole reservation, on every exit; sizes.ceiling
// bounds the content the reply relays and sizes the scanner's frame cap.
//
// Buffered delivery writes nothing until the whole response is folded.
// Incremental delivery sends the reply in pieces as it folds, committing the
// response with the first piece (see incrementalReply); until then it takes the
// same path, and a fault after it is handled by finishCommitted. So every error
// before the reply is written leaves the client uncommitted. A transport failure
// returns an unwritten error and the server answers a clean 5xx; an upstream
// 4xx/5xx, or an error frame streamed after the 200, is forwarded and reported
// with UpstreamStreamedError so the server does not overwrite it. The fallback
// sentinels (ceiling, oversize, lossy-frame, unreadable, truncated) instead
// return so the step runs its pass-through, which can still serve the request or
// preserve a field the fold would drop. A reply that fails to reach the client is
// a failure, not a forced success (see writeForcedResponse).
func executeForceStream(ctx context.Context, logger logr.Logger, gwClient *gateway.Client, budget *forceStreamBudget, incremental bool,
	sizes forceStreamSizes, leg forceStreamLeg, reqCtx *pipeline.RequestContext, shape sseShape, bodySegments [][]byte, parity *parityCheck) error {
	defer budget.release(leg.step, sizes.reserved)

	headers := forceStreamHeaders(reqCtx)
	for k, v := range leg.headers {
		headers[k] = v
	}

	logger.V(logutil.DEFAULT).Info("force-streaming request", "path", reqCtx.OriginalPath, "reservedBytes", sizes.reserved)
	if v := logger.V(logutil.DEBUG); v.Enabled() {
		v.Info("force-stream request body", "method", "POST", "path", reqCtx.OriginalPath, "bodyLen", sizes.bodyLen, "headers", httplog.RedactedHeaders(headers))
	}

	postCtx := ctx
	var sseObs *usage.SSEResponseObserver
	if gwClient.IsInProcess() {
		sseObs = usage.NewSSEResponseObserver()
		postCtx = usage.WithSSEResponseObserver(postCtx, sseObs)
	}
	call := coordmetrics.StartUpstreamCall(leg.upstream)
	resp, err := reqcommon.SendWithHeaderTimeout(postCtx, leg.headerTimeout, errDecodeHeaderTimeout, func(ctx context.Context) (*http.Response, error) {
		return gwClient.PostStreaming(ctx, reqCtx.OriginalPath, bodySegments, headers)
	})
	call.Done(ctx)
	if err != nil {
		// A round trip that failed because the client left is a cancellation, so
		// it records no outcome.
		if ctxErr := ctx.Err(); ctxErr != nil {
			logger.V(logutil.VERBOSE).Info("force-stream: client cancelled", "error", err)
			return fmt.Errorf("%s: %w", leg.step, ctxErr)
		}
		// The attempt that ends the request records the outcome.
		if rerun := rerunOnCallFailure(ctx, gwClient, leg.step, reqCtx, err); rerun != nil {
			return rerun
		}
		// No response headers arrived, so nothing is on the wire; an unwritten
		// error lets the server answer a clean 502. The status-less UpstreamError
		// classifies it upstream_transport, as the pass-through's failure is.
		coordmetrics.IncForceStreamTotal(reqCtx.Model, leg.step, coordmetrics.ForceStreamResultErrorTransport)
		return fmt.Errorf("force-stream request: %w: %w", &pipeline.UpstreamError{Step: leg.step}, err)
	}
	defer resp.Body.Close()

	if leg.onResponse != nil {
		if err := leg.onResponse(resp); err != nil {
			return err
		}
	}
	if resp.StatusCode >= http.StatusBadRequest {
		respBody, readErr := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodySize))
		// A 5xx whose body read fails before any byte is a transport failure, as
		// it is on the pass-through (see gateway.CheckServerErrorBody).
		if resp.StatusCode >= http.StatusInternalServerError && len(respBody) == 0 && readErr != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				logger.V(logutil.VERBOSE).Info("force-stream: client cancelled", "error", readErr)
				return fmt.Errorf("%s: %w", leg.step, ctxErr)
			}
			coordmetrics.IncForceStreamTotal(reqCtx.Model, leg.step, coordmetrics.ForceStreamResultErrorTransport)
			return fmt.Errorf("force-stream response body: %w: %w", &pipeline.UpstreamError{Step: leg.step}, readErr)
		}
		coordmetrics.IncForceStreamTotal(reqCtx.Model, leg.step, coordmetrics.ForceStreamResultErrorUpstream)
		return forwardUpstreamError(logger, leg.step, reqCtx, resp, respBody)
	}

	n := reqcommon.OutputChoiceCount(reqCtx.Body, reqcommon.DetectAPIType(reqCtx.OriginalPath))
	reassembler := newSSEReassembler(shape, n)
	upstreamHeader := resp.Header
	var reply *incrementalReply
	var onFrame func() error
	// The caller decided incremental: only a reply that holds one frame is
	// delivered incrementally, since with several choices the later ones are
	// held until the stream ends and an early send would commit the response
	// without lowering the reservation.
	if incremental {
		reply = newIncrementalReply(reqCtx.ResponseWriter, upstreamHeader, reassembler)
		onFrame = reply.flush
	}
	err = scanForcedResponse(resp.Body, reassembler, sizes, onFrame, sseObs)
	// A scan that stops before the end of the stream leaves frames unrecorded
	// in sseObs. A truncated stream was read to its end.
	if err != nil && !errors.Is(err, errForceStreamTruncated) {
		sseObs.MarkAborted()
	}
	// Closing before the reply is encoded and written ends the upstream call,
	// and with it the in-process EPP request, when the scan ends.
	_ = resp.Body.Close()
	if reply != nil && reply.committed {
		return finishCommitted(ctx, logger, leg.step, reqCtx, parity, reply, err)
	}
	if err != nil {
		var upstreamErr *forceStreamUpstreamError
		switch {
		case errors.As(err, &upstreamErr):
			coordmetrics.IncForceStreamTotal(reqCtx.Model, leg.step, coordmetrics.ForceStreamResultErrorUpstream)
			copyUpstreamHeaders(reqCtx.ResponseWriter.Header(), upstreamHeader)
			return writeUpstreamError(leg.step, reqCtx, upstreamErr.status, reqcommon.ContentTypeJSON, upstreamErr.payload)
		case errors.Is(err, errForceStreamCeiling):
			// The step records error_ceiling and runs its pass-through. A buffered
			// reply past its reservation usually means the per-token byte estimate
			// came up short, not that the pod ignored the limit, so falling back
			// serves the reply rather than failing a conforming request; nothing
			// reached the client, so the fallback is available here as it is for
			// oversize.
		case errors.Is(err, errForceStreamOversize):
			// The step records fallback_oversize and runs its pass-through.
		case errors.Is(err, errForceStreamLossyFrame):
			// The step records fallback_lossy_frame and runs its pass-through, which
			// preserves the field the fold would drop.
		case errors.Is(err, errForceStreamEncode):
			// Returned as is, so the server answers a clean 502.
		default:
			// A request whose context already ended (client disconnected, or a
			// client-set deadline expired) is a routine lifecycle event, not a backend
			// fault: the read failure it surfaces is logged quietly (matching the
			// pass-through's ErrorHandler) and returned as the cancellation, so it is
			// neither counted fallback_unreadable nor re-sent.
			if ctxErr := ctx.Err(); ctxErr != nil {
				logger.V(logutil.VERBOSE).Info("force-stream: client cancelled", "error", ctxErr)
				return fmt.Errorf("%s: %w", leg.step, ctxErr)
			}
			// The upstream returned 200 but no complete reply reached the client: an
			// unreadable stream (bad JSON, interrupted read) or one cut off before a
			// terminal marker. Log the detail; the step records fallback_unreadable
			// and runs its pass-through.
			logger.Error(err, "force-stream fell back: incomplete upstream stream")
			return errForceStreamUnreadable
		}
		return fmt.Errorf("%s: %w", leg.step, err)
	}

	applyForcedUsage(reqCtx, parity, reassembler.usageBlock())
	copyUpstreamHeaders(reqCtx.ResponseWriter.Header(), upstreamHeader)
	return writeForcedResponse(ctx, logger, leg.step, reqCtx, reply, reassembler)
}

// thinkingTypeDisabled is the Anthropic Messages thinking.type that turns
// thinking off; enabled and adaptive both let the model emit thinking blocks.
const thinkingTypeDisabled = "disabled"

// forceStreamLossy reports whether a request should not be force-streamed: its
// reply would carry fields the reassembler does not fold, or the forced streaming
// request would not be served as the client's request is. The chat and text
// shapes fold only generated text, so a request that may produce tool calls,
// function calls, logprobs, returned token ids, or chat reasoning content takes
// the pass-through to keep them, as does one with prompt_logprobs or beam search. The Messages shape folds
// only text content blocks, so a request declaring tools or turning thinking on
// takes the pass-through to keep its tool_use or thinking blocks (a server-side
// block the request does not declare is caught on the frame instead). The generate
// shape folds only token ids and finish reasons, so it is lossy when
// sampling_params requests logprobs or prompt_logprobs. The responses shape emits
// the upstream object verbatim, keeping those fields, so it is not lossy.
func forceStreamLossy(shape sseShape, body map[string]any) bool {
	if shape == sseShapeMessages {
		if tools, ok := reqcommon.FieldValue(body, reqcommon.FieldTools); ok {
			if arr, ok := tools.([]any); ok && len(arr) > 0 {
				return true
			}
		}
		if thinking, ok := reqcommon.FieldValue(body, reqcommon.FieldThinking); ok {
			if cfg, ok := thinking.(map[string]any); ok && cfg[reqcommon.FieldType] != thinkingTypeDisabled {
				return true
			}
		}
		return false
	}
	if shape == sseShapeGenerate {
		// The generate fold keeps only token ids and finish reasons, so a
		// sampling_params asking for logprobs, prompt_logprobs or
		// prompt_logprob_token_ids takes the pass-through to keep them; vLLM
		// also rejects prompt_logprob_token_ids with stream=true. vLLM leaves both unset (null) by default;
		// any value, including 0, requests at least the chosen token's logprob,
		// and -1 requests the whole vocabulary.
		if sp, ok := body[reqcommon.FieldSamplingParams].(map[string]any); ok {
			for _, field := range []string{reqcommon.FieldLogprobs, reqcommon.FieldPromptLogprobs, reqcommon.FieldPromptLogprobTokenIDs} {
				if _, set := reqcommon.FieldValue(sp, field); set {
					return true
				}
			}
		}
		// The top-level return_token_ids adds the prompt's token ids and
		// multimodal placeholders to the reply, which the fold does not keep.
		return boolField(body, reqcommon.FieldReturnTokenIDs)
	}
	if shape != sseShapeChat && shape != sseShapeText {
		return false
	}
	// prompt_logprobs and use_beam_search take the pass-through. With stream=true,
	// vLLM rejects prompt_logprobs above 0 (or -1) on chat and completions, and
	// beam search on completions, so the forced request would fail with an error
	// about a stream the client never asked for. A stream also carries no prompt
	// logprobs, so even an accepted value would be dropped; and the fold
	// reassembles a beam-search reply as if it were sampled, so chat beam search,
	// which vLLM does stream, is excluded too.
	if _, ok := reqcommon.FieldValue(body, reqcommon.FieldPromptLogprobs); ok {
		return true
	}
	if boolField(body, reqcommon.FieldUseBeamSearch) {
		return true
	}
	// return_token_ids adds token ids to every choice and the prompt's token ids to
	// the reply, and chat's return_prompt_text adds the rendered prompt; the fold
	// keeps neither.
	if boolField(body, reqcommon.FieldReturnTokenIDs) || (shape == sseShapeChat && boolField(body, reqcommon.FieldReturnPromptText)) {
		return true
	}
	// Resolve each field through reqcommon.FieldValue, not a bare type assertion:
	// the coordinator decodes only an allow-list of request fields and leaves the
	// rest (tools, logprobs, reasoning) as json.RawMessage, which an assertion would
	// miss, defeating the gate.
	if tools, ok := reqcommon.FieldValue(body, reqcommon.FieldTools); ok {
		if arr, ok := tools.([]any); ok && len(arr) > 0 {
			return true
		}
	}
	if fns, ok := reqcommon.FieldValue(body, reqcommon.FieldFunctions); ok {
		if arr, ok := fns.([]any); ok && len(arr) > 0 {
			return true
		}
	}
	if lp, ok := reqcommon.FieldValue(body, reqcommon.FieldLogprobs); ok {
		switch v := lp.(type) {
		case bool:
			if v {
				return true
			}
		case float64, int:
			// On the legacy Completions API logprobs is a count, and the field's
			// presence (including the value 0) requests the sampled token's logprob.
			return true
		}
	}
	// vLLM emits chat reasoning as delta.reasoning, folded into
	// message.reasoning, which the reassembler drops. The mode is
	// activated by chat_template_kwargs.enable_thinking (or a boolean thinking,
	// for the DeepSeek V3.1 and Granite 3.2 templates) or by reasoning_effort,
	// so a chat request carrying either keeps its reasoning via the pass-through.
	if shape == sseShapeChat {
		if kw, ok := reqcommon.FieldValue(body, reqcommon.FieldChatTemplateKwargs); ok {
			if kwargs, ok := kw.(map[string]any); ok {
				for _, field := range []string{reqcommon.FieldEnableThinking, reqcommon.FieldChatTemplateThinking} {
					if thinking, ok := kwargs[field].(bool); ok && thinking {
						return true
					}
				}
			}
		}
		if effort, ok := reqcommon.FieldValue(body, reqcommon.FieldReasoningEffort); ok {
			if s, ok := effort.(string); ok && s != "" {
				return true
			}
		}
	}
	return false
}

// boolField reports whether body sets field to true, resolving a json.RawMessage
// value the coordinator left undecoded.
func boolField(body map[string]any, field string) bool {
	v, ok := reqcommon.FieldValue(body, field)
	if !ok {
		return false
	}
	set, ok := v.(bool)
	return ok && set
}

// forceStreamHeaders builds the forced request's forwarding headers,
// matching the pass-through's (see newDecodeProxyRequest), including the peer
// topology the EPP's topology-affinity plugins read on the decode leg.
func forceStreamHeaders(reqCtx *pipeline.RequestContext) map[string]string {
	headers := gatewayHeaders(reqCtx, gateway.PhaseDecode)
	if reqCtx.PeerTopology != "" {
		headers[reqcommon.PeerTopologyHeaderKey] = reqCtx.PeerTopology
	}
	return headers
}

// forceStreamBody clones the prepared decode body, enables streaming, and asks
// the upstream to emit a trailing usage frame. The clone keeps the shared
// reqCtx.Body unmutated.
func forceStreamBody(src map[string]any, shape sseShape) map[string]any {
	body := maps.Clone(src)
	body[reqcommon.FieldStream] = true

	// The chat, text and generate streams report usage only when asked, so request
	// it for them. The client's stream_options is replaced, not merged: vLLM rejects
	// stream_options on a non-streaming request, so a non-streaming client has none
	// to keep. The Responses and Messages streams carry usage on their own events
	// and take no stream_options.
	if shape == sseShapeChat || shape == sseShapeText || shape == sseShapeGenerate {
		body[reqcommon.FieldStreamOptions] = map[string]any{reqcommon.FieldIncludeUsage: true}
	}
	return body
}

// maxFrameBytes caps a single SSE line the scanner will buffer. For the chunk
// shapes (and Messages, which reassembles text incrementally) the cap is the
// relayed-content ceiling, with forceStreamMaxFrameBytes only as a ceiling for the
// rare case it exceeds 1 MiB; under the default per-request cap the ceiling stays
// below 1 MiB and is the binding limit. The Responses shape delivers its whole
// reply in one terminal frame that echoes the request's fields (tools,
// instructions, schema) back, so it is allowed the ceiling plus echoBytes, both
// reserved from the shared budget (see responsesEchoBytes).
// The result is clamped to int so a cap above the platform int width cannot wrap
// negative when it sizes the scanner buffer (reachable only with a multi-GiB
// per-request size on a 32-bit build).
func maxFrameBytes(shape sseShape, ceiling, echoBytes int64) int {
	frameCap := ceiling
	if shape == sseShapeResponses {
		frameCap = ceiling + echoBytes
	} else if frameCap > forceStreamMaxFrameBytes {
		frameCap = forceStreamMaxFrameBytes
	}
	if frameCap > math.MaxInt {
		frameCap = math.MaxInt
	}
	return int(frameCap)
}

// initialScanBuf sizes the scanner's starting buffer so the effective maximum
// frame size is frameCap. bufio caps a token at the larger of its max argument
// and the starting buffer's capacity, so a starting capacity above frameCap would
// let the buffer grow past the ceiling.
func initialScanBuf(frameCap int) int {
	if frameCap < forceStreamScanStartBytes {
		return frameCap
	}
	return forceStreamScanStartBytes
}

// Responses reassembly only needs the event type, text delta and terminal object.
// Other shapes fold fields throughout the frame.
func decodeForcedFrame(shape sseShape, payload []byte) (map[string]any, error) {
	// Raw JSON bypasses encoding/json's replacement of invalid UTF-8.
	if shape != sseShapeResponses || !utf8.Valid(payload) {
		var frame map[string]any
		err := json.Unmarshal(payload, &frame)
		return frame, err
	}

	frame := make(map[string]any)
	var response json.RawMessage
	ok, err := reqcommon.VisitJSONObject(payload, func(key string, raw json.RawMessage, plain bool) error {
		switch key {
		case reqcommon.FieldType, fieldDelta:
			if raw[0] == '"' {
				frame[key] = reqcommon.DecodeValidJSONString(raw, plain)
			} else {
				delete(frame, key)
			}
		case fieldResponse:
			response = raw
		case reqcommon.FieldUsage:
			// The SSE observer also reads usage outside the response object.
			var block any
			if err := json.Unmarshal(raw, &block); err != nil {
				return err
			}
			frame[key] = block
		}
		return nil
	})
	if !ok || err != nil {
		var fallback map[string]any
		err := json.Unmarshal(payload, &fallback)
		return fallback, err
	}
	event, _ := frame[reqcommon.FieldType].(string)
	if !reqcommon.IsResponsesTerminalEvent(event) || len(response) == 0 || response[0] != '{' {
		return frame, nil
	}

	// The scanner reuses payload. Keep the reply's fields raw so echoed
	// schema integers stay exact, decoding only the usage block we may edit.
	obj, err := reqcommon.DecodeRequestBody(bytes.Clone(response), nil)
	if err != nil {
		return nil, err
	}
	if raw, ok := obj[reqcommon.FieldUsage].(json.RawMessage); ok && raw[0] == '{' {
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.UseNumber()
		var usage map[string]any
		if err := dec.Decode(&usage); err != nil {
			return nil, err
		}
		obj[reqcommon.FieldUsage] = usage
	}
	frame[fieldResponse] = obj
	return frame, nil
}

// scanForcedResponse folds the upstream SSE frames into reassembler, enforcing
// the per-request ceiling. A frame that cannot be parsed or a read failure is an
// upstream fault; exceeding the ceiling returns errForceStreamCeiling; an error
// frame returns a forceStreamUpstreamError carrying it. The frame cap follows
// ceiling, the content the reply has relayed, held or sent, not the smaller
// one-frame reservation, so an incremental reply accepts every line buffered
// delivery accepts; echoBytes adds the Responses terminal-frame allowance (see
// maxFrameBytes). onFrame, when set, runs after
// each frame that passes the error, lossy and ceiling checks, so a reply never
// writes a piece from a frame that then falls back: the ceiling is checked first
// and counts relayed content, so a flush could not lower it anyway. onFrame's
// error ends the scan. obs, when set, records each data event, an error
// frame's status, and the usage of each frame before any rewrite.
func scanForcedResponse(r io.Reader, reassembler *sseReassembler, sizes forceStreamSizes, onFrame func() error, obs *usage.SSEResponseObserver) error {
	scanner := bufio.NewScanner(r)
	// The frame cap follows the relayed-content ceiling, not the smaller one-frame
	// reservation: an incremental reply must accept every upstream line buffered
	// delivery accepted, or a coalesced chunk or a batched token-id frame would
	// trip bufio.ErrTooLong and fall back, re-sending the request, or abort on a
	// frame buffered delivery served. The two bounds are equal outside
	// incremental mode.
	frameCap := maxFrameBytes(reassembler.shape, sizes.ceiling, responsesEchoBytes(reassembler.shape, sizes.bodyLen))
	start := initialScanBuf(frameCap)
	if onFrame != nil {
		start = min(start, forceStreamFrameScanStartBytes)
	}
	scanner.Buffer(make([]byte, 0, start), frameCap)
	sawDone := false
	for scanner.Scan() {
		payload, ok := reqcommon.SSEDataPayload(scanner.Bytes())
		if !ok {
			continue
		}
		// A data line carrying only whitespace is no frame, and a parse of it
		// would read as a protocol error rather than a skip.
		payload = bytes.TrimSpace(payload)
		if len(payload) == 0 {
			continue
		}
		if reqcommon.SSEIsDone(payload) {
			sawDone = true
			break
		}
		if obs != nil {
			obs.RecordDataEvent()
		}
		frame, err := decodeForcedFrame(reassembler.shape, payload)
		if err != nil {
			return fmt.Errorf("force-stream: parse frame: %w", err)
		}
		// The chat, text, and generate streams follow an error frame with [DONE],
		// so it is caught here, before the marker could pass the partial reply off
		// as complete.
		if status := reqcommon.SSEPayloadErrorStatus(payload); status != 0 {
			if obs != nil {
				obs.RecordStreamError(status)
			}
			return &forceStreamUpstreamError{status: status, payload: bytes.Clone(payload)}
		}
		if obs != nil {
			observeForcedFrameUsage(obs, frame)
		}
		reassembler.add(frame)
		if reassembler.lossyFrame {
			return errForceStreamLossyFrame
		}
		// The ceiling is charged against relayed content, held or already sent, so
		// an incremental reply cannot relay a stream of unbounded length; for
		// buffered delivery nothing is released, so this is the held-bytes check.
		// It runs before the flush so a frame past the ceiling falls back with
		// nothing written; relayedBytes counts sent content, so flushing first
		// would not lower the total anyway.
		if reassembler.relayedBytes() > sizes.ceiling {
			return errForceStreamCeiling
		}
		if onFrame != nil {
			if err := onFrame(); err != nil {
				return err
			}
		}
	}
	if err := scanner.Err(); err != nil {
		if errors.Is(err, bufio.ErrTooLong) {
			// The Responses terminal frame is allowed the relayed-content ceiling
			// plus the echo reservation, enough for the generated text plus the request
			// fields it echoes. A frame past even that carries bytes the reservation
			// does not account for, so it falls back to the pass-through rather than
			// failing. For the other shapes an oversized frame is anomalous: a
			// ceiling abort.
			if reassembler.shape == sseShapeResponses {
				return errForceStreamOversize
			}
			return errForceStreamCeiling
		}
		return fmt.Errorf("%w: %w", errForceStreamUpstreamRead, err)
	}
	// The reassembly must have a terminal signal, or it would look complete while
	// omitting a cut-off tail. The Responses and Messages shapes close on their own
	// terminal event with no [DONE] line, so a terminal event is required there
	// (terminated() keys on the captured terminal state). The other shapes accept
	// either a finish_reason on every choice or the [DONE] marker. A stream with
	// neither falls back rather than return a truncated reply as a 200.
	if reassembler.shape == sseShapeResponses || reassembler.shape == sseShapeMessages {
		if !reassembler.terminated() {
			return errForceStreamTruncated
		}
	} else if !sawDone && !reassembler.terminated() {
		return errForceStreamTruncated
	}
	return nil
}

// observeForcedFrameUsage records the usage block already decoded in frame
// (top-level usage, response.usage, or message.usage) on obs prior to any
// cached-token rewrite.
func observeForcedFrameUsage(obs *usage.SSEResponseObserver, frame map[string]any) {
	block, wrapper, ok := usage.UsageBlockWithWrapper(frame)
	if !ok {
		return
	}
	eventType, _ := frame[reqcommon.FieldType].(string)
	obs.RecordUsageBlock(block, wrapper, eventType)
}

// writeForcedResponse encodes the reassembled reply and writes it to the client as
// one non-streaming JSON response. An encoding failure returns a plain error
// before any write, so the server answers a clean 502.
func writeForcedResponse(ctx context.Context, logger logr.Logger, step string, reqCtx *pipeline.RequestContext,
	reply *incrementalReply, reassembler *sseReassembler) error {
	payload, err := forcedReplyPayload(step, reply, reassembler)
	if err != nil {
		return err
	}

	w := reqCtx.ResponseWriter
	w.Header().Set(gateway.ContentTypeHeader, reqcommon.ContentTypeJSON)
	w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
	w.WriteHeader(http.StatusOK)
	if _, err = w.Write(payload); err != nil {
		// The status is committed, so nothing else can be written; the client did
		// not receive the reply, so it is a failure, not a forced success. A
		// client that already left is a routine cancellation, logged quietly like
		// the pass-through's.
		if ctxErr := ctx.Err(); ctxErr != nil {
			logger.V(logutil.VERBOSE).Info("force-stream: client left before the reply was written", "error", ctxErr)
			return fmt.Errorf("%s: %w", step, ctxErr)
		}
		logger.Error(err, "force-stream client write incomplete")
		return &pipeline.ResponseWrittenError{Step: step, StatusCode: http.StatusOK, Cause: err}
	}
	coordmetrics.IncForceStreamTotal(reqCtx.Model, step, coordmetrics.ForceStreamResultForced)
	logger.V(logutil.DEFAULT).Info("force-stream complete", "bytes", len(payload))
	return nil
}

// forcedReplyPayload is the whole reply's bytes for a response that never
// committed, so it is written as buffered delivery writes it, with a
// Content-Length. An incremental reply has already encoded its bytes into the
// stream and released them from the reassembler, so it finishes the drain and
// takes them; buffered delivery encodes the reassembler once. Both produce the
// same bytes (see replyStream).
func forcedReplyPayload(step string, reply *incrementalReply, reassembler *sseReassembler) ([]byte, error) {
	if reply == nil {
		payload, err := reassembler.encodeReply()
		if err != nil {
			return nil, fmt.Errorf("%s: force-stream marshal response: %w", step, err)
		}
		return payload, nil
	}
	reply.stream.drain(true)
	if reply.stream.e.err != nil {
		return nil, fmt.Errorf("%s: force-stream marshal response: %w", step, reply.stream.e.err)
	}
	return reply.stream.take(), nil
}

// incrementalReply sends a forced reply to the client in pieces as its frames
// fold. The content accumulates in the reassembler, as it does for buffered
// delivery. The first content piece is sent as soon as it folds, so the client
// sees the reply start at the first token; later pieces are sent each time a
// frame of content (forceStreamFrameBytes) has accumulated, and the rest once
// the stream ends (see finish). The response commits with the first piece, so
// the chunked body carries no Content-Length. A reply that ends or fails before
// any content folds takes the buffered delivery's path, with a Content-Length.
// Every frame before the commit passed the error and lossy checks buffered
// delivery applies.
type incrementalReply struct {
	w              http.ResponseWriter
	rc             *http.ResponseController
	upstreamHeader http.Header
	stream         *replyStream
	committed      bool
}

func newIncrementalReply(w http.ResponseWriter, upstreamHeader http.Header, r *sseReassembler) *incrementalReply {
	return &incrementalReply{w: w, rc: http.NewResponseController(w), upstreamHeader: upstreamHeader, stream: newReplyStream(r)}
}

// flush sends the first content piece as soon as it folds, and later pieces
// once a frame of content has accumulated.
func (ir *incrementalReply) flush() error {
	// Encode every frame so the bytes the reply holds sit in the buffer. The gate
	// measures the encoded bytes: encoding/json escapes <, > and & to six bytes
	// each, so the decoded content would understate what the reply holds and the
	// reservation accounts for.
	ir.stream.drain(false)
	if len(ir.stream.e.buf) == 0 {
		return nil
	}
	// The first piece goes out as soon as it folds, so the client sees the reply
	// start at the first content byte rather than after a whole frame; later
	// pieces wait for a frame.
	if ir.committed && len(ir.stream.e.buf) < forceStreamFrameBytes {
		return nil
	}
	return ir.write()
}

// finish encodes the rest of a committed reply after a complete stream and
// writes it.
func (ir *incrementalReply) finish() error {
	ir.stream.drain(true)
	return ir.write()
}

// write sends the bytes encoded since the last write, committing the response
// first: the upstream headers, as copyUpstreamHeaders filters them, and a 200.
func (ir *incrementalReply) write() error {
	if err := ir.stream.e.err; err != nil {
		return fmt.Errorf("%w: %w", errForceStreamEncode, err)
	}
	if len(ir.stream.e.buf) == 0 {
		return nil
	}
	if !ir.committed {
		copyUpstreamHeaders(ir.w.Header(), ir.upstreamHeader)
		ir.w.Header().Set(gateway.ContentTypeHeader, reqcommon.ContentTypeJSON)
		ir.w.WriteHeader(http.StatusOK)
		ir.committed = true
	}
	if _, err := ir.w.Write(ir.stream.e.buf); err != nil {
		return fmt.Errorf("%w: %w", errForceStreamClientWrite, err)
	}
	ir.stream.e.buf = ir.stream.e.buf[:0]
	if err := ir.rc.Flush(); err != nil && !errors.Is(err, http.ErrNotSupported) {
		return fmt.Errorf("%w: %w", errForceStreamClientWrite, err)
	}
	return nil
}

// finishCommitted ends an incremental reply whose response is committed. After a
// complete stream it writes the rest of the reply. A fault (scanErr, or a failed
// write) cannot change the committed status or take back the bytes written, so
// it is recorded as error_after_commit and returned as errForceStreamAborted,
// for the step to abort the connection. A client that left is a cancellation.
func finishCommitted(ctx context.Context, logger logr.Logger, step string, reqCtx *pipeline.RequestContext,
	parity *parityCheck, ir *incrementalReply, scanErr error) error {
	err := scanErr
	if err == nil {
		applyForcedUsage(reqCtx, parity, ir.stream.r.usageBlock())
		if err = ir.finish(); err == nil {
			coordmetrics.IncForceStreamTotal(reqCtx.Model, step, coordmetrics.ForceStreamResultForced)
			logger.V(logutil.DEFAULT).Info("force-stream complete", "delivery", string(forceStreamDeliveryIncremental))
			return nil
		}
	}
	// A read or write failure whose context ended is the client leaving
	// mid-reply. Any other fault that coincides with an ended context (a
	// deadline expiry, a shutdown) is recorded and aborted as the fault that
	// ended the reply, so the chunked body never ends cleanly without its tail.
	if ctxErr := ctx.Err(); ctxErr != nil &&
		(errors.Is(err, errForceStreamUpstreamRead) || errors.Is(err, errForceStreamClientWrite)) {
		logger.V(logutil.VERBOSE).Info("force-stream: client left during the reply", "error", ctxErr)
		return fmt.Errorf("%s: %w", step, ctxErr)
	}
	coordmetrics.IncForceStreamTotal(reqCtx.Model, step, coordmetrics.ForceStreamResultErrorAfterCommit)
	logger.Error(err, "force-stream reply failed after it began reaching the client")
	return fmt.Errorf("%s: %w: %w", step, errForceStreamAborted, err)
}

// forwardUpstreamError relays an upstream 4xx/5xx response to the client with
// its status and respBody, the body the caller read, matching what the
// non-forced pass-through would stream; a 5xx with an empty body gets the
// pass-through's 502 or 503 (see gateway.ErrEmptyServerError). It returns
// UpstreamStreamedError so the server records the failure without writing
// another response.
func forwardUpstreamError(logger logr.Logger, step string, reqCtx *pipeline.RequestContext, resp *http.Response, respBody []byte) error {
	if resp.StatusCode >= http.StatusInternalServerError && len(respBody) == 0 {
		writeGatewayError(logger, reqCtx.ResponseWriter, resp.StatusCode, reqcommon.DetectAPIType(reqCtx.OriginalPath), reqCtx.RequestID)
		return &pipeline.UpstreamStreamedError{Step: step, StatusCode: resp.StatusCode}
	}
	contentType := resp.Header.Get(gateway.ContentTypeHeader)
	if contentType == "" {
		contentType = reqcommon.ContentTypeJSON
	}
	copyUpstreamHeaders(reqCtx.ResponseWriter.Header(), resp.Header)
	return writeUpstreamError(step, reqCtx, resp.StatusCode, contentType, respBody)
}

// streamOnlyHeaders describe the event stream the forced request read rather than
// the reply that replaces it: its framing, length, encoding and caching. The
// forced reply sets its own Content-Type and Content-Length.
var streamOnlyHeaders = []string{
	gateway.ContentTypeHeader, "Content-Length", "Content-Encoding", "Cache-Control", "Etag", "Last-Modified",
}

// copyUpstreamHeaders copies the decode response's headers to the client, as
// the pass-through does: a plugin on the decode profile can stamp a header the
// client relies on (a session-affinity token, Retry-After on a 429).
// Coordinator-internal and hop-by-hop headers are dropped, as are those that
// describe the stream rather than the reply.
func copyUpstreamHeaders(dst, src http.Header) {
	h := src.Clone()
	pipeline.StripInternalHeaders(h)
	pipeline.StripHopByHopHeaders(h)
	for _, name := range streamOnlyHeaders {
		h.Del(name)
	}
	for k, v := range h {
		dst[k] = v
	}
}

// writeUpstreamError writes an upstream error status and body to the client and
// returns UpstreamStreamedError, so the server records the failure without
// writing another response.
func writeUpstreamError(step string, reqCtx *pipeline.RequestContext, status int, contentType string, body []byte) error {
	w := reqCtx.ResponseWriter
	w.Header().Set(gateway.ContentTypeHeader, contentType)
	w.WriteHeader(status)
	_, _ = w.Write(body)
	return &pipeline.UpstreamStreamedError{Step: step, StatusCode: status}
}
