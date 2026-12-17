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
	"encoding/binary"
	"strconv"
	"strings"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

// recordUsageOnSpan sets the token counts and TTFT on the request span under
// the same conditions as their metrics, so a trace shows one request's values.
// TTFT is set only for streaming responses: the span has no streaming label, and
// the first chunk of a non-streaming response is the whole response.
func recordUsageOnSpan(span trace.Span, reqCtx *RequestContext, ttftRecorded bool) {
	if !span.IsRecording() {
		return
	}
	attrs := make([]attribute.KeyValue, 0, 4)
	if reqCtx.Usage.PromptTokens > 0 {
		attrs = append(attrs, semconv.GenAIUsageInputTokens(reqCtx.Usage.PromptTokens))
	}
	if reqCtx.Usage.CompletionTokens > 0 {
		attrs = append(attrs, semconv.GenAIUsageOutputTokens(reqCtx.Usage.CompletionTokens))
	}
	if reqCtx.Usage.PromptTokenDetails != nil {
		attrs = append(attrs, semconv.GenAIUsageCacheReadInputTokens(reqCtx.Usage.PromptTokenDetails.CachedTokens))
	}
	if ttftRecorded && reqCtx.ModelServerStreaming {
		attrs = append(attrs, semconv.LLMDEPPTTFTMs(float64(reqCtx.FirstTokenTimestamp.Sub(reqCtx.RequestReceivedTimestamp))/float64(time.Millisecond)))
	}
	span.SetAttributes(attrs...)
}

// HandleResponseBody processes response data for both streaming and non-streaming models.
//
// Streaming case:
//
//	Invoked multiple times as data chunks arrive. The final call is identified by
//	endOfStream=true, triggering final metric collection and plugin cleanup.
//
// Non-streaming case:
//
//	Invoked exactly once with endOfStream=true. It processes the entire response
//
// body as a single "stream" event.
func (s *StreamingServer) HandleResponseBody(ctx context.Context, reqCtx *RequestContext, responseBytes []byte, endOfStream bool) *RequestContext {
	logger := log.FromContext(ctx)
	// The Enabled() guard is intentional: passing arguments to a disabled logger
	// still boxes them into a heap-allocated slice, and this runs per chunk.
	if debug := logger.V(logutil.DEBUG); debug.Enabled() {
		debug.Info("HandleResponseBody is triggered", "len(responseBytes)", len(responseBytes), "endOfStream", endOfStream)
	}

	reqCtx.ResponseSize += len(responseBytes)

	if reqCtx.FirstTokenTimestamp.IsZero() && len(responseBytes) > 0 {
		reqCtx.FirstTokenTimestamp = time.Now()
	}

	if reqCtx.ModelServerStreaming && len(responseBytes) > 0 {
		now := time.Now()
		if !reqCtx.lastChunkReceivedTimestamp.IsZero() {
			itl := now.Sub(reqCtx.lastChunkReceivedTimestamp).Seconds()
			if itl >= 0 && reqCtx.itlObserver == nil {
				fairnessID, priority := extractFairnessAndPriority(reqCtx)
				reqCtx.itlObserver = metrics.InterTokenLatencyObserver(reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority)
			}
			metrics.ObserveInterTokenLatency(ctx, reqCtx.itlObserver, itl)
		}
		reqCtx.lastChunkReceivedTimestamp = now
	}

	// Oversized SSE lines use the selected parser's usage field.
	parser, err := s.getOrResolveParser(reqCtx)
	var parsedResp *fwkrh.ParsedResponse
	parseBytes := responseBytes
	contentType := reqCtx.Response.Headers[reqcommon.HeaderContentType]
	if reqcommon.IsEventStream(contentType) {
		parseBytes = completeSSELines(ctx, reqCtx, responseBytes, endOfStream)
		if reqCtx.observeBatchPrefill != nil && len(parseBytes) > 0 && !endOfStream && reqCtx.observeBatchPrefill(parseBytes) {
			reqCtx.observeBatchPrefill = nil
			reqCtx.batchPrefill = fwkrh.BatchPrefillDone
		}
		// A model server that fails after it sent the headers of a streamed response
		// reports the failure in an error event, so the request is counted like a
		// response that carried the event's status.
		if reqCtx.responseStatusCode == "" {
			status := reqcommon.SSEChunkErrorStatus(parseBytes)
			if status == 0 && reqCtx.apiSurface == reqcommon.APITypeSGLangGenerate.Surface() {
				status = reqcommon.SGLangGenerateAbortStatus(parseBytes)
			}
			if status != 0 {
				reqCtx.ResponseStreamErrorStatus = status
				reqCtx.responseStatusCode = errcommon.ModelServerStatusCode(strconv.Itoa(status))
			}
		}
	} else if grpcframe.IsContentType(contentType) {
		parseBytes = completeGRPCFrames(ctx, reqCtx, responseBytes, endOfStream)
	}
	if err != nil {
		logger.Error(err, "parsing response: failed to resolve parser")
	} else if len(parseBytes) > 0 || endOfStream {
		before := time.Now()
		parsedResp, err = parser.ParseResponse(ctx, parseBytes, reqCtx.Response.Headers, endOfStream)
		elapsed := time.Since(before).Seconds()
		if reqCtx.responseParserLatencyObserver == nil {
			name := parser.TypedName()
			reqCtx.responseParserLatencyObserver = metrics.PluginProcessingLatencyObserver(fwkrh.ResponseParsingExtensionPoint, name.Type, name.Name)
		}
		reqCtx.responseParserLatencyObserver.Observe(elapsed)
		if err != nil {
			logger.Error(err, "parsing response")
		}
	}
	if parsedResp != nil {
		reqCtx.StreamedEvents += parsedResp.StreamedEvents
	}
	if parsedResp != nil && parsedResp.Usage != nil {
		mergeUsage(&reqCtx.Usage, *parsedResp.Usage)
		if parsedResp.DisjointInputTokens != nil {
			mergeDisjointInput(&reqCtx.Usage, &reqCtx.disjointInput, *parsedResp.DisjointInputTokens)
		}
	}
	// Usage salvaged from dropped oversized SSE lines is merged after the parser
	// so a dropped line that follows a parsed usage line in the same chunk still
	// wins, matching the parsers' "last usage event in a chunk wins" rule.
	if reqCtx.salvagedUsage != nil {
		mergeUsage(&reqCtx.Usage, *reqCtx.salvagedUsage)
		reqCtx.salvagedUsage = nil
	}
	// Applied last: each sample's final event carries only that sample's count,
	// so the last-wins merges above would keep one sample and drop the rest.
	var samples map[int]int
	if parsedResp != nil {
		samples = parsedResp.SampleCompletionTokens
	}
	if len(samples) > 0 || reqCtx.sampleCompletionTokens != nil {
		mergeSampleCompletionTokens(&reqCtx.Usage, &reqCtx.sampleCompletionTokens, samples, reqCtx.salvagedCompletionTokens)
	}
	if endOfStream && parsedResp != nil && reqCtx.responseStatusCode == "" {
		reqCtx.Completion = parsedResp.Completion
	}
	if endOfStream {
		fairnessID, priority := extractFairnessAndPriority(reqCtx)
		// Recorded once here rather than per chunk: a server reporting cumulative
		// usage on more than one chunk would otherwise be observed once per chunk.
		// A stream that ends without reaching end of stream records no token counts,
		// since the abnormal-termination path calls the director directly.
		metrics.RecordInputTokens(reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, reqCtx.Usage.PromptTokens)
		metrics.RecordOutputTokens(reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, reqCtx.Usage.CompletionTokens)
		if reqCtx.Usage.PromptTokenDetails != nil {
			metrics.RecordPromptCachedTokens(reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, reqCtx.Usage.PromptTokenDetails.CachedTokens)
		}
		metrics.RecordNormalizedTimePerOutputToken(ctx, reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, reqCtx.RequestReceivedTimestamp, reqCtx.ResponseCompleteTimestamp, reqCtx.Usage.CompletionTokens)
		metrics.RecordRequestLatencies(ctx, reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, reqCtx.RequestReceivedTimestamp, reqCtx.ResponseCompleteTimestamp)
		metrics.RecordResponseSizes(reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, reqCtx.ResponseSize)
		ttftRecorded := metrics.RecordRequestTTFT(ctx, reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, reqCtx.ModelServerStreaming, reqCtx.RequestReceivedTimestamp, reqCtx.FirstTokenTimestamp)
		metrics.RecordRequestTPOT(ctx, reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, priority, reqCtx.ModelServerStreaming, reqCtx.RequestReceivedTimestamp, reqCtx.FirstTokenTimestamp, reqCtx.ResponseCompleteTimestamp, reqCtx.Usage.CompletionTokens)
		recordUsageOnSpan(trace.SpanFromContext(ctx), reqCtx, ttftRecorded)
	}
	// Plugins treat their first body call as the first response byte, so a
	// frame without bytes reaches them only when it ends the stream.
	if !endOfStream && len(responseBytes) == 0 {
		return reqCtx
	}
	return s.director.HandleResponseBody(ctx, reqCtx, endOfStream)
}

// TakeBatchPrefillProgress snapshots progress before asynchronous dispatch.
// A disconnect can reach the director without a final parsed body.
func (r *RequestContext) TakeBatchPrefillProgress(endOfStream bool) fwkrh.BatchPrefillProgress {
	if r.observeBatchPrefill != nil {
		if !endOfStream {
			return fwkrh.BatchPrefillPending
		}
		r.observeBatchPrefill = nil
		r.batchPrefill = fwkrh.BatchPrefillDone
	}
	progress := r.batchPrefill
	if progress == fwkrh.BatchPrefillDone {
		r.batchPrefill = fwkrh.BatchPrefillReported
	}
	return progress
}

// maxSSELineBytes caps one buffered SSE line. It is above the tool-calling 1 MiB event cap
// because response.completed repeats the request's instructions and tools plus all output.
const maxSSELineBytes = 4 << 20

// completeSSELines returns only whole lines, carrying a partial last line to the next chunk.
// A line longer than maxSSELineBytes is dropped up to its newline, its usage salvaged.
func completeSSELines(ctx context.Context, reqCtx *RequestContext, chunk []byte, endOfStream bool) []byte {
	if reqCtx.sseLineDiscarding {
		lineEnd := bytes.IndexByte(chunk, '\n')
		if lineEnd < 0 {
			salvageDroppedSSELine(ctx, reqCtx, chunk, endOfStream)
			return nil
		}
		reqCtx.sseLineDiscarding = false
		salvageDroppedSSELine(ctx, reqCtx, chunk[:lineEnd], true)
		chunk = chunk[lineEnd+1:]
	}
	lineEnd := bytes.LastIndexByte(chunk, '\n')
	if lineEnd < 0 {
		if len(reqCtx.sseLineCarry)+len(chunk) > maxSSELineBytes {
			// This chunk has no newline, so every byte still belongs to the
			// dropped line. The newline that ends it arrives in a later chunk
			// and finishes the salvage there.
			salvageDroppedSSELine(ctx, reqCtx, reqCtx.sseLineCarry, false)
			salvageDroppedSSELine(ctx, reqCtx, chunk, endOfStream)
			dropSSELine(ctx, reqCtx, endOfStream)
			return nil
		}
		// Appending to the carry grows it in place, keeping a line spread over many chunks linear.
		reqCtx.sseLineCarry = append(reqCtx.sseLineCarry, chunk...)
		if endOfStream {
			carry := reqCtx.sseLineCarry
			reqCtx.sseLineCarry = nil
			return carry
		}
		return nil
	}
	data := chunk[:lineEnd+1]
	if len(reqCtx.sseLineCarry) > 0 {
		data = append(reqCtx.sseLineCarry, data...)
	}
	reqCtx.sseLineCarry = nil
	tail := chunk[lineEnd+1:]
	// Drop oversized lines in data before salvaging the tail. The tail and the
	// oversized lines inside data share one salvager, and the tail is fed first;
	// running dropOversizedLines first lets each salvager see exactly one line
	// instead of flushing a following oversized line into the still-open tail
	// scan and losing both usages.
	kept := dropOversizedLines(ctx, reqCtx, data)
	switch {
	case len(tail) > maxSSELineBytes:
		salvageDroppedSSELine(ctx, reqCtx, tail, endOfStream)
		dropSSELine(ctx, reqCtx, endOfStream)
	case endOfStream:
		kept = append(kept, tail...)
	case len(tail) > 0:
		reqCtx.sseLineCarry = bytes.Clone(tail)
	}
	return kept
}

// dropOversizedLines removes the lines of data longer than maxSSELineBytes, copying only when one is dropped.
// Each dropped line's usage is salvaged first.
func dropOversizedLines(ctx context.Context, reqCtx *RequestContext, data []byte) []byte {
	if len(data) <= maxSSELineBytes {
		return data
	}
	var kept []byte
	dropped := false
	for start := 0; start < len(data); {
		end := len(data)
		if i := bytes.IndexByte(data[start:], '\n'); i >= 0 {
			end = start + i + 1
		}
		line := data[start:end]
		if len(bytes.TrimSuffix(line, []byte("\n"))) > maxSSELineBytes {
			salvageDroppedSSELine(ctx, reqCtx, line, true)
			if !dropped {
				logSSELineDrop(ctx)
				kept = append(kept, data[:start]...)
				dropped = true
			}
		} else if dropped {
			kept = append(kept, line...)
		}
		start = end
	}
	if !dropped {
		return data
	}
	return kept
}

// dropSSELine drops the line being read and, mid-stream, skips the rest of it up to its newline.
func dropSSELine(ctx context.Context, reqCtx *RequestContext, endOfStream bool) {
	logSSELineDrop(ctx)
	reqCtx.sseLineCarry = nil
	reqCtx.sseLineDiscarding = !endOfStream
}

func logSSELineDrop(ctx context.Context) {
	log.FromContext(ctx).V(logutil.DEFAULT).Info("dropping oversized SSE line from response parsing", "limit", maxSSELineBytes)
}

// maxUsageFrameBytes caps the partial line held back while a requested usage
// frame is removed. A usage-only frame is a few hundred bytes, so a longer line
// is forwarded as it arrives rather than when its end does.
const maxUsageFrameBytes = 64 << 10

// dropRequestedUsageFrame returns the part of a streamed response chunk the
// client receives. When the director requested usage the client did not ask
// for, the usage-only frame the model server adds is removed.
func (r *RequestContext) dropRequestedUsageFrame(chunk []byte, endOfStream bool) []byte {
	if !r.StreamUsageRequested || !reqcommon.IsEventStream(r.Response.Headers[reqcommon.HeaderContentType]) {
		return chunk
	}
	return r.usageFrames.filter(chunk, endOfStream)
}

// usageFrameFilter removes the usage-only frame from a chat or completions
// event stream, together with the blank line that ends its event. ext_proc
// chunks split SSE lines at any byte, so a partial last line is held until the
// rest of it arrives.
type usageFrameFilter struct {
	// carry is the partial last line of the previous chunk, not yet forwarded.
	carry []byte
	// passing is set while the rest of a line forwarded without a check arrives.
	passing bool
	// dropBlank is set after a dropped frame until the next line.
	dropBlank bool
}

// filter returns the bytes of chunk to forward, copying only to drop a line or
// to hold a partial one.
func (f *usageFrameFilter) filter(chunk []byte, endOfStream bool) []byte {
	data := chunk
	hadCarry := len(f.carry) > 0
	if hadCarry {
		data = append(f.carry, data...)
		f.carry = nil
	}
	var kept []byte
	dropped := false
	pos := 0
	for pos < len(data) {
		rest := data[pos:]
		n := bytes.IndexByte(rest, '\n') + 1
		whole := n > 0
		if !whole {
			if !endOfStream && !f.passing && len(rest) <= maxUsageFrameBytes {
				if pos == 0 && hadCarry {
					// data grew from the hold, so retaining it keeps the spare
					// capacity and the next chunk appends in place.
					f.carry = data
				} else {
					f.carry = bytes.Clone(rest)
				}
				break
			}
			n = len(rest)
		}
		line := rest[:n]
		// An oversized partial line is forwarded before its end arrives, so it
		// cannot be dropped; checking it would scan and parse truncated JSON.
		var drop bool
		if !whole && !endOfStream {
			f.dropBlank = false
		} else {
			drop = f.drop(line)
		}
		if !whole {
			f.passing = !endOfStream
		}
		if drop && !dropped {
			kept = append(make([]byte, 0, len(data)), data[:pos]...)
			dropped = true
		} else if !drop && dropped {
			kept = append(kept, line...)
		}
		pos += n
	}
	if dropped {
		return kept
	}
	return data[:pos]
}

// drop reports whether line is removed: the usage-only frame, or the blank
// line right after one.
func (f *usageFrameFilter) drop(line []byte) bool {
	if f.passing {
		f.passing = false
		return false
	}
	if f.dropBlank {
		f.dropBlank = false
		if len(bytes.TrimRight(line, "\r\n")) == 0 {
			return true
		}
	}
	if usage.UsageOnlyFrame(line) {
		f.dropBlank = true
		return true
	}
	return false
}

// maxGRPCFrameBytes caps one buffered gRPC message payload during response parsing.
const maxGRPCFrameBytes = 4 << 20

// completeGRPCFrames returns contiguous complete gRPC frames from chunk, carrying any
// trailing partial frame to the next chunk. Frames whose payload exceeds maxGRPCFrameBytes
// are skipped by exact byte length without buffering so later frames stay aligned.
func completeGRPCFrames(ctx context.Context, reqCtx *RequestContext, chunk []byte, endOfStream bool) []byte {
	if reqCtx.grpcStreamCorrupted {
		return nil
	}
	if reqCtx.grpcFrameSkipRemaining > 0 {
		if uint64(len(chunk)) < reqCtx.grpcFrameSkipRemaining {
			reqCtx.grpcFrameSkipRemaining -= uint64(len(chunk))
			if endOfStream {
				reqCtx.grpcFrameSkipRemaining = 0
			}
			return nil
		}
		chunk = chunk[reqCtx.grpcFrameSkipRemaining:]
		reqCtx.grpcFrameSkipRemaining = 0
	}

	hadCarry := len(reqCtx.grpcFrameCarry) > 0
	data := chunk
	if hadCarry {
		reqCtx.grpcFrameCarry = append(reqCtx.grpcFrameCarry, chunk...)
		data = reqCtx.grpcFrameCarry
		reqCtx.grpcFrameCarry = nil
	}

	var kept []byte
	copied := false
	offset := 0
	for offset < len(data) {
		rem := data[offset:]
		if len(rem) < grpcframe.HeaderLen {
			kept, offset = finishPartialGRPCFrame(reqCtx, rem, kept, offset, len(data), offset == 0 && hadCarry, copied, endOfStream)
			break
		}
		if rem[0] != 0 {
			reqCtx.grpcStreamCorrupted = true
			if copied {
				kept = append(kept, rem...)
			} else {
				offset = len(data)
			}
			break
		}
		msgLen := binary.BigEndian.Uint32(rem[1:grpcframe.HeaderLen])
		frameLen := uint64(grpcframe.HeaderLen) + uint64(msgLen)
		if msgLen > maxGRPCFrameBytes {
			log.FromContext(ctx).V(logutil.DEFAULT).Info("dropping oversized gRPC frame from response parsing", "limit", maxGRPCFrameBytes)
			if !copied {
				kept = append(kept, data[:offset]...)
				copied = true
			}
			if uint64(len(rem)) < frameLen {
				if !endOfStream {
					reqCtx.grpcFrameSkipRemaining = frameLen - uint64(len(rem))
				}
				break
			}
			payload := rem[grpcframe.HeaderLen : grpcframe.HeaderLen+msgLen]
			offset += grpcframe.HeaderLen + len(payload)
			continue
		}
		if uint64(len(rem)) < frameLen {
			kept, offset = finishPartialGRPCFrame(reqCtx, rem, kept, offset, len(data), offset == 0 && hadCarry, copied, endOfStream)
			break
		}
		payload := rem[grpcframe.HeaderLen : grpcframe.HeaderLen+msgLen]
		step := grpcframe.HeaderLen + len(payload)
		if copied {
			kept = append(kept, rem[:step]...)
		}
		offset += step
	}
	if copied {
		return kept
	}
	return data[:offset]
}

func finishPartialGRPCFrame(
	reqCtx *RequestContext,
	rem, kept []byte,
	offset, dataLen int,
	reuseCarry, copied, endOfStream bool,
) ([]byte, int) {
	switch {
	case endOfStream && copied:
		return append(kept, rem...), offset
	case endOfStream:
		return kept, dataLen
	case reuseCarry:
		reqCtx.grpcFrameCarry = rem
	default:
		reqCtx.grpcFrameCarry = bytes.Clone(rem)
	}
	return kept, offset
}

// mergeUsage folds a parsed usage block into the usage accumulated for the request.
// Anthropic streaming reports usage on message_start and again on message_delta, and a
// block may carry only some of the fields, so a zero is read as "not reported" and
// leaves the accumulated value alone. Parsers that emit usage once with every field
// populated are unaffected.
func mergeUsage(dst *fwkrequest.Usage, src fwkrequest.Usage) {
	if src.PromptTokens != 0 {
		dst.PromptTokens = src.PromptTokens
	}
	if src.CompletionTokens != 0 {
		dst.CompletionTokens = src.CompletionTokens
	}
	// Each response chunk is parsed into a fresh Usage, so a later frame that
	// serializes a placeholder zero would otherwise replace a cache count an
	// earlier chunk reported. A zero only fills in a count that is still unknown.
	if src.PromptTokenDetails != nil &&
		(src.PromptTokenDetails.CachedTokens != 0 || dst.PromptTokenDetails == nil) {
		dst.PromptTokenDetails = src.PromptTokenDetails
	}
	// A block reporting both halves of the usage owns the total it came with; a partial
	// block carries a total covering only its own fields, so derive it from the merge.
	if src.PromptTokens != 0 && src.CompletionTokens != 0 && src.TotalTokens != 0 {
		dst.TotalTokens = src.TotalTokens
		return
	}
	dst.TotalTokens = dst.PromptTokens + dst.CompletionTokens
}

// mergeDisjointInput folds the input buckets of one chunk into acc and derives the
// prompt and total from them. A chunk's PromptTokens and TotalTokens cover only the
// buckets that chunk reported, so mergeUsage alone undercounts when message_delta
// omits the cache buckets message_start reported in an earlier chunk.
func mergeDisjointInput(dst *fwkrequest.Usage, acc *fwkrh.DisjointInputTokens, src fwkrh.DisjointInputTokens) {
	if src.Uncached > 0 {
		acc.Uncached = src.Uncached
	}
	if src.CacheRead > 0 {
		acc.CacheRead = src.CacheRead
	}
	if src.CacheCreation > 0 {
		acc.CacheCreation = src.CacheCreation
	}
	if prompt := acc.Uncached + acc.CacheRead + acc.CacheCreation; prompt > 0 {
		dst.PromptTokens = prompt
	}
	dst.TotalTokens = dst.PromptTokens + dst.CompletionTokens
}

// mergeSampleCompletionTokens records the completion tokens of the samples that
// finished in one chunk and sets the completion and total tokens from the sum over
// every sample seen so far. A sample reported again keeps its latest count.
// unindexed holds the counts salvaged from final events dropped for exceeding
// maxSSELineBytes; the salvager reads only meta_info, so those samples have no
// index and are added to the sum rather than lost.
func mergeSampleCompletionTokens(dst *fwkrequest.Usage, acc *map[int]int, src map[int]int, unindexed int) {
	if *acc == nil {
		*acc = make(map[int]int, len(src))
	}
	for index, tokens := range src {
		(*acc)[index] = tokens
	}
	completion := unindexed
	for _, tokens := range *acc {
		completion += tokens
	}
	dst.CompletionTokens = completion
	dst.TotalTokens = dst.PromptTokens + dst.CompletionTokens
}

type responseHeaderMeta struct {
	statusCode    string
	isEventStream bool
	grpcStatus    string
}

func (in *inboundResponse) populate(r *Response, resp *extProcPb.ProcessingRequest_ResponseHeaders, traceLogger logr.Logger) responseHeaderMeta {
	var meta responseHeaderMeta
	if in.populated {
		return meta
	}
	in.populated = true
	var rawHeaders []*configPb.HeaderValue
	if resp != nil {
		rawHeaders = resp.ResponseHeaders.GetHeaders().GetHeaders()
	}
	if len(r.Headers) == 0 {
		r.Headers = make(map[string]string, len(rawHeaders))
	} else {
		clear(r.Headers)
	}
	in.headers = make(map[string]string, len(rawHeaders))
	in.duplicates = nil
	traceEnabled := traceLogger.Enabled()
	var seenGRPCStatus bool
	for _, header := range rawHeaders {
		if header == nil {
			continue
		}
		val := envoy.GetHeaderValue(header)
		if traceEnabled {
			traceLogger.Info("header", "key", header.Key, "value", val)
		}
		prevLen := len(in.headers)
		r.Headers[header.Key] = val
		in.headers[header.Key] = val
		if len(in.headers) == prevLen {
			if in.duplicates == nil {
				in.duplicates = sets.New[string]()
			}
			in.duplicates.Insert(header.Key)
		}
		switch header.Key {
		case reqcommon.PseudoHeaderStatus, reqcommon.HeaderStatus:
			if code := errcommon.ModelServerStatusCode(val); code != "" {
				meta.statusCode = code
			}
		case reqcommon.HeaderContentType:
			if reqcommon.IsEventStream(val) {
				meta.isEventStream = true
			}
		case grpcframe.HeaderStatus:
			if !seenGRPCStatus {
				seenGRPCStatus = true
				meta.grpcStatus = val
			}
		}
	}
	return meta
}

func (s *StreamingServer) HandleResponseHeaders(ctx context.Context, reqCtx *RequestContext, resp *extProcPb.ProcessingRequest_ResponseHeaders) *RequestContext {
	if !reqCtx.respInbound.populated {
		reqCtx.respInbound.populate(reqCtx.Response, resp, logr.Discard())
	}
	return s.director.HandleResponseHeader(ctx, reqCtx)
}

// generateResponseHeaderResponse re-sets the response headers after the
// response plugins ran. The failed-stage marker the plugins read is left out,
// and removed from the upstream set when the response carried one, so the
// client never sees it.
func (s *StreamingServer) generateResponseHeaderResponse(reqCtx *RequestContext) *extProcPb.ProcessingResponse {
	mutation := &extProcPb.HeaderMutation{SetHeaders: s.generateResponseHeaders(reqCtx)}
	if _, ok := reqCtx.Response.Headers[routing.FailedStageHeader]; ok {
		mutation.RemoveHeaders = []string{routing.FailedStageHeader}
	}
	return &extProcPb.ProcessingResponse{
		Response: &extProcPb.ProcessingResponse_ResponseHeaders{
			ResponseHeaders: &extProcPb.HeadersResponse{
				Response: &extProcPb.CommonResponse{
					HeaderMutation: mutation,
				},
			},
		},
	}
}

func generateResponseBodyResponses(responseBodyBytes []byte, setEoS bool, dynamicMetadata *structpb.Struct) []*extProcPb.ProcessingResponse {
	commonResponses := envoy.BuildChunkedBodyResponses(responseBodyBytes, setEoS)
	responses := make([]*extProcPb.ProcessingResponse, 0, len(commonResponses))
	for _, commonResp := range commonResponses {
		resp := &extProcPb.ProcessingResponse{
			Response: &extProcPb.ProcessingResponse_ResponseBody{
				ResponseBody: &extProcPb.BodyResponse{
					Response: commonResp,
				},
			},
		}
		responses = append(responses, resp)
	}

	// Attach dynamic metadata to the last response if available.
	if len(responses) > 0 && dynamicMetadata != nil {
		responses[len(responses)-1].DynamicMetadata = dynamicMetadata
	}
	return responses
}

func (s *StreamingServer) generateResponseHeaders(reqCtx *RequestContext) []*configPb.HeaderValueOption {
	// can likely refactor these two bespoke headers to be updated in PostDispatch, to centralize logic.
	headers := make([]*configPb.HeaderValueOption, 0, 2)
	headers = append(headers, &configPb.HeaderValueOption{
		Header: &configPb.HeaderValue{
			// This is for debugging purpose only.
			Key:      "x-went-into-resp-headers",
			RawValue: []byte("true"),
		},
	})

	headers = append(headers, reqCtx.correlationHeaders...)
	returnsRequestID := isCorrelationHeader(reqCtx, reqcommon.RequestIDHeaderKey)

	// Stamp the flow control queue duration ahead of the streamed body so it reaches the client before the
	// first token. Absent when flow control did not process the request; zero means a dispatch with no
	// measurable queueing.
	if reqCtx.FlowControlAdmitted {
		headers = append(headers, &configPb.HeaderValueOption{
			Header: &configPb.HeaderValue{
				Key:      metadata.FlowQueueDurationHeaderKey,
				RawValue: []byte(strconv.FormatInt(reqCtx.FlowControlQueueDuration.Milliseconds(), 10)),
			},
		})
	}

	// Emit only non-system-owned headers added or changed relative to what Envoy
	// already carries on the response. The failed-stage marker is internal;
	// generateResponseHeaderResponse removes it. A request ID the model server
	// set is dropped once EPP returns its own, so the client gets one value.
	inbound := reqCtx.respInbound.headers
	for key, value := range reqCtx.Response.Headers {
		if origVal, ok := inbound[key]; ok && origVal == value && !reqCtx.respInbound.duplicates.Has(key) {
			continue
		}
		if request.IsSystemOwnedHeader(key) || key == routing.FailedStageHeader {
			continue
		}
		if returnsRequestID && strings.EqualFold(key, reqcommon.RequestIDHeaderKey) {
			continue
		}
		headers = append(headers, &configPb.HeaderValueOption{
			Header: &configPb.HeaderValue{
				Key:      key,
				RawValue: []byte(value),
			},
		})
	}
	return headers
}

// correlationResponseHeaders returns the headers that tie a reply back to EPP's
// logs and traces: the request ID, and the request span's trace context when it
// is configured to leave the cluster. Both are fixed for the life of the root
// span, so this is resolved once per request.
//
// The ID is the one error bodies quote, so a client-supplied x-request-id that
// fails reqcommon.ValidRequestID is replaced by EPP's own. The logs record both.
func (s *StreamingServer) correlationResponseHeaders(ctx context.Context, reqCtx *RequestContext) []*configPb.HeaderValueOption {
	var headers []*configPb.HeaderValueOption
	if s.requestIDResponseHeader {
		if requestID := reqCtx.requestID(); requestID != "" {
			headers = append(headers, &configPb.HeaderValueOption{
				Header: &configPb.HeaderValue{
					Key:      reqcommon.RequestIDHeaderKey,
					RawValue: []byte(requestID),
				},
			})
		}
	}
	if s.traceparentResponseHeader {
		if traceparent := formatTraceparent(ctx); traceparent != "" {
			headers = append(headers, &configPb.HeaderValueOption{
				Header: &configPb.HeaderValue{
					Key:      reqcommon.TraceparentHeaderKey,
					RawValue: []byte(traceparent),
				},
			})
		}
	}
	return headers
}

// appendCorrelationHeaders attaches the correlation headers to an
// ImmediateResponse. EPP ends an exchange this way when it rejects a request,
// sheds it under load, or answers it locally, none of which reach
// generateResponseHeaders, so without this the replies a user quotes in a bug
// report carry no request ID. A value already set under one of these keys is
// dropped, so the client receives one of each.
func appendCorrelationHeaders(reqCtx *RequestContext, imm *extProcPb.ImmediateResponse) {
	if imm == nil || len(reqCtx.correlationHeaders) == 0 {
		return
	}
	if imm.Headers == nil {
		imm.Headers = &extProcPb.HeaderMutation{}
	}
	existing := imm.Headers.SetHeaders
	merged := make([]*configPb.HeaderValueOption, 0, len(existing)+len(reqCtx.correlationHeaders))
	for _, header := range existing {
		if isCorrelationHeader(reqCtx, header.GetHeader().GetKey()) {
			continue
		}
		merged = append(merged, header)
	}
	merged = append(merged, reqCtx.correlationHeaders...)
	imm.Headers.SetHeaders = merged
}

// isCorrelationHeader reports whether key is one EPP sets itself for this request.
func isCorrelationHeader(reqCtx *RequestContext, key string) bool {
	for _, header := range reqCtx.correlationHeaders {
		if strings.EqualFold(header.GetHeader().GetKey(), key) {
			return true
		}
	}
	return false
}

// formatTraceparent renders the W3C trace context of the span in ctx, or an empty
// string when the span context is not valid (tracing disabled). The propagator is
// not used: it also serializes tracestate and baggage, which can hold internal
// values that do not belong in a client response. "00" is the trace context
// version, and the flag mask is the one the W3C propagator writes.
func formatTraceparent(ctx context.Context) string {
	sc := trace.SpanContextFromContext(ctx)
	if !sc.IsValid() {
		return ""
	}
	flags := sc.TraceFlags() & (trace.FlagsSampled | trace.FlagsRandom)
	return "00-" + sc.TraceID().String() + "-" + sc.SpanID().String() + "-" + flags.String()
}
