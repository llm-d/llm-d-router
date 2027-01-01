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
	"encoding/binary"
	"strings"
	"time"

	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

// maxSSELineBytes caps one buffered SSE line. It is above the tool-calling 1 MiB event cap
// because response.completed repeats the request's instructions and tools plus all output.
const maxSSELineBytes = 4 << 20

// completeSSELines returns only whole lines, carrying a partial last line to the next chunk.
// A line longer than maxSSELineBytes is dropped up to its newline, its usage salvaged.
func completeSSELines(ctx context.Context, s *Session, chunk []byte, endOfStream bool) []byte {
	if s.sseLineDiscarding {
		lineEnd := bytes.IndexByte(chunk, '\n')
		if lineEnd < 0 {
			salvageDroppedSSELine(ctx, s, chunk, endOfStream)
			return nil
		}
		s.sseLineDiscarding = false
		salvageDroppedSSELine(ctx, s, chunk[:lineEnd], true)
		chunk = chunk[lineEnd+1:]
	}
	lineEnd := bytes.LastIndexByte(chunk, '\n')
	if lineEnd < 0 {
		if len(s.sseLineCarry)+len(chunk) > maxSSELineBytes {
			salvageDroppedSSELine(ctx, s, s.sseLineCarry, false)
			salvageDroppedSSELine(ctx, s, chunk, endOfStream)
			dropSSELine(ctx, s, endOfStream)
			return nil
		}
		// Appending to the carry grows it in place, keeping a line spread over many chunks linear.
		s.sseLineCarry = append(s.sseLineCarry, chunk...)
		if endOfStream {
			carry := s.sseLineCarry
			s.sseLineCarry = nil
			return carry
		}
		return nil
	}
	data := chunk[:lineEnd+1]
	if len(s.sseLineCarry) > 0 {
		data = append(s.sseLineCarry, data...)
	}
	s.sseLineCarry = nil
	tail := chunk[lineEnd+1:]
	// Drop oversized lines in data before salvaging the tail so both do not share
	// one open salvager scan.
	kept := dropOversizedLines(ctx, s, data)
	switch {
	case len(tail) > maxSSELineBytes:
		salvageDroppedSSELine(ctx, s, tail, endOfStream)
		dropSSELine(ctx, s, endOfStream)
	case endOfStream:
		kept = append(kept, tail...)
	case len(tail) > 0:
		s.sseLineCarry = bytes.Clone(tail)
	}
	return kept
}

// dropOversizedLines removes the lines of data longer than maxSSELineBytes, copying only when one is dropped.
// Each dropped line's usage is salvaged first.
func dropOversizedLines(ctx context.Context, s *Session, data []byte) []byte {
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
			salvageDroppedSSELine(ctx, s, line, true)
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

func dropSSELine(ctx context.Context, s *Session, endOfStream bool) {
	logSSELineDrop(ctx)
	s.sseLineCarry = nil
	s.sseLineDiscarding = !endOfStream
}

func logSSELineDrop(ctx context.Context) {
	log.FromContext(ctx).V(logutil.DEFAULT).Info("dropping oversized SSE line from response parsing", "limit", maxSSELineBytes)
}

// maxUsageFrameBytes caps the partial line held back while a requested usage
// frame is removed. A usage-only frame is a few hundred bytes, so a longer line
// is forwarded as it arrives rather than when its end does.
const maxUsageFrameBytes = 64 << 10

func (s *Session) dropRequestedUsageFrame(chunk []byte, endOfStream bool) []byte {
	if !s.StreamUsageRequested || !reqcommon.IsEventStream(s.Response.Headers[reqcommon.HeaderContentType]) {
		return chunk
	}
	return s.usageFrames.filter(chunk, endOfStream)
}

// usageFrameFilter removes the usage-only frame from a chat, completions or
// vLLM generate event stream, together with the blank line that ends its event.
type usageFrameFilter struct {
	carry     []byte
	passing   bool
	dropBlank bool
}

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
					// Retain the grown carry buffer so the next chunk appends in place.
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
func completeGRPCFrames(ctx context.Context, s *Session, chunk []byte, endOfStream bool) []byte {
	if s.grpcStreamCorrupted {
		return nil
	}
	if s.grpcFrameSkipRemaining > 0 {
		if uint64(len(chunk)) < s.grpcFrameSkipRemaining {
			s.grpcFrameSkipRemaining -= uint64(len(chunk))
			if endOfStream {
				s.grpcFrameSkipRemaining = 0
			}
			return nil
		}
		chunk = chunk[s.grpcFrameSkipRemaining:]
		s.grpcFrameSkipRemaining = 0
	}

	hadCarry := len(s.grpcFrameCarry) > 0
	data := chunk
	if hadCarry {
		s.grpcFrameCarry = append(s.grpcFrameCarry, chunk...)
		data = s.grpcFrameCarry
		s.grpcFrameCarry = nil
	}

	var kept []byte
	copied := false
	offset := 0
	for offset < len(data) {
		rem := data[offset:]
		if len(rem) < grpcframe.HeaderLen {
			kept, offset = finishPartialGRPCFrame(s, rem, kept, offset, len(data), offset == 0 && hadCarry, copied, endOfStream)
			break
		}
		if rem[0] != 0 {
			s.grpcStreamCorrupted = true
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
					s.grpcFrameSkipRemaining = frameLen - uint64(len(rem))
				}
				break
			}
			payload := rem[grpcframe.HeaderLen : grpcframe.HeaderLen+msgLen]
			offset += grpcframe.HeaderLen + len(payload)
			continue
		}
		if uint64(len(rem)) < frameLen {
			kept, offset = finishPartialGRPCFrame(s, rem, kept, offset, len(data), offset == 0 && hadCarry, copied, endOfStream)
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
	s *Session,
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
		s.grpcFrameCarry = rem
	default:
		s.grpcFrameCarry = bytes.Clone(rem)
	}
	return kept, offset
}

// mergeUsage folds a parsed usage block into the usage accumulated for the request.
// A zero is read as unreported and leaves the accumulated value alone.
func mergeUsage(dst *fwkrequest.Usage, src fwkrequest.Usage) {
	merged := usageTokens(*dst)
	usage.MergeTokens(&merged, usageTokens(src))
	dst.PromptTokens = merged.PromptTokens
	dst.CompletionTokens = merged.CompletionTokens
	dst.TotalTokens = merged.TotalTokens
	// MergeTokens takes src's cache count unless it is a zero and dst already
	// has one, so a merged count equal to src's can use src's details.
	if src.PromptTokenDetails != nil && merged.CachedTokens == src.PromptTokenDetails.CachedTokens {
		dst.PromptTokenDetails = src.PromptTokenDetails
	}
}

// usageTokens returns the counts of u.
func usageTokens(u fwkrequest.Usage) usage.Tokens {
	t := usage.Tokens{
		PromptTokens:     u.PromptTokens,
		CompletionTokens: u.CompletionTokens,
		TotalTokens:      u.TotalTokens,
	}
	if u.PromptTokenDetails != nil {
		t.CachedTokens = u.PromptTokenDetails.CachedTokens
		t.HasCachedTokens = true
	}
	return t
}

// mergeDisjointInput folds the input buckets of one chunk into acc and derives the
// prompt and total from them.
func mergeDisjointInput(dst *fwkrequest.Usage, acc *fwkrh.DisjointInputTokens, src fwkrh.DisjointInputTokens) {
	merged := usage.MessagesInput(*acc)
	merged.Merge(usage.MessagesInput(src))
	*acc = fwkrh.DisjointInputTokens(merged)
	if prompt := merged.PromptTokens(); prompt > 0 {
		dst.PromptTokens = prompt
	}
	dst.TotalTokens = dst.PromptTokens + dst.CompletionTokens
}

// mergeSampleCompletionTokens records the completion tokens of the samples that
// finished in one chunk and sets the completion and total tokens from the sum over
// every sample seen so far plus unindexed salvaged counts.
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

const (
	// heldResponseBytes is the size up to which the session returns a response
	// that is not streamed in one piece, at its end.
	heldResponseBytes = 64 << 10

	// maxBufferedResponseBytes caps the bytes the session buffers of a response
	// that is not streamed.
	maxBufferedResponseBytes = DefaultMaxRequestBodySize
)

// recordResponseProcessing adds the time since start to the response processing
// time. The first bytes of a response that was held count from its headers.
func (s *Session) recordResponseProcessing(start time.Time, held bool) {
	if held && !s.responseHeadersReceivedAt.IsZero() {
		s.responseProcessingDuration = time.Since(s.responseHeadersReceivedAt)
		return
	}
	s.responseProcessingDuration += time.Since(start)
}

// forwardOversizedResponse returns the bytes of a response that exceeds
// maxBufferedResponseBytes as they arrive, without buffering them. The adapter
// has passed the response status on by then, so the session cannot answer with
// an error. The model name is still rewritten. The parser sees no body, and the
// usage of a JSON body is salvaged.
func (s *Session) forwardOversizedResponse(ctx context.Context, chunk []byte, endOfStream bool) []byte {
	start := time.Now()
	first := s.ResponseSize == 0
	held := first && len(s.respBody) <= heldResponseBytes
	if first {
		metrics.RecordOversizedResponse()
		log.FromContext(ctx).V(logutil.DEFAULT).Info("forwarding an oversized response without parsing it", "limit", maxBufferedResponseBytes)
		if ct := s.Response.Headers[reqcommon.HeaderContentType]; ct == "" || isModelNameRewritableContentType(ct) {
			s.sseSalvage = newUsageSalvager(s.Parser)
		}
	}
	if len(s.respBody) > 0 {
		if held {
			chunk = append(s.respBody, chunk...)
		} else {
			s.ResponseSize += len(s.respBody)
			if s.sseSalvage != nil {
				s.sseSalvage.feed(s.respBody)
			}
		}
		s.respBody = nil
	}
	s.ResponseSize += len(chunk)
	s.observeToolCallingResponse(chunk, endOfStream, false)
	if s.sseSalvage != nil {
		s.sseSalvage.feed(chunk)
	}
	if endOfStream {
		s.responseComplete = true
		s.ResponseCompleteTimestamp = start
		s.FirstTokenTimestamp = start
		if s.sseSalvage != nil {
			s.salvagedUsage = s.sseSalvage.finish()
			s.sseSalvage = nil
		}
		s.handleResponseBodyAt(ctx, nil, true, start)
	}
	out := s.rewriteStreamedModelName(chunk, endOfStream)
	s.recordResponseProcessing(start, held)
	return out
}

const (
	responseRewriteUnset uint8 = iota
	responseRewriteAllow
	responseRewriteAllowUnlessGRPC
	responseRewriteDeny
)

func (s *Session) evalResponseRewriteState(duplicates sets.Set[string]) uint8 {
	if duplicates.Has(reqcommon.HeaderContentEncoding) || duplicates.Has(reqcommon.HeaderContentType) {
		return responseRewriteDeny
	}
	if s.Response != nil {
		if enc := strings.TrimSpace(s.Response.Headers[reqcommon.HeaderContentEncoding]); enc != "" && !strings.EqualFold(enc, "identity") {
			return responseRewriteDeny
		}
		if ct := s.Response.Headers[reqcommon.HeaderContentType]; ct != "" {
			if isModelNameRewritableContentType(ct) {
				return responseRewriteAllow
			}
			return responseRewriteDeny
		}
	}
	if s.requestIsGRPC {
		return responseRewriteDeny
	}
	return responseRewriteAllowUnlessGRPC
}

// canRewriteResponseModelName reports whether the response body can safely undergo
// JSON model-name byte replacement.
func (s *Session) canRewriteResponseModelName() bool {
	if s.TargetModelName == "" || s.IncomingModelName == "" || s.TargetModelName == s.IncomingModelName {
		return false
	}
	state := s.responseRewriteState
	if state == responseRewriteUnset {
		state = s.evalResponseRewriteState(nil)
	}
	return state == responseRewriteAllow || (state == responseRewriteAllowUnlessGRPC && s.ResponseGRPCStatus == "")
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
	const jsonSuffix = "+json"
	if len(mediaType) <= len(jsonSuffix) || !strings.EqualFold(mediaType[len(mediaType)-len(jsonSuffix):], jsonSuffix) {
		return false
	}
	slash := strings.IndexByte(mediaType, '/')
	if slash <= 0 || slash >= len(mediaType)-len(jsonSuffix)-1 ||
		strings.LastIndexByte(mediaType, '/') != slash ||
		strings.ContainsAny(mediaType, ", \t") {
		return false
	}
	if len(mediaType) > len(grpcframe.MediaType) &&
		strings.EqualFold(mediaType[:len(grpcframe.MediaType)], grpcframe.MediaType) &&
		(mediaType[len(grpcframe.MediaType)] == '+' || mediaType[len(grpcframe.MediaType)] == '-') {
		return false
	}
	return !strings.EqualFold(mediaType, "application/connect+json")
}

func (s *Session) rewriteModelName(body []byte) ([]byte, bool) {
	if len(body) == 0 || !s.canRewriteResponseModelName() {
		return body, false
	}
	if s.modelRewriter == nil {
		s.modelRewriter = &modelNameRewriter{}
	}
	return s.modelRewriter.rewrite(body, s.TargetModelName, s.IncomingModelName)
}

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

// rewriteStreamedModelName applies the model-name rewrite to one streamed response chunk,
// holding back any trailing prefix that could straddle a chunk boundary.
func (s *Session) rewriteStreamedModelName(chunk []byte, endOfStream bool) []byte {
	if !s.canRewriteResponseModelName() {
		if len(s.modelNameRewriteCarry) > 0 {
			out := s.modelNameRewriteCarry
			s.modelNameRewriteCarry = nil
			return append(out, chunk...)
		}
		return chunk
	}
	body := chunk
	if len(s.modelNameRewriteCarry) > 0 {
		body = append(append([]byte(nil), s.modelNameRewriteCarry...), chunk...)
		s.modelNameRewriteCarry = nil
	}
	if len(body) == 0 {
		return body
	}
	if s.modelRewriter == nil {
		s.modelRewriter = &modelNameRewriter{}
	}
	rewritten, _ := s.modelRewriter.rewrite(body, s.TargetModelName, s.IncomingModelName)
	if endOfStream {
		return rewritten
	}
	if len(rewritten) > 0 {
		if carry := s.modelRewriter.carryLen(rewritten, s.TargetModelName, s.IncomingModelName); carry > 0 {
			s.modelNameRewriteCarry = append([]byte(nil), rewritten[len(rewritten)-carry:]...)
			return rewritten[:len(rewritten)-carry]
		}
	}
	return rewritten
}
