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

package proxy

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/go-logr/logr"
	otelcodes "go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"golang.org/x/sync/errgroup"
	grpccodes "google.golang.org/grpc/codes"
	"google.golang.org/protobuf/encoding/protowire"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/protoscan"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

func setUnaryGeneratePath(req *http.Request) {
	req.URL.Path = vllmpb.Inference_Generate_FullMethodName
	req.URL.RawPath = ""
}

// isVLLMGenerateStream reports whether r calls the server-streaming
// vllm.Inference/GenerateStream method.
func isVLLMGenerateStream(r *http.Request) bool {
	return strings.TrimSuffix(r.URL.Path, "/") == vllmpb.Inference_GenerateStream_FullMethodName
}

// readVLLMGRPCRequest reads a single-frame vllm.Inference GenerateRequest from
// r.Body and scans its protobuf wire structure without decoding untouched fields.
func (s *Server) readVLLMGRPCRequest(r *http.Request, w http.ResponseWriter) (*vllmwire.Request, bool) {
	_, scanned, ok := s.readVLLMGRPCFrame(r, w)
	return scanned, ok
}

// readVLLMGRPCFrame is readVLLMGRPCRequest that also returns the frame as read.
func (s *Server) readVLLMGRPCFrame(r *http.Request, w http.ResponseWriter) ([]byte, *vllmwire.Request, bool) {
	logger := log.FromContext(r.Context())

	frame, code, err := grpcframe.ReadUnaryRequest(r, grpcframe.MaxPayloadLen)
	if err != nil {
		logger.V(logging.DEBUG).Info("invalid gRPC request frame", "error", err)
		grpcframe.WriteError(w, code, grpcframe.ReadErrorMessage(err))
		return nil, nil, false
	}

	scanned, err := vllmwire.ScanGenerateRequest(frame[grpcframe.HeaderLen:])
	if err != nil {
		logger.V(logging.DEBUG).Info("invalid vllm.Inference request payload", "error", err)
		grpcframe.WriteError(w, grpccodes.InvalidArgument, err.Error())
		return nil, nil, false
	}
	return frame, &scanned, true
}

// decoderOnlyVLLMGRPCRequest is decoderOnlyRequest for a vLLM gRPC request.
// A caller's do_remote_prefill makes vLLM's NIXL scheduler assert and takes
// the engine down, so the frame is rebuilt without the caller's P/D flags in
// kv.kv_transfer_params. Other keys are kept. A frame without the flags is
// forwarded as read.
func (s *Server) decoderOnlyVLLMGRPCRequest(w http.ResponseWriter, r *http.Request) (*http.Request, bool) {
	frame, scanned, ok := s.readVLLMGRPCFrame(r, w)
	if !ok {
		return r, false
	}
	params, _, err := scanned.ClientKVTransferParams()
	if err != nil {
		log.FromContext(r.Context()).V(logging.DEBUG).Info("invalid kv_transfer_params Struct in gRPC request", "error", err)
		grpcframe.WriteError(w, grpccodes.InvalidArgument, err.Error())
		return r, false
	}
	if !deletePDFlags(params) {
		return cloneRequestWithBody(r.Context(), r, frame), true
	}
	// A value the rebuild cannot encode, such as NaN, is caller input.
	if _, err := protoscan.SizeStruct(params); err != nil {
		log.FromContext(r.Context()).V(logging.DEBUG).Info("invalid kv_transfer_params value in gRPC request", "error", err)
		grpcframe.WriteError(w, grpccodes.InvalidArgument, err.Error())
		return r, false
	}
	segs, ok := s.buildLegSegmentsOrWriteError(w, r, scanned, vllmwire.LegOptions{
		Media:            vllmwire.MediaAll,
		KVTransferParams: params,
	})
	if !ok {
		return r, false
	}
	cloned := r.Clone(r.Context())
	reqcommon.SetSegmentedBody(cloned, segs)
	return cloned, true
}

func (s *Server) requestVLLMGRPC(r *http.Request, w http.ResponseWriter, p2p p2pRouting) (*vllmwire.Request, bool) {
	if p2p.grpcReq != nil {
		return p2p.grpcReq, true
	}
	return s.readVLLMGRPCRequest(r, w)
}

// prepareVLLMGRPCP2PSource extracts and validates kv_transfer_params.remote_kv_source
// from a vllm.Inference request when EPP sets x-llm-d-kv-cache-source. The
// dispatcher builds a sanitized frame only when the request bypasses P/D, EC,
// and P2P source pull.
func (s *Server) prepareVLLMGRPCP2PSource(
	w http.ResponseWriter,
	r *http.Request,
	logger logr.Logger,
	p2p p2pRouting,
) (p2pRouting, bool) {
	scanned, ok := s.readVLLMGRPCRequest(r, w)
	if !ok {
		return p2p, false
	}
	kvMap, hasKV, err := scanned.ClientKVTransferParams()
	if err != nil {
		logger.V(logging.DEBUG).Info("invalid kv_transfer_params Struct in gRPC request", "error", err)
		grpcframe.WriteError(w, grpccodes.InvalidArgument, err.Error())
		return p2p, false
	}
	if hasKV {
		raw, exists := kvMap[reqcommon.FieldRemoteKVSource]
		if !exists {
			logger.Info("warning: KV cache source header without a remote_kv_source block in the body, proceeding without a pull",
				"clientIP", r.RemoteAddr)
		} else {
			p2p.source = s.validateKVSourceBlock(logger, r.RemoteAddr, raw)
		}
	} else {
		logger.Info("warning: KV cache source header without a remote_kv_source block in the body, proceeding without a pull",
			"clientIP", r.RemoteAddr)
	}
	p2p.grpcReq = scanned
	return p2p, true
}

// rebuildSanitizedVLLMGRPCRequest clones r over a clean frame without client
// transfer params when a decoder-only request bypasses P2P source pull.
func (s *Server) rebuildSanitizedVLLMGRPCRequest(w http.ResponseWriter, r *http.Request, req *vllmwire.Request) (*http.Request, bool) {
	segs, ok := s.buildLegSegmentsOrWriteError(w, r, req, vllmwire.LegOptions{
		Media: vllmwire.MediaAll,
	})
	if !ok {
		return r, false
	}
	cloned := r.Clone(r.Context())
	reqcommon.SetSegmentedBody(cloned, segs)
	return cloned, true
}

func (s *Server) buildLegSegmentsOrWriteError(
	w http.ResponseWriter,
	r *http.Request,
	req *vllmwire.Request,
	opts vllmwire.LegOptions,
) ([][]byte, bool) {
	segs, err := req.FrameSegments(opts)
	if err != nil {
		log.FromContext(r.Context()).Error(err, "failed to build vllm.Inference leg frame")
		code := grpccodes.Internal
		if errors.Is(err, grpcframe.ErrTooLarge) {
			code = grpccodes.ResourceExhausted
		}
		grpcframe.WriteError(w, code, err.Error())
		return nil, false
	}
	return segs, true
}

// vllmPrefillOutcome holds the metadata or failure mode extracted
// from a buffered vllm.Inference prefill or encoder response.
type vllmPrefillOutcome struct {
	preparedPrompt   vllmwire.PreparedPrompt
	kvTransferParams map[string]any
	ecTransferParams map[string]any
	numCachedTokens  *uint32
	// relayError reports that upstream returned an HTTP error or a non-OK gRPC
	// status that the sidecar forwards instead of mapping to 502.
	relayError bool
}

// extractVLLMPrefillFinishInfo validates a buffered gRPC response from prefill
// or encode. PromptInfo and FinishInfo can arrive in separate frames.
func extractVLLMPrefillFinishInfo(pw *bufferedResponseWriter, prefillErr error, wantPrompt bool) (vllmPrefillOutcome, error) {
	// Overflow clears the body, so even an upstream error cannot be relayed.
	if errors.Is(prefillErr, errPrefillResponseTooLarge) {
		return vllmPrefillOutcome{}, prefillErr
	}
	if pw == nil {
		if prefillErr != nil {
			return vllmPrefillOutcome{}, prefillErr
		}
		return vllmPrefillOutcome{}, errors.New("empty upstream gRPC response")
	}
	if isHTTPError(pw.statusCode) {
		return vllmPrefillOutcome{relayError: pw.statusCode >= http.StatusContinue},
			fmt.Errorf("upstream returned HTTP status %d", pw.statusCode)
	}
	if grpcframe.HasErrorStatus(pw.headers) {
		code, _ := grpcframe.Status(pw.headers)
		return vllmPrefillOutcome{relayError: true},
			fmt.Errorf("upstream returned gRPC error status %s", code)
	}
	if prefillErr != nil {
		return vllmPrefillOutcome{}, prefillErr
	}
	// A complete gRPC response over HTTP/2 ends with grpc-status = 0.
	statusStr, hasStatus := grpcframe.Status(pw.headers)
	if !hasStatus || statusStr != grpcframe.StatusOK {
		return vllmPrefillOutcome{}, errors.New("upstream gRPC response missing OK status trailer")
	}

	raw := pw.bodyBytes()
	var lastFinish vllmwire.ResponseInfo
	var out vllmPrefillOutcome
	for len(raw) > 0 {
		payload, err := grpcframe.ParsePayload(raw)
		if err != nil {
			return vllmPrefillOutcome{}, fmt.Errorf("invalid gRPC frame in upstream response: %w", err)
		}
		raw = raw[grpcframe.HeaderLen+len(payload):]
		info, scanErr := vllmwire.ScanGenerateResponse(payload)
		if scanErr != nil {
			return vllmPrefillOutcome{}, scanErr
		}
		if wantPrompt && info.HasPromptInfo {
			out.preparedPrompt, err = info.PreparedPrompt()
			if err != nil {
				return vllmPrefillOutcome{}, fmt.Errorf("decode PromptInfo: %w", err)
			}
			wantPrompt = false
		}
		if info.HasFinishInfo {
			lastFinish = info
		}
	}
	if !lastFinish.HasFinishInfo {
		return vllmPrefillOutcome{}, errors.New("upstream gRPC response ended without FinishInfo")
	}

	var err error
	out.kvTransferParams, err = lastFinish.KVTransferParams()
	if err != nil {
		return vllmPrefillOutcome{}, fmt.Errorf("decode FinishInfo.kv_transfer_params: %w", err)
	}
	out.ecTransferParams, err = lastFinish.ECTransferParams()
	if err != nil {
		return vllmPrefillOutcome{}, fmt.Errorf("decode FinishInfo.ec_transfer_params: %w", err)
	}
	if lastFinish.HasCachedTokens {
		n := lastFinish.NumCachedTokens
		out.numCachedTokens = &n
	}
	return out, nil
}

// isRetryableVLLMPrefillFailure reports whether a failed gRPC prefill attempt
// returned a transient HTTP 502/503/504 or a trailers-only gRPC Unavailable.
// Any response that already streamed body bytes is not retried.
func isRetryableVLLMPrefillFailure(pw *bufferedResponseWriter) bool {
	if pw == nil {
		return false
	}
	if isRetryableStatus(pw.statusCode) {
		return true
	}
	if !isHTTPError(pw.statusCode) && pw.buffer.Len() == 0 {
		code, ok := grpcframe.Status(pw.headers)
		return ok && code == strconv.Itoa(int(grpccodes.Unavailable))
	}
	return false
}

// relayVLLMPrefillFailure sends a failed prefill response to the gRPC client.
// Upstream gRPC errors become trailers-only responses so partial internal
// prefill frames never reach unary or streaming clients.
func (s *Server) relayVLLMPrefillFailure(w http.ResponseWriter, r *http.Request, pw *bufferedResponseWriter, outcome vllmPrefillOutcome) {
	logger := log.FromContext(r.Context())
	if !outcome.relayError || pw == nil {
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send gRPC bad gateway error to client")
		}
		return
	}
	if isHTTPError(pw.statusCode) {
		for key, values := range pw.Header() {
			for _, v := range values {
				w.Header().Add(key, v)
			}
		}
		w.WriteHeader(pw.statusCode)
		if _, err := w.Write(pw.bodyBytes()); err != nil {
			logger.Error(err, "failed to write prefill HTTP error body to client")
		}
		return
	}

	h := w.Header()
	h.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	grpcframe.CopyStatusHeaders(h, pw.headers)
	w.WriteHeader(http.StatusOK)
}

// serveVLLMGRPCDecode proxies the decode leg through s.decoderProxy (or the
// data-parallel proxy) and rewrites FinishInfo.num_cached_tokens on the
// terminal frame when cachedTokens is set.
func (s *Server) serveVLLMGRPCDecode(
	w http.ResponseWriter,
	dreq *http.Request,
	segs [][]byte,
	cachedTokens *uint32,
) {
	reqcommon.SetSegmentedBody(dreq, segs)
	target := w
	var rw *vllmCachedTokensResponseWriter
	if cachedTokens != nil {
		rw = newVLLMCachedTokensResponseWriter(w, *cachedTokens)
		target = rw
	}
	if !s.forwardDataParallel || !s.dataParallelHandler(target, dreq, nil) {
		s.decoderProxy.ServeHTTP(target, dreq)
	}
	if rw != nil {
		rw.finish(dreq)
	}
}

// vllmCachedTokensResponseWriter rewrites FinishInfo.num_cached_tokens on the
// terminal GenerateResponse frame while streaming non-terminal frames without
// allocating.
type vllmCachedTokensResponseWriter struct {
	dst          http.ResponseWriter
	cachedTokens uint32
	statusCode   int
	wroteHeader  bool
	passthrough  bool
	buf          bytes.Buffer
}

func newVLLMCachedTokensResponseWriter(dst http.ResponseWriter, cachedTokens uint32) *vllmCachedTokensResponseWriter {
	return &vllmCachedTokensResponseWriter{dst: dst, cachedTokens: cachedTokens}
}

func (w *vllmCachedTokensResponseWriter) Header() http.Header {
	return w.dst.Header()
}

func (w *vllmCachedTokensResponseWriter) WriteHeader(statusCode int) {
	if w.wroteHeader {
		return
	}
	w.wroteHeader = true
	w.statusCode = statusCode
	if isHTTPError(statusCode) || grpcframe.HasErrorStatus(w.dst.Header()) {
		w.passthrough = true
		w.dst.WriteHeader(statusCode)
		return
	}
	w.dst.Header().Del("Content-Length")
	w.dst.WriteHeader(statusCode)
}

func (w *vllmCachedTokensResponseWriter) Write(b []byte) (int, error) {
	if !w.wroteHeader {
		w.WriteHeader(http.StatusOK)
	}
	if w.passthrough {
		return w.dst.Write(b)
	}
	total := len(b)
	_, _ = w.buf.Write(b)
	for w.buf.Len() >= grpcframe.HeaderLen {
		data := w.buf.Bytes()
		payload, err := grpcframe.ParsePayload(data)
		if err != nil {
			if data[0] != 0 {
				w.passthrough = true
				_, writeErr := w.dst.Write(data)
				w.buf.Reset()
				return total, writeErr
			}
			// Wait for the remaining bytes of this frame.
			break
		}
		frameLen := grpcframe.HeaderLen + len(payload)
		frame := data[:frameLen]
		outFrame, rwErr := vllmwire.RewriteTerminalCachedTokens(frame, w.cachedTokens)
		if rwErr != nil {
			outFrame = frame
		}
		if _, writeErr := w.dst.Write(outFrame); writeErr != nil {
			w.buf.Next(frameLen)
			return total, writeErr
		}
		w.buf.Next(frameLen)
	}
	return total, nil
}

func (w *vllmCachedTokensResponseWriter) Flush() {
	if f, ok := w.dst.(http.Flusher); ok {
		f.Flush()
	}
}

func (w *vllmCachedTokensResponseWriter) finish(r *http.Request) {
	if w.buf.Len() == 0 {
		return
	}
	_, _ = w.dst.Write(w.buf.Bytes())
	w.buf.Reset()
	if !grpcframe.HasErrorStatus(w.dst.Header()) {
		canonicalStatus := http.CanonicalHeaderKey(grpcframe.HeaderStatus)
		delete(w.dst.Header(), canonicalStatus)
		delete(w.dst.Header(), http.TrailerPrefix+canonicalStatus)
		delete(w.dst.Header(), http.TrailerPrefix+grpcframe.HeaderStatus)

		w.dst.Header().Set(http.TrailerPrefix+canonicalStatus, strconv.Itoa(int(grpccodes.Unavailable)))
		w.dst.Header().Set(http.TrailerPrefix+http.CanonicalHeaderKey(grpcframe.HeaderMessage), grpcframe.EncodeStatusMessage(reqcommon.InternalErrorMessage(errorRequestID(r))))
	}
}

type vllmNIXLSerialLeg struct {
	s       *Server
	scanned *vllmwire.Request
	p2p     p2pRouting
}

func (l *vllmNIXLSerialLeg) report(context.Context) {}

func (l *vllmNIXLSerialLeg) preparePrefill(
	w http.ResponseWriter,
	r *http.Request,
	uuidStr string,
	prefillKV map[string]any,
) (func(*http.Request), int, func(trace.Span), bool) {
	segs, ok := l.s.buildLegSegmentsOrWriteError(w, r, l.scanned, vllmwire.LegOptions{
		RequestID:        uuidStr,
		CapSingleToken:   true,
		Media:            vllmwire.MediaAll,
		PreparedPrompt:   l.p2p.preparedPrompt,
		KVTransferParams: prefillKV,
		ECTransferParams: l.p2p.ecParams,
	})
	if !ok {
		return nil, 0, nil, false
	}
	return func(preq *http.Request) {
		setUnaryGeneratePath(preq)
		reqcommon.SetSegmentedBody(preq, segs)
	}, int(reqcommon.SegmentsLen(segs)), nil, true
}

func (l *vllmNIXLSerialLeg) shouldRetryPrefill(pw *bufferedResponseWriter) bool {
	return isRetryableVLLMPrefillFailure(pw)
}

func (l *vllmNIXLSerialLeg) extractPrefill(
	w http.ResponseWriter,
	r *http.Request,
	uuidStr string,
	pw *bufferedResponseWriter,
	prefillErr error,
	prefillSpan trace.Span,
) (any, *int, *int, bool) {
	logger := log.FromContext(r.Context())
	outcome, extractErr := extractVLLMPrefillFinishInfo(pw, prefillErr, false)
	if extractErr != nil {
		observeStageError(r.Context(), routing.StagePrefill)
		logger.Error(extractErr, "gRPC prefill request failed",
			"request_id", uuidStr,
			"status", pw.statusCode,
			logBodyBytesKey, pw.buffer.Len())
		prefillSpan.SetStatus(otelcodes.Error, "prefill request failed")
		prefillSpan.End()
		l.s.relayVLLMPrefillFailure(w, r, pw, outcome)
		return nil, nil, nil, false
	}
	prefillSpan.End()

	if len(outcome.kvTransferParams) == 0 {
		logger.Info("warning: missing 'kv_transfer_params' in gRPC prefiller FinishInfo")
	}
	var pKVAny any
	if outcome.kvTransferParams != nil {
		pKVAny = outcome.kvTransferParams
	}
	var cachedTokens *int
	if outcome.numCachedTokens != nil && len(outcome.kvTransferParams) > 0 {
		c := int(*outcome.numCachedTokens)
		cachedTokens = &c
	}
	// The gRPC FinishInfo reports no cache-write count, so none applies: the
	// decode worker's own usage reaches the client unchanged.
	return pKVAny, cachedTokens, nil, true
}

func (l *vllmNIXLSerialLeg) streamingEnabled(r *http.Request) bool {
	return isVLLMGenerateStream(r)
}

func (l *vllmNIXLSerialLeg) prepareDecode(
	w http.ResponseWriter,
	r *http.Request,
	dreq *http.Request,
	uuidStr string,
	pKVTransferParams any,
) (
	func(http.ResponseWriter, *int, *int, bool) (http.ResponseWriter, func() error),
	func(trace.Span),
	func(http.ResponseWriter, *http.Request),
	int,
	bool,
) {
	kvParams, _ := pKVTransferParams.(map[string]any)
	// Decode computes the prompt tokens the KV does not cover, which can need
	// the client media. Only pulled remote blocks are known to cover the whole
	// prompt, and decode still recomputes the last token.
	prepared := l.p2p.preparedPrompt
	ids, _ := kvParams[reqcommon.FieldRemoteBlockIDs].([]any)
	switch {
	case prepared == nil, l.s.config.MoRIIOWriteMode:
		prepared = nil
	case len(ids) == 0:
		log.FromContext(r.Context()).V(logging.DEFAULT).Info(
			"KV-NIXL prefill returned no remote blocks, falling back to full media", "requestID", uuidStr)
		prepared = nil
	case prepared.LastTokenNeedsMedia():
		log.FromContext(r.Context()).V(logging.DEFAULT).Info(
			"last prompt token needs media, falling back to full media", "requestID", uuidStr)
		prepared = nil
	}
	segs, ok := l.s.buildLegSegmentsOrWriteError(w, r, l.scanned, vllmwire.LegOptions{
		RequestID:        uuidStr,
		CapSingleToken:   false,
		Media:            vllmwire.MediaAll,
		PreparedPrompt:   prepared,
		KVTransferParams: kvParams,
	})
	if !ok {
		return nil, nil, nil, 0, false
	}
	contentLen := reqcommon.SetSegmentedBody(dreq, segs)
	wrapWriter := func(dst http.ResponseWriter, cachedTokens, _ *int, _ bool) (http.ResponseWriter, func() error) {
		if cachedTokens == nil || *cachedTokens < 0 {
			return dst, func() error { return nil }
		}
		rw := newVLLMCachedTokensResponseWriter(dst, uint32(*cachedTokens)) //#nosec G115 -- guarded by cachedTokens >= 0 and sourced from uint32
		return rw, func() error {
			rw.finish(dreq)
			return nil
		}
	}
	dispatch := func(decodeWriter http.ResponseWriter, dreq *http.Request) {
		l.s.decoderProxy.ServeHTTP(decodeWriter, dreq)
	}
	return wrapWriter, nil, dispatch, int(contentLen), true
}

type vllmNIXLParallelLeg struct {
	s       *Server
	psegs   [][]byte
	dsegs   [][]byte
	outcome vllmPrefillOutcome
}

func (l *vllmNIXLParallelLeg) preparePrefill(preq *http.Request, _ trace.Span) int {
	setUnaryGeneratePath(preq)
	return int(reqcommon.SetSegmentedBody(preq, l.psegs))
}

func (l *vllmNIXLParallelLeg) prepareDecode(dreq *http.Request) int {
	return int(reqcommon.SetSegmentedBody(dreq, l.dsegs))
}

func (l *vllmNIXLParallelLeg) observeDecodeSpan(trace.Span) {}

func (l *vllmNIXLParallelLeg) checkPrefill(pw *bufferedResponseWriter) (bool, error) {
	outcome, err := extractVLLMPrefillFinishInfo(pw, nil, false)
	l.outcome = outcome
	return err != nil, err
}

func (l *vllmNIXLParallelLeg) decodeWriter(w http.ResponseWriter, dreq *http.Request, _ string, _ *bufferedResponseWriter) (http.ResponseWriter, func() error) {
	if len(l.outcome.kvTransferParams) == 0 || l.outcome.numCachedTokens == nil {
		return w, nil
	}
	rw := newVLLMCachedTokensResponseWriter(w, *l.outcome.numCachedTokens)
	return rw, func() error {
		rw.finish(dreq)
		return nil
	}
}

func (l *vllmNIXLParallelLeg) relayPrefillFailure(w http.ResponseWriter, r *http.Request, uuidStr string, pw *bufferedResponseWriter, err error) {
	logger := log.FromContext(r.Context())
	status := 0
	bodyBytes := 0
	if pw != nil {
		status = pw.statusCode
		bodyBytes = pw.buffer.Len()
	}
	logger.Info("concurrent-dispatch: gRPC prefill failed, aborting decode",
		"request_id", uuidStr, "p_status", status, logBodyBytesKey, bodyBytes)
	outcome, _ := extractVLLMPrefillFinishInfo(pw, err, false)
	l.s.relayVLLMPrefillFailure(w, r, pw, outcome)
}

// handleNIXLV2VLLMGRPC orchestrates NIXLv2 P/D disaggregation over vllm.Inference
// using the shared serial and parallel NIXLv2 orchestrators.
func (s *Server) handleNIXLV2VLLMGRPC(w http.ResponseWriter, r *http.Request, prefillPodHostPort string, p2p p2pRouting) {
	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running NIXL protocol V2 over gRPC", "url", prefillPodHostPort, "path", r.URL.Path)

	scanned, ok := s.requestVLLMGRPC(r, w, p2p)
	if !ok {
		return
	}
	source := p2p.pullSource(logger)

	uuidStr, transferKey, err := s.nixlRequestID(r)
	if err != nil {
		logger.Error(err, "failed to generate request ID")
		_ = errorBadGateway(w, r)
		return
	}

	if s.config.MoRIIOParallelDispatch && s.config.MoRIIOWriteMode {
		dpRank, prefillKV, decodeKV := s.buildNIXLV2ParallelKVParams(r, uuidStr, transferKey, prefillPodHostPort, source)
		psegs, pok := s.buildLegSegmentsOrWriteError(w, r, scanned, vllmwire.LegOptions{
			RequestID:        uuidStr,
			CapSingleToken:   true,
			Media:            vllmwire.MediaAll,
			PreparedPrompt:   p2p.preparedPrompt,
			KVTransferParams: prefillKV,
			ECTransferParams: p2p.ecParams,
		})
		if !pok {
			return
		}
		dsegs, dok := s.buildLegSegmentsOrWriteError(w, r, scanned, vllmwire.LegOptions{
			RequestID:        uuidStr,
			CapSingleToken:   false,
			Media:            vllmwire.MediaAll,
			KVTransferParams: decodeKV,
		})
		if !dok {
			return
		}
		s.executeNIXLV2WriteParallel(w, r, uuidStr, prefillPodHostPort, dpRank, &vllmNIXLParallelLeg{
			s:     s,
			psegs: psegs,
			dsegs: dsegs,
		})
		return
	}

	s.runNIXLV2Serial(w, r, uuidStr, transferKey, prefillPodHostPort, source, &vllmNIXLSerialLeg{
		s:       s,
		scanned: scanned,
		p2p:     p2p,
	})
}

// handleMooncakeVLLMGRPC orchestrates Mooncake concurrent P/D over vllm.Inference.
func (s *Server) handleMooncakeVLLMGRPC(w http.ResponseWriter, r *http.Request, prefillPodHostPort string, p2p p2pRouting) {
	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running Mooncake protocol over gRPC", "url", prefillPodHostPort)

	scanned, ok := s.requestVLLMGRPC(r, w, p2p)
	if !ok {
		return
	}

	dpRank, prefillKV, decodeKV, err := s.prepareMooncakeKVParams(r.Context(), prefillPodHostPort)
	if err != nil {
		failMooncakeBootstrap(w, r, prefillPodHostPort, err)
		return
	}

	psegs, pok := s.buildLegSegmentsOrWriteError(w, r, scanned, vllmwire.LegOptions{
		CapSingleToken:   true,
		Media:            vllmwire.MediaAll,
		PreparedPrompt:   p2p.preparedPrompt,
		KVTransferParams: prefillKV,
		ECTransferParams: p2p.ecParams,
	})
	if !pok {
		return
	}
	dsegs, dok := s.buildLegSegmentsOrWriteError(w, r, scanned, vllmwire.LegOptions{
		CapSingleToken:   false,
		Media:            vllmwire.MediaAll,
		KVTransferParams: decodeKV,
	})
	if !dok {
		return
	}

	writer, evictIfFailed := s.trackMooncakeEngineMap(r.Context(), w, prefillPodHostPort)
	defer evictIfFailed()
	s.runConcurrentPD(writer, r, nil, nil, prefillPodHostPort, constants.KVConnectorMooncake, isVLLMGenerateStream(r), func(prefillReq, decodeReq *http.Request) {
		setUnaryGeneratePath(prefillReq)
		prefillReq.Header.Set(routing.DataParallelRankHeader, dpRank)
		reqcommon.SetSegmentedBody(prefillReq, psegs)
		reqcommon.SetSegmentedBody(decodeReq, dsegs)
	}, nil)
}

type vllmSequentialPDLeg struct {
	s            *Server
	connector    string
	psegs        [][]byte
	dsegs        [][]byte
	cachedTokens *uint32
}

func (l *vllmSequentialPDLeg) report(context.Context) {}

func (l *vllmSequentialPDLeg) runPrefill(
	prefillCtx context.Context,
	prefillHandler http.Handler,
	pw *bufferedResponseWriter,
	r *http.Request,
	_ trace.Span,
) error {
	preq := r.Clone(prefillCtx)
	setPrefillDPRank(preq)
	setUnaryGeneratePath(preq)
	reqcommon.SetSegmentedBody(preq, l.psegs)
	return servePrefill(prefillHandler, pw, preq)
}

func (l *vllmSequentialPDLeg) completePrefill(
	prefillCtx context.Context,
	w http.ResponseWriter,
	r *http.Request,
	pw *bufferedResponseWriter,
	prefillErr error,
	prefillSpan trace.Span,
) bool {
	// A client that disconnects before the prefill response makes the prefill
	// proxy answer gRPC Unavailable itself, which is not a prefill failure.
	if prefillCtx.Err() != nil && (prefillErr != nil || prefillAttemptFailed(pw)) {
		prefillSpan.End()
		return false
	}
	outcome, extractErr := extractVLLMPrefillFinishInfo(pw, prefillErr, false)
	if extractErr != nil {
		observeStageError(r.Context(), routing.StagePrefill)
		prefillSpan.SetStatus(otelcodes.Error, "prefill request failed")
		prefillSpan.End()
		log.FromContext(r.Context()).Error(extractErr, "sequential gRPC prefill failed",
			"connector", l.connector, "status", pw.statusCode)
		l.s.relayVLLMPrefillFailure(w, r, pw, outcome)
		return false
	}
	prefillSpan.End()
	l.cachedTokens = outcome.numCachedTokens
	return true
}

func (l *vllmSequentialPDLeg) serveDecode(
	decodeCtx context.Context,
	decodeWriter http.ResponseWriter,
	r *http.Request,
	_ trace.Span,
) {
	l.s.serveVLLMGRPCDecode(decodeWriter, r.Clone(decodeCtx), l.dsegs, l.cachedTokens)
}

// handleP2PVLLMGRPC orchestrates OffloadingConnector P2P sequential P/D over vllm.Inference.
func (s *Server) handleP2PVLLMGRPC(w http.ResponseWriter, r *http.Request, prefillPodHostPort string, p2p p2pRouting) {
	logger := log.FromContext(r.Context())
	if p2p.prefill == nil {
		err := fmt.Errorf("request header %s is absent or not a host:port with a TCP port; the EPP must run p2p-source-producer with prefillProfileName matching the disaggregation prefill profile", routing.KVCachePrefillHeader)
		logger.Error(err, "cannot build the decode request", "prefill_host", routing.ExtractHost(prefillPodHostPort))
		_ = errorInternalServerError(w, r, err)
		return
	}

	scanned, ok := s.requestVLLMGRPC(r, w, p2p)
	if !ok {
		return
	}
	source := p2p.pullSource(logger)
	kvRequestID := newUUID()

	prefillKV := reqcommon.RemoteDecoderParams(kvRequestID)
	addP2PPullToPrefill(prefillKV, source)
	decodeKV := reqcommon.RemotePrefillerParams(kvRequestID, p2p.prefill.host, p2p.prefill.port)

	reqIDOverride := ""
	if scanned.RequestID() == "" {
		reqIDOverride = kvRequestID
	}

	psegs, pok := s.buildLegSegmentsOrWriteError(w, r, scanned, vllmwire.LegOptions{
		RequestID:        reqIDOverride,
		CapSingleToken:   true,
		Media:            vllmwire.MediaAll,
		PreparedPrompt:   p2p.preparedPrompt,
		KVTransferParams: prefillKV,
		ECTransferParams: p2p.ecParams,
	})
	if !pok {
		return
	}
	dsegs, dok := s.buildLegSegmentsOrWriteError(w, r, scanned, vllmwire.LegOptions{
		RequestID:        reqIDOverride,
		CapSingleToken:   false,
		Media:            vllmwire.MediaAll,
		KVTransferParams: decodeKV,
	})
	if !dok {
		return
	}

	s.runSequentialPD(w, r, prefillPodHostPort, constants.KVConnectorOffloading, &vllmSequentialPDLeg{
		s:         s,
		connector: constants.KVConnectorOffloading,
		psegs:     psegs,
		dsegs:     dsegs,
	})
}

// decodeWithP2PSourceVLLMGRPC serves a decoder-only vllm.Inference request with
// kv_transfer_params rebuilt as {remote_kv_source: source}.
func (s *Server) decodeWithP2PSourceVLLMGRPC(w http.ResponseWriter, r *http.Request, p2p p2pRouting) {
	logger := log.FromContext(r.Context())
	scanned, ok := s.requestVLLMGRPC(r, w, p2p)
	if !ok {
		return
	}
	source := p2p.source
	decodeKV := map[string]any{reqcommon.FieldRemoteKVSource: source.params()}

	logger.Info("running P2P source protocol over gRPC",
		"kv_request_id", source.kvRequestID,
		"p2p_source", source.String())

	dsegs, dok := s.buildLegSegmentsOrWriteError(w, r, scanned, vllmwire.LegOptions{
		CapSingleToken:   false,
		Media:            vllmwire.MediaAll,
		PreparedPrompt:   p2p.preparedPrompt,
		KVTransferParams: decodeKV,
		ECTransferParams: p2p.ecParams,
	})
	if !dok {
		return
	}
	s.serveVLLMGRPCDecode(w, r.Clone(r.Context()), dsegs, nil)
}

// handleSharedStorageVLLMGRPC orchestrates shared-storage sequential P/D over vllm.Inference.
func (s *Server) handleSharedStorageVLLMGRPC(w http.ResponseWriter, r *http.Request, prefillPodHostPort string, p2p p2pRouting) {
	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running Shared Storage protocol over gRPC", "url", prefillPodHostPort)

	scanned, ok := s.requestVLLMGRPC(r, w, p2p)
	if !ok {
		return
	}

	reqIDOverride := ""
	if scanned.RequestID() == "" {
		reqIDOverride = newUUID()
	}

	psegs, pok := s.buildLegSegmentsOrWriteError(w, r, scanned, vllmwire.LegOptions{
		RequestID:        reqIDOverride,
		CapSingleToken:   true,
		Media:            vllmwire.MediaAll,
		PreparedPrompt:   p2p.preparedPrompt,
		ECTransferParams: p2p.ecParams,
	})
	if !pok {
		return
	}
	dsegs, dok := s.buildLegSegmentsOrWriteError(w, r, scanned, vllmwire.LegOptions{
		RequestID:      reqIDOverride,
		CapSingleToken: false,
		Media:          vllmwire.MediaAll,
	})
	if !dok {
		return
	}

	s.runSequentialPD(w, r, prefillPodHostPort, constants.KVConnectorSharedStorage, &vllmSequentialPDLeg{
		s:         s,
		connector: constants.KVConnectorSharedStorage,
		psegs:     psegs,
		dsegs:     dsegs,
	})
}

// vllmEncoderPlan holds the validated multimodal prompt layout for EC gRPC dispatch.
type vllmEncoderPlan struct {
	items          []vllmwire.MediaItem
	hasFeatures    bool
	promptTokenIDs []uint32
	subTokenIDs    [][]uint32
}

// prepareVLLMEncoderPlan validates multimodal prompt requirements for gRPC EC
// disaggregation. Preprocessed features items slice prompt token_ids using
// offset and length. Raw media items use one full-prompt encode request.
func prepareVLLMEncoderPlan(scanned *vllmwire.Request) (vllmEncoderPlan, error) {
	items, err := scanned.MediaItems()
	if err != nil {
		return vllmEncoderPlan{}, err
	}
	if len(items) == 0 {
		return vllmEncoderPlan{}, nil
	}
	if scanned.Prompt != vllmwire.PromptTokenIDs {
		return vllmEncoderPlan{}, errors.New("multimodal vllm.Inference requests require prompt token_ids")
	}
	promptTokenIDs, err := scanned.TokenIDs()
	if err != nil {
		return vllmEncoderPlan{}, err
	}
	if len(promptTokenIDs) == 0 {
		return vllmEncoderPlan{}, errors.New("multimodal vllm.Inference requests require non-empty prompt token_ids")
	}

	hasFeatures := items[0].HasFeatures
	for i := 1; i < len(items); i++ {
		if items[i].HasFeatures != hasFeatures {
			return vllmEncoderPlan{}, errors.New("cannot mix raw media and preprocessed features in media")
		}
	}

	plan := vllmEncoderPlan{
		items:       items,
		hasFeatures: hasFeatures,
	}
	if !hasFeatures {
		return plan, nil
	}

	plan.promptTokenIDs = promptTokenIDs
	plan.subTokenIDs = make([][]uint32, len(items))
	for i, item := range items {
		// EncoderSubFrame places the item at FeaturesOffset=1 after bosToken, so
		// placeholder spans must have positive length.
		ids, err := item.EncoderTokenIDs(promptTokenIDs)
		if err != nil {
			return vllmEncoderPlan{}, fmt.Errorf("media[%d]: %w", i, err)
		}
		plan.subTokenIDs[i] = ids
	}
	return plan, nil
}

// fanoutVLLMEncoder dispatches unary /vllm.Inference/Generate encoder requests.
// Preprocessed features items fan out one sub-request per item across
// encoderHostPorts. Raw media items send one full-prompt request so models
// with start and end markers see every placeholder paired with its media item.
func (s *Server) fanoutVLLMEncoder(
	ctx context.Context,
	baseReq *http.Request,
	scanned *vllmwire.Request,
	plan vllmEncoderPlan,
	encoderHostPorts []string,
	requestID string,
	prepareItemEC func(idx int) map[string]any,
	prepareBatchEC func() map[string]any,
	perItem func(idx int, outcome vllmPrefillOutcome) error,
	onBatch func(outcome vllmPrefillOutcome) error,
) (*vllmwire.PreparedPrompt, error) {
	if !plan.hasFeatures {
		targetHost := encoderHostPorts[0]
		encoderHandler, err := s.encoderProxyHandler(targetHost)
		if err != nil {
			return nil, fmt.Errorf("create encoder handler for %s: %w", targetHost, err)
		}
		var ecParams map[string]any
		if prepareBatchEC != nil {
			ecParams = prepareBatchEC()
		}
		subReqID := requestID + "-mm-0"
		segs, err := scanned.FrameSegments(vllmwire.LegOptions{
			RequestID:             subReqID,
			CapSingleToken:        true,
			RequestPromptTokenIDs: true,
			RequestPromptMedia:    true,
			Media:                 vllmwire.MediaAll,
			ECTransferParams:      ecParams,
		})
		if err != nil {
			return nil, fmt.Errorf("build raw media encoder frame: %w", err)
		}
		subReq := baseReq.Clone(ctx)
		// The rank header of the client request names a rank of the decode worker.
		subReq.Header.Del(routing.DataParallelRankHeader)
		setUnaryGeneratePath(subReq)
		reqcommon.SetSegmentedBody(subReq, segs)
		subReq.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
		subReq.Header.Set(reqcommon.RequestIDHeaderKey, subReqID)

		pw := &bufferedResponseWriter{}
		runErr := servePrefill(encoderHandler, pw, subReq)
		outcome, extractErr := extractVLLMPrefillFinishInfo(pw, runErr, true)
		if extractErr != nil {
			return nil, fmt.Errorf("encoder %s failed: %w", targetHost, extractErr)
		}
		if onBatch != nil {
			if err := onBatch(outcome); err != nil {
				return nil, err
			}
		}
		h := outcome.preparedPrompt
		// A vLLM without PromptInfo.media returns the expanded token IDs alone.
		if len(h.TokenIDsPacked) == 0 || len(h.MediaBodies) == 0 {
			log.FromContext(ctx).V(logging.DEFAULT).Info("encoder returned no prepared prompt, falling back to full media",
				"requestID", requestID, "hasTokenIDs", len(h.TokenIDsPacked) > 0, "mediaItems", len(h.MediaBodies))
			return nil, nil //nolint:nilnil // The caller sends the client prompt and media.
		}
		return &h, nil
	}

	grp, grpCtx := errgroup.WithContext(ctx)
	numEncoders := len(encoderHostPorts)
	one := uint64(1)
	collected := make([][]byte, len(plan.items))

	for idx, item := range plan.items {
		grp.Go(func() error {
			targetHost := encoderHostPorts[idx%numEncoders]
			encoderHandler, err := s.encoderProxyHandler(targetHost)
			if err != nil {
				return fmt.Errorf("create encoder handler for %s: %w", targetHost, err)
			}
			var ecParams map[string]any
			if prepareItemEC != nil {
				ecParams = prepareItemEC(idx)
			}
			subReqID := fmt.Sprintf("%s-mm-%d", requestID, idx)
			frame, err := scanned.EncoderSubFrame(vllmwire.EncoderSubFrameOptions{
				RequestID:          subReqID,
				TokenIDs:           plan.subTokenIDs[idx],
				Item:               item,
				FeaturesOffset:     &one,
				RequestPromptMedia: true,
				ECTransferParams:   ecParams,
			})
			if err != nil {
				return fmt.Errorf("build encoder frame for item %d: %w", idx, err)
			}

			subReq := cloneRequestWithBody(grpCtx, baseReq, frame)
			subReq.Header.Del(routing.DataParallelRankHeader)
			setUnaryGeneratePath(subReq)
			subReq.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
			subReq.Header.Set(reqcommon.RequestIDHeaderKey, subReqID)

			pw := &bufferedResponseWriter{}
			runErr := servePrefill(encoderHandler, pw, subReq)
			outcome, extractErr := extractVLLMPrefillFinishInfo(pw, runErr, true)
			if extractErr != nil {
				return fmt.Errorf("encoder %s failed for item %d: %w", targetHost, idx, extractErr)
			}
			if encoded, ok := encodedFeaturesItem(&outcome.preparedPrompt, item); ok {
				collected[idx] = encoded.RewrittenBody("", &item.Offset)
			}
			if perItem != nil {
				return perItem(idx, outcome)
			}
			return nil
		})
	}
	if err := grp.Wait(); err != nil {
		return nil, err
	}
	if missing := slices.IndexFunc(collected, func(b []byte) bool { return b == nil }); missing >= 0 {
		log.FromContext(ctx).V(logging.DEFAULT).Info("encoder returned no prepared media item, falling back to full media",
			"requestID", requestID, "item", missing)
		return nil, nil //nolint:nilnil // The caller sends the client prompt and media.
	}
	// Preprocessed features carry their placeholder spans, so the client
	// token IDs are already expanded.
	packed := make([]byte, 0, len(plan.promptTokenIDs))
	for _, id := range plan.promptTokenIDs {
		packed = protowire.AppendVarint(packed, uint64(id))
	}
	return &vllmwire.PreparedPrompt{TokenIDsPacked: packed, MediaBodies: collected}, nil
}

// encodedFeaturesItem returns the one media item an encoder returned for the
// client features item sent. A different length would misalign the item with
// the client token IDs.
func encodedFeaturesItem(prompt *vllmwire.PreparedPrompt, sent vllmwire.MediaItem) (vllmwire.MediaItem, bool) {
	items, err := prompt.MediaItems()
	if err != nil || len(items) != 1 || items[0].Length != sent.Length {
		return vllmwire.MediaItem{}, false
	}
	return items[0], true
}

// handleECSharedStorageVLLMGRPC primes the encoder cache over vllm.Inference
// before forwarding to the configured P/D connector or local decoder.
func (s *Server) handleECSharedStorageVLLMGRPC(
	w http.ResponseWriter,
	r *http.Request,
	prefillEndPoint string,
	encodeEndPoints []string,
	p2p p2pRouting,
) {
	logger := log.FromContext(r.Context())
	scanned, ok := s.requestVLLMGRPC(r, w, p2p)
	if !ok {
		return
	}
	requestID, ok := s.newECRequestID(w, r)
	if !ok {
		return
	}

	if len(encodeEndPoints) > 0 && scanned.HasMedia() {
		plan, err := prepareVLLMEncoderPlan(scanned)
		if err != nil {
			grpcframe.WriteError(w, grpccodes.InvalidArgument, err.Error())
			return
		}
		encodeStart := time.Now()
		p2p.preparedPrompt, err = s.fanoutVLLMEncoder(r.Context(), r, scanned, plan, encodeEndPoints, requestID, nil, nil, nil, nil)
		if err != nil {
			// A client that disconnects during encode fails it without an
			// encoder failure: the encoder proxy answers gRPC Unavailable itself.
			if r.Context().Err() != nil {
				logger.V(logging.DEFAULT).Info("client disconnected during encode", "requestID", requestID)
				return
			}
			observeStageError(r.Context(), routing.StageEncode)
			logger.Error(err, "gRPC encoder primer failed", "requestID", requestID)
			_ = errorBadGateway(w, r)
			return
		}
		observeStageDuration(r.Context(), routing.StageEncode, time.Since(encodeStart))
	}

	s.runVLLMGRPCPDPipeline(w, r, scanned, prefillEndPoint, requestID, p2p)
}

// vllmECNIXLCoversPrompt reports whether params carries a descriptor for every
// media item in prompt under features.identifier, the key the consumer reads.
func vllmECNIXLCoversPrompt(params map[string]any, prompt *vllmwire.PreparedPrompt) bool {
	if len(params) == 0 {
		return false
	}
	items, err := prompt.MediaItems()
	if err != nil {
		return false
	}
	for _, item := range items {
		if !hasNonEmptyMapEntry(params, string(item.Identifier)) {
			return false
		}
	}
	return true
}

// alignVLLMMooncakePrompt aligns Mooncake transfer items to PromptInfo.media
// placeholder-offset order and verifies every prompt item has a descriptor.
func alignVLLMMooncakePrompt(params map[string]any, prompt *vllmwire.PreparedPrompt, items []ecMooncakeItem) ([]map[string]any, bool) {
	if len(params) == 0 || len(items) != len(prompt.MediaBodies) {
		return nil, false
	}
	promptItems, err := prompt.MediaItems()
	if err != nil {
		return nil, false
	}
	queues := make(map[string][]ecMooncakeItem, len(items))
	for _, it := range items {
		if it.ecMMHash != "" {
			queues[it.ecMMHash] = append(queues[it.ecMMHash], it)
		}
	}
	ordered := make([]map[string]any, 0, len(promptItems))
	for _, item := range promptItems {
		// The consumer resolves ec_items[].mm_hash against features.identifier.
		key := string(item.Identifier)
		if !hasNonEmptyMapEntry(params, key) || len(queues[key]) == 0 {
			return nil, false
		}
		matched := queues[key][0]
		queues[key] = queues[key][1:]
		ordered = append(ordered, matched.transferItem())
	}
	return ordered, true
}

func hasNonEmptyMapEntry(m map[string]any, key string) bool {
	if key == "" {
		return false
	}
	desc, _ := m[key].(map[string]any)
	return len(desc) > 0
}

// handleECNIXLVLLMGRPC dispatches encoder requests over vllm.Inference, merges
// FinishInfo.ec_transfer_params, and forwards to P/D or decode.
func (s *Server) handleECNIXLVLLMGRPC(
	w http.ResponseWriter,
	r *http.Request,
	prefillEndPoint string,
	encodeEndPoints []string,
	p2p p2pRouting,
) {
	logger := log.FromContext(r.Context())
	scanned, ok := s.requestVLLMGRPC(r, w, p2p)
	if !ok {
		return
	}
	requestID, ok := s.newECRequestID(w, r)
	if !ok {
		return
	}

	if len(encodeEndPoints) > 0 && scanned.HasMedia() {
		plan, err := prepareVLLMEncoderPlan(scanned)
		if err != nil {
			grpcframe.WriteError(w, grpccodes.InvalidArgument, err.Error())
			return
		}
		params := make(map[string]any)
		var paramsMu sync.Mutex
		collect := func(outcome vllmPrefillOutcome) error {
			if len(outcome.ecTransferParams) == 0 {
				return nil
			}
			paramsMu.Lock()
			defer paramsMu.Unlock()
			// For repeated features.identifier values, any encoder that
			// encoded the item can serve the pull.
			maps.Copy(params, outcome.ecTransferParams)
			return nil
		}
		encodeStart := time.Now()
		p2p.preparedPrompt, err = s.fanoutVLLMEncoder(
			r.Context(),
			r,
			scanned,
			plan,
			encodeEndPoints,
			requestID,
			nil,
			nil,
			func(_ int, outcome vllmPrefillOutcome) error { return collect(outcome) },
			collect,
		)
		if err != nil {
			// A client that disconnects during encode fails it without an
			// encoder failure: the encoder proxy answers gRPC Unavailable itself.
			if r.Context().Err() != nil {
				logger.V(logging.DEFAULT).Info("client disconnected during encode", "requestID", requestID)
				return
			}
			observeStageError(r.Context(), routing.StageEncode)
			logger.Error(err, "gRPC EC-NIXL encoder failed", "requestID", requestID)
			_ = errorBadGateway(w, r)
			return
		}
		observeStageDuration(r.Context(), routing.StageEncode, time.Since(encodeStart))
		switch {
		case p2p.preparedPrompt != nil && !vllmECNIXLCoversPrompt(params, p2p.preparedPrompt):
			logger.V(logging.DEFAULT).Info("EC-NIXL descriptors do not cover the prepared prompt, falling back to full media",
				"requestID", requestID, "items", len(plan.items))
			// The consumer loads the covered items and encodes the rest.
			p2p.preparedPrompt = nil
			if len(params) > 0 {
				p2p.ecParams = params
			}
		case len(params) > 0:
			p2p.ecParams = params
		default:
			logger.Info("warning: no gRPC encoder response carried ec_transfer_params, forwarding without it",
				"requestID", requestID, "items", len(plan.items))
		}
	}

	s.runVLLMGRPCPDPipeline(w, r, scanned, prefillEndPoint, requestID, p2p)
}

// matchVLLMMooncakeItems records the encoder entry reported for each item and
// leaves an item without one unmatched. Ambiguous, conflicting, or malformed
// entries fail.
func matchVLLMMooncakeItems(items []ecMooncakeItem, params map[string]any) error {
	if len(params) == 0 {
		return nil
	}
	byTransfer := make(map[string]string, len(params))
	for key, value := range params {
		entry, _ := value.(map[string]any)
		id, _ := entry[ecMooncakeFieldTransferID].(string)
		if id == "" {
			continue
		}
		if _, exists := byTransfer[id]; exists {
			return errors.New("ambiguous encoder transfer_id")
		}
		byTransfer[id] = key
	}
	// Duplicate raw items share a UUID and map key, so vLLM's request_finished
	// overwrites the single entry's transfer_id with the last duplicate's ID.
	ownerByTransfer := make(map[string]string, len(items))
	for _, it := range items {
		if it.transferID != "" {
			ownerByTransfer[it.transferID] = it.uuid
		}
	}
	for i := range items {
		item := &items[i]
		key := byTransfer[item.transferID]
		if key == "" && item.uuid != "" {
			for _, candidate := range []string{item.uuid, "uuid:" + item.uuid} {
				if _, ok := params[candidate]; ok {
					if key != "" {
						return fmt.Errorf("ambiguous encoder UUID for item %d", i)
					}
					key = candidate
				}
			}
		}
		if key == "" && len(items) == 1 && len(params) == 1 {
			for k := range params {
				key = k
			}
		}
		if key == "" {
			continue
		}
		reported, ok := params[key].(map[string]any)
		if !ok {
			return fmt.Errorf("encoder ec_transfer_params entry for item %d is %T, want map", i, params[key])
		}
		if id, _ := reported[ecMooncakeFieldTransferID].(string); id != "" && id != item.transferID {
			if item.uuid == "" || ownerByTransfer[id] != item.uuid {
				return fmt.Errorf("conflicting encoder transfer_id for item %d", i)
			}
		}
		item.ecMMHash, item.reported = key, reported
	}
	return nil
}

// handleECMooncakeVLLMGRPC dispatches encoder pushes over vllm.Inference for
// ECMooncakeConnector and forwards ec_transfer_params to the EC consumer.
func (s *Server) handleECMooncakeVLLMGRPC(
	w http.ResponseWriter,
	r *http.Request,
	prefillEndPoint string,
	encodeEndPoints []string,
	p2p p2pRouting,
) {
	logger := log.FromContext(r.Context())
	scanned, ok := s.requestVLLMGRPC(r, w, p2p)
	if !ok {
		return
	}
	requestID, ok := s.newECRequestID(w, r)
	if !ok {
		return
	}

	if len(encodeEndPoints) > 0 && scanned.HasMedia() {
		plan, err := prepareVLLMEncoderPlan(scanned)
		if err != nil {
			grpcframe.WriteError(w, grpccodes.InvalidArgument, err.Error())
			return
		}
		consumerZMQ, zmqErr := s.ecMooncakeConsumerZMQ(prefillEndPoint)
		if zmqErr != nil {
			observeStageError(r.Context(), routing.StageEncode)
			logger.Error(zmqErr, "gRPC EC-Mooncake consumer address missing", "requestID", requestID)
			_ = errorBadGateway(w, r)
			return
		}

		mcItems := make([]ecMooncakeItem, len(plan.items))
		needsUUID := false
		for i, item := range plan.items {
			id := item.UUID
			if !item.HasFeatures && id == "" {
				id = item.ContentDigest()
				needsUUID = true
			}
			mcItems[i] = ecMooncakeItem{uuid: id, transferID: newUUID()}
		}

		// Legacy consumers must see the same raw media UUIDs as the encoder.
		if needsUUID {
			rewritten := make([][]byte, len(plan.items))
			for i, item := range plan.items {
				rewritten[i] = item.Body
				if item.UUID == "" {
					rewritten[i] = item.RewrittenBody(mcItems[i].uuid, nil)
				}
			}
			if err := scanned.SetMediaBodies(rewritten); err != nil {
				grpcframe.WriteError(w, grpccodes.Internal, err.Error())
				return
			}
		}

		prepareItemEC := func(idx int) map[string]any {
			return map[string]any{
				ecMooncakeFieldConsumerZMQ: consumerZMQ,
				ecMooncakeFieldItems: []map[string]any{
					{ecMooncakeFieldTransferID: mcItems[idx].transferID},
				},
			}
		}
		prepareBatchEC := func() map[string]any {
			items := make([]map[string]any, len(mcItems))
			for i := range mcItems {
				items[i] = map[string]any{ecMooncakeFieldTransferID: mcItems[i].transferID}
			}
			return map[string]any{
				ecMooncakeFieldConsumerZMQ: consumerZMQ,
				ecMooncakeFieldItems:       items,
			}
		}
		perItem := func(idx int, outcome vllmPrefillOutcome) error {
			return matchVLLMMooncakeItems(mcItems[idx:idx+1], outcome.ecTransferParams)
		}
		onBatch := func(outcome vllmPrefillOutcome) error {
			return matchVLLMMooncakeItems(mcItems, outcome.ecTransferParams)
		}

		encodeStart := time.Now()
		p2p.preparedPrompt, err = s.fanoutVLLMEncoder(r.Context(), r, scanned, plan, encodeEndPoints, requestID, prepareItemEC, prepareBatchEC, perItem, onBatch)
		if err != nil {
			// A client that disconnects during encode fails it without an
			// encoder failure: the encoder proxy answers gRPC Unavailable itself.
			if r.Context().Err() != nil {
				logger.V(logging.DEFAULT).Info("client disconnected during encode", "requestID", requestID)
				return
			}
			observeStageError(r.Context(), routing.StageEncode)
			logger.Error(err, "gRPC EC-Mooncake encoder failed", "requestID", requestID)
			_ = errorBadGateway(w, r)
			return
		}
		observeStageDuration(r.Context(), routing.StageEncode, time.Since(encodeStart))

		params := make(map[string]any)
		var transferItems []map[string]any
		allReported := len(mcItems) > 0
		for i := range mcItems {
			if key := mcItems[i].ecMMHash; key != "" {
				// Items sharing an identifier share one entry, so an empty
				// descriptor does not replace a reported one.
				if _, seen := params[key]; !seen || len(mcItems[i].reported) > 0 {
					params[key] = mcItems[i].reported
				}
				transferItems = append(transferItems, mcItems[i].transferItem())
			}
			if len(mcItems[i].reported) == 0 {
				allReported = false
			}
		}
		if p2p.preparedPrompt != nil {
			if ordered, ok := alignVLLMMooncakePrompt(params, p2p.preparedPrompt, mcItems); ok {
				transferItems = ordered
			} else {
				logger.V(logging.DEFAULT).Info("EC-Mooncake descriptors do not cover the prepared prompt, falling back to full media",
					"requestID", requestID, "items", len(plan.items))
				p2p.preparedPrompt = nil
			}
		}
		// A consumer given ec_transfer_params waits for the push of each item it
		// has not cached, so full media carries them only when every item has a
		// descriptor.
		switch {
		case p2p.preparedPrompt != nil || allReported:
			params[ecMooncakeFieldItems] = transferItems
			p2p.ecParams = params
		case len(transferItems) > 0:
			logger.V(logging.DEFAULT).Info("EC-Mooncake descriptors do not cover every item, forwarding none",
				"requestID", requestID, "items", len(plan.items), "matched", len(transferItems))
		}
	}

	s.runVLLMGRPCPDPipeline(w, r, scanned, prefillEndPoint, requestID, p2p)
}

func (s *Server) newECRequestID(w http.ResponseWriter, r *http.Request) (string, bool) {
	requestID, err := requestIDFor(r)
	if err != nil {
		log.FromContext(r.Context()).Error(err, "failed to generate request ID")
		_ = errorBadGateway(w, r)
		return "", false
	}
	return requestID, true
}

// runVLLMGRPCPDPipeline forwards a post-encoder vllm.Inference request to the
// configured P/D connector or, when no prefiller was selected, directly to decode.
func (s *Server) runVLLMGRPCPDPipeline(
	w http.ResponseWriter,
	r *http.Request,
	scanned *vllmwire.Request,
	prefillEndPoint string,
	requestID string,
	p2p p2pRouting,
) {
	pdRequest := r.Clone(r.Context())
	pdRequest.Header.Set(reqcommon.RequestIDHeaderKey, requestID)

	p2p.grpcReq = scanned

	if len(prefillEndPoint) > 0 {
		s.handlePDConnector(w, pdRequest, prefillEndPoint, p2p, reqcommon.APITypeVLLMGenerate)
		return
	}

	if p2p.source != nil {
		decodeStart := time.Now()
		decodeWriter, decodeStatus := captureResponseStatus(w)
		decodeReturned := false
		defer recordDecodeAbort(r.Context(), &decodeReturned, decodeStart)
		s.decodeWithP2PSourceVLLMGRPC(decodeWriter, pdRequest, p2p)
		decodeReturned = true
		observeStageDuration(r.Context(), routing.StageDecode, time.Since(decodeStart))
		if decodeStatus.failed() {
			observeStageError(r.Context(), routing.StageDecode)
		}
		return
	}

	dsegs, dok := s.buildLegSegmentsOrWriteError(w, pdRequest, scanned, vllmwire.LegOptions{
		CapSingleToken:   false,
		Media:            vllmwire.MediaAll,
		PreparedPrompt:   p2p.preparedPrompt,
		ECTransferParams: p2p.ecParams,
	})
	if !dok {
		return
	}
	decodeStart := time.Now()
	decodeWriter, decodeStatus := captureResponseStatus(w)
	decodeReturned := false
	defer recordDecodeAbort(r.Context(), &decodeReturned, decodeStart)
	s.serveVLLMGRPCDecode(decodeWriter, pdRequest, dsegs, nil)
	decodeReturned = true
	observeStageDuration(r.Context(), routing.StageDecode, time.Since(decodeStart))
	if decodeStatus.failed() {
		observeStageError(r.Context(), routing.StageDecode)
	}
}
