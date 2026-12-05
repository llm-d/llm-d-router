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
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/go-logr/logr"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/protoscan"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/sglangjson"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/sglangwire"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// sglangPrefillWaitOnTerminal bounds how long decode waits for prefill's
// cached_tokens frame or trailing status before finishing the stream.
// A variable so tests can widen it under race-detector load.
var sglangPrefillWaitOnTerminal = 100 * time.Millisecond

// sglangPrefillGrace limits how long a concurrent prefill stream may linger
// after decode has already finished. A variable so tests can shorten it.
var sglangPrefillGrace = 30 * time.Second

var sglangInputIDsField = protoscan.FieldNum(&sglangapiv1.GenerateRequest{}, "input_ids")

func (s *PrefillStep) executeSGLangGRPC(ctx context.Context, reqCtx *pipeline.RequestContext, sglangReq *pipeline.SGLangGRPCRequest) error {
	logger := log.FromContext(ctx).WithName(PrefillStepName)
	if s.kv.Name() != kv.SGLang {
		return fmt.Errorf("prefill: SGLang gRPC Generate requires %s connector, got %s", kv.SGLang, s.kv.Name())
	}

	kvParams := s.kv.PreparePrefillKVParams(ctx, reqCtx)
	port, ok := int64FromParam(kvParams[reqcommon.FieldBootstrapPort])
	if !ok {
		return errors.New("prefill: missing SGLang bootstrap_port")
	}
	room, ok := int64FromParam(kvParams[reqcommon.FieldBootstrapRoom])
	if !ok {
		return errors.New("prefill: missing SGLang bootstrap_room")
	}

	// The leg body is the client payload bytes, shared with decode and not
	// copied, between a frame header and the bootstrap fields.
	// SGLang 1.0 treats an unset bootstrap_host on prefill as having no decode
	// peer (rejecting max_new_tokens > 1 or selecting TransferBackend.FAKE) and
	// posts /register_dp_rank to bootstrap_host:bootstrap_port. The coordinator
	// does not know the chosen prefill pod IP until prefill response headers
	// return, so send loopback here and stamp the real prefill IP on decode
	// (tracked in #4831 and sgl-project/sglang#54655).
	payload := sglangReq.Payload
	head, tail, err := sglangwire.LegEnvelope(len(payload), &sglangwire.Bootstrap{Host: "127.0.0.1", Port: port, Room: room})
	if err != nil {
		return fmt.Errorf("prefill: build GenerateRequest: %w", err)
	}

	// Cancel prefill if the client disconnects while decode is running, while
	// allowing DecodeStep to detach from r.Context() once decode finishes so
	// prefill's trailing cleanup is not aborted by request teardown.
	prefillCtx, cancelPrefill := context.WithCancel(context.WithoutCancel(ctx))
	stopAfter := context.AfterFunc(ctx, cancelPrefill)
	ps := pipeline.NewSGLangPrefillStream(cancelPrefill, stopAfter)

	path := sglangapiv1.SglangService_Generate_FullMethodName
	logger.V(logutil.DEFAULT).Info("sending gRPC request", "path", path)

	resp, err := streamGRPCToGateway(prefillCtx, s.gwClient, coordmetrics.UpstreamPrefill, path, gatewayHeaders(reqCtx, gateway.PhasePrefill), head, payload, tail)
	if err != nil {
		ps.Close()
		ps.MarkDone()
		if ctxErr := ctx.Err(); ctxErr != nil {
			return fmt.Errorf("prefill: %w", ctxErr)
		}
		return fmt.Errorf("prefill: %w: %w", &pipeline.UpstreamError{Step: PrefillStepName}, err)
	}

	if err := checkGRPCLegHeaders(PrefillStepName, reqCtx, resp); err != nil {
		_ = resp.Body.Close()
		ps.Close()
		ps.MarkDone()
		return err
	}

	// GenerateResponse has no bootstrap field, so the gateway must echo the
	// selected prefill worker's host:port on the response headers.
	prefillEndpoint := strings.TrimSpace(routing.TakeRoutingHeaderValue(resp.Header, routing.PrefillEndpointHeader))
	if prefillEndpoint == "" {
		_ = resp.Body.Close()
		ps.Close()
		ps.MarkDone()
		cause := fmt.Errorf("prefill: response missing %s header", routing.PrefillEndpointHeader)
		logger.Error(cause, "prefill response missing endpoint header", "header", routing.PrefillEndpointHeader)
		return internalUpstreamError(PrefillStepName, reqCtx, cause)
	}

	reqCtx.KVTransferParams = map[string]any{
		reqcommon.FieldBootstrapHost: routing.ExtractHost(prefillEndpoint),
		reqcommon.FieldBootstrapPort: port,
		reqcommon.FieldBootstrapRoom: room,
	}
	if rawRank := strings.TrimSpace(routing.TakeRoutingHeaderValue(resp.Header, routing.PrefillDataParallelRankHeader)); rawRank != "" && rawRank != routing.NoDataParallelRank {
		if rank, ok := routing.ParseDataParallelRank(rawRank); ok {
			reqCtx.KVTransferParams[reqcommon.FieldDisaggPrefillDPRank] = int64(rank)
		} else {
			logger.V(logutil.DEFAULT).Info("ignoring malformed prefill data-parallel rank header", "value", rawRank)
		}
	}
	reqCtx.PeerTopology = resp.Header.Get(reqcommon.PeerTopologyHeaderKey)
	reqCtx.CaptureResponseHeaders(resp.Header)
	sglangReq.PrefillStream = ps

	// Return once response headers arrive: SGLang prefill blocks in its
	// bootstrap queue until decode connects with the matching bootstrap_room,
	// so waiting for prefill body frames before starting decode would deadlock.
	go drainSGLangPrefillStream(prefillCtx, logger, resp, ps)
	return nil
}

func drainSGLangPrefillStream(ctx context.Context, logger logr.Logger, resp *http.Response, ps *pipeline.SGLangPrefillStream) {
	defer ps.MarkDone()
	defer func() { _ = resp.Body.Close() }()

	frames := grpcframe.NewReader(resp.Body, maxGRPCFrameBytes)
	defer frames.Release()
	for {
		frame, err := frames.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			if ctx.Err() == nil {
				logger.Error(err, "prefill gRPC stream read error")
				ps.Fail(
					err,
					strconv.FormatUint(uint64(codes.Unavailable), 10),
					grpcframe.EncodeStatusMessage("prefill stream interrupted"),
					"",
				)
			}
			return
		}
		payload := frame[grpcframe.HeaderLen:]
		// The wire scan reads index, cached_tokens, and prompt_tokens without
		// decoding output or logprob fields.
		item, err := sglangwire.ScanStreamItem(payload)
		if err != nil {
			if ctx.Err() == nil {
				logger.Error(err, "prefill GenerateStreamItem decode error")
				ps.Fail(
					err,
					strconv.FormatUint(uint64(codes.Internal), 10),
					grpcframe.EncodeStatusMessage("invalid prefill stream frame"),
					"",
				)
			}
			return
		}
		if item.IsError && ctx.Err() == nil {
			failPrefillStreamError(logger, payload, ps)
			return
		}
		if !item.IsError && item.HasMetaInfo {
			if item.PromptTokens > 0 {
				ps.RecordPromptTokens(item.Index, item.PromptTokens)
			}
			ps.RecordCachedTokens(item.Index, item.CachedTokens)
		}
	}

	if ctx.Err() != nil {
		return
	}
	st, ok := finalGRPCStatus(resp)
	if !ok {
		cause := errors.New("prefill: upstream closed stream without grpc-status")
		logger.Error(cause, "prefill stream closed without grpc-status")
		ps.Fail(
			cause,
			strconv.FormatUint(uint64(codes.Internal), 10),
			grpcframe.EncodeStatusMessage("prefill stream closed without grpc-status"),
			"",
		)
		return
	}
	if st.status != grpcframe.StatusOK {
		cause := fmt.Errorf("prefill returned grpc-status %s", st.status)
		logger.Error(cause, "prefill stream failed", "grpcStatus", st.status)
		ps.Fail(cause, st.status, st.message, st.detailsBin)
	}
}

// failPrefillStreamError decodes an in-stream prefill error item, which is
// rare, and records it on ps.
func failPrefillStreamError(logger logr.Logger, payload []byte, ps *pipeline.SGLangPrefillStream) {
	var item sglangapiv1.GenerateStreamItem
	if err := proto.Unmarshal(payload, &item); err != nil {
		logger.Error(err, "prefill GenerateStreamItem decode error")
		ps.Fail(
			err,
			strconv.FormatUint(uint64(codes.Internal), 10),
			grpcframe.EncodeStatusMessage("invalid prefill stream frame"),
			"",
		)
		return
	}
	errBody := item.GetError().GetError()
	msg := errBody.GetMessage()
	code := sglangErrorBodyGRPCCode(errBody.GetCode())
	retryable := errBody.GetRetryable()
	cause := fmt.Errorf("prefill stream error (code %d): %s", errBody.GetCode(), msg)
	logger.Error(cause, "prefill stream reported error", "code", errBody.GetCode(), "retryable", retryable)
	statusStr := strconv.FormatUint(uint64(code), 10)
	encodedMsg := grpcframe.EncodeStatusMessage(msg)
	if retryable {
		ps.FailRetryable(cause, statusStr, encodedMsg, "")
		return
	}
	ps.Fail(cause, statusStr, encodedMsg, "")
}

func (s *DecodeStep) executeSGLangGRPC(ctx context.Context, reqCtx *pipeline.RequestContext, sglangReq *pipeline.SGLangGRPCRequest) error {
	logger := log.FromContext(ctx).WithName(DecodeStepName)

	// A nil bootstrap strips any client bootstrap fields (decode-only).
	var bootstrap *sglangwire.Bootstrap
	if len(reqCtx.KVTransferParams) > 0 {
		kvParams := s.kv.PrepareDecodeKVParams(ctx, reqCtx)
		host, _ := kvParams[reqcommon.FieldBootstrapHost].(string)
		port, portOK := int64FromParam(kvParams[reqcommon.FieldBootstrapPort])
		room, roomOK := int64FromParam(kvParams[reqcommon.FieldBootstrapRoom])
		if host == "" || !portOK || !roomOK {
			return errors.New("decode: incomplete SGLang bootstrap parameters")
		}
		bootstrap = &sglangwire.Bootstrap{Host: host, Port: port, Room: room}
		if rank, ok := int64FromParam(kvParams[reqcommon.FieldDisaggPrefillDPRank]); ok && rank >= 0 {
			bootstrap.DisaggPrefillDPRank = &rank
		}
	}

	payload := sglangReq.Payload
	head, tail, err := sglangwire.LegEnvelope(len(payload), bootstrap)
	if err != nil {
		return fmt.Errorf("decode: build GenerateRequest: %w", err)
	}

	ps := sglangReq.PrefillStream
	sglangReq.PrefillStream = nil

	decodeCtx, cancelDecode := context.WithCancelCause(ctx)
	defer cancelDecode(nil)
	if ps != nil {
		ps.OnFailure(func(prefillErr error) {
			cancelDecode(prefillErr)
		})
	}

	decodeSucceeded := false
	if ps != nil {
		defer func() {
			if !decodeSucceeded {
				ps.Close()
				return
			}
			ps.DetachRequestContext()
			// Close is idempotent, so the timer may fire after the prefill
			// reader is done without effect.
			select {
			case <-ps.Done():
			default:
				time.AfterFunc(sglangPrefillGrace, ps.Close)
			}
		}()
	}

	headers := decodeLegHeaders(reqCtx)
	path := sglangapiv1.SglangService_Generate_FullMethodName
	logger.V(logutil.DEFAULT).Info("sending gRPC request", "path", path, "stream", reqCtx.Stream)

	resp, err := streamGRPCToGateway(decodeCtx, s.gwClient, coordmetrics.UpstreamDecode, path, headers, head, payload, tail)
	if err != nil {
		if ps != nil && ctx.Err() == nil {
			if pStatus, pMsg, pDetails, retryable, prefillErr := ps.Failure(); prefillErr != nil {
				httpStatus := grpcStatusToHTTPStatus(pStatus)
				if retryable && reqCtx.CanRerunStep() {
					return &pipeline.StepRerunError{
						Step:  PrefillStepName,
						From:  PrefillStepName,
						Cause: &pipeline.UpstreamError{Step: PrefillStepName, StatusCode: httpStatus},
					}
				}
				if sglangReq.HTTP != nil {
					return &pipeline.UpstreamError{Step: PrefillStepName, StatusCode: httpStatus}
				}
				writeRawGRPCError(reqCtx.ResponseWriter, grpcStatusWire{status: pStatus, message: pMsg, detailsBin: pDetails})
				return &pipeline.ResponseWrittenError{
					Step:       PrefillStepName,
					StatusCode: httpStatus,
					Cause:      &pipeline.UpstreamError{Step: PrefillStepName, StatusCode: httpStatus},
				}
			}
		}
		return legTransportError(ctx, DecodeStepName, reqCtx, err)
	}
	defer func() { _ = resp.Body.Close() }()

	if err := checkGRPCDecodeHeaders(reqCtx, resp); err != nil {
		return err
	}

	onTerminal := newSGLangTerminalParityCheck(logger, s.promptTokenParity, reqCtx, payload, ps)
	checkPeer := newSGLangPeerFailureCheck(decodeCtx, logger, ps)

	if sglangReq.HTTP != nil {
		if err := forwardSGLangAsHTTPGenerate(ctx, decodeCtx, logger, reqCtx, sglangReq, resp, ps, onTerminal, checkPeer); err != nil {
			return err
		}
		decodeSucceeded = true
		return nil
	}

	var rewrite frameRewriter
	if ps != nil || reqCtx.CanRerunStep() {
		var committed bool
		rerunFrom := DecodeStepName
		if ps != nil {
			rerunFrom = PrefillStepName
		}
		rewrite = func(frame []byte) ([]byte, error) {
			if ps == nil && committed {
				return frame, nil
			}
			allowRerun := !committed && reqCtx.CanRerunStep()
			rewritten, err := rewriteSGLangDecodeFrame(decodeCtx, logger, frame, ps, onTerminal, allowRerun, rerunFrom)
			var rerun *pipeline.StepRerunError
			if !errors.As(err, &rerun) {
				committed = true
			}
			return rewritten, err
		}
	}

	if _, err := relayGRPCStream(ctx, logger, DecodeStepName, reqCtx, resp, false, rewrite, checkPeer); err != nil {
		return err
	}
	decodeSucceeded = true
	return nil
}

func newSGLangTerminalParityCheck(
	logger logr.Logger,
	parityMode string,
	reqCtx *pipeline.RequestContext,
	payload []byte,
	ps *pipeline.SGLangPrefillStream,
) func(index, promptTokens uint32) {
	if ps == nil || parityMode == promptTokenParityOff {
		return nil
	}
	var (
		parityReported0 bool
		parityReported  map[uint32]bool
	)
	return func(index, promptTokens uint32) {
		if index == 0 {
			if parityReported0 {
				return
			}
			parityReported0 = true
		} else {
			if parityReported[index] {
				return
			}
			if parityReported == nil {
				parityReported = make(map[uint32]bool)
			}
			parityReported[index] = true
		}
		expected, ok := ps.PromptTokens(index)
		if !ok || expected == promptTokens {
			return
		}
		recordPromptTokenMismatch(
			logger,
			parityMode,
			DecodeStepName,
			reqCtx.RequestID,
			reqCtx.Model,
			reqcommon.APITypeSGLangGenerate,
			sglangPayloadHasInputIDs(payload),
			int(expected),
			int(promptTokens),
		)
	}
}

func newSGLangPeerFailureCheck(decodeCtx context.Context, logger logr.Logger, ps *pipeline.SGLangPrefillStream) peerFailureCheck {
	if ps == nil {
		return nil
	}
	return func(wait bool) (peerFailure, bool) {
		if wait && !ps.Wait(decodeCtx, sglangPrefillWaitOnTerminal) {
			logger.V(logutil.DEBUG).Info("prefill stream still open after decode ended", "waited", sglangPrefillWaitOnTerminal)
		}
		pStatus, pMsg, pDetails, retryable, prefillErr := ps.Failure()
		if prefillErr == nil {
			return peerFailure{}, false
		}
		return peerFailure{
			step:      PrefillStepName,
			status:    grpcStatusWire{status: pStatus, message: pMsg, detailsBin: pDetails},
			cause:     prefillErr,
			retryable: retryable,
		}, true
	}
}

func forwardSGLangAsHTTPGenerate(
	clientCtx context.Context,
	decodeCtx context.Context,
	logger logr.Logger,
	reqCtx *pipeline.RequestContext,
	sglangReq *pipeline.SGLangGRPCRequest,
	resp *http.Response,
	ps *pipeline.SGLangPrefillStream,
	onTerminal func(index, promptTokens uint32),
	checkPeer peerFailureCheck,
) error {
	rerunFrom := DecodeStepName
	if ps != nil {
		rerunFrom = PrefillStepName
	}
	if !reqCtx.Stream {
		return forwardSGLangAsHTTPUnaryGenerate(clientCtx, decodeCtx, logger, reqCtx, sglangReq, resp, ps, onTerminal, checkPeer, rerunFrom)
	}
	return forwardSGLangAsHTTPStreamGenerate(clientCtx, decodeCtx, logger, reqCtx, sglangReq, resp, ps, onTerminal, checkPeer, rerunFrom)
}

func forwardSGLangAsHTTPUnaryGenerate(
	clientCtx context.Context,
	decodeCtx context.Context,
	logger logr.Logger,
	reqCtx *pipeline.RequestContext,
	sglangReq *pipeline.SGLangGRPCRequest,
	resp *http.Response,
	ps *pipeline.SGLangPrefillStream,
	onTerminal func(index, promptTokens uint32),
	checkPeer peerFailureCheck,
	rerunFrom string,
) error {
	frames := grpcframe.NewReader(resp.Body, maxGRPCFrameBytes)
	defer frames.Release()

	var (
		singleFrame *sglangapiv1.GenerateResponse
		indexed     map[uint32]*sglangapiv1.GenerateResponse
		hasIndex    bool
	)

	for {
		frame, readErr := frames.Next()
		if errors.Is(readErr, io.EOF) {
			break
		}
		if readErr != nil {
			if ctxErr := clientCtx.Err(); ctxErr != nil {
				return fmt.Errorf("%s: %w", DecodeStepName, ctxErr)
			}
			if checkPeer != nil {
				if pf, failed := checkPeer(false); failed {
					return httpPeerFailureError(reqCtx, false, pf)
				}
			}
			return fmt.Errorf("%s: %w: %w", DecodeStepName, &pipeline.UpstreamError{Step: DecodeStepName}, readErr)
		}

		var item sglangapiv1.GenerateStreamItem
		if err := proto.Unmarshal(frame[grpcframe.HeaderLen:], &item); err != nil {
			return fmt.Errorf("%s: %w: invalid GenerateStreamItem: %w", DecodeStepName, &pipeline.UpstreamError{Step: DecodeStepName}, err)
		}

		switch it := item.GetItem().(type) {
		case *sglangapiv1.GenerateStreamItem_Error:
			return sglangStreamErrorToPipelineErr(it.Error, reqCtx, true, rerunFrom)
		case *sglangapiv1.GenerateStreamItem_Frame:
			if it.Frame == nil {
				continue
			}
			applySGLangPrefillCachedTokens(decodeCtx, logger, it.Frame, ps, onTerminal)
			if it.Frame.Index != nil {
				hasIndex = true
			}
			if hasIndex || indexed != nil || singleFrame != nil {
				if indexed == nil {
					indexed = make(map[uint32]*sglangapiv1.GenerateResponse, 2)
					if singleFrame != nil {
						indexed[singleFrame.GetIndex()] = singleFrame
						singleFrame = nil
					}
				}
				indexed[it.Frame.GetIndex()] = it.Frame
			} else {
				singleFrame = it.Frame
			}
		}
	}

	if checkPeer != nil {
		if pf, failed := checkPeer(true); failed {
			return httpPeerFailureError(reqCtx, false, pf)
		}
	}

	st, ok := finalGRPCStatus(resp)
	if !ok {
		cause := fmt.Errorf("%s: %w: upstream closed unary stream without grpc-status", DecodeStepName, &pipeline.UpstreamError{Step: DecodeStepName})
		logger.Error(cause, "unary gRPC stream closed without grpc-status", "step", DecodeStepName)
		return cause
	}
	if st.status != grpcframe.StatusOK {
		return &pipeline.UpstreamError{Step: DecodeStepName, StatusCode: grpcStatusToHTTPStatus(st.status)}
	}

	if singleFrame == nil && len(indexed) == 0 {
		return fmt.Errorf("%s: %w: upstream Generate returned no frame", DecodeStepName, &pipeline.UpstreamError{Step: DecodeStepName})
	}

	bodyBytes, err := marshalSGLangUnaryBody(sglangReq.HTTP.ExpectArray || hasIndex || len(indexed) > 1, singleFrame, indexed)
	if err != nil {
		return fmt.Errorf("%s: marshal HTTP generate response: %w", DecodeStepName, err)
	}

	w := reqCtx.ResponseWriter
	copyUpstreamResponseHeaders(w.Header(), resp.Header)
	w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	w.WriteHeader(http.StatusOK)
	if _, writeErr := w.Write(bodyBytes); writeErr != nil {
		if ctxErr := clientCtx.Err(); ctxErr != nil {
			return fmt.Errorf("%s: %w", DecodeStepName, ctxErr)
		}
		return &pipeline.UpstreamStreamedError{Step: DecodeStepName, Cause: writeErr}
	}
	return nil
}

func marshalSGLangUnaryBody(asArray bool, single *sglangapiv1.GenerateResponse, indexed map[uint32]*sglangapiv1.GenerateResponse) ([]byte, error) {
	if !asArray {
		target := single
		if target == nil {
			for _, f := range indexed {
				target = f
				break
			}
		}
		return sglangjson.Marshal(target)
	}

	var ordered []*sglangapiv1.GenerateResponse
	if single != nil {
		ordered = []*sglangapiv1.GenerateResponse{single}
	} else {
		indices := make([]uint32, 0, len(indexed))
		for idx := range indexed {
			indices = append(indices, idx)
		}
		slices.Sort(indices)
		ordered = make([]*sglangapiv1.GenerateResponse, 0, len(indices))
		for _, idx := range indices {
			ordered = append(ordered, indexed[idx])
		}
	}

	buf := make([]byte, 0, 256*len(ordered))
	buf = append(buf, '[')
	for i, f := range ordered {
		if i > 0 {
			buf = append(buf, ',')
		}
		var err error
		buf, err = sglangjson.AppendMarshal(buf, f)
		if err != nil {
			return nil, err
		}
	}
	buf = append(buf, ']')
	return buf, nil
}

func forwardSGLangAsHTTPStreamGenerate(
	clientCtx context.Context,
	decodeCtx context.Context,
	logger logr.Logger,
	reqCtx *pipeline.RequestContext,
	sglangReq *pipeline.SGLangGRPCRequest,
	resp *http.Response,
	ps *pipeline.SGLangPrefillStream,
	onTerminal func(index, promptTokens uint32),
	checkPeer peerFailureCheck,
	rerunFrom string,
) error {
	w := reqCtx.ResponseWriter
	rc := http.NewResponseController(w)
	committed := false
	commitHeaders := func() {
		if committed {
			return
		}
		copyUpstreamResponseHeaders(w.Header(), resp.Header)
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.MediaTypeEventStream)
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		committed = true
	}

	sseBuf := make([]byte, 0, 1024)
	writeSSEMessage := func(msg proto.Message) error {
		sseBuf = append(sseBuf[:0], reqcommon.SSEDataPrefix...)
		var err error
		sseBuf, err = sglangjson.AppendMarshal(sseBuf, msg)
		if err != nil {
			return err
		}
		sseBuf = append(sseBuf, '\n', '\n')
		_, err = w.Write(sseBuf)
		return err
	}

	frames := grpcframe.NewReader(resp.Body, maxGRPCFrameBytes)
	defer frames.Release()
	var item sglangapiv1.GenerateStreamItem

	for {
		frame, readErr := frames.Next()
		if errors.Is(readErr, io.EOF) {
			break
		}
		if readErr != nil {
			if ctxErr := clientCtx.Err(); ctxErr != nil {
				return fmt.Errorf("%s: %w", DecodeStepName, ctxErr)
			}
			if checkPeer != nil {
				if pf, failed := checkPeer(false); failed {
					return httpPeerFailureError(reqCtx, committed, pf)
				}
			}
			wrappedErr := fmt.Errorf("%s: %w: %w", DecodeStepName, &pipeline.UpstreamError{Step: DecodeStepName}, readErr)
			if !committed {
				return wrappedErr
			}
			return &pipeline.UpstreamStreamedError{Step: DecodeStepName, Cause: wrappedErr}
		}

		item.Reset()
		if unmarshalErr := proto.Unmarshal(frame[grpcframe.HeaderLen:], &item); unmarshalErr != nil {
			wrappedErr := fmt.Errorf("%s: %w: invalid GenerateStreamItem: %w", DecodeStepName, &pipeline.UpstreamError{Step: DecodeStepName}, unmarshalErr)
			if !committed {
				return wrappedErr
			}
			return &pipeline.UpstreamStreamedError{Step: DecodeStepName, Cause: wrappedErr}
		}

		switch it := item.GetItem().(type) {
		case *sglangapiv1.GenerateStreamItem_Error:
			if !committed {
				return sglangStreamErrorToPipelineErr(it.Error, reqCtx, true, rerunFrom)
			}
			if err := writeSSEMessage(it.Error); err != nil {
				if ctxErr := clientCtx.Err(); ctxErr != nil {
					return fmt.Errorf("%s: %w", DecodeStepName, ctxErr)
				}
				return &pipeline.UpstreamStreamedError{Step: DecodeStepName, Cause: err}
			}
			_ = rc.Flush()
			if !sglangReq.HTTP.ExpectArray {
				return &pipeline.UpstreamStreamedError{
					Step:       DecodeStepName,
					StatusCode: sglangErrorBodyHTTPStatus(it.Error.GetError()),
				}
			}
		case *sglangapiv1.GenerateStreamItem_Frame:
			if it.Frame == nil {
				continue
			}
			applySGLangPrefillCachedTokens(decodeCtx, logger, it.Frame, ps, onTerminal)
			commitHeaders()
			if err := writeSSEMessage(it.Frame); err != nil {
				if ctxErr := clientCtx.Err(); ctxErr != nil {
					return fmt.Errorf("%s: %w", DecodeStepName, ctxErr)
				}
				return &pipeline.UpstreamStreamedError{Step: DecodeStepName, Cause: err}
			}
			_ = rc.Flush()
		}
	}

	if checkPeer != nil {
		if pf, failed := checkPeer(true); failed {
			return httpPeerFailureError(reqCtx, committed, pf)
		}
	}

	st, ok := finalGRPCStatus(resp)
	if !ok {
		cause := fmt.Errorf("%s: %w: upstream closed stream without grpc-status", DecodeStepName, &pipeline.UpstreamError{Step: DecodeStepName})
		logger.Error(cause, "gRPC stream closed without grpc-status", "step", DecodeStepName)
		if !committed {
			return cause
		}
		return &pipeline.UpstreamStreamedError{Step: DecodeStepName, Cause: cause}
	}
	if st.status != grpcframe.StatusOK {
		httpStatus := grpcStatusToHTTPStatus(st.status)
		if !committed {
			return &pipeline.UpstreamError{Step: DecodeStepName, StatusCode: httpStatus}
		}
		return &pipeline.UpstreamStreamedError{Step: DecodeStepName, StatusCode: httpStatus}
	}

	commitHeaders()
	if _, err := w.Write([]byte(reqcommon.SSEDone + "\n\n")); err != nil {
		if ctxErr := clientCtx.Err(); ctxErr != nil {
			return fmt.Errorf("%s: %w", DecodeStepName, ctxErr)
		}
		return &pipeline.UpstreamStreamedError{Step: DecodeStepName, Cause: err}
	}
	_ = rc.Flush()
	return nil
}

func applySGLangPrefillCachedTokens(
	ctx context.Context,
	logger logr.Logger,
	frame *sglangapiv1.GenerateResponse,
	ps *pipeline.SGLangPrefillStream,
	onTerminal func(index, promptTokens uint32),
) {
	if ps == nil {
		return
	}
	meta := frame.GetMetaInfo()
	if meta == nil || meta.GetFinishReason() == nil {
		return
	}
	index := frame.GetIndex()
	if _, ok := ps.CachedTokens(index); !ok {
		if !ps.Wait(ctx, sglangPrefillWaitOnTerminal) {
			logger.V(logutil.DEBUG).Info("timed out waiting for prefill cached_tokens on terminal decode frame", "index", index)
		}
	}
	if onTerminal != nil && meta.GetPromptTokens() > 0 {
		onTerminal(index, meta.GetPromptTokens())
	}
	if cached, ok := ps.CachedTokens(index); ok {
		meta.CachedTokens = cached
	}
}

func sglangErrorBodyHTTPStatus(errBody *sglangapiv1.ErrorBody) int {
	httpStatus := int(errBody.GetCode())
	if httpStatus < http.StatusBadRequest || httpStatus > 599 {
		return http.StatusBadGateway
	}
	return httpStatus
}

func sglangStreamErrorToPipelineErr(
	streamErr *sglangapiv1.GenerateStreamError,
	reqCtx *pipeline.RequestContext,
	allowRerun bool,
	rerunFrom string,
) error {
	errBody := streamErr.GetError()
	httpStatus := sglangErrorBodyHTTPStatus(errBody)
	if allowRerun && errBody.GetRetryable() && reqCtx.CanRerunStep() {
		return &pipeline.StepRerunError{
			Step:  DecodeStepName,
			From:  rerunFrom,
			Cause: &pipeline.UpstreamError{Step: DecodeStepName, StatusCode: httpStatus},
		}
	}
	var body string
	if httpStatus < http.StatusInternalServerError {
		if b, err := sglangjson.Marshal(streamErr); err == nil {
			body = string(b)
		}
	}
	return &pipeline.UpstreamError{
		Step:       DecodeStepName,
		StatusCode: httpStatus,
		Body:       body,
	}
}

func httpPeerFailureError(reqCtx *pipeline.RequestContext, committed bool, pf peerFailure) error {
	httpStatus := grpcStatusToHTTPStatus(pf.status.status)
	if !committed && pf.retryable && reqCtx.CanRerunStep() {
		return &pipeline.StepRerunError{
			Step:  pf.step,
			From:  pf.step,
			Cause: &pipeline.UpstreamError{Step: pf.step, StatusCode: httpStatus},
		}
	}
	if !committed {
		return &pipeline.UpstreamError{Step: pf.step, StatusCode: httpStatus}
	}
	return &pipeline.UpstreamStreamedError{
		Step:       pf.step,
		StatusCode: httpStatus,
		Cause:      pf.cause,
	}
}

// rewriteDecodeFrameCachedTokens substitutes prefill's prompt-cache hit count
// onto terminal decode frames because the decode worker counts KV blocks
// transferred from prefill rather than hits in prefill's prompt cache.
//
// frame is a full gRPC frame, header included. A wire scan finds the
// terminal frame without allocating. Every other frame is returned as is,
// so per-token frames are forwarded without a copy. Only a terminal frame
// whose cached_tokens changes is decoded and re-encoded. On a scan error,
// rewriteDecodeFrameCachedTokens returns frame unchanged with the error.
func rewriteDecodeFrameCachedTokens(ctx context.Context, logger logr.Logger, frame []byte, ps *pipeline.SGLangPrefillStream) ([]byte, error) {
	return rewriteSGLangDecodeFrame(ctx, logger, frame, ps, nil, false, "")
}

func rewriteSGLangDecodeFrame(
	ctx context.Context,
	logger logr.Logger,
	frame []byte,
	ps *pipeline.SGLangPrefillStream,
	onTerminal func(index, promptTokens uint32),
	allowRerun bool,
	rerunFrom string,
) ([]byte, error) {
	if ps == nil && !allowRerun {
		return frame, nil
	}
	payload := frame[grpcframe.HeaderLen:]
	scanned, err := sglangwire.ScanStreamItem(payload)
	if err != nil {
		return frame, err
	}
	if scanned.IsError {
		if allowRerun {
			if rerunErr := sglangRetryableDecodeError(payload, rerunFrom); rerunErr != nil {
				return nil, rerunErr
			}
		}
		return frame, nil
	}
	if ps == nil || !scanned.Finished {
		return frame, nil
	}
	index := scanned.Index
	if _, ok := ps.CachedTokens(index); !ok {
		if !ps.Wait(ctx, sglangPrefillWaitOnTerminal) {
			logger.V(logutil.DEBUG).Info("timed out waiting for prefill cached_tokens on terminal decode frame", "index", index)
		}
	}
	if onTerminal != nil && scanned.PromptTokens > 0 {
		onTerminal(index, scanned.PromptTokens)
	}
	cached, ok := ps.CachedTokens(index)
	if !ok || scanned.CachedTokens == cached {
		return frame, nil
	}
	var item sglangapiv1.GenerateStreamItem
	if err := proto.Unmarshal(payload, &item); err != nil {
		return frame, err
	}
	meta := item.GetFrame().GetMetaInfo()
	if meta == nil {
		return frame, nil
	}
	meta.CachedTokens = cached
	rewritten, err := grpcframe.MarshalProto(&item)
	if err != nil {
		return frame, err
	}
	return rewritten, nil
}

// sglangRetryableDecodeError inspects a GenerateStreamItem error payload and
// returns a StepRerunError when ErrorBody.retryable is true.
func sglangRetryableDecodeError(payload []byte, from string) error {
	var item sglangapiv1.GenerateStreamItem
	if err := proto.Unmarshal(payload, &item); err != nil {
		return nil
	}
	errBody := item.GetError().GetError()
	if !errBody.GetRetryable() {
		return nil
	}
	httpStatus := int(errBody.GetCode())
	if httpStatus == 0 {
		httpStatus = http.StatusBadGateway
	}
	return &pipeline.StepRerunError{
		Step:  DecodeStepName,
		From:  from,
		Cause: &pipeline.UpstreamError{Step: DecodeStepName, StatusCode: httpStatus},
	}
}

func sglangPayloadHasInputIDs(payload []byte) bool {
	found := false
	_ = protoscan.ForEachField(payload, func(num protowire.Number, _ protowire.Type, _, _ []byte) error {
		if num == sglangInputIDsField {
			found = true
		}
		return nil
	})
	return found
}

func int64FromParam(v any) (int64, bool) {
	switch val := v.(type) {
	case int:
		return int64(val), true
	case int64:
		return val, true
	case float64:
		return int64(val), true
	default:
		return 0, false
	}
}

func sglangErrorBodyGRPCCode(httpCode uint32) codes.Code {
	switch int(httpCode) {
	case 0, http.StatusInternalServerError:
		return codes.Internal
	case http.StatusNotFound:
		return codes.NotFound
	default:
		return grpcframe.UpstreamHTTPStatusToCode(int(httpCode))
	}
}
