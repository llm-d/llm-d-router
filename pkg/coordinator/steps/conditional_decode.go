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
	"maps"
	"net/http"
	"time"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/common/usage"

	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const ConditionalDecodeStepName = "conditional-decode"

func init() {
	pipeline.Register(ConditionalDecodeStepName, NewConditionalDecodeStep)
}

type ConditionalDecodeStep struct {
	gwClient          *gateway.Client
	promptTokenParity string
	forwardTokenIDs   bool
	// budget is set when the pipeline enables force-streaming, with the
	// delivery its forced replies take.
	budget   *forceStreamBudget
	delivery forceStreamDelivery
	// headerTimeout is pipeline.decode_header_timeout (see SetDecodeHeaderTimeout).
	headerTimeout time.Duration
}

func NewConditionalDecodeStep(gwClient *gateway.Client, params map[string]any) (pipeline.Step, error) {
	if gwClient == nil {
		return nil, errors.New("conditional-decode: gateway client is required")
	}
	if err := rejectWorkerFormatOverride(ConditionalDecodeStepName, params); err != nil {
		return nil, err
	}
	if err := rejectForceStreamParams(ConditionalDecodeStepName, params); err != nil {
		return nil, err
	}
	if err := rejectUnknownParams(ConditionalDecodeStepName, params, ParamPromptTokenParity, ParamForwardPromptTokenIDs); err != nil {
		return nil, err
	}
	parity, err := parsePromptTokenParity(params)
	if err != nil {
		return nil, fmt.Errorf("conditional-decode: %w", err)
	}
	forwardTokenIDs, _, err := paramBool(params, ParamForwardPromptTokenIDs)
	if err != nil {
		return nil, fmt.Errorf("conditional-decode: %w", err)
	}
	return &ConditionalDecodeStep{gwClient: gwClient, promptTokenParity: parity, forwardTokenIDs: forwardTokenIDs}, nil
}

func (s *ConditionalDecodeStep) Name() string { return ConditionalDecodeStepName }

func (s *ConditionalDecodeStep) enableForceStream(budget *forceStreamBudget, delivery forceStreamDelivery) {
	s.budget, s.delivery = budget, delivery
}

func (s *ConditionalDecodeStep) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	switch g := reqCtx.GRPC.(type) {
	case *pipeline.SGLangGRPCRequest:
		return nil
	case *pipeline.VLLMGRPCRequest:
		return s.executeVLLMGRPC(ctx, reqCtx, g)
	}
	logger := log.FromContext(ctx).WithName(ConditionalDecodeStepName)

	body, err := s.prepareBody(reqCtx)
	if err != nil {
		return err
	}

	// A served probe is checked as decode's reply is; body is a clone, so an
	// injected include_usage does not reach the decode step on a miss. On a
	// miss nothing is written, so the writer stays idle.
	parity, injectedUsage := setupParity(ConditionalDecodeStepName, s.promptTokenParity, logger, reqCtx, body)

	probeHeaders := map[string]string{routing.PreferHeader: routing.PreferIfAvailable}
	var cacheMiss bool
	var forceStreamResult string
	onProbeResponse := func(resp *http.Response) error {
		if err := deferOnCacheMiss(reqCtx, resp); err != nil {
			cacheMiss = true
			return err
		}
		coordmetrics.IncConditionalDecodeProbes(probeResult(resp.StatusCode))
		if forceStreamResult != "" {
			coordmetrics.IncForceStreamTotal(reqCtx.Model, ConditionalDecodeStepName, forceStreamResult)
		}
		return nil
	}

	callCtx := withPreTokenizedPrompt(ctx, s.gwClient, reqCtx)

	// A non-streaming request the worker serves is force-streamed as decode
	// would serve it. A decline or a fallback re-sends body through the probe
	// below; the probe body names no KV handoff, so the re-send is safe. Its
	// outcome is recorded when the worker answers the probe without deferring it:
	// a deferred request is decode's to record.
	if s.budget != nil && !reqCtx.Stream {
		if shape, ok := shapeForAPIType(reqcommon.DetectAPIType(reqCtx.OriginalPath)); ok {
			// The probe result of a forced attempt is recorded once its outcome is
			// known: a fallback re-sends the probe, which records its own.
			var forcedStatus int
			leg := forceStreamLeg{
				step:     ConditionalDecodeStepName,
				upstream: coordmetrics.UpstreamConditionalDecode,
				headers:  probeHeaders,
				onResponse: func(resp *http.Response) error {
					forcedStatus = resp.StatusCode
					return deferOnCacheMiss(reqCtx, resp)
				},
				headerTimeout: s.headerTimeout,
			}
			result, _, err := tryForceStream(callCtx, logger, s.gwClient, s.budget, s.delivery, leg, reqCtx, body, shape, parity)
			if errors.Is(err, errCacheMiss) {
				logCacheMiss(logger, forcedStatus)
				return nil
			}
			if result == "" {
				if probe := forcedProbeResult(forcedStatus, err); probe != "" {
					coordmetrics.IncConditionalDecodeProbes(probe)
				}
				abortCommitted(err)
				if err != nil {
					return err
				}
				logger.V(logutil.DEFAULT).Info("probe served, response forwarded")
				return pipeline.ErrPipelineDone
			}
			forceStreamResult = result
		}
	}

	logger.V(logutil.DEFAULT).Info("sending request", "path", reqCtx.OriginalPath)

	sendCtx := callCtx
	if reqCtx.Stream {
		sendCtx = withDecodeHeaderTimeout(callCtx, s.headerTimeout)
	}
	var sseObs *usage.SSEResponseObserver
	if s.gwClient.IsInProcess() && willScanSSEStream(reqCtx, parity) {
		sseObs = usage.NewSSEResponseObserver()
		sendCtx = usage.WithSSEResponseObserver(sendCtx, sseObs)
	}
	proxyReq, err := newDecodeProxyRequest(sendCtx, logger, ConditionalDecodeStepName, reqCtx, s.gwClient, body, probeHeaders)
	if err != nil {
		return err
	}

	writer, finalize := parityResponseWriter(reqCtx, parity, injectedUsage, sseObs)
	out := serveDecode(logger, s.gwClient.Transport(), writer, proxyReq, coordmetrics.UpstreamConditionalDecode, onProbeResponse)

	if err := finalize(); err != nil {
		logger.Error(err, "flushing the rewritten usage block failed: client received a partial response")
	}

	if cacheMiss {
		logCacheMiss(logger, out.Status)
		return nil
	}
	// A transport error after the worker answered was counted by
	// onProbeResponse under the answer's status.
	if out.TransportErr != nil && out.Status == 0 {
		coordmetrics.IncConditionalDecodeProbes(coordmetrics.ProbeResultTransportError)
	}
	if err := out.streamedError(ConditionalDecodeStepName); err != nil {
		return err
	}

	logger.V(logutil.DEFAULT).Info("probe served, response forwarded")
	return pipeline.ErrPipelineDone
}

// isCacheMiss reports whether status is EPP's answer that no decode worker can
// serve the probe from its KV cache. The conditional-decode gate answers 204.
// EPP answers 412 when no gate plugin is configured.
func isCacheMiss(status int) bool {
	return status == http.StatusNoContent || status == http.StatusPreconditionFailed
}

// deferOnCacheMiss returns errCacheMiss when the router answers the probe with
// a cache miss, after capturing the response headers the later steps forward
// and recording the deferred result. It returns nil for any other status.
func deferOnCacheMiss(reqCtx *pipeline.RequestContext, resp *http.Response) error {
	if !isCacheMiss(resp.StatusCode) {
		return nil
	}
	reqCtx.CaptureResponseHeaders(resp.Header)
	coordmetrics.IncConditionalDecodeProbes(coordmetrics.ProbeResultDeferred)
	return errCacheMiss
}

// logCacheMiss logs a cache miss answered with status. A 412 is logged as a
// warning because the router answers it only when it has no conditional-decode
// gate plugin configured.
func logCacheMiss(logger logr.Logger, status int) {
	if status == http.StatusPreconditionFailed {
		logger.V(logutil.DEFAULT).Info("warning: cache miss from a router with no conditional-decode gate plugin configured, "+
			"continuing pipeline", "status", status)
		return
	}
	logger.V(logutil.DEFAULT).Info("cache miss, continuing pipeline", "status", status)
}

// probeResult is the probe result for a status other than a cache miss: a worker
// error for any 4xx/5xx, whose response still reaches the client, and served
// otherwise.
func probeResult(status int) string {
	if status >= http.StatusBadRequest {
		return coordmetrics.ProbeResultError
	}
	return coordmetrics.ProbeResultServed
}

// forcedProbeResult is the probe result of a forced attempt that ended the
// request, given the status the worker answered (0 when none arrived). It is
// probeResult of that status, except that an error frame streamed after the 200
// is the worker error it reports. A client that left before the worker answered
// records none.
func forcedProbeResult(status int, err error) string {
	var upstream *pipeline.UpstreamError
	var streamed *pipeline.UpstreamStreamedError
	switch {
	case status == 0 && errors.As(err, &upstream) && upstream.StatusCode == 0:
		return coordmetrics.ProbeResultTransportError
	case status == 0:
		return ""
	case errors.As(err, &streamed):
		return coordmetrics.ProbeResultError
	default:
		return probeResult(status)
	}
}

func (s *ConditionalDecodeStep) prepareBody(reqCtx *pipeline.RequestContext) (map[string]any, error) {
	body := maps.Clone(reqCtx.Body)
	format := reqcommon.DetectAPIType(reqCtx.OriginalPath)

	switch format {
	case reqcommon.APITypeChatCompletions, reqcommon.APITypeResponses, reqcommon.APITypeMessages:
		// The client's chat-completions, responses, or messages body is
		// forwarded as-is. The server drops any client kv_transfer_params, so
		// this map holds only the IDs.
		if sendsPromptTokenIDs(s.forwardTokenIDs, reqCtx, format) {
			body[reqcommon.FieldKVTransferParams] = map[string]any{reqcommon.FieldPromptTokenIDs: reqCtx.TokenIDs}
		}
	case reqcommon.APITypeCompletions:
		if forwardsCompletionsTokenIDs(reqCtx) {
			body[reqcommon.FieldPrompt] = reqCtx.TokenIDs
		}
	case reqcommon.APITypeVLLMGenerate:
		// The client's generate body already carries token_ids.
	default:
		return nil, unreachableFormatError(format)
	}
	return body, nil
}
