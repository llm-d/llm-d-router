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
	"context"
	"fmt"
	"net/http"
	"strconv"
	"strings"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/propagation"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

func (in *inboundRequest) populate(r *requestcontrol.Request, req *extProcPb.ProcessingRequest_RequestHeaders) {
	if in.populated {
		return
	}
	in.populated = true
	if req == nil || req.RequestHeaders == nil || req.RequestHeaders.Headers == nil {
		if r != nil && r.Headers == nil {
			r.Headers = make(map[string]string)
		}
		return
	}

	rawHeaders := req.RequestHeaders.Headers.Headers
	if r != nil && len(r.Headers) == 0 {
		r.Headers = make(map[string]string, len(rawHeaders))
	}
	in.headers = make(map[string]string, len(rawHeaders))

	toWebSocket := false
	connectionUpgrades := false
	for _, header := range rawHeaders {
		if header == nil {
			continue
		}
		key := strings.ToLower(header.Key)
		val := envoy.GetHeaderValue(header)
		switch key {
		case reqcommon.HeaderContentType:
			if grpcframe.IsContentType(val) {
				in.grpcContentType = true
			}
		case grpcframe.HeaderTE:
			if grpcframe.HasTETrailers(val) {
				in.grpcTETrailers = true
			}
		case "upgrade":
			if strings.EqualFold(strings.TrimSpace(val), "websocket") {
				toWebSocket = true
			}
		case "connection":
			for rest := val; rest != ""; {
				var token string
				token, rest, _ = strings.Cut(rest, ",")
				if strings.EqualFold(strings.TrimSpace(token), "upgrade") {
					connectionUpgrades = true
				}
			}
		case "traceparent", "tracestate", "baggage":
			if in.traceHeaders == nil {
				in.traceHeaders = make(http.Header, 3)
			}
			in.traceHeaders.Add(key, val)
		}
		if request.InternalRoutingHeaders.Has(key) {
			continue
		}
		prevLen := len(in.headers)
		if r != nil {
			r.Headers[key] = val
		}
		in.headers[key] = val
		if len(in.headers) == prevLen {
			if in.duplicates == nil {
				in.duplicates = sets.New[string]()
			}
			in.duplicates.Insert(key)
		}
	}
	in.webSocketUpgrade = toWebSocket && connectionUpgrades
}

func (in *inboundRequest) toEngineInput(endOfStream bool) engine.RequestHeadersInput {
	var method, path string
	if in.headers != nil {
		method = in.headers[":method"]
		path = in.headers[":path"]
	}
	cutPath, _, _ := strings.Cut(path, "?")
	isGRPC := in.grpcContentType || (in.grpcTETrailers && grpcframe.HasPackageQualifiedMethodPath(cutPath))
	return engine.RequestHeadersInput{
		Method:       method,
		Path:         path,
		Headers:      in.headers,
		TraceHeaders: in.traceHeaders,
		Duplicates:   in.duplicates,
		HasBody:      !endOfStream,
		IsWebSocket:  in.webSocketUpgrade,
		IsGRPC:       isGRPC,
	}
}

func (s *StreamingServer) checkRequestBodyHeaderLimits(headers map[string]string) error {
	if s.maxRequestBodySize <= 0 && s.requestBodyBudget == nil {
		return nil
	}
	if cl, ok := headers["content-length"]; ok {
		if n, parseErr := strconv.ParseInt(strings.TrimSpace(cl), 10, 64); parseErr == nil {
			if n == 0 {
				return nil
			}
			if s.maxRequestBodySize > 0 && n > int64(s.maxRequestBodySize) {
				return errcommon.Error{
					Code: errcommon.PayloadTooLarge,
					Msg:  fmt.Sprintf("request body exceeds the %d-byte limit", s.maxRequestBodySize),
				}
			}
			if s.requestBodyBudget != nil && n > 0 && !s.requestBodyBudget.canFit(n) {
				return rejectRequestBodyBudget()
			}
		}
	}
	if s.requestBodyBudget != nil && s.requestBodyBudget.isFull() {
		return rejectRequestBodyBudget()
	}
	return nil
}

func (s *StreamingServer) HandleRequestHeaders(ctx context.Context, reqCtx *RequestContext, req *extProcPb.ProcessingRequest_RequestHeaders) error {
	if req == nil {
		return nil
	}
	reqCtx.reqInbound.populate(reqCtx.Request, req)
	sess := reqCtx.ensureSession(ctx, s)
	action, err := sess.HandleRequestHeadersWithoutSpan(ctx, reqCtx.reqInbound.toEngineInput(req.RequestHeaders.GetEndOfStream()))
	reqCtx.RequestContext = sess.RequestContext
	if err != nil {
		return err
	}
	if !action.NeedBody && action.Decision != nil {
		applyHeaderDecision(&reqCtx.streamState, action.Decision)
		reqCtx.reqInbound.headers = nil
		reqCtx.reqInbound.duplicates = nil
		return nil
	}
	return s.checkRequestBodyHeaderLimits(reqCtx.Request.Headers)
}

func applyHeaderDecision(st *streamState, decision *engine.RoutingDecision) {
	switch decision.Kind {
	case engine.DecisionLocalReply:
		st.localResp = localReplyToImmediateResponse(decision.LocalReply)
		st.requestState = requestAnsweredLocal
	case engine.DecisionRoute:
		st.reqHeaderResp = decisionToRequestHeaderResponse(decision)
		if decision.SkipResponseProcessing {
			st.requestState = requestResponseProcessingSkipped
		}
	}
}

func (s *StreamingServer) fallbackToRandomEndpoint(ctx context.Context, reqCtx *RequestContext, requestSize int) error {
	sess := reqCtx.ensureSession(ctx, s)
	sess.SyncInboundRequestHeaders(reqCtx.reqInbound.headers, reqCtx.reqInbound.duplicates)
	decision, err := sess.FallbackToRandomEndpoint(ctx, requestSize)
	reqCtx.RequestContext = sess.RequestContext
	if err != nil {
		return err
	}
	reqCtx.reqHeaderResp = decisionToRequestHeaderResponse(&decision)
	reqCtx.reqInbound.headers = nil
	reqCtx.reqInbound.duplicates = nil
	if requestSize > 0 {
		reqCtx.reqBodyResp = envoy.GenerateRequestBodyResponses(reqCtx.Request.RawBody, true)
	}
	return nil
}

func decisionToRequestHeaderResponse(decision *engine.RoutingDecision) *extProcPb.ProcessingResponse {
	return &extProcPb.ProcessingResponse{
		Response: &extProcPb.ProcessingResponse_RequestHeaders{
			RequestHeaders: &extProcPb.HeadersResponse{
				Response: &extProcPb.CommonResponse{
					ClearRouteCache: true,
					HeaderMutation: &extProcPb.HeaderMutation{
						SetHeaders:    envoy.GenerateHeadersMutation(decision.HeaderMutations.Set),
						RemoveHeaders: decision.HeaderMutations.Remove,
					},
				},
			},
		},
		DynamicMetadata: decision.DynamicMetadata,
	}
}

func (s *StreamingServer) generateRequestHeaderResponse(ctx context.Context, reqCtx *RequestContext) *extProcPb.ProcessingResponse {
	sess := reqCtx.ensureSession(ctx, s)
	sess.SyncInboundRequestHeaders(reqCtx.reqInbound.headers, reqCtx.reqInbound.duplicates)
	mutations := sess.BuildRequestHeaderMutations(ctx)
	return &extProcPb.ProcessingResponse{
		Response: &extProcPb.ProcessingResponse_RequestHeaders{
			RequestHeaders: &extProcPb.HeadersResponse{
				Response: &extProcPb.CommonResponse{
					ClearRouteCache: true,
					HeaderMutation: &extProcPb.HeaderMutation{
						SetHeaders:    envoy.GenerateHeadersMutation(mutations.Set),
						RemoveHeaders: mutations.Remove,
					},
				},
			},
		},
		DynamicMetadata: sess.BuildRequestDynamicMetadata(),
	}
}

func (s *StreamingServer) generateHeaders(ctx context.Context, reqCtx *RequestContext) []*configPb.HeaderValueOption {
	sess := reqCtx.ensureSession(ctx, s)
	sess.SyncInboundRequestHeaders(reqCtx.reqInbound.headers, reqCtx.reqInbound.duplicates)
	return envoy.GenerateHeadersMutation(sess.BuildRequestHeaderMutations(ctx).Set)
}

func extractTraceContextFromRequest(ctx context.Context, r *requestcontrol.Request, traceHeaders http.Header) context.Context {
	ctx = tracing.ExtractGRPCMetadata(ctx)
	if r == nil {
		return tracing.BeginRequestAttribution(ctx, "")
	}
	if len(traceHeaders) > 0 {
		ctx = otel.GetTextMapPropagator().Extract(ctx, propagation.HeaderCarrier(traceHeaders))
	}
	id, _ := metadata.GetLowerCaseHeaderValue(r.Headers, metadata.FlowFairnessIDKey)
	return tracing.BeginRequestAttribution(ctx, id)
}
