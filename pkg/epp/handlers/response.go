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

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

type responseHeaderMeta struct {
	statusCode    string
	isEventStream bool
	grpcStatus    string
	hasGRPCStatus bool
}

func (in *inboundResponse) populate(r *requestcontrol.Response, resp *extProcPb.ProcessingRequest_ResponseHeaders, traceLogger logr.Logger) responseHeaderMeta {
	var meta responseHeaderMeta
	if in.populated {
		return meta
	}
	in.populated = true
	var rawHeaders []*configPb.HeaderValue
	if resp != nil {
		rawHeaders = resp.ResponseHeaders.GetHeaders().GetHeaders()
	}
	if r != nil {
		if len(r.Headers) == 0 {
			r.Headers = make(map[string]string, len(rawHeaders))
		} else {
			clear(r.Headers)
		}
	}
	in.headers = make(map[string]string, len(rawHeaders))
	in.duplicates = nil
	traceEnabled := traceLogger.Enabled()
	for _, header := range rawHeaders {
		if header == nil {
			continue
		}
		val := envoy.GetHeaderValue(header)
		if traceEnabled {
			traceLogger.Info("header", "key", header.Key, "value", val)
		}
		prevLen := len(in.headers)
		if r != nil {
			r.Headers[header.Key] = val
		}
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
			if !meta.hasGRPCStatus {
				meta.hasGRPCStatus = true
				meta.grpcStatus = val
			}
		}
	}
	return meta
}

func (s *StreamingServer) HandleResponseHeaders(ctx context.Context, reqCtx *RequestContext, resp *extProcPb.ProcessingRequest_ResponseHeaders) *RequestContext {
	var meta responseHeaderMeta
	if !reqCtx.respInbound.populated {
		meta = reqCtx.respInbound.populate(reqCtx.Response, resp, logr.Discard())
	}
	sess := reqCtx.ensureSession(ctx, s)
	var reqMeta map[string]any
	if reqCtx.Request != nil {
		reqMeta = reqCtx.Request.Metadata
	}
	sess.OnResponseHeaders(ctx, engine.ResponseHeadersInput{
		Headers:       reqCtx.respInbound.headers,
		Duplicates:    reqCtx.respInbound.duplicates,
		GRPCStatus:    meta.grpcStatus,
		HasGRPCStatus: meta.hasGRPCStatus,
		Metadata:      reqMeta,
	})
	reqCtx.RequestContext = sess.RequestContext
	return reqCtx
}

func (s *StreamingServer) HandleResponseBody(ctx context.Context, reqCtx *RequestContext, responseBytes []byte, endOfStream bool) *RequestContext {
	sess := reqCtx.ensureSession(ctx, s)
	sess.HandleResponseBody(ctx, responseBytes, endOfStream)
	reqCtx.RequestContext = sess.RequestContext
	return reqCtx
}

func actionToResponseHeaderResponse(action engine.ResponseHeaderAction) *extProcPb.ProcessingResponse {
	return &extProcPb.ProcessingResponse{
		Response: &extProcPb.ProcessingResponse_ResponseHeaders{
			ResponseHeaders: &extProcPb.HeadersResponse{
				Response: &extProcPb.CommonResponse{
					HeaderMutation: &extProcPb.HeaderMutation{
						SetHeaders:    envoy.GenerateHeadersMutation(action.Mutations.Set),
						RemoveHeaders: action.Mutations.Remove,
					},
				},
			},
		},
		DynamicMetadata: action.DynamicMetadata,
	}
}

func (s *StreamingServer) generateResponseHeaderResponse(reqCtx *RequestContext) *extProcPb.ProcessingResponse {
	sess := reqCtx.ensureSession(context.Background(), s)
	sess.SyncInboundResponseHeaders(reqCtx.respInbound.headers, reqCtx.respInbound.duplicates)
	mutations := sess.BuildResponseHeaderMutations()
	return &extProcPb.ProcessingResponse{
		Response: &extProcPb.ProcessingResponse_ResponseHeaders{
			ResponseHeaders: &extProcPb.HeadersResponse{
				Response: &extProcPb.CommonResponse{
					HeaderMutation: &extProcPb.HeaderMutation{
						SetHeaders:    envoy.GenerateHeadersMutation(mutations.Set),
						RemoveHeaders: mutations.Remove,
					},
				},
			},
		},
	}
}

func (s *StreamingServer) generateResponseHeaders(reqCtx *RequestContext) []*configPb.HeaderValueOption {
	sess := reqCtx.ensureSession(context.Background(), s)
	sess.SyncInboundResponseHeaders(reqCtx.respInbound.headers, reqCtx.respInbound.duplicates)
	return envoy.GenerateHeadersMutation(sess.BuildResponseHeaderMutations().Set)
}

func generateResponseBodyResponses(responseBodyBytes []byte, setEoS bool, dynamicMetadata *structpb.Struct) []*extProcPb.ProcessingResponse {
	commonResponses := envoy.BuildChunkedBodyResponses(responseBodyBytes, setEoS)
	responses := make([]*extProcPb.ProcessingResponse, 0, len(commonResponses))
	for _, commonResp := range commonResponses {
		responses = append(responses, &extProcPb.ProcessingResponse{
			Response: &extProcPb.ProcessingResponse_ResponseBody{
				ResponseBody: &extProcPb.BodyResponse{
					Response: commonResp,
				},
			},
		})
	}
	if len(responses) > 0 && dynamicMetadata != nil {
		responses[len(responses)-1].DynamicMetadata = dynamicMetadata
	}
	return responses
}
