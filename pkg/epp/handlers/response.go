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
	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/go-logr/logr"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
)

type responseHeaderMeta struct {
	grpcStatus    string
	hasGRPCStatus bool
}

func (in *inboundResponse) populate(resp *extProcPb.ProcessingRequest_ResponseHeaders, traceLogger logr.Logger) responseHeaderMeta {
	var meta responseHeaderMeta
	if in.populated {
		return meta
	}
	in.populated = true
	var rawHeaders []*configPb.HeaderValue
	if resp != nil {
		rawHeaders = resp.ResponseHeaders.GetHeaders().GetHeaders()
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
		in.headers[header.Key] = val
		if len(in.headers) == prevLen {
			if in.duplicates == nil {
				in.duplicates = sets.New[string]()
			}
			in.duplicates.Insert(header.Key)
		}
		if header.Key == grpcframe.HeaderStatus && !meta.hasGRPCStatus {
			meta.hasGRPCStatus = true
			meta.grpcStatus = val
		}
	}
	return meta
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

// responseBodyEnvelope holds the proto messages for one single-frame response
// body chunk. The stream reuses it for each chunk: gRPC Send serializes the
// message before returning, so fields can be overwritten afterwards. An
// envelope belongs to one stream and is never shared.
type responseBodyEnvelope struct {
	resp     *extProcPb.ProcessingResponse
	bodyResp *extProcPb.BodyResponse
	common   *extProcPb.CommonResponse
	mutation *extProcPb.BodyMutation
	streamed *extProcPb.StreamedBodyResponse
}

// message fills the envelope for one chunk whose body fits in a single frame.
func (e *responseBodyEnvelope) message(body []byte, setEoS bool, dynamicMetadata *structpb.Struct) *extProcPb.ProcessingResponse {
	if e.resp == nil {
		e.streamed = &extProcPb.StreamedBodyResponse{}
		e.mutation = &extProcPb.BodyMutation{Mutation: &extProcPb.BodyMutation_StreamedResponse{StreamedResponse: e.streamed}}
		e.common = &extProcPb.CommonResponse{BodyMutation: e.mutation}
		e.bodyResp = &extProcPb.BodyResponse{Response: e.common}
		e.resp = &extProcPb.ProcessingResponse{Response: &extProcPb.ProcessingResponse_ResponseBody{ResponseBody: e.bodyResp}}
	}
	e.streamed.Body = body
	e.streamed.EndOfStream = setEoS
	e.resp.DynamicMetadata = dynamicMetadata
	return e.resp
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
