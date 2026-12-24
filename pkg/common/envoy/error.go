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

package envoy

import (
	"errors"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// BuildErrResponse maps an error to an Envoy ImmediateResponse with the appropriate
// HTTP status code and a JSON body in the error envelope of apiType, with
// requestID appended to the message. If the error code is not recognized, it
// returns a gRPC error instead of an ImmediateResponse.
func BuildErrResponse(err error, apiType reqcommon.APIType, requestID string) (*extProcPb.ProcessingResponse, error) {
	// The headers are serialized below and not kept, so the error is formatted
	// without them and FormatError does not copy the map.
	var headers map[string]string
	toFormat := err
	if e, ok := err.(errcommon.Error); ok {
		headers, e.Headers = e.Headers, nil
		toFormat = e
	}
	formatted, formatErr := errcommon.FormatError(toFormat, apiType, requestID)
	if errors.Is(formatErr, errcommon.ErrNoHTTPStatus) {
		return nil, status.Errorf(status.Code(err), "failed to handle request: %v", err)
	}
	if formatErr != nil {
		return nil, status.Error(codes.Internal, formatErr.Error())
	}

	contentType := &configPb.HeaderValueOption{
		Header: &configPb.HeaderValue{Key: reqcommon.HeaderContentType, RawValue: []byte(reqcommon.ContentTypeJSON)},
	}
	setHeaders := append([]*configPb.HeaderValueOption{contentType}, GenerateHeadersMutation(headers)...)

	// Envoy applies the gRPC status only to a gRPC request.
	var grpcStatus *extProcPb.GrpcStatus
	if formatted.GRPCCode != codes.OK {
		grpcStatus = &extProcPb.GrpcStatus{Status: uint32(formatted.GRPCCode)}
	}

	//#nosec G115 -- an HTTP status from net/http
	return BuildImmediateResponse(envoyTypePb.StatusCode(formatted.StatusCode), setHeaders, formatted.Body, grpcStatus), nil
}
