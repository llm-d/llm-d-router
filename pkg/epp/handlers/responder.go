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

package handlers

import (
	"net/http"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"google.golang.org/grpc/codes"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
)

// localReplyToImmediateResponse renders an engine.LocalReply as the ext-proc
// message that ends the exchange.
func localReplyToImmediateResponse(reply *engine.LocalReply) *extProcPb.ProcessingResponse {
	statusCode := reply.StatusCode
	if statusCode == 0 {
		statusCode = http.StatusOK
	}
	var grpcStatus *extProcPb.GrpcStatus
	if reply.GRPCCode != codes.OK {
		grpcStatus = &extProcPb.GrpcStatus{Status: uint32(reply.GRPCCode)}
	}
	//#nosec G115 -- an HTTP status from net/http
	return envoy.BuildImmediateResponse(envoyTypePb.StatusCode(statusCode), envoy.GenerateHeadersMutation(reply.Headers), reply.Body, grpcStatus)
}
