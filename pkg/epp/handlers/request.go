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
	"net/http"
	"strings"

	extProcFilterPb "github.com/envoyproxy/go-control-plane/envoy/extensions/filters/http/ext_proc/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"k8s.io/apimachinery/pkg/util/sets"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

func (in *inboundRequest) populate(req *extProcPb.ProcessingRequest_RequestHeaders) {
	if in.populated {
		return
	}
	in.populated = true
	if req == nil || req.RequestHeaders == nil || req.RequestHeaders.Headers == nil {
		return
	}

	rawHeaders := req.RequestHeaders.Headers.Headers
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

		OmitRoutingTargets: true,
	}
}

// skipsRequestBody reports that Envoy sends no request body on the ext_proc
// stream. Envoy 1.34 and later send the modes of the route with the headers.
func skipsRequestBody(req *extProcPb.ProcessingRequest) bool {
	modes := req.GetProtocolConfig()
	return modes != nil && modes.GetRequestBodyMode() == extProcFilterPb.ProcessingMode_NONE && !req.GetRequestHeaders().GetEndOfStream()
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
