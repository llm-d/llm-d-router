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
	"maps"
	"net"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	configPb "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/propagation"
	"google.golang.org/protobuf/types/known/structpb"
	"k8s.io/apimachinery/pkg/util/sets"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/envoy"
	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

func (in *inboundRequest) populate(r *requestcontrol.Request, req *extProcPb.ProcessingRequest_RequestHeaders) {
	if in.populated {
		return
	}
	in.populated = true
	if req == nil || req.RequestHeaders == nil || req.RequestHeaders.Headers == nil {
		if r.Headers == nil {
			r.Headers = make(map[string]string)
		}
		return
	}

	rawHeaders := req.RequestHeaders.Headers.Headers
	if len(r.Headers) == 0 {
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
		r.Headers[key] = val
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

func (s *StreamingServer) HandleRequestHeaders(ctx context.Context, reqCtx *RequestContext, req *extProcPb.ProcessingRequest_RequestHeaders) error {
	if req == nil {
		return nil
	}
	reqCtx.RequestReceivedTimestamp = time.Now()
	reqCtx.reqInbound.populate(reqCtx.Request, req)

	path, _, _ := strings.Cut(reqCtx.Request.Headers[":path"], "?")
	isGRPC := reqCtx.reqInbound.grpcContentType ||
		(reqCtx.reqInbound.grpcTETrailers && grpcframe.HasPackageQualifiedMethodPath(path))
	if isGRPC && !s.parserRegistry.AllowsGRPCMethod(path) {
		log.FromContext(ctx).V(logutil.DEFAULT).Info("rejected gRPC method outside the allowlist", "path", path)
		return errcommon.Error{Code: errcommon.Forbidden, Msg: "gRPC method is not allowed"}
	}

	// Responders run before the EndOfStream fallback so they can intercept bodyless
	// GETs (e.g. /v1/models) that would otherwise be routed to a random endpoint.
	if handled, err := s.tryRespondLocally(ctx, reqCtx); handled {
		return err
	}

	// Check before the bodyless and WebSocket paths can select an endpoint.
	if !isGRPC && !s.parserRegistry.AllowsHTTPPath(fwkrequest.GetRequestPath(reqCtx.Request.Headers)) {
		return errcommon.Error{Code: errcommon.Forbidden, Msg: "HTTP path is not allowed"}
	}

	// Envoy sends a WebSocket upgrade's headers with no EndOfStream, so the
	// body-end scheduling trigger never arrives: route the upgrade here and
	// close the ext_proc stream. The check precedes the EndOfStream fallback
	// so an upgrade marked EoS still schedules.
	if reqCtx.reqInbound.webSocketUpgrade {
		// RFC 6455 section 4.1 requires GET. Other methods would carry a body
		// past admission control.
		if reqCtx.Request.Headers[":method"] != http.MethodGet {
			return errcommon.Error{Code: errcommon.BadRequest, Msg: "WebSocket upgrade requires the GET method"}
		}
		// The session stays on one pod for its lifetime, so the upgrade is its
		// only routing decision: schedule it like any other request. With no
		// body, only header- and metrics-derived signals apply.
		reqCtx.ObjectiveKey, _ = metadata.GetLowerCaseHeaderValue(reqCtx.Request.Headers, metadata.ObjectiveKey)
		reqCtx.TargetModelName, _ = metadata.GetLowerCaseHeaderValue(reqCtx.Request.Headers, metadata.ModelNameRewriteKey)
		body := &fwkrequest.InferenceRequestBody{Model: websocketUpgradeModel(reqCtx)}
		updated, directorErr := s.director.HandleRequest(ctx, &reqCtx.RequestContext, body)
		reqCtx.apply(updated)
		if directorErr != nil {
			return directorErr
		}
		reqCtx.reqHeaderResp = s.generateRequestHeaderResponse(ctx, reqCtx)
		reqCtx.reqInbound.headers = nil
		reqCtx.reqInbound.duplicates = nil
		// Count the upgrade in the request counter, like the body path; the
		// zero body size stays out of the size histogram, and eviction
		// tracking is bounded by the ext_proc stream, not the session.
		fairnessID, _ := extractFairnessAndPriority(reqCtx)
		metrics.RecordRequestCounter(reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, reqCtx.Priority)
		reqCtx.requestState = requestResponseProcessingSkipped
		return nil
	}

	// an EoS in the request headers means this request has no body or trailers.
	if req.RequestHeaders.GetEndOfStream() {
		// We will route this request to a random endpoint as this is assumed to just be a GET
		// More context: https://github.com/kubernetes-sigs/gateway-api-inference-extension/pull/526
		// The above PR will address endpoint admission, but currently any request without a body will be
		// routed to a random upstream endpoint.
		return s.fallbackToRandomEndpoint(ctx, reqCtx, 0)
	}

	reqCtx.ObjectiveKey, _ = metadata.GetLowerCaseHeaderValue(reqCtx.Request.Headers, metadata.ObjectiveKey)
	reqCtx.TargetModelName, _ = metadata.GetLowerCaseHeaderValue(reqCtx.Request.Headers, metadata.ModelNameRewriteKey)

	if s.maxRequestBodySize > 0 || s.requestBodyBudget != nil {
		if cl, ok := reqCtx.Request.Headers["content-length"]; ok {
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
	}
	if s.requestBodyBudget != nil && s.requestBodyBudget.isFull() {
		return rejectRequestBodyBudget()
	}

	return nil
}

// websocketUpgradeModel returns the client-facing model from the ?model=
// path query. The rewrite header stays in TargetModelName as the target, so
// the request counter keeps both labels like the body path; the Director
// fills an empty TargetModelName from the returned model.
func websocketUpgradeModel(reqCtx *RequestContext) string {
	rawPath := reqCtx.Request.Headers[":path"]
	if rawPath == "" {
		return ""
	}
	parsed, err := url.Parse(rawPath)
	if err != nil {
		return ""
	}
	return parsed.Query().Get("model")
}

func (s *StreamingServer) fallbackToRandomEndpoint(ctx context.Context, reqCtx *RequestContext, requestSize int) error {
	return s.fallbackToEndpoint(ctx, reqCtx, s.director.GetRandomEndpoint(), requestSize)
}

// fallbackToEndpoint routes reqCtx to endpoint, answering with the no-endpoints
// rejection when endpoint is nil.
func (s *StreamingServer) fallbackToEndpoint(ctx context.Context, reqCtx *RequestContext, endpoint *fwkdl.EndpointMetadata, requestSize int) error {
	if endpoint == nil {
		return errcommon.Error{
			Code:    errcommon.ServiceUnavailable,
			Msg:     "no pods available in datastore",
			Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
		}
	}
	if endpoint.RankByHeader {
		if reqCtx.Request.Headers == nil {
			reqCtx.Request.Headers = map[string]string{}
		}
		reqCtx.Request.Headers[routing.DataParallelRankHeader] = strconv.Itoa(endpoint.RankIndex)
	}
	reqCtx.TargetEndpoint = net.JoinHostPort(endpoint.GetIPAddress(), endpoint.GetPort())
	reqCtx.RequestSize = requestSize
	reqCtx.reqHeaderResp = s.generateRequestHeaderResponse(ctx, reqCtx)
	reqCtx.reqInbound.headers = nil
	reqCtx.reqInbound.duplicates = nil

	if requestSize > 0 {
		reqCtx.reqBodyResp = envoy.GenerateRequestBodyResponses(reqCtx.Request.RawBody, true)
	}
	return nil
}

func (s *StreamingServer) generateRequestHeaderResponse(ctx context.Context, reqCtx *RequestContext) *extProcPb.ProcessingResponse {
	// The Endpoint Picker supports two approaches to communicating the target endpoint, as a request header
	// and as an unstructure ext-proc response metadata key/value pair. This enables different integration
	// options for gateway providers.
	var endpointScores map[string]float64
	if s.emitEndpointScores {
		endpointScores = reqCtx.TargetEndpointScores
	}
	dynamicMetadata := s.generateMetadata(reqCtx.TargetEndpoint, endpointScores)
	if reqCtx.Response.DynamicMetadata != nil {
		if dynamicMetadata.Fields == nil {
			dynamicMetadata.Fields = make(map[string]*structpb.Value)
		}
		maps.Copy(dynamicMetadata.Fields, reqCtx.Response.DynamicMetadata.Fields)
	}

	setHeaders := s.generateHeaders(ctx, reqCtx)
	return &extProcPb.ProcessingResponse{
		Response: &extProcPb.ProcessingResponse_RequestHeaders{
			RequestHeaders: &extProcPb.HeadersResponse{
				Response: &extProcPb.CommonResponse{
					ClearRouteCache: true,
					HeaderMutation: &extProcPb.HeaderMutation{
						SetHeaders:    setHeaders,
						RemoveHeaders: unsetRoutingHeaders(reqCtx.Request, reqCtx.reqInbound.headers, setHeaders, s.forwardInputControlHeaders),
					},
				},
			},
		},
		DynamicMetadata: dynamicMetadata,
	}
}

func (s *StreamingServer) generateHeaders(ctx context.Context, reqCtx *RequestContext) []*configPb.HeaderValueOption {
	// can likely refactor these two bespoke headers to be updated in PostDispatch, to centralize logic.
	headers := make([]*configPb.HeaderValueOption, 0, 4)
	headers = append(headers, &configPb.HeaderValueOption{
		Header: &configPb.HeaderValue{
			Key:      metadata.DestinationEndpointKey,
			RawValue: []byte(reqCtx.TargetEndpoint),
		},
	})
	if reqCtx.RequestSize > 0 {
		// We need to update the content length header if the body is mutated, see Envoy doc:
		// https://www.envoyproxy.io/docs/envoy/latest/api-v3/extensions/filters/http/ext_proc/v3/processing_mode.proto
		headers = append(headers, &configPb.HeaderValueOption{
			Header: &configPb.HeaderValue{
				Key:      "Content-Length",
				RawValue: []byte(strconv.Itoa(reqCtx.RequestSize)),
			},
		})
	}

	// Inject trace context headers for propagation to downstream services
	traceHeaders := make(map[string]string)
	propagator := otel.GetTextMapPropagator()
	propagator.Inject(ctx, propagation.MapCarrier(traceHeaders))
	for key, value := range traceHeaders {
		headers = append(headers, &configPb.HeaderValueOption{
			Header: &configPb.HeaderValue{
				Key:      key,
				RawValue: []byte(value),
			},
		})
	}

	// Hand the resolved fairness identity to the P/D sidecar so its spans carry it.
	if id, source, ok := tracing.AttributionHandoff(ctx); ok {
		headers = append(headers,
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{Key: tracing.FairnessIDHandoffHeader, RawValue: []byte(id)}},
			&configPb.HeaderValueOption{Header: &configPb.HeaderValue{Key: tracing.FairnessSourceHandoffHeader, RawValue: []byte(source)}},
		)
	}

	// Emit only non-system-owned headers added or changed relative to what Envoy
	// already carries on the request.
	inbound := reqCtx.reqInbound.headers
	for key, value := range reqCtx.Request.Headers {
		if origVal, ok := inbound[key]; ok && origVal == value && !reqCtx.reqInbound.duplicates.Has(key) {
			continue
		}
		// A hub forwards the client's input-control headers, raw, to the cluster EPP
		// that reads them: all of them, not only objective and fairness ID. The
		// cluster EPP resolves the tenant itself. The TTL is forwarded unchanged; a
		// hub normally runs without flow control, so the request has not waited at
		// the hub.
		forwarded := s.forwardInputControlHeaders && request.InputControlHeaders.Has(key)
		if request.IsSystemOwnedHeader(key) && !forwarded {
			continue
		}
		headers = append(headers, &configPb.HeaderValueOption{
			Header: &configPb.HeaderValue{
				Key:      key,
				RawValue: []byte(value),
			},
		})
	}
	return headers
}

// eppOwnedHeaders reach the forwarded request only with a value EPP set.
var (
	eppOwnedHeaders = request.InputControlHeaders.
			Union(request.ScreeningHeaders).
			Union(request.CallerAuthHeaders).
			Union(request.OutputInjectionHeaders).
			Union(request.InternalRoutingHeaders).
			Union(request.TracePropagationHeaders)
	eppOwnedHeaderList = sets.List(eppOwnedHeaders)
)

func hasSetHeader(setHeaders []*configPb.HeaderValueOption, lowerKey string) bool {
	for _, h := range setHeaders {
		if strings.EqualFold(h.GetHeader().GetKey(), lowerKey) {
			return true
		}
	}
	return false
}

// unsetRoutingHeaders lists the EPP-owned headers that setHeaders does not
// carry, and the client headers a plugin deleted from req. Envoy forwards a
// client header unless the mutation removes it.
func unsetRoutingHeaders(req *requestcontrol.Request, inbound map[string]string, setHeaders []*configPb.HeaderValueOption, forwardInputControlHeaders bool) []string {
	remove := make([]string, 0, len(eppOwnedHeaderList))
	for _, key := range eppOwnedHeaderList {
		if hasSetHeader(setHeaders, key) {
			continue
		}
		if forwardInputControlHeaders && request.InputControlHeaders.Has(key) {
			if _, ok := req.Headers[key]; ok {
				continue
			}
		}
		remove = append(remove, key)
	}
	addedDeleted := false
	for key := range inbound {
		if strings.HasPrefix(key, ":") || key == "host" {
			continue
		}
		if _, ok := req.Headers[key]; !ok && !eppOwnedHeaders.Has(key) && !request.IsSystemOwnedHeader(key) && !hasSetHeader(setHeaders, key) {
			remove = append(remove, key)
			addedDeleted = true
		}
	}
	if addedDeleted {
		slices.Sort(remove)
	}
	return remove
}

func (s *StreamingServer) generateMetadata(endpoint string, endpointScores map[string]float64) *structpb.Struct {
	endpointFields := map[string]*structpb.Value{
		metadata.DestinationEndpointKey: {
			Kind: &structpb.Value_StringValue{
				StringValue: endpoint,
			},
		},
	}
	if len(endpointScores) > 0 {
		scoreFields := make(map[string]*structpb.Value, len(endpointScores))
		for endpointAddress, score := range endpointScores {
			scoreFields[endpointAddress] = structpb.NewNumberValue(score)
		}
		endpointFields[metadata.DestinationEndpointScoresKey] = structpb.NewStructValue(&structpb.Struct{Fields: scoreFields})
	}

	return &structpb.Struct{
		Fields: map[string]*structpb.Value{
			metadata.DestinationEndpointNamespace: {
				Kind: &structpb.Value_StructValue{
					StructValue: &structpb.Struct{
						Fields: endpointFields,
					},
				},
			},
		},
	}
}
