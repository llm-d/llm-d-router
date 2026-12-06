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
	"github.com/llm-d/llm-d-router/pkg/epp/util/request"
)

func (s *StreamingServer) HandleRequestHeaders(ctx context.Context, reqCtx *RequestContext, req *extProcPb.ProcessingRequest_RequestHeaders) error {
	reqCtx.RequestReceivedTimestamp = time.Now()

	if err := s.rejectDisallowedGRPCMethod(ctx, req); err != nil {
		return err
	}

	// Responders run before the EndOfStream fallback so they can intercept bodyless
	// GETs (e.g. /v1/models) that would otherwise be routed to a random endpoint.
	if handled, err := s.tryRespondLocally(ctx, reqCtx, req); handled {
		return err
	}

	// Envoy sends the body of a WebSocket upgrade, and then the connection's
	// frames, with no EndOfStream, so the body-end scheduling trigger never
	// arrives. Route a GET upgrade now and close the ext_proc stream. The
	// check runs before the EndOfStream fallback below so an upgrade that
	// arrives with EndOfStream set still schedules instead of degrading to
	// the random-endpoint fallback.
	if isWebSocketUpgrade(req) {
		// RFC 6455 section 4.1 requires GET. Other methods would carry a body
		// past admission control.
		if envoy.ExtractHeaderValue(req, ":method") != http.MethodGet {
			return errcommon.Error{Code: errcommon.BadRequest, Msg: "WebSocket upgrade requires the GET method"}
		}
		// The session stays on one pod for its lifetime, so the upgrade is the
		// only routing decision this connection gets: run it through the same
		// scheduling pipeline (admission, filters, scorers, picker) as any
		// other request instead of a random pick. The upgrade carries no body,
		// so body-derived signals (prefix-cache affinity) contribute nothing;
		// header- and metrics-derived signals (session affinity, load aware,
		// queue depth, KV utilization) decide.
		collectClientHeaders(reqCtx, req)
		body := &fwkrequest.InferenceRequestBody{Model: websocketUpgradeModel(reqCtx)}
		var directorErr error
		reqCtx, directorErr = s.director.HandleRequest(ctx, reqCtx, body)
		if directorErr != nil {
			return directorErr
		}
		// Envoy owns the protocol upgrade and forwards the client's original
		// connection and upgrade headers itself. Keep those hop-by-hop
		// headers out of the mutation entirely -- neither set nor removed:
		// echoing them would duplicate Envoy's upgrade handling, and removing
		// them would strip the upgrade from the upstream request and fail the
		// handshake at the pod.
		reqCtx.Request.dropClientHeader("connection")
		reqCtx.Request.dropClientHeader("upgrade")
		reqCtx.reqHeaderResp = s.generateRequestHeaderResponse(ctx, reqCtx)
		// The upgrade is a routed request like any other, so it counts in the
		// request counter, keeping the client-facing and target model labels
		// like the body path. Its body size is zero by construction, so the
		// size histogram stays out. In-flight metrics and eviction tracking
		// are bounded by the ext_proc stream: the requestEvictor registers
		// the upgrade at PreRequest and the Process defer deregisters it
		// right after the header response is sent, long before the session
		// ends.
		fairnessID, _ := extractFairnessAndPriority(reqCtx)
		metrics.RecordRequestCounter(reqCtx.IncomingModelName, reqCtx.TargetModelName, reqCtx.apiSurface, fairnessID, reqCtx.Priority)
		reqCtx.requestState = requestResponseProcessingSkipped
		return nil
	}

	// an EoS in the request headers means this request has no body or trailers.
	if req.RequestHeaders.EndOfStream {
		// We will route this request to a random endpoint as this is assumed to just be a GET
		// More context: https://github.com/kubernetes-sigs/gateway-api-inference-extension/pull/526
		// The above PR will address endpoint admission, but currently any request without a body will be
		// routed to a random upstream endpoint.
		return s.fallbackToRandomEndpoint(ctx, reqCtx, 0)
	}

	collectClientHeaders(reqCtx, req)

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

// rejectDisallowedGRPCMethod returns a Forbidden error for a gRPC call to a
// method that no parser claims and the allowlist does not name. It runs before
// a responder or the bodyless fallback can route the request.
func (s *StreamingServer) rejectDisallowedGRPCMethod(ctx context.Context, req *extProcPb.ProcessingRequest_RequestHeaders) error {
	hasContentType, hasTETrailers := detectGRPCHeaders(req)
	if !hasContentType && !hasTETrailers {
		return nil
	}
	path, _, _ := strings.Cut(envoy.ExtractHeaderValue(req, ":path"), "?")
	if !hasContentType && !grpcframe.HasPackageQualifiedMethodPath(path) {
		return nil
	}
	if s.parserRegistry.AllowsGRPCMethod(path) {
		return nil
	}
	log.FromContext(ctx).V(logutil.DEFAULT).Info("rejected gRPC method outside the allowlist", "path", path)
	return errcommon.Error{Code: errcommon.Forbidden, Msg: "gRPC method is not allowed"}
}

// detectGRPCHeaders reports whether req carries a gRPC content-type or a te
// header containing trailers. Python grpcio drops content-type without
// validating it and keys only on te: trailers, while tonic and grpc-go require
// a gRPC content-type. Every header line is scanned until a gRPC content-type
// is seen because a request may carry duplicate lines.
func detectGRPCHeaders(req *extProcPb.ProcessingRequest_RequestHeaders) (hasContentType, hasTETrailers bool) {
	if req == nil || req.RequestHeaders == nil || req.RequestHeaders.Headers == nil {
		return false, false
	}
	for _, h := range req.RequestHeaders.Headers.Headers {
		if strings.EqualFold(h.Key, reqcommon.HeaderContentType) && grpcframe.IsContentType(envoy.GetHeaderValue(h)) {
			return true, false
		}
		if !hasTETrailers && strings.EqualFold(h.Key, grpcframe.HeaderTE) && grpcframe.HasTETrailers(envoy.GetHeaderValue(h)) {
			hasTETrailers = true
		}
	}
	return false, hasTETrailers
}

// isWebSocketUpgrade reports whether req asks to upgrade to WebSocket (RFC 6455
// section 4.1). Connection and Upgrade are list fields and may arrive split
// across several header lines (RFC 9110 section 5.3), so every line is scanned.
func isWebSocketUpgrade(req *extProcPb.ProcessingRequest_RequestHeaders) bool {
	toWebSocket := false
	connectionUpgrades := false
	for _, header := range req.RequestHeaders.Headers.Headers {
		switch strings.ToLower(header.Key) {
		case "upgrade":
			if strings.EqualFold(strings.TrimSpace(envoy.GetHeaderValue(header)), "websocket") {
				toWebSocket = true
			}
		case "connection":
			for _, token := range strings.Split(envoy.GetHeaderValue(header), ",") {
				if strings.EqualFold(strings.TrimSpace(token), "upgrade") {
					connectionUpgrades = true
				}
			}
		}
	}
	return toWebSocket && connectionUpgrades
}

// collectClientHeaders copies the client's request headers into the request
// context, skipping internal routing headers, and resolves the objective and
// model-rewrite keys from them.
func collectClientHeaders(reqCtx *RequestContext, req *extProcPb.ProcessingRequest_RequestHeaders) {
	headers := req.RequestHeaders.Headers.Headers
	reqCtx.Request.clientHeaderNames = make([]string, 0, len(headers))
	for _, header := range headers {
		key := strings.ToLower(header.Key)
		if request.InternalRoutingHeaders.Has(key) {
			continue
		}
		if _, seen := reqCtx.Request.Headers[key]; !seen && !strings.HasPrefix(key, ":") && key != "host" {
			reqCtx.Request.clientHeaderNames = append(reqCtx.Request.clientHeaderNames, key)
		}
		reqCtx.Request.Headers[key] = envoy.GetHeaderValue(header)
	}

	reqCtx.ObjectiveKey, _ = metadata.GetLowerCaseHeaderValue(reqCtx.Request.Headers, metadata.ObjectiveKey)
	reqCtx.TargetModelName, _ = metadata.GetLowerCaseHeaderValue(reqCtx.Request.Headers, metadata.ModelNameRewriteKey)
}

// websocketUpgradeModel resolves the model a WebSocket upgrade targets and
// records it on the request context. An upgrade carries no body, so the model
// comes from the rewrite header (already resolved by collectClientHeaders) or
// the ?model= query parameter of the request path. An empty result schedules
// the upgrade against the pool's default objective.
// websocketUpgradeModel resolves the client-facing model a WebSocket upgrade
// targets and records it on the request context. An upgrade carries no body,
// so the client-facing model comes from the ?model= query parameter of the
// request path -- never from the rewrite header, which collectClientHeaders
// already recorded in TargetModelName as the target: feeding the target back
// as the incoming model would collapse the request counter's model labels,
// unlike the body path, which keeps both. An empty result schedules the
// upgrade against the pool's default objective.
func websocketUpgradeModel(reqCtx *RequestContext) string {
	rawPath := reqCtx.Request.Headers[":path"]
	if rawPath == "" {
		return ""
	}
	parsed, err := url.Parse(rawPath)
	if err != nil {
		return ""
	}
	model := parsed.Query().Get("model")
	if model != "" && reqCtx.TargetModelName == "" {
		reqCtx.TargetModelName = model
	}
	return model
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
						RemoveHeaders: unsetRoutingHeaders(reqCtx.Request, setHeaders),
					},
				},
			},
		},
		DynamicMetadata: dynamicMetadata,
	}
}

func (s *StreamingServer) generateHeaders(ctx context.Context, reqCtx *RequestContext) []*configPb.HeaderValueOption {
	// can likely refactor these two bespoke headers to be updated in PostDispatch, to centralize logic.
	headers := []*configPb.HeaderValueOption{
		{
			Header: &configPb.HeaderValue{
				Key:      metadata.DestinationEndpointKey,
				RawValue: []byte(reqCtx.TargetEndpoint),
			},
		},
	}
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

	// Include any non-system-owned headers.
	for key, value := range reqCtx.Request.Headers {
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
var eppOwnedHeaders = request.InputControlHeaders.
	Union(request.ScreeningHeaders).
	Union(request.CallerAuthHeaders).
	Union(request.OutputInjectionHeaders).
	Union(request.InternalRoutingHeaders).
	Union(request.TracePropagationHeaders)

// unsetRoutingHeaders lists the EPP-owned headers that setHeaders does not
// carry, and the client headers a plugin deleted from req. Envoy forwards a
// client header unless the mutation removes it.
func unsetRoutingHeaders(req *Request, setHeaders []*configPb.HeaderValueOption) []string {
	set := sets.New[string]()
	for _, h := range setHeaders {
		set.Insert(strings.ToLower(h.GetHeader().GetKey()))
	}
	remove := eppOwnedHeaders.Difference(set)
	for _, key := range req.clientHeaderNames {
		if _, ok := req.Headers[key]; !ok && !set.Has(key) && !request.IsSystemOwnedHeader(key) {
			remove.Insert(key)
		}
	}
	return sets.List(remove)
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
