/*
Copyright 2025 The llm-d Authors.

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

package proxy

import (
	"context"
	"encoding/json"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/codes"
	"go.opentelemetry.io/otel/trace"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	metricsutil "github.com/llm-d/llm-d-router/pkg/common/observability/metrics"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/metrics"
)

// contextKey is a custom type for context keys to avoid collisions
type contextKey string

const requestStartTimeKey contextKey = "request_start_time"

// prefillDPRankKey holds the data-parallel rank the EPP picked on the prefill worker.
const prefillDPRankKey contextKey = "prefill_dp_rank"

func openAIAPIAttr(apiType reqcommon.APIType) attribute.KeyValue {
	return semconv.LLMDOpenAIAPI(apiType.String())
}

// disaggregatedPrefillHandler routes OpenAI-style requests: optional encoder (EPD) stage,
// optional P/D prefill when the prefill header is set, otherwise decoder (or data-parallel).
func (s *Server) disaggregatedPrefillHandler(apiType reqcommon.APIType) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		requestStart := time.Now()
		w, status := captureResponseStatus(w)
		metrics.RecordRequest(apiType.String())
		tracer := tracing.Tracer(tracerScope)
		ctx, span := tracer.Start(r.Context(), "forward_request",
			trace.WithSpanKind(trace.SpanKindServer),
		)
		defer span.End()
		ctx = context.WithValue(ctx, toolCallingRequestSpanKey, span)
		ctx = context.WithValue(ctx, toolCallingTelemetryEnabledKey{}, s.config.EnableToolCallingTelemetry)

		// Tag this handler's log lines with the trace they belong to. The proxy
		// logger is process-scoped, so seed it into the context, where the
		// connectors this handler dispatches to read it.
		ctx = tracing.LoggerWithSpanContext(log.IntoContext(ctx, s.logger), span)
		logger := log.FromContext(ctx)

		ctx = context.WithValue(ctx, requestStartTimeKey, requestStart)
		ctx, summary := withRequestSummary(ctx)
		r = r.WithContext(ctx)
		w = stampFailedStage(w, summary)

		requestPath := ""
		if r.URL != nil {
			requestPath = r.URL.Path
		}
		span.SetAttributes(
			semconv.LLMDPDProxyConnector(s.config.KVConnector),
			semconv.LLMDPDProxyKVConnector(s.config.KVConnector),
			semconv.LLMDPDProxyECConnector(s.config.ECConnector),
			semconv.LLMDPDProxyRequestPath(requestPath),
			openAIAPIAttr(apiType),
		)
		// The same attribute, and the same validated value, the EPP sets on its
		// request span, so one request ID finds the trace across both components.
		// The lookup is behind the recording check because this handler runs on
		// every sidecar request and an unsampled span discards the attribute.
		if span.IsRecording() {
			if requestID := errorRequestID(r); requestID != "" {
				span.SetAttributes(semconv.GenAIRequestID(requestID))
			}
		}

		prefillHostPorts := routing.TakeRoutingHeaderValues(r.Header, routing.PrefillEndpointHeader)

		if len(prefillHostPorts) == 1 {
			prefillHostPorts = strings.Split(prefillHostPorts[0], ",")
		}

		numHosts := len(prefillHostPorts)
		var prefillHostPort string
		if numHosts > 0 {
			if s.config.EnablePrefillerSampling {
				prefillHostPort = strings.TrimSpace(prefillHostPorts[s.prefillSamplerFn(numHosts)])
			} else {
				prefillHostPort = strings.TrimSpace(prefillHostPorts[0])
			}
		}

		// Every request ends with one line at the default level; per-stage
		// lines stay at debug.
		route := requestRoute{path: metricsutil.DisaggPathDecodeOnly}
		if s.config.DecoderURL != nil {
			route.decoder = s.config.DecoderURL.Host
		}
		if prefillHostPort != "" {
			route.path = metricsutil.DisaggPathPrefillDecode
			route.prefiller = prefillHostPort
		}
		defer func() {
			// A gRPC error is an HTTP 200 with a grpc-status header or
			// trailer, so the HTTP status alone does not show it.
			grpcStatus, _ := grpcframe.Status(w.Header())
			if grpcStatus != "" && grpcStatus != grpcframe.StatusOK {
				span.SetStatus(codes.Error, "grpc-status "+grpcStatus)
			}
			summary.log(logger, route, status, grpcStatus, time.Since(requestStart))
		}()

		if len(prefillHostPort) == 0 {
			logger.V(logging.DEBUG).Info("skip disaggregated prefill", "api", apiType.String())
			span.SetAttributes(
				semconv.LLMDPDProxyDisaggregationUsed(false),
				semconv.LLMDPDProxyReason("no_prefill_header"),
			)
		} else {
			span.SetAttributes(
				semconv.LLMDPDProxyDisaggregationUsed(true),
				semconv.LLMDPDProxyPrefillTarget(prefillHostPort),
				semconv.LLMDPDProxyPrefillCandidates(numHosts),
			)
		}

		if len(prefillHostPort) > 0 {
			if !s.allowlistValidator.IsAllowed(prefillHostPort) {
				denySSRF(w, r, logger, span, "prefill target", prefillHostPort)
				return
			}
			logger.V(logging.DEBUG).Info("SSRF protection: prefill target allowed", "target", prefillHostPort)
		}

		if rank := strings.TrimSpace(routing.TakeRoutingHeaderValue(r.Header, routing.PrefillDataParallelRankHeader)); rank != "" {
			if rank == routing.NoDataParallelRank {
				r = r.WithContext(context.WithValue(r.Context(), prefillDPRankKey, ""))
			} else if n, ok := routing.ParseDataParallelRank(rank); !ok {
				logger.Info("ignoring malformed prefill data-parallel rank header", "value", rank)
			} else {
				r = r.WithContext(context.WithValue(r.Context(), prefillDPRankKey, strconv.Itoa(n)))
			}
		}

		p2p := p2pRouting{prefill: parsePrefillP2P(logger, strings.TrimSpace(routing.TakeRoutingHeaderValue(r.Header, routing.KVCachePrefillHeader)))}
		// The decode pod dials this address. EPP sets it from the prefill
		// endpoint it chose. Checked only when the host differs from the
		// prefill target, which IsAllowed already cleared.
		if p2p.prefill != nil && p2p.prefill.host != routing.ExtractHost(prefillHostPort) && !s.allowlistValidator.IsAllowedHost(p2p.prefill.host) {
			denySSRF(w, r, logger, span, "prefill P2P address", p2p.prefill.String())
			return
		}
		// The source header is the signal to look for a source block. The
		// P/D and EC connectors and decodeWithP2PSource take the source from
		// p2p. The other paths forward r, rebuilt over the body without the
		// source when one was present, so a rejected source never reaches vLLM.
		// The header value duplicates the body block, which is what is validated.
		kvCacheSource := strings.TrimSpace(routing.TakeRoutingHeaderValue(r.Header, routing.KVCacheSourceHeader))
		switch {
		case kvCacheSource == "":
		case !s.p2pPullAvailable():
			// Once per request that carries a source: the plugin is enabled on a
			// pool whose sidecar cannot pull, so the feature is off here.
			logger.Info("warning: ignoring KV cache source: connector does not support P2P pulls",
				"connector", s.config.KVConnector, "source", kvCacheSource)
		case isVLLMGRPCRequest(r):
			var ok bool
			p2p, ok = s.prepareVLLMGRPCP2PSource(w, r, logger, p2p)
			if !ok {
				return
			}
		default:
			raw, parsed, ok := s.readJSONBody(r, w)
			if !ok {
				return
			}
			p2p.body = parsed
			source, present := s.kvSourceFromBody(logger, r.RemoteAddr, parsed)
			if present {
				var err error
				if raw, err = json.Marshal(parsed); err != nil {
					if err := errorJSONInvalid(w, r, err); err != nil {
						logger.Error(err, "failed to send error response to client")
					}
					return
				}
			}
			p2p.source = source
			p2p.raw = raw
			r = cloneRequestWithBody(r.Context(), r, raw)
		}

		encoderHostPorts := routing.TakeRoutingHeaderValues(r.Header, routing.EncoderEndpointsHeader)
		if len(encoderHostPorts) == 1 {
			encoderHostPorts = strings.Split(encoderHostPorts[0], ",")
		}

		sendsKVParams := prefillHostPort != "" && s.sendsKVTransferParams()
		sendsECParams := len(encoderHostPorts) > 0 && s.sendsECTransferParams()
		if (apiType == reqcommon.APITypeChatCompletions || apiType == reqcommon.APITypeCompletions) && !isGRPCRequest(r) &&
			(sendsKVParams || sendsECParams || p2p.source != nil) {
			raw, parsed, ok := s.requestBody(r, w, p2p)
			if !ok {
				return
			}
			beamSearch := reqcommon.BoolFieldEnabled(parsed, reqcommon.FieldUseBeamSearch)
			if _, ok := parsed[reqcommon.FieldKVTransferParams]; ok && beamSearch {
				// The connectors replace a caller's kv_transfer_params, so
				// skipping them must not let the field through.
				delete(parsed, reqcommon.FieldKVTransferParams)
				var err error
				if raw, err = json.Marshal(parsed); err != nil {
					if err := errorJSONInvalid(w, r, err); err != nil {
						logger.Error(err, "failed to send error response to client")
					}
					return
				}
			}
			p2p.raw, p2p.body = raw, parsed
			r = cloneRequestWithBody(r.Context(), r, raw)

			skipReason := ""
			if beamSearch {
				// vLLM's beam search ignores transfer params or rejects the request.
				logger.V(logging.DEBUG).Info("skip disaggregation for beam search", "prefill", sendsKVParams, "encode", sendsECParams)
				p2p.source = nil
				if sendsECParams {
					encoderHostPorts = nil
					span.SetAttributes(semconv.LLMDECProxyEncodeDisaggregationUsed(false))
				}
				if sendsKVParams {
					skipReason = "beam_search"
				}
			} else if apiType == reqcommon.APITypeCompletions && sendsKVParams && s.oneKVTransferPerRequest() {
				if n := reqcommon.PromptCount(parsed); n > 1 {
					logger.V(logging.DEBUG).Info("skip disaggregated prefill: one KV transfer cannot serve several prompts", "prompts", n)
					skipReason = "multiple_prompts"
				}
			}
			if skipReason != "" {
				span.SetAttributes(
					semconv.LLMDPDProxyDisaggregationUsed(false),
					semconv.LLMDPDProxyReason(skipReason),
				)
				// The EPP chose the pull source for the prefill pod.
				p2p.source = nil
				prefillHostPort = ""
				route.path = metricsutil.DisaggPathDecodeOnly
				route.prefiller = ""
			}
		}

		if p2p.source != nil {
			span.SetAttributes(semconv.LLMDPDProxyKVCacheSource(p2p.source.String()))
		}

		// Every stage request is cloned from r, and SGLang applies the override
		// ahead of the body, so a copy would send the prefill and encode
		// requests to the decode rank. The SGLang connector writes the rank of
		// each request into its body.
		if prefillHostPort != "" || len(encoderHostPorts) > 0 {
			r.Header.Del(reqcommon.SGLangOverrideRoutedDPRankHeaderKey)
		}

		var allowedEncoders []string
		if len(encoderHostPorts) > 0 {
			allowedEncoders = make([]string, 0, len(encoderHostPorts))
			for _, encoderHost := range encoderHostPorts {
				encoderHost = strings.TrimSpace(encoderHost)
				if s.allowlistValidator.IsAllowed(encoderHost) {
					allowedEncoders = append(allowedEncoders, encoderHost)
					logger.V(logging.DEBUG).Info("SSRF protection: encoder target allowed", "target", encoderHost)
				} else {
					logger.Info("SSRF protection: encoder target not in allowlist, removing from list",
						"target", encoderHost,
						"clientIP", r.RemoteAddr,
						"userAgent", r.Header.Get("User-Agent"),
						"requestPath", r.URL.Path)
				}
			}
		}

		if len(allowedEncoders) > 0 && s.handleECConnector != nil {
			if grpcframe.IsContentType(r.Header.Get(reqcommon.HeaderContentType)) && !isVLLMGRPCRequest(r) {
				// SGLang gRPC does not support EC disaggregation and falls back to P/D
				// or decode-only, where the prefiller or decoder encodes the media.
				logger.V(logging.DEBUG).Info("skipping EC connector for a gRPC request", "encoderCount", len(allowedEncoders))
			} else {
				logger.V(logging.DEBUG).Info("encoder headers detected, using EC connector",
					"encoderCount", len(allowedEncoders),
					"encoderCandidates", len(encoderHostPorts),
					"hasPrefiller", len(prefillHostPort) > 0)
				span.SetAttributes(
					semconv.LLMDECProxyEncodeDisaggregationUsed(true),
					semconv.LLMDECProxyEncoderCount(len(allowedEncoders)),
					semconv.LLMDECProxyEncoderCandidates(len(encoderHostPorts)),
				)
				route.path = metricsutil.DisaggPathEncodeDecode
				if len(prefillHostPort) > 0 {
					route.path = metricsutil.DisaggPathEncodePrefillDecode
				}
				route.encoders = len(allowedEncoders)
				metrics.RecordDisagg(route.path)
				s.handleECConnector(w, r, prefillHostPort, allowedEncoders, p2p, apiType)
				return
			}
		}

		if len(encoderHostPorts) > 0 && len(allowedEncoders) == 0 {
			logger.Info("SSRF protection: all encoder targets filtered out, falling back to P/D or decoder-only")
			span.SetAttributes(
				semconv.LLMDECProxyEncodeDisaggregationUsed(false),
				semconv.LLMDECProxyEncoderCount(len(allowedEncoders)),
				semconv.LLMDECProxyEncoderCandidates(len(encoderHostPorts)),
			)
		}

		if len(prefillHostPort) > 0 {
			logger.V(logging.DEBUG).Info("using P/D protocol")
			metrics.RecordDisagg(metricsutil.DisaggPathPrefillDecode)
			s.handlePDConnector(w, r, prefillHostPort, p2p, apiType)
			return
		}

		logger.V(logging.DEBUG).Info("no prefiller or encoder, using decoder only")
		// dataParallelHandler and the decoder passthrough forward r as given, so
		// a caller's P/D flags are removed here for every HTTP and vLLM gRPC
		// branch below. A vLLM gRPC request whose frame was already read for a
		// KV cache source is rebuilt without any client transfer params further
		// down. An unknown data-parallel replica is refused without reading the body.
		dataParallelTarget := r.Header.Get(routing.DataParallelEndpointHeader)
		unknownReplica := s.forwardDataParallel && dataParallelTarget != "" && s.dataParallelProxies[dataParallelTarget] == nil
		if !isGRPCRequest(r) && !unknownReplica {
			var ok bool
			if r, ok = s.decoderOnlyRequest(w, r, p2p, apiType); !ok {
				return
			}
		}
		if p2p.grpcReq == nil && isVLLMGRPCRequest(r) && !unknownReplica {
			var ok bool
			if r, ok = s.decoderOnlyVLLMGRPCRequest(w, r); !ok {
				return
			}
		}
		if p2p.grpcReq != nil {
			if p2p.source != nil {
				s.decodeWithP2PSourceVLLMGRPC(w, r, p2p)
				return
			}
			var ok bool
			r, ok = s.rebuildSanitizedVLLMGRPCRequest(w, r, p2p.grpcReq)
			if !ok {
				return
			}
		}
		if !s.forwardDataParallel || !s.dataParallelHandler(w, r, func() {
			observeToolCallingPassthrough(r, apiType)
		}) {
			if p2p.source != nil {
				s.decodeWithP2PSource(w, r, p2p)
				return
			}
			if s.config.DecodeChunkSize > 0 && r.URL.Path == reqcommon.PathChatCompletions {
				s.runChunkedDecode(w, r)
				return
			}
			observeToolCallingPassthrough(r, apiType)
			s.decoderProxy.ServeHTTP(w, r)
		}
	}
}

// denySSRF refuses the request: the client named a target outside the pool.
func denySSRF(w http.ResponseWriter, r *http.Request, logger logr.Logger, span trace.Span, what, target string) {
	logger.Error(nil, "SSRF protection: "+what+" not in allowlist",
		"target", target,
		"clientIP", r.RemoteAddr,
		"userAgent", r.Header.Get("User-Agent"),
		"requestPath", r.URL.Path)
	span.SetAttributes(
		semconv.LLMDPDProxyError("ssrf_protection_denied"),
		semconv.LLMDPDProxyDeniedTarget(target),
	)
	span.SetStatus(codes.Error, "SSRF protection: "+what+" not in allowlist")
	if err := sendError(w, r, http.StatusForbidden, "Forbidden: "+what+" not allowed by SSRF protection"); err != nil {
		logger.Error(err, "failed to send error response to client")
	}
}
