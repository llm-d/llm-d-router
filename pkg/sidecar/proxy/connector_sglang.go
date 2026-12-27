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
	"encoding/json"
	"maps"
	"math/rand/v2"
	"net/http"
	"os"
	"strconv"

	"github.com/go-logr/logr"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/codes"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/sglangwire"
	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	"github.com/llm-d/llm-d-router/pkg/common/observability/semconv"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/sidecar/constants"
)

var (
	sglangBootstrapPort int
)

func init() {
	// Default SGLang bootstrap port
	sglangBootstrapPort = 8998

	// Override from environment variable if set
	if portStr := os.Getenv("SGLANG_BOOTSTRAP_PORT"); portStr != "" {
		if port, err := strconv.Atoi(portStr); err == nil {
			sglangBootstrapPort = port
		}
	}
}

func (s *Server) handleSGLang(w http.ResponseWriter, r *http.Request, prefillPodHostPort string) {
	if (r.URL != nil && r.URL.Path == sglangapiv1.SglangService_Generate_FullMethodName) ||
		grpcframe.IsContentType(r.Header.Get(reqcommon.HeaderContentType)) {
		s.handleSGLangGRPC(w, r, prefillPodHostPort)
		return
	}

	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running SGLang protocol", "url", prefillPodHostPort)

	original, requestData, ok := s.readJSONBody(r, w)
	if !ok {
		return
	}
	toolFields, _ := captureInferenceToolCallingRequest(r, reqcommon.DetectAPIType(r.URL.Path), original)

	roomID := s.generateSGLangRoomID()
	// SGLang keys its P/D transfer state and log lines by the bootstrap room.
	trace.SpanFromContext(r.Context()).SetAttributes(semconv.LLMDPDProxyBootstrapRoom(roomID))

	// Inject bootstrap info for both prefill and decode
	bootstrapInfo := s.addSGLangBootstrapInfo(logger, requestData, prefillPodHostPort, roomID)
	delete(bootstrapInfo, reqcommon.FieldDisaggPrefillDPRank)
	delete(bootstrapInfo, reqcommon.FieldRoutedDPRank)

	streaming, _ := requestData[reqcommon.FieldStream].(bool)
	// Write both disagg_prefill_dp_rank and routed_dp_rank in the JSON body so
	// native /generate and OpenAI routes agree on each leg's rank.
	prefillRank, decodeRank := sglangLegDPRanks(r)
	if prefillRank != nil {
		bootstrapInfo[reqcommon.FieldDisaggPrefillDPRank] = *prefillRank
	}
	if equalRank(prefillRank, decodeRank) {
		if prefillRank != nil {
			bootstrapInfo[reqcommon.FieldRoutedDPRank] = *prefillRank
		}
		body, err := json.Marshal(bootstrapInfo)
		if err != nil {
			if err := errorJSONInvalid(w, r, err); err != nil {
				logger.Error(err, "failed to send error response to client")
			}
			return
		}
		s.runConcurrentPD(w, r, body, body, prefillPodHostPort, constants.KVConnectorSGLang, streaming, nil, toolFields, false)
		return
	}

	prefillData := maps.Clone(bootstrapInfo)
	if prefillRank != nil {
		prefillData[reqcommon.FieldRoutedDPRank] = *prefillRank
	}
	if decodeRank != nil {
		bootstrapInfo[reqcommon.FieldRoutedDPRank] = *decodeRank
	}

	prefillBody, err := json.Marshal(prefillData)
	if err != nil {
		if err := errorJSONInvalid(w, r, err); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return
	}
	decodeBody, err := json.Marshal(bootstrapInfo)
	if err != nil {
		if err := errorJSONInvalid(w, r, err); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return
	}

	// Send concurrent prefill and decode requests
	s.runConcurrentPD(w, r, prefillBody, decodeBody, prefillPodHostPort, constants.KVConnectorSGLang, streaming, nil, toolFields, false)
}

func (s *Server) handleSGLangGRPC(w http.ResponseWriter, r *http.Request, prefillPodHostPort string) {
	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running SGLang gRPC protocol", "url", prefillPodHostPort)

	frame, code, err := grpcframe.ReadUnaryRequest(r, grpcframe.MaxPayloadLen)
	if err != nil {
		logger.V(logging.DEBUG).Info("invalid gRPC request frame", "error", err)
		grpcframe.WriteError(w, code, grpcframe.ReadErrorMessage(err))
		return
	}
	scanned, err := sglangwire.ScanGenerateRequest(frame[grpcframe.HeaderLen:])
	if err != nil {
		logger.V(logging.DEBUG).Info("invalid GenerateRequest protobuf", "error", err)
		grpcframe.WriteError(w, codes.InvalidArgument, "invalid GenerateRequest")
		return
	}

	roomID := s.generateSGLangRoomID()
	trace.SpanFromContext(r.Context()).SetAttributes(semconv.LLMDPDProxyBootstrapRoom(roomID))

	bootstrapHost := routing.ExtractHost(prefillPodHostPort)
	prefillRank, decodeRank := sglangLegDPRanks(r)
	prefillHead, prefillTail, err := sglangwire.LegEnvelope(len(scanned.Payload), &sglangwire.Bootstrap{
		Host:                bootstrapHost,
		Port:                int64(sglangBootstrapPort),
		Room:                roomID,
		RoutedDPRank:        prefillRank,
		DisaggPrefillDPRank: prefillRank,
	})
	if err != nil {
		logger.Error(err, "failed to encode GenerateRequest")
		grpcframe.WriteError(w, codes.ResourceExhausted, err.Error())
		return
	}
	// Both legs read scanned.Payload concurrently, so nothing may write to it.
	prefillSegs := [][]byte{prefillHead, scanned.Payload, prefillTail}
	decodeSegs := prefillSegs
	if !equalRank(prefillRank, decodeRank) {
		decodeHead, decodeTail, err := sglangwire.LegEnvelope(len(scanned.Payload), &sglangwire.Bootstrap{
			Host:                bootstrapHost,
			Port:                int64(sglangBootstrapPort),
			Room:                roomID,
			RoutedDPRank:        decodeRank,
			DisaggPrefillDPRank: prefillRank,
		})
		if err != nil {
			logger.Error(err, "failed to encode GenerateRequest")
			grpcframe.WriteError(w, codes.ResourceExhausted, err.Error())
			return
		}
		decodeSegs = [][]byte{decodeHead, scanned.Payload, decodeTail}
	}

	logger.V(logging.TRACE).Info("bootstrap info added",
		"bootstrap_host", bootstrapHost,
		"bootstrap_port", sglangBootstrapPort,
		"bootstrap_room", roomID)

	s.runConcurrentPD(w, r, nil, nil, prefillPodHostPort, constants.KVConnectorSGLang, scanned.Stream, func(prefillReq, decodeReq *http.Request) {
		reqcommon.SetSegmentedBody(prefillReq, prefillSegs)
		reqcommon.SetSegmentedBody(decodeReq, decodeSegs)
	}, nil, false)
}

// parseDPRank returns the data-parallel rank in raw, or nil when raw is not a
// non-negative integer.
func parseDPRank(raw string) *int64 {
	n, ok := routing.ParseDataParallelRank(raw)
	if !ok {
		return nil
	}
	v := int64(n)
	return &v
}

func equalRank(a, b *int64) bool {
	return (a == nil && b == nil) || (a != nil && b != nil && *a == *b)
}

// sglangLegDPRanks returns the rank the EPP picked on the prefill worker and the
// rank of the decode request, each nil when absent. Prefill rank comes only from
// prefillDPRankKey so a client x-data-parallel-rank header on a non-rank pool is
// never copied into disagg_prefill_dp_rank or prefill routed_dp_rank.
func sglangLegDPRanks(r *http.Request) (prefillRank, decodeRank *int64) {
	decodeRank = parseDPRank(r.Header.Get(routing.DataParallelRankHeader))
	raw, _ := r.Context().Value(prefillDPRankKey).(string)
	return parseDPRank(raw), decodeRank
}

func (s *Server) addSGLangBootstrapInfo(logger logr.Logger, requestData map[string]interface{}, prefillHostPort string, roomID int64) map[string]interface{} {
	modifiedRequest := maps.Clone(requestData)

	// Generate bootstrap host from prefill host
	bootstrapHost := routing.ExtractHost(prefillHostPort)

	// Add bootstrap information
	modifiedRequest[reqcommon.FieldBootstrapHost] = bootstrapHost
	modifiedRequest[reqcommon.FieldBootstrapPort] = sglangBootstrapPort
	modifiedRequest[reqcommon.FieldBootstrapRoom] = roomID

	logger.V(logging.TRACE).Info("bootstrap info added",
		"bootstrap_host", bootstrapHost,
		"bootstrap_port", sglangBootstrapPort,
		"bootstrap_room", roomID)

	return modifiedRequest
}

// generateSGLangRoomID draws the room uniformly below 2^53: prefill pods key
// transfers by room across every decode sidecar, and the room must stay exact
// through gateways that decode JSON numbers as float64.
func (s *Server) generateSGLangRoomID() int64 {
	return rand.Int64N(1 << 53) //#nosec G404 -- non-crypto use, a room ID disambiguator
}
