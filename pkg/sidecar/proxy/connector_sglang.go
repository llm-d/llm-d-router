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
	"bytes"
	"encoding/json"
	"maps"
	"math/rand/v2"
	"net/http"
	"os"
	"slices"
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
	apiType := reqcommon.DetectAPIType(r.URL.Path)
	toolFields, _ := captureInferenceToolCallingRequest(r, apiType, original)

	roomID := s.generateSGLangRoomID()
	// SGLang keys its P/D transfer state and log lines by the bootstrap room.
	trace.SpanFromContext(r.Context()).SetAttributes(semconv.LLMDPDProxyBootstrapRoom(roomID))

	// Inject bootstrap info for both prefill and decode
	bootstrapInfo := s.addSGLangBootstrapInfo(logger, requestData, prefillPodHostPort, roomID)
	delete(bootstrapInfo, reqcommon.FieldDisaggPrefillDPRank)
	delete(bootstrapInfo, reqcommon.FieldRoutedDPRank)

	streaming, _ := requestData[reqcommon.FieldStream].(bool)
	mode := pdResponsePassthrough
	if shouldMergeSGLangInputLogprobs(apiType, requestData, streaming) {
		mode = pdResponseSGLangInputLogprobs
	}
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
		s.runConcurrentPD(w, r, body, body, prefillPodHostPort, constants.KVConnectorSGLang, streaming, nil, toolFields, mode)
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
	s.runConcurrentPD(w, r, prefillBody, decodeBody, prefillPodHostPort, constants.KVConnectorSGLang, streaming, nil, toolFields, mode)
}

func shouldMergeSGLangInputLogprobs(apiType reqcommon.APIType, body map[string]any, streaming bool) bool {
	if apiType != reqcommon.APITypeSGLangGenerate || streaming {
		return false
	}
	enabled, _ := reqcommon.FieldValue(body, "return_logprob")
	if enabled != true {
		return false
	}
	sampling := body[reqcommon.FieldSamplingParams]
	if list, ok := sampling.([]any); ok {
		if len(list) != 1 {
			return false
		}
		sampling = list[0]
	}
	params, _ := sampling.(map[string]any)
	for _, n := range []any{body[reqcommon.FieldN], params[reqcommon.FieldN]} {
		if n != nil && n != float64(1) {
			return false
		}
	}

	// Count leading brackets without decoding a long token sequence or embedding matrix.
	text, _ := body[reqcommon.FieldText].(json.RawMessage)
	if len(text) > 0 && !bytes.Equal(text, []byte("null")) {
		return text[0] == '"'
	}
	ids, _ := body[reqcommon.FieldInputIDs].(json.RawMessage)
	if len(ids) > 0 && !bytes.Equal(ids, []byte("null")) {
		return sglangArrayDepth(ids) == 1
	}
	embeds, _ := body["input_embeds"].(json.RawMessage)
	return sglangArrayDepth(embeds) == 2
}

func sglangArrayDepth(raw json.RawMessage) int {
	depth := 0
	for len(raw) > 0 && raw[0] == '[' {
		depth++
		raw = bytes.TrimSpace(raw[1:])
	}
	return depth
}

// Only prefill computes the prompt. SGLang includes an empty list on decode
// to signal that the prompt entries belong in the response.
// A nil result leaves decode's response untouched.
func mergeSGLangInputLogprobs(prefillBody, decodeBody []byte) []byte {
	const (
		metaInfo = "meta_info"
		logprobs = "input_token_logprobs"
	)
	var prefill, decode, prefillMeta, decodeMeta map[string]json.RawMessage
	if json.Unmarshal(prefillBody, &prefill) != nil || json.Unmarshal(prefill[metaInfo], &prefillMeta) != nil ||
		json.Unmarshal(decodeBody, &decode) != nil || json.Unmarshal(decode[metaInfo], &decodeMeta) != nil {
		return nil
	}
	p, d := prefillMeta[logprobs], decodeMeta[logprobs]
	if len(p) == 0 || p[0] != '[' || len(d) == 0 || d[0] != '[' {
		return nil
	}
	if len(bytes.TrimSpace(p[1:len(p)-1])) == 0 {
		return nil
	}
	merged := make(json.RawMessage, 0, len(p)+len(d))
	merged = append(merged, p[:len(p)-1]...)
	if len(bytes.TrimSpace(d[1:len(d)-1])) > 0 {
		merged = append(merged, ',')
	}
	decodeMeta[logprobs] = append(merged, d[1:]...)
	meta, err := json.Marshal(decodeMeta)
	if err != nil {
		return nil
	}
	decode[metaInfo] = meta
	out, _ := json.Marshal(decode)
	return out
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
	prefillBody := slices.Concat(prefillHead, scanned.Payload, prefillTail)
	decodeBody := prefillBody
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
		decodeBody = slices.Concat(decodeHead, scanned.Payload, decodeTail)
	}

	logger.V(logging.TRACE).Info("bootstrap info added",
		"bootstrap_host", bootstrapHost,
		"bootstrap_port", sglangBootstrapPort,
		"bootstrap_room", roomID)

	s.runConcurrentPD(w, r, prefillBody, decodeBody, prefillPodHostPort, constants.KVConnectorSGLang, scanned.Stream, nil, nil, pdResponsePassthrough)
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
