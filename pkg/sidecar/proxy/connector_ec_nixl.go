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

package proxy

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

// fanoutEncoderCollect fans out per-image encoder requests and merges each
// response's usable ec_transfer_params descriptors (see
// reqcommon.NIXLECDescriptor) into a flat hash-keyed map. Returns the merged
// map, the count of items whose response contributed at least one usable
// descriptor, and the total item count.
//
// Missing, non-object, or empty ec_transfer_params and unusable entries are
// skipped.
func (s *Server) fanoutEncoderCollect(
	ctx context.Context,
	baseReq *http.Request,
	originalRequest map[string]any,
	encoderHostPorts []string,
	requestID string,
	apiType reqcommon.APIType,
) (map[string]any, int, int, error) {
	logger := log.FromContext(ctx)
	items := s.mmItemsForFanout(ctx, originalRequest, requestID, apiType)
	if len(items) == 0 {
		logger.V(logging.DEBUG).Info("no multimodal items, skipping encoder", "requestID", requestID)
		return nil, 0, 0, nil
	}

	var (
		params      = make(map[string]any)
		paramsMu    sync.Mutex
		contributed int
	)
	err := s.fanoutEncoder(ctx, baseReq, originalRequest, items, encoderHostPorts, requestID, apiType, nil, func(idx int, pw *bufferedResponseWriter) error {
		var encoderResponse struct {
			ECTransferParams any `json:"ec_transfer_params"`
		}
		if err := json.Unmarshal(pw.bodyBytes(), &encoderResponse); err != nil {
			return fmt.Errorf("failed to parse encoder response for item %d: %w", idx, err)
		}
		if v := logger.V(logging.DEBUG); v.Enabled() {
			v.Info("encoder response",
				"item", idx,
				"requestID", requestID,
				logBodyBytesKey, len(pw.bodyBytes()))
		}
		ec := encoderResponse.ECTransferParams
		if ec == nil {
			logger.V(logging.DEBUG).Info("missing ec_transfer_params field in encoder response",
				"item", idx, "requestID", requestID)
			return nil
		}
		ecMap, ok := ec.(map[string]any)
		if !ok {
			logger.V(logging.DEBUG).Info("ec_transfer_params is not a JSON object; skipping",
				"item", idx, "requestID", requestID, "type", fmt.Sprintf("%T", ec))
			return nil
		}
		if len(ecMap) == 0 {
			logger.V(logging.DEBUG).Info("ec_transfer_params is empty",
				"item", idx, "requestID", requestID)
			return nil
		}
		paramsMu.Lock()
		defer paramsMu.Unlock()
		merged := false
		for k := range ecMap {
			desc, usable := reqcommon.NIXLECDescriptor(ecMap, k)
			if !usable {
				logger.V(logging.DEBUG).Info("dropping unusable ec_transfer_params entry",
					"item", idx, "requestID", requestID)
				continue
			}
			if _, exists := params[k]; exists {
				logger.V(logging.DEBUG).Info("duplicate ec_transfer_params key across encoder responses; overwriting",
					"item", idx, "requestID", requestID)
			}
			params[k] = desc
			merged = true
		}
		if merged {
			contributed++
		}
		return nil
	})
	if err != nil {
		return nil, 0, 0, err
	}
	return params, contributed, len(items), nil
}

// handleECNIXL fans out per-image encoder requests, aggregates each
// response's ec_transfer_params into the prefill request body, and hands
// off to the configured P/D connector.
func (s *Server) handleECNIXL(w http.ResponseWriter, r *http.Request, prefillEndPoint string, encodeEndPoints []string, p2p p2pRouting, apiType reqcommon.APIType) {
	if isVLLMGRPCRequest(r) {
		s.handleECNIXLVLLMGRPC(w, r, prefillEndPoint, encodeEndPoints, p2p)
		return
	}
	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running EC-NIXL protocol", "prefiller", prefillEndPoint, "encoderCount", len(encodeEndPoints))

	original, body, ok := s.readJSONBody(r, w)
	if !ok {
		return
	}
	toolFields, _ := captureInferenceToolCallingRequest(r, apiType, original)
	r = r.WithContext(context.WithValue(r.Context(), toolCallingBaselineKey, toolFields))

	requestID, err := requestIDFor(r)
	if err != nil {
		logger.Error(err, "failed to generate request ID")
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return
	}

	// Step 1: fan out to encoders, collect per-image ec_transfer_params.
	if len(encodeEndPoints) > 0 {
		encodeStart := time.Now()
		params, contributed, total, err := s.fanoutEncoderCollect(r.Context(), r, body, encodeEndPoints, requestID, apiType)
		if err != nil {
			// A client that disconnects during encode fails it without an
			// encoder failure: the encoder proxy answers 502 itself before the
			// response headers and aborts the body copy after them.
			if r.Context().Err() != nil {
				logger.V(logging.DEFAULT).Info("client disconnected during encode", "requestID", requestID)
				return
			}
			observeStageError(r.Context(), routing.StageEncode)
			logger.Error(jsonErrorForLog(err), "encoder processing failed", "requestID", requestID)
			if err := errorBadGateway(w, r); err != nil {
				logger.Error(err, "failed to send error response to client")
			}
			return
		}
		// total == 0 means there was no multimodal input to encode, so no
		// encoder was invoked and the duration is not sampled.
		if total > 0 {
			p2p.encodeRan = true
			observeStageDuration(r.Context(), routing.StageEncode, time.Since(encodeStart))
			// All-missing degrades silently to primer-mode; warn so the
			// operator sees the regression.
			if contributed == 0 {
				logger.Info("warning: no encoder response carried a usable EC-NIXL descriptor; forwarding request without ec_transfer_params",
					"requestID", requestID, "items", total)
			} else {
				body[reqcommon.FieldECTransferParams] = params
				if contributed < total {
					logger.Info("warning: some encoder responses carried no usable EC-NIXL descriptor",
						"requestID", requestID, "contributed", contributed, "items", total)
				}
			}
		}
	}

	s.runPDPipeline(w, r, body, prefillEndPoint, requestID, p2p, apiType)
}
