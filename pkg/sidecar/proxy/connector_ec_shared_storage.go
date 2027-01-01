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
	"net/http"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

// fanoutEncoderPrimer sends concurrent encoder requests for each multimodal
// item, discarding the responses (status check only). Used by the
// `ec-example` connector to prime the encoder cache before forwarding the
// original request to the P/D connector. The returned item count is 0 when
// there was no multimodal input to encode, so callers can tell a genuine
// no-op apart from an encoder invocation.
func (s *Server) fanoutEncoderPrimer(ctx context.Context, baseReq *http.Request, originalRequest map[string]any, encoderHostPorts []string, requestID string, apiType reqcommon.APIType) (int, error) {
	items := s.mmItemsToEncode(ctx, originalRequest, requestID, apiType)
	if len(items) == 0 {
		log.FromContext(ctx).V(logging.DEBUG).Info("no multimodal items to encode, skipping encoder", "requestID", requestID)
		return 0, nil
	}
	return len(items), s.fanoutEncoder(ctx, baseReq, originalRequest, items, encoderHostPorts, requestID, apiType, nil, nil)
}

// handleECSharedStorage handles an Encoder-Prefiller-Decoder disaggregation request
func (s *Server) handleECSharedStorage(w http.ResponseWriter, r *http.Request, prefillEndPoint string, encodeEndPoints []string, p2p p2pRouting, apiType reqcommon.APIType) {
	if isVLLMGRPCRequest(r) {
		s.handleECSharedStorageVLLMGRPC(w, r, prefillEndPoint, encodeEndPoints, p2p)
		return
	}
	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running EPD protocol", "prefiller", prefillEndPoint, "encoderCount", len(encodeEndPoints))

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

	// Step 1: Process through Encoder cluster (if has MM input)
	if len(encodeEndPoints) > 0 {
		encodeStart := time.Now()
		total, err := s.fanoutEncoderPrimer(r.Context(), r, body, encodeEndPoints, requestID, apiType)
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
		if total > 0 {
			p2p.encodeRan = true
			observeStageDuration(r.Context(), routing.StageEncode, time.Since(encodeStart))
		}
	}

	s.runPDPipeline(w, r, body, prefillEndPoint, requestID, p2p, apiType)
}
