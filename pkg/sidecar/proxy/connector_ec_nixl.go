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
	"strings"
	"sync"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

// ecNIXLFieldPeerHost names the host that serves an embedding. vLLM leaves it
// out of the descriptor when the encoder cannot serve the embedding.
const ecNIXLFieldPeerHost = "peer_host"

// ecNIXLItem is one multimodal item and what its encoder reported for it.
type ecNIXLItem struct {
	partType string
	// uuid is set only for an item whose media may be replaced by metadata. It
	// is sent to the encoder so both sides key the item the same way.
	uuid string
	// mmHash and metadata are the encoder's ec_transfer_params entry for an
	// item with a uuid.
	mmHash   string
	metadata map[string]any
	// split is true when the encoder reported several features for the item, as
	// for a video with an audio track.
	split bool
}

// setReported records the item's entry in an encoder's ec_transfer_params. The
// engine may fold processing options into the hash, so a single entry is the
// item's under any key.
func (it *ecNIXLItem) setReported(params map[string]any) {
	if it.split = len(params) != 1; it.split {
		return
	}
	for key, value := range params {
		it.mmHash = key
		desc, _ := value.(map[string]any)
		it.metadata, _ = desc[reqcommon.FieldECDescriptorMetadata].(map[string]any)
	}
}

// ecNIXLReplaceable reports whether the media of part may be replaced by
// metadata. The uuid that keys the embedding is derived from the part, and what
// a remote URL serves can change. So a part with a remote URL keeps its media,
// which both sides hash, unless the client gave it a uuid.
func ecNIXLReplaceable(part map[string]any) bool {
	if id, _ := part[reqcommon.FieldUUID].(string); id != "" {
		return true
	}
	url := reqcommon.MediaPartURL(part)
	return url == "" || strings.HasPrefix(url, "data:")
}

// fanoutEncoderCollect fans out per-image encoder requests and merges
// each response's ec_transfer_params into a flat hash-keyed map. Returns
// the merged map, the count of items that contributed metadata, and the
// items.
//
// Missing/non-object/empty ec_transfer_params is warn-and-skip.
func (s *Server) fanoutEncoderCollect(
	ctx context.Context,
	baseReq *http.Request,
	originalRequest map[string]any,
	encoderHostPorts []string,
	requestID string,
	apiType reqcommon.APIType,
) (map[string]any, int, []ecNIXLItem, error) {
	logger := log.FromContext(ctx)
	parts := s.mmItemsForFanout(ctx, originalRequest, requestID, apiType)
	if len(parts) == 0 {
		logger.V(logging.DEBUG).Info("no multimodal items, skipping encoder", "requestID", requestID)
		return nil, 0, nil, nil
	}
	items := make([]ecNIXLItem, len(parts))
	for idx, part := range parts {
		items[idx].partType, _ = part[reqcommon.FieldType].(string)
		if s.config.ECNIXLMetadataOnly && ecNIXLReplaceable(part) {
			items[idx].uuid = ecPartUUID(part, apiType)
		}
	}

	var (
		params      = make(map[string]any)
		paramsMu    sync.Mutex
		contributed int
	)
	err := s.fanoutEncoder(ctx, baseReq, originalRequest, parts, encoderHostPorts, requestID, apiType, nil, func(idx int, pw *bufferedResponseWriter) error {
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
		if items[idx].uuid != "" {
			items[idx].setReported(ecMap)
		}
		paramsMu.Lock()
		defer paramsMu.Unlock()
		for k, v := range ecMap {
			if _, exists := params[k]; exists {
				logger.V(logging.DEBUG).Info("duplicate ec_transfer_params key across encoder responses; overwriting",
					"item", idx, "requestID", requestID)
			}
			params[k] = v
		}
		contributed++
		return nil
	})
	if err != nil {
		return nil, 0, nil, err
	}
	return params, contributed, items, nil
}

// rewriteECNIXLMessages replaces the media of each item whose embedding the
// consumer can load with a metadata-only embeds part, and returns the number of
// replaced parts.
//
// vLLM rejects a request that has both raw media and embeds parts of one
// modality, so an item that cannot be replaced keeps the media of its whole
// modality. Audio processors may consume placeholders from other modalities, so
// in a request with audio it keeps the media of every part. A part that keeps
// its media is tagged with the uuid the encoder got: the consumer finds the
// embedding by it, and the blocks of an earlier turn that sent the same media as
// an embeds part.
func rewriteECNIXLMessages(body, params map[string]any, items []ecNIXLItem) (int, error) {
	published := func(it *ecNIXLItem) bool {
		desc, _ := params[it.mmHash].(map[string]any)
		host, _ := desc[ecNIXLFieldPeerHost].(string)
		return host != ""
	}
	keepMedia := make(map[reqcommon.Modality]bool)
	hasAudio := false
	for i := range items {
		it := &items[i]
		modality, _ := reqcommon.PartModality(it.partType)
		hasAudio = hasAudio || it.split || modality == reqcommon.ModalityAudio
		if it.uuid == "" || !published(it) || len(it.metadata) == 0 {
			keepMedia[modality] = true
		}
	}
	keepAll := hasAudio && len(keepMedia) > 0

	rewritten := 0
	err := replaceMediaParts(body, len(items), func(idx int, part map[string]any) map[string]any {
		it := &items[idx]
		if it.uuid == "" {
			return nil
		}
		if modality, _ := reqcommon.PartModality(it.partType); keepAll || keepMedia[modality] {
			part[reqcommon.FieldUUID] = it.uuid
			return part
		}
		rewritten++
		return ecEmbedsPart(it.partType, it.uuid, it.metadata)
	})
	return rewritten, err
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
		params, contributed, items, err := s.fanoutEncoderCollect(r.Context(), r, body, encodeEndPoints, requestID, apiType)
		rewritten := 0
		if err == nil && len(params) > 0 && s.config.ECNIXLMetadataOnly && apiType == reqcommon.APITypeChatCompletions {
			rewritten, err = rewriteECNIXLMessages(body, params, items)
		}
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
		// No items means there was no multimodal input to encode, so no
		// encoder was invoked and the duration is not sampled.
		if total := len(items); total > 0 {
			p2p.encodeRan = true
			observeStageDuration(r.Context(), routing.StageEncode, time.Since(encodeStart))
			// All-missing degrades silently to primer-mode; warn so the
			// operator sees the regression.
			if contributed == 0 {
				logger.Info("warning: no encoder response carried ec_transfer_params; forwarding prefill request without it",
					"requestID", requestID, "items", total)
			} else {
				body[reqcommon.FieldECTransferParams] = params
				if contributed < total {
					logger.Info("warning: ec_transfer_params partially populated; some items missing transfer metadata",
						"requestID", requestID, "contributed", contributed, "items", total)
				}
			}
			logger.V(logging.DEBUG).Info("ec-nixl encoder stage complete",
				"requestID", requestID, "items", total, "contributed", contributed, "rewritten", rewritten)
		}
	}

	s.runPDPipeline(w, r, body, prefillEndPoint, requestID, p2p, apiType)
}
