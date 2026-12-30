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

// This file implements the proxy side of vLLM's ECMooncakeConnector, following
// examples/disaggregated/disaggregated_encoder/disagg_epd_proxy.py. The encoder
// pushes each embedding to the consumer named by consumer_zmq under a
// proxy-assigned transfer_id. The consumer is the prefiller, or the local
// decoder when the request has no prefiller.

package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"strconv"
	"time"

	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

// ec_transfer_params fields of vLLM's ECMooncakeConnector.
const (
	ecMooncakeFieldConsumerZMQ = "consumer_zmq"
	ecMooncakeFieldItems       = "ec_items"
	ecMooncakeFieldTransferID  = "transfer_id"
	ecMooncakeFieldMMHash      = "mm_hash"
)

// ecMooncakeItem is one multimodal item's state across the encoder fan-out.
type ecMooncakeItem struct {
	partType   string
	transferID string
	// uuid is set only for an item whose part can be rewritten to embeds. It is
	// sent to the encoder so both sides key the item the same way. Other items
	// are sent without one so the consumer's content hash matches the encoder's.
	uuid string
	// ecMMHash and reported are the encoder's ec_transfer_params entry for the
	// item; ecMMHash is empty when the encoder reported none.
	ecMMHash string
	reported map[string]any
}

func (it *ecMooncakeItem) metadata() map[string]any {
	md, _ := it.reported[reqcommon.FieldECDescriptorMetadata].(map[string]any)
	return md
}

func (it *ecMooncakeItem) transferItem() map[string]any {
	return map[string]any{ecMooncakeFieldMMHash: it.ecMMHash, ecMooncakeFieldTransferID: it.transferID}
}

// ecMooncakeConsumerZMQ returns the TP-rank-0 control address of the EC
// consumer for a request routed to prefillEndPoint.
func (s *Server) ecMooncakeConsumerZMQ(prefillEndPoint string) (string, error) {
	host := s.config.ECMooncakePodIP
	if prefillEndPoint != "" {
		host = routing.ExtractHost(prefillEndPoint)
	}
	if host == "" {
		return "", errors.New("no ec-mooncake consumer address: request has no prefiller and --ec-mooncake-pod-ip is unset")
	}
	return "tcp://" + net.JoinHostPort(host, strconv.Itoa(s.config.ECMooncakePort)), nil
}

// fanoutEncoderMooncake sends one encoder request per multimodal item, naming
// the consumer for prefillEndPoint as the push destination, and records what
// each encoder reported.
func (s *Server) fanoutEncoderMooncake(
	ctx context.Context,
	baseReq *http.Request,
	originalRequest map[string]any,
	encoderHostPorts []string,
	requestID string,
	apiType reqcommon.APIType,
	prefillEndPoint string,
) ([]ecMooncakeItem, error) {
	logger := log.FromContext(ctx)
	parts := s.mmItemsForFanout(ctx, originalRequest, requestID, apiType)
	if len(parts) == 0 {
		logger.V(logging.DEBUG).Info("no multimodal items, skipping encoder", "requestID", requestID)
		return nil, nil
	}

	consumerZMQ, err := s.ecMooncakeConsumerZMQ(prefillEndPoint)
	if err != nil {
		return nil, err
	}
	logger.V(logging.DEBUG).Info("ec-mooncake consumer", "requestID", requestID, "consumer", consumerZMQ)

	items := make([]ecMooncakeItem, len(parts))
	for idx, part := range parts {
		items[idx].partType, _ = part[reqcommon.FieldType].(string)
		items[idx].transferID = newUUID()
		items[idx].uuid = ecPartUUID(part, apiType)
	}

	prepare := func(idx int, body map[string]any) {
		body[reqcommon.FieldECTransferParams] = map[string]any{
			ecMooncakeFieldConsumerZMQ: consumerZMQ,
			ecMooncakeFieldItems: []map[string]any{
				{ecMooncakeFieldTransferID: items[idx].transferID},
			},
		}
	}

	// Each goroutine writes only items[idx], so no lock is needed.
	perItem := func(idx int, pw *bufferedResponseWriter) error {
		var resp struct {
			ECTransferParams map[string]any `json:"ec_transfer_params"`
		}
		dec := json.NewDecoder(bytes.NewReader(pw.bodyBytes()))
		dec.UseNumber()
		if err := dec.Decode(&resp); err != nil {
			return fmt.Errorf("failed to parse encoder response for item %d: %w", idx, err)
		}
		params := resp.ECTransferParams
		if len(params) == 0 {
			logger.V(logging.DEBUG).Info("encoder response carries no ec_transfer_params",
				"item", idx, "requestID", requestID)
			return nil
		}
		key := items[idx].uuid
		if _, ok := params[key]; !ok || key == "" {
			if len(params) != 1 {
				return fmt.Errorf("encoder metadata for item %d cannot be matched: %d ec_transfer_params entries", idx, len(params))
			}
			for k := range params {
				key = k
			}
		}
		reported, ok := params[key].(map[string]any)
		if !ok {
			return fmt.Errorf("encoder ec_transfer_params entry for item %d is %T, want an object", idx, params[key])
		}
		items[idx].ecMMHash = key
		items[idx].reported = reported
		return nil
	}

	if err := s.fanoutEncoder(ctx, baseReq, originalRequest, parts, encoderHostPorts, requestID, apiType, prepare, perItem); err != nil {
		return nil, err
	}
	return items, nil
}

// applyECMooncakeItems writes the encoder results into the consumer request:
// each rewritable media part becomes a metadata-only embeds part, and
// ec_transfer_params carries every reported entry plus the ec_items the
// consumer matches pushes by. It returns the number of rewritten parts and
// of ec_items entries.
func applyECMooncakeItems(body map[string]any, items []ecMooncakeItem, apiType reqcommon.APIType) (int, int, error) {
	params := make(map[string]any)
	for i := range items {
		if items[i].ecMMHash != "" {
			params[items[i].ecMMHash] = items[i].reported
		}
	}

	var transferItems []map[string]any
	rewritten := 0
	if apiType == reqcommon.APITypeChatCompletions {
		var err error
		transferItems, rewritten, err = rewriteECMooncakeMessages(body, items)
		if err != nil {
			return 0, 0, err
		}
	} else {
		for i := range items {
			if items[i].ecMMHash != "" {
				transferItems = append(transferItems, items[i].transferItem())
			}
		}
	}

	if len(transferItems) > 0 {
		params[ecMooncakeFieldItems] = transferItems
	}
	if len(params) > 0 {
		body[reqcommon.FieldECTransferParams] = params
	}
	return rewritten, len(transferItems), nil
}

// rewriteECMooncakeMessages replaces each media part of a chat request with an
// embeds part sized by the metadata its encoder reported. A part with no
// metadata is left as sent and gets no ec_items entry, so the consumer
// processes its media itself. Audio processors may consume placeholders from
// other modalities, so when an audio part is present and any part lacks
// metadata, every part stays raw and is tagged with its uuid instead.
func rewriteECMooncakeMessages(body map[string]any, items []ecMooncakeItem) ([]map[string]any, int, error) {
	hasAudio, anyMissing := false, false
	for i := range items {
		if modality, _ := reqcommon.PartModality(items[i].partType); modality == reqcommon.ModalityAudio {
			hasAudio = true
		}
		if items[i].ecMMHash == "" || len(items[i].metadata()) == 0 {
			anyMissing = true
		}
	}
	rawAudio := hasAudio && anyMissing

	var transferItems []map[string]any
	rewritten := 0
	err := replaceMediaParts(body, len(items), func(idx int, part map[string]any) map[string]any {
		it := &items[idx]
		switch {
		case it.ecMMHash == "":
			return nil
		case it.uuid == "":
			transferItems = append(transferItems, it.transferItem())
			return nil
		case rawAudio:
			transferItems = append(transferItems, it.transferItem())
			part[reqcommon.FieldUUID] = it.uuid
			return part
		case len(it.metadata()) == 0:
			return nil
		}
		transferItems = append(transferItems, it.transferItem())
		rewritten++
		return ecEmbedsPart(it.partType, it.uuid, it.metadata())
	})
	if err != nil {
		return nil, 0, err
	}
	return transferItems, rewritten, nil
}

// handleECMooncake fans out per-item encoder requests that push embeddings to
// the consumer over Mooncake, rewrites the request to reference them, and
// hands off to the configured P/D connector.
func (s *Server) handleECMooncake(w http.ResponseWriter, r *http.Request, prefillEndPoint string, encodeEndPoints []string, p2p p2pRouting, apiType reqcommon.APIType) {
	if isVLLMGRPCRequest(r) {
		s.handleECMooncakeVLLMGRPC(w, r, prefillEndPoint, encodeEndPoints, p2p)
		return
	}
	logger := log.FromContext(r.Context())
	logger.V(logging.DEBUG).Info("running EC-Mooncake protocol", "prefiller", prefillEndPoint, "encoderCount", len(encodeEndPoints))

	_, body, ok := s.readJSONBody(r, w)
	if !ok {
		return
	}

	requestID, err := requestIDFor(r)
	if err != nil {
		logger.Error(err, "failed to generate request ID")
		if err := errorBadGateway(w, r); err != nil {
			logger.Error(err, "failed to send error response to client")
		}
		return
	}

	if len(encodeEndPoints) > 0 {
		fail := func(err error) {
			observeStageError(r.Context(), routing.StageEncode)
			logger.Error(err, "encoder processing failed", "requestID", requestID)
			if err := errorBadGateway(w, r); err != nil {
				logger.Error(err, "failed to send error response to client")
			}
		}

		encodeStart := time.Now()
		items, err := s.fanoutEncoderMooncake(r.Context(), r, body, encodeEndPoints, requestID, apiType, prefillEndPoint)
		if err != nil {
			// A client that disconnects during encode fails it without an
			// encoder failure: the encoder proxy answers 502 itself before the
			// response headers and aborts the body copy after them.
			if r.Context().Err() != nil {
				logger.V(logging.DEFAULT).Info("client disconnected during encode", "requestID", requestID)
				return
			}
			fail(err)
			return
		}
		// No items means there was no multimodal input, so no encoder ran.
		if len(items) > 0 {
			p2p.encodeRan = true
			observeStageDuration(r.Context(), routing.StageEncode, time.Since(encodeStart))
			rewritten, transfers, err := applyECMooncakeItems(body, items, apiType)
			if err != nil {
				fail(fmt.Errorf("failed to rewrite request after encoder: %w", err))
				return
			}
			if transfers < len(items) {
				logger.Info("warning: some multimodal items have no ec-mooncake transfer; the consumer processes them itself",
					"requestID", requestID, "transfers", transfers, "items", len(items))
			}
			logger.V(logging.DEBUG).Info("ec-mooncake encoder stage complete",
				"requestID", requestID, "items", len(items),
				"rewritten", rewritten, "transfers", transfers)
		}
	}

	s.runPDPipeline(w, r, body, prefillEndPoint, requestID, p2p, apiType)
}
