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

package steps

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"time"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"

	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/kv"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const DecodeStepName = "decode"

func init() {
	pipeline.Register(DecodeStepName, NewDecodeStep)
}

type DecodeStep struct {
	gwClient          *gateway.Client
	kv                kv.Connector
	ec                ec.Connector
	promptTokenParity string
	forwardTokenIDs   bool
	// budget is set when the pipeline enables force-streaming, with the
	// delivery its forced replies take.
	budget   *forceStreamBudget
	delivery forceStreamDelivery
	// headerTimeout is pipeline.decode_header_timeout (see SetDecodeHeaderTimeout).
	headerTimeout time.Duration
}

func NewDecodeStep(gwClient *gateway.Client, params map[string]any) (pipeline.Step, error) {
	if gwClient == nil {
		return nil, errors.New("decode: gateway client is required")
	}
	if err := rejectWorkerFormatOverride(DecodeStepName, params); err != nil {
		return nil, err
	}
	if err := rejectForceStreamParams(DecodeStepName, params); err != nil {
		return nil, err
	}
	if err := rejectUnknownParams(DecodeStepName, params, ParamPromptTokenParity, ParamForwardPromptTokenIDs,
		ParamKVConnector, ParamKVConnectorParams, ParamECConnector); err != nil {
		return nil, err
	}
	kvConn, err := buildKVConnector(params)
	if err != nil {
		return nil, fmt.Errorf("decode: %w", err)
	}
	ecConn, err := buildECConnector(params)
	if err != nil {
		return nil, fmt.Errorf("decode: %w", err)
	}
	parity, err := parsePromptTokenParity(params)
	if err != nil {
		return nil, fmt.Errorf("decode: %w", err)
	}
	forwardTokenIDs, _, err := paramBool(params, ParamForwardPromptTokenIDs)
	if err != nil {
		return nil, fmt.Errorf("decode: %w", err)
	}
	if kvConn.Name() == kv.Mooncake && forwardTokenIDs {
		return nil, fmt.Errorf("decode: %s does not support forward_prompt_token_ids", kv.Mooncake)
	}
	return &DecodeStep{gwClient: gwClient, kv: kvConn, ec: ecConn, promptTokenParity: parity, forwardTokenIDs: forwardTokenIDs}, nil
}

func (s *DecodeStep) Name() string { return DecodeStepName }

// KVConnectorName returns the resolved KV connector name.
func (s *DecodeStep) KVConnectorName() string { return s.kv.Name() }

// ECConnectorName returns the resolved EC connector name.
func (s *DecodeStep) ECConnectorName() string { return s.ec.Name() }

func (s *DecodeStep) enableForceStream(budget *forceStreamBudget, delivery forceStreamDelivery) {
	s.budget, s.delivery = budget, delivery
}

func (s *DecodeStep) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	if s.kv.Name() == kv.Mooncake {
		if err := ValidateMooncakeRequest(reqCtx); err != nil {
			return err
		}
	}
	switch g := reqCtx.GRPC.(type) {
	case *pipeline.SGLangGRPCRequest:
		return s.executeSGLangGRPC(ctx, reqCtx, g)
	case *pipeline.VLLMGRPCRequest:
		return s.executeVLLMGRPC(ctx, reqCtx, g)
	}
	requestCtx := ctx
	ps := reqCtx.SGLangHTTPPrefillStream
	// The concurrent SGLang pair does not run again.
	canRerun := ps == nil && canRerunCall(s.gwClient, reqCtx)
	if canRerun {
		// A re-run builds its bodies from reqCtx.Body again, so this attempt
		// edits a copy.
		body := reqCtx.Body
		reqCtx.Body = maps.Clone(body)
		defer func() { reqCtx.Body = body }()
	}
	decodeSucceeded := false
	if ps != nil {
		decodeCtx, cancelDecode := context.WithCancelCause(ctx)
		defer cancelDecode(nil)
		ps.OnFailure(cancelDecode)
		ctx = decodeCtx
		defer func() {
			if !decodeSucceeded || requestCtx.Err() != nil {
				ps.Close()
				return
			}
			ps.DetachRequestContext()
			select {
			case <-ps.Done():
			default:
				time.AfterFunc(sglangPrefillGrace, ps.Close)
			}
		}()
	}
	logger := log.FromContext(ctx).WithName(DecodeStepName)

	err := s.prepareDecodeBody(ctx, reqCtx)
	reqCtx.SGLangHTTPPrefillStream = nil
	if err != nil {
		return err
	}
	parity, injectedUsage := setupParity(DecodeStepName, s.promptTokenParity, logger, reqCtx, reqCtx.Body)

	callCtx := withPreTokenizedPrompt(ctx, s.gwClient, reqCtx)

	// Force-streaming applies only to a non-streaming request. A request whose
	// reply may carry fields the reassembler drops (tool calls, logprobs,
	// reasoning), or that the engine would not serve as a stream, takes the
	// pass-through; forceStreamLossy catches what the request declares up front,
	// and a server-side default is caught on the frame mid-stream (both fall back
	// here). Every other candidate reserves budget and reassembles the whole reply;
	// one whose estimate exceeds the per-request cap, or that finds the budget
	// full, falls through to the pass-through below, which buffers nothing.
	var forceStreamResult string
	if s.budget != nil && !reqCtx.Stream {
		if shape, shapeOK := shapeForAPIType(reqcommon.DetectAPIType(reqCtx.OriginalPath)); shapeOK {
			result := coordmetrics.ForceStreamResultFallbackUnsupported
			// An SGLang decode server has no local-prefill path, so a fallback could
			// not recompute a prompt whose handoff the forced attempt used.
			if s.kv.Name() != kv.SGLang {
				leg := forceStreamLeg{step: DecodeStepName, upstream: coordmetrics.UpstreamDecode, headerTimeout: s.headerTimeout}
				var sent bool
				var err error
				result, sent, err = tryForceStream(callCtx, logger, s.gwClient, s.budget, s.delivery, leg, reqCtx, reqCtx.Body, shape, parity)
				if result == "" {
					abortCommitted(err)
					return err
				}
				// The forced attempt failed with nothing written. Unless the connector
				// is replay-safe, it already used the one-shot handoff the body names,
				// so the fallback drops it and the decode pod recomputes the prompt; the
				// reply is slower but correct.
				if sent && !kvHandoffReplaySafe(s.kv) {
					logger.V(logutil.DEFAULT).Info("force-stream failed and its KV block handoff is spent; decode will recompute the prompt", "result", result)
					// The rendered IDs do not depend on the handoff, so they stay.
					if kvParams, _ := reqCtx.Body[reqcommon.FieldKVTransferParams].(map[string]any); kvParams != nil {
						if ids, ok := kvParams[reqcommon.FieldPromptTokenIDs]; ok {
							reqCtx.Body[reqcommon.FieldKVTransferParams] = map[string]any{reqcommon.FieldPromptTokenIDs: ids}
						} else {
							delete(reqCtx.Body, reqcommon.FieldKVTransferParams)
						}
					}
					// The prefill cache-hit count describes the handoff just dropped.
					reqCtx.PrefillCachedTokens = nil
					// The prefill cache-write count describes it too: decode
					// recomputes the prompt and writes the cache itself.
					reqCtx.PrefillCreatedCacheTokens = nil
				}
			}
			forceStreamResult = result
		}
	}

	logger.V(logutil.DEFAULT).Info("sending request", "path", reqCtx.OriginalPath, "stream", reqCtx.Stream)

	sendCtx := callCtx
	// SGLang sends the headers with the first token, and its decode runs
	// alongside prefill, so there the wait would include the whole prefill.
	if reqCtx.Stream && ps == nil {
		sendCtx = withDecodeHeaderTimeout(callCtx, s.headerTimeout)
	}
	var sseObs *usage.SSEResponseObserver
	if s.gwClient.IsInProcess() && willScanSSEStream(reqCtx, parity) {
		sseObs = usage.NewSSEResponseObserver()
		sendCtx = usage.WithSSEResponseObserver(sendCtx, sseObs)
	}
	proxyReq, err := newDecodeProxyRequest(sendCtx, logger, DecodeStepName, reqCtx, s.gwClient, reqCtx.Body, nil)
	if err != nil {
		return err
	}

	// A decline or fallback outcome is recorded when the worker answers the
	// pass-through, so a client that left before then records none.
	var onResponse func(*http.Response) error
	if forceStreamResult != "" {
		onResponse = func(*http.Response) error {
			coordmetrics.IncForceStreamTotal(reqCtx.Model, DecodeStepName, forceStreamResult)
			return nil
		}
	}

	transport := s.gwClient.Transport()
	if canRerun {
		transport = &rerunTransport{gwClient: s.gwClient, reqCtx: reqCtx}
	}
	writer, finalize := parityResponseWriter(reqCtx, parity, injectedUsage, sseObs)
	out := serveDecode(logger, transport, writer, proxyReq, coordmetrics.UpstreamDecode, onResponse)
	if err := finalize(); err != nil {
		// The buffered tail could not be forwarded, so the client holds a
		// truncated response. Nothing can be written to say so: the status and
		// the body before the tail are already on the wire.
		logger.Error(err, "flushing the rewritten usage block failed: client received a partial response")
	}
	if out.Cancelled != nil && ps != nil && requestCtx.Err() == nil {
		return context.Cause(ctx)
	}
	err = out.streamedError(DecodeStepName)
	decodeSucceeded = err == nil
	return err
}

// kvHandoffReplaySafe reports whether a decode body's kv_transfer_params may be
// sent a second time. kv-shared-storage qualifies because its decode pod re-reads
// the shared store, so a replay finds the KV again; kv-none names no handoff at
// all. The other connectors name a one-shot handoff: the NIXL blocks the
// prefiller frees once pulled, the kv-offloading P2P batch the prefiller
// releases once fetched, or the SGLang bootstrap room. A connector not listed here is treated as one-shot too.
func kvHandoffReplaySafe(conn kv.Connector) bool {
	return conn.Name() == kv.SharedStorage || conn.Name() == kv.None
}

// prepareDecodeBody mutates reqCtx.Body in place rather than on a clone (unlike
// prefill and conditional-decode). decode is the terminal pipeline step: its body
// is streamed straight to the client and no later step reads reqCtx.Body. A clone
// would also be insufficient, since injectUUIDs mutates nested values that a shallow
// maps.Clone would still share. This is sound only while the pipeline runs steps
// sequentially; if it ever goes concurrent, decode must copy like the others.
// A re-run does read the body again, so while the call can run again, Execute
// swaps in a copy and injectUUIDs copies the nested values.
func (s *DecodeStep) prepareDecodeBody(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	logger := log.FromContext(ctx).WithName(DecodeStepName)
	format := reqcommon.DetectAPIType(reqCtx.OriginalPath)

	kvParams := s.kv.PrepareDecodeKVParams(ctx, reqCtx)
	if s.kv.Name() == kv.Mooncake && len(kvParams) == 0 {
		return fmt.Errorf("decode: %s requires an unconsumed prefill handoff", kv.Mooncake)
	}
	s.injectUUIDs(reqCtx, logger)

	switch format {
	case reqcommon.APITypeChatCompletions, reqcommon.APITypeResponses, reqcommon.APITypeMessages:
		if sendsPromptTokenIDs(s.forwardTokenIDs, reqCtx, format) {
			kvParams[reqcommon.FieldPromptTokenIDs] = reqCtx.TokenIDs
		}
		reqCtx.Body[reqcommon.FieldKVTransferParams] = kvParams
	case reqcommon.APITypeSGLangGenerate:
		if s.kv.Name() != kv.SGLang {
			return fmt.Errorf("decode: SGLang HTTP Generate requires %s connector, got %s", kv.SGLang, s.kv.Name())
		}
		maps.Copy(reqCtx.Body, kvParams)
	case reqcommon.APITypeVLLMGenerate:
		reqCtx.Body[reqcommon.FieldKVTransferParams] = kvParams
	case reqcommon.APITypeCompletions:
		if reqCtx.SGLangHTTPPrefillStream != nil && s.kv.Name() == kv.SGLang {
			maps.Copy(reqCtx.Body, kvParams)
		} else {
			reqCtx.Body[reqcommon.FieldKVTransferParams] = kvParams
		}
		if forwardsCompletionsTokenIDs(reqCtx) {
			reqCtx.Body[reqcommon.FieldPrompt] = reqCtx.TokenIDs
		}
	default:
		// kvParams and injectUUIDs above already ran; both are harmless here
		// since the request fails on this return and reqCtx.Body is never sent.
		return unreachableFormatError(format)
	}

	if !reqCtx.PrefillRan && len(reqCtx.ECTransferParams) > 0 {
		ecParams, err := s.ec.PreparePrefillECParams(ctx, reqCtx)
		if err != nil {
			return fmt.Errorf("decode: %w", err)
		}
		if len(ecParams) > 0 {
			reqCtx.Body[reqcommon.FieldECTransferParams] = ecParams
		}
	}
	return nil
}

// injectUUIDs tags each media content part with the uuid the decode backend
// uses for prefix-cache keying.
//
// It keys on DetectAPIType(reqCtx.OriginalPath): decode proxies reqCtx.Body to
// reqCtx.OriginalPath, so the wire shape to walk is whatever the client sent.
// resolveFormat's answer instead reflects the encode/prefill wire-format
// setting, which can differ from the client's own shape.
//
// A Messages image block has no uuid field: vLLM's Anthropic conversion drops
// one, so the worker hashes the image itself and decode stamps nothing.
func (s *DecodeStep) injectUUIDs(reqCtx *pipeline.RequestContext, logger logr.Logger) {
	// Without entries there is nothing to stamp, and the prompt items stay raw.
	if len(reqCtx.MultimodalEntries) == 0 {
		return
	}
	apiType := reqcommon.DetectAPIType(reqCtx.OriginalPath)
	if apiType == reqcommon.APITypeMessages {
		return
	}
	if items, ok := promptItems(reqCtx.Body, apiType); ok {
		if canRerunCall(s.gwClient, reqCtx) {
			items = cloneItems(items)
		}
		injectMediaPartUUIDs(items, apiType, reqCtx.MultimodalEntries, logger)
		setPromptItems(reqCtx.Body, apiType, items)
	}
}

// injectMediaPartUUIDs stamps each media content part with the hash of its
// corresponding multimodal entry, pairing the two by position within a modality.
// A surplus part is left unstamped, so the worker hashes the media itself rather
// than reading an entry primed under another part's hash; a surplus entry has no
// part to stamp. Neither is fatal; the branches below record what each costs.
func injectMediaPartUUIDs(items []any, apiType reqcommon.APIType, entries []pipeline.MultimodalEntry, logger logr.Logger) {
	// Grouped in entry order, so the walk below indexes by the per-modality
	// position: O(1) per part after an O(n) build.
	hashesByMod := make(map[reqcommon.Modality][]string)
	for _, entry := range entries {
		hashesByMod[entry.Modality] = append(hashesByMod[entry.Modality], entry.Hash)
	}

	modCounter := make(map[reqcommon.Modality]int)
	for _, media := range collectMediaParts(items, apiType) {
		localIdx := modCounter[media.modality]
		modCounter[media.modality]++
		hashes := hashesByMod[media.modality]
		if localIdx < len(hashes) {
			if hash := hashes[localIdx]; hash != "" {
				media.part[reqcommon.FieldUUID] = hash
			}
			continue
		}
		// A miss means entries and parts got out of line upstream (see
		// collectMediaParts). The request is still answered, but the worker
		// hashes and re-processes that media itself -- at the caps
		// coordinator.yaml suggests, up to 200 MB of video, redoing the encode
		// work the EPD split exists to do once elsewhere.
		logger.V(logutil.DEBUG).Info("no MultimodalEntry for media part",
			"location", media.location,
			"modality", media.modality,
			"local_index", localIdx,
			"modality_entry_count", len(hashes))
	}

	// The walk above iterates parts, so it can only see a surplus part; the
	// other direction needs its own pass, and is the worse of the two. A
	// surplus entry's hash still reaches the prefiller, since
	// PreparePrefillECParams flattens every encode response into
	// ec_transfer_params, so the prefill body describes an EC buffer no part of
	// the decode body names by uuid.
	for mod, hashes := range hashesByMod {
		if partCount := modCounter[mod]; partCount < len(hashes) {
			logger.V(logutil.DEBUG).Info("MultimodalEntry with no media part",
				"modality", mod,
				"part_count", partCount,
				"modality_entry_count", len(hashes))
		}
	}
}
