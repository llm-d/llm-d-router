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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net"
	"net/http"
	"time"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/common/sockopt"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

const RenderStepName = "render"

// Render request fields. fieldMMPayload selects what a vLLM render response
// carries for each multimodal item; fieldReturnMMKwargs is its deprecated
// boolean alias, the only one vLLM v0.32 reads.
const (
	fieldMMPayload      = "mm_payload"
	fieldReturnMMKwargs = "return_mm_kwargs"
)

// Render step mm_payload values.
const (
	// mmPayloadTensors ships the processed tensors as kwargs_data.
	mmPayloadTensors = "tensors"
	// mmPayloadNone omits the tensors. Generate-format encode requests carry
	// the client's media as content_parts, and prefill sends features with
	// mm_metadata when it has metadata and EC coverage for every entry, else
	// the client's media as content_parts.
	mmPayloadNone = "none"
)

// defaultRenderIdleConnTimeout is below vLLM's default HTTP keep-alive timeout
// (VLLM_HTTP_TIMEOUT_KEEP_ALIVE, 5s), so the step normally closes an idle
// connection first. The server's clock starts when it has written the response,
// so it can still close first when the step takes about a second to read one.
const defaultRenderIdleConnTimeout = 4 * time.Second

func init() {
	pipeline.Register(RenderStepName, NewRenderStep)
}

type RenderStep struct {
	serviceAddress            string
	maxTotalTokens            int
	maxTotalPlaceholderTokens int
	mmPayload                 string
	client                    *http.Client
}

func NewRenderStep(_ *gateway.Client, params map[string]any) (pipeline.Step, error) {
	if err := rejectUnknownParams(RenderStepName, params, "address", "timeout", "max_idle_conns_per_host",
		"idle_conn_timeout", "max_total_tokens", "max_total_placeholder_tokens", "mm_payload"); err != nil {
		return nil, err
	}

	timeout := 30 * time.Second
	if v, ok, err := paramDuration(params, "timeout"); err != nil {
		return nil, err
	} else if ok {
		timeout = v
	}

	maxIdleConnsPerHost := 100
	if v, ok, err := paramInt(params, "max_idle_conns_per_host"); err != nil {
		return nil, err
	} else if ok {
		if v < 0 {
			return nil, fmt.Errorf("max_idle_conns_per_host must be non-negative, got %d", v)
		}
		maxIdleConnsPerHost = v
	}

	idleConnTimeout := defaultRenderIdleConnTimeout
	if v, ok, err := paramDuration(params, "idle_conn_timeout"); err != nil {
		return nil, err
	} else if ok {
		idleConnTimeout = v
	}

	address, err := paramString(params, "address")
	if err != nil {
		return nil, err
	}

	maxTokens := 0
	if v, ok, err := paramInt(params, "max_total_tokens"); err != nil {
		return nil, err
	} else if ok {
		if v < 0 {
			return nil, fmt.Errorf("max_total_tokens must be non-negative, got %d", v)
		}
		maxTokens = v
	}

	maxPlaceholders := 0
	if v, ok, err := paramInt(params, "max_total_placeholder_tokens"); err != nil {
		return nil, err
	} else if ok {
		if v < 0 {
			return nil, fmt.Errorf("max_total_placeholder_tokens must be non-negative, got %d", v)
		}
		maxPlaceholders = v
	}

	mmPayload, err := paramString(params, "mm_payload")
	if err != nil {
		return nil, err
	}
	switch mmPayload {
	case "":
		// none is opt-in: its content_parts form fails any model whose
		// placeholder span is not one repeated token (see checkUniformSpan).
		mmPayload = mmPayloadTensors
	case mmPayloadTensors, mmPayloadNone:
	default:
		return nil, fmt.Errorf("mm_payload must be %q or %q, got %q",
			mmPayloadTensors, mmPayloadNone, mmPayload)
	}

	// Shorter than the client timeout so a dial that never completes fails
	// as a dial error, which sendRender maps to 503. A timeout <= 0 means
	// no client cap, so the dial keeps its own 30s bound.
	dialTimeout := 30 * time.Second
	if timeout > 0 {
		dialTimeout = min(timeout/2, dialTimeout)
	}
	transport := &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   dialTimeout,
			KeepAlive: 30 * time.Second,
			Control:   sockopt.Control,
		}).DialContext,
		MaxIdleConnsPerHost: maxIdleConnsPerHost,
		IdleConnTimeout:     idleConnTimeout,
		ForceAttemptHTTP2:   true,
	}

	return &RenderStep{
		serviceAddress:            address,
		maxTotalTokens:            maxTokens,
		maxTotalPlaceholderTokens: maxPlaceholders,
		mmPayload:                 mmPayload,
		client: &http.Client{
			Timeout:       timeout,
			Transport:     transport,
			CheckRedirect: reqcommon.RejectRedirect,
		},
	}, nil
}

func (s *RenderStep) SetServiceAddress(addr string) {
	s.serviceAddress = addr
}

func (s *RenderStep) Name() string { return RenderStepName }

func (s *RenderStep) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	if reqCtx.IsGRPC() {
		return nil
	}
	// The pipeline's only check of this invariant: this is the first step to
	// pair on Modality (see modIndex in applyRenderResponse), replace-media-urls
	// entries are already in place, and the later readers take whatever this
	// accepted. The generate path arrives with an empty slice and fills it in
	// executeGenerate below, where extractMultimodalEntries guards itself.
	if err := validateEntryModalities(reqCtx.MultimodalEntries); err != nil {
		return fmt.Errorf("render: %w", err)
	}
	switch reqcommon.DetectAPIType(reqCtx.OriginalPath) {
	case reqcommon.APITypeSGLangGenerate:
		return s.checkSGLangTokenLimit(reqCtx)
	case reqcommon.APITypeVLLMGenerate:
		return s.executeGenerate(ctx, reqCtx)
	case reqcommon.APITypeCompletions:
		return s.executeCompletions(ctx, reqCtx)
	case reqcommon.APITypeChatCompletions:
		return s.executeRender(ctx, reqCtx, reqcommon.PathChatCompletions)
	case reqcommon.APITypeResponses:
		return s.executeRender(ctx, reqCtx, reqcommon.PathResponses)
	case reqcommon.APITypeMessages:
		return s.executeRender(ctx, reqCtx, reqcommon.PathMessages)
	default:
		logger := log.FromContext(ctx).WithName(RenderStepName)
		logger.V(logutil.DEFAULT).Info("skipping render step", "path", reqCtx.OriginalPath)
		return nil
	}
}

// executeGenerate handles the tokens-in generate path. It does not tokenize:
// the client supplies token_ids and features directly. It normalizes them into
// reqCtx.TokenIDs and reqCtx.MultimodalEntries, the typed fields every
// downstream step (encode/prefill/decode) reads instead of the raw body, and
// enforces the generate-only bounds vLLM does not (validatePlaceholderBounds,
// token/placeholder limits) so client-supplied span geometry fails as a bad
// request at parse time.
func (s *RenderStep) executeGenerate(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	logger := log.FromContext(ctx).WithName(RenderStepName)

	tokenIDs, err := reqcommon.ParseTokenIDField(reqCtx.Body["token_ids"], "token_ids", false)
	if err != nil {
		return fmt.Errorf("render: %w: %w", err, pipeline.ErrBadRequest)
	}
	if err := s.checkTokenLimit(len(tokenIDs)); err != nil {
		return err
	}
	reqCtx.TokenIDs = tokenIDs
	reqCtx.PreTokenized = nil

	if rawSampling := reqCtx.Body["sampling_params"]; rawSampling != nil {
		if _, ok := rawSampling.(map[string]any); !ok {
			return fmt.Errorf("render: sampling_params must be an object, got %T: %w", rawSampling, pipeline.ErrBadRequest)
		}
	}

	rawFeatures := reqCtx.Body["features"]
	var features map[string]any
	if rawFeatures != nil {
		var ok bool
		features, ok = rawFeatures.(map[string]any)
		if !ok {
			return fmt.Errorf("render: features must be an object, got %T: %w", rawFeatures, pipeline.ErrBadRequest)
		}
	}
	entries, err := extractMultimodalEntries(features)
	if err != nil {
		return fmt.Errorf("render: %w", err)
	}
	// The client supplies placeholder geometry directly on this path, so bound
	// every span to the prompt before EncodeStep allocates from length. Unlike
	// checkPlaceholderLimit, this guard is unconditional: it does not depend on
	// the optional max_total_placeholder_tokens knob.
	if err := validatePlaceholderBounds(entries, len(tokenIDs)); err != nil {
		return fmt.Errorf("render: %w", err)
	}
	if err := s.checkPlaceholderLimit(entries); err != nil {
		return err
	}
	reqCtx.MultimodalEntries = entries

	// Counted per modality: a token-in features map names its own modalities,
	// so attributing every entry to image would mislabel an audio or video
	// one. boundMediaType folds anything but image into MediaTypeOther.
	var imageItems, otherItems int
	for _, entry := range entries {
		if entry.Modality == reqcommon.ModalityImage {
			imageItems++
			continue
		}
		otherItems++
	}
	coordmetrics.RecordMediaItems(coordmetrics.MediaTypeImage, imageItems)
	coordmetrics.RecordMediaItems(coordmetrics.MediaTypeOther, otherItems)

	logger.V(logutil.DEFAULT).Info("complete", "token_ids_len", len(tokenIDs), "mm_entries", len(entries))
	return nil
}

func (s *RenderStep) executeCompletions(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	logger := log.FromContext(ctx).WithName(RenderStepName)

	prompt := reqCtx.Body["prompt"]

	switch p := prompt.(type) {
	case string:
		// /v1/completions/render returns an array with one element per prompt.
		// We reject batched prompts above, so we always expect length 1. We
		// decode into a minimal struct so completions stays decoupled from the
		// chat-completions response shape.
		var renderResp []completionsRenderResponse
		if _, err := s.postRender(ctx, reqCtx, reqcommon.PathCompletions, &renderResp); err != nil {
			return err
		}
		if len(renderResp) != 1 {
			return fmt.Errorf("render: expected 1 response element, got %d", len(renderResp))
		}
		tokenIDs := renderResp[0].TokenIDs
		reqCtx.TokenIDs = tokenIDs
		reqCtx.PreTokenized = nil
		if err := s.checkTokenLimit(len(reqCtx.TokenIDs)); err != nil {
			return err
		}
		if forwardsCompletionsTokenIDs(reqCtx) {
			reqCtx.Body[reqcommon.FieldPrompt] = tokenIDs
		}
		logger.V(logutil.DEFAULT).Info("complete", "token_ids_len", len(tokenIDs))
		return nil

	case []uint32:
		return s.usePromptTokenIDs(logger, reqCtx, p)

	case []any:
		// OpenAI /v1/completions accepts four prompt shapes: string, []string,
		// []int (token IDs), [][]int (batched token IDs). The first three are
		// covered here; only single-sequence variants are supported downstream
		// because RequestContext.TokenIDs holds one sequence.
		if len(p) == 0 {
			reqCtx.TokenIDs = []uint32{}
			reqCtx.PreTokenized = nil
			logger.V(logutil.DEFAULT).Info("prompt is empty array, skipping render", "token_ids_len", 0)
			return nil
		}
		switch p[0].(type) {
		case float64, json.Number:
			// Reject oversized arrays before iterating: ParseTokenIDField does an
			// O(n) type-assert per element, so for a runaway prompt the
			// length check saves real work.
			if err := s.checkTokenLimit(len(p)); err != nil {
				return err
			}
			// Convert to token IDs for downstream steps and validate every
			// element is numeric; a heterogeneous array fails fast here rather
			// than reaching vLLM as garbage tokens.
			tokenIDs, err := reqcommon.ParseTokenIDField(p, reqcommon.FieldPrompt, false)
			if err != nil {
				return fmt.Errorf("render: %w: %w", err, pipeline.ErrBadRequest)
			}
			return s.usePromptTokenIDs(logger, reqCtx, tokenIDs)
		case string:
			return fmt.Errorf("render: batched string prompts ([]string) are not supported: %w", pipeline.ErrBadRequest)
		case []any:
			return fmt.Errorf("render: batched token prompts ([][]int) are not supported: %w", pipeline.ErrBadRequest)
		default:
			return fmt.Errorf("render: invalid prompt array element: %T: %w", p[0], pipeline.ErrBadRequest)
		}

	default:
		return fmt.Errorf("render: prompt must be a string or token array, got %T: %w", prompt, pipeline.ErrBadRequest)
	}
}

// usePromptTokenIDs takes the token IDs the client sent as the prompt, which need
// no render.
func (s *RenderStep) usePromptTokenIDs(logger logr.Logger, reqCtx *pipeline.RequestContext, tokenIDs []uint32) error {
	if err := s.checkTokenLimit(len(tokenIDs)); err != nil {
		return err
	}
	reqCtx.TokenIDs = tokenIDs
	reqCtx.PreTokenized = nil
	logger.V(logutil.DEFAULT).Info("prompt is token array, skipping render", "token_ids_len", len(tokenIDs))
	return nil
}

// executeRender posts the client body to the render service under path and
// applies the token_ids and per-image features it returns. The render service
// tokenizes whatever shape the prompt field holds, so this step reads the prompt
// only to check, before calling the service, that the media it carries has been
// registered (see checkMediaRegistered).
//
// Chat completions and responses share this path because vLLM's renderer
// declares the same response model for both. /v1/completions/render returns
// one object per prompt instead, so executeCompletions decodes and applies its
// own shape.
func (s *RenderStep) executeRender(ctx context.Context, reqCtx *pipeline.RequestContext, path string) error {
	if err := checkMediaRegistered(reqCtx, reqcommon.DetectAPIType(path)); err != nil {
		return err
	}
	var renderResp renderResponse
	askedToOmit, err := s.postRender(ctx, reqCtx, path, &renderResp)
	if err != nil {
		return err
	}
	return s.applyRenderResponse(ctx, reqCtx, renderResp, askedToOmit)
}

// checkMediaRegistered rejects a request that carries media parts when no entry
// is registered for them. replace-media-urls is the only step that registers
// entries for chat, Responses and Messages requests, and the renderer hashes
// every media part regardless, so without that step applyRenderResponse fails
// on the hash count after the renderer has done the work.
//
// Parts are found with the gate and walker replace-media-urls registers from,
// so both agree on what counts as media. A request that does not positively
// show a media part passes unchanged. collectMediaParts may add a type to an
// untyped chat part in place; the request ends with this error, so that body is
// never forwarded.
func checkMediaRegistered(reqCtx *pipeline.RequestContext, apiType reqcommon.APIType) error {
	if len(reqCtx.MultimodalEntries) > 0 || !mayContainMedia(reqCtx.Body, apiType) {
		return nil
	}
	items, ok := promptItems(reqCtx.Body, apiType)
	if !ok {
		return nil
	}
	parts := collectMediaParts(items, apiType)
	if len(parts) == 0 {
		return nil
	}
	return fmt.Errorf("render: request carries %d media part(s), the first at %s, but no replace-media-urls step ran before render; configure replace-media-urls ahead of render to serve multimodal requests",
		len(parts), parts[0].location)
}

// applyRenderResponse stores a renderResponse's token_ids and reconciles its
// per-image features onto reqCtx.MultimodalEntries. askedToOmit is postRender's
// report of whether the render request asked for the tensors to be omitted;
// a body that sets preprocessing kwargs keeps the tensors form and asks for
// nothing.
func (s *RenderStep) applyRenderResponse(ctx context.Context, reqCtx *pipeline.RequestContext, renderResp renderResponse, askedToOmit bool) error {
	logger := log.FromContext(ctx).WithName(RenderStepName)

	reqCtx.TokenIDs = renderResp.TokenIDs
	reqCtx.PreTokenized = nil
	if err := s.checkTokenLimit(len(reqCtx.TokenIDs)); err != nil {
		return err
	}

	// Length check: sum of per-modality slice lengths must match len(entries).
	totalHashes, totalPlaceholders, totalKwargs, totalMetadata := 0, 0, 0, 0
	for _, hashes := range renderResp.Features.MMHashes {
		totalHashes += len(hashes)
	}
	for _, placeholders := range renderResp.Features.MMPlaceholders {
		totalPlaceholders += len(placeholders)
	}
	for _, kwargs := range renderResp.Features.KwargsData {
		totalKwargs += len(kwargs)
	}
	for _, metadata := range renderResp.Features.MMMetadata {
		totalMetadata += len(metadata)
	}
	expected := len(reqCtx.MultimodalEntries)
	// A renderer without the mm_payload field ignores it and returns the
	// tensors, which keep the features path.
	omitted := askedToOmit && expected > 0 && totalKwargs == 0
	if totalHashes != expected {
		return fmt.Errorf("render returned %d mm_hashes but expected %d", totalHashes, expected)
	}
	if totalPlaceholders != expected {
		return fmt.Errorf("render returned %d mm_placeholders but expected %d", totalPlaceholders, expected)
	}
	if !omitted && totalKwargs != expected {
		return fmt.Errorf("render returned %d kwargs_data but expected %d", totalKwargs, expected)
	}
	// mm_metadata is optional for backward compatibility with older renderers.
	// An absent field means the renderer predates it and the request simply
	// takes the kwargs_data path. But once the renderer emits the field, its
	// slices are part of the contract: a length mismatch, aggregate or
	// per-modality, means a broken renderer and no entry trusts it — the
	// whole map is dropped so a misfiled slice cannot leak into any modality.
	// The request still succeeds: kwargs_data (validated just above) is on
	// the same response, or, with the tensors omitted, prefill rebuilds
	// mm_metadata from the EC descriptors or sends content_parts.
	// mm_hashes/mm_placeholders/kwargs_data stay strict because they have no
	// fallback.
	metadataFallback := "kwargs_data"
	if omitted {
		metadataFallback = "EC-rebuilt mm_metadata or content_parts"
	}
	if totalMetadata > 0 && totalMetadata != expected {
		logger.V(logutil.DEFAULT).Info("render returned mismatched mm_metadata; dropping it",
			"got", totalMetadata, "expected", expected, "fallback", metadataFallback)
		renderResp.Features.MMMetadata = nil
	}
	// Per-modality pairing, checked before any entry takes its slice: a
	// renderer that files every item under one modality passes the aggregate
	// check, and the misfiled extras would pair an entry with another
	// modality's blob.
	if renderResp.Features.MMMetadata != nil {
		seenModality := make(map[reqcommon.Modality]bool)
		for i := range reqCtx.MultimodalEntries {
			mod := reqCtx.MultimodalEntries[i].Modality
			if seenModality[mod] {
				continue
			}
			seenModality[mod] = true
			metadata := renderResp.Features.MMMetadata[mod]
			if len(metadata) != len(renderResp.Features.MMHashes[mod]) {
				logger.V(logutil.DEFAULT).Info("render returned mismatched mm_metadata for modality; dropping it",
					"modality", mod, "got", len(metadata),
					"expected", len(renderResp.Features.MMHashes[mod]), "fallback", metadataFallback)
				renderResp.Features.MMMetadata = nil
				break
			}
		}
	}

	// Entries in order, each pulling its hash/placeholder/kwargs from the
	// response slot at its per-modality position. For an image-only request
	// that is plain positional pairing: modIndex[image] counts 0, 1, 2...
	modIndex := make(map[reqcommon.Modality]int)
	for i := range reqCtx.MultimodalEntries {
		mod := reqCtx.MultimodalEntries[i].Modality
		idx := modIndex[mod]
		modIndex[mod]++
		hashes := renderResp.Features.MMHashes[mod]
		placeholders := renderResp.Features.MMPlaceholders[mod]
		kwargs := renderResp.Features.KwargsData[mod]
		metadata := renderResp.Features.MMMetadata[mod]
		if idx >= len(hashes) || idx >= len(placeholders) || (!omitted && idx >= len(kwargs)) {
			return fmt.Errorf("render response missing slot %d for modality %s", idx, mod)
		}
		reqCtx.MultimodalEntries[i].Hash = hashes[idx]
		if !omitted {
			reqCtx.MultimodalEntries[i].KwargsData = kwargs[idx]
		}
		ph := placeholders[idx]
		isEmbed, err := reqcommon.PlaceholderIsEmbed(ph.IsEmbed, ph.Length)
		if err != nil {
			return fmt.Errorf("render response mm_placeholders[%s][%d].is_embed %w", mod, idx, err)
		}
		reqCtx.MultimodalEntries[i].Placeholder = pipeline.PlaceholderRange{Offset: ph.Offset, Length: ph.Length, IsEmbed: isEmbed}
		if idx < len(metadata) {
			reqCtx.MultimodalEntries[i].MMMetadata = metadata[idx]
		}
	}

	if err := s.checkPlaceholderLimit(reqCtx.MultimodalEntries); err != nil {
		return err
	}
	if omitted {
		reqCtx.MMPayload = s.mmPayload
	}

	if v := logger.V(logutil.DEBUG); v.Enabled() {
		// A video mask has one element per token, so log how many are set.
		spans := make([]map[string]int, len(reqCtx.MultimodalEntries))
		for i, entry := range reqCtx.MultimodalEntries {
			p := entry.Placeholder
			embeds := p.Length
			if p.IsEmbed != nil {
				embeds = 0
				for _, set := range p.IsEmbed {
					if set {
						embeds++
					}
				}
			}
			spans[i] = map[string]int{"offset": p.Offset, "length": p.Length, "embeds": embeds}
		}
		v.Info("response",
			"mm_hashes", renderResp.Features.MMHashes,
			"mm_placeholders", spans,
			"kwargs_data_len", totalKwargs,
			"mm_metadata_len", totalMetadata)
	}
	logger.V(logutil.DEFAULT).Info("complete", "token_ids_len", len(renderResp.TokenIDs), "mm_entries", totalHashes)
	return nil
}

// bodySetsProcessorKwargs reports whether the client body sets either
// preprocessing kwargs field. Both change preprocessing and feed vLLM's
// multimodal hash, so a request that sets them cannot run on the
// content_parts path, which preprocesses media at the deployment defaults.
// The server keeps both fields as json.RawMessage, so an explicit JSON null
// arrives as the bytes "null" rather than a nil value.
func bodySetsProcessorKwargs(body map[string]any) bool {
	return bodyFieldSet(body, reqcommon.FieldMMProcessorKwargs) || bodyFieldSet(body, reqcommon.FieldMediaIOKwargs)
}

// bodyFieldSet reports whether body sets field to a non-null value. The server
// keeps uninspected fields as json.RawMessage, so an explicit JSON null arrives
// as the bytes "null" rather than a nil value.
func bodyFieldSet(body map[string]any, field string) bool {
	if body == nil {
		return false
	}
	switch v := body[field].(type) {
	case nil:
		return false
	case json.RawMessage:
		return !bytes.Equal(bytes.TrimSpace(v), []byte("null"))
	default:
		return true
	}
}

// postRender marshals reqCtx.Body, asking for no tensors unless mm_payload is
// tensors or the body sets preprocessing kwargs, POSTs it to
// <serviceAddress><basePath>/render, and decodes the JSON response into out.
// The returned askedToOmit reports whether the request asked the renderer to
// omit the tensors.
func (s *RenderStep) postRender(ctx context.Context, reqCtx *pipeline.RequestContext, basePath string, out any) (bool, error) {
	if s.serviceAddress == "" {
		return false, errors.New("render: service address not configured (set 'address' in render step params)")
	}

	logger := log.FromContext(ctx).WithName(RenderStepName)

	askedToOmit := false
	renderBody := reqCtx.Body
	if s.mmPayload != mmPayloadTensors {
		if bodySetsProcessorKwargs(reqCtx.Body) {
			// The generate format's content_parts path preprocesses media at
			// the deployment defaults, so the client's preprocessing kwargs
			// cannot travel with it. Keep the tensors form, whose output
			// render already processed with them.
			logger.V(logutil.DEFAULT).Info("body sets mm_processor_kwargs or media_io_kwargs; requesting tensors")
		} else {
			// vLLM has no metadata-only render payload; prefill rebuilds it.
			renderBody = maps.Clone(reqCtx.Body)
			renderBody[fieldReturnMMKwargs] = false
			renderBody[fieldMMPayload] = mmPayloadNone
			askedToOmit = true
		}
	}
	bodySegments, err := reqcommon.MarshalRequestBodySegments(renderBody)
	if err != nil {
		return false, fmt.Errorf("marshaling request for render: %w", err)
	}

	url := s.serviceAddress + basePath + "/render"
	logger.V(logutil.DEFAULT).Info("sending request", "url", url)

	resp, err := s.sendRender(ctx, reqCtx, url, bodySegments)
	if err != nil {
		return false, err
	}
	defer resp.Body.Close()

	if err := checkStatus(RenderStepName, resp); err != nil {
		return false, err
	}
	reqCtx.CaptureResponseHeaders(resp.Header)
	if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
		return false, fmt.Errorf("decoding render response: %w", err)
	}
	return askedToOmit, nil
}

// sendRender POSTs body to url. It sends the request a second time after a
// transport error, including the client timeout, or a 5xx, since the render
// Service can route the second attempt to another pod. A failure to connect
// on the last attempt wraps pipeline.ErrServiceUnavailable.
func (s *RenderStep) sendRender(ctx context.Context, reqCtx *pipeline.RequestContext, url string, body [][]byte) (*http.Response, error) {
	const attempts = 2
	for attempt := 1; ; attempt++ {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, nil)
		if err != nil {
			return nil, fmt.Errorf("creating render request: %w", err)
		}
		reqcommon.SetSegmentedBody(req, body)
		req.Header.Set(gateway.ContentTypeHeader, reqcommon.ContentTypeJSON)
		for k, v := range reqCtx.ForwardedHeaders() {
			req.Header.Set(k, v)
		}

		call := coordmetrics.StartUpstreamCall(coordmetrics.UpstreamRender)
		resp, err := s.client.Do(req)
		call.Done(ctx)
		if err == nil && resp.StatusCode < http.StatusInternalServerError {
			return resp, nil
		}
		if attempt == attempts || ctx.Err() != nil {
			if err == nil {
				return resp, nil
			}
			var opErr *net.OpError
			if errors.As(err, &opErr) && opErr.Op == "dial" {
				return nil, fmt.Errorf("render request failed: %w: %w: %w",
					pipeline.ErrServiceUnavailable, &pipeline.UpstreamError{Step: RenderStepName}, err)
			}
			return nil, fmt.Errorf("render request failed: %w", err)
		}
		logger := log.FromContext(ctx).WithName(RenderStepName).V(logutil.DEFAULT)
		if err != nil {
			logger.Info("retrying render request", "attempt", attempt, "error", err)
			continue
		}
		_ = resp.Body.Close()
		logger.Info("retrying render request", "attempt", attempt, "status", resp.StatusCode)
	}
}

type renderResponse struct {
	TokenIDs []uint32       `json:"token_ids"`
	Features renderFeatures `json:"features"`
}

type renderFeatures struct {
	MMHashes       map[reqcommon.Modality][]string            `json:"mm_hashes"`
	MMPlaceholders map[reqcommon.Modality][]renderPlaceholder `json:"mm_placeholders"`
	KwargsData     map[reqcommon.Modality][]string            `json:"kwargs_data"`
	MMMetadata     map[reqcommon.Modality][]string            `json:"mm_metadata"`
}

// renderPlaceholder keeps is_embed untyped so it is checked by the same rule
// as a client mask; decoding into []bool would turn a null entry into false.
type renderPlaceholder struct {
	Offset  int `json:"offset"`
	Length  int `json:"length"`
	IsEmbed any `json:"is_embed"`
}

// completionsRenderResponse is a minimal view of the per-prompt object returned
// by /v1/completions/render. Only token_ids is consumed; other fields
// (request_id, sampling_params, model, etc.) are ignored.
type completionsRenderResponse struct {
	TokenIDs []uint32 `json:"token_ids"`
}

func (s *RenderStep) checkSGLangTokenLimit(reqCtx *pipeline.RequestContext) error {
	body := reqCtx.Body
	if s.maxTotalTokens > 0 {
		for _, key := range []string{reqcommon.FieldText, "input_embeds"} {
			if raw, ok := body[key].(json.RawMessage); ok && string(raw) != "null" {
				return fmt.Errorf("render: cannot enforce max_total_tokens with %s: %w", key, pipeline.ErrBadRequest)
			}
		}
	}
	raw, _ := body[reqcommon.FieldInputIDs].(json.RawMessage)
	count := 0
	countToken := func(elem json.RawMessage) error {
		if elem[0] < '0' || elem[0] > '9' {
			return fmt.Errorf("render: expected flat input_ids: %w", pipeline.ErrBadRequest)
		}
		count++
		return s.checkTokenLimit(count)
	}
	ok, err := reqcommon.VisitJSONArrayElements(raw, func(elem json.RawMessage) error {
		if s.maxTotalTokens == 0 && elem[0] == '[' {
			_, err := reqcommon.VisitJSONArrayElements(elem, countToken)
			return err
		}
		return countToken(elem)
	})
	// Without admission limits, counting must not reject pass-through requests.
	if s.maxTotalTokens == 0 && (!ok || err != nil) {
		return nil
	}
	if err != nil {
		return err
	}
	if !ok || (count == 0 && s.maxTotalTokens > 0) {
		return fmt.Errorf("render: input_ids required with max_total_tokens: %w", pipeline.ErrBadRequest)
	}
	reqCtx.SGLangInputTokens = &count
	return nil
}

func (s *RenderStep) checkTokenLimit(tokenCount int) error {
	if s.maxTotalTokens > 0 && tokenCount > s.maxTotalTokens {
		return fmt.Errorf("too many total tokens: got %d, max %d: %w", tokenCount, s.maxTotalTokens, pipeline.ErrBadRequest)
	}
	return nil
}

func (s *RenderStep) checkPlaceholderLimit(entries []pipeline.MultimodalEntry) error {
	if s.maxTotalPlaceholderTokens <= 0 {
		return nil
	}
	total := 0
	for _, e := range entries {
		total += e.Placeholder.Length
		// total < 0 catches int overflow: lengths are non-negative, so a sum
		// past MaxInt wraps negative and would otherwise slip past the
		// total > max check, silently bypassing the limit. On the generate path
		// lengths come straight from the client, so this must not be evadable.
		if total < 0 || total > s.maxTotalPlaceholderTokens {
			return fmt.Errorf("too many placeholder tokens: got %d, max %d: %w", total, s.maxTotalPlaceholderTokens, pipeline.ErrBadRequest)
		}
	}
	return nil
}
