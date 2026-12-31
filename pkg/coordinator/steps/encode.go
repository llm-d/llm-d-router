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
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"net/http"
	"slices"
	"strconv"

	"github.com/go-logr/logr"
	"sigs.k8s.io/controller-runtime/pkg/log"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/vllmwire"
	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/connectors/ec"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"golang.org/x/sync/errgroup"
)

const EncodeStepName = "encode"

func init() {
	pipeline.Register(EncodeStepName, NewEncodeStep)
}

type EncodeStep struct {
	workerFormat string
	maxParallel  int
	gwClient     *gateway.Client
	ec           ec.Connector
}

func NewEncodeStep(gwClient *gateway.Client, params map[string]any) (pipeline.Step, error) {
	if gwClient == nil {
		return nil, errors.New("encode: gateway client is required")
	}
	if err := rejectUnknownParams(EncodeStepName, params, "max_parallel", ParamECConnector,
		config.ParamWorkerFormat, config.ParamUseOpenAIFormat); err != nil {
		return nil, err
	}
	workerFormat, err := parseWorkerFormat(params)
	if err != nil {
		return nil, fmt.Errorf("encode: %w", err)
	}
	maxParallel := 8
	if v, ok, err := paramInt(params, "max_parallel"); err != nil {
		return nil, err
	} else if ok {
		if v <= 0 {
			return nil, fmt.Errorf("max_parallel must be positive, got %d", v)
		}
		maxParallel = v
	}
	ecConn, err := buildECConnector(params)
	if err != nil {
		return nil, fmt.Errorf("encode: %w", err)
	}
	return &EncodeStep{
		workerFormat: workerFormat,
		maxParallel:  maxParallel,
		gwClient:     gwClient,
		ec:           ecConn,
	}, nil
}

func (s *EncodeStep) Name() string { return EncodeStepName }

// ECConnectorName returns the resolved EC connector name.
func (s *EncodeStep) ECConnectorName() string { return s.ec.Name() }

func (s *EncodeStep) Execute(ctx context.Context, reqCtx *pipeline.RequestContext) error {
	switch g := reqCtx.GRPC.(type) {
	case *pipeline.VLLMGRPCRequest:
		return s.executeVLLMGRPC(ctx, reqCtx, g)
	case *pipeline.SGLangGRPCRequest:
		return nil
	}
	if len(reqCtx.MultimodalEntries) == 0 {
		return nil
	}

	logger := log.FromContext(ctx).WithName(EncodeStepName)

	// On the generate path the prefill worker runs the encoder inline from
	// kwargs_data, whatever the modality, so the encode fanout and EC handoff
	// would be redundant and would ship the preprocessed tensor a second time
	// (see https://github.com/vllm-project/vllm/issues/46722).
	if reqcommon.DetectAPIType(reqCtx.OriginalPath) == reqcommon.APITypeVLLMGenerate {
		logger.V(logutil.DEFAULT).Info("skipping encode for generate request")
		return nil
	}

	format := resolveFormat(s.workerFormat, reqCtx.OriginalPath)
	var partsByMod map[reqcommon.Modality][]mediaPart
	if format != reqcommon.APITypeVLLMGenerate || reqCtx.MMPayload != "" {
		partsByMod = clientMediaParts(reqCtx)
	}

	// Each entry's position among the entries sharing its modality, resolved up
	// front so every sub-request carries its own coordinate into partsByMod.
	localIdx := modalityLocalIndexes(reqCtx.MultimodalEntries)

	// Pair every entry with its part before sending any sub-request: building
	// inside the fanout let a sibling's response error win the errgroup race.
	// Bodies stay unmarshaled until sent; each references a media part already
	// in reqCtx.Body, so holding all of them adds no copy of the media bytes.
	bodies := make([]map[string]any, len(reqCtx.MultimodalEntries))
	for i, entry := range reqCtx.MultimodalEntries {
		body, err := s.buildEncodeBody(reqCtx, entry, localIdx[i], format, partsByMod)
		if err != nil {
			// No failure here is a bad request: entries and parts got out of
			// line upstream, a format reached this fan-out that should never
			// carry media, or mm_payload none met a model whose placeholder
			// span is not one repeated token. Fail rather than send the encoder
			// a request known to be wrong; the wrapped err says which it was.
			err = fmt.Errorf("encode[%d]: %w", i, err)
			logger.Error(err, "encode fanout build body",
				"index", i, "modality", entry.Modality, "local_index", localIdx[i])
			return err
		}
		bodies[i] = body
	}

	requestIndices := selectEncodeRequestIndices(reqCtx.MultimodalEntries, localIdx, format, partsByMod)

	reqCtx.EncodeFanout = len(requestIndices)
	results := make([]map[string]any, len(requestIndices))
	responseHeaders := make([]http.Header, len(requestIndices))

	g, gCtx := errgroup.WithContext(ctx)
	g.SetLimit(s.maxParallel)
	for resultIndex, entryIndex := range requestIndices {
		g.Go(func() error {
			result, headers, err := s.executeOne(gCtx, logger, reqCtx, entryIndex, bodies[entryIndex], format)
			results[resultIndex] = result
			responseHeaders[resultIndex] = headers
			return err
		})
	}

	if err := g.Wait(); err != nil {
		// Headers from successful siblings are discarded so a failed encode
		// step cannot publish a partial aggregate.
		return err
	}

	// A re-run of this step replaces the outputs of the earlier attempt.
	reqCtx.ECTransferParams = nil
	for _, r := range results {
		s.ec.MergeEncodeResponse(ctx, reqCtx, r)
	}
	reqCtx.CaptureResponseHeaders(responseHeaders...)

	logger.V(logutil.DEFAULT).Info("all sub-requests complete", "count", len(results))
	return nil
}

func (s *EncodeStep) executeOne(
	ctx context.Context,
	logger logr.Logger,
	reqCtx *pipeline.RequestContext,
	index int,
	body map[string]any,
	format reqcommon.APIType,
) (map[string]any, http.Header, error) {
	logger = logger.WithValues("index", index)

	bodySegments, err := reqcommon.MarshalRequestBodySegments(body)
	if err != nil {
		err = fmt.Errorf("encode[%d]: marshal: %w", index, err)
		logger.Error(err, "encode fanout marshal")
		return nil, nil, err
	}

	path := format.Path()
	logger.V(logutil.DEFAULT).Info("sending sub-request", "path", path)
	encodeCtx := withEncodePreTokenizedPrompt(ctx, s.gwClient, reqCtx, index, body)
	headers := gatewayHeaders(reqCtx, gateway.PhaseEncode)
	if format == reqcommon.APITypeVLLMGenerate && body["content_parts"] != nil {
		entry := &reqCtx.MultimodalEntries[index]
		setMMPlaceholderSpans(logger, s.gwClient, headers, []reqcommon.MMPlaceholderSpan{{
			CollapsedOffset: 1, // The sub-request's prompt is BOS plus the entry's token.
			ExpandedLength:  entry.Placeholder.Length,
			Modality:        entry.Modality,
			Hash:            entry.Hash,
		}})
	}
	resp, err := postToGateway(encodeCtx, logger, s.gwClient, gatewayRequest{
		logMsg:   "sub-request body",
		step:     fmt.Sprintf("%s[%d]", EncodeStepName, index),
		upstream: coordmetrics.UpstreamEncode,
		path:     path,
		body:     bodySegments,
		headers:  headers,
	})
	if err != nil {
		// A cancelled fan-out is reported once by the handler.
		if !pipeline.IsClientCancellation(ctx, err) {
			var upstream *pipeline.UpstreamError
			if errors.As(err, &upstream) && upstream.StatusCode != 0 {
				logger.Error(err, "encode fanout status", "status", upstream.StatusCode)
			} else {
				logger.Error(err, "encode fanout request", "path", path)
			}
		}
		return nil, nil, err
	}
	defer resp.Body.Close()

	var encResp encodeResponse
	if err := decodeWorkerMetadata(resp.Body, &encResp); err != nil {
		err = fmt.Errorf("encode[%d]: decode response: %w", index, err)
		if !pipeline.IsClientCancellation(ctx, err) {
			logger.Error(err, "encode fanout decode")
		}
		return nil, nil, err
	}
	return coerceParamsMap(logger, encResp.ECTransferParams, "ec_transfer_params"), resp.Header, nil
}

// buildEncodeTokenIDs builds the encode sub-request prompt: BOS plus the
// entry's placeholder span as it sits in the full prompt, so the encoder
// preprocesses the same token sequence the prefiller expands.
func (s *EncodeStep) buildEncodeTokenIDs(fullTokenIDs []uint32, entry pipeline.MultimodalEntry) ([]uint32, error) {
	bos := uint32(1)
	if len(fullTokenIDs) > 0 {
		bos = fullTokenIDs[0]
	}
	// The render response's spans reach here unvalidated, so reject negative
	// values before delegating bounds-safe slicing to vllmwire.SliceEncoderSpan.
	span := entry.Placeholder
	if span.Offset < 0 || span.Length < 0 {
		return nil, fmt.Errorf("placeholder (offset %d, length %d) exceeds %d token_ids",
			span.Offset, span.Length, len(fullTokenIDs))
	}
	return vllmwire.SliceEncoderSpan(fullTokenIDs, bos, uint64(span.Offset), uint64(span.Length), true)
}

// buildEncodeBody builds one fanout sub-request. localIdx is the entry's
// position among the entries sharing its modality, resolved by Execute.
func (s *EncodeStep) buildEncodeBody(reqCtx *pipeline.RequestContext, entry pipeline.MultimodalEntry, localIdx int, format reqcommon.APIType, partsByMod map[reqcommon.Modality][]mediaPart) (map[string]any, error) {
	mod := entry.Modality
	switch format {
	case reqcommon.APITypeChatCompletions, reqcommon.APITypeResponses, reqcommon.APITypeMessages:
		// Neither failure below is ErrBadRequest: replace-media-urls builds the
		// entries from this same walk and rejects a part with no payload as it
		// goes (see collectMediaRefs), so a client request cannot reach either
		// guard. Both mean entries and parts got out of line inside the
		// coordinator, which should surface as a 5xx.
		parts := partsByMod[mod]
		if localIdx < 0 || localIdx >= len(parts) {
			return nil, fmt.Errorf("no %s media part at index %d, request has %d", mod, localIdx, len(parts))
		}
		part := parts[localIdx].part
		if !mediaPartCarriesPayload(part) {
			return nil, fmt.Errorf("%s media part at index %d carries no media", mod, localIdx)
		}
		// The part goes out unreshaped, so the options each API keeps beside
		// the URL (Responses' detail sibling, chat's nested image_url fields,
		// an input_audio format) come along without per-format copying.
		return reqcommon.NewEncoderPrimingBody(reqCtx.Body, part, format), nil
	case reqcommon.APITypeVLLMGenerate:
		if reqCtx.MMPayload != "" {
			return s.buildEncodeContentPartsBody(reqCtx, entry, localIdx, partsByMod)
		}
		// The features body carries no image: the encoder preprocesses
		// nothing, so the client's mm_processor_kwargs and media_io_kwargs
		// have no effect here. Render already applied them and returned the
		// result as entry.Hash and entry.KwargsData.
		tokenIDs, err := s.buildEncodeTokenIDs(reqCtx.TokenIDs, entry)
		if err != nil {
			return nil, err
		}
		body := map[string]any{
			"model":     reqCtx.Model,
			"token_ids": tokenIDs,
			"features": map[string]any{
				"mm_hashes":       map[reqcommon.Modality][]string{mod: {entry.Hash}},
				"mm_placeholders": map[reqcommon.Modality][]any{mod: {placeholderWire(1, entry.Placeholder)}},
				"kwargs_data":     singleEntryKwargs(mod, entry.KwargsData),
			},
		}
		reqcommon.CapSingleToken(body, format)
		return body, nil
	default:
		// resolveFormat can also return APITypeCompletions, but a completions
		// request never carries media: render's executeCompletions never
		// populates MultimodalEntries, so this fan-out never runs for one. That
		// leaves APITypeCompletions and any future format value as cases that
		// should not reach here; treat them as a programming error instead of
		// silently sending a generate-shaped body to the wrong endpoint.
		return nil, fmt.Errorf("unsupported request format %v", format)
	}
}

// buildEncodeContentPartsBody builds a generate sub-request for an entry render
// returned without kwargs_data: the encoder processes the client's media from
// content_parts, and the prompt is BOS plus one unexpanded placeholder token.
func (s *EncodeStep) buildEncodeContentPartsBody(reqCtx *pipeline.RequestContext, entry pipeline.MultimodalEntry, localIdx int, partsByMod map[reqcommon.Modality][]mediaPart) (map[string]any, error) {
	part, err := generateContentPart(entry, localIdx, partsByMod)
	if err != nil {
		return nil, err
	}
	// The prompt collapses the span to one token, which the worker re-expands
	// to the span length; a span that mixes tokens would make the encoder cache
	// an embedding under the render hash for a prompt the worker never builds.
	if err := checkUniformSpan(reqCtx.TokenIDs, entry.Placeholder); err != nil {
		return nil, err
	}
	collapsed := entry
	collapsed.Placeholder = pipeline.PlaceholderRange{Offset: entry.Placeholder.Offset, Length: 1}
	tokenIDs, err := s.buildEncodeTokenIDs(reqCtx.TokenIDs, collapsed)
	if err != nil {
		return nil, err
	}
	body := map[string]any{
		"model":         reqCtx.Model,
		"token_ids":     tokenIDs,
		"content_parts": []map[string]any{part},
	}
	// The worker scopes the item's hash to cache_salt, as the prefill request
	// that carries the same salt does.
	if salt, ok := reqCtx.Body[reqcommon.FieldCacheSalt]; ok {
		body[reqcommon.FieldCacheSalt] = salt
	}
	reqcommon.CapSingleToken(body, reqcommon.APITypeVLLMGenerate)
	return body, nil
}

type encodeResponse struct {
	// ECTransferParams is decoded as any (not map[string]any) so a non-object
	// value does not fail the decode; coerceParamsMap coerces it.
	ECTransferParams any `json:"ec_transfer_params"`
}

type modalityUUID struct {
	modality reqcommon.Modality
	uuid     string
}

type partHashWriter struct {
	h   hash.Hash
	buf [4096]byte
}

func (w *partHashWriter) reset(modality reqcommon.Modality) {
	if w.h == nil {
		w.h = sha256.New()
	} else {
		w.h.Reset()
	}
	w.writeString(string(modality))
	w.writeByte(0)
}

func (w *partHashWriter) writeByte(b byte) {
	w.buf[0] = b
	_, _ = w.h.Write(w.buf[:1])
}

func (w *partHashWriter) writeUint64(v uint64) {
	binary.BigEndian.PutUint64(w.buf[:8], v)
	_, _ = w.h.Write(w.buf[:8])
}

func (w *partHashWriter) writeString(s string) {
	for len(s) > 0 {
		n := copy(w.buf[:], s)
		_, _ = w.h.Write(w.buf[:n])
		s = s[n:]
	}
}

func (w *partHashWriter) writeLenString(s string) {
	w.writeUint64(uint64(len(s)))
	w.writeString(s)
}

// writeMessagesImageSource hashes the canonical image URL vLLM derives from an
// Anthropic Messages image block, ignoring top-level block metadata (such as
// uuid and cache_control) and unifying url vs base64 source shapes without
// allocating a concatenated data URL.
func (w *partHashWriter) writeMessagesImageSource(part map[string]any) bool {
	source, isMap := part[reqcommon.FieldSource].(map[string]any)
	if !isMap {
		return false
	}
	sourceType, _ := source[reqcommon.FieldType].(string)
	rawURL, _ := source[reqcommon.FieldURL].(string)
	data, _ := source[reqcommon.FieldData].(string)
	mediaType, _ := source[reqcommon.FieldMediaType].(string)

	// Mirrors reqcommon.AnthropicImageURL without allocating "data:..."+data.
	if sourceType == reqcommon.ImageSourceTypeURL || rawURL != "" {
		if rawURL == "" {
			return false
		}
		w.writeByte('U')
		w.writeLenString(rawURL)
		return true
	}
	if data == "" {
		return false
	}
	if mediaType == "" {
		mediaType = reqcommon.DefaultImageMediaType
	}
	const prefix, mid = "data:", ";base64,"
	w.writeByte('U')
	w.writeUint64(uint64(len(prefix) + len(mediaType) + len(mid) + len(data)))
	w.writeString(prefix)
	w.writeString(mediaType)
	w.writeString(mid)
	w.writeString(data)
	return true
}

func (w *partHashWriter) writeValue(v any) bool {
	switch val := v.(type) {
	case nil:
		w.writeByte('n')
	case bool:
		if val {
			w.writeByte('t')
		} else {
			w.writeByte('f')
		}
	case string:
		w.writeByte('s')
		w.writeLenString(val)
	case float64:
		if val == 0 {
			val = 0 // normalize -0 to 0
		}
		w.buf[0] = '#'
		num := strconv.AppendFloat(w.buf[9:9], val, 'g', -1, 64)
		binary.BigEndian.PutUint64(w.buf[1:9], uint64(len(num)))
		_, _ = w.h.Write(w.buf[:9+len(num)])
	case int:
		w.buf[0] = '#'
		num := strconv.AppendInt(w.buf[9:9], int64(val), 10)
		binary.BigEndian.PutUint64(w.buf[1:9], uint64(len(num)))
		_, _ = w.h.Write(w.buf[:9+len(num)])
	case int64:
		w.buf[0] = '#'
		num := strconv.AppendInt(w.buf[9:9], val, 10)
		binary.BigEndian.PutUint64(w.buf[1:9], uint64(len(num)))
		_, _ = w.h.Write(w.buf[:9+len(num)])
	case uint64:
		w.buf[0] = '#'
		num := strconv.AppendUint(w.buf[9:9], val, 10)
		binary.BigEndian.PutUint64(w.buf[1:9], uint64(len(num)))
		_, _ = w.h.Write(w.buf[:9+len(num)])
	case json.Number:
		w.writeByte('#')
		w.writeLenString(string(val))
	case []any:
		w.writeByte('[')
		w.writeUint64(uint64(len(val)))
		for _, elem := range val {
			if !w.writeValue(elem) {
				return false
			}
		}
	case []string:
		w.writeByte('[')
		w.writeUint64(uint64(len(val)))
		for _, elem := range val {
			w.writeByte('s')
			w.writeLenString(elem)
		}
	case []map[string]any:
		w.writeByte('[')
		w.writeUint64(uint64(len(val)))
		for _, elem := range val {
			if !w.writeValue(elem) {
				return false
			}
		}
	case map[string]any:
		w.writeByte('{')
		w.writeUint64(uint64(len(val)))
		if len(val) == 0 {
			return true
		}
		keys := make([]string, 0, len(val))
		for k := range val {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for _, k := range keys {
			w.writeLenString(k)
			if !w.writeValue(val[k]) {
				return false
			}
		}
	default:
		return false
	}
	return true
}

func (w *partHashWriter) sum() [sha256.Size]byte {
	var digest [sha256.Size]byte
	w.h.Sum(digest[:0])
	return digest
}

// selectEncodeRequestIndices returns the entry indices that need an encoder
// sub-request. Entries with a render-populated Hash deduplicate on that hash.
// When Hash is empty on a client-format request (for example a pipeline with
// use_openai_format enabled and no render step), entries deduplicate locally on
// the client uuid when vLLM honors it, or on a streaming SHA-256 digest of the
// media part (canonical image source for Messages) so MultimodalEntry stays
// free of synthetic hashes and large payloads are hashed without heap copies.
func selectEncodeRequestIndices(
	entries []pipeline.MultimodalEntry,
	localIdx []int,
	format reqcommon.APIType,
	partsByMod map[reqcommon.Modality][]mediaPart,
) []int {
	if len(entries) <= 1 {
		if len(entries) == 1 {
			return []int{0}
		}
		return nil
	}

	clientFormat := format == reqcommon.APITypeChatCompletions ||
		format == reqcommon.APITypeResponses ||
		format == reqcommon.APITypeMessages

	var emptyByMod map[reqcommon.Modality]int
	if clientFormat {
		for _, entry := range entries {
			if entry.Hash == "" {
				if emptyByMod == nil {
					emptyByMod = make(map[reqcommon.Modality]int)
				}
				emptyByMod[entry.Modality]++
			}
		}
	}

	requestIndices := make([]int, 0, len(entries))
	var (
		seenHashes map[string]struct{}
		seenUUIDs  map[modalityUUID]struct{}
		seenParts  map[[sha256.Size]byte]struct{}
		partHasher *partHashWriter
	)

	for i, entry := range entries {
		if entry.Hash != "" {
			if _, seen := seenHashes[entry.Hash]; seen {
				continue
			}
			if seenHashes == nil {
				seenHashes = make(map[string]struct{}, len(entries))
			}
			seenHashes[entry.Hash] = struct{}{}
			requestIndices = append(requestIndices, i)
			continue
		}
		if clientFormat && emptyByMod[entry.Modality] > 1 {
			parts := partsByMod[entry.Modality]
			if localIdx[i] >= 0 && localIdx[i] < len(parts) {
				part := parts[localIdx[i]].part
				// vLLM's Anthropic conversion ignores uuid on Messages image blocks.
				if format != reqcommon.APITypeMessages {
					if id, _ := part[reqcommon.FieldUUID].(string); id != "" {
						key := modalityUUID{modality: entry.Modality, uuid: id}
						if _, seen := seenUUIDs[key]; seen {
							continue
						}
						if seenUUIDs == nil {
							seenUUIDs = make(map[modalityUUID]struct{})
						}
						seenUUIDs[key] = struct{}{}
						requestIndices = append(requestIndices, i)
						continue
					}
				}
				if partHasher == nil {
					partHasher = &partHashWriter{}
				}
				partHasher.reset(entry.Modality)
				var hashed bool
				if format == reqcommon.APITypeMessages {
					hashed = partHasher.writeMessagesImageSource(part)
				} else {
					hashed = partHasher.writeValue(part)
				}
				if hashed {
					digest := partHasher.sum()
					if _, seen := seenParts[digest]; seen {
						continue
					}
					if seenParts == nil {
						seenParts = make(map[[sha256.Size]byte]struct{})
					}
					seenParts[digest] = struct{}{}
				}
			}
		}
		requestIndices = append(requestIndices, i)
	}
	return requestIndices
}
