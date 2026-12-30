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
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
	"strings"

	"github.com/go-logr/logr"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"

	"github.com/llm-d/llm-d-router/pkg/coordinator/common/httplog"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

// maxErrorBodySize caps how much of a non-2xx upstream response body is read
// into memory, bounding OOM exposure to an adversarial upstream pod.
const maxErrorBodySize = 8 << 10 // 8 KB

// readErrorBody reads up to maxErrorBodySize of an upstream error response body.
func readErrorBody(r io.Reader) []byte {
	body, _ := io.ReadAll(io.LimitReader(r, maxErrorBodySize))
	return body
}

// Read through EOF because the first JSON value can end before the gateway's
// response limit is reached.
func decodeWorkerMetadata(body io.Reader, dst any) error {
	if err := json.NewDecoder(body).Decode(dst); err != nil {
		return err
	}
	_, err := io.Copy(io.Discard, body)
	return err
}

// upstreamError builds a pipeline.UpstreamError tagged with the step name so the
// server can map an upstream 4xx to a client error and a 5xx to a gateway fault.
func upstreamError(step string, statusCode int, body []byte) error {
	return &pipeline.UpstreamError{Step: step, StatusCode: statusCode, Body: string(body)}
}

// gatewayHeaders returns a fresh map per call, so the caller may modify it.
func gatewayHeaders(reqCtx *pipeline.RequestContext, phase string) map[string]string {
	headers := reqCtx.PhaseRequestHeaders()
	headers[reqcommon.RequestIDHeaderKey] = reqCtx.RequestID
	headers[reqcommon.EPPProfileHeaderKey] = phase
	return headers
}

// maxMMPlaceholderSpansBytes caps what the placeholder spans add to the request
// headers: x-llm-d-mm-placeholder-spans itself and, when the gateway client
// signs, the routing proof that repeats it URL-encoded. That is about 190 items
// with SHA-256 hashes. A proxy in front of the EPP limits the size of all
// headers (Envoy: 60 KiB by default), and the rest of it is for the others.
const maxMMPlaceholderSpansBytes = 32 << 10

// setMMPlaceholderSpans adds the header that tells the EPP what the collapsed
// token_ids of a content_parts body stand for. The EPP honors the header only
// from a trusted caller, so the value also joins the routing metadata when the
// gateway client signs that. Without the header the EPP routes on the collapsed
// prompt, so spans that do not fit are left out and the other metadata stays.
func setMMPlaceholderSpans(logger logr.Logger, gwClient *gateway.Client, headers map[string]string, spans []reqcommon.MMPlaceholderSpan) {
	signing := gwClient.SignsRoutingHeaders()
	routing := ""
	prefixLen := 0
	maxValueLen := maxMMPlaceholderSpansBytes
	if signing {
		routing = headers[reqcommon.TrustedRoutingAuthHeaderKey]
		prefixLen = len(reqcommon.MMPlaceholderSpansHeaderKey) + 1
		if routing != "" {
			prefixLen += len(routing) + 1
		}
		// The proof repeats the value, and escaping never makes it shorter.
		maxValueLen = (maxMMPlaceholderSpansBytes - prefixLen) / 2
	}
	value, err := reqcommon.FormatMMPlaceholderSpans(spans, maxValueLen)
	if err == nil && signing {
		signedLen := prefixLen + queryEscapedLen(value)
		if size := len(value) + signedLen; size > maxMMPlaceholderSpansBytes {
			err = fmt.Errorf("%d spans need %d bytes with the routing proof, more than %d", len(spans), size, maxMMPlaceholderSpansBytes)
		} else {
			var signed strings.Builder
			signed.Grow(signedLen)
			if routing != "" {
				signed.WriteString(routing)
				signed.WriteByte('&')
			}
			signed.WriteString(reqcommon.MMPlaceholderSpansHeaderKey)
			signed.WriteByte('=')
			signed.WriteString(url.QueryEscape(value))
			headers[reqcommon.TrustedRoutingAuthHeaderKey] = signed.String()
		}
	}
	if err != nil {
		logger.V(logutil.DEFAULT).Info("sending no "+reqcommon.MMPlaceholderSpansHeaderKey, "reason", err.Error())
		return
	}
	headers[reqcommon.MMPlaceholderSpansHeaderKey] = value
}

// queryEscapedLen returns the length of url.QueryEscape(s) without allocating it.
func queryEscapedLen(s string) int {
	n := len(s)
	for i := range len(s) {
		c := s[i]
		unescaped := (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
			c == '-' || c == '_' || c == '.' || c == '~' || c == ' '
		if !unescaped {
			n += 2
		}
	}
	return n
}

// checkStatus returns a pipeline.UpstreamError tagged with step when the status
// of resp is other than 200. A non-200 consumes up to maxErrorBodySize of the
// body; a 200 leaves it unread. Closing stays with the caller.
func checkStatus(step string, resp *http.Response) error {
	if resp.StatusCode == http.StatusOK {
		return nil
	}
	return upstreamError(step, resp.StatusCode, readErrorBody(resp.Body))
}

// gatewayRequest is the parameter of a POST that a step sends to the gateway.
type gatewayRequest struct {
	// logMsg is the message of the DEBUG request record.
	logMsg string
	// step tags the errors.
	step string
	// upstream labels the call's metrics.
	upstream string
	path     string
	body     [][]byte
	headers  map[string]string
}

// postToGateway sends req to the gateway and returns the response. On success
// the caller closes the response body. An error returns a nil response, with
// the body already closed when the status was other than 200.
func postToGateway(ctx context.Context, logger logr.Logger, gwClient *gateway.Client, req gatewayRequest) (*http.Response, error) {
	if v := logger.V(logutil.DEBUG); v.Enabled() {
		v.Info(req.logMsg, "method", "POST", "path", req.path, "bodyLen", reqcommon.SegmentsLen(req.body), "headers", httplog.RedactedHeaders(req.headers))
	}

	call := coordmetrics.StartUpstreamCall(req.upstream)
	resp, err := gwClient.PostSegments(ctx, req.path, req.body, req.headers)
	call.Done(ctx)
	if err != nil {
		return nil, fmt.Errorf("%s: request: %w", req.step, err)
	}
	if err := checkStatus(req.step, resp); err != nil {
		_ = resp.Body.Close()
		return nil, err
	}
	return resp, nil
}

// parseWorkerFormat reads the worker_format step parameter, falling back to
// the legacy use_openai_format boolean alias and defaulting to passthrough
// when neither is set. Setting both keys or an invalid value is a configuration
// error.
func parseWorkerFormat(params map[string]any) (string, error) {
	_, hasFormat := params[config.ParamWorkerFormat]
	_, hasLegacy := params[config.ParamUseOpenAIFormat]
	if hasFormat && hasLegacy {
		return "", fmt.Errorf("%s and deprecated %s cannot both be set",
			config.ParamWorkerFormat, config.ParamUseOpenAIFormat)
	}
	if hasFormat {
		v, err := paramString(params, config.ParamWorkerFormat)
		if err != nil {
			return "", err
		}
		if v == "" {
			return config.WorkerFormatPassthrough, nil
		}
		if err := config.ValidateWorkerFormat(v); err != nil {
			return "", fmt.Errorf("%s must be %q or %q, got %q",
				config.ParamWorkerFormat, config.WorkerFormatPassthrough, config.WorkerFormatTokens, v)
		}
		return v, nil
	}
	if hasLegacy {
		v, ok, err := paramBool(params, config.ParamUseOpenAIFormat)
		if err != nil {
			return "", err
		}
		if !ok {
			return config.WorkerFormatPassthrough, nil
		}
		return config.WorkerFormatFromLegacyBool(v), nil
	}
	return config.WorkerFormatPassthrough, nil
}

// rejectWorkerFormatOverride returns an error if params sets worker_format or
// the deprecated use_openai_format alias. decode and conditional-decode derive
// their body format directly from the request's original path, so a step-level
// override has no effect; rejecting both keys surfaces stale config instead of
// silently ignoring it.
func rejectWorkerFormatOverride(step string, params map[string]any) error {
	if _, ok := params[config.ParamWorkerFormat]; ok {
		return fmt.Errorf("%s: %s is not a valid parameter for this step", step, config.ParamWorkerFormat)
	}
	if _, ok := params[config.ParamUseOpenAIFormat]; ok {
		return fmt.Errorf("%s: %s is not a valid parameter for this step", step, config.ParamUseOpenAIFormat)
	}
	return nil
}

// unreachableFormatError builds an error for a request format with no
// registered coordinator route (see server.go), signaling a routing bug
// rather than a client error.
func unreachableFormatError(format reqcommon.APIType) error {
	return fmt.Errorf("unsupported request format %v: no coordinator route serves it", format)
}

// resolveFormat maps a request path to the wire format a step emits. The steps
// build only Completions, Chat Completions, Responses, Messages, and generate
// bodies, so any other API collapses to APITypeVLLMGenerate; Chat Completions,
// Responses, and Messages stay on their original path unless workerFormat is
// tokens. Generate is the fallback because its body carries the prompt as
// reqCtx.TokenIDs and does not depend on the client's request shape.
func resolveFormat(workerFormat string, path string) reqcommon.APIType {
	switch detected := reqcommon.DetectAPIType(path); detected {
	case reqcommon.APITypeCompletions:
		return detected
	case reqcommon.APITypeChatCompletions, reqcommon.APITypeResponses, reqcommon.APITypeMessages:
		if workerFormat != config.WorkerFormatTokens {
			return detected
		}
	}
	return reqcommon.APITypeVLLMGenerate
}

// buildPrefillMMFeatures builds features for the prefill request, deciding
// per entry whether to ship mm_metadata or kwargs_data. An entry whose hash
// has a descriptor in ecTransferParams and carries non-empty MMMetadata is
// emitted as mm_metadata with a null kwargs_data slot; every other entry is
// emitted as kwargs_data with a null mm_metadata slot. Both fields are
// always present so vLLM's per-item merge (merge_mm_kwargs_items) can
// reconstruct each entry from whichever side is non-null.
//
// The choice is per entry because a single encode sub-request can return no
// descriptor for its image (nixlEC.MergeEncodeResponse logs a warning and
// continues rather than failing the request): that entry has no EC path, so
// its tensor data stays inline. vLLM's _require_ec_for_metadata_only is a
// request-level check and does not catch partial coverage, so the coverage
// reconciliation lives here.
//
// Entries are grouped by Modality: a mixed-modality request has one key per
// modality in each feature map.
func buildPrefillMMFeatures(entries []pipeline.MultimodalEntry, ecTransferParams map[string]any) map[string]any {
	if len(entries) == 0 {
		return nil
	}
	hashesByMod := make(map[reqcommon.Modality][]string)
	placeholdersByMod := make(map[reqcommon.Modality][]any)
	kwargsByMod := make(map[reqcommon.Modality][]any)
	metadataByMod := make(map[reqcommon.Modality][]any)
	for _, entry := range entries {
		mod := entry.Modality
		hashesByMod[mod] = append(hashesByMod[mod], entry.Hash)
		placeholdersByMod[mod] = append(placeholdersByMod[mod], placeholderWire(entry.Placeholder.Offset, entry.Placeholder))
		if _, ok := reqcommon.ECDescriptor(ecTransferParams, entry.Hash); ok && entry.MMMetadata != "" {
			kwargsByMod[mod] = append(kwargsByMod[mod], nil)
			metadataByMod[mod] = append(metadataByMod[mod], kwargsSentinel(entry.MMMetadata))
		} else {
			kwargsByMod[mod] = append(kwargsByMod[mod], kwargsSentinel(entry.KwargsData))
			metadataByMod[mod] = append(metadataByMod[mod], nil)
		}
	}
	return map[string]any{
		"mm_hashes":       hashesByMod,
		"mm_placeholders": placeholdersByMod,
		"kwargs_data":     kwargsByMod,
		"mm_metadata":     metadataByMod,
	}
}

// promptItemsField returns the body field an API carries its prompt items in:
// messages for chat completions and Messages, input for Responses. ok is false
// for an API that carries no item array.
func promptItemsField(apiType reqcommon.APIType) (string, bool) {
	switch apiType {
	case reqcommon.APITypeChatCompletions, reqcommon.APITypeMessages:
		return reqcommon.FieldMessages, true
	case reqcommon.APITypeResponses:
		return reqcommon.FieldInput, true
	default:
		return "", false
	}
}

// promptItems returns the array an API carries its prompt items in: the
// messages array of chat completions or Messages, or a Responses input array.
// ok is false for an API that carries no item array, and for a body whose field
// is absent or holds something other than an array.
//
// The server keeps the field as a json.RawMessage so its key order survives
// re-marshaling. A step that edits the returned items stores them back with
// setPromptItems so the edit is forwarded.
func promptItems(body map[string]any, apiType reqcommon.APIType) ([]any, bool) {
	field, ok := promptItemsField(apiType)
	if !ok {
		return nil, false
	}
	switch v := body[field].(type) {
	case []any:
		return v, true
	case json.RawMessage:
		var items []any
		if err := json.Unmarshal(v, &items); err != nil {
			return nil, false
		}
		return items, items != nil
	default:
		return nil, false
	}
}

// setPromptItems stores items under the field promptItems reads them from.
func setPromptItems(body map[string]any, apiType reqcommon.APIType, items []any) {
	if field, ok := promptItemsField(apiType); ok {
		body[field] = items
	}
}

// mediaPart is a media content part together with the modality it names and the
// body position it was found at, the latter for error messages: "message 0
// content part 2", "input item 1 output part 0".
type mediaPart struct {
	part     map[string]any
	modality reqcommon.Modality
	location string
}

// collectMediaParts walks the messages array of chat completions or Messages,
// or a Responses input array, and returns the media content parts in order.
//
// Every step that pairs reqCtx.MultimodalEntries with parts by position walks
// from here -- replace-media-urls builds the entries, encode picks the part to
// prime, decode stamps the hash -- so they see the same parts in the same order
// and a second walk elsewhere could disagree. Walking once also lets the encode
// fan-out index by position instead of re-walking per entry (O(N*M) -> O(N+M)).
//
// Parts are returned whenever the type names a modality, with no check that the
// part carries usable media: replace-media-urls rejects an unusable one as it
// builds the entries (see collectMediaRefs), so filtering here would shift every
// later part of its modality onto another part's hash. Which types count is
// reqcommon.PartModality's rule, the same on chat completions and Responses, and
// reqcommon.MessagesBlockModality's on a Messages request. Beyond that, apiType
// selects the item label and which arrays an item holds.
func collectMediaParts(items []any, apiType reqcommon.APIType) []mediaPart {
	itemLabel := "message"
	if apiType == reqcommon.APITypeResponses {
		itemLabel = "input item"
	}
	modalityOf := reqcommon.PartModality
	if apiType == reqcommon.APITypeMessages {
		modalityOf = reqcommon.MessagesBlockModality
	}

	var parts []mediaPart
	for itemIdx, item := range items {
		itemMap, ok := item.(map[string]any)
		if !ok {
			continue
		}
		for _, array := range reqcommon.ItemPartArrays(itemMap, apiType) {
			for partIdx, part := range array.Parts {
				partMap, ok := part.(map[string]any)
				if !ok {
					continue
				}
				partType, _ := partMap[reqcommon.FieldType].(string)
				if apiType == reqcommon.APITypeChatCompletions {
					partType = reqcommon.NormalizeChatPart(partMap)
				}
				modality, ok := modalityOf(partType)
				if !ok {
					continue
				}
				parts = append(parts, mediaPart{
					part:     partMap,
					modality: modality,
					location: fmt.Sprintf("%s %d %s part %d", itemLabel, itemIdx, array.Field, partIdx),
				})
			}
		}
	}
	return parts
}

// inlineAudioData reads the payload of an input_audio content part, whose audio
// sits in the request body rather than behind a URL: "data" holds the base64
// audio and "format" names the codec. ok is false when there is no base64 data,
// the inline counterpart of reqcommon.MediaPartURLRef reporting no URL. format
// is returned unchecked; audioFormatToMIME is what judges it.
func inlineAudioData(part map[string]any) (data, format string, ok bool) {
	inner, isObject := part[reqcommon.PartTypeInputAudio].(map[string]any)
	if !isObject {
		return "", "", false
	}
	data, _ = inner["data"].(string)
	if data == "" {
		return "", "", false
	}
	format, _ = inner["format"].(string)
	return data, format, true
}

// mediaPartCarriesPayload reports whether a media content part still carries
// the media it names: a readable URL for a URL-based part, base64 data for an
// inline input_audio part. replace-media-urls already rejects a part carrying
// neither (see collectMediaRefs), so a later check is defensive.
func mediaPartCarriesPayload(part map[string]any) bool {
	if partType, _ := part[reqcommon.FieldType].(string); partType == reqcommon.PartTypeInputAudio {
		_, _, ok := inlineAudioData(part)
		return ok
	}
	return reqcommon.MediaPartURL(part) != ""
}

// groupMediaPartsByModality indexes a collectMediaParts walk by modality, each
// list keeping the walk's order: the shape a step indexes by an entry's
// per-modality position.
func groupMediaPartsByModality(parts []mediaPart) map[reqcommon.Modality][]mediaPart {
	byMod := make(map[reqcommon.Modality][]mediaPart)
	for _, p := range parts {
		byMod[p.modality] = append(byMod[p.modality], p)
	}
	return byMod
}

// modalityLocalIndexes returns, for each entry, its position among the entries
// sharing its modality. That position is the entry's coordinate into the
// per-modality part lists and the per-modality render response slots.
func modalityLocalIndexes(entries []pipeline.MultimodalEntry) []int {
	local := make([]int, len(entries))
	counter := make(map[reqcommon.Modality]int)
	for i, entry := range entries {
		local[i] = counter[entry.Modality]
		counter[entry.Modality]++
	}
	return local
}

// validateEntryModalities rejects a MultimodalEntry with no Modality. Render is
// the only caller, as the first step that pairs on the field; the later readers
// inherit the entries it passed. Not ErrBadRequest: both producers set the
// field, so an untagged entry is a coordinator bug and should surface as a 5xx.
//
// It is a backstop -- reqcommon.PartModality returns ok == false rather than an
// empty Modality, and extractMultimodalEntries rejects an empty feature-map key
// -- against an entry defaulted to some modality, which would splice into that
// modality's index sequence and shift every later entry sharing the label.
func validateEntryModalities(entries []pipeline.MultimodalEntry) error {
	for i, entry := range entries {
		if entry.Modality == "" {
			return fmt.Errorf("multimodal entry %d has no modality (hash %q)", i, entry.Hash)
		}
	}
	return nil
}

// kwargsSentinel implements the JSON-null "resolve from cache" convention for
// one kwargs_data slot. Our sentinel is the empty string, which MUST serialize
// as null, not "": vLLM reads null (or an absent field) as a cache-hit item to
// fetch by hash, while "" is decoded as an inline tensor and fails with "Input
// data was truncated".
func kwargsSentinel(k string) any {
	if k == "" {
		return nil
	}
	return k
}

// generateContentPartTypes maps a modality to its /inference/v1/generate
// content_parts type.
var generateContentPartTypes = map[reqcommon.Modality]string{
	reqcommon.ModalityImage: reqcommon.PartTypeImageURL,
	reqcommon.ModalityAudio: reqcommon.PartTypeAudioURL,
	reqcommon.ModalityVideo: reqcommon.PartTypeVideoURL,
}

// generateContentParts returns one /inference/v1/generate content part per
// entry, in entry order. See generateContentPart.
func generateContentParts(reqCtx *pipeline.RequestContext) ([]map[string]any, error) {
	partsByMod := clientMediaParts(reqCtx)
	localIdx := modalityLocalIndexes(reqCtx.MultimodalEntries)
	parts := make([]map[string]any, len(reqCtx.MultimodalEntries))
	for i, entry := range reqCtx.MultimodalEntries {
		part, err := generateContentPart(entry, localIdx[i], partsByMod)
		if err != nil {
			return nil, err
		}
		parts[i] = part
	}
	return parts, nil
}

// MediaModalities returns the distinct modalities of the prompt's media parts,
// in first-seen order, or nil when the prompt has none.
func MediaModalities(reqCtx *pipeline.RequestContext) []reqcommon.Modality {
	apiType := reqcommon.DetectAPIType(reqCtx.OriginalPath)
	if !mayContainMedia(reqCtx.Body, apiType) {
		return nil
	}
	items, ok := promptItems(reqCtx.Body, apiType)
	if !ok {
		return nil
	}
	var out []reqcommon.Modality
	for _, p := range collectMediaParts(items, apiType) {
		if !slices.Contains(out, p.modality) {
			out = append(out, p.modality)
		}
	}
	return out
}

// clientMediaParts groups the media parts of the client's own request body.
func clientMediaParts(reqCtx *pipeline.RequestContext) map[reqcommon.Modality][]mediaPart {
	apiType := reqcommon.DetectAPIType(reqCtx.OriginalPath)
	items, ok := promptItems(reqCtx.Body, apiType)
	if !ok {
		return nil
	}
	return groupMediaPartsByModality(collectMediaParts(items, apiType))
}

// generateContentPart builds the content part that carries entry's media from
// the client request to /inference/v1/generate. The part is flat
// ({"type", "url", "uuid"}), the shape vLLM's generate route parses, and its
// uuid is the render hash so the worker keys the item as render did. Errors
// mean entries and parts got out of line inside the coordinator.
func generateContentPart(entry pipeline.MultimodalEntry, localIdx int, partsByMod map[reqcommon.Modality][]mediaPart) (map[string]any, error) {
	partType, ok := generateContentPartTypes[entry.Modality]
	if !ok {
		return nil, fmt.Errorf("no content_parts type for modality %s", entry.Modality)
	}
	parts := partsByMod[entry.Modality]
	if localIdx < 0 || localIdx >= len(parts) {
		return nil, fmt.Errorf("no %s media part at index %d, request has %d", entry.Modality, localIdx, len(parts))
	}
	part := parts[localIdx].part
	url := reqcommon.MediaPartURL(part)
	if data, format, isInline := inlineAudioData(part); isInline {
		mime, err := audioFormatToMIME(format)
		if err != nil {
			return nil, err
		}
		url = dataURIPrefix + mime + ";base64," + data
	}
	if url == "" {
		return nil, fmt.Errorf("%s media part at index %d carries no media", entry.Modality, localIdx)
	}
	return map[string]any{
		reqcommon.FieldType: partType,
		reqcommon.FieldURL:  url,
		reqcommon.FieldUUID: entry.Hash,
	}, nil
}

// checkUniformSpan verifies span sits inside tokenIDs and is a run of one
// repeated token, the shape the Qwen-VL family produces. A model whose parser
// interleaves other tokens inside a range cannot have the span collapsed to
// its first token: the worker would expand a different prompt than render
// produced.
func checkUniformSpan(tokenIDs []uint32, span pipeline.PlaceholderRange) error {
	if span.Offset < 0 || span.Length < 1 || span.Offset > len(tokenIDs) || span.Length > len(tokenIDs)-span.Offset {
		return fmt.Errorf("placeholder (offset %d, length %d) exceeds %d token_ids",
			span.Offset, span.Length, len(tokenIDs))
	}
	for i := span.Offset + 1; i < span.Offset+span.Length; i++ {
		if tokenIDs[i] != tokenIDs[span.Offset] {
			return fmt.Errorf("placeholder (offset %d, length %d) is not a uniform run of one token, which mm_payload none requires",
				span.Offset, span.Length)
		}
	}
	return nil
}

// collapsePlaceholders shrinks every entry's placeholder span in tokenIDs to
// its first token. A generate request that carries content_parts takes an
// unexpanded prompt: the worker's multimodal processor expands each
// placeholder itself, so every span must pass checkUniformSpan. The returned
// spans are in prompt order, with offsets into the collapsed prompt.
func collapsePlaceholders(tokenIDs []uint32, entries []pipeline.MultimodalEntry) ([]uint32, []reqcommon.MMPlaceholderSpan, error) {
	spans := make([]reqcommon.MMPlaceholderSpan, len(entries))
	for i := range entries {
		entry := &entries[i]
		spans[i] = reqcommon.MMPlaceholderSpan{
			CollapsedOffset: entry.Placeholder.Offset, // in tokenIDs until the loop below
			ExpandedLength:  entry.Placeholder.Length,
			Modality:        entry.Modality,
			Hash:            entry.Hash,
		}
	}
	slices.SortFunc(spans, func(a, b reqcommon.MMPlaceholderSpan) int { return a.CollapsedOffset - b.CollapsedOffset })
	collapsed := make([]uint32, 0, len(tokenIDs))
	pos := 0
	for i := range spans {
		r := pipeline.PlaceholderRange{Offset: spans[i].CollapsedOffset, Length: spans[i].ExpandedLength}
		if r.Offset < pos {
			return nil, nil, fmt.Errorf("placeholder (offset %d, length %d) overlaps another placeholder",
				r.Offset, r.Length)
		}
		if err := checkUniformSpan(tokenIDs, r); err != nil {
			return nil, nil, err
		}
		collapsed = append(collapsed, tokenIDs[pos:r.Offset]...)
		spans[i].CollapsedOffset = len(collapsed)
		collapsed = append(collapsed, tokenIDs[r.Offset])
		pos = r.Offset + r.Length
	}
	return append(collapsed, tokenIDs[pos:]...), spans, nil
}

// singleEntryKwargs builds a kwargs_data value for one entry: each encode
// fanout sub-request carries exactly one entry's kwargs under its modality key.
func singleEntryKwargs(modality reqcommon.Modality, kwargs string) map[reqcommon.Modality][]any {
	return map[reqcommon.Modality][]any{modality: {kwargsSentinel(kwargs)}}
}

// coerceParamsMap coerces a transfer-params value from an upstream response to a
// map: a non-object value is logged at debug and skipped (returns nil) rather
// than failing the request. A missing or null value is already nil; an empty map
// passes through so the connector's own no-metadata handling applies. label
// names the field for the debug log (e.g. "kv_transfer_params").
func coerceParamsMap(logger logr.Logger, v any, label string) map[string]any {
	switch m := v.(type) {
	case nil:
		return nil
	case map[string]any:
		return m
	default:
		logger.V(logutil.DEBUG).Info(label+" is not a JSON object; skipping",
			"type", fmt.Sprintf("%T", v))
		return nil
	}
}

// parseTokenIDs converts a JSON-unmarshalled []any of numeric elements to
// token IDs (see reqcommon.ParseTokenIDs). The returned error wraps
// pipeline.ErrBadRequest.
func parseTokenIDs(values []any) ([]uint32, error) {
	ids, err := reqcommon.ParseTokenIDs(values)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", err, pipeline.ErrBadRequest)
	}
	return ids, nil
}

// extractTokenIDs converts body["token_ids"] from a JSON-unmarshalled value to
// token IDs. Returns ErrBadRequest when the field is absent, not an array,
// empty, or contains an element that is not a uint32-range integer.
func extractTokenIDs(raw any) ([]uint32, error) {
	if raw == nil {
		return nil, fmt.Errorf("token_ids is required: %w", pipeline.ErrBadRequest)
	}
	arr, ok := raw.([]any)
	if !ok {
		return nil, fmt.Errorf("token_ids must be an array, got %T: %w", raw, pipeline.ErrBadRequest)
	}
	if len(arr) == 0 {
		return nil, fmt.Errorf("token_ids must not be empty: %w", pipeline.ErrBadRequest)
	}
	return parseTokenIDs(arr)
}

// mmModalityArray reads features[field][modality] as a JSON array. present is
// false when field or its per-modality entry is absent or null, a valid "no
// such modality" state rather than an error. A present value of the wrong type
// is ErrBadRequest, so a malformed request fails loudly instead of reading as
// absent.
func mmModalityArray(features map[string]any, field string, modality reqcommon.Modality) (arr []any, present bool, err error) {
	rawField, ok := features[field]
	if !ok || rawField == nil {
		return nil, false, nil
	}
	m, ok := rawField.(map[string]any)
	if !ok {
		return nil, false, fmt.Errorf("%s must be an object: %w", field, pipeline.ErrBadRequest)
	}
	// The client's features map is keyed by plain JSON strings: this is the
	// boundary between the typed vocabulary and the keys a request arrived with.
	raw, ok := m[string(modality)]
	if !ok || raw == nil {
		return nil, false, nil
	}
	arr, ok = raw.([]any)
	if !ok {
		return nil, false, fmt.Errorf("%s[%s] must be an array: %w", field, modality, pipeline.ErrBadRequest)
	}
	return arr, true, nil
}

// modalitiesInFeatures returns the modality keys present in features[field],
// sorted so entry ordering stays deterministic across map iteration.
// (nil, nil) when absent or an empty object, ErrBadRequest when present but not
// an object.
//
// A key here is whatever the client sent, so this is where the vocabulary opens
// up: a token-in request may name a modality reqcommon declares no constant for,
// and the pipeline carries it through. The one rejection is the empty key, which
// would become an untagged MultimodalEntry (see validateEntryModalities),
// whatever value it carries -- null means "modality absent" only for a named key.
func modalitiesInFeatures(features map[string]any, field string) ([]reqcommon.Modality, error) {
	raw, ok := features[field]
	if !ok || raw == nil {
		return nil, nil
	}
	m, ok := raw.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%s must be an object: %w", field, pipeline.ErrBadRequest)
	}
	var out []reqcommon.Modality
	for k, v := range m {
		// Before the null skip below, so the key is judged on its own: both
		// {"": null} and {"": []} are rejected.
		if k == "" {
			return nil, fmt.Errorf("%s has an empty modality key: %w", field, pipeline.ErrBadRequest)
		}
		if v == nil {
			continue
		}
		out = append(out, reqcommon.Modality(k))
	}
	slices.Sort(out)
	return out, nil
}

// CheckModalitiesHashed reports an error when mm_placeholders or kwargs_data
// carries a modality hashed does not name. Only modalities mm_hashes names
// become entries, so skipping the extra key would drop the item from the
// prefill and decode bodies while its placeholder tokens stay in token_ids,
// leaving the engine placeholders with nothing behind them.
func CheckModalitiesHashed(features map[string]any, hashed []reqcommon.Modality) error {
	known := make(map[reqcommon.Modality]struct{}, len(hashed))
	for _, mod := range hashed {
		known[mod] = struct{}{}
	}
	for _, field := range []string{"mm_placeholders", "kwargs_data"} {
		mods, err := modalitiesInFeatures(features, field)
		if err != nil {
			return err
		}
		for _, mod := range mods {
			if _, ok := known[mod]; !ok {
				return fmt.Errorf("%s[%s] has no matching mm_hashes[%s]: %w",
					field, mod, mod, pipeline.ErrBadRequest)
			}
		}
	}
	return nil
}

// extractMultimodalEntries builds []pipeline.MultimodalEntry from the parallel
// slices in a generate-format features map. Each modality key under mm_hashes
// produces a run of entries, modalities visited in sorted order. Returns nil for
// a text-only request.
//
// mm_hashes names the modality set, so a modality only the other fields carry is
// ErrBadRequest (see CheckModalitiesHashed). Per modality, mm_hashes and
// mm_placeholders are required and of equal length; kwargs_data is optional, and
// an absent field or null item means "resolve from the encoder cache by hash".
// A wrong type, length mismatch, or unexpected element is ErrBadRequest.
func extractMultimodalEntries(features map[string]any) ([]pipeline.MultimodalEntry, error) {
	if features == nil {
		return nil, nil
	}
	modalities, err := modalitiesInFeatures(features, "mm_hashes")
	if err != nil {
		return nil, err
	}
	if err := CheckModalitiesHashed(features, modalities); err != nil {
		return nil, err
	}
	if len(modalities) == 0 {
		return nil, nil
	}

	var entries []pipeline.MultimodalEntry
	for _, mod := range modalities {
		rawHashes, _, err := mmModalityArray(features, "mm_hashes", mod)
		if err != nil {
			return nil, err
		}

		rawPlaceholders, present, err := mmModalityArray(features, "mm_placeholders", mod)
		if err != nil {
			return nil, err
		}

		rawKwargs, hasKwargs, err := mmModalityArray(features, "kwargs_data", mod)
		if err != nil {
			return nil, err
		}

		n := len(rawHashes)
		if !present && n > 0 {
			return nil, fmt.Errorf("mm_placeholders[%s] is required when mm_hashes[%s] is set: %w",
				mod, mod, pipeline.ErrBadRequest)
		}
		if len(rawPlaceholders) != n {
			return nil, fmt.Errorf("features length mismatch for %s: mm_hashes has %d, mm_placeholders has %d: %w",
				mod, n, len(rawPlaceholders), pipeline.ErrBadRequest)
		}
		// When present, kwargs_data is parallel to mm_hashes: full length with
		// nulls for cached items, never shortened. Metadata-only (cache-hit)
		// requests omit the field entirely.
		if hasKwargs && len(rawKwargs) != n {
			return nil, fmt.Errorf("features length mismatch for %s: mm_hashes has %d, kwargs_data has %d: %w",
				mod, n, len(rawKwargs), pipeline.ErrBadRequest)
		}

		for i := 0; i < n; i++ {
			hash, ok := rawHashes[i].(string)
			if !ok {
				return nil, fmt.Errorf("mm_hashes[%s][%d] must be a string: %w", mod, i, pipeline.ErrBadRequest)
			}

			pMap, ok := rawPlaceholders[i].(map[string]any)
			if !ok {
				return nil, fmt.Errorf("mm_placeholders[%s][%d] must be an object: %w", mod, i, pipeline.ErrBadRequest)
			}
			// vLLM accepts negatives here; the coordinator does not, so a bad
			// span fails as a 400 at parse time instead of resurfacing as a
			// span error in encode. Do not relax this to a plain int parse.
			offset, err := reqcommon.NonNegativeInt(pMap["offset"])
			if err != nil {
				return nil, fmt.Errorf("mm_placeholders[%s][%d].offset: %v: %w", mod, i, err, pipeline.ErrBadRequest)
			}
			length, err := reqcommon.NonNegativeInt(pMap["length"])
			if err != nil {
				return nil, fmt.Errorf("mm_placeholders[%s][%d].length: %v: %w", mod, i, err, pipeline.ErrBadRequest)
			}

			isEmbed, err := reqcommon.PlaceholderIsEmbed(pMap["is_embed"], length)
			if err != nil {
				return nil, fmt.Errorf("mm_placeholders[%s][%d].is_embed: %v: %w", mod, i, err, pipeline.ErrBadRequest)
			}

			// Empty KwargsData is the "resolve from cache" sentinel: either the
			// whole kwargs_data field is absent or this item is null.
			var kwarg string
			if hasKwargs {
				switch k := rawKwargs[i].(type) {
				case string:
					kwarg = k
				case nil:
				default:
					return nil, fmt.Errorf("kwargs_data[%s][%d] must be a string or null: %w", mod, i, pipeline.ErrBadRequest)
				}
			}

			entries = append(entries, pipeline.MultimodalEntry{
				Modality:   mod,
				Hash:       hash,
				KwargsData: kwarg,
				Placeholder: pipeline.PlaceholderRange{
					Offset:  offset,
					Length:  length,
					IsEmbed: isEmbed,
				},
			})
		}
	}
	return entries, nil
}

// placeholderWire is the JSON form of a placeholder sent to a worker at the
// given offset. is_embed is sent only when set: vLLM reads its absence as
// "every position", so an unmasked span serializes as offset and length only.
func placeholderWire(offset int, p pipeline.PlaceholderRange) map[string]any {
	m := map[string]any{"offset": offset, "length": p.Length}
	if p.IsEmbed != nil {
		m["is_embed"] = p.IsEmbed
	}
	return m
}

// validatePlaceholderBounds checks that every placeholder span [offset,
// offset+length) lies within a prompt of tokenCount tokens. It guards the
// generate path, where the client supplies placeholder geometry directly and a
// bad span is a bad request: without it the same mistake surfaces later as a
// span error in encode or prefill. vLLM declares offset/length as plain
// unbounded ints on the generate endpoint and does not enforce this, so the
// coordinator does. offset and length are already guaranteed non-negative by
// extractMultimodalEntries.
func validatePlaceholderBounds(entries []pipeline.MultimodalEntry, tokenCount int) error {
	for i, e := range entries {
		off := e.Placeholder.Offset
		length := e.Placeholder.Length
		if off >= tokenCount {
			return fmt.Errorf("mm_placeholders[%d].offset %d out of range for %d token_ids: %w",
				i, off, tokenCount, pipeline.ErrBadRequest)
		}
		// off < tokenCount, so tokenCount-off is positive and cannot overflow.
		if length > tokenCount-off {
			return fmt.Errorf("mm_placeholders[%d] span (offset %d + length %d) exceeds %d token_ids: %w",
				i, off, length, tokenCount, pipeline.ErrBadRequest)
		}
	}
	return nil
}

// sendsPromptTokenIDs reports whether a prefill or decode body for apiType
// carries the rendered IDs in kv_transfer_params.prompt_token_ids. Multimodal
// and echo requests are excluded: vLLM renders messages for them and ignores
// the IDs. Chat requests with return_prompt_text are excluded because vLLM
// reuses the IDs without the prompt text and returns prompt_text as null.
func sendsPromptTokenIDs(enabled bool, reqCtx *pipeline.RequestContext, apiType reqcommon.APIType) bool {
	switch apiType {
	case reqcommon.APITypeChatCompletions, reqcommon.APITypeResponses, reqcommon.APITypeMessages:
		return enabled && len(reqCtx.TokenIDs) > 0 && len(reqCtx.MultimodalEntries) == 0 &&
			!boolField(reqCtx.Body, reqcommon.FieldEcho) &&
			(apiType != reqcommon.APITypeChatCompletions || !boolField(reqCtx.Body, reqcommon.FieldReturnPromptText))
	default:
		return false
	}
}

// forwardsCompletionsTokenIDs reports whether a /v1/completions step may
// replace prompt with reqCtx.TokenIDs. Echo and suffix requests keep the client
// prompt because the engine needs its text to echo or fill in the middle.
func forwardsCompletionsTokenIDs(reqCtx *pipeline.RequestContext) bool {
	if len(reqCtx.TokenIDs) == 0 {
		return false
	}
	if reqcommon.BoolFieldEnabled(reqCtx.Body, reqcommon.FieldEcho) {
		return false
	}
	if _, set := reqcommon.FieldValue(reqCtx.Body, reqcommon.FieldSuffix); set {
		return false
	}
	return true
}
