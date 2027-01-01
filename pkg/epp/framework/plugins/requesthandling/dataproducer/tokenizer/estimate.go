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

package tokenizer

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/cespare/xxhash/v2"
	tokenizerTypes "github.com/llm-d/llm-d-router/pkg/kvcache/tokenization/types"
	"sigs.k8s.io/controller-runtime/pkg/log"

	logutil "github.com/llm-d/llm-d-router/pkg/common/observability/logging"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
)

// Content-block types read by the estimate backend.
const (
	blockTypeImageURL = "image_url"
	blockTypeThinking = "thinking"
	blockTypeToolUse  = "tool_use"
)

const (
	// Per-request billing hashes must not defeat prefix caching.
	anthropicBillingHeaderPrefix = "x-anthropic-billing-header"
)

func anthropicSystemText(ac fwkrequest.AnthropicContent) string {
	text, _ := anthropicSystemTextChecked(ac)
	return text
}

func anthropicSystemTextChecked(ac fwkrequest.AnthropicContent) (string, bool) {
	if ac.Raw != "" {
		return ac.Raw, true
	}
	var sb strings.Builder
	textOnly := true
	for _, block := range ac.Structured {
		if block.Type != reqcommon.PartTypeText {
			textOnly = false
			continue
		}
		if block.Text != "" && !strings.HasPrefix(block.Text, anthropicBillingHeaderPrefix) {
			sb.WriteString(block.Text)
		}
	}
	return sb.String(), textOnly
}

func appendImageBlock(blocks []tokenizerTypes.ContentBlock, src *fwkrequest.AnthropicImageSource) []tokenizerTypes.ContentBlock {
	if url := anthropicImageToURL(src); url != "" {
		blocks = append(blocks, tokenizerTypes.ContentBlock{
			Type:     blockTypeImageURL,
			ImageURL: tokenizerTypes.ImageBlock{URL: url},
		})
	}
	return blocks
}

func anthropicToolResultContent(b fwkrequest.AnthropicContentBlock) (string, []tokenizerTypes.ContentBlock) {
	text, imageBlocks, _ := anthropicToolResultContentChecked(b)
	return text, imageBlocks
}

func anthropicToolResultContentChecked(b fwkrequest.AnthropicContentBlock) (string, []tokenizerTypes.ContentBlock, bool) {
	trimmed := bytes.TrimSpace(b.Content)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return "", nil, true
	}
	var content fwkrequest.AnthropicContent
	if err := json.Unmarshal(trimmed, &content); err != nil {
		return "", nil, false
	}
	if content.Raw != "" {
		return content.Raw, nil, true
	}
	var parts []string
	var imageBlocks []tokenizerTypes.ContentBlock
	textOnly := true
	for _, item := range content.Structured {
		switch item.Type {
		case reqcommon.PartTypeText:
			parts = append(parts, item.Text)
		case reqcommon.BlockTypeImage:
			textOnly = false
			imageBlocks = appendImageBlock(imageBlocks, item.ImageSource())
		default:
			textOnly = false
		}
	}
	return strings.Join(parts, "\n"), imageBlocks, textOnly
}

func anthropicImageToURL(src *fwkrequest.AnthropicImageSource) string {
	if src == nil {
		return ""
	}
	return reqcommon.AnthropicImageURL(src.Type, src.URL, src.Data, src.MediaType)
}

// estimateBackend packs request bytes into pseudo-tokens with no real tokenizer.
// The IDs suit content-locality hashing only; they never match engine KV blocks,
// so pairing this backend with the engine-correlated scorer yields misses, not bad routes.
type estimateBackend struct {
	img imageEstimator
	vid videoEstimator
	aud audioEstimator
	// maxMMTokens bounds the multimodal placeholders of one request. Zero means
	// defaultMaxMultimodalTokens.
	maxMMTokens int
	// calibrator is non-nil when estimate.calibratePromptTokens is enabled.
	calibrator *promptScaleCalibrator
	// mmSalt is per request: produce sets it on its own copy of the backend.
	mmSalt string
}

// effectiveMaxMMTokens returns the configured multimodal placeholder budget, or
// the default when the backend is unconfigured.
func (b estimateBackend) effectiveMaxMMTokens() int {
	if b.maxMMTokens > 0 {
		return b.maxMMTokens
	}
	return defaultMaxMultimodalTokens
}

// newPacker returns a packer carrying the request's multimodal placeholder budget.
func (b estimateBackend) newPacker() tokenPacker {
	return tokenPacker{mmBudget: b.effectiveMaxMMTokens(), mmSalt: b.mmSalt}
}

// parseMMMetadataHeaders reads the x-llm-d-* request headers into an mmMetadata.
// Video and audio are populated from headers; image parsing follows the same
// pattern when its headers are added.
func parseMMMetadataHeaders(headers map[string]string) mmMetadata {
	return mmMetadata{
		video: parseVideoMetadataHeaders(headers),
		audio: parseAudioMetadataHeaders(headers),
	}
}

// mmMetadataCtxKey keys the request-scoped mmMetadata on the context, carrying it
// from Plugin.Produce (which holds request.Headers) to the estimate backend
// without widening the shared tokenInputProducer.produce signature.
type mmMetadataCtxKey struct{}

// withMMMetadata returns ctx carrying meta.
func withMMMetadata(ctx context.Context, meta mmMetadata) context.Context {
	return context.WithValue(ctx, mmMetadataCtxKey{}, meta)
}

// mmMetadataFromContext returns the mmMetadata on ctx, or the zero value.
func mmMetadataFromContext(ctx context.Context) mmMetadata {
	meta, _ := ctx.Value(mmMetadataCtxKey{}).(mmMetadata)
	return meta
}

// finitePositive reports whether v is a usable positive header value. NaN and
// the infinities parse without error but carry no duration or rate, so a header
// holding one is treated as malformed.
func finitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

// parseVideoMetadataHeaders reads the x-llm-d-video- request headers into a
// videoMetadata, using metadata.GetLowerCaseHeaderValue so aliases resolve the
// same way as the SLO headers. Missing or malformed values leave their field zero
// so the estimator falls back per field to config and then defaults.
func parseVideoMetadataHeaders(headers map[string]string) videoMetadata {
	var meta videoMetadata
	if s, ok := metadata.GetLowerCaseHeaderValue(headers, metadata.VideoFPSHeaderKey); ok {
		if v, err := strconv.ParseFloat(s, 64); err == nil && finitePositive(v) {
			meta.fps = v
		}
	}
	if s, ok := metadata.GetLowerCaseHeaderValue(headers, metadata.VideoDurationHeaderKey); ok {
		if v, err := strconv.ParseFloat(s, 64); err == nil && finitePositive(v) {
			meta.duration = v
		}
	}
	if s, ok := metadata.GetLowerCaseHeaderValue(headers, metadata.VideoResolutionHeaderKey); ok {
		w, h := fwkrequest.ParseResolution(s)
		if w > int64(math.MaxInt) || h > int64(math.MaxInt) {
			return meta
		}
		meta.width, meta.height = int(w), int(h)
	}
	return meta
}

// parseAudioMetadataHeaders reads the x-llm-d-audio- request headers into an
// audioMetadata, using metadata.GetLowerCaseHeaderValue so aliases resolve the
// same way as the SLO headers. Missing or malformed values leave their field zero
// so the estimator falls back per field to config and then defaults.
func parseAudioMetadataHeaders(headers map[string]string) audioMetadata {
	var meta audioMetadata
	if s, ok := metadata.GetLowerCaseHeaderValue(headers, metadata.AudioDurationHeaderKey); ok {
		if v, err := strconv.ParseFloat(s, 64); err == nil && finitePositive(v) {
			meta.duration = v
		}
	}
	if s, ok := metadata.GetLowerCaseHeaderValue(headers, metadata.AudioBytesPerSecondHeaderKey); ok {
		if v, err := strconv.Atoi(s); err == nil && v > 0 {
			meta.bytesPerSecond = v
		}
	}
	return meta
}

func (b estimateBackend) produce(ctx context.Context, body *fwkrequest.InferenceRequestBody) (*fwkrequest.TokenizedRequest, error) {
	// vLLM's /v1/messages does not accept the preprocessing kwargs.
	if body.Messages == nil {
		b.mmSalt = mmKwargsSalt(body.Payload)
	}

	tp, err := b.estimate(ctx, body)
	if err != nil || !hasTruncatePromptTokens(body) {
		return tp, err
	}
	// vLLM truncates the prompt when truncate_prompt_tokens is set, and only a
	// render yields the tokens it keeps, so drop the estimated tokens. The
	// multimodal features and prompt boundaries are kept so consumers still see
	// the media items of each prompt.
	if !hasMultiModalFeatures(tp) {
		return nil, errUnsupportedBody
	}
	for i := range tp.Prompts {
		tp.Prompts[i].TokenIDs = nil
	}
	return tp, nil
}

func (b estimateBackend) estimate(ctx context.Context, body *fwkrequest.InferenceRequestBody) (*fwkrequest.TokenizedRequest, error) {
	// Pre-tokenized inputs are already real tokens; pass them through unchanged
	// rather than byte-estimating. Token-ID inputs are valid for generate,
	// /v1/completions, and /v1/embeddings.
	switch {
	case body.Generate != nil && len(body.Generate.TokenIDs) > 0:
		return &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
			TokenIDs:           body.Generate.TokenIDs,
			MultiModalFeatures: convertMMFeaturesToUpstream(body.Generate.Features),
		}}}, nil
	case body.Completions != nil && len(body.Completions.Prompt.TokenIDs) > 0:
		return fwkrequest.NewTokenizedRequest(body.Completions.Prompt.TokenIDs), nil
	case body.Embeddings != nil && len(body.Embeddings.Input.TokenIDs) > 0:
		return fwkrequest.NewTokenizedRequest(body.Embeddings.Input.TokenIDs), nil
	}

	// Chat and Anthropic messages fold multimodal placeholders into the stream
	// and report them as features.
	if body.ChatCompletions != nil {
		p := b.newPacker()
		features := b.chatCompletions(&p, body.ChatCompletions, mmMetadataFromContext(ctx))
		tp := promptTokens(p.Finish(), features)
		if b.calibrator != nil && !p.nonCalibratable && !body.HasMedia && !hasTruncatePromptTokens(body) {
			b.stampPromptScale(tp)
		}
		return tp, nil
	}
	if body.Embeddings != nil && len(body.Embeddings.Messages) > 0 {
		return b.embeddingsMessagesPrompts(body.Embeddings.Messages, mmMetadataFromContext(ctx)), nil
	}
	if body.Messages != nil {
		p := b.newPacker()
		features := b.messages(&p, body.Messages)
		tokens := p.Finish()
		log.FromContext(ctx).V(logutil.DEBUG).Info("Anthropic messages prefix-cache estimation",
			"messageCount", len(body.Messages.Messages()),
			"tokenCount", len(tokens),
			"mmFeatureCount", len(features),
			"mmFeatures", features,
		)
		tp := promptTokens(tokens, features)
		if b.calibrator != nil && !p.nonCalibratable && !body.HasMedia && !hasTruncatePromptTokens(body) {
			b.stampPromptScale(tp)
		}
		return tp, nil
	}
	if body.Responses != nil {
		p := b.newPacker()
		features := b.responses(&p, body.Responses)
		tp := promptTokens(p.Finish(), features)
		if b.calibrator != nil && !p.nonCalibratable && !body.HasMedia && !hasTruncatePromptTokens(body) && !hasResponsesTruncation(body) {
			b.stampPromptScale(tp)
		}
		return tp, nil
	}
	if body.Images != nil {
		p := b.newPacker()
		features := b.images(&p, body.Images)
		return promptTokens(p.Finish(), features), nil
	}
	if body.Transcriptions != nil {
		p := b.newPacker()
		features := b.transcriptions(&p, body.Transcriptions, mmMetadataFromContext(ctx))
		return promptTokens(p.Finish(), features), nil
	}

	if body.Completions != nil && len(body.Completions.Prompt.Strings) > 1 {
		return estimateMultiStringCompletions(body.Completions)
	}

	// Conversations is a JSON structure rather than one prompt string, so it is
	// packed as JSON. It is the only such body.
	if body.Conversations != nil {
		p := b.newPacker()
		payload, _ := body.Payload.(fwkrequest.PayloadMap)
		raw, _ := payload["items"].(json.RawMessage)
		p.Grow(len(raw))
		if !p.writeCompactJSONObjects(raw, "type", "role", "content") {
			items, err := json.Marshal(body.Conversations.Items)
			if err != nil {
				return nil, err
			}
			p.WriteBytes(items)
		}
		return promptTokens(p.Finish(), nil), nil
	}

	if text, ok := estimateText(body); ok {
		tp := promptTokens(PackString(text), nil)
		if b.calibrator != nil && isCalibratableTextBody(body) {
			b.stampPromptScale(tp)
		}
		return tp, nil
	}
	return nil, errUnsupportedBody
}

func (b estimateBackend) stampPromptScale(tp *fwkrequest.TokenizedRequest) {
	if len(tp.Prompts) == 1 && len(tp.Prompts[0].TokenIDs) > 0 && len(tp.Prompts[0].MultiModalFeatures) == 0 {
		tp.PromptTokenScale = b.calibrator.scale()
	}
}

// isCalibratableTextBody reports whether a single-string body estimated via
// estimateText is a plain text LLM prompt whose response prompt token usage is
// directly comparable to the byte-packed pseudo-token count.
func isCalibratableTextBody(body *fwkrequest.InferenceRequestBody) bool {
	if body.HasMedia || hasTruncatePromptTokens(body) {
		return false
	}
	switch {
	case body.Completions != nil:
		// Defense-in-depth for callers that bypass Plugin.Produce's early HasPromptEmbeds skip.
		if body.Completions.HasPromptEmbeds {
			return false
		}
		if payload, ok := body.Payload.(fwkrequest.PayloadMap); ok && hasNonNullPayloadField(payload, reqcommon.FieldPromptEmbeds) {
			return false
		}
		return true
	case body.Generate != nil && body.Generate.Text != "":
		if body.Generate.Features != nil &&
			(len(body.Generate.Features.MMHashes) > 0 || len(body.Generate.Features.MMPlaceholders) > 0) {
			return false
		}
		if payload, ok := body.Payload.(fwkrequest.PayloadMap); ok {
			if hasNonNullPayloadField(payload, "input_embeds") ||
				hasNonNullPayloadField(payload, "image_data") ||
				hasNonNullPayloadField(payload, "video_data") ||
				hasNonNullPayloadField(payload, "audio_data") {
				return false
			}
		}
		return true
	default:
		return false
	}
}

// hasNonNullPayloadField reports whether payload[key] is present and non-nil,
// treating json.RawMessage values of null, empty string, or empty array ([] / [ ])
// as absent.
func hasNonNullPayloadField(payload fwkrequest.PayloadMap, key string) bool {
	v, ok := payload[key]
	if !ok || v == nil {
		return false
	}
	if raw, ok := v.(json.RawMessage); ok {
		trimmed := bytes.TrimSpace(raw)
		if len(trimmed) >= 2 && trimmed[0] == '[' && trimmed[len(trimmed)-1] == ']' {
			return len(bytes.TrimSpace(trimmed[1:len(trimmed)-1])) > 0
		}
		return len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) && !bytes.Equal(trimmed, []byte(`""`))
	}
	return true
}

// hasResponsesTruncation reports whether a Responses PayloadMap sets
// "truncation" to any value other than "disabled" (including explicit null,
// matching vLLM's Responses truncation rule).
func hasResponsesTruncation(body *fwkrequest.InferenceRequestBody) bool {
	payload, ok := body.Payload.(fwkrequest.PayloadMap)
	if !ok {
		return false
	}
	val, present := payload["truncation"]
	if !present {
		return false
	}
	if raw, isRaw := val.(json.RawMessage); isRaw {
		return !bytes.Equal(bytes.TrimSpace(raw), []byte(`"disabled"`))
	}
	s, ok := val.(string)
	return !ok || s != "disabled"
}

// promptTokens wraps one prompt's tokens and multimodal features, the shape
// every protocol path of produce returns.
func promptTokens(tokens []uint32, features []fwkrequest.MultiModalFeature) *fwkrequest.TokenizedRequest {
	return &fwkrequest.TokenizedRequest{Prompts: []fwkrequest.PromptTokens{{
		TokenIDs:           tokens,
		MultiModalFeatures: features,
	}}}
}

func estimateMultiStringCompletions(req *fwkrequest.CompletionsRequest) (*fwkrequest.TokenizedRequest, error) {
	prompts := make([]fwkrequest.PromptTokens, 0, len(req.Prompt.Strings))
	for _, s := range req.Prompt.Strings {
		prompts = append(prompts, fwkrequest.PromptTokens{TokenIDs: PackString(s)})
	}
	return &fwkrequest.TokenizedRequest{Prompts: prompts}, nil
}

// mmKwargsSalt identifies the request fields that change how the engine
// preprocesses media. It is empty when the request sets neither.
func mmKwargsSalt(payload fwkrequest.RequestPayload) string {
	fields, ok := payload.(fwkrequest.PayloadMap)
	if !ok {
		return ""
	}
	var salt strings.Builder
	for _, name := range []string{reqcommon.FieldMMProcessorKwargs, reqcommon.FieldMediaIOKwargs} {
		value, ok := fields[name]
		if !ok {
			continue
		}
		// Decoding and re-encoding sorts keys and drops spacing.
		raw, err := json.Marshal(value)
		if err != nil {
			continue
		}
		var kwargs map[string]any
		if json.Unmarshal(raw, &kwargs) != nil || len(kwargs) == 0 {
			continue
		}
		if canonical, err := json.Marshal(kwargs); err == nil {
			salt.WriteString(name)
			salt.Write(canonical)
		}
	}
	return salt.String()
}

// estimateText returns the prompt text of a body whose whole input is one
// string, so it can be packed without a []byte round trip.
func estimateText(body *fwkrequest.InferenceRequestBody) (string, bool) {
	switch {
	case body.Completions != nil:
		return body.Completions.Prompt.PlainText(), true
	case body.Embeddings != nil:
		return body.Embeddings.Input.PlainText(), true
	case body.Generate != nil && body.Generate.Text != "":
		return body.Generate.Text, true
	case body.AudioGenerate != nil:
		return audioGenerateText(body.AudioGenerate), true
	case body.TextToSpeech != nil:
		return ttsText(body.TextToSpeech), true
	default:
		return "", false
	}
}

// imageGenerationText joins an images-generations/edits request's prompt with
// its negative prompt: both are encoded through the same text path for
// classifier-free guidance, so both carry real input cost. A blank negative
// prompt is treated as absent, matching how diffusion pipelines skip
// classifier-free guidance entirely when it carries no text.
func imageGenerationText(r *fwkrequest.ImagesGenerationsRequest) string {
	if strings.TrimSpace(r.NegativePrompt) == "" {
		return r.Prompt
	}
	return r.Prompt + "\n" + r.NegativePrompt
}

// images writes an images request's conditioning text and, for each of an
// edits request's uploaded images, its placeholder tokens into the stream with
// an image feature, mirroring the chat multimodal representation so downstream
// consumers treat both alike. A request without an image part (generations)
// carries the text alone.
func (b estimateBackend) images(p *tokenPacker, images *fwkrequest.ImagesGenerationsRequest) []fwkrequest.MultiModalFeature {
	p.WriteString(imageGenerationText(images))
	var features []fwkrequest.MultiModalFeature
	for _, img := range images.InputImages {
		if img.SizeBytes == 0 {
			continue
		}
		features = appendMMAssetHash(p, features, reqcommon.ModalityImage, img.Hash,
			b.img.placeholderCountFromHead(img.Head))
	}
	return features
}

// audioGenerateText joins an audio-generate request's prompt with its
// negative prompt: both are encoded through the same text path for
// classifier-free guidance, so both carry real input cost. A blank negative
// prompt is treated as absent, matching how diffusion pipelines skip
// classifier-free guidance entirely when it carries no text.
func audioGenerateText(r *fwkrequest.AudioGenerateRequest) string {
	if strings.TrimSpace(r.NegativePrompt) == "" {
		return r.Input
	}
	return r.Input + "\n" + r.NegativePrompt
}

// ttsText joins a text-to-speech request's spoken text with its style
// instructions and, for voice cloning, the reference-audio transcript: vLLM
// Omni tokenizes all three as real engine prefill, not just metadata.
func ttsText(r *fwkrequest.TextToSpeechRequest) string {
	text := r.Input
	if strings.TrimSpace(r.Instructions) != "" {
		text += "\n" + r.Instructions
	}
	if strings.TrimSpace(r.RefText) != "" {
		text += "\n" + r.RefText
	}
	return text
}

// transcriptions writes a transcription request's conditioning text and its
// uploaded audio into the stream as pseudo-tokens with one audio feature,
// mirroring the chat multimodal representation so downstream consumers treat
// both alike.
func (b estimateBackend) transcriptions(p *tokenPacker, tr *fwkrequest.TranscriptionRequest, meta mmMetadata) []fwkrequest.MultiModalFeature {
	p.WriteString(tr.Prompt)
	if strings.TrimSpace(tr.Hotwords) != "" {
		p.WriteString("\n")
		p.WriteString(tr.Hotwords)
	}
	return appendMMAssetHash(p, nil, reqcommon.ModalityAudio, tr.Audio.Hash,
		b.aud.placeholderCountUploaded(tr.Audio.Head, tr.Audio.SizeBytes, meta.audio))
}

// chatCompletions flattens roles + text into pseudo-tokens, folding multimodal
// assets in on aligned boundaries. Each asset occupies N placeholder
// pseudo-tokens (its content hash repeated N times) so it carries weight in the
// stream, and is reported as a MultiModalFeature with its token offset and span.
// The text bytes are summed first so a text-only stream is one allocation:
// grown per write instead, a 40-message conversation reallocates 14 times and
// each step copies the tokens already written. Multimodal placeholders (and
// tool calls that expand when escaped) grow the packer when they are written.
func (b estimateBackend) chatCompletions(p *tokenPacker, chat *fwkrequest.ChatCompletionsRequest, meta mmMetadata) []fwkrequest.MultiModalFeature {
	if len(chat.Documents) > 0 {
		p.nonCalibratable = true
	}
	p.Grow(rawToolsUpperBound(chat.Tools) + chatTextBytes(chat.Messages()))
	if len(chat.Tools) > 0 && !p.writeCompactJSONArray(chat.Tools) {
		p.nonCalibratable = true
	}
	return b.appendChatMessages(p, nil, chat.Messages(), meta)
}

// chatTextBytes sums the plain-text bytes appendChatMessages writes, plus each
// raw tool call length as an approximate size so it skips a second JSON scan.
// It never decodes media blocks or hashes placeholders. Multimodal assets and
// tool calls that expand under escaping grow the packer when written;
// plain-text requests without tool calls get an exact reservation.
func chatTextBytes(msgs []fwkrequest.Message) int {
	n := 0
	for _, msg := range msgs {
		n += len(msg.Role)
		if msg.Content.Raw != "" {
			n += len(msg.Content.Raw)
		} else {
			for _, block := range msg.Content.Structured {
				if block.Type == reqcommon.PartTypeText {
					n += len(block.Text)
				}
			}
		}
		for _, call := range msg.ToolCalls {
			n += len(call)
		}
	}
	return n
}

// appendChatMessages flattens messages into the stream.
func (b estimateBackend) appendChatMessages(p *tokenPacker, features []fwkrequest.MultiModalFeature, msgs []fwkrequest.Message, meta mmMetadata) []fwkrequest.MultiModalFeature {
	for _, msg := range msgs {
		features = b.appendChatMessage(p, features, msg, meta)
	}
	return features
}

// embeddingsMessagesPrompts estimates one prompt per embeddings conversation,
// since the engine embeds each conversation separately, while sharing the
// request-wide multimodal placeholder budget across the batch.
func (b estimateBackend) embeddingsMessagesPrompts(conversations fwkrequest.EmbeddingsMessages, meta mmMetadata) *fwkrequest.TokenizedRequest {
	prompts := make([]fwkrequest.PromptTokens, 0, len(conversations))
	mmUsed := 0
	for _, conversation := range conversations {
		p := b.newPacker()
		p.mmUsed = mmUsed
		p.Grow(chatTextBytes(conversation))
		features := b.appendChatMessages(&p, nil, conversation, meta)
		mmUsed = p.mmUsed
		prompts = append(prompts, fwkrequest.PromptTokens{TokenIDs: p.Finish(), MultiModalFeatures: features})
	}
	return &fwkrequest.TokenizedRequest{Prompts: prompts}
}

// appendChatMessage flattens a single chat-completions message into the token
// stream, recording multimodal placeholders on aligned boundaries. Assistant
// tool_calls follow the content, matching tool_use blocks in messages and
// function_call items in appendResponsesItem.
func (b estimateBackend) appendChatMessage(p *tokenPacker, features []fwkrequest.MultiModalFeature, msg fwkrequest.Message, meta mmMetadata) []fwkrequest.MultiModalFeature {
	if msg.ReasoningContent || msg.Reasoning {
		p.nonCalibratable = true
	}
	if msg.Role != "" {
		p.WriteString(msg.Role)
	}
	if msg.Content.Raw != "" {
		p.WriteString(msg.Content.Raw)
		appendChatToolCalls(p, msg.ToolCalls)
		return features
	}
	for _, block := range msg.Content.Structured {
		switch block.Type {
		case reqcommon.PartTypeText:
			p.WriteString(block.Text)
		case "image_url":
			features = appendMMAsset(p, features, reqcommon.ModalityImage, block.ImageURL.URL, b.img.placeholderCount(block.ImageURL.URL))
		case "video_url":
			features = appendMMAsset(p, features, reqcommon.ModalityVideo, block.VideoURL.URL, b.vid.placeholderCount(meta.video))
		case "audio_url":
			// A clip carried by URL has no payload to read a duration from.
			features = appendMMAsset(p, features, reqcommon.ModalityAudio, block.AudioURL.URL, b.aud.placeholderCount("", meta.audio))
		case "input_audio":
			data := block.InputAudio.Data + block.InputAudio.Format
			features = appendMMAsset(p, features, reqcommon.ModalityAudio, data, b.aud.placeholderCount(block.InputAudio.Data, meta.audio))
		default:
			p.nonCalibratable = true
		}
	}
	appendChatToolCalls(p, msg.ToolCalls)
	return features
}

// appendChatToolCalls writes an assistant message's tool_calls: the function
// name and its arguments. Arguments are a JSON string on the wire; an object is
// accepted too and contributes its compacted JSON encoding in input key order.
// A call whose function member is missing or not an object contributes nothing
// and marks p non-calibratable. A non-string name is skipped without disabling
// calibration. Arguments other than a string, object, or null mark p
// non-calibratable after writing any name; an object streams through
// writeCompactJSON, which like the raw Tools path keeps '<', '>', and '&'
// literal instead of the HTML escapes json.Marshal applies.
func appendChatToolCalls(p *tokenPacker, toolCalls []json.RawMessage) {
	for _, call := range toolCalls {
		nameRaw, argsRaw, ok := extractRawToolCallFunction(call)
		if !ok {
			p.nonCalibratable = true
			continue
		}
		if len(nameRaw) > 0 && nameRaw[0] == '"' {
			writeValidJSONString(p, nameRaw)
		}
		switch {
		case len(argsRaw) == 0 || bytes.Equal(argsRaw, []byte("null")):
		case argsRaw[0] == '"':
			writeValidJSONString(p, argsRaw)
		case argsRaw[0] == '{':
			// Streamed like the raw Tools path (#6153): compaction with no
			// re-validation and no copy, and literal HTML characters instead of
			// json.Marshal's \u003c-style escapes, so both tool paths write the
			// same prefix bytes for the same wire content.
			if !p.writeCompactJSON(argsRaw) {
				p.nonCalibratable = true
			}
		default:
			p.nonCalibratable = true
		}
	}
}

// extractRawToolCallFunction returns the raw name and arguments fields from a
// JSON tool-call object's function member, matching encoding/json last-key-wins
// behavior on duplicate keys.
func extractRawToolCallFunction(call json.RawMessage) (nameRaw, argsRaw json.RawMessage, ok bool) {
	var fnRaw json.RawMessage
	if valid, _ := reqcommon.VisitJSONObjectBytes(call, func(key []byte, raw json.RawMessage) error {
		if string(key) == "function" {
			fnRaw = raw
		}
		return nil
	}); !valid || len(fnRaw) == 0 {
		return nil, nil, false
	}
	if valid, _ := reqcommon.VisitJSONObjectBytes(fnRaw, func(key []byte, raw json.RawMessage) error {
		switch string(key) {
		case "name":
			nameRaw = raw
		case "arguments":
			argsRaw = raw
		}
		return nil
	}); !valid {
		return nil, nil, false
	}
	return nameRaw, argsRaw, true
}

// writeValidJSONString writes a validated quoted JSON string without allocating
// when it has no backslash escapes and holds valid UTF-8.
func writeValidJSONString(p *tokenPacker, quoted []byte) {
	inner := quoted[1 : len(quoted)-1]
	if bytes.IndexByte(inner, '\\') < 0 && utf8.Valid(inner) {
		p.WriteBytes(inner)
		return
	}
	p.WriteString(reqcommon.DecodeValidJSONString(quoted, false))
}

// messages flattens an Anthropic /v1/messages request into pseudo-tokens. Like
// chatCompletions, it sums the text bytes first so a text-only stream is one
// allocation.
func (b estimateBackend) messages(p *tokenPacker, req *fwkrequest.MessagesRequest) []fwkrequest.MultiModalFeature {
	sys, sysTextOnly := anthropicSystemTextChecked(req.System())
	if !sysTextOnly {
		p.nonCalibratable = true
	}
	p.Grow(len(req.RawTools()) + len(sys) + messagesTextBytes(req.Messages()))
	if !p.writeMessagesTools(req) {
		p.nonCalibratable = true
	}
	p.WriteString(sys)
	return b.appendMessages(p, nil, req.Messages())
}

// writeMessagesTools writes the tool definitions with the fields of
// AnthropicTool. The rest of a definition is no part of the prompt, such as a
// cache_control breakpoint.
func (p *tokenPacker) writeMessagesTools(req *fwkrequest.MessagesRequest) bool {
	if raw := req.RawTools(); raw != nil &&
		p.writeCompactJSONObjects(raw, "name", "description", "input_schema", "strict", "defer_loading") {
		return true
	}
	if len(req.Tools()) == 0 {
		return true
	}
	raw, err := json.Marshal(req.Tools())
	p.WriteBytes(raw)
	return err == nil
}

// messagesTextBytes sums the plain-text bytes appendMessages writes. Like
// chatTextBytes it reads only fields already decoded on the request, so it
// never repeats a tool_result json.Unmarshal or an image block's Source decode:
// those blocks' text is not counted here and grows the packer when written,
// and their placeholders are appended by AppendToken.
func messagesTextBytes(msgs []fwkrequest.AnthropicMessage) int {
	n := 0
	for _, msg := range msgs {
		n += len(msg.Role)
		if msg.Content.Raw != "" {
			n += len(msg.Content.Raw)
			continue
		}
		for _, block := range msg.Content.Structured {
			switch block.Type {
			case reqcommon.PartTypeText:
				n += len(block.Text)
			case blockTypeThinking:
				n += len(block.Thinking)
			case blockTypeToolUse:
				n += len(block.ID) + len(block.Name) + len(block.Input)
			}
		}
	}
	return n
}

// appendMessages flattens Anthropic messages into the stream.
func (b estimateBackend) appendMessages(p *tokenPacker, features []fwkrequest.MultiModalFeature, msgs []fwkrequest.AnthropicMessage) []fwkrequest.MultiModalFeature {
	for _, msg := range msgs {
		if msg.Role != "" {
			p.WriteString(msg.Role)
		}
		if msg.Content.Raw != "" {
			p.WriteString(msg.Content.Raw)
			continue
		}
		for _, block := range msg.Content.Structured {
			switch block.Type {
			case reqcommon.PartTypeText:
				p.WriteString(block.Text)
			case reqcommon.BlockTypeImage:
				p.nonCalibratable = true
				if content, count := b.img.placeholderForAnthropicImage(block.ImageSource()); content != "" {
					features = appendMMAsset(p, features, reqcommon.ModalityImage, content, count)
				}
			case blockTypeThinking:
				p.WriteString(block.Thinking)
			case blockTypeToolUse:
				p.WriteString(block.ID)
				p.WriteString(block.Name)
				p.WriteBytes(block.Input)
			case reqcommon.BlockTypeToolResult:
				text, imageBlocks, textOnly := anthropicToolResultContentChecked(block)
				if !textOnly {
					p.nonCalibratable = true
				}
				p.WriteString(text)
				for _, img := range imageBlocks {
					url := img.ImageURL.URL
					features = appendMMAsset(p, features, reqcommon.ModalityImage, url, b.img.placeholderCount(url))
				}
			default:
				p.nonCalibratable = true
			}
		}
	}
	return features
}

// responses flattens a /v1/responses request into pseudo-tokens, folding
// multimodal placeholders in on aligned boundaries. Tools and a string
// Instructions contribute their bytes ahead of Input, matching messages. Input
// is a string or an array of items (see appendResponsesItem for per-item
// coverage).
func (b estimateBackend) responses(p *tokenPacker, r *fwkrequest.ResponsesRequest) []fwkrequest.MultiModalFeature {
	if r.PreviousResponseID != "" || r.Conversation != nil {
		p.nonCalibratable = true
	}
	trimmed := bytes.TrimSpace(r.Tools)
	hasTools := len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null"))
	instructions := r.Instructions()
	sys, hasSys := instructions.(string)
	if instructions != nil && !hasSys {
		p.nonCalibratable = true
	}
	input := r.Input()
	grow := len(sys)
	if hasTools {
		grow += len(trimmed)
	}
	if inStr, ok := input.(string); ok {
		grow += len(inStr)
	}
	if grow > 0 {
		p.Grow(grow)
	}
	if hasTools && !p.writeCompactJSON(trimmed) {
		p.nonCalibratable = true
	}
	if sys != "" {
		p.WriteString(sys)
	}
	return b.appendResponsesInput(p, nil, input)
}

// appendResponsesInput flattens the Responses Input field: a plain string, or
// an array of items.
func (b estimateBackend) appendResponsesInput(p *tokenPacker, features []fwkrequest.MultiModalFeature, input any) []fwkrequest.MultiModalFeature {
	switch v := input.(type) {
	case string:
		p.WriteString(v)
	case []any:
		for _, item := range v {
			features = b.appendResponsesItem(p, features, item)
		}
	default:
		p.nonCalibratable = true
	}
	return features
}

// appendResponsesItem flattens one Input item. Plain messages contribute their
// role and content; agent messages count as user messages. function_call,
// function_call_output, and reasoning contribute their text fields, and tool
// outputs can also contribute images. Unknown item types contribute nothing
// and disable calibration.
func (b estimateBackend) appendResponsesItem(p *tokenPacker, features []fwkrequest.MultiModalFeature, item any) []fwkrequest.MultiModalFeature {
	m, ok := item.(map[string]any)
	if !ok {
		p.nonCalibratable = true
		return features
	}
	t, typeOK := m["type"].(string)
	if m["type"] != nil && !typeOK {
		p.nonCalibratable = true
	}
	switch t {
	case "", reqcommon.ResponsesItemTypeMessage:
		if role, ok := m["role"].(string); ok {
			p.WriteString(role)
		}
		return b.appendResponsesContent(p, features, m["content"])
	case "agent_message":
		return b.appendResponsesAgentMessage(p, features, m["content"])
	case responsesItemTypeFunctionCall:
		if name, ok := m["name"].(string); ok {
			p.WriteString(name)
		}
		if rawArgs, exists := m["arguments"]; exists && rawArgs != nil {
			if args, ok := rawArgs.(string); ok {
				p.WriteString(args)
			} else {
				p.nonCalibratable = true
			}
		}
	case responsesItemTypeFunctionCallOutput:
		return b.appendResponsesOutput(p, features, m["output"])
	case responsesItemTypeReasoning:
		if hasNonEmptyResponsesField(m["encrypted_content"]) || hasNonEmptyResponsesField(m["content"]) {
			p.nonCalibratable = true
		}
		appendResponsesSummaryText(p, m["summary"])
	default:
		p.nonCalibratable = true
	}
	return features
}

// An agent message's encrypted_content part is passed to the model as text.
const responsesAgentPartEncryptedContent = "encrypted_content"

func (b estimateBackend) appendResponsesAgentMessage(p *tokenPacker, features []fwkrequest.MultiModalFeature, content any) []fwkrequest.MultiModalFeature {
	parts, ok := content.([]any)
	if !ok {
		p.nonCalibratable = true
		return features
	}
	// Validate before writing: an invalid part invalidates the entire item.
	for _, part := range parts {
		if !validResponsesAgentMessagePart(part) {
			p.nonCalibratable = true
			return features
		}
	}

	p.WriteString(reqcommon.RoleUser)
	for _, part := range parts {
		m := part.(map[string]any)
		if m[reqcommon.FieldType] == responsesAgentPartEncryptedContent {
			p.WriteString(m[responsesAgentPartEncryptedContent].(string))
		} else {
			features = b.appendResponsesContentPart(p, features, m)
		}
	}
	return features
}

func validResponsesAgentMessagePart(part any) bool {
	m, ok := part.(map[string]any)
	if !ok {
		return false
	}
	switch m[reqcommon.FieldType] {
	case reqcommon.PartTypeInputText:
		_, ok := m[reqcommon.FieldText].(string)
		return ok
	case responsesAgentPartEncryptedContent:
		_, ok := m[responsesAgentPartEncryptedContent].(string)
		return ok
	case reqcommon.PartTypeInputImage:
		if detail, exists := m["detail"]; exists {
			switch detail {
			case "auto", "low", "high", "original":
			default:
				return false
			}
		}
		url, urlOK := m[reqcommon.FieldImageURL].(string)
		fileID, fileOK := m[reqcommon.FieldFileID].(string)
		return (urlOK || m[reqcommon.FieldImageURL] == nil) &&
			(fileOK || m[reqcommon.FieldFileID] == nil) &&
			(url != "" || fileID != "")
	default:
		return false
	}
}

// hasNonEmptyResponsesField reports whether an unpacked Responses reasoning
// field (encrypted_content or content) carries data rather than being absent,
// null, empty string, or empty array.
func hasNonEmptyResponsesField(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case string:
		return x != ""
	case []any:
		return len(x) > 0
	default:
		return true
	}
}

// appendResponsesOutput handles a tool result as a string or an array of parts.
// Tool results can carry untyped text parts that the message content handler skips.
func (b estimateBackend) appendResponsesOutput(p *tokenPacker, features []fwkrequest.MultiModalFeature, output any) []fwkrequest.MultiModalFeature {
	switch v := output.(type) {
	case nil:
	case string:
		p.WriteString(v)
	case []any:
		for _, part := range v {
			m, ok := part.(map[string]any)
			if !ok {
				p.nonCalibratable = true
				continue
			}
			partType, typeOK := m["type"].(string)
			if partType == reqcommon.PartTypeInputImage {
				features = b.appendResponsesContentPart(p, features, m)
				continue
			}
			text, textOK := m["text"].(string)
			if textOK {
				p.WriteString(text)
			}
			if !textOK || (m["type"] != nil && !typeOK) || (partType != "" && partType != reqcommon.PartTypeInputText && partType != reqcommon.PartTypeOutputText) {
				p.nonCalibratable = true
			}
		}
	default:
		p.nonCalibratable = true
	}
	return features
}

// appendResponsesSummaryText flattens a reasoning item's "summary" field: an
// array of {"type": "summary_text", "text": ...} parts.
func appendResponsesSummaryText(p *tokenPacker, summary any) {
	if summary == nil {
		return
	}
	parts, ok := summary.([]any)
	if !ok {
		p.nonCalibratable = true
		return
	}
	for _, part := range parts {
		m, ok := part.(map[string]any)
		if !ok {
			p.nonCalibratable = true
			continue
		}
		text, textOK := m["text"].(string)
		if textOK {
			p.WriteString(text)
		} else {
			p.nonCalibratable = true
		}
		partType, typeOK := m["type"].(string)
		if (m["type"] != nil && !typeOK) || (partType != "" && partType != "summary_text") {
			p.nonCalibratable = true
		}
	}
}

// appendResponsesContent flattens an Input item's "content" field: a plain
// string, or an array of content parts.
func (b estimateBackend) appendResponsesContent(p *tokenPacker, features []fwkrequest.MultiModalFeature, content any) []fwkrequest.MultiModalFeature {
	switch v := content.(type) {
	case nil:
	case string:
		p.WriteString(v)
	case []any:
		for _, part := range v {
			features = b.appendResponsesContentPart(p, features, part)
		}
	default:
		p.nonCalibratable = true
	}
	return features
}

// appendResponsesContentPart flattens one content part. input_image carries
// its URL as a bare string field, unlike chat completions' nested
// {"image_url": {"url": ...}} shape. An input_audio part contributes
// nothing: the Responses input content union does not define it, so the
// model server refuses a request carrying one.
func (b estimateBackend) appendResponsesContentPart(p *tokenPacker, features []fwkrequest.MultiModalFeature, part any) []fwkrequest.MultiModalFeature {
	m, ok := part.(map[string]any)
	if !ok {
		p.nonCalibratable = true
		return features
	}
	switch m["type"] {
	case reqcommon.PartTypeInputText, reqcommon.PartTypeOutputText:
		if text, ok := m["text"].(string); ok {
			p.WriteString(text)
		} else {
			p.nonCalibratable = true
		}
	case reqcommon.PartTypeInputImage:
		p.nonCalibratable = true
		if url, ok := m["image_url"].(string); ok && url != "" {
			features = appendMMAsset(p, features, reqcommon.ModalityImage, url, b.img.placeholderCount(url))
		}
	default:
		p.nonCalibratable = true
	}
	return features
}

// maxEstimatedPromptTokens is the overall memory bound on the token stream that
// multimodal placeholders may grow a request to. Placeholder counts come from
// client-declared values (image headers, x-llm-d-video-* and x-llm-d-audio-*
// headers), so without a bound a request of a few bytes could allocate terabytes
// of placeholder tokens. The multimodal budget is separate and smaller, so this
// value only bounds the tokens themselves.
const maxEstimatedPromptTokens = 1 << 20

// defaultMaxMultimodalTokens bounds the placeholders of all multimodal assets in
// one request unless estimate.maxMultimodalTokens overrides it. Every asset is
// priced from client-declared headers, so the request-wide bound holds however
// a client spreads the count: one huge video or audio header, a fake image
// header, or many assets. The value fits within typical multimodal context
// windows, keeping the in-flight load booked for one request realistic.
const defaultMaxMultimodalTokens = 32768

// appendMMAsset aligns the stream to a token boundary, appends count placeholder
// pseudo-tokens derived from a stable content hash, and records the matching
// feature under modality so labels agree with the vllm backend. count is
// clamped to the request's remaining multimodal budget and to
// maxEstimatedPromptTokens, but every asset keeps at least one placeholder so it
// still carries weight.
func appendMMAsset(p *tokenPacker, features []fwkrequest.MultiModalFeature, modality reqcommon.Modality, content string, count int) []fwkrequest.MultiModalFeature {
	return appendMMAssetHash(p, features, modality, xxhash.Sum64String(content), count)
}

// appendMMAssetHash appends count placeholder tokens (a precomputed content
// hash repeated count times) so the asset carries weight in the stream, and
// reports it as a MultiModalFeature with its token offset and span. The budget
// is independent of the stream offset, so a long text history does not shrink
// the placeholders of a normal image. Truncating the last asset only changes
// the tail of its own hash run, leaving earlier assets and their blocks stable.
func appendMMAssetHash(p *tokenPacker, features []fwkrequest.MultiModalFeature, modality reqcommon.Modality, sum uint64, count int) []fwkrequest.MultiModalFeature {
	p.nonCalibratable = true
	if p.mmSalt != "" {
		sum = xxhash.Sum64String(strconv.FormatUint(sum, 16) + p.mmSalt)
	}
	offset := p.Align()
	limit := maxEstimatedPromptTokens - offset
	if p.mmBudget > 0 {
		limit = min(limit, max(p.mmBudget-p.mmUsed, 0))
	}
	count = max(min(count, limit), 1)
	p.mmUsed += count
	p.AppendToken(uint32(sum), count) //#nosec G115 -- intentional hash truncation to build a placeholder token, not an overflow

	return append(features, fwkrequest.MultiModalFeature{
		Modality: modality,
		Hash:     strconv.FormatUint(sum, 16),
		Offset:   offset,
		Length:   count,
	})
}

// tokenPacker encodes a request's byte stream into pseudo-token IDs as the
// stream is written, so a prompt never exists as one []byte that is packed and
// then dropped. Tokens are little-endian 4-byte groups, the encoding PackBytes
// produces: a group shorter than BytesPerToken is zero-padded. The zero value is
// ready to use.
type tokenPacker struct {
	out []uint32
	// tail holds the bytes of the token being assembled; tail[:n] are valid.
	// Bytes past n stay zero, so finishing a short tail pads it in place.
	tail [fwkrequest.BytesPerToken]byte
	n    int
	// mmBudget is the multimodal placeholder budget for the request. Zero means
	// no per-request budget, so a zero-value packer stays usable on its own.
	mmBudget int
	// mmUsed is the number of multimodal placeholders written so far.
	mmUsed int
	// mmSalt, when set, is mixed into every media hash.
	mmSalt string
	// nonCalibratable marks that the prompt contains media, server-side history,
	// or content types not packed by the estimate backend, so usage.PromptTokens
	// is not directly comparable to the byte-packed count.
	nonCalibratable bool
}

// WriteString writes s into the stream.
func (p *tokenPacker) WriteString(s string) {
	bpt := fwkrequest.BytesPerToken
	// Reserve the partial token this write leaves behind as well: growing by the
	// whole tokens it fills leaves the packer one token short when the stream
	// ends unaligned, and the Align that pads the tail then copies all of it.
	if p.n+len(s) < bpt {
		p.n += copy(p.tail[p.n:], s)
		return
	}
	p.Grow(len(s))
	if p.n > 0 {
		c := copy(p.tail[p.n:], s)
		p.n += c
		s = s[c:]
		p.flush()
	}
	full := len(s) / bpt
	if full == 0 {
		p.n = copy(p.tail[:], s)
		return
	}
	// Whole tokens need no tail buffer. Reading the four bytes explicitly keeps
	// this branch free of unsafe. Writing into a local header stops the append
	// from writing p.out back on every token, and two tokens per iteration
	// halves the loop overhead.
	out := p.out
	i := 0
	for ; i+2 <= full; i += 2 {
		j := i * bpt
		out = append(out, packToken(s, j), packToken(s, j+bpt))
	}
	if i < full {
		out = append(out, packToken(s, i*bpt))
	}
	p.out = out
	p.n = copy(p.tail[:], s[full*bpt:])
}

// packToken reads the 4 bytes of s at j as one little-endian token. Callers
// guarantee s has 4 bytes from j.
func packToken(s string, j int) uint32 {
	return uint32(s[j]) | uint32(s[j+1])<<8 | uint32(s[j+2])<<16 | uint32(s[j+3])<<24
}

// WriteBytes writes b into the stream.
func (p *tokenPacker) WriteBytes(b []byte) {
	bpt := fwkrequest.BytesPerToken
	if p.n+len(b) < bpt {
		p.n += copy(p.tail[p.n:], b)
		return
	}
	p.Grow(len(b))
	if p.n > 0 {
		c := copy(p.tail[p.n:], b)
		p.n += c
		b = b[c:]
		p.flush()
	}
	full := len(b) / bpt
	if full == 0 {
		p.n = copy(p.tail[:], b)
		return
	}
	out := p.out
	for i := 0; i < full; i++ {
		out = append(out, binary.LittleEndian.Uint32(b[i*bpt:]))
	}
	p.out = out
	p.n = copy(p.tail[:], b[full*bpt:])
}

// rawToolsUpperBound returns an upper bound on the compacted JSON array length
// of items, reserving four bytes for each nil element encoded as null.
func rawToolsUpperBound(items []json.RawMessage) int {
	if len(items) == 0 {
		return 0
	}
	n := len(items) + 1 // opening bracket, closing bracket, and commas
	for _, item := range items {
		if item == nil {
			n += len("null")
			continue
		}
		n += len(item)
	}
	return n
}

// writeCompactJSON writes raw via appendCompactJSON and restores the packer
// when it returns false. As in reqcommon.MarshalRequestBody, raw must be valid
// JSON, is not validated, and keeps '<', '>', '&', U+2028, and U+2029 literal.
func (p *tokenPacker) writeCompactJSON(raw []byte) bool {
	outLen, n, tail := len(p.out), p.n, p.tail
	if !p.appendCompactJSON(raw) {
		p.restore(outLen, n, tail)
		return false
	}
	return true
}

// writeCompactJSONArray streams items as a compacted JSON array and encodes nil
// elements as null. When any element fails appendCompactJSON, it restores the
// packer state and returns false.
func (p *tokenPacker) writeCompactJSONArray(items []json.RawMessage) bool {
	outLen, n, tail := len(p.out), p.n, p.tail
	p.WriteString("[")
	for i, item := range items {
		if i > 0 {
			p.WriteString(",")
		}
		if item == nil {
			p.WriteString("null")
			continue
		}
		if !p.appendCompactJSON(item) {
			p.restore(outLen, n, tail)
			return false
		}
	}
	p.WriteString("]")
	return true
}

var errNonObject = errors.New("non-object JSON element")

// writeCompactJSONObjects writes the objects of a JSON array like
// writeCompactJSON, each with the given fields only and in that order. It leaves
// out a field that is null or an empty string, and writes nothing for an empty
// array. When raw is anything but an array of objects, it restores the packer
// state and returns false.
func (p *tokenPacker) writeCompactJSONObjects(raw []byte, fields ...string) bool {
	outLen, n, tail := len(p.out), p.n, p.tail
	values := make([]json.RawMessage, len(fields))
	count := 0
	isArray, err := reqcommon.VisitJSONArrayElements(raw, func(object json.RawMessage) error {
		clear(values)
		isObject, _ := reqcommon.VisitJSONObjectBytes(object, func(key []byte, value json.RawMessage) error {
			if i := slices.Index(fields, string(key)); i >= 0 {
				values[i] = value
			}
			return nil
		})
		if !isObject {
			return errNonObject
		}

		if count == 0 {
			p.WriteString("[{")
		} else {
			p.WriteString(",{")
		}
		count++
		separator := `"`
		for i, value := range values {
			if value == nil || string(value) == "null" || string(value) == `""` {
				continue
			}
			p.WriteString(separator)
			p.WriteString(fields[i])
			p.WriteString(`":`)
			p.appendCompactJSON(value)
			separator = `,"`
		}
		p.WriteString("}")
		return nil
	})
	if !isArray || err != nil {
		p.restore(outLen, n, tail)
		return false
	}
	if count > 0 {
		p.WriteString("]")
	}
	return true
}

// appendCompactJSON writes raw without RFC 8259 whitespace outside strings. It
// returns false for empty or whitespace-only input or an unterminated string,
// possibly after writing part of raw.
func (p *tokenPacker) appendCompactJSON(raw []byte) bool {
	i := reqcommon.SkipJSONSpace(raw, 0)
	if i >= len(raw) {
		return false
	}
	start := i
	for i < len(raw) {
		c := raw[i]
		// Bytes above '"' are neither a quote nor RFC 8259 whitespace.
		if c > '"' {
			i++
			continue
		}
		if c == '"' {
			end, ok := skipJSONStringEnd(raw, i)
			if !ok {
				return false
			}
			i = end
			continue
		}
		if next := reqcommon.SkipJSONSpace(raw, i); next > i {
			p.WriteBytes(raw[start:i])
			i = next
			start = i
			continue
		}
		i++
	}
	if start < len(raw) {
		p.WriteBytes(raw[start:])
	}
	return true
}

// skipJSONStringEnd returns the index after the closing quote of the JSON
// string starting at start, scanning quoted text with bytes.IndexByte without
// re-validating escapes.
func skipJSONStringEnd(raw []byte, start int) (int, bool) {
	i := start + 1
	for {
		q := bytes.IndexByte(raw[i:], '"')
		if q < 0 {
			return 0, false
		}
		end := i + q
		bs := end - 1
		for bs >= i && raw[bs] == '\\' {
			bs--
		}
		i = end + 1
		if (end-1-bs)&1 == 0 {
			return i, true
		}
	}
}

func (p *tokenPacker) restore(outLen, n int, tail [fwkrequest.BytesPerToken]byte) {
	if outLen == 0 {
		// Drop any Grow capacity so an empty stream finishes as nil, matching a
		// request without tools.
		p.out = nil
	} else {
		p.out = p.out[:outLen]
	}
	p.n = n
	p.tail = tail
}

// Grow reserves room for the tokens bytes more bytes of stream will occupy,
// including the partial token a tail of 1 to BytesPerToken-1 bytes will need,
// so a caller that knows its stream's length pays one allocation for it rather
// than one per geometric step. A caller that does not know the length is still
// correct: WriteString and WriteBytes grow for what they write.
func (p *tokenPacker) Grow(bytes int) {
	if bytes <= 0 {
		return
	}
	p.out = slices.Grow(p.out, (p.n+bytes+fwkrequest.BytesPerToken-1)/fwkrequest.BytesPerToken)
}

// flush encodes the buffered tail as one zero-padded token.
func (p *tokenPacker) flush() {
	p.out = append(p.out, binary.LittleEndian.Uint32(p.tail[:]))
	p.n = 0
	clear(p.tail[:])
}

// Align zero-pads the stream up to a token boundary and returns the token
// offset the next token lands on, the offset a multimodal feature reports.
func (p *tokenPacker) Align() int {
	if p.n > 0 {
		p.flush()
	}
	return len(p.out)
}

// AppendToken appends count copies of tok on a token boundary: the placeholder
// encoding for one multimodal asset.
func (p *tokenPacker) AppendToken(tok uint32, count int) {
	p.Align()
	if count <= 0 {
		return
	}
	out := slices.Grow(p.out, count)
	for i := 0; i < count; i++ {
		out = append(out, tok)
	}
	p.out = out
}

// Finish aligns the stream and returns its tokens.
func (p *tokenPacker) Finish() []uint32 {
	p.Align()
	return p.out
}

// PackBytes packs raw into the token stream tokenPacker produces for the same
// bytes, in one call: little-endian BytesPerToken-byte groups, zero-padded tail.
// Reinterpreting them reproduces the input, so locality keys are unchanged. It
// is the whole-input form, for a body that serializes to one []byte.
func PackBytes(raw []byte) []uint32 {
	var p tokenPacker
	p.WriteBytes(raw)
	return p.Finish()
}

// PackString packs the concatenation of parts into the tokens PackBytes returns
// for the same bytes, zero-padding the tail. Callers with the text in pieces
// pass them all at once rather than joining them into a string first, and a
// caller whose whole prompt is one string pays no copy of it. The parts' lengths
// are known, so the result is one allocation.
func PackString(parts ...string) []uint32 {
	var p tokenPacker
	n := 0
	for _, part := range parts {
		n += len(part)
	}
	p.Grow(n)
	for _, part := range parts {
		p.WriteString(part)
	}
	return p.Finish()
}
