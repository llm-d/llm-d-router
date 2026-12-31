/*
Copyright 2025 The Kubernetes Authors.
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

package openai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"mime"
	"mime/multipart"
	"reflect"
	"strconv"
	"strings"

	"github.com/cespare/xxhash/v2"
	"k8s.io/utils/ptr"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	usagecommon "github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
)

const (
	OpenAIParserType = "openai-parser"

	conversationsAPI   = "conversations"
	responsesAPI       = "responses"
	chatCompletionsAPI = "chat/completions"
	completionsAPI     = "completions"

	formFieldNumInferenceSteps = "num_inference_steps"
	embeddingsAPI              = "embeddings"
	// imagesGenerationsAPI is the OpenAI-compatible image generation endpoint/
	imagesGenerationsAPI = "images/generations"
	// imagesEditsAPI is the OpenAI-compatible image edit (image-to-image) endpoint.
	// Requests are multipart/form-data.
	imagesEditsAPI = "images/edits"
	// videosAPI is the OpenAI-compatible vLLM-Omni asynchronous video generation
	// endpoint. Requests are multipart/form-data. Status and content requests
	// (GET /v1/videos/{id} and /v1/videos/{id}/content) have no body, so they are
	// routed to a random endpoint. With more than one replica, a poll can reach a
	// pod that does not hold the job, so the pool needs a single replica or
	// session affinity.
	videosAPI = "videos"
	// videosSyncAPI is the vLLM-Omni synchronous video generation endpoint, which
	// takes the same form as videosAPI and returns raw video bytes.
	videosSyncAPI  = "videos/sync"
	audioSpeechAPI = "audio/speech"
	// audioGenerateAPI is the vLLM Omni text-to-audio generation endpoint (e.g.
	// Stable Audio), distinct from audioSpeechAPI's text-to-speech.
	audioGenerateAPI = "audio/generate"
	// audioTranscriptionsAPI and audioTranslationsAPI are the OpenAI-compatible
	// speech-to-text endpoints. Both take multipart/form-data with the same
	// scalar fields, so one parser serves both.
	audioTranscriptionsAPI = "audio/transcriptions"
	audioTranslationsAPI   = "audio/translations"

	octetStreamType = "application/octet-stream"

	textCompletionObject = "text_completion"
	// maxCompletionResponseBytes bounds the non-streamed completions body whose text is
	// returned in ParsedResponse.Completion. Larger bodies are not decoded for text.
	maxCompletionResponseBytes = 1 << 20

	// Text to speech api response format:
	// https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/#response-format
	vllmOmniInputTokensHeader  = "x-vllm-omni-input-tokens"  //#nosec G101 -- HTTP header name, not a credential
	vllmOmniOutputTokensHeader = "x-vllm-omni-output-tokens" //#nosec G101 -- HTTP header name, not a credential
	vllmOmniTotalTokensHeader  = "x-vllm-omni-total-tokens"  //#nosec G101 -- HTTP header name, not a credential
)

// compile-time type validation
var (
	_ fwkrh.Parser               = &OpenAIParser{}
	_ fwkrh.ModelNameRewriter    = &OpenAIParser{}
	_ fwkrh.PriorityRewriter     = &OpenAIParser{}
	_ fwkrh.StreamUsageRequester = &OpenAIParser{}
)

// OpenAIParser implements the fwkrh.Parser interface for OpenAI API
// https://developers.openai.com/api/reference/overview
type OpenAIParser struct {
	typedName fwkplugin.TypedName
}

// NewOpenAIParser creates a new OpenAIParser.
func NewOpenAIParser() *OpenAIParser {
	return &OpenAIParser{
		typedName: fwkplugin.TypedName{
			Type: OpenAIParserType,
			Name: OpenAIParserType,
		},
	}
}

// TypedName returns the type and name tuple of this plugin instance.
func (p *OpenAIParser) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *OpenAIParser) Claims() fwkrh.Claims {
	return fwkrh.Claims{
		Paths: []string{
			chatCompletionsAPI,
			completionsAPI,
			embeddingsAPI,
			responsesAPI,
			conversationsAPI,
			chatCompletionsAPI + "/render",
			completionsAPI + "/render",
			responsesAPI + "/render",
			imagesGenerationsAPI,
			imagesEditsAPI,
			videosAPI,
			videosSyncAPI,
			audioSpeechAPI,
			audioTranscriptionsAPI,
			audioTranslationsAPI,
			request.DecisionsPathSuffix,
			audioGenerateAPI,
		},
		Protocols: []v1.AppProtocol{v1.AppProtocolH2C, v1.AppProtocolHTTP},
	}
}

func OpenAIParserPluginFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return NewOpenAIParser().WithName(name), nil
}

func (p *OpenAIParser) WithName(name string) *OpenAIParser {
	p.typedName.Name = name
	return p
}

// ParseRequest parses the request body and headers and returns a map representation.
//
// Some parsed values point into body instead of copying it: the json.RawMessage
// values in the payload map; for /v1/responses, Tools and the undecoded input;
// and, for /v1/chat/completions, the Tools and Documents elements, message
// ToolCalls elements (which stay views after Messages returns), plain-ASCII
// media strings (image_url, audio_url, and video_url URLs and input_audio data),
// and long texts until the first Messages call. Callers must leave body unchanged
// while any of these values is in use. A plugin that keeps one beyond the request must
// copy it with strings.Clone or bytes.Clone, because a view keeps the whole body
// in memory.
func (p *OpenAIParser) ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	path := request.GetRequestPath(headers)
	if request.MatchPathSuffix(path, chatCompletionsAPI+"/render") || request.MatchPathSuffix(path, completionsAPI+"/render") ||
		request.MatchPathSuffix(path, responsesAPI+"/render") {
		return parserutil.ParseRenderRequest(body)
	}
	apiType := determineAPITypeFromPath(path)
	if apiType == imagesEditsAPI {
		return parseImagesEditsRequest(body, headers)
	}
	if apiType == videosAPI || apiType == videosSyncAPI {
		return parseVideosRequest(body, headers)
	}
	if apiType == audioTranscriptionsAPI || apiType == audioTranslationsAPI {
		return parseTranscriptionsRequest(apiType, body, headers)
	}
	if apiType == request.DecisionsPathSuffix {
		return parseDecisionsRequest(body)
	}
	var extractedBody *request.InferenceRequestBody
	var bodyMap request.PayloadMap
	var err error
	if apiType == chatCompletionsAPI {
		extractedBody, bodyMap, err = parseChatCompletionsBodyAndEnvelope(body)
		if err != nil {
			return nil, fmt.Errorf("error extracting request body: %w", err)
		}
		extractedBody.RawBody = body
	} else {
		extractedBody, err = extractRequestBody(apiType, body)
		if err != nil {
			return nil, fmt.Errorf("error extracting request body: %w", err)
		}

		if payload, ok := extractedBody.Payload.(request.PayloadMap); ok {
			bodyMap = payload
		} else {
			var payload map[string]any
			payload, err = parserutil.UnmarshalEnvelope(body, envelopeRawFields[apiType]...)
			if err != nil {
				return nil, fmt.Errorf("error unmarshaling request bodyMap: %w", err)
			}
			bodyMap = request.PayloadMap(payload)
		}
		extractedBody.RawBody = body
		if apiType == completionsAPI {
			if err := decodeCompletionsPrompt(extractedBody.Completions, bodyMap); err != nil {
				return nil, fmt.Errorf("error extracting request body: %w", err)
			}
		}
	}

	if err := applyExtraKeyCacheSalt(apiType, extractedBody, bodyMap); err != nil {
		return nil, fmt.Errorf("error composing cache salt: %w", err)
	}

	extractedBody.Payload = bodyMap
	if model, ok := bodyMap[reqcommon.FieldModel].(string); ok {
		extractedBody.Model = model
	}
	extractedBody.TruncatePromptTokens = bodyMap[reqcommon.FieldTruncatePromptTokens] != nil ||
		(apiType == responsesAPI && hasResponsesTruncation(bodyMap))
	extractedBody.MaxOutputTokens = maxOutputTokensForAPI(apiType, bodyMap)
	if apiType == chatCompletionsAPI {
		if raw := bodyMap[reqcommon.FieldN]; raw != nil {
			if n, err := reqcommon.NonNegativeInt(raw); err == nil && n > 1 {
				extractedBody.OutputChoiceCount = n
			}
		}
	}
	stream, err := isStreamingRequest(apiType, bodyMap)
	if err != nil {
		return nil, fmt.Errorf("invalid %s stream field: %w", apiType, err)
	}
	extractedBody.Stream = stream
	result := &fwkrh.ParseResult{Body: extractedBody, JSONValidated: true}
	if stream && apiType == completionsAPI {
		result.ObserveBatchPrefill = batchObserver(extractedBody.Completions, bodyMap)
	}
	return result, nil
}

// envelopeRawFields lists the string fields that the payload map of an API keeps
// opaque, next to all objects and arrays. Prompt content is decoded once into the
// typed body; the original bytes are forwarded unless mutated.
var envelopeRawFields = map[string][]string{
	chatCompletionsAPI: {reqcommon.FieldPrompt},
	completionsAPI:     {reqcommon.FieldPrompt},
	embeddingsAPI:      {reqcommon.FieldInput},
	responsesAPI:       {reqcommon.FieldInput, reqcommon.FieldInstructions},
	// input and instructions are decoded once into the typed body; ref_audio_2
	// can be a large inline data URI, and the object and array conditioning
	// fields stay raw on their own shape.
	audioSpeechAPI: {reqcommon.FieldInput, reqcommon.FieldInstructions, "ref_audio", "ref_audio_2"},
}

// hasResponsesTruncation reports whether a Responses payload sets "truncation"
// to anything other than "disabled" (including explicit null, which vLLM treats
// as automatic truncation).
func hasResponsesTruncation(bodyMap request.PayloadMap) bool {
	val, present := bodyMap["truncation"]
	if !present {
		return false
	}
	s, ok := val.(string)
	return !ok || s != "disabled"
}

// isStreamingRequest also reports streaming for a speech request whose
// stream_format names a streaming format.
func isStreamingRequest(apiType string, bodyMap map[string]any) (bool, error) {
	stream, err := reqcommon.StreamRequested(bodyMap)
	if err != nil {
		return false, err
	}
	if stream || apiType != audioSpeechAPI {
		return stream, nil
	}
	streamFormat, _ := bodyMap["stream_format"].(string)
	return streamFormat == "sse" || streamFormat == "audio", nil
}

// RewriteModelName writes the resolved model into the request payload map.
func (p *OpenAIParser) RewriteModelName(payload request.MarshalablePayload, model string) (request.MarshalablePayload, error) {
	m, ok := payload.(request.PayloadMap)
	if !ok {
		return payload, nil
	}
	m[reqcommon.FieldModel] = model
	return m, nil
}

// RequestStreamUsage sets stream_options.include_usage on a streamed chat
// completions or completions request that does not ask for usage. The director
// only calls this when requestHandler.requestStreamUsage is enabled.
func (p *OpenAIParser) RequestStreamUsage(requestPath string, payload request.MarshalablePayload) (request.MarshalablePayload, bool) {
	m, ok := payload.(request.PayloadMap)
	if !ok || request.MatchPathSuffix(requestPath, chatCompletionsAPI+"/render") ||
		request.MatchPathSuffix(requestPath, completionsAPI+"/render") ||
		request.MatchPathSuffix(requestPath, responsesAPI+"/render") {
		return payload, false
	}
	var apiType reqcommon.APIType
	api := determineAPITypeFromPath(requestPath)
	switch api {
	case chatCompletionsAPI:
		apiType = reqcommon.APITypeChatCompletions
	case completionsAPI:
		apiType = reqcommon.APITypeCompletions
	default:
		return payload, false
	}
	// A payload whose stream field cannot be read is not streamed, so there is
	// no usage frame to ask for; the parse rejects the request itself.
	stream, err := isStreamingRequest(api, m)
	if err != nil {
		return payload, false
	}
	injected, _ := reqcommon.InjectIncludeUsage(m, stream, apiType)
	return m, injected
}

// RewritePriority removes any client-supplied priority from the
// OpenAI-compatible request payload and writes the resolved EPP priority. The
// director only calls this when priority propagation is enabled; see
// parsers.RewritePriority for the cross-backend priority semantics.
// Decisions requests are left unchanged: the Decisions schema declares no priority and rejects unknown fields.
func (p *OpenAIParser) RewritePriority(ctx fwkrh.PriorityRewriteContext, payload request.MarshalablePayload, priority int) (request.MarshalablePayload, bool, error) {
	if determineAPITypeFromPath(ctx.RequestPath) == request.DecisionsPathSuffix {
		return payload, false, nil
	}
	return parsers.RewritePriority(ctx, payload, priority)
}

// maxOutputTokensForAPI reads the output-token cap through the shared per-API
// field table. Endpoints with no output-token concept (conversations,
// embeddings) return nil.
func maxOutputTokensForAPI(apiType string, bodyMap map[string]any) *int64 {
	var limitAPI reqcommon.APIType
	switch apiType {
	case chatCompletionsAPI:
		limitAPI = reqcommon.APITypeChatCompletions
	case completionsAPI:
		limitAPI = reqcommon.APITypeCompletions
	case responsesAPI:
		limitAPI = reqcommon.APITypeResponses
	case audioSpeechAPI:
		limitAPI = reqcommon.APITypeAudioSpeech
	default:
		return nil
	}
	if n, ok := reqcommon.OutputTokenLimit(bodyMap, limitAPI); ok {
		return ptr.To(int64(n))
	}
	return nil
}

// ParseResponse extracts usage metadata from JSON, SSE, and binary audio and video responses.
func (p *OpenAIParser) ParseResponse(ctx context.Context, body []byte, headers map[string]string, endOfStream bool) (*fwkrh.ParsedResponse, error) {
	mediaType := responseMediaType(headers)
	if strings.HasPrefix(mediaType, "audio/") || strings.HasPrefix(mediaType, "video/") || mediaType == octetStreamType {
		if !endOfStream {
			return &fwkrh.ParsedResponse{}, nil
		}
		return &fwkrh.ParsedResponse{Usage: extractUsageHeaders(headers)}, nil
	}
	if len(body) == 0 {
		// An empty body can occur during streaming; for instance, Envoy proxies
		// may emit a trailing empty body with the EndOfStream flag set to true.
		return nil, nil //nolint:nilnil
	}
	if mediaType == reqcommon.MediaTypeEventStream {
		return p.parseStreamResponse(body)
	}

	// The transcription response formats text, srt and vtt carry no usage,
	// and parsing them as JSON would only log an error per response. srt
	// arrives as application/x-subrip and vtt as text/vtt.
	if mediaType == "text/plain" || mediaType == "text/vtt" || mediaType == "application/x-subrip" {
		return nil, nil //nolint:nilnil
	}

	return extractResponse(body)
}

// completionChoices holds the fields of a completions or chat response that
// ParsedResponse.Completion, FinishReason, and HasToolCalls are built from.
type completionChoices struct {
	Object  string `json:"object"`
	Choices []struct {
		Index        int     `json:"index"`
		Text         *string `json:"text"`
		FinishReason string  `json:"finish_reason"`
		Message      struct {
			ToolCalls    []json.RawMessage `json:"tool_calls"`
			FunctionCall json.RawMessage   `json:"function_call"`
		} `json:"message"`
	} `json:"choices"`
	Status            string `json:"status"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Output []struct {
		Type string `json:"type"`
	} `json:"output"`
}

// completion returns the text of a completions response with exactly one choice
// that finished with "stop" or "length", or nil.
func (c *completionChoices) completion(bodyLen int) *fwkrh.Completion {
	if bodyLen > maxCompletionResponseBytes || c.Object != textCompletionObject || len(c.Choices) != 1 {
		return nil
	}
	choice := c.Choices[0]
	if choice.Text == nil || (choice.FinishReason != reqcommon.FinishReasonStop && choice.FinishReason != reqcommon.FinishReasonLength) {
		return nil
	}
	return &fwkrh.Completion{Text: *choice.Text, FinishReason: choice.FinishReason}
}

// responseSignals reports choice 0's finish reason, matching the streamed form,
// and whether any choice called a tool.
func (c *completionChoices) responseSignals() (finishReason string, hasToolCalls bool) {
	if len(c.Choices) > 0 {
		for i := range c.Choices {
			ch := &c.Choices[i]
			if ch.Index == 0 && finishReason == "" {
				finishReason = ch.FinishReason
			}
			if ch.FinishReason == reqcommon.FinishReasonToolCalls ||
				ch.FinishReason == reqcommon.FinishReasonFunctionCall ||
				len(ch.Message.ToolCalls) > 0 ||
				hasNonNullJSON(ch.Message.FunctionCall) {
				hasToolCalls = true
			}
		}
		return finishReason, hasToolCalls
	}
	for i := range c.Output {
		if c.Output[i].Type == reqcommon.ResponsesItemTypeFunctionCall {
			hasToolCalls = true
			break
		}
	}
	if c.Status != "" {
		var incompleteReason string
		if c.IncompleteDetails != nil {
			incompleteReason = c.IncompleteDetails.Reason
		}
		finishReason = usagecommon.ResponsesStatusFinishReason(c.Status, incompleteReason, hasToolCalls)
	}
	return finishReason, hasToolCalls
}

func hasNonNullJSON(raw json.RawMessage) bool {
	return len(raw) > 0 && !bytes.Equal(raw, jsonNull)
}

func (p *OpenAIParser) parseStreamResponse(chunk []byte) (*fwkrh.ParsedResponse, error) {
	usage, finishReason, hasToolCalls := extractStreamingChunk(chunk)
	return &fwkrh.ParsedResponse{
		Usage:          usage,
		StreamedEvents: reqcommon.CountSSEDataEvents(chunk),
		FinishReason:   finishReason,
		HasToolCalls:   hasToolCalls,
	}, nil
}

func responseMediaType(headers map[string]string) string {
	value, ok := headerValue(headers, reqcommon.HeaderContentType)
	if !ok {
		return ""
	}
	mediaType, _, _ := strings.Cut(value, ";")
	return strings.ToLower(strings.TrimSpace(mediaType))
}

func headerValue(headers map[string]string, name string) (string, bool) {
	if value, ok := headers[name]; ok {
		return value, true
	}
	for key, value := range headers {
		if strings.EqualFold(key, name) {
			return value, true
		}
	}
	return "", false
}

func extractUsageHeaders(headers map[string]string) *request.Usage {
	usage := &request.Usage{}
	found := false

	for header, target := range map[string]*int{
		vllmOmniInputTokensHeader:  &usage.PromptTokens,
		vllmOmniOutputTokensHeader: &usage.CompletionTokens,
		vllmOmniTotalTokensHeader:  &usage.TotalTokens,
	} {
		value, ok := headerValue(headers, header)
		if !ok {
			continue
		}
		parsed, err := strconv.Atoi(strings.TrimSpace(value))
		if err != nil || parsed < 0 {
			continue
		}
		*target = parsed
		found = true
	}

	if !found {
		return nil
	}
	return usage
}

// determineAPITypeFromPath determines the API type based on the request path.
// The suffix-based matching supports both standard OpenAI paths (e.g. /v1/chat/completions)
// and provider-specific paths (e.g. Vertex AI's /v1/projects/.../chat/completions).
// Sub-paths /render under chat-completions and completions share the parent's body schema.
func determineAPITypeFromPath(path string) string {
	if request.MatchPathSuffix(path, "/conversations") {
		return conversationsAPI
	}
	if request.MatchPathSuffix(path, "/responses") {
		return responsesAPI
	}
	if request.MatchPathSuffix(path, "/chat/completions") ||
		request.MatchPathSuffix(path, "/chat/completions/render") {
		return chatCompletionsAPI
	}
	if request.MatchPathSuffix(path, "/completions") ||
		request.MatchPathSuffix(path, "/completions/render") {
		return completionsAPI
	}
	if request.MatchPathSuffix(path, "/embeddings") {
		return embeddingsAPI
	}
	if request.MatchPathSuffix(path, "/images/generations") {
		return imagesGenerationsAPI
	}
	if request.MatchPathSuffix(path, "/images/edits") {
		return imagesEditsAPI
	}
	if request.MatchPathSuffix(path, "/"+videosSyncAPI) {
		return videosSyncAPI
	}
	if request.MatchPathSuffix(path, "/"+videosAPI) {
		return videosAPI
	}
	if request.MatchPathSuffix(path, "/audio/generate") {
		return audioGenerateAPI
	}
	if request.MatchPathSuffix(path, "/audio/speech") {
		return audioSpeechAPI
	}
	if request.MatchPathSuffix(path, "/"+audioTranscriptionsAPI) {
		return audioTranscriptionsAPI
	}
	if request.MatchPathSuffix(path, "/"+audioTranslationsAPI) {
		return audioTranslationsAPI
	}
	if request.MatchPathSuffix(path, request.DecisionsPathSuffix) {
		return request.DecisionsPathSuffix
	}

	// Default to completions API for backward compatibility with existing clients and integration tests
	return completionsAPI
}

// extractRequestBody extracts the InferenceRequestBody from the given raw body
// for the already-resolved API type. Chat completions are parsed by
// parseChatCompletionsBodyAndEnvelope instead.
func extractRequestBody(apiType string, rawBody []byte) (*request.InferenceRequestBody, error) {
	switch apiType {
	case conversationsAPI:
		if body, ok := parseConversationsEnvelope(rawBody); ok {
			return body, nil
		}
		validationErr := errors.New("invalid conversations request: must have items field")
		var conversations request.ConversationsRequest
		if err := request.UnmarshalExactCase(rawBody, &conversations); err != nil {
			return nil, requestBodyDecodeError(err, "conversations", validationErr)
		}
		if len(conversations.Items) == 0 {
			return nil, validationErr
		}
		return &request.InferenceRequestBody{Conversations: &conversations}, nil

	case responsesAPI:
		validationErr := errors.New("invalid responses request: must have input field")
		if body, ok := parseResponsesEnvelope(rawBody); ok {
			return body, nil
		}
		var responses request.ResponsesRequest
		if err := request.UnmarshalExactCase(rawBody, &responses); err != nil {
			return nil, requestBodyDecodeError(err, "responses", validationErr)
		}
		if responses.Input() == nil {
			return nil, validationErr
		}
		return &request.InferenceRequestBody{Responses: &responses}, nil

	case audioSpeechAPI:
		if body, ok := parseSpeechEnvelope(rawBody); ok {
			return body, nil
		}
		var speechRequest struct {
			Input            *string         `json:"input"`
			Instructions     string          `json:"instructions,omitempty"`
			RefText          string          `json:"ref_text,omitempty"`
			CacheSalt        string          `json:"cache_salt,omitempty"`
			Voice            json.RawMessage `json:"voice,omitempty"`
			Speaker          json.RawMessage `json:"speaker,omitempty"`
			Language         string          `json:"language,omitempty"`
			TaskType         string          `json:"task_type,omitempty"`
			RefAudio         json.RawMessage `json:"ref_audio,omitempty"`
			RefAudio2        json.RawMessage `json:"ref_audio_2,omitempty"`
			References       json.RawMessage `json:"references,omitempty"`
			RefAudioCodes    json.RawMessage `json:"ref_audio_codes,omitempty"`
			ExtraParams      json.RawMessage `json:"extra_params,omitempty"`
			SpeakerEmbedding json.RawMessage `json:"speaker_embedding,omitempty"`
			XVectorOnlyMode  *bool           `json:"x_vector_only_mode,omitempty"`
		}
		if err := request.UnmarshalExactCase(rawBody, &speechRequest); err != nil {
			return nil, requestBodyDecodeError(err, "text to speech", errors.New("invalid text to speech request: input, instructions, ref_text, and cache_salt must be strings and x_vector_only_mode a boolean"))
		}
		if speechRequest.Input == nil {
			return nil, errors.New("invalid text to speech request: must have string input field")
		}
		// The engine treats an explicit JSON null and an absent field as the
		// same None conditioning; keep the raw fields that way too.
		refAudio := rawFieldOrNull(speechRequest.RefAudio)
		refAudio2 := rawFieldOrNull(speechRequest.RefAudio2)
		references := rawFieldOrNull(speechRequest.References)
		refAudioCodes := rawFieldOrNull(speechRequest.RefAudioCodes)
		extraParams := rawFieldOrNull(speechRequest.ExtraParams)
		speakerEmbedding := rawFieldOrNull(speechRequest.SpeakerEmbedding)
		// The engine resolves "voice" and "speaker" by key presence, so
		// "speaker" applies only when "voice" is absent; an explicit null
		// "voice" selects the default voice. Both are a string or an object
		// carrying an id, normalized to one string.
		rawVoice := speechRequest.Voice
		if len(rawVoice) == 0 {
			rawVoice = speechRequest.Speaker
		}
		voice, err := voiceField(rawVoice)
		if err != nil {
			return nil, err
		}
		return &request.InferenceRequestBody{
			TextToSpeech: &request.TextToSpeechRequest{
				Input:            *speechRequest.Input,
				Instructions:     speechRequest.Instructions,
				RefText:          speechRequest.RefText,
				CacheSalt:        speechRequest.CacheSalt,
				Voice:            voice,
				Language:         speechRequest.Language,
				TaskType:         speechRequest.TaskType,
				RefAudio:         refAudio,
				RefAudio2:        refAudio2,
				References:       references,
				RefAudioCodes:    refAudioCodes,
				ExtraParams:      extraParams,
				SpeakerEmbedding: speakerEmbedding,
				XVectorOnlyMode:  speechRequest.XVectorOnlyMode,
			},
		}, nil

	case audioGenerateAPI:
		if body, ok := parseAudioGenerateEnvelope(rawBody); ok {
			return body, nil
		}
		var generateRequest struct {
			Input          *string `json:"input"`
			NegativePrompt string  `json:"negative_prompt,omitempty"`
		}
		if err := request.UnmarshalExactCase(rawBody, &generateRequest); err != nil {
			return nil, requestBodyDecodeError(err, "audio generate", errors.New("invalid audio generate request: input and negative_prompt must be strings"))
		}
		if generateRequest.Input == nil {
			return nil, errors.New("invalid audio generate request: must have string input field")
		}
		return &request.InferenceRequestBody{
			AudioGenerate: &request.AudioGenerateRequest{Input: *generateRequest.Input, NegativePrompt: generateRequest.NegativePrompt},
		}, nil

	case completionsAPI:
		if body, ok := parseCompletionsEnvelope(rawBody); ok {
			return body, nil
		}
		// Prompt is decoded after UnmarshalEnvelope from exact-case bodyMap["prompt"]
		// so encoding/json case-insensitive matching cannot let a case-variant key
		// populate Prompt.TokenIDs when the engine reads exact-case "prompt".
		var completions struct {
			CacheSalt string          `json:"cache_salt,omitempty"`
			Echo      json.RawMessage `json:"echo,omitempty"`
		}
		if err := request.UnmarshalExactCase(rawBody, &completions); err != nil {
			return nil, requestBodyDecodeError(err, "completions", errInvalidCompletionsPrompt)
		}
		return &request.InferenceRequestBody{
			Completions: &request.CompletionsRequest{
				CacheSalt: completions.CacheSalt,
				Echo:      completions.Echo,
			},
		}, nil

	case embeddingsAPI:
		validationErr := errors.New("invalid embeddings request: must have input or messages field")
		if payload, ok := parserutil.UnmarshalStrictEnvelope(rawBody, envelopeRawFields[embeddingsAPI]...); ok {
			if embeddings, ok := request.EmbeddingsRequestFromEnvelope(payload); ok && !embeddings.IsEmpty() {
				return &request.InferenceRequestBody{Embeddings: embeddings, Payload: request.PayloadMap(payload)}, nil
			}
		}
		var embeddings request.EmbeddingsRequest
		if err := request.UnmarshalExactCase(rawBody, &embeddings); err != nil {
			return nil, requestBodyDecodeError(err, "embeddings", validationErr)
		}
		if embeddings.IsEmpty() {
			return nil, validationErr
		}
		return &request.InferenceRequestBody{Embeddings: &embeddings}, nil

	case imagesGenerationsAPI:
		if body, ok := parseImagesGenerationsEnvelope(rawBody); ok {
			return body, nil
		}
		validationErr := errors.New("invalid images generations request: must have prompt field")
		var images request.ImagesGenerationsRequest
		if err := request.UnmarshalExactCase(rawBody, &images); err != nil {
			return nil, requestBodyDecodeError(err, "images generations", validationErr)
		}
		if images.Prompt == "" {
			return nil, validationErr
		}
		return &request.InferenceRequestBody{Images: &images}, nil
	default:
		return nil, errors.New("unsupported API endpoint")
	}
}

// parseResponsesEnvelope builds a /v1/responses body and its payload from the
// request envelope, and leaves input undecoded until ResponsesRequest.Input is
// called. It returns false when the result could differ from decoding rawBody
// with UnmarshalExactCase, which merges repeated keys and rejects numbers outside
// the float64 range. The caller then runs that decode, which also produces the
// error for an invalid body.
func parseResponsesEnvelope(rawBody []byte) (*request.InferenceRequestBody, bool) {
	payload, ok := parserutil.UnmarshalStrictEnvelope(rawBody, envelopeRawFields[responsesAPI]...)
	if !ok || payload[reqcommon.FieldInput] == nil {
		return nil, false
	}
	responses := &request.ResponsesRequest{}
	for key, value := range payload {
		raw, isRaw := value.(json.RawMessage)
		var ok bool
		switch key {
		case reqcommon.FieldInput:
			ok = raw[0] != 'n'
			responses.WithRawInput(raw)
		case reqcommon.FieldInstructions:
			responses.WithRawInstructions(raw)
			ok = true
		case reqcommon.FieldTools:
			if value == nil {
				raw, isRaw = jsonNullBytes, true
			}
			ok = isRaw
			responses.Tools = raw
		case reqcommon.FieldCacheSalt:
			responses.CacheSalt, ok = stringOrNull(value)
		case reqcommon.FieldPreviousResponseID:
			responses.PreviousResponseID, ok = stringOrNull(value)
		case reqcommon.FieldConversation:
			if isRaw {
				ok = json.Unmarshal(raw, &responses.Conversation) == nil
				break
			}
			// The envelope keeps a number as json.Number.
			_, isNumber := value.(json.Number)
			ok = !isNumber
			responses.Conversation = value
		default:
			ok = true
		}
		if !ok {
			return nil, false
		}
	}
	return &request.InferenceRequestBody{Responses: responses, Payload: request.PayloadMap(payload)}, true
}

// parseCompletionsEnvelope builds a /v1/completions body and its payload from the
// request envelope, except for the prompt, which decodeCompletionsPrompt decodes.
// It returns false on the conditions of parseResponsesEnvelope.
func parseCompletionsEnvelope(rawBody []byte) (*request.InferenceRequestBody, bool) {
	payload, ok := parserutil.UnmarshalStrictEnvelope(rawBody, envelopeRawFields[completionsAPI]...)
	if !ok {
		return nil, false
	}
	completions := &request.CompletionsRequest{}
	if completions.CacheSalt, ok = stringOrNull(payload[reqcommon.FieldCacheSalt]); !ok {
		return nil, false
	}
	if value, present := payload["echo"]; present {
		echo, ok := value.(bool)
		if !ok {
			return nil, false
		}
		completions.Echo = strconv.AppendBool(nil, echo)
	}
	return &request.InferenceRequestBody{Completions: completions, Payload: request.PayloadMap(payload)}, true
}

func stringOrNull(value any) (string, bool) {
	s, ok := value.(string)
	return s, ok || value == nil
}

// parseConversationsEnvelope builds a /v1/conversations body and its payload from
// the request envelope. It returns false on the conditions of
// parseResponsesEnvelope.
func parseConversationsEnvelope(rawBody []byte) (*request.InferenceRequestBody, bool) {
	payload, ok := parserutil.UnmarshalStrictEnvelope(rawBody)
	if !ok {
		return nil, false
	}
	conversations := &request.ConversationsRequest{}
	if conversations.CacheSalt, ok = stringOrNull(payload[reqcommon.FieldCacheSalt]); !ok {
		return nil, false
	}
	items, _ := payload["items"].(json.RawMessage)
	if request.UnmarshalExactCase(items, &conversations.Items) != nil || len(conversations.Items) == 0 {
		return nil, false
	}
	if metadata := payload["metadata"]; metadata != nil {
		raw, _ := metadata.(json.RawMessage)
		if request.UnmarshalExactCase(raw, &conversations.Metadata) != nil {
			return nil, false
		}
	}
	return &request.InferenceRequestBody{Conversations: conversations, Payload: request.PayloadMap(payload)}, true
}

// parseSpeechEnvelope builds a /v1/audio/speech body and its payload from the
// request envelope. The reference audio and the other conditioning fields share
// memory with rawBody. It returns false on the conditions of
// parseResponsesEnvelope.
func parseSpeechEnvelope(rawBody []byte) (*request.InferenceRequestBody, bool) {
	payload, ok := parserutil.UnmarshalStrictEnvelope(rawBody, envelopeRawFields[audioSpeechAPI]...)
	if !ok || payload[reqcommon.FieldInput] == nil {
		return nil, false
	}
	speech := &request.TextToSpeechRequest{}
	for key, value := range payload {
		var ok bool
		switch key {
		case reqcommon.FieldInput:
			raw, _ := value.(json.RawMessage)
			ok = raw[0] == '"'
			speech.Input = reqcommon.DecodeValidJSONString(raw, false)
		case reqcommon.FieldInstructions:
			raw, _ := value.(json.RawMessage)
			ok = raw[0] == '"' || raw[0] == 'n'
			speech.Instructions = reqcommon.DecodeValidJSONString(raw, false)
		case "ref_text":
			speech.RefText, ok = stringOrNull(value)
		case reqcommon.FieldCacheSalt:
			speech.CacheSalt, ok = stringOrNull(value)
		case "language":
			speech.Language, ok = stringOrNull(value)
		case "task_type":
			speech.TaskType, ok = stringOrNull(value)
		case "voice", "speaker":
			// speaker counts only without a voice, as in the typed decode.
			if _, hasVoice := payload["voice"]; key == "speaker" && hasVoice {
				ok = true
				break
			}
			if raw, isRaw := value.(json.RawMessage); isRaw {
				var err error
				speech.Voice, err = voiceField(raw)
				ok = err == nil
				break
			}
			speech.Voice, ok = stringOrNull(value)
		case "ref_audio":
			speech.RefAudio, ok = rawOrNull(value)
		case "ref_audio_2":
			speech.RefAudio2, ok = rawOrNull(value)
		case "references":
			speech.References, ok = rawOrNull(value)
		case "ref_audio_codes":
			speech.RefAudioCodes, ok = rawOrNull(value)
		case "extra_params":
			speech.ExtraParams, ok = rawOrNull(value)
		case "speaker_embedding":
			speech.SpeakerEmbedding, ok = rawOrNull(value)
		case "x_vector_only_mode":
			var only bool
			if only, ok = value.(bool); ok {
				speech.XVectorOnlyMode = &only
			}
			ok = ok || value == nil
		default:
			ok = true
		}
		if !ok {
			return nil, false
		}
	}
	return &request.InferenceRequestBody{TextToSpeech: speech, Payload: request.PayloadMap(payload)}, true
}

// parseAudioGenerateEnvelope builds a /v1/audio/generate body and its payload from
// the request envelope. It returns false on the conditions of
// parseResponsesEnvelope.
func parseAudioGenerateEnvelope(rawBody []byte) (*request.InferenceRequestBody, bool) {
	payload, ok := parserutil.UnmarshalStrictEnvelope(rawBody)
	if !ok {
		return nil, false
	}
	input, isString := payload[reqcommon.FieldInput].(string)
	negativePrompt, ok := stringOrNull(payload["negative_prompt"])
	if !isString || !ok {
		return nil, false
	}
	return &request.InferenceRequestBody{
		AudioGenerate: &request.AudioGenerateRequest{Input: input, NegativePrompt: negativePrompt},
		Payload:       request.PayloadMap(payload),
	}, true
}

// parseImagesGenerationsEnvelope builds a /v1/images/generations body and its
// payload from the request envelope. It returns false on the conditions of
// parseResponsesEnvelope.
func parseImagesGenerationsEnvelope(rawBody []byte) (*request.InferenceRequestBody, bool) {
	payload, ok := parserutil.UnmarshalStrictEnvelope(rawBody)
	if !ok || payload[reqcommon.FieldPrompt] == nil || payload[reqcommon.FieldPrompt] == "" {
		return nil, false
	}
	images := &request.ImagesGenerationsRequest{}
	for key, value := range payload {
		var ok bool
		switch key {
		case reqcommon.FieldPrompt:
			images.Prompt, ok = value.(string)
		case "size":
			images.Size, ok = stringOrNull(value)
		case "negative_prompt":
			images.NegativePrompt, ok = stringOrNull(value)
		case reqcommon.FieldN:
			images.N, ok = int64OrNull(value)
		case "num_inference_steps":
			images.NumInferenceSteps, ok = int64OrNull(value)
		case "layers":
			images.Layers, ok = int64OrNull(value)
		case "resolution":
			images.Resolution, ok = int64OrNull(value)
		default:
			ok = true
		}
		if !ok {
			return nil, false
		}
	}
	return &request.InferenceRequestBody{Images: images, Payload: request.PayloadMap(payload)}, true
}

func int64OrNull(value any) (*int64, bool) {
	if value == nil {
		return nil, true
	}
	number, _ := value.(json.Number)
	n, err := number.Int64()
	return &n, err == nil
}

// rawOrNull returns a value that the envelope keeps as raw JSON.
func rawOrNull(value any) (json.RawMessage, bool) {
	raw, ok := value.(json.RawMessage)
	return rawFieldOrNull(raw), ok || value == nil
}

// parseDecisionsRequest reads the routing envelope of a /v1/decisions request.
func parseDecisionsRequest(body []byte) (*fwkrh.ParseResult, error) {
	bodyMap, err := parserutil.UnmarshalEnvelope(body, reqcommon.FieldInput)
	if err != nil {
		return nil, fmt.Errorf("error unmarshaling request body: %w", err)
	}
	questions, ok := bodyMap["questions"].(json.RawMessage)
	if !ok || len(questions) == 0 || questions[0] != '[' {
		return nil, errors.New("invalid decisions request: questions must be a JSON array")
	}
	result := &request.InferenceRequestBody{
		Payload: request.PayloadMap(bodyMap),
		RawBody: body,
		// The engine renders one prompt per question, which the router cannot reproduce.
		RenderRequest: true,
	}
	if model, ok := bodyMap["model"].(string); ok {
		result.Model = model
	}
	return &fwkrh.ParseResult{Body: result, JSONValidated: true, SkipResponseProcessing: false}, nil
}

func parseMultipartFields(body []byte, headers map[string]string, kind string, visit func(string, []byte) error) error {
	return parseMultipartForm(body, headers, kind, visit, nil, nil)
}

// parseMultipartForm walks a multipart/form-data body, handing scalar fields
// to visit and file parts whose name wantFile accepts to visitFile. File parts
// no callback accepts are drained without capture.
func parseMultipartForm(body []byte, headers map[string]string, kind string, visit func(string, []byte) error,
	wantFile func(name string) bool, visitFile func(name string, media request.UploadedMedia) error) error {
	contentTypeValue, _ := headerValue(headers, reqcommon.HeaderContentType)
	mediaType, params, err := mime.ParseMediaType(contentTypeValue)
	if err != nil || mediaType != "multipart/form-data" {
		return fmt.Errorf("%s request must have a multipart/form-data content-type", kind)
	}
	boundary := params["boundary"]
	if boundary == "" {
		return fmt.Errorf("%s request: content-type is missing the multipart boundary", kind)
	}
	reader := multipart.NewReader(bytes.NewReader(body), boundary)
	var field bytes.Buffer
	for {
		part, err := reader.NextPart()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return fmt.Errorf("error reading %s multipart body: %w", kind, err)
		}
		if part.FileName() != "" {
			if visitFile == nil || wantFile == nil || !wantFile(part.FormName()) {
				if _, err := io.Copy(io.Discard, part); err != nil {
					return fmt.Errorf("error reading %s file part %q: %w", kind, part.FormName(), err)
				}
				continue
			}
			media, err := readUploadedMedia(part)
			if err != nil {
				return fmt.Errorf("error reading %s file part %q: %w", kind, part.FormName(), err)
			}
			if err := visitFile(part.FormName(), media); err != nil {
				return err
			}
			continue
		}
		field.Reset()
		if _, err := field.ReadFrom(part); err != nil {
			return fmt.Errorf("error reading %s form field %q: %w", kind, part.FormName(), err)
		}
		if err := visit(part.FormName(), field.Bytes()); err != nil {
			return err
		}
	}
}

// readUploadedMedia streams a file part into its routing-relevant properties
// without retaining the body: size, content type, a bounded head for container
// sniffing, and a hash of the full stream.
func readUploadedMedia(part *multipart.Part) (request.UploadedMedia, error) {
	media := request.UploadedMedia{ContentType: part.Header.Get(reqcommon.HeaderContentType)}
	digest := xxhash.New()
	head := make([]byte, 0, request.UploadedMediaHeadBytes)
	buf := make([]byte, 32<<10)
	for {
		n, err := part.Read(buf)
		if n > 0 {
			media.SizeBytes += int64(n)
			if _, err := digest.Write(buf[:n]); err != nil {
				return request.UploadedMedia{}, err
			}
			if len(head) < request.UploadedMediaHeadBytes {
				head = append(head, buf[:min(n, request.UploadedMediaHeadBytes-len(head))]...)
			}
		}
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return request.UploadedMedia{}, err
		}
	}
	media.Head = head
	media.Hash = digest.Sum64()
	return media, nil
}

// parseImagesEditsRequest parses a multipart/form-data /v1/images/edits request.
// Each uploaded image part, under the "image" or "image[]" form name, is an
// image-to-image conditioning input, so it is captured as UploadedMedia for
// input-cost estimation; the original body is forwarded unchanged.
func parseImagesEditsRequest(body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	images := &request.ImagesGenerationsRequest{}
	extractedBody := &request.InferenceRequestBody{
		Images:  images,
		Payload: request.RawPayload(body),
	}
	err := parseMultipartForm(body, headers, "images edits", func(name string, value []byte) error {
		switch name {
		case reqcommon.FieldModel:
			extractedBody.Model = string(value)
		case "prompt":
			images.Prompt = string(value)
		case "size":
			images.Size = string(value)
		case "negative_prompt":
			images.NegativePrompt = string(value)
		case "n":
			n, err := strconv.ParseInt(string(value), 10, 64)
			if err != nil {
				return fmt.Errorf("invalid images edits n field: %w", err)
			}
			images.N = &n
		case formFieldNumInferenceSteps:
			steps, err := strconv.ParseInt(string(value), 10, 64)
			if err != nil {
				return fmt.Errorf("invalid images edits num_inference_steps field: %w", err)
			}
			images.NumInferenceSteps = &steps
		case "layers":
			if layers, err := strconv.ParseInt(string(value), 10, 64); err == nil {
				images.Layers = &layers
			}
		case "resolution":
			if resolution, err := strconv.ParseInt(string(value), 10, 64); err == nil {
				images.Resolution = &resolution
			}
		case "stream":
			stream, err := parseFormBool(value)
			if err != nil {
				return fmt.Errorf("invalid images edits stream field: %w", err)
			}
			extractedBody.Stream = stream
		}
		return nil
	}, func(name string) bool {
		return name == "image" || name == "image[]"
	}, func(_ string, media request.UploadedMedia) error {
		images.InputImages = append(images.InputImages, media)
		return nil
	})
	if err != nil {
		return nil, err
	}
	if images.Prompt == "" {
		return nil, errors.New("invalid images edits request: must have prompt field")
	}
	return &fwkrh.ParseResult{Body: extractedBody, SkipResponseProcessing: false}, nil
}

// parseVideosRequest parses a multipart/form-data /v1/videos or /v1/videos/sync
// request. Scheduler-relevant scalar fields are read while the original body is
// forwarded unchanged.
func parseVideosRequest(body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	videos := &request.VideoGenerationRequest{NumOutputsPerPrompt: ptr.To[int64](1)}
	extractedBody := &request.InferenceRequestBody{
		Videos:  videos,
		Payload: request.RawPayload(body),
	}
	err := parseMultipartFields(body, headers, "videos", func(name string, value []byte) error {
		switch name {
		case reqcommon.FieldModel:
			extractedBody.Model = string(value)
		case "prompt":
			videos.Prompt = string(value)
		case "negative_prompt":
			videos.NegativePrompt = string(value)
		case "size":
			videos.Size = string(value)
		case "seconds":
			videos.Seconds = string(value)
		case "width", "height", "num_frames", formFieldNumInferenceSteps, "num_outputs_per_prompt", "seed":
			number, err := strconv.ParseInt(string(value), 10, 64)
			if err != nil {
				return fmt.Errorf("invalid videos %s field: %w", name, err)
			}
			switch name {
			case "width":
				videos.Width = &number
			case "height":
				videos.Height = &number
			case "num_frames":
				videos.NumFrames = &number
			case formFieldNumInferenceSteps:
				videos.NumInferenceSteps = &number
			case "num_outputs_per_prompt":
				videos.NumOutputsPerPrompt = &number
			case "seed":
				videos.Seed = &number
			}
		case "fps":
			fps, err := strconv.ParseFloat(string(value), 64)
			if err != nil {
				return fmt.Errorf("invalid videos fps field: %w", err)
			}
			if math.IsNaN(fps) || math.IsInf(fps, 0) {
				return fmt.Errorf("invalid videos fps field: %q", value)
			}
			videos.FPS = &fps
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	if videos.Prompt == "" {
		return nil, errors.New("invalid videos request: must have prompt field")
	}
	return &fwkrh.ParseResult{Body: extractedBody, SkipResponseProcessing: false}, nil
}

var errInvalidCompletionsPrompt = errors.New("invalid completions request: must have prompt field")

// decodeCompletionsPrompt populates req.Prompt from the exact-case "prompt"
// entry of bodyMap (kept raw by UnmarshalEnvelope) and verifies that either
// prompt or vLLM's prompt_embeds is non-empty.
func decodeCompletionsPrompt(req *request.CompletionsRequest, bodyMap request.PayloadMap) error {
	if rawPrompt, ok := bodyMap[reqcommon.FieldPrompt].(json.RawMessage); ok {
		if rawPrompt[0] == '"' {
			req.Prompt.Raw = reqcommon.DecodeValidJSONString(rawPrompt, false)
		} else if err := req.Prompt.UnmarshalJSON(rawPrompt); err != nil {
			return requestBodyDecodeError(err, "completions", errInvalidCompletionsPrompt)
		}
	}
	embeds := bodyMap["prompt_embeds"]
	req.HasPromptEmbeds = embeds != nil
	if raw, ok := embeds.(json.RawMessage); ok && len(raw) >= 2 && raw[0] == '[' {
		req.HasPromptEmbeds = len(bytes.TrimSpace(raw[1:len(raw)-1])) > 0
	}
	if req.Prompt.IsEmpty() && !req.HasPromptEmbeds {
		return errInvalidCompletionsPrompt
	}
	return nil
}

// parseTranscriptionsRequest parses a multipart/form-data /v1/audio/transcriptions
// or /v1/audio/translations request. The audio file part drives the engine's
// cost, so it is captured as UploadedMedia for input-cost estimation; the
// engine is authoritative for the required file field, and the original body is
// forwarded unchanged.
func parseTranscriptionsRequest(apiType string, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	transcriptions := &request.TranscriptionRequest{}
	extractedBody := &request.InferenceRequestBody{
		Transcriptions: transcriptions,
		Payload:        request.RawPayload(body),
	}
	err := parseMultipartForm(body, headers, apiType, func(name string, value []byte) error {
		switch name {
		case reqcommon.FieldModel:
			extractedBody.Model = string(value)
		case "prompt":
			transcriptions.Prompt = string(value)
		case "hotwords":
			transcriptions.Hotwords = string(value)
		case "max_completion_tokens":
			maxTokens, err := strconv.ParseInt(string(value), 10, 64)
			if err != nil {
				return fmt.Errorf("invalid %s max_completion_tokens field: %w", apiType, err)
			}
			extractedBody.MaxOutputTokens = &maxTokens
		case "stream":
			stream, err := parseFormBool(value)
			if err != nil {
				return fmt.Errorf("invalid %s stream field: %w", apiType, err)
			}
			extractedBody.Stream = stream
		}
		return nil
	}, func(name string) bool {
		return name == "file"
	}, func(_ string, media request.UploadedMedia) error {
		transcriptions.Audio = media
		return nil
	})
	if err != nil {
		return nil, err
	}
	return &fwkrh.ParseResult{Body: extractedBody, SkipResponseProcessing: false}, nil
}

// requestBodyDecodeError reports a JSON type error in an api request by the
// field path and the JSON value that failed to decode. Other decode errors
// return validationErr.
func requestBodyDecodeError(err error, api string, validationErr error) error {
	var syntaxErr *json.SyntaxError
	if errors.As(err, &syntaxErr) {
		return err
	}
	var typeErr *json.UnmarshalTypeError
	if errors.As(err, &typeErr) && typeErr.Field != "" {
		return &fwkrh.RequestFieldError{
			Field: typeErr.Field,
			Err: fmt.Errorf("invalid %s request: %s: cannot unmarshal %s into %s",
				api, typeErr.Field, typeErr.Value, jsonTypeName(typeErr.Type)),
		}
	}
	return validationErr
}

// jsonTypeName names t as a JSON type, so client errors do not carry Go type
// names. Scalars keep their Go kind, which states the range a number exceeded.
func jsonTypeName(t reflect.Type) string {
	if t == nil {
		return "value"
	}
	switch t.Kind() {
	case reflect.Slice, reflect.Array:
		return "array"
	case reflect.Map, reflect.Struct:
		return "object"
	default:
		return t.Kind().String()
	}
}

func validateChatCompletionsMessages(messages []request.Message) error {
	if len(messages) == 0 {
		return errors.New("chat-completions request must have at least one message")
	}
	return nil
}

// rawFieldOrNull returns nil for a raw JSON field holding a literal null, so
// it salts and fingerprints the same as an absent field.
func rawFieldOrNull(raw json.RawMessage) json.RawMessage {
	if string(raw) == "null" {
		return nil
	}
	return raw
}

// voiceField returns the voice a voice or speaker field carries: the string
// itself, or the object form's id, the two shapes the engine normalizes to one
// voice name. An object's id may be null, which the engine treats as absent.
// Empty input is an absent field.
func voiceField(raw json.RawMessage) (string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return "", nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, nil
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		return "", errors.New("invalid text to speech request: voice must be a string or an object with an id")
	}
	id, ok := obj["id"]
	if !ok {
		return "", errors.New("invalid text to speech request: a voice object must have an id")
	}
	if string(id) == "null" {
		return "", nil
	}
	if err := json.Unmarshal(id, &s); err != nil {
		return "", errors.New("invalid text to speech request: a voice object's id must be a string")
	}
	return s, nil
}

// extractResponse reads usage, completion text, and response signals in one decode.
// A type mismatch outside "usage" leaves Completion nil and does not fail usage.
func extractResponse(responseBytes []byte) (*fwkrh.ParsedResponse, error) {
	var responseBody struct {
		Usage map[string]any `json:"usage"`
		completionChoices
	}
	var completion *fwkrh.Completion
	err := json.Unmarshal(responseBytes, &responseBody)
	var typeErr *json.UnmarshalTypeError
	switch {
	case err == nil:
		completion = responseBody.completion(len(responseBytes))
	case !errors.As(err, &typeErr) || typeErr.Field == reqcommon.FieldUsage:
		return nil, err
	}
	finishReason, hasToolCalls := responseBody.responseSignals()
	return &fwkrh.ParsedResponse{
		Usage:        usageFromFields(responseBody.Usage),
		Completion:   completion,
		FinishReason: finishReason,
		HasToolCalls: hasToolCalls,
	}, nil
}

// usageFromFields converts a decoded "usage" object, or returns nil when absent.
func usageFromFields(fields map[string]any) *request.Usage {
	if fields == nil {
		return nil
	}
	tokens := usagecommon.OpenAITokens(fields)
	usage := request.Usage{
		PromptTokens:     tokens.PromptTokens,
		CompletionTokens: tokens.CompletionTokens,
		TotalTokens:      tokens.TotalTokens,
	}
	if tokens.HasCachedTokens {
		usage.PromptTokenDetails = &request.PromptTokenDetails{CachedTokens: tokens.CachedTokens}
	}
	return &usage
}

var (
	usageKey                 = []byte(`"` + reqcommon.FieldUsage + `"`)
	finishReasonKey          = []byte(`"` + reqcommon.FieldFinishReason + `"`)
	toolCallsKey             = []byte(`"` + reqcommon.FieldToolCalls + `"`)
	functionCallKey          = []byte(`"` + reqcommon.FieldFunctionCall + `"`)
	responsesCompletedBytes  = []byte(`"` + reqcommon.ResponsesEventCompleted + `"`)
	responsesIncompleteBytes = []byte(`"` + reqcommon.ResponsesEventIncomplete + `"`)
	responsesFailedBytes     = []byte(`"` + reqcommon.ResponsesEventFailed + `"`)
	jsonNull                 = []byte("null")
)

// hasNonNullStringField reports whether payload contains a JSON property key
// whose value starts with '"', skipping null values without allocating.
func hasNonNullStringField(payload, key []byte) bool {
	rest := payload
	for {
		idx := bytes.Index(rest, key)
		if idx < 0 {
			return false
		}
		rest = trimLeadingJSONSpace(rest[idx+len(key):])
		if len(rest) == 0 || rest[0] != ':' {
			continue
		}
		rest = trimLeadingJSONSpace(rest[1:])
		if len(rest) > 0 && rest[0] == '"' {
			return true
		}
	}
}

func hasToolCallMarker(payload []byte) bool {
	return bytes.Contains(payload, toolCallsKey) || bytes.Contains(payload, functionCallKey)
}

func hasResponsesTerminalMarker(payload []byte) bool {
	return bytes.Contains(payload, responsesCompletedBytes) ||
		bytes.Contains(payload, responsesIncompleteBytes) ||
		bytes.Contains(payload, responsesFailedBytes)
}

// hasUsageObject reports whether payload contains a JSON "usage" property whose
// value starts with '{'. Scanning for the quoted key checks every occurrence so
// an earlier "usage":null cannot hide a usage object later on the same line.
func hasUsageObject(payload []byte) bool {
	rest := payload
	for {
		idx := bytes.Index(rest, usageKey)
		if idx < 0 {
			return false
		}
		rest = trimLeadingJSONSpace(rest[idx+len(usageKey):])
		if len(rest) == 0 || rest[0] != ':' {
			continue
		}
		rest = trimLeadingJSONSpace(rest[1:])
		if len(rest) > 0 && rest[0] == '{' {
			return true
		}
	}
}

func trimLeadingJSONSpace(b []byte) []byte {
	i := 0
	for i < len(b) {
		switch b[i] {
		case ' ', '\t', '\r', '\n':
			i++
		default:
			return b[i:]
		}
	}
	return nil
}

// Example message if "stream_options": {"include_usage": "true"} is included in the request:
// data: {"id":"...","object":"text_completion","created":1739400043,"model":"small-segment-lora-0","choices":[],
// "usage":{"prompt_tokens":7,"total_tokens":17,"completion_tokens":10}}
//
// data: [DONE]
//
// Noticed that vLLM returns two entries in one response.
// We need to strip the `data:` prefix and next Data: [DONE] from the message to fetch response data.
//
// If include_usage is not included in the request, `data: [DONE]` is returned separately, which
// indicates end of streaming.
//
// For ResponsesAPI streaming, usage is nested in the response object of the
// terminal event, which is response.completed, response.incomplete (for example
// max_output_tokens reached) or response.failed:
//
//	event: response.completed
//	data: {"response":{"usage":{"input_tokens":31,..},...},"type":"response.completed"}
//
// It extracts usage from those three events and from "speech.audio.done".
func extractUsageStreaming(responseBytes []byte) *request.Usage {
	usage, _, _ := extractStreamingChunk(responseBytes)
	return usage
}

func extractStreamingChunk(responseBytes []byte) (usage *request.Usage, finishReason string, hasToolCalls bool) {
	// Keep the last usage and finish_reason events: a stream with continuous
	// usage stats reports cumulative usage on every chunk, so a later event in
	// the same body supersedes an earlier one.
	for line := range bytes.SplitSeq(responseBytes, []byte("\n")) {
		payload, ok := reqcommon.SSEDataPayload(bytes.TrimSuffix(line, []byte("\r")))
		if !ok || reqcommon.SSEIsDone(payload) {
			continue
		}
		if !hasUsageObject(payload) &&
			!hasNonNullStringField(payload, finishReasonKey) &&
			!hasToolCallMarker(payload) &&
			!hasResponsesTerminalMarker(payload) {
			continue
		}
		var streamResponse struct {
			Usage   json.RawMessage `json:"usage"`
			Choices []struct {
				Index        int    `json:"index"`
				FinishReason string `json:"finish_reason"`
				Delta        struct {
					ToolCalls    []json.RawMessage `json:"tool_calls"`
					FunctionCall json.RawMessage   `json:"function_call"`
				} `json:"delta"`
			} `json:"choices"`
			Item *struct {
				Type string `json:"type"`
			} `json:"item"`
			Response struct {
				Usage             json.RawMessage `json:"usage"`
				Status            string          `json:"status"`
				IncompleteDetails *struct {
					Reason string `json:"reason"`
				} `json:"incomplete_details"`
				Output []struct {
					Type string `json:"type"`
				} `json:"output"`
			} `json:"response"`
			Type string `json:"type"`
		}
		if err := json.Unmarshal(payload, &streamResponse); err != nil {
			continue
		}
		for i := range streamResponse.Choices {
			ch := &streamResponse.Choices[i]
			if ch.Index == 0 && ch.FinishReason != "" {
				finishReason = ch.FinishReason
			}
			if ch.FinishReason == reqcommon.FinishReasonToolCalls ||
				ch.FinishReason == reqcommon.FinishReasonFunctionCall ||
				len(ch.Delta.ToolCalls) > 0 ||
				hasNonNullJSON(ch.Delta.FunctionCall) {
				hasToolCalls = true
			}
		}
		if streamResponse.Item != nil && streamResponse.Item.Type == reqcommon.ResponsesItemTypeFunctionCall {
			hasToolCalls = true
		}
		// Standard ChatCompletion / vLLM usage format
		if len(streamResponse.Usage) > 0 {
			if strings.HasPrefix(streamResponse.Type, reqcommon.SpeechAudioEventPrefix) {
				if streamResponse.Type == reqcommon.SpeechAudioEventDone {
					if bytes.Equal(streamResponse.Usage, jsonNull) {
						return nil, finishReason, hasToolCalls
					}
					return extractRawUsage(streamResponse.Usage), finishReason, hasToolCalls
				}
				continue
			}
			if !bytes.Equal(streamResponse.Usage, jsonNull) {
				if parsed := extractRawUsage(streamResponse.Usage); parsed != nil {
					usage = parsed
				}
			}
		}
		// Responses API streaming format
		if reqcommon.IsResponsesTerminalEvent(streamResponse.Type) {
			if len(streamResponse.Response.Usage) > 0 && !bytes.Equal(streamResponse.Response.Usage, jsonNull) {
				if parsed := extractRawUsage(streamResponse.Response.Usage); parsed != nil {
					usage = parsed
				}
			}
			for i := range streamResponse.Response.Output {
				if streamResponse.Response.Output[i].Type == reqcommon.ResponsesItemTypeFunctionCall {
					hasToolCalls = true
					break
				}
			}
			var incompleteReason string
			if streamResponse.Response.IncompleteDetails != nil {
				incompleteReason = streamResponse.Response.IncompleteDetails.Reason
			}
			if fr := usagecommon.ResponsesStatusFinishReason(streamResponse.Response.Status, incompleteReason, hasToolCalls); fr != "" {
				finishReason = fr
			}
		}
	}
	return usage, finishReason, hasToolCalls
}
func extractRawUsage(raw json.RawMessage) *request.Usage {
	var fields map[string]any
	if err := json.Unmarshal(raw, &fields); err != nil {
		return nil
	}
	return usageFromFields(fields)
}

// parseFormBool parses a boolean form field with the values the model servers'
// form parsing (pydantic) accepts, in any letter case.
func parseFormBool(value []byte) (bool, error) {
	switch strings.ToLower(string(value)) {
	case "1", "on", "t", "true", "y", "yes":
		return true, nil
	case "0", "off", "f", "false", "n", "no":
		return false, nil
	}
	return false, fmt.Errorf("invalid boolean %q", value)
}

// applyExtraKeyCacheSalt combines SGLang's extra_key with cache_salt on OpenAI
// chat and completions routes so prefix-cache identity matches sglanghttp-parser.
// The wire payload fields remain unchanged.
func applyExtraKeyCacheSalt(apiType string, body *request.InferenceRequestBody, bodyMap request.PayloadMap) error {
	extraKey, ok := bodyMap[reqcommon.FieldExtraKey].(string)
	if !ok || extraKey == "" {
		return nil
	}
	switch apiType {
	case chatCompletionsAPI:
		composed, err := parsers.ComposeSGLangCacheSalt(extraKey, body.ChatCompletions.CacheSalt)
		if err != nil {
			return err
		}
		body.ChatCompletions.CacheSalt = composed
	case completionsAPI:
		composed, err := parsers.ComposeSGLangCacheSalt(extraKey, body.Completions.CacheSalt)
		if err != nil {
			return err
		}
		body.Completions.CacheSalt = composed
	}
	return nil
}
