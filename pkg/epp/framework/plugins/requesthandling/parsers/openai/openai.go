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
	finishReasonStop     = "stop"
	finishReasonLength   = "length"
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
// values in the payload map and, for /v1/chat/completions, the Tools and
// Documents elements and plain-ASCII media strings (image_url, audio_url, and
// video_url URLs and input_audio data). Callers must leave body unchanged while
// any of these values is in use. A plugin that keeps one beyond the request must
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

		if rawFields, ok := envelopeRawFields[apiType]; ok {
			var payload map[string]any
			payload, err = parserutil.UnmarshalEnvelope(body, rawFields...)
			bodyMap = request.PayloadMap(payload)
			extractedBody.RawBody = body
		} else if rawField := tokenInputField(extractedBody); rawField == "" {
			bodyMap = make(request.PayloadMap)
			err = parserutil.Unmarshal(body, &bodyMap)
		} else {
			var payload map[string]any
			payload, err = parserutil.UnmarshalMapWithRawField(body, rawField)
			bodyMap = request.PayloadMap(payload)
		}
		if err != nil {
			return nil, fmt.Errorf("error unmarshaling request bodyMap: %w", err)
		}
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

// envelopeRawFields lists the APIs whose payload map holds only the routing
// envelope, and the string fields each keeps opaque. Prompt content is decoded
// once into the typed body; the original bytes are forwarded unless mutated.
var envelopeRawFields = map[string][]string{
	chatCompletionsAPI: {reqcommon.FieldPrompt},
	completionsAPI:     {reqcommon.FieldPrompt},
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

func tokenInputField(body *request.InferenceRequestBody) string {
	switch {
	case body.Embeddings != nil && len(body.Embeddings.Input.TokenIDs) > 0:
		return "input"
	default:
		return ""
	}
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

// responseChoice holds the fields of one Chat Completions or Completions
// choice that response parsing reads.
type responseChoice struct {
	Text         *string `json:"text"`
	FinishReason string  `json:"finish_reason"`
}

// responseOutputItem holds the type of one Responses API output item.
type responseOutputItem struct {
	Type string `json:"type"`
}

type responseIncompleteDetails struct {
	Reason string `json:"reason"`
}

// completionChoices holds the fields of a completions response that
// ParsedResponse.Completion is built from.
type completionChoices struct {
	Object  string           `json:"object"`
	Choices []responseChoice `json:"choices"`
}

// stopReasonFromChoices aggregates response choices with the shared precedence:
// tool_call > turn_ended > unknown, independent of choice order.
func stopReasonFromChoices(choices []responseChoice) fwkrh.StopReason {
	result := fwkrh.StopReason("")
	for _, choice := range choices {
		reason := strings.TrimSpace(choice.FinishReason)
		if reason == "" {
			continue
		}
		result = fwkrh.MergeStopReason(result, parsers.NormalizeStopReason(reason), false)
	}
	return result
}

// isToolCallItemType reports whether an OpenAI Responses output item is a
// client-run tool call the parent may wait on.
func isToolCallItemType(itemType string) bool {
	switch itemType {
	case "function_call", "custom_tool_call", "local_shell_call", "computer_call", "shell_call", "apply_patch_call":
		return true
	default:
		return false
	}
}

// responsesStopReason maps a Responses API status and output list into the
// shared stop-reason vocabulary. Failed, cancelled, and incomplete responses
// are terminal and override any tool-call item.
func responsesStopReason(status string, output []responseOutputItem, incomplete responseIncompleteDetails) (fwkrh.StopReason, bool) {
	status = strings.ToLower(strings.TrimSpace(status))
	switch status {
	case "failed", "cancelled":
		return fwkrh.StopReasonUnknown, true
	case "incomplete":
		return incompleteStopReason(incomplete.Reason), true
	}
	for _, item := range output {
		if isToolCallItemType(item.Type) {
			return fwkrh.StopReasonToolCall, false
		}
	}
	switch status {
	case "":
		return "", false
	case "completed":
		return fwkrh.StopReasonTurnEnded, false
	default:
		return parsers.NormalizeStopReason(status), false
	}
}

func incompleteStopReason(reason string) fwkrh.StopReason {
	switch strings.ToLower(strings.TrimSpace(reason)) {
	case "max_output_tokens", "model_context_window_exceeded":
		return fwkrh.StopReasonTurnEnded
	default:
		return fwkrh.StopReasonUnknown
	}
}

// responsesEventStopReason maps a terminal Responses API stream event. Some
// providers omit response.status, so the event type is the fallback.
func responsesEventStopReason(eventType, status string, output []responseOutputItem, incomplete responseIncompleteDetails) (fwkrh.StopReason, bool) {
	switch eventType {
	case "response.failed":
		return fwkrh.StopReasonUnknown, true
	case "response.incomplete":
		return incompleteStopReason(incomplete.Reason), true
	}
	if reason, terminal := responsesStopReason(status, output, incomplete); reason != "" {
		return reason, terminal
	}
	if eventType == "response.completed" {
		return fwkrh.StopReasonTurnEnded, false
	}
	return "", false
}

// completion returns the text of a completions response with exactly one choice
// that finished with "stop" or "length", or nil.
func (c *completionChoices) completion(bodyLen int) *fwkrh.Completion {
	if bodyLen > maxCompletionResponseBytes || c.Object != textCompletionObject || len(c.Choices) != 1 {
		return nil
	}
	choice := c.Choices[0]
	if choice.Text == nil || (choice.FinishReason != finishReasonStop && choice.FinishReason != finishReasonLength) {
		return nil
	}
	return &fwkrh.Completion{Text: *choice.Text, FinishReason: choice.FinishReason}
}

func (p *OpenAIParser) parseStreamResponse(chunk []byte) (*fwkrh.ParsedResponse, error) {
	usage := extractUsageStreaming(chunk)
	stopReason, terminalFailure := extractStopReasonStreaming(chunk)
	return &fwkrh.ParsedResponse{
		Usage:                     usage,
		StreamedEvents:            countStreamEvents(chunk),
		StopReason:                stopReason,
		StopReasonTerminalFailure: terminalFailure,
	}, nil
}

var (
	finishReasonKey   = []byte(`"` + reqcommon.FieldFinishReason + `"`)
	finishReasonNull  = []byte("null")
	stopReasonMarkers = [][]byte{
		[]byte(`"response.completed"`),
		[]byte(`"response.incomplete"`),
		[]byte(`"response.failed"`),
		[]byte(`"function_call"`),
		[]byte(`"custom_tool_call"`),
		[]byte(`"local_shell_call"`),
		[]byte(`"computer_call"`),
		[]byte(`"shell_call"`),
		[]byte(`"apply_patch_call"`),
	}
)

// hasNonNullFinishReason scans for a finish_reason property whose value is not
// null. Chat deltas carry "finish_reason":null on every chunk, so a presence
// check is not enough to avoid decoding the per-token path.
func hasNonNullFinishReason(payload []byte) bool {
	rest := payload
	for {
		idx := bytes.Index(rest, finishReasonKey)
		if idx < 0 {
			return false
		}
		rest = trimLeadingJSONSpace(rest[idx+len(finishReasonKey):])
		if len(rest) == 0 || rest[0] != ':' {
			continue
		}
		rest = trimLeadingJSONSpace(rest[1:])
		return !bytes.HasPrefix(rest, finishReasonNull)
	}
}

func mightHaveStopReason(payload []byte) bool {
	if hasNonNullFinishReason(payload) {
		return true
	}
	for _, marker := range stopReasonMarkers {
		if bytes.Contains(payload, marker) {
			return true
		}
	}
	return false
}

// extractStopReasonStreaming decodes only events that can carry a stop reason.
func extractStopReasonStreaming(responseBytes []byte) (fwkrh.StopReason, bool) {
	result := fwkrh.StopReason("")
	terminalFailure := false
	for line := range bytes.SplitSeq(responseBytes, []byte("\n")) {
		payload, ok := reqcommon.SSEDataPayload(bytes.TrimSuffix(line, []byte("\r")))
		if !ok || reqcommon.SSEIsDone(payload) || !mightHaveStopReason(payload) {
			continue
		}
		var streamResponse struct {
			Type     string             `json:"type"`
			Choices  []responseChoice   `json:"choices"`
			Item     responseOutputItem `json:"item"`
			Response struct {
				Status            string                    `json:"status"`
				Output            []responseOutputItem      `json:"output"`
				IncompleteDetails responseIncompleteDetails `json:"incomplete_details"`
			} `json:"response"`
		}
		if err := json.Unmarshal(payload, &streamResponse); err != nil {
			continue
		}
		// Once a terminal failure is observed, later events cannot turn the
		// response back into a completed tool call.
		if terminalFailure {
			continue
		}
		if isToolCallItemType(streamResponse.Item.Type) {
			result = fwkrh.MergeStopReason(result, fwkrh.StopReasonToolCall, false)
		}
		if candidate := stopReasonFromChoices(streamResponse.Choices); candidate != "" {
			result = fwkrh.MergeStopReason(result, candidate, false)
		}
		if isResponsesTerminalEvent(streamResponse.Type) {
			candidate, terminal := responsesEventStopReason(
				streamResponse.Type,
				streamResponse.Response.Status,
				streamResponse.Response.Output,
				streamResponse.Response.IncompleteDetails,
			)
			result = fwkrh.MergeStopReason(result, candidate, terminal)
			terminalFailure = terminalFailure || terminal
		}
	}
	return result, terminalFailure
}

// countStreamEvents counts the SSE data events in a chunk, excluding the terminator. An event
// split across two chunks is counted with the half that carries the prefix; a split inside the
// prefix drops the event and a split inside the terminator counts it, both a one-event error.
func countStreamEvents(chunk []byte) int {
	count := 0
	for line := range bytes.SplitSeq(chunk, []byte("\n")) {
		payload, ok := reqcommon.SSEDataPayload(bytes.TrimSuffix(line, []byte("\r")))
		if ok && !reqcommon.SSEIsDone(payload) {
			count++
		}
	}
	return count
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
		var responses request.ResponsesRequest
		if err := request.UnmarshalExactCase(rawBody, &responses); err != nil {
			return nil, requestBodyDecodeError(err, "responses", validationErr)
		}
		if responses.Input == nil {
			return nil, validationErr
		}
		return &request.InferenceRequestBody{Responses: &responses}, nil

	case audioSpeechAPI:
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
		var embeddings request.EmbeddingsRequest
		if err := request.UnmarshalExactCase(rawBody, &embeddings); err != nil {
			return nil, requestBodyDecodeError(err, "embeddings", validationErr)
		}
		if embeddings.IsEmpty() {
			return nil, validationErr
		}
		return &request.InferenceRequestBody{Embeddings: &embeddings}, nil

	case imagesGenerationsAPI:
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
		if err := req.Prompt.UnmarshalJSON(rawPrompt); err != nil {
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

// extractResponse reads usage and completion text in one decode. A type
// mismatch outside "usage" leaves Completion nil and does not fail usage.
func extractResponse(responseBytes []byte) (*fwkrh.ParsedResponse, error) {
	var responseBody struct {
		Usage             map[string]any            `json:"usage"`
		Status            string                    `json:"status"`
		Output            []responseOutputItem      `json:"output"`
		IncompleteDetails responseIncompleteDetails `json:"incomplete_details"`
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
	stopReason := fwkrh.StopReason("")
	terminalFailure := false
	if len(responseBody.Output) > 0 || responseBody.Status != "" {
		stopReason, terminalFailure = responsesStopReason(responseBody.Status, responseBody.Output, responseBody.IncompleteDetails)
	} else {
		stopReason = stopReasonFromChoices(responseBody.Choices)
	}
	return &fwkrh.ParsedResponse{
		Usage:                     usageFromFields(responseBody.Usage),
		Completion:                completion,
		StopReason:                stopReason,
		StopReasonTerminalFailure: terminalFailure,
	}, nil
}

// usageFromFields converts a decoded "usage" object, or returns nil when absent.
func usageFromFields(fields map[string]any) *request.Usage {
	if fields == nil {
		return nil
	}

	usage := request.Usage{}

	// Chat/Completions APIs use prompt_tokens. Responses/Conversations APIs use input_tokens.
	for _, inputTokens := range []string{reqcommon.FieldPromptTokens, reqcommon.FieldInputTokens} {
		if v, ok := fields[inputTokens]; ok && v != nil {
			usage.PromptTokens, _ = usagecommon.Count(v)
			break
		}
	}

	// Chat/Completions APIs use completion_tokens. Responses/Conversations APIs use output_tokens.
	for _, outputTokens := range []string{reqcommon.FieldCompletionTokens, reqcommon.FieldOutputTokens} {
		if v, ok := fields[outputTokens]; ok && v != nil {
			usage.CompletionTokens, _ = usagecommon.Count(v)
			break
		}
	}

	// Chat/Completions APIs use prompt_tokens_details. Responses/Conversations APIs use input_tokens_details.
	for _, details := range []string{reqcommon.FieldPromptTokensDetails, reqcommon.FieldInputTokensDetails} {
		if detailsMap, ok := fields[details].(map[string]any); ok {
			if cachedTokens, ok := detailsMap[reqcommon.FieldCachedTokens]; ok {
				cached, _ := usagecommon.Count(cachedTokens)
				usage.PromptTokenDetails = &request.PromptTokenDetails{
					CachedTokens: cached,
				}
			}
		}
	}

	// total_tokens field name is consistent across all API types.
	if v, ok := fields[reqcommon.FieldTotalTokens]; ok && v != nil {
		usage.TotalTokens, _ = usagecommon.Count(v)
	}

	return &usage
}

var (
	usageKey = []byte(`"` + reqcommon.FieldUsage + `"`)
	jsonNull = []byte("null")
)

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
	// Keep the last usage event: a stream with continuous usage stats reports cumulative usage
	// on every chunk, so a later event in the same body supersedes an earlier one.
	var result *request.Usage
	lines := bytes.SplitSeq(responseBytes, []byte("\n"))
	for line := range lines {
		payload, ok := reqcommon.SSEDataPayload(bytes.TrimSuffix(line, []byte("\r")))
		if !ok {
			continue
		}
		// Skip [DONE] and chunks that carry no usage object (such as "usage":null).
		if reqcommon.SSEIsDone(payload) || !hasUsageObject(payload) {
			continue
		}
		var streamResponse struct {
			Usage    json.RawMessage `json:"usage"`
			Response struct {
				Usage json.RawMessage `json:"usage"` // Delay JSON decoding until we know we have usage data
			} `json:"response"`
			Type string `json:"type"`
		}
		if err := json.Unmarshal(payload, &streamResponse); err != nil {
			continue
		}
		// Standard ChatCompletion / vLLM usage format
		if len(streamResponse.Usage) > 0 {
			if strings.HasPrefix(streamResponse.Type, "speech.audio.") {
				if streamResponse.Type == "speech.audio.done" {
					if bytes.Equal(streamResponse.Usage, jsonNull) {
						return nil
					}
					return extractRawUsage(streamResponse.Usage)
				}
				continue
			}
			if !bytes.Equal(streamResponse.Usage, jsonNull) {
				if usage := extractRawUsage(streamResponse.Usage); usage != nil {
					result = usage
				}
			}
		}
		// Responses API streaming format
		if len(streamResponse.Response.Usage) > 0 && !bytes.Equal(streamResponse.Response.Usage, jsonNull) && isResponsesTerminalEvent(streamResponse.Type) {
			if usage := extractRawUsage(streamResponse.Response.Usage); usage != nil {
				result = usage
			}
		}
	}
	return result
}

// isResponsesTerminalEvent reports whether a Responses API stream event ends
// the stream and carries the final response. The in-progress snapshots carry a
// usage field too, with no final counts.
func isResponsesTerminalEvent(eventType string) bool {
	switch eventType {
	case "response.completed", "response.incomplete", "response.failed":
		return true
	default:
		return false
	}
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
