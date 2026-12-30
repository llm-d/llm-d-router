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

package request

import (
	"bytes"
	"encoding/json"
	"encoding/json/jsontext"
	jsonv2 "encoding/json/v2"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
	"google.golang.org/protobuf/proto"
)

const nilStr = "<nil>"

// RequestPayload represents a strongly-typed unmarshaled request payload or raw bytes.
type RequestPayload interface {
	isRequestPayload()
	IsParsed() bool
	// AsMap returns the JSON envelope. Content may be opaque json.RawMessage;
	// use the protocol projections to inspect it.
	AsMap() (PayloadMap, bool)
}

// Marshaler is implemented by payloads that serialize themselves back to the bytes
// forwarded downstream. Payloads that do not are forwarded unchanged.
type Marshaler interface {
	Marshal() ([]byte, error)
}

// MarshalablePayload is a RequestPayload that can serialize itself back to bytes.
// Only such payloads are worth mutating, since only they are re-marshaled on repackage.
type MarshalablePayload interface {
	RequestPayload
	Marshaler
}

// PayloadMap represents a JSON request body unmarshaled into a map.
// Marshal splices json.RawMessage and *json.RawMessage values verbatim without
// re-validating their JSON syntax. Callers must store only valid JSON in raw
// values, such as values from UnmarshalEnvelope or json.Marshal.
type PayloadMap map[string]any

func (p PayloadMap) isRequestPayload()         {}
func (p PayloadMap) IsParsed() bool            { return true }
func (p PayloadMap) AsMap() (PayloadMap, bool) { return p, p != nil }
func (p PayloadMap) Marshal() ([]byte, error)  { return reqcommon.MarshalRequestBody(map[string]any(p)) }

// PayloadProto represents a gRPC request body unmarshaled into a proto.Message.
type PayloadProto struct {
	proto.Message
}

func (PayloadProto) isRequestPayload()          {}
func (PayloadProto) IsParsed() bool             { return true }
func (PayloadProto) AsMap() (PayloadMap, bool)  { return nil, false }
func (p PayloadProto) Marshal() ([]byte, error) { return grpcframe.MarshalProto(p.Message) }

// RawPayload represents an unparsed request body kept as raw bytes.
type RawPayload []byte

func (RawPayload) isRequestPayload()         {}
func (RawPayload) IsParsed() bool            { return false }
func (RawPayload) AsMap() (PayloadMap, bool) { return nil, false }

// PayloadBytes is a request body kept in its wire encoding by a parser that
// rewrites it at the byte level instead of decoding it, for example a protobuf
// message whose fields are spliced. Unlike RawPayload it implements Marshaler,
// so the director's rewrite hooks accept it. A parser that returns it must
// perform every rewrite it declares (PriorityRewriter, ModelNameRewriter) on
// the bytes themselves.
type PayloadBytes []byte

func (PayloadBytes) isRequestPayload()          {}
func (PayloadBytes) IsParsed() bool             { return true }
func (PayloadBytes) AsMap() (PayloadMap, bool)  { return nil, false }
func (p PayloadBytes) Marshal() ([]byte, error) { return p, nil }

// MultipartPayload is a multipart/form-data request body kept in its wire
// encoding, with the position of the model field in it. WithModel replaces only
// that field, so uploaded media is forwarded as received.
type MultipartPayload struct {
	Body []byte
	// ModelStart and ModelEnd delimit the value of the last model field in Body,
	// which is the one the model servers read. In a form without a model field,
	// both are the end of the last part's content.
	ModelStart, ModelEnd int
	// ModelPartHeader is the delimiter and header that open a new model part. It
	// is empty when the form has a model field.
	ModelPartHeader string
}

func (MultipartPayload) isRequestPayload()          {}
func (MultipartPayload) IsParsed() bool             { return true }
func (MultipartPayload) AsMap() (PayloadMap, bool)  { return nil, false }
func (p MultipartPayload) Marshal() ([]byte, error) { return p.Body, nil }

// WithModel returns a copy of the form whose model field is model.
func (p MultipartPayload) WithModel(model string) MultipartPayload {
	start := p.ModelStart + len(p.ModelPartHeader)
	return MultipartPayload{
		Body:       slices.Concat(p.Body[:p.ModelStart], []byte(p.ModelPartHeader+model), p.Body[p.ModelEnd:]),
		ModelStart: start,
		ModelEnd:   start + len(model),
	}
}

// InferenceRequestBody contains the request-body fields that we parse out as user input,
// to be used in forming scheduling decisions.
// An InferenceRequestBody must contain exactly one of CompletionsRequest, ChatCompletionsRequest, ResponsesRequest,
// TextToSpeechRequest, AudioGenerateRequest, ConversationsRequest, EmbeddingsRequest, GenerateRequest,
// ImagesGenerationsRequest, VideoGenerationRequest, TranscriptionRequest, or MessagesRequest.
type InferenceRequestBody struct {
	// CompletionsRequest is the representation of the OpenAI /v1/completions request body.
	Completions *CompletionsRequest `json:"completions,omitempty"`
	// ChatCompletionsRequest is the representation of the OpenAI /v1/chat/completions request body.
	ChatCompletions *ChatCompletionsRequest `json:"chat_completions,omitempty"`
	// MessagesRequest is the representation of the Claude /v1/messages request body.
	Messages *MessagesRequest `json:"messages,omitempty"`
	// ResponsesRequest is the representation of the OpenAI /v1/responses request body.
	Responses *ResponsesRequest `json:"responses,omitempty"`
	// TextToSpeechRequest is the representation of the OpenAI /v1/audio/speech request body.
	TextToSpeech *TextToSpeechRequest `json:"text_to_speech,omitempty"`
	// AudioGenerateRequest is the representation of the vLLM Omni /v1/audio/generate request body.
	AudioGenerate *AudioGenerateRequest `json:"audio_generate,omitempty"`
	// ConversationsRequest is the representation of the OpenAI /v1/conversations request body.
	Conversations *ConversationsRequest `json:"conversations,omitempty"`
	// EmbeddingsRequest is the representation of the OpenAI /v1/embeddings request body.
	Embeddings *EmbeddingsRequest `json:"embeddings,omitempty"`
	// Generate holds pre-tokenized input for native generate endpoints
	// (vLLM /inference/v1/generate and SGLang /generate).
	Generate *GenerateRequest `json:"generate,omitempty"`
	// ImagesGenerationsRequest is the representation of the OpenAI /v1/images/generations
	// or /v1/images/edits request body.
	Images *ImagesGenerationsRequest `json:"images,omitempty"`
	// Videos is the representation of the OpenAI-compatible vLLM-Omni
	// /v1/videos and /v1/videos/sync multipart request body.
	Videos *VideoGenerationRequest `json:"videos,omitempty"`
	// Transcriptions is the representation of the OpenAI-compatible
	// /v1/audio/transcriptions and /v1/audio/translations multipart request body.
	Transcriptions *TranscriptionRequest `json:"transcriptions,omitempty"`
	// Payload contains the unmarshaled request payload or raw bytes.
	// If the payload is unmarshaled, we can perform advanced processing (like prefix cache aware routing).
	// If it remains as raw bytes, such processing may not be supported.
	Payload RequestPayload `json:"-"`
	// RawBody retains the parser's JSON input for rendering: requestcontrol.Request.RawBody
	// for HTTP, or embedded HttpBody.Data for Vertex AI. Repackaging updates the
	// handler body while this snapshot remains unchanged.
	RawBody []byte `json:"-"`
	// RenderRequest bypasses token production while retaining model routing.
	RenderRequest bool `json:"-"`
	// Stream indicates whether the request specifies a streaming response (e.g., via a stream field).
	// This typically implies the model server's response will be streamed.
	Stream bool `json:"-"`

	// TokenizedRequest contains parser-derived tokenization results when available.
	// It is nil when the request was not already tokenized.
	TokenizedRequest *TokenizedRequest `json:"-"`

	// MaxOutputTokens is the client-requested cap on generated output tokens,
	// normalized across APIs (OpenAI max_tokens / max_completion_tokens, Anthropic
	// max_tokens, Responses max_output_tokens, vLLM SamplingParams.max_tokens).
	// It is nil when the client did not specify a cap. Consumers such as output
	// token estimators use it as an upper bound. Derived, not round-tripped.
	MaxOutputTokens *int64 `json:"-"`

	// OutputChoiceCount is the number of parallel chat completions. Zero
	// means a single completion. MaxOutputTokens applies to each choice.
	OutputChoiceCount int `json:"-"`

	// Model is the incoming client-facing model name extracted by the parser, empty
	// if absent. Not round-tripped; the forwarded model lives in Payload.
	Model string `json:"-"`

	// ParsedPath holds the canonical inner inference API path when a parser
	// unwraps an envelope protocol (such as Vertex AI gRPC PredictionService
	// methods) onto a standard route (for example "/v1/chat/completions" or
	// "/v1/responses"). Parsers must set this field only when a downstream proxy
	// unwraps the envelope before P/D dispatch; otherwise disagg-profile-handler
	// triggers prefill picks that pd-sidecar ignores. Empty when the wire :path
	// header already names the inference route.
	ParsedPath string `json:"-"`

	// Mutated marks that Payload's content has changed since the parser produced it, so
	// repackage knows it must re-serialize instead of forwarding the original bytes. Callers
	// that replace or edit Payload after parsing (e.g. a model-name rewrite) must set this to
	// true themselves; it is not inferred or enforced -- see MutatePayloadMap for the one
	// in-place-edit case the codebase needs today.
	Mutated bool
	// TruncatePromptTokens reports that the parsed request specifies a non-null
	// truncate_prompt_tokens parameter, including on parsers that keep Payload
	// as PayloadBytes or PayloadProto rather than PayloadMap.
	TruncatePromptTokens bool `json:"-"`
	// HasMedia reports that the parsed request carries multimodal inputs even
	// when no content hash or UUID could be extracted into MultiModalFeatures
	// (for example raw image_data on native generate endpoints).
	HasMedia bool `json:"-"`
}

// WirePayload is the body used for both rendering and forwarding.
func (b *InferenceRequestBody) WirePayload() RequestPayload {
	if !b.Mutated && b.RawBody != nil {
		return RawPayload(b.RawBody)
	}
	return b.Payload
}

// MutatePayloadMap edits Payload in place via fn when Payload is a PayloadMap, and marks the
// body Mutated in the same call so the two can't be separated by an omitted follow-up write.
// No-op (Mutated left untouched) when Payload is not a PayloadMap.
// Call only when the caller exclusively owns the body (for example in PreRequest), never
// from DataProducer.Produce, where timeout detachment may range over Payload concurrently.
func (b *InferenceRequestBody) MutatePayloadMap(fn func(PayloadMap)) {
	m, ok := b.Payload.(PayloadMap)
	if !ok {
		return
	}
	fn(m)
	b.Mutated = true
}

// ResponsePhaseView returns a new body with only the fields that response-phase
// plugins read. The request handler swaps it in once the body has been forwarded,
// so a long response does not keep the request content in memory. A new field is
// left out unless it is added here.
func (b *InferenceRequestBody) ResponsePhaseView() *InferenceRequestBody {
	return &InferenceRequestBody{
		TokenizedRequest:  b.TokenizedRequest,
		Stream:            b.Stream,
		MaxOutputTokens:   b.MaxOutputTokens,
		OutputChoiceCount: b.OutputChoiceCount,
		Model:             b.Model,
	}
}

// BytesPerToken is the average number of request bytes per prompt token, used
// to estimate token counts without a tokenizer. The tokenizer's estimate
// backend packs this many bytes into each pseudo-token, so its counts agree
// with byte-based estimates.
const BytesPerToken = 4

// TokenizedRequest contains the result of tokenizing the request prompt.
// It is consumed by scheduling and request-control plugins that benefit from
// actual token data such as prefix-cache awareness.
type TokenizedRequest struct {
	// Prompts holds the per-prompt token data. Single-prompt requests (chat,
	// generate, single-string completions) use a length-1 slice. Multi-string
	// completions use one entry per prompt string.
	Prompts []PromptTokens
	// CacheSalt isolates prefix caches across requests. Populated by the token-producer.
	CacheSalt string
	// LegacyTranslated marks prompts produced by the token-producer's Go-side
	// legacy /v1/messages or /v1/responses translation rather than by the
	// backend renderer. Those translations do not guarantee token parity with
	// what vLLM renders from the client's request (they drop fields like
	// thinking, reasoning and tool_choice), so consumers must not forward the
	// IDs as authoritative.
	LegacyTranslated bool
	// PromptTokenScale maps byte-estimated pseudo-tokens in Prompts to estimated
	// real engine prompt tokens when token-producer's estimate calibration is
	// enabled. Non-positive or non-finite values mean both unscaled (1.0) and
	// ineligible for calibration observation (for example pre-tokenized,
	// multimodal, truncated, or non-LLM requests). Read via
	// EffectivePromptTokenScale.
	PromptTokenScale float64
}

// PromptTokens bundles the token IDs and multimodal features for a single
// prompt in the request. Aliased to reqcommon.PromptTokens so Coordinator and
// EPP share one type across in-process context boundaries without copying.
type PromptTokens = reqcommon.PromptTokens

// NewTokenizedRequest builds one PromptTokens entry per token-ID array.
func NewTokenizedRequest(arrays [][]uint32) *TokenizedRequest {
	prompts := make([]PromptTokens, len(arrays))
	for i, ids := range arrays {
		prompts[i] = PromptTokens{TokenIDs: ids}
	}
	return &TokenizedRequest{Prompts: prompts}
}

// TokenCount returns the total number of tokens across all prompts.
func (tp *TokenizedRequest) TokenCount() int {
	if tp == nil {
		return 0
	}
	n := 0
	for _, p := range tp.Prompts {
		n += len(p.TokenIDs)
	}
	return n
}

// MaxPromptTokenCount returns the token count of the longest prompt. A model
// server checks each prompt of a multi-prompt request against its maximum
// model length separately.
func (tp *TokenizedRequest) MaxPromptTokenCount() int {
	if tp == nil {
		return 0
	}
	n := 0
	for _, p := range tp.Prompts {
		n = max(n, len(p.TokenIDs))
	}
	return n
}

// EffectivePromptTokenScale returns PromptTokenScale when finite and positive,
// or 1.0 otherwise.
func (tp *TokenizedRequest) EffectivePromptTokenScale() float64 {
	if tp == nil || tp.PromptTokenScale <= 0 || math.IsNaN(tp.PromptTokenScale) || math.IsInf(tp.PromptTokenScale, 0) {
		return 1.0
	}
	return tp.PromptTokenScale
}

// MultiModalFeature holds all data needed for prefix-cache scoring of a single
// multimodal item. Aliased to reqcommon.MultiModalFeature so Coordinator and
// EPP share one slice element type without copying.
type MultiModalFeature = reqcommon.MultiModalFeature

// Prompt represents the prompt field in a /v1/completions request.
// Per the OpenAI spec it can be a string, an array of strings, an array of
// integers (token IDs), or an array of arrays of integers (multiple prompts
// as token IDs).
// See https://platform.openai.com/docs/api-reference/completions/create#completions-create-prompt
type Prompt struct {
	Raw      string
	Strings  []string
	TokenIDs [][]uint32
}

type arrayInputResult struct {
	Strings  []string
	TokenIDs [][]uint32
}

func parseTokenIDs(v []any, errorPrefix string) ([]uint32, error) {
	ids, err := reqcommon.ParseTokenIDs(v)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", errorPrefix, err)
	}
	return ids, nil
}

func parseArrayInput(v []any, errorPrefix string) (arrayInputResult, error) {
	if len(v) == 0 {
		return arrayInputResult{}, nil
	}
	switch v[0].(type) {
	case string:
		strings := make([]string, len(v))
		for i, val := range v {
			str, ok := val.(string)
			if !ok {
				return arrayInputResult{}, fmt.Errorf("%s: mixed types in array", errorPrefix)
			}
			strings[i] = str
		}
		return arrayInputResult{Strings: strings}, nil
	case float64:
		ids, err := parseTokenIDs(v, errorPrefix)
		if err != nil {
			return arrayInputResult{}, err
		}
		return arrayInputResult{TokenIDs: [][]uint32{ids}}, nil
	case []any:
		arrays := make([][]uint32, len(v))
		for i, elem := range v {
			inner, ok := elem.([]any)
			if !ok {
				return arrayInputResult{}, fmt.Errorf("%s: mixed types in array", errorPrefix)
			}
			if len(inner) == 0 {
				return arrayInputResult{}, fmt.Errorf("%s: empty sub-array at index %d", errorPrefix, i)
			}
			ids, err := parseTokenIDs(inner, errorPrefix)
			if err != nil {
				return arrayInputResult{}, err
			}
			arrays[i] = ids
		}
		return arrayInputResult{TokenIDs: arrays}, nil
	default:
		return arrayInputResult{}, fmt.Errorf("%s: unsupported array element type", errorPrefix)
	}
}

func (p *Prompt) UnmarshalJSON(data []byte) error {
	*p = Prompt{}
	tokenIDs, ok, err := parseCanonicalTokenIDArrays(data)
	if ok {
		p.TokenIDs = tokenIDs
		return nil
	}
	if err != nil {
		// The scanner read far enough to know data opens with a number:
		// the []any decode below rejects the same element with this error, so
		// return it without the decode's per-token allocation.
		return fmt.Errorf("prompt: %w", err)
	}

	var raw any
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}

	switch v := raw.(type) {
	case nil:
		return nil
	case string:
		p.Raw = v
		return nil
	case []any:
		res, err := parseArrayInput(v, "prompt")
		if err != nil {
			return err
		}
		p.Strings = res.Strings
		p.TokenIDs = res.TokenIDs
		return nil
	default:
		return errors.New("prompt: must be a string or an array")
	}
}

func (p Prompt) TokenCountHint() int {
	if len(p.TokenIDs) > 0 {
		n := 0
		for _, ids := range p.TokenIDs {
			n += len(ids)
		}
		return n
	}
	return -1
}

func (p Prompt) MarshalJSON() ([]byte, error) {
	if p.Raw != "" {
		return json.Marshal(p.Raw)
	}
	if p.Strings != nil {
		return json.Marshal(p.Strings)
	}
	if p.TokenIDs != nil {
		return json.Marshal(p.TokenIDs)
	}
	return json.Marshal("")
}

func (p Prompt) PlainText() string {
	if p.Raw != "" {
		return p.Raw
	}
	return strings.Join(p.Strings, " ")
}

func (p Prompt) IsEmpty() bool {
	return p.Raw == "" && len(p.Strings) == 0 && len(p.TokenIDs) == 0
}

// CompletionsRequest is a structured representation of the fields we parse out of the /v1/completions request
// body. For detailed body fields, please refer to https://platform.openai.com/docs/api-reference/completions.
// This struct includes fields usable for plugins and scheduling decisions - and not the entire
// API spec.
type CompletionsRequest struct {
	// Prompt is the prompt(s) sent in the request body.
	Prompt Prompt `json:"prompt"`
	// HasPromptEmbeds reports whether the request includes embedding input.
	HasPromptEmbeds bool `json:"-"`
	// CacheSalt is an optional request parameter to isolate prefix caches for security reasons.
	CacheSalt string `json:"cache_salt,omitempty"`
	// Echo is kept raw so a malformed value does not fail request parsing.
	Echo json.RawMessage `json:"echo,omitempty"`
}

// EchoDisabled reports whether the request leaves echo unset or sets it to false.
func (r *CompletionsRequest) EchoDisabled() bool {
	e := bytes.TrimSpace(r.Echo)
	return len(e) == 0 || bytes.Equal(e, []byte("false")) || bytes.Equal(e, []byte("null"))
}

func (r *CompletionsRequest) String() string {
	if r == nil {
		return nilStr
	}

	return fmt.Sprintf("{PromptLength: %d}", len(r.Prompt.PlainText()))
}

// ChatCompletionsRequest is a structured representation of the fields we parse out of the v1/chat/completions
// request body. For detailed body fields, please refer to https://platform.openai.com/docs/api-reference/chat.
// This struct includes fields usable for plugins and scheduling decisions - and not the entire
// API spec.
type ChatCompletionsRequest struct {
	// messages backs Messages. json.Marshal omits it.
	messages Lazy[[]Message]
	/* parameters from the official OpenAI chat-completions API */
	// Tools holds each tool definition as the raw JSON the client sent. The
	// EPP only checks tools for presence or forwards them, so their nested
	// JSON Schema is not decoded. A non-array tools value is rejected.
	// Code that needs tool definitions as values should go through one shared
	// method that decodes them once and caches the result, rather than each
	// plugin decoding Tools on its own.
	Tools []json.RawMessage `json:"tools,omitempty"`
	// Modalities is the client-requested output modality list, e.g.
	// ["text", "audio"]. An absent field means the backend default, which for
	// some engines includes audio.
	Modalities []string `json:"modalities,omitempty"`
	/* parameters from the HuggingFace transformers chat-templates API */
	// Documents holds each document as raw JSON, for the same reason as Tools.
	Documents                 []json.RawMessage `json:"documents,omitempty"`
	ChatTemplate              string            `json:"chat_template,omitempty"`
	ReturnAssistantTokensMask bool              `json:"return_assistant_tokens_mask,omitempty"`
	ContinueFinalMessage      bool              `json:"continue_final_message,omitempty"`
	AddGenerationPrompt       bool              `json:"add_generation_prompt,omitempty"`
	ChatTemplateKWArgs        map[string]any    `json:"chat_template_kwargs,omitempty"`
	// CacheSalt is an optional request parameter to isolate prefix caches for security reasons.
	CacheSalt string `json:"cache_salt,omitempty"`
}

// Messages returns the request's messages, or nil if they are not set. It is
// safe for concurrent use. All calls share one slice, so callers must not
// modify it.
func (r *ChatCompletionsRequest) Messages() []Message {
	return r.messages.Get()
}

// WithMessages sets the value that Messages returns.
func (r *ChatCompletionsRequest) WithMessages(messages []Message) *ChatCompletionsRequest {
	r.messages = NewLazy(messages)
	return r
}

// WithLazyMessages makes the first call to Messages run load, once, and return
// its result.
func (r *ChatCompletionsRequest) WithLazyMessages(load func() []Message) *ChatCompletionsRequest {
	r.messages = NewLazyFunc(load)
	return r
}

// UnmarshalJSON decodes every field, including messages, with the key matching
// of UnmarshalExactCase.
func (r *ChatCompletionsRequest) UnmarshalJSON(data []byte) error {
	type fields ChatCompletionsRequest
	var decoded struct {
		fields
		Messages []Message `json:"messages"`
	}
	if err := UnmarshalExactCase(data, &decoded); err != nil {
		return err
	}
	*r = ChatCompletionsRequest(decoded.fields)
	r.WithMessages(decoded.Messages)
	return nil
}

func (r *ChatCompletionsRequest) String() string {
	if r == nil {
		return nilStr
	}

	messagesLen := 0
	for _, msg := range r.Messages() {
		messagesLen += len(msg.Content.PlainText())
	}
	return fmt.Sprintf("{MessagesLength: %d}", messagesLen)
}

// ResponsesRequest represents the OpenAI /v1/responses request body structure.
// The OpenAI parser fills it from the request envelope, so a new field needs a
// case in parseResponsesEnvelope.
type ResponsesRequest struct {
	// input and instructions back the methods of the same name. json.Marshal
	// omits them.
	input        Lazy[any]
	instructions Lazy[any]
	// Tools holds the function calling tools as the raw JSON the client sent,
	// so their nested JSON Schema is not decoded on every request. It may hold
	// any JSON value, including a literal null; use HasTools to test for a
	// non-empty tools array. Code that needs tool definitions as values should
	// go through one shared method that decodes them once and caches the
	// result, rather than each plugin decoding Tools on its own.
	Tools json.RawMessage `json:"tools,omitempty"`
	// CacheSalt isolates prefix caches for security
	CacheSalt string `json:"cache_salt,omitempty"`
	// PreviousResponseID and Conversation reference server-side state holding
	// earlier turns, which Input then omits.
	PreviousResponseID string `json:"previous_response_id,omitempty"`
	Conversation       any    `json:"conversation,omitempty"`
}

// Input returns the request's input: a string, an array of conversation items,
// or nil if it is not set. It is safe for concurrent use. All calls share one
// value, so callers must not modify it.
func (r *ResponsesRequest) Input() any {
	return r.input.Get()
}

// WithInput sets the value that Input returns.
func (r *ResponsesRequest) WithInput(input any) *ResponsesRequest {
	r.input = NewLazy(input)
	return r
}

// WithRawInput makes the first call to Input decode raw. raw must be valid JSON
// with every number in the float64 range, and must not change afterwards.
func (r *ResponsesRequest) WithRawInput(raw json.RawMessage) *ResponsesRequest {
	r.input = lazyJSON(raw)
	return r
}

// Instructions returns the optional system-level guidance, usually a string, or
// nil if it is not set. It is safe for concurrent use. All calls share one value,
// so callers must not modify it.
func (r *ResponsesRequest) Instructions() any {
	return r.instructions.Get()
}

// WithInstructions sets the value that Instructions returns.
func (r *ResponsesRequest) WithInstructions(instructions any) *ResponsesRequest {
	r.instructions = NewLazy(instructions)
	return r
}

// WithRawInstructions is WithRawInput for Instructions.
func (r *ResponsesRequest) WithRawInstructions(raw json.RawMessage) *ResponsesRequest {
	r.instructions = lazyJSON(raw)
	return r
}

// lazyJSON returns a Lazy whose first Get decodes raw with encoding/json.
func lazyJSON(raw json.RawMessage) Lazy[any] {
	return NewLazyFunc(func() any {
		var value any
		_ = json.Unmarshal(raw, &value)
		return value
	})
}

// UnmarshalJSON decodes every field, including input and instructions, with the
// key matching of UnmarshalExactCase.
func (r *ResponsesRequest) UnmarshalJSON(data []byte) error {
	type fields ResponsesRequest
	var decoded struct {
		fields
		Input        any `json:"input"`
		Instructions any `json:"instructions"`
	}
	if err := UnmarshalExactCase(data, &decoded); err != nil {
		return err
	}
	*r = ResponsesRequest(decoded.fields)
	r.WithInput(decoded.Input).WithInstructions(decoded.Instructions)
	return nil
}

// HasTools reports whether the request's tools field is a JSON array with at
// least one element.
func (r *ResponsesRequest) HasTools() bool {
	return r != nil && isNonEmptyJSONArray(r.Tools)
}

// isNonEmptyJSONArray reports whether raw, a valid JSON value, is an array with
// at least one element. It reads only the delimiters, so it does not decode
// the elements.
func isNonEmptyJSONArray(raw json.RawMessage) bool {
	v := bytes.TrimSpace(raw)
	if len(v) < 2 || v[0] != '[' || v[len(v)-1] != ']' {
		return false
	}
	return len(bytes.TrimSpace(v[1:len(v)-1])) > 0
}

func (r *ResponsesRequest) String() string {
	if r == nil {
		return nilStr
	}
	return fmt.Sprintf("{InputType: %T, InstructionsType: %T}", r.Input(), r.Instructions())
}

// TextToSpeechRequest represents the fields parsed from an OpenAI /v1/audio/speech request.
type TextToSpeechRequest struct {
	// Input is the text to synthesize.
	Input string `json:"input"`
	// Instructions steers voice or style and is tokenized alongside Input.
	Instructions string `json:"instructions,omitempty"`
	// RefText is the transcript of a reference audio clip for voice cloning
	// and is tokenized alongside Input.
	RefText string `json:"ref_text,omitempty"`
	// CacheSalt isolates prefix caches for security.
	CacheSalt string `json:"cache_salt,omitempty"`
	// Voice is the speaker to synthesize with. The engine's prefix cache
	// holds a different prompt per conditioning, so the fingerprint salt
	// covers it; the token estimate does not.
	Voice string `json:"voice,omitempty"`
	// Language is the spoken language of Input.
	Language string `json:"language,omitempty"`
	// TaskType is the synthesis task the engine selects conditioning by.
	TaskType string `json:"task_type,omitempty"`
	// RefAudio is the raw reference-audio field of a voice-cloning request,
	// carried for fingerprinting only.
	RefAudio json.RawMessage `json:"ref_audio,omitempty"`
	// RefAudio2 is the raw second-speaker reference-audio field of a
	// two-speaker request, carried for fingerprinting only.
	RefAudio2 json.RawMessage `json:"ref_audio_2,omitempty"`
	// References is the raw Higgs Audio v3 reference array, which the engine
	// normalizes into ref_audio and ref_text, carried for fingerprinting only.
	References json.RawMessage `json:"references,omitempty"`
	// RefAudioCodes is the raw pre-computed reference-codes field (fish omni),
	// carried for fingerprinting only.
	RefAudioCodes json.RawMessage `json:"ref_audio_codes,omitempty"`
	// ExtraParams is the raw extra-params object, whose entries the engine's
	// adapters fold into their conditioning (indextts2's emotion settings and
	// use_random among them), carried for fingerprinting only.
	ExtraParams json.RawMessage `json:"extra_params,omitempty"`
	// SpeakerEmbedding is the raw speaker-embedding field, carried for
	// fingerprinting only.
	SpeakerEmbedding json.RawMessage `json:"speaker_embedding,omitempty"`
	// XVectorOnlyMode selects x-vector-only speaker conditioning; nil keeps
	// the engine default. Absent and false salt differently.
	XVectorOnlyMode *bool `json:"x_vector_only_mode,omitempty"`
}

func (r *TextToSpeechRequest) String() string {
	if r == nil {
		return nilStr
	}
	return fmt.Sprintf("{InputLength: %d, InstructionsLength: %d, RefTextLength: %d, Voice: %s, Language: %s, TaskType: %s}",
		len(r.Input), len(r.Instructions), len(r.RefText), r.Voice, r.Language, r.TaskType)
}

// AudioGenerateRequest represents the fields parsed from a vLLM Omni
// /v1/audio/generate request: text-to-audio generation (e.g. Stable Audio),
// distinct from /v1/audio/speech's text-to-speech.
type AudioGenerateRequest struct {
	// Input is the text prompt describing the audio to generate.
	Input string `json:"input"`
	// NegativePrompt describes what to avoid in the generated audio and is
	// encoded alongside Input for classifier-free guidance.
	NegativePrompt string `json:"negative_prompt,omitempty"`
}

func (r *AudioGenerateRequest) String() string {
	if r == nil {
		return nilStr
	}
	return fmt.Sprintf("{InputLength: %d, NegativePromptLength: %d}", len(r.Input), len(r.NegativePrompt))
}

// ConversationsRequest represents the OpenAI /v1/conversations request body structure
type ConversationsRequest struct {
	// Items is the array of conversation items (messages, files, etc.)
	Items []ConversationItem `json:"items,omitempty"`
	// Metadata provides additional context for the conversation
	Metadata map[string]any `json:"metadata,omitempty"`
	// CacheSalt isolates prefix caches for security
	CacheSalt string `json:"cache_salt,omitempty"`
}

func (c *ConversationsRequest) String() string {
	if c == nil {
		return nilStr
	}
	return fmt.Sprintf("{ItemsCount: %d}", len(c.Items))
}

// EmbeddingsInput represents the input field in a /v1/embeddings request.
// Per the OpenAI spec it can be a string, an array of strings, an array of
// integers (token IDs), or an array of arrays of integers.
type EmbeddingsInput struct {
	Raw      string
	Strings  []string
	TokenIDs [][]uint32
}

func (e *EmbeddingsInput) UnmarshalJSON(data []byte) error {
	*e = EmbeddingsInput{}
	tokenIDs, ok, err := parseCanonicalTokenIDArrays(data)
	if ok {
		e.TokenIDs = tokenIDs
		return nil
	}
	if err != nil {
		// As in Prompt.UnmarshalJSON: the []any decode below rejects the
		// same element with this error.
		return fmt.Errorf("embeddings input: %w", err)
	}

	var raw any
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}

	switch v := raw.(type) {
	case string:
		e.Raw = v
		return nil
	case []any:
		res, err := parseArrayInput(v, "embeddings input")
		if err != nil {
			return err
		}
		e.Strings = res.Strings
		e.TokenIDs = res.TokenIDs
		return nil
	default:
		return errors.New("embeddings input: must be a string or an array")
	}
}

func (e EmbeddingsInput) TokenCountHint() int {
	if len(e.TokenIDs) > 0 {
		n := 0
		for _, ids := range e.TokenIDs {
			n += len(ids)
		}
		return n
	}
	return -1
}

func (e EmbeddingsInput) PlainText() string {
	if e.Raw != "" {
		return e.Raw
	}
	return strings.Join(e.Strings, " ")
}

func (e EmbeddingsInput) IsEmpty() bool {
	return e.Raw == "" && len(e.Strings) == 0 && len(e.TokenIDs) == 0
}

// EmbeddingsRequest represents the OpenAI /v1/embeddings request body structure.
// Input can be a string or array of strings; see https://platform.openai.com/docs/api-reference/embeddings.
// vLLM also accepts chat conversations, which can carry media parts; see
// https://docs.vllm.ai/en/latest/serving/openai_compatible_server/#embeddings-api.
type EmbeddingsRequest struct {
	// Input is the text or token IDs to embed. It is empty when the request
	// carries conversations.
	Input EmbeddingsInput `json:"input,omitempty"`
	// Messages holds the conversations to embed, read from messages or, when
	// messages is absent, from an input holding conversations.
	Messages EmbeddingsMessages `json:"messages,omitempty"`
	// CacheSalt is an optional request parameter to isolate prefix caches for security reasons.
	CacheSalt string `json:"cache_salt,omitempty"`
}

// UnmarshalJSON mirrors vLLM's embeddings request union: messages takes
// precedence and input is then ignored, and an input whose items are all
// messages with a role is read as conversations.
func (e *EmbeddingsRequest) UnmarshalJSON(data []byte) error {
	type embeddingsRequest EmbeddingsRequest
	var req struct {
		embeddingsRequest
		Input json.RawMessage `json:"input"`
	}
	if err := UnmarshalExactCase(data, &req); err != nil {
		return err
	}
	*e = EmbeddingsRequest(req.embeddingsRequest)
	return e.setInput(req.Input)
}

// setInput decodes input unless the request has messages, which take its place.
func (e *EmbeddingsRequest) setInput(input json.RawMessage) error {
	if len(e.Messages) > 0 || len(input) == 0 {
		return nil
	}
	if input[0] == '"' {
		e.Input = EmbeddingsInput{Raw: reqcommon.DecodeValidJSONString(input, false)}
		return nil
	}
	if conversations, ok := conversationsInput(input); ok {
		e.Messages = conversations
		return nil
	}
	return json.Unmarshal(input, &e.Input)
}

// EmbeddingsRequestFromEnvelope builds an EmbeddingsRequest from the top-level
// fields of a body, in which input, objects and arrays are json.RawMessage values.
// It returns false if a field needs UnmarshalJSON to read it or to report its error.
func EmbeddingsRequestFromEnvelope(envelope map[string]any) (*EmbeddingsRequest, bool) {
	r := &EmbeddingsRequest{}
	switch salt := envelope["cache_salt"].(type) {
	case nil:
	case string:
		r.CacheSalt = salt
	default:
		return nil, false
	}
	switch messages := envelope["messages"].(type) {
	case nil:
	case json.RawMessage:
		if r.Messages.UnmarshalJSON(messages) != nil {
			return nil, false
		}
	default:
		return nil, false
	}
	input, _ := envelope["input"].(json.RawMessage)
	return r, r.setInput(input) == nil
}

// IsEmpty reports whether the request carries nothing to embed.
func (e EmbeddingsRequest) IsEmpty() bool {
	return e.Input.IsEmpty() && len(e.Messages) == 0
}

// EmbeddingsMessages is a list of conversations, each embedded separately. It
// unmarshals from one conversation or from an array of conversations.
type EmbeddingsMessages [][]Message

func (m *EmbeddingsMessages) UnmarshalJSON(data []byte) error {
	if string(bytes.TrimSpace(data)) == "null" {
		return nil
	}
	first, ok := firstArrayElement(data)
	if !ok {
		return errors.New("embeddings messages: must be an array")
	}
	if len(first) > 0 && first[0] == '[' {
		var batch [][]Message
		if err := UnmarshalExactCase(data, &batch); err != nil {
			return err
		}
		for i, conversation := range batch {
			if len(conversation) == 0 {
				return fmt.Errorf("embeddings messages: empty conversation at index %d", i)
			}
		}
		*m = batch
		return nil
	}
	var conversation []Message
	if err := UnmarshalExactCase(data, &conversation); err != nil {
		return err
	}
	*m = nil
	if len(conversation) > 0 {
		*m = EmbeddingsMessages{conversation}
	}
	return nil
}

// conversationsInput reads an embeddings input holding one conversation or an
// array of conversations. Every message needs a role, as in vLLM, so an array
// of other objects is left to EmbeddingsInput.
func conversationsInput(data []byte) (EmbeddingsMessages, bool) {
	first, ok := firstArrayElement(data)
	if ok && len(first) > 0 && first[0] == '[' {
		first, ok = firstArrayElement(first)
	}
	if !ok || len(first) == 0 || first[0] != '{' {
		return nil, false
	}
	var conversations EmbeddingsMessages
	if err := json.Unmarshal(data, &conversations); err != nil || len(conversations) == 0 {
		return nil, false
	}
	for _, conversation := range conversations {
		for _, message := range conversation {
			if message.Role == "" {
				return nil, false
			}
		}
	}
	return conversations, true
}

// firstArrayElement returns the bytes of a JSON array from its first element
// onward, with leading whitespace trimmed, or false when data is not an array.
func firstArrayElement(data []byte) ([]byte, bool) {
	data = bytes.TrimLeft(data, " \t\r\n")
	if len(data) == 0 || data[0] != '[' {
		return nil, false
	}
	return bytes.TrimLeft(data[1:], " \t\r\n"), true
}

func (e *EmbeddingsRequest) String() string {
	if e == nil {
		return nilStr
	}
	if len(e.Messages) > 0 {
		return fmt.Sprintf("{ConversationsCount: %d}", len(e.Messages))
	}
	return fmt.Sprintf("{InputType: %T}", e.Input)
}

// ImagesGenerationsRequest represents the OpenAI /v1/images/generations and /v1/images/edits request body
// structure.
type ImagesGenerationsRequest struct {
	// Prompt is the text description of the desired image(s).
	Prompt string `json:"prompt"`
	// N is the number of images to generate. Nil means the server default (1).
	N *int64 `json:"n,omitempty"`
	// Size is the requested image size as "WIDTHxHEIGHT" (e.g. "1024x1024").
	Size string `json:"size,omitempty"`
	// NumInferenceSteps is the number of denoising steps. Nil means the server default.
	NumInferenceSteps *int64 `json:"num_inference_steps,omitempty"`
	// Layers is the number of output layers for layered image models. Nil means
	// the server default.
	Layers *int64 `json:"layers,omitempty"`
	// Resolution is the requested resolution for layered image models, in pixels.
	// Nil means the server default.
	Resolution *int64 `json:"resolution,omitempty"`
	// NegativePrompt describes what to avoid in the generated image(s) and is
	// encoded alongside Prompt for classifier-free guidance.
	NegativePrompt string `json:"negative_prompt,omitempty"`
	// InputImages are the uploaded image parts of an images-edits request, the
	// image-to-image conditioning inputs, in form order. Empty means the request
	// carried no image part (images-generations requests never do).
	InputImages []UploadedMedia `json:"-"`
}

// UnmarshalJSON accepts integer resolution and layer values and ignores other
// representations, so requests for backends that use those fields differently
// remain forwardable.
func (i *ImagesGenerationsRequest) UnmarshalJSON(data []byte) error {
	type imageRequest ImagesGenerationsRequest
	aux := struct {
		*imageRequest
		Resolution json.RawMessage `json:"resolution"`
		Layers     json.RawMessage `json:"layers"`
	}{imageRequest: (*imageRequest)(i)}
	if err := UnmarshalExactCase(data, &aux); err != nil {
		return err
	}
	i.Resolution = optionalInt64(aux.Resolution)
	i.Layers = optionalInt64(aux.Layers)
	return nil
}

func optionalInt64(raw json.RawMessage) *int64 {
	if len(raw) == 0 || bytes.Equal(raw, []byte("null")) {
		return nil
	}
	var n int64
	if err := json.Unmarshal(raw, &n); err == nil {
		return &n
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		if v, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64); err == nil {
			return &v
		}
	}
	return nil
}

func (i *ImagesGenerationsRequest) String() string {
	if i == nil {
		return nilStr
	}
	return fmt.Sprintf("{PromptLength: %d, Size: %s, N: %v, NumInferenceSteps: %v, Layers: %v, Resolution: %v, NegativePromptLength: %d}",
		len(i.Prompt), i.Size, i.N, i.NumInferenceSteps, derefInt(i.Layers), derefInt(i.Resolution), len(i.NegativePrompt))
}

// ParseResolution splits a "WIDTHxHEIGHT" value into pixel dimensions, returning
// zeros when the value is empty or malformed.
func ParseResolution(s string) (width, height int64) {
	i := strings.IndexAny(s, "xX")
	if i <= 0 {
		return 0, 0
	}
	w, err := strconv.ParseInt(strings.TrimSpace(s[:i]), 10, 64)
	if err != nil || w <= 0 {
		return 0, 0
	}
	h, err := strconv.ParseInt(strings.TrimSpace(s[i+1:]), 10, 64)
	if err != nil || h <= 0 {
		return 0, 0
	}
	return w, h
}

// derefInt formats an optional integer pointer for logging without
// dereferencing a nil, so String stays safe on a partially populated request.
func derefInt(v *int64) string {
	if v == nil {
		return nilStr
	}
	return strconv.FormatInt(*v, 10)
}

// derefFloat formats an optional float pointer for logging without
// dereferencing a nil, so String stays safe on a partially populated request.
func derefFloat(v *float64) string {
	if v == nil {
		return nilStr
	}
	return strconv.FormatFloat(*v, 'g', -1, 64)
}

// VideoGenerationRequest represents the OpenAI-compatible vLLM-Omni
// /v1/videos and /v1/videos/sync request body. Both endpoints are served by the
// same handler and accept multipart/form-data, so they share this shape.
// Omitted fields stay nil rather than defaulting to zero, except
// NumOutputsPerPrompt, which the backend always fills with 1.
type VideoGenerationRequest struct {
	// Prompt is the text description of the desired video. Required.
	Prompt string `json:"prompt"`
	// NegativePrompt describes what to avoid in the generated video.
	NegativePrompt string `json:"negative_prompt,omitempty"`
	// Size is the requested output size as "WIDTHxHEIGHT" (e.g. "1280x720").
	Size string `json:"size,omitempty"`
	// Width and Height are the output dimensions in pixels.
	Width  *int64 `json:"width,omitempty"`
	Height *int64 `json:"height,omitempty"`
	// NumFrames is the number of frames to generate. Nil means the backend
	// derives it from the model default or from seconds and fps.
	NumFrames *int64 `json:"num_frames,omitempty"`
	// FPS is the output frame rate. Nil means the backend default of 24.
	FPS *float64 `json:"fps,omitempty"`
	// Seconds is the requested clip duration in seconds, as a string of digits.
	Seconds string `json:"seconds,omitempty"`
	// NumInferenceSteps is the number of diffusion steps. Nil means the model default.
	NumInferenceSteps *int64 `json:"num_inference_steps,omitempty"`
	// NumOutputsPerPrompt is the number of videos to generate. The backend form
	// always supplies it, defaulting to 1.
	NumOutputsPerPrompt *int64 `json:"num_outputs_per_prompt,omitempty"`
	// Seed is the random seed for reproducibility.
	Seed *int64 `json:"seed,omitempty"`
}

func (v *VideoGenerationRequest) String() string {
	if v == nil {
		return nilStr
	}
	return fmt.Sprintf("{PromptLength: %d, Size: %s, Width: %s, Height: %s, NumFrames: %s, FPS: %s, Steps: %s, N: %s}",
		len(v.Prompt), v.Size, derefInt(v.Width), derefInt(v.Height),
		derefInt(v.NumFrames), derefFloat(v.FPS),
		derefInt(v.NumInferenceSteps), derefInt(v.NumOutputsPerPrompt))
}

// TranscriptionRequest represents the routing-relevant fields of an
// OpenAI-compatible /v1/audio/transcriptions or /v1/audio/translations
// request. Both endpoints are served by the same handler and accept
// multipart/form-data, so they share this shape. The uploaded audio and
// conditioning text drive the engine's cost; only routing-relevant fields are
// modeled here.
type TranscriptionRequest struct {
	// Prompt is the optional conditioning text.
	Prompt string `json:"prompt,omitempty"`
	// Hotwords is the optional list of important words or phrases passed to
	// the engine's ASR prompt.
	Hotwords string `json:"hotwords,omitempty"`
	// Audio carries the uploaded file part. Its zero value means the request
	// carried no file part.
	Audio UploadedMedia `json:"-"`
}

// UploadedMedia describes one uploaded multipart file part without retaining
// its body: Hash covers the full stream, SizeBytes its length, and Head its
// leading bytes for container sniffing.
type UploadedMedia struct {
	// ContentType is the file part's declared MIME type.
	ContentType string `json:"-"`
	// SizeBytes is the file part's length in bytes.
	SizeBytes int64 `json:"-"`
	// Head holds the leading bytes of the file part.
	Head []byte `json:"-"`
	// Hash is the xxhash of the file part's full byte stream.
	Hash uint64 `json:"-"`
}

// UploadedMediaHeadBytes bounds how many leading bytes of a media payload are
// retained for container sniffing: the parser captures this many bytes of an
// uploaded file part, and the estimator's dimension and duration walks read
// within it.
const UploadedMediaHeadBytes = 1024

// GenerateRequest holds pre-tokenized input for native generate endpoints
// (vLLM /inference/v1/generate and SGLang /generate). Unlike OpenAI-compatible
// endpoints, these APIs accept pre-tokenized input (token IDs).
// This struct includes fields usable for plugins and scheduling decisions.
type GenerateRequest struct {
	// TokenIDs are the pre-tokenized input token IDs.
	TokenIDs []uint32 `json:"token_ids,omitempty"`
	// Text is the prompt text when pre-tokenized token IDs are not provided.
	Text string `json:"text,omitempty"`
	// Features carries multimodal metadata (per-modality content hashes and
	// placeholder ranges) parsed out of the wire `features` block. Populated
	// by UnmarshalJSON; not itself a JSON-tagged field.
	Features *tokenization.MultiModalFeatures `json:"-"`
	// CacheSalt is an optional request parameter to isolate prefix caches for security reasons.
	CacheSalt string `json:"cache_salt,omitempty"`
}

type wirePlaceholder struct {
	Offset int `json:"offset"`
	Length int `json:"length"`
}

type wireFeatures struct {
	MMHashes       map[string][]string          `json:"mm_hashes"`
	MMPlaceholders map[string][]wirePlaceholder `json:"mm_placeholders"`
}

var errNonCanonicalTokenIDs = errors.New("non-canonical token IDs")

type generateRequestCanonicalTokenIDs struct {
	Values []uint32
	Seen   bool
}

func (t *generateRequestCanonicalTokenIDs) UnmarshalJSON(data []byte) error {
	t.Seen = true
	tokenIDs, ok, err := parseCanonicalTokenIDs(data, true)
	if ok {
		t.Values = tokenIDs
		return nil
	}
	if err != nil {
		// An array that opens with a number holds no other shape; the
		// fallback rejects the same element with this error.
		return fmt.Errorf("token_ids: %w", err)
	}
	// token_ids is one list, so an array of arrays is not a value this field
	// holds even when its numbers are readable; an empty array and a payload
	// of another shape are the fallback's to read.
	return errNonCanonicalTokenIDs
}

type generateRequestFastWire struct {
	TokenIDs  generateRequestCanonicalTokenIDs `json:"token_ids"`
	CacheSalt string                           `json:"cache_salt,omitempty"`
	Features  *wireFeatures                    `json:"features,omitempty"`
}

func (r *GenerateRequest) String() string {
	if r == nil {
		return nilStr
	}
	mmHashes := "{}"
	if r.Features != nil && len(r.Features.MMHashes) > 0 {
		keys := make([]string, 0, len(r.Features.MMHashes))
		for k := range r.Features.MMHashes {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		var sb strings.Builder
		sb.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				sb.WriteString(", ")
			}
			fmt.Fprintf(&sb, "%s:%d", k, len(r.Features.MMHashes[k]))
		}
		sb.WriteByte('}')
		mmHashes = sb.String()
	}
	return fmt.Sprintf("{TokenIDsCount: %d, MMHashes: %s}", len(r.TokenIDs), mmHashes)
}

func (r *GenerateRequest) UnmarshalJSON(data []byte) error {
	var raw generateRequestFastWire
	err := UnmarshalExactCase(data, &raw)
	if err == nil && raw.TokenIDs.Seen {
		r.CacheSalt = raw.CacheSalt
		r.TokenIDs = raw.TokenIDs.Values
		r.setGenerateRequestFeatures(raw.Features)
		return nil
	}
	// A token_ids array that opens with a number and holds an invalid element
	// is rejected the way the fallback rejects it. Return the error without
	// the []any fallback, keeping the cache_salt the decode read beside it;
	// every other error keeps the fallback.
	var invalid *invalidTokenIDsError
	if errors.As(err, &invalid) {
		r.CacheSalt = raw.CacheSalt
		return err
	}
	return r.unmarshalJSONFallback(data)
}

func (r *GenerateRequest) unmarshalJSONFallback(data []byte) error {
	var raw struct {
		TokenIDs  []any         `json:"token_ids"`
		CacheSalt string        `json:"cache_salt,omitempty"`
		Features  *wireFeatures `json:"features,omitempty"`
	}
	if err := UnmarshalExactCase(data, &raw); err != nil {
		return err
	}
	r.CacheSalt = raw.CacheSalt
	ids, err := parseTokenIDs(raw.TokenIDs, "token_ids")
	if err != nil {
		return err
	}
	r.TokenIDs = ids
	r.setGenerateRequestFeatures(raw.Features)
	return nil
}

// GenerateRequestFromEnvelope builds a GenerateRequest from token IDs that
// ScanTokenIDList has read and from the other top-level fields of the body, in
// which objects and arrays are json.RawMessage values. It returns false if a
// field needs UnmarshalJSON to read it or to report its error.
func GenerateRequestFromEnvelope(tokenIDs []uint32, envelope map[string]any) (*GenerateRequest, bool) {
	r := &GenerateRequest{TokenIDs: tokenIDs}
	switch salt := envelope["cache_salt"].(type) {
	case nil:
	case string:
		r.CacheSalt = salt
	default:
		return nil, false
	}
	switch raw := envelope["features"].(type) {
	case nil:
	case json.RawMessage:
		var features wireFeatures
		if err := UnmarshalExactCase(raw, &features); err != nil {
			return nil, false
		}
		r.setGenerateRequestFeatures(&features)
	default:
		return nil, false
	}
	return r, true
}

func (r *GenerateRequest) setGenerateRequestFeatures(features *wireFeatures) {
	if features == nil {
		return
	}
	ranges := make(map[string][]kvblock.PlaceholderRange, len(features.MMPlaceholders))
	for modality, placeholders := range features.MMPlaceholders {
		out := make([]kvblock.PlaceholderRange, len(placeholders))
		for i, placeholder := range placeholders {
			out[i] = kvblock.PlaceholderRange{Offset: placeholder.Offset, Length: placeholder.Length}
		}
		ranges[modality] = out
	}
	r.Features = &tokenization.MultiModalFeatures{
		MMHashes:       features.MMHashes,
		MMPlaceholders: ranges,
	}
}

// ConversationItem represents a single item in a conversation
type ConversationItem struct {
	// Type specifies the item type (message, file, etc.)
	Type string `json:"type,omitempty"`
	// Role specifies the role (user, assistant, system)
	Role string `json:"role,omitempty"`
	// Content contains the item content
	Content any `json:"content,omitempty"`
}

// NonEmptyJSON reports whether a JSON field is present, non-null, and not "".
type NonEmptyJSON bool

// UnmarshalJSON inspects b in place without copying the underlying slice.
func (n *NonEmptyJSON) UnmarshalJSON(b []byte) error {
	trimmed := bytes.TrimSpace(b)
	*n = NonEmptyJSON(len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) && !bytes.Equal(trimmed, []byte(`""`)))
	return nil
}

// Message represents a single message in a chat-completions request.
type Message struct {
	// Role is the message Role, optional values are 'user', 'assistant', ...
	Role string `json:"role,omitempty"`
	// Content defines text of this message
	Content Content `json:"content"`
	// ToolCalls holds each assistant tool call as the raw JSON the client sent.
	// Callers check presence or read only the function name and arguments, so
	// the full objects are not decoded into maps. A non-array tool_calls value
	// is rejected. Code that needs tool calls as values should go through one
	// shared method that decodes them once and caches the result.
	ToolCalls []json.RawMessage `json:"tool_calls,omitempty"`
	// ReasoningContent and Reasoning record whether optional replayed reasoning
	// fields are present and non-empty without copying their payloads.
	ReasoningContent NonEmptyJSON `json:"reasoning_content,omitempty"`
	Reasoning        NonEmptyJSON `json:"reasoning,omitempty"`
}

type Content struct {
	Raw        string
	Structured []ContentBlock
}

type ContentBlock struct {
	Type       string        `json:"type"`
	Text       string        `json:"text,omitempty"`
	ImageURL   ImageBlock    `json:"image_url"`
	AudioURL   AudioURLBlock `json:"audio_url"`
	InputAudio AudioBlock    `json:"input_audio"`
	VideoURL   VideoBlock    `json:"video_url"`
}

type ImageBlock struct {
	URL string `json:"url,omitempty"`
}

type AudioURLBlock struct {
	URL string `json:"url,omitempty"`
}

type AudioBlock struct {
	Data   string `json:"data,omitempty"`
	Format string `json:"format,omitempty"`
}

type VideoBlock struct {
	URL string `json:"url,omitempty"`
}

// exactCaseOptions make encoding/json/v2 read the keys of a chat content part
// the way vLLM does: with exact case (the v2 default), the last of duplicate
// keys winning, and invalid UTF-8 accepted as encoding/json accepts it.
var exactCaseOptions = jsonv2.JoinOptions(
	jsontext.AllowDuplicateNames(true),
	jsontext.AllowInvalidUTF8(true),
)

// exactCaseV1Options keep encoding/json semantics and error types but match
// object keys with exact case.
var exactCaseV1Options = jsonv2.JoinOptions(json.DefaultOptionsV1(), jsonv2.MatchCaseInsensitiveNames(false))

// UnmarshalExactCase decodes data into v as encoding/json does, with the same
// error types and fields, except that object keys match struct fields with
// exact case, as vLLM reads them. With encoding/json a case-variant key such
// as "Messages" after "messages" would replace the value vLLM serves.
func UnmarshalExactCase(data []byte, v any) error {
	return jsonv2.Unmarshal(data, v, exactCaseV1Options)
}

// UnmarshalJSON reads the keys of a part with exact case, as vLLM does.
// encoding/json matches keys case-insensitively, so a part with both "type"
// and "Type" would otherwise be read as a different part than vLLM serves.
// It takes the type of a part without one from its media field, in the order
// vLLM checks them, since vLLM serves parts such as {"image_url": "<url>"}.
func (b *ContentBlock) UnmarshalJSON(data []byte) error {
	type contentBlock ContentBlock
	if err := jsonv2.Unmarshal(data, (*contentBlock)(b), exactCaseOptions); err != nil {
		return err
	}
	if b.Type == "" {
		switch {
		case b.ImageURL.URL != "":
			b.Type = reqcommon.PartTypeImageURL
		case b.AudioURL.URL != "":
			b.Type = reqcommon.PartTypeAudioURL
		case b.InputAudio.Data != "":
			b.Type = reqcommon.PartTypeInputAudio
		case b.VideoURL.URL != "":
			b.Type = reqcommon.PartTypeVideoURL
		}
	}
	return nil
}

// UnmarshalJSON also accepts a bare URL string, which vLLM serves in a part without a type.
func (b *ImageBlock) UnmarshalJSON(data []byte) error {
	return unmarshalMediaURL(data, &b.URL)
}

// UnmarshalJSON also accepts a bare URL string, which vLLM serves in a part without a type.
func (b *AudioURLBlock) UnmarshalJSON(data []byte) error {
	return unmarshalMediaURL(data, &b.URL)
}

// UnmarshalJSON also accepts a bare URL string, which vLLM serves in a part without a type.
func (b *VideoBlock) UnmarshalJSON(data []byte) error {
	return unmarshalMediaURL(data, &b.URL)
}

func unmarshalMediaURL(data []byte, url *string) error {
	if trimmed := bytes.TrimLeft(data, " \t\r\n"); len(trimmed) > 0 && trimmed[0] == '"' {
		return json.Unmarshal(data, url)
	}
	var obj struct {
		URL string `json:"url"`
	}
	if err := jsonv2.Unmarshal(data, &obj, exactCaseOptions); err != nil {
		return err
	}
	*url = obj.URL
	return nil
}

// UnmarshalJSON accepts either a string or an array of content blocks. The first
// byte selects the format because each json.Unmarshal rescans the whole value,
// which is costly for content blocks carrying base64 media.
func (mc *Content) UnmarshalJSON(data []byte) error {
	if trimmed := bytes.TrimLeft(data, " \t\r\n"); len(trimmed) > 0 && trimmed[0] == '[' {
		var blocks []ContentBlock
		if err := json.Unmarshal(data, &blocks); err != nil {
			return errors.New("content format not supported")
		}
		mc.Structured = blocks
		return nil
	}

	var str string
	if err := json.Unmarshal(data, &str); err != nil {
		return errors.New("content format not supported")
	}
	mc.Raw = str
	return nil
}

func (mc Content) MarshalJSON() ([]byte, error) {
	if mc.Raw != "" {
		return json.Marshal(mc.Raw)
	}
	if mc.Structured != nil {
		return json.Marshal(mc.Structured)
	}
	return json.Marshal("")
}

func (mc Content) PlainText() string {
	if mc.Raw != "" {
		return mc.Raw
	}
	var sb strings.Builder
	for _, block := range mc.Structured {
		if block.Type == "text" {
			sb.WriteString(block.Text)
			sb.WriteString(" ")
		}
	}
	return sb.String()
}

// Usage counts parsed from the response body.
type Usage struct {
	PromptTokens       int                 `json:"prompt_tokens"`
	CompletionTokens   int                 `json:"completion_tokens"`
	TotalTokens        int                 `json:"total_tokens"`
	PromptTokenDetails *PromptTokenDetails `json:"prompt_tokens_details,omitempty"`
}

type PromptTokenDetails struct {
	// CachedTokens is the prompt-cache read count, counted inside PromptTokens
	// rather than added to it.
	CachedTokens int `json:"cached_tokens"`
}

// MessagesRequest is a structured representation of the fields we parse out of the /v1/messages
// request body. For detailed body fields, please refer to https://docs.anthropic.com/en/api/messages.
// This struct includes fields usable for plugins and scheduling decisions - and not the entire
// API spec. A new field needs a case in UnmarshalJSON and in parseMessagesEnvelope of the Anthropic
// parser.
type MessagesRequest struct {
	// messages, system, and tools back the methods of the same name. json.Marshal
	// omits them.
	messages Lazy[[]AnthropicMessage]
	system   Lazy[AnthropicContent]
	tools    Lazy[[]AnthropicTool]
	rawTools json.RawMessage
	// CacheSalt isolates prefix caches for security.
	CacheSalt string `json:"cache_salt,omitempty"`
}

// Messages returns the conversation messages with alternating user/assistant
// roles, or nil if they are not set. It is safe for concurrent use. All calls
// share one slice, so callers must not modify it.
func (r *MessagesRequest) Messages() []AnthropicMessage {
	return r.messages.Get()
}

// WithMessages sets the value that Messages returns.
func (r *MessagesRequest) WithMessages(messages []AnthropicMessage) *MessagesRequest {
	r.messages = NewLazy(messages)
	return r
}

// WithRawMessages makes the first call to Messages decode raw, which must decode
// without an error and must not change afterwards.
func (r *MessagesRequest) WithRawMessages(raw json.RawMessage) *MessagesRequest {
	r.messages = lazyExactCase[[]AnthropicMessage](raw)
	return r
}

// System returns the system prompt, which the Anthropic API holds in a top-level
// field instead of a message with role "system". It is safe for concurrent use.
// All calls share the content blocks, so callers must not modify them.
func (r *MessagesRequest) System() AnthropicContent {
	return r.system.Get()
}

// WithSystem sets the value that System returns.
func (r *MessagesRequest) WithSystem(system AnthropicContent) *MessagesRequest {
	r.system = NewLazy(system)
	return r
}

// WithRawSystem is WithRawMessages for System.
func (r *MessagesRequest) WithRawSystem(raw json.RawMessage) *MessagesRequest {
	r.system = lazyExactCase[AnthropicContent](raw)
	return r
}

// Tools returns the tool definitions, or nil if they are not set. It is safe for
// concurrent use. All calls share one slice, so callers must not modify it.
func (r *MessagesRequest) Tools() []AnthropicTool {
	return r.tools.Get()
}

// WithTools sets the value that Tools returns.
func (r *MessagesRequest) WithTools(tools []AnthropicTool) *MessagesRequest {
	r.tools, r.rawTools = NewLazy(tools), nil
	return r
}

// WithRawTools is WithRawMessages for Tools.
func (r *MessagesRequest) WithRawTools(raw json.RawMessage) *MessagesRequest {
	r.tools, r.rawTools = lazyExactCase[[]AnthropicTool](raw), raw
	return r
}

// RawTools returns the JSON that Tools decodes, or nil if WithTools set the
// value. Callers must not modify it.
func (r *MessagesRequest) RawTools() json.RawMessage {
	return r.rawTools
}

// lazyExactCase returns a Lazy whose first Get decodes raw with
// UnmarshalExactCase.
func lazyExactCase[T any](raw json.RawMessage) Lazy[T] {
	return NewLazyFunc(func() T {
		var value T
		_ = UnmarshalExactCase(raw, &value)
		return value
	})
}

// UnmarshalJSON decodes every field, including messages, system, and tools, with
// the key matching of UnmarshalExactCase.
func (r *MessagesRequest) UnmarshalJSON(data []byte) error {
	// Decode errors name the Go type, and the parser returns them to the client.
	type MessagesRequest struct {
		Messages  []AnthropicMessage `json:"messages"`
		System    AnthropicContent   `json:"system"`
		Tools     []AnthropicTool    `json:"tools"`
		CacheSalt string             `json:"cache_salt"`
	}
	var decoded MessagesRequest
	if err := UnmarshalExactCase(data, &decoded); err != nil {
		return err
	}
	r.WithMessages(decoded.Messages).WithSystem(decoded.System).WithTools(decoded.Tools)
	r.CacheSalt = decoded.CacheSalt
	return nil
}

// AnthropicTool is a tool definition in the Anthropic schema. InputSchema keeps
// the raw JSON bytes so the wire key order survives downstream re-serialization.
type AnthropicTool struct {
	Name         string          `json:"name"`
	Description  string          `json:"description,omitempty"`
	InputSchema  json.RawMessage `json:"input_schema,omitempty"`
	Strict       *bool           `json:"strict,omitempty"`
	DeferLoading *bool           `json:"defer_loading,omitempty"`
}

func (r *MessagesRequest) String() string {
	if r == nil {
		return nilStr
	}
	messagesLen := 0
	for _, msg := range r.Messages() {
		messagesLen += msg.Content.textLen()
	}
	return fmt.Sprintf("{MessagesLength: %d}", messagesLen)
}

type AnthropicMessage struct {
	Role    string           `json:"role"`
	Content AnthropicContent `json:"content"`
}

// AnthropicContent handles the Anthropic content format which can be either
// a plain string or an array of content blocks.
type AnthropicContent struct {
	Raw        string
	Structured []AnthropicContentBlock
}

// UnmarshalJSON accepts either a string or an array of content blocks. The first
// byte selects the format, as in Content.UnmarshalJSON. A malformed block returns
// its own decode error unwrapped, so nested content does not repeat a prefix.
func (ac *AnthropicContent) UnmarshalJSON(data []byte) error {
	if trimmed := bytes.TrimLeft(data, " \t\r\n"); len(trimmed) > 0 && trimmed[0] == '[' {
		var blocks []AnthropicContentBlock
		if err := UnmarshalExactCase(data, &blocks); err != nil {
			return err
		}
		ac.Structured = blocks
		return nil
	}
	var str string
	if err := json.Unmarshal(data, &str); err != nil {
		return errors.New("anthropic content: must be a string or an array of content blocks")
	}
	ac.Raw = str
	return nil
}

func (ac AnthropicContent) MarshalJSON() ([]byte, error) {
	if ac.Raw != "" {
		return json.Marshal(ac.Raw)
	}
	if ac.Structured != nil {
		return json.Marshal(ac.Structured)
	}
	return json.Marshal("")
}

func (ac AnthropicContent) textLen() int {
	if ac.Raw != "" {
		return len(ac.Raw)
	}
	n := 0
	for _, block := range ac.Structured {
		if block.Type == "text" {
			n += len(block.Text)
		}
	}
	return n
}

// AnthropicContentBlock is one block of an Anthropic content array. Field sets
// are disjoint per Type; Input and InputSchema keep raw JSON bytes to preserve
// the wire key order for token-faithful re-serialization.
type AnthropicContentBlock struct {
	Type string `json:"type"`
	Text string `json:"text,omitempty"`
	// Source keeps raw JSON bytes because its shape depends on Type: an object
	// for image and document blocks, a URL string for search_result blocks.
	// Read an image block's source with ImageSource.
	Source json.RawMessage `json:"source,omitempty"`
	// tool_use fields (assistant messages): the model's request to call a tool.
	ID    string          `json:"id,omitempty"`
	Name  string          `json:"name,omitempty"`
	Input json.RawMessage `json:"input,omitempty"`
	// tool_result fields (user messages): the outcome of a tool_use call.
	ToolUseID string `json:"tool_use_id,omitempty"`
	// Content keeps raw JSON bytes because its shape depends on Type: a string
	// or an array of blocks on tool_result and mcp_tool_result, an object on
	// the server tool results (web_search_tool_result_error,
	// bash_code_execution_result). Read a tool_result block's content with
	// ToolResultContent.
	Content json.RawMessage `json:"content,omitempty"`
	// thinking field (assistant messages): extended-thinking replay.
	Thinking string `json:"thinking,omitempty"`
}

type AnthropicImageSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type,omitempty"`
	Data      string `json:"data,omitempty"`
	URL       string `json:"url,omitempty"`
}

// ImageSource decodes the source of an image block. It returns nil for other
// block types, and for an image block whose source is absent or is not an
// image-source object. Each call decodes Source again, which can hold megabytes
// of base64, so call it once per block rather than inside a loop.
func (b AnthropicContentBlock) ImageSource() *AnthropicImageSource {
	if b.Type != "image" {
		return nil
	}
	var src *AnthropicImageSource
	if err := UnmarshalExactCase(b.Source, &src); err != nil {
		return nil
	}
	return src
}

// ToolResultContent decodes the content of a tool_result block, a string or
// an array of blocks. It returns the zero value for other block types and for
// a tool_result whose content is absent or does not decode. Each call decodes
// Content again, so call it once per block.
func (b AnthropicContentBlock) ToolResultContent() AnthropicContent {
	if b.Type != reqcommon.BlockTypeToolResult {
		return AnthropicContent{}
	}
	var content AnthropicContent
	if err := json.Unmarshal(b.Content, &content); err != nil {
		return AnthropicContent{}
	}
	return content
}
