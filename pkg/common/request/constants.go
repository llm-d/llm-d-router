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

package request

// MaxPrefillResponseBytes bounds buffered prefill and encoder responses.
// The response only needs enough room for handoff metadata and usage.
const MaxPrefillResponseBytes = 8 << 20 // 8 MiB

const (
	RequestIDHeaderKey = "x-request-id"
	// TraceparentHeaderKey names the W3C Trace Context header that carries the
	// trace a request belongs to, inbound and on the forwarded request, and back
	// to the client when the EPP is configured to return it.
	TraceparentHeaderKey = "traceparent"
	// SessionIDHeaderKey names a client's session, the default sticky key of
	// session affinity and of the coordinator epp-split step.
	SessionIDHeaderKey = "x-session-id"
	// EPPProfileHeaderKey names the scheduling profile the EPP must run for a
	// request. The coordinator sets it on every phase call, Envoy routes on it,
	// and the header-profile-handler reads it.
	EPPProfileHeaderKey = "x-llm-d-epp-profile"
	// EPPVersionHeaderKey names the EPP version the coordinator epp-split step
	// picked for a request. The coordinator sets it on every phase call and
	// Envoy routes on it to that version's EPPs.
	EPPVersionHeaderKey = "x-llm-d-epp-version"
	// DisaggregatedRevisionHeaderKey carries the selected rollout revision
	// between phases of a disaggregated request.
	DisaggregatedRevisionHeaderKey = "x-llm-d-disagg-revision"
	// RevisionDecisionIDHeaderKey identifies requests that belong to the same
	// rollout decision. The coordinator gives every phase request of one user
	// request the same value, including parallel subrequests such as one encode
	// request per image.
	RevisionDecisionIDHeaderKey = "x-llm-d-revision-decision-id"
	// PeerTopologyHeaderKey carries the prefill endpoint's encoded topology
	// from the prefill EPP's response, through the coordinator, to the decode
	// EPP's request, for topology-affinity-filter and topology-affinity-scorer
	// running in coordinator deployments.
	PeerTopologyHeaderKey = "x-llm-d-peer-topology"
	// UnsanitizedBodyHeaderKey tells an EPP configured with
	// requestHandler.bodyFieldsSanitizationPolicy: trustCaller to still
	// sanitize the request body. The coordinator sets it on passthrough
	// requests when it does not trust its own caller, because passthrough
	// forwards bodies verbatim without parsing.
	UnsanitizedBodyHeaderKey = "x-llm-d-unsanitized-body"
	// TrustedCallerAuthHeaderKey carries a per-request HMAC-SHA256 signature
	// from a trusted internal caller such as the Coordinator. The EPP verifies
	// it before preserving router-owned body fields and removes it before
	// forwarding the request upstream.
	TrustedCallerAuthHeaderKey = "x-llm-d-trusted-caller-auth" //#nosec G101 -- HTTP header name, not a credential
	// TrustedRoutingAuthHeaderKey authenticates response headers relayed between Coordinator phases
	// and MMPlaceholderSpansHeaderKey.
	TrustedRoutingAuthHeaderKey = "x-llm-d-trusted-routing-auth" //#nosec G101 -- HTTP header name, not a credential

	SGLangOverrideBootstrapHostHeaderKey       = "x-override-bootstrap-host"
	SGLangOverrideBootstrapPortHeaderKey       = "x-override-bootstrap-port"
	SGLangOverrideBootstrapRoomHeaderKey       = "x-override-bootstrap-room"
	SGLangOverrideRoutedDPRankHeaderKey        = "x-override-routed-dp-rank"
	SGLangOverrideDisaggPrefillDPRankHeaderKey = "x-override-disagg-prefill-dp-rank"

	// DefaultFairnessID is the default fairness ID used when no ID is provided in the request.
	// This ensures that requests without explicit fairness identifiers are still grouped and managed by the Flow Control
	// system.
	DefaultFairnessID = "default-flow"

	// DefaultTenantID prefixes a composed fairness ID for a request that
	// carries a derived program root but no fairness-ID header. Such traffic
	// shares one synthetic tenant, so its programs stay addressable as a
	// group. A gateway stamping this exact tenant string shares the prefix.
	DefaultTenantID = "default-tenant"

	// HeaderContentType names the HTTP header that carries the media type of a body.
	HeaderContentType = "content-type"
	// HeaderContentEncoding names the HTTP header that lists content codings applied to a body.
	HeaderContentEncoding = "content-encoding"
	// ContentTypeJSON is the media type of JSON bodies.
	ContentTypeJSON = "application/json"
	// MediaTypeEventStream is the SSE media type without optional parameters.
	MediaTypeEventStream = "text/event-stream"
	// HeaderContentTypeOptions names the HTTP header that controls MIME sniffing of a body.
	HeaderContentTypeOptions = "x-content-type-options"
	// ContentTypeOptionsNoSniff disables MIME sniffing; http.Error sets it on every body it writes.
	ContentTypeOptionsNoSniff = "nosniff"
	// PseudoHeaderStatus names the pseudo-header Envoy reports a response's
	// status in. HeaderStatus is the bare name, which the EPP also accepts.
	PseudoHeaderStatus = ":status"
	HeaderStatus       = "status"
	// HeaderEnvoyUpstreamServiceTime is set by Envoy on a response it received
	// from the upstream, and is absent from one it wrote itself, such as the 503
	// for a connection it could not open.
	HeaderEnvoyUpstreamServiceTime = "x-envoy-upstream-service-time"

	FieldKVTransferParams = "kv_transfer_params"
	// FieldPromptTokenIDs is the kv_transfer_params field carrying
	// pre-tokenized prompt token IDs.
	FieldPromptTokenIDs       = "prompt_token_ids"
	FieldECTransferParams     = "ec_transfer_params"
	FieldECDescriptorMetadata = "metadata" // ec_transfer_params descriptor field: the item's placeholder metadata
	FieldMaxTokens            = "max_tokens"
	FieldMaxCompletionTokens  = "max_completion_tokens"
	FieldMaxOutputTokens      = "max_output_tokens" // Used by Responses API
	FieldMaxNewTokens         = "max_new_tokens"    // Used by vLLM-Omni audio/speech
	FieldMinTokens            = "min_tokens"
	FieldPrompt               = "prompt"
	FieldStream               = "stream"
	FieldStreamOptions        = "stream_options"
	FieldIncludeUsage         = "include_usage"          // stream_options field: emit a final usage-only frame
	FieldContinuousUsageStats = "continuous_usage_stats" // stream_options field: vLLM emits usage on every frame
	FieldEcho                 = "echo"
	FieldSuffix               = "suffix"
	FieldTruncatePromptTokens = "truncate_prompt_tokens" //#nosec G101 -- request field name, not a credential
	FieldTruncationSide       = "truncation_side"
	FieldAddSpecialTokens     = "add_special_tokens"
	FieldPromptEmbeds         = "prompt_embeds"
	FieldTools                = "tools"
	FieldToolChoice           = "tool_choice"
	FieldResponseFormat       = "response_format"
	FieldSamplingParams       = "sampling_params"
	FieldExtraArgs            = "extra_args"           // sampling_params field: vLLM reads kv_transfer_params from it
	FieldVLLMXArgs            = "vllm_xargs"           // vllm-rs name of extra_args, also a top-level field of the OpenAI routes
	FieldKVCacheReportMode    = "kv_cache_report_mode" // vllm_xargs / sampling_params extra_args field controlling KV event reporting mode
	FieldN                    = "n"
	FieldCacheSalt            = "cache_salt"
	FieldExtraKey             = "extra_key"
	FieldPriority             = "priority"
	FieldDoRemotePrefill      = "do_remote_prefill"
	FieldDoRemoteDecode       = "do_remote_decode"
	FieldRemoteBlockIDs       = "remote_block_ids"
	FieldRemoteEngineID       = "remote_engine_id"
	FieldRemoteHost           = "remote_host"
	FieldRemotePort           = "remote_port"
	// OffloadingConnector P2P tier roles, carried inside kv_transfer_params. The
	// role is encoded by the nesting key, named for the remote party it
	// describes: remote_decoder on the prefill request, remote_prefiller on the
	// decode request, remote_kv_source for a cached-prefix pull. Each block
	// carries its own kv_request_id.
	FieldRemoteDecoder         = "remote_decoder"
	FieldRemotePrefiller       = "remote_prefiller"
	FieldRemoteKVSource        = "remote_kv_source"
	FieldKVRequestID           = "kv_request_id"
	FieldCacheHitThreshold     = "cache_hit_threshold"
	FieldContinueFinalMessage  = "continue_final_message"
	FieldAddGenerationPrompt   = "add_generation_prompt"
	FieldPreviousResponseID    = "previous_response_id"
	FieldConversation          = "conversation"
	FieldBackground            = "background"
	FieldInput                 = "input"
	FieldInstructions          = "instructions"
	FieldContent               = "content"
	FieldFileID                = "file_id"
	FieldMessages              = "messages"
	FieldModel                 = "model"
	FieldRole                  = "role"
	FieldSystem                = "system"
	FieldText                  = "text"
	FieldType                  = "type"
	FieldURL                   = "url"
	FieldUUID                  = "uuid" // content part field vLLM keys a multimodal item's hash on
	FieldImageURL              = "image_url"
	FieldStore                 = "store"
	FieldMMProcessorKwargs     = "mm_processor_kwargs"
	FieldMediaIOKwargs         = "media_io_kwargs"
	FieldOutput                = "output"
	FieldFunctions             = "functions"
	FieldLogprobs              = "logprobs"
	FieldLogprobTokenIDs       = "logprob_token_ids" //#nosec G101 -- JSON field name, not a credential
	FieldTopLogprobs           = "top_logprobs"
	FieldReturnTokenIDs        = "return_token_ids"
	FieldUseBeamSearch         = "use_beam_search"
	FieldReturnPromptText      = "return_prompt_text"
	FieldPromptLogprobTokenIDs = "prompt_logprob_token_ids" //#nosec G101 -- JSON field name, not a credential
	FieldPromptLogprobs        = "prompt_logprobs"
	FieldPromptLogprobStart    = "prompt_logprob_start"
	FieldReasoningEffort       = "reasoning_effort"
	FieldChatTemplateKwargs    = "chat_template_kwargs"
	FieldEnableThinking        = "enable_thinking"
	FieldThinking              = "thinking" // Anthropic Messages thinking config
	FieldChatTemplateThinking  = "thinking" // chat_template_kwargs reasoning switch (DeepSeek, Granite templates)

	// FieldSkipReadingPrefixCache is the vLLM sampling_params field that sets
	// whether the engine reads its prefix cache and KV connector hits.
	FieldSkipReadingPrefixCache = "skip_reading_prefix_cache"

	// SGLang bootstrap coordination fields, carried inside kv_transfer_params.
	// The prefill pod echoes them back so the decode pod can open the bootstrap
	// channel to it.
	FieldBootstrapHost = "bootstrap_host"
	FieldBootstrapPort = "bootstrap_port"
	FieldBootstrapRoom = "bootstrap_room"
	// FieldRoutedDPRank is the SGLang request field naming the target
	// data-parallel rank of a request leg.
	FieldRoutedDPRank = "routed_dp_rank"
	// FieldDataParallelRank is SGLang's deprecated alias for routed_dp_rank.
	FieldDataParallelRank = "data_parallel_rank"
	// FieldDisaggPrefillDPRank is the SGLang request field naming the data-parallel
	// rank of the prefill worker in a P/D pair.
	FieldDisaggPrefillDPRank = "disagg_prefill_dp_rank"
)

// Role values, the strings a message's FieldRole takes.
const (
	RoleAssistant = "assistant"
)

// Choice fields of a Chat Completions or Completions response, streamed or not.
// A non-streaming chat reply holds each choice's output under FieldMessage; a
// streamed chunk holds the increment under FieldDelta.
const (
	FieldChoices      = "choices"
	FieldIndex        = "index"
	FieldFinishReason = "finish_reason"
	FieldStopReason   = "stop_reason"
	FieldToolCalls    = "tool_calls"
	FieldFunctionCall = "function_call"
	FieldMessage      = "message"
	FieldDelta        = "delta"
)

// Canonical finish_reason and stop_reason values reported by model servers.
const (
	FinishReasonStop         = "stop"
	FinishReasonLength       = "length"
	FinishReasonToolCalls    = "tool_calls"
	FinishReasonFunctionCall = "function_call"
	StopReasonToolUse        = "tool_use"
)

// Usage fields in a response body. Chat Completions and Completions report
// prompt_tokens and completion_tokens with details under prompt_tokens_details;
// Responses and Conversations report input_tokens and output_tokens with details
// under input_tokens_details. total_tokens is named the same in every API.
// Messages splits the prompt into the part served from cache and the rest, so
// input_tokens alone excludes cache_read_input_tokens and
// cache_creation_input_tokens.
const (
	FieldUsage                    = "usage"
	FieldPromptTokens             = "prompt_tokens"
	FieldCompletionTokens         = "completion_tokens"
	FieldInputTokens              = "input_tokens"
	FieldOutputTokens             = "output_tokens"
	FieldTotalTokens              = "total_tokens"
	FieldPromptTokensDetails      = "prompt_tokens_details"       //#nosec G101 -- JSON field name, not a credential
	FieldInputTokensDetails       = "input_tokens_details"        //#nosec G101 -- JSON field name, not a credential
	FieldCachedTokens             = "cached_tokens"               //#nosec G101 -- JSON field name, not a credential
	FieldCreatedCacheTokens       = "created_cache_tokens"        //#nosec G101 -- JSON field name, not a credential
	FieldCacheWriteTokens         = "cache_write_tokens"          //#nosec G101 -- JSON field name, not a credential
	FieldCacheReadInputTokens     = "cache_read_input_tokens"     //#nosec G101 -- JSON field name, not a credential
	FieldCacheCreationInputTokens = "cache_creation_input_tokens" //#nosec G101 -- JSON field name, not a credential
)

// FieldResponse wraps the response object in Responses stream events, which is
// where those events carry usage; the Messages message_start event wraps its
// object under FieldMessage the same way.
const FieldResponse = "response"

// Server-sent event framing for streamed responses. SGLang sends the bare
// marker as an event payload, the OpenAI APIs send the framed line.
const (
	SSEDataPrefix = "data: "
	SSEDoneMarker = "[DONE]"
	SSEDone       = SSEDataPrefix + SSEDoneMarker
)

// ToolChoiceNone is the tool_choice value that forbids the model from calling a tool.
const ToolChoiceNone = "none"

// Content part types, the values a content part's FieldType takes. A
// chat-completions *_url part nests its URL and options under one object keyed
// by the part type, so PartTypeImageURL and FieldImageURL hold the same string
// in different roles; a Responses input_image instead carries a bare image_url
// string with its options as siblings.
//
// The Responses input content union is input_text / input_image / input_file, so
// a Responses request carrying one of the others is refused by the model server.
// PartModality does not pre-empt that: it answers by part type alone, so such a
// part is still collected and primed. FieldFileID on an input_image, input_file
// or computer_screenshot names a Files API upload the serving engine must fetch.
const (
	PartTypeText               = "text"
	PartTypeInputText          = "input_text"
	PartTypeOutputText         = "output_text"
	PartTypeRefusal            = "refusal"
	PartTypeImageURL           = "image_url"
	PartTypeAudioURL           = "audio_url"
	PartTypeVideoURL           = "video_url"
	PartTypeInputAudio         = "input_audio"
	PartTypeInputImage         = "input_image"
	PartTypeInputFile          = "input_file"
	PartTypeComputerScreenshot = "computer_screenshot"
)

// ResponsesItemTypeMessage is the Responses input item type of a role-tagged
// message. An item that omits FieldType is a message too.
const (
	ResponsesItemTypeMessage      = "message"
	ResponsesItemTypeFunctionCall = "function_call"
)

// Anthropic Messages block types. An image block holds its image in a
// FieldSource object; a tool_result block holds the tool's output under
// FieldContent, as a string or as an array of blocks.
const (
	BlockTypeImage      = "image"
	BlockTypeToolResult = "tool_result"
	BlockTypeToolUse    = "tool_use"
)

// Anthropic Messages stream event types, the values a data line's FieldType
// takes, for the events that carry usage or response signals. message_start
// nests its usage under FieldMessage; message_delta carries FieldUsage and
// delta.stop_reason; content_block_start declares tool_use blocks under
// FieldContentBlock.
const (
	MessageEventStart             = "message_start"
	MessageEventDelta             = "message_delta"
	MessageEventContentBlockStart = "content_block_start"
	FieldContentBlock             = "content_block"
)

// Responses API stream event types, the values a data line's FieldType takes,
// for the terminal events. Each carries the final response object, with its
// usage, nested under FieldResponse.
const (
	ResponsesEventCompleted  = "response.completed"
	ResponsesEventIncomplete = "response.incomplete"
	ResponsesEventFailed     = "response.failed"
)

// Audio speech stream event types. Every event type starts with
// SpeechAudioEventPrefix, and only SpeechAudioEventDone carries the final usage.
const (
	SpeechAudioEventPrefix = "speech.audio."
	SpeechAudioEventDone   = "speech.audio.done"
)

// ThinkingTypeEnabled is the Messages thinking.type that carries a budget_tokens
// the Anthropic API requires to stay below max_tokens.
const ThinkingTypeEnabled = "enabled"

// DefaultImageMediaType is vLLM's fallback when an Anthropic base64 image
// source omits media_type.
const DefaultImageMediaType = "image/jpeg"

// Fields of an Anthropic Messages image source. A source of type
// ImageSourceTypeURL names its image by FieldURL; any other source carries
// base64 FieldData and an optional FieldMediaType.
const (
	FieldSource        = "source"
	FieldData          = "data"
	FieldMediaType     = "media_type"
	ImageSourceTypeURL = "url"
)

// Message roles a content walk tells apart.
const (
	RoleUser   = "user"
	RoleSystem = "system"
)
