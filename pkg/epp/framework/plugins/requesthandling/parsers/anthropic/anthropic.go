/*
Copyright 2025 The llm-d Authors.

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

package anthropic

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"k8s.io/utils/ptr"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	usagecommon "github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
)

const (
	AnthropicParserType = "anthropic-parser"

	messagesAPI    = "messages"
	countTokensAPI = "messages/count_tokens"
)

// The shapes of the MessagesRequest fields that are decoded when they are read.
// They must reject every value those Go types reject, because the read cannot
// report an error. A json.RawMessage field is left out, because it holds any
// value. None of those types decodes a number, so any number fits.
var (
	stringShape = &reqcommon.JSONShape{String: true}
	boolShape   = &reqcommon.JSONShape{Bool: true}

	// contentShape is the shape of request.AnthropicContent.
	contentShape = &reqcommon.JSONShape{
		String: true,
		Elem: &reqcommon.JSONShape{Fields: map[string]*reqcommon.JSONShape{
			reqcommon.FieldType: stringShape,
			reqcommon.FieldText: stringShape,
			"id":                stringShape,
			"name":              stringShape,
			"tool_use_id":       stringShape,
			"thinking":          stringShape,
		}},
	}
	// messagesShape is the shape of []request.AnthropicMessage.
	messagesShape = &reqcommon.JSONShape{Elem: &reqcommon.JSONShape{Fields: map[string]*reqcommon.JSONShape{
		reqcommon.FieldRole:    stringShape,
		reqcommon.FieldContent: contentShape,
	}}}
	// toolsShape is the shape of []request.AnthropicTool.
	toolsShape = &reqcommon.JSONShape{Elem: &reqcommon.JSONShape{Fields: map[string]*reqcommon.JSONShape{
		"name":          stringShape,
		"description":   stringShape,
		"strict":        boolShape,
		"defer_loading": boolShape,
	}}}

	fieldShapes = map[string]*reqcommon.JSONShape{
		reqcommon.FieldMessages: messagesShape,
		reqcommon.FieldSystem:   contentShape,
		reqcommon.FieldTools:    toolsShape,
	}
)

var errNoMessages = errors.New("invalid messages request: must have at least one message")

// compile-time type validation
var (
	_ fwkrh.Parser            = &AnthropicParser{}
	_ fwkrh.ModelNameRewriter = &AnthropicParser{}
)

type AnthropicParser struct {
	typedName fwkplugin.TypedName
}

func NewAnthropicParser() *AnthropicParser {
	return &AnthropicParser{
		typedName: fwkplugin.TypedName{
			Type: AnthropicParserType,
			Name: AnthropicParserType,
		},
	}
}

func (p *AnthropicParser) TypedName() fwkplugin.TypedName {
	return p.typedName
}

func (p *AnthropicParser) Claims() fwkrh.Claims {
	return fwkrh.Claims{
		Paths:     []string{messagesAPI, countTokensAPI, messagesAPI + "/render"},
		Protocols: []v1.AppProtocol{v1.AppProtocolH2C, v1.AppProtocolHTTP},
	}
}

func AnthropicParserPluginFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return NewAnthropicParser().WithName(name), nil
}

func (p *AnthropicParser) WithName(name string) *AnthropicParser {
	p.typedName.Name = name
	return p
}

// ParseRequest parses the request body and headers and returns a map representation.
//
// The json.RawMessage values in the payload map, and the messages, system, and
// tools until each is first read, point into body instead of copying it. Callers
// must leave body unchanged while any of these values is in use.
func (p *AnthropicParser) ParseRequest(_ context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	path := request.GetRequestPath(headers)
	if request.MatchPathSuffix(path, messagesAPI+"/render") {
		return parserutil.ParseRenderRequest(body)
	}

	countTokens := request.MatchPathSuffix(path, countTokensAPI)
	if !countTokens && !request.MatchPathSuffix(path, messagesAPI) {
		return nil, fmt.Errorf("unsupported API endpoint: %s", path)
	}

	// count_tokens delegates token counting to the server and passes its response
	// through, so only the envelope is read: Messages stays nil, while the model
	// still resolves and rewrites.
	var bodyMap map[string]any
	var messagesReq *request.MessagesRequest
	if !countTokens {
		var err error
		if bodyMap, messagesReq, err = parseMessagesEnvelope(body); err != nil {
			return nil, err
		}
	}
	if messagesReq == nil {
		var err error
		if bodyMap, err = parserutil.UnmarshalEnvelope(body, reqcommon.FieldSystem); err != nil {
			return nil, fmt.Errorf("error unmarshaling request body: %w", err)
		}
	}

	result := bodyFromEnvelope(bodyMap)
	result.RawBody = body
	if countTokens {
		return &fwkrh.ParseResult{Body: result, JSONValidated: true, SkipResponseProcessing: true}, nil
	}

	if messagesReq == nil {
		var err error
		if messagesReq, err = decodeMessages(body); err != nil {
			return nil, err
		}
	}
	result.Messages = messagesReq
	stream, err := reqcommon.StreamRequested(bodyMap)
	if err != nil {
		return nil, fmt.Errorf("invalid messages stream field: %w", err)
	}
	result.Stream = stream

	return &fwkrh.ParseResult{Body: result, JSONValidated: true, SkipResponseProcessing: false}, nil
}

// ParseSegments is ParseRequest for a /v1/messages body that
// reqcommon.MarshalRequestBodySegments split. It neither joins the segments nor
// scans the values that they split off. Messages, System, and Tools decode those
// values when a plugin first reads them, and the model server rejects the
// malformed ones. It returns false for a body that needs ParseRequest.
func (p *AnthropicParser) ParseSegments(segments [][]byte, headers map[string]string) (*fwkrh.ParseResult, bool) {
	if !request.MatchPathSuffix(request.GetRequestPath(headers), messagesAPI) {
		return nil, false
	}
	bodyMap, ok := parserutil.UnmarshalSegmentedEnvelope(segments, reqcommon.FieldSystem)
	if !ok {
		return nil, false
	}
	body := bodyFromEnvelope(bodyMap)
	var err error
	if body.Messages, err = messagesFromEnvelope(bodyMap); body.Messages == nil || err != nil {
		return nil, false
	}
	if body.Stream, err = reqcommon.StreamRequested(bodyMap); err != nil {
		return nil, false
	}
	return &fwkrh.ParseResult{Body: body, JSONValidated: true}, true
}

func bodyFromEnvelope(bodyMap map[string]any) *request.InferenceRequestBody {
	body := &request.InferenceRequestBody{Payload: request.PayloadMap(bodyMap)}
	if n, ok := reqcommon.OutputTokenLimit(bodyMap, reqcommon.APITypeMessages); ok {
		body.MaxOutputTokens = ptr.To(int64(n))
	}
	if model, ok := bodyMap["model"].(string); ok {
		body.Model = model
	}
	return body
}

// parseMessagesEnvelope builds a /v1/messages request and its payload in one pass
// over body, and leaves messages, system, and tools undecoded until they are read.
// The request and error are nil if the result could differ from decodeMessages,
// which then also produces the error for a body that it rejects.
func parseMessagesEnvelope(body []byte) (map[string]any, *request.MessagesRequest, error) {
	scan := func(key []byte, i int) (int, bool) {
		if shape := fieldShapes[string(key)]; shape != nil {
			return shape.Scan(body, i)
		}
		return i, true
	}
	payload, ok := parserutil.UnmarshalStrictEnvelopeFunc(body, scan, reqcommon.FieldSystem)
	if !ok {
		return nil, nil, nil
	}
	req, err := messagesFromEnvelope(payload)
	return payload, req, err
}

// messagesFromEnvelope returns a nil request and a nil error for a cache_salt of
// the wrong type, which decodeMessages rejects.
func messagesFromEnvelope(payload map[string]any) (*request.MessagesRequest, error) {
	req := &request.MessagesRequest{}
	// decodeMessages reports a cache_salt of the wrong type before empty messages.
	switch salt := payload[reqcommon.FieldCacheSalt].(type) {
	case nil:
	case string:
		req.CacheSalt = salt
	default:
		return nil, nil //nolint:nilnil
	}
	messages, ok := payload[reqcommon.FieldMessages].(json.RawMessage)
	if !ok || messages[0] != '[' || len(bytes.TrimSpace(messages[1:len(messages)-1])) == 0 {
		return nil, errNoMessages
	}
	req.WithRawMessages(messages)
	if system, ok := payload[reqcommon.FieldSystem].(json.RawMessage); ok {
		req.WithRawSystem(system)
	}
	if tools, ok := payload[reqcommon.FieldTools].(json.RawMessage); ok {
		req.WithRawTools(tools)
	}
	return req, nil
}

// decodeMessages decodes a whole /v1/messages body.
func decodeMessages(body []byte) (*request.MessagesRequest, error) {
	var req request.MessagesRequest
	if err := request.UnmarshalExactCase(body, &req); err != nil {
		var typeErr *json.UnmarshalTypeError
		if errors.As(err, &typeErr) && typeErr.Field != "" {
			err = &fwkrh.RequestFieldError{Field: typeErr.Field, Err: err}
		}
		return nil, fmt.Errorf("error parsing messages request: %w", err)
	}
	if len(req.Messages()) == 0 {
		return nil, errNoMessages
	}
	return &req, nil
}

// RewriteModelName writes the resolved model into the request payload map.
func (p *AnthropicParser) RewriteModelName(payload request.MarshalablePayload, model string) (request.MarshalablePayload, error) {
	m, ok := payload.(request.PayloadMap)
	if !ok {
		return payload, nil
	}
	m["model"] = model
	return m, nil
}

func (p *AnthropicParser) ParseResponse(_ context.Context, body []byte, headers map[string]string, _ bool) (*fwkrh.ParsedResponse, error) {
	if len(body) == 0 {
		return nil, nil //nolint:nilnil
	}
	if contentType, _ := request.HeaderValue(headers, reqcommon.HeaderContentType); reqcommon.IsEventStream(contentType) {
		return parseStreamResponse(body), nil
	}

	usage, err := extractUsage(body)
	if err != nil {
		return nil, err
	}
	return &fwkrh.ParsedResponse{Usage: usage}, nil
}

func extractUsage(responseBytes []byte) (*request.Usage, error) {
	var responseBody map[string]any
	if err := json.Unmarshal(responseBytes, &responseBody); err != nil {
		return nil, err
	}

	usg, ok := responseBody[reqcommon.FieldUsage].(map[string]any)
	if !ok {
		return nil, nil //nolint:nilnil
	}

	var tokens inputTokens
	tokens.add(usg)
	var usage request.Usage
	tokens.apply(&usage)
	usage.CompletionTokens, _ = usagecommon.Count(usg[reqcommon.FieldOutputTokens])
	usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens

	return &usage, nil
}

// inputTokens accumulates the three Messages API input counts across the events
// of one chunk, and whether any event reported cache_read_input_tokens.
type inputTokens struct {
	usagecommon.MessagesInput
	hasRead bool
}

func (t *inputTokens) add(usg map[string]any) {
	if t.Add(usg) {
		t.hasRead = true
	}
}

func (t inputTokens) apply(usage *request.Usage) {
	if total := t.PromptTokens(); total > 0 {
		usage.PromptTokens = total
	}
	// An explicit zero records a cache miss in PromptTokenDetails. The metrics
	// layer only records request_cached_tokens when PromptTokenDetails is set,
	// so dropping the zero leaves the misses out of the histogram and inflates
	// the reported hit rate.
	if t.hasRead {
		usage.PromptTokenDetails = &request.PromptTokenDetails{CachedTokens: t.CacheRead}
	}
}

// parseStreamResponse reads the usage of one stream chunk. message_start and
// message_delta often arrive in separate chunks, and message_delta may omit the
// cache buckets, so the chunk also reports its buckets in DisjointInputTokens
// for the caller to fold across chunks.
//
// Anthropic SSE streaming format:
//
//	event: message_start
//	data: {"type":"message_start","message":{"usage":{"input_tokens":25},...}}
//
//	event: message_delta
//	data: {"type":"message_delta","delta":{...},"usage":{"input_tokens":30,"output_tokens":15}}
//
//	event: message_stop
//	data: {"type":"message_stop"}
func parseStreamResponse(chunk []byte) *fwkrh.ParsedResponse {
	resp := &fwkrh.ParsedResponse{}
	var tokens inputTokens
	completion := 0
	hasUsage := false
	for line := range bytes.SplitSeq(chunk, []byte("\n")) {
		content, ok := reqcommon.SSEDataPayload(bytes.TrimSuffix(line, []byte("\r")))
		if !ok {
			continue
		}
		resp.StreamedEvents++
		// Safe because only message_start/message_delta carry usage, both with a literal "usage" key.
		if !bytes.Contains(content, []byte(reqcommon.FieldUsage)) {
			continue
		}

		var event struct {
			Type    string `json:"type"`
			Message struct {
				Usage map[string]any `json:"usage"`
			} `json:"message"`
			Usage map[string]any `json:"usage"`
		}
		if err := json.Unmarshal(content, &event); err != nil {
			continue
		}

		switch event.Type {
		case reqcommon.MessageEventStart:
			if event.Message.Usage != nil {
				hasUsage = true
				tokens = inputTokens{}
				tokens.add(event.Message.Usage)
			}
		case reqcommon.MessageEventDelta:
			if event.Usage != nil {
				hasUsage = true
				tokens.add(event.Usage)
				completion, _ = usagecommon.Count(event.Usage[reqcommon.FieldOutputTokens])
			}
		}
	}
	if !hasUsage {
		return resp
	}

	usage := &request.Usage{CompletionTokens: completion}
	tokens.apply(usage)
	usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
	resp.Usage = usage
	disjoint := fwkrh.DisjointInputTokens(tokens.MessagesInput)
	resp.DisjointInputTokens = &disjoint
	return resp
}
