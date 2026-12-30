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

package vertexai

import (
	"context"
	"encoding/json"
	"maps"
	"strings"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"
)

const (
	VertexAIRESTParserType = "vertexai-rest-parser"

	// The REST forms of the Vertex AI prediction methods, as a Vertex AI dedicated
	// endpoint forwards them over HTTP, e.g.
	// /v1/projects/P/locations/L/endpoints/E:rawPredict. Each needs its own claim:
	// ":streamRawPredict" is not matched by a ":rawPredict" claim.
	predictPathSuffix          = ":predict"
	rawPredictPathSuffix       = ":rawPredict"
	streamRawPredictPathSuffix = ":streamRawPredict"
	// chatCompletionsPathSuffix is the OpenAI-compatible route of a Vertex AI
	// endpoint, /v1/projects/P/locations/L/endpoints/E/chat/completions.
	chatCompletionsPathSuffix = "chat/completions"
	// invokePathSegment claims Vertex AI invoke, which forwards an arbitrary,
	// container-defined path: .../endpoints/E/invoke/<anything>.
	invokePathSegment = "invoke"

	openAIChatCompletionsPath = "/chat/completions"
	openAICompletionsPath     = "/completions"
	openAIEmbeddingsPath      = "/embeddings"
	openAIResponsesPath       = "/responses"
)

// invokeOpenAIRoutes maps an invoke tail that names an OpenAI API to that API.
var invokeOpenAIRoutes = map[string]string{
	"chat/completions":    openAIChatCompletionsPath,
	"v1/chat/completions": openAIChatCompletionsPath,
	"completions":         openAICompletionsPath,
	"v1/completions":      openAICompletionsPath,
	"embeddings":          openAIEmbeddingsPath,
	"v1/embeddings":       openAIEmbeddingsPath,
	"responses":           openAIResponsesPath,
	"v1/responses":        openAIResponsesPath,
}

// compile-time type validation
var (
	_ fwkrh.Parser               = &VertexAIRESTParser{}
	_ fwkrh.ModelNameRewriter    = &VertexAIRESTParser{}
	_ fwkrh.PriorityRewriter     = &VertexAIRESTParser{}
	_ fwkrh.StreamUsageRequester = &VertexAIRESTParser{}
)

// VertexAIRESTParser implements fwkrh.Parser for the Vertex AI prediction REST API,
// where the request body is the model server's payload itself. It is the HTTP
// counterpart of VertexAIParser, which handles the gRPC API.
type VertexAIRESTParser struct {
	typedName    fwkplugin.TypedName
	openAIParser *openai.OpenAIParser
}

// NewVertexAIRESTParser creates a new VertexAIRESTParser.
func NewVertexAIRESTParser() *VertexAIRESTParser {
	return &VertexAIRESTParser{
		typedName: fwkplugin.TypedName{
			Type: VertexAIRESTParserType,
			Name: VertexAIRESTParserType,
		},
		openAIParser: openai.NewOpenAIParser(),
	}
}

// VertexAIRESTParserPluginFactory creates a VertexAIRESTParser plugin.
func VertexAIRESTParserPluginFactory(name string, _ *json.Decoder, _ fwkplugin.Handle) (fwkplugin.Plugin, error) {
	return NewVertexAIRESTParser().WithName(name), nil
}

// WithName sets the plugin instance name.
func (p *VertexAIRESTParser) WithName(name string) *VertexAIRESTParser {
	p.typedName.Name = name
	return p
}

// TypedName returns the type and name tuple of this plugin instance.
func (p *VertexAIRESTParser) TypedName() fwkplugin.TypedName {
	return p.typedName
}

// Claims returns the REST paths this parser handles. It serves HTTP pools only;
// gRPC traffic belongs to VertexAIParser on h2c pools.
func (p *VertexAIRESTParser) Claims() fwkrh.Claims {
	return fwkrh.Claims{
		Paths: []string{
			predictPathSuffix,
			rawPredictPathSuffix,
			streamRawPredictPathSuffix,
			chatCompletionsPathSuffix,
		},
		PathSegments: []string{invokePathSegment},
		Protocols:    []v1.AppProtocol{v1.AppProtocolHTTP},
	}
}

// ParseRequest parses a Vertex AI REST request.
//
// When the request is identified as an OpenAI API call (see openAIRoute), it is
// delegated to the OpenAI parser so scheduling sees the prompt, and a payload that
// fails validation is rejected with the OpenAI parser's error, exactly as
// openai-parser would reject it. Forwarding it instead would let malformed
// requests through and bypass the Director's transfer-field drop, which applies
// only to parsed payloads.
//
// Any other request -- a dedicated endpoint may front any container, e.g. a
// TensorFlow model served {"instances": [...]} -- is forwarded untouched as an
// opaque response. EPP still keeps the request until its response ends: if it
// stopped intercepting once the request was routed, the request would be released
// from in-flight accounting at that moment, every endpoint would look idle, and
// scheduling would degrade to a random pick, sending requests to busy replicas of
// single-request containers while others sit idle.
func (p *VertexAIRESTParser) ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	targetPath := openAIRoute(fwkrequest.GetRequestPath(headers), jsonFields(body))
	if targetPath == "" {
		return opaquePassthrough(body), nil
	}

	headersCopy := maps.Clone(headers)
	if headersCopy == nil {
		headersCopy = make(map[string]string, 1)
	}
	headersCopy[parsers.MethodPathKey] = targetPath
	return p.openAIParser.ParseRequest(ctx, body, headersCopy)
}

// openAIRoute returns the OpenAI API path a request is identified as, or "" when
// it is not identified as an OpenAI call. has reports whether the payload has a
// top-level field. In order:
//
//  1. An invoke path whose container-defined tail names an OpenAI API, e.g.
//     .../invoke/v1/embeddings, is that API.
//  2. The endpoint's OpenAI-compatible route, .../chat/completions, is chat
//     completions.
//  3. Otherwise the payload's shape decides, but only where it is unambiguous:
//     "messages" is chat completions and "prompt" is completions. A bare "input"
//     is shared by embeddings and Responses, so it is not identified.
func openAIRoute(path string, has func(field string) bool) string {
	if tail, ok := invokeTail(path); ok {
		if route, ok := invokeOpenAIRoutes[strings.Trim(tail, "/")]; ok {
			return route
		}
	} else if fwkrequest.MatchPathSuffix(path, chatCompletionsPathSuffix) {
		return openAIChatCompletionsPath
	}
	switch {
	case has("messages"):
		return openAIChatCompletionsPath
	case has("prompt"):
		return openAICompletionsPath
	default:
		return ""
	}
}

// RewriteModelName writes model into a payload the OpenAI parser parsed.
func (p *VertexAIRESTParser) RewriteModelName(payload fwkrequest.MarshalablePayload, model string) (fwkrequest.MarshalablePayload, error) {
	return p.openAIParser.RewriteModelName(payload, model)
}

// RewritePriority rewrites priority in a payload the OpenAI parser parsed. The
// OpenAI parser selects its behavior by request path, so ctx.RequestPath, the
// Vertex AI wire path, is translated to the OpenAI route ParseRequest resolved.
// A payload with no OpenAI route is left unchanged.
func (p *VertexAIRESTParser) RewritePriority(ctx fwkrh.PriorityRewriteContext, payload fwkrequest.MarshalablePayload, priority int) (fwkrequest.MarshalablePayload, bool, error) {
	route := openAIRouteForPayload(ctx.RequestPath, payload)
	if route == "" {
		return payload, false, nil
	}
	ctx.RequestPath = route
	return p.openAIParser.RewritePriority(ctx, payload, priority)
}

// RequestStreamUsage asks for usage in the streamed response of a payload the
// OpenAI parser parsed, translating requestPath as RewritePriority does.
func (p *VertexAIRESTParser) RequestStreamUsage(requestPath string, payload fwkrequest.MarshalablePayload) (fwkrequest.MarshalablePayload, bool) {
	route := openAIRouteForPayload(requestPath, payload)
	if route == "" {
		return payload, false
	}
	return p.openAIParser.RequestStreamUsage(route, payload)
}

// openAIRouteForPayload resolves the OpenAI route of a parsed payload with the
// same rules ParseRequest uses. Only a PayloadMap carries an OpenAI request; the
// Director never hands an opaque RawPayload to a rewriter.
func openAIRouteForPayload(path string, payload fwkrequest.MarshalablePayload) string {
	m, ok := payload.(fwkrequest.PayloadMap)
	if !ok {
		return ""
	}
	return openAIRoute(path, func(field string) bool {
		_, ok := m[field]
		return ok
	})
}

// ParseResponse extracts usage from the model server's JSON or SSE response. It
// is not called with a body for requests forwarded as opaque.
func (p *VertexAIRESTParser) ParseResponse(ctx context.Context, body []byte, headers map[string]string, endOfStream bool) (*fwkrh.ParsedResponse, error) {
	if len(body) == 0 {
		return nil, nil //nolint:nilnil
	}
	return p.openAIParser.ParseResponse(ctx, body, headers, endOfStream)
}

// opaquePassthrough forwards a request body untouched while keeping the request
// tracked until its response ends; see ParseRequest.
func opaquePassthrough(body []byte) *fwkrh.ParseResult {
	return &fwkrh.ParseResult{
		Body: &fwkrequest.InferenceRequestBody{
			Payload: fwkrequest.RawPayload(body),
		},
		OpaqueResponse: true,
	}
}

// invokeTail returns the container-defined part of a Vertex AI invoke path, the
// part after "/invoke/", and whether path is an invoke path at all.
func invokeTail(path string) (string, bool) {
	segment := "/" + invokePathSegment + "/"
	at := strings.Index(path, segment)
	if at < 0 || at+len(segment) == len(path) {
		return "", false
	}
	return path[at+len(segment):], true
}

// jsonFields returns a field-presence check over the top-level fields of a JSON
// object payload. Anything else, including a payload that is not a JSON object,
// has no fields.
func jsonFields(payload []byte) func(field string) bool {
	var probe map[string]json.RawMessage
	if err := json.Unmarshal(payload, &probe); err != nil {
		return func(string) bool { return false }
	}
	return func(field string) bool {
		_, ok := probe[field]
		return ok
	}
}
