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
var _ fwkrh.Parser = &VertexAIRESTParser{}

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
	targetPath := openAIRoute(fwkrequest.GetRequestPath(headers), body)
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
// it is not identified as an OpenAI call. In order:
//
//  1. An invoke path whose container-defined tail names an OpenAI API, e.g.
//     .../invoke/v1/embeddings, is that API.
//  2. The endpoint's OpenAI-compatible route, .../chat/completions, is chat
//     completions.
//  3. Otherwise the payload's shape decides, but only where it is unambiguous:
//     "messages" is chat completions and "prompt" is completions. A bare "input"
//     is shared by embeddings and Responses, so it is not identified.
func openAIRoute(path string, body []byte) string {
	if tail, ok := invokeTail(path); ok {
		if route, ok := invokeOpenAIRoutes[strings.Trim(tail, "/")]; ok {
			return route
		}
	} else if fwkrequest.MatchPathSuffix(path, chatCompletionsPathSuffix) {
		return openAIChatCompletionsPath
	}
	return openAIRouteFromShape(body)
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

// openAIRouteFromShape identifies an OpenAI payload by an unambiguous top-level
// field: "messages" -> /chat/completions, "prompt" -> /completions. It returns ""
// for anything else, including a payload that is not a JSON object.
func openAIRouteFromShape(payload []byte) string {
	var probe map[string]json.RawMessage
	if err := json.Unmarshal(payload, &probe); err != nil {
		return ""
	}
	switch {
	case probe["messages"] != nil:
		return openAIChatCompletionsPath
	case probe["prompt"] != nil:
		return openAICompletionsPath
	default:
		return ""
	}
}
