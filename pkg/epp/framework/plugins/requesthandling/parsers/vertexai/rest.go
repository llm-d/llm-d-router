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
	openAIResponsesPath       = "/responses"
)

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
// An OpenAI-compatible payload is delegated to the OpenAI parser so scheduling sees
// the prompt. The OpenAI route is fixed for chat completions and otherwise chosen
// from the payload's shape. Any other payload -- a dedicated endpoint may front any
// container, e.g. a TensorFlow model served {"instances": [...]} -- is forwarded
// untouched rather than rejected.
//
// An unparsed request still keeps response processing, as an opaque response. If
// EPP stopped intercepting once the request was routed, the request would be
// released from in-flight accounting at that moment: every endpoint would look
// idle and scheduling would degrade to a random pick, sending requests to busy
// replicas of single-request containers while others sit idle.
func (p *VertexAIRESTParser) ParseRequest(ctx context.Context, body []byte, headers map[string]string) (*fwkrh.ParseResult, error) {
	targetPath := ""
	if fwkrequest.MatchPathSuffix(fwkrequest.GetRequestPath(headers), chatCompletionsPathSuffix) &&
		!isInvokePath(fwkrequest.GetRequestPath(headers)) {
		targetPath = openAIChatCompletionsPath
	}
	if targetPath == "" {
		targetPath = resolveOpenAIPath(body)
	}
	if targetPath == "" {
		return opaquePassthrough(body), nil
	}

	headersCopy := maps.Clone(headers)
	if headersCopy == nil {
		headersCopy = make(map[string]string, 1)
	}
	headersCopy[parsers.MethodPathKey] = targetPath
	parseResult, err := p.openAIParser.ParseRequest(ctx, body, headersCopy)
	if err != nil || parseResult == nil || parseResult.Body == nil {
		return opaquePassthrough(body), nil
	}
	return parseResult, nil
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

// isInvokePath reports whether path is a Vertex AI invoke path, whose tail is
// container-defined and therefore says nothing about the payload.
func isInvokePath(path string) bool {
	segment := "/" + invokePathSegment + "/"
	at := strings.Index(path, segment)
	return at >= 0 && at+len(segment) < len(path)
}

// resolveOpenAIPath picks the OpenAI path matching the shape of a payload, or ""
// when it matches none: messages -> /chat/completions, prompt -> /completions,
// input -> /responses.
func resolveOpenAIPath(payload []byte) string {
	var probe map[string]json.RawMessage
	if err := json.Unmarshal(payload, &probe); err != nil {
		return ""
	}
	switch {
	case probe["messages"] != nil:
		return openAIChatCompletionsPath
	case probe["prompt"] != nil:
		return openAICompletionsPath
	case probe["input"] != nil:
		return openAIResponsesPath
	default:
		return ""
	}
}
