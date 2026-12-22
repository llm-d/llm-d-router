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
	"bytes"
	"context"
	"testing"

	"github.com/google/go-cmp/cmp"
	v1 "sigs.k8s.io/gateway-api-inference-extension/api/v1"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
)

const (
	restEndpoint   = "/v1/projects/my-project/locations/us-central1/endpoints/1234567890"
	chatBody       = `{"model":"m","messages":[{"role":"user","content":"Hello"}],"stream":true}`
	completionBody = `{"model":"m","prompt":"Hello","max_tokens":8}`
	tfBody         = `{"instances":[[1,2,3]]}`
)

func requestKind(body *fwkrequest.InferenceRequestBody) string {
	switch {
	case body.ChatCompletions != nil:
		return "chat"
	case body.Completions != nil:
		return "completions"
	case body.Responses != nil:
		return "responses"
	default:
		return "raw"
	}
}

func TestVertexAIRESTParserClaims(t *testing.T) {
	p := NewVertexAIRESTParser()
	if p.TypedName().Type != VertexAIRESTParserType || p.TypedName().Name != VertexAIRESTParserType {
		t.Errorf("TypedName() = %+v, want type and name %q", p.TypedName(), VertexAIRESTParserType)
	}
	want := fwkrh.Claims{
		Paths:        []string{":predict", ":rawPredict", ":streamRawPredict", "chat/completions"},
		PathSegments: []string{"invoke"},
		Protocols:    []v1.AppProtocol{v1.AppProtocolHTTP},
	}
	if diff := cmp.Diff(want, p.Claims()); diff != "" {
		t.Errorf("Claims() mismatch (-want +got):\n%s", diff)
	}
}

// TestVertexAIRESTParserParseRequest covers every REST API a Vertex AI dedicated
// endpoint forwards: predict, rawPredict, streamRawPredict, chat completions and
// invoke.
func TestVertexAIRESTParserParseRequest(t *testing.T) {
	tests := []struct {
		name     string
		path     string
		body     string
		wantKind string
	}{
		{"chat completions", restEndpoint + "/chat/completions", chatBody, "chat"},
		{"chat completions with query", restEndpoint + "/chat/completions?alt=sse", chatBody, "chat"},
		{"chat completions bad payload", restEndpoint + "/chat/completions", `{"messages":"not a list"}`, "raw"},
		{"rawPredict chat payload", restEndpoint + ":rawPredict", chatBody, "chat"},
		{"rawPredict tensorflow payload", restEndpoint + ":rawPredict", tfBody, "raw"},
		{"rawPredict non-json payload", restEndpoint + ":rawPredict", "\x89PNG", "raw"},
		{"streamRawPredict completions payload", restEndpoint + ":streamRawPredict", completionBody, "completions"},
		{"predict tensorflow payload", restEndpoint + ":predict", tfBody, "raw"},
		{"invoke opaque payload", restEndpoint + "/invoke/predict", `{"image_bytes":"aGVsbG8="}`, "raw"},
		{"invoke completions payload", restEndpoint + "/deployedModels/42/invoke/generate", completionBody, "completions"},
		// An invoke path's tail is container-defined, so the payload, not the
		// path, picks the OpenAI route.
		{"invoke chat-looking path, completions payload", restEndpoint + "/invoke/v1/chat/completions", completionBody, "completions"},
	}

	parser := NewVertexAIRESTParser()
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res, err := parser.ParseRequest(context.Background(), []byte(tc.body), map[string]string{":path": tc.path})
			if err != nil {
				t.Fatalf("ParseRequest: %v", err)
			}
			if got := requestKind(res.Body); got != tc.wantKind {
				t.Errorf("request kind = %q, want %q", got, tc.wantKind)
			}
			// Parsed or not, EPP must keep tracking the request until its response
			// ends, or in-flight accounting releases it the moment it is routed.
			if res.SkipResponseProcessing {
				t.Error("SkipResponseProcessing = true, want response processing kept")
			}
			if tc.wantKind != "raw" {
				return
			}
			raw, ok := res.Body.Payload.(fwkrequest.RawPayload)
			if !ok || !bytes.Equal(raw, []byte(tc.body)) {
				t.Errorf("payload = %T %q, want the body forwarded unchanged", res.Body.Payload, raw)
			}
			if !res.OpaqueResponse {
				t.Error("OpaqueResponse = false, want the response streamed through for an unparsed request")
			}
		})
	}
}

func TestVertexAIRESTParserParseResponse(t *testing.T) {
	const usageJSON = `{"object":"chat.completion","usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}`
	parser := NewVertexAIRESTParser()

	for _, tc := range []struct {
		name    string
		body    string
		headers map[string]string
	}{
		{"json", usageJSON, map[string]string{"content-type": "application/json"}},
		{"sse", "data: " + usageJSON + "\n\ndata: [DONE]\n\n", map[string]string{"content-type": "text/event-stream"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resp, err := parser.ParseResponse(context.Background(), []byte(tc.body), tc.headers, true)
			if err != nil {
				t.Fatalf("ParseResponse: %v", err)
			}
			if resp == nil || resp.Usage == nil || resp.Usage.TotalTokens != 30 {
				t.Errorf("ParseResponse = %+v, want usage with 30 total tokens", resp)
			}
		})
	}

	t.Run("empty body of an opaque response", func(t *testing.T) {
		resp, err := parser.ParseResponse(context.Background(), nil, nil, true)
		if err != nil || resp != nil {
			t.Errorf("ParseResponse(empty) = %+v, %v; want nil, nil", resp, err)
		}
	})
}
