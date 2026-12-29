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
	case body.Embeddings != nil:
		return "embeddings"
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
	const embeddingsBody = `{"model":"m","input":"hello world"}`
	tests := []struct {
		name     string
		path     string
		body     string
		wantKind string
	}{
		{"chat completions", restEndpoint + "/chat/completions", chatBody, "chat"},
		{"chat completions with query", restEndpoint + "/chat/completions?alt=sse", chatBody, "chat"},
		{"rawPredict chat payload", restEndpoint + ":rawPredict", chatBody, "chat"},
		{"rawPredict tensorflow payload", restEndpoint + ":rawPredict", tfBody, "raw"},
		{"rawPredict non-json payload", restEndpoint + ":rawPredict", "\x89PNG", "raw"},
		// A bare "input" is shared by embeddings and Responses: not identified.
		{"rawPredict bare input payload", restEndpoint + ":rawPredict", embeddingsBody, "raw"},
		{"streamRawPredict completions payload", restEndpoint + ":streamRawPredict", completionBody, "completions"},
		{"predict tensorflow payload", restEndpoint + ":predict", tfBody, "raw"},
		{"invoke opaque payload", restEndpoint + "/invoke/predict", `{"image_bytes":"aGVsbG8="}`, "raw"},
		{"invoke completions payload, unnamed tail", restEndpoint + "/deployedModels/42/invoke/generate", completionBody, "completions"},
		// An invoke tail that names an OpenAI API decides the route.
		{"invoke v1/embeddings", restEndpoint + "/invoke/v1/embeddings", embeddingsBody, "embeddings"},
		{"invoke embeddings without v1", restEndpoint + "/invoke/embeddings", embeddingsBody, "embeddings"},
		{"invoke v1/responses", restEndpoint + "/invoke/v1/responses", embeddingsBody, "responses"},
		{"invoke v1/completions", restEndpoint + "/invoke/v1/completions", completionBody, "completions"},
		{"invoke v1/chat/completions", restEndpoint + "/invoke/v1/chat/completions", chatBody, "chat"},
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

// TestVertexAIRESTParserRejectsInvalidOpenAIPayloads covers payloads identified as
// OpenAI calls that fail validation. They must be rejected like openai-parser
// rejects them, not forwarded opaquely: an opaque RawPayload would also skip the
// Director's transfer-field drop, letting a client smuggle kv_transfer_params to
// the engine by adding one invalid field.
func TestVertexAIRESTParserRejectsInvalidOpenAIPayloads(t *testing.T) {
	const smuggled = `{"messages":"not-an-array","kv_transfer_params":{"remote_host":"10.0.0.1"}}`
	tests := []struct {
		name string
		path string
		body string
	}{
		{"chat completions route", restEndpoint + "/chat/completions", smuggled},
		{"rawPredict identified by shape", restEndpoint + ":rawPredict", smuggled},
		{"invoke tail naming chat completions", restEndpoint + "/invoke/v1/chat/completions", smuggled},
		{"invoke tail naming chat completions, completions body", restEndpoint + "/invoke/v1/chat/completions", completionBody},
	}

	parser := NewVertexAIRESTParser()
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res, err := parser.ParseRequest(context.Background(), []byte(tc.body), map[string]string{":path": tc.path})
			if err == nil {
				t.Fatalf("ParseRequest = %+v, want an error", res)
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
