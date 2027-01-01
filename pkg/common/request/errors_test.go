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

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpenAIErrorType(t *testing.T) {
	for status, want := range map[int]string{
		http.StatusBadRequest:            "invalid_request_error",
		http.StatusUnauthorized:          "authentication_error",
		http.StatusForbidden:             "permission_error",
		http.StatusNotFound:              "not_found_error",
		http.StatusPreconditionFailed:    "invalid_request_error",
		http.StatusRequestEntityTooLarge: "invalid_request_error",
		http.StatusUnprocessableEntity:   "invalid_request_error",
		http.StatusTooManyRequests:       "rate_limit_error",
		http.StatusInternalServerError:   "server_error",
		http.StatusBadGateway:            "server_error",
		http.StatusServiceUnavailable:    "server_error",
	} {
		assert.Equal(t, want, OpenAIErrorType(status), "status %d", status)
	}
}

func TestAnthropicErrorType(t *testing.T) {
	for status, want := range map[int]string{
		http.StatusBadRequest:            "invalid_request_error",
		http.StatusUnauthorized:          "authentication_error",
		http.StatusForbidden:             "permission_error",
		http.StatusNotFound:              "not_found_error",
		http.StatusPreconditionFailed:    "invalid_request_error",
		http.StatusRequestEntityTooLarge: "request_too_large",
		http.StatusUnprocessableEntity:   "invalid_request_error",
		http.StatusTooManyRequests:       "rate_limit_error",
		http.StatusInternalServerError:   "api_error",
		http.StatusBadGateway:            "api_error",
		http.StatusServiceUnavailable:    "overloaded_error",
	} {
		assert.Equal(t, want, AnthropicErrorType(status), "status %d", status)
	}
}

func TestAnthropicErrorStatus(t *testing.T) {
	for errType, want := range map[string]int{
		"invalid_request_error": http.StatusBadRequest,
		"authentication_error":  http.StatusUnauthorized,
		"permission_error":      http.StatusForbidden,
		"not_found_error":       http.StatusNotFound,
		"request_too_large":     http.StatusRequestEntityTooLarge,
		"rate_limit_error":      http.StatusTooManyRequests,
		"overloaded_error":      http.StatusServiceUnavailable,
		"api_error":             http.StatusInternalServerError,
		"some_new_error":        http.StatusInternalServerError,
	} {
		assert.Equal(t, want, AnthropicErrorStatus(errType), "type %q", errType)
	}
	// Every error type AnthropicErrorType returns maps back to a status of the same
	// type, so a type added there without a status in anthropicErrorStatuses fails.
	for status := http.StatusBadRequest; status <= 599; status++ {
		errType := AnthropicErrorType(status)
		assert.Equal(t, errType, AnthropicErrorType(AnthropicErrorStatus(errType)), "status %d", status)
	}
}

func TestWriteAPIError(t *testing.T) {
	const msg = `body <too> large & rejected`
	for _, tc := range []struct {
		name    string
		apiType APIType
		want    string
	}{
		{"messages", APITypeMessages, `{"type":"error","error":{"type":"request_too_large","message":"body <too> large & rejected"}}`},
		{"chat completions", APITypeChatCompletions, `{"error":{"message":"body <too> large & rejected","type":"invalid_request_error","code":413}}`},
		{"responses", APITypeResponses, `{"error":{"message":"body <too> large & rejected","type":"invalid_request_error","code":413}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			require.NoError(t, WriteAPIError(rec, tc.apiType, http.StatusRequestEntityTooLarge, msg))

			assert.Equal(t, http.StatusRequestEntityTooLarge, rec.Code)
			assert.Contains(t, rec.Header().Get(HeaderContentType), ContentTypeJSON)
			assert.Equal(t, ContentTypeOptionsNoSniff, rec.Header().Get(HeaderContentTypeOptions))
			assert.JSONEq(t, tc.want, rec.Body.String())
			assert.NotContains(t, rec.Body.String(), `\u003c`, "HTML characters must be written verbatim")
		})
	}
}

func TestAPIErrorMessage(t *testing.T) {
	for _, tc := range []struct {
		name string
		body string
		want string
	}{
		{"openai envelope", `{"error":{"message":"max_tokens must be at least 1, got 0.","type":"BadRequestError","param":null,"code":400}}`, "max_tokens must be at least 1, got 0."},
		{"anthropic envelope", `{"type":"error","error":{"type":"invalid_request_error","message":"messages: field required"}}`, "messages: field required"},
		{"flat vLLM error", `{"object":"error","message":"prompt is too long","type":"BadRequestError","param":null,"code":400}`, "prompt is too long"},
		{"surrounding whitespace", " \n" + `{"error":{"message":"bad"}}` + "\n", "bad"},
		{"empty message", `{"error":{"message":""}}`, ""},
		{"non-string message", `{"error":{"message":{"detail":"x"}}}`, ""},
		{"no message field", `{"detail":"Not Found"}`, ""},
		{"flat message without error object marker", `{"message":"internal detail"}`, ""},
		{"plain text", "bad tokens", ""},
		{"truncated JSON", `{"error":{"message":"cut`, ""},
		{"empty body", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, APIErrorMessage([]byte(tc.body)))
		})
	}
}

func TestWithRequestID(t *testing.T) {
	for _, tc := range []struct {
		name, msg, id, want string
	}{
		{"no_id", "internal error", "", "internal error"},
		{"appends_the_id", "internal error", "req-1", "internal error (request_id: req-1)"},
		{"keeps_a_message_that_already_carries_the_id", "no capacity (request_id: req-1)", "req-1", "no capacity (request_id: req-1)"},
		{"appends_when_the_message_carries_another_id", "no capacity (request_id: req-0)", "req-1", "no capacity (request_id: req-0) (request_id: req-1)"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, WithRequestID(tc.msg, tc.id))
		})
	}
}

func TestValidRequestID(t *testing.T) {
	for _, tc := range []struct {
		name string
		id   string
		want bool
	}{
		{"valid_uuid", "00000000-0000-0000-0000-000000000002", true},
		{"valid_alphanumeric", "req-1", true},
		{"longest_valid", strings.Repeat("a", 128), true},
		{"empty", "", false},
		{"too_long", strings.Repeat("a", 129), false},
		{"space", "req 1", false},
		{"underscore", "resp_0f8fad5b-d9cb-469f-a165-70867728950e", true},
		{"punctuation", "req!1", false},
		{"dot_segments", "..", false},
		{"non_ascii", "r\u00e9q-1", false},
		{"trailing_newline", "req-1\n", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, ValidRequestID(tc.id))
		})
	}
}
