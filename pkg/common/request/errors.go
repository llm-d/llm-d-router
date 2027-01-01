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
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
)

// OpenAIErrorResponse is the error envelope of the OpenAI-compatible APIs.
type OpenAIErrorResponse struct {
	Error OpenAIError `json:"error"`
}

// OpenAIError carries the message, the error type and the HTTP status of a
// rejection.
type OpenAIError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
	Code    int    `json:"code"`
}

// OpenAIErrorType returns the error type the OpenAI envelope carries for an
// HTTP status.
func OpenAIErrorType(status int) string {
	switch {
	case status == http.StatusUnauthorized:
		return "authentication_error"
	case status == http.StatusForbidden:
		return "permission_error"
	case status == http.StatusNotFound:
		return "not_found_error"
	case status == http.StatusTooManyRequests:
		return "rate_limit_error"
	case status >= http.StatusInternalServerError:
		return "server_error"
	default:
		return "invalid_request_error"
	}
}

// AnthropicErrorResponse is the error envelope of the Anthropic Messages API.
type AnthropicErrorResponse struct {
	Type  string         `json:"type"`
	Error AnthropicError `json:"error"`
}

// AnthropicError carries the error type and the message of a rejection.
type AnthropicError struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

// AnthropicErrorType returns the error type the Anthropic envelope carries for
// an HTTP status.
func AnthropicErrorType(status int) string {
	switch {
	case status == http.StatusUnauthorized:
		return "authentication_error"
	case status == http.StatusForbidden:
		return "permission_error"
	case status == http.StatusNotFound:
		return "not_found_error"
	case status == http.StatusRequestEntityTooLarge:
		return "request_too_large"
	case status == http.StatusTooManyRequests:
		return "rate_limit_error"
	case status == http.StatusServiceUnavailable:
		return "overloaded_error"
	case status >= http.StatusInternalServerError:
		return "api_error"
	default:
		return "invalid_request_error"
	}
}

// anthropicErrorStatuses holds one HTTP status for each error type
// AnthropicErrorType returns, so AnthropicErrorStatus inverts that mapping
// rather than keeping a second table.
var anthropicErrorStatuses = []int{
	http.StatusBadRequest,
	http.StatusUnauthorized,
	http.StatusForbidden,
	http.StatusNotFound,
	http.StatusRequestEntityTooLarge,
	http.StatusTooManyRequests,
	http.StatusServiceUnavailable,
	http.StatusInternalServerError,
}

// AnthropicErrorStatus returns the HTTP status of an Anthropic error type, the
// inverse of AnthropicErrorType. An unknown type is a server error.
func AnthropicErrorStatus(errType string) int {
	for _, status := range anthropicErrorStatuses {
		if AnthropicErrorType(status) == errType {
			return status
		}
	}
	return http.StatusInternalServerError
}

// ErrorEnvelope returns the error envelope of the API a request was sent to:
// the Anthropic envelope for Messages, the OpenAI envelope for every other API.
func ErrorEnvelope(apiType APIType, status int, msg string) any {
	if apiType == APITypeMessages {
		return AnthropicErrorResponse{Type: "error", Error: AnthropicError{Type: AnthropicErrorType(status), Message: msg}}
	}
	return OpenAIErrorResponse{Error: OpenAIError{Message: msg, Type: OpenAIErrorType(status), Code: status}}
}

// WriteAPIError rejects an HTTP request with the error envelope of apiType (see
// ErrorEnvelope). It sets the status and the nosniff header that http.Error
// sets, with a JSON body in place of the plain text. Error messages quote
// request fragments, so HTML characters are written verbatim.
func WriteAPIError(w http.ResponseWriter, apiType APIType, status int, msg string) error {
	w.Header().Set(HeaderContentType, ContentTypeJSON)
	w.Header().Set(HeaderContentTypeOptions, ContentTypeOptionsNoSniff)
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	return enc.Encode(ErrorEnvelope(apiType, status, msg))
}

// APIErrorMessage returns the message of an OpenAI or Anthropic error envelope
// ({"error":{"message":...}}) or of vLLM's flat error ({"object":"error",
// "message":...}), and "" for any other body.
func APIErrorMessage(body []byte) string {
	var parsed map[string]any
	if err := json.Unmarshal(body, &parsed); err != nil {
		return ""
	}
	if errObj, ok := parsed["error"].(map[string]any); ok {
		msg, _ := errObj["message"].(string)
		return msg
	}
	if object, _ := parsed["object"].(string); object == "error" {
		msg, _ := parsed["message"].(string)
		return msg
	}
	return ""
}

// ReadRequestBodyErrorMessage is the client-safe message returned when reading
// a request body fails, hiding internal transport details.
const ReadRequestBodyErrorMessage = "failed to read request body"

// InternalErrorMessage is the client answer the coordinator and the sidecar
// give for an internal error that hides upstream detail, carrying the request
// ID for correlation. The ID is omitted when there is none.
func InternalErrorMessage(requestID string) string {
	return WithRequestID("internal error", requestID)
}

// WithRequestID appends the request ID to a client-facing error message for
// correlation. The message is returned unchanged when there is no ID, or when
// it already ends with this ID, as a relayed upstream error message does.
func WithRequestID(msg, requestID string) string {
	if requestID == "" {
		return msg
	}
	suffix := fmt.Sprintf(" (request_id: %s)", requestID)
	if strings.HasSuffix(msg, suffix) {
		return msg
	}
	return msg + suffix
}

// maxRequestIDLen bounds a client-supplied x-request-id.
const maxRequestIDLen = 128

// ValidRequestID reports whether a client-supplied x-request-id may appear in
// error responses and on responses to the client, which keeps attacker-controlled
// content out of them: alphanumerics, dashes and underscores, at most
// maxRequestIDLen bytes.
// The check runs on every request, so it walks the bytes rather than taking a
// matcher from regexp's pool.
func ValidRequestID(id string) bool {
	if len(id) == 0 || len(id) > maxRequestIDLen {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' {
			continue
		}
		return false
	}
	return true
}
