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

package error

import (
	"errors"
	"maps"
	"net/http"
	"testing"

	"google.golang.org/grpc/codes"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestError_Error(t *testing.T) {
	tests := []struct {
		name string
		err  Error
		want string
	}{
		{
			name: "BadRequest error",
			err: Error{
				Code: BadRequest,
				Msg:  "invalid model name",
			},
			want: "inference error: BadRequest - invalid model name",
		},
		{
			name: "Internal error",
			err: Error{
				Code: Internal,
				Msg:  "unexpected condition",
			},
			want: "inference error: Internal - unexpected condition",
		},
		{
			name: "ServiceUnavailable error",
			err: Error{
				Code: ServiceUnavailable,
				Msg:  "service unavailable",
			},
			want: "inference error: ServiceUnavailable - service unavailable",
		},
		{
			name: "ModelServerError",
			err: Error{
				Code: ModelServerError,
				Msg:  "connection timeout",
			},
			want: "inference error: ModelServerError - connection timeout",
		},
		{
			name: "ResourceExhausted error",
			err: Error{
				Code: ResourceExhausted,
				Msg:  "no available pods",
			},
			want: "inference error: ResourceExhausted - no available pods",
		},
		{
			name: "Unknown error",
			err: Error{
				Code: Unknown,
				Msg:  "something went wrong",
			},
			want: "inference error: Unknown - something went wrong",
		},
		{
			name: "Empty message",
			err: Error{
				Code: BadRequest,
				Msg:  "",
			},
			want: "inference error: BadRequest - ",
		},
		{
			name: "Empty code",
			err: Error{
				Code: "",
				Msg:  "error occurred",
			},
			want: "inference error:  - error occurred",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := tt.err.Error(); got != tt.want {
				t.Errorf("Error.Error() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestCanonicalCode(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want string
	}{
		{
			name: "Error type with BadRequest code",
			err: Error{
				Code: BadRequest,
				Msg:  "invalid input",
			},
			want: BadRequest,
		},
		{
			name: "Error type with Internal code",
			err: Error{
				Code: Internal,
				Msg:  "server error",
			},
			want: Internal,
		},
		{
			name: "Error type with ServiceUnavailable code",
			err: Error{
				Code: ServiceUnavailable,
				Msg:  "Service unavailable error",
			},
			want: ServiceUnavailable,
		},
		{
			name: "Error type with ModelServerError code",
			err: Error{
				Code: ModelServerError,
				Msg:  "model unavailable",
			},
			want: ModelServerError,
		},
		{
			name: "Error type with ResourceExhausted code",
			err: Error{
				Code: ResourceExhausted,
				Msg:  "no resources",
			},
			want: ResourceExhausted,
		},
		{
			name: "Error type with Unknown code",
			err: Error{
				Code: Unknown,
				Msg:  "unknown error",
			},
			want: Unknown,
		},
		{
			name: "Error type with empty code",
			err: Error{
				Code: "",
				Msg:  "no code provided",
			},
			want: "",
		},
		{
			name: "Non-Error type",
			err:  errors.New("standard go error"),
			want: Unknown,
		},
		{
			name: "Nil error",
			err:  nil,
			want: Unknown,
		},
		{
			name: "Custom error type that is not Error",
			err:  customError{msg: "custom error"},
			want: Unknown,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := CanonicalCode(tt.err); got != tt.want {
				t.Errorf("CanonicalCode() = %v, want %v", got, tt.want)
			}
		})
	}
}

// customError is a helper type for testing non-Error error types
type customError struct {
	msg string
}

func (e customError) Error() string {
	return e.msg
}

func TestErrorConstants(t *testing.T) {
	// Verify that error constants match their expected string values
	tests := map[string]string{
		Unknown:            "Unknown",
		BadRequest:         "BadRequest",
		Internal:           "Internal",
		ServiceUnavailable: "ServiceUnavailable",
		ModelServerError:   "ModelServerError",
		ResourceExhausted:  "ResourceExhausted",
	}

	for constant, expected := range tests {
		if constant != expected {
			t.Errorf("Constant value %q != expected %q", constant, expected)
		}
	}
}

func TestModelServerStatusCode(t *testing.T) {
	tests := map[string]string{
		"101": "",
		"200": "",
		"202": "",
		"304": "",
		"400": ModelServerClientError,
		"499": ModelServerClientError,
		"500": ModelServerError,
		"504": ModelServerError,
		"abc": ModelServerError,
	}
	for status, want := range tests {
		if got := ModelServerStatusCode(status); got != want {
			t.Errorf("ModelServerStatusCode(%q) = %q, want %q", status, got, want)
		}
	}
}

func TestFormatError(t *testing.T) {
	tests := []struct {
		name      string
		err       error
		apiType   reqcommon.APIType
		requestID string
		want      Response
	}{
		{
			name: "code_with_grpc_mapping",
			err:  Error{Code: PreconditionFailed, Msg: "revision mismatch"},
			want: Response{
				StatusCode: http.StatusPreconditionFailed,
				GRPCCode:   codes.FailedPrecondition,
				Body:       []byte(`{"error":{"message":"revision mismatch","type":"invalid_request_error","code":412}}`),
			},
		},
		{
			name: "request_timeout_maps_to_deadline_exceeded",
			err:  Error{Code: RequestTimeout, Msg: "request body not received"},
			want: Response{
				StatusCode: http.StatusRequestTimeout,
				GRPCCode:   codes.DeadlineExceeded,
				Body:       []byte(`{"error":{"message":"request body not received","type":"invalid_request_error","code":408}}`),
			},
		},
		{
			name: "unsupported_media_type_derives_grpc_status_from_http",
			err:  Error{Code: UnsupportedMediaType, Msg: "unsupported Content-Encoding"},
			want: Response{
				StatusCode: http.StatusUnsupportedMediaType,
				Body:       []byte(`{"error":{"message":"unsupported Content-Encoding","type":"invalid_request_error","code":415}}`),
			},
		},
		{
			name:      "headers_request_id_and_anthropic_envelope",
			err:       Error{Code: ResourceExhausted, Msg: "no capacity", Headers: map[string]string{RetryAfterHeaderKey: "5"}},
			apiType:   reqcommon.APITypeMessages,
			requestID: "req-1",
			want: Response{
				StatusCode: http.StatusTooManyRequests,
				GRPCCode:   codes.ResourceExhausted,
				Headers:    map[string]string{RetryAfterHeaderKey: "5"},
				Body:       []byte(`{"type":"error","error":{"type":"rate_limit_error","message":"no capacity (request_id: req-1)"}}`),
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := FormatError(tt.err, tt.apiType, tt.requestID)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got.StatusCode != tt.want.StatusCode {
				t.Errorf("StatusCode = %d, want %d", got.StatusCode, tt.want.StatusCode)
			}
			if got.GRPCCode != tt.want.GRPCCode {
				t.Errorf("GRPCCode = %v, want %v", got.GRPCCode, tt.want.GRPCCode)
			}
			if !maps.Equal(got.Headers, tt.want.Headers) {
				t.Errorf("Headers = %v, want %v", got.Headers, tt.want.Headers)
			}
			if string(got.Body) != string(tt.want.Body) {
				t.Errorf("Body = %s, want %s", got.Body, tt.want.Body)
			}
		})
	}
}

func TestFormatError_UnrecognizedCode(t *testing.T) {
	_, err := FormatError(errors.New("unknown problem"), reqcommon.APITypeCompletions, "")
	if !errors.Is(err, ErrNoHTTPStatus) {
		t.Errorf("error = %v, want ErrNoHTTPStatus", err)
	}
}

func TestFormatError_HeadersAreCopied(t *testing.T) {
	failure := Error{Code: ResourceExhausted, Msg: "no capacity", Headers: map[string]string{RetryAfterHeaderKey: "5"}}
	got, err := FormatError(failure, reqcommon.APITypeCompletions, "")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	got.Headers[reqcommon.HeaderContentType] = reqcommon.ContentTypeJSON
	if want := map[string]string{RetryAfterHeaderKey: "5"}; !maps.Equal(failure.Headers, want) {
		t.Errorf("error headers = %v, want %v", failure.Headers, want)
	}
}
