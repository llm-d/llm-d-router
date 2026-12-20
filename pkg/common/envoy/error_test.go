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

package envoy

import (
	"errors"
	"fmt"
	"maps"
	"testing"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"google.golang.org/grpc/codes"
	"google.golang.org/protobuf/proto"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestBuildErrResponse(t *testing.T) {
	tests := []struct {
		name           string
		err            error
		apiType        reqcommon.APIType
		requestID      string
		wantHTTPStatus envoyTypePb.StatusCode
		wantGRPCStatus *extProcPb.GrpcStatus
		wantBody       string
		wantGRPCErr    bool
		wantHeaders    map[string]string
	}{
		{
			name:           "BadRequest returns 400",
			err:            errcommon.Error{Code: errcommon.BadRequest, Msg: "invalid model name"},
			wantHTTPStatus: envoyTypePb.StatusCode_BadRequest,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.InvalidArgument)},
			wantBody:       `{"error":{"message":"invalid model name","type":"invalid_request_error","code":400}}`,
		},
		{
			name:           "Unauthorized returns 401",
			err:            errcommon.Error{Code: errcommon.Unauthorized, Msg: "missing token"},
			wantHTTPStatus: envoyTypePb.StatusCode_Unauthorized,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.Unauthenticated)},
			wantBody:       `{"error":{"message":"missing token","type":"authentication_error","code":401}}`,
		},
		{
			name:           "Forbidden returns 403",
			err:            errcommon.Error{Code: errcommon.Forbidden, Msg: "unsafe content blocked"},
			wantHTTPStatus: envoyTypePb.StatusCode_Forbidden,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.PermissionDenied)},
			wantBody:       `{"error":{"message":"unsafe content blocked","type":"permission_error","code":403}}`,
		},
		{
			name:           "NotFound returns 404",
			err:            errcommon.Error{Code: errcommon.NotFound, Msg: "model not found"},
			wantHTTPStatus: envoyTypePb.StatusCode_NotFound,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.NotFound)},
			wantBody:       `{"error":{"message":"model not found","type":"not_found_error","code":404}}`,
		},
		{
			name:           "PreconditionFailed returns 412 and gRPC FAILED_PRECONDITION",
			err:            errcommon.Error{Code: errcommon.PreconditionFailed, Msg: "revision mismatch"},
			wantHTTPStatus: envoyTypePb.StatusCode_PreconditionFailed,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.FailedPrecondition)},
			wantBody:       `{"error":{"message":"revision mismatch","type":"invalid_request_error","code":412}}`,
		},
		{
			name:           "PayloadTooLarge returns 413",
			err:            errcommon.Error{Code: errcommon.PayloadTooLarge, Msg: "request body too large"},
			wantHTTPStatus: envoyTypePb.StatusCode_PayloadTooLarge,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.ResourceExhausted)},
			wantBody:       `{"error":{"message":"request body too large","type":"invalid_request_error","code":413}}`,
		},
		{
			name:           "RequestTimeout returns 408",
			err:            errcommon.Error{Code: errcommon.RequestTimeout, Msg: "request body not received"},
			wantHTTPStatus: envoyTypePb.StatusCode_RequestTimeout,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.DeadlineExceeded)},
			wantBody:       `{"error":{"message":"request body not received","type":"invalid_request_error","code":408}}`,
		},
		{
			name:           "ResourceExhausted returns 429",
			err:            errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "no capacity"},
			wantHTTPStatus: envoyTypePb.StatusCode_TooManyRequests,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.ResourceExhausted)},
			wantBody:       `{"error":{"message":"no capacity","type":"rate_limit_error","code":429}}`,
		},
		{
			name:           "Internal returns 500",
			err:            errcommon.Error{Code: errcommon.Internal, Msg: "unexpected failure"},
			wantHTTPStatus: envoyTypePb.StatusCode_InternalServerError,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.Internal)},
			wantBody:       `{"error":{"message":"unexpected failure","type":"server_error","code":500}}`,
		},
		{
			name:           "ServiceUnavailable returns 503",
			err:            errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "no endpoints"},
			wantHTTPStatus: envoyTypePb.StatusCode_ServiceUnavailable,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.Unavailable)},
			wantBody:       `{"error":{"message":"no endpoints","type":"server_error","code":503}}`,
		},
		{
			name:           "message is JSON-escaped",
			err:            errcommon.Error{Code: errcommon.BadRequest, Msg: `json: cannot unmarshal string into Go struct field "messages"`},
			wantHTTPStatus: envoyTypePb.StatusCode_BadRequest,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.InvalidArgument)},
			wantBody:       `{"error":{"message":"json: cannot unmarshal string into Go struct field \"messages\"","type":"invalid_request_error","code":400}}`,
		},
		{
			name:           "HTML characters are not escaped",
			err:            errcommon.Error{Code: errcommon.BadRequest, Msg: "invalid character '<' looking for beginning of value"},
			wantHTTPStatus: envoyTypePb.StatusCode_BadRequest,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.InvalidArgument)},
			wantBody:       `{"error":{"message":"invalid character '<' looking for beginning of value","type":"invalid_request_error","code":400}}`,
		},
		{
			name:           "Messages API BadRequest uses the Anthropic envelope",
			err:            errcommon.Error{Code: errcommon.BadRequest, Msg: "must have valid messages field"},
			apiType:        reqcommon.APITypeMessages,
			wantHTTPStatus: envoyTypePb.StatusCode_BadRequest,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.InvalidArgument)},
			wantBody:       `{"type":"error","error":{"type":"invalid_request_error","message":"must have valid messages field"}}`,
		},
		{
			name:           "Messages API Internal maps to api_error",
			err:            errcommon.Error{Code: errcommon.Internal, Msg: "no pods available in datastore"},
			apiType:        reqcommon.APITypeMessages,
			wantHTTPStatus: envoyTypePb.StatusCode_InternalServerError,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.Internal)},
			wantBody:       `{"type":"error","error":{"type":"api_error","message":"no pods available in datastore"}}`,
		},
		{
			name:           "Messages API ServiceUnavailable maps to overloaded_error",
			err:            errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "no endpoints"},
			apiType:        reqcommon.APITypeMessages,
			wantHTTPStatus: envoyTypePb.StatusCode_ServiceUnavailable,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.Unavailable)},
			wantBody:       `{"type":"error","error":{"type":"overloaded_error","message":"no endpoints"}}`,
		},
		{
			name:           "Messages API PayloadTooLarge maps to request_too_large",
			err:            errcommon.Error{Code: errcommon.PayloadTooLarge, Msg: "request body too large"},
			apiType:        reqcommon.APITypeMessages,
			wantHTTPStatus: envoyTypePb.StatusCode_PayloadTooLarge,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.ResourceExhausted)},
			wantBody:       `{"type":"error","error":{"type":"request_too_large","message":"request body too large"}}`,
		},
		{
			name:           "request_id_is_appended_to_the_message",
			err:            errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "request timed out in queue: request TTL expired"},
			requestID:      "req-1",
			wantHTTPStatus: envoyTypePb.StatusCode_TooManyRequests,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.ResourceExhausted)},
			wantBody:       `{"error":{"message":"request timed out in queue: request TTL expired (request_id: req-1)","type":"rate_limit_error","code":429}}`,
		},
		{
			name:           "request_id_is_appended_in_the_anthropic_envelope",
			err:            errcommon.Error{Code: errcommon.ServiceUnavailable, Msg: "failed to find endpoint candidates for serving the request"},
			apiType:        reqcommon.APITypeMessages,
			requestID:      "req-2",
			wantHTTPStatus: envoyTypePb.StatusCode_ServiceUnavailable,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.Unavailable)},
			wantBody:       `{"type":"error","error":{"type":"overloaded_error","message":"failed to find endpoint candidates for serving the request (request_id: req-2)"}}`,
		},
		{
			name:        "plain error returns gRPC error",
			err:         errors.New("unknown problem"),
			wantGRPCErr: true,
		},
		{
			name:           "headers follow content-type",
			err:            errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "no capacity", Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated), errcommon.RetryAfterHeaderKey: "5"}},
			wantHTTPStatus: envoyTypePb.StatusCode_TooManyRequests,
			wantGRPCStatus: &extProcPb.GrpcStatus{Status: uint32(codes.ResourceExhausted)},
			wantBody:       `{"error":{"message":"no capacity","type":"rate_limit_error","code":429}}`,
			wantHeaders:    map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated), errcommon.RetryAfterHeaderKey: "5"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			resp, err := BuildErrResponse(tt.err, tt.apiType, tt.requestID)

			if tt.wantGRPCErr {
				if err == nil {
					t.Fatal("expected gRPC error, got nil")
				}
				if resp != nil {
					t.Errorf("expected nil response on gRPC error, got %v", resp)
				}
				return
			}

			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if resp == nil {
				t.Fatal("expected response, got nil")
			}

			ir := resp.GetImmediateResponse()
			if ir == nil {
				t.Fatal("expected ImmediateResponse, got nil")
			}
			if ir.GetStatus().GetCode() != tt.wantHTTPStatus {
				t.Errorf("HTTP status = %v, want %v", ir.GetStatus().GetCode(), tt.wantHTTPStatus)
			}
			if got := ir.GetGrpcStatus(); !proto.Equal(got, tt.wantGRPCStatus) {
				t.Errorf("gRPC status = %v, want %v", got, tt.wantGRPCStatus)
			}
			if got := string(ir.GetBody()); got != tt.wantBody {
				t.Errorf("body = %s, want %s", got, tt.wantBody)
			}

			setHeaders := ir.GetHeaders().GetSetHeaders()
			if len(setHeaders) != len(tt.wantHeaders)+1 {
				t.Fatalf("headers = %v, want content-type and %d more", setHeaders, len(tt.wantHeaders))
			}
			if key, value := setHeaders[0].GetHeader().GetKey(), string(setHeaders[0].GetHeader().GetRawValue()); key != "content-type" || value != "application/json" {
				t.Errorf("first header = %s: %s, want content-type: application/json", key, value)
			}
			for _, h := range setHeaders[1:] {
				key, value := h.GetHeader().GetKey(), string(h.GetHeader().GetRawValue())
				if want := tt.wantHeaders[key]; value != want {
					t.Errorf("header %q = %q, want %q", key, value, want)
				}
			}
		})
	}
}

// BuildErrResponse formats the error without its headers, so the caller's error
// must keep them.
func TestBuildErrResponse_LeavesErrorHeaders(t *testing.T) {
	failure := errcommon.Error{
		Code:    errcommon.ResourceExhausted,
		Msg:     "no capacity",
		Headers: map[string]string{errcommon.RetryAfterHeaderKey: "5"},
	}
	if _, err := BuildErrResponse(failure, reqcommon.APITypeCompletions, "req-1"); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if want := map[string]string{errcommon.RetryAfterHeaderKey: "5"}; !maps.Equal(failure.Headers, want) {
		t.Errorf("error headers = %v, want %v", failure.Headers, want)
	}
}

// BuildErrResponse reads the headers from the error itself, so it must
// recognize an error in the same forms as FormatError.
func TestBuildErrResponse_HeadersMatchFormatError(t *testing.T) {
	failure := errcommon.Error{
		Code:    errcommon.ResourceExhausted,
		Msg:     "no capacity",
		Headers: map[string]string{errcommon.RetryAfterHeaderKey: "5"},
	}
	for _, tt := range []struct {
		name string
		err  error
	}{
		{name: "value", err: failure},
		{name: "pointer", err: &failure},
		{name: "wrapped", err: fmt.Errorf("rejected: %w", failure)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			formatted, formatErr := errcommon.FormatError(tt.err, reqcommon.APITypeCompletions, "req-1")
			resp, err := BuildErrResponse(tt.err, reqcommon.APITypeCompletions, "req-1")
			if formatErr != nil {
				if err == nil {
					t.Fatalf("FormatError failed with %v, BuildErrResponse returned a reply", formatErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}

			got := map[string]string{}
			for _, h := range resp.GetImmediateResponse().GetHeaders().GetSetHeaders() {
				got[h.GetHeader().GetKey()] = string(h.GetHeader().GetRawValue())
			}
			want := map[string]string{reqcommon.HeaderContentType: reqcommon.ContentTypeJSON}
			maps.Copy(want, formatted.Headers)
			if !maps.Equal(got, want) {
				t.Errorf("reply headers = %v, want %v", got, want)
			}
		})
	}
}

func BenchmarkBuildErrResponse(b *testing.B) {
	for _, bm := range []struct {
		name string
		err  errcommon.Error
	}{
		{name: "plain", err: errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "no capacity"}},
		{name: "retry_after", err: errcommon.Error{
			Code:    errcommon.ResourceExhausted,
			Msg:     "no capacity",
			Headers: map[string]string{errcommon.RetryAfterHeaderKey: "5"},
		}},
	} {
		b.Run(bm.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := BuildErrResponse(bm.err, reqcommon.APITypeCompletions, "req-1"); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
