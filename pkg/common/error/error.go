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
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"strconv"
	"strings"

	"google.golang.org/grpc/codes"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

// RequestDroppedReasonHeaderKey is the HTTP response header that communicates the specific
// reason the EPP dropped a request.
const RequestDroppedReasonHeaderKey = "x-llm-d-request-dropped-reason"

// RetryAfterHeaderKey is the HTTP response header carrying the advisory retry delay on capacity
// rejections, in RFC 9110 delta-seconds.
const RetryAfterHeaderKey = "retry-after"

// RequestDroppedReason is the reason a request was rejected before dispatch or evicted after dispatch.
type RequestDroppedReason string

const (
	// Rejected — request never reached an inference server.
	RequestDroppedReasonSaturated        RequestDroppedReason = "rejected-saturated"
	RequestDroppedReasonFlowLimit        RequestDroppedReason = "rejected-flow-limit"
	RequestDroppedReasonNoEndpoints      RequestDroppedReason = "rejected-no-endpoints"
	RequestDroppedReasonTTLExpired       RequestDroppedReason = "rejected-ttl-expired"
	RequestDroppedReasonContextCancelled RequestDroppedReason = "rejected-context-cancelled"
	RequestDroppedReasonShuttingDown     RequestDroppedReason = "rejected-shutting-down"
	RequestDroppedReasonInternal         RequestDroppedReason = "rejected-internal"
	RequestDroppedReasonOverQuota        RequestDroppedReason = "rejected-over-quota"
	RequestDroppedReasonSizeLimit        RequestDroppedReason = "rejected-size-limit"

	// Evicted — request was dispatched to an inference server and then killed.
	// The generic "evicted" reason is the current default used by ImmediateResponseEvictor.Evict().
	// The specific sub-reasons are forward-looking for when EvictN() callers specify why they're evicting.
	RequestDroppedReasonEvicted              RequestDroppedReason = "evicted"
	RequestDroppedReasonEvictedQueuePressure RequestDroppedReason = "evicted-queue-pressure"
	RequestDroppedReasonEvictedPriority      RequestDroppedReason = "evicted-priority"
)

// Error is an error struct for errors returned by the epp/bbr server.
type Error struct {
	Code    string
	Msg     string
	Headers map[string]string
}

const (
	Unknown            = "Unknown"
	BadRequest         = "BadRequest"
	Unauthorized       = "Unauthorized"
	Forbidden          = "Forbidden"
	NotFound           = "NotFound"
	PreconditionFailed = "PreconditionFailed"
	PayloadTooLarge    = "PayloadTooLarge"
	RequestTimeout     = "RequestTimeout"
	Internal           = "Internal"
	ServiceUnavailable = "ServiceUnavailable"
	ModelServerError   = "ModelServerError"
	ResourceExhausted  = "ResourceExhausted"
	// ModelServerClientError is a 4xx response from a model server. ModelServerError is a 5xx.
	ModelServerClientError = "ModelServerClientError"
)

// Error returns a string version of the error.
func (e Error) Error() string {
	return fmt.Sprintf("inference error: %s - %s", e.Code, e.Msg)
}

// CanonicalCode returns the error's ErrorCode.
func CanonicalCode(err error) string {
	e, ok := err.(Error)
	if ok {
		return e.Code
	}
	return Unknown
}

// ModelServerStatusCode returns the error code for a model server response
// status, or "" when the status is not an error. A status that is not a number
// is a server error.
func ModelServerStatusCode(status string) string {
	code, err := strconv.Atoi(status)
	switch {
	case err != nil || code >= http.StatusInternalServerError:
		return ModelServerError
	case code >= http.StatusBadRequest:
		return ModelServerClientError
	default:
		return ""
	}
}

func rawHTTPStatus(headers map[string]string) string {
	if len(headers) == 0 {
		return ""
	}
	if status := strings.TrimSpace(headers[reqcommon.PseudoHeaderStatus]); status != "" {
		return status
	}
	return strings.TrimSpace(headers[reqcommon.HeaderStatus])
}

// ResponseHTTPStatus parses the HTTP status code from response headers,
// reading ":status" first and falling back to "status".
func ResponseHTTPStatus(headers map[string]string) (int, bool) {
	status := rawHTTPStatus(headers)
	if status == "" {
		return 0, false
	}
	code, err := strconv.Atoi(status)
	return code, err == nil
}

// IsResponseError reports whether model-server response headers carry an error
// status: a non-OK grpc-status, an HTTP 4xx/5xx status, or a non-numeric HTTP
// status value. Absent status headers return false.
func IsResponseError(headers map[string]string) bool {
	if len(headers) == 0 {
		return false
	}
	if grpcStatus := strings.TrimSpace(headers[grpcframe.HeaderStatus]); grpcStatus != "" && grpcStatus != grpcframe.StatusOK {
		return true
	}
	if status := rawHTTPStatus(headers); status != "" {
		return ModelServerStatusCode(status) != ""
	}
	return false
}

// httpCodes maps a canonical code to the HTTP status it is answered with. The
// envelope derives its error type from the status (reqcommon.ErrorEnvelope).
var httpCodes = map[string]int{
	BadRequest:         http.StatusBadRequest,
	Unauthorized:       http.StatusUnauthorized,
	Forbidden:          http.StatusForbidden,
	NotFound:           http.StatusNotFound,
	PreconditionFailed: http.StatusPreconditionFailed,
	PayloadTooLarge:    http.StatusRequestEntityTooLarge,
	RequestTimeout:     http.StatusRequestTimeout,
	ResourceExhausted:  http.StatusTooManyRequests,
	Internal:           http.StatusInternalServerError,
	ServiceUnavailable: http.StatusServiceUnavailable,
}

// grpcCodes maps a canonical code to the gRPC status of the answer to a gRPC
// request. Without it Envoy derives the status from the HTTP status, which gives
// INTERNAL for 400, UNIMPLEMENTED for 404, UNAVAILABLE for 429, and UNKNOWN for
// 408, 412, 413 and 500. The coordinator reads a conditional-decode cache miss from
// FAILED_PRECONDITION and maps these codes back to HTTP in grpcStatusToHTTPStatus.
var grpcCodes = map[string]codes.Code{
	BadRequest:         codes.InvalidArgument,
	Unauthorized:       codes.Unauthenticated,
	Forbidden:          codes.PermissionDenied,
	NotFound:           codes.NotFound,
	PreconditionFailed: codes.FailedPrecondition,
	PayloadTooLarge:    codes.ResourceExhausted,
	RequestTimeout:     codes.DeadlineExceeded,
	ResourceExhausted:  codes.ResourceExhausted,
	Internal:           codes.Internal,
	ServiceUnavailable: codes.Unavailable,
}

// errorBody serializes the error in the envelope of the API the request was sent to.
// Messages quote request fragments, so HTML characters are written verbatim.
func errorBody(apiType reqcommon.APIType, e Error, httpCode int) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(reqcommon.ErrorEnvelope(apiType, httpCode, e.Msg)); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

// ErrNoHTTPStatus reports that an error carries no canonical code with an HTTP
// status, so it has no response to the client.
var ErrNoHTTPStatus = errors.New("error has no HTTP status")

// Response is the answer to a request that failed, independent of the
// transport that delivers it.
type Response struct {
	// StatusCode is the HTTP status.
	StatusCode int
	// GRPCCode is the status of the answer to a gRPC request. It is codes.OK
	// when the canonical code has no gRPC mapping, and the transport then
	// derives the status from StatusCode.
	GRPCCode codes.Code
	// Headers are a copy of the headers of the error. They do not include the
	// content type of Body, which is always reqcommon.ContentTypeJSON.
	Headers map[string]string
	// Body is the JSON error envelope of the request's API.
	Body []byte
}

// FormatError maps an error to its HTTP status, gRPC status, headers and a JSON
// body in the error envelope of apiType, with requestID appended to the
// message. It returns ErrNoHTTPStatus if the error code is not recognized.
func FormatError(err error, apiType reqcommon.APIType, requestID string) (Response, error) {
	httpCode, ok := httpCodes[CanonicalCode(err)]
	if !ok {
		return Response{}, ErrNoHTTPStatus
	}

	e, _ := err.(Error)
	e.Msg = reqcommon.WithRequestID(e.Msg, requestID)
	body, encodeErr := errorBody(apiType, e, httpCode)
	if encodeErr != nil {
		return Response{}, fmt.Errorf("failed to encode error response: %w", encodeErr)
	}

	return Response{
		StatusCode: httpCode,
		GRPCCode:   grpcCodes[e.Code],
		Headers:    maps.Clone(e.Headers),
		Body:       body,
	}, nil
}
