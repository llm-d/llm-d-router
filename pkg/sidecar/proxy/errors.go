/*
Copyright 2025 The llm-d Authors.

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

package proxy

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"google.golang.org/grpc/codes"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
)

var errInvalidJSON = errors.New("invalid JSON")

// errPrefillAborted reports a prefill response whose body failed to arrive
// after its status did.
var errPrefillAborted = errors.New("prefill response interrupted")

var errPrefillResponseTooLarge = errors.New("prefill response exceeds size limit")

// errDecodeHeaderTimeout ends a decode request whose response headers did not
// arrive within Config.DecodeHeaderTimeout.
var errDecodeHeaderTimeout = errors.New("decode response headers timed out")

// JSON errors can contain payload values and client-supplied field paths.
func jsonErrorForLog(err error) error {
	var syntaxError *json.SyntaxError
	if errors.As(err, &syntaxError) {
		return fmt.Errorf("invalid JSON syntax at byte %d", syntaxError.Offset)
	}
	var typeError *json.UnmarshalTypeError
	if errors.As(err, &typeError) {
		return fmt.Errorf("invalid JSON value at byte %d", typeError.Offset)
	}
	return err
}

func errorJSONInvalid(w http.ResponseWriter, r *http.Request, err error) error {
	return sendError(w, r, http.StatusBadRequest, err.Error())
}

// errorBadGateway answers a failed call to another pod (prefill, decoder,
// encoder, bootstrap). The raw error can carry internal routing details such
// as dial addresses, so callers log it and the client gets the fixed message
// the coordinator answers upstream connection failures with.
func errorBadGateway(w http.ResponseWriter, r *http.Request) error {
	return sendError(w, r, http.StatusBadGateway, reqcommon.InternalErrorMessage(errorRequestID(r)))
}

// canonicalRequestIDHeader is the key http.Header stores x-request-id under.
// Reading through the canonical spelling skips the canonicalization, and its
// allocation, that Header.Get performs on a lowercase key.
var canonicalRequestIDHeader = http.CanonicalHeaderKey(reqcommon.RequestIDHeaderKey)

// errorRequestID returns the x-request-id of r for an error response or a span
// attribute, or "" if it is missing or fails reqcommon.ValidRequestID.
func errorRequestID(r *http.Request) string {
	if r == nil {
		return ""
	}
	if id := r.Header.Get(canonicalRequestIDHeader); reqcommon.ValidRequestID(id) {
		return id
	}
	return ""
}

func errorInternalServerError(w http.ResponseWriter, r *http.Request, err error) error {
	return sendError(w, r, http.StatusInternalServerError, err.Error())
}

// sendError writes msg in the error envelope of the API r was sent to. A path
// that is not an inference route, which only the decoder catch-all serves, gets
// the envelope DetectAPIType picks for the full path, such as Anthropic for
// /v1/messages/count_tokens. A
// request or URL net/http never produces gets the OpenAI envelope. gRPC
// requests receive a trailers-only gRPC status response, and an UNAVAILABLE
// among them carries routing.SidecarErrorHeader.
func sendError(w http.ResponseWriter, r *http.Request, status int, msg string) error {
	if isGRPCRequest(r) {
		code := grpcframe.LocalHTTPStatusToCode(status)
		if code == codes.Unavailable {
			w.Header().Set(routing.SidecarErrorHeader, "true")
		}
		grpcframe.WriteError(w, code, msg)
		return nil
	}
	path := ""
	if r != nil && r.URL != nil {
		path = r.URL.Path
	}
	return reqcommon.WriteAPIError(w, reqcommon.DetectAPIType(path), status, msg)
}

func isVLLMGRPCPath(p string) bool {
	_, ok := routing.PDVLLMGRPCMethods[strings.TrimSuffix(p, "/")]
	return ok
}

func isVLLMGRPCRequest(r *http.Request) bool {
	return r != nil && r.URL != nil && isVLLMGRPCPath(r.URL.Path)
}

func isGRPCRequest(r *http.Request) bool {
	if r == nil {
		return false
	}
	if grpcframe.IsContentType(r.Header.Get(reqcommon.HeaderContentType)) {
		return true
	}
	if r.URL != nil && strings.TrimSuffix(r.URL.Path, "/") == sglangapiv1.SglangService_Generate_FullMethodName {
		return true
	}
	return isVLLMGRPCRequest(r)
}
