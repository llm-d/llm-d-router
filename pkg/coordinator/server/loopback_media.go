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

package server

import (
	"context"
	"errors"
	"fmt"
	"net/http"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	coordmetrics "github.com/llm-d/llm-d-router/pkg/coordinator/metrics"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
	"github.com/llm-d/llm-d-router/pkg/coordinator/steps"
)

// errMediaPrefetchMarshal marks a failure to re-encode the rewritten body, a
// coordinator fault rather than a client one.
var errMediaPrefetchMarshal = errors.New("re-encode rewritten request body")

// mediaPrefetchMessage is the client-facing message for a request whose media
// could not be prepared. It echoes no URL: those are client-controlled.
const mediaPrefetchMessage = "failed to fetch or validate request media"

// mediaPrefetchStep returns the replace-media-urls step of pipelineSteps, or
// nil. Under vLLM loopback the callback pipeline receives token IDs, so the
// step has nothing to do there; server.loopback.forward_media runs it before
// the forward instead, with the same parameters.
func mediaPrefetchStep(pipelineSteps []pipeline.Step) pipeline.Step {
	for _, step := range pipelineSteps {
		if _, ok := step.(*steps.ReplaceMediaURLsStep); ok {
			return step
		}
	}
	return nil
}

// forwardsModalities reports whether server.loopback.forward_media lists every
// one of modalities. A request that mixes in another modality stays on the
// direct pipeline as a whole.
func (s *Server) forwardsModalities(modalities []reqcommon.Modality) bool {
	if s.mediaPrefetch == nil {
		return false
	}
	for _, m := range modalities {
		if !s.loopback.ForwardsMedia(m) {
			return false
		}
	}
	return true
}

// prefetchMedia runs replace-media-urls on reqCtx and returns the body
// segments to forward to the frontend. The step downloads every media URL in
// the request under its allowed_domains, private-address, MIME, size and
// timeout checks, and rewrites it in reqCtx.Body as a data URI, so the
// frontend and the workers behind it fetch nothing.
func (s *Server) prefetchMedia(ctx context.Context, reqCtx *pipeline.RequestContext) ([][]byte, error) {
	if err := pipeline.ExecuteStep(ctx, reqCtx, s.mediaPrefetch); err != nil {
		return nil, fmt.Errorf("%s: %w", s.mediaPrefetch.Name(), err)
	}
	body, err := reqcommon.MarshalRequestBodySegments(reqCtx.Body)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", errMediaPrefetchMarshal, err)
	}
	return body, nil
}

// classifyMediaPrefetchError maps a prefetch failure to the client status,
// message and request_error_total error_code. Rejected media (a disallowed
// host, address, scheme, MIME type, size or entry count) and a 4xx from the
// media host are the client's 400. A 5xx from the media host, a timeout or a
// transport failure is a 502, as on the direct pipeline. The message echoes no
// URL and no media-host response.
func classifyMediaPrefetchError(err error, requestID string) (int, string, string) {
	if errors.Is(err, errMediaPrefetchMarshal) {
		return http.StatusInternalServerError, reqcommon.InternalErrorMessage(requestID), coordmetrics.ErrorCodeInternal
	}
	msg := reqcommon.WithRequestID(mediaPrefetchMessage, requestID)
	switch code := coordmetrics.ClassifyErrorCode(err, pipeline.ClassifyOpts); code {
	case coordmetrics.ErrorCodeBadRequest, coordmetrics.ErrorCodeUpstream4xx:
		return http.StatusBadRequest, msg, code
	case coordmetrics.ErrorCodeUpstream5xx:
		return http.StatusBadGateway, msg, code
	default:
		// A timeout or transport failure on the media URL, not a coordinator fault.
		return http.StatusBadGateway, msg, coordmetrics.ErrorCodeUpstreamTransport
	}
}
