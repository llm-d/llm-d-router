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

package engine

import (
	"context"
	"net/http"
	"strconv"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

// selectSSEResponseObserver returns an in-process caller's SSEResponseObserver
// when the session can safely reuse its SSE scan instead of rescanning every
// response chunk in handleResponseBodyAt.
func (s *Session) selectSSEResponseObserver(
	ctx context.Context,
	in ResponseHeadersInput,
	isEventStream bool,
	action ResponseHeaderAction,
) *usage.SSEResponseObserver {
	obs := usage.SSEResponseObserverFromContext(ctx)
	if obs == nil || !s.TrustedCaller {
		return nil
	}
	if !isEventStream || !s.ModelServerStreaming || s.opaqueResponse || in.EndOfStream {
		return nil
	}
	if action.BodyMode != BodyModeStream || action.LengthChanges {
		return nil
	}
	if s.responseStatusCode != "" {
		return nil
	}
	status := in.StatusCode
	if status == 0 {
		status, _ = strconv.Atoi(s.Response.Headers[reqcommon.PseudoHeaderStatus])
	}
	if status < http.StatusOK || status >= http.StatusMultipleChoices {
		return nil
	}
	if s.deps.ToolCallingTelemetryEnabled || s.ObserveBatchPrefill != nil {
		return nil
	}
	if s.apiSurface == reqcommon.APITypeSGLangGenerate.Surface() {
		return nil
	}
	parser, err := s.getOrResolveParser()
	if err != nil {
		return nil
	}
	switch parser.(type) {
	case *openai.OpenAIParser, *vllmhttp.VllmHTTPParser, *anthropic.AnthropicParser:
		return obs
	default:
		return nil
	}
}

// SSEScanAborted reports whether the caller whose SSE scan the session reuses
// stopped scanning before the end of the stream.
func (s *Session) SSEScanAborted() bool {
	return s.sseObserver.Aborted()
}

// syncSSEResponseObserver copies the latest observations from s.sseObserver
// onto s.RequestContext. When flush is true, it first flushes any buffered
// unterminated SSE tail in the caller's scanner. The caller records a chunk
// only after the session hands it on, so before the end of the stream the
// StreamedEvents and Usage that per-chunk plugins see lag by one read; at the
// end of the stream they are exact.
func (s *Session) syncSSEResponseObserver(flush bool) {
	if s.sseObserver == nil {
		return
	}
	if flush {
		s.sseObserver.Flush()
	}
	snap := s.sseObserver.Snapshot()
	if snap.StreamedEvents > s.StreamedEvents {
		s.StreamedEvents = snap.StreamedEvents
	}
	if snap.StreamErrorStatus != 0 && s.responseStatusCode == "" {
		s.ResponseStreamErrorStatus = snap.StreamErrorStatus
		s.responseStatusCode = errcommon.ModelServerStatusCode(strconv.Itoa(snap.StreamErrorStatus))
	}
	s.recordResponseSignals(snap.FinishReason, snap.HasToolCalls)
	if snap.HasUsage {
		var details *fwkrequest.PromptTokenDetails
		if snap.Usage.HasCachedTokens {
			// A count that did not change keeps the details of an earlier chunk.
			if s.Usage.PromptTokenDetails != nil && s.Usage.PromptTokenDetails.CachedTokens == snap.Usage.CachedTokens {
				details = s.Usage.PromptTokenDetails
			} else {
				details = &fwkrequest.PromptTokenDetails{
					CachedTokens: snap.Usage.CachedTokens,
				}
			}
		}
		s.Usage = fwkrequest.Usage{
			PromptTokens:       snap.Usage.PromptTokens,
			CompletionTokens:   snap.Usage.CompletionTokens,
			TotalTokens:        snap.Usage.TotalTokens,
			PromptTokenDetails: details,
		}
	}
}

func (s *Session) recordResponseSignals(finishReason string, hasToolCalls bool) {
	if s.responseStatusCode != "" || (finishReason == "" && !hasToolCalls) {
		return
	}
	if s.ResponseSignals == nil {
		s.ResponseSignals = &requestcontrol.ResponseSignals{}
	}
	if finishReason != "" {
		s.ResponseSignals.FinishReason = finishReason
	}
	if hasToolCalls {
		s.ResponseSignals.HasToolCalls = true
	}
}
