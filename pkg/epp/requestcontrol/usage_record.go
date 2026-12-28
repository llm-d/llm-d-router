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

package requestcontrol

import (
	"errors"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	UsageOutcomeCompleted = "completed"
	UsageOutcomeShed      = "shed"
	UsageOutcomeError     = "error"
)

// UsageRecord is one finished request's engine token counts and outcome.
// Counts come from an engine usage object, or are an explicit zero on a shed or error.
type UsageRecord struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
	Outcome          string
	// RequestID is the original x-request-id. Empty means the header did not arrive.
	RequestID string
	// fromEngine distinguishes a genuine all-zero engine usage object from no usage.
	fromEngine bool
}

// Complete reports whether this record can be used for cost accounting.
func (r *UsageRecord) Complete() bool {
	if r == nil || r.TotalTokens != r.PromptTokens+r.CompletionTokens {
		return false
	}
	switch r.Outcome {
	case UsageOutcomeShed, UsageOutcomeError:
		return r.PromptTokens == 0 && r.CompletionTokens == 0 && r.TotalTokens == 0
	case UsageOutcomeCompleted:
		return r.fromEngine && r.RequestID != ""
	default:
		return false
	}
}

// CompletedUsageRecord copies engine-reported counts without estimating missing usage.
func CompletedUsageRecord(usage fwkrequest.Usage, fromEngine bool, requestID string) *UsageRecord {
	return &UsageRecord{
		PromptTokens:     usage.PromptTokens,
		CompletionTokens: usage.CompletionTokens,
		TotalTokens:      usage.TotalTokens,
		Outcome:          UsageOutcomeCompleted,
		RequestID:        requestID,
		fromEngine:       fromEngine,
	}
}

// UsageRequestID returns only the x-request-id supplied by the client.
func UsageRequestID(reqCtx *RequestContext) string {
	if reqCtx == nil {
		return ""
	}
	if reqCtx.RequestHeadersSeen {
		if !reqCtx.ClientRequestIDPresent || reqCtx.Request == nil {
			return ""
		}
		return reqCtx.Request.Headers[reqcommon.RequestIDHeaderKey]
	}
	if reqCtx.Request == nil {
		return ""
	}
	return reqCtx.Request.Headers[reqcommon.RequestIDHeaderKey]
}

// NoteTerminalUsage writes one zero-charge record when a request fails before
// engine usage is available. An existing record is never replaced.
func NoteTerminalUsage(reqCtx *RequestContext, err error) {
	if reqCtx == nil || err == nil || reqCtx.UsageRecord != nil {
		return
	}
	outcome := UsageOutcomeError
	var e errcommon.Error
	if errors.As(err, &e) && e.Code == errcommon.ResourceExhausted {
		outcome = UsageOutcomeShed
	}
	reqCtx.UsageRecord = &UsageRecord{Outcome: outcome, RequestID: UsageRequestID(reqCtx)}
	fairnessID := reqcommon.DefaultFairnessID
	if reqCtx.SchedulingRequest != nil && reqCtx.SchedulingRequest.FairnessID != "" {
		fairnessID = reqCtx.SchedulingRequest.FairnessID
	}
	metrics.RecordUsageRecord(fairnessID, outcome, reqCtx.UsageRecord.Complete())
}
