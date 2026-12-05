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

package handlers

import (
	"errors"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

const (
	// UsageOutcomeCompleted is a response that finished without an error status.
	UsageOutcomeCompleted = "completed"
	// UsageOutcomeShed is the picker HTTP 429 before a response body.
	UsageOutcomeShed = "shed"
	// UsageOutcomeError is any other failure before a usage object.
	UsageOutcomeError = "error"
)

// UsageRecord is one finished request's engine token counts and outcome.
// Counts come from the engine usage object, or are an explicit zero on a shed or an error.
// The picker does not estimate a missing count.
type UsageRecord struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
	Outcome          string
	// fromEngine is true when the three counts were copied from an engine usage object.
	fromEngine bool
}

// Complete reports whether this record can be used for cost.
// A completed record is complete only when the counts came from an engine usage object
// and total equals prompt plus completion.
// A shed or an error is complete only as an explicit zero.
// A completed response with no usage object is not complete.
func (r *UsageRecord) Complete() bool {
	if r == nil || r.TotalTokens != r.PromptTokens+r.CompletionTokens {
		return false
	}
	switch r.Outcome {
	case UsageOutcomeShed, UsageOutcomeError:
		return r.PromptTokens == 0 && r.CompletionTokens == 0 && r.TotalTokens == 0
	case UsageOutcomeCompleted:
		return r.fromEngine
	default:
		return false
	}
}

// completedUsageRecord copies the three engine counts. It does not estimate them from text.
func completedUsageRecord(usage fwkrequest.Usage, fromEngine bool) *UsageRecord {
	return &UsageRecord{
		PromptTokens:     usage.PromptTokens,
		CompletionTokens: usage.CompletionTokens,
		TotalTokens:      usage.TotalTokens,
		Outcome:          UsageOutcomeCompleted,
		fromEngine:       fromEngine,
	}
}

// NoteTerminalUsage writes one zero-charge record when a request ends before a response body.
// HTTP 429 is a shed. Any other error is an error. A record already written is left in place.
// Token counts stay zero. The request text is not counted.
func NoteTerminalUsage(reqCtx *RequestContext, err error) {
	if reqCtx == nil || err == nil || reqCtx.UsageRecord != nil {
		return
	}
	outcome := UsageOutcomeError
	var e errcommon.Error
	if errors.As(err, &e) && e.Code == errcommon.ResourceExhausted {
		outcome = UsageOutcomeShed
	}
	reqCtx.UsageRecord = &UsageRecord{Outcome: outcome}
	fairnessID, _ := extractFairnessAndPriority(reqCtx)
	metrics.RecordUsageRecord(fairnessID, outcome, reqCtx.UsageRecord.Complete())
}
