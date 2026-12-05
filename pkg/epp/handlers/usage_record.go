package handlers

import fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"

// UsageOutcomeCompleted is the outcome of a response that finished without an error status.
const UsageOutcomeCompleted = "completed"

// UsageRecord is one finished request's engine token counts and outcome.
// Counts come from the engine usage object. They are zero when that object is absent.
type UsageRecord struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
	Outcome          string
}

// completedUsageRecord copies the three engine counts. It does not estimate them from text.
func completedUsageRecord(usage fwkrequest.Usage) *UsageRecord {
	return &UsageRecord{
		PromptTokens:     usage.PromptTokens,
		CompletionTokens: usage.CompletionTokens,
		TotalTokens:      usage.TotalTokens,
		Outcome:          UsageOutcomeCompleted,
	}
}
