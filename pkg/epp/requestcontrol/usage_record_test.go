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
	"testing"

	"github.com/stretchr/testify/assert"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
)

func TestNoteTerminalUsageDoesNotEstimate(t *testing.T) {
	shed := &RequestContext{Request: &Request{
		RawBody: []byte("sheddable prompt with many words"),
		Headers: map[string]string{reqcommon.RequestIDHeaderKey: "shed-1"},
	}}
	NoteTerminalUsage(shed, errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "system saturated"})
	assert.Equal(t, &UsageRecord{Outcome: UsageOutcomeShed, RequestID: "shed-1"}, shed.UsageRecord)
	assert.True(t, shed.UsageRecord.Complete())

	missingID := &RequestContext{Request: &Request{RawBody: []byte("no header on this prompt")}}
	NoteTerminalUsage(missingID, errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "system saturated"})
	assert.Empty(t, missingID.UsageRecord.RequestID, "a missing x-request-id stays empty")
	assert.True(t, missingID.UsageRecord.Complete(), "an explicit shed zero stays complete")

	failed := &RequestContext{Request: &Request{RawBody: []byte("count these words anyway")}}
	NoteTerminalUsage(failed, errcommon.Error{Code: errcommon.BadRequest, Msg: "model not found"})
	assert.Equal(t, &UsageRecord{Outcome: UsageOutcomeError}, failed.UsageRecord)
	assert.True(t, failed.UsageRecord.Complete())

	NoteTerminalUsage(failed, errcommon.Error{Code: errcommon.ResourceExhausted, Msg: "later shed"})
	assert.Equal(t, UsageOutcomeError, failed.UsageRecord.Outcome, "a record already written stays")
}

func TestUsageRecordComplete(t *testing.T) {
	engine := &UsageRecord{PromptTokens: 7, CompletionTokens: 10, TotalTokens: 17, Outcome: UsageOutcomeCompleted, RequestID: "3f2a", fromEngine: true}
	assert.True(t, engine.Complete())

	mismatch := &UsageRecord{PromptTokens: 7, CompletionTokens: 10, TotalTokens: 99, Outcome: UsageOutcomeCompleted, RequestID: "3f2a", fromEngine: true}
	assert.False(t, mismatch.Complete())

	noUsage := &UsageRecord{Outcome: UsageOutcomeCompleted, RequestID: "3f2a"}
	assert.False(t, noUsage.Complete())

	noRequestID := &UsageRecord{PromptTokens: 7, CompletionTokens: 10, TotalTokens: 17, Outcome: UsageOutcomeCompleted, fromEngine: true}
	assert.False(t, noRequestID.Complete(), "completed usage without a client request id is incomplete")
}

func TestUsageRequestIDIgnoresGeneratedHeader(t *testing.T) {
	reqCtx := &RequestContext{
		RequestHeadersSeen: true,
		Request:            &Request{Headers: map[string]string{reqcommon.RequestIDHeaderKey: "generated-id"}},
	}
	assert.Empty(t, UsageRequestID(reqCtx), "a generated id is not the usage-record request id")

	reqCtx.ClientRequestIDPresent = true
	reqCtx.Request.Headers[reqcommon.RequestIDHeaderKey] = "3f2a"
	assert.Equal(t, "3f2a", UsageRequestID(reqCtx))
}
