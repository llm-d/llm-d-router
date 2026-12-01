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

package requesthandling

import (
	"testing"

	"github.com/stretchr/testify/assert"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
)

func TestResponseChargedTokens(t *testing.T) {
	tokenized := &fwkrequest.InferenceRequestBody{
		TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{{1, 2, 3}, {4, 5}}),
	}
	tests := []struct {
		name           string
		response       Response
		body           *fwkrequest.InferenceRequestBody
		wantPrompt     int
		wantCompletion int
	}{
		{
			name:           "usage_reported",
			response:       Response{Usage: fwkrequest.Usage{PromptTokens: 100, CompletionTokens: 20}, StreamedEvents: 7},
			body:           tokenized,
			wantPrompt:     100,
			wantCompletion: 20,
		},
		{
			name:           "completion_missing_uses_events_and_tokenized_prompt",
			response:       Response{StreamedEvents: 7},
			body:           tokenized,
			wantPrompt:     5,
			wantCompletion: 7,
		},
		{
			name:           "completion_missing_keeps_reported_prompt",
			response:       Response{Usage: fwkrequest.Usage{PromptTokens: 100}, StreamedEvents: 7},
			body:           tokenized,
			wantPrompt:     100,
			wantCompletion: 7,
		},
		{
			name:           "completion_missing_without_body",
			response:       Response{StreamedEvents: 7},
			wantCompletion: 7,
		},
		{
			name:     "no_usage_and_no_events_charges_nothing",
			response: Response{},
			body:     tokenized,
		},
		{
			name:       "prompt_only_usage_without_events",
			response:   Response{Usage: fwkrequest.Usage{PromptTokens: 100}},
			body:       tokenized,
			wantPrompt: 100,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			prompt, completion := tt.response.ChargedTokens(tt.body)
			assert.Equal(t, tt.wantPrompt, prompt)
			assert.Equal(t, tt.wantCompletion, completion)
		})
	}
}
