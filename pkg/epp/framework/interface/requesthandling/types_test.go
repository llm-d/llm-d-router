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
		requestBytes   int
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
		{
			name:           "negative_counts_read_as_absent",
			response:       Response{Usage: fwkrequest.Usage{PromptTokens: -5, CompletionTokens: -3}, StreamedEvents: 4},
			body:           tokenized,
			wantPrompt:     5,
			wantCompletion: 4,
		},
		{
			name:           "unparsed_response_charges_by_size",
			response:       Response{ResponseSizeBytes: 3 * fwkrequest.BytesPerToken},
			body:           tokenized,
			requestBytes:   8 * fwkrequest.BytesPerToken,
			wantPrompt:     5,
			wantCompletion: 3,
		},
		{
			name:           "unparsed_response_without_tokenized_prompt_uses_request_size",
			response:       Response{ResponseSizeBytes: 2 * fwkrequest.BytesPerToken},
			requestBytes:   9 * fwkrequest.BytesPerToken,
			wantPrompt:     9,
			wantCompletion: 2,
		},
		{
			name:           "unparsed_response_of_at_least_one_token",
			response:       Response{ResponseSizeBytes: 1},
			requestBytes:   1,
			wantPrompt:     1,
			wantCompletion: 1,
		},
		{
			name:         "error_response_charges_nothing",
			response:     Response{ResponseSizeBytes: 3 * fwkrequest.BytesPerToken, Headers: map[string]string{":status": "500"}},
			body:         tokenized,
			requestBytes: 8 * fwkrequest.BytesPerToken,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			prompt, completion := tt.response.ChargedTokens(tt.body, tt.requestBytes)
			assert.Equal(t, tt.wantPrompt, prompt)
			assert.Equal(t, tt.wantCompletion, completion)
		})
	}
}

func TestResponseChargedTokens_NilResponse(t *testing.T) {
	var r *Response
	prompt, completion := r.ChargedTokens(nil, 0)
	assert.Zero(t, prompt)
	assert.Zero(t, completion)
}

func TestResponseIsErrorResponse(t *testing.T) {
	var nilResp *Response
	assert.False(t, nilResp.IsErrorResponse())

	cases := []struct {
		name    string
		headers map[string]string
		want    bool
	}{
		{name: "empty_headers", headers: nil, want: false},
		{name: "http_200_ok", headers: map[string]string{":status": "200"}, want: false},
		{name: "grpc_ok", headers: map[string]string{":status": "200", "grpc-status": "0"}, want: false},
		{name: "padded_success", headers: map[string]string{":status": " 200 ", "grpc-status": " 0 "}, want: false},
		{name: "redirect", headers: map[string]string{":status": "302"}, want: true},
		{name: "http_400", headers: map[string]string{":status": "400"}, want: true},
		{name: "http_503_status_header", headers: map[string]string{"status": "503"}, want: true},
		{name: "non_numeric_status", headers: map[string]string{":status": "bad"}, want: true},
		{name: "grpc_error", headers: map[string]string{":status": "200", "grpc-status": "13"}, want: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := &Response{Headers: tc.headers}
			assert.Equal(t, tc.want, r.IsErrorResponse())
		})
	}
}
