/*
Copyright 2025 The Kubernetes Authors.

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

package semconv

import (
	"testing"

	"go.opentelemetry.io/otel/attribute"
)

func TestGenAISemanticConventions(t *testing.T) {
	tests := []struct {
		name     string
		got      attribute.KeyValue
		wantKey  string
		wantType attribute.Type
	}{
		{
			name:     "GenAIRequestModel",
			got:      GenAIRequestModel("meta-llama/Llama-3-70b"),
			wantKey:  "gen_ai.request.model",
			wantType: attribute.STRING,
		},
		{
			name:     "GenAIRequestID",
			got:      GenAIRequestID("req-12345"),
			wantKey:  "gen_ai.request.id",
			wantType: attribute.STRING,
		},
		{
			name:     "GenAIConversationID",
			got:      GenAIConversationID("conv_5j66UpCpwteGg4YSxUnt7lPY"),
			wantKey:  "gen_ai.conversation.id",
			wantType: attribute.STRING,
		},
		{
			name:     "GenAIUsageInputTokens",
			got:      GenAIUsageInputTokens(100),
			wantKey:  "gen_ai.usage.input_tokens",
			wantType: attribute.INT64,
		},
		{
			name:     "GenAIUsageOutputTokens",
			got:      GenAIUsageOutputTokens(10),
			wantKey:  "gen_ai.usage.output_tokens",
			wantType: attribute.INT64,
		},
		{
			name:     "GenAIUsageCacheReadInputTokens",
			got:      GenAIUsageCacheReadInputTokens(64),
			wantKey:  "gen_ai.usage.cache_read.input_tokens",
			wantType: attribute.INT64,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if string(tt.got.Key) != tt.wantKey {
				t.Errorf("got key %q, want %q", tt.got.Key, tt.wantKey)
			}
			if tt.got.Value.Type() != tt.wantType {
				t.Errorf("got type %v, want %v", tt.got.Value.Type(), tt.wantType)
			}
		})
	}
}
