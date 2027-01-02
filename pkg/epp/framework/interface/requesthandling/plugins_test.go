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

	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func TestPutConditionalDecodeDecision(t *testing.T) {
	tests := []struct {
		name      string
		decisions []ConditionalDecodeDecision
		want      ConditionalDecodeDecision
	}{
		{name: "first_forward_is_recorded", decisions: []ConditionalDecodeDecision{ConditionalDecodeForward}, want: ConditionalDecodeForward},
		{name: "first_miss_is_recorded", decisions: []ConditionalDecodeDecision{ConditionalDecodeMiss}, want: ConditionalDecodeMiss},
		{name: "forward_does_not_replace_miss", decisions: []ConditionalDecodeDecision{ConditionalDecodeMiss, ConditionalDecodeForward}, want: ConditionalDecodeMiss},
		{name: "miss_replaces_forward", decisions: []ConditionalDecodeDecision{ConditionalDecodeForward, ConditionalDecodeMiss}, want: ConditionalDecodeMiss},
		{name: "repeated_miss_stays_miss", decisions: []ConditionalDecodeDecision{ConditionalDecodeMiss, ConditionalDecodeMiss}, want: ConditionalDecodeMiss},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			request := &fwksched.InferenceRequest{}
			for _, decision := range tt.decisions {
				PutConditionalDecodeDecision(request, decision)
			}
			got, ok := request.GetAttribute(ConditionalDecodeHandledAttributeKey)
			assert.True(t, ok)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestResponseHeaderTracker(t *testing.T) {
	var nilTracker *ResponseHeaderTracker
	assert.False(t, nilTracker.Has("x-test"))
	assert.Same(t, t.Context(), WithResponseHeaderTracker(t.Context(), nil))
	MarkResponseHeaderReplaced(t.Context(), "x-test")

	tracker := &ResponseHeaderTracker{}
	ctx := WithResponseHeaderTracker(t.Context(), tracker)
	assert.False(t, tracker.Has(""))
	assert.False(t, tracker.Has("x-test"))
	MarkResponseHeaderReplaced(ctx, "")
	assert.Empty(t, tracker.replaced)

	MarkResponseHeaderReplaced(ctx, "X-Test-Header")
	MarkResponseHeaderReplaced(ctx, "x-test-header")
	assert.True(t, tracker.Has("x-test-header"))
	assert.True(t, tracker.Has("X-TEST-HEADER"))
	assert.False(t, tracker.Has("x-other"))
	assert.Len(t, tracker.replaced, 1)
}
