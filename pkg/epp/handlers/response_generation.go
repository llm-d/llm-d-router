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
	"bytes"
	"encoding/json"
	"time"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
)

func (r *RequestContext) observesGeneratedStream() bool {
	enabled, _ := scheduling.ReadRequestAttribute[bool](r.SchedulingRequest, fwkrh.ObserveGeneratedStreamKey)
	return enabled
}

func (r *RequestContext) observeOpenAIStream(lines []byte, now time.Time) {
	for line := range bytes.SplitSeq(lines, []byte("\n")) {
		payload, ok := reqcommon.SSEDataPayload(line)
		if !ok {
			continue
		}
		if reqcommon.SSEIsDone(payload) {
			r.StreamCompleted = !r.generationStreamFailed
			continue
		}
		if !r.GeneratedTokenTimestamp.IsZero() && !bytes.Contains(payload, []byte(`"error"`)) {
			continue
		}
		var event struct {
			Error   json.RawMessage
			Choices []struct {
				Text  string
				Delta struct {
					Content          string
					Reasoning        string
					ReasoningContent string `json:"reasoning_content"`
					ToolCalls        []struct {
						Function struct{ Name, Arguments string }
					} `json:"tool_calls"`
				}
			}
		}
		if json.Unmarshal(payload, &event) != nil {
			continue
		}
		if len(event.Error) > 0 && !bytes.Equal(event.Error, []byte("null")) {
			r.generationStreamFailed = true
			r.StreamCompleted = false
			continue
		}
		if !r.GeneratedTokenTimestamp.IsZero() {
			continue
		}
		for _, choice := range event.Choices {
			delta := choice.Delta
			if choice.Text != "" || delta.Content != "" || delta.Reasoning != "" || delta.ReasoningContent != "" {
				r.GeneratedTokenTimestamp = now
				break
			}
			for _, tool := range delta.ToolCalls {
				if tool.Function.Name != "" || tool.Function.Arguments != "" {
					r.GeneratedTokenTimestamp = now
					break
				}
			}
		}
	}
}
