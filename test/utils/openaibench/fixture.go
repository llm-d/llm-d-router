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

// Package openaibench contains shared synthetic OpenAI benchmark fixtures.
package openaibench

import (
	"encoding/json"
	"fmt"
	"maps"
	"strings"
	"testing"
)

// BytesPerToken approximates English text for sizing input sequence length (ISL).
const BytesPerToken = 4

// Model is the model name used by the synthetic fixtures.
const Model = "meta-llama/Llama-3.1-8B-Instruct"

// Text returns n bytes of ASCII prose containing quotes, newlines, and tabs
// so the decoder exercises string unescaping.
func Text(n int) string {
	const sentence = "The router said \"send it to the least loaded pod\" and the pod replied.\n\tQueue depth: 12, KV cache: 0.43. "
	var sb strings.Builder
	sb.Grow(n + len(sentence))
	for sb.Len() < n {
		sb.WriteString(sentence)
	}
	return sb.String()[:n]
}

// Conversation spreads islTokens of text across turns messages. Multi-turn
// conversations start with a system prompt, alternate user and assistant, and end on user.
func Conversation(islTokens, turns int) []any {
	perTurn := islTokens * BytesPerToken / turns
	messages := make([]any, 0, turns)
	for i := range turns {
		role := "user"
		switch {
		case turns > 1 && i == 0:
			role = "system"
		case i%2 == 0:
			role = "assistant"
		}
		messages = append(messages, map[string]any{"role": role, "content": Text(perTurn)})
	}
	return messages
}

// AgenticConversation is a system prompt and user turn followed by toolRounds
// assistant tool calls, each answered by a tool result.
func AgenticConversation(islTokens, toolRounds int) []any {
	messages := Conversation(islTokens/2, 2)
	perResult := islTokens * BytesPerToken / 2 / toolRounds
	for i := range toolRounds {
		id := fmt.Sprintf("call_%d", i)
		messages = append(messages,
			map[string]any{
				"role":    "assistant",
				"content": nil,
				"tool_calls": []any{map[string]any{
					"id":   id,
					"type": "function",
					"function": map[string]any{
						"name":      fmt.Sprintf("tool_%d", i),
						"arguments": `{"query":"pods with the lowest queue depth","limit":10}`,
					},
				}},
			},
			map[string]any{"role": "tool", "tool_call_id": id, "content": Text(perResult)},
		)
	}
	return messages
}

// Tools builds representative tool schemas.
func Tools(n int) []any {
	tools := make([]any, n)
	for i := range n {
		tools[i] = map[string]any{
			"type": "function",
			"function": map[string]any{
				"name":        fmt.Sprintf("tool_%d", i),
				"description": Text(200),
				"parameters": map[string]any{
					"type": "object",
					"properties": map[string]any{
						"query":   map[string]any{"type": "string", "description": Text(80)},
						"limit":   map[string]any{"type": "integer", "minimum": 1, "maximum": 100},
						"filters": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					},
					"required": []any{"query"},
				},
			},
		}
	}
	return tools
}

// ChatBody marshals the supplied messages and options for chat completions.
func ChatBody(b testing.TB, messages []any, extra map[string]any) []byte {
	b.Helper()
	body := map[string]any{
		"model":                 Model,
		"messages":              messages,
		"stream":                true,
		"max_completion_tokens": 1024,
		"temperature":           0.7,
	}
	maps.Copy(body, extra)
	data, err := json.Marshal(body)
	if err != nil {
		b.Fatal(err)
	}
	return data
}

// AgenticChat32K builds the parser benchmark's 20-tool, eight-call workload.
// Extra fields can enable wire options without changing the conversation.
func AgenticChat32K(tb testing.TB, extra map[string]any) []byte {
	fields := map[string]any{"tools": Tools(20)}
	maps.Copy(fields, extra)
	return ChatBody(tb, AgenticConversation(32*1024, 8), fields)
}
