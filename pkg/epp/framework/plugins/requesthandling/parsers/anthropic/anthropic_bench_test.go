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

package anthropic

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"maps"
	"math/rand/v2"
	"testing"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/test/utils/openaibench"
)

// benchMessagesBody converts chat messages and tools into a /v1/messages body: a
// leading system message becomes the top-level system prompt, tool calls become
// tool_use blocks, and tool replies become tool_result blocks.
func benchMessagesBody(b *testing.B, chat, tools []any) []byte {
	b.Helper()
	body := map[string]any{
		"model":       openaibench.Model,
		"stream":      true,
		"max_tokens":  1024,
		"temperature": 0.7,
	}
	messages := make([]any, 0, len(chat))
	for _, m := range chat {
		msg := maps.Clone(m.(map[string]any))
		switch {
		case msg["role"] == "system":
			body["system"] = msg["content"]
			continue
		case msg["tool_calls"] != nil:
			call := msg["tool_calls"].([]any)[0].(map[string]any)
			fn := call["function"].(map[string]any)
			msg = map[string]any{"role": "assistant", "content": []any{map[string]any{
				"type": "tool_use", "id": call["id"], "name": fn["name"], "input": json.RawMessage(fn["arguments"].(string)),
			}}}
		case msg["role"] == "tool":
			msg = map[string]any{"role": "user", "content": []any{map[string]any{
				"type": "tool_result", "tool_use_id": msg["tool_call_id"], "content": msg["content"],
			}}}
		}
		messages = append(messages, msg)
	}
	body["messages"] = messages
	if len(tools) > 0 {
		converted := make([]any, len(tools))
		for i, tool := range tools {
			fn := tool.(map[string]any)["function"].(map[string]any)
			converted[i] = map[string]any{"name": fn["name"], "description": fn["description"], "input_schema": fn["parameters"]}
		}
		body["tools"] = converted
	}
	data, err := json.Marshal(body)
	if err != nil {
		b.Fatal(err)
	}
	return data
}

// benchImageMessage returns one user message of text and count inline images.
func benchImageMessage(textBytes, count, rawBytes int) []any {
	raw := make([]byte, rawBytes)
	r := rand.New(rand.NewPCG(1, 2)) //nolint:gosec // deterministic benchmark data
	for i := range raw {
		raw[i] = byte(r.Uint32())
	}
	data := base64.StdEncoding.EncodeToString(raw)
	blocks := make([]any, 0, 1+count)
	blocks = append(blocks, map[string]any{"type": "text", "text": openaibench.Text(textBytes)})
	for range count {
		blocks = append(blocks, map[string]any{"type": "image", "source": map[string]any{
			"type": "base64", "media_type": "image/png", "data": data,
		}})
	}
	return []any{map[string]any{"role": "user", "content": blocks}}
}

var (
	benchmarkParseResult *fwkrh.ParseResult
	benchmarkMessages    []request.AnthropicMessage
	benchmarkSystem      request.AnthropicContent
	benchmarkTools       []request.AnthropicTool
)

// BenchmarkAnthropicParser_ParseRequest measures /v1/messages parsing on the
// workloads of BenchmarkOpenAIParser_ChatCompletions, converted to the Messages
// API. ParseRequestAndRead adds the first read of the messages, system prompt,
// and tools, as the estimate tokenizer does.
func BenchmarkAnthropicParser_ParseRequest(b *testing.B) {
	workloads := []struct {
		name string
		body []byte
	}{
		{name: "Text/ISL8K", body: benchMessagesBody(b, openaibench.Conversation(8*1024, 1), nil)},
		{name: "Text/ISL32K", body: benchMessagesBody(b, openaibench.Conversation(32*1024, 1), nil)},
		{name: "Text/ISL32K-32turns", body: benchMessagesBody(b, openaibench.Conversation(32*1024, 32), nil)},
		{name: "Text/ISL128K-64turns", body: benchMessagesBody(b, openaibench.Conversation(128*1024, 64), nil)},
		{name: "Agentic/ISL32K-20tools-8calls", body: benchMessagesBody(b, openaibench.AgenticConversation(32*1024, 8), openaibench.Tools(20))},
		{name: "MM/Image1MiBx4-ISL8K", body: benchMessagesBody(b, benchImageMessage(8*1024*openaibench.BytesPerToken, 4, 1024*1024), nil)},
	}

	parser := NewAnthropicParser()
	headers := map[string]string{":path": reqcommon.PathMessages}
	ctx := context.Background()
	stages := []struct {
		name string
		run  func(body []byte) error
	}{
		{name: "ParseRequest", run: func(body []byte) error {
			result, err := parser.ParseRequest(ctx, body, headers)
			benchmarkParseResult = result
			return err
		}},
		{name: "ParseRequestAndRead", run: func(body []byte) error {
			result, err := parser.ParseRequest(ctx, body, headers)
			if err != nil {
				return err
			}
			benchmarkMessages = result.Body.Messages.Messages()
			benchmarkSystem = result.Body.Messages.System()
			benchmarkTools = result.Body.Messages.Tools()
			return nil
		}},
	}

	for _, wl := range workloads {
		b.Run(wl.name, func(b *testing.B) {
			for _, stage := range stages {
				b.Run(stage.name, func(b *testing.B) {
					b.ReportAllocs()
					b.SetBytes(int64(len(wl.body)))
					for b.Loop() {
						if err := stage.run(wl.body); err != nil {
							b.Fatal(err)
						}
					}
					b.ReportMetric(float64(len(wl.body))/1024, "body-KiB")
				})
			}
		})
	}
}
