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

package openai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"maps"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	commonrequest "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
	"github.com/llm-d/llm-d-router/test/utils/openaibench"
)

var (
	benchmarkChatParseResult *fwkrh.ParseResult
	benchmarkChatBody        *fwkrequest.InferenceRequestBody
	benchmarkChatEnvelope    map[string]any
)

func benchBase64(rawBytes int) string {
	raw := make([]byte, rawBytes)
	r := rand.New(rand.NewPCG(1, 2)) //nolint:gosec // deterministic benchmark data
	for i := range raw {
		raw[i] = byte(r.Uint32())
	}
	return base64.StdEncoding.EncodeToString(raw)
}

func benchMultimodalMessage(text string, media ...any) map[string]any {
	blocks := append([]any{map[string]any{"type": "text", "text": text}}, media...)
	return map[string]any{"role": "user", "content": blocks}
}

func benchImageData(rawBytes int) any {
	return map[string]any{
		"type":      "image_url",
		"image_url": map[string]any{"url": "data:image/png;base64," + benchBase64(rawBytes)},
	}
}

func benchImageURL(i int) any {
	return map[string]any{
		"type":      "image_url",
		"image_url": map[string]any{"url": fmt.Sprintf("https://images.example.com/datasets/eval/%06d.png", i)},
	}
}

func benchAudioData(rawBytes int) any {
	return map[string]any{
		"type":        "input_audio",
		"input_audio": map[string]any{"data": benchBase64(rawBytes), "format": "wav"},
	}
}

// benchResponsesInput converts chat messages into Responses API input items.
func benchResponsesInput(messages []any) []any {
	items := make([]any, 0, len(messages))
	for _, m := range messages {
		msg := m.(map[string]any)
		switch {
		case msg["tool_calls"] != nil:
			call := msg["tool_calls"].([]any)[0].(map[string]any)
			fn := call["function"].(map[string]any)
			items = append(items, map[string]any{
				"type": "function_call", "call_id": call["id"], "name": fn["name"], "arguments": fn["arguments"],
			})
		case msg["role"] == "tool":
			items = append(items, map[string]any{
				"type": "function_call_output", "call_id": msg["tool_call_id"], "output": msg["content"],
			})
		default:
			kind := "input_text"
			if msg["role"] == "assistant" {
				kind = "output_text"
			}
			items = append(items, map[string]any{
				"type": "message", "role": msg["role"],
				"content": []any{map[string]any{"type": kind, "text": msg["content"]}},
			})
		}
	}
	return items
}

// benchResponsesTools converts openaibench.Tools into the Responses API's flat function tool shape.
func benchResponsesTools(n int) []any {
	tools := make([]any, n)
	for i, tool := range openaibench.Tools(n) {
		fn := tool.(map[string]any)["function"].(map[string]any)
		tools[i] = map[string]any{"type": "function", "name": fn["name"], "description": fn["description"], "parameters": fn["parameters"]}
	}
	return tools
}

func benchResponsesBody(b *testing.B, input []any, extra map[string]any) []byte {
	b.Helper()
	body := map[string]any{
		"model":             "meta-llama/Llama-3.1-8B-Instruct",
		"input":             input,
		"stream":            true,
		"max_output_tokens": 1024,
		"temperature":       0.7,
	}
	maps.Copy(body, extra)
	data, err := json.Marshal(body)
	if err != nil {
		b.Fatal(err)
	}
	return data
}

// benchWireBytes returns the bytes the tokenizer renders and the director forwards.
func benchWireBytes(result *fwkrh.ParseResult) ([]byte, error) {
	switch payload := result.Body.WirePayload().(type) {
	case fwkrequest.RawPayload:
		return payload, nil
	case fwkrequest.Marshaler:
		return payload.Marshal()
	default:
		return nil, fmt.Errorf("unexpected wire payload %T", payload)
	}
}

var (
	benchmarkWireBytes      []byte
	benchmarkResponsesInput any
	benchmarkChatMessages   []fwkrequest.Message
)

// BenchmarkOpenAIParser_Responses measures /v1/responses parsing on the text and
// agentic workloads of BenchmarkOpenAIParser_ChatCompletions, converted to input
// items. ParseRequestAndReadInput adds the first read of the input, as the
// estimate tokenizer does. Wire adds producing the bytes the tokenizer renders
// and the director forwards.
func BenchmarkOpenAIParser_Responses(b *testing.B) {
	workloads := []struct {
		name string
		body []byte
	}{
		{name: "Text/ISL8K", body: benchResponsesBody(b, benchResponsesInput(openaibench.Conversation(8*1024, 1)), nil)},
		{name: "Text/ISL32K", body: benchResponsesBody(b, benchResponsesInput(openaibench.Conversation(32*1024, 1)), nil)},
		{name: "Text/ISL32K-32turns", body: benchResponsesBody(b, benchResponsesInput(openaibench.Conversation(32*1024, 32)), nil)},
		{name: "Agentic/ISL32K-20tools-8calls", body: benchResponsesBody(b, benchResponsesInput(openaibench.AgenticConversation(32*1024, 8)),
			map[string]any{"tools": benchResponsesTools(20)})},
		{name: "EscapedToolCall/128KiB", body: benchResponsesBody(b, []any{map[string]any{
			"type": "function_call", "call_id": "call_0", "name": "write_file",
			"arguments": strings.Repeat(`{"a":1}`+"\n", 128*1024/11),
		}}, nil)},
	}

	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/responses"}
	ctx := context.Background()
	stages := []struct {
		name string
		run  func(body []byte) error
	}{
		{name: "ParseRequest", run: func(body []byte) error {
			result, err := parser.ParseRequest(ctx, body, headers)
			benchmarkChatParseResult = result
			return err
		}},
		{name: "ParseRequestAndReadInput", run: func(body []byte) error {
			result, err := parser.ParseRequest(ctx, body, headers)
			if err != nil {
				return err
			}
			benchmarkResponsesInput = result.Body.Responses.Input()
			return nil
		}},
		{name: "Wire", run: func(body []byte) error {
			result, err := parser.ParseRequest(ctx, body, headers)
			if err != nil {
				return err
			}
			benchmarkWireBytes, err = benchWireBytes(result)
			return err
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

// BenchmarkOpenAIParser_PromptAndInput measures /v1/completions and /v1/embeddings
// parsing of 32K tokens as one text, as token IDs, and as a batch of texts.
func BenchmarkOpenAIParser_PromptAndInput(b *testing.B) {
	const tokens = 32 * 1024
	const sentence = "The quick brown fox jumps over the lazy dog. "
	text := strings.Repeat(sentence, tokens*openaibench.BytesPerToken/len(sentence))
	ids := make([]int, tokens)
	for i := range ids {
		ids[i] = 1000 + 3*i
	}
	parser := NewOpenAIParser()
	for _, wl := range []struct {
		name, path, field string
		value             any
	}{
		{"Completions/Text", "/v1/completions", "prompt", text},
		{"Completions/TokenIDs", "/v1/completions", "prompt", ids},
		{"Embeddings/Text", "/v1/embeddings", "input", text},
		{"Embeddings/TokenIDs", "/v1/embeddings", "input", ids},
		{"Embeddings/Batch64", "/v1/embeddings", "input", slices.Repeat([]string{text[:len(text)/64]}, 64)},
	} {
		b.Run(wl.name, func(b *testing.B) {
			body, err := json.Marshal(map[string]any{"model": "m", wl.field: wl.value})
			if err != nil {
				b.Fatal(err)
			}
			headers := map[string]string{":path": wl.path}
			b.ReportAllocs()
			b.SetBytes(int64(len(body)))
			for b.Loop() {
				if benchmarkChatParseResult, err = parser.ParseRequest(b.Context(), body, headers); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// benchUserText returns one user message that repeats unit to at least n bytes.
func benchUserText(unit string, n int) []any {
	return []any{map[string]any{"role": "user", "content": strings.Repeat(unit, n/len(unit)+1)}}
}

// BenchmarkOpenAIParser_ChatCompletions measures /v1/chat/completions parsing across
// text-only, multi-turn, agentic, and multimodal workloads. Each workload reports the
// full ParseRequest, ParseRequest with the first read of the messages, and, as
// references, the two decoders ParseRequest falls back to: the typed
// body (UnmarshalExactCase) and the routing envelope (UnmarshalEnvelope).
//
// Run:
//
//	go test -run='^$' -bench=BenchmarkOpenAIParser_ChatCompletions \
//	    -benchmem -count=10 ./pkg/epp/framework/plugins/requesthandling/parsers/openai/ | tee bench.out
//	benchstat bench.out
func BenchmarkOpenAIParser_ChatCompletions(b *testing.B) {
	const shortPrompt = 1024 * openaibench.BytesPerToken
	workloads := []struct {
		name string
		body []byte
	}{
		{name: "Text/ISL1K", body: openaibench.ChatBody(b, openaibench.Conversation(1024, 1), nil)},
		{name: "Text/ISL8K", body: openaibench.ChatBody(b, openaibench.Conversation(8*1024, 1), nil)},
		{name: "Text/ISL32K", body: openaibench.ChatBody(b, openaibench.Conversation(32*1024, 1), nil)},
		{name: "Text/ISL128K", body: openaibench.ChatBody(b, openaibench.Conversation(128*1024, 1), nil)},
		{name: "Text/ISL32K-32turns", body: openaibench.ChatBody(b, openaibench.Conversation(32*1024, 32), nil)},
		{name: "Text/ISL128K-64turns", body: openaibench.ChatBody(b, openaibench.Conversation(128*1024, 64), nil)},
		{name: "Text/ISL32K-CJK", body: openaibench.ChatBody(b, benchUserText("路由器把请求发送到负载最低的节点。", 32*1024*openaibench.BytesPerToken), nil)},
		{name: "Text/ISL32K-EscapedJSON", body: openaibench.ChatBody(b, benchUserText(`{"tool":"search","args":{"q":"pods","n":3}}`+"\n", 32*1024*openaibench.BytesPerToken), nil)},
		{name: "Agentic/ISL32K-20tools-8calls", body: openaibench.AgenticChat32K(b, nil)},
		{name: "MM/ImageURLx4-ISL1K", body: openaibench.ChatBody(b, []any{benchMultimodalMessage(openaibench.Text(shortPrompt),
			benchImageURL(0), benchImageURL(1), benchImageURL(2), benchImageURL(3))}, nil)},
		{name: "MM/Image256KiBx1-ISL1K", body: openaibench.ChatBody(b, []any{benchMultimodalMessage(openaibench.Text(shortPrompt),
			benchImageData(256*1024))}, nil)},
		{name: "MM/Image1MiBx4-ISL8K", body: openaibench.ChatBody(b, []any{benchMultimodalMessage(openaibench.Text(8*1024*openaibench.BytesPerToken),
			benchImageData(1024*1024), benchImageData(1024*1024), benchImageData(1024*1024), benchImageData(1024*1024))}, nil)},
		{name: "MM/Audio2MiBx1-ISL1K", body: openaibench.ChatBody(b, []any{benchMultimodalMessage(openaibench.Text(shortPrompt),
			benchAudioData(2*1024*1024))}, nil)},
		{name: "Mixed/ISL32K-16turns-Image512KiBx2-20tools", body: openaibench.ChatBody(b,
			append(openaibench.Conversation(32*1024, 16), benchMultimodalMessage(openaibench.Text(shortPrompt),
				benchImageData(512*1024), benchImageData(512*1024))),
			map[string]any{"tools": openaibench.Tools(20)})},
	}

	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/chat/completions"}
	ctx := context.Background()
	stages := []struct {
		name string
		run  func(body []byte) error
	}{
		{name: "ParseRequest", run: func(body []byte) error {
			result, err := parser.ParseRequest(ctx, body, headers)
			benchmarkChatParseResult = result
			return err
		}},
		{name: "ParseRequestAndReadMessages", run: func(body []byte) error {
			result, err := parser.ParseRequest(ctx, body, headers)
			if err != nil {
				return err
			}
			benchmarkChatMessages = result.Body.ChatCompletions.Messages()
			return nil
		}},
		{name: "TypedBody", run: func(body []byte) error {
			var chat fwkrequest.ChatCompletionsRequest
			if err := fwkrequest.UnmarshalExactCase(body, &chat); err != nil {
				return err
			}
			benchmarkChatBody = &fwkrequest.InferenceRequestBody{ChatCompletions: &chat}
			return validateChatCompletionsMessages(chat.Messages())
		}},
		{name: "Envelope", run: func(body []byte) error {
			result, err := parserutil.UnmarshalEnvelope(body, commonrequest.FieldPrompt)
			benchmarkChatEnvelope = result
			return err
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

// BenchmarkOpenAIParser_VisionChat10MiB measures parsing a 10 MiB inline base64
// vision chat completions request.
func BenchmarkOpenAIParser_VisionChat10MiB(b *testing.B) {
	const visionImageBase64Bytes = 10 << 20
	body := openaibench.ChatBody(b, []any{
		benchMultimodalMessage("what is in this image?", benchImageData(visionImageBase64Bytes*3/4)),
	}, map[string]any{
		"stream_options": map[string]any{"include_usage": true},
	})
	parser := NewOpenAIParser()
	headers := map[string]string{":path": "/v1/chat/completions"}
	ctx := context.Background()

	b.ReportAllocs()
	b.SetBytes(int64(len(body)))
	for b.Loop() {
		result, err := parser.ParseRequest(ctx, body, headers)
		if err != nil {
			b.Fatal(err)
		}
		benchmarkChatParseResult = result
	}
	b.ReportMetric(float64(len(body))/1024, "body-KiB")
}
