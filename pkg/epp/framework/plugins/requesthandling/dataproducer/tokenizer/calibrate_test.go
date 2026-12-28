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

package tokenizer

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
	"sync"
	"testing"

	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/genproto/googleapis/api/httpbody"
	"k8s.io/utils/ptr"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	sglangapiv1 "github.com/llm-d/llm-d-router/pkg/common/grpc/sglang/gen/apiv1"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanggrpc"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vertexai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc"
	pb "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmgrpc/api/gen"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllminference"
	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
)

func newCalibratingTestPlugin(t testing.TB) (*calibratingPlugin, fwkrh.DataProducer) {
	t.Helper()
	handle := plugin.NewEppHandle(t.Context(), nil)
	raw, err := PluginFactory("token-producer", plugin.StrictDecoder(json.RawMessage(`{"estimate":{"calibratePromptTokens":true}}`)), handle)
	require.NoError(t, err)
	cp, ok := raw.(*calibratingPlugin)
	require.True(t, ok, "expected calibratingPlugin wrapper when calibratePromptTokens is true")
	return cp, cp
}

func longTextPrompt(bytes int) string {
	return strings.Repeat("abcd", bytes/4)
}

func makeChatRequest(content string) *scheduling.InferenceRequest {
	return &scheduling.InferenceRequest{
		RequestID: "req-1",
		Body: &fwkrequest.InferenceRequestBody{
			ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{
				{Role: "user", Content: fwkrequest.Content{Raw: content}},
			}),
		},
	}
}

func TestPluginFactory_CalibratePromptTokensHook(t *testing.T) {
	handle := plugin.NewEppHandle(t.Context(), nil)

	valid := []struct {
		name                      string
		raw                       string
		wantResponseBodyProcessor bool
	}{
		{name: "default_disabled", raw: `{}`, wantResponseBodyProcessor: false},
		{name: "explicit_estimate_disabled", raw: `{"backend":"estimate","estimate":{"calibratePromptTokens":false}}`, wantResponseBodyProcessor: false},
		{name: "vllm_backend_disabled", raw: `{"backend":"vllm","modelName":"m"}`, wantResponseBodyProcessor: false},
		{name: "passthrough_backend_disabled", raw: `{"backend":"passthrough"}`, wantResponseBodyProcessor: false},
		{name: "inferred_estimate_enabled", raw: `{"estimate":{"calibratePromptTokens":true}}`, wantResponseBodyProcessor: true},
		{name: "explicit_estimate_enabled", raw: `{"backend":"estimate","estimate":{"calibratePromptTokens":true}}`, wantResponseBodyProcessor: true},
	}
	for _, tc := range valid {
		t.Run(tc.name, func(t *testing.T) {
			pl, err := PluginFactory("token-producer", plugin.StrictDecoder(json.RawMessage(tc.raw)), handle)
			require.NoError(t, err)
			_, isRespBody := pl.(fwkrh.ResponseBodyProcessor)
			assert.Equal(t, tc.wantResponseBodyProcessor, isRespBody)
			eos, isEOSOnly := pl.(fwkrh.ResponseBodyEndOfStreamOnly)
			assert.Equal(t, tc.wantResponseBodyProcessor, isEOSOnly)
			if isEOSOnly {
				assert.True(t, eos.ResponseBodyEndOfStreamOnly())
			}
		})
	}

	invalid := []struct {
		name string
		raw  string
	}{
		{name: "rejected_with_vllm_backend", raw: `{"backend":"vllm","modelName":"m","estimate":{"calibratePromptTokens":true}}`},
		{name: "rejected_with_inferred_vllm", raw: `{"modelName":"m","estimate":{"calibratePromptTokens":true}}`},
		{name: "rejected_with_passthrough_backend", raw: `{"backend":"passthrough","estimate":{"calibratePromptTokens":true}}`},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			_, err := PluginFactory("token-producer", plugin.StrictDecoder(json.RawMessage(tc.raw)), handle)
			require.Error(t, err)
		})
	}
}

func TestPromptScaleCalibrator_WarmupConvergenceBoundsAndWeighting(t *testing.T) {
	t.Run("warmup_and_convergence", func(t *testing.T) {
		cal := newPromptScaleCalibrator()
		assert.Equal(t, 1.0, cal.scale())

		// First calibrationMinSamples-1 observations keep scale at 1.0.
		for range calibrationMinSamples - 1 {
			cal.observe(100, 220)
			assert.Equal(t, 1.0, cal.scale())
		}
		// Sample #calibrationMinSamples publishes the exact ratio (2.2).
		cal.observe(100, 220)
		assert.InDelta(t, 2.2, cal.scale(), 1e-9)
	})

	t.Run("low_ratio_convergence", func(t *testing.T) {
		cal := newPromptScaleCalibrator()
		for range calibrationMinSamples {
			cal.observe(200, 140)
		}
		assert.InDelta(t, 0.7, cal.scale(), 1e-9)
	})

	t.Run("accepts_boundary_ratios_and_drops_out_of_range", func(t *testing.T) {
		high := newPromptScaleCalibrator()
		for range calibrationMinSamples {
			high.observe(100, 400) // exact upper boundary 4.0
		}
		assert.InDelta(t, calibrationMaxScale, high.scale(), 1e-9)

		low := newPromptScaleCalibrator()
		for range calibrationMinSamples {
			low.observe(200, 100) // exact lower boundary 0.5
		}
		assert.InDelta(t, calibrationMinScale, low.scale(), 1e-9)

		// Out-of-range samples (< 0.5 or > 4.0) are dropped and do not perturb a
		// calibrated scale or advance warmup.
		dropped := newPromptScaleCalibrator()
		for range calibrationMinSamples * 2 {
			dropped.observe(100, 100_000) // ratio 1000.0 > 4.0
			dropped.observe(1000, 1)      // ratio 0.001 < 0.5
		}
		assert.Equal(t, 1.0, dropped.scale())

		// After converging to 2.0, extreme outliers do not move the scale.
		stable := newPromptScaleCalibrator()
		for range calibrationMinSamples {
			stable.observe(200, 400)
		}
		assert.InDelta(t, 2.0, stable.scale(), 1e-9)
		for range 50 {
			stable.observe(200, 20_000)
			stable.observe(200, 10)
		}
		assert.InDelta(t, 2.0, stable.scale(), 1e-9)
	})

	t.Run("token_weighted_avoids_short_chat_template_skew", func(t *testing.T) {
		cal := newPromptScaleCalibrator()
		// 90% short 75-pseudo-token chats with +30 fixed template tokens (ratio 1.40)
		// and 10% long 10000-pseudo-token prompts with +30 template tokens (ratio 1.003).
		// Token-weighted average stays close to 1.06 rather than an unweighted 1.36.
		for range 10 {
			for range 9 {
				cal.observe(75, 105)
			}
			cal.observe(10000, 10030)
		}
		assert.Less(t, cal.scale(), 1.12)
		assert.Greater(t, cal.scale(), 1.0)
	})

	t.Run("skips_short_and_non_positive_samples", func(t *testing.T) {
		cal := newPromptScaleCalibrator()
		for range calibrationMinSamples * 2 {
			cal.observe(calibrationMinRawTokens-1, 120)
			cal.observe(100, 0)
			cal.observe(100, -10)
			cal.observe(0, 100)
		}
		assert.Equal(t, 1.0, cal.scale())
	})

	t.Run("tracks_workload_shift", func(t *testing.T) {
		cal := newPromptScaleCalibrator()
		for range calibrationWindow {
			cal.observe(100, 100) // 1.0
		}
		assert.InDelta(t, 1.0, cal.scale(), 1e-9)

		for range 400 {
			cal.observe(100, 250) // 2.5
		}
		assert.InDelta(t, 2.5, cal.scale(), 0.05)
	})
}

func TestCalibratingPlugin_NoOscillationAndResponsePhaseView(t *testing.T) {
	cp, prod := newCalibratingTestPlugin(t)
	ctx := t.Context()

	// Repeated Produce -> ResponsePhaseView -> ResponseBody cycles with a constant
	// true ratio of 2.0 must converge to 2.0 without mutating TokenIDs or feeding
	// back on the published scale.
	const trueRatio = 2.0
	var firstTokenIDs []uint32
	for i := range calibrationMinSamples + 30 {
		req := makeChatRequest(longTextPrompt(400))
		require.NoError(t, prod.Produce(ctx, req, nil))
		require.NotNil(t, req.Body.TokenizedRequest)

		gotIDs := req.Body.TokenizedRequest.Prompts[0].TokenIDs
		if i == 0 {
			firstTokenIDs = slices.Clone(gotIDs)
		} else {
			assert.Equal(t, firstTokenIDs, gotIDs)
		}

		rawTokens := req.Body.TokenizedRequest.TokenCount()
		require.GreaterOrEqual(t, rawTokens, calibrationMinRawTokens)
		if i < calibrationMinSamples {
			assert.Equal(t, 1.0, req.Body.TokenizedRequest.EffectivePromptTokenScale())
		} else {
			assert.InDelta(t, trueRatio, req.Body.TokenizedRequest.EffectivePromptTokenScale(), 1e-9)
		}

		// Mirror engine/session.go swapping in ResponsePhaseView before ResponseBody.
		req.Body = req.Body.ResponsePhaseView()
		cp.ResponseBody(ctx, req, &fwkrh.Response{
			EndOfStream:      true,
			TerminationCause: fwkrh.TerminationCauseNatural,
			Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200"},
			Usage:            fwkrequest.Usage{PromptTokens: int(float64(rawTokens) * trueRatio)},
		}, nil)
	}
	assert.InDelta(t, trueRatio, cp.calibrator.scale(), 1e-9)
}

func TestCalibratingPlugin_ResponseRejectionMatrix(t *testing.T) {
	ctx := t.Context()

	cases := []struct {
		name  string
		resp  *fwkrh.Response
		scale float64 // optional override on TokenizedRequest.PromptTokenScale
	}{
		{
			name: "nil_response",
			resp: nil,
		},
		{
			name: "intermediate_chunk",
			resp: &fwkrh.Response{
				EndOfStream:      false,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name: "client_disconnect",
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseClientDisconnect,
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name: "termination_error",
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseError,
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name: "termination_evicted",
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseEvicted,
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name: "termination_not_observed",
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNotObserved,
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name: "termination_answered",
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseAnswered,
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name: "http_400",
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "400"},
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name: "http_503",
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Headers:          map[string]string{reqcommon.HeaderStatus: "503"},
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name: "http_non_numeric_status",
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "bad"},
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name: "grpc_non_zero_status",
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Headers: map[string]string{
					reqcommon.PseudoHeaderStatus: "200",
					grpcframe.HeaderStatus:       "13",
				},
				Usage: fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name: "missing_usage",
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200"},
				Usage:            fwkrequest.Usage{PromptTokens: 0},
			},
		},
		{
			name:  "nan_prompt_token_scale",
			scale: math.NaN(),
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200"},
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
		{
			name:  "pos_inf_prompt_token_scale",
			scale: math.Inf(1),
			resp: &fwkrh.Response{
				EndOfStream:      true,
				TerminationCause: fwkrh.TerminationCauseNatural,
				Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200"},
				Usage:            fwkrequest.Usage{PromptTokens: 200},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cp, prod := newCalibratingTestPlugin(t)
			for range calibrationMinSamples + 5 {
				req := makeChatRequest(longTextPrompt(400))
				require.NoError(t, prod.Produce(ctx, req, nil))
				if tc.scale != 0 {
					req.Body.TokenizedRequest.PromptTokenScale = tc.scale
				}
				req.Body = req.Body.ResponsePhaseView()
				cp.ResponseBody(ctx, req, tc.resp, nil)
			}
			assert.Equal(t, 1.0, cp.calibrator.scale())
		})
	}
}

func TestCalibratingPlugin_BodyEligibilityMatrix(t *testing.T) {
	ctx := t.Context()
	longText := longTextPrompt(400)

	eligible := []struct {
		name string
		body fwkrequest.InferenceRequestBody
	}{
		{
			name: "chat_plain_text",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: longText}}}),
			},
		},
		{
			name: "chat_structured_text_and_tool_calls",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{
					{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{{Type: reqcommon.PartTypeText, Text: longText}}}},
					{Role: "assistant", ToolCalls: []json.RawMessage{
						json.RawMessage(`{"function":{"name":"search","arguments":"{\"q\":\"go\"}"}}`),
						json.RawMessage(`{"function":{"name":"ping","arguments":null}}`),
					}},
				}),
			},
		},
		{
			name: "chat_empty_null_reasoning_fields",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{
					{Role: "assistant", Content: fwkrequest.Content{Raw: longText}, ReasoningContent: false, Reasoning: false},
				}),
			},
		},
		{
			name: "anthropic_messages_text_and_tool_result",
			body: fwkrequest.InferenceRequestBody{
				Messages: &fwkrequest.MessagesRequest{
					System: fwkrequest.AnthropicContent{Raw: "be helpful"},
					Messages: []fwkrequest.AnthropicMessage{
						{Role: "user", Content: fwkrequest.AnthropicContent{Structured: []fwkrequest.AnthropicContentBlock{
							{Type: reqcommon.PartTypeText, Text: longText},
							{Type: reqcommon.BlockTypeToolResult, Content: json.RawMessage(`"ok"`)},
						}}},
					},
				},
			},
		},
		{
			name: "responses_plain_string_input",
			body: fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{
					Instructions: "sys",
				}).WithInput(longText),
			},
		},
		{
			name: "responses_text_and_empty_reasoning_fields",
			body: fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{
					map[string]any{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": longText}}},
					map[string]any{"type": "function_call", "name": "f", "arguments": `{}`},
					map[string]any{"type": "function_call_output", "output": "done"},
					map[string]any{"type": "reasoning", "encrypted_content": "", "content": []any{}, "summary": []any{map[string]any{"type": "summary_text", "text": "brief"}}},
				}),
			},
		},
		{
			name: "chat_with_nil_raw_tool",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
					Tools: []json.RawMessage{nil},
				}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: longText}}}),
			},
		},
		{
			name: "completions_single_string",
			body: fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{Raw: longText},
				},
			},
		},
		{
			name: "generate_text_only_with_null_media_fields",
			body: fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{Text: longText},
				Payload: fwkrequest.PayloadMap{
					"image_data": json.RawMessage(`null`),
					"video_data": json.RawMessage(`[]`),
				},
			},
		},
	}

	for _, tc := range eligible {
		t.Run("eligible_"+tc.name, func(t *testing.T) {
			cp, prod := newCalibratingTestPlugin(t)
			for range calibrationMinSamples {
				bodyCopy := tc.body
				req := &scheduling.InferenceRequest{RequestID: "req", Body: &bodyCopy}
				require.NoError(t, prod.Produce(ctx, req, nil))
				require.NotNil(t, req.Body.TokenizedRequest)
				assert.Positive(t, req.Body.TokenizedRequest.PromptTokenScale)

				raw := req.Body.TokenizedRequest.TokenCount()
				req.Body = req.Body.ResponsePhaseView()
				cp.ResponseBody(ctx, req, &fwkrh.Response{
					EndOfStream:      true,
					TerminationCause: fwkrh.TerminationCauseNatural,
					Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200", grpcframe.HeaderStatus: grpcframe.StatusOK},
					Usage:            fwkrequest.Usage{PromptTokens: raw * 2},
				}, nil)
			}
			assert.InDelta(t, 2.0, cp.calibrator.scale(), 1e-9)
		})
	}

	excluded := []struct {
		name string
		body fwkrequest.InferenceRequestBody
		// noTokens marks bodies the estimate backend produces no tokens for.
		noTokens bool
	}{
		{
			name: "parser_prepopulated_tokens",
			body: fwkrequest.InferenceRequestBody{
				TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{make([]uint32, 100)}),
			},
		},
		{
			name: "client_supplied_prompt_token_ids",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: longText}}}),
				Payload: fwkrequest.PayloadMap{
					reqcommon.FieldKVTransferParams: map[string]any{
						reqcommon.FieldPromptTokenIDs: make([]uint32, 100),
					},
				},
			},
		},
		{
			name: "generate_pretokenized",
			body: fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{TokenIDs: make([]uint32, 100)},
			},
		},
		{
			name: "generate_text_with_mm_features",
			body: fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{
					Text:     longText,
					Features: &tokenization.MultiModalFeatures{MMHashes: map[string][]string{"image": {"h1"}}},
				},
			},
		},
		{
			name: "generate_text_with_body_has_media",
			body: fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{Text: longText},
				HasMedia: true,
			},
		},
		{
			name: "generate_text_with_input_embeds",
			body: fwkrequest.InferenceRequestBody{
				Generate: &fwkrequest.GenerateRequest{Text: longText},
				Payload:  fwkrequest.PayloadMap{"input_embeds": json.RawMessage(`[[0.1,0.2]]`)},
			},
		},
		{
			name: "completions_pretokenized",
			body: fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{TokenIDs: [][]uint32{make([]uint32, 100)}},
				},
			},
		},
		{
			name: "completions_multi_string",
			body: fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{
					Prompt: fwkrequest.Prompt{Strings: []string{longText, longText}},
				},
			},
		},
		{
			name: "completions_truncate_prompt_tokens",
			body: fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: longText}},
				Payload:     fwkrequest.PayloadMap{reqcommon.FieldTruncatePromptTokens: 64},
			},
			noTokens: true,
		},
		{
			name: "completions_prompt_embeds_payload",
			body: fwkrequest.InferenceRequestBody{
				Completions: &fwkrequest.CompletionsRequest{Prompt: fwkrequest.Prompt{Raw: longText}},
				Payload:     fwkrequest.PayloadMap{reqcommon.FieldPromptEmbeds: "AAAA"},
			},
		},
		{
			name: "chat_with_image",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
					{Type: reqcommon.PartTypeText, Text: longText},
					{Type: "image_url", ImageURL: fwkrequest.ImageBlock{URL: "https://example.com/a.png"}},
				}}}}),
			},
		},
		{
			name: "chat_with_non_object_tool_call",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{
					{Role: "assistant", Content: fwkrequest.Content{Raw: longText}, ToolCalls: []json.RawMessage{json.RawMessage(`"bad"`)}},
				}),
			},
		},
		{
			name: "chat_with_missing_function_tool_call",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{
					{Role: "assistant", Content: fwkrequest.Content{Raw: longText}, ToolCalls: []json.RawMessage{json.RawMessage(`{"id":"call_1"}`)}},
				}),
			},
		},
		{
			name: "chat_with_array_tool_call_arguments",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{
					{Role: "assistant", Content: fwkrequest.Content{Raw: longText}, ToolCalls: []json.RawMessage{json.RawMessage(`{"function":{"name":"f","arguments":[1]}}`)}},
				}),
			},
		},
		{
			name: "chat_with_empty_raw_tool",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
					Tools: []json.RawMessage{json.RawMessage("")},
				}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: longText}}}),
			},
		},
		{
			name: "chat_with_whitespace_raw_tool",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
					Tools: []json.RawMessage{json.RawMessage(" \t\n ")},
				}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: longText}}}),
			},
		},
		{
			name: "chat_with_unterminated_raw_tool",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
					Tools: []json.RawMessage{json.RawMessage(`{"a":"open`)},
				}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: longText}}}),
			},
		},
		{
			name: "chat_with_documents",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{
					Documents: []json.RawMessage{json.RawMessage(`{"title":"doc"}`)},
				}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: longText}}}),
			},
		},
		{
			name: "chat_with_reasoning_content",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{
					{Role: "assistant", Content: fwkrequest.Content{Raw: longText}, ReasoningContent: true},
				}),
			},
		},
		{
			name: "chat_with_unknown_block_type",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions: (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Structured: []fwkrequest.ContentBlock{
					{Type: reqcommon.PartTypeText, Text: longText},
					{Type: "file"},
				}}}}),
			},
		},
		{
			name: "chat_with_truncate_prompt_tokens",
			body: fwkrequest.InferenceRequestBody{
				ChatCompletions:      (&fwkrequest.ChatCompletionsRequest{}).WithMessages([]fwkrequest.Message{{Role: "user", Content: fwkrequest.Content{Raw: longText}}}),
				TruncatePromptTokens: true,
			},
			noTokens: true,
		},
		{
			name: "messages_with_document_block",
			body: fwkrequest.InferenceRequestBody{
				Messages: &fwkrequest.MessagesRequest{
					Messages: []fwkrequest.AnthropicMessage{{Role: "user", Content: fwkrequest.AnthropicContent{Structured: []fwkrequest.AnthropicContentBlock{
						{Type: reqcommon.PartTypeText, Text: longText},
						{Type: "document"},
					}}}},
				},
			},
		},
		{
			name: "messages_with_image_in_tool_result",
			body: fwkrequest.InferenceRequestBody{
				Messages: &fwkrequest.MessagesRequest{
					Messages: []fwkrequest.AnthropicMessage{{Role: "user", Content: fwkrequest.AnthropicContent{Structured: []fwkrequest.AnthropicContentBlock{
						{Type: reqcommon.PartTypeText, Text: longText},
						{Type: reqcommon.BlockTypeToolResult, Content: json.RawMessage(`[{"type":"image","source":{"type":"url","url":"https://example.com/a.png"}}]`)},
					}}}},
				},
			},
		},
		{
			name: "responses_with_unterminated_raw_tools",
			body: fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{
					Tools: json.RawMessage(`[{"name":"open`),
				}).WithInput(longText),
			},
		},
		{
			name: "responses_with_previous_response_id",
			body: fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{
					PreviousResponseID: "resp_123",
				}).WithInput(longText),
			},
		},
		{
			name: "responses_with_conversation",
			body: fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{
					Conversation: "conv_123",
				}).WithInput(longText),
			},
		},
		{
			name: "responses_with_unknown_item_type",
			body: fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{
					map[string]any{"type": "message", "role": "user", "content": longText},
					map[string]any{"type": "web_search_call"},
				}),
			},
		},
		{
			name: "responses_with_encrypted_reasoning",
			body: fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{
					map[string]any{"type": "message", "role": "user", "content": longText},
					map[string]any{"type": "reasoning", "encrypted_content": "opaque"},
				}),
			},
		},
		{
			name: "responses_with_reasoning_content",
			body: fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput([]any{
					map[string]any{"type": "message", "role": "user", "content": longText},
					map[string]any{"type": "reasoning", "summary": []any{}, "content": []any{map[string]any{"type": "reasoning_text", "text": "thinking"}}},
				}),
			},
		},
		{
			name: "responses_with_truncation_auto",
			body: fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput(longText),
				Payload:   fwkrequest.PayloadMap{"truncation": "auto"},
			},
		},
		{
			name: "responses_with_truncation_null",
			body: fwkrequest.InferenceRequestBody{
				Responses: (&fwkrequest.ResponsesRequest{}).WithInput(longText),
				Payload:   fwkrequest.PayloadMap{"truncation": nil},
			},
		},
		{
			name: "images_endpoint",
			body: fwkrequest.InferenceRequestBody{
				Images: &fwkrequest.ImagesGenerationsRequest{Prompt: longText},
			},
		},
		{
			name: "embeddings_endpoint",
			body: fwkrequest.InferenceRequestBody{
				Embeddings: &fwkrequest.EmbeddingsRequest{Input: fwkrequest.EmbeddingsInput{Raw: longText}},
			},
		},
		{
			name: "tts_endpoint",
			body: fwkrequest.InferenceRequestBody{
				TextToSpeech: &fwkrequest.TextToSpeechRequest{Input: longText},
			},
		},
		{
			name: "audio_generate_endpoint",
			body: fwkrequest.InferenceRequestBody{
				AudioGenerate: &fwkrequest.AudioGenerateRequest{Input: longText},
			},
		},
		{
			name: "transcriptions_endpoint",
			body: fwkrequest.InferenceRequestBody{
				Transcriptions: &fwkrequest.TranscriptionRequest{Prompt: longText},
			},
		},
		{
			name: "conversations_endpoint",
			body: fwkrequest.InferenceRequestBody{
				Conversations: &fwkrequest.ConversationsRequest{
					Items: []fwkrequest.ConversationItem{{Type: "message", Role: "user", Content: longText}},
				},
			},
		},
	}

	for _, tc := range excluded {
		t.Run("excluded_"+tc.name, func(t *testing.T) {
			cp, prod := newCalibratingTestPlugin(t)
			for range calibrationMinSamples + 2 {
				bodyCopy := tc.body
				req := &scheduling.InferenceRequest{RequestID: "req", Body: &bodyCopy}
				require.NoError(t, prod.Produce(ctx, req, nil))
				if tc.noTokens {
					require.Nil(t, req.Body.TokenizedRequest)
				} else {
					require.NotNil(t, req.Body.TokenizedRequest)
					assert.Zero(t, req.Body.TokenizedRequest.PromptTokenScale)
				}

				req.Body = req.Body.ResponsePhaseView()
				cp.ResponseBody(ctx, req, &fwkrh.Response{
					EndOfStream:      true,
					TerminationCause: fwkrh.TerminationCauseNatural,
					Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200"},
					Usage:            fwkrequest.Usage{PromptTokens: 250},
				}, nil)
			}
			assert.Equal(t, 1.0, cp.calibrator.scale())
		})
	}
}

func TestCalibratingPlugin_ParserBoundaryEligibility(t *testing.T) {
	ctx := t.Context()
	longText := longTextPrompt(400)

	sglangGRPCMedia, err := grpcframe.MarshalProto(&sglangapiv1.GenerateRequest{
		Text: &sglangapiv1.StringOrList{
			Value: &sglangapiv1.StringOrList_One{One: longText},
		},
		ImageData: &sglangapiv1.MediaInput{
			Value: &sglangapiv1.MediaInput_Item{
				Item: &sglangapiv1.MediaItem{Value: &sglangapiv1.MediaItem_Source{Source: "https://example.com/a.png"}},
			},
		},
	})
	require.NoError(t, err)

	vllmInfMedia, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model:  "m",
		Prompt: &vllmpb.GenerateRequest_Text{Text: longText},
		Media: []*vllmpb.MediaItem{
			{Modality: vllmpb.Modality_MODALITY_IMAGE, Source: &vllmpb.MediaItem_Url{Url: "https://example.com/a.png"}},
		},
	})
	require.NoError(t, err)

	vllmInfTruncated, err := grpcframe.MarshalProto(&vllmpb.GenerateRequest{
		Model:                "m",
		Prompt:               &vllmpb.GenerateRequest_Text{Text: longText},
		TruncatePromptTokens: 32,
	})
	require.NoError(t, err)

	vllmGRPCMedia, err := grpcframe.MarshalProto(&pb.GenerateRequest{
		Input:    &pb.GenerateRequest_Text{Text: longText},
		MmInputs: &pb.MultimodalInputs{PixelValues: &pb.TensorData{Data: []byte{1, 2, 3}}},
	})
	require.NoError(t, err)

	vllmGRPCTruncated, err := grpcframe.MarshalProto(&pb.GenerateRequest{
		Input:          &pb.GenerateRequest_Text{Text: longText},
		SamplingParams: &pb.SamplingParams{TruncatePromptTokens: ptr.To(int32(32))},
	})
	require.NoError(t, err)

	vertexClean, err := grpcframe.MarshalProto(&aiplatformpb.ChatCompletionsRequest{
		HttpBody: &httpbody.HttpBody{
			Data: []byte(`{"model":"m","messages":[{"role":"user","content":"` + longText + `"}]}`),
		},
	})
	require.NoError(t, err)

	vertexTruncated, err := grpcframe.MarshalProto(&aiplatformpb.ChatCompletionsRequest{
		HttpBody: &httpbody.HttpBody{
			Data: []byte(`{"model":"m","truncate_prompt_tokens":32,"messages":[{"role":"user","content":"` + longText + `"}]}`),
		},
	})
	require.NoError(t, err)

	eligibleCases := []struct {
		name    string
		parser  fwkrh.Parser
		raw     []byte
		headers map[string]string
	}{
		{
			name:    "sglanghttp_text_with_null_image_data",
			parser:  sglanghttp.NewSGLangHTTPParser(),
			raw:     []byte(`{"text":"` + longText + `","image_data":null}`),
			headers: map[string]string{":path": "/generate"},
		},
		{
			name:    "vertexai_chat_clean",
			parser:  vertexai.NewVertexAIParser(),
			raw:     vertexClean,
			headers: map[string]string{":path": "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions"},
		},
		{
			name:    "openai_completions_with_empty_prompt_embeds",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"m","prompt":"` + longText + `","prompt_embeds":[]}`),
			headers: map[string]string{":path": "/v1/completions"},
		},
		{
			name:    "openai_completions_with_padded_empty_prompt_embeds",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"m","prompt":"` + longText + `","prompt_embeds":[ ]}`),
			headers: map[string]string{":path": "/v1/completions"},
		},
		{
			name:    "openai_chat_with_null_and_empty_reasoning",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"m","messages":[{"role":"assistant","content":"` + longText + `","reasoning_content":null,"reasoning":""}]}`),
			headers: map[string]string{":path": "/v1/chat/completions"},
		},
		{
			name:    "openai_responses_with_truncation_disabled",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"m","input":"` + longText + `","truncation":"disabled"}`),
			headers: map[string]string{":path": "/v1/responses"},
		},
	}

	for _, tc := range eligibleCases {
		t.Run("eligible_"+tc.name, func(t *testing.T) {
			cp, prod := newCalibratingTestPlugin(t)
			for range calibrationMinSamples {
				parsed, parseErr := tc.parser.ParseRequest(ctx, tc.raw, tc.headers)
				require.NoError(t, parseErr)
				req := &scheduling.InferenceRequest{RequestID: "req", Body: parsed.Body}
				require.NoError(t, prod.Produce(ctx, req, nil))
				require.NotNil(t, req.Body.TokenizedRequest)
				assert.Positive(t, req.Body.TokenizedRequest.PromptTokenScale)

				rawTokens := req.Body.TokenizedRequest.TokenCount()
				req.Body = req.Body.ResponsePhaseView()
				cp.ResponseBody(ctx, req, &fwkrh.Response{
					EndOfStream:      true,
					TerminationCause: fwkrh.TerminationCauseNatural,
					Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200"},
					Usage:            fwkrequest.Usage{PromptTokens: rawTokens * 2},
				}, nil)
			}
			assert.InDelta(t, 2.0, cp.calibrator.scale(), 1e-9)
		})
	}

	excludedCases := []struct {
		name    string
		parser  fwkrh.Parser
		raw     []byte
		headers map[string]string
	}{
		{
			name:    "sglanghttp_text_with_image_data_no_hashes",
			parser:  sglanghttp.NewSGLangHTTPParser(),
			raw:     []byte(`{"text":"` + longText + `","image_data":"https://example.com/a.png"}`),
			headers: map[string]string{":path": "/generate"},
		},
		{
			name:    "sglanggrpc_text_with_image_data_no_hashes",
			parser:  sglanggrpc.NewSGLangGRPCParser(),
			raw:     sglangGRPCMedia,
			headers: map[string]string{":path": sglangapiv1.SglangService_Generate_FullMethodName},
		},
		{
			name:    "vllminference_text_with_raw_media_no_uuid",
			parser:  vllminference.NewVllmInferenceParser(),
			raw:     vllmInfMedia,
			headers: map[string]string{":path": vllmpb.Inference_Generate_FullMethodName},
		},
		{
			name:    "vllminference_text_with_truncate_prompt_tokens",
			parser:  vllminference.NewVllmInferenceParser(),
			raw:     vllmInfTruncated,
			headers: map[string]string{":path": vllmpb.Inference_Generate_FullMethodName},
		},
		{
			name:    "vllmgrpc_text_with_mm_inputs",
			parser:  vllmgrpc.NewVllmGRPCParser(),
			raw:     vllmGRPCMedia,
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
		},
		{
			name:    "vllmgrpc_text_with_truncate_prompt_tokens",
			parser:  vllmgrpc.NewVllmGRPCParser(),
			raw:     vllmGRPCTruncated,
			headers: map[string]string{":path": "/vllm.grpc.engine.VllmEngine/Generate"},
		},
		{
			name:    "vertexai_chat_truncated",
			parser:  vertexai.NewVertexAIParser(),
			raw:     vertexTruncated,
			headers: map[string]string{":path": "/google.cloud.aiplatform.v1beta1.PredictionService/ChatCompletions"},
		},
		{
			name:    "openai_completions_with_prompt_embeds",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"m","prompt":"` + longText + `","prompt_embeds":"AAAA"}`),
			headers: map[string]string{":path": "/v1/completions"},
		},
		{
			name:    "openai_chat_with_reasoning_content",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"m","messages":[{"role":"assistant","content":"` + longText + `","reasoning_content":"step by step"}]}`),
			headers: map[string]string{":path": "/v1/chat/completions"},
		},
		{
			name:    "openai_responses_with_truncation_auto",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"m","input":"` + longText + `","truncation":"auto"}`),
			headers: map[string]string{":path": "/v1/responses"},
		},
		{
			name:    "openai_responses_with_truncation_null",
			parser:  openai.NewOpenAIParser(),
			raw:     []byte(`{"model":"m","input":"` + longText + `","truncation":null}`),
			headers: map[string]string{":path": "/v1/responses"},
		},
	}

	for _, tc := range excludedCases {
		t.Run("excluded_"+tc.name, func(t *testing.T) {
			cp, prod := newCalibratingTestPlugin(t)
			for range calibrationMinSamples {
				parsed, parseErr := tc.parser.ParseRequest(ctx, tc.raw, tc.headers)
				require.NoError(t, parseErr)
				req := &scheduling.InferenceRequest{RequestID: "req", Body: parsed.Body}
				require.NoError(t, prod.Produce(ctx, req, nil))
				if req.Body.TokenizedRequest != nil {
					assert.Zero(t, req.Body.TokenizedRequest.PromptTokenScale)
				}

				usagePrompt := 250
				if rawTokens := req.Body.TokenizedRequest.TokenCount(); rawTokens > 0 {
					usagePrompt = rawTokens * 2
				}
				req.Body = req.Body.ResponsePhaseView()
				cp.ResponseBody(ctx, req, &fwkrh.Response{
					EndOfStream:      true,
					TerminationCause: fwkrh.TerminationCauseNatural,
					Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200"},
					Usage:            fwkrequest.Usage{PromptTokens: usagePrompt},
				}, nil)
			}
			assert.Equal(t, 1.0, cp.calibrator.scale())
		})
	}
}

func TestCalibratingPlugin_DisabledLeavesScaleZero(t *testing.T) {
	ctx := t.Context()
	handle := plugin.NewEppHandle(ctx, nil)
	raw, err := PluginFactory("token-producer", plugin.StrictDecoder(json.RawMessage(`{}`)), handle)
	require.NoError(t, err)

	req := makeChatRequest(longTextPrompt(400))
	require.NoError(t, raw.(fwkrh.DataProducer).Produce(ctx, req, nil))
	require.NotNil(t, req.Body.TokenizedRequest)
	assert.Zero(t, req.Body.TokenizedRequest.PromptTokenScale)
	assert.Equal(t, 1.0, req.Body.TokenizedRequest.EffectivePromptTokenScale())
}

func TestCalibratingPlugin_ConcurrentRace(t *testing.T) {
	cp, prod := newCalibratingTestPlugin(t)
	ctx := t.Context()
	prompt := longTextPrompt(400)

	const workers = 8
	const iters = 50
	var wg sync.WaitGroup
	errCh := make(chan error, workers*iters)

	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range iters {
				req := makeChatRequest(prompt)
				if err := prod.Produce(ctx, req, nil); err != nil {
					errCh <- err
					return
				}
				raw := req.Body.TokenizedRequest.TokenCount()
				req.Body = req.Body.ResponsePhaseView()
				cp.ResponseBody(ctx, req, &fwkrh.Response{
					EndOfStream:      true,
					TerminationCause: fwkrh.TerminationCauseNatural,
					Headers:          map[string]string{reqcommon.PseudoHeaderStatus: "200"},
					Usage:            fwkrequest.Usage{PromptTokens: raw * 2},
				}, nil)
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		require.NoError(t, err)
	}
	assert.InDelta(t, 2.0, cp.calibrator.scale(), 1e-6)
}

func BenchmarkCalibratingPlugin_Produce(b *testing.B) {
	cp, prod := newCalibratingTestPlugin(b)
	ctx := b.Context()
	for range calibrationMinSamples {
		cp.calibrator.observe(100, 180)
	}
	content := longTextPrompt(2048)

	b.ReportAllocs()
	for b.Loop() {
		req := makeChatRequest(content)
		if err := prod.Produce(ctx, req, nil); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkCalibratingPlugin_ResponseBodyIntermediateChunk(b *testing.B) {
	cp, prod := newCalibratingTestPlugin(b)
	ctx := b.Context()
	req := makeChatRequest(longTextPrompt(400))
	require.NoError(b, prod.Produce(ctx, req, nil))
	req.Body = req.Body.ResponsePhaseView()
	chunk := &fwkrh.Response{EndOfStream: false}

	b.ReportAllocs()
	for b.Loop() {
		cp.ResponseBody(ctx, req, chunk, nil)
	}
}
